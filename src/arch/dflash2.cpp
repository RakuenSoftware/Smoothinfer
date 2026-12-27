#include "arch/dflash2.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <thread>

#include "core/log.h"
#include "model/safetensors.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_f16_bits(float v) noexcept {
    return si::f32_to_f16(v);
}

// Local FP8 E4M3 & FP4 E2M1 helpers for uniform-scale ModelOpt NVFP4 packing of BF16 conv projections.
inline uint8_t df_f32_to_fp8_e4m3(float v) noexcept {
    if (v <= 0.0f || !(v == v)) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    int exp = 0;
    float mant = std::frexp(v, &exp); // v = mant * 2^exp, mant in [0.5, 1)
    int e_unbiased = exp - 1;
    if (e_unbiased < -6) {
        int sub = static_cast<int>(std::lround(v * 512.0f));
        if (sub <= 0) return 0u;
        if (sub > 7) return 0x08u;
        return static_cast<uint8_t>(sub);
    }
    int m = static_cast<int>(std::lround((mant * 2.0f - 1.0f) * 8.0f));
    if (m >= 8) { m = 0; ++e_unbiased; }
    int e_biased = e_unbiased + 7;
    if (e_biased >= 15) return 0x7Eu;
    return static_cast<uint8_t>((e_biased << 3) | (m & 7));
}

inline float df_fp8_e4m3_to_f32(uint8_t u) noexcept {
    const uint32_t e = (u >> 3u) & 0x0Fu;
    const uint32_t m = u & 0x07u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    if (e == 15u && m == 7u) return 0.0f;
    return std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
}

inline uint8_t df_nearest_fp4_e2m1(float v) noexcept {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t best = 0u;
    float best_d = std::fabs(a - kMag[0]);
    for (uint8_t i = 1u; i < 8u; ++i) {
        const float d = std::fabs(a - kMag[i]);
        if (d < best_d) { best_d = d; best = i; }
    }
    return static_cast<uint8_t>(sign | best);
}

void quantize_bf16_to_uniform_nvfp4(const uint16_t* bf16, uint32_t N, uint32_t K,
                                    std::vector<BlockNVFP4>& out) {
    const std::size_t total = static_cast<std::size_t>(N) * K;
    float global_amax = 0.0f;
    for (std::size_t i = 0; i < total; ++i) {
        const float v = std::fabs(bf16_bits_to_f32(bf16[i]));
        if (v > global_amax) global_amax = v;
    }
    const float d_tensor = (global_amax > 0.0f) ? (global_amax / (6.0f * 448.0f)) : 1e-6f;
    const float inv_d6 = 1.0f / (6.0f * d_tensor);
    const uint32_t nb = K / 64u;
    out.resize(static_cast<std::size_t>(N) * nb);

    auto quant_rows = [&](uint32_t r0, uint32_t r1) {
        float x[64];
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* srow = bf16 + static_cast<std::size_t>(r) * K;
            BlockNVFP4* brow = out.data() + static_cast<std::size_t>(r) * nb;
            for (uint32_t b = 0u; b < nb; ++b) {
                for (uint32_t j = 0u; j < 64u; ++j) x[j] = bf16_bits_to_f32(srow[b * 64u + j]);
                brow[b].d = d_tensor;
                for (uint32_t sb = 0u; sb < 4u; ++sb) {
                    const float* xs = x + sb * 16u;
                    float bam = 0.0f;
                    for (uint32_t j = 0u; j < 16u; ++j) bam = std::max(bam, std::fabs(xs[j]));
                    const uint8_t sc_u8 = df_f32_to_fp8_e4m3(bam * inv_d6) & 0x7Fu;
                    brow[b].sc[sb] = sc_u8;
                    const float eff = d_tensor * df_fp8_e4m3_to_f32(sc_u8);
                    const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
                    uint8_t* qp = brow[b].qs + sb * 8u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint8_t q0 = df_nearest_fp4_e2m1(xs[2u * j + 0u] * inv);
                        const uint8_t q1 = df_nearest_fp4_e2m1(xs[2u * j + 1u] * inv);
                        qp[j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4u));
                    }
                }
            }
        }
    };

    const uint32_t n_thr = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
    if (N >= 256u && n_thr > 1u) {
        std::vector<std::thread> workers;
        const uint32_t chunk = (N + n_thr - 1u) / n_thr;
        for (uint32_t t = 0u; t < n_thr; ++t) {
            const uint32_t r0 = t * chunk;
            const uint32_t r1 = std::min<uint32_t>(N, r0 + chunk);
            if (r0 < r1) workers.emplace_back(quant_rows, r0, r1);
        }
        for (auto& w : workers) w.join();
    } else {
        quant_rows(0u, N);
    }
}

// Lightweight JSON key extractors for DFlash2 config.json.
std::string read_file_str(const std::filesystem::path& p) {
    std::ifstream ifs(p);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

bool json_find_number(const std::string& json, const std::string& key, double& out, std::size_t start = 0) {
    const std::string pat = "\"" + key + "\"";
    std::size_t pos = json.find(pat, start);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
    if (pos >= json.size()) return false;
    char* end = nullptr;
    const double v = std::strtod(json.c_str() + pos, &end);
    if (end == json.c_str() + pos) return false;
    out = v;
    return true;
}

bool json_find_bool(const std::string& json, const std::string& key, bool& out, std::size_t start = 0) {
    const std::string pat = "\"" + key + "\"";
    std::size_t pos = json.find(pat, start);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
    if (json.compare(pos, 4, "true") == 0) { out = true; return true; }
    if (json.compare(pos, 5, "false") == 0) { out = false; return true; }
    return false;
}

bool json_find_u32_array(const std::string& json, const std::string& key,
                         std::vector<uint32_t>& out, std::size_t start = 0) {
    const std::string pat = "\"" + key + "\"";
    std::size_t pos = json.find(pat, start);
    if (pos == std::string::npos) return false;
    pos = json.find('[', pos + pat.size());
    if (pos == std::string::npos) return false;
    const std::size_t end = json.find(']', pos);
    if (end == std::string::npos) return false;
    out.clear();
    const char* p = json.c_str() + pos + 1;
    const char* lim = json.c_str() + end;
    while (p < lim) {
        while (p < lim && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',')) ++p;
        if (p >= lim) break;
        char* nxt = nullptr;
        const long v = std::strtol(p, &nxt, 10);
        if (nxt == p) break;
        if (v >= 0) out.push_back(static_cast<uint32_t>(v));
        p = nxt;
    }
    return !out.empty();
}

inline std::size_t wt_numel(const WeightTensor& wt) noexcept {
    std::size_t n = 1u;
    for (int64_t d : wt.shape) n *= static_cast<std::size_t>(d);
    return wt.shape.empty() ? 0u : n;
}

const WeightTensor* find_tensor_any(const ModelArchive& ar, std::initializer_list<std::string> names) {
    for (const auto& n : names) {
        if (const WeightTensor* tv = ar.find_tensor(n)) return tv;
    }
    return nullptr;
}

Status convert_tensor_to_f32(const WeightTensor& tv, std::vector<float>& out) {
    const std::size_t n = wt_numel(tv);
    out.resize(n);
    if (n == 0u) return Status::ok();
    if (tv.dtype == DType::F32) {
        std::memcpy(out.data(), tv.data, n * sizeof(float));
    } else if (tv.shape.size() >= 2u) {
        const uint64_t cols = static_cast<uint64_t>(tv.shape.back());
        const uint64_t rows = n / std::max<uint64_t>(1u, cols);
        const std::size_t rb = dtype_nbytes(tv.dtype, static_cast<std::size_t>(cols));
        const auto* sb = static_cast<const uint8_t*>(tv.data);
        for (uint64_t r = 0; r < rows; ++r) {
            if (!dequantize_row(tv.dtype, sb + r * rb, out.data() + r * cols, static_cast<uint32_t>(cols))) {
                return Status::invalid_argument("Unsupported DFlash2 F32 conversion dtype for " + tv.name);
            }
        }
    } else if (!dequantize_row(tv.dtype, tv.data, out.data(), static_cast<uint32_t>(n))) {
        return Status::invalid_argument("Unsupported DFlash2 F32 conversion dtype for " + tv.name);
    }
    if (tv.tensor_scale != 1.0f) {
        for (float& v : out) v *= tv.tensor_scale;
    }
    return Status::ok();
}

Status upload_f32_vec(Device& dev, const std::vector<float>& vec, BufferPtr& dst) {
    const std::size_t bytes = vec.size() * sizeof(float);
    auto b_or = dev.allocate(bytes, MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    Status st = dev.copy_to_device(**b_or, 0, vec.data(), bytes);
    if (!st) return st;
    dst = std::move(*b_or);
    return Status::ok();
}


Status upload_nf2g32_weight(Device& dev, const WeightTensor& tv, uint32_t rows, uint32_t cols,
                            BufferPtr& out_buf, std::size_t& out_sc_offset) {
    if ((cols & 31u) != 0u) {
        return Status::invalid_argument("NF2_G32 requires cols % 32 == 0");
    }
    const uint32_t ng32 = cols >> 5u;
    const uint32_t n_tiles = (rows + 7u) >> 3u;
    const std::size_t qs_bytes = (static_cast<std::size_t>(n_tiles) * ng32 * 64ull + 255ull) & ~255ull;
    const std::size_t sc_bytes = static_cast<std::size_t>(n_tiles) * ng32 * 8ull * sizeof(uint16_t);
    std::vector<uint8_t> packed(qs_bytes + sc_bytes, 0u);
    uint8_t* qs_dst = packed.data();
    auto* sc_dst = reinterpret_cast<uint16_t*>(packed.data() + qs_bytes);

    const std::size_t src_row_bytes = (tv.dtype == DType::NVFP4)
                                          ? dtype_nbytes(DType::NVFP4, cols)
                                          : (static_cast<std::size_t>(cols) * sizeof(uint16_t));
    const auto* src_base = static_cast<const uint8_t*>(tv.data);

    auto quant_rows = [&](uint32_t r0, uint32_t r1) {
        std::vector<float> row(cols);
        for (uint32_t r = r0; r < r1; ++r) {
            if (tv.dtype == DType::NVFP4) {
                dequantize_row(DType::NVFP4, src_base + static_cast<std::size_t>(r) * src_row_bytes, row.data(), cols);
            } else if (tv.dtype == DType::BF16) {
                const auto* bp = reinterpret_cast<const uint16_t*>(src_base + static_cast<std::size_t>(r) * src_row_bytes);
                for (uint32_t k = 0u; k < cols; ++k) row[k] = bf16_bits_to_f32(bp[k]);
            } else if (tv.dtype == DType::F16) {
                const auto* hp = reinterpret_cast<const uint16_t*>(src_base + static_cast<std::size_t>(r) * src_row_bytes);
                for (uint32_t k = 0u; k < cols; ++k) row[k] = f16_to_f32(hp[k]);
            }
            const uint32_t tile = r >> 3u;
            const uint32_t r_loc = r & 7u;
            const std::size_t tile_base = static_cast<std::size_t>(tile) * ng32;
            for (uint32_t g = 0u; g < ng32; ++g) {
                const std::size_t slot = (tile_base + g) * 8u + r_loc;
                uint8_t* qb = qs_dst + slot * 8u;
                uint16_t& sc_ref = sc_dst[slot];
                const float* x = row.data() + (g << 5u);
                float ss = 0.0f;
                for (uint32_t j = 0u; j < 32u; ++j) ss += x[j] * x[j];
                const float rms = std::sqrt(ss * (1.0f / 32.0f));
                if (rms <= 1e-12f) {
                    std::memset(qb, 0, 8u);
                    sc_ref = 0u;
                    continue;
                }
                const float thr = 0.9815988f * rms;
                float num = 0.0f, den = 0.0f;
                for (uint32_t b = 0u; b < 8u; ++b) {
                    uint8_t pack = 0u;
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        const float v = x[(b << 2u) + sub];
                        const uint32_t sgn = (v < 0.0f) ? 2u : 0u;
                        const uint32_t hi  = (std::fabs(v) > thr) ? 1u : 0u;
                        const float cval = (hi ? 1.5104176f : 0.45278004f) * (sgn ? -1.0f : 1.0f);
                        num += v * cval;
                        den += cval * cval;
                        pack |= static_cast<uint8_t>((sgn | hi) << (sub * 2u));
                    }
                    qb[b] = pack;
                }
                const float opt_sc = (den > 0.0f) ? (num / den) : rms;
                sc_ref = f32_to_f16_bits(opt_sc);
            }
        }
    };

    const uint32_t n_thr = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
    if (rows >= 256u && n_thr > 1u) {
        std::vector<std::thread> workers;
        const uint32_t chunk = (rows + n_thr - 1u) / n_thr;
        for (uint32_t t = 0u; t < n_thr; ++t) {
            const uint32_t r0 = t * chunk;
            const uint32_t r1 = std::min<uint32_t>(rows, r0 + chunk);
            if (r0 < r1) workers.emplace_back(quant_rows, r0, r1);
        }
        for (auto& w : workers) w.join();
    } else {
        quant_rows(0u, rows);
    }

    auto b_or = dev.allocate(packed.size(), MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    Status st = dev.copy_to_device(**b_or, 0u, packed.data(), packed.size());
    if (!st) return st;
    out_buf = std::move(*b_or);
    out_sc_offset = qs_bytes;
    return Status::ok();
}

Status upload_linear_weight(Device& dev, const WeightTensor& tv, uint32_t rows, uint32_t cols,
                            bool allow_quant_bf16_nvfp4,
                            BufferPtr& out_buf, DType& out_dt) {
    if (tv.dtype == DType::NVFP4) {
        auto q_or = dev.upload_quantized_weight(DType::NVFP4, tv.data, rows, cols, MemDomain::DeviceLocal);
        if (q_or) {
            out_buf = std::move(*q_or);
            out_dt = DType::NVFP4;
            return Status::ok();
        }
        auto b_or = dev.allocate(tv.nbytes, MemDomain::DeviceLocal);
        if (!b_or) return b_or.status();
        Status st = dev.copy_to_device(**b_or, 0, tv.data, tv.nbytes);
        if (!st) return st;
        out_buf = std::move(*b_or);
        out_dt = DType::NVFP4;
        return Status::ok();
    }

    if (tv.dtype == DType::BF16 && allow_quant_bf16_nvfp4 && (cols % 64u) == 0u) {
        std::vector<BlockNVFP4> packed;
        quantize_bf16_to_uniform_nvfp4(static_cast<const uint16_t*>(tv.data), rows, cols, packed);
        auto q_or = dev.upload_quantized_weight(DType::NVFP4, packed.data(), rows, cols, MemDomain::DeviceLocal);
        if (q_or) {
            out_buf = std::move(*q_or);
            out_dt = DType::NVFP4;
            return Status::ok();
        }
    }

    // Fallback: convert BF16/F32 -> F16 on GPU for compact fast cuBLAS/GEMV.
    if (tv.dtype == DType::BF16) {
        const std::size_t n = static_cast<std::size_t>(rows) * cols;
        std::vector<uint16_t> f16(n);
        const auto* src = static_cast<const uint16_t*>(tv.data);
        for (std::size_t i = 0; i < n; ++i) f16[i] = f32_to_f16_bits(bf16_bits_to_f32(src[i]));
        auto b_or = dev.allocate(n * sizeof(uint16_t), MemDomain::DeviceLocal);
        if (!b_or) return b_or.status();
        Status st = dev.copy_to_device(**b_or, 0, f16.data(), n * sizeof(uint16_t));
        if (!st) return st;
        out_buf = std::move(*b_or);
        out_dt = DType::F16;
        return Status::ok();
    }
    if (tv.tensor_scale == 1.0f &&
        (dev.info().supported_quants & dtype_to_quant_bit(tv.dtype)) != 0) {
        if (auto q_or = dev.upload_quantized_weight(tv.dtype, tv.data, rows, cols, MemDomain::DeviceLocal); q_or.is_ok()) {
            out_buf = std::move(*q_or);
            out_dt = tv.dtype;
            return Status::ok();
        }
        auto b_or = dev.allocate(tv.nbytes, MemDomain::DeviceLocal);
        if (!b_or) return b_or.status();
        Status st = dev.copy_to_device(**b_or, 0, tv.data, tv.nbytes);
        if (!st) return st;
        out_buf = std::move(*b_or);
        out_dt = tv.dtype;
        return Status::ok();
    }
    // Generic fallback: dequantize any quantized/scaled tensor into F16 on device.
    std::vector<float> f32;
    Status dst = convert_tensor_to_f32(tv, f32);
    if (!dst) return dst;
    std::vector<uint16_t> f16(f32.size());
    for (std::size_t i = 0; i < f32.size(); ++i) f16[i] = f32_to_f16_bits(f32[i]);
    auto b_or = dev.allocate(f16.size() * sizeof(uint16_t), MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    Status st = dev.copy_to_device(**b_or, 0, f16.data(), f16.size() * sizeof(uint16_t));
    if (!st) return st;
    out_buf = std::move(*b_or);
    out_dt = DType::F16;
    return Status::ok();
}

} // namespace

void dflash2_conv_cpu(const float* x,
                      const float* coef,
                      const float* base_kernel,
                      float* out,
                      uint32_t rows,
                      uint32_t hidden,
                      uint32_t coef_pitch,
                      uint32_t coef_col_off,
                      uint32_t base_row_off,
                      uint32_t taps,
                      uint32_t group_size,
                      uint32_t block_size) noexcept {
    const uint32_t blockmask = block_size - 1u;
    const uint32_t ng = hidden / group_size;
    for (uint32_t t = 0u; t < rows; ++t) {
        const float* drow = coef + static_cast<std::size_t>(t) * coef_pitch + coef_col_off;
        const uint32_t blk_pos = t & blockmask;
        for (uint32_t c = 0u; c < hidden; ++c) {
            const uint32_t g = c / group_size;
            float acc = (base_kernel[static_cast<std::size_t>(base_row_off) * hidden + c] + drow[g])
                      * x[static_cast<std::size_t>(t) * hidden + c];
            for (uint32_t tap = 1u; tap < taps; ++tap) {
                if (blk_pos >= tap) {
                    acc += (base_kernel[static_cast<std::size_t>(base_row_off + tap) * hidden + c] + drow[tap * ng + g])
                         * x[static_cast<std::size_t>(t - tap) * hidden + c];
                }
            }
            out[static_cast<std::size_t>(t) * hidden + c] = acc;
        }
    }
}

void dflash2_select_cpu(const int32_t* cand,
                        const float* unary,
                        const float* hp,
                        int32_t anchor_token,
                        const uint16_t* pred_bf16,
                        const uint16_t* succ_bf16,
                        int32_t* out_tokens,
                        uint32_t steps,
                        uint32_t top_k,
                        uint32_t rank,
                        uint32_t vocab_size) noexcept {
    std::vector<float> a(rank, 0.0f);
    int32_t pid = anchor_token;
    for (uint32_t l = 0u; l < steps; ++l) {
        const bool pid_ok = (pid >= 0 && static_cast<uint32_t>(pid) < vocab_size);
        if (!pid_ok) {
            std::fill(a.begin(), a.end(), 0.0f);
        } else {
            const uint16_t* prow = pred_bf16 + static_cast<std::size_t>(pid) * rank;
            if (hp) {
                const float* hrow = hp + static_cast<std::size_t>(l) * rank;
                for (uint32_t r = 0u; r < rank; ++r) a[r] = bf16_bits_to_f32(prow[r]) * hrow[r];
            } else {
                for (uint32_t r = 0u; r < rank; ++r) a[r] = bf16_bits_to_f32(prow[r]);
            }
        }
        uint32_t best_c = 0u;
        float best_score = -std::numeric_limits<float>::infinity();
        const int32_t* crow = cand + static_cast<std::size_t>(l) * top_k;
        const float* urow = unary + static_cast<std::size_t>(l) * top_k;
        for (uint32_t c = 0u; c < top_k; ++c) {
            const int32_t cid = crow[c];
            float score = urow[c];
            if (cid >= 0 && static_cast<uint32_t>(cid) < vocab_size) {
                const uint16_t* srow = succ_bf16 + static_cast<std::size_t>(cid) * rank;
                float dot = 0.0f;
                for (uint32_t r = 0u; r < rank; ++r) {
                    dot += a[r] * bf16_bits_to_f32(srow[r]);
                }
                score += dot;
            }
            if (score > best_score) {
                best_score = score;
                best_c = c;
            }
        }
        const int32_t chosen = crow[best_c];
        out_tokens[l] = chosen;
        pid = chosen;
    }
}

bool DFlash2Drafter::is_dflash2_checkpoint(const std::string& path) {
    namespace fs = std::filesystem;
    fs::path p(path);
    fs::path cfg_p = fs::is_directory(p) ? (p / "config.json") : (p.parent_path() / "config.json");
    if (!fs::exists(cfg_p)) return false;
    const std::string txt = read_file_str(cfg_p);
    return txt.find("DFlash2DraftModel") != std::string::npos ||
           txt.find("\"dflash_config\"") != std::string::npos;
}

StatusOr<DFlash2Config> DFlash2Drafter::parse_config(const std::string& path) {
    namespace fs = std::filesystem;
    fs::path p(path);
    fs::path cfg_p = fs::is_directory(p) ? (p / "config.json") : (p.parent_path() / "config.json");
    const std::string txt = read_file_str(cfg_p);
    if (txt.empty()) {
        return Status::not_found("DFlash2 config.json not found at " + cfg_p.string());
    }
    DFlash2Config cfg{};
    double dval = 0.0;
    bool bval = false;
    if (json_find_number(txt, "num_hidden_layers", dval)) cfg.num_layers = static_cast<uint32_t>(dval);
    if (json_find_number(txt, "hidden_size", dval)) cfg.hidden_size = static_cast<uint32_t>(dval);
    if (json_find_number(txt, "intermediate_size", dval)) cfg.intermediate_size = static_cast<uint32_t>(dval);
    if (json_find_number(txt, "num_attention_heads", dval)) cfg.num_heads = static_cast<uint32_t>(dval);
    if (json_find_number(txt, "num_key_value_heads", dval)) cfg.num_kv_heads = static_cast<uint32_t>(dval);
    if (json_find_number(txt, "head_dim", dval)) cfg.head_dim = static_cast<uint32_t>(dval);
    if (json_find_number(txt, "vocab_size", dval)) cfg.vocab_size = static_cast<uint32_t>(dval);
    if (json_find_number(txt, "rms_norm_eps", dval)) cfg.rms_norm_eps = static_cast<float>(dval);
    if (json_find_number(txt, "rope_theta", dval)) cfg.rope_theta = static_cast<float>(dval);
    if (json_find_number(txt, "sliding_window", dval)) cfg.sliding_window = static_cast<uint32_t>(dval);
    if (json_find_bool(txt, "is_causal", bval)) cfg.is_causal = bval;

    const std::size_t df_pos = txt.find("\"dflash_config\"");
    const std::size_t scan = (df_pos != std::string::npos) ? df_pos : 0u;
    if (json_find_number(txt, "block_size", dval, scan)) cfg.block_size = static_cast<uint32_t>(dval);
    if (json_find_number(txt, "mask_token_id", dval, scan)) cfg.mask_token_id = static_cast<int32_t>(dval);
    if (json_find_number(txt, "conv_kernel_size", dval, scan)) cfg.conv_kernel_size = static_cast<uint32_t>(dval);
    if (json_find_number(txt, "conv_group_size", dval, scan)) cfg.conv_group_size = static_cast<uint32_t>(dval);
    if (json_find_number(txt, "selector_rank", dval, scan)) cfg.selector_rank = static_cast<uint32_t>(dval);
    if (json_find_number(txt, "selector_top_k", dval, scan)) cfg.selector_top_k = static_cast<uint32_t>(dval);
    if (json_find_number(txt, "input_embedding_scale", dval, scan)) cfg.input_embedding_scale = static_cast<float>(dval);
    if (json_find_number(txt, "output_multiplier", dval, scan)) cfg.output_multiplier = static_cast<float>(dval);
    if (json_find_number(txt, "final_logit_softcapping", dval, scan)) cfg.final_logit_softcapping = static_cast<float>(dval);
    json_find_u32_array(txt, "target_layer_ids", cfg.target_layer_ids, scan);

    if (cfg.num_layers == 0u || cfg.hidden_size == 0u || cfg.num_heads == 0u ||
        cfg.num_kv_heads == 0u || cfg.target_layer_ids.empty() || cfg.block_size < 2u ||
        (cfg.block_size & (cfg.block_size - 1u)) != 0u || cfg.mask_token_id < 0) {
        return Status::invalid_argument("Invalid DFlash2 config at " + cfg_p.string());
    }
    return cfg;
}

StatusOr<std::size_t> DFlash2Drafter::estimate_vram_bytes(const std::string& path,
                                                          DFlash2WeightMode mode) {
    auto cfg_or = parse_config(path);
    if (!cfg_or) return cfg_or.status();
    const auto& c = *cfg_or;
    const std::size_t H = c.hidden_size;
    const std::size_t FF = c.intermediate_size;
    const std::size_t qd = static_cast<std::size_t>(c.num_heads) * c.head_dim;
    const std::size_t kvd = static_cast<std::size_t>(c.num_kv_heads) * c.head_dim;
    const std::size_t n_taps = c.target_layer_ids.size();
    const std::size_t cd = c.conv_coef_dim();
    const bool conv_f16 = []() {
        const char* v = std::getenv("SI_DFLASH2_CONV_F16");
        return v && v[0] == '1';
    }();
    auto nvfp4_b = [](std::size_t r, std::size_t k) -> std::size_t { return (r * k * 9ull) / 16ull; };
    auto nf2_b   = [](std::size_t r, std::size_t k) -> std::size_t { return (r * k * 5ull) / 16ull; };
    const bool nf2_mlp  = (mode == DFlash2WeightMode::Nf2Mlp || mode == DFlash2WeightMode::Nf2MlpFc || mode == DFlash2WeightMode::Nf2All);
    const bool nf2_fc   = (mode == DFlash2WeightMode::Nf2MlpFc || mode == DFlash2WeightMode::Nf2All);
    const bool nf2_attn = (mode == DFlash2WeightMode::Nf2All);
    std::size_t total = 0u;
    total += nf2_fc ? nf2_b(H, n_taps * H) : nvfp4_b(H, n_taps * H);
    total += static_cast<std::size_t>(c.selector_rank) * H * 2ull;
    const std::size_t per_layer_attn = nf2_attn
        ? (nf2_b(qd, H) + 2ull * nf2_b(kvd, H) + nf2_b(H, qd))
        : (nvfp4_b(qd, H) + 2ull * nvfp4_b(kvd, H) + nvfp4_b(H, qd));
    const std::size_t per_layer_mlp = nf2_mlp
        ? (2ull * nf2_b(FF, H) + nf2_b(H, FF))
        : (2ull * nvfp4_b(FF, H) + nvfp4_b(H, FF));
    const std::size_t per_layer_conv = 2ull * (conv_f16 ? (cd * H * 2ull) : (nf2_fc ? nf2_b(cd, H) : nvfp4_b(cd, H)));
    total += static_cast<std::size_t>(c.num_layers) * (per_layer_attn + per_layer_mlp + per_layer_conv);
    total += static_cast<std::size_t>(c.num_layers) * c.sliding_window * kvd * 2ull * sizeof(uint16_t);
    total += 24ull * 1024ull * 1024ull;
    return total;
}

StatusOr<std::unique_ptr<DFlash2Drafter>> DFlash2Drafter::load(const std::string& path, Device& dev,
                                                               DFlash2WeightMode mode) {
    auto cfg_or = parse_config(path);
    if (!cfg_or) return cfg_or.status();
    DFlash2Config cfg = *cfg_or;

    auto ar_or = load_model_archive(path);
    if (!ar_or) return ar_or.status();
    const ModelArchive& ar = **ar_or;

    auto df = std::unique_ptr<DFlash2Drafter>(new DFlash2Drafter(cfg, dev));
    const uint32_t H = cfg.hidden_size;
    const uint32_t FF = cfg.intermediate_size;
    const uint32_t qd = cfg.num_heads * cfg.head_dim;
    const uint32_t kvd = cfg.num_kv_heads * cfg.head_dim;
    const uint32_t cd = cfg.conv_coef_dim();
    const uint32_t n_taps = static_cast<uint32_t>(cfg.target_layer_ids.size());
    const bool quant_conv_nvfp4 = []() {
        const char* v = std::getenv("SI_DFLASH2_CONV_F16");
        return !(v && v[0] == '1');
    }();
    const bool use_nf2_mlp  = (mode == DFlash2WeightMode::Nf2Mlp || mode == DFlash2WeightMode::Nf2MlpFc || mode == DFlash2WeightMode::Nf2All);
    const bool use_nf2_fc   = (mode == DFlash2WeightMode::Nf2MlpFc || mode == DFlash2WeightMode::Nf2All);
    const bool use_nf2_attn = (mode == DFlash2WeightMode::Nf2All);

    auto load_w = [&](std::initializer_list<std::string> names, uint32_t rows, uint32_t cols,
                      bool quant_bf16, bool use_nf2, Weight& out) -> Status {
        const WeightTensor* tv = find_tensor_any(ar, names);
        if (!tv) return Status::not_found("Missing DFlash2 tensor: " + *names.begin());
        out.rows = rows;
        out.cols = cols;
        out.is_nf2 = false;
        out.nf2_sc_offset = 0u;
        if (use_nf2 && (tv->dtype == DType::NVFP4 || tv->dtype == DType::BF16 || tv->dtype == DType::F16)) {
            Status st = upload_nf2g32_weight(dev, *tv, rows, cols, out.buf, out.nf2_sc_offset);
            if (!st) return st;
            out.is_nf2 = true;
            out.dtype = DType::NVFP4;
            return Status::ok();
        }
        return upload_linear_weight(dev, *tv, rows, cols, quant_bf16, out.buf, out.dtype);
    };

    auto load_f32_w = [&](std::initializer_list<std::string> names, uint32_t rows, uint32_t cols,
                          Weight& out) -> Status {
        const WeightTensor* tv = find_tensor_any(ar, names);
        if (!tv) return Status::not_found("Missing DFlash2 norm/base tensor: " + *names.begin());
        std::vector<float> tmp;
        Status st = convert_tensor_to_f32(*tv, tmp);
        if (!st) return st;
        out.rows = rows;
        out.cols = cols;
        out.dtype = DType::F32;
        return upload_f32_vec(dev, tmp, out.buf);
    };

    Status st = Status::ok();
    if (!(st = load_w({"fc.weight", "model.fc.weight"}, H, n_taps * H, false, use_nf2_fc, df->fc_))) return st;
    if (!(st = load_f32_w({"hidden_norm.weight", "model.hidden_norm.weight"}, 1u, H, df->hidden_norm_))) return st;
    if (!(st = load_f32_w({"norm.weight", "model.norm.weight", "output_norm.weight"}, 1u, H, df->final_norm_))) return st;
    if (!(st = load_w({"candidate_selector.hidden_projection.weight",
                       "model.candidate_selector.hidden_projection.weight"},
                      cfg.selector_rank, H, false, false, df->sel_hidden_proj_))) return st;

    // Keep predecessor/successor codebooks in host RAM (saves ~207 MB VRAM!).
    auto load_codebook = [&](std::initializer_list<std::string> names, std::vector<uint16_t>& dst) -> Status {
        const WeightTensor* tv = find_tensor_any(ar, names);
        if (!tv) return Status::not_found("Missing DFlash2 codebook: " + *names.begin());
        const std::size_t n = static_cast<std::size_t>(cfg.vocab_size) * cfg.selector_rank;
        if (tv->dtype != DType::BF16 || wt_numel(*tv) < n) {
            return Status::invalid_argument("Expected BF16 [vocab, rank] codebook for " + tv->name);
        }
        dst.resize(n);
        std::memcpy(dst.data(), tv->data, n * sizeof(uint16_t));
        return Status::ok();
    };
    if (!(st = load_codebook({"candidate_selector.predecessor_codebook",
                              "model.candidate_selector.predecessor_codebook"},
                             df->pred_codebook_bf16_))) return st;
    if (!(st = load_codebook({"candidate_selector.successor_codebook",
                              "model.candidate_selector.successor_codebook"},
                             df->succ_codebook_bf16_))) return st;

    df->layers_.resize(cfg.num_layers);
    const std::size_t kv_layer_bytes = static_cast<std::size_t>(cfg.sliding_window) * kvd * sizeof(uint16_t);
    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
        auto& ly = df->layers_[l];
        const std::string p0 = "layers." + std::to_string(l) + ".";
        const std::string p1 = "model.layers." + std::to_string(l) + ".";

        if (!(st = load_f32_w({p0 + "input_layernorm.weight", p1 + "input_layernorm.weight"}, 1u, H, ly.attn_norm))) return st;
        if (!(st = load_f32_w({p0 + "post_attention_layernorm.weight", p1 + "post_attention_layernorm.weight"}, 1u, H, ly.ffn_norm))) return st;
        if (!(st = load_f32_w({p0 + "self_attn.q_norm.weight", p1 + "self_attn.q_norm.weight"}, 1u, cfg.head_dim, ly.q_norm))) return st;
        if (!(st = load_f32_w({p0 + "self_attn.k_norm.weight", p1 + "self_attn.k_norm.weight"}, 1u, cfg.head_dim, ly.k_norm))) return st;

        if (!(st = load_w({p0 + "self_attn.q_proj.weight", p1 + "self_attn.q_proj.weight"}, qd, H, false, use_nf2_attn, ly.wq))) return st;
        if (!(st = load_w({p0 + "self_attn.k_proj.weight", p1 + "self_attn.k_proj.weight"}, kvd, H, false, use_nf2_attn, ly.wk))) return st;
        if (!(st = load_w({p0 + "self_attn.v_proj.weight", p1 + "self_attn.v_proj.weight"}, kvd, H, false, use_nf2_attn, ly.wv))) return st;
        if (!(st = load_w({p0 + "self_attn.o_proj.weight", p1 + "self_attn.o_proj.weight"}, H, qd, false, use_nf2_attn, ly.wo))) return st;

        if (!(st = load_w({p0 + "mlp.gate_proj.weight", p1 + "mlp.gate_proj.weight"}, FF, H, false, use_nf2_mlp, ly.ffn_gate))) return st;
        if (!(st = load_w({p0 + "mlp.up_proj.weight", p1 + "mlp.up_proj.weight"}, FF, H, false, use_nf2_mlp, ly.ffn_up))) return st;
        if (!(st = load_w({p0 + "mlp.down_proj.weight", p1 + "mlp.down_proj.weight"}, H, FF, false, use_nf2_mlp, ly.ffn_down))) return st;

        if (!(st = load_w({p0 + "attention_conv.kernel_projection.weight", p1 + "attention_conv.kernel_projection.weight"},
                          cd, H, quant_conv_nvfp4, quant_conv_nvfp4 && use_nf2_fc, ly.attn_conv_proj))) return st;
        if (!(st = load_f32_w({p0 + "attention_conv.base_kernel", p1 + "attention_conv.base_kernel"},
                              2u * cfg.conv_kernel_size, H, ly.attn_conv_base))) return st;
        if (!(st = load_w({p0 + "mlp_conv.kernel_projection.weight", p1 + "mlp_conv.kernel_projection.weight"},
                          cd, H, quant_conv_nvfp4, quant_conv_nvfp4 && use_nf2_fc, ly.ffn_conv_proj))) return st;
        if (!(st = load_f32_w({p0 + "mlp_conv.base_kernel", p1 + "mlp_conv.base_kernel"},
                              2u * cfg.conv_kernel_size, H, ly.ffn_conv_base))) return st;

        auto kb = dev.allocate(kv_layer_bytes, MemDomain::DeviceLocal);
        if (!kb) return kb.status();
        auto vb = dev.allocate(kv_layer_bytes, MemDomain::DeviceLocal);
        if (!vb) return vb.status();
        ly.ctx_k_f16 = std::move(*kb);
        ly.ctx_v_f16 = std::move(*vb);
    }

    // Pre-allocate query scratch for block_size rows.
    const uint32_t B = cfg.block_size;
    const uint32_t S = cfg.draft_steps();
    if (!(st = df->ensure_tap_buffer(B))) return st;
    if (!(st = df->ensure_buf(df->q_x_,      static_cast<std::size_t>(B) * H * sizeof(float)))) return st;
    if (!(st = df->ensure_buf(df->q_h_,      static_cast<std::size_t>(B) * H * sizeof(float)))) return st;
    if (!(st = df->ensure_buf(df->q_h2_,     static_cast<std::size_t>(B) * H * sizeof(float)))) return st;
    if (!(st = df->ensure_buf(df->q_coef_,   static_cast<std::size_t>(B) * cd * sizeof(float)))) return st;
    if (!(st = df->ensure_buf(df->q_q_,      static_cast<std::size_t>(B) * qd * sizeof(float)))) return st;
    if (!(st = df->ensure_buf(df->q_k_,      static_cast<std::size_t>(B) * kvd * sizeof(float)))) return st;
    if (!(st = df->ensure_buf(df->q_v_,      static_cast<std::size_t>(B) * kvd * sizeof(float)))) return st;
    if (!(st = df->ensure_buf(df->q_attn_,   static_cast<std::size_t>(B) * qd * sizeof(float)))) return st;
    if (!(st = df->ensure_buf(df->q_gate_,   static_cast<std::size_t>(B) * FF * sizeof(float)))) return st;
    if (!(st = df->ensure_buf(df->q_up_,     static_cast<std::size_t>(B) * FF * sizeof(float)))) return st;
    if (!(st = df->ensure_buf(df->q_ffn_,    static_cast<std::size_t>(B) * FF * sizeof(float)))) return st;
    const uint32_t S_pad = (S + 15u) & ~15u;
    if (!(st = df->ensure_buf(df->q_sel_h_,  static_cast<std::size_t>(S_pad) * H * sizeof(float)))) return st;
    if (!(st = df->ensure_buf(df->q_hp_,     static_cast<std::size_t>(S) * cfg.selector_rank * sizeof(float)))) return st;
    if (!(st = df->ensure_buf(df->q_cand_ids_,  static_cast<std::size_t>(S) * cfg.selector_top_k * sizeof(int32_t)))) return st;
    if (!(st = df->ensure_buf(df->q_cand_vals_, static_cast<std::size_t>(S) * cfg.selector_top_k * sizeof(float)))) return st;

    df->h_cand_ids_.resize(static_cast<std::size_t>(S) * cfg.selector_top_k);
    df->h_cand_vals_.resize(static_cast<std::size_t>(S) * cfg.selector_top_k);
    df->h_hp_.resize(static_cast<std::size_t>(S) * cfg.selector_rank);

    SI_LOG_INFO("Loaded DFlash2 drafter '%s' on %s: layers=%u H=%u block=%u taps=%u win=%u wmode=%s conv=%s codebooks=CPU(%.1f MiB)",
                path.c_str(), dev.info().id.c_str(), cfg.num_layers, H, B, n_taps, cfg.sliding_window,
                (mode == DFlash2WeightMode::Nf2All ? "NF2_ALL" : (mode == DFlash2WeightMode::Nf2MlpFc ? "NF2_MLP_FC" : (mode == DFlash2WeightMode::Nf2Mlp ? "NF2_MLP" : "NVFP4"))),
                quant_conv_nvfp4 ? "NVFP4" : "F16",
                static_cast<double>((df->pred_codebook_bf16_.size() + df->succ_codebook_bf16_.size()) * 2ull) / (1024.0 * 1024.0));
    return df;
}

Status DFlash2Drafter::ensure_buf(BufferPtr& slot, std::size_t bytes) {
    if (!slot || slot->size_bytes() < bytes) {
        auto b_or = dev_.allocate(bytes, MemDomain::DeviceLocal);
        if (!b_or) return b_or.status();
        slot = std::move(*b_or);
    }
    return Status::ok();
}

Status DFlash2Drafter::ensure_tap_buffer(uint32_t rows) {
    const std::size_t bytes = static_cast<std::size_t>(rows) * cfg_.target_layer_ids.size() * cfg_.hidden_size * sizeof(float);
    return ensure_buf(tap_src_, bytes);
}

void DFlash2Drafter::trim_prefill_scratch() {
    const uint32_t B = cfg_.block_size;
    const std::size_t tap_b = static_cast<std::size_t>(B) * cfg_.target_layer_ids.size() * cfg_.hidden_size * sizeof(float);
    if (tap_src_ && tap_src_->size_bytes() > tap_b * 2ull) tap_src_.reset();
    if (ctx_c_ && ctx_c_->size_bytes() > static_cast<std::size_t>(B) * cfg_.hidden_size * sizeof(float) * 2ull) ctx_c_.reset();
    const std::size_t kv_b = static_cast<std::size_t>(B) * cfg_.num_kv_heads * cfg_.head_dim * sizeof(float);
    if (ctx_k_ && ctx_k_->size_bytes() > kv_b * 2ull) ctx_k_.reset();
    if (ctx_v_ && ctx_v_->size_bytes() > kv_b * 2ull) ctx_v_.reset();
}

Status DFlash2Drafter::run_w_gemm(Stream& s, const Buffer& a, const Weight& w, Buffer& c, uint32_t M) {
    if (w.is_nf2) {
        return dev_.op_gemm_nf2g32(s, a, *w.buf, c, M, w.rows, w.cols, w.nf2_sc_offset, 1.0f);
    }
    return dev_.op_gemm(s, a, *w.buf, c,
                        {.M = M, .N = w.rows, .K = w.cols, .trans_b = true, .b_dtype = w.dtype});
}

Status DFlash2Drafter::run_context_pass(uint32_t n_rows, uint32_t pos_start) {
    if (n_rows == 0u) return Status::ok();
    static const bool prof = []() {
        const char* v = std::getenv("SI_PROFILE_DFLASH");
        return v && v[0] == '1';
    }();
    if (prof) (void)dev_.synchronize();
    const auto t0 = std::chrono::steady_clock::now();

    Stream& s = dev_.default_stream();
    const uint32_t H = cfg_.hidden_size;
    const uint32_t kvd = cfg_.num_kv_heads * cfg_.head_dim;

    Status st = Status::ok();
    if (!(st = ensure_buf(ctx_c_, static_cast<std::size_t>(n_rows) * H * sizeof(float)))) return st;
    if (!(st = ensure_buf(ctx_k_, static_cast<std::size_t>(n_rows) * kvd * sizeof(float)))) return st;
    if (!(st = ensure_buf(ctx_v_, static_cast<std::size_t>(n_rows) * kvd * sizeof(float)))) return st;

    // 1. c = hidden_norm(fc(tap_src))
    if (!(st = run_w_gemm(s, *tap_src_, fc_, *ctx_c_, n_rows))) return st;
    if (!(st = dev_.op_rmsnorm(s, *ctx_c_, *hidden_norm_.buf, *ctx_c_,
                               {.rows = n_rows, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;

    // 2. For each draft layer: k, v = kv_proj(c); k = rope(k_norm(k)); store ring F16 KV.
    for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
        auto& ly = layers_[l];
        bool multi_ok = false;
        if (!ly.wk.is_nf2 && !ly.wv.is_nf2 && ly.wk.dtype == DType::NVFP4 && ly.wv.dtype == DType::NVFP4) {
            const Device::GemmMultiOut mouts[2] = {
                {ly.wk.buf.get(), ctx_k_.get(), kvd, 0u, kvd, ly.wk.dtype, 1.0f, 0.0f},
                {ly.wv.buf.get(), ctx_v_.get(), kvd, 0u, kvd, ly.wv.dtype, 1.0f, 0.0f},
            };
            if (dev_.op_gemm_multi(s, *ctx_c_, mouts, 2u, n_rows, H).is_ok()) multi_ok = true;
        }
        if (!multi_ok) {
            if (!(st = run_w_gemm(s, *ctx_c_, ly.wk, *ctx_k_, n_rows))) return st;
            if (!(st = run_w_gemm(s, *ctx_c_, ly.wv, *ctx_v_, n_rows))) return st;
        }
        if (!(st = dev_.op_rmsnorm(s, *ctx_k_, *ly.k_norm.buf, *ctx_k_,
                                   {.rows = n_rows * cfg_.num_kv_heads, .cols = cfg_.head_dim,
                                    .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
        if (!(st = dev_.op_rope(s, *ctx_k_, *ctx_k_,
                                {.tokens = n_rows, .n_heads = cfg_.num_kv_heads, .head_dim = cfg_.head_dim,
                                 .pos_offset = pos_start, .theta = cfg_.rope_theta,
                                 .neox_style = true, .rope_dim = cfg_.head_dim}))) return st;
        if (!(st = dev_.op_dflash_kv_store(s, *ctx_k_, *ctx_v_, *ly.ctx_k_f16, *ly.ctx_v_f16,
                                           n_rows, kvd, pos_start, cfg_.sliding_window))) return st;
    }

    ctx_end_pos_ = pos_start + n_rows;
    ctx_start_pos_ = (ctx_end_pos_ > cfg_.sliding_window) ? (ctx_end_pos_ - cfg_.sliding_window) : 0u;

    if (prof) {
        (void)dev_.synchronize();
        stats_.context_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return Status::ok();
}

StatusOr<std::vector<int32_t>> DFlash2Drafter::draft_block(int32_t anchor_token,
                                                           uint32_t pos_start,
                                                           const float* block_embeddings_f32,
                                                           const Buffer& target_lm_head,
                                                           DType target_lm_head_dtype,
                                                           Buffer& shared_logits_buf,
                                                           float target_output_multiplier) {
    static const bool prof = []() {
        const char* v = std::getenv("SI_PROFILE_DFLASH");
        return v && v[0] == '1';
    }();
    static const bool use_target_omul = []() {
        const char* v = std::getenv("SI_DFLASH2_USE_TARGET_OMUL");
        return v && v[0] == '1';
    }();

    const auto t0 = std::chrono::steady_clock::now();
    Stream& s = dev_.default_stream();
    const uint32_t B = cfg_.block_size;
    const uint32_t S = cfg_.draft_steps();
    const uint32_t H = cfg_.hidden_size;
    const uint32_t FF = cfg_.intermediate_size;
    const uint32_t qd = cfg_.num_heads * cfg_.head_dim;
    const uint32_t kvd = cfg_.num_kv_heads * cfg_.head_dim;
    const uint32_t cd = cfg_.conv_coef_dim();
    const uint32_t half_cd = cd >> 1u;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

    Status st = Status::ok();
    const std::size_t x_bytes = static_cast<std::size_t>(B) * H * sizeof(float);
    if (!(st = dev_.copy_to_device_async(s, *q_x_, 0, block_embeddings_f32, x_bytes))) return st;

    // Layer 0 initial input RMSNorm: h = rmsnorm(x, layers[0].attn_norm)
    if (!(st = dev_.op_rmsnorm(s, *q_x_, *layers_[0].attn_norm.buf, *q_h_,
                               {.rows = B, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;

    for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
        auto& ly = layers_[l];

        // ---- Attention sublayer with prepare/finish grouped dynamic depthwise conv ----
        if (!(st = run_w_gemm(s, *q_h_, ly.attn_conv_proj, *q_coef_, B))) return st;
        if (!(st = dev_.op_dflash_conv(s, *q_h_, *q_coef_, *ly.attn_conv_base.buf, *q_h2_,
                                       B, H, cd, 0u, 0u,
                                       cfg_.conv_kernel_size, cfg_.conv_group_size, B))) return st;

        bool qkv_multi = false;
        if (!ly.wq.is_nf2 && !ly.wk.is_nf2 && !ly.wv.is_nf2 && ly.wq.dtype == DType::NVFP4 && ly.wk.dtype == DType::NVFP4 && ly.wv.dtype == DType::NVFP4) {
            const Device::GemmMultiOut mouts[3] = {
                {ly.wq.buf.get(), q_q_.get(), qd,  0u, qd,  ly.wq.dtype, 1.0f, 0.0f},
                {ly.wk.buf.get(), q_k_.get(), kvd, 0u, kvd, ly.wk.dtype, 1.0f, 0.0f},
                {ly.wv.buf.get(), q_v_.get(), kvd, 0u, kvd, ly.wv.dtype, 1.0f, 0.0f},
            };
            if (dev_.op_gemm_multi(s, *q_h2_, mouts, 3u, B, H).is_ok()) qkv_multi = true;
        }
        if (!qkv_multi) {
            if (!(st = run_w_gemm(s, *q_h2_, ly.wq, *q_q_, B))) return st;
            if (!(st = run_w_gemm(s, *q_h2_, ly.wk, *q_k_, B))) return st;
            if (!(st = run_w_gemm(s, *q_h2_, ly.wv, *q_v_, B))) return st;
        }

        const QkNormRopeParams qkr_p{
            .tokens = B, .n_q_heads = cfg_.num_heads, .n_kv_heads = cfg_.num_kv_heads,
            .head_dim = cfg_.head_dim, .pos_offset = pos_start, .theta = cfg_.rope_theta,
            .eps = cfg_.rms_norm_eps, .neox_style = true, .add_one = false, .rope_dim = cfg_.head_dim};
        if (!dev_.op_qk_norm_rope(s, *q_q_, *q_k_, ly.q_norm.buf.get(), ly.k_norm.buf.get(), qkr_p).is_ok()) {
            if (!(st = dev_.op_rmsnorm(s, *q_q_, *ly.q_norm.buf, *q_q_,
                                       {.rows = B * cfg_.num_heads, .cols = cfg_.head_dim,
                                        .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
            if (!(st = dev_.op_rmsnorm(s, *q_k_, *ly.k_norm.buf, *q_k_,
                                       {.rows = B * cfg_.num_kv_heads, .cols = cfg_.head_dim,
                                        .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
            if (!(st = dev_.op_rope(s, *q_q_, *q_q_,
                                    {.tokens = B, .n_heads = cfg_.num_heads, .head_dim = cfg_.head_dim,
                                     .pos_offset = pos_start, .theta = cfg_.rope_theta,
                                     .neox_style = true, .rope_dim = cfg_.head_dim}))) return st;
            if (!(st = dev_.op_rope(s, *q_k_, *q_k_,
                                    {.tokens = B, .n_heads = cfg_.num_kv_heads, .head_dim = cfg_.head_dim,
                                     .pos_offset = pos_start, .theta = cfg_.rope_theta,
                                     .neox_style = true, .rope_dim = cfg_.head_dim}))) return st;
        }

        if (!(st = dev_.op_dflash_attn(s, *q_q_, *ly.ctx_k_f16, *ly.ctx_v_f16, *q_k_, *q_v_, *q_attn_,
                                       B, ctx_start_pos_, ctx_end_pos_, pos_start, cfg_.sliding_window,
                                       cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim, attn_scale))) return st;

        if (!(st = run_w_gemm(s, *q_attn_, ly.wo, *q_h_, B))) return st;

        // Fused finish conv + residual add + post_attention_layernorm -> q_h2_ (then swap q_h_/q_h2_ via alias)
        if (!(st = dev_.op_dflash_conv_add_rmsnorm(s, *q_h_, *q_coef_, *ly.attn_conv_base.buf,
                                                   *q_x_, *ly.ffn_norm.buf, *q_h2_,
                                                   B, H, cd, half_cd, cfg_.conv_kernel_size,
                                                   cfg_.conv_kernel_size, cfg_.conv_group_size, B,
                                                   cfg_.rms_norm_eps))) return st;

        // ---- FFN sublayer with prepare/finish grouped dynamic depthwise conv ----
        if (!(st = run_w_gemm(s, *q_h2_, ly.ffn_conv_proj, *q_coef_, B))) return st;
        if (!(st = dev_.op_dflash_conv(s, *q_h2_, *q_coef_, *ly.ffn_conv_base.buf, *q_h_,
                                       B, H, cd, 0u, 0u,
                                       cfg_.conv_kernel_size, cfg_.conv_group_size, B))) return st;

        bool fused_gu_done = false;
        if (ly.ffn_gate.is_nf2 && ly.ffn_up.is_nf2) {
            if (dev_.op_fused_gate_up_silu_nf2g32(s, *q_h_, *ly.ffn_gate.buf, ly.ffn_gate.nf2_sc_offset,
                                                  *ly.ffn_up.buf, ly.ffn_up.nf2_sc_offset,
                                                  *q_ffn_, B, FF, H).is_ok()) {
                fused_gu_done = true;
            }
        }
        if (!fused_gu_done) {
            bool gu_multi = false;
            if (!ly.ffn_gate.is_nf2 && !ly.ffn_up.is_nf2 && ly.ffn_gate.dtype == DType::NVFP4 && ly.ffn_up.dtype == DType::NVFP4) {
                const Device::GemmMultiOut mouts[2] = {
                    {ly.ffn_gate.buf.get(), q_gate_.get(), FF, 0u, FF, ly.ffn_gate.dtype, 1.0f, 0.0f},
                    {ly.ffn_up.buf.get(),   q_up_.get(),   FF, 0u, FF, ly.ffn_up.dtype,   1.0f, 0.0f},
                };
                if (dev_.op_gemm_multi(s, *q_h_, mouts, 2u, B, H).is_ok()) gu_multi = true;
            }
            if (!gu_multi) {
                if (!(st = run_w_gemm(s, *q_h_, ly.ffn_gate, *q_gate_, B))) return st;
                if (!(st = run_w_gemm(s, *q_h_, ly.ffn_up, *q_up_, B))) return st;
            }
            if (!(st = dev_.op_silu_mul(s, *q_gate_, *q_up_, *q_ffn_, {.count = B * FF, .gelu = false}))) return st;
        }
        if (!(st = run_w_gemm(s, *q_ffn_, ly.ffn_down, *q_h2_, B))) return st;

        const Buffer& next_norm = (l + 1u < cfg_.num_layers) ? *layers_[l + 1u].attn_norm.buf : *final_norm_.buf;
        if (!(st = dev_.op_dflash_conv_add_rmsnorm(s, *q_h2_, *q_coef_, *ly.ffn_conv_base.buf,
                                                   *q_x_, next_norm, *q_h_,
                                                   B, H, cd, half_cd, cfg_.conv_kernel_size,
                                                   cfg_.conv_kernel_size, cfg_.conv_group_size, B,
                                                   cfg_.rms_norm_eps))) return st;
    }

    auto t1 = t0;
    if (prof) {
        (void)dev_.synchronize();
        t1 = std::chrono::steady_clock::now();
        stats_.query_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // Gather rows 1..block_size-1 (`S` predicting mask rows) into q_sel_h_.
    const std::size_t row_bytes = static_cast<std::size_t>(H) * sizeof(float);
    if (!(st = dev_.copy_buffer(s, *q_h_, row_bytes, *q_sel_h_, 0u, static_cast<std::size_t>(S) * row_bytes))) {
        // Fallback if backend lacks async copy_buffer
        std::vector<float> tmp(static_cast<std::size_t>(S) * H);
        if (!(st = dev_.copy_from_device(tmp.data(), *q_h_, row_bytes, static_cast<std::size_t>(S) * row_bytes))) return st;
        if (!(st = dev_.copy_to_device(*q_sel_h_, 0u, tmp.data(), static_cast<std::size_t>(S) * row_bytes))) return st;
    }

    // Project sel_h -> draft logits using the target's VRAM NVFP4 lm_head (0 extra VRAM, exact scores!).
    // Pad M=15 -> M_pad=16 when shared_logits_buf has room so Blackwell cuBLASLt FP4 TC hits the exact
    // cached M=16 verify plan with ZERO nvfp4_c_pad_ allocation and ZERO 15.7 MiB k_copy_unpad_f32!
    const float head_alpha = use_target_omul ? target_output_multiplier : cfg_.output_multiplier;
    const uint32_t S_pad = (S + 15u) & ~15u;
    const bool can_pad_m = (S_pad > S) &&
                           (q_sel_h_->size_bytes() >= static_cast<std::size_t>(S_pad) * row_bytes) &&
                           (shared_logits_buf.size_bytes() >= static_cast<std::size_t>(S_pad) * cfg_.vocab_size * sizeof(float));
    if (can_pad_m) {
        if (!(st = dev_.fill_zero(s, *q_sel_h_, static_cast<std::size_t>(S) * row_bytes,
                                  static_cast<std::size_t>(S_pad - S) * row_bytes))) return st;
    }
    if (!(st = dev_.op_gemm(s, *q_sel_h_, target_lm_head, shared_logits_buf,
                            {.M = can_pad_m ? S_pad : S, .N = cfg_.vocab_size, .K = H, .trans_b = true,
                             .alpha = head_alpha, .b_dtype = target_lm_head_dtype}))) return st;

    // Exact per-row Top-K (K=16) + selector hidden_projection [S, 256].
    if (!(st = dev_.op_row_topk(s, shared_logits_buf, *q_cand_ids_, *q_cand_vals_,
                                S, cfg_.vocab_size, cfg_.selector_top_k))) return st;
    if (!(st = dev_.op_gemm(s, *q_sel_h_, *sel_hidden_proj_.buf, *q_hp_,
                            {.M = S, .N = cfg_.selector_rank, .K = H, .trans_b = true,
                             .b_dtype = sel_hidden_proj_.dtype}))) return st;

    auto t2 = t1;
    if (prof) {
        (void)dev_.synchronize();
        t2 = std::chrono::steady_clock::now();
        stats_.head_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
    }

    // Copy tiny candidate/hp outputs (~9.5 KB total) to host and run CPU bilinear greedy walk (<20 us).
    if (!(st = dev_.copy_from_device(h_cand_ids_.data(), *q_cand_ids_, 0u,
                                     h_cand_ids_.size() * sizeof(int32_t)))) return st;
    if (!(st = dev_.copy_from_device(h_cand_vals_.data(), *q_cand_vals_, 0u,
                                     h_cand_vals_.size() * sizeof(float)))) return st;
    if (!(st = dev_.copy_from_device(h_hp_.data(), *q_hp_, 0u,
                                     h_hp_.size() * sizeof(float)))) return st;

    std::vector<int32_t> proposed(S, 0);
    dflash2_select_cpu(h_cand_ids_.data(), h_cand_vals_.data(), h_hp_.data(),
                       anchor_token,
                       pred_codebook_bf16_.data(), succ_codebook_bf16_.data(),
                       proposed.data(),
                       S, cfg_.selector_top_k, cfg_.selector_rank, cfg_.vocab_size);

    if (prof) {
        const auto t3 = std::chrono::steady_clock::now();
        stats_.select_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }
    return proposed;
}

} // namespace si
