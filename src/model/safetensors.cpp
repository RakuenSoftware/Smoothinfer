#include "model/safetensors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "core/json.h"
#include "core/log.h"
#include "core/thread_pool.h"
#include "model/gguf.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

namespace fs = std::filesystem;

using RawStTensor = RawHfTensor;

StatusOr<std::string> read_text_file(const fs::path& p) {
    std::ifstream f(p);
    if (!f) return Status::io_error("Cannot read file: " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

bool try_native_safetensors_dtype(const std::string& s, DType& out) noexcept {
    if (s == "F32")   { out = DType::F32; return true; }
    if (s == "F16")   { out = DType::F16; return true; }
    if (s == "BF16")  { out = DType::BF16; return true; }
    if (s == "I8")    { out = DType::I8; return true; }
    if (s == "I32")   { out = DType::I32; return true; }
    if (s == "F8_E4M3" || s == "FP8_E4M3" || s == "F8_E4M3FN" || s == "FP8_E4M3FN") { out = DType::FP8_E4M3; return true; }
    return false;
}

bool is_known_raw_safetensors_dtype(const std::string& s) noexcept {
    DType tmp = DType::F32;
    if (try_native_safetensors_dtype(s, tmp)) return true;
    return s == "U8" || s == "I16" || s == "U16" || s == "U32" || s == "I64" ||
           s == "U64" || s == "F64" || s == "BOOL" ||
           s == "F8_E5M2" || s == "FP8_E5M2" || s == "F8_E5M2FN" || s == "FP8_E5M2FN" ||
           s == "F8_E4M3FNUZ" || s == "FP8_E4M3FNUZ" || s == "F8_E5M2FNUZ" || s == "FP8_E5M2FNUZ" ||
           s == "F8_E8M0" || s == "FP8_E8M0" || s == "UE8M0";
}

Status parse_safetensors_file_raw(const MmapFile& mm,
                                  std::unordered_map<std::string, RawStTensor>& raw_out) {
    if (mm.size() < 8) {
        return Status::invalid_argument("Truncated safetensors file: " + mm.path());
    }
    uint64_t header_len = 0;
    std::memcpy(&header_len, mm.data(), sizeof(uint64_t));
    if (header_len > mm.size() - 8u) {
        return Status::invalid_argument("Safetensors header_len exceeds file size: " + mm.path());
    }

    const std::string_view header_sv(reinterpret_cast<const char*>(mm.data() + 8),
                                     static_cast<std::size_t>(header_len));
    auto json_or = parse_json(header_sv);
    if (!json_or) return json_or.status();
    if (!json_or->is_object()) {
        return Status::invalid_argument("Safetensors header is not a JSON object");
    }

    const std::size_t data_base = 8 + static_cast<std::size_t>(header_len);

    for (const auto& [name, val] : json_or->as_object()) {
        if (name == "__metadata__") continue;
        if (!val.is_object()) continue;

        const auto* dt_v = val.find("dtype");
        const auto* shape_v = val.find("shape");
        const auto* offsets_v = val.find("data_offsets");
        if (!dt_v || !shape_v || !offsets_v || !offsets_v->is_array() ||
            offsets_v->as_array().size() != 2) {
            return Status::invalid_argument("Malformed safetensors entry: " + name);
        }

        const std::string& raw_dt = dt_v->as_string();
        if (!is_known_raw_safetensors_dtype(raw_dt)) {
            return Status::unimplemented("Unsupported safetensors dtype: " + raw_dt);
        }

        const int64_t begin_i = offsets_v->as_array()[0].as_int();
        const int64_t end_i = offsets_v->as_array()[1].as_int();
        if (begin_i < 0 || end_i < begin_i ||
            static_cast<uint64_t>(end_i) > mm.size() - data_base) {
            return Status::invalid_argument("Safetensors data_offsets out of bounds for " + name);
        }
        const uint64_t begin = static_cast<uint64_t>(begin_i);
        const uint64_t end = static_cast<uint64_t>(end_i);

        RawStTensor rt;
        rt.name = name;
        rt.raw_dtype = raw_dt;
        for (const auto& dv : shape_v->as_array()) {
            const int64_t d = dv.as_int();
            if (d < 0) {
                return Status::invalid_argument("Negative safetensors shape dimension for " + name);
            }
            rt.shape.push_back(d);
        }
        rt.data = mm.data() + data_base + begin;
        rt.nbytes = static_cast<std::size_t>(end - begin);
        raw_out.emplace(rt.name, std::move(rt));
    }
    return Status::ok();
}

template <typename T>
inline T read_unaligned(const void* base, std::size_t idx) noexcept {
    T val{};
    std::memcpy(&val, static_cast<const uint8_t*>(base) + idx * sizeof(T), sizeof(T));
    return val;
}

float read_raw_scalar_f32(const RawStTensor& rt, std::size_t idx) noexcept {
    if (rt.raw_dtype == "F32")  return read_unaligned<float>(rt.data, idx);
    if (rt.raw_dtype == "F16")  return f16_to_f32(read_unaligned<uint16_t>(rt.data, idx));
    if (rt.raw_dtype == "BF16") return bf16_to_f32(read_unaligned<uint16_t>(rt.data, idx));
    if (rt.raw_dtype == "F64")  return static_cast<float>(read_unaligned<double>(rt.data, idx));
    if (rt.raw_dtype == "F8_E4M3" || rt.raw_dtype == "FP8_E4M3" ||
        rt.raw_dtype == "F8_E4M3FN" || rt.raw_dtype == "FP8_E4M3FN") {
        return fp8_e4m3_to_f32(static_cast<const uint8_t*>(rt.data)[idx]);
    }
    if (rt.raw_dtype == "F8_E5M2" || rt.raw_dtype == "FP8_E5M2" ||
        rt.raw_dtype == "F8_E5M2FN" || rt.raw_dtype == "FP8_E5M2FN") {
        return fp8_e5m2_to_f32(static_cast<const uint8_t*>(rt.data)[idx]);
    }
    if (rt.raw_dtype == "F8_E4M3FNUZ" || rt.raw_dtype == "FP8_E4M3FNUZ") {
        return fp8_e4m3fnuz_to_f32(static_cast<const uint8_t*>(rt.data)[idx]);
    }
    if (rt.raw_dtype == "F8_E5M2FNUZ" || rt.raw_dtype == "FP8_E5M2FNUZ") {
        return fp8_e5m2fnuz_to_f32(static_cast<const uint8_t*>(rt.data)[idx]);
    }
    if (rt.raw_dtype == "I8")   return static_cast<float>(static_cast<const int8_t*>(rt.data)[idx]);
    if (rt.raw_dtype == "U8")   return static_cast<float>(static_cast<const uint8_t*>(rt.data)[idx]);
    if (rt.raw_dtype == "I16")  return static_cast<float>(read_unaligned<int16_t>(rt.data, idx));
    if (rt.raw_dtype == "U16")  return static_cast<float>(read_unaligned<uint16_t>(rt.data, idx));
    if (rt.raw_dtype == "I32")  return static_cast<float>(read_unaligned<int32_t>(rt.data, idx));
    if (rt.raw_dtype == "U32")  return static_cast<float>(read_unaligned<uint32_t>(rt.data, idx));
    if (rt.raw_dtype == "I64")  return static_cast<float>(read_unaligned<int64_t>(rt.data, idx));
    if (rt.raw_dtype == "U64")  return static_cast<float>(read_unaligned<uint64_t>(rt.data, idx));
    if (rt.raw_dtype == "BOOL") return static_cast<const uint8_t*>(rt.data)[idx] ? 1.0f : 0.0f;
    return 0.0f;
}

bool is_auxiliary_quant_tensor(const std::string& name) noexcept {
    if (name.ends_with(".q_l2_clip.scale") || name.ends_with(".rel_l2_clip.scale")) return false;
    return name.ends_with(".weight_scale") ||
           name.ends_with(".weight_scale_inv") ||
           name.ends_with(".weight_scale_2") ||
           name.ends_with(".weight_global_scale") ||
           name.ends_with(".weight_zero_point") ||
           name.ends_with(".weight_shape") ||
           name.ends_with(".input_scale") ||
           name.ends_with(".input_global_scale") ||
           name.ends_with(".activation_scale") ||
           name.ends_with(".k_scale") ||
           name.ends_with(".v_scale") ||
           name.ends_with(".kv_scale") ||
           name.ends_with("_scales") ||
           name.ends_with(".scales") ||
           name.ends_with(".qzeros") ||
           name.ends_with(".g_idx") ||
           name.ends_with(".biases") ||
           name.ends_with(".suh") ||
           name.ends_with(".svh") ||
           name.ends_with(".mul1") ||
           name.ends_with(".signs") ||
           name.ends_with(".absmax") ||
           name.ends_with(".SCB") ||
           name.ends_with(".quant_map") ||
           name.ends_with(".nested_absmax") ||
           name.ends_with(".nested_quant_map") ||
           name.ends_with(".scale") ||
           name.ends_with(".zero") ||
           name.ends_with(".meta") ||
           name.ends_with(".q_invperm") ||
           name.ends_with(".q_scale") ||
           name.ends_with(".q_scale_max") ||
           name.ends_with(".q_groups") ||
           name.ends_with("._scale") ||
           name.ends_with("._shift") ||
           name.find(".quant_state.") != std::string::npos;
}

// ===========================================================================
// EXL3 (ExLlamaV3 trellis + mul1 codebook + Sylvester-Hadamard 128/256)
// ===========================================================================
constexpr uint32_t kExl3Mul1Mult = 0x83DCD12Du;

float exl3_mul1_value(uint16_t state) noexcept {
    static const double kInv  = static_cast<double>(f16_to_f32(0x1EEEu));
    static const double kBias = static_cast<double>(f16_to_f32(0xC931u));
    const uint32_t x = static_cast<uint32_t>(static_cast<uint64_t>(state) * kExl3Mul1Mult);
    const uint32_t bsum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    const double val = (1024.0 + static_cast<double>(bsum)) * kInv + kBias;
    return f16_to_f32(f32_to_f16(static_cast<float>(val)));
}

bool exl3_k2_valid(uint32_t k2) noexcept {
    return (k2 >= 2u && k2 <= 16u && (k2 % 2u == 0u)) || k2 == 3u || k2 == 5u || k2 == 7u;
}

void fwht_norm_double(double* x, uint32_t n) noexcept {
    for (uint32_t len = 1; len < n; len <<= 1) {
        for (uint32_t i = 0; i < n; i += (len << 1)) {
            for (uint32_t j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

std::array<uint16_t, 256> make_exl3_perm() noexcept {
    std::array<uint16_t, 256> perm{};
    static constexpr uint32_t dr[8] = {0, 1, 8, 9, 0, 1, 8, 9};
    static constexpr uint32_t dc[8] = {0, 0, 0, 0, 8, 8, 8, 8};
    for (uint32_t t = 0; t < 32; ++t) {
        const uint32_t r0 = (t % 4u) * 2u;
        const uint32_t c0 = t / 4u;
        for (uint32_t j = 0; j < 8; ++j) {
            perm[t * 8u + j] = static_cast<uint16_t>((r0 + dr[j]) * 16u + (c0 + dc[j]));
        }
    }
    return perm;
}

// ===========================================================================
// BitsAndBytes NF4 & FP4 lookup tables
// ===========================================================================
static constexpr std::array<float, 16> kBnbNf4Lut = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
     0.0f,
     0.07958029955625534f,
     0.16093020141124725f,
     0.24611230194568634f,
     0.33791524171829224f,
     0.44070982933044434f,
     0.5626170039176941f,
     0.7229568362236023f,
     1.0f,
};

static constexpr std::array<float, 16> kBnbFp4Lut = {
     0.0f,
     0.005208333333333333f,
     0.6666666666666666f,
     1.0f,
     0.3333333333333333f,
     0.5f,
     0.16666666666666666f,
     0.25f,
     0.0f,
    -0.005208333333333333f,
    -0.6666666666666666f,
    -1.0f,
    -0.3333333333333333f,
    -0.5f,
    -0.16666666666666666f,
    -0.25f,
};


// Materializes raw safetensors into ModelArchive::tensors, handling ALL major HuggingFace & vLLM
// quantization layouts:
//   - MXFP4 (OpenAI gpt-oss *_blocks/*_scales, vLLM compressed-tensors mxfp4-pack-quantized, AMD Quark mxfp4)
//     -> ZERO-LOSS native repack into Smoothinfer DType::MXFP4!
//   - NVFP4 (vLLM compressed-tensors nvfp4-pack-quantized + NVIDIA ModelOpt nvfp4/fp4) -> F16
//   - vLLM compressed-tensors pack-quantized (W4A16 / W8A16) -> Q4_K / F16
//   - vLLM compressed-tensors int-quantized (W8A8 / SmoothQuant) -> F16
//   - vLLM / DeepSeek / ModelOpt FP8 (E4M3 & E5M2, blockwise weight_scale_inv & per-tensor/per-channel/blockwise weight_scale) -> F16
//   - AWQ & GPTQ INT4 (I32 / U32 qweight + scales + optional qzeros / g_idx) -> Q4_K / F16
//   - EXL3 (ExLlamaV3 trellis + suh + svh + mul1 / trellis + signs embeddings) -> F16
//   - BitsAndBytes NF4 / FP4 (with optional double-quant nested_absmax) & LLM.int8 (SCB) -> F16
//   - MLX quantized safetensors (U32 weight + scales + biases, 4-bit / 8-bit) -> F16
//   - Standard F32 / F16 / BF16 / FP8_E4M3 / I8 / I32 -> zero-copy mmap!
} // namespace

Status materialize_hf_raw_tensors(const std::unordered_map<std::string, RawHfTensor>& raw,
                                  ModelArchive& archive) {
    const auto& cfg = archive.config;
    std::unordered_set<std::string> consumed;
    auto find_raw = [&](const std::string& name) -> const RawStTensor* {
        auto it = raw.find(name);
        return it == raw.end() ? nullptr : &it->second;
    };

    auto push_owned = [&](const std::string& out_name, DType dt,
                          std::vector<int64_t> shape, std::vector<uint8_t>&& buf,
                          float tensor_scale = 1.0f) {
        auto sp = std::make_shared<std::vector<uint8_t>>(std::move(buf));
        archive.owned_buffers.push_back(sp);
        WeightTensor wt;
        wt.name = out_name;
        wt.dtype = dt;
        wt.shape = std::move(shape);
        wt.data = sp->data();
        wt.nbytes = sp->size();
        wt.tensor_scale = tensor_scale;
        archive.tensors[out_name] = std::move(wt);
    };

    std::size_t n_mxfp4 = 0, n_nvfp4 = 0, n_ct_pack = 0, n_w8a8 = 0, n_fp8 = 0,
                n_awq_gptq = 0, n_mlx = 0, n_exl3 = 0, n_bnb = 0;

    // ------------------------------------------------------------------
    // 1. OpenAI / HF MXFP4: <base>_blocks (U8) + <base>_scales (U8 E8M0)
    //    Shapes: blocks [..., K/32, 16] or [..., K/2]; scales [..., K/32]
    // ------------------------------------------------------------------
    for (const auto& [name, blk_t] : raw) {
        if (blk_t.raw_dtype != "U8" || !name.ends_with("_blocks")) continue;
        const std::string base = name.substr(0, name.size() - std::strlen("_blocks"));
        const RawStTensor* sc_t = find_raw(base + "_scales");
        const bool sc_is_e8m0 = (sc_t && (sc_t->raw_dtype == "U8" || sc_t->raw_dtype == "F8_E8M0" || sc_t->raw_dtype == "FP8_E8M0"));
        if (!sc_is_e8m0 || sc_t->shape.empty()) continue;

        const uint32_t nb_per_row = static_cast<uint32_t>(sc_t->shape.back());
        const uint32_t K = nb_per_row * 32u;
        std::size_t rows = 1;
        std::vector<int64_t> out_shape;
        for (std::size_t i = 0; i + 1 < sc_t->shape.size(); ++i) {
            rows *= static_cast<std::size_t>(sc_t->shape[i]);
            out_shape.push_back(sc_t->shape[i]);
        }
        out_shape.push_back(static_cast<int64_t>(K));
        if (K == 0 || blk_t.nbytes != rows * (K / 2u) || sc_t->nbytes != rows * nb_per_row) continue;

        const std::size_t row_bytes = dtype_nbytes(DType::MXFP4, K);
        std::vector<uint8_t> mx_buf(rows * row_bytes);
        const auto* blk_ptr = static_cast<const uint8_t*>(blk_t.data);
        const auto* sc_ptr  = static_cast<const uint8_t*>(sc_t->data);
        for (std::size_t r = 0; r < rows; ++r) {
            repack_mxfp4_interleaved_to_ggml(blk_ptr + r * (K / 2u),
                                             sc_ptr + r * nb_per_row,
                                             mx_buf.data() + r * row_bytes, K);
        }
        push_owned(base, DType::MXFP4, std::move(out_shape), std::move(mx_buf));
        consumed.insert(name);
        consumed.insert(base + "_scales");
        ++n_mxfp4;
    }

    // ------------------------------------------------------------------
    // 2. EXL3 (ExLlamaV3):
    //    - Linear: <prefix>.trellis (I16/U16 [K/16, N/16, words]) + suh [K] + svh [N] + mul1 (0x83DCD12D)
    //    - Token embedding: <prefix>.trellis (I16/U16 [rows, groups*(1+16*K)]) + signs [groups, 256]
    // ------------------------------------------------------------------
    for (const auto& [name, tr] : raw) {
        if (consumed.count(name)) continue;
        if ((tr.raw_dtype != "I16" && tr.raw_dtype != "U16") || !name.ends_with(".trellis")) continue;
        const std::string prefix = name.substr(0, name.size() - std::strlen(".trellis"));

        const RawStTensor* mul1 = find_raw(prefix + ".mul1");
        if (mul1 && (mul1->raw_dtype == "I32" || mul1->raw_dtype == "U32") && mul1->numel() >= 1) {
            const uint32_t magic = read_unaligned<uint32_t>(mul1->data, 0);
            if (magic != kExl3Mul1Mult) {
                return Status::unimplemented("Unsupported EXL3 codebook magic (expected mul1 0x83DCD12D) for " + name);
            }
        }

        const RawStTensor* suh = find_raw(prefix + ".suh");
        const RawStTensor* svh = find_raw(prefix + ".svh");
        if (tr.shape.size() == 3 && suh && svh) {
            const uint32_t kt = static_cast<uint32_t>(tr.shape[0]);
            const uint32_t nt = static_cast<uint32_t>(tr.shape[1]);
            const uint32_t words = static_cast<uint32_t>(tr.shape[2]);
            if (kt == 0 || nt == 0 || (words % 8u) != 0) continue;
            const uint32_t k2 = words / 8u;
            if (!exl3_k2_valid(k2)) continue;
            const uint32_t K = kt * 16u;
            const uint32_t N = nt * 16u;
            if ((K % 128u) != 0 || (N % 128u) != 0 || suh->numel() != K || svh->numel() != N) continue;

            std::vector<float> suh_f32(K), svh_f32(N);
            for (uint32_t k = 0; k < K; ++k) suh_f32[k] = read_raw_scalar_f32(*suh, k);
            for (uint32_t n = 0; n < N; ++n) svh_f32[n] = read_raw_scalar_f32(*svh, n);
            std::vector<uint8_t> f16_buf(static_cast<std::size_t>(N) * K * sizeof(uint16_t));
            Status dec_st = decode_exl3_trellis_f16(
                static_cast<const uint8_t*>(tr.data),
                suh_f32.data(), svh_f32.data(),
                K, N, k2, /*output_major_tiles=*/false,
                reinterpret_cast<uint16_t*>(f16_buf.data()));
            if (!dec_st) return dec_st;

            push_owned(prefix + ".weight", DType::F16, {static_cast<int64_t>(N), static_cast<int64_t>(K)}, std::move(f16_buf));
            consumed.insert(name);
            consumed.insert(prefix + ".suh");
            consumed.insert(prefix + ".svh");
            if (mul1) consumed.insert(prefix + ".mul1");
            ++n_exl3;
            continue;
        }

        // EXL3 token embedding table: trellis [rows, groups*(1+16*K)] + signs [groups, 256]
        const RawStTensor* signs = find_raw(prefix + ".signs");
        if (tr.shape.size() == 2 && signs && signs->shape.size() == 2 && signs->shape[1] == 256) {
            const uint32_t rows = static_cast<uint32_t>(tr.shape[0]);
            const uint32_t words = static_cast<uint32_t>(tr.shape[1]);
            const uint32_t groups = static_cast<uint32_t>(signs->shape[0]);
            if (rows == 0 || groups == 0 || (words % groups) != 0) continue;
            const uint32_t per = words / groups;
            if (per <= 1u || ((per - 1u) % 16u) != 0) continue;
            const uint32_t k_bits = (per - 1u) / 16u;
            if (k_bits < 1u || k_bits > 8u) continue;

            const uint32_t dim = groups * 256u;
            const uint32_t sw = 16u * k_bits;
            const uint32_t sym_mask = (1u << k_bits) - 1u;
            const uint32_t n_hist = (15u + k_bits) / k_bits;

            std::vector<uint8_t> f16_buf(static_cast<std::size_t>(rows) * dim * sizeof(uint16_t));
            auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
            std::array<uint32_t, 256> syms{};
            std::array<double, 256> ring{};

            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t g = 0; g < groups; ++g) {
                    const std::size_t base_u16 = (static_cast<std::size_t>(r) * groups + g) * per;
                    const double scale = static_cast<double>(f16_to_f32(read_unaligned<uint16_t>(tr.data, base_u16)));
                    for (uint32_t i = 0; i < 256u; ++i) {
                        const uint32_t bit = i * k_bits;
                        const uint32_t wi = bit >> 4;
                        const uint32_t w0 = read_unaligned<uint16_t>(tr.data, base_u16 + 1u + wi);
                        const uint32_t w1 = read_unaligned<uint16_t>(tr.data, base_u16 + 1u + ((wi + 1u) % sw));
                        const uint32_t win = w0 | (w1 << 16);
                        syms[i] = (win >> (bit & 15u)) & sym_mask;
                    }
                    for (uint32_t i = 0; i < 256u; ++i) {
                        uint32_t st = 0;
                        for (uint32_t j = 0; j < n_hist; ++j) {
                            st |= syms[(i + 256u - j) & 255u] << (j * k_bits);
                        }
                        ring[i] = static_cast<double>(exl3_mul1_value(static_cast<uint16_t>(st & 0xFFFFu))) * scale;
                    }
                    fwht_norm_double(ring.data(), 256u);
                    for (uint32_t i = 0; i < 256u; ++i) {
                        const double sg = static_cast<double>(read_raw_scalar_f32(*signs, static_cast<std::size_t>(g) * 256u + i));
                        dst16[static_cast<std::size_t>(r) * dim + g * 256u + i] =
                            f32_to_f16(static_cast<float>(ring[i] * sg));
                    }
                }
            }
            push_owned(prefix + ".weight", DType::F16, {static_cast<int64_t>(rows), static_cast<int64_t>(dim)}, std::move(f16_buf));
            consumed.insert(name);
            consumed.insert(prefix + ".signs");
            if (mul1) consumed.insert(prefix + ".mul1");
            ++n_exl3;
        }
    }


    // ------------------------------------------------------------------
    // 2b. EXL2 (ExLlamaV2 mixed-bitrate): <prefix>.q_weight (I32 [qrows, N])
    //     + q_invperm [K] + q_groups (I16 [2*G]) + q_scale (I32 [G, N/8]) + q_scale_max (F16 [G])
    // ------------------------------------------------------------------
    std::size_t n_exl2 = 0;
    for (const auto& [name, qw] : raw) {
        if (consumed.count(name)) continue;
        if ((qw.raw_dtype != "I32" && qw.raw_dtype != "U32") || !name.ends_with(".q_weight") || qw.shape.size() != 2) continue;
        const std::string prefix = name.substr(0, name.size() - std::strlen(".q_weight"));
        const RawStTensor* qinv = find_raw(prefix + ".q_invperm");
        const RawStTensor* qgrp = find_raw(prefix + ".q_groups");
        const RawStTensor* qsc  = find_raw(prefix + ".q_scale");
        const RawStTensor* qsm  = find_raw(prefix + ".q_scale_max");
        if (!qinv || !qgrp || !qsc || !qsm || qsc->shape.size() != 2) continue;

        const uint32_t total_qrows = static_cast<uint32_t>(qw.shape[0]);
        const uint32_t N = static_cast<uint32_t>(qw.shape[1]);
        const uint32_t K = static_cast<uint32_t>(qinv->numel());
        const uint32_t G = static_cast<uint32_t>(qsm->numel());
        const uint32_t sc_cols = static_cast<uint32_t>(qsc->shape[1]);
        if (N == 0 || K == 0 || G == 0 || qgrp->numel() < static_cast<std::size_t>(2u * G) || sc_cols == 0) continue;

        std::vector<float> perm_mat(static_cast<std::size_t>(K) * N, 0.0f);
        uint32_t cur_k = 0;
        for (uint32_t g = 0; g < G && cur_k < K; ++g) {
            const uint32_t bits = static_cast<uint32_t>(read_raw_scalar_f32(*qgrp, 2u * g));
            const uint32_t qr_start = static_cast<uint32_t>(read_raw_scalar_f32(*qgrp, 2u * g + 1u));
            const uint32_t qr_end = (g + 1u < G)
                ? static_cast<uint32_t>(read_raw_scalar_f32(*qgrp, 2u * (g + 1u) + 1u))
                : total_qrows;
            if (bits < 2u || bits > 8u || qr_end < qr_start || qr_end > total_qrows) break;
            const uint32_t qrows = qr_end - qr_start;
            const uint32_t g_rows = std::min<uint32_t>(K - cur_k, (qrows * 32u) / bits);
            const uint32_t mask = (1u << bits) - 1u;
            const float qzero = static_cast<float>(1u << (bits - 1u));
            const float smax = read_raw_scalar_f32(*qsm, g) * (1.0f / 256.0f);

            for (uint32_t n = 0; n < N; ++n) {
                const uint32_t sw = read_unaligned<uint32_t>(qsc->data, static_cast<std::size_t>(g) * sc_cols + (n >> 3));
                const uint32_t qsv = ((sw >> ((n & 7u) * 4u)) & 0x0Fu) + 1u;
                const float scale = static_cast<float>(qsv * qsv) * smax;
                for (uint32_t r = 0; r < g_rows; ++r) {
                    const uint32_t bit_pos = r * bits;
                    const uint32_t w_off = bit_pos / 32u;
                    const uint32_t b_off = bit_pos % 32u;
                    const uint32_t w0 = read_unaligned<uint32_t>(qw.data, static_cast<std::size_t>(qr_start + w_off) * N + n);
                    uint32_t q = (w0 >> b_off) & mask;
                    if (b_off + bits > 32u && (qr_start + w_off + 1u) < qr_end) {
                        const uint32_t w1 = read_unaligned<uint32_t>(qw.data, static_cast<std::size_t>(qr_start + w_off + 1u) * N + n);
                        q |= (w1 << (32u - b_off)) & mask;
                    }
                    perm_mat[static_cast<std::size_t>(cur_k + r) * N + n] = (static_cast<float>(q) - qzero) * scale;
                }
            }
            cur_k += g_rows;
        }

        // Apply q_invperm and transpose [K, N] -> Smoothinfer [N, K] F16
        std::vector<uint8_t> f16_buf(static_cast<std::size_t>(N) * K * sizeof(uint16_t));
        auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t src_k = std::min<uint32_t>(static_cast<uint32_t>(read_raw_scalar_f32(*qinv, k)), K - 1u);
            for (uint32_t n = 0; n < N; ++n) {
                dst16[static_cast<std::size_t>(n) * K + k] =
                    f32_to_f16(perm_mat[static_cast<std::size_t>(src_k) * N + n]);
            }
        }
        push_owned(prefix + ".weight", DType::F16, {static_cast<int64_t>(N), static_cast<int64_t>(K)}, std::move(f16_buf));
        consumed.insert(name);
        consumed.insert(prefix + ".q_invperm");
        consumed.insert(prefix + ".q_groups");
        consumed.insert(prefix + ".q_scale");
        consumed.insert(prefix + ".q_scale_max");
        ++n_exl2;
    }

    // ------------------------------------------------------------------
    // 3. BitsAndBytes NF4 / FP4 & LLM.int8():
    //    - NF4/FP4: <prefix>.weight (U8) + <prefix>.weight.absmax
    //               + <prefix>.weight.quant_state.bitsandbytes__{nf4,fp4}
    //               + optional nested_absmax / nested_quant_map / quant_map
    //    - LLM.int8: <prefix>.weight (I8) + <prefix>.SCB (F32/F16)
    // ------------------------------------------------------------------
    for (const auto& [name, wt] : raw) {
        if (consumed.count(name)) continue;
        if (!name.ends_with(".weight")) continue;

        // 3a. BnB NF4 / FP4
        if (wt.raw_dtype == "U8") {
            const RawStTensor* absmax = find_raw(name + ".absmax");
            const RawStTensor* qs_nf4 = find_raw(name + ".quant_state.bitsandbytes__nf4");
            const RawStTensor* qs_fp4 = find_raw(name + ".quant_state.bitsandbytes__fp4");
            const RawStTensor* qs = qs_nf4 ? qs_nf4 : qs_fp4;
            if (absmax && qs && qs->nbytes > 0) {
                const std::string_view qs_sv(reinterpret_cast<const char*>(qs->data), qs->nbytes);
                auto qj = parse_json(qs_sv);
                if (!qj || !qj->is_object()) continue;

                std::vector<int64_t> out_shape;
                if (const auto* sh = qj->find("shape"); sh && sh->is_array()) {
                    for (const auto& dv : sh->as_array()) out_shape.push_back(dv.as_int());
                }
                if (out_shape.size() != 2) continue;
                const uint64_t N = static_cast<uint64_t>(out_shape[0]);
                const uint64_t K = static_cast<uint64_t>(out_shape[1]);
                const uint64_t numel = N * K;
                if (numel == 0 || (numel % 2u) != 0 || wt.nbytes != numel / 2u) continue;

                uint32_t blocksize = 64u;
                if (const auto* bs = qj->find("blocksize"); bs && bs->is_number() && bs->as_int() > 0) {
                    blocksize = static_cast<uint32_t>(bs->as_int());
                }
                uint32_t nested_blocksize = 256u;
                if (const auto* nbs = qj->find("nested_blocksize"); nbs && nbs->is_number() && nbs->as_int() > 0) {
                    nested_blocksize = static_cast<uint32_t>(nbs->as_int());
                }
                float nested_offset = 0.0f;
                if (const auto* no = qj->find("nested_offset"); no && no->is_number()) {
                    nested_offset = static_cast<float>(no->as_double());
                }
                bool is_fp4 = (qs_fp4 != nullptr);
                if (const auto* qt = qj->find("quant_type"); qt && qt->is_string()) {
                    is_fp4 = (qt->as_string() == "fp4");
                }

                // Resolve lookup table (prefer explicit quant_map if provided).
                std::array<float, 16> lut = is_fp4 ? kBnbFp4Lut : kBnbNf4Lut;
                const RawStTensor* qmap = find_raw(name + ".quant_map");
                if (qmap && qmap->numel() >= 16) {
                    for (uint32_t i = 0; i < 16u; ++i) lut[i] = read_raw_scalar_f32(*qmap, i);
                }

                // Resolve per-block absmax (supporting double quantization).
                const std::size_t n_blocks = absmax->numel();
                std::vector<float> absmax_f32(n_blocks, 0.0f);
                const RawStTensor* n_abs = find_raw(name + ".nested_absmax");
                const RawStTensor* n_qmap = find_raw(name + ".nested_quant_map");
                if (absmax->raw_dtype == "U8" && n_abs && n_qmap && n_qmap->numel() >= 256 && n_abs->numel() > 0) {
                    const auto* a_u8 = static_cast<const uint8_t*>(absmax->data);
                    for (std::size_t i = 0; i < n_blocks; ++i) {
                        const std::size_t nb_i = std::min(i / nested_blocksize, n_abs->numel() - 1u);
                        absmax_f32[i] = read_raw_scalar_f32(*n_qmap, a_u8[i]) *
                                        read_raw_scalar_f32(*n_abs, nb_i) + nested_offset;
                    }
                } else {
                    for (std::size_t i = 0; i < n_blocks; ++i) {
                        absmax_f32[i] = read_raw_scalar_f32(*absmax, i);
                    }
                }
                if (absmax_f32.empty()) continue;

                // Dequantize high-nibble-first packed 4-bit codes -> F16.
                std::vector<uint8_t> f16_buf(static_cast<std::size_t>(numel) * sizeof(uint16_t));
                auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
                const auto* pk = static_cast<const uint8_t*>(wt.data);
                for (uint64_t b = 0; b < numel / 2u; ++b) {
                    const uint8_t byte = pk[b];
                    const uint64_t i0 = 2u * b;
                    const uint64_t i1 = 2u * b + 1u;
                    const float s0 = absmax_f32[std::min<std::size_t>(i0 / blocksize, absmax_f32.size() - 1u)];
                    const float s1 = absmax_f32[std::min<std::size_t>(i1 / blocksize, absmax_f32.size() - 1u)];
                    dst16[i0] = f32_to_f16(lut[(byte >> 4) & 0x0Fu] * s0);
                    dst16[i1] = f32_to_f16(lut[byte & 0x0Fu] * s1);
                }

                push_owned(name, DType::F16, std::move(out_shape), std::move(f16_buf));
                consumed.insert(name);
                consumed.insert(name + ".absmax");
                consumed.insert(qs->name);
                if (qmap) consumed.insert(qmap->name);
                if (n_abs) consumed.insert(n_abs->name);
                if (n_qmap) consumed.insert(n_qmap->name);
                ++n_bnb;
                continue;
            }
        }

        // 3b. BnB LLM.int8(): <prefix>.weight (I8 [N, K]) + <prefix>.SCB ([N])
        if (wt.raw_dtype == "I8" && wt.shape.size() == 2) {
            const std::string prefix = name.substr(0, name.size() - std::strlen(".weight"));
            const RawStTensor* scb = find_raw(prefix + ".SCB");
            if (scb && scb->numel() == static_cast<std::size_t>(wt.shape[0])) {
                const uint32_t N = static_cast<uint32_t>(wt.shape[0]);
                const uint32_t K = static_cast<uint32_t>(wt.shape[1]);
                std::vector<uint8_t> f16_buf(static_cast<std::size_t>(N) * K * sizeof(uint16_t));
                auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
                const auto* src = static_cast<const int8_t*>(wt.data);
                for (uint32_t r = 0; r < N; ++r) {
                    const float scale = read_raw_scalar_f32(*scb, r) / 127.0f;
                    for (uint32_t c = 0; c < K; ++c) {
                        dst16[static_cast<std::size_t>(r) * K + c] =
                            f32_to_f16(static_cast<float>(src[static_cast<std::size_t>(r) * K + c]) * scale);
                    }
                }
                push_owned(name, DType::F16, wt.shape, std::move(f16_buf));
                consumed.insert(name);
                consumed.insert(prefix + ".SCB");
                ++n_bnb;
                continue;
            }
        }
    }

    // ------------------------------------------------------------------
    // 3b. Inkling 2 / Inkling 2 Mini 3D Routed Experts:
    //     <prefix>.layers.<l>.mlp.experts.w13_weight ([E, 2*FF, H] interleaved even=gate, odd=up)
    //     <prefix>.layers.<l>.mlp.experts.w2_weight  ([E, H, FF])
    //     Formats: NVFP4 (U8 + _scale F8_E4M3 + _amax [E] + _outer_scale_denominator), MXFP8, or BF16/F16/F32.
    // ------------------------------------------------------------------
    if (cfg.arch == "inkling2") {
        for (const auto& [name, wt] : raw) {
            if (consumed.count(name)) continue;
            const bool is_w13 = name.ends_with(".mlp.experts.w13_weight");
            const bool is_w2  = !is_w13 && name.ends_with(".mlp.experts.w2_weight");
            if (!is_w13 && !is_w2) continue;
            if (wt.shape.size() != 3u) continue;
            // Extract layer index l from "...layers.<l>.mlp.experts...."
            const std::size_t pos_l = name.find("layers.");
            if (pos_l == std::string::npos) continue;
            uint32_t lidx = 0u;
            std::size_t p = pos_l + 7u;
            while (p < name.size() && name[p] >= '0' && name[p] <= '9') {
                lidx = lidx * 10u + static_cast<uint32_t>(name[p] - '0');
                ++p;
            }
            const std::string g_pre = "blk." + std::to_string(lidx) + ".";
            const uint32_t E = static_cast<uint32_t>(wt.shape[0]);
            const uint32_t N_raw = static_cast<uint32_t>(wt.shape[1]);
            const RawStTensor* sc_t   = find_raw(name + "_scale");
            const RawStTensor* amax_t = find_raw(name + "_amax");
            const RawStTensor* den_t  = find_raw(name + "_outer_scale_denominator");

            if (wt.raw_dtype == "U8" && sc_t && (sc_t->raw_dtype == "F8_E4M3" || sc_t->raw_dtype == "U8")) {
                // NVFP4: wt [E, N_raw, K/2] U8 (even k low nibble), sc [E, N_raw, K/16] F8_E4M3,
                // per-expert outer scale = amax[e] / den (baked into BlockNVFP4::d!).
                const uint32_t K = static_cast<uint32_t>(wt.shape[2]) * 2u;
                if ((K & 63u) == 0u) {
                    const uint32_t nb = K >> 6u;
                    const float den = (den_t && den_t->nbytes >= 2u) ? read_raw_scalar_f32(*den_t, 0u) : 1.0f;
                    const float inv_den = (den != 0.0f) ? (1.0f / den) : 1.0f;
                    const auto* q_src = static_cast<const uint8_t*>(wt.data);
                    const auto* s_src = static_cast<const uint8_t*>(sc_t->data);
                    const std::size_t q_row_b = static_cast<std::size_t>(K >> 1u);
                    const std::size_t s_row_b = static_cast<std::size_t>(K >> 4u);
                    auto pack_row_nvfp4 = [&](BlockNVFP4* dst_row, std::size_t flat_row, float d_exp) {
                        const uint8_t* qr = q_src + flat_row * q_row_b;
                        const uint8_t* sr = s_src + flat_row * s_row_b;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            dst_row[b].d = d_exp;
                            std::memcpy(dst_row[b].sc, sr + static_cast<std::size_t>(b) * 4u, 4u);
                            std::memcpy(dst_row[b].qs, qr + static_cast<std::size_t>(b) * 32u, 32u);
                        }
                    };
                    if (is_w13 && (N_raw & 1u) == 0u) {
                        const uint32_t FF = N_raw >> 1u;
                        const std::size_t out_bytes = static_cast<std::size_t>(E) * FF * nb * sizeof(BlockNVFP4);
                        std::vector<uint8_t> g_buf(out_bytes), u_buf(out_bytes);
                        auto* g_blks = reinterpret_cast<BlockNVFP4*>(g_buf.data());
                        auto* u_blks = reinterpret_cast<BlockNVFP4*>(u_buf.data());
                        for (uint32_t e = 0u; e < E; ++e) {
                            const float am = (amax_t && e < static_cast<uint32_t>(amax_t->shape.empty() ? 0 : amax_t->shape[0]))
                                                 ? read_raw_scalar_f32(*amax_t, e) : 1.0f;
                            const float d_exp = am * inv_den;
                            for (uint32_t r = 0u; r < FF; ++r) {
                                const std::size_t dst_row = (static_cast<std::size_t>(e) * FF + r) * nb;
                                pack_row_nvfp4(g_blks + dst_row, static_cast<std::size_t>(e) * N_raw + (r * 2u + 0u), d_exp);
                                pack_row_nvfp4(u_blks + dst_row, static_cast<std::size_t>(e) * N_raw + (r * 2u + 1u), d_exp);
                            }
                        }
                        push_owned(g_pre + "ffn_gate_exps.weight", DType::NVFP4, {E, FF, K}, std::move(g_buf));
                        push_owned(g_pre + "ffn_up_exps.weight",   DType::NVFP4, {E, FF, K}, std::move(u_buf));
                    } else if (is_w2) {
                        const std::size_t out_bytes = static_cast<std::size_t>(E) * N_raw * nb * sizeof(BlockNVFP4);
                        std::vector<uint8_t> d_buf(out_bytes);
                        auto* d_blks = reinterpret_cast<BlockNVFP4*>(d_buf.data());
                        for (uint32_t e = 0u; e < E; ++e) {
                            const float am = (amax_t && e < static_cast<uint32_t>(amax_t->shape.empty() ? 0 : amax_t->shape[0]))
                                                 ? read_raw_scalar_f32(*amax_t, e) : 1.0f;
                            const float d_exp = am * inv_den;
                            for (uint32_t r = 0u; r < N_raw; ++r) {
                                pack_row_nvfp4(d_blks + (static_cast<std::size_t>(e) * N_raw + r) * nb,
                                               static_cast<std::size_t>(e) * N_raw + r, d_exp);
                            }
                        }
                        push_owned(g_pre + "ffn_down_exps.weight", DType::NVFP4, {E, N_raw, K}, std::move(d_buf));
                    }
                    consumed.insert(name);
                    consumed.insert(name + "_scale");
                    if (amax_t) consumed.insert(name + "_amax");
                    if (den_t)  consumed.insert(name + "_outer_scale_denominator");
                    ++n_nvfp4;
                    continue;
                }
            } else if (wt.raw_dtype == "F8_E4M3" && sc_t && sc_t->raw_dtype == "U8") {
                // MXFP8: wt [E, N_raw, K] F8_E4M3 + sc [E, N_raw, K/32] U8 (E8M0) -> BlockMXFP8 ([K + K/32] per row)
                const uint32_t K = static_cast<uint32_t>(wt.shape[2]);
                if ((K & 31u) == 0u) {
                    const std::size_t out_rb = dtype_nbytes(DType::MXFP8, K);
                    const std::size_t s_rb = K >> 5u;
                    const auto* q_src = static_cast<const uint8_t*>(wt.data);
                    const auto* s_src = static_cast<const uint8_t*>(sc_t->data);
                    auto pack_row_mxfp8 = [&](uint8_t* dst_row, std::size_t flat_row) {
                        std::memcpy(dst_row, q_src + flat_row * K, K);
                        std::memcpy(dst_row + K, s_src + flat_row * s_rb, s_rb);
                    };
                    if (is_w13 && (N_raw & 1u) == 0u) {
                        const uint32_t FF = N_raw >> 1u;
                        std::vector<uint8_t> g_buf(static_cast<std::size_t>(E) * FF * out_rb);
                        std::vector<uint8_t> u_buf(static_cast<std::size_t>(E) * FF * out_rb);
                        for (uint32_t e = 0u; e < E; ++e) {
                            for (uint32_t r = 0u; r < FF; ++r) {
                                const std::size_t dst_off = (static_cast<std::size_t>(e) * FF + r) * out_rb;
                                pack_row_mxfp8(g_buf.data() + dst_off, static_cast<std::size_t>(e) * N_raw + (r * 2u + 0u));
                                pack_row_mxfp8(u_buf.data() + dst_off, static_cast<std::size_t>(e) * N_raw + (r * 2u + 1u));
                            }
                        }
                        push_owned(g_pre + "ffn_gate_exps.weight", DType::MXFP8, {E, FF, K}, std::move(g_buf));
                        push_owned(g_pre + "ffn_up_exps.weight",   DType::MXFP8, {E, FF, K}, std::move(u_buf));
                    } else if (is_w2) {
                        std::vector<uint8_t> d_buf(static_cast<std::size_t>(E) * N_raw * out_rb);
                        for (uint32_t e = 0u; e < E; ++e) {
                            for (uint32_t r = 0u; r < N_raw; ++r) {
                                pack_row_mxfp8(d_buf.data() + (static_cast<std::size_t>(e) * N_raw + r) * out_rb,
                                               static_cast<std::size_t>(e) * N_raw + r);
                            }
                        }
                        push_owned(g_pre + "ffn_down_exps.weight", DType::MXFP8, {E, N_raw, K}, std::move(d_buf));
                    }
                    consumed.insert(name);
                    consumed.insert(name + "_scale");
                    ++n_fp8;
                    continue;
                }
            } else {
                // Plain BF16 / F16 / F32 3D routed experts
                DType dt = DType::F32;
                const bool ok_dt = (wt.raw_dtype == "BF16" && (dt = DType::BF16, true)) ||
                                   (wt.raw_dtype == "F16"  && (dt = DType::F16,  true)) ||
                                   (wt.raw_dtype == "F32"  && (dt = DType::F32,  true));
                if (ok_dt) {
                    const uint32_t K = static_cast<uint32_t>(wt.shape[2]);
                    const std::size_t rb = dtype_nbytes(dt, K);
                    const auto* src = static_cast<const uint8_t*>(wt.data);
                    if (is_w13 && (N_raw & 1u) == 0u) {
                        const uint32_t FF = N_raw >> 1u;
                        std::vector<uint8_t> g_buf(static_cast<std::size_t>(E) * FF * rb);
                        std::vector<uint8_t> u_buf(static_cast<std::size_t>(E) * FF * rb);
                        for (uint32_t e = 0u; e < E; ++e) {
                            for (uint32_t r = 0u; r < FF; ++r) {
                                const std::size_t dst_off = (static_cast<std::size_t>(e) * FF + r) * rb;
                                std::memcpy(g_buf.data() + dst_off, src + (static_cast<std::size_t>(e) * N_raw + (r * 2u + 0u)) * rb, rb);
                                std::memcpy(u_buf.data() + dst_off, src + (static_cast<std::size_t>(e) * N_raw + (r * 2u + 1u)) * rb, rb);
                            }
                        }
                        push_owned(g_pre + "ffn_gate_exps.weight", dt, {E, FF, K}, std::move(g_buf));
                        push_owned(g_pre + "ffn_up_exps.weight",   dt, {E, FF, K}, std::move(u_buf));
                        consumed.insert(name);
                        continue;
                    } else if (is_w2) {
                        std::vector<uint8_t> d_buf(static_cast<std::size_t>(E) * N_raw * rb);
                        std::memcpy(d_buf.data(), src, d_buf.size());
                        push_owned(g_pre + "ffn_down_exps.weight", dt, {E, N_raw, K}, std::move(d_buf));
                        consumed.insert(name);
                        continue;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // 4. vLLM compressed-tensors & Quark & ModelOpt:
    //    - MXFP4: weight_packed/weight (U8/I32/U32) + weight_scale (U8 E8M0, group 32)
    //    - NVFP4: weight_packed/weight (U8) + weight_scale (F8_E4M3/U8, group 16)
    //             + optional weight_global_scale (divide) or weight_scale_2 (multiply)
    //    - compressed-tensors pack-quantized INT4/INT8: weight_packed (I32/U32) + weight_scale (+ weight_zero_point)
    // ------------------------------------------------------------------
    const bool cfg_is_mxfp4 = (cfg.quant_method == "mxfp4" || cfg.quant_method == "quark" ||
                               cfg.quant_format.find("mxfp4") != std::string::npos);
    const bool cfg_is_nvfp4 = (cfg.quant_method == "nvfp4" || cfg.quant_method == "fp4" ||
                               cfg.quant_method == "modelopt" ||
                               cfg.quant_format.find("nvfp4") != std::string::npos);

    for (const auto& [name, wt] : raw) {
        if (consumed.count(name)) continue;
        const bool is_dot_packed = name.ends_with(".weight_packed");
        const bool is_us_packed  = !is_dot_packed && name.ends_with("_weight_packed");
        const bool is_wpacked    = is_dot_packed || is_us_packed;
        const bool is_u8_weight  = (wt.raw_dtype == "U8" && (name.ends_with(".weight") || name.ends_with("_weight")));
        if (!is_wpacked && !is_u8_weight) continue;

        const std::string out_weight_name = is_wpacked
            ? name.substr(0, name.size() - std::strlen("_packed"))
            : name;
        const std::string sc_name     = out_weight_name + "_scale";
        const std::string gs_div_name = out_weight_name + "_global_scale";
        const std::string gs_mul_name = out_weight_name + "_scale_2";
        const std::string zp_name     = out_weight_name + "_zero_point";
        const std::string wshape_name = out_weight_name + "_shape";
        const RawStTensor* sc = find_raw(sc_name);
        if (!sc) continue;

        const RawStTensor* gs_div = find_raw(gs_div_name);
        const RawStTensor* gs_mul = find_raw(gs_mul_name);
        const RawStTensor* zp     = find_raw(zp_name);
        const RawStTensor* wshape = find_raw(wshape_name);

        // Case 4a: MXFP4 (U8/I32/U32 packed nibbles + U8/F8_E8M0 E8M0 scales per 32 elems)
        const bool sc_is_e8m0 = (sc->raw_dtype == "U8" || sc->raw_dtype == "F8_E8M0" || sc->raw_dtype == "FP8_E8M0");
        const bool looks_mxfp4 =
            (sc_is_e8m0 && sc->shape.size() >= 2 &&
             (wt.raw_dtype == "U8" || wt.raw_dtype == "I32" || wt.raw_dtype == "U32") &&
             !gs_div && !gs_mul &&
             (cfg_is_mxfp4 || (wt.nbytes == sc->numel() * 16u)));

        if (looks_mxfp4) {
            const uint32_t nb_per_row = static_cast<uint32_t>(sc->shape.back());
            const uint32_t K = nb_per_row * 32u;
            std::size_t rows = 1;
            std::vector<int64_t> out_shape;
            for (std::size_t i = 0; i + 1 < sc->shape.size(); ++i) {
                rows *= static_cast<std::size_t>(sc->shape[i]);
                out_shape.push_back(sc->shape[i]);
            }
            out_shape.push_back(static_cast<int64_t>(K));
            if (K > 0 && wt.nbytes == rows * (K / 2u)) {
                const std::size_t row_bytes = dtype_nbytes(DType::MXFP4, K);
                std::vector<uint8_t> mx_buf(rows * row_bytes);
                const auto* blk_ptr = static_cast<const uint8_t*>(wt.data);
                const auto* sc_ptr  = static_cast<const uint8_t*>(sc->data);
                for (std::size_t r = 0; r < rows; ++r) {
                    repack_mxfp4_interleaved_to_ggml(blk_ptr + r * (K / 2u),
                                                     sc_ptr + r * nb_per_row,
                                                     mx_buf.data() + r * row_bytes, K);
                }
                push_owned(out_weight_name, DType::MXFP4, std::move(out_shape), std::move(mx_buf));
                consumed.insert(name);
                consumed.insert(sc_name);
                if (wshape) consumed.insert(wshape_name);
                ++n_mxfp4;
                continue;
            }
        }

        // Case 4b: NVFP4 (U8 packed E2M1 nibbles + F8_E4M3/U8 per-16 scales + optional global scale)
        const bool sc_is_fp8 = (sc->raw_dtype == "F8_E4M3" || sc->raw_dtype == "FP8_E4M3" ||
                                sc->raw_dtype == "F8_E4M3FN" || sc->raw_dtype == "FP8_E4M3FN" || sc->raw_dtype == "U8");
        const bool looks_nvfp4 =
            ((wt.raw_dtype == "U8" || wt.raw_dtype == "I32" || wt.raw_dtype == "U32") &&
             sc_is_fp8 && sc->shape.size() >= 2 &&
             (cfg_is_nvfp4 || gs_div != nullptr || gs_mul != nullptr || wt.nbytes == sc->numel() * 8u));

        if (looks_nvfp4) {
            const uint32_t nb_per_row = static_cast<uint32_t>(sc->shape.back());
            const uint32_t K = nb_per_row * 16u;
            std::size_t rows = 1;
            std::vector<int64_t> out_shape;
            for (std::size_t i = 0; i + 1 < sc->shape.size(); ++i) {
                rows *= static_cast<std::size_t>(sc->shape[i]);
                out_shape.push_back(sc->shape[i]);
            }
            out_shape.push_back(static_cast<int64_t>(K));
            if (K > 0 && wt.nbytes == rows * (K / 2u)) {
                auto read_outer_scale = [&](uint32_t idx) -> float {
                    if (gs_mul) {
                        const std::size_t si = (idx < gs_mul->numel()) ? idx : 0u;
                        return read_raw_scalar_f32(*gs_mul, si);
                    }
                    if (gs_div) {
                        const std::size_t si = (idx < gs_div->numel()) ? idx : 0u;
                        const float g = read_raw_scalar_f32(*gs_div, si);
                        return (g != 0.0f) ? (1.0f / g) : 1.0f;
                    }
                    return 1.0f;
                };
                const auto* pk_ptr = static_cast<const uint8_t*>(wt.data);
                const auto* sc_ptr = static_cast<const uint8_t*>(sc->data);
                if ((K % 64u) == 0u && (out_shape.size() == 2u || out_shape.size() == 3u)) {
                    // Pack directly into native DType::NVFP4 (BlockNVFP4, 40B/64 elems, zero F16 blowup!)
                    if (out_shape.size() == 3u) {
                        const uint32_t E = static_cast<uint32_t>(out_shape[0]);
                        const uint32_t N = static_cast<uint32_t>(out_shape[1]);
                        const std::size_t exp_q_bytes = static_cast<std::size_t>(N) * (K / 2u);
                        const std::size_t exp_s_bytes = static_cast<std::size_t>(N) * (K / 16u);
                        const std::size_t exp_out_bytes = static_cast<std::size_t>(N) * dtype_nbytes(DType::NVFP4, K);
                        std::vector<uint8_t> nv_buf(static_cast<std::size_t>(E) * exp_out_bytes);
                        ThreadPool pool;
                        pool.parallel_for(E, [&](std::size_t b, std::size_t e_end) {
                            for (std::size_t e = b; e < e_end; ++e) {
                                pack_modelopt_nvfp4(pk_ptr + e * exp_q_bytes,
                                                    sc_ptr + e * exp_s_bytes,
                                                    read_outer_scale(static_cast<uint32_t>(e)),
                                                    nv_buf.data() + e * exp_out_bytes, N, K);
                            }
                        });
                        push_owned(out_weight_name, DType::NVFP4, std::move(out_shape), std::move(nv_buf));
                    } else {
                        const uint32_t N = static_cast<uint32_t>(out_shape[0]);
                        std::vector<uint8_t> nv_buf(static_cast<std::size_t>(N) * dtype_nbytes(DType::NVFP4, K));
                        pack_modelopt_nvfp4(pk_ptr, sc_ptr, read_outer_scale(0u), nv_buf.data(), N, K);
                        push_owned(out_weight_name, DType::NVFP4, std::move(out_shape), std::move(nv_buf));
                    }
                } else if ((K % 32u) == 0u && out_shape.size() == 2u && (gs_mul || gs_div)) {
                    // Pack directly into native per-row split DType::NVFP4_SPLIT
                    const uint32_t N = static_cast<uint32_t>(out_shape[0]);
                    const uint32_t nib_cols = K >> 1u;
                    const uint32_t sc_cols = K >> 4u;
                    const std::size_t rb = static_cast<std::size_t>(nib_cols) + sc_cols;
                    std::vector<uint8_t> split_buf(static_cast<std::size_t>(N) * rb);
                    for (uint32_t r = 0; r < N; ++r) {
                        uint8_t* drow = split_buf.data() + static_cast<std::size_t>(r) * rb;
                        std::memcpy(drow, pk_ptr + static_cast<std::size_t>(r) * nib_cols, nib_cols);
                        std::memcpy(drow + nib_cols, sc_ptr + static_cast<std::size_t>(r) * sc_cols, sc_cols);
                    }
                    push_owned(out_weight_name, DType::NVFP4_SPLIT, std::move(out_shape), std::move(split_buf), read_outer_scale(0u));
                } else {
                    const float outer_scale = read_outer_scale(0u);
                    std::vector<uint8_t> f16_buf(rows * K * sizeof(uint16_t));
                    auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
                    std::vector<float> row_f32(K);
                    for (std::size_t r = 0; r < rows; ++r) {
                        dequantize_nvfp4_planar_row(pk_ptr + r * (K / 2u),
                                                    sc_ptr + r * nb_per_row,
                                                    outer_scale, row_f32.data(), K);
                        for (uint32_t c = 0; c < K; ++c) {
                            dst16[r * K + c] = f32_to_f16(row_f32[c]);
                        }
                    }
                    push_owned(out_weight_name, DType::F16, std::move(out_shape), std::move(f16_buf));
                }
                consumed.insert(name);
                consumed.insert(sc_name);
                if (gs_div) consumed.insert(gs_div_name);
                if (gs_mul) consumed.insert(gs_mul_name);
                if (wshape) consumed.insert(wshape_name);
                ++n_nvfp4;
                continue;
            }
        }

        // Case 4c: vLLM compressed-tensors pack-quantized INT4 / INT8 (W4A16 / W8A16, 2D dense & 3D MoE)
        if (is_wpacked && (wt.raw_dtype == "I32" || wt.raw_dtype == "U32") &&
            (wt.shape.size() == 2 || wt.shape.size() == 3)) {
            std::size_t rows = 1;
            std::vector<int64_t> out_shape;
            for (std::size_t i = 0; i + 1 < wt.shape.size(); ++i) {
                rows *= static_cast<std::size_t>(wt.shape[i]);
                out_shape.push_back(wt.shape[i]);
            }
            const uint32_t packed_cols = static_cast<uint32_t>(wt.shape.back());
            uint32_t bits = (cfg.quant_bits == 8u) ? 8u : ((cfg.quant_bits == 2u) ? 2u : 4u);
            uint32_t K = packed_cols * (32u / bits);
            if (wshape && (wshape->raw_dtype == "I64" || wshape->raw_dtype == "I32") &&
                wshape->numel() >= wt.shape.size()) {
                auto read_dim = [&](std::size_t idx) -> int64_t {
                    return (wshape->raw_dtype == "I64")
                        ? read_unaligned<int64_t>(wshape->data, idx)
                        : static_cast<int64_t>(read_unaligned<int32_t>(wshape->data, idx));
                };
                bool match_prefix = true;
                for (std::size_t i = 0; i + 1 < wt.shape.size(); ++i) {
                    if (read_dim(i) != wt.shape[i]) { match_prefix = false; break; }
                }
                const int64_t k_dim = read_dim(wt.shape.size() - 1u);
                if (match_prefix && k_dim > 0 && packed_cols > 0 && (k_dim % packed_cols) == 0) {
                    const uint32_t pf = static_cast<uint32_t>(k_dim / packed_cols);
                    if (pf == 4u || pf == 8u || pf == 16u) {
                        K = static_cast<uint32_t>(k_dim);
                        bits = 32u / pf;
                    }
                }
            }
            out_shape.push_back(static_cast<int64_t>(K));
            const uint32_t pack_factor = 32u / bits;
            const uint32_t mask = (1u << bits) - 1u;
            const int default_zp = static_cast<int>(1u << (bits - 1u));
            const uint32_t n_groups = (sc->shape.size() == wt.shape.size())
                ? static_cast<uint32_t>(sc->shape.back())
                : ((wt.shape.size() == 2 && sc->shape.size() >= 2) ? static_cast<uint32_t>(sc->shape[1]) : 1u);
            const uint32_t group_size = (n_groups > 0 && K >= n_groups) ? (K / n_groups) : K;
            if (rows == 0 || K == 0 || group_size == 0) continue;

            const bool zp_packed = zp && (zp->raw_dtype == "I32" || zp->raw_dtype == "U32");
            const uint32_t zp_cols = (zp && zp->shape.size() >= 2) ? static_cast<uint32_t>(zp->shape.back()) : 1u;

            const bool pack_q4k = (bits == 4u && (K % 256u == 0u));
            const DType out_dt = pack_q4k ? DType::Q4_K : DType::F16;
            const std::size_t row_bytes = dtype_nbytes(out_dt, K);
            std::vector<uint8_t> out_buf(rows * row_bytes);
            std::vector<float> row_f32(K);

            const std::size_t exp_rows = (wt.shape.size() == 3 && wt.shape[1] > 0)
                ? static_cast<std::size_t>(wt.shape[1]) : 0u;
            auto flat_param_idx = [&](const RawStTensor& pt, std::size_t n, uint32_t g) -> std::size_t {
                const std::size_t ne = pt.numel();
                if (ne <= 1u) return 0u;
                if (exp_rows > 0 && ne == static_cast<std::size_t>(wt.shape[0])) return n / exp_rows;
                if (ne == rows) return n;
                return std::min(n * n_groups + g, ne - 1u);
            };
            for (std::size_t n = 0; n < rows; ++n) {
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t g = std::min(k / group_size, n_groups - 1u);
                    const float scale = read_raw_scalar_f32(*sc, flat_param_idx(*sc, n, g));
                    const uint32_t word = read_unaligned<uint32_t>(wt.data, n * packed_cols + (k / pack_factor));
                    const uint32_t q = (word >> ((k % pack_factor) * bits)) & mask;
                    float z = static_cast<float>(default_zp);
                    if (zp) {
                        if (zp_packed) {
                            if (zp->shape.size() == wt.shape.size() && zp->numel() * pack_factor >= rows * n_groups &&
                                zp->shape[0] == wt.shape[0]) {
                                const uint32_t zw = read_unaligned<uint32_t>(zp->data, n * zp_cols + (g / pack_factor));
                                z = static_cast<float>((zw >> ((g % pack_factor) * bits)) & mask);
                            } else if (zp->shape.size() == 2 && static_cast<uint32_t>(zp->shape[1]) == n_groups) {
                                const uint32_t zw = read_unaligned<uint32_t>(zp->data, (n / pack_factor) * n_groups + g);
                                z = static_cast<float>((zw >> ((n % pack_factor) * bits)) & mask);
                            }
                        } else {
                            z = read_raw_scalar_f32(*zp, flat_param_idx(*zp, n, g));
                        }
                    }
                    row_f32[k] = (static_cast<float>(q) - z) * scale;
                }
                if (pack_q4k) {
                    quantize_row_q4_k(row_f32.data(), out_buf.data() + n * row_bytes, K);
                } else {
                    auto* dst16 = reinterpret_cast<uint16_t*>(out_buf.data() + n * row_bytes);
                    for (uint32_t k = 0; k < K; ++k) dst16[k] = f32_to_f16(row_f32[k]);
                }
            }
            push_owned(out_weight_name, out_dt, std::move(out_shape), std::move(out_buf));
            consumed.insert(name);
            consumed.insert(sc_name);
            if (zp) consumed.insert(zp_name);
            if (wshape) consumed.insert(wshape_name);
            ++n_ct_pack;
        }
    }

    // ------------------------------------------------------------------
    // 5. vLLM W8A8 / SmoothQuant INT8: <prefix>.weight (I8) + <prefix>.weight_scale
    //    Stage 2 (SMOOTHQUANT_STRATEGY.md): preserve zero-copy planar I8[N, K] + F32[N]
    //    companion row scales for 2D symmetric scalar/per-channel weights; keep F16
    //    compatibility materialization for K-group scales, nonzero zero-points, or 3D MoE.
    // ------------------------------------------------------------------
    for (const auto& [name, wt] : raw) {
        if (consumed.count(name)) continue;
        if (wt.raw_dtype != "I8" || (wt.shape.size() != 2 && wt.shape.size() != 3)) continue;
        const RawStTensor* sc = find_raw(name + "_scale");
        if (!sc) continue;
        const std::string base_prefix = name.ends_with(".weight")
            ? name.substr(0, name.size() - 7u)
            : name;
        const RawStTensor* zp = find_raw(name + "_zero_point");
        bool has_nonzero_zp = false;
        if (zp) {
            const std::size_t zp_n = zp->numel();
            for (std::size_t i = 0; i < zp_n; ++i) {
                if (read_raw_scalar_f32(*zp, i) != 0.0f) { has_nonzero_zp = true; break; }
            }
        }

        if (wt.shape.size() == 2) {
            const uint32_t N = static_cast<uint32_t>(wt.shape[0]);
            const uint32_t K = static_cast<uint32_t>(wt.shape[1]);
            const uint32_t s_cols = (sc->shape.size() >= 2) ? static_cast<uint32_t>(sc->shape[1]) : 1u;
            const bool is_per_tensor_or_channel =
                (sc->numel() == 1u) ||
                ((sc->shape.size() == 1u || s_cols == 1u) && sc->numel() == N);

            if (!has_nonzero_zp && is_per_tensor_or_channel && N > 0u && K > 0u) {
                // Zero-copy mmap I8 weights + owned F32[N] per-output-channel row scales.
                auto sc_buf = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(N) * sizeof(float));
                auto* sc_f32 = reinterpret_cast<float*>(sc_buf->data());
                if (sc->numel() == 1u) {
                    const float sv = read_raw_scalar_f32(*sc, 0u);
                    for (uint32_t r = 0u; r < N; ++r) sc_f32[r] = sv;
                } else {
                    for (uint32_t r = 0u; r < N; ++r) sc_f32[r] = read_raw_scalar_f32(*sc, r);
                }
                archive.owned_buffers.push_back(sc_buf);

                W8A8ActMode act_mode = W8A8ActMode::DynamicPerToken;
                float act_scale = 0.0f;
                const RawStTensor* asc = find_raw(base_prefix + ".input_scale");
                if (!asc) asc = find_raw(base_prefix + ".activation_scale");
                if (asc && asc->numel() == 1u) {
                    const float v = read_raw_scalar_f32(*asc, 0u);
                    if (std::isfinite(v) && v > 0.0f) {
                        act_mode = W8A8ActMode::StaticPerTensor;
                        act_scale = v;
                    }
                    consumed.insert(base_prefix + ".input_scale");
                    consumed.insert(base_prefix + ".activation_scale");
                }

                WeightTensor out_wt;
                out_wt.name = name;
                out_wt.dtype = DType::I8;
                out_wt.shape = wt.shape;
                out_wt.data = wt.data;
                out_wt.nbytes = wt.nbytes;
                out_wt.tensor_scale = 1.0f;
                out_wt.row_scales = sc_f32;
                out_wt.row_scale_count = N;
                out_wt.act_scale = act_scale;
                out_wt.w8a8_act_mode = act_mode;
                out_wt.a_scale_policy_id = w8a8_scale_policy_id(act_mode, act_scale);
                archive.tensors.emplace(out_wt.name, std::move(out_wt));
                consumed.insert(name);
                consumed.insert(name + "_scale");
                if (zp) consumed.insert(name + "_zero_point");
                ++n_w8a8;
                continue;
            }
        }

        const std::size_t numel = wt.numel();
        std::vector<uint8_t> f16_buf(numel * sizeof(uint16_t));
        auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
        const auto* src = static_cast<const int8_t*>(wt.data);
        if (wt.shape.size() == 2) {
            const uint32_t N = static_cast<uint32_t>(wt.shape[0]);
            const uint32_t K = static_cast<uint32_t>(wt.shape[1]);
            const uint32_t s_cols = (sc->shape.size() >= 2) ? static_cast<uint32_t>(sc->shape[1]) : 1u;
            const uint32_t group_size = (s_cols > 1u && K >= s_cols) ? (K / s_cols) : K;
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t c = 0; c < K; ++c) {
                    std::size_t s_idx = 0;
                    if (sc->numel() == 1u) {
                        s_idx = 0;
                    } else if (sc->shape.size() == 1u || s_cols == 1u) {
                        s_idx = r;
                    } else {
                        s_idx = static_cast<std::size_t>(r) * s_cols + std::min(c / group_size, s_cols - 1u);
                    }
                    const float z = (zp && zp->numel() == 1u) ? read_raw_scalar_f32(*zp, 0u)
                                  : ((zp && s_idx < zp->numel()) ? read_raw_scalar_f32(*zp, s_idx) : 0.0f);
                    const float val = (static_cast<float>(src[static_cast<std::size_t>(r) * K + c]) - z) *
                                      read_raw_scalar_f32(*sc, s_idx);
                    dst16[static_cast<std::size_t>(r) * K + c] = f32_to_f16(val);
                }
            }
        } else {
            const uint32_t E = static_cast<uint32_t>(wt.shape[0]);
            const uint32_t N = static_cast<uint32_t>(wt.shape[1]);
            const uint32_t K = static_cast<uint32_t>(wt.shape[2]);
            const uint32_t sr = (sc->shape.size() >= 2) ? static_cast<uint32_t>(sc->shape[1]) : 1u;
            const uint32_t sc_c = (sc->shape.size() >= 3) ? static_cast<uint32_t>(sc->shape[2]) : 1u;
            const uint32_t br = (sr > 0) ? std::max<uint32_t>(1u, (N + sr - 1u) / sr) : N;
            const uint32_t bc = (sc_c > 0) ? std::max<uint32_t>(1u, (K + sc_c - 1u) / sc_c) : K;
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t r = 0; r < N; ++r) {
                    const uint32_t gr = std::min(r / br, sr - 1u);
                    for (uint32_t c = 0; c < K; ++c) {
                        const uint32_t gc = std::min(c / bc, sc_c - 1u);
                        const std::size_t s_idx = (sc->numel() == 1u) ? 0u
                            : ((sc->numel() == E) ? e
                               : ((static_cast<std::size_t>(e) * sr + gr) * sc_c + gc));
                        const std::size_t idx = (static_cast<std::size_t>(e) * N + r) * K + c;
                        dst16[idx] = f32_to_f16(static_cast<float>(src[idx]) * read_raw_scalar_f32(*sc, s_idx));
                    }
                }
            }
        }
        push_owned(name, DType::F16, wt.shape, std::move(f16_buf));
        consumed.insert(name);
        consumed.insert(name + "_scale");
        if (zp) consumed.insert(name + "_zero_point");
        ++n_w8a8;
    }

    // ------------------------------------------------------------------
    // 6. FP8 (E4M3 / E5M2 / ROCm FNUZ): blockwise weight_scale_inv OR vLLM weight_scale
    //    (per-tensor, per-channel, or 2D/3D blockwise), or bare E5M2/FNUZ -> F16
    // ------------------------------------------------------------------
    for (const auto& [name, wt] : raw) {
        if (consumed.count(name)) continue;
        const bool is_e4m3 = (wt.raw_dtype == "F8_E4M3" || wt.raw_dtype == "FP8_E4M3" ||
                              wt.raw_dtype == "F8_E4M3FN" || wt.raw_dtype == "FP8_E4M3FN");
        const bool is_e5m2 = (wt.raw_dtype == "F8_E5M2" || wt.raw_dtype == "FP8_E5M2" ||
                              wt.raw_dtype == "F8_E5M2FN" || wt.raw_dtype == "FP8_E5M2FN");
        const bool is_e4m3_fnuz = (wt.raw_dtype == "F8_E4M3FNUZ" || wt.raw_dtype == "FP8_E4M3FNUZ");
        const bool is_e5m2_fnuz = (wt.raw_dtype == "F8_E5M2FNUZ" || wt.raw_dtype == "FP8_E5M2FNUZ");
        if (!is_e4m3 && !is_e5m2 && !is_e4m3_fnuz && !is_e5m2_fnuz) continue;

        const RawStTensor* s_inv = find_raw(name + "_scale_inv");
        const RawStTensor* s_reg = find_raw(name + "_scale");
        const RawStTensor* s_t = s_inv ? s_inv : s_reg;
        if (!s_t && is_e4m3) continue;  // Unscaled E4M3 stays zero-copy DType::FP8_E4M3

        // ModelOpt / Quark / Z.ai GLM-5.4 MXFP8 (group=32, 2D dense & 3D MoE):
        // F8_E4M3 [..., K] + U8/F8_E8M0/UE8M0 [..., K/32] (weight_scale OR weight_scale_inv) -> native DType::MXFP8!
        const RawStTensor* s_mx8 = s_reg ? s_reg : s_inv;
        if (is_e4m3 && s_mx8 &&
            (s_mx8->raw_dtype == "U8" || s_mx8->raw_dtype == "F8_E8M0" ||
             s_mx8->raw_dtype == "FP8_E8M0" || s_mx8->raw_dtype == "UE8M0") &&
            (wt.shape.size() == 2 || wt.shape.size() == 3) && s_mx8->shape.size() == wt.shape.size() &&
            s_mx8->shape.back() * 32 == wt.shape.back()) {
            bool dims_eq = true;
            std::size_t rows = 1u;
            for (std::size_t i = 0; i + 1 < wt.shape.size(); ++i) {
                if (wt.shape[i] != s_mx8->shape[i]) { dims_eq = false; break; }
                rows *= static_cast<std::size_t>(wt.shape[i]);
            }
            if (dims_eq && rows > 0u) {
                const uint32_t K = static_cast<uint32_t>(wt.shape.back());
                const uint32_t sc_cols = K >> 5u;
                const std::size_t rb = static_cast<std::size_t>(K) + sc_cols;
                std::vector<uint8_t> mx8_buf(rows * rb);
                const auto* w_src = static_cast<const uint8_t*>(wt.data);
                const auto* s_src = static_cast<const uint8_t*>(s_mx8->data);
                auto pack_rows = [&](std::size_t r0, std::size_t r1) {
                    for (std::size_t r = r0; r < r1; ++r) {
                        uint8_t* drow = mx8_buf.data() + r * rb;
                        std::memcpy(drow, w_src + r * K, K);
                        std::memcpy(drow + K, s_src + r * sc_cols, sc_cols);
                    }
                };
                if (rows * rb >= 262144u && rows >= 64u) {
                    static ThreadPool mx8_pool;
                    mx8_pool.parallel_for(rows, pack_rows);
                } else {
                    pack_rows(0u, rows);
                }
                push_owned(name, DType::MXFP8, wt.shape, std::move(mx8_buf));
                consumed.insert(name);
                consumed.insert(s_reg ? (name + "_scale") : (name + "_scale_inv"));
                ++n_fp8;
                continue;
            }
        }

        const std::size_t numel = wt.numel();
        std::vector<uint8_t> f16_buf(numel * sizeof(uint16_t));
        auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
        const auto* src = static_cast<const uint8_t*>(wt.data);

        std::array<float, 256> fp8_lut{};
        for (uint32_t q = 0; q < 256u; ++q) {
            if (is_e4m3) fp8_lut[q] = fp8_e4m3_to_f32(static_cast<uint8_t>(q));
            else if (is_e5m2) fp8_lut[q] = fp8_e5m2_to_f32(static_cast<uint8_t>(q));
            else if (is_e4m3_fnuz) fp8_lut[q] = fp8_e4m3fnuz_to_f32(static_cast<uint8_t>(q));
            else fp8_lut[q] = fp8_e5m2fnuz_to_f32(static_cast<uint8_t>(q));
        }

        auto infer_block = [](uint32_t dim, uint32_t sdim, uint32_t cfg_b) noexcept -> uint32_t {
            if (sdim == 0u) return std::max<uint32_t>(1u, cfg_b);
            if (cfg_b > 0u && (dim + cfg_b - 1u) / cfg_b == sdim) return cfg_b;
            return std::max<uint32_t>(1u, (dim + sdim - 1u) / sdim);
        };
        auto decode_scales = [&](const RawStTensor& st) {
            const std::size_t sn = st.numel();
            std::vector<float> v(sn);
            for (std::size_t i = 0; i < sn; ++i) v[i] = read_raw_scalar_f32(st, i);
            return v;
        };
        static ThreadPool fp8_pool;

        if (!s_t) {
            for (std::size_t i = 0; i < numel; ++i) dst16[i] = f32_to_f16(fp8_lut[src[i]]);
        } else if (wt.shape.size() == 2 || wt.shape.size() == 3) {
            const bool is_3d = (wt.shape.size() == 3);
            const uint32_t E = is_3d ? static_cast<uint32_t>(wt.shape[0]) : 1u;
            const uint32_t N = static_cast<uint32_t>(wt.shape[is_3d ? 1 : 0]);
            const uint32_t K = static_cast<uint32_t>(wt.shape[is_3d ? 2 : 1]);
            const std::vector<float> scales = decode_scales(*s_t);
            const bool is_scalar = (scales.size() == 1u);
            const bool is_per_row = (!is_3d && !is_scalar && (s_t->shape.size() == 1u ||
                                     (s_t->shape.size() == 2u && s_t->shape[0] == N && s_t->shape[1] == 1)));
            const bool is_per_exp = (is_3d && !is_scalar && scales.size() == E);
            const uint32_t sb_r = (!is_3d ? ((s_t->shape.size() >= 2) ? static_cast<uint32_t>(s_t->shape[0]) : 1u)
                                          : ((s_t->shape.size() >= 2) ? static_cast<uint32_t>(s_t->shape[1]) : 1u));
            const uint32_t sb_c = (!is_3d ? ((s_t->shape.size() >= 2) ? static_cast<uint32_t>(s_t->shape[1]) : 1u)
                                          : ((s_t->shape.size() >= 3) ? static_cast<uint32_t>(s_t->shape[2]) : 1u));
            const uint32_t br = (!is_scalar && !is_per_row && !is_per_exp) ? infer_block(N, sb_r, cfg.fp8_block_r) : std::max<uint32_t>(1u, cfg.fp8_block_r);
            const uint32_t bc = (!is_scalar && !is_per_row && !is_per_exp) ? infer_block(K, sb_c, cfg.fp8_block_c) : std::max<uint32_t>(1u, cfg.fp8_block_c);
            const float scalar_sc = scales.empty() ? 1.0f : scales[0];
            const std::size_t total_rows = static_cast<std::size_t>(E) * N;

            auto run_rows = [&](std::size_t rb, std::size_t re) {
                for (std::size_t gr = rb; gr < re; ++gr) {
                    const uint32_t e = is_3d ? static_cast<uint32_t>(gr / N) : 0u;
                    const uint32_t r = is_3d ? static_cast<uint32_t>(gr - static_cast<std::size_t>(e) * N)
                                             : static_cast<uint32_t>(gr);
                    const uint8_t* srow = src + gr * K;
                    uint16_t* drow = dst16 + gr * K;
                    if (is_scalar || is_per_row || is_per_exp) {
                        const float sc = is_per_row ? scales[r] : (is_per_exp ? scales[e] : scalar_sc);
                        for (uint32_t c = 0; c < K; ++c) drow[c] = f32_to_f16(fp8_lut[srow[c]] * sc);
                    } else {
                        const uint32_t sr = std::min(r / br, sb_r - 1u);
                        const std::size_t sbase = (static_cast<std::size_t>(e) * sb_r + sr) * sb_c;
                        for (uint32_t cb = 0; cb < K; cb += bc) {
                            const uint32_t sc_idx = std::min(cb / bc, sb_c - 1u);
                            const float sc = scales[sbase + sc_idx];
                            const uint32_t c_end = std::min(K, cb + bc);
                            for (uint32_t c = cb; c < c_end; ++c) {
                                drow[c] = f32_to_f16(fp8_lut[srow[c]] * sc);
                            }
                        }
                    }
                }
            };
            if (numel >= 262144u && total_rows >= 16u) {
                fp8_pool.parallel_for(total_rows, run_rows);
            } else {
                run_rows(0u, total_rows);
            }
        } else {
            const float sc = read_raw_scalar_f32(*s_t, 0);
            for (std::size_t i = 0; i < numel; ++i) dst16[i] = f32_to_f16(fp8_lut[src[i]] * sc);
        }

        push_owned(name, DType::F16, wt.shape, std::move(f16_buf));
        consumed.insert(name);
        if (s_inv) consumed.insert(name + "_scale_inv");
        if (s_reg) consumed.insert(name + "_scale");
        ++n_fp8;
    }

    // ------------------------------------------------------------------
    // 7. AWQ & GPTQ INT4: <prefix>.qweight (I32/U32) + scales + optional qzeros / g_idx
    // ------------------------------------------------------------------
    // AutoAWQ GEMM packs channel order_map[i] = {0, 2, 4, 6, 1, 3, 5, 7}[i] into nibble i;
    // therefore channel `sub` lives at nibble kAwqUnpackNibble[sub]:
    static constexpr uint32_t kAwqUnpackNibble[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    const bool is_awq = (cfg.quant_method == "awq" || cfg.quant_method == "AWQ" ||
                         cfg.quant_method == "awq_marlin" ||
                         ((cfg.quant_method == "auto-round" || cfg.quant_method == "auto_round") &&
                          cfg.quant_format.find("awq") != std::string::npos));

    for (const auto& [qw_name, qw] : raw) {
        if (consumed.count(qw_name)) continue;
        if ((qw.raw_dtype != "I32" && qw.raw_dtype != "U32") || !qw_name.ends_with(".qweight")) continue;

        const std::string prefix = qw_name.substr(0, qw_name.size() - std::strlen(".qweight"));
        const RawStTensor* sc = find_raw(prefix + ".scales");
        const RawStTensor* qz = find_raw(prefix + ".qzeros");
        const RawStTensor* gidx = find_raw(prefix + ".g_idx");
        if (!sc || qw.shape.size() != 2 || sc->shape.size() != 2) continue;

        const uint32_t n_groups = static_cast<uint32_t>(sc->shape[0]);
        const uint32_t N = static_cast<uint32_t>(sc->shape[1]);
        const uint32_t qbits = (cfg.quant_bits == 2u || cfg.quant_bits == 3u || cfg.quant_bits == 8u)
            ? cfg.quant_bits : 4u;
        const uint32_t pf = (qbits == 3u) ? 1u : (32u / qbits);
        const uint32_t qmask = (1u << qbits) - 1u;
        const uint32_t def_z = 1u << (qbits - 1u);
        const bool awq_layout = (qbits != 3u) &&
                                (is_awq || (qbits == 4u && static_cast<uint32_t>(qw.shape[1]) * 8u == N &&
                                            static_cast<uint32_t>(qw.shape[0]) >= n_groups));
        const uint32_t K = (qbits == 3u)
            ? (static_cast<uint32_t>(qw.shape[0]) / 3u) * 32u
            : (awq_layout ? static_cast<uint32_t>(qw.shape[0]) : (static_cast<uint32_t>(qw.shape[0]) * pf));
        const uint32_t group_size = (n_groups > 0 && K >= n_groups) ? (K / n_groups) : cfg.quant_group_size;
        if (N == 0 || K == 0 || group_size == 0) continue;

        const uint32_t pack_cols = (qbits == 3u) ? ((N / 32u) * 3u) : ((N + pf - 1u) / pf);

        std::vector<float> row_f32(K);
        const bool pack_q4k = (qbits == 4u && (K % 256u == 0u));
        const DType out_dt = pack_q4k ? DType::Q4_K : DType::F16;
        const std::size_t row_bytes = dtype_nbytes(out_dt, K);
        std::vector<uint8_t> out_buf(static_cast<std::size_t>(N) * row_bytes);

        for (uint32_t n = 0; n < N; ++n) {
            const uint32_t word_col = n / pf;
            const uint32_t sub = n % pf;
            const uint32_t awq_shift = (qbits == 4u) ? (kAwqUnpackNibble[sub] * 4u) : (sub * qbits);

            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t g = std::min(gidx ? static_cast<uint32_t>(read_unaligned<int32_t>(gidx->data, k))
                                                 : (k / group_size), n_groups - 1u);
                const float scale = read_raw_scalar_f32(*sc, static_cast<std::size_t>(g) * N + n);
                uint32_t q_val = 0;
                uint32_t z_val = def_z;
                if (qbits == 3u) {
                    // AutoGPTQ 3-bit: 32 values packed into 3x uint32 (96 bits) along K
                    const uint32_t blk = k / 32u;
                    const uint32_t bp = (k % 32u) * 3u;
                    const uint32_t wo = bp / 32u;
                    const uint32_t bo = bp % 32u;
                    const uint32_t w0 = read_unaligned<uint32_t>(qw.data, static_cast<std::size_t>(blk * 3u + wo) * N + n);
                    q_val = (w0 >> bo) & 7u;
                    if (bo > 29u) {
                        const uint32_t w1 = read_unaligned<uint32_t>(qw.data, static_cast<std::size_t>(blk * 3u + wo + 1u) * N + n);
                        q_val |= (w1 << (32u - bo)) & 7u;
                    }
                    if (qz && !cfg.quant_sym && qz->shape.size() == 2 && qz->shape[1] > 0) {
                        const uint32_t zcols = static_cast<uint32_t>(qz->shape[1]);
                        const uint32_t nb = n / 32u;
                        const uint32_t zbp = (n % 32u) * 3u;
                        const uint32_t zwo = zbp / 32u;
                        const uint32_t zbo = zbp % 32u;
                        const uint32_t zw0 = read_unaligned<uint32_t>(qz->data, static_cast<std::size_t>(g) * zcols + nb * 3u + zwo);
                        uint32_t zv = (zw0 >> zbo) & 7u;
                        if (zbo > 29u) {
                            const uint32_t zw1 = read_unaligned<uint32_t>(qz->data, static_cast<std::size_t>(g) * zcols + nb * 3u + zwo + 1u);
                            zv |= (zw1 << (32u - zbo)) & 7u;
                        }
                        z_val = zv + (cfg.quant_gptq_v2 ? 0u : 1u);
                    }
                } else if (awq_layout) {
                    const uint32_t w = read_unaligned<uint32_t>(qw.data, static_cast<std::size_t>(k) * pack_cols + word_col);
                    q_val = (w >> awq_shift) & qmask;
                    if (qz) {
                        const uint32_t zw = read_unaligned<uint32_t>(qz->data, static_cast<std::size_t>(g) * pack_cols + word_col);
                        z_val = (zw >> awq_shift) & qmask;
                    }
                } else {
                    const uint32_t w = read_unaligned<uint32_t>(qw.data, static_cast<std::size_t>(k / pf) * N + n);
                    q_val = (w >> ((k % pf) * qbits)) & qmask;
                    if (qz && !cfg.quant_sym) {
                        const uint32_t zw = read_unaligned<uint32_t>(qz->data, static_cast<std::size_t>(g) * pack_cols + word_col);
                        z_val = ((zw >> (sub * qbits)) & qmask) + (cfg.quant_gptq_v2 ? 0u : 1u);
                    }
                }
                row_f32[k] = (static_cast<float>(static_cast<int>(q_val) - static_cast<int>(z_val))) * scale;
            }

            if (pack_q4k) {
                quantize_row_q4_k(row_f32.data(), out_buf.data() + static_cast<std::size_t>(n) * row_bytes, K);
            } else {
                auto* dst16 = reinterpret_cast<uint16_t*>(out_buf.data() + static_cast<std::size_t>(n) * row_bytes);
                for (uint32_t k = 0; k < K; ++k) dst16[k] = f32_to_f16(row_f32[k]);
            }
        }

        push_owned(prefix + ".weight", out_dt, {static_cast<int64_t>(N), static_cast<int64_t>(K)}, std::move(out_buf));
        consumed.insert(qw_name);
        consumed.insert(prefix + ".scales");
        if (qz) consumed.insert(prefix + ".qzeros");
        if (gidx) consumed.insert(prefix + ".g_idx");
        ++n_awq_gptq;
    }

    // ------------------------------------------------------------------
    // 8. MLX Quantized Safetensors:
    //    - MLX MXFP4: <prefix>.weight (U32 [..., K/8]) + <prefix>.scales (U8 E8M0 [..., K/32]), no biases
    //      -> ZERO-LOSS native DType::MXFP4 repack!
    //    - MLX Affine: <prefix>.weight (U32 [N, K/(32/bits)]) + <prefix>.scales + <prefix>.biases (2/4/8-bit)
    // ------------------------------------------------------------------
    for (const auto& [name, wt] : raw) {
        if (consumed.count(name)) continue;
        if (wt.raw_dtype != "U32" || !name.ends_with(".weight") || wt.shape.size() < 2) continue;
        const std::string prefix = name.substr(0, name.size() - std::strlen(".weight"));
        const RawStTensor* sc = find_raw(prefix + ".scales");
        const RawStTensor* bi = find_raw(prefix + ".biases");
        if (!sc || sc->shape.size() != wt.shape.size()) continue;

        // 8a. MLX MXFP4 (no biases, U8/F8_E8M0 scales per 32 elems, U32 packs 8 E2M1 nibbles LE == OCP byte layout)
        if (!bi && (sc->raw_dtype == "U8" || sc->raw_dtype == "F8_E8M0" || sc->raw_dtype == "FP8_E8M0") &&
            wt.nbytes == sc->numel() * 16u) {
            const uint32_t nb_per_row = static_cast<uint32_t>(sc->shape.back());
            const uint32_t K = nb_per_row * 32u;
            std::size_t rows = 1;
            std::vector<int64_t> out_shape;
            bool dims_ok = (nb_per_row > 0 && static_cast<uint64_t>(wt.shape.back()) == static_cast<uint64_t>(nb_per_row) * 4u);
            for (std::size_t i = 0; i + 1 < sc->shape.size(); ++i) {
                if (wt.shape[i] != sc->shape[i] || sc->shape[i] <= 0) dims_ok = false;
                rows *= static_cast<std::size_t>(sc->shape[i]);
                out_shape.push_back(sc->shape[i]);
            }
            out_shape.push_back(static_cast<int64_t>(K));
            if (dims_ok && rows > 0) {
                const std::size_t row_bytes = dtype_nbytes(DType::MXFP4, K);
                std::vector<uint8_t> mx_buf(rows * row_bytes);
                const auto* blk_ptr = static_cast<const uint8_t*>(wt.data);
                const auto* sc_ptr  = static_cast<const uint8_t*>(sc->data);
                for (std::size_t r = 0; r < rows; ++r) {
                    repack_mxfp4_interleaved_to_ggml(blk_ptr + r * (K / 2u),
                                                     sc_ptr + r * nb_per_row,
                                                     mx_buf.data() + r * row_bytes, K);
                }
                push_owned(name, DType::MXFP4, std::move(out_shape), std::move(mx_buf));
                consumed.insert(name);
                consumed.insert(prefix + ".scales");
                ++n_mxfp4;
                continue;
            }
        }

        // 8a2. MLX NVFP4 (no biases, U8/F8_E4M3 scales per 16 elems, U32 packs 8 E2M1 nibbles LE)
        if (!bi && (sc->raw_dtype == "U8" || sc->raw_dtype == "F8_E4M3" || sc->raw_dtype == "FP8_E4M3" ||
                    sc->raw_dtype == "F8_E4M3FN" || sc->raw_dtype == "FP8_E4M3FN") &&
            wt.nbytes == sc->numel() * 8u) {
            const uint32_t nb_per_row = static_cast<uint32_t>(sc->shape.back());
            const uint32_t K = nb_per_row * 16u;
            std::size_t rows = 1;
            std::vector<int64_t> out_shape;
            bool dims_ok = (nb_per_row > 0 && static_cast<uint64_t>(wt.shape.back()) == static_cast<uint64_t>(nb_per_row) * 2u);
            for (std::size_t i = 0; i + 1 < sc->shape.size(); ++i) {
                if (wt.shape[i] != sc->shape[i] || sc->shape[i] <= 0) dims_ok = false;
                rows *= static_cast<std::size_t>(sc->shape[i]);
                out_shape.push_back(sc->shape[i]);
            }
            out_shape.push_back(static_cast<int64_t>(K));
            if (dims_ok && rows > 0) {
                std::vector<uint8_t> f16_buf(rows * K * sizeof(uint16_t));
                auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
                const auto* pk_ptr = static_cast<const uint8_t*>(wt.data);
                const auto* sc_ptr = static_cast<const uint8_t*>(sc->data);
                std::vector<float> row_f32(K);
                for (std::size_t r = 0; r < rows; ++r) {
                    dequantize_nvfp4_planar_row(pk_ptr + r * (K / 2u), sc_ptr + r * nb_per_row,
                                                1.0f, row_f32.data(), K);
                    for (uint32_t c = 0; c < K; ++c) dst16[r * K + c] = f32_to_f16(row_f32[c]);
                }
                push_owned(name, DType::F16, std::move(out_shape), std::move(f16_buf));
                consumed.insert(name);
                consumed.insert(prefix + ".scales");
                ++n_nvfp4;
                continue;
            }
        }

        // 8b. MLX Affine (2/3/4/5/6/8-bit, 2D dense & 3D MoE switch_mlp): U32 weight + scales + biases
        if (!bi || (wt.shape.size() != 2 && wt.shape.size() != 3) || bi->shape != sc->shape) continue;

        std::size_t rows = 1;
        std::vector<int64_t> out_shape;
        bool dims_ok = true;
        for (std::size_t i = 0; i + 1 < wt.shape.size(); ++i) {
            if (wt.shape[i] != sc->shape[i] || wt.shape[i] <= 0) dims_ok = false;
            rows *= static_cast<std::size_t>(wt.shape[i]);
            out_shape.push_back(wt.shape[i]);
        }
        const uint32_t packed_cols = static_cast<uint32_t>(wt.shape.back());
        const uint32_t n_groups = static_cast<uint32_t>(sc->shape.back());
        auto is_valid_mlx_bits = [](uint32_t b) noexcept {
            return b == 2u || b == 3u || b == 4u || b == 5u || b == 6u || b == 8u;
        };
        uint32_t bits = is_valid_mlx_bits(cfg.quant_bits) ? cfg.quant_bits : 4u;
        uint32_t eff_gs_hint = cfg.quant_group_size;
        bool has_override = false;
        if (auto oit = cfg.quant_layer_overrides.find(prefix); oit != cfg.quant_layer_overrides.end()) {
            if (is_valid_mlx_bits(oit->second.first)) bits = oit->second.first;
            if (oit->second.second > 0u) eff_gs_hint = oit->second.second;
            has_override = true;
        }
        const uint64_t total_row_bits = static_cast<uint64_t>(packed_cols) * 32ull;
        if (!has_override && cfg.quant_method == "mlx" && eff_gs_hint > 0u && n_groups > 0u) {
            const uint64_t expected_k = static_cast<uint64_t>(n_groups) * static_cast<uint64_t>(eff_gs_hint);
            if (expected_k > 0u && (total_row_bits % expected_k) == 0u) {
                const uint32_t inferred = static_cast<uint32_t>(total_row_bits / expected_k);
                if (is_valid_mlx_bits(inferred)) bits = inferred;
            }
        }
        const uint32_t mask = (1u << bits) - 1u;
        if (!dims_ok || rows == 0 || packed_cols == 0 || n_groups == 0 || (total_row_bits % bits) != 0) continue;
        const uint32_t K = static_cast<uint32_t>(total_row_bits / bits);
        const uint32_t group_size = (K >= n_groups) ? (K / n_groups) : eff_gs_hint;
        if (K == 0 || group_size == 0) continue;
        out_shape.push_back(static_cast<int64_t>(K));

        std::vector<uint8_t> f16_buf(rows * K * sizeof(uint16_t));
        auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
        for (std::size_t n = 0; n < rows; ++n) {
            const std::size_t w_row_off = n * packed_cols;
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t g = std::min(k / group_size, n_groups - 1u);
                const std::size_t idx = n * n_groups + g;
                const float scale = read_raw_scalar_f32(*sc, idx);
                const float bias  = read_raw_scalar_f32(*bi, idx);
                const uint32_t bit_pos = k * bits;
                const uint32_t w_off = bit_pos / 32u;
                const uint32_t b_off = bit_pos % 32u;
                const uint32_t w0 = read_unaligned<uint32_t>(wt.data, w_row_off + w_off);
                uint32_t q = (w0 >> b_off) & mask;
                if (b_off + bits > 32u && (w_off + 1u) < packed_cols) {
                    const uint32_t w1 = read_unaligned<uint32_t>(wt.data, w_row_off + w_off + 1u);
                    q |= (w1 << (32u - b_off)) & mask;
                }
                dst16[n * K + k] = f32_to_f16(static_cast<float>(q) * scale + bias);
            }
        }
        push_owned(name, DType::F16, std::move(out_shape), std::move(f16_buf));
        consumed.insert(name);
        consumed.insert(prefix + ".scales");
        consumed.insert(prefix + ".biases");
        ++n_mlx;
    }


    // ------------------------------------------------------------------
    // 8b. HQQ (Half-Quadratic Quantization): <prefix>.W_q (U8 / I32 / U32) + scale + zero
    //     Supports 1-bit, 2-bit, 3-bit (10 vals/int32), 4-bit, and 8-bit!
    // ------------------------------------------------------------------
    std::size_t n_hqq = 0;
    for (const auto& [name, wq] : raw) {
        if (consumed.count(name)) continue;
        if ((wq.raw_dtype != "U8" && wq.raw_dtype != "I32" && wq.raw_dtype != "U32") || !name.ends_with(".W_q")) continue;
        const std::string prefix = name.substr(0, name.size() - std::strlen(".W_q"));
        const RawStTensor* sc = find_raw(prefix + ".scale");
        const RawStTensor* zp = find_raw(prefix + ".zero");
        if (!sc || !zp || sc->numel() == 0 || sc->numel() != zp->numel()) continue;

        uint32_t bits = (cfg.quant_bits == 1u || cfg.quant_bits == 2u || cfg.quant_bits == 3u || cfg.quant_bits == 8u)
            ? cfg.quant_bits : ((wq.raw_dtype == "I32" || wq.raw_dtype == "U32") ? 3u : 4u);
        uint32_t group_size = (cfg.quant_group_size > 0) ? cfg.quant_group_size : 64u;
        std::vector<int64_t> out_shape;
        if (const RawStTensor* meta = find_raw(prefix + ".meta"); meta && meta->nbytes > 0) {
            auto mj = parse_json(std::string_view(reinterpret_cast<const char*>(meta->data), meta->nbytes));
            if (mj && mj->is_object()) {
                if (const auto* bv = mj->find("nbits"); bv && bv->is_number()) bits = static_cast<uint32_t>(bv->as_int());
                if (const auto* gv = mj->find("group_size"); gv && gv->is_number() && gv->as_int() > 0) {
                    group_size = static_cast<uint32_t>(gv->as_int());
                }
                if (const auto* sv = mj->find("shape"); sv && sv->is_array()) {
                    for (const auto& d : sv->as_array()) out_shape.push_back(d.as_int());
                }
            }
        }
        if (bits != 1u && bits != 2u && bits != 3u && bits != 4u && bits != 8u) continue;
        uint64_t numel = 0;
        if (out_shape.size() == 2 && out_shape[0] > 0 && out_shape[1] > 0) {
            numel = static_cast<uint64_t>(out_shape[0]) * static_cast<uint64_t>(out_shape[1]);
        } else if (wq.shape.size() == 2 && bits != 3u) {
            const uint32_t mult = 8u / bits;
            out_shape = {wq.shape[0], wq.shape[1] * static_cast<int64_t>(mult)};
            numel = static_cast<uint64_t>(out_shape[0]) * static_cast<uint64_t>(out_shape[1]);
        } else {
            continue;
        }
        const uint64_t need_bytes = (bits == 3u)
            ? (((numel + 9u) / 10u) * 4u)
            : ((numel + (8u / bits) - 1u) / (8u / bits));
        if (numel == 0 || wq.nbytes < need_bytes) continue;

        const std::size_t n_groups = sc->numel();
        const std::size_t eff_gs = std::max<std::size_t>(1u, numel / n_groups);
        if (group_size == 0) group_size = static_cast<uint32_t>(eff_gs);
        std::vector<uint8_t> f16_buf(static_cast<std::size_t>(numel) * sizeof(uint16_t));
        auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
        const auto* src = static_cast<const uint8_t*>(wq.data);
        for (uint64_t i = 0; i < numel; ++i) {
            uint32_t q = 0;
            if (bits == 1u) {
                q = (src[i >> 3] >> (7u - (i & 7u))) & 1u;
            } else if (bits == 2u) {
                q = (src[i >> 2] >> (6u - 2u * (i & 3u))) & 3u;
            } else if (bits == 3u) {
                const uint32_t w = read_unaligned<uint32_t>(wq.data, static_cast<std::size_t>(i / 10u));
                q = (w >> (27u - 3u * static_cast<uint32_t>(i % 10u))) & 7u;
            } else if (bits == 4u) {
                q = ((i & 1u) == 0u) ? ((src[i >> 1] >> 4) & 0x0Fu) : (src[i >> 1] & 0x0Fu);
            } else {
                q = src[i];
            }
            const std::size_t g = std::min<std::size_t>(i / eff_gs, n_groups - 1u);
            const float v = (static_cast<float>(q) - read_raw_scalar_f32(*zp, g)) * read_raw_scalar_f32(*sc, g);
            dst16[i] = f32_to_f16(v);
        }
        push_owned(prefix + ".weight", DType::F16, std::move(out_shape), std::move(f16_buf));
        consumed.insert(name);
        consumed.insert(prefix + ".scale");
        consumed.insert(prefix + ".zero");
        if (find_raw(prefix + ".meta")) consumed.insert(prefix + ".meta");
        ++n_hqq;
    }

    // ------------------------------------------------------------------
    // 8c. BitNet b1.58 HF Safetensors (microsoft/BitNet-b1.58-2B-4T):
    //     <prefix>.weight (U8 [N/4, K]) + <prefix>.weight_scale (F32/F16/BF16 [1] or [N])
    //     Each byte packs 4 ternary weights {-1, 0, +1} across 4 row blocks of N/4.
    // ------------------------------------------------------------------
    std::size_t n_bitnet = 0;
    for (const auto& [name, wt] : raw) {
        if (consumed.count(name)) continue;
        if (wt.raw_dtype != "U8" || wt.shape.size() != 2 || !name.ends_with(".weight")) continue;
        const RawStTensor* sc = find_raw(name + "_scale");
        if (!sc) continue;
        const bool sc_is_float = (sc->raw_dtype == "F32" || sc->raw_dtype == "F16" || sc->raw_dtype == "BF16");
        const uint32_t packed_n = static_cast<uint32_t>(wt.shape[0]);
        const uint32_t N = packed_n * 4u;
        const uint32_t K = static_cast<uint32_t>(wt.shape[1]);
        if (!sc_is_float || N == 0 || K == 0) continue;
        if (cfg.quant_method != "bitnet" && sc->numel() != 1u && sc->numel() != N) continue;

        std::vector<uint8_t> f16_buf(static_cast<std::size_t>(N) * K * sizeof(uint16_t));
        auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
        const auto* src = static_cast<const uint8_t*>(wt.data);
        const bool per_row = (sc->numel() == N);
        const float scalar_sc = per_row ? 1.0f : read_raw_scalar_f32(*sc, 0);
        for (uint32_t r = 0; r < packed_n; ++r) {
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t out_r = j * packed_n + r;
                const float rs = per_row ? read_raw_scalar_f32(*sc, out_r) : scalar_sc;
                for (uint32_t c = 0; c < K; ++c) {
                    const int trit = static_cast<int>((src[static_cast<std::size_t>(r) * K + c] >> (2u * j)) & 3u) - 1;
                    dst16[static_cast<std::size_t>(out_r) * K + c] = f32_to_f16(static_cast<float>(trit) * rs);
                }
            }
        }
        push_owned(name, DType::F16, {static_cast<int64_t>(N), static_cast<int64_t>(K)}, std::move(f16_buf));
        consumed.insert(name);
        consumed.insert(name + "_scale");
        ++n_bitnet;
    }

    // ------------------------------------------------------------------
    // 8d. Optimum-Quanto: <prefix>.weight._data (I8 or packed U8 4-bit)
    //     + <prefix>.weight._scale + optional <prefix>.weight._shift
    // ------------------------------------------------------------------
    std::size_t n_quanto = 0;
    for (const auto& [name, dt_t] : raw) {
        if (consumed.count(name)) continue;
        if (!name.ends_with("._data") || dt_t.shape.size() != 2) continue;
        const std::string base = name.substr(0, name.size() - std::strlen("._data"));
        const RawStTensor* sc = find_raw(base + "._scale");
        if (!sc || sc->numel() == 0) continue;
        const RawStTensor* sh = find_raw(base + "._shift");

        const uint32_t N = static_cast<uint32_t>(dt_t.shape[0]);
        if (dt_t.raw_dtype == "I8") {
            const uint32_t K = static_cast<uint32_t>(dt_t.shape[1]);
            const uint32_t n_groups = (sc->shape.size() >= 2 && sc->shape[1] > 0) ? static_cast<uint32_t>(sc->shape[1]) : 1u;
            const uint32_t gs = (K >= n_groups && n_groups > 0) ? (K / n_groups) : K;
            std::vector<uint8_t> f16_buf(static_cast<std::size_t>(N) * K * sizeof(uint16_t));
            auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
            const auto* src = static_cast<const int8_t*>(dt_t.data);
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t c = 0; c < K; ++c) {
                    const uint32_t g = std::min(c / std::max(1u, gs), n_groups - 1u);
                    const std::size_t si = (sc->numel() == 1u) ? 0u
                        : ((sc->numel() == N) ? r : std::min<std::size_t>(static_cast<std::size_t>(r) * n_groups + g, sc->numel() - 1u));
                    const float s = read_raw_scalar_f32(*sc, si);
                    const float shift = sh ? read_raw_scalar_f32(*sh, std::min(si, sh->numel() - 1u)) : 0.0f;
                    dst16[static_cast<std::size_t>(r) * K + c] =
                        f32_to_f16(static_cast<float>(src[static_cast<std::size_t>(r) * K + c]) * s - shift);
                }
            }
            push_owned(base, DType::F16, {static_cast<int64_t>(N), static_cast<int64_t>(K)}, std::move(f16_buf));
            consumed.insert(name);
            consumed.insert(base + "._scale");
            if (sh) consumed.insert(base + "._shift");
            ++n_quanto;
        } else if (dt_t.raw_dtype == "U8") {
            // Packed 4-bit Quanto (2 nibbles/byte, low nibble first): out = q * scale - shift
            const uint32_t packed_k = static_cast<uint32_t>(dt_t.shape[1]);
            const uint32_t K = packed_k * 2u;
            const uint32_t n_groups = (sc->shape.size() >= 2 && sc->shape[1] > 0) ? static_cast<uint32_t>(sc->shape[1]) : 1u;
            const uint32_t gs = (K >= n_groups && n_groups > 0) ? (K / n_groups) : K;
            std::vector<uint8_t> f16_buf(static_cast<std::size_t>(N) * K * sizeof(uint16_t));
            auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
            const auto* src = static_cast<const uint8_t*>(dt_t.data);
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t c = 0; c < K; ++c) {
                    const uint8_t pk = src[static_cast<std::size_t>(r) * packed_k + (c >> 1)];
                    const uint32_t q = ((c & 1u) == 0u) ? (pk & 0x0Fu) : (pk >> 4);
                    const uint32_t g = std::min(c / std::max(1u, gs), n_groups - 1u);
                    const std::size_t si = (sc->numel() == 1u) ? 0u
                        : ((sc->numel() == N) ? r : std::min<std::size_t>(static_cast<std::size_t>(r) * n_groups + g, sc->numel() - 1u));
                    const float s = read_raw_scalar_f32(*sc, si);
                    const float shift = sh ? read_raw_scalar_f32(*sh, std::min(si, sh->numel() - 1u)) : 0.0f;
                    dst16[static_cast<std::size_t>(r) * K + c] = f32_to_f16(static_cast<float>(q) * s - shift);
                }
            }
            push_owned(base, DType::F16, {static_cast<int64_t>(N), static_cast<int64_t>(K)}, std::move(f16_buf));
            consumed.insert(name);
            consumed.insert(base + "._scale");
            if (sh) consumed.insert(base + "._shift");
            ++n_quanto;
        }
    }

    // ------------------------------------------------------------------
    // 8d2. EETQ per-channel INT8: <prefix>.weight (U8 [N, K], offset -128) + <prefix>.weight_scales (F16/BF16/F32 [N])
    // ------------------------------------------------------------------
    std::size_t n_eetq = 0;
    for (const auto& [name, wt] : raw) {
        if (consumed.count(name)) continue;
        if (wt.raw_dtype != "U8" || !name.ends_with(".weight") || wt.shape.size() != 2) continue;
        const std::string prefix = name.substr(0, name.size() - std::strlen(".weight"));
        const RawStTensor* sc = find_raw(prefix + ".weight_scales");
        if (!sc) continue;
        const uint32_t N = static_cast<uint32_t>(wt.shape[0]);
        const uint32_t K = static_cast<uint32_t>(wt.shape[1]);
        if (N == 0 || K == 0 || sc->numel() < N) continue;
        const auto* src = static_cast<const uint8_t*>(wt.data);
        std::vector<uint8_t> f16_buf(static_cast<std::size_t>(N) * K * sizeof(uint16_t));
        auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
        for (uint32_t r = 0; r < N; ++r) {
            const float rs = read_raw_scalar_f32(*sc, r);
            for (uint32_t c = 0; c < K; ++c) {
                const int q = static_cast<int>(src[static_cast<std::size_t>(r) * K + c]) - 128;
                dst16[static_cast<std::size_t>(r) * K + c] = f32_to_f16(static_cast<float>(q) * rs);
            }
        }
        push_owned(name, DType::F16, wt.shape, std::move(f16_buf));
        consumed.insert(name);
        consumed.insert(prefix + ".weight_scales");
        ++n_eetq;
    }

    // ------------------------------------------------------------------
    // 8e. Marlin pre-packed INT4 (IST-DASLab/Marlin & NeuralMagic *-marlin):
    //     <prefix>.B (I32/U32 [K/16, N*2]) + <prefix>.s (F16/BF16/F32 [n_groups, N])
    // ------------------------------------------------------------------
    std::size_t n_marlin = 0;
    for (const auto& [name, bt] : raw) {
        if (consumed.count(name)) continue;
        if ((bt.raw_dtype != "I32" && bt.raw_dtype != "U32") || !name.ends_with(".B") || bt.shape.size() != 2) continue;
        const std::string prefix = name.substr(0, name.size() - std::strlen(".B"));
        const RawStTensor* st = find_raw(prefix + ".s");
        if (!st || st->shape.size() != 2) continue;
        const uint32_t kt_cnt = static_cast<uint32_t>(bt.shape[0]);
        const uint32_t K = kt_cnt * 16u;
        const uint32_t N = static_cast<uint32_t>(st->shape[1]);
        const uint32_t n_groups = static_cast<uint32_t>(st->shape[0]);
        if (K == 0 || N == 0 || n_groups == 0 || (N % 64u) != 0 ||
            static_cast<uint32_t>(bt.shape[1]) != N * 2u) {
            continue;
        }

        // Build Marlin 16x64 tile permutation & scale inverse permutation.
        std::array<uint16_t, 1024> perm{};
        {
            std::array<uint16_t, 1024> raw_perm{};
            std::size_t pi = 0;
            for (uint32_t i = 0; i < 32u; ++i) {
                const uint32_t col = i / 4u;
                uint16_t p1[8];
                std::size_t k1 = 0;
                for (uint32_t blk = 0; blk < 2u; ++blk) {
                    const uint32_t rbase = 2u * (i % 4u);
                    const uint32_t rows4[4] = {rbase, rbase + 1u, rbase + 8u, rbase + 9u};
                    for (uint32_t rr : rows4) {
                        p1[k1++] = static_cast<uint16_t>(16u * rr + col + 8u * blk);
                    }
                }
                for (uint32_t j = 0; j < 4u; ++j) {
                    for (uint32_t m = 0; m < 8u; ++m) {
                        raw_perm[pi++] = static_cast<uint16_t>(p1[m] + 256u * j);
                    }
                }
            }
            static constexpr uint32_t kInter[8] = {0, 2, 4, 6, 1, 3, 5, 7};
            for (uint32_t g = 0; g < 128u; ++g) {
                for (uint32_t j = 0; j < 8u; ++j) {
                    perm[g * 8u + j] = raw_perm[g * 8u + kInter[j]];
                }
            }
        }
        std::vector<float> s_orig(static_cast<std::size_t>(n_groups) * N, 1.0f);
        if (n_groups > 1u) {
            std::array<uint32_t, 64> sp{};
            for (uint32_t i = 0; i < 8u; ++i) {
                for (uint32_t j = 0; j < 8u; ++j) sp[i * 8u + j] = i + 8u * j;
            }
            for (uint32_t g = 0; g < n_groups; ++g) {
                for (uint32_t blk = 0; blk < N / 64u; ++blk) {
                    for (uint32_t p = 0; p < 64u; ++p) {
                        s_orig[static_cast<std::size_t>(g) * N + blk * 64u + sp[p]] =
                            read_raw_scalar_f32(*st, static_cast<std::size_t>(g) * N + blk * 64u + p);
                    }
                }
            }
        } else {
            static constexpr uint32_t kOff[8] = {0, 1, 8, 9, 16, 17, 24, 25};
            std::array<uint32_t, 32> sps{};
            for (uint32_t i = 0; i < 4u; ++i) {
                for (uint32_t j = 0; j < 8u; ++j) sps[i * 8u + j] = 2u * i + kOff[j];
            }
            for (uint32_t blk = 0; blk < N / 32u; ++blk) {
                for (uint32_t p = 0; p < 32u; ++p) {
                    s_orig[blk * 32u + sps[p]] = read_raw_scalar_f32(*st, blk * 32u + p);
                }
            }
        }

        const uint32_t group_size = std::max(1u, K / n_groups);
        std::vector<uint8_t> f16_buf(static_cast<std::size_t>(N) * K * sizeof(uint16_t));
        auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
        const uint32_t nt_cnt = N / 64u;
        const uint32_t b_cols = N * 2u;
        for (uint32_t kt = 0; kt < kt_cnt; ++kt) {
            for (uint32_t nt = 0; nt < nt_cnt; ++nt) {
                for (uint32_t w = 0; w < 128u; ++w) {
                    const uint32_t word = read_unaligned<uint32_t>(bt.data, static_cast<std::size_t>(kt) * b_cols + nt * 128u + w);
                    for (uint32_t b = 0; b < 8u; ++b) {
                        const int q = static_cast<int>((word >> (4u * b)) & 0x0Fu) - 8;
                        const uint32_t p = perm[w * 8u + b];
                        const uint32_t sub = p / 256u;
                        const uint32_t rem = p % 256u;
                        const uint32_t r_in = rem / 16u;
                        const uint32_t c_in = rem % 16u;
                        const uint32_t k = kt * 16u + r_in;
                        const uint32_t n = nt * 64u + sub * 16u + c_in;
                        const uint32_t g = std::min(k / group_size, n_groups - 1u);
                        dst16[static_cast<std::size_t>(n) * K + k] =
                            f32_to_f16(static_cast<float>(q) * s_orig[static_cast<std::size_t>(g) * N + n]);
                    }
                }
            }
        }
        push_owned(prefix + ".weight", DType::F16, {static_cast<int64_t>(N), static_cast<int64_t>(K)}, std::move(f16_buf));
        consumed.insert(name);
        consumed.insert(prefix + ".s");
        ++n_marlin;
    }

    // ------------------------------------------------------------------
    // 9. Pass through remaining standard zero-copy mmap tensors
    // ------------------------------------------------------------------
    for (const auto& [name, rt] : raw) {
        if (consumed.count(name)) continue;
        if (is_auxiliary_quant_tensor(name)) continue;
        DType dt = DType::F32;
        if (!try_native_safetensors_dtype(rt.raw_dtype, dt)) {
            if (rt.raw_dtype == "I16" || rt.raw_dtype == "U16" || rt.raw_dtype == "U8" ||
                rt.raw_dtype == "U32" || rt.raw_dtype == "I64" || rt.raw_dtype == "U64" ||
                rt.raw_dtype == "F64" || rt.raw_dtype == "BOOL") {
                const std::size_t n = rt.numel();
                std::vector<uint8_t> f32_buf(n * sizeof(float));
                auto* dst = reinterpret_cast<float*>(f32_buf.data());
                for (std::size_t i = 0; i < n; ++i) dst[i] = read_raw_scalar_f32(rt, i);
                push_owned(name, DType::F32, rt.shape, std::move(f32_buf));
            }
            continue;
        }
        // Guarantee natural element alignment (zero-copy when already aligned, owned copy only if unaligned).
        const std::size_t req_align = (dt == DType::F32 || dt == DType::I32) ? 4u
                                    : (dt == DType::F16 || dt == DType::BF16) ? 2u : 1u;
        if ((reinterpret_cast<std::uintptr_t>(rt.data) & (req_align - 1u)) != 0u && rt.nbytes > 0) {
            const auto* p = static_cast<const uint8_t*>(rt.data);
            push_owned(name, dt, rt.shape, std::vector<uint8_t>(p, p + rt.nbytes));
        } else {
            WeightTensor wt;
            wt.name = name;
            wt.dtype = dt;
            wt.shape = rt.shape;
            wt.data = rt.data;
            wt.nbytes = rt.nbytes;
            archive.tensors.emplace(wt.name, std::move(wt));
        }
    }

    if (n_mxfp4 || n_nvfp4 || n_ct_pack || n_w8a8 || n_fp8 || n_awq_gptq || n_mlx || n_exl3 || n_exl2 || n_bnb || n_hqq || n_bitnet || n_quanto || n_eetq || n_marlin) {
        SI_LOG_INFO("Unpacked HF quantized weights: mxfp4=%zu nvfp4=%zu ct_pack=%zu w8a8=%zu fp8=%zu awq_gptq=%zu mlx=%zu exl3=%zu exl2=%zu bnb=%zu hqq=%zu bitnet=%zu quanto=%zu eetq=%zu marlin=%zu",
                    n_mxfp4, n_nvfp4, n_ct_pack, n_w8a8, n_fp8, n_awq_gptq, n_mlx, n_exl3, n_exl2, n_bnb, n_hqq, n_bitnet, n_quanto, n_eetq, n_marlin);
    }
    return Status::ok();
}

Status decode_exl3_trellis_f16(const uint8_t* trellis_data,
                               const float* suh_f32,
                               const float* svh_f32,
                               uint32_t K,
                               uint32_t N,
                               uint32_t k2,
                               bool output_major_tiles,
                               uint16_t* dst_f16) {
    if (!trellis_data || !suh_f32 || !svh_f32 || !dst_f16 ||
        K == 0 || N == 0 || (K % 128u) != 0 || (N % 128u) != 0 || !exl3_k2_valid(k2)) {
        return Status::invalid_argument("Invalid EXL3 trellis geometry or bitrate");
    }
    const auto exl3_perm = make_exl3_perm();
    const uint32_t kt = K / 16u;
    const uint32_t nt = N / 16u;
    const uint32_t nw = 4u * k2;
    std::vector<double> w(static_cast<std::size_t>(K) * N, 0.0);

    for (uint32_t ti = 0; ti < kt; ++ti) {
        for (uint32_t tj = 0; tj < nt; ++tj) {
            const std::size_t tile_idx = output_major_tiles
                ? (static_cast<std::size_t>(tj) * kt + ti)
                : (static_cast<std::size_t>(ti) * nt + tj);
            const std::size_t tile_u32_off = tile_idx * nw;
            for (uint32_t step = 0; step < 256u; ++step) {
                uint32_t e = 0;
                if ((k2 % 2u) == 0u) {
                    e = (step + 1u) * (k2 / 2u);
                } else {
                    const uint32_t ka = k2 / 2u;
                    e = ((step + 1u) / 2u) * k2 + ((step % 2u == 0u) ? ka : 0u);
                }
                const uint32_t hi = (e - 1u) / 32u;
                const uint32_t sh = (hi + 1u) * 32u - e;
                uint32_t v = read_unaligned<uint32_t>(trellis_data, tile_u32_off + hi) >> sh;
                if (sh > 16u) {
                    const uint32_t lo2 = (hi + nw - 1u) % nw;
                    v |= read_unaligned<uint32_t>(trellis_data, tile_u32_off + lo2) << (32u - sh);
                }
                const uint16_t state = static_cast<uint16_t>(v & 0xFFFFu);
                const uint16_t rc = exl3_perm[step];
                const uint32_t r = rc >> 4;
                const uint32_t c = rc & 15u;
                w[(static_cast<std::size_t>(ti) * 16u + r) * N + (static_cast<std::size_t>(tj) * 16u + c)] =
                    static_cast<double>(exl3_mul1_value(state));
            }
        }
    }

    std::array<double, 128> col_buf{};
    for (uint32_t kb = 0; kb < K; kb += 128u) {
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t i = 0; i < 128u; ++i) col_buf[i] = w[static_cast<std::size_t>(kb + i) * N + n];
            fwht_norm_double(col_buf.data(), 128u);
            for (uint32_t i = 0; i < 128u; ++i) {
                w[static_cast<std::size_t>(kb + i) * N + n] = col_buf[i] * static_cast<double>(suh_f32[kb + i]);
            }
        }
    }

    for (uint32_t k = 0; k < K; ++k) {
        double* row = w.data() + static_cast<std::size_t>(k) * N;
        for (uint32_t nb = 0; nb < N; nb += 128u) {
            fwht_norm_double(row + nb, 128u);
        }
        for (uint32_t n = 0; n < N; ++n) row[n] *= static_cast<double>(svh_f32[n]);
    }

    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t k = 0; k < K; ++k) {
            dst_f16[static_cast<std::size_t>(n) * K + k] =
                f32_to_f16(static_cast<float>(w[static_cast<std::size_t>(k) * N + n]));
        }
    }
    return Status::ok();
}

void parse_mistral_params_json(const JsonValue& root, ModelConfig& cfg) {
    if (!root.is_object()) return;
    auto read_u32 = [&](const JsonValue& obj, const char* k, uint32_t& dst) {
        if (const auto* v = obj.find(k); v && v->is_number()) {
            dst = static_cast<uint32_t>(v->as_int());
        }
    };
    auto read_f32 = [&](const JsonValue& obj, const char* k, float& dst) {
        if (const auto* v = obj.find(k); v && v->is_number()) {
            dst = static_cast<float>(v->as_double());
        }
    };
    cfg.arch = "mistral";
    read_u32(root, "dim", cfg.hidden_size);
    read_u32(root, "n_layers", cfg.num_layers);
    read_u32(root, "n_heads", cfg.num_heads);
    read_u32(root, "n_kv_heads", cfg.num_kv_heads);
    read_u32(root, "head_dim", cfg.head_dim);
    read_u32(root, "hidden_dim", cfg.intermediate_size);
    read_u32(root, "vocab_size", cfg.vocab_size);
    read_u32(root, "max_seq_len", cfg.max_seq_len);
    read_f32(root, "norm_eps", cfg.rms_norm_eps);
    read_f32(root, "rope_theta", cfg.rope_theta);
    if (const auto* moe = root.find("moe"); moe && moe->is_object()) {
        read_u32(*moe, "num_experts", cfg.num_experts);
        read_u32(*moe, "num_experts_per_tok", cfg.num_experts_per_tok);
        read_u32(*moe, "num_shared_experts", cfg.shared_expert_intermediate_size);
    }
    if (cfg.num_kv_heads == 0) cfg.num_kv_heads = cfg.num_heads;
    if (cfg.head_dim == 0 && cfg.num_heads > 0) cfg.head_dim = cfg.hidden_size / cfg.num_heads;
    if (cfg.moe_intermediate_size == 0) cfg.moe_intermediate_size = cfg.intermediate_size;
}

void parse_hf_config_json(const JsonValue& root, ModelConfig& cfg) {
    if (!root.is_object()) return;

    // Unwrap multimodal text_config / llm_config / lm_config (e.g. MuseGlimmer, Gemma3/4, VLMs)
    const JsonValue* text_cfg = root.find("text_config");
    if (!text_cfg || !text_cfg->is_object()) text_cfg = root.find("llm_config");
    if (!text_cfg || !text_cfg->is_object()) text_cfg = root.find("lm_config");
    const JsonValue& text_root = text_cfg ? *text_cfg : root;

    auto map_arch = [&](const std::string& m) {
        if (m == "qwen3_moe") cfg.arch = "qwen3moe";
        else if (m == "qwen2_moe") cfg.arch = "qwen2moe";
        else if (m == "qwen3_next") cfg.arch = "qwen3next";
        else if (m == "qwen3_5" || m == "qwen3_5_text") cfg.arch = "qwen35";
        else if (m == "qwen3_5_moe" || m == "qwen3_5_moe_text") cfg.arch = "qwen35moe";
        else if (m == "qwen4_moe") cfg.arch = "qwen4exp";
        else if (m == "qwen3") cfg.arch = "qwen3";
        else if (m == "qwen2") cfg.arch = "qwen2";
        else if (m == "gemma4_text" || m == "gemma4" || m == "gemma4_unified" || m == "gemma4_unified_text") cfg.arch = "gemma4";
        else if (m == "gemma3_text" || m == "gemma3" || m == "gemma3n_text" || m == "gemma3n") cfg.arch = "gemma3";
        else if (m == "gemma2") cfg.arch = "gemma2";
        else if (m == "gemma") cfg.arch = "gemma";
        else if (m == "mistral" || m == "mixtral" || m == "mistral3" || m == "ministral" || m == "ministral3") cfg.arch = "mistral";
        else if (m == "llama4" || m == "llama4_text") cfg.arch = "llama4";
        else if (m == "glm4_moe" || m == "glm4_moe_lite" || m == "glm_moe_dsa" || m == "glm_moe_dsa_text" || m == "glm5") cfg.arch = "glm4moe";
        else if (m == "glm5_next" || m == "glm5_next_text" || m == "glm_5_3" || m == "glm_5_3_flash" || m == "glm5_3" || m == "glm5_3_flash") cfg.arch = "glm5_next";
        else if (m == "glm_loop" || m == "glm_loop_text" || m == "glm_5_4" || m == "glm5_4") cfg.arch = "glm_loop";
        else if (m == "deepseek_v4" || m == "deepseek_v41" || m == "deepseek_v41_text" || m == "deepseek_v4_1") cfg.arch = "deepseek_v41";
        else if (m == "deepseek_v2" || m == "deepseek_v3" || m == "deepseek_v32" || m == "deepseek_r1" || m == "kimi_k2" || m == "kimi_k2_5") cfg.arch = "deepseek2";
        else if (m == "kimi_k3" || m == "kimi-k3" || m == "kimi_k3_text" || m == "kimi_linear") cfg.arch = "kimi_k3";
        else if (m == "minimax_m2" || m == "minimax_text_01" || m == "minimax") cfg.arch = "minimax_m2";
        else if (m == "minimax_m3" || m == "minimax_m3_text" || m == "minimax_m3_vl" || m == "minimax_m3_vl_text" ||
                 m == "minimax_m3_sparse" || m == "minimax_m3_1" || m == "minimax_m31" ||
                 m == "minimax_m3_flash" || m == "minimax_m3_1_flash") cfg.arch = "minimax_m3";
        else if (m == "minimax_m4" || m == "minimax_m4_text" || m == "minimax_m4_vl" || m == "minimax_m4_vl_text" || m == "msa2") cfg.arch = "minimax_m4";
        else if (m == "olmo2") cfg.arch = "olmo2";
        else if (m == "olmo3") cfg.arch = "olmo3";
        else if (m == "ernie4_5" || m == "ernie4_5_moe") cfg.arch = "ernie4_5";
        else if (m == "exaone4") cfg.arch = "exaone4";
        else if (m == "seed_oss") cfg.arch = "llama";
        else if (m == "muse_glimmer" || m == "muse_glimmer_text" || m == "museglimmer") cfg.arch = "museglimmer";
        else if (m == "inkling2" || m == "inkling2_loop" || m == "inkling2_text") cfg.arch = "inkling2";
        else if (m == "hy_v4_flash" || m == "hy_v4_flash_text") cfg.arch = "hy_v4_flash";
        else if (m == "bailing_moe" || m == "bailing_moe_v3") cfg.arch = "deepseek2";
        else if (m == "cohere2") cfg.arch = "cohere";
        else if (m == "granitemoe" || m == "granitemoehybrid") cfg.arch = "granite";
        else if (m == "bert" || m == "electra" || m == "mpnet" || m == "distilbert") cfg.arch = "bert";
        else if (m == "roberta" || m == "camembert") cfg.arch = "roberta";
        else if (m == "xlm-roberta" || m == "xlm_roberta") cfg.arch = "xlm-roberta";
        else if (m == "xlm-roberta-lora" || m == "xlm_roberta_lora" || m == "jina_embeddings_v3") cfg.arch = "jina_v3";
        else if (m == "jina_bert" || m == "jina-bert" || m == "jina_bert_v2") cfg.arch = "jina_bert";
        else if (m == "nomic_bert" || m == "nomic-bert" || m == "gte" || m == "new") cfg.arch = "nomic_bert";
        else if (m == "modernbert" || m == "modern_bert") cfg.arch = "modernbert";
        else if (m == "jina_reranker_v3" || m == "jina_for_ranking") cfg.arch = "qwen3";
        else cfg.arch = m;
    };
    if (text_cfg) {
        if (const auto* mt2 = text_root.find("model_type"); mt2 && mt2->is_string()) {
            map_arch(mt2->as_string());
        } else if (const auto* mt = root.find("model_type"); mt && mt->is_string()) {
            map_arch(mt->as_string());
        }
    } else if (const auto* mt = root.find("model_type"); mt && mt->is_string()) {
        map_arch(mt->as_string());
    }

    auto find_cfg = [&](const char* k) -> const JsonValue* {
        if (const auto* v = text_root.find(k)) return v;
        if (&text_root != &root) return root.find(k);
        return nullptr;
    };
    auto read_u32 = [&](const char* k, uint32_t& dst) {
        if (const auto* v = find_cfg(k); v && v->is_number()) {
            dst = static_cast<uint32_t>(v->as_int());
        }
    };
    auto read_f32 = [&](const char* k, float& dst) {
        if (const auto* v = find_cfg(k); v && v->is_number()) {
            dst = static_cast<float>(v->as_double());
        }
    };

    read_u32("vocab_size", cfg.vocab_size);
    read_u32("dim", cfg.hidden_size);
    read_u32("hidden_size", cfg.hidden_size);
    read_u32("intermediate_size", cfg.intermediate_size);
    uint32_t explicit_dense_ff = 0u;
    read_u32("dense_intermediate_size", explicit_dense_ff);
    read_u32("n_layers", cfg.num_layers);
    read_u32("num_hidden_layers", cfg.num_layers);
    read_u32("n_heads", cfg.num_heads);
    read_u32("num_attention_heads", cfg.num_heads);
    read_u32("num_key_value_heads", cfg.num_kv_heads);
    read_u32("head_dim", cfg.head_dim);
    read_u32("max_position_embeddings", cfg.max_seq_len);
    read_f32("rms_norm_eps", cfg.rms_norm_eps);
    read_f32("layer_norm_eps", cfg.layer_norm_eps);
    if (find_cfg("rms_norm_eps") == nullptr && cfg.layer_norm_eps > 0.0f) {
        cfg.rms_norm_eps = cfg.layer_norm_eps;
    }
    read_f32("post_norm_eps", cfg.post_norm_eps);
    read_f32("qk_scale_factor", cfg.qk_scale_factor);
    read_f32("output_multiplier", cfg.output_multiplier);
    read_f32("logit_scale", cfg.output_multiplier);
    if (const auto* ls = find_cfg("logits_scaling"); ls && ls->is_number() && ls->as_double() > 0.0) {
        cfg.output_multiplier = static_cast<float>(1.0 / ls->as_double());
    }
    if (const auto* em = find_cfg("embedding_multiplier"); em && em->is_number() && em->as_double() > 0.0) {
        cfg.embedding_scale = static_cast<float>(em->as_double());
    }
    if (const auto* rm = find_cfg("residual_multiplier"); rm && rm->is_number() && rm->as_double() > 0.0) {
        cfg.residual_multiplier = static_cast<float>(rm->as_double());
    }
    if (const auto* am = find_cfg("attention_multiplier"); am && am->is_number() && am->as_double() > 0.0) {
        cfg.attn_scale = static_cast<float>(am->as_double());
    }
    if (const auto* qpas = find_cfg("query_pre_attn_scalar"); qpas && qpas->is_number() && qpas->as_double() > 0.0 && cfg.attn_scale == 0.0f) {
        cfg.attn_scale = static_cast<float>(1.0 / std::sqrt(qpas->as_double()));
    }
    read_f32("rope_theta", cfg.rope_theta);
    if (const auto* lrt = find_cfg("layer_rope_theta"); lrt && lrt->is_array()) {
        cfg.layer_rope_theta.clear();
        cfg.layer_rope_theta.reserve(lrt->as_array().size());
        for (const auto& item : lrt->as_array()) {
            cfg.layer_rope_theta.push_back(item.is_number() ? static_cast<float>(item.as_double()) : 0.0f);
        }
    }

    if (const auto* rp = find_cfg("rope_parameters"); rp && rp->is_object()) {
        if (const auto* rt = rp->find("rope_theta"); rt && rt->is_number()) {
            cfg.rope_theta = static_cast<float>(rt->as_double());
        }
        if (const auto* prf = rp->find("partial_rotary_factor"); prf && prf->is_number() && cfg.head_dim > 0) {
            const float f = static_cast<float>(prf->as_double());
            if (f > 0.0f && f < 1.0f) cfg.rope_dim = static_cast<uint32_t>(std::lround(cfg.head_dim * f));
        }
    }
    if (const auto* prf = find_cfg("partial_rotary_factor"); prf && prf->is_number() && cfg.head_dim > 0 && cfg.rope_dim == 0) {
        const float f = static_cast<float>(prf->as_double());
        if (f > 0.0f && f < 1.0f) cfg.rope_dim = static_cast<uint32_t>(std::lround(cfg.head_dim * f));
    }
    if (cfg.rope_dim == 0) {
        read_u32("rotary_dim", cfg.rope_dim);
    }

    // YaRN RoPE scaling (DeepSeek-V2/V3/R1/V3.1/V3.2, Kimi-K2, GLM-5, Qwen)
    if (const auto* rs = find_cfg("rope_scaling"); rs && rs->is_object()) {
        std::string rtype;
        if (const auto* rt = rs->find("type"); rt && rt->is_string()) rtype = rt->as_string();
        else if (const auto* rt2 = rs->find("rope_type"); rt2 && rt2->is_string()) rtype = rt2->as_string();
        if (rtype == "yarn") {
            if (const auto* f = rs->find("factor"); f && f->is_number()) cfg.rope_yarn_factor = static_cast<float>(f->as_double());
            if (const auto* bf = rs->find("beta_fast"); bf && bf->is_number()) cfg.rope_yarn_beta_fast = static_cast<float>(bf->as_double());
            if (const auto* bs = rs->find("beta_slow"); bs && bs->is_number()) cfg.rope_yarn_beta_slow = static_cast<float>(bs->as_double());
            if (const auto* ms = rs->find("mscale"); ms && ms->is_number()) cfg.rope_yarn_mscale = static_cast<float>(ms->as_double());
            if (const auto* msa = rs->find("mscale_all_dim"); msa && msa->is_number()) cfg.rope_yarn_mscale_all_dim = static_cast<float>(msa->as_double());
            if (const auto* om = rs->find("original_max_position_embeddings"); om && om->is_number()) cfg.rope_orig_max_seq_len = static_cast<uint32_t>(om->as_int());
        }
    }

    read_u32("num_experts", cfg.num_experts);
    read_u32("num_local_experts", cfg.num_experts);
    read_u32("n_routed_experts", cfg.num_experts);
    read_u32("num_experts_per_tok", cfg.num_experts_per_tok);
    read_u32("n_activated_experts", cfg.num_experts_per_tok);
    read_u32("top_k_experts", cfg.num_experts_per_tok);
    read_u32("n_group", cfg.moe_n_group);
    read_u32("topk_group", cfg.moe_topk_group);
    read_u32("moe_intermediate_size", cfg.moe_intermediate_size);
    read_u32("moe_inter_dim", cfg.moe_intermediate_size);
    if (explicit_dense_ff > 0u) {
        if (cfg.moe_intermediate_size == 0u && cfg.intermediate_size > 0u) {
            cfg.moe_intermediate_size = cfg.intermediate_size;
        }
        cfg.intermediate_size = explicit_dense_ff;
    }
    read_u32("shared_expert_intermediate_size", cfg.shared_expert_intermediate_size);
    read_u32("shared_intermediate_size", cfg.shared_expert_intermediate_size);
    read_u32("moe_shared_expert_intermediate_size", cfg.shared_expert_intermediate_size);
    read_u32("moe_latent_size", cfg.moe_latent_size);
    if (cfg.moe_latent_size == 0u) read_u32("moe_latent_dim", cfg.moe_latent_size);
    if (cfg.moe_latent_size == 0u) read_u32("latent_dim", cfg.moe_latent_size);
    uint32_t n_shared_experts = 0u;
    read_u32("n_shared_experts", n_shared_experts);
    if (n_shared_experts > 0u && cfg.shared_expert_intermediate_size == 0u) {
        const uint32_t eff_moe_ff = (cfg.moe_intermediate_size > 0u) ? cfg.moe_intermediate_size : cfg.intermediate_size;
        if (eff_moe_ff > 0u) cfg.shared_expert_intermediate_size = n_shared_experts * eff_moe_ff;
    }
    const JsonValue* sf = find_cfg("scoring_func");
    if (!sf) sf = find_cfg("score_func");
    if (sf && sf->is_string()) {
        const auto& sfs = sf->as_string();
        if (sfs == "sigmoid") {
            cfg.expert_gating_sigmoid = true;
            cfg.expert_gating_func = ModelConfig::MoEGatingFunc::Sigmoid;
        } else if (sfs == "sqrtsoftplus") {
            cfg.expert_gating_sigmoid = false;
            cfg.expert_gating_func = ModelConfig::MoEGatingFunc::SqrtSoftplus;
        }
    }
    if (const auto* rsf = find_cfg("routed_scaling_factor"); rsf && rsf->is_number() && rsf->as_double() > 0.0) {
        cfg.expert_weights_scale = static_cast<float>(rsf->as_double());
    }
    uint32_t global_head_dim = 0;
    uint32_t num_global_kv_heads = 0;
    read_u32("global_head_dim", global_head_dim);
    read_u32("num_global_key_value_heads", num_global_kv_heads);
    if (const auto* v = find_cfg("attention_k_eq_v"); v && v->is_bool()) {
        cfg.attn_k_eq_v = v->as_bool();
    }
    bool enable_moe_block = false;
    if (const auto* v = find_cfg("enable_moe_block"); v && v->is_bool()) {
        enable_moe_block = v->as_bool();
    }
    uint32_t num_kv_shared = 0u;
    read_u32("num_kv_shared_layers", num_kv_shared);
    uint32_t g4_ple_dim = 0u;
    read_u32("hidden_size_per_layer_input", g4_ple_dim);
    bool use_double_wide_mlp = false;
    if (const auto* v = find_cfg("use_double_wide_mlp"); v && v->is_bool()) {
        use_double_wide_mlp = v->as_bool();
    }
    float slide_rope_theta = 0.0f;
    float full_rope_theta = 0.0f;
    float slide_rot_frac = 1.0f;
    float full_rot_frac = 1.0f;
    bool slide_rope_prop = false;
    bool full_rope_prop = false;
    if (const auto* rp = find_cfg("rope_parameters"); rp && rp->is_object()) {
        if (const auto* sl = rp->find("sliding_attention"); sl && sl->is_object()) {
            if (const auto* rt = sl->find("rope_theta"); rt && rt->is_number())
                slide_rope_theta = static_cast<float>(rt->as_double());
            if (const auto* pf = sl->find("partial_rotary_factor"); pf && pf->is_number())
                slide_rot_frac = static_cast<float>(pf->as_double());
            if (const auto* rty = sl->find("rope_type"); rty && rty->is_string() && rty->as_string() == "proportional")
                slide_rope_prop = true;
        }
        if (const auto* fl = rp->find("full_attention"); fl && fl->is_object()) {
            if (const auto* rt = fl->find("rope_theta"); rt && rt->is_number())
                full_rope_theta = static_cast<float>(rt->as_double());
            if (const auto* pf = fl->find("partial_rotary_factor"); pf && pf->is_number())
                full_rot_frac = static_cast<float>(pf->as_double());
            if (const auto* rty = fl->find("rope_type"); rty && rty->is_string() && rty->as_string() == "proportional")
                full_rope_prop = true;
        }
    }

    read_u32("sliding_window", cfg.sliding_window);
    read_u32("sliding_window_pattern", cfg.sliding_window_pattern);
    read_f32("attn_logit_softcapping", cfg.attn_logit_softcapping);
    read_f32("final_logit_softcapping", cfg.final_logit_softcapping);

    // DeepSeek MLA fields
    read_u32("kv_lora_rank", cfg.kv_lora_rank);
    read_u32("q_lora_rank", cfg.q_lora_rank);
    read_u32("qk_nope_head_dim", cfg.qk_nope_head_dim);
    read_u32("qk_rope_head_dim", cfg.qk_rope_head_dim);
    read_u32("v_head_dim", cfg.v_head_dim);

    // Hybrid Gated DeltaNet (GDN / Qwen3.5 / Qwen3-Next / Qwen4) fields
    read_u32("linear_conv_kernel_dim", cfg.gdn_conv_kernel);
    read_u32("linear_num_key_heads", cfg.gdn_num_k_heads);
    read_u32("linear_num_value_heads", cfg.gdn_num_v_heads);
    read_u32("linear_key_head_dim", cfg.gdn_head_k_dim);
    read_u32("linear_value_head_dim", cfg.gdn_head_v_dim);
    if (const auto* lt = find_cfg("layer_types"); lt && lt->is_array()) {
        bool any_lin = false;
        bool any_win = false;
        std::vector<uint8_t> lin_vec;
        std::vector<uint8_t> full_vec;
        lin_vec.reserve(lt->as_array().size());
        full_vec.reserve(lt->as_array().size());
        for (const auto& item : lt->as_array()) {
            const std::string s = item.is_string() ? item.as_string() : "";
            const bool is_lin = (s.find("linear") != std::string::npos ||
                                 s.find("gdn") != std::string::npos ||
                                 s.find("deltanet") != std::string::npos ||
                                 s.find("kda") != std::string::npos ||
                                 s.find("kimi_delta") != std::string::npos ||
                                 s.find("ssm") != std::string::npos);
            const bool is_msa = (s.find("minimax_m3_sparse") != std::string::npos ||
                                 s == "msa" || s == "msa2");
            const bool is_full = (s == "full_attention" || s == "deepseek_sparse_attention" ||
                                  s == "sparse_attention" || s == "indexed_attention" ||
                                  s == "mla" || s == "dsa" || is_msa);
            if (is_lin) any_lin = true;
            if (s == "sliding_attention" || s == "sliding_window_attention" || s == "local_attention") any_win = true;
            lin_vec.push_back(is_lin ? 1u : 0u);
            full_vec.push_back(is_full ? 1u : 0u);
        }
        if (any_lin) cfg.layer_is_gdn = std::move(lin_vec);
        if (any_win) cfg.layer_is_full_attn = std::move(full_vec);
    }

    // HuggingFace / vLLM quantization_config (AWQ / GPTQ / FP8 / compressed-tensors / modelopt / mxfp4 / quark / bnb / bitnet / marlin)
    if (const auto* qc = find_cfg("quantization_config"); qc && qc->is_object()) {
        cfg.quant_config_explicit = true;
        if (const auto* qm = qc->find("quant_method"); qm && qm->is_string()) {
            cfg.quant_method = qm->as_string();
        }
        if (const auto* sm = qc->find("smoothing"); sm && sm->is_string()) {
            cfg.smoothing_mode = sm->as_string();
        }
        if (const auto* qf = qc->find("format"); qf && qf->is_string()) {
            cfg.quant_format = qf->as_string();
        } else if (const auto* pf = qc->find("packing_format"); pf && pf->is_string()) {
            cfg.quant_format = pf->as_string();
        }
        if (const auto* cf = qc->find("checkpoint_format"); cf && cf->is_string()) {
            if (cf->as_string() == "gptq_v2" || cf->as_string() == "gptq-v2") cfg.quant_gptq_v2 = true;
        }
        if (cfg.quant_format == "gptq_v2" || cfg.quant_format == "gptq-v2") cfg.quant_gptq_v2 = true;
        if (const auto* b = qc->find("bits"); b && b->is_number()) {
            cfg.quant_bits = static_cast<uint32_t>(b->as_int());
        }
        if (const auto* g = qc->find("group_size"); g && g->is_number()) {
            cfg.quant_group_size = static_cast<uint32_t>(g->as_int());
        }
        if (const auto* sy = qc->find("sym"); sy && sy->is_bool()) {
            cfg.quant_sym = sy->as_bool();
        }
        if (const auto* wbs = qc->find("weight_block_size"); wbs && wbs->is_array() && wbs->as_array().size() == 2) {
            cfg.fp8_block_r = static_cast<uint32_t>(wbs->as_array()[0].as_int());
            cfg.fp8_block_c = static_cast<uint32_t>(wbs->as_array()[1].as_int());
        }
        if (cfg.quant_method == "modelopt") {
            const auto* qa = qc->find("quant_algo");
            if (qa && qa->is_string() && qa->as_string().find("FP8") != std::string::npos) {
                cfg.weight_bytes_per_param = 1.03125f;
            } else {
                cfg.weight_bytes_per_param = 0.625f;
            }
        } else if (cfg.quant_method == "compressed-tensors") {
            const auto* fmt = qc->find("format");
            if (fmt && fmt->is_string() && fmt->as_string().find("nvfp4") != std::string::npos) {
                cfg.weight_bytes_per_param = 0.625f;
            }
        }
        if (const auto* cg = qc->find("config_groups"); cg && cg->is_object()) {
            // Scan ALL config_groups (mixed-precision dynamic compressed-tensors checkpoints can mix
            // FP8/W8A8 attention with W4A16/W2A16/NVFP4/MXFP4 MLP/MoE groups!).
            bool found_int_pack = false;
            bool found_any_bits = false;
            for (const auto& [_, grp] : cg->as_object()) {
                if (!grp.is_object()) continue;
                std::string gfmt;
                if (const auto* gf = grp.find("format"); gf && gf->is_string()) gfmt = gf->as_string();
                const auto* w = grp.find("weights");
                std::string wtype;
                uint32_t gbits = 0u;
                if (w && w->is_object()) {
                    if (const auto* wt_j = w->find("type"); wt_j && wt_j->is_string()) wtype = wt_j->as_string();
                    if (const auto* nb = w->find("num_bits"); nb && nb->is_number()) gbits = static_cast<uint32_t>(nb->as_int());
                }
                const bool is_int_pack = (gfmt.find("pack") != std::string::npos) ||
                                         (wtype == "int" && gbits > 0u && gbits < 8u);
                if (cfg.quant_format.empty() && !gfmt.empty()) cfg.quant_format = gfmt;
                if (w && w->is_object() && (!found_int_pack || is_int_pack)) {
                    if (gbits > 0u && (!found_any_bits || is_int_pack)) {
                        cfg.quant_bits = gbits;
                        found_any_bits = true;
                    }
                    if (const auto* gs = w->find("group_size"); gs && gs->is_number()) {
                        cfg.quant_group_size = static_cast<uint32_t>(gs->as_int());
                    }
                    if (const auto* sy = w->find("symmetric"); sy && sy->is_bool()) {
                        cfg.quant_sym = sy->as_bool();
                    }
                    if (is_int_pack) found_int_pack = true;
                }
            }
        }
    }

    // MLX quantization block in config.json: {"quantization": {"group_size": 64, "bits": 4, "mode": "affine"|"mxfp4"|"nvfp4"}}
    if (const auto* mq = find_cfg("quantization"); mq && mq->is_object() && cfg.quant_method.empty()) {
        cfg.quant_config_explicit = true;
        cfg.quant_method = "mlx";
        if (const auto* m = mq->find("mode"); m && m->is_string()) {
            cfg.quant_format = m->as_string();
        }
        if (const auto* b = mq->find("bits"); b && b->is_number()) {
            cfg.quant_bits = static_cast<uint32_t>(b->as_int());
        }
        if (const auto* g = mq->find("group_size"); g && g->is_number()) {
            cfg.quant_group_size = static_cast<uint32_t>(g->as_int());
        }
        for (const auto& [lk, lv] : mq->as_object()) {
            if (!lv.is_object()) continue;
            uint32_t lb = cfg.quant_bits;
            uint32_t lg = cfg.quant_group_size;
            bool has_any = false;
            if (const auto* b = lv.find("bits"); b && b->is_number()) {
                lb = static_cast<uint32_t>(b->as_int());
                has_any = true;
            }
            if (const auto* g = lv.find("group_size"); g && g->is_number()) {
                lg = static_cast<uint32_t>(g->as_int());
                has_any = true;
            }
            if (has_any) cfg.quant_layer_overrides[lk] = {lb, lg};
        }
    }

    auto parse_act = [&](const std::string& a) {
        if (a.find("gelu") != std::string::npos) {
            cfg.use_gelu = true;
            cfg.ffn_act = ModelConfig::FfnActKind::GeGLU;
        } else if (a == "situ" || a == "situ_glu" || a == "situglu") {
            cfg.ffn_act = ModelConfig::FfnActKind::SiTU;
        } else if (a == "swigluoai" || a == "swiglu_oai") {
            cfg.ffn_act = ModelConfig::FfnActKind::SwiGLUOAI;
        }
    };
    if (const auto* act = find_cfg("hidden_act"); act && act->is_string()) parse_act(act->as_string());
    if (const auto* act = find_cfg("hidden_activation"); act && act->is_string()) parse_act(act->as_string());
    read_f32("activation_situ_beta", cfg.situ_beta1);
    read_f32("activation_situ_linear_beta", cfg.situ_beta2);
    read_f32("swiglu_alpha", cfg.swiglu_alpha);
    if (cfg.ffn_act == ModelConfig::FfnActKind::SwiGLUOAI) {
        read_f32("swiglu_limit", cfg.swiglu_oai_limit);
    }
    if (const auto* ugn = find_cfg("use_gemma_norm"); ugn && ugn->is_bool() && ugn->as_bool()) {
        cfg.rms_norm_add_one = true;
        cfg.final_norm_add_one = true;
    }

    if (cfg.arch == "gemma4") {
        cfg.use_gelu = true;
        cfg.rms_norm_add_one = false;
        cfg.final_norm_add_one = false;
        cfg.qk_norm_add_one = false;
        cfg.has_v_norm = true;
        cfg.attn_scale = 1.0f;
        if (cfg.hidden_size > 0) cfg.embedding_scale = std::sqrt(static_cast<float>(cfg.hidden_size));
        if (cfg.sliding_window > 0 && cfg.sliding_window_pattern == 0 && cfg.layer_is_full_attn.empty()) {
            cfg.sliding_window_pattern = 6;
        }
        if (enable_moe_block || cfg.is_moe()) {
            cfg.parallel_dense_and_moe = true;
            cfg.gemma4_router = true;
            cfg.norm_topk_prob = true;
        }
        if (cfg.num_layers > 0) {
            const uint32_t sl_hd = (cfg.head_dim > 0) ? cfg.head_dim : 256u;
            const uint32_t gl_hd = (global_head_dim > 0) ? global_head_dim : sl_hd;
            const uint32_t sl_kv = (cfg.num_kv_heads > 0) ? cfg.num_kv_heads : cfg.num_heads;
            const uint32_t gl_kv = (num_global_kv_heads > 0) ? num_global_kv_heads : sl_kv;
            const float sl_th = (slide_rope_theta > 0.0f) ? slide_rope_theta : 10000.0f;
            const float gl_th = (full_rope_theta > 0.0f) ? full_rope_theta : ((cfg.rope_theta > 0.0f) ? cfg.rope_theta : 1000000.0f);
            const uint32_t sl_rdim = static_cast<uint32_t>(std::lround(sl_hd * slide_rot_frac)) & ~1u;
            const uint32_t gl_rdim = static_cast<uint32_t>(std::lround(gl_hd * full_rot_frac)) & ~1u;
            cfg.layer_head_dim.resize(cfg.num_layers);
            cfg.layer_kv_heads.resize(cfg.num_layers);
            cfg.layer_rope_theta.resize(cfg.num_layers);
            cfg.layer_rope_dim.resize(cfg.num_layers);
            cfg.layer_rope_proportional.resize(cfg.num_layers, 0u);
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                const bool full = cfg.is_full_attn_layer(l);
                cfg.layer_head_dim[l] = full ? gl_hd : sl_hd;
                cfg.layer_kv_heads[l] = full ? gl_kv : sl_kv;
                cfg.layer_rope_theta[l] = full ? gl_th : sl_th;
                cfg.layer_rope_dim[l] = full ? gl_rdim : sl_rdim;
                cfg.layer_rope_proportional[l] = (full ? (full_rope_prop || gl_rdim < gl_hd) : slide_rope_prop) ? 1u : 0u;
            }
            if (g4_ple_dim > 0u) cfg.gemma4_ple_dim = g4_ple_dim;
            if (num_kv_shared > 0u && num_kv_shared < cfg.num_layers) {
                cfg.num_kv_shared_layers = num_kv_shared;
                const uint32_t n_own = cfg.num_layers - num_kv_shared;
                cfg.layer_kv_source.resize(cfg.num_layers);
                for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                    if (l < n_own) {
                        cfg.layer_kv_source[l] = l;
                    } else {
                        const bool want_full = cfg.is_full_attn_layer(l);
                        uint32_t src = n_own - 1u;
                        for (int k = static_cast<int>(n_own) - 1; k >= 0; --k) {
                            if (cfg.is_full_attn_layer(static_cast<uint32_t>(k)) == want_full) {
                                src = static_cast<uint32_t>(k);
                                break;
                            }
                        }
                        cfg.layer_kv_source[l] = src;
                    }
                }
                if (use_double_wide_mlp && cfg.intermediate_size > 0u) {
                    cfg.layer_ffn_len.resize(cfg.num_layers, cfg.intermediate_size);
                    for (uint32_t l = n_own; l < cfg.num_layers; ++l) {
                        cfg.layer_ffn_len[l] = cfg.intermediate_size * 2u;
                    }
                }
            }
            if (cfg.rope_theta <= 0.0f) cfg.rope_theta = gl_th;
        }
    } else if (cfg.arch.rfind("gemma", 0) == 0) {
        cfg.use_gelu = true;
        cfg.rms_norm_add_one = true;
        cfg.final_norm_add_one = true;
        cfg.qk_norm_add_one = true;
        if (cfg.hidden_size > 0) cfg.embedding_scale = std::sqrt(static_cast<float>(cfg.hidden_size));
        if (cfg.arch == "gemma2" && cfg.sliding_window > 0 && cfg.sliding_window_pattern == 0) {
            cfg.sliding_window_pattern = 2;
        } else if (cfg.arch == "gemma3" && cfg.sliding_window > 0 && cfg.sliding_window_pattern == 0) {
            cfg.sliding_window_pattern = 6;
        }
        if (cfg.num_layers > 0 && cfg.layer_rope_theta.empty()) {
            if (const auto* rl = find_cfg("rope_local_base_freq"); rl && rl->is_number() && rl->as_double() > 0.0) {
                const float local_th = static_cast<float>(rl->as_double());
                const float global_th = (cfg.rope_theta > 0.0f) ? cfg.rope_theta : 1000000.0f;
                if (local_th != global_th) {
                    cfg.layer_rope_theta.resize(cfg.num_layers);
                    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                        cfg.layer_rope_theta[l] = cfg.is_full_attn_layer(l) ? global_th : local_th;
                    }
                }
            }
        }
    } else if (cfg.arch == "museglimmer") {
        cfg.use_gelu = false;
        cfg.rms_norm_add_one = true;
        cfg.final_norm_add_one = false;
        cfg.qk_norm_add_one = false;
        cfg.embed_norm = true;
        cfg.weightless_qk_norm = true;
        cfg.separate_attn_gate = true;
        if (cfg.sliding_window > 0 && cfg.sliding_window_pattern == 0) {
            cfg.sliding_window_pattern = 4;
        }
        if (cfg.post_norm_eps <= 0.0f) cfg.post_norm_eps = 1e-8f;
    } else if (cfg.arch == "inkling2") {
        cfg.use_gelu = false;
        cfg.rms_norm_add_one = false;
        cfg.final_norm_add_one = false;
        cfg.qk_norm_add_one = false;
        cfg.embed_norm = false;
        cfg.has_v_norm = true;
        cfg.no_rope = true;
        cfg.expert_gating_sigmoid = true;
        cfg.norm_topk_prob = true;
        cfg.router_bias_on_logits = false;
        if (find_cfg("rms_norm_eps") == nullptr) cfg.rms_norm_eps = 1e-6f;
        read_u32("n_layers_per_attn_res_block", cfg.inkling_attn_res_block);
        read_u32("sconv_kernel_size", cfg.inkling_sconv_kernel);
        if (cfg.inkling_sconv_kernel == 0u) cfg.inkling_sconv_kernel = 4u;
        read_u32("sliding_window_size", cfg.sliding_window);
        read_u32("rel_extent", cfg.inkling_rel_extent);
        read_u32("d_rel", cfg.inkling_d_rel);
        read_f32("qk_l2_clip_threshold", cfg.inkling_qk_l2_clip);
        read_f32("rel_l2_clip_threshold", cfg.inkling_rel_l2_clip);
        read_f32("log_scaling_n_floor", cfg.inkling_log_n_floor);
        read_f32("log_scaling_alpha", cfg.inkling_log_alpha);
        read_f32("mlp_gate_softcap", cfg.inkling_gate_softcap);
        read_f32("mlp_up_softcap", cfg.inkling_up_softcap);
        read_f32("route_scale", cfg.expert_weights_scale);
        read_u32("unpadded_vocab_size", cfg.unpadded_vocab_size);
        uint32_t swa_hd = 0u;
        read_u32("swa_head_dim", swa_hd);
        if (const auto* lc = find_cfg("loop_config"); lc && lc->is_object()) {
            if (const auto* cs = lc->find("core_start"); cs && cs->is_number()) cfg.loop_core_start = static_cast<uint32_t>(cs->as_int());
            if (const auto* ce = lc->find("core_end"); ce && ce->is_number())   cfg.loop_core_end   = static_cast<uint32_t>(ce->as_int());
            if (const auto* np = lc->find("num_passes"); np && np->is_number()) cfg.loop_num_passes = static_cast<uint32_t>(np->as_int());
        }
        if (cfg.num_layers > 0u) {
            cfg.layer_is_full_attn.assign(cfg.num_layers, 1u);
            if (const auto* lids = find_cfg("local_layer_ids"); lids && lids->is_array()) {
                for (const auto& iv : lids->as_array()) {
                    if (iv.is_number()) {
                        const int64_t idx = iv.as_int();
                        if (idx >= 0 && static_cast<uint32_t>(idx) < cfg.num_layers) {
                            cfg.layer_is_full_attn[static_cast<uint32_t>(idx)] = 0u;
                        }
                    }
                }
            }
            const uint32_t full_hd = (cfg.head_dim > 0u) ? cfg.head_dim : 128u;
            const uint32_t loc_hd  = (swa_hd > 0u) ? swa_hd : full_hd;
            cfg.layer_head_dim.resize(cfg.num_layers);
            for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                cfg.layer_head_dim[l] = cfg.layer_is_full_attn[l] ? full_hd : loc_hd;
            }
        }
    } else if (cfg.arch == "hy_v4_flash") {
        cfg.rope_neox = false;
        cfg.expert_gating_sigmoid = true;
        if (const auto* us = find_cfg("moe_router_use_sigmoid"); us && us->is_bool()) {
            cfg.expert_gating_sigmoid = us->as_bool();
        }
        cfg.norm_topk_prob = true;
        cfg.router_bias_on_logits = false;
        cfg.engram_fp8_round_trip = true;
        read_u32("hc_mult", cfg.hc_count);
        read_f32("hc_eps", cfg.hc_eps);
        read_f32("hc_magnitude", cfg.hc_magnitude);
        read_u32("n_routed_experts", cfg.num_experts);
        if (cfg.num_experts == 0u) read_u32("num_local_experts", cfg.num_experts);
        read_u32("num_experts_per_tok", cfg.num_experts_per_tok);
        read_u32("moe_intermediate_size", cfg.moe_intermediate_size);
        read_u32("routed_expert_hidden_size", cfg.moe_latent_size);
        if (cfg.moe_latent_size == 0u) read_u32("moe_hidden_size", cfg.moe_latent_size);
        read_f32("routed_scaling_factor", cfg.expert_weights_scale);
        read_f32("swiglu_limit", cfg.swiglu_limit);
        read_u32("sliding_window", cfg.sliding_window);
        uint32_t n_shared = 1u;
        read_u32("n_shared_experts", n_shared);
        if (n_shared > 0u && cfg.moe_intermediate_size > 0u) {
            cfg.shared_expert_intermediate_size = n_shared * cfg.moe_intermediate_size;
        }
        uint32_t first_k_dense = 0u;
        read_u32("first_k_dense_replace", first_k_dense);
        if (cfg.num_layers > 0u) {
            if (const auto* mt = find_cfg("mlp_layer_types"); mt && mt->is_array()) {
                cfg.layer_moe_ffn_len.assign(cfg.num_layers, 0u);
                for (uint32_t l = 0u; l < cfg.num_layers && l < mt->as_array().size(); ++l) {
                    const std::string t = mt->as_array()[l].is_string() ? mt->as_array()[l].as_string() : "";
                    cfg.layer_moe_ffn_len[l] = (t == "sparse") ? cfg.moe_intermediate_size : 0u;
                }
            } else if (first_k_dense > 0u && cfg.is_moe()) {
                cfg.layer_moe_ffn_len.assign(cfg.num_layers, cfg.moe_intermediate_size);
                for (uint32_t l = 0u; l < std::min(first_k_dense, cfg.num_layers); ++l) {
                    cfg.layer_moe_ffn_len[l] = 0u;
                }
            }
            if (cfg.layer_is_full_attn.empty()) {
                if (const auto* sp = find_cfg("swa_pattern"); sp && sp->is_array()) {
                    cfg.layer_is_full_attn.assign(cfg.num_layers, 1u);
                    for (uint32_t l = 0u; l < cfg.num_layers && l < sp->as_array().size(); ++l) {
                        cfg.layer_is_full_attn[l] = (sp->as_array()[l].is_number() && sp->as_array()[l].as_int() != 0) ? 0u : 1u;
                    }
                }
            }
            const uint32_t sparse_heads = cfg.num_heads;
            uint32_t swa_heads = sparse_heads;
            read_u32("swa_num_attention_heads", swa_heads);
            cfg.layer_num_heads.resize(cfg.num_layers);
            for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                cfg.layer_num_heads[l] = cfg.is_full_attn_layer(l) ? sparse_heads : swa_heads;
            }
            cfg.num_heads = std::max(sparse_heads, swa_heads);

            float theta_sparse = cfg.rope_theta;
            float theta_swa = 10000.0f;
            if (const auto* rp = find_cfg("rope_parameters"); rp && rp->is_object()) {
                auto read_rp_theta = [&](const char* key, float& out) {
                    if (const auto* sub = rp->find(key); sub && sub->is_object()) {
                        if (const auto* rt = sub->find("rope_theta"); rt && rt->is_number()) {
                            out = static_cast<float>(rt->as_double());
                        }
                    }
                };
                read_rp_theta("deepseek_sparse_attention", theta_sparse);
                read_rp_theta("sparse_attention", theta_sparse);
                read_rp_theta("indexed_attention", theta_sparse);
                read_rp_theta("sliding_attention", theta_swa);
            }
            cfg.rope_theta = theta_sparse;
            cfg.layer_rope_theta.resize(cfg.num_layers);
            for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                cfg.layer_rope_theta[l] = cfg.is_full_attn_layer(l) ? theta_sparse : theta_swa;
            }
        }
        bool use_dsa = false;
        bool use_comp_idx = false;
        if (const auto* v = find_cfg("use_dsa"); v && v->is_bool()) use_dsa = v->as_bool();
        if (const auto* v = find_cfg("use_compressed_indexer"); v && v->is_bool()) use_comp_idx = v->as_bool();
        if (use_dsa && use_comp_idx) {
            read_u32("index_n_heads", cfg.indexer_head_count);
            if (cfg.indexer_head_count == 0u) read_u32("compressed_indexer_num_attention_heads", cfg.indexer_head_count);
            read_u32("index_head_dim", cfg.indexer_head_dim);
            if (cfg.indexer_head_dim == 0u) read_u32("compressed_indexer_head_dim", cfg.indexer_head_dim);
            read_u32("index_topk", cfg.indexer_top_k);
            if (cfg.indexer_top_k == 0u) read_u32("compressed_indexer_candidate_topk", cfg.indexer_top_k);
            read_u32("compressed_indexer_compress_ratio", cfg.indexer_compress_ratio);
            if (cfg.indexer_compress_ratio == 0u) read_u32("index_kpool", cfg.indexer_compress_ratio);
            if (cfg.indexer_compress_ratio == 0u) cfg.indexer_compress_ratio = 4u;
            cfg.indexer_kpool_select_tail = true;
            cfg.layer_is_indexer_full.resize(cfg.num_layers, 0u);
            for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                cfg.layer_is_indexer_full[l] = cfg.is_full_attn_layer(l) ? 1u : 0u;
            }
        }
        bool engram_enable = true;
        if (const auto* v = find_cfg("engram_enable"); v && v->is_bool()) engram_enable = v->as_bool();
        if (engram_enable) {
            const JsonValue* elids = find_cfg("engram_layer_ids");
            if (!elids) elids = find_cfg("ple_layer_ids");
            if (elids && elids->is_array() && !elids->as_array().empty()) {
                std::vector<uint32_t> ids_1b;
                for (const auto& item : elids->as_array()) {
                    if (item.is_number() && item.as_int() >= 1) {
                        ids_1b.push_back(static_cast<uint32_t>(item.as_int()));
                    }
                }
                std::sort(ids_1b.begin(), ids_1b.end());
                cfg.ple_layers.clear();
                for (uint32_t id1 : ids_1b) {
                    if (id1 >= 1u && id1 <= cfg.num_layers) cfg.ple_layers.push_back(id1 - 1u);
                }
                read_u32("engram_max_ngram_size", cfg.ple_ngram_size);
                if (cfg.ple_ngram_size == 0u) read_u32("ngram_size", cfg.ple_ngram_size);
                read_u32("engram_n_head_per_ngram", cfg.ple_heads_per_ngram);
                if (cfg.ple_heads_per_ngram == 0u) read_u32("heads_per_ngram", cfg.ple_heads_per_ngram);
                uint32_t emb_per_ngram = 0u;
                read_u32("engram_n_embed_per_ngram", emb_per_ngram);
                if (emb_per_ngram == 0u) read_u32("ple_embed_dim_per_ngram", emb_per_ngram);
                if (emb_per_ngram > 0u && cfg.ple_heads_per_ngram > 0u) {
                    cfg.ple_embed_dim = emb_per_ngram / cfg.ple_heads_per_ngram;
                }
                if (const auto* pid = find_cfg("engram_pad_id"); pid && pid->is_number()) {
                    cfg.engram_pad_id = static_cast<int32_t>(pid->as_int());
                } else if (const auto* pid2 = find_cfg("ple_pad_id"); pid2 && pid2->is_number()) {
                    cfg.engram_pad_id = static_cast<int32_t>(pid2->as_int());
                } else if (const auto* pid3 = find_cfg("pad_token_id"); pid3 && pid3->is_number()) {
                    cfg.engram_pad_id = static_cast<int32_t>(pid3->as_int());
                }
                read_u32("engram_seed", cfg.engram_seed);
                if (cfg.engram_seed == 0u) read_u32("seed", cfg.engram_seed);
                const JsonValue* hvs = find_cfg("engram_layer_head_vocab_sizes");
                if (!hvs) hvs = find_cfg("ple_layer_head_vocab_sizes");
                if (hvs && hvs->is_object()) {
                    cfg.ple_head_vocab_sizes.clear();
                    cfg.ple_head_offsets.clear();
                    for (uint32_t id1 : ids_1b) {
                        const auto* grp_arr = hvs->find(std::to_string(id1));
                        if (!grp_arr || !grp_arr->is_array()) continue;
                        int64_t layer_off = 0;
                        for (const auto& order_arr : grp_arr->as_array()) {
                            if (!order_arr.is_array()) continue;
                            for (const auto& pval : order_arr.as_array()) {
                                const int64_t prime = pval.is_number() ? pval.as_int() : 0;
                                cfg.ple_head_offsets.push_back(layer_off);
                                cfg.ple_head_vocab_sizes.push_back(prime);
                                layer_off += prime;
                            }
                        }
                    }
                }
            }
        }
    } else if (cfg.arch == "deepseek2" || cfg.arch == "glm4moe") {
        // DeepSeek-V2/V3/R1/V3.1/V3.2, Kimi-K2, GLM-4.5-Lite & GLM-5 MLA use interleaved (non-NeoX) RoPE;
        // GLM-4.5/4.7 GQA uses NeoX partial RoPE.
        if (cfg.arch == "deepseek2" || cfg.is_mla()) {
            cfg.rope_neox = false;
        }
        if (cfg.arch == "glm4moe" && find_cfg("scoring_func") == nullptr) {
            cfg.expert_gating_sigmoid = true;
        }
        // DeepSeek-V3.2 / GLM-5 / GLM-5.3 Lightning Indexer (DSA) & periodic IndexShare metadata
        read_u32("index_n_heads", cfg.indexer_head_count);
        read_u32("index_head_dim", cfg.indexer_head_dim);
        read_u32("index_topk", cfg.indexer_top_k);
        uint32_t idx_freq = 0u;
        read_u32("index_topk_freq", idx_freq);
        if (idx_freq == 0u) read_u32("index_share_freq", idx_freq);
        if (idx_freq > 1u && cfg.num_layers > 0u && cfg.layer_index_source.empty()) {
            cfg.layer_index_source.resize(cfg.num_layers);
            for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                cfg.layer_index_source[l] = (l / idx_freq) * idx_freq;
            }
        }
    } else if (cfg.arch == "llama4") {
        // Llama 4 (Scout 17B-16E, Maverick 17B-128E): iRoPE (every Nth layer NoPE), chunked local attention on RoPE layers,
        // weightless L2/RMS QK-norm on RoPE layers only, position-dependent temperature tuning on NoPE layers,
        // and interleaved sigmoid top-1 MoE (norm_topk_prob=false) + shared expert.
        cfg.rope_neox = false;
        cfg.expert_gating_sigmoid = true;
        cfg.norm_topk_prob = false;
        // HF Llama4TextConfig: intermediate_size = MoE & shared_expert width; intermediate_size_mlp = dense FFN width.
        if (cfg.moe_intermediate_size == 0u && cfg.intermediate_size > 0u) {
            cfg.moe_intermediate_size = cfg.intermediate_size;
        }
        if (cfg.shared_expert_intermediate_size == 0u && cfg.moe_intermediate_size > 0u) {
            cfg.shared_expert_intermediate_size = cfg.moe_intermediate_size;
        }
        uint32_t dense_mlp_ff = 0u;
        read_u32("intermediate_size_mlp", dense_mlp_ff);
        if (dense_mlp_ff > 0u) {
            cfg.intermediate_size = dense_mlp_ff;
        }
        if (const auto* uq = find_cfg("use_qk_norm"); uq && uq->is_bool()) {
            cfg.use_qk_norm_rope_only = uq->as_bool();
        } else {
            cfg.use_qk_norm_rope_only = true;
        }
        read_u32("attention_chunk_size", cfg.attention_chunk_size);
        if (const auto* tt = find_cfg("attn_temperature_tuning"); tt) {
            if (tt->is_bool()) cfg.attn_temperature_tuning = tt->as_bool();
            else if (tt->is_number()) cfg.attn_temperature_tuning = (tt->as_int() != 0);
        } else {
            cfg.attn_temperature_tuning = true;
        }
        read_f32("floor_scale", cfg.attn_temp_floor_scale);
        read_f32("attn_scale", cfg.attn_temp_scale);
        if (cfg.num_layers > 0u) {
            uint32_t nope_int = 4u;
            read_u32("no_rope_layer_interval", nope_int);
            cfg.layer_rope_theta.assign(cfg.num_layers, cfg.rope_theta);
            cfg.layer_is_full_attn.assign(cfg.num_layers, 0u);
            if (const auto* nrl = find_cfg("no_rope_layers"); nrl && nrl->is_array() && !nrl->as_array().empty()) {
                for (uint32_t l = 0u; l < cfg.num_layers && l < nrl->as_array().size(); ++l) {
                    const bool has_rope = (nrl->as_array()[l].is_number() && nrl->as_array()[l].as_int() != 0);
                    cfg.layer_rope_theta[l] = has_rope ? cfg.rope_theta : 0.0f;
                    cfg.layer_is_full_attn[l] = has_rope ? 0u : 1u;
                }
            } else if (nope_int > 0u) {
                for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                    const bool is_nope = (((l + 1u) % nope_int) == 0u);
                    cfg.layer_rope_theta[l] = is_nope ? 0.0f : cfg.rope_theta;
                    cfg.layer_is_full_attn[l] = is_nope ? 1u : 0u;
                }
            }
            if (cfg.is_moe()) {
                const uint32_t eff_moe_ff = (cfg.moe_intermediate_size > 0u) ? cfg.moe_intermediate_size : cfg.intermediate_size;
                uint32_t moe_step = 1u;
                read_u32("interleave_moe_layer_step", moe_step);
                if (const auto* ml = find_cfg("moe_layers"); ml && ml->is_array() && !ml->as_array().empty()) {
                    cfg.layer_moe_ffn_len.assign(cfg.num_layers, 0u);
                    for (const auto& iv : ml->as_array()) {
                        if (iv.is_number()) {
                            const int64_t idx = iv.as_int();
                            if (idx >= 0 && static_cast<uint32_t>(idx) < cfg.num_layers) {
                                cfg.layer_moe_ffn_len[static_cast<uint32_t>(idx)] = eff_moe_ff;
                            }
                        }
                    }
                } else if (moe_step > 1u) {
                    cfg.layer_moe_ffn_len.assign(cfg.num_layers, 0u);
                    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                        if (((l + 1u) % moe_step) == 0u) cfg.layer_moe_ffn_len[l] = eff_moe_ff;
                    }
                }
            }
        }
    } else if (cfg.arch == "olmo2" || cfg.arch == "olmo3") {
        // OLMo 2 / OLMo 3: post-norm-only residual topology (no pre-attn / pre-FFN norms) + full-vector QK RMSNorm.
        cfg.post_norm_only = true;
        cfg.has_qk_norm = true;
    } else if (cfg.arch == "glm5_next" || cfg.arch == "glm_loop") {
        // GLM-5.3 / GLM-5.3-Flash (glm5_next: KDA + DSA/MLA + mHC + IndexShare) &
        // GLM-5.4 (glm_loop: Loop Transformer prelude/loop/coda + MLA + DSA + IndexShare + MXFP8).
        if (cfg.is_mla()) cfg.rope_neox = false;
        if (find_cfg("scoring_func") == nullptr && find_cfg("score_func") == nullptr) {
            cfg.expert_gating_sigmoid = true;
            cfg.expert_gating_func = ModelConfig::MoEGatingFunc::Sigmoid;
        }
        if (cfg.arch == "glm5_next") {
            cfg.gdn_channel_wise_decay = true;
        }
        read_u32("hc_mult", cfg.hc_count);
        if (cfg.hc_count > 1u) cfg.hc_mhc = true;
        read_u32("index_n_heads", cfg.indexer_head_count);
        read_u32("index_head_dim", cfg.indexer_head_dim);
        read_u32("index_topk", cfg.indexer_top_k);
        if (const auto* is = find_cfg("index_share"); is && is->is_bool()) cfg.index_share_across_loops = is->as_bool();
        if (const auto* ism = find_cfg("index_share_for_mtp_iteration"); ism && ism->is_bool() && ism->as_bool()) {
            cfg.index_share_across_loops = true;
        }
        // Loop Transformer schedule (glm_loop): supports loop_config, loop_start_layer/end/num_loops, OR prelude/loop/coda counts
        if (const auto* lc = find_cfg("loop_config"); lc && lc->is_object()) {
            if (const auto* cs = lc->find("core_start"); cs && cs->is_number()) cfg.loop_core_start = static_cast<uint32_t>(cs->as_int());
            if (const auto* ce = lc->find("core_end"); ce && ce->is_number()) cfg.loop_core_end = static_cast<uint32_t>(ce->as_int());
            if (const auto* np = lc->find("num_passes"); np && np->is_number()) cfg.loop_num_passes = static_cast<uint32_t>(np->as_int());
            if (const auto* nl = lc->find("num_loops"); nl && nl->is_number()) cfg.loop_num_passes = static_cast<uint32_t>(nl->as_int());
        } else {
            read_u32("loop_start_layer", cfg.loop_core_start);
            read_u32("loop_end_layer", cfg.loop_core_end);
            read_u32("num_loops", cfg.loop_num_passes);
            if (cfg.loop_num_passes <= 1u) read_u32("loop_count", cfg.loop_num_passes);
            uint32_t n_pre = 0u, n_loop = 0u;
            read_u32("num_prelude_layers", n_pre);
            read_u32("num_loop_layers", n_loop);
            if (n_loop > 0u && cfg.loop_core_end == 0u) {
                cfg.loop_core_start = n_pre;
                cfg.loop_core_end = n_pre + n_loop;
                if (cfg.loop_num_passes <= 1u) cfg.loop_num_passes = 2u;
            }
        }
        // Cross-layer IndexShare source list
        if (const auto* isl = find_cfg("index_source_layers"); isl && isl->is_array() && cfg.num_layers > 0u) {
            const auto& arr = isl->as_array();
            cfg.layer_index_source.resize(cfg.num_layers);
            if (arr.size() == cfg.num_layers) {
                for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                    cfg.layer_index_source[l] = arr[l].is_number() ? static_cast<uint32_t>(arr[l].as_int()) : l;
                }
            } else {
                std::vector<uint8_t> is_src(cfg.num_layers, 0u);
                for (const auto& iv : arr) {
                    if (iv.is_number() && iv.as_int() >= 0 && static_cast<uint32_t>(iv.as_int()) < cfg.num_layers) {
                        is_src[static_cast<uint32_t>(iv.as_int())] = 1u;
                    }
                }
                uint32_t last_src = 0u;
                bool have_src = false;
                for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                    if (is_src[l]) { last_src = l; have_src = true; cfg.layer_index_source[l] = l; }
                    else { cfg.layer_index_source[l] = have_src ? last_src : l; }
                }
            }
        }
        uint32_t glm5_idx_freq = 0u;
        read_u32("index_topk_freq", glm5_idx_freq);
        if (glm5_idx_freq == 0u) read_u32("index_share_freq", glm5_idx_freq);
        if (glm5_idx_freq > 1u && cfg.num_layers > 0u && cfg.layer_index_source.empty()) {
            cfg.layer_index_source.resize(cfg.num_layers);
            for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                cfg.layer_index_source[l] = (l / glm5_idx_freq) * glm5_idx_freq;
            }
        }
    } else if (cfg.arch == "deepseek_v41") {
        // DeepSeek-V4.1 / DeepSeek-V4.1-Flash: Single-Pass mHC (Sinkhorn-Knopp) + CSA2 (window_size + kv_source_layers +
        // index_source_layers + hierarchical block indexer) + sqrtsoftplus/noaux_tc MoE + Engram.
        cfg.rope_neox = false;
        read_u32("rope_head_dim", cfg.qk_rope_head_dim);
        if (cfg.qk_nope_head_dim == 0u && cfg.head_dim > cfg.qk_rope_head_dim) {
            cfg.qk_nope_head_dim = cfg.head_dim - cfg.qk_rope_head_dim;
        }
        read_u32("original_seq_len", cfg.rope_orig_max_seq_len);
        float rf = 0.0f;
        read_f32("rope_factor", rf);
        if (rf > 1.0f && cfg.rope_yarn_factor <= 1.0f) cfg.rope_yarn_factor = rf;
        read_u32("hc_mult", cfg.hc_count);
        if (cfg.hc_count > 1u) cfg.hc_mhc = true;
        read_u32("window_size", cfg.indexer_local_window);
        read_u32("index_n_heads", cfg.indexer_head_count);
        read_u32("index_head_dim", cfg.indexer_head_dim);
        read_u32("index_topk", cfg.indexer_top_k);
        read_u32("candidate_block_size", cfg.indexer_candidate_block_size);
        read_u32("candidate_topk_blocks", cfg.indexer_candidate_topk_blocks);
        if (find_cfg("scoring_func") == nullptr && find_cfg("score_func") == nullptr) {
            cfg.expert_gating_func = ModelConfig::MoEGatingFunc::SqrtSoftplus;
        }
        auto build_source_map = [&](const char* key, std::vector<uint32_t>& out_map) {
            if (const auto* sl = find_cfg(key); sl && sl->is_array() && cfg.num_layers > 0u) {
                const auto& arr = sl->as_array();
                out_map.resize(cfg.num_layers);
                if (arr.size() == cfg.num_layers) {
                    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                        out_map[l] = arr[l].is_number() ? static_cast<uint32_t>(arr[l].as_int()) : l;
                    }
                } else {
                    std::vector<uint8_t> is_src(cfg.num_layers, 0u);
                    for (const auto& iv : arr) {
                        if (iv.is_number() && iv.as_int() >= 0 && static_cast<uint32_t>(iv.as_int()) < cfg.num_layers) {
                            is_src[static_cast<uint32_t>(iv.as_int())] = 1u;
                        }
                    }
                    uint32_t last_src = 0u;
                    bool have_src = false;
                    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                        if (is_src[l]) { last_src = l; have_src = true; out_map[l] = l; }
                        else { out_map[l] = have_src ? last_src : l; }
                    }
                }
            }
        };
        build_source_map("kv_source_layers", cfg.layer_kv_source);
        build_source_map("index_source_layers", cfg.layer_index_source);
    } else if (cfg.arch == "kimi_k3") {
        // Moonshot AI Kimi-K3: Hybrid KDA (channel-wise forget gate) + Gated MLA (o_gate) +
        // Block Attention Residuals (attn_res_block_size) + Stable LatentMoE + SiTU-GLU (beta1=4, beta2=25).
        cfg.gdn_channel_wise_decay = true;
        if (cfg.is_mla()) cfg.rope_neox = false;
        read_u32("attn_res_block_size", cfg.attn_res_block_size);
        if (const auto* og = find_cfg("mla_use_output_gate"); og && og->is_bool()) {
            cfg.mla_use_output_gate = og->as_bool();
        } else {
            cfg.mla_use_output_gate = true;
        }
        if (find_cfg("hidden_act") == nullptr && find_cfg("hidden_activation") == nullptr) {
            cfg.ffn_act = ModelConfig::FfnActKind::SiTU;
        }
        if (find_cfg("scoring_func") == nullptr && find_cfg("score_func") == nullptr) {
            cfg.expert_gating_sigmoid = true;
            cfg.expert_gating_func = ModelConfig::MoEGatingFunc::Sigmoid;
        }
    } else if (cfg.arch == "minimax_m2") {
        // MiniMax-M2 / M2.5: sigmoid MoE + e_score_correction_bias + full-vector QK RMSNorm + partial RoPE.
        cfg.expert_gating_sigmoid = true;
        cfg.expert_gating_func = ModelConfig::MoEGatingFunc::Sigmoid;
        cfg.norm_topk_prob = true;
        cfg.has_qk_norm = true;
    } else if (cfg.arch == "minimax_m3" || cfg.arch == "minimax_m4") {
        // MiniMax-M3 / M3-VL (MSA block-sparse GQA, block=128) & MiniMax-M4 (MSA2 block-sparse GQA, block=16 + lookahead):
        // Gemma (1+w) RMSNorm, SwiGLU-OAI, per-head QK-norm, partial RoPE, sigmoid MoE + routing bias.
        cfg.expert_gating_sigmoid = true;
        cfg.expert_gating_func = ModelConfig::MoEGatingFunc::Sigmoid;
        cfg.norm_topk_prob = true;
        if (const auto* uq = find_cfg("use_qk_norm"); uq && uq->is_bool()) cfg.has_qk_norm = uq->as_bool();
        else cfg.has_qk_norm = true;
        if (find_cfg("hidden_act") == nullptr && find_cfg("hidden_activation") == nullptr) {
            cfg.ffn_act = ModelConfig::FfnActKind::SwiGLUOAI;
        }
        if (const auto* aog = find_cfg("attention_output_gate"); aog && aog->is_bool()) {
            cfg.has_attn_output_gate = aog->as_bool();
        }
        auto read_msa_u32 = [&](const char* key, uint32_t& dst) {
            if (const auto* v = find_cfg(key); v && v->is_number()) {
                dst = static_cast<uint32_t>(v->as_int());
            } else if (const auto* sac = find_cfg("sparse_attention_config"); sac && sac->is_object()) {
                if (const auto* sv = sac->find(key); sv && sv->is_number()) {
                    dst = static_cast<uint32_t>(sv->as_int());
                }
            }
        };
        read_msa_u32("index_block_size", cfg.msa_block_size);
        read_msa_u32("index_topk_blocks", cfg.msa_topk_blocks);
        read_msa_u32("index_local_blocks", cfg.msa_local_blocks);
        read_msa_u32("index_init_blocks", cfg.msa_init_blocks);
        read_msa_u32("index_lookahead", cfg.msa_lookahead);
        read_msa_u32("indexer_num_heads", cfg.indexer_head_count);
        if (cfg.indexer_head_count == 0u) read_msa_u32("index_n_heads", cfg.indexer_head_count);
        read_msa_u32("indexer_head_dim", cfg.indexer_head_dim);
        if (cfg.indexer_head_dim == 0u) read_msa_u32("index_head_dim", cfg.indexer_head_dim);
        uint32_t msa_idx_topk_tokens = 0u;
        read_msa_u32("index_topk", msa_idx_topk_tokens);
        if (cfg.arch == "minimax_m4") {
            if (cfg.msa_block_size == 0u) cfg.msa_block_size = 16u;
            if (cfg.msa_topk_blocks == 0u) {
                cfg.msa_topk_blocks = (msa_idx_topk_tokens > 0u) ? std::max<uint32_t>(1u, msa_idx_topk_tokens / cfg.msa_block_size) : 128u;
            }
            if (cfg.msa_lookahead == 0u) cfg.msa_lookahead = 2u;
        } else {
            if (cfg.msa_block_size == 0u) cfg.msa_block_size = 128u;
            if (cfg.msa_topk_blocks == 0u) {
                cfg.msa_topk_blocks = (msa_idx_topk_tokens > 0u) ? std::max<uint32_t>(1u, msa_idx_topk_tokens / cfg.msa_block_size) : 16u;
            }
        }
        if (const auto* lt = find_cfg("layer_types"); lt && lt->is_array() && cfg.num_layers > 0u) {
            cfg.layer_is_msa.assign(cfg.num_layers, 0u);
            for (uint32_t l = 0u; l < cfg.num_layers && l < lt->as_array().size(); ++l) {
                const std::string t = lt->as_array()[l].is_string() ? lt->as_array()[l].as_string() : "";
                if (t.find("minimax_m3_sparse") != std::string::npos || t == "msa" || t == "msa2") {
                    cfg.layer_is_msa[l] = 1u;
                }
            }
        }
    }

    // Encoder / Embedder / Reranker configuration (Jina-v3, Jina-Reranker-v3/v3.5, Qwen3-Embedding/Reranker, BERT/RoBERTa/XLM-R/BGE/E5/Nomic/ModernBERT)
    {
        std::string arch_cls;
        if (const auto* av = root.find("architectures"); av && av->is_array() && !av->as_array().empty() && av->as_array()[0].is_string()) {
            arch_cls = av->as_array()[0].as_string();
        }
        // Detect Jina Embeddings v3 (XLM-RoBERTa + RoPE + GeGLU + task-specific inline LoRA)
        const bool has_jina_lora = (find_cfg("lora_adaptations") != nullptr && find_cfg("lora_adaptations")->is_array());
        if (cfg.arch == "xlm-roberta" && (has_jina_lora || find_cfg("rotary_emb_base") != nullptr)) {
            cfg.arch = "jina_v3";
        }
        if (cfg.arch == "bert" || cfg.arch == "roberta" || cfg.arch == "xlm-roberta") {
            cfg.is_encoder_only = true;
            cfg.use_bidirectional_attn = true;
            cfg.use_layernorm = true;
            cfg.post_layernorm = true;
            cfg.has_abs_pos_emb = true;
            cfg.has_embed_layernorm = true;
            cfg.non_gated_gelu_ffn = true;
            cfg.ffn_gelu_exact = true;
            cfg.no_rope = true;
            uint32_t tvs = 0u;
            read_u32("type_vocab_size", tvs);
            if (tvs > 0u) cfg.has_token_type_emb = true;
            if (cfg.arch == "roberta" || cfg.arch == "xlm-roberta") {
                uint32_t pad_id = 1u;
                read_u32("pad_token_id", pad_id);
                cfg.pos_emb_offset = pad_id + 1u;
            }
            if (const auto* ha = find_cfg("hidden_act"); ha && ha->is_string()) {
                const auto& has = ha->as_string();
                if (has == "gelu_new" || has == "gelu_pytorch_tanh" || has == "gelu_fast") {
                    cfg.ffn_gelu_exact = false;
                }
            }
        } else if (cfg.arch == "jina_v3" || cfg.arch == "jina_bert" || cfg.arch == "nomic_bert") {
            cfg.is_encoder_only = true;
            cfg.use_bidirectional_attn = true;
            cfg.use_layernorm = true;
            cfg.post_layernorm = true;
            cfg.has_embed_layernorm = true;
            cfg.no_rope = false;
            cfg.has_abs_pos_emb = false;
            cfg.use_gelu = true;
            cfg.ffn_gelu_exact = true;
            float reb = 0.0f;
            read_f32("rotary_emb_base", reb);
            if (reb > 0.0f) cfg.rope_theta = reb;
            if (const auto* prf = find_cfg("rotary_emb_fraction"); prf && prf->is_number() && cfg.head_dim > 0) {
                const float f = static_cast<float>(prf->as_double());
                if (f > 0.0f && f < 1.0f) cfg.rope_dim = static_cast<uint32_t>(std::lround(cfg.head_dim * f));
            }
            if (const auto* la = find_cfg("lora_adaptations"); la && la->is_array()) {
                cfg.lora_task_names.clear();
                for (const auto& item : la->as_array()) {
                    if (item.is_string()) cfg.lora_task_names.push_back(item.as_string());
                }
            }
            read_u32("lora_rank", cfg.lora_rank);
            read_f32("lora_alpha", cfg.lora_alpha);
            if (const auto* lb = find_cfg("lora_main_params_trainable"); lb && cfg.lora_rank == 0u) {
                cfg.lora_rank = 4u;
            }
            if (const auto* ha = find_cfg("hidden_act"); ha && ha->is_string() && ha->as_string() == "silu") {
                cfg.use_gelu = false;
            }
        } else if (cfg.arch == "modernbert") {
            cfg.is_encoder_only = true;
            cfg.use_bidirectional_attn = true;
            cfg.use_layernorm = true;
            cfg.post_layernorm = false;
            cfg.has_embed_layernorm = true;
            cfg.no_rope = false;
            cfg.has_abs_pos_emb = false;
            cfg.use_gelu = true;
            cfg.ffn_gelu_exact = true;
            read_f32("norm_eps", cfg.layer_norm_eps);
            if (cfg.layer_norm_eps > 0.0f) cfg.rms_norm_eps = cfg.layer_norm_eps;
            float g_th = 160000.0f, l_th = 10000.0f;
            read_f32("global_rope_theta", g_th);
            read_f32("local_rope_theta", l_th);
            cfg.rope_theta = g_th;
            uint32_t loc_win = 0u, g_every = 3u;
            read_u32("local_attention", loc_win);
            read_u32("global_attn_every_n_layers", g_every);
            if (loc_win > 0u) {
                cfg.sliding_window = loc_win;
                cfg.sliding_window_pattern = g_every;
            }
            if (cfg.num_layers > 0u && g_every > 0u) {
                cfg.layer_is_full_attn.resize(cfg.num_layers, 0u);
                cfg.layer_rope_theta.resize(cfg.num_layers, l_th);
                for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                    const bool full = ((l % g_every) == 0u);
                    cfg.layer_is_full_attn[l] = full ? 1u : 0u;
                    cfg.layer_rope_theta[l] = full ? g_th : l_th;
                }
            }
        }

        // Jina Reranker v3 / v3.5 (JinaForRanking / Qwen3-0.6B + 3L2G SWA/global + LBNL projector)
        if (const auto* dv = find_cfg("doc_embed_token_id"); dv && dv->is_number()) {
            cfg.jina_doc_emb_token_id = static_cast<int32_t>(dv->as_int());
        } else if (const auto* dv2 = find_cfg("doc_emb_token_id"); dv2 && dv2->is_number()) {
            cfg.jina_doc_emb_token_id = static_cast<int32_t>(dv2->as_int());
        }
        if (const auto* qv = find_cfg("query_embed_token_id"); qv && qv->is_number()) {
            cfg.jina_query_emb_token_id = static_cast<int32_t>(qv->as_int());
        } else if (const auto* qv2 = find_cfg("query_emb_token_id"); qv2 && qv2->is_number()) {
            cfg.jina_query_emb_token_id = static_cast<int32_t>(qv2->as_int());
        }
        if (arch_cls.find("JinaForRanking") != std::string::npos ||
            arch_cls.find("JinaReranker") != std::string::npos ||
            cfg.jina_doc_emb_token_id >= 0 || cfg.jina_query_emb_token_id >= 0) {
            cfg.is_encoder_only = true;
            cfg.has_jina_projector = true;
            cfg.rerank_mode = ModelConfig::RerankMode::JinaLbnl;
        }
        if (arch_cls.find("ForSequenceClassification") != std::string::npos) {
            cfg.is_encoder_only = true;
            cfg.has_classifier_head = true;
            cfg.rerank_mode = ModelConfig::RerankMode::CrossEncoder;
        }
        if (const auto* md = find_cfg("matryoshka_dimensions"); md && md->is_array() && !md->as_array().empty() && md->as_array()[0].is_number()) {
            cfg.default_embed_dim = static_cast<uint32_t>(md->as_array()[0].as_int());
        }
    }

    // Global leading dense layers & moe_layer_freq schedules (DeepSeek-V2..V4.1, Kimi-K2/K3, GLM-4.5..5.4, MiniMax-M3.1-Flash)
    if (cfg.is_moe() && cfg.num_layers > 0u && cfg.layer_moe_ffn_len.empty()) {
        const uint32_t eff_moe_ff = (cfg.moe_intermediate_size > 0u) ? cfg.moe_intermediate_size : cfg.intermediate_size;
        uint32_t first_k_dense = 0u;
        read_u32("first_k_dense_replace", first_k_dense);
        if (first_k_dense == 0u) read_u32("first_k_dense", first_k_dense);
        const JsonValue* mlf = find_cfg("moe_layer_freq");
        if (mlf && mlf->is_array() && !mlf->as_array().empty()) {
            cfg.layer_moe_ffn_len.assign(cfg.num_layers, 0u);
            for (uint32_t l = 0u; l < cfg.num_layers && l < mlf->as_array().size(); ++l) {
                if (mlf->as_array()[l].is_number() && mlf->as_array()[l].as_int() != 0) {
                    cfg.layer_moe_ffn_len[l] = eff_moe_ff;
                }
            }
            for (uint32_t l = 0u; l < std::min(first_k_dense, cfg.num_layers); ++l) {
                cfg.layer_moe_ffn_len[l] = 0u;
            }
        } else if (first_k_dense > 0u || (mlf && mlf->is_number() && mlf->as_int() > 1)) {
            const uint32_t freq = (mlf && mlf->is_number() && mlf->as_int() > 0)
                                      ? static_cast<uint32_t>(mlf->as_int()) : 1u;
            cfg.layer_moe_ffn_len.assign(cfg.num_layers, 0u);
            for (uint32_t l = first_k_dense; l < cfg.num_layers; ++l) {
                if (freq <= 1u || ((l - first_k_dense) % freq) == 0u) {
                    cfg.layer_moe_ffn_len[l] = eff_moe_ff;
                }
            }
        }
    }

    if (cfg.is_mla()) {
        if (cfg.qk_nope_head_dim > 0 && cfg.qk_rope_head_dim > 0) {
            cfg.head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        }
        if (cfg.v_head_dim == 0) cfg.v_head_dim = cfg.head_dim;
        cfg.num_kv_heads = cfg.num_heads;
    }

    if (const auto* v = find_cfg("tie_word_embeddings"); v && v->is_bool()) {
        cfg.tie_word_embeddings = v->as_bool();
    }

    // Unified multimodal vision_config parsing (Qwen2.5/3/3.5/4-VL, Pixtral/Mistral3, Gemma3/4 SigLIP, CLIP/LLaVA)
    if (const auto* vc_j = root.find("vision_config"); vc_j && vc_j->is_object()) {
        auto& vc = cfg.vision;
        auto v_u32 = [&](const char* k, uint32_t& dst) {
            if (const auto* x = vc_j->find(k); x && x->is_number() && x->as_int() >= 0) {
                dst = static_cast<uint32_t>(x->as_int());
            }
        };
        auto v_f32 = [&](const char* k, float& dst) {
            if (const auto* x = vc_j->find(k); x && x->is_number()) dst = static_cast<float>(x->as_double());
        };
        v_u32("depth", vc.depth);
        if (vc.depth == 0u) v_u32("num_hidden_layers", vc.depth);
        v_u32("hidden_size", vc.hidden_size);
        if (vc.hidden_size == 0u) v_u32("mm_embed_dim", vc.hidden_size);
        v_u32("intermediate_size", vc.intermediate_size);
        v_u32("pooling_kernel_size", vc.spatial_merge_size);
        v_u32("mm_posemb_size", vc.num_position_embeddings);
        v_u32("num_soft_tokens", vc.max_soft_tokens);
        v_u32("output_proj_dims", vc.out_hidden_size);
        v_u32("num_heads", vc.num_heads);
        if (vc.num_heads == 0u) v_u32("num_attention_heads", vc.num_heads);
        v_u32("patch_size", vc.patch_size);
        v_u32("temporal_patch_size", vc.temporal_patch_size);
        v_u32("in_channels", vc.num_channels);
        if (const auto* nc = vc_j->find("num_channels"); nc && nc->is_number() && nc->as_int() > 0) {
            vc.num_channels = static_cast<uint32_t>(nc->as_int());
        }
        v_u32("spatial_merge_size", vc.spatial_merge_size);
        v_u32("image_size", vc.image_size);
        v_u32("max_image_size", vc.max_image_size);
        v_u32("out_hidden_size", vc.out_hidden_size);
        if (vc.out_hidden_size == 0u) vc.out_hidden_size = cfg.hidden_size;
        v_u32("num_position_embeddings", vc.num_position_embeddings);
        v_f32("layer_norm_eps", vc.eps);
        v_f32("rms_norm_eps", vc.eps);
        v_f32("rope_theta", vc.rope_theta);
        if (const auto* rp = vc_j->find("rope_parameters"); rp && rp->is_object()) {
            if (const auto* rt = rp->find("rope_theta"); rt && rt->is_number()) {
                vc.rope_theta = static_cast<float>(rt->as_double());
            }
        }
        if (const auto* ha = vc_j->find("hidden_act"); ha && ha->is_string()) {
            vc.gelu_tanh = (ha->as_string() != "gelu");
        }
        if (const auto* ds = vc_j->find("deepstack_visual_indexes"); ds && ds->is_array()) {
            vc.deepstack_layers.clear();
            for (const auto& it : ds->as_array()) {
                if (it.is_number() && it.as_int() >= 0) vc.deepstack_layers.push_back(static_cast<uint32_t>(it.as_int()));
            }
        }
        std::string vmt;
        if (const auto* mt = vc_j->find("model_type"); mt && mt->is_string()) vmt = mt->as_string();
        if ((vmt.find("gemma4_unified") != std::string::npos || vmt.find("unified_vision") != std::string::npos) &&
            vc.hidden_size > 0u) {
            vc.family = ModelConfig::VisionFamily::Gemma4Unified;
            if (vc.patch_size == 0u) vc.patch_size = 16u;
            if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 3u;
            if (vc.max_soft_tokens == 0u) vc.max_soft_tokens = 280u;
            v_f32("rms_norm_eps", vc.eps);
            vc.image_mean[0] = 0.0f; vc.image_mean[1] = 0.0f; vc.image_mean[2] = 0.0f;
            vc.image_std[0]  = 1.0f; vc.image_std[1]  = 1.0f; vc.image_std[2]  = 1.0f;
        } else if (vc.depth > 0u && vc.hidden_size > 0u) {
            if (vmt.find("muse_glimmer") != std::string::npos || cfg.arch == "museglimmer") {
                vc.family = ModelConfig::VisionFamily::MuseGlimmer;
                vc.use_rmsnorm = false;
                vc.gelu_tanh = false;
                if (vc.patch_size == 0u) vc.patch_size = 14u;
                if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 2u;
                vc.image_mean[0] = 0.5f; vc.image_mean[1] = 0.5f; vc.image_mean[2] = 0.5f;
                vc.image_std[0]  = 0.5f; vc.image_std[1]  = 0.5f; vc.image_std[2]  = 0.5f;
            } else if (vmt.find("llama4") != std::string::npos || cfg.arch == "llama4") {
                vc.family = ModelConfig::VisionFamily::Llama4;
                vc.use_rmsnorm = false;
                vc.has_class_embedding = true;
                if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 2u;
                vc.image_mean[0] = 0.5f; vc.image_mean[1] = 0.5f; vc.image_mean[2] = 0.5f;
                vc.image_std[0]  = 0.5f; vc.image_std[1]  = 0.5f; vc.image_std[2]  = 0.5f;
            } else if (vmt.find("glm4v") != std::string::npos || vmt.find("glm5v") != std::string::npos) {
                vc.family = ModelConfig::VisionFamily::Glm4V;
                vc.use_rmsnorm = true;
                if (vc.temporal_patch_size <= 1u) vc.temporal_patch_size = 2u;
                if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 2u;
            } else if (vmt.find("deepseek") != std::string::npos) {
                vc.family = ModelConfig::VisionFamily::DeepSeek4V;
                vc.use_rmsnorm = true;
                if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 3u;
            } else if (vmt.find("minimax") != std::string::npos) {
                vc.family = ModelConfig::VisionFamily::MiniMaxM3V;
                vc.use_rmsnorm = false;
                vc.gelu_tanh = false;
                if (vc.temporal_patch_size <= 1u) vc.temporal_patch_size = 2u;
                if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 2u;
            } else if (vmt.find("intern") != std::string::npos) {
                vc.family = ModelConfig::VisionFamily::InternVL;
                vc.has_class_embedding = true;
                if (vc.spatial_merge_size <= 1u) vc.spatial_merge_size = 2u;
            } else if (vmt.find("pixtral") != std::string::npos || cfg.arch == "nemochonk") {
                vc.family = ModelConfig::VisionFamily::Pixtral;
                vc.use_rmsnorm = true;
                vc.pixtral_rope_neox = false;
            } else if (vmt.find("qwen") != std::string::npos || vc.temporal_patch_size > 1u ||
                       vc.num_position_embeddings > 0u ||
                       cfg.arch == "qwen4exp" || cfg.arch == "qwen35" || cfg.arch == "qwen35moe") {
                vc.family = ModelConfig::VisionFamily::QwenVL;
                vc.use_rmsnorm = false;
                if (vc.temporal_patch_size == 0u) vc.temporal_patch_size = 2u;
                if (vc.spatial_merge_size == 0u) vc.spatial_merge_size = 2u;
                vc.image_mean[0] = 0.5f; vc.image_mean[1] = 0.5f; vc.image_mean[2] = 0.5f;
                vc.image_std[0]  = 0.5f; vc.image_std[1]  = 0.5f; vc.image_std[2]  = 0.5f;
            } else if (vmt.find("siglip") != std::string::npos || cfg.arch == "gemma3" || cfg.arch == "gemma4") {
                vc.family = ModelConfig::VisionFamily::Siglip;
                vc.image_mean[0] = 0.5f; vc.image_mean[1] = 0.5f; vc.image_mean[2] = 0.5f;
                vc.image_std[0]  = 0.5f; vc.image_std[1]  = 0.5f; vc.image_std[2]  = 0.5f;
            } else {
                vc.family = ModelConfig::VisionFamily::Clip;
            }
        }
        auto top_i32 = [&](std::initializer_list<const char*> keys, int32_t& dst) {
            for (const char* k : keys) {
                if (const auto* x = root.find(k); x && x->is_number()) {
                    dst = static_cast<int32_t>(x->as_int());
                    return;
                }
            }
        };
        top_i32({"image_token_id", "image_token_index"}, vc.image_token_id);
        top_i32({"image_break_token_id"}, vc.image_break_token_id);
        top_i32({"image_end_token_id"}, vc.image_end_token_id);
        top_i32({"vision_start_token_id", "boi_token_id", "boi_token_index"}, vc.vision_start_token_id);
        top_i32({"vision_end_token_id", "eoi_token_id", "eoi_token_index"}, vc.vision_end_token_id);
    }

    // Unified multimodal audio_config parsing (Gemma 4 Unified Audio, Whisper/Conformer audio towers)
    if (const auto* ac_j = root.find("audio_config"); ac_j && ac_j->is_object()) {
        auto& ac = cfg.audio;
        auto a_u32 = [&](const char* k, uint32_t& dst) {
            if (const auto* x = ac_j->find(k); x && x->is_number() && x->as_int() >= 0) dst = static_cast<uint32_t>(x->as_int());
        };
        auto a_f32 = [&](const char* k, float& dst) {
            if (const auto* x = ac_j->find(k); x && x->is_number()) dst = static_cast<float>(x->as_double());
        };
        a_u32("hidden_size", ac.hidden_size);
        if (ac.hidden_size == 0u) a_u32("d_model", ac.hidden_size);
        if (ac.hidden_size == 0u) a_u32("audio_embed_dim", ac.hidden_size);
        a_u32("audio_samples_per_token", ac.samples_per_token);
        a_u32("sampling_rate", ac.sample_rate);
        a_u32("num_hidden_layers", ac.depth);
        if (ac.depth == 0u) a_u32("encoder_layers", ac.depth);
        a_u32("encoder_attention_heads", ac.num_heads);
        if (ac.num_heads == 0u) a_u32("num_attention_heads", ac.num_heads);
        a_u32("encoder_ffn_dim", ac.intermediate_size);
        if (ac.intermediate_size == 0u) a_u32("intermediate_size", ac.intermediate_size);
        a_u32("num_mel_bins", ac.n_mels);
        a_u32("output_proj_dims", ac.out_hidden_size);
        a_f32("rms_norm_eps", ac.eps);
        std::string amt;
        if (const auto* mt = ac_j->find("model_type"); mt && mt->is_string()) amt = mt->as_string();
        if (amt.find("gemma4_unified") != std::string::npos || (ac.depth == 0u && ac.samples_per_token > 0u)) {
            ac.family = ModelConfig::AudioFamily::Gemma4Unified;
            if (ac.out_hidden_size == ac.hidden_size) ac.out_hidden_size = cfg.hidden_size;
        } else if (ac.depth > 0u && ac.hidden_size > 0u) {
            ac.family = ModelConfig::AudioFamily::WhisperMel;
        }
        auto top_a = [&](std::initializer_list<const char*> keys, int32_t& dst) {
            for (const char* k : keys) {
                if (const auto* x = root.find(k); x && x->is_number()) { dst = static_cast<int32_t>(x->as_int()); return; }
            }
        };
        top_a({"boa_token_id", "audio_start_token_id"}, ac.boa_token_id);
        top_a({"audio_token_id", "audio_token_index"}, ac.audio_token_id);
        top_a({"eoa_token_index", "eoa_token_id", "audio_end_token_id"}, ac.eoa_token_id);
    }
    if (const auto* v = find_cfg("norm_topk_prob"); v && v->is_bool()) {
        cfg.norm_topk_prob = v->as_bool();
    }
    if (const auto* v = find_cfg("bos_token_id")) {
        if (v->is_number()) {
            cfg.bos_token_id = static_cast<int32_t>(v->as_int());
        } else if (v->is_array() && !v->as_array().empty() && v->as_array()[0].is_number()) {
            cfg.bos_token_id = static_cast<int32_t>(v->as_array()[0].as_int());
        }
    }
    if (const auto* v = find_cfg("eos_token_id")) {
        if (v->is_number()) {
            cfg.eos_token_id = static_cast<int32_t>(v->as_int());
        } else if (v->is_array() && !v->as_array().empty()) {
            cfg.eos_token_id = static_cast<int32_t>(v->as_array()[0].as_int());
            for (std::size_t i = 1; i < v->as_array().size(); ++i) {
                if (v->as_array()[i].is_number()) {
                    const int32_t id = static_cast<int32_t>(v->as_array()[i].as_int());
                    if (id >= 0 && !cfg.is_eos_token(id)) cfg.eos_token_ids.push_back(id);
                }
            }
        }
    }

    if (cfg.num_kv_heads == 0) cfg.num_kv_heads = cfg.num_heads;
    if (cfg.head_dim == 0 && cfg.num_heads > 0) cfg.head_dim = cfg.hidden_size / cfg.num_heads;
    if (cfg.moe_intermediate_size == 0) cfg.moe_intermediate_size = cfg.intermediate_size;
}

void parse_hf_tokenizer_json(const JsonValue& root, TokenizerSpec& tok) {
    if (!root.is_object()) return;
    const auto* model = root.find("model");
    if (!model || !model->is_object()) return;

    if (const auto* t = model->find("type"); t && t->is_string()) {
        if (t->as_string() == "Unigram") tok.model_type = "unigram";
        else if (t->as_string() == "WordPiece") tok.model_type = "wordpiece";
        else tok.model_type = "bpe";
    }

    if (const auto* vocab = model->find("vocab")) {
        if (vocab->is_object()) {
            int64_t max_id = -1;
            for (const auto& [_, idv] : vocab->as_object()) {
                max_id = std::max(max_id, idv.as_int());
            }
            if (max_id >= 0 && max_id < 4000000) {
                tok.vocab.assign(static_cast<std::size_t>(max_id + 1), "");
                for (const auto& [piece, idv] : vocab->as_object()) {
                    const int64_t id = idv.as_int();
                    if (id >= 0) tok.vocab[static_cast<std::size_t>(id)] = piece;
                }
            }
        } else if (vocab->is_array()) {
            tok.vocab.reserve(vocab->as_array().size());
            tok.scores.reserve(vocab->as_array().size());
            for (const auto& item : vocab->as_array()) {
                if (item.is_array() && item.as_array().size() >= 2) {
                    tok.vocab.push_back(item.as_array()[0].as_string());
                    tok.scores.push_back(static_cast<float>(item.as_array()[1].as_double()));
                }
            }
        }
    }

    if (const auto* pp = root.find("post_processor")) {
        if (pp->is_null()) {
            tok.add_bos = false;
        } else if (pp->is_object()) {
            if (const auto* ppt = pp->find("type"); ppt && ppt->is_string() && ppt->as_string() == "ByteLevel") {
                tok.add_bos = false;
            }
        }
    }
    if (const auto* added = root.find("added_tokens"); added && added->is_array()) {
        for (const auto& item : added->as_array()) {
            const auto* idv = item.find("id");
            const auto* content = item.find("content");
            if (idv && content && idv->is_number() && content->is_string()) {
                const int64_t raw_id = idv->as_int();
                if (raw_id < 0 || raw_id >= 4000000) continue;
                const std::size_t id = static_cast<std::size_t>(raw_id);
                if (id >= tok.vocab.size()) tok.vocab.resize(id + 1);
                tok.vocab[id] = content->as_string();
                const auto* sp = item.find("special");
                if (sp && sp->is_bool() && sp->as_bool()) {
                    tok.special_token_ids.push_back(static_cast<int32_t>(raw_id));
                }
            }
        }
    }

    auto has_byte_level = [](const auto& self, const JsonValue* node) -> bool {
        if (!node || !node->is_object()) return false;
        if (const auto* t = node->find("type"); t && t->is_string() && t->as_string() == "ByteLevel") {
            return true;
        }
        for (const char* key : {"pretokenizers", "decoders"}) {
            if (const auto* arr = node->find(key); arr && arr->is_array()) {
                for (const auto& sub : arr->as_array()) {
                    if (self(self, &sub)) return true;
                }
            }
        }
        return false;
    };
    auto has_spm_space = [](const auto& self, const JsonValue* node) -> bool {
        if (!node || !node->is_object()) return false;
        if (const auto* t = node->find("type"); t && t->is_string()) {
            const std::string& ts = t->as_string();
            if (ts == "Metaspace") return true;
            if (ts == "Replace") {
                if (const auto* c = node->find("content"); c && c->is_string() && c->as_string() == "\xe2\x96\x81") {
                    return true;
                }
                if (const auto* pat = node->find("pattern"); pat && pat->is_object()) {
                    if (const auto* ps = pat->find("String"); ps && ps->is_string() && ps->as_string() == "\xe2\x96\x81") {
                        return true;
                    }
                }
            }
        }
        for (const char* key : {"pretokenizers", "decoders", "normalizers"}) {
            if (const auto* arr = node->find(key); arr && arr->is_array()) {
                for (const auto& sub : arr->as_array()) {
                    if (self(self, &sub)) return true;
                }
            }
        }
        return false;
    };
    auto detect_spm_prepend = [](const auto& self, const JsonValue* node) -> int8_t {
        if (!node || !node->is_object()) return -1;
        if (const auto* t = node->find("type"); t && t->is_string()) {
            const std::string& ts = t->as_string();
            if (ts == "Prepend") {
                if (const auto* ps = node->find("prepend"); ps && ps->is_string() && ps->as_string() == "\xe2\x96\x81") {
                    return 1;
                }
            } else if (ts == "Metaspace") {
                if (const auto* ps = node->find("prepend_scheme"); ps && ps->is_string()) {
                    return (ps->as_string() == "never") ? 0 : 1;
                }
                if (const auto* aps = node->find("add_prefix_space"); aps && aps->is_bool()) {
                    return aps->as_bool() ? 1 : 0;
                }
                return 1;
            }
        }
        for (const char* key : {"pretokenizers", "normalizers"}) {
            if (const auto* arr = node->find(key); arr && arr->is_array()) {
                for (const auto& sub : arr->as_array()) {
                    const int8_t r = self(self, &sub);
                    if (r >= 0) return r;
                }
            }
        }
        return -1;
    };
    if (has_byte_level(has_byte_level, root.find("decoder")) ||
        has_byte_level(has_byte_level, root.find("pre_tokenizer"))) {
        tok.byte_level_bpe = true;
    } else if (has_spm_space(has_spm_space, root.find("normalizer")) ||
               has_spm_space(has_spm_space, root.find("decoder")) ||
               has_spm_space(has_spm_space, root.find("pre_tokenizer"))) {
        tok.spm_space_bpe = true;
        int8_t prep = detect_spm_prepend(detect_spm_prepend, root.find("pre_tokenizer"));
        if (prep < 0) prep = detect_spm_prepend(detect_spm_prepend, root.find("normalizer"));
        if (prep >= 0) tok.add_space_prefix = prep;
    }
    if (const auto* merges = model->find("merges"); merges && merges->is_array()) {
        tok.merges.reserve(merges->as_array().size());
        for (const auto& m : merges->as_array()) {
            if (m.is_string()) {
                tok.merges.push_back(m.as_string());
            } else if (m.is_array() && m.as_array().size() == 2) {
                tok.merges.push_back(m.as_array()[0].as_string() + " " + m.as_array()[1].as_string());
            }
        }
    }
}


namespace {
// Native Mistral Large 5 / NemoChonk-Nano-95B Safetensors loader (params.json + consolidated-*.safetensors).
// Maps Mistral sublayer schedule (`hybrid_layer_pattern`) directly into Smoothinfer's `blk.B.*` graph:
//   - Wide-residual logits -> sigmoid/retention static HC weights
//   - GDP head-major [H, R, D] -> Householder-major [R, H, D] + concatenated [q;k;v]_conv1d + -exp(A_log)
//   - Parallel OCP-MXFP4 (2j, 2j+1 nibbles + UE8M0) -> GGML BlockMXFP4 (j, j+16 nibbles + UE8M0)
bool load_nemochonk_params_and_map(const JsonValue& root, ModelArchive& archive) {
    if (!root.is_object()) return false;
    const auto* pat_v = root.find("hybrid_layer_pattern");
    const auto* gdp_v = root.find("gdp");
    const auto* moe_v = root.find("moe");
    if (!pat_v || !pat_v->is_string() || !gdp_v || !gdp_v->is_object() || !moe_v || !moe_v->is_object()) {
        return false;
    }

    struct NcBlock {
        char mixer = 'M';
        char ffn = 0;
        int mix = 0;
        int ffn_at = -1;
    };
    const std::string pattern = pat_v->as_string();
    std::vector<NcBlock> blocks;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        if (c == 'M' || c == '*') {
            blocks.push_back(NcBlock{c, 0, static_cast<int>(i), -1});
        } else if (c == '-' || c == 'E') {
            if (blocks.empty() || blocks.back().ffn != 0) return false;
            blocks.back().ffn = c;
            blocks.back().ffn_at = (c == 'E') ? blocks.back().mix : static_cast<int>(i);
        } else {
            return false;
        }
    }
    if (blocks.empty()) return false;

    auto read_u32 = [](const JsonValue& obj, const char* k, uint32_t& dst) {
        if (const auto* v = obj.find(k); v && v->is_number()) dst = static_cast<uint32_t>(v->as_int());
    };
    auto read_f32 = [](const JsonValue& obj, const char* k, float& dst) {
        if (const auto* v = obj.find(k); v && v->is_number()) dst = static_cast<float>(v->as_double());
    };

    auto& cfg = archive.config;
    cfg.arch = "nemochonk";
    cfg.num_layers = static_cast<uint32_t>(blocks.size());
    read_u32(root, "dim", cfg.hidden_size);
    read_u32(root, "hidden_dim", cfg.intermediate_size);
    read_u32(root, "n_heads", cfg.num_heads);
    read_u32(root, "n_kv_heads", cfg.num_kv_heads);
    read_u32(root, "head_dim", cfg.head_dim);
    read_u32(root, "vocab_size", cfg.vocab_size);
    read_u32(root, "max_position_embeddings", cfg.max_seq_len);
    read_f32(root, "norm_eps", cfg.rms_norm_eps);
    read_f32(root, "rope_theta", cfg.rope_theta);
    read_f32(root, "squared_relu_tanh_clamp_scale", cfg.relu_clamp);
    if (cfg.relu_clamp <= 0.0f) cfg.relu_clamp = 16.0f;

    cfg.no_rope = true;
    cfg.tie_word_embeddings = false;
    cfg.hc_static = true;
    cfg.hc_count = 3u;
    float max_forget = 0.1f;
    if (const auto* res = root.find("residual"); res && res->is_object()) {
        if (const auto* wr = res->find("wide_residual"); wr && wr->is_object()) {
            read_u32(*wr, "num_residuals", cfg.hc_count);
            if (const auto* ret = wr->find("retention"); ret && ret->is_object()) {
                read_f32(*ret, "max_forget", max_forget);
            }
        }
    }

    read_u32(*gdp_v, "n_qk_heads", cfg.gdn_num_k_heads);
    read_u32(*gdp_v, "n_v_heads", cfg.gdn_num_v_heads);
    read_u32(*gdp_v, "qk_head_dim", cfg.gdn_head_k_dim);
    read_u32(*gdp_v, "v_head_dim", cfg.gdn_head_v_dim);
    read_u32(*gdp_v, "conv_kernel_size", cfg.gdn_conv_kernel);
    read_u32(*gdp_v, "num_householder", cfg.gdn_householder_count);
    if (cfg.gdn_householder_count == 0u) cfg.gdn_householder_count = 3u;
    cfg.gdn_gate_before_norm = true;
    cfg.gdn_sigmoid_gate = false;
    cfg.gdn_tiled_v_heads = false;

    read_u32(*moe_v, "num_experts", cfg.num_experts);
    read_u32(*moe_v, "num_experts_per_tok", cfg.num_experts_per_tok);
    read_u32(*moe_v, "expert_hidden_dim", cfg.moe_intermediate_size);
    read_u32(*moe_v, "expert_latent_dim", cfg.moe_latent_size);
    read_f32(*moe_v, "routed_scale", cfg.expert_weights_scale);
    cfg.expert_gating_sigmoid = true;
    cfg.norm_topk_prob = true;
    cfg.router_bias_on_logits = false;
    if (const auto* rbs = moe_v->find("router_bias_space"); rbs && rbs->is_string()) {
        cfg.router_bias_on_logits = (rbs->as_string() == "logit" || rbs->as_string() == "logits");
    }
    if (const auto* nse = moe_v->find("num_shared_experts"); nse && nse->is_number() && nse->as_int() > 0) {
        cfg.shared_expert_intermediate_size = cfg.moe_intermediate_size;
    }

    cfg.layer_kv_heads.assign(cfg.num_layers, 0u);
    cfg.layer_is_gdn.assign(cfg.num_layers, 0u);
    cfg.layer_ffn_len.assign(cfg.num_layers, 0u);
    cfg.layer_moe_ffn_len.assign(cfg.num_layers, 0u);
    for (uint32_t b = 0; b < cfg.num_layers; ++b) {
        const bool is_gdp = (blocks[b].mixer == 'M');
        cfg.layer_is_gdn[b] = is_gdp ? 1u : 0u;
        cfg.layer_kv_heads[b] = is_gdp ? 0u : cfg.num_kv_heads;
        cfg.layer_ffn_len[b] = (blocks[b].ffn == '-') ? cfg.intermediate_size : 0u;
        cfg.layer_moe_ffn_len[b] = (blocks[b].ffn == 'E') ? cfg.moe_intermediate_size : 0u;
    }

    auto make_owned = [&](const std::string& name, DType dt, std::vector<int64_t> shape,
                          std::vector<uint8_t>&& bytes) {
        auto sp = std::make_shared<std::vector<uint8_t>>(std::move(bytes));
        archive.owned_buffers.push_back(sp);
        WeightTensor wt;
        wt.name = name;
        wt.dtype = dt;
        wt.shape = std::move(shape);
        wt.data = sp->data();
        wt.nbytes = sp->size();
        archive.tensors[name] = std::move(wt);
    };

    auto make_owned_f32 = [&](const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
        std::vector<uint8_t> bytes(vals.size() * sizeof(float));
        std::memcpy(bytes.data(), vals.data(), bytes.size());
        make_owned(name, DType::F32, std::move(shape), std::move(bytes));
    };

    auto alias_tensor = [&](const std::string& dst, const std::string& src) -> bool {
        const WeightTensor* wt = archive.find_tensor(src);
        if (!wt) return false;
        WeightTensor copy = *wt;
        copy.name = dst;
        archive.tensors[dst] = std::move(copy);
        return true;
    };

    auto read_scalar_f32 = [](const WeightTensor& wt, std::size_t idx) noexcept -> float {
        const auto* base = static_cast<const uint8_t*>(wt.data);
        if (!base) return 0.0f;
        if (wt.dtype == DType::F32) {
            float v = 0.0f;
            std::memcpy(&v, base + idx * 4u, 4u);
            return v;
        }
        if (wt.dtype == DType::F16) {
            uint16_t bits = 0;
            std::memcpy(&bits, base + idx * 2u, 2u);
            return f16_to_f32(bits);
        }
        if (wt.dtype == DType::BF16) {
            uint16_t bits = 0;
            std::memcpy(&bits, base + idx * 2u, 2u);
            return bf16_to_f32(bits);
        }
        return 0.0f;
    };

    auto read_vec_f32 = [&](const std::string& name) -> std::vector<float> {
        const WeightTensor* wt = archive.find_tensor(name);
        if (!wt) return {};
        std::size_t n = 1;
        for (int64_t d : wt->shape) n *= static_cast<std::size_t>(d);
        std::vector<float> out(n, 0.0f);
        for (std::size_t i = 0; i < n; ++i) out[i] = read_scalar_f32(*wt, i);
        return out;
    };

    auto sigmoid_f32 = [](float x) noexcept -> float {
        return 1.0f / (1.0f + std::exp(-x));
    };

    auto add_read_weights = [&](const std::string& dst, const std::string& src_logit) {
        auto logits = read_vec_f32(src_logit);
        if (logits.size() != cfg.hc_count) return;
        for (float& v : logits) v = sigmoid_f32(v);
        make_owned_f32(dst, {static_cast<int64_t>(cfg.hc_count)}, logits);
    };

    auto add_conn_weights = [&](const std::string& dst_prefix, const std::string& src_prefix) {
        add_read_weights(dst_prefix + "_read.weight", src_prefix + ".reader.read_logit");
        auto w_logits = read_vec_f32(src_prefix + ".writer.write_logit");
        if (w_logits.size() == cfg.hc_count) {
            for (float& v : w_logits) v = 2.0f * sigmoid_f32(v);
            make_owned_f32(dst_prefix + "_write.weight", {static_cast<int64_t>(cfg.hc_count)}, w_logits);
        }
        auto r_logits = read_vec_f32(src_prefix + ".writer.discount.retention_logit");
        if (r_logits.size() == cfg.hc_count) {
            std::vector<float> mix(static_cast<std::size_t>(cfg.hc_count) * cfg.hc_count, 0.0f);
            for (uint32_t c = 0; c < cfg.hc_count; ++c) {
                mix[static_cast<std::size_t>(c) * cfg.hc_count + c] = 1.0f - max_forget * sigmoid_f32(-r_logits[c]);
            }
            make_owned_f32(dst_prefix + "_mix.weight",
                           {static_cast<int64_t>(cfg.hc_count), static_cast<int64_t>(cfg.hc_count)}, mix);
        }
    };

    // Permute rows of a 2D tensor from head-major [H, R, D, cols] -> Householder-major [R, H, D, cols]
    auto permute_hr_to_rh = [&](const std::string& dst, const std::string& src,
                                uint32_t H_cnt, uint32_t R_cnt, uint32_t D_blk) {
        const WeightTensor* wt = archive.find_tensor(src);
        if (!wt || wt->shape.size() != 2) return;
        const std::size_t total_rows = static_cast<std::size_t>(wt->shape[0]);
        if (total_rows != static_cast<std::size_t>(H_cnt) * R_cnt * D_blk) return;
        const std::size_t row_bytes = wt->nbytes / total_rows;
        const std::size_t blk_bytes = static_cast<std::size_t>(D_blk) * row_bytes;
        std::vector<uint8_t> out(wt->nbytes);
        const auto* src_p = static_cast<const uint8_t*>(wt->data);
        for (uint32_t h = 0; h < H_cnt; ++h) {
            for (uint32_t r = 0; r < R_cnt; ++r) {
                const std::size_t src_off = (static_cast<std::size_t>(h) * R_cnt + r) * blk_bytes;
                const std::size_t dst_off = (static_cast<std::size_t>(r) * H_cnt + h) * blk_bytes;
                std::memcpy(out.data() + dst_off, src_p + src_off, blk_bytes);
            }
        }
        make_owned(dst, wt->dtype, wt->shape, std::move(out));
    };

    // Global tensors
    alias_tensor("token_embd.weight", "tok_embeddings.weight");
    alias_tensor("output_norm.weight", "norm.weight");
    alias_tensor("output.weight", "output.weight");
    add_read_weights("hc_head_read.weight", "wide_residual_readout.read_logit");

    struct MoePackJob {
        uint32_t blk_idx;
        int sub_idx;
        uint32_t rows_up;
        uint32_t cols_up;
        uint32_t rows_dn;
        uint32_t cols_dn;
        std::shared_ptr<std::vector<uint8_t>> up_buf;
        std::shared_ptr<std::vector<uint8_t>> dn_buf;
    };
    std::vector<MoePackJob> moe_jobs;

    const uint32_t R = cfg.gdn_householder_count;
    const uint32_t nk = cfg.gdn_num_k_heads;
    const uint32_t nv = cfg.gdn_num_v_heads;
    const uint32_t hk = cfg.gdn_head_k_dim;
    const uint32_t hv = cfg.gdn_head_v_dim;

    for (uint32_t b = 0; b < cfg.num_layers; ++b) {
        const auto& bl = blocks[b];
        const std::string gp = "blk." + std::to_string(b) + ".";
        const std::string mp = "layers." + std::to_string(bl.mix) + ".";

        alias_tensor(gp + "attn_norm.weight", mp + "attention_norm.weight");
        add_conn_weights(gp + "hc_attn", mp + "attention_connection");

        if (bl.mixer == 'M') {
            const WeightTensor* t_wq = archive.find_tensor(mp + "attention.wq.weight");
            const WeightTensor* t_wk = archive.find_tensor(mp + "attention.wk.weight");
            const WeightTensor* t_wv = archive.find_tensor(mp + "attention.wv.weight");
            if (t_wq && t_wk && t_wv && t_wq->dtype == t_wk->dtype && t_wq->dtype == t_wv->dtype &&
                t_wq->shape.size() == 2 && t_wk->shape.size() == 2 && t_wv->shape.size() == 2 &&
                t_wq->shape[1] == t_wk->shape[1] && t_wq->shape[1] == t_wv->shape[1]) {
                const uint64_t cols = static_cast<uint64_t>(t_wq->shape[1]);
                const std::size_t rb = dtype_nbytes(t_wq->dtype, static_cast<std::size_t>(cols));
                const uint64_t rq = static_cast<uint64_t>(t_wq->shape[0]);
                const uint64_t rk = static_cast<uint64_t>(t_wk->shape[0]);
                const uint64_t rv = static_cast<uint64_t>(t_wv->shape[0]);
                std::vector<uint8_t> qkv_buf(static_cast<std::size_t>(rq + rk + rv) * rb);
                // Q rows (already [nk*hk, H])
                std::memcpy(qkv_buf.data(), t_wq->data, static_cast<std::size_t>(rq) * rb);
                // K rows permuted [nk, R, hk] -> [R, nk, hk]
                const auto* sk = static_cast<const uint8_t*>(t_wk->data);
                uint8_t* dk = qkv_buf.data() + static_cast<std::size_t>(rq) * rb;
                for (uint32_t r = 0; r < R; ++r) {
                    for (uint32_t h = 0; h < nk; ++h) {
                        const uint64_t src_row = (static_cast<uint64_t>(h) * R + r) * hk;
                        const uint64_t dst_row = (static_cast<uint64_t>(r) * nk + h) * hk;
                        std::memcpy(dk + dst_row * rb, sk + src_row * rb, static_cast<std::size_t>(hk) * rb);
                    }
                }
                // V rows permuted [nv, R, hv] -> [R, nv, hv]
                const auto* sv = static_cast<const uint8_t*>(t_wv->data);
                uint8_t* dv = dk + static_cast<std::size_t>(rk) * rb;
                for (uint32_t r = 0; r < R; ++r) {
                    for (uint32_t h = 0; h < nv; ++h) {
                        const uint64_t src_row = (static_cast<uint64_t>(h) * R + r) * hv;
                        const uint64_t dst_row = (static_cast<uint64_t>(r) * nv + h) * hv;
                        std::memcpy(dv + dst_row * rb, sv + src_row * rb, static_cast<std::size_t>(hv) * rb);
                    }
                }
                make_owned(gp + "attn_qkv.weight", t_wq->dtype,
                           {static_cast<int64_t>(rq + rk + rv), static_cast<int64_t>(cols)}, std::move(qkv_buf));
            } else {
                alias_tensor(gp + "attn_q.weight", mp + "attention.wq.weight");
                permute_hr_to_rh(gp + "attn_k.weight", mp + "attention.wk.weight", nk, R, hk);
                permute_hr_to_rh(gp + "attn_v.weight", mp + "attention.wv.weight", nv, R, hv);
            }
            alias_tensor(gp + "attn_gate.weight", mp + "attention.wo_gate.weight");
            alias_tensor(gp + "attn_output.weight", mp + "attention.wo.weight");
            alias_tensor(gp + "ssm_alpha.weight", mp + "attention.w_decay.weight");
            permute_hr_to_rh(gp + "ssm_beta.weight", mp + "attention.w_beta.weight", nv, R, 1u);
            alias_tensor(gp + "ssm_dt.bias", mp + "attention.decay.dt_bias");
            alias_tensor(gp + "ssm_norm.weight", mp + "attention.o_norm.weight");

            // Convert A_log -> ssm_a = -exp(A_log)
            auto a_log = read_vec_f32(mp + "attention.decay.A_log");
            for (float& v : a_log) v = -std::exp(v);
            make_owned_f32(gp + "ssm_a.weight", {static_cast<int64_t>(a_log.size())}, a_log);

            // Concatenate [q_conv1d; perm(k_conv1d); perm(v_conv1d)] -> ssm_conv1d.weight [conv_dim, W]
            auto qc = read_vec_f32(mp + "attention.q_conv1d.weight");
            auto kc_raw = read_vec_f32(mp + "attention.k_conv1d.weight");
            auto vc_raw = read_vec_f32(mp + "attention.v_conv1d.weight");
            const uint32_t W = cfg.gdn_conv_kernel;
            std::vector<float> conv_all;
            conv_all.reserve(qc.size() + kc_raw.size() + vc_raw.size());
            conv_all.insert(conv_all.end(), qc.begin(), qc.end());
            const std::size_t k_blk = static_cast<std::size_t>(hk) * W;
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t h = 0; h < nk; ++h) {
                    const std::size_t off = (static_cast<std::size_t>(h) * R + r) * k_blk;
                    if (off + k_blk <= kc_raw.size()) {
                        conv_all.insert(conv_all.end(), kc_raw.begin() + static_cast<std::ptrdiff_t>(off),
                                        kc_raw.begin() + static_cast<std::ptrdiff_t>(off + k_blk));
                    }
                }
            }
            const std::size_t v_blk = static_cast<std::size_t>(hv) * W;
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t h = 0; h < nv; ++h) {
                    const std::size_t off = (static_cast<std::size_t>(h) * R + r) * v_blk;
                    if (off + v_blk <= vc_raw.size()) {
                        conv_all.insert(conv_all.end(), vc_raw.begin() + static_cast<std::ptrdiff_t>(off),
                                        vc_raw.begin() + static_cast<std::ptrdiff_t>(off + v_blk));
                    }
                }
            }
            const int64_t conv_ch = static_cast<int64_t>(conv_all.size() / std::max<uint32_t>(1u, W));
            make_owned_f32(gp + "ssm_conv1d.weight", {conv_ch, static_cast<int64_t>(W)}, conv_all);
        } else {
            alias_tensor(gp + "attn_q.weight", mp + "attention.wq.weight");
            alias_tensor(gp + "attn_k.weight", mp + "attention.wk.weight");
            alias_tensor(gp + "attn_v.weight", mp + "attention.wv.weight");
            alias_tensor(gp + "attn_output.weight", mp + "attention.wo.weight");
        }

        if (bl.ffn == '-') {
            const std::string fp = "layers." + std::to_string(bl.ffn_at) + ".";
            alias_tensor(gp + "ffn_norm.weight", fp + "ffn_norm.weight");
            add_conn_weights(gp + "hc_ffn", fp + "ffn_connection");
            alias_tensor(gp + "ffn_up.weight", fp + "ffn.ffn.w1.weight");
            alias_tensor(gp + "ffn_down.weight", fp + "ffn.ffn.w2.weight");
        } else if (bl.ffn == 'E') {
            add_read_weights(gp + "hc_moe_read.weight", mp + "shortcut_moe_reader.read_logit");
            alias_tensor(gp + "ffn_pre_exp_norm.weight", mp + "shortcut_moe_pre_norm.weight");
            alias_tensor(gp + "ffn_norm.weight", mp + "ffn_norm.weight");
            add_conn_weights(gp + "hc_ffn", mp + "ffn_connection");
            alias_tensor(gp + "ffn_gate_inp.weight", mp + "gate.weight");
            alias_tensor(gp + "exp_probs_b.bias", mp + "router_biases");
            alias_tensor(gp + "ffn_latent_down.weight", mp + "routed_expert_down_proj.weight");
            alias_tensor(gp + "ffn_latent_up.weight", mp + "routed_expert_up_proj.weight");
            alias_tensor(gp + "ffn_routed_norm.weight", mp + "routed_expert_norm.weight");
            alias_tensor(gp + "ffn_up_shexp.weight", mp + "shared_experts.w1.weight");
            alias_tensor(gp + "ffn_down_shexp.weight", mp + "shared_experts.w2.weight");

            const uint32_t ff = cfg.moe_intermediate_size;
            const uint32_t lat = cfg.moe_latent_size > 0 ? cfg.moe_latent_size : cfg.hidden_size;
            const std::size_t up_bytes = static_cast<std::size_t>(cfg.num_experts) * ff * dtype_nbytes(DType::MXFP4, lat);
            const std::size_t dn_bytes = static_cast<std::size_t>(cfg.num_experts) * lat * dtype_nbytes(DType::MXFP4, ff);
            auto up_buf = std::make_shared<std::vector<uint8_t>>(up_bytes);
            auto dn_buf = std::make_shared<std::vector<uint8_t>>(dn_bytes);
            archive.owned_buffers.push_back(up_buf);
            archive.owned_buffers.push_back(dn_buf);
            moe_jobs.push_back(MoePackJob{b, bl.mix, ff, lat, lat, ff, up_buf, dn_buf});
        }
    }

    // Parallel repack of all routed OCP-MXFP4 experts -> contiguous GGML BlockMXFP4 stacked tensors!
    if (!moe_jobs.empty()) {
        const uint32_t E = cfg.num_experts;
        const std::size_t total_tasks = moe_jobs.size() * E;
        auto pack_ocp_to_ggml_mxfp4 = [](const uint8_t* src_q, const uint8_t* src_s,
                                         uint8_t* dst, uint32_t rows, uint32_t cols) {
            const uint32_t nb = cols >> 5u;
            const std::size_t src_q_stride = cols >> 1u;
            const std::size_t dst_stride = static_cast<std::size_t>(nb) * 17u;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t* rq = src_q + static_cast<std::size_t>(r) * src_q_stride;
                const uint8_t* rs = src_s + static_cast<std::size_t>(r) * nb;
                uint8_t* rd = dst + static_cast<std::size_t>(r) * dst_stride;
                for (uint32_t blk = 0; blk < nb; ++blk) {
                    uint8_t* db = rd + static_cast<std::size_t>(blk) * 17u;
                    db[0] = rs[blk];
                    const uint8_t* sq = rq + static_cast<std::size_t>(blk) * 16u;
                    // OCP-MXFP4 byte j holds (2j in lo, 2j+1 in hi); GGML MXFP4 byte k holds (k in lo, k+16 in hi).
                    for (uint32_t j = 0; j < 8u; ++j) {
                        const uint8_t a = sq[j];
                        const uint8_t b = sq[8u + j];
                        db[1u + 2u * j + 0u] = static_cast<uint8_t>((a & 0x0Fu) | ((b & 0x0Fu) << 4u));
                        db[1u + 2u * j + 1u] = static_cast<uint8_t>((a >> 4u) | (b & 0xF0u));
                    }
                }
            }
        };

        // Pre-resolve pointers on main thread so worker threads touch zero unordered_maps!
        struct ExpTask {
            uint32_t job_idx;
            uint32_t eid;
            const uint8_t* w1_q;
            const uint8_t* w1_s;
            const uint8_t* w2_q;
            const uint8_t* w2_s;
        };
        std::vector<ExpTask> tasks;
        tasks.reserve(total_tasks);
        for (uint32_t ji = 0; ji < moe_jobs.size(); ++ji) {
            const std::string mp = "layers." + std::to_string(moe_jobs[ji].sub_idx) + ".experts.";
            for (uint32_t e = 0; e < E; ++e) {
                const std::string ep = mp + std::to_string(e) + ".";
                const auto* w1q = archive.find_tensor(ep + "w1.weight");
                const auto* w1s = archive.find_tensor(ep + "w1.weight_scale");
                const auto* w2q = archive.find_tensor(ep + "w2.weight");
                const auto* w2s = archive.find_tensor(ep + "w2.weight_scale");
                if (w1q && w1s && w2q && w2s) {
                    tasks.push_back(ExpTask{
                        ji, e,
                        static_cast<const uint8_t*>(w1q->data), static_cast<const uint8_t*>(w1s->data),
                        static_cast<const uint8_t*>(w2q->data), static_cast<const uint8_t*>(w2s->data),
                    });
                }
            }
        }
        static ThreadPool pack_pool;
        pack_pool.parallel_for(tasks.size(), [&](std::size_t b_idx, std::size_t e_idx) {
            for (std::size_t ti = b_idx; ti < e_idx; ++ti) {
                const auto& t = tasks[ti];
                const auto& job = moe_jobs[t.job_idx];
                const std::size_t up_eb = static_cast<std::size_t>(job.rows_up) * dtype_nbytes(DType::MXFP4, job.cols_up);
                const std::size_t dn_eb = static_cast<std::size_t>(job.rows_dn) * dtype_nbytes(DType::MXFP4, job.cols_dn);
                pack_ocp_to_ggml_mxfp4(t.w1_q, t.w1_s, job.up_buf->data() + t.eid * up_eb, job.rows_up, job.cols_up);
                pack_ocp_to_ggml_mxfp4(t.w2_q, t.w2_s, job.dn_buf->data() + t.eid * dn_eb, job.rows_dn, job.cols_dn);
            }
        });

        for (const auto& job : moe_jobs) {
            const std::string gp = "blk." + std::to_string(job.blk_idx) + ".";
            WeightTensor wt_up;
            wt_up.name = gp + "ffn_up_exps.weight";
            wt_up.dtype = DType::MXFP4;
            wt_up.shape = {static_cast<int64_t>(E), static_cast<int64_t>(job.rows_up), static_cast<int64_t>(job.cols_up)};
            wt_up.data = job.up_buf->data();
            wt_up.nbytes = job.up_buf->size();
            archive.tensors[wt_up.name] = std::move(wt_up);

            WeightTensor wt_dn;
            wt_dn.name = gp + "ffn_down_exps.weight";
            wt_dn.dtype = DType::MXFP4;
            wt_dn.shape = {static_cast<int64_t>(E), static_cast<int64_t>(job.rows_dn), static_cast<int64_t>(job.cols_dn)};
            wt_dn.data = job.dn_buf->data();
            wt_dn.nbytes = job.dn_buf->size();
            archive.tensors[wt_dn.name] = std::move(wt_dn);
        }
        SI_LOG_INFO("Mapped NemoChonk Safetensors: %u blocks (%zu MoE layers x %u MXFP4 experts packed in parallel)",
                    cfg.num_layers, moe_jobs.size(), E);

        // Also preserve & parallel-pack built-in NemoChonk MTP block (mtp_* / mtp_layers.0.*) when present!
        if (archive.find_tensor("mtp_linear.weight") && archive.find_tensor("mtp_layers.0.attention.wq.weight")) {
            alias_tensor("mtp.enorm.weight", "mtp_norm_e.weight");
            alias_tensor("mtp.hnorm.weight", "mtp_norm_h.weight");
            alias_tensor("mtp.eh_proj.weight", "mtp_linear.weight");
            alias_tensor("mtp.out_norm.weight", "mtp_norm.weight");
            alias_tensor("mtp.attn_norm.weight", "mtp_layers.0.attention_norm.weight");
            alias_tensor("mtp.attn_q.weight", "mtp_layers.0.attention.wq.weight");
            alias_tensor("mtp.attn_k.weight", "mtp_layers.0.attention.wk.weight");
            alias_tensor("mtp.attn_v.weight", "mtp_layers.0.attention.wv.weight");
            alias_tensor("mtp.attn_output.weight", "mtp_layers.0.attention.wo.weight");
            alias_tensor("mtp.ffn_norm.weight", "mtp_layers.0.ffn_norm.weight");
            alias_tensor("mtp.ffn_pre_exp_norm.weight", "mtp_layers.0.shortcut_moe_pre_norm.weight");
            alias_tensor("mtp.ffn_gate_inp.weight", "mtp_layers.0.gate.weight");
            alias_tensor("mtp.exp_probs_b.bias", "mtp_layers.0.router_biases");
            alias_tensor("mtp.ffn_latent_down.weight", "mtp_layers.0.routed_expert_down_proj.weight");
            alias_tensor("mtp.ffn_latent_up.weight", "mtp_layers.0.routed_expert_up_proj.weight");
            alias_tensor("mtp.ffn_routed_norm.weight", "mtp_layers.0.routed_expert_norm.weight");
            alias_tensor("mtp.ffn_up_shexp.weight", "mtp_layers.0.shared_experts.w1.weight");
            alias_tensor("mtp.ffn_down_shexp.weight", "mtp_layers.0.shared_experts.w2.weight");

            const uint32_t ff = cfg.moe_intermediate_size;
            const uint32_t lat = cfg.moe_latent_size > 0 ? cfg.moe_latent_size : cfg.hidden_size;
            const std::size_t up_eb = static_cast<std::size_t>(ff) * dtype_nbytes(DType::MXFP4, lat);
            const std::size_t dn_eb = static_cast<std::size_t>(lat) * dtype_nbytes(DType::MXFP4, ff);
            auto mtp_up_buf = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(E) * up_eb);
            auto mtp_dn_buf = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(E) * dn_eb);
            std::vector<ExpTask> mtp_tasks;
            mtp_tasks.reserve(E);
            for (uint32_t e = 0; e < E; ++e) {
                const std::string ep = "mtp_layers.0.experts." + std::to_string(e) + ".";
                const auto* w1q = archive.find_tensor(ep + "w1.weight");
                const auto* w1s = archive.find_tensor(ep + "w1.weight_scale");
                const auto* w2q = archive.find_tensor(ep + "w2.weight");
                const auto* w2s = archive.find_tensor(ep + "w2.weight_scale");
                if (w1q && w1s && w2q && w2s) {
                    mtp_tasks.push_back(ExpTask{
                        0u, e,
                        static_cast<const uint8_t*>(w1q->data), static_cast<const uint8_t*>(w1s->data),
                        static_cast<const uint8_t*>(w2q->data), static_cast<const uint8_t*>(w2s->data),
                    });
                }
            }
            if (mtp_tasks.size() == E) {
                archive.owned_buffers.push_back(mtp_up_buf);
                archive.owned_buffers.push_back(mtp_dn_buf);
                pack_pool.parallel_for(mtp_tasks.size(), [&](std::size_t b_idx, std::size_t e_idx) {
                    for (std::size_t ti = b_idx; ti < e_idx; ++ti) {
                        const auto& t = mtp_tasks[ti];
                        pack_ocp_to_ggml_mxfp4(t.w1_q, t.w1_s, mtp_up_buf->data() + t.eid * up_eb, ff, lat);
                        pack_ocp_to_ggml_mxfp4(t.w2_q, t.w2_s, mtp_dn_buf->data() + t.eid * dn_eb, lat, ff);
                    }
                });
                WeightTensor wt_up;
                wt_up.name = "mtp.ffn_up_exps.weight";
                wt_up.dtype = DType::MXFP4;
                wt_up.shape = {static_cast<int64_t>(E), static_cast<int64_t>(ff), static_cast<int64_t>(lat)};
                wt_up.data = mtp_up_buf->data();
                wt_up.nbytes = mtp_up_buf->size();
                archive.tensors[wt_up.name] = std::move(wt_up);

                WeightTensor wt_dn;
                wt_dn.name = "mtp.ffn_down_exps.weight";
                wt_dn.dtype = DType::MXFP4;
                wt_dn.shape = {static_cast<int64_t>(E), static_cast<int64_t>(lat), static_cast<int64_t>(ff)};
                wt_dn.data = mtp_dn_buf->data();
                wt_dn.nbytes = mtp_dn_buf->size();
                archive.tensors[wt_dn.name] = std::move(wt_dn);
                SI_LOG_INFO("Mapped NemoChonk built-in MTP head (mtp_layers.0: %u MXFP4 experts packed)", E);
            }
        }
    }

    // Parse embedded Pixtral vision_encoder metadata from params.json (NemoChonk-Nano / Mistral-Large-5)
    if (const auto* ve = root.find("vision_encoder"); ve && ve->is_object()) {
        auto& vc = cfg.vision;
        auto vu = [&](const char* k, uint32_t& dst) {
            if (const auto* x = ve->find(k); x && x->is_number() && x->as_int() >= 0) {
                dst = static_cast<uint32_t>(x->as_int());
            }
        };
        auto vi = [&](const char* k, int32_t& dst) {
            if (const auto* x = ve->find(k); x && x->is_number()) dst = static_cast<int32_t>(x->as_int());
        };
        vu("num_hidden_layers", vc.depth);
        vu("hidden_size", vc.hidden_size);
        vu("intermediate_size", vc.intermediate_size);
        vu("num_attention_heads", vc.num_heads);
        vu("patch_size", vc.patch_size);
        vu("num_channels", vc.num_channels);
        vu("spatial_merge_size", vc.spatial_merge_size);
        vu("image_size", vc.image_size);
        vu("max_image_size", vc.max_image_size);
        if (const auto* rt = ve->find("rope_theta"); rt && rt->is_number()) {
            vc.rope_theta = static_cast<float>(rt->as_double());
        }
        if (const auto* gt = ve->find("projector_gelu_tanh_approximate"); gt && gt->is_bool()) {
            vc.gelu_tanh = gt->as_bool();
        }
        vi("image_token_id", vc.image_token_id);
        vi("image_break_token_id", vc.image_break_token_id);
        vi("image_end_token_id", vc.image_end_token_id);
        vc.out_hidden_size = cfg.hidden_size;
        vc.eps = (cfg.rms_norm_eps > 0.0f) ? cfg.rms_norm_eps : 1e-5f;
        vc.use_rmsnorm = true;
        vc.pixtral_rope_neox = false; // Raw Safetensors wq/wk use interleaved (2i, 2i+1) pairs
        vc.image_mean[0] = 0.48145466f; vc.image_mean[1] = 0.4578275f; vc.image_mean[2] = 0.40821073f;
        vc.image_std[0]  = 0.26862954f; vc.image_std[1]  = 0.26130258f; vc.image_std[2]  = 0.27577711f;
        if (vc.depth > 0u && vc.hidden_size > 0u) {
            vc.family = ModelConfig::VisionFamily::Pixtral;
        }
    }

    // Keep canonical Smoothinfer LLM + mtp.* + embedded Pixtral vision tensors; drop raw source/qscale entries
    for (auto it = archive.tensors.begin(); it != archive.tensors.end(); ) {
        const std::string& k = it->first;
        const bool keep = (k.rfind("blk.", 0) == 0 || k.rfind("mtp.", 0) == 0 ||
                           k == "token_embd.weight" || k == "output_norm.weight" ||
                           k == "output.weight" || k == "hc_head_read.weight" ||
                           is_vision_tensor_name(k));
        if (!keep) it = archive.tensors.erase(it);
        else ++it;
    }

    return true;
}



void post_process_safetensors_archive(ModelArchive& archive) {
    const auto& cfg = archive.config;
    if (cfg.arch == "museglimmer" || cfg.arch == "gemma4" || cfg.arch == "gemma3") {
        const bool keep_vision = cfg.vision.enabled();
        const bool keep_audio  = cfg.audio.enabled();
        for (auto it = archive.tensors.begin(); it != archive.tensors.end(); ) {
            const bool is_audio = is_audio_tensor_name(it->first);
            const bool is_vis   = is_vision_tensor_name(it->first);
            if ((is_audio && !keep_audio) || (is_vis && !keep_vision)) {
                it = archive.tensors.erase(it);
            } else {
                ++it;
            }
        }
    }
    // Stack uniform 2D per-expert NVFP4 tensors into contiguous blk.{l}.ffn_{gate,up,down}_exps.weight
    if (cfg.is_moe() && cfg.num_layers > 0 && cfg.num_experts > 0) {
        const uint32_t E = cfg.num_experts;
        uint32_t stacked_2d_layers = 0u;
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const std::string g_pre = "blk." + std::to_string(l) + ".";
            if (archive.find_tensor(g_pre + "ffn_gate_exps.weight") &&
                archive.find_tensor(g_pre + "ffn_up_exps.weight") &&
                archive.find_tensor(g_pre + "ffn_down_exps.weight")) {
                continue;
            }
            const std::string p0 = "model.layers." + std::to_string(l) + ".experts.";
            const std::string p1 = "model.layers." + std::to_string(l) + ".mlp.experts.";
            auto stack_2d_role = [&](const char* role_hf, const char* role_gguf) -> bool {
                std::vector<const WeightTensor*> exps;
                exps.reserve(E);
                DType dt = DType::NVFP4;
                int64_t r0 = 0, c0 = 0;
                std::size_t eb = 0;
                for (uint32_t e = 0; e < E; ++e) {
                    const std::string n1 = p1 + std::to_string(e) + "." + role_hf + ".weight";
                    const std::string n0 = p0 + std::to_string(e) + "." + role_hf + ".weight";
                    const WeightTensor* wt = archive.find_tensor(n1);
                    if (!wt) wt = archive.find_tensor(n0);
                    if (!wt || wt->shape.size() != 2 || wt->dtype != DType::NVFP4) return false;
                    if (e == 0) {
                        dt = wt->dtype; r0 = wt->shape[0]; c0 = wt->shape[1]; eb = wt->nbytes;
                    } else if (wt->dtype != dt || wt->shape[0] != r0 || wt->shape[1] != c0 || wt->nbytes != eb) {
                        return false;
                    }
                    exps.push_back(wt);
                }
                auto sp = std::make_shared<std::vector<uint8_t>>(static_cast<std::size_t>(E) * eb);
                std::vector<std::string> erase_names;
                erase_names.reserve(E);
                for (uint32_t e = 0; e < E; ++e) {
                    std::memcpy(sp->data() + static_cast<std::size_t>(e) * eb, exps[e]->data, eb);
                    erase_names.push_back(exps[e]->name);
                }
                archive.owned_buffers.push_back(sp);
                WeightTensor st_w;
                st_w.name = g_pre + role_gguf;
                st_w.dtype = dt;
                st_w.shape = {static_cast<int64_t>(E), r0, c0};
                st_w.data = sp->data();
                st_w.nbytes = sp->size();
                archive.tensors[st_w.name] = std::move(st_w);
                for (const auto& en : erase_names) archive.tensors.erase(en);
                return true;
            };
            if (stack_2d_role("gate_proj", "ffn_gate_exps.weight") &&
                stack_2d_role("up_proj", "ffn_up_exps.weight") &&
                stack_2d_role("down_proj", "ffn_down_exps.weight")) {
                ++stacked_2d_layers;
            }
        }
        if (stacked_2d_layers > 0) {
            SI_LOG_INFO("Stacked %u 2D NVFP4 MoE expert layers", stacked_2d_layers);
        }
    }
}


std::string decode_base64_str(std::string_view in) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::string out;
    out.reserve((in.size() * 3u) / 4u);
    uint32_t val = 0;
    int bits = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        const int8_t d = kDec[c];
        if (d < 0) continue;
        val = (val << 6) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<char>((val >> bits) & 0xFFu));
            bits -= 8;
        }
    }
    return out;
}

struct SpmPb {
    const uint8_t* p = nullptr;
    const uint8_t* e = nullptr;
    bool varint(uint64_t& v) noexcept {
        uint64_t r = 0;
        for (int s = 0; s < 64; s += 7) {
            if (p >= e) return false;
            const uint8_t b = *p++;
            r |= static_cast<uint64_t>(b & 0x7Fu) << s;
            if ((b & 0x80u) == 0) { v = r; return true; }
        }
        return false;
    }
    bool key(uint32_t& f, uint32_t& w) noexcept {
        if (p >= e) return false;
        uint64_t k = 0;
        if (!varint(k) || (k >> 3) == 0) return false;
        f = static_cast<uint32_t>(k >> 3);
        w = static_cast<uint32_t>(k & 7u);
        return true;
    }
    bool bytes(SpmPb& sub) noexcept {
        uint64_t n = 0;
        if (!varint(n) || n > static_cast<uint64_t>(e - p)) return false;
        sub.p = p; sub.e = p + n; p += n;
        return true;
    }
    bool skip(uint32_t w) noexcept {
        uint64_t v = 0;
        SpmPb sub{};
        switch (w) {
            case 0: return varint(v);
            case 1: if (e - p < 8) return false; p += 8; return true;
            case 2: return bytes(sub);
            case 5: if (e - p < 4) return false; p += 4; return true;
            default: return false;
        }
    }
};

} // namespace

void parse_tekken_json(const JsonValue& root, TokenizerSpec& tok) {
    if (!root.is_object()) return;
    uint32_t num_special = 0;
    if (const auto* cfg = root.find("config"); cfg && cfg->is_object()) {
        if (const auto* ns = cfg->find("default_num_special_tokens"); ns && ns->is_number()) {
            num_special = static_cast<uint32_t>(ns->as_int());
        }
    }
    std::size_t max_id = num_special;
    const auto* vocab = root.find("vocab");
    if (vocab && vocab->is_array()) {
        for (const auto& item : vocab->as_array()) {
            if (!item.is_object()) continue;
            if (const auto* rv = item.find("rank"); rv && rv->is_number()) {
                max_id = std::max<std::size_t>(max_id, static_cast<std::size_t>(rv->as_int()) + num_special + 1u);
            }
        }
    }
    const auto* specials = root.find("special_tokens");
    if (specials && specials->is_array()) {
        for (const auto& item : specials->as_array()) {
            if (!item.is_object()) continue;
            if (const auto* rv = item.find("rank"); rv && rv->is_number()) {
                max_id = std::max<std::size_t>(max_id, static_cast<std::size_t>(rv->as_int()) + 1u);
            }
        }
    }
    if (max_id == 0) return;

    tok.model_type = "bpe";
    tok.byte_level_bpe = false;
    tok.merges.clear();
    tok.vocab.assign(max_id, "");
    tok.scores.assign(max_id, -1e6f);

    if (specials && specials->is_array()) {
        for (const auto& item : specials->as_array()) {
            if (!item.is_object()) continue;
            const auto* rv = item.find("rank");
            const auto* sv = item.find("token_str");
            if (rv && sv && rv->is_number() && sv->is_string()) {
                const std::size_t id = static_cast<std::size_t>(rv->as_int());
                if (id < tok.vocab.size()) {
                    tok.vocab[id] = sv->as_string();
                    tok.scores[id] = 0.0f;
                    tok.special_token_ids.push_back(static_cast<int32_t>(id));
                }
            }
        }
    }
    if (vocab && vocab->is_array()) {
        for (const auto& item : vocab->as_array()) {
            if (!item.is_object()) continue;
            const auto* rv = item.find("rank");
            if (!rv || !rv->is_number()) continue;
            const uint64_t rank = static_cast<uint64_t>(rv->as_int());
            const std::size_t id = static_cast<std::size_t>(rank + num_special);
            if (id >= tok.vocab.size()) continue;
            if (const auto* tb = item.find("token_bytes"); tb && tb->is_string()) {
                tok.vocab[id] = decode_base64_str(tb->as_string());
            } else if (const auto* ts = item.find("token_str"); ts && ts->is_string()) {
                tok.vocab[id] = ts->as_string();
            }
            tok.scores[id] = -static_cast<float>(rank);
        }
    }
}

void parse_vocab_merges(const JsonValue& vocab_obj, std::string_view merges_txt, TokenizerSpec& tok) {
    if (!vocab_obj.is_object()) return;
    int64_t max_id = -1;
    for (const auto& [_, idv] : vocab_obj.as_object()) {
        if (idv.is_number()) max_id = std::max(max_id, idv.as_int());
    }
    if (max_id < 0) return;
    tok.model_type = "bpe";
    tok.vocab.assign(static_cast<std::size_t>(max_id + 1), "");
    for (const auto& [piece, idv] : vocab_obj.as_object()) {
        if (!idv.is_number()) continue;
        const int64_t id = idv.as_int();
        if (id >= 0) tok.vocab[static_cast<std::size_t>(id)] = piece;
    }
    if (!merges_txt.empty()) {
        std::istringstream iss{std::string(merges_txt)};
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            tok.merges.push_back(std::move(line));
        }
    }
}

bool parse_sentencepiece_model(const uint8_t* data, std::size_t size, TokenizerSpec& tok) {
    if (!data || size == 0) return false;
    SpmPb root{data, data + size};
    uint32_t f = 0, w = 0;
    std::vector<std::string> pieces;
    std::vector<float> scores;
    int32_t bos = -1, eos = -1;

    while (root.key(f, w)) {
        SpmPb sub{};
        if (f == 1 && w == 2) {
            if (!root.bytes(sub)) return false;
            std::string piece;
            float score = 0.0f;
            uint32_t pf = 0, pw = 0;
            while (sub.key(pf, pw)) {
                SpmPb ps{};
                if (pf == 1 && pw == 2) {
                    if (!sub.bytes(ps)) return false;
                    piece.assign(reinterpret_cast<const char*>(ps.p), static_cast<std::size_t>(ps.e - ps.p));
                } else if (pf == 2 && pw == 5) {
                    if (sub.e - sub.p < 4) return false;
                    std::memcpy(&score, sub.p, 4);
                    sub.p += 4;
                } else if (!sub.skip(pw)) {
                    return false;
                }
            }
            pieces.push_back(std::move(piece));
            scores.push_back(score);
        } else if (f == 2 && w == 2) {
            // TrainerSpec: bos_id (41), eos_id (42)
            if (!root.bytes(sub)) return false;
            uint32_t tf = 0, tw = 0;
            while (sub.key(tf, tw)) {
                uint64_t v = 0;
                if (tf == 41 && tw == 0) {
                    if (!sub.varint(v)) return false;
                    bos = static_cast<int32_t>(v);
                } else if (tf == 42 && tw == 0) {
                    if (!sub.varint(v)) return false;
                    eos = static_cast<int32_t>(v);
                } else if (!sub.skip(tw)) {
                    return false;
                }
            }
        } else if (!root.skip(w)) {
            return false;
        }
    }
    if (pieces.empty()) return false;
    tok.model_type = "unigram";
    tok.vocab = std::move(pieces);
    tok.scores = std::move(scores);
    tok.merges.clear();
    if (bos >= 0) tok.bos_id = bos;
    if (eos >= 0) tok.eos_id = eos;
    return true;
}

bool parse_tiktoken_model(const uint8_t* data, std::size_t size, TokenizerSpec& tok) {
    // Tiktoken raw BPE rank format (Meta-Llama-3/4, Kimi-K2, OpenAI): "<base64_bytes> <rank>\n" per line.
    if (!data || size == 0) return false;
    const std::string_view text(reinterpret_cast<const char*>(data), size);
    std::vector<std::pair<std::size_t, std::string>> entries;
    std::size_t max_id = 0;
    std::size_t pos = 0;
    std::size_t valid_lines = 0;
    std::size_t checked_lines = 0;
    while (pos < text.size()) {
        std::size_t nl = text.find('\n', pos);
        if (nl == std::string_view::npos) nl = text.size();
        std::string_view line = text.substr(pos, nl - pos);
        pos = (nl < text.size()) ? (nl + 1u) : text.size();
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.remove_suffix(1);
        if (line.empty()) continue;
        ++checked_lines;
        const std::size_t sp = line.find(' ');
        if (sp == std::string_view::npos || sp == 0 || sp + 1 >= line.size()) {
            if (checked_lines <= 4 && valid_lines == 0) return false;
            continue;
        }
        const std::string_view b64 = line.substr(0, sp);
        const std::string_view rstr = line.substr(sp + 1);
        std::size_t rank = 0;
        bool ok_num = !rstr.empty();
        for (char c : rstr) {
            if (c < '0' || c > '9') { ok_num = false; break; }
            rank = rank * 10u + static_cast<std::size_t>(c - '0');
        }
        if (!ok_num || rank > 2000000u) {
            if (checked_lines <= 4 && valid_lines == 0) return false;
            continue;
        }
        std::string raw_tok = decode_base64_str(b64);
        if (raw_tok.empty()) continue;
        max_id = std::max(max_id, rank);
        entries.emplace_back(rank, std::move(raw_tok));
        ++valid_lines;
    }
    if (entries.empty()) return false;
    tok.model_type = "bpe";
    tok.vocab.assign(max_id + 1u, std::string{});
    tok.scores.assign(max_id + 1u, 0.0f);
    for (auto& [rank, piece] : entries) {
        tok.vocab[rank] = std::move(piece);
        tok.scores[rank] = -static_cast<float>(rank);
    }
    return true;
}

void load_sibling_quantize_config(const std::string& dir_path, ModelConfig& cfg) {
    const fs::path dir(dir_path);
    if (dir.empty() || !fs::exists(dir / "quantize_config.json")) return;
    auto txt_q = read_text_file(dir / "quantize_config.json");
    if (!txt_q) return;
    auto j = parse_json(*txt_q);
    if (!j || !j->is_object()) return;
    if (cfg.quant_method.empty()) {
        if (const auto* qm = j->find("quant_method"); qm && qm->is_string()) {
            cfg.quant_method = qm->as_string();
        }
    }
    if (cfg.quant_format.empty()) {
        if (const auto* qf = j->find("format"); qf && qf->is_string()) {
            cfg.quant_format = qf->as_string();
        } else if (const auto* pf = j->find("packing_format"); pf && pf->is_string()) {
            cfg.quant_format = pf->as_string();
        }
    }
    if (const auto* cf = j->find("checkpoint_format"); cf && cf->is_string()) {
        if (cf->as_string() == "gptq_v2" || cf->as_string() == "gptq-v2") cfg.quant_gptq_v2 = true;
    }
    if (cfg.quant_format == "gptq_v2" || cfg.quant_format == "gptq-v2") cfg.quant_gptq_v2 = true;
    if (!cfg.quant_config_explicit) {
        if (const auto* b = j->find("bits"); b && b->is_number()) {
            cfg.quant_bits = static_cast<uint32_t>(b->as_int());
        }
        if (const auto* g = j->find("group_size"); g && g->is_number()) {
            cfg.quant_group_size = static_cast<uint32_t>(g->as_int());
        }
    }
    if (const auto* sy = j->find("sym"); sy && sy->is_bool()) {
        cfg.quant_sym = sy->as_bool();
    }
}

void load_sibling_generation_config(const std::string& dir_path, ModelConfig& cfg) {
    const fs::path dir(dir_path);
    if (dir.empty() || !fs::is_directory(dir)) return;
    if (!fs::exists(dir / "generation_config.json")) return;
    auto txt = read_text_file(dir / "generation_config.json");
    if (!txt) return;
    auto gj = parse_json(*txt);
    if (!gj || !gj->is_object()) return;
    if (const auto* ev = gj->find("eos_token_id")) {
        auto add_eos = [&](int32_t id) {
            if (id < 0) return;
            if (cfg.eos_token_id < 0) cfg.eos_token_id = id;
            else if (!cfg.is_eos_token(id)) cfg.eos_token_ids.push_back(id);
        };
        if (ev->is_number()) add_eos(static_cast<int32_t>(ev->as_int()));
        else if (ev->is_array()) {
            for (const auto& item : ev->as_array()) {
                if (item.is_number()) add_eos(static_cast<int32_t>(item.as_int()));
            }
        }
    }
}

void load_sibling_tokenizer(const std::string& dir_path, TokenizerSpec& tok, const ModelConfig& cfg) {
    const fs::path dir(dir_path);
    if (dir.empty() || !fs::is_directory(dir)) return;

    if (tok.vocab.empty() && fs::exists(dir / "tokenizer.json")) {
        auto txt = read_text_file(dir / "tokenizer.json");
        if (txt) {
            auto j = parse_json(*txt);
            if (j) parse_hf_tokenizer_json(*j, tok);
        }
    }
    if (tok.vocab.empty() && fs::exists(dir / "tekken.json")) {
        auto txt = read_text_file(dir / "tekken.json");
        if (txt) {
            auto j = parse_json(*txt);
            if (j) parse_tekken_json(*j, tok);
        }
    }
    if (tok.vocab.empty() && fs::exists(dir / "tokenizer.model")) {
        auto mm = MmapFile::open((dir / "tokenizer.model").string());
        if (mm) {
            if (!parse_sentencepiece_model(mm->data(), mm->size(), tok)) {
                parse_tiktoken_model(mm->data(), mm->size(), tok);
            }
        }
    }
    if (tok.vocab.empty()) {
        std::error_code ec;
        for (const auto& ent : fs::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file()) continue;
            if (ent.path().extension() == ".tiktoken") {
                auto mm = MmapFile::open(ent.path().string());
                if (mm && parse_tiktoken_model(mm->data(), mm->size(), tok)) break;
            }
        }
    }
    if (tok.vocab.empty() && fs::exists(dir / "vocab.json")) {
        auto vtxt = read_text_file(dir / "vocab.json");
        if (vtxt) {
            auto vj = parse_json(*vtxt);
            std::string mtxt;
            if (fs::exists(dir / "merges.txt")) {
                if (auto mt = read_text_file(dir / "merges.txt")) mtxt = *mt;
            }
            if (vj) parse_vocab_merges(*vj, mtxt, tok);
        }
    }
    if (tok.vocab.empty() && fs::exists(dir / "vocab.txt")) {
        auto vtxt = read_text_file(dir / "vocab.txt");
        if (vtxt) {
            tok.model_type = "wordpiece";
            std::size_t pos = 0;
            while (pos < vtxt->size()) {
                std::size_t nl = vtxt->find('\n', pos);
                if (nl == std::string::npos) nl = vtxt->size();
                std::string line = vtxt->substr(pos, nl - pos);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                tok.vocab.push_back(std::move(line));
                pos = nl + 1;
            }
        }
    }
    if (fs::exists(dir / "tokenizer_config.json")) {
        auto txt = read_text_file(dir / "tokenizer_config.json");
        if (txt) {
            auto j = parse_json(*txt);
            if (j && j->is_object()) {
                if (tok.chat_template.empty()) {
                    if (const auto* ct = j->find("chat_template")) {
                        if (ct->is_string()) {
                            tok.chat_template = ct->as_string();
                        } else if (ct->is_array()) {
                            std::string first_tmpl;
                            for (const auto& ent : ct->as_array()) {
                                if (!ent.is_object()) continue;
                                const auto* tv = ent.find("template");
                                if (!tv || !tv->is_string()) continue;
                                if (first_tmpl.empty()) first_tmpl = tv->as_string();
                                const auto* nv = ent.find("name");
                                if (nv && nv->is_string() && nv->as_string() == "default") {
                                    tok.chat_template = tv->as_string();
                                    break;
                                }
                            }
                            if (tok.chat_template.empty() && !first_tmpl.empty()) {
                                tok.chat_template = std::move(first_tmpl);
                            }
                        }
                    }
                }
                if (const auto* ab = j->find("add_bos_token"); ab && ab->is_bool()) {
                    tok.add_bos = ab->as_bool();
                }
            }
        }
    }
    if (tok.chat_template.empty() && fs::exists(dir / "chat_template.jinja")) {
        auto txt = read_text_file(dir / "chat_template.jinja");
        if (txt) tok.chat_template = *txt;
    }
    if (cfg.bos_token_id >= 0) tok.bos_id = cfg.bos_token_id;
    if (cfg.eos_token_id >= 0) tok.eos_id = cfg.eos_token_id;
}

StatusOr<std::unique_ptr<ModelArchive>> load_safetensors(const std::string& path) {
    auto archive = std::make_unique<ModelArchive>();
    archive->format = ModelFormat::Safetensors;
    archive->source_path = path;

    fs::path p(path);
    std::vector<fs::path> shard_paths;
    fs::path dir;

    auto load_index_json = [&](const fs::path& index_path, const fs::path& base_dir) -> Status {
        auto txt = read_text_file(index_path);
        if (!txt) return txt.status();
        auto j = parse_json(*txt);
        if (!j) return j.status();
        std::set<std::string> unique_files;
        if (const auto* wm = j->find("weight_map"); wm && wm->is_object()) {
            for (const auto& [_, fname] : wm->as_object()) {
                unique_files.insert(fname.as_string());
            }
        }
        for (const auto& fn : unique_files) shard_paths.push_back(base_dir / fn);
        return Status::ok();
    };

    if (fs::is_directory(p)) {
        dir = p;
        fs::path index_path = dir / "model.safetensors.index.json";
        if (!fs::exists(index_path) && fs::exists(dir / "consolidated.safetensors.index.json")) {
            index_path = dir / "consolidated.safetensors.index.json";
        }
        if (fs::exists(index_path)) {
            Status ist = load_index_json(index_path, dir);
            if (!ist) return ist;
        } else if (fs::exists(dir / "model.safetensors")) {
            shard_paths.push_back(dir / "model.safetensors");
        } else {
            for (const auto& entry : fs::directory_iterator(dir)) {
                if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                    shard_paths.push_back(entry.path());
                }
            }
            std::sort(shard_paths.begin(), shard_paths.end());
            // Exclude bundled speculative draft sidecars (e.g. model-dspark.safetensors in MiniMax-M3.1-Flash)
            // when primary trunk safetensors shards are present.
            if (shard_paths.size() > 1u) {
                std::vector<fs::path> main_shards;
                for (const auto& sp : shard_paths) {
                    const std::string fn = sp.filename().string();
                    if (fn.find("dspark") == std::string::npos) main_shards.push_back(sp);
                }
                if (!main_shards.empty()) shard_paths = std::move(main_shards);
            }
        }
    } else {
        dir = p.parent_path();
        const std::string fn = p.filename().string();
        if (fn.ends_with(".index.json")) {
            Status ist = load_index_json(p, dir);
            if (!ist) return ist;
        } else {
            // Auto-discover sibling shards for *-00001-of-0000N.safetensors.
            const std::size_t of_pos = fn.rfind("-of-");
            bool discovered = false;
            if (of_pos != std::string::npos && of_pos >= 6 && fn.ends_with(".safetensors")) {
                const std::string prefix = fn.substr(0, of_pos - 5);
                const std::string total_str = fn.substr(of_pos + 4, fn.size() - (of_pos + 4) - std::strlen(".safetensors"));
                int total = 0;
                try { total = std::stoi(total_str); } catch (...) { total = 0; }
                if (total > 1 && total <= 512) {
                    std::vector<fs::path> cands;
                    bool all_exist = true;
                    for (int i = 1; i <= total; ++i) {
                        char buf[64];
                        std::snprintf(buf, sizeof(buf), "%05d-of-%05d.safetensors", i, total);
                        fs::path sp = dir / (prefix + buf);
                        if (!fs::exists(sp)) { all_exist = false; break; }
                        cands.push_back(std::move(sp));
                    }
                    if (all_exist && !cands.empty()) {
                        shard_paths = std::move(cands);
                        discovered = true;
                    }
                }
            }
            if (!discovered) shard_paths.push_back(p);
        }
    }

    if (shard_paths.empty()) {
        return Status::not_found("No .safetensors files found at: " + path);
    }

    std::unordered_map<std::string, RawStTensor> raw_tensors;
    for (const auto& sp : shard_paths) {
        auto mm_or = MmapFile::open(sp.string());
        if (!mm_or) return mm_or.status();
        archive->mapped_files.push_back(std::move(*mm_or));
        Status st = parse_safetensors_file_raw(archive->mapped_files.back(), raw_tensors);
        if (!st) return st;
    }
    // Auto-load Jina Reranker v3 / v3.5 sibling projector.safetensors if present and not already in shard_paths.
    auto load_sidecar_st = [&](const fs::path& sp, const std::string& key_prefix) {
        if (!fs::exists(sp)) return false;
        for (const auto& existing : shard_paths) {
            std::error_code ec;
            if (fs::equivalent(existing, sp, ec)) return true;
        }
        auto mm_or = MmapFile::open(sp.string());
        if (!mm_or) return false;
        archive->mapped_files.push_back(std::move(*mm_or));
        std::unordered_map<std::string, RawStTensor> sub;
        if (!parse_safetensors_file_raw(archive->mapped_files.back(), sub)) return false;
        for (auto& [k, v] : sub) {
            std::string full_k = (key_prefix.empty() || k.rfind(key_prefix, 0) == 0) ? k : (key_prefix + k);
            raw_tensors.emplace(std::move(full_k), std::move(v));
        }
        return true;
    };
    const bool loaded_jina_proj = load_sidecar_st(dir / "projector.safetensors", "projector.");
    if (loaded_jina_proj) {
        archive->config.has_jina_projector = true;
        archive->config.is_encoder_only = true;
        archive->config.rerank_mode = ModelConfig::RerankMode::JinaLbnl;
    }
    // Parse Sentence-Transformers modules.json / 1_Pooling/config.json / 2_Dense/model.safetensors
    std::string st_pooling_dir = "1_Pooling";
    std::string st_dense_dir = "2_Dense";
    if (fs::exists(dir / "modules.json")) {
        if (auto mtxt = read_text_file(dir / "modules.json")) {
            if (auto mj = parse_json(*mtxt); mj && mj->is_array()) {
                for (const auto& mod : mj->as_array()) {
                    if (!mod.is_object()) continue;
                    const auto* tp = mod.find("type");
                    const auto* pp = mod.find("path");
                    if (!tp || !tp->is_string() || !pp || !pp->is_string()) continue;
                    if (tp->as_string().find("Pooling") != std::string::npos && !pp->as_string().empty()) {
                        st_pooling_dir = pp->as_string();
                    } else if (tp->as_string().find("Dense") != std::string::npos && !pp->as_string().empty()) {
                        st_dense_dir = pp->as_string();
                    } else if (tp->as_string().find("Normalize") != std::string::npos) {
                        archive->config.embed_normalize = true;
                    }
                }
            }
        }
    }
    if (fs::exists(dir / st_pooling_dir / "config.json")) {
        if (auto ptxt = read_text_file(dir / st_pooling_dir / "config.json")) {
            if (auto pj = parse_json(*ptxt); pj && pj->is_object()) {
                auto is_true = [&](const char* k) {
                    const auto* v = pj->find(k);
                    return v && v->is_bool() && v->as_bool();
                };
                if (is_true("pooling_mode_lasttoken")) {
                    archive->config.pooling_type = ModelConfig::PoolingType::Last;
                } else if (is_true("pooling_mode_cls_token")) {
                    archive->config.pooling_type = ModelConfig::PoolingType::Cls;
                } else if (is_true("pooling_mode_mean_tokens") || is_true("pooling_mode_mean_sqrt_len_tokens")) {
                    archive->config.pooling_type = ModelConfig::PoolingType::Mean;
                }
                archive->config.is_encoder_only = true;
            }
        }
    }
    if (load_sidecar_st(dir / st_dense_dir / "model.safetensors", "dense_head.")) {
        archive->config.has_dense_head = true;
        archive->config.is_encoder_only = true;
        if (fs::exists(dir / st_dense_dir / "config.json")) {
            if (auto dtxt = read_text_file(dir / st_dense_dir / "config.json")) {
                if (auto dj = parse_json(*dtxt); dj && dj->is_object()) {
                    if (const auto* af = dj->find("activation_function"); af && af->is_string() &&
                        af->as_string().find("Tanh") != std::string::npos) {
                        archive->config.dense_head_use_tanh = true;
                    }
                    if (const auto* of = dj->find("out_features"); of && of->is_number()) {
                        archive->config.default_embed_dim = static_cast<uint32_t>(of->as_int());
                    }
                }
            }
        }
    }

    // Load config.json or params.json (NemoChonk hybrid vs Mistral native) + optional quantize_config.json.
    bool mapped_nemochonk = false;
    bool is_nemochonk_params = false;
    JsonValue nemochonk_json{};
    if (fs::exists(dir / "config.json")) {
        auto txt_cfg = read_text_file(dir / "config.json");
        if (txt_cfg) {
            auto j = parse_json(*txt_cfg);
            if (j) parse_hf_config_json(*j, archive->config);
        }
    } else if (fs::exists(dir / "params.json")) {
        auto txt_cfg = read_text_file(dir / "params.json");
        if (txt_cfg) {
            auto j = parse_json(*txt_cfg);
            if (j && j->is_object()) {
                if (j->find("hybrid_layer_pattern") && j->find("gdp") && j->find("moe")) {
                    is_nemochonk_params = true;
                    nemochonk_json = std::move(*j);
                } else {
                    parse_mistral_params_json(*j, archive->config);
                }
            }
        }
    }
    load_sibling_quantize_config(dir.string(), archive->config);

    if (is_nemochonk_params) {
        // Populate raw tensors directly (U8 -> DType::I8) for NemoChonk's specialized params.json mapper.
        for (const auto& [name, rt] : raw_tensors) {
            DType dt = DType::F32;
            if (!try_native_safetensors_dtype(rt.raw_dtype, dt)) {
                if (rt.raw_dtype == "U8") dt = DType::I8;
                else continue;
            }
            WeightTensor wt;
            wt.name = name;
            wt.dtype = dt;
            wt.shape = rt.shape;
            wt.data = rt.data;
            wt.nbytes = rt.nbytes;
            archive->tensors.emplace(wt.name, std::move(wt));
        }
        mapped_nemochonk = load_nemochonk_params_and_map(nemochonk_json, *archive);
    } else {
        // Materialize native & quantized weights (MXFP4/NVFP4/MXFP8/compressed-tensors/ModelOpt/Quark/FP8/AWQ/GPTQ/Marlin/EXL2/EXL3/BnB/HQQ/BitNet/Quanto/MLX).
        Status mat_st = materialize_hf_raw_tensors(raw_tensors, *archive);
        if (!mat_st) return mat_st;
        // Canonicalize names & split fused QKV / gate_up / 3D MoE projections.
        normalize_archive_tensors(*archive);
        // Strip VLM vision/audio towers & stack uniform 2D NVFP4 experts.
        post_process_safetensors_archive(*archive);
    }

    load_sibling_generation_config(dir.string(), archive->config);
    load_sibling_tokenizer(dir.string(), archive->tokenizer, archive->config);
    // Also resolve string bos_token / eos_token from tokenizer_config.json when not set in config.json.
    if (fs::exists(dir / "tokenizer_config.json") && !archive->tokenizer.vocab.empty()) {
        if (auto txt_tc = read_text_file(dir / "tokenizer_config.json")) {
            if (auto j = parse_json(*txt_tc); j && j->is_object()) {
                auto resolve_tok_id = [&](const char* key, int32_t& dst) {
                    if (const auto* tv = j->find(key)) {
                        std::string tok_s;
                        if (tv->is_string()) tok_s = tv->as_string();
                        else if (tv->is_object()) {
                            if (const auto* c = tv->find("content"); c && c->is_string()) tok_s = c->as_string();
                        }
                        if (!tok_s.empty()) {
                            for (std::size_t idx = 0; idx < archive->tokenizer.vocab.size(); ++idx) {
                                if (archive->tokenizer.vocab[idx] == tok_s) {
                                    dst = static_cast<int32_t>(idx);
                                    break;
                                }
                            }
                        }
                    }
                };
                if (archive->config.bos_token_id < 0) resolve_tok_id("bos_token", archive->config.bos_token_id);
                if (archive->config.eos_token_id < 0) resolve_tok_id("eos_token", archive->config.eos_token_id);
                if (archive->config.bos_token_id >= 0) archive->tokenizer.bos_id = archive->config.bos_token_id;
                if (archive->config.eos_token_id >= 0) archive->tokenizer.eos_id = archive->config.eos_token_id;
            }
        }
    }

    archive->config.has_qk_norm =
        (archive->config.has_qk_norm ||
         archive->find_tensor("model.layers.0.self_attn.q_norm.weight") != nullptr ||
         archive->find_tensor("blk.0.attn_q_norm.weight") != nullptr ||
         archive->config.weightless_qk_norm);
    archive->config.has_qkv_bias =
        (archive->config.has_qkv_bias ||
         archive->find_tensor("model.layers.0.self_attn.q_proj.bias") != nullptr ||
         archive->find_tensor("blk.0.attn_q.bias") != nullptr);
    if (archive->find_tensor("model.language_model.layers.0.self_attn.gate_proj.weight") != nullptr ||
        archive->find_tensor("model.layers.0.self_attn.gate_proj.weight") != nullptr) {
        archive->config.separate_attn_gate = true;
    }
    if (archive->config.name.empty()) {
        archive->config.name = dir.filename().string();
    }
    // Auto-detect Qwen3-Embedding (append EOS + last-token pooling) and Qwen3-Reranker (yes/no logit scoring)
    {
        std::string lname = archive->config.name;
        for (char& c : lname) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if ((archive->config.arch == "qwen3" || archive->config.arch == "qwen2") &&
            (archive->config.pooling_type == ModelConfig::PoolingType::Last ||
             lname.find("embedding") != std::string::npos)) {
            archive->config.is_encoder_only = true;
            if (archive->config.pooling_type == ModelConfig::PoolingType::Auto) {
                archive->config.pooling_type = ModelConfig::PoolingType::Last;
            }
            archive->config.append_eos_for_embed = true;
        }
        if (archive->config.rerank_mode == ModelConfig::RerankMode::Auto &&
            !archive->config.has_jina_projector && !archive->config.has_classifier_head &&
            (archive->config.arch == "qwen3" || archive->config.arch == "qwen2") &&
            lname.find("reranker") != std::string::npos) {
            archive->config.rerank_mode = ModelConfig::RerankMode::QwenYesNo;
        }
    }
    if (!mapped_nemochonk && !archive->config.is_encoder_only &&
        archive->find_tensor("lm_head.weight") == nullptr &&
        archive->find_tensor("output.weight") == nullptr) {
        archive->config.tie_word_embeddings = true;
    }
    if (mapped_nemochonk) {
        archive->tokenizer.byte_level_bpe = true;
    }
    if (archive->config.name.empty()) {
        archive->config.name = dir.filename().string();
    }
    {
        uint64_t layer_b = 0;
        for (const auto& [tn, wt] : archive->tensors) {
            if (tn.rfind("blk.", 0) == 0 || tn.rfind("model.layers.", 0) == 0 ||
                tn.rfind("model.language_model.layers.", 0) == 0) {
                if (tn.find(".engram_layer.multi_head_embedding.") != std::string::npos) continue;
                layer_b += wt.nbytes;
            }
        }
        archive->config.total_layer_bytes = layer_b;
        if (const auto* lm = archive->find_tensor("output.weight")) archive->config.lm_head_bytes = lm->nbytes;
        else if (const auto* lm2 = archive->find_tensor("lm_head.weight")) archive->config.lm_head_bytes = lm2->nbytes;
        else if (const auto* em = archive->find_tensor("token_embd.weight")) archive->config.lm_head_bytes = em->nbytes;
        else if (const auto* em2 = archive->find_tensor("model.embed_tokens.weight")) archive->config.lm_head_bytes = em2->nbytes;
        else if (const auto* em3 = archive->find_tensor("model.language_model.embed_tokens.weight")) archive->config.lm_head_bytes = em3->nbytes;
    }

    SI_LOG_INFO("Loaded Safetensors '%s': arch=%s layers=%u hidden=%u vocab=%u tensors=%zu (%.1f MiB)",
                path.c_str(), archive->config.arch.c_str(), archive->config.num_layers,
                archive->config.hidden_size, archive->config.vocab_size, archive->tensors.size(),
                static_cast<double>(archive->total_weight_bytes()) / (1024.0 * 1024.0));
    return archive;
}

} // namespace si
