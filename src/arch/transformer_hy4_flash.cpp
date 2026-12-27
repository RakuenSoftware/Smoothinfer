#include "arch/transformer.h"
#include "arch/arch_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "comm/transfer.h"
#include "core/log.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

constexpr float kHy4EngramEps = 1.1920929e-7f;

inline const WeightTensor* find_hy(const ModelArchive& archive, std::initializer_list<std::string> names) {
    return arch_find_tensor(archive, names);
}
inline std::size_t tensor_numel_hy(const WeightTensor& wt) { return arch_tensor_numel(wt); }
inline Status decode_tensor_f32_hy(const WeightTensor& wt, std::vector<float>& out) {
    return arch_decode_tensor_f32(wt, out);
}
inline StatusOr<WeightBuf> upload_hy_f32_vec(Device& dev, const std::vector<float>& vec) {
    return arch_upload_f32_vec_wb(dev, vec);
}
inline StatusOr<WeightBuf> upload_hy_matrix(Device& dev, const WeightTensor& wt) {
    return arch_upload_matrix_wb(dev, wt);
}
inline void rmsnorm_f32_rows(const float* in, const float* w, float* out,
                             uint32_t rows, uint32_t cols, float eps) noexcept {
    arch_rmsnorm_f32_rows(in, w, out, rows, cols, eps);
}
inline float sigmoid_f32(float x) noexcept { return arch_sigmoid_f32(x); }
inline float silu_f32(float x) noexcept { return arch_silu_f32(x); }

// Grow-only persistent per-device scratch (eliminates per-call cudaMalloc / vkAllocateMemory).
Status ensure_hy_buf(Device& dev, std::unordered_map<Device*, BufferPtr>& map,
                     std::size_t need_bytes, Buffer*& out_ptr) {
    auto& slot = map[&dev];
    if (!slot || slot->size_bytes() < need_bytes) {
        const std::size_t alloc_b = std::max<std::size_t>(need_bytes, 4096u);
        auto b_or = dev.allocate(alloc_b, MemDomain::DeviceLocal);
        if (!b_or) return b_or.status();
        slot = std::move(*b_or);
    }
    out_ptr = slot.get();
    return Status::ok();
}

// Run a linear projection on `dev` using persistent device scratch (0 allocations in steady state).
Status run_hy_linear_host(Device& dev,
                          std::unordered_map<Device*, BufferPtr>& sc_a,
                          std::unordered_map<Device*, BufferPtr>& sc_c,
                          const WeightBuf& w,
                          const float* in_host, float* out_host,
                          uint32_t M, uint32_t N, uint32_t K) {
    if (M == 0 || N == 0 || K == 0) return Status::ok();
    const std::size_t in_b = static_cast<std::size_t>(M) * K * sizeof(float);
    const std::size_t out_b = static_cast<std::size_t>(M) * N * sizeof(float);
    Buffer* a_buf = nullptr;
    Buffer* c_buf = nullptr;
    if (Status st = ensure_hy_buf(dev, sc_a, in_b, a_buf); !st) return st;
    if (Status st = ensure_hy_buf(dev, sc_c, out_b, c_buf); !st) return st;
    const bool is_cpu = (dev.info().kind == DeviceKind::Cpu);
    if (is_cpu && a_buf->host_ptr()) {
        std::memcpy(a_buf->host_ptr(), in_host, in_b);
    } else if (Status st = dev.copy_to_device(*a_buf, 0, in_host, in_b); !st) {
        return st;
    }
    if (Status st = dev.op_gemm(dev.default_stream(), *a_buf, *w.buf, *c_buf,
                                {.M = M, .N = N, .K = K, .trans_b = true,
                                 .alpha = w.tensor_scale, .b_dtype = w.dtype}); !st) {
        return st;
    }
    if (is_cpu && c_buf->host_ptr()) {
        std::memcpy(out_host, c_buf->host_ptr(), out_b);
        return Status::ok();
    }
    return dev.copy_from_device(out_host, *c_buf, 0, out_b);
}

inline float f32_dot_hy(const float* __restrict a, const float* __restrict b, uint32_t n) noexcept {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        s0 += a[i + 0u] * b[i + 0u];
        s1 += a[i + 1u] * b[i + 1u];
        s2 += a[i + 2u] * b[i + 2u];
        s3 += a[i + 3u] * b[i + 3u];
    }
    float acc = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

inline void apply_clamped_swiglu(float* gate, const float* up, uint32_t n, float sw_lim) noexcept {
    for (uint32_t i = 0u; i < n; ++i) {
        float g = gate[i], u = up[i];
        if (sw_lim > 0.0f) {
            g = std::min(g, sw_lim);
            u = std::clamp(u, -sw_lim, sw_lim);
        }
        gate[i] = silu_f32(g) * u;
    }
}

// Multi-threaded SIMD evaluation of a host-resident quantized/float expert slice [N, K] against [M, K] -> [M, N].
void run_hy_linear_host_slice(ThreadPool* pool, DType dtype, const void* w_data, float tensor_scale,
                              const float* in_host, float* out_host,
                              uint32_t M, uint32_t N, uint32_t K) {
    const std::size_t rb = dtype_nbytes(dtype, K);
    const auto* base = static_cast<const uint8_t*>(w_data);
    const bool blk_ok = (K % static_cast<uint32_t>(dtype_block_elements(dtype))) == 0u;
    const bool q8_simd_ok =
        blk_ok && (K >= 256u) &&
        (dtype == DType::Q8_0 || dtype == DType::Q4_0 || dtype == DType::Q4_K ||
         dtype == DType::Q5_K || dtype == DType::Q6_K || dtype == DType::MXFP4 ||
         ((dtype == DType::NVFP4 || dtype == DType::NVFP4_SPLIT) && (K & 63u) == 0u));
    const bool f32_x4_ok =
        !q8_simd_ok && blk_ok &&
        (dtype == DType::BF16 || dtype == DType::F16 || dtype == DType::MXFP8 ||
         dtype == DType::NVFP4 || dtype == DType::NVFP4_SPLIT);

    thread_local std::vector<BlockQ8_1> aq8;
    const uint32_t nb = K >> 5u;
    const std::size_t n_groups = (N + 3u) >> 2u;

    for (uint32_t m = 0u; m < M; ++m) {
        const float* xp = in_host + static_cast<std::size_t>(m) * K;
        float* yp = out_host + static_cast<std::size_t>(m) * N;
        if (q8_simd_ok) {
            if (aq8.size() < nb) aq8.resize(nb);
            quantize_row_q8_1(xp, aq8.data(), K);
        }
        const BlockQ8_1* aq8_ptr = q8_simd_ok ? aq8.data() : nullptr;

        auto run_chunk = [&](std::size_t g_begin, std::size_t g_end) {
            const uint32_t n0 = static_cast<uint32_t>(g_begin << 2u);
            const uint32_t n1 = std::min<uint32_t>(N, static_cast<uint32_t>(g_end << 2u));
            uint32_t n = n0;
            if (q8_simd_ok || f32_x4_ok) {
                for (; n + 4u <= n1; n += 4u) {
                    float d4[4];
                    const uint8_t* r0 = base + (n + 0u) * rb;
                    const uint8_t* r1 = base + (n + 1u) * rb;
                    const uint8_t* r2 = base + (n + 2u) * rb;
                    const uint8_t* r3 = base + (n + 3u) * rb;
                    const bool ok = q8_simd_ok
                        ? vec_dot_q8_1_quant_x4_simd(dtype, aq8_ptr, r0, r1, r2, r3, K, d4)
                        : vec_dot_quant_f32_x4(dtype, xp, r0, r1, r2, r3, K, d4);
                    if (ok) {
                        for (uint32_t j = 0u; j < 4u; ++j) yp[n + j] = d4[j] * tensor_scale;
                    } else {
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            yp[n + j] = vec_dot_quant_f32(dtype, xp, base + (n + j) * rb, K) * tensor_scale;
                        }
                    }
                }
            }
            for (; n < n1; ++n) {
                float v = 0.0f;
                if (q8_simd_ok && vec_dot_q8_1_quant_simd(dtype, aq8_ptr, base + n * rb, K, v)) {
                    yp[n] = v * tensor_scale;
                } else if (dtype == DType::F32) {
                    yp[n] = f32_dot_hy(xp, reinterpret_cast<const float*>(base + n * rb), K) * tensor_scale;
                } else {
                    yp[n] = vec_dot_quant_f32(dtype, xp, base + n * rb, K) * tensor_scale;
                }
            }
        };

        if (pool && pool->num_threads() > 1u && N >= 64u) {
            pool->parallel_for_static(n_groups, run_chunk);
        } else {
            run_chunk(0u, n_groups);
        }
    }
}

// Interleaved-pair RoPE in FP32 using precomputed inv_freq[rope_dim / 2].
void apply_interleaved_rope_vec(float* x, const std::vector<double>& inv_freq, uint32_t pos) noexcept {
    const uint32_t half = static_cast<uint32_t>(inv_freq.size());
    for (uint32_t i = 0; i < half; ++i) {
        const double ang = static_cast<double>(pos) * inv_freq[i];
        const float c = static_cast<float>(std::cos(ang));
        const float s = static_cast<float>(std::sin(ang));
        const float x0 = x[2u * i];
        const float x1 = x[2u * i + 1u];
        x[2u * i]      = x0 * c - x1 * s;
        x[2u * i + 1u] = x1 * c + x0 * s;
    }
}

// Exact FP8 E4M3FN round-trip (bias=7, 3 mantissa bits, max=448.0, round-to-nearest-even).
float fp8_e4m3fn_quant_dequant(float v) noexcept {
    const bool neg = (v < 0.0f);
    float a = std::fabs(v);
    if (!(a > 0.0f)) return 0.0f;
    if (a >= 448.0f) return neg ? -448.0f : 448.0f;

    // Subnormal range: < 2^-6 = 0.015625; step = 2^-9 = 1/512
    constexpr float kSubMin = 1.0f / 64.0f; // 2^-6
    if (a < kSubMin) {
        const float scaled = a * 512.0f; // in [0, 8)
        const int q = static_cast<int>(std::nearbyint(scaled));
        const float out = static_cast<float>(q) / 512.0f;
        return neg ? -out : out;
    }

    int exp = 0;
    const float mant = std::frexp(a, &exp); // a = mant * 2^exp, mant in [0.5, 1.0)
    // Convert to [1.0, 2.0) * 2^(exp - 1)
    const int e_unbiased = exp - 1;
    const float frac = (mant * 2.0f - 1.0f) * 8.0f; // 3 mantissa bits in [0, 8)
    int q = static_cast<int>(std::nearbyint(frac));
    int e_out = e_unbiased;
    if (q == 8) {
        q = 0;
        ++e_out;
    }
    if (e_out > 8 || (e_out == 8 && q > 6)) {
        // Max finite E4M3FN is (1 + 6/8) * 2^8 = 448.0 (mant=7 at exp=8 is NaN).
        return neg ? -448.0f : 448.0f;
    }
    const float out = std::ldexp(1.0f + static_cast<float>(q) / 8.0f, e_out);
    return neg ? -out : out;
}

void fp8_round_trip_vec(float* x, uint32_t dim) noexcept {
    float amax = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float scale = std::max(amax, 1e-12f) / 448.0f;
    const float inv_scale = 1.0f / scale;
    for (uint32_t i = 0; i < dim; ++i) {
        const float c = std::clamp(x[i] * inv_scale, -448.0f, 448.0f);
        x[i] = fp8_e4m3fn_quant_dequant(c) * scale;
    }
}

// Exact NumPy `np.random.default_rng(seed_u64).integers(0, bound, size=n, dtype=np.int64) * 2 + 1`.
// Matches SeedSequence + PCG64 (XSL-RR 128/64) + Lemire bounded uint64 bit-for-bit.
std::vector<int64_t> numpy_pcg64_engram_multipliers(uint64_t seed_u64, int64_t compressed_vocab, uint32_t ngram_size) {
    constexpr uint32_t INIT_A = 0x43b0d7e5u;
    constexpr uint32_t MULT_A = 0x931e8875u;
    constexpr uint32_t INIT_B = 0x8b51f9ddu;
    constexpr uint32_t MULT_B = 0x58f38dedu;
    constexpr uint32_t MIX_MULT_L = 0xca01f9ddu;
    constexpr uint32_t MIX_MULT_R = 0x4973f715u;
    constexpr uint32_t XSHIFT = 16u;

    std::vector<uint32_t> entropy;
    if (seed_u64 == 0u) {
        entropy.push_back(0u);
    } else {
        uint64_t v = seed_u64;
        while (v > 0u) {
            entropy.push_back(static_cast<uint32_t>(v & 0xFFFFFFFFu));
            v >>= 32u;
        }
    }

    std::array<uint32_t, 4> pool{};
    uint32_t hc = INIT_A;
    auto hashmix = [&](uint32_t val) -> uint32_t {
        val ^= hc;
        hc *= MULT_A;
        val *= hc;
        val ^= (val >> XSHIFT);
        return val;
    };
    auto mix = [&](uint32_t x, uint32_t y) -> uint32_t {
        uint32_t r = (MIX_MULT_L * x) - (MIX_MULT_R * y);
        r ^= (r >> XSHIFT);
        return r;
    };
    for (std::size_t i = 0; i < 4; ++i) {
        pool[i] = hashmix(i < entropy.size() ? entropy[i] : 0u);
    }
    for (std::size_t i_src = 0; i_src < 4; ++i_src) {
        for (std::size_t i_dst = 0; i_dst < 4; ++i_dst) {
            if (i_src != i_dst) pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src]));
        }
    }
    for (std::size_t i_src = 4; i_src < entropy.size(); ++i_src) {
        for (std::size_t i_dst = 0; i_dst < 4; ++i_dst) {
            pool[i_dst] = mix(pool[i_dst], hashmix(entropy[i_src]));
        }
    }

    uint32_t hb = INIT_B;
    std::array<uint32_t, 8> words{};
    for (std::size_t i = 0; i < 8; ++i) {
        uint32_t dv = pool[i % 4] ^ hb;
        hb *= MULT_B;
        dv *= hb;
        dv ^= (dv >> XSHIFT);
        words[i] = dv;
    }
    std::array<uint64_t, 4> u64s{};
    for (std::size_t i = 0; i < 4; ++i) {
        u64s[i] = static_cast<uint64_t>(words[2 * i]) | (static_cast<uint64_t>(words[2 * i + 1]) << 32u);
    }

    __extension__ using u128 = unsigned __int128;
    const u128 mult = (static_cast<u128>(2549297995355413924ULL) << 64u) |
                      static_cast<u128>(4865540595714422341ULL);
    const u128 initstate = (static_cast<u128>(u64s[0]) << 64u) | static_cast<u128>(u64s[1]);
    const u128 initseq   = (static_cast<u128>(u64s[2]) << 64u) | static_cast<u128>(u64s[3]);

    u128 state = 0;
    const u128 inc = (initseq << 1u) | static_cast<u128>(1u);
    auto step = [&]() { state = state * mult + inc; };
    step();
    state += initstate;
    step();
    auto next64 = [&]() -> uint64_t {
        step();
        const uint64_t x = static_cast<uint64_t>(state >> 64u) ^ static_cast<uint64_t>(state);
        const uint32_t rot = static_cast<uint32_t>(state >> 122u) & 63u;
        return (rot == 0u) ? x : ((x >> rot) | (x << (64u - rot)));
    };

    const int64_t comp = std::max<int64_t>(1, compressed_vocab);
    const uint64_t bound = static_cast<uint64_t>(std::max<int64_t>(1, (std::numeric_limits<int64_t>::max() / comp) / 2));

    std::vector<int64_t> out(ngram_size, 1);
    for (uint32_t i = 0; i < ngram_size; ++i) {
        uint64_t x = next64();
        u128 m = static_cast<u128>(x) * static_cast<u128>(bound);
        uint64_t l = static_cast<uint64_t>(m);
        if (l < bound) {
            uint64_t t = -bound;
            if (t >= bound) {
                t -= bound;
                if (t >= bound) t %= bound;
            }
            while (l < t) {
                x = next64();
                m = static_cast<u128>(x) * static_cast<u128>(bound);
                l = static_cast<uint64_t>(m);
            }
        }
        const uint64_t val = static_cast<uint64_t>(m >> 64u);
        out[i] = static_cast<int64_t>(val * 2u + 1u);
    }
    return out;
}

// FP32 Identity Hyper-Connection pre-mix:
//   flat = hidden_streams [M, hc * H]
//   mixes = (flat @ fn^T) * rsqrt(mean(flat^2) + rms_eps)
//   pre[c]  = sigmoid(mixes[c] * scale[0] + base[c]) + hc_eps
//   post[c] = hc_mag * sigmoid(mixes[hc+c] * scale[1] + base[hc+c]) + hc_eps
//   sub_in[t, d] = sum_c pre[t, c] * hidden_streams[t, c, d]
void hy4_ihc_pre(const float* h_streams, uint32_t M, uint32_t HC, uint32_t H,
                 const std::vector<float>& fn, const std::vector<float>& base,
                 const std::vector<float>& scale, float rms_eps, float hc_eps, float hc_mag,
                 float* sub_in, float* post_out) noexcept {
    const uint32_t flat_dim = HC * H;
    const float pre_scale = scale[0];
    const float post_scale = scale[1];
    for (uint32_t t = 0; t < M; ++t) {
        const float* flat = h_streams + static_cast<std::size_t>(t) * flat_dim;
        double sum_sq = 0.0;
        for (uint32_t i = 0; i < flat_dim; ++i) {
            const double v = static_cast<double>(flat[i]);
            sum_sq += v * v;
        }
        const float inv_rms = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(flat_dim) + static_cast<double>(rms_eps)));

        float pre[16];
        for (uint32_t c = 0; c < HC; ++c) {
            const float* w_pre = fn.data() + static_cast<std::size_t>(c) * flat_dim;
            const float* w_post = fn.data() + static_cast<std::size_t>(HC + c) * flat_dim;
            double d_pre = 0.0, d_post = 0.0;
            for (uint32_t i = 0; i < flat_dim; ++i) {
                const double fv = static_cast<double>(flat[i]);
                d_pre  += fv * static_cast<double>(w_pre[i]);
                d_post += fv * static_cast<double>(w_post[i]);
            }
            const float pre_logit  = static_cast<float>(d_pre) * inv_rms;
            const float post_logit = static_cast<float>(d_post) * inv_rms;
            pre[c] = sigmoid_f32(pre_logit * pre_scale + base[c]) + hc_eps;
            post_out[static_cast<std::size_t>(t) * HC + c] =
                hc_mag * sigmoid_f32(post_logit * post_scale + base[HC + c]) + hc_eps;
        }

        float* out_row = sub_in + static_cast<std::size_t>(t) * H;
        std::fill_n(out_row, H, 0.0f);
        for (uint32_t c = 0; c < HC; ++c) {
            const float pc = pre[c];
            const float* src = flat + static_cast<std::size_t>(c) * H;
            for (uint32_t d = 0; d < H; ++d) out_row[d] += pc * src[d];
        }
    }
}

void hy4_ihc_post_add(float* h_streams, const float* sub_out, const float* post,
                      uint32_t M, uint32_t HC, uint32_t H) noexcept {
    const uint32_t flat_dim = HC * H;
    for (uint32_t t = 0; t < M; ++t) {
        float* flat = h_streams + static_cast<std::size_t>(t) * flat_dim;
        const float* s = sub_out + static_cast<std::size_t>(t) * H;
        for (uint32_t c = 0; c < HC; ++c) {
            const float pc = post[static_cast<std::size_t>(t) * HC + c];
            float* dst = flat + static_cast<std::size_t>(c) * H;
            for (uint32_t d = 0; d < H; ++d) dst[d] += pc * s[d];
        }
    }
}

void hy4_ihc_head(const float* h_streams, uint32_t M, uint32_t HC, uint32_t H,
                  const std::vector<float>& fn, const std::vector<float>& base,
                  float scale0, float rms_eps, float hc_eps, float* out) noexcept {
    const uint32_t flat_dim = HC * H;
    for (uint32_t t = 0; t < M; ++t) {
        const float* flat = h_streams + static_cast<std::size_t>(t) * flat_dim;
        double sum_sq = 0.0;
        for (uint32_t i = 0; i < flat_dim; ++i) {
            const double v = static_cast<double>(flat[i]);
            sum_sq += v * v;
        }
        const float inv_rms = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(flat_dim) + static_cast<double>(rms_eps)));

        float* out_row = out + static_cast<std::size_t>(t) * H;
        std::fill_n(out_row, H, 0.0f);
        for (uint32_t c = 0; c < HC; ++c) {
            const float* w = fn.data() + static_cast<std::size_t>(c) * flat_dim;
            double dot = 0.0;
            for (uint32_t i = 0; i < flat_dim; ++i) {
                dot += static_cast<double>(flat[i]) * static_cast<double>(w[i]);
            }
            const float pre = sigmoid_f32(static_cast<float>(dot) * inv_rms * scale0 + base[c]) + hc_eps;
            const float* src = flat + static_cast<std::size_t>(c) * H;
            for (uint32_t d = 0; d < H; ++d) out_row[d] += pre * src[d];
        }
    }
}

} // namespace

void TransformerModel::reset_hy4_flash_state() {
    if (!hy4_.active) return;
    hy4_.tok_hist.clear();
    for (auto& ls : hy4_.layer_states) {
        ls.kv_len = 0u;
        ls.idx_groups = 0u;
        ls.idx_tail_len = 0u;
        ls.idx_tail_start_pos = 0u;
        std::fill(ls.idx_tail_keys.begin(), ls.idx_tail_keys.end(), 0.0f);
    }
}

Status TransformerModel::load_hy4_flash_model(const ModelArchive& archive) {
    const ModelConfig& cfg = cfg_;
    const uint32_t L = cfg.num_layers;
    const uint32_t H = cfg.hidden_size;
    const uint32_t HC = cfg.hc_count > 1u ? cfg.hc_count : 4u;
    const uint32_t q_rank = cfg.q_lora_rank;
    const uint32_t kv_rank = cfg.kv_lora_rank;
    const uint32_t nope_d = cfg.qk_nope_head_dim;
    const uint32_t rope_d = cfg.qk_rope_head_dim;
    const uint32_t v_d = cfg.v_head_dim;

    if (HC == 0u || HC > 16u || kv_rank == 0u || nope_d == 0u || rope_d == 0u || v_d == 0u) {
        return Status::invalid_argument("Invalid Hy4.1-flash geometry (HC/MLA dimensions)");
    }

    hy4_ = Hy4FlashModelData{};
    hy4_.active = true;
    hy4_.pool = std::make_unique<ThreadPool>();
    hy4_.hc_mult = HC;
    hy4_.max_seq_len = kv_cache_.max_seq_len();
    hy4_.layers.resize(L);
    hy4_.layer_states.resize(L);

    // 1. Load HC Head weights (always FP32 on host for exact iHC reduction).
    const WeightTensor* t_hc_fn    = find_hy(archive, {"model.hc_head.hc_head_fn", "model.hc_head.hc_fn", "hc_head_fn.weight"});
    const WeightTensor* t_hc_base  = find_hy(archive, {"model.hc_head.hc_head_base", "model.hc_head.hc_base", "hc_head_base.weight"});
    const WeightTensor* t_hc_scale = find_hy(archive, {"model.hc_head.hc_head_scale", "model.hc_head.hc_scale", "hc_head_scale.weight"});
    if (!t_hc_fn || !t_hc_base || !t_hc_scale) {
        return Status::not_found("Missing Hy4.1-flash hc_head tensors");
    }
    if (Status st = decode_tensor_f32_hy(*t_hc_fn, hy4_.hc_head_fn); !st) return st;
    if (Status st = decode_tensor_f32_hy(*t_hc_base, hy4_.hc_head_base); !st) return st;
    std::vector<float> hc_head_sc;
    if (Status st = decode_tensor_f32_hy(*t_hc_scale, hc_head_sc); !st) return st;
    hy4_.hc_head_scale = hc_head_sc.empty() ? 1.0f : hc_head_sc[0];

    // Helper to retain zero-copy pointers safely past ModelArchive destruction via host_mmaps_.
    auto retain_host_ptr = [&](const void* ptr, std::size_t nbytes) -> const void* {
        if (!ptr || nbytes == 0u) return ptr;
        const auto* p = static_cast<const uint8_t*>(ptr);
        for (const auto& mm : archive.mapped_files) {
            if (p >= mm.data() && p + nbytes <= mm.data() + mm.size()) {
                const std::size_t off = static_cast<std::size_t>(p - mm.data());
                for (const auto& existing : host_mmaps_) {
                    if (existing.path() == mm.path() && existing.size() == mm.size()) {
                        return existing.data() + off;
                    }
                }
                auto reopened = MmapFile::open(mm.path());
                if (reopened && reopened->size() == mm.size()) {
                    host_mmaps_.push_back(std::move(*reopened));
                    return host_mmaps_.back().data() + off;
                }
                // Fallback: copy into owned RAM buffer if file cannot be re-mapped.
                auto copy_sp = std::make_shared<std::vector<uint8_t>>(p, p + nbytes);
                ram_shared_bufs_.push_back(copy_sp);
                return copy_sp->data();
            }
        }
        return ptr; // Already backed by ram_shared_bufs_ (archive.owned_buffers).
    };

    // 2. Global GGUF Engram table view (zero-copy mmap, 0 VRAM!).
    PleTableView global_engram_table{};
    if (const WeightTensor* pe = find_hy(archive, {"per_layer_token_embd.weight"})) {
        if (pe->data && pe->shape.size() >= 2u) {
            const uint32_t rdim = static_cast<uint32_t>(pe->shape.back());
            uint64_t nrows = 1u;
            for (std::size_t i = 0; i + 1 < pe->shape.size(); ++i) {
                nrows *= static_cast<uint64_t>(pe->shape[i]);
            }
            global_engram_table.data = retain_host_ptr(pe->data, pe->nbytes);
            global_engram_table.dtype = pe->dtype;
            global_engram_table.num_rows = nrows;
            global_engram_table.row_dim = rdim;
            global_engram_table.row_bytes = dtype_nbytes(pe->dtype, rdim);
        }
    }

    // Build global Engram token map (GGUF metadata or first HF lookup_table tensor).
    hy4_.engram_token_map = cfg.engram_token_map;
    hy4_.engram_pad_id = (cfg.engram_pad_id >= 0) ? cfg.engram_pad_id : 0;

    // 3. Per-layer weights & caches.
    uint32_t engram_idx = 0u;
    const uint32_t n_ngram = (cfg.ple_ngram_size > 1u) ? cfg.ple_ngram_size : 3u;
    const uint32_t heads_per_ngram = (cfg.ple_heads_per_ngram > 0u) ? cfg.ple_heads_per_ngram : 8u;
    const uint32_t engram_total_heads = (n_ngram - 1u) * heads_per_ngram;

    for (uint32_t l = 0; l < L; ++l) {
        const auto& lp = plan_.layers[l];
        Device* adev = lp.attn_device;
        Device* fdev = lp.ffn_device ? lp.ffn_device : adev;
        if (!adev || !fdev) {
            return Status::invalid_argument("Null device in PlacementPlan at Hy4.1-flash layer " + std::to_string(l));
        }
        auto& lw = hy4_.layers[l];
        auto& ls = hy4_.layer_states[l];
        lw.dev = adev;
        lw.ffn_dev = fdev;
        lw.is_sparse = cfg.is_full_attn_layer(l);
        lw.is_moe = cfg.layer_is_moe(l);
        lw.num_heads = cfg.layer_n_heads(l);
        lw.rope_theta = cfg.layer_theta(l);
        lw.window = lw.is_sparse ? 0u : cfg.sliding_window;
        lw.rope_inv_freq.resize(rope_d >> 1u);
        for (uint32_t i = 0; i < (rope_d >> 1u); ++i) {
            lw.rope_inv_freq[i] = 1.0 / std::pow(static_cast<double>(lw.rope_theta),
                                                 static_cast<double>(2u * i) / static_cast<double>(rope_d));
        }

        const std::string h_pre = "model.layers." + std::to_string(l) + ".";
        const std::string g_pre = "blk." + std::to_string(l) + ".";

        // 3a. iHC weights (FP32)
        auto load_ihc = [&](const char* hf_sub1, const char* hf_sub2, const char* gg_sub,
                            std::vector<float>& fn_o, std::vector<float>& base_o, std::vector<float>& sc_o) -> Status {
            const WeightTensor* wfn = find_hy(archive, {h_pre + hf_sub1 + ".hc_pre.hc_fn", h_pre + hf_sub2 + ".fn", g_pre + gg_sub + "_fn.weight"});
            const WeightTensor* wbs = find_hy(archive, {h_pre + hf_sub1 + ".hc_pre.hc_base", h_pre + hf_sub2 + ".base", g_pre + gg_sub + "_base.weight"});
            const WeightTensor* wsc = find_hy(archive, {h_pre + hf_sub1 + ".hc_pre.hc_scale", h_pre + hf_sub2 + ".scale", g_pre + gg_sub + "_scale.weight"});
            if (!wfn || !wbs || !wsc) {
                return Status::not_found("Missing Hy4.1-flash iHC weights at layer " + std::to_string(l) + " (" + gg_sub + ")");
            }
            Status st = decode_tensor_f32_hy(*wfn, fn_o);
            if (!st) return st;
            st = decode_tensor_f32_hy(*wbs, base_o);
            if (!st) return st;
            return decode_tensor_f32_hy(*wsc, sc_o);
        };
        if (Status st = load_ihc("hc_attn_layer", "attn_hc", "hc_attn", lw.attn_hc_fn, lw.attn_hc_base, lw.attn_hc_scale); !st) return st;
        if (Status st = load_ihc("hc_mlp_layer", "ffn_hc", "hc_ffn", lw.ffn_hc_fn, lw.ffn_hc_base, lw.ffn_hc_scale); !st) return st;

        // 3b. Norms (FP32 host vectors)
        auto load_norm = [&](std::initializer_list<std::string> names, std::vector<float>& dst, const char* label) -> Status {
            const WeightTensor* wt = find_hy(archive, names);
            if (!wt) return Status::not_found(std::string("Missing Hy4.1-flash norm ") + label + " at layer " + std::to_string(l));
            return decode_tensor_f32_hy(*wt, dst);
        };
        if (Status st = load_norm({h_pre + "input_layernorm.weight", g_pre + "attn_norm.weight"}, lw.input_norm, "input_norm"); !st) return st;
        if (Status st = load_norm({h_pre + "self_attn.post_proj_norm.weight", h_pre + "post_self_attn_layernorm.weight", g_pre + "attn_post_norm.weight"}, lw.post_attn_norm, "post_attn_norm"); !st) return st;
        if (Status st = load_norm({h_pre + "post_attention_layernorm.weight", g_pre + "ffn_norm.weight"}, lw.ffn_norm, "ffn_norm"); !st) return st;
        if (Status st = load_norm({h_pre + "mlp.post_fc2_norm.weight", h_pre + "post_mlp_layernorm.weight",
                                   h_pre + "mlp.combine_output_norm.weight", h_pre + "mlp.post_experts_norm.weight",
                                   g_pre + "ffn_post_norm.weight"}, lw.ffn_post_norm, "ffn_post_norm"); !st) return st;
        if (Status st = load_norm({h_pre + "self_attn.q_a_layernorm.weight", g_pre + "attn_q_a_norm.weight"}, lw.q_a_norm, "q_a_norm"); !st) return st;
        if (Status st = load_norm({h_pre + "self_attn.kv_a_layernorm.weight", g_pre + "attn_kv_a_norm.weight"}, lw.kv_a_norm, "kv_a_norm"); !st) return st;

        // 3c. Gated MLA projections
        auto load_mat = [&](Device& d, std::initializer_list<std::string> names, WeightBuf& dst, const char* label) -> Status {
            const WeightTensor* wt = find_hy(archive, names);
            if (!wt) return Status::not_found(std::string("Missing Hy4.1-flash matrix ") + label + " at layer " + std::to_string(l));
            auto w_or = upload_hy_matrix(d, *wt);
            if (!w_or) return w_or.status();
            dst = std::move(*w_or);
            return Status::ok();
        };
        if (Status st = load_mat(*adev, {h_pre + "self_attn.q_a_proj.weight", g_pre + "attn_q_a.weight"}, lw.wq_a, "wq_a"); !st) return st;
        if (Status st = load_mat(*adev, {h_pre + "self_attn.q_b_proj.weight", g_pre + "attn_q_b.weight"}, lw.wq_b, "wq_b"); !st) return st;
        if (Status st = load_mat(*adev, {h_pre + "self_attn.kv_a_proj_with_mqa.weight", g_pre + "attn_kv_a_mqa.weight"}, lw.wkv_a, "wkv_a"); !st) return st;
        if (Status st = load_mat(*adev, {h_pre + "self_attn.linear_gate.weight", h_pre + "self_attn.gate_proj.weight", g_pre + "attn_gate.weight"}, lw.w_attn_gate, "attn_gate"); !st) return st;
        if (Status st = load_mat(*adev, {h_pre + "self_attn.o_proj.weight", g_pre + "attn_output.weight"}, lw.wo, "wo"); !st) return st;

        // Learnable sinks [num_heads_l]
        if (const WeightTensor* ws = find_hy(archive, {h_pre + "self_attn.learnable_sink_param", h_pre + "self_attn.sinks", g_pre + "attn_sinks.weight"})) {
            if (Status st = decode_tensor_f32_hy(*ws, lw.attn_sinks); !st) return st;
        }

        // MLA kv_b expansion weights:
        // Store per-head k_b as [n_heads_l, kv_rank, nope_d] (transposed for fast q_nope @ k_b^T)
        // and v_b as [n_heads_l, v_d, kv_rank] (for fast ctx_lat @ v_b^T).
        const WeightTensor* t_kb = find_hy(archive, {g_pre + "attn_k_b.weight"});
        const WeightTensor* t_vb = find_hy(archive, {g_pre + "attn_v_b.weight"});
        const WeightTensor* t_kvb = find_hy(archive, {h_pre + "self_attn.kv_b_proj.weight", g_pre + "attn_kv_b.weight"});
        if (t_kb && t_vb) {
            // GGUF already stores attn_k_b as [n_heads_l, kv_rank, nope_d] and attn_v_b as [n_heads_l, v_d, kv_rank]
            if (Status st = decode_tensor_f32_hy(*t_kb, lw.k_b_f32); !st) return st;
            if (Status st = decode_tensor_f32_hy(*t_vb, lw.v_b_f32); !st) return st;
        } else if (t_kvb) {
            std::vector<float> full_kvb;
            if (Status st = decode_tensor_f32_hy(*t_kvb, full_kvb); !st) return st;
            const uint32_t nh = lw.num_heads;
            const std::size_t expected = static_cast<std::size_t>(nh) * (nope_d + v_d) * kv_rank;
            if (full_kvb.size() != expected) {
                return Status::invalid_argument("Unexpected kv_b_proj size at layer " + std::to_string(l));
            }
            lw.k_b_f32.resize(static_cast<std::size_t>(nh) * kv_rank * nope_d);
            lw.v_b_f32.resize(static_cast<std::size_t>(nh) * v_d * kv_rank);
            for (uint32_t h = 0; h < nh; ++h) {
                const float* h_src = full_kvb.data() + static_cast<std::size_t>(h) * (nope_d + v_d) * kv_rank;
                // Transpose W_k [nope_d, kv_rank] -> k_b [kv_rank, nope_d]
                float* kb_dst = lw.k_b_f32.data() + static_cast<std::size_t>(h) * kv_rank * nope_d;
                for (uint32_t j = 0; j < nope_d; ++j) {
                    for (uint32_t r = 0; r < kv_rank; ++r) {
                        kb_dst[static_cast<std::size_t>(r) * nope_d + j] = h_src[static_cast<std::size_t>(j) * kv_rank + r];
                    }
                }
                // Copy W_v [v_d, kv_rank] directly
                float* vb_dst = lw.v_b_f32.data() + static_cast<std::size_t>(h) * v_d * kv_rank;
                std::memcpy(vb_dst, h_src + static_cast<std::size_t>(nope_d) * kv_rank,
                            static_cast<std::size_t>(v_d) * kv_rank * sizeof(float));
            }
        } else {
            return Status::not_found("Missing Hy4.1-flash kv_b / attn_{k,v}_b at layer " + std::to_string(l));
        }

        // Allocate compressed MLA KV cache [max_seq_len, kv_rank + rope_d].
        ls.kv_cache.assign(static_cast<std::size_t>(hy4_.max_seq_len) * (kv_rank + rope_d), 0.0f);
        ls.kv_len = 0u;

        // 3d. Compressed Indexer (IndexPool) on sparse layers
        if (cfg.layer_has_indexer(l)) {
            const WeightTensor* idx_qb = find_hy(archive, {
                h_pre + "self_attn.compressed_indexer.query_projection.weight",
                h_pre + "self_attn.indexer.wq_b.weight",
                g_pre + "indexer_attn_q_b.weight"});
            if (idx_qb) {
                lw.has_indexer = true;
                if (Status st = load_mat(*adev, {
                        h_pre + "self_attn.compressed_indexer.query_projection.weight",
                        h_pre + "self_attn.indexer.wq_b.weight",
                        g_pre + "indexer_attn_q_b.weight"}, lw.idx_wq_b, "idx_wq_b"); !st) return st;
                if (Status st = load_mat(*adev, {
                        h_pre + "self_attn.compressed_indexer.token_key_projection.weight",
                        h_pre + "self_attn.indexer.wk.weight",
                        g_pre + "indexer_attn_k.weight"}, lw.idx_wk, "idx_wk"); !st) return st;
                if (Status st = load_norm({
                        h_pre + "self_attn.compressed_indexer.token_key_norm.weight",
                        h_pre + "self_attn.indexer.k_norm.weight",
                        g_pre + "indexer_k_norm.weight"}, lw.idx_k_norm, "idx_k_norm"); !st) return st;
                if (Status st = load_mat(*adev, {
                        h_pre + "self_attn.compressed_indexer.head_weight_projection.weight",
                        h_pre + "self_attn.indexer.selector.weights_proj.weight",
                        g_pre + "indexer_proj.weight"}, lw.idx_weights_proj, "idx_weights_proj"); !st) return st;

                // Key compressor weights run in FP32 (small [idx_hd, idx_hd] = 128x128 matrices)
                const WeightTensor* t_kv = find_hy(archive, {
                    h_pre + "self_attn.compressed_indexer.key_value_projection.weight",
                    h_pre + "self_attn.indexer.key_compressor.value_proj.weight",
                    g_pre + "indexer_compressor_value.weight"});
                const WeightTensor* t_kg = find_hy(archive, {
                    h_pre + "self_attn.compressed_indexer.key_gate_projection.weight",
                    h_pre + "self_attn.indexer.key_compressor.gate_proj.weight",
                    g_pre + "indexer_compressor_gate.weight"});
                const WeightTensor* t_ape = find_hy(archive, {
                    h_pre + "self_attn.compressed_indexer.intra_group_ape",
                    h_pre + "self_attn.indexer.key_compressor.position_bias",
                    g_pre + "indexer_compressor_ape.weight"});
                if (!t_kv || !t_kg || !t_ape) {
                    return Status::not_found("Missing Hy4.1-flash compressed_indexer key compressor weights at layer " + std::to_string(l));
                }
                if (Status st = decode_tensor_f32_hy(*t_kv, lw.idx_kpool_value); !st) return st;
                if (Status st = decode_tensor_f32_hy(*t_kg, lw.idx_kpool_gate); !st) return st;
                if (Status st = decode_tensor_f32_hy(*t_ape, lw.idx_kpool_ape); !st) return st;
                if (Status st = load_norm({
                        h_pre + "self_attn.compressed_indexer.key_norm.weight",
                        h_pre + "self_attn.indexer.key_compressor.norm.weight",
                        g_pre + "indexer_compressor_norm.weight"}, lw.idx_kpool_norm, "idx_kpool_norm"); !st) return st;

                const uint32_t kpool = cfg.indexer_compress_ratio > 0u ? cfg.indexer_compress_ratio : 4u;
                const uint32_t idx_hd = cfg.indexer_head_dim;
                const uint32_t max_groups = (hy4_.max_seq_len + kpool - 1u) / kpool;
                ls.idx_pool_cache.assign(static_cast<std::size_t>(max_groups) * idx_hd, 0.0f);
                ls.idx_tail_keys.assign(static_cast<std::size_t>(kpool) * idx_hd, 0.0f);
                ls.idx_groups = 0u;
                ls.idx_tail_len = 0u;
                ls.idx_tail_start_pos = 0u;
            }
        }

        // 3e. Engram n-gram layer (zero-copy host mmap table!)
        if (cfg.is_ple_layer(l)) {
            const WeightTensor* hf_emb = find_hy(archive, {h_pre + "engram_layer.multi_head_embedding.embedding.weight"});
            const WeightTensor* gg_kv  = find_hy(archive, {g_pre + "engram_kv.weight"});
            if (hf_emb || gg_kv) {
                lw.has_engram = true;
                auto& eng = lw.engram;
                eng.n_ngram = n_ngram;
                eng.heads_per_ngram = heads_per_ngram;
                eng.total_heads = engram_total_heads;
                eng.head_dim = (cfg.ple_embed_dim > 0u) ? cfg.ple_embed_dim : 96u;

                if (hf_emb) {
                    // HF Safetensors separate per-layer Engram layout
                    if (hf_emb->shape.size() >= 2u) {
                        eng.table.data = retain_host_ptr(hf_emb->data, hf_emb->nbytes);
                        eng.table.dtype = hf_emb->dtype;
                        eng.table.num_rows = static_cast<uint64_t>(hf_emb->shape[0]);
                        eng.table.row_dim = static_cast<uint32_t>(hf_emb->shape[1]);
                        eng.table.row_bytes = dtype_nbytes(hf_emb->dtype, eng.table.row_dim);
                        eng.head_dim = eng.table.row_dim;
                    }
                    // Lookup table (token_id -> compressed_id)
                    if (const WeightTensor* lt = find_hy(archive, {h_pre + "engram_layer.lookup_table"})) {
                        const std::size_t n = tensor_numel_hy(*lt);
                        std::vector<int32_t> tmap(n);
                        if (lt->dtype == DType::I32) {
                            std::memcpy(tmap.data(), lt->data, n * sizeof(int32_t));
                        } else {
                            std::vector<float> tmp;
                            if (Status st = decode_tensor_f32_hy(*lt, tmp); !st) return st;
                            for (std::size_t i = 0; i < n; ++i) tmap[i] = static_cast<int32_t>(tmp[i]);
                        }
                        if (hy4_.engram_token_map.empty()) hy4_.engram_token_map = std::move(tmap);
                    }
                    // Per-head norms [total_heads, head_dim]
                    eng.lookup_norm.resize(static_cast<std::size_t>(eng.total_heads) * eng.head_dim);
                    for (uint32_t h = 0; h < eng.total_heads; ++h) {
                        std::vector<float> hn;
                        if (Status st = load_norm({h_pre + "engram_layer.lookup_per_head_norms." + std::to_string(h) + ".weight"},
                                                  hn, "engram_lookup_norm"); !st) return st;
                        std::memcpy(eng.lookup_norm.data() + static_cast<std::size_t>(h) * eng.head_dim,
                                    hn.data(), eng.head_dim * sizeof(float));
                    }
                    // Fuse key_projs[0..HC-1] + value_proj into kv_w [(HC+1)*H, engram_size] and kv_b [(HC+1)*H]
                    const uint32_t eng_size = eng.total_heads * eng.head_dim;
                    std::vector<float> kv_w(static_cast<std::size_t>(HC + 1u) * H * eng_size);
                    eng.kv_b.assign(static_cast<std::size_t>(HC + 1u) * H, 0.0f);
                    for (uint32_t c = 0; c < HC; ++c) {
                        const WeightTensor* kw = find_hy(archive, {h_pre + "engram_layer.key_projs." + std::to_string(c) + ".weight"});
                        const WeightTensor* kb = find_hy(archive, {h_pre + "engram_layer.key_projs." + std::to_string(c) + ".bias"});
                        if (!kw) return Status::not_found("Missing engram key_projs weight at layer " + std::to_string(l));
                        std::vector<float> wf;
                        if (Status st = decode_tensor_f32_hy(*kw, wf); !st) return st;
                        std::memcpy(kv_w.data() + static_cast<std::size_t>(c) * H * eng_size, wf.data(), wf.size() * sizeof(float));
                        if (kb) {
                            std::vector<float> bf;
                            if (Status st = decode_tensor_f32_hy(*kb, bf); !st) return st;
                            std::memcpy(eng.kv_b.data() + static_cast<std::size_t>(c) * H, bf.data(), bf.size() * sizeof(float));
                        }
                    }
                    {
                        const WeightTensor* vw = find_hy(archive, {h_pre + "engram_layer.value_proj.weight"});
                        const WeightTensor* vb = find_hy(archive, {h_pre + "engram_layer.value_proj.bias"});
                        if (!vw) return Status::not_found("Missing engram value_proj weight at layer " + std::to_string(l));
                        std::vector<float> wf;
                        if (Status st = decode_tensor_f32_hy(*vw, wf); !st) return st;
                        std::memcpy(kv_w.data() + static_cast<std::size_t>(HC) * H * eng_size, wf.data(), wf.size() * sizeof(float));
                        if (vb) {
                            std::vector<float> bf;
                            if (Status st = decode_tensor_f32_hy(*vb, bf); !st) return st;
                            std::memcpy(eng.kv_b.data() + static_cast<std::size_t>(HC) * H, bf.data(), bf.size() * sizeof(float));
                        }
                    }
                    auto kvw_or = upload_hy_f32_vec(*adev, kv_w);
                    if (!kvw_or) return kvw_or.status();
                    eng.kv_w = std::move(*kvw_or);

                    // Fold norm_key[c].weight * norm_query[c].weight -> gate_w [HC, H]
                    eng.gate_w.resize(static_cast<std::size_t>(HC) * H);
                    for (uint32_t c = 0; c < HC; ++c) {
                        std::vector<float> nk, nq;
                        if (Status st = load_norm({h_pre + "engram_layer.norm_key." + std::to_string(c) + ".weight"}, nk, "engram_norm_key"); !st) return st;
                        if (Status st = load_norm({h_pre + "engram_layer.norm_query." + std::to_string(c) + ".weight"}, nq, "engram_norm_query"); !st) return st;
                        for (uint32_t d = 0; d < H; ++d) {
                            eng.gate_w[static_cast<std::size_t>(c) * H + d] = nk[d] * nq[d];
                        }
                    }
                    if (Status st = load_norm({h_pre + "engram_layer.unified_pre_gamma"}, eng.pre_gamma, "engram_pre_gamma"); !st) return st;
                    eng.hc_scale.resize(static_cast<std::size_t>(HC) * H);
                    for (uint32_t c = 0; c < HC; ++c) {
                        std::vector<float> sc;
                        if (Status st = load_norm({h_pre + "engram_layer.unified_per_hc_scales." + std::to_string(c)}, sc, "engram_hc_scale"); !st) return st;
                        std::memcpy(eng.hc_scale.data() + static_cast<std::size_t>(c) * H, sc.data(), H * sizeof(float));
                    }
                } else {
                    // GGUF fused Engram layout
                    eng.table = global_engram_table;
                    if (Status st = load_mat(*adev, {g_pre + "engram_kv.weight"}, eng.kv_w, "engram_kv"); !st) return st;
                    if (Status st = load_norm({g_pre + "engram_kv_b.weight"}, eng.kv_b, "engram_kv_b"); !st) return st;
                    if (Status st = load_norm({g_pre + "engram_gate.weight"}, eng.gate_w, "engram_gate"); !st) return st;
                    if (Status st = load_norm({g_pre + "engram_lookup_norm.weight"}, eng.lookup_norm, "engram_lookup_norm"); !st) return st;
                    if (Status st = load_norm({g_pre + "engram_pre_gamma.weight"}, eng.pre_gamma, "engram_pre_gamma"); !st) return st;
                    if (Status st = load_norm({g_pre + "engram_hc_scale.weight"}, eng.hc_scale, "engram_hc_scale"); !st) return st;
                }

                // Slice head primes/offsets & multipliers for this Engram layer
                const std::size_t h_base = static_cast<std::size_t>(engram_idx) * eng.total_heads;
                if (h_base + eng.total_heads <= cfg.ple_head_vocab_sizes.size() &&
                    h_base + eng.total_heads <= cfg.ple_head_offsets.size()) {
                    eng.head_primes.assign(cfg.ple_head_vocab_sizes.begin() + static_cast<std::ptrdiff_t>(h_base),
                                           cfg.ple_head_vocab_sizes.begin() + static_cast<std::ptrdiff_t>(h_base + eng.total_heads));
                    eng.head_offsets.assign(cfg.ple_head_offsets.begin() + static_cast<std::ptrdiff_t>(h_base),
                                            cfg.ple_head_offsets.begin() + static_cast<std::ptrdiff_t>(h_base + eng.total_heads));
                }
                const std::size_t m_base = static_cast<std::size_t>(engram_idx) * n_ngram;
                if (m_base + n_ngram <= cfg.ple_layer_multipliers.size()) {
                    eng.multipliers.assign(cfg.ple_layer_multipliers.begin() + static_cast<std::ptrdiff_t>(m_base),
                                           cfg.ple_layer_multipliers.begin() + static_cast<std::ptrdiff_t>(m_base + n_ngram));
                } else {
                    int64_t comp_vocab = static_cast<int64_t>(cfg.vocab_size);
                    if (!hy4_.engram_token_map.empty()) {
                        int32_t mx = 0;
                        for (int32_t v : hy4_.engram_token_map) mx = std::max(mx, v);
                        comp_vocab = static_cast<int64_t>(mx) + 1;
                    }
                    const uint64_t seed_val = static_cast<uint64_t>(cfg.engram_seed) + 10007ULL * static_cast<uint64_t>(l + 1u);
                    eng.multipliers = numpy_pcg64_engram_multipliers(seed_val, comp_vocab, n_ngram);
                }
                ++engram_idx;
            }
        }

        // 3f. Dense FFN or LatentMoE
        if (!lw.is_moe) {
            if (Status st = load_mat(*fdev, {h_pre + "mlp.gate_proj.weight", g_pre + "ffn_gate.weight"}, lw.w_gate, "ffn_gate"); !st) return st;
            if (Status st = load_mat(*fdev, {h_pre + "mlp.up_proj.weight", g_pre + "ffn_up.weight"}, lw.w_up, "ffn_up"); !st) return st;
            if (Status st = load_mat(*fdev, {h_pre + "mlp.down_proj.weight", g_pre + "ffn_down.weight"}, lw.w_down, "ffn_down"); !st) return st;
        } else {
            // Router (FP32 host for exact sigmoid + correction bias + topk)
            const WeightTensor* t_rg = find_hy(archive, {h_pre + "mlp.gate.weight", g_pre + "ffn_gate_inp.weight"});
            if (!t_rg) return Status::not_found("Missing Hy4.1-flash MoE router at layer " + std::to_string(l));
            if (Status st = decode_tensor_f32_hy(*t_rg, lw.moe_router_f32); !st) return st;
            if (const WeightTensor* t_rb = find_hy(archive, {h_pre + "mlp.gate.e_score_correction_bias",
                                                             g_pre + "exp_probs_b.bias",
                                                             g_pre + "ffn_exp_probs_b.weight"})) {
                if (Status st = decode_tensor_f32_hy(*t_rb, lw.moe_router_bias); !st) return st;
            }

            // Optional latent down/up projections
            if (cfg.moe_latent_size > 0u) {
                if (Status st = load_mat(*fdev, {h_pre + "mlp.routed_expert_down_proj.weight",
                                                 h_pre + "mlp.pre_expert_proj.weight",
                                                 g_pre + "ffn_routed_down.weight"}, lw.moe_latent_down, "moe_latent_down"); !st) return st;
                if (Status st = load_mat(*fdev, {h_pre + "mlp.routed_expert_up_proj.weight",
                                                 h_pre + "mlp.post_expert_proj.weight",
                                                 g_pre + "ffn_routed_up.weight"}, lw.moe_latent_up, "moe_latent_up"); !st) return st;
            }

            // Shared expert
            if (cfg.shared_expert_intermediate_size > 0u) {
                if (Status st = load_mat(*fdev, {h_pre + "mlp.shared_experts.gate_proj.weight", g_pre + "ffn_gate_shexp.weight"}, lw.shexp_gate, "shexp_gate"); !st) return st;
                if (Status st = load_mat(*fdev, {h_pre + "mlp.shared_experts.up_proj.weight", g_pre + "ffn_up_shexp.weight"}, lw.shexp_up, "shexp_up"); !st) return st;
                if (Status st = load_mat(*fdev, {h_pre + "mlp.shared_experts.down_proj.weight", g_pre + "ffn_down_shexp.weight"}, lw.shexp_down, "shexp_down"); !st) return st;
            }

            // Routed experts: stacked 3D (GGUF or normalized HF) OR per-expert 2D (INT4 compressed-tensors)
            const uint32_t E = cfg.num_experts;
            const uint32_t lat_d = (cfg.moe_latent_size > 0u) ? cfg.moe_latent_size : H;
            const uint32_t moe_ff = cfg.layer_moe_ffn(l);
            const WeightTensor* sg = find_hy(archive, {g_pre + "ffn_gate_exps.weight"});
            const WeightTensor* su = find_hy(archive, {g_pre + "ffn_up_exps.weight"});
            const WeightTensor* sd = find_hy(archive, {g_pre + "ffn_down_exps.weight", h_pre + "mlp.experts.down_proj"});

            if (sg && su && sd && sg->data && su->data && sd->data) {
                const std::size_t exp_bytes_total = sg->nbytes + su->nbytes + sd->nbytes;
                const uint64_t free_mem = fdev->query_free_mem_bytes();
                const bool upload_exps = (fdev->info().kind == DeviceKind::Cpu) ||
                                         (free_mem > exp_bytes_total * 2u + (256ULL << 20u));
                if (upload_exps) {
                    const std::size_t g_eb = static_cast<std::size_t>(moe_ff) * dtype_nbytes(sg->dtype, lat_d);
                    const std::size_t u_eb = static_cast<std::size_t>(moe_ff) * dtype_nbytes(su->dtype, lat_d);
                    const std::size_t d_eb = static_cast<std::size_t>(lat_d)  * dtype_nbytes(sd->dtype, moe_ff);
                    lw.gate_exps.resize(E);
                    lw.up_exps.resize(E);
                    lw.down_exps.resize(E);
                    const auto* gp = static_cast<const uint8_t*>(sg->data);
                    const auto* up = static_cast<const uint8_t*>(su->data);
                    const auto* dp = static_cast<const uint8_t*>(sd->data);
                    for (uint32_t e = 0; e < E; ++e) {
                        WeightTensor eg{"eg", sg->dtype, {static_cast<int64_t>(moe_ff), static_cast<int64_t>(lat_d)}, gp + e * g_eb, g_eb, sg->tensor_scale};
                        WeightTensor eu{"eu", su->dtype, {static_cast<int64_t>(moe_ff), static_cast<int64_t>(lat_d)}, up + e * u_eb, u_eb, su->tensor_scale};
                        WeightTensor ed{"ed", sd->dtype, {static_cast<int64_t>(lat_d), static_cast<int64_t>(moe_ff)}, dp + e * d_eb, d_eb, sd->tensor_scale};
                        auto wg_or = upload_hy_matrix(*fdev, eg);
                        if (!wg_or) return wg_or.status();
                        auto wu_or = upload_hy_matrix(*fdev, eu);
                        if (!wu_or) return wu_or.status();
                        auto wd_or = upload_hy_matrix(*fdev, ed);
                        if (!wd_or) return wd_or.status();
                        lw.gate_exps[e] = std::move(*wg_or);
                        lw.up_exps[e]   = std::move(*wu_or);
                        lw.down_exps[e] = std::move(*wd_or);
                    }
                } else {
                    // Keep stacked 3D routed experts zero-copy on host mmap (Regime 3: 0 VRAM!).
                    lw.host_stacked_exps = true;
                    lw.host_gate_ptr = retain_host_ptr(sg->data, sg->nbytes); lw.host_gate_dtype = sg->dtype; lw.host_gate_scale = sg->tensor_scale;
                    lw.host_up_ptr   = retain_host_ptr(su->data, su->nbytes); lw.host_up_dtype   = su->dtype; lw.host_up_scale   = su->tensor_scale;
                    lw.host_down_ptr = retain_host_ptr(sd->data, sd->nbytes); lw.host_down_dtype = sd->dtype; lw.host_down_scale = sd->tensor_scale;
                    lw.host_gate_eb  = static_cast<std::size_t>(moe_ff) * dtype_nbytes(sg->dtype, lat_d);
                    lw.host_up_eb    = static_cast<std::size_t>(moe_ff) * dtype_nbytes(su->dtype, lat_d);
                    lw.host_down_eb  = static_cast<std::size_t>(lat_d)  * dtype_nbytes(sd->dtype, moe_ff);
                }
            } else {
                lw.gate_exps.resize(E);
                lw.up_exps.resize(E);
                lw.down_exps.resize(E);
                for (uint32_t e = 0; e < E; ++e) {
                    const std::string ep = h_pre + "mlp.experts." + std::to_string(e) + ".";
                    if (Status st = load_mat(*fdev, {ep + "gate_proj.weight"}, lw.gate_exps[e], "exp_gate"); !st) return st;
                    if (Status st = load_mat(*fdev, {ep + "up_proj.weight"},   lw.up_exps[e],   "exp_up"); !st) return st;
                    if (Status st = load_mat(*fdev, {ep + "down_proj.weight"}, lw.down_exps[e], "exp_down"); !st) return st;
                }
            }
        }
    }

    SI_LOG_INFO("Loaded Hy4.1-flash: %u layers (%u sparse + %u SWA), H=%u, HC=%u, MLA(q=%u,kv=%u,nope=%u,rope=%u,v=%u), "
                "MoE(E=%u,k=%u,lat=%u,ff=%u,limit=%.1f), Engram=%u layer(s)",
                L,
                static_cast<uint32_t>(std::count_if(hy4_.layers.begin(), hy4_.layers.end(), [](const auto& x) { return x.is_sparse; })),
                static_cast<uint32_t>(std::count_if(hy4_.layers.begin(), hy4_.layers.end(), [](const auto& x) { return !x.is_sparse; })),
                H, HC, q_rank, kv_rank, nope_d, rope_d, v_d,
                cfg.num_experts, cfg.num_experts_per_tok, cfg.moe_latent_size, cfg.moe_intermediate_size,
                cfg.swiglu_limit, engram_idx);
    return Status::ok();
}

StatusOr<std::pair<Device*, BufferPtr>> TransformerModel::forward_hy4_flash_trunk(
    Device* cur_dev, BufferPtr h_buf, uint32_t seq_q, uint32_t pos_offset,
    std::span<const int32_t> tokens) {
    const ModelConfig& cfg = cfg_;
    const uint32_t L = cfg.num_layers;
    const uint32_t H = cfg.hidden_size;
    const uint32_t HC = hy4_.hc_mult;
    const uint32_t q_rank = cfg.q_lora_rank;
    const uint32_t kv_rank = cfg.kv_lora_rank;
    const uint32_t nope_d = cfg.qk_nope_head_dim;
    const uint32_t rope_d = cfg.qk_rope_head_dim;
    const uint32_t qk_d = nope_d + rope_d;
    const uint32_t v_d = cfg.v_head_dim;
    const uint32_t kv_stride = kv_rank + rope_d;

    if (pos_offset + seq_q > hy4_.max_seq_len) {
        return Status::invalid_argument("Hy4.1-flash sequence length exceeds max_seq_len");
    }

    auto& fw = hy4_.fwd;
    ThreadPool* pool = hy4_.pool.get();
    auto par_for = [&](std::size_t count, std::size_t min_par, auto&& fn) {
        if (pool && pool->num_threads() > 1u && count >= min_par) {
            pool->parallel_for_static(count, fn);
        } else {
            fn(0u, count);
        }
    };

    // Read initial token embeddings [seq_q, H] to host FP32 and broadcast across HC streams.
    fw.h_embed.resize(static_cast<std::size_t>(seq_q) * H);
    if (Status st = cur_dev->copy_from_device(fw.h_embed.data(), *h_buf, 0, fw.h_embed.size() * sizeof(float)); !st) {
        return st;
    }

    fw.h_streams.resize(static_cast<std::size_t>(seq_q) * HC * H);
    for (uint32_t t = 0; t < seq_q; ++t) {
        const float* src = fw.h_embed.data() + static_cast<std::size_t>(t) * H;
        for (uint32_t c = 0; c < HC; ++c) {
            std::memcpy(fw.h_streams.data() + (static_cast<std::size_t>(t) * HC + c) * H,
                        src, H * sizeof(float));
        }
    }

    // Update token history for Engram n-gram hashing.
    if (hy4_.tok_hist.size() != pos_offset) {
        hy4_.tok_hist.resize(pos_offset, hy4_.engram_pad_id);
    }
    for (uint32_t t = 0; t < seq_q; ++t) {
        hy4_.tok_hist.push_back((t < tokens.size()) ? tokens[t] : hy4_.engram_pad_id);
    }

    fw.sub_in.resize(static_cast<std::size_t>(seq_q) * H);
    fw.normed.resize(static_cast<std::size_t>(seq_q) * H);
    fw.post_w.resize(static_cast<std::size_t>(seq_q) * HC);
    fw.sub_out.resize(static_cast<std::size_t>(seq_q) * H);
    fw.sub_out_norm.resize(static_cast<std::size_t>(seq_q) * H);

    auto run_lin = [&](Device& dev, const WeightBuf& w, const float* in_h, float* out_h,
                       uint32_t M, uint32_t N, uint32_t K) -> Status {
        return run_hy_linear_host(dev, hy4_.scratch_a, hy4_.scratch_c, w, in_h, out_h, M, N, K);
    };

    for (uint32_t l = 0; l < L; ++l) {
        const auto& lw = hy4_.layers[l];
        auto& ls = hy4_.layer_states[l];
        Device& adev = *lw.dev;
        Device& fdev = *lw.ffn_dev;

        // ----------------------------------------------------------------
        // 1. Optional Engram N-gram Memory (writes directly into HC streams)
        // ----------------------------------------------------------------
        if (lw.has_engram && !tokens.empty() && lw.engram.table.valid()) {
            const auto& eng = lw.engram;
            const uint32_t n_cols = eng.total_heads;
            const uint32_t hd = eng.head_dim;
            const uint32_t eng_size = n_cols * hd;
            const uint32_t n_gram = eng.n_ngram;
            const uint32_t hpn = eng.heads_per_ngram;

            const auto map_tok = [&](int32_t raw_id) -> int64_t {
                if (hy4_.engram_token_map.empty()) return static_cast<int64_t>(raw_id);
                if (raw_id >= 0 && static_cast<std::size_t>(raw_id) < hy4_.engram_token_map.size()) {
                    return static_cast<int64_t>(hy4_.engram_token_map[static_cast<std::size_t>(raw_id)]);
                }
                const int32_t pid = hy4_.engram_pad_id;
                if (pid >= 0 && static_cast<std::size_t>(pid) < hy4_.engram_token_map.size()) {
                    return static_cast<int64_t>(hy4_.engram_token_map[static_cast<std::size_t>(pid)]);
                }
                return 0;
            };
            const int64_t pad_comp = map_tok(hy4_.engram_pad_id);

            fw.eng_emb.assign(static_cast<std::size_t>(seq_q) * eng_size, 0.0f);
            fw.valid_tok.assign(seq_q, 0u);
            thread_local std::vector<float> row_tmp;
            if (row_tmp.size() < hd) row_tmp.resize(hd);

            for (uint32_t t = 0; t < seq_q; ++t) {
                const uint32_t abs_p = pos_offset + t;
                const int32_t raw_cur = hy4_.tok_hist[abs_p];
                fw.valid_tok[t] = (raw_cur != hy4_.engram_pad_id && raw_cur >= 0) ? 1u : 0u;

                uint64_t shifted[8];
                for (uint32_t off = 0; off < n_gram; ++off) {
                    shifted[off] = static_cast<uint64_t>(off <= abs_p ? map_tok(hy4_.tok_hist[abs_p - off]) : pad_comp);
                }

                uint64_t rolling = shifted[0] * static_cast<uint64_t>(eng.multipliers[0]);
                for (uint32_t ord = 1; ord < n_gram; ++ord) {
                    rolling ^= shifted[ord] * static_cast<uint64_t>(eng.multipliers[ord]);
                    for (uint32_t h = 0; h < hpn; ++h) {
                        const uint32_t col = (ord - 1u) * hpn + h;
                        const uint64_t prime = static_cast<uint64_t>(eng.head_primes[col]);
                        const uint64_t row_id = (rolling % prime) + static_cast<uint64_t>(eng.head_offsets[col]);
                        float* dst = fw.eng_emb.data() + static_cast<std::size_t>(t) * eng_size +
                                     static_cast<std::size_t>(col) * hd;
                        if (row_id < eng.table.num_rows) {
                            const auto* src = static_cast<const uint8_t*>(eng.table.data) +
                                              static_cast<std::size_t>(row_id) * eng.table.row_bytes;
                            if (eng.table.dtype == DType::F32) {
                                std::memcpy(row_tmp.data(), src, hd * sizeof(float));
                            } else {
                                dequantize_row(eng.table.dtype, src, row_tmp.data(), hd);
                            }
                            if (cfg.engram_fp8_round_trip) fp8_round_trip_vec(row_tmp.data(), hd);
                            rmsnorm_f32_rows(row_tmp.data(), eng.lookup_norm.data() + static_cast<std::size_t>(col) * hd,
                                             dst, 1u, hd, kHy4EngramEps);
                        }
                    }
                }
            }

            fw.eng_kv.resize(static_cast<std::size_t>(seq_q) * (HC + 1u) * H);
            if (Status st = run_lin(adev, eng.kv_w, fw.eng_emb.data(), fw.eng_kv.data(),
                                    seq_q, (HC + 1u) * H, eng_size); !st) return st;
            for (uint32_t t = 0; t < seq_q; ++t) {
                float* row = fw.eng_kv.data() + static_cast<std::size_t>(t) * (HC + 1u) * H;
                for (uint32_t i = 0; i < (HC + 1u) * H; ++i) row[i] += eng.kv_b[i];
            }

            thread_local std::vector<float> k_norm, q_norm, v_norm;
            if (k_norm.size() < H) { k_norm.resize(H); q_norm.resize(H); v_norm.resize(H); }
            const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
            for (uint32_t t = 0; t < seq_q; ++t) {
                if (!fw.valid_tok[t]) continue;
                const float* kv_t = fw.eng_kv.data() + static_cast<std::size_t>(t) * (HC + 1u) * H;
                const float* v_t = kv_t + static_cast<std::size_t>(HC) * H;
                rmsnorm_f32_rows(v_t, eng.pre_gamma.data(), v_norm.data(), 1u, H, kHy4EngramEps);

                float* hs_t = fw.h_streams.data() + static_cast<std::size_t>(t) * HC * H;
                for (uint32_t c = 0; c < HC; ++c) {
                    const float* k_c = kv_t + static_cast<std::size_t>(c) * H;
                    float* h_c = hs_t + static_cast<std::size_t>(c) * H;
                    rmsnorm_f32_rows(k_c, nullptr, k_norm.data(), 1u, H, kHy4EngramEps);
                    rmsnorm_f32_rows(h_c, nullptr, q_norm.data(), 1u, H, kHy4EngramEps);
                    const float* gw = eng.gate_w.data() + static_cast<std::size_t>(c) * H;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < H; ++d) {
                        dot += static_cast<double>(k_norm[d]) * static_cast<double>(q_norm[d]) * static_cast<double>(gw[d]);
                    }
                    const float g_raw = static_cast<float>(dot) * inv_sqrt_h;
                    const float g_sgn = (g_raw > 0.0f) ? 1.0f : (g_raw < 0.0f ? -1.0f : 0.0f);
                    const float g_val = sigmoid_f32(std::sqrt(std::max(std::fabs(g_raw), 1e-6f)) * g_sgn);
                    const float* hcs = eng.hc_scale.data() + static_cast<std::size_t>(c) * H;
                    for (uint32_t d = 0; d < H; ++d) h_c[d] += v_norm[d] * (g_val + hcs[d]);
                }
            }
        }

        // ----------------------------------------------------------------
        // 2. Attention iHC pre-mix + input_layernorm
        // ----------------------------------------------------------------
        hy4_ihc_pre(fw.h_streams.data(), seq_q, HC, H,
                    lw.attn_hc_fn, lw.attn_hc_base, lw.attn_hc_scale,
                    cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_magnitude,
                    fw.sub_in.data(), fw.post_w.data());
        rmsnorm_f32_rows(fw.sub_in.data(), lw.input_norm.data(), fw.normed.data(), seq_q, H, cfg.rms_norm_eps);

        // ----------------------------------------------------------------
        // 3. Gated MLA Attention (Sparse IndexPool or Sliding Window)
        // ----------------------------------------------------------------
        const uint32_t nh = lw.num_heads;
        fw.q_lat.resize(static_cast<std::size_t>(seq_q) * q_rank);
        fw.q_resid.resize(static_cast<std::size_t>(seq_q) * q_rank);
        if (Status st = run_lin(adev, lw.wq_a, fw.normed.data(), fw.q_lat.data(), seq_q, q_rank, H); !st) return st;
        rmsnorm_f32_rows(fw.q_lat.data(), lw.q_a_norm.data(), fw.q_resid.data(), seq_q, q_rank, cfg.rms_norm_eps);

        fw.q_full.resize(static_cast<std::size_t>(seq_q) * nh * qk_d);
        if (Status st = run_lin(adev, lw.wq_b, fw.q_resid.data(), fw.q_full.data(), seq_q, nh * qk_d, q_rank); !st) return st;

        fw.kv_a.resize(static_cast<std::size_t>(seq_q) * kv_stride);
        if (Status st = run_lin(adev, lw.wkv_a, fw.normed.data(), fw.kv_a.data(), seq_q, kv_stride, H); !st) return st;

        fw.attn_gate.resize(static_cast<std::size_t>(seq_q) * nh * v_d);
        if (Status st = run_lin(adev, lw.w_attn_gate, fw.normed.data(), fw.attn_gate.data(), seq_q, nh * v_d, H); !st) return st;

        // Norm c_kv and apply interleaved RoPE to k_pe and q_pe; write compressed KV cache.
        for (uint32_t t = 0; t < seq_q; ++t) {
            const uint32_t pos = pos_offset + t;
            const float* src = fw.kv_a.data() + static_cast<std::size_t>(t) * kv_stride;
            float* dst = ls.kv_cache.data() + static_cast<std::size_t>(pos) * kv_stride;
            rmsnorm_f32_rows(src, lw.kv_a_norm.data(), dst, 1u, kv_rank, cfg.rms_norm_eps);
            std::memcpy(dst + kv_rank, src + kv_rank, rope_d * sizeof(float));
            apply_interleaved_rope_vec(dst + kv_rank, lw.rope_inv_freq, pos);

            for (uint32_t h = 0; h < nh; ++h) {
                float* qh = fw.q_full.data() + (static_cast<std::size_t>(t) * nh + h) * qk_d;
                apply_interleaved_rope_vec(qh + nope_d, lw.rope_inv_freq, pos);
            }
        }
        ls.kv_len = pos_offset + seq_q;

        // Absorb W_kb into q_nope: q_abs[t, h, r] = sum_j q_nope[t, h, j] * k_b[h, r, j] (parallelized over (t, h)).
        fw.q_abs.resize(static_cast<std::size_t>(seq_q) * nh * kv_rank);
        const std::size_t total_th = static_cast<std::size_t>(seq_q) * nh;
        par_for(total_th, 8u, [&](std::size_t th_b, std::size_t th_e) {
            for (std::size_t th = th_b; th < th_e; ++th) {
                const uint32_t h = static_cast<uint32_t>(th % nh);
                const float* qn = fw.q_full.data() + th * qk_d;
                const float* kb = lw.k_b_f32.data() + static_cast<std::size_t>(h) * kv_rank * nope_d;
                float* qa = fw.q_abs.data() + th * kv_rank;
                for (uint32_t r = 0; r < kv_rank; ++r) {
                    qa[r] = f32_dot_hy(qn, kb + static_cast<std::size_t>(r) * nope_d, nope_d);
                }
            }
        });

        // Optional Compressed Indexer (IndexPool) top-k selection on sparse layers.
        if (lw.has_indexer) {
            const uint32_t idx_nh = cfg.indexer_head_count;
            const uint32_t idx_hd = cfg.indexer_head_dim;
            const uint32_t idx_nope = idx_hd - rope_d;
            const uint32_t kpool = cfg.indexer_compress_ratio > 0u ? cfg.indexer_compress_ratio : 4u;
            const uint32_t topk = cfg.indexer_top_k;

            fw.iq.resize(static_cast<std::size_t>(seq_q) * idx_nh * idx_hd);
            if (Status st = run_lin(adev, lw.idx_wq_b, fw.q_resid.data(), fw.iq.data(),
                                    seq_q, idx_nh * idx_hd, q_rank); !st) return st;
            for (uint32_t t = 0; t < seq_q; ++t) {
                for (uint32_t h = 0; h < idx_nh; ++h) {
                    float* qh = fw.iq.data() + (static_cast<std::size_t>(t) * idx_nh + h) * idx_hd;
                    apply_interleaved_rope_vec(qh + idx_nope, lw.rope_inv_freq, pos_offset + t);
                }
            }

            fw.ik_raw.resize(static_cast<std::size_t>(seq_q) * idx_hd);
            fw.ik.resize(static_cast<std::size_t>(seq_q) * idx_hd);
            if (Status st = run_lin(adev, lw.idx_wk, fw.normed.data(), fw.ik_raw.data(),
                                    seq_q, idx_hd, H); !st) return st;
            rmsnorm_f32_rows(fw.ik_raw.data(), lw.idx_k_norm.data(), fw.ik.data(), seq_q, idx_hd, cfg.rms_norm_eps);

            // Feed token keys into rolling kpool groups; compress every complete group in FP32 (reused scratch).
            thread_local std::vector<float> grp_vals, grp_gates, grp_pooled;
            auto compress_group = [&](const float* grp_keys, uint32_t grp_start_pos, float* out_pooled) {
                const std::size_t ksz = static_cast<std::size_t>(kpool) * idx_hd;
                if (grp_vals.size() < ksz) { grp_vals.resize(ksz); grp_gates.resize(ksz); }
                if (grp_pooled.size() < idx_hd) grp_pooled.resize(idx_hd);
                for (uint32_t s = 0; s < kpool; ++s) {
                    const float* xk = grp_keys + static_cast<std::size_t>(s) * idx_hd;
                    float* vs = grp_vals.data() + static_cast<std::size_t>(s) * idx_hd;
                    float* gs = grp_gates.data() + static_cast<std::size_t>(s) * idx_hd;
                    const float* ape = lw.idx_kpool_ape.data() + static_cast<std::size_t>(s) * idx_hd;
                    for (uint32_t d = 0; d < idx_hd; ++d) {
                        const float* wv = lw.idx_kpool_value.data() + static_cast<std::size_t>(d) * idx_hd;
                        const float* wg = lw.idx_kpool_gate.data()  + static_cast<std::size_t>(d) * idx_hd;
                        double av = 0.0, ag = 0.0;
                        for (uint32_t j = 0; j < idx_hd; ++j) {
                            const double xj = static_cast<double>(xk[j]);
                            av += xj * static_cast<double>(wv[j]);
                            ag += xj * static_cast<double>(wg[j]);
                        }
                        vs[d] = static_cast<float>(av);
                        gs[d] = static_cast<float>(ag) + ape[d];
                    }
                }
                for (uint32_t d = 0; d < idx_hd; ++d) {
                    float mx = grp_gates[d];
                    for (uint32_t s = 1; s < kpool; ++s) mx = std::max(mx, grp_gates[static_cast<std::size_t>(s) * idx_hd + d]);
                    float denom = 0.0f;
                    float w[16];
                    for (uint32_t s = 0; s < kpool; ++s) {
                        w[s] = std::exp(grp_gates[static_cast<std::size_t>(s) * idx_hd + d] - mx);
                        denom += w[s];
                    }
                    const float inv = 1.0f / denom;
                    float acc = 0.0f;
                    for (uint32_t s = 0; s < kpool; ++s) {
                        acc += (w[s] * inv) * grp_vals[static_cast<std::size_t>(s) * idx_hd + d];
                    }
                    grp_pooled[d] = acc;
                }
                rmsnorm_f32_rows(grp_pooled.data(), lw.idx_kpool_norm.data(), out_pooled, 1u, idx_hd, cfg.rms_norm_eps);
                apply_interleaved_rope_vec(out_pooled + idx_nope, lw.rope_inv_freq, grp_start_pos);
            };

            for (uint32_t t = 0; t < seq_q; ++t) {
                if (ls.idx_tail_len == 0u) ls.idx_tail_start_pos = pos_offset + t;
                std::memcpy(ls.idx_tail_keys.data() + static_cast<std::size_t>(ls.idx_tail_len) * idx_hd,
                            fw.ik.data() + static_cast<std::size_t>(t) * idx_hd,
                            idx_hd * sizeof(float));
                ++ls.idx_tail_len;
                if (ls.idx_tail_len == kpool) {
                    float* dst_g = ls.idx_pool_cache.data() + static_cast<std::size_t>(ls.idx_groups) * idx_hd;
                    compress_group(ls.idx_tail_keys.data(), ls.idx_tail_start_pos, dst_g);
                    ++ls.idx_groups;
                    ls.idx_tail_len = 0u;
                }
            }

            fw.iw.resize(static_cast<std::size_t>(seq_q) * idx_nh);
            if (Status st = run_lin(adev, lw.idx_weights_proj, fw.normed.data(), fw.iw.data(),
                                    seq_q, idx_nh, H); !st) return st;
            const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_nh) * static_cast<float>(idx_hd));

            fw.selected_keys.resize(seq_q);
            const uint32_t prior_group_budget = (topk > kpool) ? ((topk - kpool) / kpool) : 0u;
            for (uint32_t t = 0; t < seq_q; ++t) {
                const uint32_t q_pos = pos_offset + t;
                const uint32_t own_group = q_pos / kpool;
                auto& sel = fw.selected_keys[t];
                sel.clear();
                if (own_group <= prior_group_budget) {
                    sel.resize(q_pos + 1u);
                    std::iota(sel.begin(), sel.end(), 0u);
                } else {
                    std::vector<std::pair<float, uint32_t>> gscores(own_group);
                    const float* iwt = fw.iw.data() + static_cast<std::size_t>(t) * idx_nh;
                    par_for(own_group, 32u, [&](std::size_t gb, std::size_t ge) {
                        for (std::size_t g = gb; g < ge; ++g) {
                            const float* kg = ls.idx_pool_cache.data() + g * idx_hd;
                            float total = 0.0f;
                            for (uint32_t h = 0; h < idx_nh; ++h) {
                                const float* qh = fw.iq.data() + (static_cast<std::size_t>(t) * idx_nh + h) * idx_hd;
                                const float dot = f32_dot_hy(qh, kg, idx_hd);
                                if (dot > 0.0f) total += (iwt[h] * w_scale) * dot;
                            }
                            gscores[g] = {total, static_cast<uint32_t>(g)};
                        }
                    });
                    std::partial_sort(gscores.begin(),
                                      gscores.begin() + static_cast<std::ptrdiff_t>(prior_group_budget),
                                      gscores.end(),
                                      [](const auto& a, const auto& b) {
                                          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                      });
                    sel.reserve(prior_group_budget * kpool + kpool);
                    for (uint32_t i = 0; i < prior_group_budget; ++i) {
                        const uint32_t g_base = gscores[i].second * kpool;
                        for (uint32_t s = 0; s < kpool; ++s) sel.push_back(g_base + s);
                    }
                    for (uint32_t p = own_group * kpool; p <= q_pos; ++p) sel.push_back(p);
                }
            }
        }

        // Compute absorbed MLA attention with learnable sinks + sigmoid output gate (parallel over (t, h)).
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(qk_d));
        fw.attn_ctx.resize(static_cast<std::size_t>(seq_q) * nh * v_d);
        const bool use_sel = lw.has_indexer;
        par_for(total_th, 8u, [&](std::size_t th_b, std::size_t th_e) {
            thread_local std::vector<float> ctx_lat;
            thread_local std::vector<float> scores_buf;
            if (ctx_lat.size() < kv_rank) ctx_lat.resize(kv_rank);

            for (std::size_t th = th_b; th < th_e; ++th) {
                const uint32_t t = static_cast<uint32_t>(th / nh);
                const uint32_t h = static_cast<uint32_t>(th % nh);
                const uint32_t q_pos = pos_offset + t;
                uint32_t k_start = 0u;
                const uint32_t k_end = q_pos + 1u;
                if (!use_sel && lw.window > 0u && k_end > lw.window) k_start = k_end - lw.window;
                const uint32_t n_keys = use_sel
                    ? static_cast<uint32_t>(fw.selected_keys[t].size())
                    : (k_end - k_start);
                if (scores_buf.size() < n_keys) scores_buf.resize(n_keys);

                const float* qa = fw.q_abs.data() + th * kv_rank;
                const float* qpe = fw.q_full.data() + th * qk_d + nope_d;
                const float sink = (h < lw.attn_sinks.size()) ? lw.attn_sinks[h] : -std::numeric_limits<float>::infinity();
                float max_s = sink;

                for (uint32_t ki = 0; ki < n_keys; ++ki) {
                    const uint32_t kp = use_sel ? fw.selected_keys[t][ki] : (k_start + ki);
                    const float* kv_p = ls.kv_cache.data() + static_cast<std::size_t>(kp) * kv_stride;
                    const float s = (f32_dot_hy(qa, kv_p, kv_rank) + f32_dot_hy(qpe, kv_p + kv_rank, rope_d)) * attn_scale;
                    scores_buf[ki] = s;
                    if (s > max_s) max_s = s;
                }

                float denom = (h < lw.attn_sinks.size()) ? std::exp(sink - max_s) : 0.0f;
                for (uint32_t ki = 0; ki < n_keys; ++ki) {
                    const float e = std::exp(scores_buf[ki] - max_s);
                    scores_buf[ki] = e;
                    denom += e;
                }
                const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

                std::fill_n(ctx_lat.data(), kv_rank, 0.0f);
                for (uint32_t ki = 0; ki < n_keys; ++ki) {
                    const float p = scores_buf[ki] * inv_denom;
                    const uint32_t kp = use_sel ? fw.selected_keys[t][ki] : (k_start + ki);
                    const float* kv_p = ls.kv_cache.data() + static_cast<std::size_t>(kp) * kv_stride;
                    for (uint32_t r = 0; r < kv_rank; ++r) ctx_lat[r] += p * kv_p[r];
                }

                const float* vb = lw.v_b_f32.data() + static_cast<std::size_t>(h) * v_d * kv_rank;
                const float* gt = fw.attn_gate.data() + th * v_d;
                float* out_h = fw.attn_ctx.data() + th * v_d;
                for (uint32_t d = 0; d < v_d; ++d) {
                    out_h[d] = f32_dot_hy(ctx_lat.data(), vb + static_cast<std::size_t>(d) * kv_rank, kv_rank) * sigmoid_f32(gt[d]);
                }
            }
        });

        // o_proj + sandwich post_proj_norm + iHC post-residual add
        if (Status st = run_lin(adev, lw.wo, fw.attn_ctx.data(), fw.sub_out.data(), seq_q, H, nh * v_d); !st) return st;
        rmsnorm_f32_rows(fw.sub_out.data(), lw.post_attn_norm.data(), fw.sub_out_norm.data(), seq_q, H, cfg.rms_norm_eps);
        hy4_ihc_post_add(fw.h_streams.data(), fw.sub_out_norm.data(), fw.post_w.data(), seq_q, HC, H);

        // ----------------------------------------------------------------
        // 4. FFN iHC pre-mix + post_attention_layernorm
        // ----------------------------------------------------------------
        hy4_ihc_pre(fw.h_streams.data(), seq_q, HC, H,
                    lw.ffn_hc_fn, lw.ffn_hc_base, lw.ffn_hc_scale,
                    cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_magnitude,
                    fw.sub_in.data(), fw.post_w.data());
        rmsnorm_f32_rows(fw.sub_in.data(), lw.ffn_norm.data(), fw.normed.data(), seq_q, H, cfg.rms_norm_eps);

        // ----------------------------------------------------------------
        // 5. Dense FFN (layer 0) or LatentMoE (layers 1..L-1) + sandwich norm
        // ----------------------------------------------------------------
        if (!lw.is_moe) {
            const uint32_t ff = cfg.layer_dense_ffn(l);
            fw.gate_b.resize(static_cast<std::size_t>(seq_q) * ff);
            fw.up_b.resize(static_cast<std::size_t>(seq_q) * ff);
            if (Status st = run_lin(fdev, lw.w_gate, fw.normed.data(), fw.gate_b.data(), seq_q, ff, H); !st) return st;
            if (Status st = run_lin(fdev, lw.w_up,   fw.normed.data(), fw.up_b.data(),   seq_q, ff, H); !st) return st;
            apply_clamped_swiglu(fw.gate_b.data(), fw.up_b.data(), static_cast<uint32_t>(fw.gate_b.size()), 0.0f);
            if (Status st = run_lin(fdev, lw.w_down, fw.gate_b.data(), fw.sub_out.data(), seq_q, H, ff); !st) return st;
        } else {
            const uint32_t E = cfg.num_experts;
            const uint32_t K_top = cfg.num_experts_per_tok;
            const uint32_t lat_d = (cfg.moe_latent_size > 0u) ? cfg.moe_latent_size : H;
            const uint32_t moe_ff = cfg.layer_moe_ffn(l);
            const float sw_lim = cfg.swiglu_limit;

            const float* exp_in_ptr = fw.normed.data();
            if (cfg.moe_latent_size > 0u) {
                fw.routed_in.resize(static_cast<std::size_t>(seq_q) * lat_d);
                if (Status st = run_lin(fdev, lw.moe_latent_down, fw.normed.data(), fw.routed_in.data(),
                                        seq_q, lat_d, H); !st) return st;
                exp_in_ptr = fw.routed_in.data();
            }

            fw.exp_out.assign(static_cast<std::size_t>(seq_q) * lat_d, 0.0f);
            fw.e_gate.resize(moe_ff);
            fw.e_up.resize(moe_ff);
            fw.e_down.resize(lat_d);
            fw.r_scores.resize(E);
            fw.r_probs.resize(E);

            for (uint32_t t = 0; t < seq_q; ++t) {
                const float* xt = fw.normed.data() + static_cast<std::size_t>(t) * H;
                par_for(E, 32u, [&](std::size_t eb, std::size_t ee) {
                    for (std::size_t e = eb; e < ee; ++e) {
                        const float* rw = lw.moe_router_f32.data() + e * H;
                        double dot = 0.0;
                        for (uint32_t d = 0; d < H; ++d) dot += static_cast<double>(xt[d]) * static_cast<double>(rw[d]);
                        const float prob = cfg.expert_gating_sigmoid ? sigmoid_f32(static_cast<float>(dot)) : static_cast<float>(dot);
                        fw.r_probs[e] = prob;
                        const float bias = (e < lw.moe_router_bias.size()) ? lw.moe_router_bias[e] : 0.0f;
                        fw.r_scores[e] = {prob + bias, static_cast<uint32_t>(e)};
                    }
                });
                std::partial_sort(fw.r_scores.begin(), fw.r_scores.begin() + static_cast<std::ptrdiff_t>(K_top),
                                  fw.r_scores.end(),
                                  [](const auto& a, const auto& b) {
                                      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                  });

                float w_sum = 0.0f;
                for (uint32_t k = 0; k < K_top; ++k) w_sum += fw.r_probs[fw.r_scores[k].second];
                const float norm_inv = cfg.norm_topk_prob ? (1.0f / (w_sum + 1e-20f)) : 1.0f;

                const float* xin = exp_in_ptr + static_cast<std::size_t>(t) * lat_d;
                float* xout = fw.exp_out.data() + static_cast<std::size_t>(t) * lat_d;

                for (uint32_t k = 0; k < K_top; ++k) {
                    const uint32_t eid = fw.r_scores[k].second;
                    const float w_tok = fw.r_probs[eid] * norm_inv * cfg.expert_weights_scale;
                    if (lw.host_stacked_exps) {
                        const auto* gp = static_cast<const uint8_t*>(lw.host_gate_ptr) + eid * lw.host_gate_eb;
                        const auto* up = static_cast<const uint8_t*>(lw.host_up_ptr)   + eid * lw.host_up_eb;
                        const auto* dp = static_cast<const uint8_t*>(lw.host_down_ptr) + eid * lw.host_down_eb;
                        run_hy_linear_host_slice(pool, lw.host_gate_dtype, gp, lw.host_gate_scale, xin, fw.e_gate.data(), 1u, moe_ff, lat_d);
                        run_hy_linear_host_slice(pool, lw.host_up_dtype,   up, lw.host_up_scale,   xin, fw.e_up.data(),   1u, moe_ff, lat_d);
                        apply_clamped_swiglu(fw.e_gate.data(), fw.e_up.data(), moe_ff, sw_lim);
                        run_hy_linear_host_slice(pool, lw.host_down_dtype, dp, lw.host_down_scale, fw.e_gate.data(), fw.e_down.data(), 1u, lat_d, moe_ff);
                    } else {
                        if (Status st = run_lin(fdev, lw.gate_exps[eid], xin, fw.e_gate.data(), 1u, moe_ff, lat_d); !st) return st;
                        if (Status st = run_lin(fdev, lw.up_exps[eid],   xin, fw.e_up.data(),   1u, moe_ff, lat_d); !st) return st;
                        apply_clamped_swiglu(fw.e_gate.data(), fw.e_up.data(), moe_ff, sw_lim);
                        if (Status st = run_lin(fdev, lw.down_exps[eid], fw.e_gate.data(), fw.e_down.data(), 1u, lat_d, moe_ff); !st) return st;
                    }
                    for (uint32_t d = 0; d < lat_d; ++d) xout[d] += w_tok * fw.e_down[d];
                }
            }

            if (cfg.moe_latent_size > 0u) {
                if (Status st = run_lin(fdev, lw.moe_latent_up, fw.exp_out.data(), fw.sub_out.data(),
                                        seq_q, H, lat_d); !st) return st;
            } else {
                std::memcpy(fw.sub_out.data(), fw.exp_out.data(), fw.sub_out.size() * sizeof(float));
            }

            if (cfg.shared_expert_intermediate_size > 0u && lw.shexp_gate.buf) {
                const uint32_t sh_ff = cfg.shared_expert_intermediate_size;
                fw.sh_g.resize(static_cast<std::size_t>(seq_q) * sh_ff);
                fw.sh_u.resize(static_cast<std::size_t>(seq_q) * sh_ff);
                fw.sh_o.resize(static_cast<std::size_t>(seq_q) * H);
                if (Status st = run_lin(fdev, lw.shexp_gate, fw.normed.data(), fw.sh_g.data(), seq_q, sh_ff, H); !st) return st;
                if (Status st = run_lin(fdev, lw.shexp_up,   fw.normed.data(), fw.sh_u.data(), seq_q, sh_ff, H); !st) return st;
                apply_clamped_swiglu(fw.sh_g.data(), fw.sh_u.data(), static_cast<uint32_t>(fw.sh_g.size()), 0.0f);
                if (Status st = run_lin(fdev, lw.shexp_down, fw.sh_g.data(), fw.sh_o.data(), seq_q, H, sh_ff); !st) return st;
                for (std::size_t i = 0; i < fw.sub_out.size(); ++i) fw.sub_out[i] += fw.sh_o[i];
            }
        }

        // Sandwich FFN post-norm + iHC post-residual add
        rmsnorm_f32_rows(fw.sub_out.data(), lw.ffn_post_norm.data(), fw.sub_out_norm.data(), seq_q, H, cfg.rms_norm_eps);
        hy4_ihc_post_add(fw.h_streams.data(), fw.sub_out_norm.data(), fw.post_w.data(), seq_q, HC, H);
    }

    // ----------------------------------------------------------------
    // 6. Final HC Head collapse -> upload to lm_head_device for output_norm + lm_head
    // ----------------------------------------------------------------
    fw.final_h.resize(static_cast<std::size_t>(seq_q) * H);
    hy4_ihc_head(fw.h_streams.data(), seq_q, HC, H,
                 hy4_.hc_head_fn, hy4_.hc_head_base, hy4_.hc_head_scale,
                 cfg.rms_norm_eps, cfg.hc_eps, fw.final_h.data());

    Device* out_dev = plan_.lm_head_device ? plan_.lm_head_device : cur_dev;
    auto out_buf_or = out_dev->allocate(fw.final_h.size() * sizeof(float), MemDomain::DeviceLocal);
    if (!out_buf_or) return out_buf_or.status();
    if (Status st = out_dev->copy_to_device(**out_buf_or, 0, fw.final_h.data(), fw.final_h.size() * sizeof(float)); !st) {
        return st;
    }

    kv_cache_.advance(seq_q);
    return std::make_pair(out_dev, std::move(*out_buf_or));
}

} // namespace si
