#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "smoothinfer/quant.h"
#include <cstdint>
#include <cstring>
#include <string>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "core/thread_pool.h"
#include "smoothinfer/hal.h"

namespace si::cpu {

enum class SimdLevel : uint32_t {
    Scalar = 0,
    Avx2Fma,
    Avx512F,
};

struct CpuFeatures {
    SimdLevel simd = SimdLevel::Scalar;
    bool has_avx2 = false;
    bool has_fma = false;
    bool has_avx512f = false;
    bool has_avx512_bf16 = false;
    bool has_avx512_vnni = false;
    bool has_avx_vnni = false;
    std::string arch_name;
    std::string flags_summary;
};

CpuFeatures detect_cpu_features();

void gemm_f32(ThreadPool& pool, SimdLevel simd,
              const float* a, const float* b, float* c, const GemmParams& p);

void rmsnorm_f32(ThreadPool& pool, SimdLevel simd,
                 const float* x, const float* w, float* y, const RmsNormParams& p);

void add_rmsnorm_f32(ThreadPool& pool, SimdLevel simd,
                     const float* a, const float* b, const float* w,
                     float* h_out, float* y, const RmsNormParams& p);

void rope_f32(ThreadPool& pool, SimdLevel simd,
              const float* x, float* y, const RopeParams& p);

void silu_mul_f32(ThreadPool& pool, SimdLevel simd,
                  const float* gate, const float* up, float* y, const SiluMulParams& p);

void softmax_f32(ThreadPool& pool, SimdLevel simd,
                 const float* x, float* y, const SoftmaxParams& p);

void attention_f32(ThreadPool& pool, SimdLevel simd,
                   const float* q, const void* k, const void* v, float* out,
                   const AttentionParams& p);

void qk_norm_rope_f32(ThreadPool& pool, SimdLevel simd,
                      float* q, float* k, const float* q_norm_w, const float* k_norm_w,
                      const QkNormRopeParams& p);

void add_f32(ThreadPool& pool, SimdLevel simd,
             const float* a, const float* b, float* y, const AddParams& p);

Status moe_fused_ffn_cpu(ThreadPool& pool,
                         const Buffer& x, const Buffer& router_logits,
                         const Buffer& gate_exps, const Buffer& up_exps,
                         const Buffer& down_exps, Buffer& out,
                         const MoeFusedParams& p,
                         const Buffer* shexp_gate,
                         const Buffer* shexp_up,
                         const Buffer* shexp_down,
                         const Buffer* shexp_gate_inp,
                         const Buffer* router_bias);

void invalidate_gemm_a_preq_cache() noexcept;

void gemm_quant_f32(ThreadPool& pool, const CpuFeatures& features,
                    const float* a, const void* b, float* c, const GemmParams& p,
                    const QsPolicy& qs_policy = {});

bool gemm_fused_gate_up_silu_f32(ThreadPool& pool, const CpuFeatures& features,
                                 const float* x, const void* w_gate, const void* w_up, float* act,
                                 uint32_t M, uint32_t FF, uint32_t H,
                                 DType gate_dt, DType up_dt, bool gelu,
                                 const QsPolicy& qs_policy = {});

bool gemm_fused_qkv_f32(ThreadPool& pool, const CpuFeatures& features,
                        const float* x, const void* wq, const void* wk, const void* wv,
                        float* q, float* k, float* v,
                        uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                        DType q_dt, DType k_dt, DType v_dt,
                        const QsPolicy& qs_policy = {});

void embedding_f32(ThreadPool& pool,
                   const void* table, const int32_t* token_ids, float* out,
                   const EmbeddingParams& p);

void scale_add_f32(ThreadPool& pool,
                   const float* x, float* y, const ScaleAddParams& p);

void bias_add_f32(ThreadPool& pool,
                  const float* bias, float* y, const BiasAddParams& p);

void hc_norm_f32(ThreadPool& pool, SimdLevel simd,
                 const float* h, const float* w, float* n_out, const HcParams& p);

void hc_mix_f32(ThreadPool& pool, SimdLevel simd,
                const float* n_in, const float* gate, float* x_out, const HcParams& p);

void hc_write_f32(ThreadPool& pool, SimdLevel simd,
                  const float* y, const float* inj, float* h, const HcParams& p);

bool hc_read_fused_f32(ThreadPool& pool, const CpuFeatures& features,
                       float* h, const float* prev_y, const float* prev_inj,
                       const float* w_norm, const void* w_down_inj, const void* w_up,
                       float* x_out, float* inj_out, const HcParams& p);

void sigmoid_mul_f32(ThreadPool& pool, SimdLevel simd,
                     const float* gate, float* y, const SigmoidMulParams& p);

// Fast polynomial exp/SiLU/sigmoid (<1e-6 rel err, zero subnormals, zero libm calls) for hot 4-wide MoE/HC loops.
inline float fast_exp_f32(float x) noexcept {
    x = std::max(-87.33654475f, std::min(x, 88.37626266f));
    const int32_t k = static_cast<int32_t>(std::nearbyint(x * 1.44269504088896341f));
    const float kf = static_cast<float>(k);
    float r = x - kf * 0.693359375f;
    r -= kf * -2.12194440e-4f;
    float p = 1.9875691500e-4f * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * (r * r) + (r + 1.0f);
    const uint32_t bits = static_cast<uint32_t>(k + 127) << 23u;
    float pow2k;
    std::memcpy(&pow2k, &bits, sizeof(float));
    return p * pow2k;
}

#if defined(__x86_64__) || defined(_M_X64)
inline __m128 fast_exp_sse2(__m128 x) noexcept {
    x = _mm_max_ps(_mm_set1_ps(-87.33654475f), _mm_min_ps(x, _mm_set1_ps(88.37626266f)));
    const __m128i ki = _mm_cvtps_epi32(_mm_mul_ps(x, _mm_set1_ps(1.44269504088896341f)));
    const __m128 kf  = _mm_cvtepi32_ps(ki);
    __m128 r = _mm_sub_ps(x, _mm_mul_ps(kf, _mm_set1_ps(0.693359375f)));
    r = _mm_sub_ps(r, _mm_mul_ps(kf, _mm_set1_ps(-2.12194440e-4f)));
    __m128 p = _mm_add_ps(_mm_mul_ps(r, _mm_set1_ps(1.9875691500e-4f)), _mm_set1_ps(1.3981999507e-3f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(8.3334519073e-3f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(4.1665795894e-2f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.6666665459e-1f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(5.0000001201e-1f));
    p = _mm_add_ps(_mm_mul_ps(p, _mm_mul_ps(r, r)), _mm_add_ps(r, _mm_set1_ps(1.0f)));
    const __m128i pow2k = _mm_slli_epi32(_mm_add_epi32(ki, _mm_set1_epi32(127)), 23);
    return _mm_mul_ps(p, _mm_castsi128_ps(pow2k));
}

inline void fast_silu_mul_x4(const float* g, const float* u, float* dst, bool gelu) noexcept {
    const __m128 gv  = _mm_loadu_ps(g);
    const __m128 uv  = _mm_loadu_ps(u);
    const __m128 one = _mm_set1_ps(1.0f);
    __m128 z;
    if (gelu) {
        const __m128 gc = _mm_max_ps(_mm_set1_ps(-20.0f), _mm_min_ps(gv, _mm_set1_ps(20.0f)));
        z = _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(-1.5957691216057308f), gc),
                       _mm_add_ps(_mm_mul_ps(_mm_set1_ps(0.044715f), _mm_mul_ps(gc, gc)), one));
    } else {
        z = _mm_sub_ps(_mm_setzero_ps(), gv);
    }
    const __m128 sig = _mm_div_ps(gv, _mm_add_ps(one, fast_exp_sse2(z)));
    _mm_storeu_ps(dst, _mm_mul_ps(sig, uv));
}

inline void fast_sigmoid_x4(const float* g, float* dst) noexcept {
    const __m128 one = _mm_set1_ps(1.0f);
    const __m128 gv  = _mm_loadu_ps(g);
    _mm_storeu_ps(dst, _mm_div_ps(one, _mm_add_ps(one, fast_exp_sse2(_mm_sub_ps(_mm_setzero_ps(), gv)))));
}
#else
inline void fast_silu_mul_x4(const float* g, const float* u, float* dst, bool gelu) noexcept {
    for (int i = 0; i < 4; ++i) {
        const float gv = g[i];
        const float z = gelu
            ? (-1.5957691216057308f * std::max(-20.0f, std::min(gv, 20.0f)) *
               (1.0f + 0.044715f * std::max(-20.0f, std::min(gv, 20.0f)) * std::max(-20.0f, std::min(gv, 20.0f))))
            : -gv;
        dst[i] = (gv / (1.0f + fast_exp_f32(z))) * u[i];
    }
}

inline void fast_sigmoid_x4(const float* g, float* dst) noexcept {
    for (int i = 0; i < 4; ++i) dst[i] = 1.0f / (1.0f + fast_exp_f32(-g[i]));
}
#endif

float dot_f32(SimdLevel simd, const float* a, const float* b, uint32_t n) noexcept;
float exp_sum_sub_inplace(SimdLevel simd, float* s, uint32_t n, float max_s) noexcept;

inline float activate_gate_mul(float g, float u, bool gelu) noexcept {
    const float a = gelu
        ? (0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))))
        : (g / (1.0f + std::exp(-g)));
    return a * u;
}


#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx512f,fma")))
inline void axpy_f32_avx512(float* __restrict dst, const float* __restrict src,
                                   float w, uint32_t n) noexcept {
    const __m512 vw = _mm512_set1_ps(w);
    uint32_t d = 0;
    for (; d + 32 <= n; d += 32) {
        _mm512_storeu_ps(dst + d,      _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + d),      _mm512_loadu_ps(dst + d)));
        _mm512_storeu_ps(dst + d + 16, _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + d + 16), _mm512_loadu_ps(dst + d + 16)));
    }
    for (; d + 16 <= n; d += 16) {
        _mm512_storeu_ps(dst + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + d), _mm512_loadu_ps(dst + d)));
    }
    for (; d < n; ++d) dst[d] += w * src[d];
}


__attribute__((target("avx2,fma")))
inline void axpy_f32_avx2(float* __restrict y, const float* __restrict x, float a, uint32_t n) noexcept {
    const __m256 va = _mm256_set1_ps(a);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
}

#endif

inline bool cpu_nvfp4_hi_prec_enabled() noexcept {
    static const bool en = []() -> bool {
        const char* v = std::getenv("SI_CPU_NVFP4_HI_PREC");
        if (!v || !v[0]) return true; // Default ON: fused 15-bit dual-plane W4A15_I8 (reuses NVFP4 weights in regs!)
        return v[0] != '0';
    }();
    return en;
}

inline void quantize_row_q8_1_dual_15bit(const float* src, BlockQ8_1* dst_hi,
                                         BlockQ8_1* dst_lo, uint32_t k) noexcept {
    const uint32_t nb = k >> 5u;
    for (uint32_t b = 0u; b < nb; ++b) {
        const float* x = src + static_cast<std::size_t>(b) * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float ax = std::fabs(x[i]);
            if (ax > amax) amax = ax;
        }
        BlockQ8_1& bh = dst_hi[b];
        BlockQ8_1& bl = dst_lo[b];
        if (amax == 0.0f) {
            bh.d = 0.0f; bh.s = 0.0f; bh.sum_q0 = 0; bh.sum_q1 = 0;
            bl.d = 0.0f; bl.s = 0.0f; bl.sum_q0 = 0; bl.sum_q1 = 0;
            std::memset(bh.qs, 0, 32u);
            std::memset(bl.qs, 0, 32u);
            continue;
        }
        const float d_hi = amax * (1.0f / 127.0f);
        const float inv_hi = 127.0f / amax;
        const float d_lo = d_hi * (1.0f / 128.0f);
        const float inv_lo = 128.0f / d_hi;
        int32_t sh0 = 0, sh1 = 0, sl0 = 0, sl1 = 0;
        for (int i = 0; i < 16; ++i) {
            int qh = static_cast<int>(std::lrintf(x[i] * inv_hi));
            if (qh > 127) qh = 127; else if (qh < -127) qh = -127;
            const float rem = x[i] - static_cast<float>(qh) * d_hi;
            int ql = static_cast<int>(std::lrintf(rem * inv_lo));
            if (ql > 127) ql = 127; else if (ql < -127) ql = -127;
            bh.qs[i] = static_cast<int8_t>(qh);
            bl.qs[i] = static_cast<int8_t>(ql);
            sh0 += qh; sl0 += ql;
        }
        for (int i = 16; i < 32; ++i) {
            int qh = static_cast<int>(std::lrintf(x[i] * inv_hi));
            if (qh > 127) qh = 127; else if (qh < -127) qh = -127;
            const float rem = x[i] - static_cast<float>(qh) * d_hi;
            int ql = static_cast<int>(std::lrintf(rem * inv_lo));
            if (ql > 127) ql = 127; else if (ql < -127) ql = -127;
            bh.qs[i] = static_cast<int8_t>(qh);
            bl.qs[i] = static_cast<int8_t>(ql);
            sh1 += qh; sl1 += ql;
        }
        bh.d = d_hi; bh.sum_q0 = sh0; bh.sum_q1 = sh1; bh.s = d_hi * static_cast<float>(sh0 + sh1);
        bl.d = d_lo; bl.sum_q0 = sl0; bl.sum_q1 = sl1; bl.s = d_lo * static_cast<float>(sl0 + sl1);
    }
}

} // namespace si::cpu
