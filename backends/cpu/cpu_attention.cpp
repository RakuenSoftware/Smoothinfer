#include "cpu/cpu_kernels.h"
#include "runtime/kv_quant.h"
#include "smoothinfer/quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SI_X86_64 1
#else
#define SI_X86_64 0
#endif

namespace si::cpu {


#if SI_X86_64
__attribute__((target("avx512f,fma")))
static inline float attention_scores_f32_avx512(const float* __restrict q,
                                                const uint8_t* __restrict k_bytes,
                                                std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                                float scale, float softcap, float* __restrict scores) noexcept {
    float max_s = -std::numeric_limits<float>::infinity();
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    uint32_t tk = min_kv;
    if (softcap <= 0.0f && (hd & 15u) == 0u) {
        for (; tk + 4 <= max_kv; tk += 4) {
            const float* k0 = reinterpret_cast<const float*>(kp);
            const float* k1 = reinterpret_cast<const float*>(kp + tok_step);
            const float* k2 = reinterpret_cast<const float*>(kp + tok_step * 2);
            const float* k3 = reinterpret_cast<const float*>(kp + tok_step * 3);
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (uint32_t d = 0; d < hd; d += 16) {
                const __m512 qv = _mm512_loadu_ps(q + d);
                a0 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k0 + d), a0);
                a1 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k1 + d), a1);
                a2 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k2 + d), a2);
                a3 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k3 + d), a3);
            }
            const float s0 = _mm512_reduce_add_ps(a0) * scale;
            const float s1 = _mm512_reduce_add_ps(a1) * scale;
            const float s2 = _mm512_reduce_add_ps(a2) * scale;
            const float s3 = _mm512_reduce_add_ps(a3) * scale;
            scores[tk + 0] = s0; scores[tk + 1] = s1;
            scores[tk + 2] = s2; scores[tk + 3] = s3;
            max_s = std::max(max_s, std::max(std::max(s0, s1), std::max(s2, s3)));
            kp += tok_step * 4;
        }
    }
    for (; tk < max_kv; ++tk) {
        const float* k0 = reinterpret_cast<const float*>(kp);
        __m512 a0 = _mm512_setzero_ps();
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d), _mm512_loadu_ps(k0 + d), a0);
        }
        float sum = _mm512_reduce_add_ps(a0);
        for (; d < hd; ++d) sum += q[d] * k0[d];
        float sc = sum * scale;
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx512f,fma")))
static inline void attention_accum_v_f32_avx512(float* __restrict o_vec,
                                                const float* __restrict scores, float inv,
                                                const uint8_t* __restrict v_bytes,
                                                std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    if (hd == 128u) {
        __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps(), o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
        __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps(), o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
        for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
            const __m512 vw = _mm512_set1_ps(scores[tk] * inv);
            const float* vf = reinterpret_cast<const float*>(vp);
            o0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +   0), o0);
            o1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +  16), o1);
            o2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +  32), o2);
            o3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +  48), o3);
            o4 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +  64), o4);
            o5 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +  80), o5);
            o6 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf +  96), o6);
            o7 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vf + 112), o7);
            vp += tok_step;
        }
        _mm512_storeu_ps(o_vec +   0, o0); _mm512_storeu_ps(o_vec +  16, o1);
        _mm512_storeu_ps(o_vec +  32, o2); _mm512_storeu_ps(o_vec +  48, o3);
        _mm512_storeu_ps(o_vec +  64, o4); _mm512_storeu_ps(o_vec +  80, o5);
        _mm512_storeu_ps(o_vec +  96, o6); _mm512_storeu_ps(o_vec + 112, o7);
        return;
    }
    std::fill_n(o_vec, hd, 0.0f);
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        axpy_f32_avx512(o_vec, reinterpret_cast<const float*>(vp), scores[tk] * inv, hd);
        vp += tok_step;
    }
}

__attribute__((target("avx512f,fma,f16c")))
static inline float attention_scores_f16_avx512(const float* __restrict q,
                                                const uint8_t* __restrict k_bytes,
                                                std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                                float scale, float softcap, float* __restrict scores) noexcept {
    float max_s = -std::numeric_limits<float>::infinity();
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    uint32_t tk = min_kv;
    if (softcap <= 0.0f && (hd & 15u) == 0u) {
        for (; tk + 4 <= max_kv; tk += 4) {
            const uint16_t* k0 = reinterpret_cast<const uint16_t*>(kp);
            const uint16_t* k1 = reinterpret_cast<const uint16_t*>(kp + tok_step);
            const uint16_t* k2 = reinterpret_cast<const uint16_t*>(kp + tok_step * 2);
            const uint16_t* k3 = reinterpret_cast<const uint16_t*>(kp + tok_step * 3);
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (uint32_t d = 0; d < hd; d += 16) {
                const __m512 qv = _mm512_loadu_ps(q + d);
                a0 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k0 + d))), a0);
                a1 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k1 + d))), a1);
                a2 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k2 + d))), a2);
                a3 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k3 + d))), a3);
            }
            const float s0 = _mm512_reduce_add_ps(a0) * scale;
            const float s1 = _mm512_reduce_add_ps(a1) * scale;
            const float s2 = _mm512_reduce_add_ps(a2) * scale;
            const float s3 = _mm512_reduce_add_ps(a3) * scale;
            scores[tk + 0] = s0; scores[tk + 1] = s1;
            scores[tk + 2] = s2; scores[tk + 3] = s3;
            max_s = std::max(max_s, std::max(std::max(s0, s1), std::max(s2, s3)));
            kp += tok_step * 4;
        }
    }
    for (; tk < max_kv; ++tk) {
        const uint16_t* k0 = reinterpret_cast<const uint16_t*>(kp);
        __m512 a0 = _mm512_setzero_ps();
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d),
                                 _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k0 + d))), a0);
        }
        float sum = _mm512_reduce_add_ps(a0);
        for (; d < hd; ++d) sum += q[d] * _cvtsh_ss(k0[d]);
        float sc = sum * scale;
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx512f,fma,f16c")))
static inline void attention_accum_v_f16_avx512(float* __restrict o_vec,
                                                const float* __restrict scores, float inv,
                                                const uint8_t* __restrict v_bytes,
                                                std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    if (hd == 128u) {
        __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps(), o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
        __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps(), o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
        for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
            const __m512 vw = _mm512_set1_ps(scores[tk] * inv);
            const auto* vh = reinterpret_cast<const uint16_t*>(vp);
            o0 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +   0))), o0);
            o1 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +  16))), o1);
            o2 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +  32))), o2);
            o3 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +  48))), o3);
            o4 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +  64))), o4);
            o5 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +  80))), o5);
            o6 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh +  96))), o6);
            o7 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh + 112))), o7);
            vp += tok_step;
        }
        _mm512_storeu_ps(o_vec +   0, o0); _mm512_storeu_ps(o_vec +  16, o1);
        _mm512_storeu_ps(o_vec +  32, o2); _mm512_storeu_ps(o_vec +  48, o3);
        _mm512_storeu_ps(o_vec +  64, o4); _mm512_storeu_ps(o_vec +  80, o5);
        _mm512_storeu_ps(o_vec +  96, o6); _mm512_storeu_ps(o_vec + 112, o7);
        return;
    }
    std::fill_n(o_vec, hd, 0.0f);
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        const float w = scores[tk] * inv;
        const __m512 vw = _mm512_set1_ps(w);
        const auto* vh = reinterpret_cast<const uint16_t*>(vp);
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            const __m512 fv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh + d)));
            _mm512_storeu_ps(o_vec + d, _mm512_fmadd_ps(vw, fv, _mm512_loadu_ps(o_vec + d)));
        }
        for (; d < hd; ++d) o_vec[d] += w * _cvtsh_ss(vh[d]);
        vp += tok_step;
    }
}


static inline float cpu_kv_fp8_e4m3_pos_to_f32(uint8_t u) noexcept;
static inline float cpu_kv_fp8_e4m3_signed_to_f32(uint8_t u) noexcept {
    const float v = cpu_kv_fp8_e4m3_pos_to_f32(static_cast<uint8_t>(u & 0x7Fu));
    return (u & 0x80u) ? -v : v;
}
static inline float cpu_kv_fp8_e4m3_pos_to_f32(uint8_t u) noexcept {
    const uint32_t v = u & 0x7Fu;
    const uint32_t e = (v >> 3u) & 0x0Fu;
    const uint32_t m = v & 0x07u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    const uint32_t bits = ((e + 120u) << 23u) | (m << 20u);
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
static inline float attention_scores_nvfp4_avx512(const float* __restrict q,
                                                  const uint8_t* __restrict k_bytes,
                                                  std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                  uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                                  float scale, float softcap, float* __restrict scores) noexcept {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const __m512 lut = _mm512_loadu_ps(kLut);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const uint32_t n_blks = hd >> 4u;
    const uint32_t sc_bytes = ((n_blks + 3u) >> 2u) * 4u;
    float max_s = -std::numeric_limits<float>::infinity();
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float h_scale = 0.0f;
        std::memcpy(&h_scale, kp, sizeof(float));
        const uint8_t* sc_p = kp + 4u;
        const uint8_t* qs_p = kp + 4u + sc_bytes;
        __m512 acc = _mm512_setzero_ps();
        for (uint32_t b = 0; b < n_blks; ++b) {
            const __m512 vsc = _mm512_set1_ps(cpu_kv_fp8_e4m3_pos_to_f32(sc_p[b]));
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs_p + b * 8u));
            const __m128i nib16 = _mm_unpacklo_epi8(_mm_and_si128(raw8, m_lo),
                                                    _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo));
            const __m512 kv = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib16), lut), vsc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(q + b * 16u), kv, acc);
        }
        float sc = _mm512_reduce_add_ps(acc) * (h_scale * scale);
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
static inline void attention_accum_v_nvfp4_avx512(float* __restrict o_vec,
                                                  const float* __restrict scores, float inv,
                                                  const uint8_t* __restrict v_bytes,
                                                  std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                  uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const __m512 lut = _mm512_loadu_ps(kLut);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const uint32_t n_blks = hd >> 4u;
    const uint32_t sc_bytes = ((n_blks + 3u) >> 2u) * 4u;
    std::fill_n(o_vec, hd, 0.0f);
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float h_scale = 0.0f;
        std::memcpy(&h_scale, vp, sizeof(float));
        const float w_base = scores[tk] * inv * h_scale;
        const uint8_t* sc_p = vp + 4u;
        const uint8_t* qs_p = vp + 4u + sc_bytes;
        for (uint32_t b = 0; b < n_blks; ++b) {
            const __m512 vw = _mm512_set1_ps(w_base * cpu_kv_fp8_e4m3_pos_to_f32(sc_p[b]));
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs_p + b * 8u));
            const __m128i nib16 = _mm_unpacklo_epi8(_mm_and_si128(raw8, m_lo),
                                                    _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo));
            const __m512 vv = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib16), lut);
            _mm512_storeu_ps(o_vec + b * 16u, _mm512_fmadd_ps(vw, vv, _mm512_loadu_ps(o_vec + b * 16u)));
        }
        vp += tok_step;
    }
}

__attribute__((target("avx512f,avx512bw,fma")))
static inline float attention_scores_i8_avx512(const float* __restrict q,
                                               const uint8_t* __restrict k_bytes,
                                               std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                               uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                               float scale, float softcap, float* __restrict scores) noexcept {
    float max_s = -std::numeric_limits<float>::infinity();
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float k_scale = 0.0f;
        std::memcpy(&k_scale, kp, sizeof(float));
        const auto* qs = reinterpret_cast<const int8_t*>(kp + 4);
        __m512 a0 = _mm512_setzero_ps();
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            const __m512 kv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + d))));
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d), kv, a0);
        }
        float sum = _mm512_reduce_add_ps(a0);
        for (; d < hd; ++d) sum += q[d] * static_cast<float>(qs[d]);
        float sc = sum * (k_scale * scale);
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx512f,avx512bw,fma")))
static inline void attention_accum_v_i8_avx512(float* __restrict o_vec,
                                               const float* __restrict scores, float inv,
                                               const uint8_t* __restrict v_bytes,
                                               std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                               uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    if (hd == 128u) {
        __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps(), o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
        __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps(), o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
        for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
            float v_scale = 0.0f;
            std::memcpy(&v_scale, vp, sizeof(float));
            const __m512 vw = _mm512_set1_ps(scores[tk] * inv * v_scale);
            const auto* qs = reinterpret_cast<const int8_t*>(vp + 4);
            o0 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +   0)))), o0);
            o1 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +  16)))), o1);
            o2 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +  32)))), o2);
            o3 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +  48)))), o3);
            o4 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +  64)))), o4);
            o5 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +  80)))), o5);
            o6 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs +  96)))), o6);
            o7 = _mm512_fmadd_ps(vw, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 112)))), o7);
            vp += tok_step;
        }
        _mm512_storeu_ps(o_vec +   0, o0); _mm512_storeu_ps(o_vec +  16, o1);
        _mm512_storeu_ps(o_vec +  32, o2); _mm512_storeu_ps(o_vec +  48, o3);
        _mm512_storeu_ps(o_vec +  64, o4); _mm512_storeu_ps(o_vec +  80, o5);
        _mm512_storeu_ps(o_vec +  96, o6); _mm512_storeu_ps(o_vec + 112, o7);
        return;
    }
    std::fill_n(o_vec, hd, 0.0f);
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float v_scale = 0.0f;
        std::memcpy(&v_scale, vp, sizeof(float));
        const float w = scores[tk] * inv * v_scale;
        const __m512 vw = _mm512_set1_ps(w);
        const auto* qs = reinterpret_cast<const int8_t*>(vp + 4);
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            const __m512 fv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + d))));
            _mm512_storeu_ps(o_vec + d, _mm512_fmadd_ps(vw, fv, _mm512_loadu_ps(o_vec + d)));
        }
        for (; d < hd; ++d) o_vec[d] += w * static_cast<float>(qs[d]);
        vp += tok_step;
    }
}

__attribute__((target("avx2,fma")))
static inline float hsum256_attn(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
static inline float attention_scores_f32_avx2(const float* __restrict q_vec,
                                              const uint8_t* __restrict k_bytes,
                                              std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                              uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                              float scale, float softcap, float* __restrict scores) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    float max_s = -std::numeric_limits<float>::infinity();
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        const auto* kf = reinterpret_cast<const float*>(kp);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d),     _mm256_loadu_ps(kf + d),     a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d + 8), _mm256_loadu_ps(kf + d + 8), a1);
        }
        float sum = hsum256_attn(_mm256_add_ps(a0, a1));
        for (; d < hd; ++d) sum += q_vec[d] * kf[d];
        float sc = sum * scale;
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx2,fma")))
static inline void attention_accum_v_f32_avx2(float* __restrict o_vec,
                                              const float* __restrict scores, float inv,
                                              const uint8_t* __restrict v_bytes,
                                              std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                              uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    std::fill_n(o_vec, hd, 0.0f);
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        axpy_f32_avx2(o_vec, reinterpret_cast<const float*>(vp), scores[tk] * inv, hd);
        vp += tok_step;
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline float attention_scores_f16_avx2(const float* __restrict q_vec,
                                              const uint8_t* __restrict k_bytes,
                                              std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                              uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                              float scale, float softcap, float* __restrict scores) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    float max_s = -std::numeric_limits<float>::infinity();
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        if (tk + 2 < max_kv) __builtin_prefetch(kp + 2 * tok_step, 0, 1);
        const auto* kh = reinterpret_cast<const uint16_t*>(kp);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d),     _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + d))),     a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d + 8), _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + d + 8))), a1);
        }
        float sum = hsum256_attn(_mm256_add_ps(a0, a1));
        for (; d < hd; ++d) sum += q_vec[d] * f16_to_f32(kh[d]);
        float sc = sum * scale;
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx2,fma,f16c")))
static inline void attention_accum_v_f16_avx2(float* __restrict o_vec,
                                              const float* __restrict scores, float inv,
                                              const uint8_t* __restrict v_bytes,
                                              std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                              uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    std::fill_n(o_vec, hd, 0.0f);
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        if (tk + 2 < max_kv) __builtin_prefetch(vp + 2 * tok_step, 0, 1);
        const float w = scores[tk] * inv;
        const __m256 vw = _mm256_set1_ps(w);
        const auto* vh = reinterpret_cast<const uint16_t*>(vp);
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            _mm256_storeu_ps(o_vec + d,     _mm256_fmadd_ps(vw, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vh + d))),     _mm256_loadu_ps(o_vec + d)));
            _mm256_storeu_ps(o_vec + d + 8, _mm256_fmadd_ps(vw, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vh + d + 8))), _mm256_loadu_ps(o_vec + d + 8)));
        }
        for (; d < hd; ++d) o_vec[d] += w * f16_to_f32(vh[d]);
        vp += tok_step;
    }
}

__attribute__((target("avx2,fma")))
static inline float attention_scores_i8_avx2(const float* __restrict q_vec,
                                             const uint8_t* __restrict k_bytes,
                                             std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                             uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                             float scale, float softcap, float* __restrict scores) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    float max_s = -std::numeric_limits<float>::infinity();
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float k_scale = 0.0f;
        std::memcpy(&k_scale, kp, sizeof(float));
        const auto* qs = reinterpret_cast<const int8_t*>(kp + 4);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + d));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d),     _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b16)), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d + 8), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b16, 8))), a1);
        }
        float sum = hsum256_attn(_mm256_add_ps(a0, a1));
        for (; d < hd; ++d) sum += q_vec[d] * static_cast<float>(qs[d]);
        float sc = sum * (k_scale * scale);
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx2,fma")))
static inline void attention_accum_v_i8_avx2(float* __restrict o_vec,
                                             const float* __restrict scores, float inv,
                                             const uint8_t* __restrict v_bytes,
                                             std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                             uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    std::fill_n(o_vec, hd, 0.0f);
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float v_scale = 0.0f;
        std::memcpy(&v_scale, vp, sizeof(float));
        const float w = scores[tk] * inv * v_scale;
        const __m256 vw = _mm256_set1_ps(w);
        const auto* qs = reinterpret_cast<const int8_t*>(vp + 4);
        uint32_t d = 0;
        for (; d + 16 <= hd; d += 16) {
            const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + d));
            _mm256_storeu_ps(o_vec + d,     _mm256_fmadd_ps(vw, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b16)), _mm256_loadu_ps(o_vec + d)));
            _mm256_storeu_ps(o_vec + d + 8, _mm256_fmadd_ps(vw, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b16, 8))), _mm256_loadu_ps(o_vec + d + 8)));
        }
        for (; d < hd; ++d) o_vec[d] += w * static_cast<float>(qs[d]);
        vp += tok_step;
    }
}

__attribute__((target("avx2,fma")))
static inline float attention_scores_nvfp4_avx2(const float* __restrict q,
                                                const uint8_t* __restrict k_bytes,
                                                std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                                float scale, float softcap, float* __restrict scores) noexcept {
    // 2x exact E2M1 values in int8 -> multiply scale by 0.5f for bit-exact FP4 decode in AVX2!
    const __m128i lut_i8 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const uint32_t n_blks = hd >> 4u;
    const uint32_t sc_bytes = ((n_blks + 3u) >> 2u) * 4u;
    float max_s = -std::numeric_limits<float>::infinity();
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float h_scale = 0.0f;
        std::memcpy(&h_scale, kp, sizeof(float));
        const uint8_t* sc_p = kp + 4u;
        const uint8_t* qs_p = kp + 4u + sc_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (uint32_t b = 0; b < n_blks; ++b) {
            const __m256 vsc = _mm256_set1_ps(0.5f * cpu_kv_fp8_e4m3_pos_to_f32(sc_p[b]));
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs_p + b * 8u));
            const __m128i nib16 = _mm_unpacklo_epi8(_mm_and_si128(raw8, m_lo),
                                                    _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo));
            const __m128i v16 = _mm_shuffle_epi8(lut_i8, nib16);
            const __m256 k0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16)), vsc);
            const __m256 k1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8))), vsc);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + b * 16u + 0u), k0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + b * 16u + 8u), k1, acc1);
        }
        float sc = hsum256_attn(_mm256_add_ps(acc0, acc1)) * (h_scale * scale);
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
        kp += tok_step;
    }
    return max_s;
}

__attribute__((target("avx2,fma")))
static inline void attention_accum_v_nvfp4_avx2(float* __restrict o_vec,
                                                const float* __restrict scores, float inv,
                                                const uint8_t* __restrict v_bytes,
                                                std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const __m128i lut_i8 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const uint32_t n_blks = hd >> 4u;
    const uint32_t sc_bytes = ((n_blks + 3u) >> 2u) * 4u;
    std::fill_n(o_vec, hd, 0.0f);
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        float h_scale = 0.0f;
        std::memcpy(&h_scale, vp, sizeof(float));
        const float w_base = scores[tk] * inv * h_scale * 0.5f;
        const uint8_t* sc_p = vp + 4u;
        const uint8_t* qs_p = vp + 4u + sc_bytes;
        for (uint32_t b = 0; b < n_blks; ++b) {
            const __m256 vw = _mm256_set1_ps(w_base * cpu_kv_fp8_e4m3_pos_to_f32(sc_p[b]));
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs_p + b * 8u));
            const __m128i nib16 = _mm_unpacklo_epi8(_mm_and_si128(raw8, m_lo),
                                                    _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo));
            const __m128i v16 = _mm_shuffle_epi8(lut_i8, nib16);
            const __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16));
            const __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8)));
            _mm256_storeu_ps(o_vec + b * 16u + 0u, _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(o_vec + b * 16u + 0u)));
            _mm256_storeu_ps(o_vec + b * 16u + 8u, _mm256_fmadd_ps(vw, v1, _mm256_loadu_ps(o_vec + b * 16u + 8u)));
        }
        vp += tok_step;
    }
}

#endif



// ============================================================================
// Direct Zero-FP16/FP32-Dequant KV Attention Kernels (NVFP4 / MXFP4 / FP8 / MXFP8)
// - Quantizes Q once to exact 15-bit signed INT16 per 16-elem block and computes
//   Q*K^T & P*V directly in integer SIMD (_mm512_madd_epi16 / _mm256_madd_epi16 / int32).
// - FP4 E2M1 unpacks directly to exact signed int16 in [-12, 12] (0.5x exact).
// - FP8 E4M3FN shifts via pure integer bit-ops to exact signed int16 in [-30720, 30720]
//   (100% bit-exact within 2048x of block max, scale = 2^(e_eff - 21)).
// - K and V are NEVER converted to FP16 or FP32 at any point!
// ============================================================================
static inline float cpu_kv_ue8m0_to_f32(uint8_t e) noexcept {
    if (e == 0u) return 0.0f;
    const uint32_t bits = static_cast<uint32_t>(e) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float cpu_kv_pow2_e_eff_s16(uint32_t e_eff) noexcept {
    const uint32_t bits = (e_eff + 110u) << 23u; // 2^(e_eff - 17), max 1920 -> 16*32767*1920 < INT32_MAX
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Pure-integer FP8 E4M3FN (16 bytes) -> signed int16 in [-30720, 30720] + scale 2^(e_eff - 21).
static inline float cpu_fp8_16_to_s16_scalar(const uint8_t* src, int16_t dst[16]) noexcept {
    uint32_t e_max = 0u;
    for (int i = 0; i < 16; ++i) {
        const uint32_t e = (src[i] >> 3u) & 0x0Fu;
        if (e > e_max) e_max = e;
    }
    const uint32_t e_eff = (e_max > 0u) ? e_max : 1u;
    for (int i = 0; i < 16; ++i) {
        const uint8_t b = src[i];
        const uint32_t e = (b >> 3u) & 0x0Fu;
        const uint32_t m = b & 7u;
        const uint32_t sig = (e > 0u) ? (8u | m) : m;
        const uint32_t e_el = (e > 0u) ? e : 1u;
        const uint32_t sh = e_eff - e_el;
        uint32_t mag = 0u;
        if (sh <= 7u) mag = sig << (7u - sh);
        else if (sh < 12u) mag = (sig + (1u << (sh - 8u))) >> (sh - 7u);
        dst[i] = (b & 0x80u) ? static_cast<int16_t>(-static_cast<int32_t>(mag))
                             : static_cast<int16_t>(mag);
    }
    return cpu_kv_pow2_e_eff_s16(e_eff);
}

// Pure-integer E2M1 nibbles (8 bytes = 16 elems) -> signed int16 in [-12, 12] (2x exact).
static inline void cpu_fp4_16_to_s16_scalar(const uint8_t* src8, int16_t dst[16]) noexcept {
    static constexpr int16_t kLutS16[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    for (int i = 0; i < 8; ++i) {
        const uint8_t pk = src8[i];
        dst[i * 2 + 0] = kLutS16[pk & 0x0Fu];
        dst[i * 2 + 1] = kLutS16[pk >> 4u];
    }
}

struct alignas(32) CpuQBlk16S16 {
    int16_t qs[16];
    float   d;
};

static inline int32_t cpu_fast_round_f32(float x) noexcept {
#if SI_X86_64
    return _mm_cvtss_si32(_mm_set_ss(x));
#else
    return static_cast<int32_t>(std::lrintf(x));
#endif
}

static inline void quantize_q_blk16_s16(const float* q, uint32_t hd, CpuQBlk16S16* out) noexcept {
    const uint32_t n_blks = hd >> 4u;
    for (uint32_t b = 0u; b < n_blks; ++b) {
        const float* x = q + (b << 4u);
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float d = amax * (1.0f / 32767.0f);
        const float inv = (amax > 0.0f) ? (32767.0f / amax) : 0.0f;
        for (int i = 0; i < 16; ++i) {
            out[b].qs[i] = static_cast<int16_t>(std::clamp<int32_t>(cpu_fast_round_f32(x[i] * inv), -32767, 32767));
        }
        out[b].d = d;
    }
}

#if SI_X86_64
// 16-elem FP8 -> 16 x signed int16 (max 1920, zero int32 overflow across 32 elems!)
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma")))
static inline __m256i fp8_16_to_s16_avx512(const uint8_t* src, float& out_sc) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    const __m128i e8  = _mm_and_si128(_mm_srli_epi16(raw, 3), _mm_set1_epi8(0x0F));
    __m128i mx = _mm_max_epu8(e8, _mm_srli_si128(e8, 8));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 4));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 2));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 1));
    const uint32_t e_max = static_cast<uint32_t>(_mm_cvtsi128_si32(mx) & 0x0Fu);
    const uint32_t e_eff = (e_max > 0u) ? e_max : 1u;
    out_sc = cpu_kv_pow2_e_eff_s16(e_eff);

    const __m256i e16   = _mm256_cvtepu8_epi16(e8);
    const __m256i m16   = _mm256_cvtepu8_epi16(_mm_and_si128(raw, _mm_set1_epi8(0x07)));
    const __mmask16 norm = _mm256_cmpgt_epi16_mask(e16, _mm256_setzero_si256());
    const __m256i sig   = _mm256_mask_add_epi16(m16, norm, m16, _mm256_set1_epi16(8));
    const __m256i e_el  = _mm256_max_epi16(e16, _mm256_set1_epi16(1));
    const __m256i sh    = _mm256_sub_epi16(_mm256_set1_epi16(static_cast<short>(e_eff)), e_el);

    // 2-instruction exact shift for sh in [0..7] and natural zeroing for sh >= 11 (max sig<<7 = 1920 < 2048!)
    const __m256i mag    = _mm256_srlv_epi16(_mm256_slli_epi16(sig, 7), sh);

    const __mmask16 neg  = _mm_movepi8_mask(raw);
    return _mm256_mask_sub_epi16(mag, neg, _mm256_setzero_si256(), mag);
}

// 32-elem FP8 -> 32 x signed int16 in 1 ZMM (shared 32-elem e_eff, max 1920 -> 32*32767*1920 = 2.01B < INT32_MAX!)
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma")))
static inline __m512i fp8_32_to_s16_avx512(const uint8_t* src, float& out_sc) noexcept {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
    const __m256i e8  = _mm256_and_si256(_mm256_srli_epi16(raw, 3), _mm256_set1_epi8(0x0F));
    __m128i mx = _mm_max_epu8(_mm256_castsi256_si128(e8), _mm256_extracti128_si256(e8, 1));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 8));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 4));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 2));
    mx = _mm_max_epu8(mx, _mm_srli_si128(mx, 1));
    const uint32_t e_max = static_cast<uint32_t>(_mm_cvtsi128_si32(mx) & 0x0Fu);
    const uint32_t e_eff = (e_max > 0u) ? e_max : 1u;
    out_sc = cpu_kv_pow2_e_eff_s16(e_eff);

    const __m512i e16    = _mm512_cvtepu8_epi16(e8);
    const __m512i m16    = _mm512_cvtepu8_epi16(_mm256_and_si256(raw, _mm256_set1_epi8(0x07)));
    const __mmask32 norm = _mm512_cmpgt_epi16_mask(e16, _mm512_setzero_si512());
    const __m512i sig    = _mm512_mask_add_epi16(m16, norm, m16, _mm512_set1_epi16(8));
    const __m512i e_el   = _mm512_max_epi16(e16, _mm512_set1_epi16(1));
    const __m512i sh     = _mm512_sub_epi16(_mm512_set1_epi16(static_cast<short>(e_eff)), e_el);

    // 2-instruction exact shift for sh in [0..7] and natural zeroing for sh >= 11 (max sig<<7 = 1920 < 2048!)
    const __m512i mag    = _mm512_srlv_epi16(_mm512_slli_epi16(sig, 7), sh);

    const __mmask32 neg  = _mm256_movepi8_mask(raw);
    return _mm512_mask_sub_epi16(mag, neg, _mm512_setzero_si512(), mag);
}

// 32-elem FP4 (16 packed bytes) -> 32 x signed int16 in [-12, 12] in 1 ZMM!
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma")))
static inline __m512i fp4_32_to_s16_avx512(const uint8_t* src16, __m128i lut_s8, __m128i m_lo) noexcept {
    const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src16));
    const __m128i lo    = _mm_shuffle_epi8(lut_s8, _mm_and_si128(raw16, m_lo));
    const __m128i hi    = _mm_shuffle_epi8(lut_s8, _mm_and_si128(_mm_srli_epi16(raw16, 4), m_lo));
    const __m128i b0_15  = _mm_unpacklo_epi8(lo, hi);
    const __m128i b16_31 = _mm_unpackhi_epi8(lo, hi);
    const __m256i b0_31  = _mm256_inserti128_si256(_mm256_castsi128_si256(b0_15), b16_31, 1);
    return _mm512_cvtepi8_epi16(b0_31);
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma")))
static inline __m256i fp4_16_to_s16_avx512(const uint8_t* src8, __m128i lut_s8, __m128i m_lo) noexcept {
    const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src8));
    const __m128i lo   = _mm_shuffle_epi8(lut_s8, _mm_and_si128(raw8, m_lo));
    const __m128i hi   = _mm_shuffle_epi8(lut_s8, _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo));
    return _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(lo, hi));
}

template <int BITS>
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma")))
static inline __m512i int56_32_to_s16_avx512(const uint8_t* lo16, const uint8_t* hi_p, __m128i m_lo) noexcept {
    static_assert(BITS == 5 || BITS == 6);
    constexpr int16_t kHalf = static_cast<int16_t>(1 << (BITS - 1));
    const __m128i raw16  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo16));
    const __m128i lo_n   = _mm_and_si128(raw16, m_lo);
    const __m128i hi_n   = _mm_and_si128(_mm_srli_epi16(raw16, 4), m_lo);
    const __m128i b0_15  = _mm_unpacklo_epi8(lo_n, hi_n);
    const __m128i b16_31 = _mm_unpackhi_epi8(lo_n, hi_n);
    const __m256i b0_31  = _mm256_inserti128_si256(_mm256_castsi128_si256(b0_15), b16_31, 1);
    const __m512i lo512  = _mm512_cvtepu8_epi16(b0_31);
    __m512i hi512;
    if constexpr (BITS == 5) {
        uint32_t h32 = 0u;
        std::memcpy(&h32, hi_p, sizeof(uint32_t));
        hi512 = _mm512_and_si512(_mm512_movm_epi16(static_cast<__mmask32>(h32)), _mm512_set1_epi16(16));
    } else {
        uint32_t h0 = 0u, h1 = 0u;
        std::memcpy(&h0, hi_p,      sizeof(uint32_t));
        std::memcpy(&h1, hi_p + 4u, sizeof(uint32_t));
        const __m512i v_sh6 = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i v_m3  = _mm512_set1_epi32(3);
        const __m256i e0 = _mm512_cvtepi32_epi16(_mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int32_t>(h0)), v_sh6), v_m3));
        const __m256i e1 = _mm512_cvtepi32_epi16(_mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int32_t>(h1)), v_sh6), v_m3));
        hi512 = _mm512_slli_epi16(_mm512_inserti64x4(_mm512_castsi256_si512(e0), e1, 1), 4);
    }
    return _mm512_sub_epi16(_mm512_or_si512(lo512, hi512), _mm512_set1_epi16(kHalf));
}

// Interleave 2 tokens x 16 int16 dims -> 16 dims x 2 int16 tokens (64 bytes = 1 __m512i)!
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma")))
static inline __m512i interleave_2x16_s16(__m256i v0, __m256i v1) noexcept {
    const __m256i lo    = _mm256_unpacklo_epi16(v0, v1);
    const __m256i hi    = _mm256_unpackhi_epi16(v0, v1);
    const __m256i d0_7  = _mm256_permute2x128_si256(lo, hi, 0x20);
    const __m256i d8_15 = _mm256_permute2x128_si256(lo, hi, 0x31);
    return _mm512_inserti64x4(_mm512_castsi256_si512(d0_7), d8_15, 1);
}

// Vectorized 4-head horizontal sum of four __m512i int32 vectors -> __m128 float [sum(v0), sum(v1), sum(v2), sum(v3)]!
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma")))
static inline __m128 hsum4_512_i32_to_ps(__m512i v0, __m512i v1, __m512i v2, __m512i v3) noexcept {
    const __m256i a0 = _mm256_add_epi32(_mm512_castsi512_si256(v0), _mm512_extracti64x4_epi64(v0, 1));
    const __m256i a1 = _mm256_add_epi32(_mm512_castsi512_si256(v1), _mm512_extracti64x4_epi64(v1, 1));
    const __m256i a2 = _mm256_add_epi32(_mm512_castsi512_si256(v2), _mm512_extracti64x4_epi64(v2, 1));
    const __m256i a3 = _mm256_add_epi32(_mm512_castsi512_si256(v3), _mm512_extracti64x4_epi64(v3, 1));
    const __m256i h01 = _mm256_hadd_epi32(a0, a1);
    const __m256i h23 = _mm256_hadd_epi32(a2, a3);
    const __m256i h4  = _mm256_hadd_epi32(h01, h23);
    const __m128i s4  = _mm_add_epi32(_mm256_castsi256_si128(h4), _mm256_extracti128_si256(h4, 1));
    return _mm_cvtepi32_ps(s4);
}

// Vectorized 4-head horizontal sum of four __m256i int32 vectors -> __m128 float [sum(a0), sum(a1), sum(a2), sum(a3)]!
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma")))
static inline __m128 hsum4_256_i32_to_ps(__m256i a0, __m256i a1, __m256i a2, __m256i a3) noexcept {
    const __m256i h01 = _mm256_hadd_epi32(a0, a1);
    const __m256i h23 = _mm256_hadd_epi32(a2, a3);
    const __m256i h4  = _mm256_hadd_epi32(h01, h23);
    const __m128i s4  = _mm_add_epi32(_mm256_castsi256_si128(h4), _mm256_extracti128_si256(h4, 1));
    return _mm_cvtepi32_ps(s4);
}

// Vectorized 8-head 2-token weight quantization using _mm256_rcp_ps + 1 NR step (ZERO scalar fdiv!)
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma")))
static inline void pack_w2_batch8_avx512(const float* w0_tok, const float* w1_tok,
                                         float s0, float s1,
                                         int32_t* out_wpk, float* out_wsc) noexcept {
    const __m256 we0 = _mm256_mul_ps(_mm256_loadu_ps(w0_tok), _mm256_set1_ps(s0));
    const __m256 we1 = _mm256_mul_ps(_mm256_loadu_ps(w1_tok), _mm256_set1_ps(s1));
    const __m256 wm  = _mm256_max_ps(we0, we1);
    const __mmask8 nz = _mm256_cmp_ps_mask(wm, _mm256_setzero_ps(), _CMP_GT_OQ);
    const __m256 r0  = _mm256_rcp14_ps(wm);
    const __m256 r1  = _mm256_mul_ps(r0, _mm256_fnmadd_ps(wm, r0, _mm256_set1_ps(2.0f)));
    const __m256 inv = _mm256_maskz_mul_ps(nz, r1, _mm256_set1_ps(32767.0f));
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(we0, inv));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(we1, inv));
    const __m256i pk = _mm256_or_si256(_mm256_and_si256(i0, _mm256_set1_epi32(0xFFFF)),
                                       _mm256_slli_epi32(i1, 16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_wpk), pk);
    _mm256_storeu_ps(out_wsc, _mm256_maskz_mul_ps(nz, wm, _mm256_set1_ps(1.0f / 32767.0f)));
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma")))
static inline int32_t hsum8_i32_avx512(__m256i v) noexcept {
    const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_srli_si128(s2, 4)));
}

// Quantize Q[hd] into 32-dim aligned 15-bit signed int16 ZMM blocks (1 scale per 32 dims for MX/FP8, per 16 for NVFP4).
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma")))
static inline void quantize_q_32_s16_avx512(const float* q, uint32_t hd, __m512i* q_zmm, float* q_d32, bool per16,
                                            __m512i* q_zmm_lo = nullptr) noexcept {
    const uint32_t n32 = hd >> 5u;
    const __m512i vabs_i = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512 v32k = _mm512_set1_ps(32767.0f);
    const __m512 vn32k = _mm512_set1_ps(-32767.0f);
    for (uint32_t b32 = 0u; b32 < n32; ++b32) {
        const __m512 f0 = _mm512_loadu_ps(q + b32 * 32u + 0u);
        const __m512 f1 = _mm512_loadu_ps(q + b32 * 32u + 16u);
        if (per16) {
            const float am0 = _mm512_reduce_max_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(f0), vabs_i)));
            const float am1 = _mm512_reduce_max_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(f1), vabs_i)));
            const float d0 = am0 * (1.0f / 32767.0f);
            const float d1 = am1 * (1.0f / 32767.0f);
            q_d32[b32 * 2u + 0u] = d0;
            q_d32[b32 * 2u + 1u] = d1;
            const __m512 s0 = _mm512_set1_ps((am0 > 0.0f) ? (32767.0f / am0) : 0.0f);
            const __m512 s1 = _mm512_set1_ps((am1 > 0.0f) ? (32767.0f / am1) : 0.0f);
            const __m512i i0 = _mm512_cvtps_epi32(_mm512_max_ps(vn32k, _mm512_min_ps(v32k, _mm512_mul_ps(f0, s0))));
            const __m512i i1 = _mm512_cvtps_epi32(_mm512_max_ps(vn32k, _mm512_min_ps(v32k, _mm512_mul_ps(f1, s1))));
            q_zmm[b32] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(i0)),
                                            _mm512_cvtepi32_epi16(i1), 1);
            if (q_zmm_lo) {
                const __m512 r0 = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(i0), _mm512_set1_ps(d0), f0);
                const __m512 r1 = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(i1), _mm512_set1_ps(d1), f1);
                const __m512i l0 = _mm512_cvtps_epi32(_mm512_max_ps(vn32k, _mm512_min_ps(v32k, _mm512_mul_ps(r0, _mm512_mul_ps(s0, _mm512_set1_ps(32768.0f))))));
                const __m512i l1 = _mm512_cvtps_epi32(_mm512_max_ps(vn32k, _mm512_min_ps(v32k, _mm512_mul_ps(r1, _mm512_mul_ps(s1, _mm512_set1_ps(32768.0f))))));
                q_zmm_lo[b32] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(l0)),
                                                   _mm512_cvtepi32_epi16(l1), 1);
            }
        } else {
            const __m512 amv = _mm512_max_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(f0), vabs_i)), _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(f1), vabs_i)));
            const float am = _mm512_reduce_max_ps(amv);
            const float d = am * (1.0f / 32767.0f);
            q_d32[b32] = d;
            const __m512 sv = _mm512_set1_ps((am > 0.0f) ? (32767.0f / am) : 0.0f);
            const __m512i i0 = _mm512_cvtps_epi32(_mm512_max_ps(vn32k, _mm512_min_ps(v32k, _mm512_mul_ps(f0, sv))));
            const __m512i i1 = _mm512_cvtps_epi32(_mm512_max_ps(vn32k, _mm512_min_ps(v32k, _mm512_mul_ps(f1, sv))));
            q_zmm[b32] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(i0)),
                                            _mm512_cvtepi32_epi16(i1), 1);
            if (q_zmm_lo) {
                const __m512 r0 = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(i0), _mm512_set1_ps(d), f0);
                const __m512 r1 = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(i1), _mm512_set1_ps(d), f1);
                const __m512 svl = _mm512_mul_ps(sv, _mm512_set1_ps(32768.0f));
                const __m512i l0 = _mm512_cvtps_epi32(_mm512_max_ps(vn32k, _mm512_min_ps(v32k, _mm512_mul_ps(r0, svl))));
                const __m512i l1 = _mm512_cvtps_epi32(_mm512_max_ps(vn32k, _mm512_min_ps(v32k, _mm512_mul_ps(r1, svl))));
                q_zmm_lo[b32] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(l0)),
                                                   _mm512_cvtepi32_epi16(l1), 1);
            }
        }
    }
}

// High-speed GQA / Multi-Q batched direct-integer AVX-512 attention over [kv_beg, kv_end):
// Unpacks each K and V token ONCE into ZMM int16 registers and reuses across NB (up to 8) Q vectors!
// ZERO FP16 or FP32 dequantization of K or V at any point!
template <KVDType DT, bool HI_PREC_Q = false, uint32_t MAX_NB = 8u>
__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
static inline void attention_fp_batch_range_avx512(uint32_t nb,
                                                   const float* const* q_ptrs,
                                                   const uint32_t* q_min_kv,
                                                   const uint32_t* q_max_kv,
                                                   const uint8_t* __restrict k_bytes,
                                                   const uint8_t* __restrict v_bytes,
                                                   std::size_t k_stride, std::size_t v_stride,
                                                   uint32_t n_kv_heads, uint32_t kv_h,
                                                   uint32_t kv_beg, uint32_t kv_end, uint32_t hd,
                                                   float scale, float softcap,
                                                   float* scores_buf, // [nb * span]
                                                   float* out_m,      // [nb]
                                                   float* out_l,      // [nb]
                                                   float* const* out_o // [nb] each [hd] (unnormalized sum(p*V))
                                                   ) noexcept {
    constexpr bool kPer16    = (DT == KVDType::NVFP4);
    constexpr bool kIsQ8K    = (DT == KVDType::Q8_NVFP4 || DT == KVDType::Q8_INT4 ||
                                DT == KVDType::Q8_INT5  || DT == KVDType::Q8_INT6 || DT == KVDType::Q8_INT8);
    constexpr bool kIsInt56  = (DT == KVDType::Q8_INT5  || DT == KVDType::Q8_INT6);
    constexpr bool kHasZeroV = (DT == KVDType::Q8_INT4  || kIsInt56);
    constexpr bool kPer16V   = (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4 ||
                                DT == KVDType::Q8_INT4 || kIsInt56);
    const uint32_t n32    = hd >> 5u;
    const uint32_t n16    = hd >> 4u;
    const uint32_t sc_b16 = (((hd + 15u) >> 4u) + 3u) & ~3u;
    const uint32_t sc_b32 = (((hd + 31u) >> 5u) + 3u) & ~3u;
    const uint32_t sc_b32_f16 = ((((hd + 31u) >> 5u) * 2u) + 3u) & ~3u;
    const uint32_t lo4_b  = (((hd + 1u) >> 1u) + 3u) & ~3u;
    const uint32_t span   = (kv_end > kv_beg) ? (kv_end - kv_beg) : 0u;
    if (span == 0u || nb == 0u) {
        for (uint32_t j = 0u; j < nb; ++j) {
            out_m[j] = -std::numeric_limits<float>::infinity();
            out_l[j] = 0.0f;
            std::fill_n(out_o[j], hd, 0.0f);
        }
        return;
    }

    alignas(64) __m512i q_zmm[MAX_NB][16]; // up to HD=512 (16 x 32 dims)
    alignas(64) __m512i q_zmm_lo[HI_PREC_Q ? MAX_NB : 1u][HI_PREC_Q ? 16u : 1u];
    alignas(64) float   q_d[MAX_NB][32];   // up to 32 x 16-dim scales
    for (uint32_t j = 0u; j < nb; ++j) {
        quantize_q_32_s16_avx512(q_ptrs[j], hd, q_zmm[j], q_d[j], kPer16, HI_PREC_Q ? q_zmm_lo[j] : nullptr);
        out_m[j] = -std::numeric_limits<float>::infinity();
    }

    const __m128i lut_s8   = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i lut_e0m3 = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, -1, -2, -3, -4, -5, -6, -7);
    const __m128i m_lo     = _mm_set1_epi8(0x0F);
    const std::size_t k_tok_step = static_cast<std::size_t>(n_kv_heads) * k_stride;
    const std::size_t v_tok_step = static_cast<std::size_t>(n_kv_heads) * v_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(kv_beg) * n_kv_heads + kv_h) * k_stride;

    // Phase 1: Stream K ONCE per token, dot against all NB Q rows in registers!
    for (uint32_t si = 0u; si < span; ++si, kp += k_tok_step) {
        const uint32_t tk = kv_beg + si;
        float h_sc = 1.0f;
        if constexpr (DT == KVDType::NVFP4 || DT == KVDType::FP8) {
            std::memcpy(&h_sc, kp, sizeof(float));
            if constexpr (DT == KVDType::NVFP4) h_sc *= 0.5f;
        } else if constexpr (DT == KVDType::MXFP4) {
            h_sc = 0.5f;
        }
        const float h_sc_s = h_sc * scale;
        float dots[MAX_NB];
        for (uint32_t j = 0u; j < nb; ++j) dots[j] = 0.0f;
        alignas(32) float k_sc32[16];
        if constexpr (kIsQ8K) {
            uint32_t bi = 0u;
            for (; bi + 8u <= n32; bi += 8u) {
                _mm256_store_ps(k_sc32 + bi, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kp + bi * 2u))));
            }
            for (; bi + 4u <= n32; bi += 4u) {
                _mm_store_ps(k_sc32 + bi, _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(kp + bi * 2u))));
            }
            for (; bi < n32; ++bi) {
                uint16_t sc_h = 0u;
                std::memcpy(&sc_h, kp + bi * 2u, sizeof(uint16_t));
                k_sc32[bi] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(sc_h))));
            }
        }

        for (uint32_t b32 = 0u; b32 < n32; ++b32) {
            if constexpr (DT == KVDType::NVFP4) {
                const float sc0 = cpu_kv_fp8_e4m3_pos_to_f32(kp[4u + b32 * 2u + 0u]);
                const float sc1 = cpu_kv_fp8_e4m3_pos_to_f32(kp[4u + b32 * 2u + 1u]);
                const __m512i k512 = fp4_32_to_s16_avx512(kp + 4u + sc_b16 + b32 * 16u, lut_s8, m_lo);
                uint32_t j = 0u;
                if constexpr (!HI_PREC_Q) {
                    for (; j + 4u <= nb; j += 4u) {
                        const __m512i p0 = _mm512_madd_epi16(k512, q_zmm[j + 0u][b32]);
                        const __m512i p1 = _mm512_madd_epi16(k512, q_zmm[j + 1u][b32]);
                        const __m512i p2 = _mm512_madd_epi16(k512, q_zmm[j + 2u][b32]);
                        const __m512i p3 = _mm512_madd_epi16(k512, q_zmm[j + 3u][b32]);
                        const __m128 d0 = hsum4_256_i32_to_ps(_mm512_castsi512_si256(p0), _mm512_castsi512_si256(p1),
                                                              _mm512_castsi512_si256(p2), _mm512_castsi512_si256(p3));
                        const __m128 d1 = hsum4_256_i32_to_ps(_mm512_extracti64x4_epi64(p0, 1), _mm512_extracti64x4_epi64(p1, 1),
                                                              _mm512_extracti64x4_epi64(p2, 1), _mm512_extracti64x4_epi64(p3, 1));
                        const __m128 qd0 = _mm_setr_ps(q_d[j+0u][b32*2u+0u], q_d[j+1u][b32*2u+0u], q_d[j+2u][b32*2u+0u], q_d[j+3u][b32*2u+0u]);
                        const __m128 qd1 = _mm_setr_ps(q_d[j+0u][b32*2u+1u], q_d[j+1u][b32*2u+1u], q_d[j+2u][b32*2u+1u], q_d[j+3u][b32*2u+1u]);
                        __m128 acc = _mm_loadu_ps(dots + j);
                        acc = _mm_fmadd_ps(d0, _mm_mul_ps(qd0, _mm_set1_ps(sc0)), acc);
                        acc = _mm_fmadd_ps(d1, _mm_mul_ps(qd1, _mm_set1_ps(sc1)), acc);
                        _mm_storeu_ps(dots + j, acc);
                    }
                }
                for (; j < nb; ++j) {
                    const __m512i prod = _mm512_madd_epi16(k512, q_zmm[j][b32]);
                    float d0 = static_cast<float>(hsum8_i32_avx512(_mm512_castsi512_si256(prod)));
                    float d1 = static_cast<float>(hsum8_i32_avx512(_mm512_extracti64x4_epi64(prod, 1)));
                    if constexpr (HI_PREC_Q) {
                        const __m512i pl = _mm512_madd_epi16(k512, q_zmm_lo[j][b32]);
                        d0 += static_cast<float>(hsum8_i32_avx512(_mm512_castsi512_si256(pl))) * (1.0f / 32768.0f);
                        d1 += static_cast<float>(hsum8_i32_avx512(_mm512_extracti64x4_epi64(pl, 1))) * (1.0f / 32768.0f);
                    }
                    dots[j] += d0 * (q_d[j][b32 * 2u + 0u] * sc0) + d1 * (q_d[j][b32 * 2u + 1u] * sc1);
                }
            } else {
                float sc32 = 1.0f;
                __m512i k512;
                if constexpr (kIsQ8K) {
                    sc32 = k_sc32[b32];
                    k512 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp + sc_b32_f16 + b32 * 32u)));
                } else if constexpr (DT == KVDType::MXFP4) {
                    sc32 = cpu_kv_ue8m0_to_f32(kp[b32]);
                    k512 = fp4_32_to_s16_avx512(kp + sc_b32 + b32 * 16u, lut_s8, m_lo);
                } else if constexpr (DT == KVDType::FP8) {
                    k512 = fp8_32_to_s16_avx512(kp + 4u + b32 * 32u, sc32);
                } else { // MXFP8
                    k512 = fp8_32_to_s16_avx512(kp + sc_b32 + b32 * 32u, sc32);
                    sc32 *= cpu_kv_ue8m0_to_f32(kp[b32]);
                }
                uint32_t j = 0u;
                if constexpr (!HI_PREC_Q) {
                    const __m128 vsc = _mm_set1_ps(sc32);
                    for (; j + 4u <= nb; j += 4u) {
                        const __m128 dt = hsum4_512_i32_to_ps(
                            _mm512_madd_epi16(k512, q_zmm[j + 0u][b32]),
                            _mm512_madd_epi16(k512, q_zmm[j + 1u][b32]),
                            _mm512_madd_epi16(k512, q_zmm[j + 2u][b32]),
                            _mm512_madd_epi16(k512, q_zmm[j + 3u][b32]));
                        const __m128 qd = _mm_setr_ps(q_d[j+0u][b32], q_d[j+1u][b32], q_d[j+2u][b32], q_d[j+3u][b32]);
                        _mm_storeu_ps(dots + j, _mm_fmadd_ps(dt, _mm_mul_ps(qd, vsc), _mm_loadu_ps(dots + j)));
                    }
                }
                for (; j < nb; ++j) {
                    const __m512i prod = _mm512_madd_epi16(k512, q_zmm[j][b32]);
                    float dtot = static_cast<float>(_mm512_reduce_add_epi32(prod));
                    if constexpr (HI_PREC_Q) {
                        dtot += static_cast<float>(_mm512_reduce_add_epi32(_mm512_madd_epi16(k512, q_zmm_lo[j][b32]))) * (1.0f / 32768.0f);
                    }
                    dots[j] += dtot * (q_d[j][b32] * sc32);
                }
            }
        }
        for (uint32_t j = 0u; j < nb; ++j) {
            if (tk >= q_min_kv[j] && tk < q_max_kv[j]) {
                float sc = dots[j] * h_sc_s;
                if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
                scores_buf[j * span + si] = sc;
                if (sc > out_m[j]) out_m[j] = sc;
            } else {
                scores_buf[j * span + si] = -std::numeric_limits<float>::infinity();
            }
        }
    }

    // Softmax exponentiation per Q row
    for (uint32_t j = 0u; j < nb; ++j) {
        float* sc_row = scores_buf + j * span;
        if (out_m[j] > -1.0e30f) {
            out_l[j] = exp_sum_sub_inplace(SimdLevel::Avx512F, sc_row, span, out_m[j]);
            // Zero out any masked entries cleanly
            for (uint32_t si = 0u; si < span; ++si) {
                const uint32_t tk = kv_beg + si;
                if (tk < q_min_kv[j] || tk >= q_max_kv[j]) sc_row[si] = 0.0f;
            }
        } else {
            out_l[j] = 0.0f;
            std::fill_n(sc_row, span, 0.0f);
        }
    }

    // Phase 2: L1-tiled Zero-Spill V accumulation!
    // Tiling V in kVTile=64 token chunks with b32 outer keeps ONLY o_lo[0..7] + o_hi[0..7] = 16 ZMMs
    // live across the entire inner loop (zero register spills for any HD=64..512 vs 64-128 ZMM spills before!)
    // and pre-decodes per-token headers + active weight pairs once per tile.
    constexpr uint32_t kVTile = 64u;
    struct VTilePair {
        const uint8_t* p0;
        const uint8_t* p1;
        float gs0_step, gz0_step, gs1_step, gz1_step;
        alignas(32) float w0[MAX_NB];
        alignas(32) float w1[MAX_NB];
    };
    alignas(64) VTilePair pairs[kVTile / 2u];
    const uint8_t* const v_base = v_bytes + (static_cast<std::size_t>(kv_beg) * n_kv_heads + kv_h) * v_stride;
    bool o_initialized = false;

    auto run_b32_tile = [&]<uint32_t NB_STATIC>(uint32_t n_pairs,
                                                bool has_odd, const uint8_t* p_odd,
                                                float gs_odd, float gz_odd, const float* w_odd)
                                                __attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma,f16c"))) {
        constexpr bool kFixed8 = (NB_STATIC == MAX_NB);
        const uint32_t nb_lim = kFixed8 ? MAX_NB : nb;
        for (uint32_t b32 = 0u; b32 < n32; ++b32) {
            __m512 o_lo[MAX_NB];
            __m512 o_hi[MAX_NB];
            float  z_lo[kHasZeroV ? MAX_NB : 1u];
            float  z_hi[kHasZeroV ? MAX_NB : 1u];
            if (!o_initialized) {
                for (uint32_t j = 0u; j < nb_lim; ++j) {
                    o_lo[j] = _mm512_setzero_ps();
                    o_hi[j] = _mm512_setzero_ps();
                    if constexpr (kHasZeroV) { z_lo[j] = 0.0f; z_hi[j] = 0.0f; }
                }
            } else {
                for (uint32_t j = 0u; j < nb_lim; ++j) {
                    o_lo[j] = _mm512_loadu_ps(out_o[j] + (b32 * 2u + 0u) * 16u);
                    o_hi[j] = _mm512_loadu_ps(out_o[j] + (b32 * 2u + 1u) * 16u);
                    if constexpr (kHasZeroV) { z_lo[j] = 0.0f; z_hi[j] = 0.0f; }
                }
            }

            for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                const VTilePair& tp = pairs[pi];
                const uint8_t* p0 = tp.p0;
                const uint8_t* p1 = tp.p1;
                if constexpr (kPer16V) {
                    __m512i v0_32, v1_32;
                    float s0_0, s1_0, s0_1, s1_1;
                    if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4) {
                        v0_32 = fp4_32_to_s16_avx512(p0 + 4u + sc_b16 + b32 * 16u, lut_s8, m_lo);
                        v1_32 = fp4_32_to_s16_avx512(p1 + 4u + sc_b16 + b32 * 16u, lut_s8, m_lo);
                        s0_0 = cpu_kv_fp8_e4m3_pos_to_f32(p0[4u + b32 * 2u + 0u]);
                        s1_0 = cpu_kv_fp8_e4m3_pos_to_f32(p1[4u + b32 * 2u + 0u]);
                        s0_1 = cpu_kv_fp8_e4m3_pos_to_f32(p0[4u + b32 * 2u + 1u]);
                        s1_1 = cpu_kv_fp8_e4m3_pos_to_f32(p1[4u + b32 * 2u + 1u]);
                    } else if constexpr (DT == KVDType::Q8_INT4) {
                        v0_32 = fp4_32_to_s16_avx512(p0 + 4u + 2u * sc_b16 + b32 * 16u, lut_e0m3, m_lo);
                        v1_32 = fp4_32_to_s16_avx512(p1 + 4u + 2u * sc_b16 + b32 * 16u, lut_e0m3, m_lo);
                        s0_0 = cpu_kv_fp8_e4m3_pos_to_f32(p0[4u + b32 * 2u + 0u]);
                        s1_0 = cpu_kv_fp8_e4m3_pos_to_f32(p1[4u + b32 * 2u + 0u]);
                        s0_1 = cpu_kv_fp8_e4m3_pos_to_f32(p0[4u + b32 * 2u + 1u]);
                        s1_1 = cpu_kv_fp8_e4m3_pos_to_f32(p1[4u + b32 * 2u + 1u]);
                        const float z0_0 = 7.0f * cpu_kv_fp8_e4m3_signed_to_f32(p0[4u + sc_b16 + b32 * 2u + 0u]);
                        const float z1_0 = 7.0f * cpu_kv_fp8_e4m3_signed_to_f32(p1[4u + sc_b16 + b32 * 2u + 0u]);
                        const float z0_1 = 7.0f * cpu_kv_fp8_e4m3_signed_to_f32(p0[4u + sc_b16 + b32 * 2u + 1u]);
                        const float z1_1 = 7.0f * cpu_kv_fp8_e4m3_signed_to_f32(p1[4u + sc_b16 + b32 * 2u + 1u]);
                        for (uint32_t j = 0u; j < nb_lim; ++j) {
                            z_lo[j] += tp.w0[j] * z0_0 + tp.w1[j] * z1_0;
                            z_hi[j] += tp.w0[j] * z0_1 + tp.w1[j] * z1_1;
                        }
                    } else { // Q8_INT5 / Q8_INT6
                        constexpr int kBits = (DT == KVDType::Q8_INT5) ? 5 : 6;
                        constexpr uint32_t kHiStep = (kBits == 5) ? 4u : 8u;
                        const uint8_t* lo0 = p0 + 4u + 2u * sc_b16;
                        const uint8_t* lo1 = p1 + 4u + 2u * sc_b16;
                        v0_32 = int56_32_to_s16_avx512<kBits>(lo0 + b32 * 16u, lo0 + lo4_b + b32 * kHiStep, m_lo);
                        v1_32 = int56_32_to_s16_avx512<kBits>(lo1 + b32 * 16u, lo1 + lo4_b + b32 * kHiStep, m_lo);
                        s0_0 = tp.gs0_step * static_cast<float>(p0[4u + b32 * 2u + 0u]);
                        s1_0 = tp.gs1_step * static_cast<float>(p1[4u + b32 * 2u + 0u]);
                        s0_1 = tp.gs0_step * static_cast<float>(p0[4u + b32 * 2u + 1u]);
                        s1_1 = tp.gs1_step * static_cast<float>(p1[4u + b32 * 2u + 1u]);
                        const float z0_0 = tp.gz0_step * static_cast<float>(static_cast<int8_t>(p0[4u + sc_b16 + b32 * 2u + 0u])) + 0.5f * s0_0;
                        const float z1_0 = tp.gz1_step * static_cast<float>(static_cast<int8_t>(p1[4u + sc_b16 + b32 * 2u + 0u])) + 0.5f * s1_0;
                        const float z0_1 = tp.gz0_step * static_cast<float>(static_cast<int8_t>(p0[4u + sc_b16 + b32 * 2u + 1u])) + 0.5f * s0_1;
                        const float z1_1 = tp.gz1_step * static_cast<float>(static_cast<int8_t>(p1[4u + sc_b16 + b32 * 2u + 1u])) + 0.5f * s1_1;
                        for (uint32_t j = 0u; j < nb_lim; ++j) {
                            z_lo[j] += tp.w0[j] * z0_0 + tp.w1[j] * z1_0;
                            z_hi[j] += tp.w0[j] * z0_1 + tp.w1[j] * z1_1;
                        }
                    }
                    const __m512i v_lo = interleave_2x16_s16(_mm512_castsi512_si256(v0_32), _mm512_castsi512_si256(v1_32));
                    const __m512i v_hi = interleave_2x16_s16(_mm512_extracti64x4_epi64(v0_32, 1), _mm512_extracti64x4_epi64(v1_32, 1));
                    if constexpr (!HI_PREC_Q) {
                        alignas(32) int32_t wpk0[MAX_NB], wpk1[MAX_NB];
                        alignas(32) float   wsc0[MAX_NB], wsc1[MAX_NB];
                        pack_w2_batch8_avx512(tp.w0, tp.w1, s0_0, s1_0, wpk0, wsc0);
                        pack_w2_batch8_avx512(tp.w0, tp.w1, s0_1, s1_1, wpk1, wsc1);
                        if constexpr (kFixed8) {
                            #pragma GCC unroll 8
                            for (uint32_t j = 0u; j < MAX_NB; ++j) {
                                o_lo[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_lo, _mm512_set1_epi32(wpk0[j]))), _mm512_set1_ps(wsc0[j]), o_lo[j]);
                                o_hi[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_hi, _mm512_set1_epi32(wpk1[j]))), _mm512_set1_ps(wsc1[j]), o_hi[j]);
                            }
                        } else {
                            for (uint32_t j = 0u; j < nb_lim; ++j) {
                                if (wsc0[j] > 0.0f) {
                                    o_lo[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_lo, _mm512_set1_epi32(wpk0[j]))), _mm512_set1_ps(wsc0[j]), o_lo[j]);
                                }
                                if (wsc1[j] > 0.0f) {
                                    o_hi[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_hi, _mm512_set1_epi32(wpk1[j]))), _mm512_set1_ps(wsc1[j]), o_hi[j]);
                                }
                            }
                        }
                    } else {
                        for (uint32_t j = 0u; j < nb_lim; ++j) {
                            {
                                const float we0 = tp.w0[j] * s0_0, we1 = tp.w1[j] * s1_0;
                                const float wmax = (we0 > we1) ? we0 : we1;
                                if (wmax > 0.0f) {
                                    const float winv = 32767.0f / wmax;
                                    const int32_t wh0 = _mm_cvtss_si32(_mm_set_ss(we0 * winv));
                                    const int32_t wh1 = _mm_cvtss_si32(_mm_set_ss(we1 * winv));
                                    const __m512i wpk = _mm512_set1_epi32((wh0 & 0xFFFF) | (wh1 << 16));
                                    const float wsc = wmax * (1.0f / 32767.0f);
                                    __m512 fv = _mm512_cvtepi32_ps(_mm512_madd_epi16(v_lo, wpk));
                                    const int32_t wl0 = _mm_cvtss_si32(_mm_set_ss((we0 - wh0 * wsc) * (winv * 32768.0f)));
                                    const int32_t wl1 = _mm_cvtss_si32(_mm_set_ss((we1 - wh1 * wsc) * (winv * 32768.0f)));
                                    const __m512i wpkl = _mm512_set1_epi32((wl0 & 0xFFFF) | (wl1 << 16));
                                    fv = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_lo, wpkl)), _mm512_set1_ps(1.0f / 32768.0f), fv);
                                    o_lo[j] = _mm512_fmadd_ps(fv, _mm512_set1_ps(wsc), o_lo[j]);
                                }
                            }
                            {
                                const float we0 = tp.w0[j] * s0_1, we1 = tp.w1[j] * s1_1;
                                const float wmax = (we0 > we1) ? we0 : we1;
                                if (wmax > 0.0f) {
                                    const float winv = 32767.0f / wmax;
                                    const int32_t wh0 = _mm_cvtss_si32(_mm_set_ss(we0 * winv));
                                    const int32_t wh1 = _mm_cvtss_si32(_mm_set_ss(we1 * winv));
                                    const __m512i wpk = _mm512_set1_epi32((wh0 & 0xFFFF) | (wh1 << 16));
                                    const float wsc = wmax * (1.0f / 32767.0f);
                                    __m512 fv = _mm512_cvtepi32_ps(_mm512_madd_epi16(v_hi, wpk));
                                    const int32_t wl0 = _mm_cvtss_si32(_mm_set_ss((we0 - wh0 * wsc) * (winv * 32768.0f)));
                                    const int32_t wl1 = _mm_cvtss_si32(_mm_set_ss((we1 - wh1 * wsc) * (winv * 32768.0f)));
                                    const __m512i wpkl = _mm512_set1_epi32((wl0 & 0xFFFF) | (wl1 << 16));
                                    fv = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_hi, wpkl)), _mm512_set1_ps(1.0f / 32768.0f), fv);
                                    o_hi[j] = _mm512_fmadd_ps(fv, _mm512_set1_ps(wsc), o_hi[j]);
                                }
                            }
                        }
                    }
                } else {
                    float s0 = 1.0f, s1 = 1.0f;
                    __m512i v0_32, v1_32;
                    if constexpr (DT == KVDType::Q8_INT8) {
                        uint16_t h_s0 = 0u, h_s1 = 0u;
                        std::memcpy(&h_s0, p0 + b32 * 2u, sizeof(uint16_t));
                        std::memcpy(&h_s1, p1 + b32 * 2u, sizeof(uint16_t));
                        s0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h_s0))));
                        s1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h_s1))));
                        v0_32 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + sc_b32_f16 + b32 * 32u)));
                        v1_32 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + sc_b32_f16 + b32 * 32u)));
                    } else if constexpr (DT == KVDType::MXFP4) {
                        s0 = cpu_kv_ue8m0_to_f32(p0[b32]);
                        s1 = cpu_kv_ue8m0_to_f32(p1[b32]);
                        v0_32 = fp4_32_to_s16_avx512(p0 + sc_b32 + b32 * 16u, lut_s8, m_lo);
                        v1_32 = fp4_32_to_s16_avx512(p1 + sc_b32 + b32 * 16u, lut_s8, m_lo);
                    } else if constexpr (DT == KVDType::FP8) {
                        v0_32 = fp8_32_to_s16_avx512(p0 + 4u + b32 * 32u, s0);
                        v1_32 = fp8_32_to_s16_avx512(p1 + 4u + b32 * 32u, s1);
                    } else { // MXFP8
                        v0_32 = fp8_32_to_s16_avx512(p0 + sc_b32 + b32 * 32u, s0); s0 *= cpu_kv_ue8m0_to_f32(p0[b32]);
                        v1_32 = fp8_32_to_s16_avx512(p1 + sc_b32 + b32 * 32u, s1); s1 *= cpu_kv_ue8m0_to_f32(p1[b32]);
                    }
                    const __m512i v_lo = interleave_2x16_s16(_mm512_castsi512_si256(v0_32), _mm512_castsi512_si256(v1_32));
                    const __m512i v_hi = interleave_2x16_s16(_mm512_extracti64x4_epi64(v0_32, 1), _mm512_extracti64x4_epi64(v1_32, 1));
                    alignas(32) int32_t wpk_arr[MAX_NB];
                    alignas(32) float   wsc_arr[MAX_NB];
                    pack_w2_batch8_avx512(tp.w0, tp.w1, s0, s1, wpk_arr, wsc_arr);
                    if constexpr (kFixed8) {
                        #pragma GCC unroll 8
                        for (uint32_t j = 0u; j < MAX_NB; ++j) {
                            const __m512i wpk = _mm512_set1_epi32(wpk_arr[j]);
                            const __m512  wsc = _mm512_set1_ps(wsc_arr[j]);
                            o_lo[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_lo, wpk)), wsc, o_lo[j]);
                            o_hi[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_hi, wpk)), wsc, o_hi[j]);
                        }
                    } else {
                        for (uint32_t j = 0u; j < nb_lim; ++j) {
                            if (wsc_arr[j] <= 0.0f) continue;
                            const __m512i wpk = _mm512_set1_epi32(wpk_arr[j]);
                            const __m512  wsc = _mm512_set1_ps(wsc_arr[j]);
                            o_lo[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_lo, wpk)), wsc, o_lo[j]);
                            o_hi[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_hi, wpk)), wsc, o_hi[j]);
                        }
                    }
                }
            }

            if (has_odd) {
                if constexpr (kPer16V) {
                    __m512i v0_32;
                    float s0, s1;
                    if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4) {
                        v0_32 = fp4_32_to_s16_avx512(p_odd + 4u + sc_b16 + b32 * 16u, lut_s8, m_lo);
                        s0 = cpu_kv_fp8_e4m3_pos_to_f32(p_odd[4u + b32 * 2u + 0u]);
                        s1 = cpu_kv_fp8_e4m3_pos_to_f32(p_odd[4u + b32 * 2u + 1u]);
                    } else if constexpr (DT == KVDType::Q8_INT4) {
                        v0_32 = fp4_32_to_s16_avx512(p_odd + 4u + 2u * sc_b16 + b32 * 16u, lut_e0m3, m_lo);
                        s0 = cpu_kv_fp8_e4m3_pos_to_f32(p_odd[4u + b32 * 2u + 0u]);
                        s1 = cpu_kv_fp8_e4m3_pos_to_f32(p_odd[4u + b32 * 2u + 1u]);
                        const float z0 = 7.0f * cpu_kv_fp8_e4m3_signed_to_f32(p_odd[4u + sc_b16 + b32 * 2u + 0u]);
                        const float z1 = 7.0f * cpu_kv_fp8_e4m3_signed_to_f32(p_odd[4u + sc_b16 + b32 * 2u + 1u]);
                        for (uint32_t j = 0u; j < nb_lim; ++j) {
                            z_lo[j] += w_odd[j] * z0;
                            z_hi[j] += w_odd[j] * z1;
                        }
                    } else {
                        constexpr int kBits = (DT == KVDType::Q8_INT5) ? 5 : 6;
                        constexpr uint32_t kHiStep = (kBits == 5) ? 4u : 8u;
                        const uint8_t* lo0 = p_odd + 4u + 2u * sc_b16;
                        v0_32 = int56_32_to_s16_avx512<kBits>(lo0 + b32 * 16u, lo0 + lo4_b + b32 * kHiStep, m_lo);
                        s0 = gs_odd * static_cast<float>(p_odd[4u + b32 * 2u + 0u]);
                        s1 = gs_odd * static_cast<float>(p_odd[4u + b32 * 2u + 1u]);
                        const float z0 = gz_odd * static_cast<float>(static_cast<int8_t>(p_odd[4u + sc_b16 + b32 * 2u + 0u])) + 0.5f * s0;
                        const float z1 = gz_odd * static_cast<float>(static_cast<int8_t>(p_odd[4u + sc_b16 + b32 * 2u + 1u])) + 0.5f * s1;
                        for (uint32_t j = 0u; j < nb_lim; ++j) {
                            z_lo[j] += w_odd[j] * z0;
                            z_hi[j] += w_odd[j] * z1;
                        }
                    }
                    const __m512 f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(v0_32)));
                    const __m512 f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v0_32, 1)));
                    for (uint32_t j = 0u; j < nb_lim; ++j) {
                        if (w_odd[j] <= 0.0f) continue;
                        o_lo[j] = _mm512_fmadd_ps(f_lo, _mm512_set1_ps(w_odd[j] * s0), o_lo[j]);
                        o_hi[j] = _mm512_fmadd_ps(f_hi, _mm512_set1_ps(w_odd[j] * s1), o_hi[j]);
                    }
                } else {
                    float s0 = 1.0f;
                    __m512i v0_32;
                    if constexpr (DT == KVDType::Q8_INT8) {
                        uint16_t h_s0 = 0u;
                        std::memcpy(&h_s0, p_odd + b32 * 2u, sizeof(uint16_t));
                        s0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h_s0))));
                        v0_32 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_odd + sc_b32_f16 + b32 * 32u)));
                    } else if constexpr (DT == KVDType::MXFP4) {
                        s0 = cpu_kv_ue8m0_to_f32(p_odd[b32]);
                        v0_32 = fp4_32_to_s16_avx512(p_odd + sc_b32 + b32 * 16u, lut_s8, m_lo);
                    } else if constexpr (DT == KVDType::FP8) {
                        v0_32 = fp8_32_to_s16_avx512(p_odd + 4u + b32 * 32u, s0);
                    } else {
                        v0_32 = fp8_32_to_s16_avx512(p_odd + sc_b32 + b32 * 32u, s0); s0 *= cpu_kv_ue8m0_to_f32(p_odd[b32]);
                    }
                    const __m512 f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(v0_32)));
                    const __m512 f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v0_32, 1)));
                    for (uint32_t j = 0u; j < nb_lim; ++j) {
                        if (w_odd[j] <= 0.0f) continue;
                        const __m512 ws = _mm512_set1_ps(w_odd[j] * s0);
                        o_lo[j] = _mm512_fmadd_ps(f_lo, ws, o_lo[j]);
                        o_hi[j] = _mm512_fmadd_ps(f_hi, ws, o_hi[j]);
                    }
                }
            }

            for (uint32_t j = 0u; j < nb_lim; ++j) {
                if constexpr (kHasZeroV) {
                    o_lo[j] = _mm512_add_ps(o_lo[j], _mm512_set1_ps(z_lo[j]));
                    o_hi[j] = _mm512_add_ps(o_hi[j], _mm512_set1_ps(z_hi[j]));
                }
                _mm512_storeu_ps(out_o[j] + (b32 * 2u + 0u) * 16u, o_lo[j]);
                _mm512_storeu_ps(out_o[j] + (b32 * 2u + 1u) * 16u, o_hi[j]);
            }
        }
    };

    for (uint32_t t0 = 0u; t0 < span; t0 += kVTile) {
        const uint32_t t1 = (t0 + kVTile < span) ? (t0 + kVTile) : span;
        uint32_t n_pairs = 0u;
        uint32_t si = t0;
        for (; si + 2u <= t1; si += 2u) {
            const uint8_t* p0 = v_base + static_cast<std::size_t>(si + 0u) * v_tok_step;
            const uint8_t* p1 = p0 + v_tok_step;
            float h0 = 1.0f, h1 = 1.0f;
            float gs0_step = 0.0f, gz0_step = 0.0f, gs1_step = 0.0f, gz1_step = 0.0f;
            if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4 || DT == KVDType::FP8 || DT == KVDType::Q8_INT4) {
                std::memcpy(&h0, p0, sizeof(float));
                std::memcpy(&h1, p1, sizeof(float));
                if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4) { h0 *= 0.5f; h1 *= 0.5f; }
            } else if constexpr (DT == KVDType::MXFP4) {
                h0 = 0.5f; h1 = 0.5f;
            } else if constexpr (kIsInt56) {
                constexpr float kInvLevels = (DT == KVDType::Q8_INT5) ? (1.0f / 32.0f) : (1.0f / 64.0f);
                uint32_t hdr0 = 0u, hdr1 = 0u;
                std::memcpy(&hdr0, p0, sizeof(uint32_t));
                std::memcpy(&hdr1, p1, sizeof(uint32_t));
                alignas(16) float hf0[4], hf1[4];
                _mm_store_ps(hf0, _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(hdr0))));
                _mm_store_ps(hf1, _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(hdr1))));
                gs0_step = hf0[0] * (kInvLevels * (1.0f / 255.0f));
                gz0_step = hf0[1] * (1.0f / 127.0f);
                gs1_step = hf1[0] * (kInvLevels * (1.0f / 255.0f));
                gz1_step = hf1[1] * (1.0f / 127.0f);
            }
            VTilePair& tp = pairs[n_pairs];
            bool any_nz = false;
            for (uint32_t j = 0u; j < nb; ++j) {
                tp.w0[j] = scores_buf[j * span + si + 0u] * h0;
                tp.w1[j] = scores_buf[j * span + si + 1u] * h1;
                if (tp.w0[j] > 0.0f || tp.w1[j] > 0.0f) any_nz = true;
            }
            for (uint32_t j = nb; j < MAX_NB; ++j) { tp.w0[j] = 0.0f; tp.w1[j] = 0.0f; }
            if (any_nz) {
                tp.p0 = p0; tp.p1 = p1;
                tp.gs0_step = gs0_step; tp.gz0_step = gz0_step;
                tp.gs1_step = gs1_step; tp.gz1_step = gz1_step;
                ++n_pairs;
            }
        }
        bool has_odd = false;
        const uint8_t* p_odd = nullptr;
        float gs_odd = 0.0f, gz_odd = 0.0f;
        alignas(32) float w_odd[MAX_NB] = {};
        if (si < t1) {
            p_odd = v_base + static_cast<std::size_t>(si) * v_tok_step;
            float h0 = 1.0f;
            if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4 || DT == KVDType::FP8 || DT == KVDType::Q8_INT4) {
                std::memcpy(&h0, p_odd, sizeof(float));
                if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4) h0 *= 0.5f;
            } else if constexpr (DT == KVDType::MXFP4) {
                h0 = 0.5f;
            } else if constexpr (kIsInt56) {
                constexpr float kInvLevels = (DT == KVDType::Q8_INT5) ? (1.0f / 32.0f) : (1.0f / 64.0f);
                uint32_t hdr0 = 0u;
                std::memcpy(&hdr0, p_odd, sizeof(uint32_t));
                alignas(16) float hf0[4];
                _mm_store_ps(hf0, _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(hdr0))));
                gs_odd = hf0[0] * (kInvLevels * (1.0f / 255.0f));
                gz_odd = hf0[1] * (1.0f / 127.0f);
            }
            for (uint32_t j = 0u; j < nb; ++j) {
                w_odd[j] = scores_buf[j * span + si] * h0;
                if (w_odd[j] > 0.0f) has_odd = true;
            }
        }
        if (n_pairs == 0u && !has_odd) continue;
        if (nb == MAX_NB) {
            run_b32_tile.template operator()<MAX_NB>(n_pairs, has_odd, p_odd, gs_odd, gz_odd, w_odd);
        } else {
            run_b32_tile.template operator()<0u>(n_pairs, has_odd, p_odd, gs_odd, gz_odd, w_odd);
        }
        o_initialized = true;
    }

    if (!o_initialized) {
        for (uint32_t j = 0u; j < nb; ++j) {
            for (uint32_t b = 0u; b < n16; ++b) {
                _mm512_storeu_ps(out_o[j] + b * 16u, _mm512_setzero_ps());
            }
        }
    }
}

template <KVDType DT>
__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
static inline float attention_scores_fp_vnni_avx512(const float* __restrict q,
                                                    const uint8_t* __restrict k_bytes,
                                                    std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                    uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                                    float scale, float softcap, float* __restrict scores) noexcept {
    constexpr bool kPer16 = (DT == KVDType::NVFP4);
    const uint32_t n32    = hd >> 5u;
    const uint32_t sc_b16 = (((hd + 15u) >> 4u) + 3u) & ~3u;
    const uint32_t sc_b32 = (((hd + 31u) >> 5u) + 3u) & ~3u;
    const uint32_t sc_b32_f16 = ((((hd + 31u) >> 5u) * 2u) + 3u) & ~3u;
    alignas(64) __m512i q_zmm[16];
    alignas(64) float   q_d[32];
    quantize_q_32_s16_avx512(q, hd, q_zmm, q_d, kPer16);

    const __m128i lut_s8 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m_lo   = _mm_set1_epi8(0x0F);
    float max_s = -std::numeric_limits<float>::infinity();
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;

    for (uint32_t tk = min_kv; tk < max_kv; ++tk, kp += tok_step) {
        float h_sc = 1.0f;
        if constexpr (DT == KVDType::NVFP4 || DT == KVDType::FP8) {
            std::memcpy(&h_sc, kp, sizeof(float));
            if constexpr (DT == KVDType::NVFP4) h_sc *= 0.5f;
        } else if constexpr (DT == KVDType::MXFP4) {
            h_sc = 0.5f;
        }
        float dot_tot = 0.0f;
        for (uint32_t b32 = 0u; b32 < n32; ++b32) {
            if constexpr (DT == KVDType::NVFP4) {
                const float sc0 = cpu_kv_fp8_e4m3_pos_to_f32(kp[4u + b32 * 2u + 0u]);
                const float sc1 = cpu_kv_fp8_e4m3_pos_to_f32(kp[4u + b32 * 2u + 1u]);
                const __m512i k512 = fp4_32_to_s16_avx512(kp + 4u + sc_b16 + b32 * 16u, lut_s8, m_lo);
                const __m512i prod = _mm512_madd_epi16(k512, q_zmm[b32]);
                const float d0 = static_cast<float>(hsum8_i32_avx512(_mm512_castsi512_si256(prod)));
                const float d1 = static_cast<float>(hsum8_i32_avx512(_mm512_extracti64x4_epi64(prod, 1)));
                dot_tot += d0 * (q_d[b32 * 2u + 0u] * sc0) + d1 * (q_d[b32 * 2u + 1u] * sc1);
            } else {
                float sc32 = 1.0f;
                __m512i k512;
                if constexpr (DT == KVDType::Q8_NVFP4) {
                    uint16_t sc_h = 0u;
                    std::memcpy(&sc_h, kp + b32 * 2u, sizeof(uint16_t));
                    sc32 = f16_to_f32(sc_h);
                    k512 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp + sc_b32_f16 + b32 * 32u)));
                } else if constexpr (DT == KVDType::MXFP4) {
                    sc32 = cpu_kv_ue8m0_to_f32(kp[b32]);
                    k512 = fp4_32_to_s16_avx512(kp + sc_b32 + b32 * 16u, lut_s8, m_lo);
                } else if constexpr (DT == KVDType::FP8) {
                    k512 = fp8_32_to_s16_avx512(kp + 4u + b32 * 32u, sc32);
                } else {
                    k512 = fp8_32_to_s16_avx512(kp + sc_b32 + b32 * 32u, sc32);
                    sc32 *= cpu_kv_ue8m0_to_f32(kp[b32]);
                }
                dot_tot += static_cast<float>(_mm512_reduce_add_epi32(_mm512_madd_epi16(k512, q_zmm[b32]))) * (q_d[b32] * sc32);
            }
        }
        float sc = dot_tot * (h_sc * scale);
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
    }
    return max_s;
}

template <KVDType DT>
__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
static inline void attention_accum_v_fp_vnni_avx512(float* __restrict o_vec,
                                                    const float* __restrict scores, float inv,
                                                    const uint8_t* __restrict v_bytes,
                                                    std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                    uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const uint32_t n32    = hd >> 5u;
    const uint32_t n16    = hd >> 4u;
    const uint32_t sc_b16 = (((hd + 15u) >> 4u) + 3u) & ~3u;
    const uint32_t sc_b32 = (((hd + 31u) >> 5u) + 3u) & ~3u;
    const __m128i lut_s8 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m_lo   = _mm_set1_epi8(0x0F);

    __m512 o_acc[32];
    for (uint32_t b = 0u; b < n16; ++b) o_acc[b] = _mm512_setzero_ps();

    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    uint32_t tk = min_kv;

    for (; tk + 2u <= max_kv; tk += 2u, vp += tok_step * 2u) {
        const uint8_t* p0 = vp;
        const uint8_t* p1 = vp + tok_step;
        float h0 = 1.0f, h1 = 1.0f;
        if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4 || DT == KVDType::FP8) {
            std::memcpy(&h0, p0, sizeof(float));
            std::memcpy(&h1, p1, sizeof(float));
            if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4) { h0 *= 0.5f; h1 *= 0.5f; }
        } else if constexpr (DT == KVDType::MXFP4) {
            h0 = 0.5f; h1 = 0.5f;
        }
        const float w0 = scores[tk + 0u] * inv * h0;
        const float w1 = scores[tk + 1u] * inv * h1;
        if (w0 <= 0.0f && w1 <= 0.0f) continue;

        for (uint32_t b32 = 0u; b32 < n32; ++b32) {
            if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4) {
                const __m512i v0_32 = fp4_32_to_s16_avx512(p0 + 4u + sc_b16 + b32 * 16u, lut_s8, m_lo);
                const __m512i v1_32 = fp4_32_to_s16_avx512(p1 + 4u + sc_b16 + b32 * 16u, lut_s8, m_lo);
                const __m512i v_lo  = interleave_2x16_s16(_mm512_castsi512_si256(v0_32), _mm512_castsi512_si256(v1_32));
                const __m512i v_hi  = interleave_2x16_s16(_mm512_extracti64x4_epi64(v0_32, 1), _mm512_extracti64x4_epi64(v1_32, 1));
                const float s0_0 = cpu_kv_fp8_e4m3_pos_to_f32(p0[4u + b32 * 2u + 0u]);
                const float s1_0 = cpu_kv_fp8_e4m3_pos_to_f32(p1[4u + b32 * 2u + 0u]);
                const float s0_1 = cpu_kv_fp8_e4m3_pos_to_f32(p0[4u + b32 * 2u + 1u]);
                const float s1_1 = cpu_kv_fp8_e4m3_pos_to_f32(p1[4u + b32 * 2u + 1u]);
                {
                    const float we0 = w0 * s0_0, we1 = w1 * s1_0;
                    const float wmax = (we0 > we1) ? we0 : we1;
                    if (wmax > 0.0f) {
                        const float winv = 32767.0f / wmax;
                        const int32_t wh0 = _mm_cvtss_si32(_mm_set_ss(we0 * winv));
                        const int32_t wh1 = _mm_cvtss_si32(_mm_set_ss(we1 * winv));
                        const __m512i wpk = _mm512_set1_epi32((wh0 & 0xFFFF) | (wh1 << 16));
                        o_acc[b32 * 2u + 0u] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_lo, wpk)),
                                                               _mm512_set1_ps(wmax * (1.0f / 32767.0f)), o_acc[b32 * 2u + 0u]);
                    }
                }
                {
                    const float we0 = w0 * s0_1, we1 = w1 * s1_1;
                    const float wmax = (we0 > we1) ? we0 : we1;
                    if (wmax > 0.0f) {
                        const float winv = 32767.0f / wmax;
                        const int32_t wh0 = _mm_cvtss_si32(_mm_set_ss(we0 * winv));
                        const int32_t wh1 = _mm_cvtss_si32(_mm_set_ss(we1 * winv));
                        const __m512i wpk = _mm512_set1_epi32((wh0 & 0xFFFF) | (wh1 << 16));
                        o_acc[b32 * 2u + 1u] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_hi, wpk)),
                                                               _mm512_set1_ps(wmax * (1.0f / 32767.0f)), o_acc[b32 * 2u + 1u]);
                    }
                }
            } else {
                float s0 = 1.0f, s1 = 1.0f;
                __m512i v0_32, v1_32;
                if constexpr (DT == KVDType::MXFP4) {
                    s0 = cpu_kv_ue8m0_to_f32(p0[b32]);
                    s1 = cpu_kv_ue8m0_to_f32(p1[b32]);
                    v0_32 = fp4_32_to_s16_avx512(p0 + sc_b32 + b32 * 16u, lut_s8, m_lo);
                    v1_32 = fp4_32_to_s16_avx512(p1 + sc_b32 + b32 * 16u, lut_s8, m_lo);
                } else if constexpr (DT == KVDType::FP8) {
                    v0_32 = fp8_32_to_s16_avx512(p0 + 4u + b32 * 32u, s0);
                    v1_32 = fp8_32_to_s16_avx512(p1 + 4u + b32 * 32u, s1);
                } else {
                    v0_32 = fp8_32_to_s16_avx512(p0 + sc_b32 + b32 * 32u, s0); s0 *= cpu_kv_ue8m0_to_f32(p0[b32]);
                    v1_32 = fp8_32_to_s16_avx512(p1 + sc_b32 + b32 * 32u, s1); s1 *= cpu_kv_ue8m0_to_f32(p1[b32]);
                }
                const float we0 = w0 * s0, we1 = w1 * s1;
                const float wmax = (we0 > we1) ? we0 : we1;
                if (wmax <= 0.0f) continue;
                const float winv = 32767.0f / wmax;
                const int32_t wh0 = _mm_cvtss_si32(_mm_set_ss(we0 * winv));
                const int32_t wh1 = _mm_cvtss_si32(_mm_set_ss(we1 * winv));
                const __m512i wpk = _mm512_set1_epi32((wh0 & 0xFFFF) | (wh1 << 16));
                const __m512  wsc = _mm512_set1_ps(wmax * (1.0f / 32767.0f));
                const __m512i v_lo = interleave_2x16_s16(_mm512_castsi512_si256(v0_32), _mm512_castsi512_si256(v1_32));
                const __m512i v_hi = interleave_2x16_s16(_mm512_extracti64x4_epi64(v0_32, 1), _mm512_extracti64x4_epi64(v1_32, 1));
                o_acc[b32 * 2u + 0u] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_lo, wpk)), wsc, o_acc[b32 * 2u + 0u]);
                o_acc[b32 * 2u + 1u] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(v_hi, wpk)), wsc, o_acc[b32 * 2u + 1u]);
            }
        }
    }
    for (; tk < max_kv; ++tk, vp += tok_step) {
        float h0 = 1.0f;
        if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4 || DT == KVDType::FP8) {
            std::memcpy(&h0, vp, sizeof(float));
            if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4) h0 *= 0.5f;
        } else if constexpr (DT == KVDType::MXFP4) {
            h0 = 0.5f;
        }
        const float w_tok = scores[tk] * inv * h0;
        if (w_tok <= 0.0f) continue;
        for (uint32_t b32 = 0u; b32 < n32; ++b32) {
            if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4) {
                const __m512i v0_32 = fp4_32_to_s16_avx512(vp + 4u + sc_b16 + b32 * 16u, lut_s8, m_lo);
                const float s0 = cpu_kv_fp8_e4m3_pos_to_f32(vp[4u + b32 * 2u + 0u]);
                const float s1 = cpu_kv_fp8_e4m3_pos_to_f32(vp[4u + b32 * 2u + 1u]);
                o_acc[b32 * 2u + 0u] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(v0_32))),
                                                       _mm512_set1_ps(w_tok * s0), o_acc[b32 * 2u + 0u]);
                o_acc[b32 * 2u + 1u] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v0_32, 1))),
                                                       _mm512_set1_ps(w_tok * s1), o_acc[b32 * 2u + 1u]);
            } else {
                float s0 = 1.0f;
                __m512i v0_32;
                if constexpr (DT == KVDType::MXFP4) {
                    s0 = cpu_kv_ue8m0_to_f32(vp[b32]);
                    v0_32 = fp4_32_to_s16_avx512(vp + sc_b32 + b32 * 16u, lut_s8, m_lo);
                } else if constexpr (DT == KVDType::FP8) {
                    v0_32 = fp8_32_to_s16_avx512(vp + 4u + b32 * 32u, s0);
                } else {
                    v0_32 = fp8_32_to_s16_avx512(vp + sc_b32 + b32 * 32u, s0); s0 *= cpu_kv_ue8m0_to_f32(vp[b32]);
                }
                const __m512 ws = _mm512_set1_ps(w_tok * s0);
                o_acc[b32 * 2u + 0u] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(v0_32))), ws, o_acc[b32 * 2u + 0u]);
                o_acc[b32 * 2u + 1u] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v0_32, 1))), ws, o_acc[b32 * 2u + 1u]);
            }
        }
    }
    for (uint32_t b = 0u; b < n16; ++b) _mm512_storeu_ps(o_vec + b * 16u, o_acc[b]);
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
static inline void attention_accum_v_int4_1p_avx512(float* __restrict o_vec,
                                                   const float* __restrict scores, float inv,
                                                   const uint8_t* __restrict v_bytes,
                                                   std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                   uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const uint32_t n16 = hd >> 4u;
    const uint32_t sc_b16 = (((hd + 15u) >> 4u) + 3u) & ~3u;
    const __m128i lut_e0m3 = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, -1, -2, -3, -4, -5, -6, -7);
    const __m128i m_lo     = _mm_set1_epi8(0x0F);
    __m512 o_acc[32];
    float z_acc[32];
    for (uint32_t b = 0u; b < n16; ++b) { o_acc[b] = _mm512_setzero_ps(); z_acc[b] = 0.0f; }

    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk, vp += tok_step) {
        float g = 0.0f;
        std::memcpy(&g, vp, sizeof(float));
        const float w_tok = scores[tk] * inv * g;
        if (w_tok <= 0.0f) continue;
        const float w_z7 = w_tok * 7.0f;
        const uint8_t* s0_p = vp + 4u;
        const uint8_t* zc_p = s0_p + sc_b16;
        const uint8_t* p0_p = zc_p + sc_b16;
        for (uint32_t b = 0u; b < n16; ++b) {
            const __m128i r0  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0_p + b * 8u));
            const __m128i nb0 = _mm_unpacklo_epi8(_mm_and_si128(r0, m_lo), _mm_and_si128(_mm_srli_epi16(r0, 4), m_lo));
            const __m512i i0  = _mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut_e0m3, nb0));
            const float e0    = w_tok * cpu_kv_fp8_e4m3_pos_to_f32(s0_p[b]);
            z_acc[b]         += w_z7 * cpu_kv_fp8_e4m3_signed_to_f32(zc_p[b]);
            o_acc[b] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i0), _mm512_set1_ps(e0), o_acc[b]);
        }
    }
    for (uint32_t b = 0u; b < n16; ++b) {
        _mm512_storeu_ps(o_vec + b * 16u, _mm512_add_ps(o_acc[b], _mm512_set1_ps(z_acc[b])));
    }
}

template <int BITS>
__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
static inline void attention_accum_v_int56_avx512(float* __restrict o_vec,
                                                  const float* __restrict scores, float inv,
                                                  const uint8_t* __restrict v_bytes,
                                                  std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                  uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    static_assert(BITS == 5 || BITS == 6);
    constexpr int32_t kHalf = 1 << (BITS - 1);
    constexpr float kInvLevels = 1.0f / static_cast<float>(1 << BITS);
    const uint32_t n16 = hd >> 4u;
    const uint32_t sc_b16 = (((hd + 15u) >> 4u) + 3u) & ~3u;
    const uint32_t lo4_b  = (((hd + 1u) >> 1u) + 3u) & ~3u;
    const __m128i m_lo    = _mm_set1_epi8(0x0F);
    const __m512i v_half  = _mm512_set1_epi32(kHalf);
    const __m512i v_sh5   = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i v_sh6   = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i v_m1    = _mm512_set1_epi32(1);
    const __m512i v_m3    = _mm512_set1_epi32(3);
    __m512 o_acc[32];
    float z_acc[32];
    for (uint32_t b = 0u; b < n16; ++b) { o_acc[b] = _mm512_setzero_ps(); z_acc[b] = 0.0f; }

    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk, vp += tok_step) {
        const float w_tok = scores[tk] * inv;
        if (w_tok <= 0.0f) continue;
        uint32_t hdr = 0u;
        std::memcpy(&hdr, vp, sizeof(uint32_t));
        const float gs_step = f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (kInvLevels * (1.0f / 255.0f));
        const float gz_step = f16_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
        const uint8_t* su_p = vp + 4u;
        const int8_t*  zi_p = reinterpret_cast<const int8_t*>(su_p + sc_b16);
        const uint8_t* lo_p = vp + 4u + 2u * sc_b16;
        const uint8_t* hi_p = lo_p + lo4_b;
        for (uint32_t b = 0u; b < n16; ++b) {
            const float sc = gs_step * static_cast<float>(su_p[b]);
            const float z_eff = gz_step * static_cast<float>(zi_p[b]) + 0.5f * sc;
            z_acc[b] += w_tok * z_eff;
            const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lo_p + b * 8u));
            const __m128i nb = _mm_unpacklo_epi8(_mm_and_si128(r0, m_lo), _mm_and_si128(_mm_srli_epi16(r0, 4), m_lo));
            const __m512i lo32 = _mm512_cvtepu8_epi32(nb);
            __m512i hi32;
            if constexpr (BITS == 5) {
                uint16_t h16 = 0u;
                std::memcpy(&h16, hi_p + b * 2u, sizeof(uint16_t));
                hi32 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int32_t>(h16)), v_sh5), v_m1);
            } else {
                uint32_t h32 = 0u;
                std::memcpy(&h32, hi_p + b * 4u, sizeof(uint32_t));
                hi32 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int32_t>(h32)), v_sh6), v_m3);
            }
            const __m512i qi = _mm512_sub_epi32(_mm512_or_si512(lo32, _mm512_slli_epi32(hi32, 4)), v_half);
            o_acc[b] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(qi), _mm512_set1_ps(w_tok * sc), o_acc[b]);
        }
    }
    for (uint32_t b = 0u; b < n16; ++b) {
        _mm512_storeu_ps(o_vec + b * 16u, _mm512_add_ps(o_acc[b], _mm512_set1_ps(z_acc[b])));
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
static inline void attention_accum_v_q8_blk32_avx512(float* __restrict o_vec,
                                                     const float* __restrict scores, float inv,
                                                     const uint8_t* __restrict v_bytes,
                                                     std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                     uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const uint32_t n32 = hd >> 5u;
    const uint32_t sc_b = ((n32 * 2u) + 3u) & ~3u;
    __m512 o_acc[32];
    for (uint32_t b = 0u; b < (hd >> 4u); ++b) o_acc[b] = _mm512_setzero_ps();
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk, vp += tok_step) {
        const float w_tok = scores[tk] * inv;
        if (w_tok <= 0.0f) continue;
        const auto* sc_h = reinterpret_cast<const uint16_t*>(vp);
        const auto* qs   = reinterpret_cast<const int8_t*>(vp + sc_b);
        for (uint32_t b = 0u; b < n32; ++b) {
            const __m512 e0 = _mm512_set1_ps(w_tok * f16_to_f32(sc_h[b]));
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + (b << 5u)));
            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + (b << 5u) + 16u));
            o_acc[b * 2u + 0u] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), e0, o_acc[b * 2u + 0u]);
            o_acc[b * 2u + 1u] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), e0, o_acc[b * 2u + 1u]);
        }
    }
    for (uint32_t b = 0u; b < (hd >> 4u); ++b) _mm512_storeu_ps(o_vec + b * 16u, o_acc[b]);
}

template <bool IS_J2P>
__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
static inline void attention_accum_v_int4_2p_avx512(float* __restrict o_vec,
                                                   const float* __restrict scores, float inv,
                                                   const uint8_t* __restrict v_bytes,
                                                   std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                   uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const uint32_t n16 = hd >> 4u;
    const uint32_t sc_b16 = (((hd + 15u) >> 4u) + 3u) & ~3u;
    const uint32_t dat_b  = (((hd + 1u) >> 1u) + 3u) & ~3u;
    const __m128i lut_e0m3 = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, -1, -2, -3, -4, -5, -6, -7);
    const __m128i m_lo     = _mm_set1_epi8(0x0F);
    const __m512i v15      = _mm512_set1_epi32(15);
    __m512 o_acc[32];
    for (uint32_t b = 0u; b < n16; ++b) o_acc[b] = _mm512_setzero_ps();

    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk, vp += tok_step) {
        float g = 0.0f;
        std::memcpy(&g, vp, sizeof(float));
        const float w_tok = scores[tk] * inv * g;
        if (w_tok <= 0.0f) continue;
        const uint8_t* s0_p = vp + 4u;
        const uint8_t* s1_p = IS_J2P ? (s0_p + sc_b16) : s0_p;
        const uint8_t* p0_p = vp + 4u + (IS_J2P ? (2u * sc_b16) : sc_b16);
        const uint8_t* p1_p = p0_p + dat_b;
        for (uint32_t b = 0u; b < n16; ++b) {
            const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0_p + b * 8u));
            const __m128i nb0 = _mm_unpacklo_epi8(_mm_and_si128(r0, m_lo), _mm_and_si128(_mm_srli_epi16(r0, 4), m_lo));
            const __m512i i0 = _mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut_e0m3, nb0));
            const __m128i r1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1_p + b * 8u));
            const __m128i nb1 = _mm_unpacklo_epi8(_mm_and_si128(r1, m_lo), _mm_and_si128(_mm_srli_epi16(r1, 4), m_lo));
            const __m512i i1 = _mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut_e0m3, nb1));
            if constexpr (!IS_J2P) {
                const __m512i comb = _mm512_add_epi32(_mm512_mullo_epi32(i0, v15), i1);
                const float eff = w_tok * cpu_kv_fp8_e4m3_pos_to_f32(s0_p[b]) * (1.0f / 15.0f);
                o_acc[b] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(comb), _mm512_set1_ps(eff), o_acc[b]);
            } else {
                const float e0 = w_tok * cpu_kv_fp8_e4m3_pos_to_f32(s0_p[b]);
                const float e1 = w_tok * cpu_kv_fp8_e4m3_pos_to_f32(s1_p[b]) * 0.0625f;
                o_acc[b] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i0), _mm512_set1_ps(e0), o_acc[b]);
                o_acc[b] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i1), _mm512_set1_ps(e1), o_acc[b]);
            }
        }
    }
    for (uint32_t b = 0u; b < n16; ++b) _mm512_storeu_ps(o_vec + b * 16u, o_acc[b]);
}

__attribute__((target("avx2,fma")))
static inline float attention_scores_q8_blk32_avx2(const float* __restrict q_vec,
                                                   const uint8_t* __restrict k_bytes,
                                                   std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                   uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                                   float scale, float softcap, float* __restrict scores) noexcept {
    const uint32_t n32 = hd >> 5u;
    const uint32_t sc_b = ((n32 * 2u) + 3u) & ~3u;
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    float max_s = -std::numeric_limits<float>::infinity();
    for (uint32_t tk = min_kv; tk < max_kv; ++tk, kp += tok_step) {
        const auto* sc_h = reinterpret_cast<const uint16_t*>(kp);
        const auto* qs   = reinterpret_cast<const int8_t*>(kp + sc_b);
        __m256 tot = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < n32; ++b) {
            const float bsc = f16_to_f32(sc_h[b]);
            const uint32_t d0 = b << 5u;
            const __m128i k0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + d0));
            const __m128i k1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + d0 + 16u));
            __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(q_vec + d0 +  0u), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k0)));
            __m256 p1 = _mm256_mul_ps(_mm256_loadu_ps(q_vec + d0 +  8u), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k0, 8))));
            p0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d0 + 16u), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k1)), p0);
            p1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_vec + d0 + 24u), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k1, 8))), p1);
            tot = _mm256_fmadd_ps(_mm256_add_ps(p0, p1), _mm256_set1_ps(bsc), tot);
        }
        float sc = hsum256_attn(tot) * scale;
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
    }
    return max_s;
}

__attribute__((target("avx2,fma")))
static inline void attention_accum_v_int4_1p_avx2(float* __restrict o_vec,
                                                  const float* __restrict scores, float inv,
                                                  const uint8_t* __restrict v_bytes,
                                                  std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                  uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const uint32_t n16 = hd >> 4u;
    const uint32_t sc_b16 = (((hd + 15u) >> 4u) + 3u) & ~3u;
    const __m128i lut_sm = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, -1, -2, -3, -4, -5, -6, -7);
    const __m128i m_lo   = _mm_set1_epi8(0x0F);
    std::fill_n(o_vec, hd, 0.0f);
    float z_acc[32] = {};

    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk, vp += tok_step) {
        float g = 0.0f;
        std::memcpy(&g, vp, sizeof(float));
        const float w_tok = scores[tk] * inv * g;
        if (w_tok <= 0.0f) continue;
        const uint8_t* s0_p = vp + 4u;
        const uint8_t* zc_p = s0_p + sc_b16;
        const uint8_t* p0_p = zc_p + sc_b16;
        for (uint32_t b = 0u; b < n16; ++b) {
            const __m128i r0    = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0_p + b * 8u));
            const __m128i nb0   = _mm_unpacklo_epi8(_mm_and_si128(r0, m_lo), _mm_and_si128(_mm_srli_epi16(r0, 4), m_lo));
            const __m128i s0_16 = _mm_shuffle_epi8(lut_sm, nb0);
            const __m256i i0_lo = _mm256_cvtepi8_epi32(s0_16);
            const __m256i i0_hi = _mm256_cvtepi8_epi32(_mm_srli_si128(s0_16, 8));
            const __m256 e0 = _mm256_set1_ps(w_tok * cpu_kv_fp8_e4m3_pos_to_f32(s0_p[b]));
            z_acc[b] += w_tok * 7.0f * cpu_kv_fp8_e4m3_signed_to_f32(zc_p[b]);
            float* dst = o_vec + b * 16u;
            _mm256_storeu_ps(dst,      _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0_lo), e0, _mm256_loadu_ps(dst)));
            _mm256_storeu_ps(dst + 8u, _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0_hi), e0, _mm256_loadu_ps(dst + 8u)));
        }
    }
    for (uint32_t b = 0u; b < n16; ++b) {
        const __m256 zv = _mm256_set1_ps(z_acc[b]);
        float* dst = o_vec + b * 16u;
        _mm256_storeu_ps(dst,      _mm256_add_ps(_mm256_loadu_ps(dst),      zv));
        _mm256_storeu_ps(dst + 8u, _mm256_add_ps(_mm256_loadu_ps(dst + 8u), zv));
    }
}

template <int BITS>
__attribute__((target("avx2,fma")))
static inline void attention_accum_v_int56_avx2(float* __restrict o_vec,
                                                const float* __restrict scores, float inv,
                                                const uint8_t* __restrict v_bytes,
                                                std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    static_assert(BITS == 5 || BITS == 6);
    constexpr int32_t kHalf = 1 << (BITS - 1);
    constexpr float kInvLevels = 1.0f / static_cast<float>(1 << BITS);
    const uint32_t n16 = hd >> 4u;
    const uint32_t sc_b16 = (((hd + 15u) >> 4u) + 3u) & ~3u;
    const uint32_t lo4_b  = (((hd + 1u) >> 1u) + 3u) & ~3u;
    const __m128i m_lo    = _mm_set1_epi8(0x0F);
    const __m256i v_half  = _mm256_set1_epi32(kHalf);
    const __m256i v_sh5_0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i v_sh5_1 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    const __m256i v_sh6_0 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i v_sh6_1 = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
    const __m256i v_m1    = _mm256_set1_epi32(1);
    const __m256i v_m3    = _mm256_set1_epi32(3);
    std::fill_n(o_vec, hd, 0.0f);
    float z_acc[32] = {};

    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk, vp += tok_step) {
        const float w_tok = scores[tk] * inv;
        if (w_tok <= 0.0f) continue;
        uint32_t hdr = 0u;
        std::memcpy(&hdr, vp, sizeof(uint32_t));
        const float gs_step = f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (kInvLevels * (1.0f / 255.0f));
        const float gz_step = f16_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
        const uint8_t* su_p = vp + 4u;
        const int8_t*  zi_p = reinterpret_cast<const int8_t*>(su_p + sc_b16);
        const uint8_t* lo_p = vp + 4u + 2u * sc_b16;
        const uint8_t* hi_p = lo_p + lo4_b;
        for (uint32_t b = 0u; b < n16; ++b) {
            const float sc = gs_step * static_cast<float>(su_p[b]);
            z_acc[b] += w_tok * (gz_step * static_cast<float>(zi_p[b]) + 0.5f * sc);
            const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lo_p + b * 8u));
            const __m128i nb = _mm_unpacklo_epi8(_mm_and_si128(r0, m_lo), _mm_and_si128(_mm_srli_epi16(r0, 4), m_lo));
            const __m256i lo_0 = _mm256_cvtepu8_epi32(nb);
            const __m256i lo_1 = _mm256_cvtepu8_epi32(_mm_srli_si128(nb, 8));
            __m256i hi_0, hi_1;
            if constexpr (BITS == 5) {
                uint16_t h16 = 0u;
                std::memcpy(&h16, hi_p + b * 2u, sizeof(uint16_t));
                const __m256i hv = _mm256_set1_epi32(static_cast<int32_t>(h16));
                hi_0 = _mm256_and_si256(_mm256_srlv_epi32(hv, v_sh5_0), v_m1);
                hi_1 = _mm256_and_si256(_mm256_srlv_epi32(hv, v_sh5_1), v_m1);
            } else {
                uint32_t h32 = 0u;
                std::memcpy(&h32, hi_p + b * 4u, sizeof(uint32_t));
                const __m256i hv = _mm256_set1_epi32(static_cast<int32_t>(h32));
                hi_0 = _mm256_and_si256(_mm256_srlv_epi32(hv, v_sh6_0), v_m3);
                hi_1 = _mm256_and_si256(_mm256_srlv_epi32(hv, v_sh6_1), v_m3);
            }
            const __m256i q0 = _mm256_sub_epi32(_mm256_or_si256(lo_0, _mm256_slli_epi32(hi_0, 4)), v_half);
            const __m256i q1 = _mm256_sub_epi32(_mm256_or_si256(lo_1, _mm256_slli_epi32(hi_1, 4)), v_half);
            const __m256 e0 = _mm256_set1_ps(w_tok * sc);
            float* dst = o_vec + b * 16u;
            _mm256_storeu_ps(dst,      _mm256_fmadd_ps(_mm256_cvtepi32_ps(q0), e0, _mm256_loadu_ps(dst)));
            _mm256_storeu_ps(dst + 8u, _mm256_fmadd_ps(_mm256_cvtepi32_ps(q1), e0, _mm256_loadu_ps(dst + 8u)));
        }
    }
    for (uint32_t b = 0u; b < n16; ++b) {
        const __m256 zv = _mm256_set1_ps(z_acc[b]);
        float* dst = o_vec + b * 16u;
        _mm256_storeu_ps(dst,      _mm256_add_ps(_mm256_loadu_ps(dst),      zv));
        _mm256_storeu_ps(dst + 8u, _mm256_add_ps(_mm256_loadu_ps(dst + 8u), zv));
    }
}

__attribute__((target("avx2,fma")))
static inline void attention_accum_v_q8_blk32_avx2(float* __restrict o_vec,
                                                   const float* __restrict scores, float inv,
                                                   const uint8_t* __restrict v_bytes,
                                                   std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                   uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const uint32_t n32 = hd >> 5u;
    const uint32_t sc_b = ((n32 * 2u) + 3u) & ~3u;
    std::fill_n(o_vec, hd, 0.0f);
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk, vp += tok_step) {
        const float w_tok = scores[tk] * inv;
        if (w_tok <= 0.0f) continue;
        const auto* sc_h = reinterpret_cast<const uint16_t*>(vp);
        const auto* qs   = reinterpret_cast<const int8_t*>(vp + sc_b);
        for (uint32_t b = 0u; b < n32; ++b) {
            const __m256 e0 = _mm256_set1_ps(w_tok * f16_to_f32(sc_h[b]));
            const uint32_t d0 = b << 5u;
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + d0));
            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + d0 + 16u));
            float* dst = o_vec + d0;
            _mm256_storeu_ps(dst +  0u, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)),                     e0, _mm256_loadu_ps(dst +  0u)));
            _mm256_storeu_ps(dst +  8u, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), e0, _mm256_loadu_ps(dst +  8u)));
            _mm256_storeu_ps(dst + 16u, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)),                     e0, _mm256_loadu_ps(dst + 16u)));
            _mm256_storeu_ps(dst + 24u, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), e0, _mm256_loadu_ps(dst + 24u)));
        }
    }
}

template <bool IS_J2P>
__attribute__((target("avx2,fma")))
static inline void attention_accum_v_int4_2p_avx2(float* __restrict o_vec,
                                                  const float* __restrict scores, float inv,
                                                  const uint8_t* __restrict v_bytes,
                                                  std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                  uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const uint32_t n16 = hd >> 4u;
    const uint32_t sc_b16 = (((hd + 15u) >> 4u) + 3u) & ~3u;
    const uint32_t dat_b  = (((hd + 1u) >> 1u) + 3u) & ~3u;
    const __m128i lut_sm = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, -1, -2, -3, -4, -5, -6, -7);
    const __m128i m_lo   = _mm_set1_epi8(0x0F);
    const __m256i v15    = _mm256_set1_epi32(15);
    std::fill_n(o_vec, hd, 0.0f);

    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk, vp += tok_step) {
        float g = 0.0f;
        std::memcpy(&g, vp, sizeof(float));
        const float w_tok = scores[tk] * inv * g;
        if (w_tok <= 0.0f) continue;
        const uint8_t* s0_p = vp + 4u;
        const uint8_t* s1_p = IS_J2P ? (s0_p + sc_b16) : s0_p;
        const uint8_t* p0_p = vp + 4u + (IS_J2P ? (2u * sc_b16) : sc_b16);
        const uint8_t* p1_p = p0_p + dat_b;
        for (uint32_t b = 0u; b < n16; ++b) {
            const __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0_p + b * 8u));
            const __m128i nb0 = _mm_unpacklo_epi8(_mm_and_si128(r0, m_lo), _mm_and_si128(_mm_srli_epi16(r0, 4), m_lo));
            const __m128i s0_16 = _mm_shuffle_epi8(lut_sm, nb0);
            const __m256i i0_lo = _mm256_cvtepi8_epi32(s0_16);
            const __m256i i0_hi = _mm256_cvtepi8_epi32(_mm_srli_si128(s0_16, 8));

            const __m128i r1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1_p + b * 8u));
            const __m128i nb1 = _mm_unpacklo_epi8(_mm_and_si128(r1, m_lo), _mm_and_si128(_mm_srli_epi16(r1, 4), m_lo));
            const __m128i s1_16 = _mm_shuffle_epi8(lut_sm, nb1);
            const __m256i i1_lo = _mm256_cvtepi8_epi32(s1_16);
            const __m256i i1_hi = _mm256_cvtepi8_epi32(_mm_srli_si128(s1_16, 8));

            float* dst = o_vec + b * 16u;
            __m256 o_lo = _mm256_loadu_ps(dst);
            __m256 o_hi = _mm256_loadu_ps(dst + 8u);
            if constexpr (!IS_J2P) {
                const __m256 eff = _mm256_set1_ps(w_tok * cpu_kv_fp8_e4m3_pos_to_f32(s0_p[b]) * (1.0f / 15.0f));
                const __m256i c_lo = _mm256_add_epi32(_mm256_mullo_epi32(i0_lo, v15), i1_lo);
                const __m256i c_hi = _mm256_add_epi32(_mm256_mullo_epi32(i0_hi, v15), i1_hi);
                o_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c_lo), eff, o_lo);
                o_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c_hi), eff, o_hi);
            } else {
                const __m256 e0 = _mm256_set1_ps(w_tok * cpu_kv_fp8_e4m3_pos_to_f32(s0_p[b]));
                const __m256 e1 = _mm256_set1_ps(w_tok * cpu_kv_fp8_e4m3_pos_to_f32(s1_p[b]) * 0.0625f);
                o_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0_lo), e0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1_lo), e1, o_lo));
                o_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0_hi), e0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1_hi), e1, o_hi));
            }
            _mm256_storeu_ps(dst, o_lo);
            _mm256_storeu_ps(dst + 8u, o_hi);
        }
    }
}
#endif

// Portable direct exact-integer fallback for FP8/MXFP8/MXFP4/NVFP4 (AVX2 / ARM64 / scalar, ZERO FP16/FP32 dequant!)
template <KVDType DT>
static inline float attention_scores_fp_direct_int(const float* __restrict q,
                                                   const uint8_t* __restrict k_bytes,
                                                   std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                   uint32_t min_kv, uint32_t max_kv, uint32_t hd,
                                                   float scale, float softcap, float* __restrict scores) noexcept {
    const uint32_t n_blks16 = hd >> 4u;
    const bool hi_prec_q = (scale > 0.25f);
    CpuQBlk16S16 q_blks[32];
    CpuQBlk16S16 q_lo_blks[32];
    quantize_q_blk16_s16(q, hd, q_blks);
    if (hi_prec_q) {
        float q_res[512];
        for (uint32_t b = 0u; b < n_blks16; ++b) {
            const float qd = q_blks[b].d;
            for (int i = 0; i < 16; ++i) {
                q_res[b * 16u + i] = q[b * 16u + i] - static_cast<float>(q_blks[b].qs[i]) * qd;
            }
        }
        quantize_q_blk16_s16(q_res, hd, q_lo_blks);
    }
    const uint32_t sc_b16 = (((hd + 15u) >> 4u) + 3u) & ~3u;
    const uint32_t sc_b32 = (((hd + 31u) >> 5u) + 3u) & ~3u;
    const uint32_t sc_b32_f16 = ((((hd + 31u) >> 5u) * 2u) + 3u) & ~3u;
    float max_s = -std::numeric_limits<float>::infinity();
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk, kp += tok_step) {
        float h_sc = 1.0f;
        if constexpr (DT == KVDType::NVFP4 || DT == KVDType::FP8) {
            std::memcpy(&h_sc, kp, sizeof(float));
            if constexpr (DT == KVDType::NVFP4) h_sc *= 0.5f;
        } else if constexpr (DT == KVDType::MXFP4) {
            h_sc = 0.5f;
        }
        float dot_tot = 0.0f;
        for (uint32_t b = 0u; b < n_blks16; ++b) {
            int16_t ks[16];
            float b_sc = 1.0f;
            if constexpr (DT == KVDType::Q8_NVFP4) {
                uint16_t sc_h = 0u;
                std::memcpy(&sc_h, kp + (b >> 1u) * 2u, sizeof(uint16_t));
                b_sc = f16_to_f32(sc_h);
                const auto* p16 = reinterpret_cast<const int8_t*>(kp + sc_b32_f16 + b * 16u);
                for (int i = 0; i < 16; ++i) ks[i] = static_cast<int16_t>(p16[i]);
            } else if constexpr (DT == KVDType::NVFP4) {
                b_sc = cpu_kv_fp8_e4m3_pos_to_f32(kp[4u + b]);
                cpu_fp4_16_to_s16_scalar(kp + 4u + sc_b16 + b * 8u, ks);
            } else if constexpr (DT == KVDType::MXFP4) {
                b_sc = cpu_kv_ue8m0_to_f32(kp[b >> 1u]);
                cpu_fp4_16_to_s16_scalar(kp + sc_b32 + b * 8u, ks);
            } else if constexpr (DT == KVDType::FP8) {
                b_sc = cpu_fp8_16_to_s16_scalar(kp + 4u + b * 16u, ks);
            } else {
                b_sc = cpu_fp8_16_to_s16_scalar(kp + sc_b32 + b * 16u, ks) * cpu_kv_ue8m0_to_f32(kp[b >> 1u]);
            }
            int32_t acc = 0;
            for (int i = 0; i < 16; ++i) acc += static_cast<int32_t>(ks[i]) * static_cast<int32_t>(q_blks[b].qs[i]);
            float b_dot = static_cast<float>(acc) * q_blks[b].d;
            if (hi_prec_q) {
                int32_t acc_lo = 0;
                for (int i = 0; i < 16; ++i) acc_lo += static_cast<int32_t>(ks[i]) * static_cast<int32_t>(q_lo_blks[b].qs[i]);
                b_dot += static_cast<float>(acc_lo) * q_lo_blks[b].d;
            }
            dot_tot += b_dot * b_sc;
        }
        float sc = dot_tot * (h_sc * scale);
        if (softcap > 0.0f) sc = softcap * std::tanh(sc / softcap);
        scores[tk] = sc;
        if (sc > max_s) max_s = sc;
    }
    return max_s;
}

template <KVDType DT>
static inline void attention_accum_v_fp_direct_int(float* __restrict o_vec,
                                                   const float* __restrict scores, float inv,
                                                   const uint8_t* __restrict v_bytes,
                                                   std::size_t kv_stride, uint32_t n_kv_heads, uint32_t kv_h,
                                                   uint32_t min_kv, uint32_t max_kv, uint32_t hd) noexcept {
    const uint32_t n_blks16 = hd >> 4u;
    const uint32_t sc_b16 = (((hd + 15u) >> 4u) + 3u) & ~3u;
    const uint32_t sc_b32 = (((hd + 31u) >> 5u) + 3u) & ~3u;
    std::fill_n(o_vec, hd, 0.0f);
    const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * kv_stride;
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_kv) * n_kv_heads + kv_h) * kv_stride;
    for (uint32_t tk = min_kv; tk < max_kv; ++tk, vp += tok_step) {
        if constexpr (DT == KVDType::Q8_INT5 || DT == KVDType::Q8_INT6) {
            constexpr int kBits = (DT == KVDType::Q8_INT5) ? 5 : 6;
            constexpr int32_t kHalf = 1 << (kBits - 1);
            constexpr float kInvLevels = 1.0f / static_cast<float>(1 << kBits);
            const float w_tok = scores[tk] * inv;
            if (w_tok <= 0.0f) continue;
            uint32_t hdr = 0u;
            std::memcpy(&hdr, vp, sizeof(uint32_t));
            const float gs_step = f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (kInvLevels * (1.0f / 255.0f));
            const float gz_step = f16_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
            const uint32_t lo4_b = (((hd + 1u) >> 1u) + 3u) & ~3u;
            const uint8_t* su_p = vp + 4u;
            const int8_t*  zi_p = reinterpret_cast<const int8_t*>(su_p + sc_b16);
            const uint8_t* lo_p = vp + 4u + 2u * sc_b16;
            const uint8_t* hi_p = lo_p + lo4_b;
            for (uint32_t b = 0u; b < n_blks16; ++b) {
                const float sc = gs_step * static_cast<float>(su_p[b]);
                const float e0 = w_tok * sc;
                const float z0 = w_tok * (gz_step * static_cast<float>(zi_p[b]) + 0.5f * sc);
                const uint32_t d0 = b << 4u;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint32_t d = d0 + i;
                    const uint32_t lo4 = (lo_p[d >> 1u] >> ((d & 1u) * 4u)) & 0x0Fu;
                    const uint32_t hi  = (kBits == 5)
                        ? ((hi_p[d >> 3u] >> (d & 7u)) & 0x01u)
                        : ((hi_p[d >> 2u] >> ((d & 3u) * 2u)) & 0x03u);
                    const int32_t qi = static_cast<int32_t>(lo4 | (hi << 4u)) - kHalf;
                    o_vec[d] += z0 + e0 * static_cast<float>(qi);
                }
            }
            continue;
        }
        if constexpr (DT == KVDType::Q8_INT8) {
            const float w_tok = scores[tk] * inv;
            if (w_tok <= 0.0f) continue;
            const uint32_t n32 = hd >> 5u;
            const uint32_t sc_b = ((n32 * 2u) + 3u) & ~3u;
            const auto* sc_h = reinterpret_cast<const uint16_t*>(vp);
            const auto* qs   = reinterpret_cast<const int8_t*>(vp + sc_b);
            for (uint32_t b = 0u; b < n32; ++b) {
                const float e0 = w_tok * f16_to_f32(sc_h[b]);
                const uint32_t d0 = b << 5u;
                for (uint32_t i = 0u; i < 32u; ++i) o_vec[d0 + i] += e0 * static_cast<float>(qs[d0 + i]);
            }
            continue;
        }
        if constexpr (DT == KVDType::Q8_INT4) {
            float g = 0.0f;
            std::memcpy(&g, vp, sizeof(float));
            const float w_tok = scores[tk] * inv * g;
            if (w_tok <= 0.0f) continue;
            const uint8_t* s0_p = vp + 4u;
            const uint8_t* zc_p = s0_p + sc_b16;
            const uint8_t* p0_p = zc_p + sc_b16;
            for (uint32_t b = 0u; b < n_blks16; ++b) {
                const float e0 = w_tok * cpu_kv_fp8_e4m3_pos_to_f32(s0_p[b]);
                const float z0 = w_tok * 7.0f * cpu_kv_fp8_e4m3_signed_to_f32(zc_p[b]);
                float* dst = o_vec + b * 16u;
                const uint8_t* q0p = p0_p + b * 8u;
                for (int i = 0; i < 8; ++i) {
                    const uint32_t a0 = q0p[i] & 0x0Fu, a1 = (q0p[i] >> 4u) & 0x0Fu;
                    const int32_t v0_0 = (a0 & 8u) ? -int32_t(a0 & 7u) : int32_t(a0 & 7u);
                    const int32_t v0_1 = (a1 & 8u) ? -int32_t(a1 & 7u) : int32_t(a1 & 7u);
                    dst[i * 2 + 0] += z0 + e0 * static_cast<float>(v0_0);
                    dst[i * 2 + 1] += z0 + e0 * static_cast<float>(v0_1);
                }
            }
            continue;
        }
        if constexpr (DT == KVDType::Q8_INT4_2P || DT == KVDType::Q8_INT4_J2P) {
            float g = 0.0f;
            std::memcpy(&g, vp, sizeof(float));
            const float w_tok = scores[tk] * inv * g;
            if (w_tok <= 0.0f) continue;
            const uint32_t dat_b = (((hd + 1u) >> 1u) + 3u) & ~3u;
            if constexpr (DT == KVDType::Q8_INT4_2P) {
                const uint8_t* sc_p = vp + 4u;
                const uint8_t* p0_p = vp + 4u + sc_b16;
                const uint8_t* p1_p = p0_p + dat_b;
                for (uint32_t b = 0u; b < n_blks16; ++b) {
                    const float eff = w_tok * cpu_kv_fp8_e4m3_pos_to_f32(sc_p[b]) * (1.0f / 15.0f);
                    float* dst = o_vec + b * 16u;
                    const uint8_t* q0p = p0_p + b * 8u;
                    const uint8_t* q1p = p1_p + b * 8u;
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t a0 = q0p[i] & 0x0Fu, a1 = (q0p[i] >> 4u) & 0x0Fu;
                        const uint32_t b0 = q1p[i] & 0x0Fu, b1 = (q1p[i] >> 4u) & 0x0Fu;
                        const int32_t v0_0 = (a0 & 8u) ? -int32_t(a0 & 7u) : int32_t(a0 & 7u);
                        const int32_t v0_1 = (a1 & 8u) ? -int32_t(a1 & 7u) : int32_t(a1 & 7u);
                        const int32_t v1_0 = (b0 & 8u) ? -int32_t(b0 & 7u) : int32_t(b0 & 7u);
                        const int32_t v1_1 = (b1 & 8u) ? -int32_t(b1 & 7u) : int32_t(b1 & 7u);
                        dst[i * 2 + 0] += eff * static_cast<float>(v0_0 * 15 + v1_0);
                        dst[i * 2 + 1] += eff * static_cast<float>(v0_1 * 15 + v1_1);
                    }
                }
            } else {
                const uint8_t* s0_p = vp + 4u;
                const uint8_t* s1_p = s0_p + sc_b16;
                const uint8_t* p0_p = s1_p + sc_b16;
                const uint8_t* p1_p = p0_p + dat_b;
                for (uint32_t b = 0u; b < n_blks16; ++b) {
                    const float e0 = w_tok * cpu_kv_fp8_e4m3_pos_to_f32(s0_p[b]);
                    const float e1 = w_tok * cpu_kv_fp8_e4m3_pos_to_f32(s1_p[b]) * 0.0625f;
                    float* dst = o_vec + b * 16u;
                    const uint8_t* q0p = p0_p + b * 8u;
                    const uint8_t* q1p = p1_p + b * 8u;
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t a0 = q0p[i] & 0x0Fu, a1 = (q0p[i] >> 4u) & 0x0Fu;
                        const uint32_t b0 = q1p[i] & 0x0Fu, b1 = (q1p[i] >> 4u) & 0x0Fu;
                        const int32_t v0_0 = (a0 & 8u) ? -int32_t(a0 & 7u) : int32_t(a0 & 7u);
                        const int32_t v0_1 = (a1 & 8u) ? -int32_t(a1 & 7u) : int32_t(a1 & 7u);
                        const int32_t v1_0 = (b0 & 8u) ? -int32_t(b0 & 7u) : int32_t(b0 & 7u);
                        const int32_t v1_1 = (b1 & 8u) ? -int32_t(b1 & 7u) : int32_t(b1 & 7u);
                        dst[i * 2 + 0] += e0 * static_cast<float>(v0_0) + e1 * static_cast<float>(v1_0);
                        dst[i * 2 + 1] += e0 * static_cast<float>(v0_1) + e1 * static_cast<float>(v1_1);
                    }
                }
            }
            continue;
        }
        float h_sc = 1.0f;
        if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4 || DT == KVDType::FP8) {
            std::memcpy(&h_sc, vp, sizeof(float));
            if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4) h_sc *= 0.5f;
        } else if constexpr (DT == KVDType::MXFP4) {
            h_sc = 0.5f;
        }
        const float w_tok = scores[tk] * inv * h_sc;
        if (w_tok <= 0.0f) continue;
        for (uint32_t b = 0u; b < n_blks16; ++b) {
            int16_t vs[16];
            float b_sc = 1.0f;
            if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4) {
                b_sc = cpu_kv_fp8_e4m3_pos_to_f32(vp[4u + b]);
                cpu_fp4_16_to_s16_scalar(vp + 4u + sc_b16 + b * 8u, vs);
            } else if constexpr (DT == KVDType::MXFP4) {
                b_sc = cpu_kv_ue8m0_to_f32(vp[b >> 1u]);
                cpu_fp4_16_to_s16_scalar(vp + sc_b32 + b * 8u, vs);
            } else if constexpr (DT == KVDType::FP8) {
                b_sc = cpu_fp8_16_to_s16_scalar(vp + 4u + b * 16u, vs);
            } else {
                b_sc = cpu_fp8_16_to_s16_scalar(vp + sc_b32 + b * 16u, vs) * cpu_kv_ue8m0_to_f32(vp[b >> 1u]);
            }
            const float eff = w_tok * b_sc;
            float* dst = o_vec + b * 16u;
            for (int i = 0; i < 16; ++i) dst[i] += eff * static_cast<float>(vs[i]);
        }
    }
}

#if SI_X86_64
#if (defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 11)) || (defined(__clang__) && (__clang_major__ >= 12))
#define SI_HAVE_AVXVNNI_TARGET 1
#else
#define SI_HAVE_AVXVNNI_TARGET 0
#endif

__attribute__((always_inline, target("avx2,fma")))
static inline __m256i fp4_16_to_s16_avx2(const uint8_t* p8, const __m128i lut_s8, const __m128i m_lo) noexcept {
    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8));
    const __m128i lo  = _mm_and_si128(raw, m_lo);
    const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo);
    const __m128i nb  = _mm_unpacklo_epi8(lo, hi);
    return _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut_s8, nb));
}

template <int BITS>
__attribute__((always_inline, target("avx2,fma")))
static inline __m256i int56_16_to_s16_avx2(const uint8_t* lo8, const uint8_t* hi_p, const __m128i m_lo) noexcept {
    static_assert(BITS == 5 || BITS == 6);
    constexpr int16_t kHalf = static_cast<int16_t>(1 << (BITS - 1));
    const __m128i raw  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lo8));
    const __m128i nb   = _mm_unpacklo_epi8(_mm_and_si128(raw, m_lo), _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo));
    const __m256i lo16 = _mm256_cvtepu8_epi16(nb);
    __m256i hi16;
    if constexpr (BITS == 5) {
        uint16_t h16 = 0u;
        std::memcpy(&h16, hi_p, sizeof(uint16_t));
        const __m256i vbit = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128,
                                               256, 512, 1024, 2048, 4096, 8192, 16384, static_cast<short>(0x8000u));
        const __m256i eq = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(static_cast<short>(h16)), vbit), vbit);
        hi16 = _mm256_and_si256(eq, _mm256_set1_epi16(16));
    } else {
        uint32_t h32 = 0u;
        std::memcpy(&h32, hi_p, sizeof(uint32_t));
        const __m256i vh = _mm256_set1_epi32(static_cast<int32_t>(h32));
        const __m256i m3 = _mm256_set1_epi32(3);
        const __m256i e0 = _mm256_and_si256(_mm256_srlv_epi32(vh, _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)), m3);
        const __m256i e1 = _mm256_and_si256(_mm256_srlv_epi32(vh, _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30)), m3);
        hi16 = _mm256_slli_epi16(_mm256_permute4x64_epi64(_mm256_packs_epi32(e0, e1), 0xD8), 4);
    }
    return _mm256_sub_epi16(_mm256_or_si256(lo16, hi16), _mm256_set1_epi16(kHalf));
}

__attribute__((always_inline, target("avx2,fma")))
static inline int32_t hsum8_i32_avx2(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

__attribute__((always_inline, target("avx2,fma")))
static inline __m128 hsum4_256_i32_to_ps_avx2(__m256i a0, __m256i a1, __m256i a2, __m256i a3) noexcept {
    const __m256i h01 = _mm256_hadd_epi32(a0, a1);
    const __m256i h23 = _mm256_hadd_epi32(a2, a3);
    const __m256i h4  = _mm256_hadd_epi32(h01, h23);
    const __m128i s4  = _mm_add_epi32(_mm256_castsi256_si128(h4), _mm256_extracti128_si256(h4, 1));
    return _mm_cvtepi32_ps(s4);
}

// Vectorized 8-head 2-token weight quantization using _mm256_rcp_ps + 1 NR step (ZERO libm lrintf / scalar fdiv!)
__attribute__((always_inline, target("avx2,fma")))
static inline void pack_w2_batch8_avx2(const float* w0_tok, const float* w1_tok,
                                       float s0, float s1,
                                       int32_t* out_wpk, float* out_wsc) noexcept {
    const __m256 we0 = _mm256_mul_ps(_mm256_loadu_ps(w0_tok), _mm256_set1_ps(s0));
    const __m256 we1 = _mm256_mul_ps(_mm256_loadu_ps(w1_tok), _mm256_set1_ps(s1));
    const __m256 wm  = _mm256_max_ps(we0, we1);
    const __m256 nz  = _mm256_cmp_ps(wm, _mm256_setzero_ps(), _CMP_GT_OQ);
    const __m256 r0  = _mm256_rcp_ps(wm);
    const __m256 r1  = _mm256_mul_ps(r0, _mm256_fnmadd_ps(wm, r0, _mm256_set1_ps(2.0f)));
    const __m256 inv = _mm256_and_ps(nz, _mm256_mul_ps(r1, _mm256_set1_ps(32767.0f)));
    const __m256 v32k = _mm256_set1_ps(32767.0f);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(v32k, _mm256_mul_ps(we0, inv)));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(v32k, _mm256_mul_ps(we1, inv)));
    const __m256i pk = _mm256_or_si256(_mm256_and_si256(i0, _mm256_set1_epi32(0xFFFF)),
                                       _mm256_slli_epi32(i1, 16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_wpk), pk);
    _mm256_storeu_ps(out_wsc, _mm256_and_ps(nz, _mm256_mul_ps(wm, _mm256_set1_ps(1.0f / 32767.0f))));
}

// Direct zero-FP16/FP32-dequant AVX2 / AVX-VNNI GQA-batched attention for FP8/MXFP8/MXFP4/NVFP4/Q8_NVFP4!
// Unpacks each K and V token ONCE into YMM int16 registers across up to 8 Q heads.
// Uses per-32-element Q/K blocks for Q8_NVFP4/MXFP4, hardware F16C scale decode, 4-head hsum4,
// vectorized AVX2 softmax, and zero-libm pack_w2_batch8_avx2!
#define SI_DEFINE_ATTN_FP_BATCH_AVX2(FN_NAME, TARGET_STR, DOT_ADD_EXPR)                                           \
template <KVDType DT, bool HI_PREC_Q>                                                                             \
__attribute__((target(TARGET_STR)))                                                                               \
static void FN_NAME(uint32_t nb, const float* const* q_ptrs,                                                      \
                    const uint32_t* q_min_kv, const uint32_t* q_max_kv,                                           \
                    const uint8_t* k_bytes, const uint8_t* v_bytes,                                               \
                    std::size_t k_stride, std::size_t v_stride,                                                   \
                    uint32_t n_kv_heads, uint32_t kv_h,                                                           \
                    uint32_t kv_beg, uint32_t kv_end,                                                             \
                    uint32_t hd, float scale, float logit_softcap,                                                \
                    float* sc_buf, float* out_m, float* out_l,                                                    \
                    float* const* out_o) noexcept {                                                               \
    constexpr uint32_t MAX_NB = 8u;                                                                               \
    constexpr bool kIsQ8K    = (DT == KVDType::Q8_NVFP4 || DT == KVDType::Q8_INT4 ||                              \
                                DT == KVDType::Q8_INT5  || DT == KVDType::Q8_INT6 || DT == KVDType::Q8_INT8);     \
    constexpr bool kIsInt56  = (DT == KVDType::Q8_INT5  || DT == KVDType::Q8_INT6);                               \
    constexpr bool kHasZeroV = (DT == KVDType::Q8_INT4  || kIsInt56);                                             \
    constexpr bool kPer32K   = (kIsQ8K || DT == KVDType::MXFP4);                                                  \
    const uint32_t span = (kv_end > kv_beg) ? (kv_end - kv_beg) : 0u;                                             \
    if (span == 0u || nb == 0u) {                                                                                 \
        for (uint32_t j = 0u; j < nb; ++j) {                                                                      \
            out_m[j] = -std::numeric_limits<float>::infinity();                                                   \
            out_l[j] = 0.0f;                                                                                      \
            std::fill_n(out_o[j], hd, 0.0f);                                                                      \
        }                                                                                                         \
        return;                                                                                                   \
    }                                                                                                             \
    const uint32_t n16 = hd >> 4u;                                                                                \
    const uint32_t n32 = hd >> 5u;                                                                                \
    const std::size_t sc_b16 = (static_cast<std::size_t>(n16) + 3u) & ~std::size_t(3u);                           \
    const std::size_t sc_b32 = (static_cast<std::size_t>(n32) + 3u) & ~std::size_t(3u);                           \
    const std::size_t sc_b32_f16 = ((static_cast<std::size_t>(n32) * 2u) + 3u) & ~std::size_t(3u);                \
    const std::size_t lo4_b      = ((((static_cast<std::size_t>(hd) + 1u) >> 1u) + 3u) & ~std::size_t(3u));       \
                                                                                                                  \
    alignas(32) __m256i q_ymm[MAX_NB][32];                                                                        \
    alignas(32) __m256i q_ymm_lo[HI_PREC_Q ? MAX_NB : 1u][HI_PREC_Q ? 32u : 1u];                                  \
    alignas(32) float   q_d[MAX_NB][32];                                                                          \
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);                                                               \
    const __m256 v32k = _mm256_set1_ps(32767.0f);                                                                 \
    const __m256 vn32k = _mm256_set1_ps(-32767.0f);                                                               \
    for (uint32_t j = 0u; j < nb; ++j) {                                                                          \
        out_m[j] = -std::numeric_limits<float>::infinity();                                                       \
        if constexpr (kPer32K) {                                                                                  \
            for (uint32_t b32 = 0u; b32 < n32; ++b32) {                                                           \
                const float* qp = q_ptrs[j] + b32 * 32u;                                                          \
                const __m256 a0 = _mm256_loadu_ps(qp +  0u);                                                      \
                const __m256 a1 = _mm256_loadu_ps(qp +  8u);                                                      \
                const __m256 a2 = _mm256_loadu_ps(qp + 16u);                                                      \
                const __m256 a3 = _mm256_loadu_ps(qp + 24u);                                                      \
                __m256 am = _mm256_max_ps(                                                                        \
                    _mm256_max_ps(_mm256_andnot_ps(sign_mask, a0), _mm256_andnot_ps(sign_mask, a1)),              \
                    _mm256_max_ps(_mm256_andnot_ps(sign_mask, a2), _mm256_andnot_ps(sign_mask, a3)));             \
                __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));                 \
                m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));                                                       \
                m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));                                                   \
                const float amax = _mm_cvtss_f32(m4);                                                             \
                const float d = amax * (1.0f / 32767.0f);                                                         \
                const float inv = (amax > 0.0f) ? (32767.0f / amax) : 0.0f;                                       \
                q_d[j][b32] = d;                                                                                  \
                const __m256 vinv = _mm256_set1_ps(inv);                                                          \
                const __m256i i0 = _mm256_cvtps_epi32(_mm256_max_ps(vn32k, _mm256_min_ps(v32k, _mm256_mul_ps(a0, vinv)))); \
                const __m256i i1 = _mm256_cvtps_epi32(_mm256_max_ps(vn32k, _mm256_min_ps(v32k, _mm256_mul_ps(a1, vinv)))); \
                const __m256i i2 = _mm256_cvtps_epi32(_mm256_max_ps(vn32k, _mm256_min_ps(v32k, _mm256_mul_ps(a2, vinv)))); \
                const __m256i i3 = _mm256_cvtps_epi32(_mm256_max_ps(vn32k, _mm256_min_ps(v32k, _mm256_mul_ps(a3, vinv)))); \
                q_ymm[j][b32 * 2u + 0u] = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);             \
                q_ymm[j][b32 * 2u + 1u] = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);             \
                if constexpr (HI_PREC_Q) {                                                                        \
                    const __m256 vd = _mm256_set1_ps(d);                                                          \
                    const __m256 inv_lo = _mm256_set1_ps(inv * 32768.0f);                                         \
                    const __m256i l0 = _mm256_cvtps_epi32(_mm256_max_ps(vn32k, _mm256_min_ps(v32k, _mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(i0), vd, a0), inv_lo)))); \
                    const __m256i l1 = _mm256_cvtps_epi32(_mm256_max_ps(vn32k, _mm256_min_ps(v32k, _mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(i1), vd, a1), inv_lo)))); \
                    const __m256i l2 = _mm256_cvtps_epi32(_mm256_max_ps(vn32k, _mm256_min_ps(v32k, _mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(i2), vd, a2), inv_lo)))); \
                    const __m256i l3 = _mm256_cvtps_epi32(_mm256_max_ps(vn32k, _mm256_min_ps(v32k, _mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(i3), vd, a3), inv_lo)))); \
                    q_ymm_lo[j][b32 * 2u + 0u] = _mm256_permute4x64_epi64(_mm256_packs_epi32(l0, l1), 0xD8);      \
                    q_ymm_lo[j][b32 * 2u + 1u] = _mm256_permute4x64_epi64(_mm256_packs_epi32(l2, l3), 0xD8);      \
                }                                                                                                 \
            }                                                                                                     \
        } else {                                                                                                  \
            for (uint32_t b = 0u; b < n16; ++b) {                                                                 \
                const float* qp = q_ptrs[j] + b * 16u;                                                            \
                const __m256 a0 = _mm256_loadu_ps(qp);                                                            \
                const __m256 a1 = _mm256_loadu_ps(qp + 8u);                                                       \
                __m256 am = _mm256_max_ps(_mm256_andnot_ps(sign_mask, a0), _mm256_andnot_ps(sign_mask, a1));      \
                __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));                 \
                m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));                                                       \
                m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));                                                   \
                const float amax = _mm_cvtss_f32(m4);                                                             \
                const float d = amax * (1.0f / 32767.0f);                                                         \
                const float inv = (amax > 0.0f) ? (32767.0f / amax) : 0.0f;                                       \
                q_d[j][b] = d;                                                                                    \
                const __m256 vinv = _mm256_set1_ps(inv);                                                          \
                const __m256i i0 = _mm256_cvtps_epi32(_mm256_max_ps(vn32k, _mm256_min_ps(v32k, _mm256_mul_ps(a0, vinv)))); \
                const __m256i i1 = _mm256_cvtps_epi32(_mm256_max_ps(vn32k, _mm256_min_ps(v32k, _mm256_mul_ps(a1, vinv)))); \
                q_ymm[j][b] = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);                          \
                if constexpr (HI_PREC_Q) {                                                                        \
                    const __m256 vd = _mm256_set1_ps(d);                                                          \
                    const __m256 inv_lo = _mm256_set1_ps(inv * 32768.0f);                                         \
                    const __m256i l0 = _mm256_cvtps_epi32(_mm256_max_ps(vn32k, _mm256_min_ps(v32k, _mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(i0), vd, a0), inv_lo)))); \
                    const __m256i l1 = _mm256_cvtps_epi32(_mm256_max_ps(vn32k, _mm256_min_ps(v32k, _mm256_mul_ps(_mm256_fnmadd_ps(_mm256_cvtepi32_ps(i1), vd, a1), inv_lo)))); \
                    q_ymm_lo[j][b] = _mm256_permute4x64_epi64(_mm256_packs_epi32(l0, l1), 0xD8);                   \
                }                                                                                                 \
            }                                                                                                     \
        }                                                                                                         \
    }                                                                                                             \
                                                                                                                  \
    const __m128i lut_s8   = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);              \
    const __m128i lut_e0m3 = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, -1, -2, -3, -4, -5, -6, -7);                \
    const __m128i m_lo     = _mm_set1_epi8(0x0F);                                                                 \
    const std::size_t k_tok_step = static_cast<std::size_t>(n_kv_heads) * k_stride;                               \
    const std::size_t v_tok_step = static_cast<std::size_t>(n_kv_heads) * v_stride;                               \
    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(kv_beg) * n_kv_heads + kv_h) * k_stride;              \
                                                                                                                  \
    /* Phase 1: Stream K ONCE per token, dot against all NB Q heads with 4-head hsum4 (+ vpdpwssd on VNNI)! */    \
    for (uint32_t si = 0u; si < span; ++si, kp += k_tok_step) {                                                   \
        const uint32_t tk = kv_beg + si;                                                                          \
        float h_sc = 1.0f;                                                                                        \
        if constexpr (DT == KVDType::NVFP4 || DT == KVDType::FP8) {                                               \
            std::memcpy(&h_sc, kp, sizeof(float));                                                                \
            if constexpr (DT == KVDType::NVFP4) h_sc *= 0.5f;                                                     \
        } else if constexpr (DT == KVDType::MXFP4) {                                                              \
            h_sc = 0.5f;                                                                                          \
        }                                                                                                         \
        const float h_sc_s = h_sc * scale;                                                                        \
        alignas(32) float dots[MAX_NB] = {};                                                                      \
                                                                                                                  \
        if constexpr (kPer32K) {                                                                                  \
            alignas(32) float k_sc32[16];                                                                         \
            if constexpr (kIsQ8K) {                                                                               \
                uint32_t bi = 0u;                                                                                 \
                for (; bi + 8u <= n32; bi += 8u) {                                                                \
                    _mm256_store_ps(k_sc32 + bi, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kp + bi * 2u)))); \
                }                                                                                                 \
                for (; bi + 4u <= n32; bi += 4u) {                                                                \
                    _mm_store_ps(k_sc32 + bi, _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(kp + bi * 2u)))); \
                }                                                                                                 \
                for (; bi < n32; ++bi) {                                                                          \
                    uint16_t sc_h = 0u;                                                                           \
                    std::memcpy(&sc_h, kp + bi * 2u, sizeof(uint16_t));                                           \
                    k_sc32[bi] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(sc_h))));          \
                }                                                                                                 \
            }                                                                                                     \
            for (uint32_t b32 = 0u; b32 < n32; ++b32) {                                                           \
                float sc32 = 1.0f;                                                                                \
                __m256i k0, k1;                                                                                   \
                if constexpr (kIsQ8K) {                                                                           \
                    sc32 = k_sc32[b32];                                                                           \
                    const uint8_t* dp = kp + sc_b32_f16 + b32 * 32u;                                              \
                    k0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dp +  0u)));       \
                    k1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 16u)));       \
                } else {                                                                                          \
                    sc32 = cpu_kv_ue8m0_to_f32(kp[b32]);                                                          \
                    k0 = fp4_16_to_s16_avx2(kp + sc_b32 + b32 * 16u + 0u, lut_s8, m_lo);                          \
                    k1 = fp4_16_to_s16_avx2(kp + sc_b32 + b32 * 16u + 8u, lut_s8, m_lo);                          \
                }                                                                                                 \
                const uint32_t b0 = b32 * 2u;                                                                     \
                uint32_t j = 0u;                                                                                  \
                if constexpr (!HI_PREC_Q) {                                                                       \
                    const __m128 vsc = _mm_set1_ps(sc32);                                                         \
                    for (; j + 4u <= nb; j += 4u) {                                                               \
                        const __m256i p0 = DOT_ADD_EXPR(_mm256_madd_epi16(k0, q_ymm[j+0u][b0]), k1, q_ymm[j+0u][b0+1u]); \
                        const __m256i p1 = DOT_ADD_EXPR(_mm256_madd_epi16(k0, q_ymm[j+1u][b0]), k1, q_ymm[j+1u][b0+1u]); \
                        const __m256i p2 = DOT_ADD_EXPR(_mm256_madd_epi16(k0, q_ymm[j+2u][b0]), k1, q_ymm[j+2u][b0+1u]); \
                        const __m256i p3 = DOT_ADD_EXPR(_mm256_madd_epi16(k0, q_ymm[j+3u][b0]), k1, q_ymm[j+3u][b0+1u]); \
                        const __m128 dt = hsum4_256_i32_to_ps_avx2(p0, p1, p2, p3);                               \
                        const __m128 qd = _mm_setr_ps(q_d[j+0u][b32], q_d[j+1u][b32], q_d[j+2u][b32], q_d[j+3u][b32]); \
                        _mm_storeu_ps(dots + j, _mm_fmadd_ps(dt, _mm_mul_ps(qd, vsc), _mm_loadu_ps(dots + j)));   \
                    }                                                                                             \
                }                                                                                                 \
                for (; j < nb; ++j) {                                                                             \
                    const __m256i ph = DOT_ADD_EXPR(_mm256_madd_epi16(k0, q_ymm[j][b0]), k1, q_ymm[j][b0+1u]);    \
                    float dtot = static_cast<float>(hsum8_i32_avx2(ph));                                          \
                    if constexpr (HI_PREC_Q) {                                                                    \
                        const __m256i pl = DOT_ADD_EXPR(_mm256_madd_epi16(k0, q_ymm_lo[j][b0]), k1, q_ymm_lo[j][b0+1u]); \
                        dtot += static_cast<float>(hsum8_i32_avx2(pl)) * (1.0f / 32768.0f);                       \
                    }                                                                                             \
                    dots[j] += dtot * (q_d[j][b32] * sc32);                                                       \
                }                                                                                                 \
            }                                                                                                     \
        } else {                                                                                                  \
            for (uint32_t b = 0u; b < n16; ++b) {                                                                 \
                float bsc = 1.0f;                                                                                 \
                __m256i k256;                                                                                     \
                if constexpr (DT == KVDType::NVFP4) {                                                             \
                    bsc = cpu_kv_fp8_e4m3_pos_to_f32(kp[4u + b]);                                                 \
                    k256 = fp4_16_to_s16_avx2(kp + 4u + sc_b16 + b * 8u, lut_s8, m_lo);                           \
                } else {                                                                                          \
                    const uint8_t* fp = (DT == KVDType::FP8) ? (kp + 4u + b * 16u) : (kp + sc_b32 + b * 16u);     \
                    alignas(32) int16_t tmp16[16];                                                                \
                    bsc = cpu_fp8_16_to_s16_scalar(fp, tmp16);                                                    \
                    k256 = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp16));                            \
                    if constexpr (DT == KVDType::MXFP8) bsc *= cpu_kv_ue8m0_to_f32(kp[b >> 1u]);                  \
                }                                                                                                 \
                uint32_t j = 0u;                                                                                  \
                if constexpr (!HI_PREC_Q) {                                                                       \
                    const __m128 vsc = _mm_set1_ps(bsc);                                                          \
                    for (; j + 4u <= nb; j += 4u) {                                                               \
                        const __m128 dt = hsum4_256_i32_to_ps_avx2(                                               \
                            _mm256_madd_epi16(k256, q_ymm[j+0u][b]), _mm256_madd_epi16(k256, q_ymm[j+1u][b]),     \
                            _mm256_madd_epi16(k256, q_ymm[j+2u][b]), _mm256_madd_epi16(k256, q_ymm[j+3u][b]));    \
                        const __m128 qd = _mm_setr_ps(q_d[j+0u][b], q_d[j+1u][b], q_d[j+2u][b], q_d[j+3u][b]);    \
                        _mm_storeu_ps(dots + j, _mm_fmadd_ps(dt, _mm_mul_ps(qd, vsc), _mm_loadu_ps(dots + j)));   \
                    }                                                                                             \
                }                                                                                                 \
                for (; j < nb; ++j) {                                                                             \
                    float dtot = static_cast<float>(hsum8_i32_avx2(_mm256_madd_epi16(k256, q_ymm[j][b])));        \
                    if constexpr (HI_PREC_Q) {                                                                    \
                        dtot += static_cast<float>(hsum8_i32_avx2(_mm256_madd_epi16(k256, q_ymm_lo[j][b]))) * (1.0f / 32768.0f); \
                    }                                                                                             \
                    dots[j] += dtot * (q_d[j][b] * bsc);                                                          \
                }                                                                                                 \
            }                                                                                                     \
        }                                                                                                         \
        for (uint32_t j = 0u; j < nb; ++j) {                                                                      \
            if (tk >= q_min_kv[j] && tk < q_max_kv[j]) {                                                          \
                float s = dots[j] * h_sc_s;                                                                       \
                if (logit_softcap > 0.0f) s = logit_softcap * std::tanh(s / logit_softcap);                       \
                sc_buf[j * span + si] = s;                                                                        \
                if (s > out_m[j]) out_m[j] = s;                                                                   \
            } else {                                                                                              \
                sc_buf[j * span + si] = -std::numeric_limits<float>::infinity();                                  \
            }                                                                                                     \
        }                                                                                                         \
    }                                                                                                             \
                                                                                                                  \
    /* Vectorized AVX2 softmax per Q head */                                                                      \
    for (uint32_t j = 0u; j < nb; ++j) {                                                                          \
        float* row = sc_buf + j * span;                                                                           \
        const float mj = out_m[j];                                                                                \
        if (mj > -1.0e30f) {                                                                                      \
            out_l[j] = exp_sum_sub_inplace(SimdLevel::Avx2Fma, row, span, mj);                                    \
            for (uint32_t si = 0u; si < span; ++si) {                                                             \
                const uint32_t tk = kv_beg + si;                                                                  \
                if (tk < q_min_kv[j] || tk >= q_max_kv[j]) row[si] = 0.0f;                                        \
            }                                                                                                     \
        } else {                                                                                                  \
            out_l[j] = 0.0f;                                                                                      \
            std::fill_n(row, span, 0.0f);                                                                         \
        }                                                                                                         \
        std::fill_n(out_o[j], hd, 0.0f);                                                                          \
    }                                                                                                             \
                                                                                                                  \
    /* Phase 2: Stream V ONCE per token pair, pure integer _mm256_madd_epi16 + vectorized pack_w2_batch8_avx2! */ \
    alignas(32) float o_loc[MAX_NB][512];                                                                         \
    alignas(32) float z_acc[kHasZeroV ? MAX_NB : 1u][kHasZeroV ? 32u : 1u];                                       \
    for (uint32_t j = 0u; j < nb; ++j) {                                                                          \
        std::fill_n(o_loc[j], hd, 0.0f);                                                                          \
        if constexpr (kHasZeroV) std::fill_n(z_acc[j], n16, 0.0f);                                                \
    }                                                                                                             \
    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(kv_beg) * n_kv_heads + kv_h) * v_stride;              \
    for (uint32_t si = 0u; si < span; si += 2u) {                                                                 \
        const bool has2 = (si + 1u < span);                                                                       \
        const uint8_t* vp0 = vp + static_cast<std::size_t>(si) * v_tok_step;                                      \
        const uint8_t* vp1 = has2 ? (vp0 + v_tok_step) : vp0;                                                     \
        float h0 = 1.0f, h1 = 1.0f;                                                                               \
        float gs0_step = 0.0f, gz0_step = 0.0f, gs1_step = 0.0f, gz1_step = 0.0f;                                 \
        if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4 || DT == KVDType::FP8 || DT == KVDType::Q8_INT4) { \
            std::memcpy(&h0, vp0, sizeof(float));                                                                 \
            if (has2) std::memcpy(&h1, vp1, sizeof(float));                                                       \
            if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4) { h0 *= 0.5f; h1 *= 0.5f; }            \
        } else if constexpr (DT == KVDType::MXFP4) {                                                              \
            h0 = 0.5f; h1 = 0.5f;                                                                                 \
        } else if constexpr (kIsInt56) {                                                                          \
            constexpr float kInvLevels = (DT == KVDType::Q8_INT5) ? (1.0f / 32.0f) : (1.0f / 64.0f);              \
            uint32_t hdr0 = 0u, hdr1 = 0u;                                                                        \
            std::memcpy(&hdr0, vp0, sizeof(uint32_t));                                                            \
            if (has2) std::memcpy(&hdr1, vp1, sizeof(uint32_t));                                                  \
            alignas(16) float hf0[4], hf1[4];                                                                     \
            _mm_store_ps(hf0, _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(hdr0))));                           \
            gs0_step = hf0[0] * (kInvLevels * (1.0f / 255.0f));                                                   \
            gz0_step = hf0[1] * (1.0f / 127.0f);                                                                  \
            if (has2) {                                                                                           \
                _mm_store_ps(hf1, _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(hdr1))));                       \
                gs1_step = hf1[0] * (kInvLevels * (1.0f / 255.0f));                                               \
                gz1_step = hf1[1] * (1.0f / 127.0f);                                                              \
            }                                                                                                     \
        }                                                                                                         \
        alignas(32) float w0_arr[MAX_NB] = {};                                                                    \
        alignas(32) float w1_arr[MAX_NB] = {};                                                                    \
        bool any_nz = false;                                                                                      \
        for (uint32_t j = 0u; j < nb; ++j) {                                                                      \
            w0_arr[j] = sc_buf[j * span + si] * h0;                                                               \
            w1_arr[j] = has2 ? (sc_buf[j * span + si + 1u] * h1) : 0.0f;                                          \
            if (w0_arr[j] > 0.0f || w1_arr[j] > 0.0f) any_nz = true;                                              \
        }                                                                                                         \
        if (!any_nz) continue;                                                                                    \
                                                                                                                  \
        for (uint32_t b = 0u; b < n16; ++b) {                                                                     \
            float b0 = 1.0f, b1 = 1.0f;                                                                           \
            __m256i v0_s16, v1_s16;                                                                               \
            if constexpr (DT == KVDType::NVFP4 || DT == KVDType::Q8_NVFP4) {                                      \
                b0 = cpu_kv_fp8_e4m3_pos_to_f32(vp0[4u + b]);                                                     \
                v0_s16 = fp4_16_to_s16_avx2(vp0 + 4u + sc_b16 + b * 8u, lut_s8, m_lo);                            \
                if (has2) {                                                                                       \
                    b1 = cpu_kv_fp8_e4m3_pos_to_f32(vp1[4u + b]);                                                 \
                    v1_s16 = fp4_16_to_s16_avx2(vp1 + 4u + sc_b16 + b * 8u, lut_s8, m_lo);                        \
                } else {                                                                                          \
                    v1_s16 = _mm256_setzero_si256();                                                              \
                }                                                                                                 \
            } else if constexpr (DT == KVDType::Q8_INT4) {                                                        \
                b0 = cpu_kv_fp8_e4m3_pos_to_f32(vp0[4u + b]);                                                     \
                v0_s16 = fp4_16_to_s16_avx2(vp0 + 4u + 2u * sc_b16 + b * 8u, lut_e0m3, m_lo);                     \
                const float z0 = 7.0f * cpu_kv_fp8_e4m3_signed_to_f32(vp0[4u + sc_b16 + b]);                      \
                float z1 = 0.0f;                                                                                  \
                if (has2) {                                                                                       \
                    b1 = cpu_kv_fp8_e4m3_pos_to_f32(vp1[4u + b]);                                                 \
                    v1_s16 = fp4_16_to_s16_avx2(vp1 + 4u + 2u * sc_b16 + b * 8u, lut_e0m3, m_lo);                 \
                    z1 = 7.0f * cpu_kv_fp8_e4m3_signed_to_f32(vp1[4u + sc_b16 + b]);                              \
                } else {                                                                                          \
                    v1_s16 = _mm256_setzero_si256();                                                              \
                }                                                                                                 \
                for (uint32_t j = 0u; j < nb; ++j) z_acc[j][b] += w0_arr[j] * z0 + w1_arr[j] * z1;                \
            } else if constexpr (kIsInt56) {                                                                      \
                constexpr int kBits = (DT == KVDType::Q8_INT5) ? 5 : 6;                                           \
                constexpr uint32_t kHiStep = (kBits == 5) ? 2u : 4u;                                              \
                const uint8_t* lo0 = vp0 + 4u + 2u * sc_b16;                                                      \
                b0 = gs0_step * static_cast<float>(vp0[4u + b]);                                                  \
                v0_s16 = int56_16_to_s16_avx2<kBits>(lo0 + b * 8u, lo0 + lo4_b + b * kHiStep, m_lo);              \
                const float z0 = gz0_step * static_cast<float>(static_cast<int8_t>(vp0[4u + sc_b16 + b])) + 0.5f * b0; \
                float z1 = 0.0f;                                                                                  \
                if (has2) {                                                                                       \
                    const uint8_t* lo1 = vp1 + 4u + 2u * sc_b16;                                                  \
                    b1 = gs1_step * static_cast<float>(vp1[4u + b]);                                              \
                    v1_s16 = int56_16_to_s16_avx2<kBits>(lo1 + b * 8u, lo1 + lo4_b + b * kHiStep, m_lo);          \
                    z1 = gz1_step * static_cast<float>(static_cast<int8_t>(vp1[4u + sc_b16 + b])) + 0.5f * b1;    \
                } else {                                                                                          \
                    v1_s16 = _mm256_setzero_si256();                                                              \
                }                                                                                                 \
                for (uint32_t j = 0u; j < nb; ++j) z_acc[j][b] += w0_arr[j] * z0 + w1_arr[j] * z1;                \
            } else if constexpr (DT == KVDType::Q8_INT8) {                                                        \
                uint16_t h_s0 = 0u;                                                                               \
                std::memcpy(&h_s0, vp0 + (b >> 1u) * 2u, sizeof(uint16_t));                                       \
                b0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h_s0))));                      \
                v0_s16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vp0 + sc_b32_f16 + b * 16u))); \
                if (has2) {                                                                                       \
                    uint16_t h_s1 = 0u;                                                                           \
                    std::memcpy(&h_s1, vp1 + (b >> 1u) * 2u, sizeof(uint16_t));                                   \
                    b1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h_s1))));                  \
                    v1_s16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vp1 + sc_b32_f16 + b * 16u))); \
                } else {                                                                                          \
                    v1_s16 = _mm256_setzero_si256();                                                              \
                }                                                                                                 \
            } else if constexpr (DT == KVDType::MXFP4) {                                                          \
                b0 = cpu_kv_ue8m0_to_f32(vp0[b >> 1u]);                                                           \
                v0_s16 = fp4_16_to_s16_avx2(vp0 + sc_b32 + b * 8u, lut_s8, m_lo);                                 \
                if (has2) {                                                                                       \
                    b1 = cpu_kv_ue8m0_to_f32(vp1[b >> 1u]);                                                       \
                    v1_s16 = fp4_16_to_s16_avx2(vp1 + sc_b32 + b * 8u, lut_s8, m_lo);                             \
                } else {                                                                                          \
                    v1_s16 = _mm256_setzero_si256();                                                              \
                }                                                                                                 \
            } else {                                                                                              \
                alignas(32) int16_t tmp0[16], tmp1[16];                                                           \
                const uint8_t* fp0 = (DT == KVDType::FP8) ? (vp0 + 4u + b * 16u) : (vp0 + sc_b32 + b * 16u);      \
                b0 = cpu_fp8_16_to_s16_scalar(fp0, tmp0);                                                         \
                if constexpr (DT == KVDType::MXFP8) b0 *= cpu_kv_ue8m0_to_f32(vp0[b >> 1u]);                      \
                v0_s16 = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp0));                               \
                if (has2) {                                                                                       \
                    const uint8_t* fp1 = (DT == KVDType::FP8) ? (vp1 + 4u + b * 16u) : (vp1 + sc_b32 + b * 16u);  \
                    b1 = cpu_fp8_16_to_s16_scalar(fp1, tmp1);                                                     \
                    if constexpr (DT == KVDType::MXFP8) b1 *= cpu_kv_ue8m0_to_f32(vp1[b >> 1u]);                  \
                    v1_s16 = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp1));                           \
                } else {                                                                                          \
                    v1_s16 = _mm256_setzero_si256();                                                              \
                }                                                                                                 \
            }                                                                                                     \
            const __m256i vlo = _mm256_unpacklo_epi16(v0_s16, v1_s16);                                            \
            const __m256i vhi = _mm256_unpackhi_epi16(v0_s16, v1_s16);                                            \
            const __m256i pair0 = _mm256_permute2x128_si256(vlo, vhi, 0x20);                                      \
            const __m256i pair1 = _mm256_permute2x128_si256(vlo, vhi, 0x31);                                      \
            if constexpr (!HI_PREC_Q) {                                                                           \
                alignas(32) int32_t wpk_arr[MAX_NB];                                                              \
                alignas(32) float   wsc_arr[MAX_NB];                                                              \
                pack_w2_batch8_avx2(w0_arr, w1_arr, b0, b1, wpk_arr, wsc_arr);                                    \
                for (uint32_t j = 0u; j < nb; ++j) {                                                              \
                    if (wsc_arr[j] <= 0.0f) continue;                                                             \
                    const __m256i vw = _mm256_set1_epi32(wpk_arr[j]);                                             \
                    const __m256 vws = _mm256_set1_ps(wsc_arr[j]);                                                \
                    float* dst = o_loc[j] + b * 16u;                                                              \
                    _mm256_store_ps(dst + 0u, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(pair0, vw)), vws, _mm256_load_ps(dst + 0u))); \
                    _mm256_store_ps(dst + 8u, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(pair1, vw)), vws, _mm256_load_ps(dst + 8u))); \
                }                                                                                                 \
            } else {                                                                                              \
                for (uint32_t j = 0u; j < nb; ++j) {                                                              \
                    const float e0 = w0_arr[j] * b0;                                                              \
                    const float e1 = w1_arr[j] * b1;                                                              \
                    const float em = (e0 > e1) ? e0 : e1;                                                         \
                    if (!(em > 0.0f)) continue;                                                                   \
                    const float ws = em * (1.0f / 32767.0f);                                                      \
                    const float inv_ws = 32767.0f / em;                                                           \
                    const int32_t iw0 = _mm_cvtss_si32(_mm_set_ss(e0 * inv_ws));                                  \
                    const int32_t iw1 = _mm_cvtss_si32(_mm_set_ss(e1 * inv_ws));                                  \
                    const __m256i vw = _mm256_set1_epi32((iw0 & 0xFFFF) | (iw1 << 16));                           \
                    const __m256 vws = _mm256_set1_ps(ws);                                                        \
                    const int32_t lw0 = _mm_cvtss_si32(_mm_set_ss((e0 - static_cast<float>(iw0) * ws) * (inv_ws * 32768.0f))); \
                    const int32_t lw1 = _mm_cvtss_si32(_mm_set_ss((e1 - static_cast<float>(iw1) * ws) * (inv_ws * 32768.0f))); \
                    const __m256i vwl = _mm256_set1_epi32((lw0 & 0xFFFF) | (lw1 << 16));                          \
                    const __m256 vinv32k = _mm256_set1_ps(1.0f / 32768.0f);                                       \
                    float* dst = o_loc[j] + b * 16u;                                                              \
                    __m256 p0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(pair0, vwl)), vinv32k,       \
                                                _mm256_cvtepi32_ps(_mm256_madd_epi16(pair0, vw)));                \
                    __m256 p1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(pair1, vwl)), vinv32k,       \
                                                _mm256_cvtepi32_ps(_mm256_madd_epi16(pair1, vw)));                \
                    _mm256_store_ps(dst + 0u, _mm256_fmadd_ps(p0, vws, _mm256_load_ps(dst + 0u)));                \
                    _mm256_store_ps(dst + 8u, _mm256_fmadd_ps(p1, vws, _mm256_load_ps(dst + 8u)));                \
                }                                                                                                 \
            }                                                                                                     \
        }                                                                                                         \
    }                                                                                                             \
    for (uint32_t j = 0u; j < nb; ++j) {                                                                          \
        if constexpr (kHasZeroV) {                                                                                \
            for (uint32_t b = 0u; b < n16; ++b) {                                                                 \
                const __m256 vz = _mm256_set1_ps(z_acc[j][b]);                                                    \
                _mm256_storeu_ps(out_o[j] + b * 16u + 0u, _mm256_add_ps(_mm256_load_ps(o_loc[j] + b * 16u + 0u), vz)); \
                _mm256_storeu_ps(out_o[j] + b * 16u + 8u, _mm256_add_ps(_mm256_load_ps(o_loc[j] + b * 16u + 8u), vz)); \
            }                                                                                                     \
        } else {                                                                                                  \
            std::memcpy(out_o[j], o_loc[j], static_cast<std::size_t>(hd) * sizeof(float));                        \
        }                                                                                                         \
    }                                                                                                             \
}

#define SI_AVX2_DOT_ADD(acc, a, b) _mm256_add_epi32((acc), _mm256_madd_epi16((a), (b)))
SI_DEFINE_ATTN_FP_BATCH_AVX2(attention_fp_batch_range_avx2, "avx2,fma,f16c", SI_AVX2_DOT_ADD)
#if SI_HAVE_AVXVNNI_TARGET
#define SI_AVXVNNI_DOT_ADD(acc, a, b) _mm256_dpwssd_epi32((acc), (a), (b))
SI_DEFINE_ATTN_FP_BATCH_AVX2(attention_fp_batch_range_avxvnni, "avx2,fma,f16c,avxvnni", SI_AVXVNNI_DOT_ADD)
#undef SI_AVXVNNI_DOT_ADD
#endif
#undef SI_AVX2_DOT_ADD
#undef SI_DEFINE_ATTN_FP_BATCH_AVX2
#endif

#if SI_X86_64
template <int BITS>
__attribute__((target("avx512f,avx512bw,avx512vl,f16c")))
static void attention_kpc_page_scores_avx512(
    uint32_t nb, const float* const* q_ptrs,
    const uint8_t* page_ptr, uint32_t head_dim,
    float* out_acc32_batch) noexcept {
    const auto* zp_p = reinterpret_cast<const uint16_t*>(page_ptr);
    const auto* sc_p = reinterpret_cast<const uint16_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 2u);
    const uint8_t* lo_base = page_ptr + static_cast<std::size_t>(head_dim) * 4u;
    const uint8_t* hi_base = page_ptr + static_cast<std::size_t>(head_dim) * 20u;
    constexpr std::size_t hi_row_b = (BITS == 5) ? 4u : ((BITS == 6) ? 8u : 0u);

    alignas(64) float q_sc_buf[4][512];
    __m512 acc0[4], acc1[4];
    for (uint32_t qi = 0u; qi < nb; ++qi) {
        const float* qv = q_ptrs[qi];
        __m512 zdot = _mm512_setzero_ps();
        for (uint32_t d = 0u; d < head_dim; d += 16u) {
            const __m512 q16 = _mm512_loadu_ps(qv + d);
            const __m512 z16 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(zp_p + d)));
            const __m512 s16 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc_p + d)));
            zdot = _mm512_fmadd_ps(q16, z16, zdot);
            _mm512_store_ps(q_sc_buf[qi] + d, _mm512_mul_ps(q16, s16));
        }
        const float zd = _mm512_reduce_add_ps(zdot);
        acc0[qi] = _mm512_set1_ps(zd);
        acc1[qi] = _mm512_set1_ps(zd);
    }

    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512i sh2_v = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i m3_v  = _mm512_set1_epi32(3);
    for (uint32_t d = 0u; d < head_dim; ++d) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo_base + static_cast<std::size_t>(d) * 16u));
        const __m128i lo = _mm_and_si128(raw, m0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
        const __m128i b0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i b1 = _mm_unpackhi_epi8(lo, hi);
        __m512i i0 = _mm512_cvtepu8_epi32(b0);
        __m512i i1 = _mm512_cvtepu8_epi32(b1);
        if constexpr (BITS == 5) {
            uint32_t w = 0u;
            std::memcpy(&w, hi_base + static_cast<std::size_t>(d) * hi_row_b, 4u);
            i0 = _mm512_or_epi32(i0, _mm512_maskz_set1_epi32(static_cast<__mmask16>(w & 0xFFFFu), 16));
            i1 = _mm512_or_epi32(i1, _mm512_maskz_set1_epi32(static_cast<__mmask16>(w >> 16u), 16));
        } else if constexpr (BITS == 6) {
            uint32_t w0 = 0u, w1 = 0u;
            std::memcpy(&w0, hi_base + static_cast<std::size_t>(d) * hi_row_b + 0u, 4u);
            std::memcpy(&w1, hi_base + static_cast<std::size_t>(d) * hi_row_b + 4u, 4u);
            const __m512i h0 = _mm512_slli_epi32(_mm512_and_epi32(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(w0)), sh2_v), m3_v), 4);
            const __m512i h1 = _mm512_slli_epi32(_mm512_and_epi32(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(w1)), sh2_v), m3_v), 4);
            i0 = _mm512_or_epi32(i0, h0);
            i1 = _mm512_or_epi32(i1, h1);
        }
        const __m512 u0 = _mm512_cvtepi32_ps(i0);
        const __m512 u1 = _mm512_cvtepi32_ps(i1);
        for (uint32_t qi = 0u; qi < nb; ++qi) {
            const __m512 qsd = _mm512_set1_ps(q_sc_buf[qi][d]);
            acc0[qi] = _mm512_fmadd_ps(qsd, u0, acc0[qi]);
            acc1[qi] = _mm512_fmadd_ps(qsd, u1, acc1[qi]);
        }
    }
    for (uint32_t qi = 0u; qi < nb; ++qi) {
        _mm512_store_ps(out_acc32_batch + qi * 32u + 0u,  acc0[qi]);
        _mm512_store_ps(out_acc32_batch + qi * 32u + 16u, acc1[qi]);
    }
}

template <int BITS>
__attribute__((target("avx512f,avx512bw,avx512vl,f16c")))
static void attention_kpc_accum_v_avx512(
    uint32_t nb, float* const* o_ptrs, const float* const* w_ptrs,
    const uint32_t* q_mins, const uint32_t* q_maxs,
    const uint8_t* v_bytes, std::size_t v_stride,
    uint32_t n_kv_heads, uint32_t kv_h,
    uint32_t min_all, uint32_t max_all, uint32_t head_dim) noexcept {
    constexpr int kHalf = (1 << (BITS - 1));
    const uint32_t n_blks = (head_dim + 31u) >> 5u;
    const std::size_t sc_b  = ((static_cast<std::size_t>(n_blks) * 2u) + 3u) & ~std::size_t(3u);
    const std::size_t lo4_b = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512i half_v = _mm512_set1_epi32(kHalf);
    const __m512i sh2_v = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i m3_v  = _mm512_set1_epi32(3);

    if (nb <= 2u && head_dim == 128u) {
        __m512 o_reg[2][8];
        for (uint32_t qi = 0u; qi < nb; ++qi)
            for (uint32_t k = 0u; k < 8u; ++k) o_reg[qi][k] = _mm512_setzero_ps();
        const std::size_t tok_step = static_cast<std::size_t>(n_kv_heads) * v_stride;
        const uint8_t* vp = v_bytes + (static_cast<std::size_t>(min_all) * n_kv_heads + kv_h) * v_stride;
        for (uint32_t tk = min_all; tk < max_all; ++tk, vp += tok_step) {
            const float w0_tk = (tk >= q_mins[0] && tk < q_maxs[0]) ? w_ptrs[0][tk] : 0.0f;
            const float w1_tk = (nb == 2u && tk >= q_mins[1] && tk < q_maxs[1]) ? w_ptrs[1][tk] : 0.0f;
            if (w0_tk <= 1e-9f && w1_tk <= 1e-9f) continue;
            const auto* sc_p = reinterpret_cast<const uint16_t*>(vp);
            const uint8_t* lo_p = vp + sc_b;
            const uint8_t* hi_p = lo_p + lo4_b;
            for (uint32_t b = 0u; b < 4u; ++b) {
                const uint32_t d0 = b << 5u;
                const float sc = f16_to_f32(sc_p[b]);
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo_p + (d0 >> 1u)));
                const __m128i lo = _mm_and_si128(raw, m0f);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                __m512i i0 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi));
                __m512i i1 = _mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi));
                if constexpr (BITS == 5) {
                    uint32_t ww = 0u;
                    std::memcpy(&ww, hi_p + (d0 >> 3u), 4u);
                    i0 = _mm512_or_epi32(i0, _mm512_maskz_set1_epi32(static_cast<__mmask16>(ww & 0xFFFFu), 16));
                    i1 = _mm512_or_epi32(i1, _mm512_maskz_set1_epi32(static_cast<__mmask16>(ww >> 16u), 16));
                } else if constexpr (BITS == 6) {
                    uint32_t w0 = 0u, w1 = 0u;
                    std::memcpy(&w0, hi_p + (d0 >> 2u) + 0u, 4u);
                    std::memcpy(&w1, hi_p + (d0 >> 2u) + 4u, 4u);
                    i0 = _mm512_or_epi32(i0, _mm512_slli_epi32(_mm512_and_epi32(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(w0)), sh2_v), m3_v), 4));
                    i1 = _mm512_or_epi32(i1, _mm512_slli_epi32(_mm512_and_epi32(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(w1)), sh2_v), m3_v), 4));
                }
                const __m512 v0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(i0, half_v));
                const __m512 v1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(i1, half_v));
                if (w0_tk > 1e-9f) {
                    const __m512 ws = _mm512_set1_ps(w0_tk * sc);
                    o_reg[0][b * 2u + 0u] = _mm512_fmadd_ps(ws, v0, o_reg[0][b * 2u + 0u]);
                    o_reg[0][b * 2u + 1u] = _mm512_fmadd_ps(ws, v1, o_reg[0][b * 2u + 1u]);
                }
                if (w1_tk > 1e-9f) {
                    const __m512 ws = _mm512_set1_ps(w1_tk * sc);
                    o_reg[1][b * 2u + 0u] = _mm512_fmadd_ps(ws, v0, o_reg[1][b * 2u + 0u]);
                    o_reg[1][b * 2u + 1u] = _mm512_fmadd_ps(ws, v1, o_reg[1][b * 2u + 1u]);
                }
            }
        }
        for (uint32_t qi = 0u; qi < nb; ++qi)
            for (uint32_t k = 0u; k < 8u; ++k) _mm512_storeu_ps(o_ptrs[qi] + k * 16u, o_reg[qi][k]);
        return;
    }
    for (uint32_t qi = 0u; qi < nb; ++qi) std::fill_n(o_ptrs[qi], head_dim, 0.0f);
    for (uint32_t tk = min_all; tk < max_all; ++tk) {
        bool any = false;
        float wq[4];
        for (uint32_t qi = 0u; qi < nb; ++qi) {
            const float w = (tk >= q_mins[qi] && tk < q_maxs[qi]) ? w_ptrs[qi][tk] : 0.0f;
            wq[qi] = w;
            if (w > 1e-9f) any = true;
        }
        if (!any) continue;
        const uint8_t* vp = v_bytes + (static_cast<std::size_t>(tk) * n_kv_heads + kv_h) * v_stride;
        const auto* sc_p = reinterpret_cast<const uint16_t*>(vp);
        const uint8_t* lo_p = vp + sc_b;
        const uint8_t* hi_p = lo_p + lo4_b;
        for (uint32_t b = 0u; b < n_blks; ++b) {
            const uint32_t d0 = b << 5u;
            const float sc = f16_to_f32(sc_p[b]);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo_p + (d0 >> 1u)));
            const __m128i lo = _mm_and_si128(raw, m0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
            __m512i i0 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi));
            __m512i i1 = _mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi));
            if constexpr (BITS == 5) {
                uint32_t w = 0u;
                std::memcpy(&w, hi_p + (d0 >> 3u), 4u);
                i0 = _mm512_or_epi32(i0, _mm512_maskz_set1_epi32(static_cast<__mmask16>(w & 0xFFFFu), 16));
                i1 = _mm512_or_epi32(i1, _mm512_maskz_set1_epi32(static_cast<__mmask16>(w >> 16u), 16));
            } else if constexpr (BITS == 6) {
                uint32_t w0 = 0u, w1 = 0u;
                std::memcpy(&w0, hi_p + (d0 >> 2u) + 0u, 4u);
                std::memcpy(&w1, hi_p + (d0 >> 2u) + 4u, 4u);
                i0 = _mm512_or_epi32(i0, _mm512_slli_epi32(_mm512_and_epi32(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(w0)), sh2_v), m3_v), 4));
                i1 = _mm512_or_epi32(i1, _mm512_slli_epi32(_mm512_and_epi32(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(w1)), sh2_v), m3_v), 4));
            }
            const __m512 v0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(i0, half_v));
            const __m512 v1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(i1, half_v));
            for (uint32_t qi = 0u; qi < nb; ++qi) {
                if (wq[qi] <= 1e-9f) continue;
                const __m512 ws = _mm512_set1_ps(wq[qi] * sc);
                float* op = o_ptrs[qi] + d0;
                _mm512_storeu_ps(op + 0u,  _mm512_fmadd_ps(ws, v0, _mm512_loadu_ps(op + 0u)));
                _mm512_storeu_ps(op + 16u, _mm512_fmadd_ps(ws, v1, _mm512_loadu_ps(op + 16u)));
            }
        }
    }
}

template <int BITS>
__attribute__((target("avx2,fma,f16c")))
static void attention_kpc_page_scores_avx2(
    uint32_t nb, const float* const* q_ptrs,
    const uint8_t* page_ptr, uint32_t head_dim,
    float* out_acc32_batch) noexcept {
    const auto* zp_p = reinterpret_cast<const uint16_t*>(page_ptr);
    const auto* sc_p = reinterpret_cast<const uint16_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 2u);
    const uint8_t* lo_base = page_ptr + static_cast<std::size_t>(head_dim) * 4u;
    const uint8_t* hi_base = page_ptr + static_cast<std::size_t>(head_dim) * 20u;
    constexpr std::size_t hi_row_b = (BITS == 5) ? 4u : ((BITS == 6) ? 8u : 0u);

    alignas(32) float q_sc_buf[4][512];
    __m256 acc[4][4];
    for (uint32_t qi = 0u; qi < nb; ++qi) {
        const float* qv = q_ptrs[qi];
        __m256 zdot = _mm256_setzero_ps();
        for (uint32_t d = 0u; d < head_dim; d += 8u) {
            const __m256 q8 = _mm256_loadu_ps(qv + d);
            const __m256 z8 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(zp_p + d)));
            const __m256 s8 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc_p + d)));
            zdot = _mm256_fmadd_ps(q8, z8, zdot);
            _mm256_store_ps(q_sc_buf[qi] + d, _mm256_mul_ps(q8, s8));
        }
        __m128 lo128 = _mm256_castps256_ps128(zdot);
        __m128 hi128 = _mm256_extractf128_ps(zdot, 1);
        __m128 s4 = _mm_add_ps(lo128, hi128);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        const __m256 zd = _mm256_set1_ps(_mm_cvtss_f32(s4));
        for (int k = 0; k < 4; ++k) acc[qi][k] = zd;
    }

    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i sh1_v = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i sh2_v = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i m1_v  = _mm256_set1_epi32(1);
    const __m256i m3_v  = _mm256_set1_epi32(3);
    for (uint32_t d = 0u; d < head_dim; ++d) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo_base + static_cast<std::size_t>(d) * 16u));
        const __m128i lo = _mm_and_si128(raw, m0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
        const __m128i b0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i b1 = _mm_unpackhi_epi8(lo, hi);
        __m256i iv[4] = {
            _mm256_cvtepu8_epi32(b0),
            _mm256_cvtepu8_epi32(_mm_srli_si128(b0, 8)),
            _mm256_cvtepu8_epi32(b1),
            _mm256_cvtepu8_epi32(_mm_srli_si128(b1, 8)),
        };
        if constexpr (BITS == 5) {
            uint32_t w = 0u;
            std::memcpy(&w, hi_base + static_cast<std::size_t>(d) * hi_row_b, 4u);
            for (int k = 0; k < 4; ++k) {
                const __m256i wk = _mm256_set1_epi32(static_cast<int>(w >> (k * 8)));
                iv[k] = _mm256_or_si256(iv[k], _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(wk, sh1_v), m1_v), 4));
            }
        } else if constexpr (BITS == 6) {
            uint32_t w0 = 0u, w1 = 0u;
            std::memcpy(&w0, hi_base + static_cast<std::size_t>(d) * hi_row_b + 0u, 4u);
            std::memcpy(&w1, hi_base + static_cast<std::size_t>(d) * hi_row_b + 4u, 4u);
            const uint32_t ws[4] = { w0, w0 >> 16u, w1, w1 >> 16u };
            for (int k = 0; k < 4; ++k) {
                const __m256i wk = _mm256_set1_epi32(static_cast<int>(ws[k]));
                iv[k] = _mm256_or_si256(iv[k], _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(wk, sh2_v), m3_v), 4));
            }
        }
        const __m256 uv[4] = {
            _mm256_cvtepi32_ps(iv[0]), _mm256_cvtepi32_ps(iv[1]),
            _mm256_cvtepi32_ps(iv[2]), _mm256_cvtepi32_ps(iv[3]),
        };
        for (uint32_t qi = 0u; qi < nb; ++qi) {
            const __m256 qsd = _mm256_set1_ps(q_sc_buf[qi][d]);
            for (int k = 0; k < 4; ++k) acc[qi][k] = _mm256_fmadd_ps(qsd, uv[k], acc[qi][k]);
        }
    }
    for (uint32_t qi = 0u; qi < nb; ++qi) {
        for (int k = 0; k < 4; ++k) _mm256_store_ps(out_acc32_batch + qi * 32u + k * 8u, acc[qi][k]);
    }
}

template <int BITS>
__attribute__((target("avx2,fma,f16c")))
static void attention_kpc_accum_v_avx2(
    uint32_t nb, float* const* o_ptrs, const float* const* w_ptrs,
    const uint32_t* q_mins, const uint32_t* q_maxs,
    const uint8_t* v_bytes, std::size_t v_stride,
    uint32_t n_kv_heads, uint32_t kv_h,
    uint32_t min_all, uint32_t max_all, uint32_t head_dim) noexcept {
    constexpr int kHalf = (1 << (BITS - 1));
    const uint32_t n_blks = (head_dim + 31u) >> 5u;
    const std::size_t sc_b  = ((static_cast<std::size_t>(n_blks) * 2u) + 3u) & ~std::size_t(3u);
    const std::size_t lo4_b = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i half_v = _mm256_set1_epi32(kHalf);
    const __m256i sh1_v = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i sh2_v = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i m1_v  = _mm256_set1_epi32(1);
    const __m256i m3_v  = _mm256_set1_epi32(3);

    for (uint32_t qi = 0u; qi < nb; ++qi) std::fill_n(o_ptrs[qi], head_dim, 0.0f);
    for (uint32_t tk = min_all; tk < max_all; ++tk) {
        bool any = false;
        float wq[4];
        for (uint32_t qi = 0u; qi < nb; ++qi) {
            const float w = (tk >= q_mins[qi] && tk < q_maxs[qi]) ? w_ptrs[qi][tk] : 0.0f;
            wq[qi] = w;
            if (w > 1e-9f) any = true;
        }
        if (!any) continue;
        const uint8_t* vp = v_bytes + (static_cast<std::size_t>(tk) * n_kv_heads + kv_h) * v_stride;
        const auto* sc_p = reinterpret_cast<const uint16_t*>(vp);
        const uint8_t* lo_p = vp + sc_b;
        const uint8_t* hi_p = lo_p + lo4_b;
        for (uint32_t b = 0u; b < n_blks; ++b) {
            const uint32_t d0 = b << 5u;
            const float sc = f16_to_f32(sc_p[b]);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo_p + (d0 >> 1u)));
            const __m128i lo = _mm_and_si128(raw, m0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
            const __m128i b0 = _mm_unpacklo_epi8(lo, hi);
            const __m128i b1 = _mm_unpackhi_epi8(lo, hi);
            __m256i iv[4] = {
                _mm256_cvtepu8_epi32(b0),
                _mm256_cvtepu8_epi32(_mm_srli_si128(b0, 8)),
                _mm256_cvtepu8_epi32(b1),
                _mm256_cvtepu8_epi32(_mm_srli_si128(b1, 8)),
            };
            if constexpr (BITS == 5) {
                uint32_t w = 0u;
                std::memcpy(&w, hi_p + (d0 >> 3u), 4u);
                for (int k = 0; k < 4; ++k) {
                    const __m256i wk = _mm256_set1_epi32(static_cast<int>(w >> (k * 8)));
                    iv[k] = _mm256_or_si256(iv[k], _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(wk, sh1_v), m1_v), 4));
                }
            } else if constexpr (BITS == 6) {
                uint32_t w0 = 0u, w1 = 0u;
                std::memcpy(&w0, hi_p + (d0 >> 2u) + 0u, 4u);
                std::memcpy(&w1, hi_p + (d0 >> 2u) + 4u, 4u);
                const uint32_t ws[4] = { w0, w0 >> 16u, w1, w1 >> 16u };
                for (int k = 0; k < 4; ++k) {
                    const __m256i wk = _mm256_set1_epi32(static_cast<int>(ws[k]));
                    iv[k] = _mm256_or_si256(iv[k], _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(wk, sh2_v), m3_v), 4));
                }
            }
            const __m256 vv[4] = {
                _mm256_cvtepi32_ps(_mm256_sub_epi32(iv[0], half_v)),
                _mm256_cvtepi32_ps(_mm256_sub_epi32(iv[1], half_v)),
                _mm256_cvtepi32_ps(_mm256_sub_epi32(iv[2], half_v)),
                _mm256_cvtepi32_ps(_mm256_sub_epi32(iv[3], half_v)),
            };
            for (uint32_t qi = 0u; qi < nb; ++qi) {
                if (wq[qi] <= 1e-9f) continue;
                const __m256 ws = _mm256_set1_ps(wq[qi] * sc);
                float* op = o_ptrs[qi] + d0;
                for (int k = 0; k < 4; ++k) {
                    _mm256_storeu_ps(op + k * 8u, _mm256_fmadd_ps(ws, vv[k], _mm256_loadu_ps(op + k * 8u)));
                }
            }
        }
    }
}
#endif

static void attention_f32_impl(ThreadPool& pool, SimdLevel simd,
                               const float* q, const void* k, const void* v, float* out,
                               const AttentionParams& p) {
    if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
        return;
    }
    const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
    const uint32_t gqa_ratio = p.n_heads / p.n_kv_heads;
    const std::size_t total = static_cast<std::size_t>(p.seq_q) * p.n_heads;
    const std::size_t kv_stride = kv_head_stride_bytes(p.kv_dtype, p.head_dim);
    const std::size_t k_stride  = kv_k_head_stride_bytes(p.kv_dtype, p.head_dim);
    const std::size_t v_stride  = kv_v_head_stride_bytes(p.kv_dtype, p.head_dim);
    const auto* k_bytes = static_cast<const uint8_t*>(k);
    const auto* v_bytes = static_cast<const uint8_t*>(v);

    // Prefill / multi-Q / high-GQA fast path: dequantize each active (kv_h, tk) ONCE into a contiguous
    // [n_kv_heads, span, head_dim] FP32 staging cache (avoids seq_q * gqa_ratio redundant scalar KV decodes,
    // and keeps K/V 100% sequential in L2/L3 for AVX2/AVX-512 dot + FMA axpy!).
    const uint32_t max_kv_all = p.causal
        ? std::min<uint32_t>(p.seq_kv, p.pos_offset + p.seq_q)
        : p.seq_kv;
    const uint32_t q0_max = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
    const uint32_t min_kv_all = (p.sliding_window > 0u && q0_max > p.sliding_window)
        ? (q0_max - p.sliding_window)
        : 0u;
    const uint32_t span_all = (max_kv_all > min_kv_all) ? (max_kv_all - min_kv_all) : 0u;
    const std::size_t cache_elems = static_cast<std::size_t>(p.n_kv_heads) * span_all * p.head_dim;
    const bool has_direct_simd =
#if SI_X86_64
        ((simd == SimdLevel::Avx512F || simd == SimdLevel::Avx2Fma) &&
         (p.kv_dtype == KVDType::F32 || p.kv_dtype == KVDType::F16 || p.kv_dtype == KVDType::I8));
#else
        false;
#endif
    // Use pre-dequantized staging for multi-token prefill (seq_q >= 2) or non-SIMD quantized KV with GQA;
    // for single-token decode (seq_q == 1) with direct SIMD kernels (F32/F16/I8), stream KV directly in registers
    // to avoid per-layer staging writes/reads and 2x memory traffic.
    if (kv_dtype_is_kpc(p.kv_dtype)) {
        const uint32_t bits = kv_kpc_v_bits(p.kv_dtype);
        const std::size_t pg_bytes = kv_kpc_page_head_bytes(p.kv_dtype, p.head_dim);
        constexpr std::size_t hi_row_b = 8u;
        const uint32_t v_nblks = (p.head_dim + 31u) >> 5u;
        const std::size_t v_sc_b  = ((static_cast<std::size_t>(v_nblks) * 2u) + 3u) & ~std::size_t(3u);
        const std::size_t v_lo4_b = ((((static_cast<std::size_t>(p.head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
        const int32_t v_half = (1 << (static_cast<int>(bits) - 1));
        const uint32_t gqa = p.n_heads / p.n_kv_heads;
        const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
#if SI_X86_64
        static const bool has_avx512_kpc =
            (__builtin_cpu_init(),
             __builtin_cpu_supports("avx512f") != 0 &&
             __builtin_cpu_supports("avx512bw") != 0 &&
             __builtin_cpu_supports("avx512vl") != 0 &&
             __builtin_cpu_supports("f16c") != 0);
        static const bool has_avx2_kpc =
            (__builtin_cpu_init(),
             __builtin_cpu_supports("avx2") != 0 &&
             __builtin_cpu_supports("fma") != 0 &&
             __builtin_cpu_supports("f16c") != 0);
        if ((has_avx512_kpc || has_avx2_kpc) && (p.head_dim & 31u) == 0u && p.head_dim <= 512u) {
            struct QBatch { uint32_t kv_h; uint32_t nb; uint32_t tq[4]; uint32_t qh[4]; };
            const std::size_t total_qh_kpc = static_cast<std::size_t>(p.seq_q) * p.n_heads;
            const uint32_t max_nb = 4u;
            std::vector<QBatch> batches;
            batches.reserve((total_qh_kpc + max_nb - 1u) / max_nb);
            for (uint32_t kvh = 0u; kvh < p.n_kv_heads; ++kvh) {
                const uint32_t qh0 = kvh * gqa;
                QBatch cur{};
                cur.kv_h = kvh;
                cur.nb = 0u;
                for (uint32_t tq = 0u; tq < p.seq_q; ++tq) {
                    for (uint32_t g = 0u; g < gqa; ++g) {
                        cur.tq[cur.nb] = tq;
                        cur.qh[cur.nb] = qh0 + g;
                        if (++cur.nb == max_nb) {
                            batches.push_back(cur);
                            cur.nb = 0u;
                        }
                    }
                }
                if (cur.nb > 0u) batches.push_back(cur);
            }
            pool.parallel_for(batches.size(), [&](std::size_t b0, std::size_t b1) {
                thread_local std::vector<float> sc_all;
                const std::size_t need_sc = static_cast<std::size_t>(max_nb) * p.seq_kv;
                if (sc_all.size() < need_sc) sc_all.resize(need_sc);
                alignas(64) float acc_b[4 * 32];
                for (std::size_t bi = b0; bi < b1; ++bi) {
                    const auto& B = batches[bi];
                    const float* q_ptrs[4];
                    float* o_ptrs[4];
                    const float* w_ptrs[4];
                    uint32_t q_mins[4], q_maxs[4];
                    float max_s[4];
                    uint32_t min_all = p.seq_kv, max_all = 0u;
                    for (uint32_t qi = 0u; qi < B.nb; ++qi) {
                        q_ptrs[qi] = q + (static_cast<std::size_t>(B.tq[qi]) * p.n_heads + B.qh[qi]) * p.head_dim;
                        o_ptrs[qi] = out + (static_cast<std::size_t>(B.tq[qi]) * p.n_heads + B.qh[qi]) * p.head_dim;
                        w_ptrs[qi] = sc_all.data() + static_cast<std::size_t>(qi) * p.seq_kv;
                        const uint32_t q_pos = p.pos_offset + B.tq[qi];
                        const uint32_t mx = p.causal ? std::min(p.seq_kv, q_pos + 1u) : p.seq_kv;
                        const uint32_t mn = (p.sliding_window > 0u && mx > p.sliding_window) ? (mx - p.sliding_window) : 0u;
                        q_mins[qi] = mn;
                        q_maxs[qi] = mx;
                        max_s[qi] = -1e30f;
                        if (mx > mn) {
                            min_all = std::min(min_all, mn);
                            max_all = std::max(max_all, mx);
                        } else {
                            std::fill_n(o_ptrs[qi], p.head_dim, 0.0f);
                        }
                    }
                    if (max_all <= min_all) continue;
                    const uint32_t pg_beg = kv_kpc_tok_page(min_all);
                    const uint32_t pg_end = kv_kpc_tok_page(max_all - 1u) + 1u;
                    for (uint32_t pg = pg_beg; pg < pg_end; ++pg) {
                        const uint8_t* page_ptr = k_bytes + (static_cast<std::size_t>(pg) * p.n_kv_heads + B.kv_h) * pg_bytes;
                        if (pg == 0u) {
                            const auto* zp_p = reinterpret_cast<const uint16_t*>(page_ptr);
                            for (uint32_t qi = 0u; qi < B.nb; ++qi) {
                                float s0 = 0.0f;
                                const float* qp = q_ptrs[qi];
                                for (uint32_t d = 0u; d < p.head_dim; ++d) s0 += qp[d] * f16_to_f32(zp_p[d]);
                                acc_b[qi * 32u] = s0;
                            }
                        } else if (has_avx512_kpc) {
                            attention_kpc_page_scores_avx512<6>(B.nb, q_ptrs, page_ptr, p.head_dim, acc_b);
                        } else {
                            attention_kpc_page_scores_avx2<6>(B.nb, q_ptrs, page_ptr, p.head_dim, acc_b);
                        }
                        const uint32_t pt0 = kv_kpc_page_t0(pg);
                        const uint32_t pt1 = pt0 + kv_kpc_page_len(pg);
                        for (uint32_t qi = 0u; qi < B.nb; ++qi) {
                            const uint32_t t0 = std::max(q_mins[qi], pt0);
                            const uint32_t t1 = std::min(q_maxs[qi], pt1);
                            float* sp = sc_all.data() + static_cast<std::size_t>(qi) * p.seq_kv;
                            const float* ab = acc_b + qi * 32u;
                            float ms = max_s[qi];
                            for (uint32_t tk = t0; tk < t1; ++tk) {
                                float sc = ab[tk - pt0] * scale;
                                if (p.logit_softcap > 0.0f) sc = p.logit_softcap * std::tanh(sc / p.logit_softcap);
                                sp[tk] = sc;
                                if (sc > ms) ms = sc;
                            }
                            max_s[qi] = ms;
                        }
                    }
                    for (uint32_t qi = 0u; qi < B.nb; ++qi) {
                        if (q_maxs[qi] <= q_mins[qi]) continue;
                        float* sp = sc_all.data() + static_cast<std::size_t>(qi) * p.seq_kv;
                        const float sum_e = exp_sum_sub_inplace(simd, sp + q_mins[qi], q_maxs[qi] - q_mins[qi], max_s[qi]);
                        const float inv = 1.0f / sum_e;
                        for (uint32_t tk = q_mins[qi]; tk < q_maxs[qi]; ++tk) sp[tk] *= inv;
                    }
                    if (has_avx512_kpc) {
                        if (bits == 4u)      attention_kpc_accum_v_avx512<4>(B.nb, o_ptrs, w_ptrs, q_mins, q_maxs, v_bytes, v_stride, p.n_kv_heads, B.kv_h, min_all, max_all, p.head_dim);
                        else if (bits == 5u) attention_kpc_accum_v_avx512<5>(B.nb, o_ptrs, w_ptrs, q_mins, q_maxs, v_bytes, v_stride, p.n_kv_heads, B.kv_h, min_all, max_all, p.head_dim);
                        else                 attention_kpc_accum_v_avx512<6>(B.nb, o_ptrs, w_ptrs, q_mins, q_maxs, v_bytes, v_stride, p.n_kv_heads, B.kv_h, min_all, max_all, p.head_dim);
                    } else {
                        if (bits == 4u)      attention_kpc_accum_v_avx2<4>(B.nb, o_ptrs, w_ptrs, q_mins, q_maxs, v_bytes, v_stride, p.n_kv_heads, B.kv_h, min_all, max_all, p.head_dim);
                        else if (bits == 5u) attention_kpc_accum_v_avx2<5>(B.nb, o_ptrs, w_ptrs, q_mins, q_maxs, v_bytes, v_stride, p.n_kv_heads, B.kv_h, min_all, max_all, p.head_dim);
                        else                 attention_kpc_accum_v_avx2<6>(B.nb, o_ptrs, w_ptrs, q_mins, q_maxs, v_bytes, v_stride, p.n_kv_heads, B.kv_h, min_all, max_all, p.head_dim);
                    }
                }
            });
            return;
        }
#endif
        const std::size_t total_qh = static_cast<std::size_t>(p.seq_q) * p.n_heads;
        pool.parallel_for(total_qh, [&](std::size_t beg, std::size_t end) {
            std::vector<float> scores(p.seq_kv);
            std::vector<float> q_sc(p.head_dim);
            alignas(64) float acc32[32];
            alignas(64) float u32[32];
            for (std::size_t task = beg; task < end; ++task) {
                const uint32_t tq = static_cast<uint32_t>(task / p.n_heads);
                const uint32_t qh = static_cast<uint32_t>(task % p.n_heads);
                const uint32_t kv_h = qh / gqa;
                const uint32_t q_pos = p.pos_offset + tq;
                const uint32_t max_kv = p.causal ? std::min(p.seq_kv, q_pos + 1u) : p.seq_kv;
                const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window) ? (max_kv - p.sliding_window) : 0u;
                float* o_vec = out + (static_cast<std::size_t>(tq) * p.n_heads + qh) * p.head_dim;
                if (max_kv <= min_kv) {
                    std::fill_n(o_vec, p.head_dim, 0.0f);
                    continue;
                }
                const float* q_vec = q + (static_cast<std::size_t>(tq) * p.n_heads + qh) * p.head_dim;
                const uint32_t pg_beg = kv_kpc_tok_page(min_kv);
                const uint32_t pg_end = kv_kpc_tok_page(max_kv - 1u) + 1u;
                float max_s = -1e30f;
                for (uint32_t pg = pg_beg; pg < pg_end; ++pg) {
                    const uint8_t* page_ptr = k_bytes + (static_cast<std::size_t>(pg) * p.n_kv_heads + kv_h) * pg_bytes;
                    const auto* zp_p = reinterpret_cast<const uint16_t*>(page_ptr);
                    const auto* sc_p = reinterpret_cast<const uint16_t*>(page_ptr + static_cast<std::size_t>(p.head_dim) * 2u);
                    const uint8_t* lo_base = page_ptr + static_cast<std::size_t>(p.head_dim) * 4u;
                    const uint8_t* hi_base = page_ptr + static_cast<std::size_t>(p.head_dim) * 20u;
                    float q_dot_zp = 0.0f;
                    for (uint32_t d = 0u; d < p.head_dim; ++d) {
                        const float qv = q_vec[d];
                        q_dot_zp += qv * f16_to_f32(zp_p[d]);
                        q_sc[d] = qv * f16_to_f32(sc_p[d]);
                    }
                    for (uint32_t s = 0u; s < 32u; ++s) acc32[s] = q_dot_zp;
                    if (pg > 0u) {
                        for (uint32_t d = 0u; d < p.head_dim; ++d) {
                            const float qsd = q_sc[d];
                            const uint8_t* lo_row = lo_base + static_cast<std::size_t>(d) * 16u;
                            uint32_t w0 = 0u, w1 = 0u;
                            std::memcpy(&w0, hi_base + static_cast<std::size_t>(d) * hi_row_b + 0u, 4u);
                            std::memcpy(&w1, hi_base + static_cast<std::size_t>(d) * hi_row_b + 4u, 4u);
                            for (uint32_t b = 0u; b < 8u; ++b) {
                                const uint8_t byte = lo_row[b];
                                const uint32_t s0 = 2u * b;
                                u32[s0 + 0u] = static_cast<float>((byte & 0x0Fu) | (((w0 >> ((s0 + 0u) * 2u)) & 3u) << 4u));
                                u32[s0 + 1u] = static_cast<float>((byte >> 4u)   | (((w0 >> ((s0 + 1u) * 2u)) & 3u) << 4u));
                            }
                            for (uint32_t b = 8u; b < 16u; ++b) {
                                const uint8_t byte = lo_row[b];
                                const uint32_t s0 = 2u * b;
                                u32[s0 + 0u] = static_cast<float>((byte & 0x0Fu) | (((w1 >> (((s0 + 0u) & 15u) * 2u)) & 3u) << 4u));
                                u32[s0 + 1u] = static_cast<float>((byte >> 4u)   | (((w1 >> (((s0 + 1u) & 15u) * 2u)) & 3u) << 4u));
                            }
                            for (uint32_t s = 0u; s < 32u; ++s) acc32[s] += qsd * u32[s];
                        }
                    }
                    const uint32_t pt0 = kv_kpc_page_t0(pg);
                    const uint32_t t0 = std::max(min_kv, pt0);
                    const uint32_t t1 = std::min(max_kv, pt0 + kv_kpc_page_len(pg));
                    for (uint32_t tk = t0; tk < t1; ++tk) {
                        float sc = acc32[tk - pt0] * scale;
                        if (p.logit_softcap > 0.0f) sc = p.logit_softcap * std::tanh(sc / p.logit_softcap);
                        scores[tk] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                }
                const float sum_exp = exp_sum_sub_inplace(simd, scores.data() + min_kv, max_kv - min_kv, max_s);
                const float inv = 1.0f / sum_exp;
                std::fill_n(o_vec, p.head_dim, 0.0f);
                for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
                    const float w = scores[tk] * inv;
                    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(tk) * p.n_kv_heads + kv_h) * v_stride;
                    const auto* sc_p = reinterpret_cast<const uint16_t*>(vp);
                    const uint8_t* lo_p = vp + v_sc_b;
                    const uint8_t* hi_p = lo_p + v_lo4_b;
                    for (uint32_t b = 0u; b < v_nblks; ++b) {
                        const float ws = w * f16_to_f32(sc_p[b]);
                        const uint32_t d0 = b << 5u;
                        const uint32_t d1 = std::min(d0 + 32u, p.head_dim);
                        if (bits == 4u) {
                            for (uint32_t d = d0; d < d1; ++d) {
                                const int32_t qi = static_cast<int32_t>((lo_p[d >> 1u] >> ((d & 1u) * 4u)) & 0x0Fu) - v_half;
                                o_vec[d] += ws * static_cast<float>(qi);
                            }
                        } else if (bits == 5u) {
                            for (uint32_t d = d0; d < d1; ++d) {
                                const uint32_t lo4 = (lo_p[d >> 1u] >> ((d & 1u) * 4u)) & 0x0Fu;
                                const uint32_t hi  = (hi_p[d >> 3u] >> (d & 7u)) & 1u;
                                const int32_t qi = static_cast<int32_t>(lo4 | (hi << 4u)) - v_half;
                                o_vec[d] += ws * static_cast<float>(qi);
                            }
                        } else {
                            for (uint32_t d = d0; d < d1; ++d) {
                                const uint32_t lo4 = (lo_p[d >> 1u] >> ((d & 1u) * 4u)) & 0x0Fu;
                                const uint32_t hi  = (hi_p[d >> 2u] >> ((d & 3u) * 2u)) & 3u;
                                const int32_t qi = static_cast<int32_t>(lo4 | (hi << 4u)) - v_half;
                                o_vec[d] += ws * static_cast<float>(qi);
                            }
                        }
                    }
                }
            }
        });
        return;
    }
    const bool is_direct_fp_kv = kv_dtype_is_fp_micro(p.kv_dtype) && (p.head_dim & 15u) == 0u && p.head_dim <= 512u;
    // Fast GQA-batched (decode + Split-K across threads) and 8-Q-tiled (prefill) direct-integer AVX-512 path!
    // Unpacks each K and V token ONCE into ZMM int16 registers across up to 8 Q vectors (ZERO FP16/FP32 dequant!).
#if SI_X86_64
    const bool is_batch_qs_kv =
        (p.kv_dtype == KVDType::Q8_INT4 || p.kv_dtype == KVDType::Q8_INT5 ||
         p.kv_dtype == KVDType::Q8_INT6 || p.kv_dtype == KVDType::Q8_INT8);
    if (is_direct_fp_kv && p.kv_dtype != KVDType::F16_NVFP4 && (!kv_dtype_is_qs_int(p.kv_dtype) || is_batch_qs_kv) && (p.head_dim & 31u) == 0u && span_all > 0u) {
        static const bool has_avx512_fp_kv =
            (__builtin_cpu_init(),
             __builtin_cpu_supports("avx512f") != 0 &&
             __builtin_cpu_supports("avx512bw") != 0 &&
             __builtin_cpu_supports("avx512vl") != 0 &&
             __builtin_cpu_supports("f16c") != 0);
        static const bool has_avxvnni_fp_kv =
#if SI_HAVE_AVXVNNI_TARGET
            (__builtin_cpu_init(),
             __builtin_cpu_supports("avx2") != 0 &&
             __builtin_cpu_supports("fma") != 0 &&
             __builtin_cpu_supports("f16c") != 0 &&
             __builtin_cpu_supports("avxvnni") != 0);
#else
            false;
#endif
        static const bool has_avx2_fp_kv =
            (__builtin_cpu_init(),
             __builtin_cpu_supports("avx2") != 0 &&
             __builtin_cpu_supports("fma") != 0 &&
             __builtin_cpu_supports("f16c") != 0);
        if (has_avx512_fp_kv || has_avx2_fp_kv) {
            constexpr uint32_t kCpuTileKv = 2048u;
            auto run_tile_raw = [&](uint32_t nb, const float* const* q_ptrs,
                                    const uint32_t* q_mins, const uint32_t* q_maxs,
                                    uint32_t kv_h, uint32_t tb, uint32_t te,
                                    float* sc_buf, float* om, float* ol, float* const* oo) {
                auto disp_hp = [&]<bool HP>() {
                    if (has_avx512_fp_kv) {
                        switch (p.kv_dtype) {
                            case KVDType::NVFP4:    attention_fp_batch_range_avx512<KVDType::NVFP4,    HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_NVFP4: attention_fp_batch_range_avx512<KVDType::Q8_NVFP4, HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_INT4:  attention_fp_batch_range_avx512<KVDType::Q8_INT4,  HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_INT5:  attention_fp_batch_range_avx512<KVDType::Q8_INT5,  HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_INT6:  attention_fp_batch_range_avx512<KVDType::Q8_INT6,  HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_INT8:  attention_fp_batch_range_avx512<KVDType::Q8_INT8,  HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::MXFP4:    attention_fp_batch_range_avx512<KVDType::MXFP4,    HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::FP8:      attention_fp_batch_range_avx512<KVDType::FP8,      HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            default:                attention_fp_batch_range_avx512<KVDType::MXFP8,    HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                        }
                    } else if (has_avxvnni_fp_kv) {
#if SI_HAVE_AVXVNNI_TARGET
                        switch (p.kv_dtype) {
                            case KVDType::NVFP4:    attention_fp_batch_range_avxvnni<KVDType::NVFP4,    HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_NVFP4: attention_fp_batch_range_avxvnni<KVDType::Q8_NVFP4, HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_INT4:  attention_fp_batch_range_avxvnni<KVDType::Q8_INT4,  HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_INT5:  attention_fp_batch_range_avxvnni<KVDType::Q8_INT5,  HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_INT6:  attention_fp_batch_range_avxvnni<KVDType::Q8_INT6,  HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_INT8:  attention_fp_batch_range_avxvnni<KVDType::Q8_INT8,  HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::MXFP4:    attention_fp_batch_range_avxvnni<KVDType::MXFP4,    HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::FP8:      attention_fp_batch_range_avxvnni<KVDType::FP8,      HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            default:                attention_fp_batch_range_avxvnni<KVDType::MXFP8,    HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                        }
#endif
                    } else {
                        switch (p.kv_dtype) {
                            case KVDType::NVFP4:    attention_fp_batch_range_avx2<KVDType::NVFP4,    HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_NVFP4: attention_fp_batch_range_avx2<KVDType::Q8_NVFP4, HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_INT4:  attention_fp_batch_range_avx2<KVDType::Q8_INT4,  HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_INT5:  attention_fp_batch_range_avx2<KVDType::Q8_INT5,  HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_INT6:  attention_fp_batch_range_avx2<KVDType::Q8_INT6,  HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::Q8_INT8:  attention_fp_batch_range_avx2<KVDType::Q8_INT8,  HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::MXFP4:    attention_fp_batch_range_avx2<KVDType::MXFP4,    HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            case KVDType::FP8:      attention_fp_batch_range_avx2<KVDType::FP8,      HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                            default:                attention_fp_batch_range_avx2<KVDType::MXFP8,    HP>(nb, q_ptrs, q_mins, q_maxs, k_bytes, v_bytes, k_stride, v_stride, p.n_kv_heads, kv_h, tb, te, p.head_dim, scale, p.logit_softcap, sc_buf, om, ol, oo); break;
                        }
                    }
                };
                if (scale > 0.25f) disp_hp.template operator()<true>();
                else               disp_hp.template operator()<false>();
            };
            auto run_batch = [&](uint32_t nb, const float* const* q_ptrs,
                                 const uint32_t* q_mins, const uint32_t* q_maxs,
                                 uint32_t kv_h, uint32_t kv_beg, uint32_t kv_end,
                                 float* sc_buf, float* om, float* ol, float* const* oo) {
                if (kv_end <= kv_beg || (kv_end - kv_beg) <= kCpuTileKv) {
                    run_tile_raw(nb, q_ptrs, q_mins, q_maxs, kv_h, kv_beg, kv_end, sc_buf, om, ol, oo);
                    return;
                }
                alignas(64) float tmp_o[8][512];
                float* tmp_ptrs[8];
                for (uint32_t j = 0u; j < nb; ++j) {
                    om[j] = -std::numeric_limits<float>::infinity();
                    ol[j] = 0.0f;
                    std::fill_n(oo[j], p.head_dim, 0.0f);
                    tmp_ptrs[j] = tmp_o[j];
                }
                for (uint32_t tb = kv_beg; tb < kv_end; tb += kCpuTileKv) {
                    const uint32_t te = std::min<uint32_t>(kv_end, tb + kCpuTileKv);
                    float tm[8], tl[8];
                    run_tile_raw(nb, q_ptrs, q_mins, q_maxs, kv_h, tb, te, sc_buf, tm, tl, tmp_ptrs);
                    for (uint32_t j = 0u; j < nb; ++j) {
                        if (!(tl[j] > 0.0f)) continue;
                        if (ol[j] > 0.0f) {
                            const float mn = std::max(om[j], tm[j]);
                            const float a0 = std::exp(om[j] - mn);
                            const float a1 = std::exp(tm[j] - mn);
                            ol[j] = ol[j] * a0 + tl[j] * a1;
                            om[j] = mn;
                            for (uint32_t d = 0u; d < p.head_dim; ++d) oo[j][d] = oo[j][d] * a0 + tmp_o[j][d] * a1;
                        } else {
                            om[j] = tm[j];
                            ol[j] = tl[j];
                            std::memcpy(oo[j], tmp_o[j], static_cast<std::size_t>(p.head_dim) * sizeof(float));
                        }
                    }
                }
            };
            if (p.seq_q == 1u) {
                // Split-K across threads + GQA head batching (up to 8 Q heads share every K/V unpack!)
                const uint32_t n_thr = static_cast<uint32_t>(std::max<std::size_t>(1u, pool.num_threads()));
                const uint32_t g_sz  = 8u;
                const uint32_t g_chunks = (gqa_ratio + g_sz - 1u) / g_sz;
                const uint32_t base_jobs = p.n_kv_heads * g_chunks;
                uint32_t n_splits = (span_all >= 128u && base_jobs < n_thr)
                    ? std::min<uint32_t>(16u, std::max<uint32_t>(1u, (n_thr + base_jobs - 1u) / base_jobs))
                    : 1u;
                if (span_all < n_splits * 32u) n_splits = std::max<uint32_t>(1u, span_all / 32u);
                const uint32_t chunk = (span_all + n_splits - 1u) / n_splits;
                const uint32_t n_jobs = base_jobs * n_splits;
                if (n_splits == 1u) {
                    pool.parallel_for(base_jobs, [&](std::size_t jb, std::size_t je) {
                        thread_local std::vector<float> sc_buf;
                        if (sc_buf.size() < g_sz * std::min<uint32_t>(span_all, kCpuTileKv)) sc_buf.resize(g_sz * std::min<uint32_t>(span_all, kCpuTileKv));
                        for (std::size_t job = jb; job < je; ++job) {
                            const uint32_t kv_h = static_cast<uint32_t>(job / g_chunks);
                            const uint32_t gc   = static_cast<uint32_t>(job % g_chunks);
                            const uint32_t h_beg = kv_h * gqa_ratio + gc * g_sz;
                            const uint32_t nb    = std::min<uint32_t>(g_sz, (kv_h + 1u) * gqa_ratio - h_beg);
                            const float* q_ptrs[8];
                            float* o_ptrs[8];
                            uint32_t q_mins[8], q_maxs[8];
                            float om[8], ol[8];
                            for (uint32_t j = 0u; j < nb; ++j) {
                                q_ptrs[j] = q + static_cast<std::size_t>(h_beg + j) * p.head_dim;
                                o_ptrs[j] = out + static_cast<std::size_t>(h_beg + j) * p.head_dim;
                                q_mins[j] = min_kv_all;
                                q_maxs[j] = max_kv_all;
                            }
                            run_batch(nb, q_ptrs, q_mins, q_maxs, kv_h, min_kv_all, max_kv_all, sc_buf.data(), om, ol, o_ptrs);
                            for (uint32_t j = 0u; j < nb; ++j) {
                                const float inv = (ol[j] > 0.0f) ? (1.0f / ol[j]) : 0.0f;
                                for (uint32_t d = 0u; d < p.head_dim; ++d) o_ptrs[j][d] *= inv;
                            }
                        }
                    });
                } else {
                    thread_local std::vector<float> po, pm, pl;
                    const std::size_t need_po = static_cast<std::size_t>(p.n_heads) * n_splits * p.head_dim;
                    const std::size_t need_ml = static_cast<std::size_t>(p.n_heads) * n_splits;
                    if (po.size() < need_po) po.resize(need_po);
                    if (pm.size() < need_ml) pm.resize(need_ml);
                    if (pl.size() < need_ml) pl.resize(need_ml);
                    float* const po_ptr = po.data();
                    float* const pm_ptr = pm.data();
                    float* const pl_ptr = pl.data();
                    pool.parallel_for(n_jobs, [&](std::size_t jb, std::size_t je) {
                        thread_local std::vector<float> sc_buf;
                        if (sc_buf.size() < 8u * std::min<uint32_t>(chunk, kCpuTileKv)) sc_buf.resize(8u * std::min<uint32_t>(chunk, kCpuTileKv));
                        for (std::size_t job = jb; job < je; ++job) {
                            const uint32_t sp   = static_cast<uint32_t>(job % n_splits);
                            const uint32_t bg   = static_cast<uint32_t>(job / n_splits);
                            const uint32_t kv_h = bg / g_chunks;
                            const uint32_t gc   = bg % g_chunks;
                            const uint32_t h_beg = kv_h * gqa_ratio + gc * g_sz;
                            const uint32_t nb    = std::min<uint32_t>(g_sz, (kv_h + 1u) * gqa_ratio - h_beg);
                            const uint32_t k0    = min_kv_all + sp * chunk;
                            const uint32_t k1    = std::min<uint32_t>(max_kv_all, k0 + chunk);
                            const float* q_ptrs[8];
                            float* o_ptrs[8];
                            uint32_t q_mins[8], q_maxs[8];
                            float om[8], ol[8];
                            for (uint32_t j = 0u; j < nb; ++j) {
                                const uint32_t h = h_beg + j;
                                q_ptrs[j] = q + static_cast<std::size_t>(h) * p.head_dim;
                                o_ptrs[j] = po_ptr + (static_cast<std::size_t>(h) * n_splits + sp) * p.head_dim;
                                q_mins[j] = min_kv_all;
                                q_maxs[j] = max_kv_all;
                            }
                            run_batch(nb, q_ptrs, q_mins, q_maxs, kv_h, k0, k1, sc_buf.data(), om, ol, o_ptrs);
                            for (uint32_t j = 0u; j < nb; ++j) {
                                const std::size_t sl = static_cast<std::size_t>(h_beg + j) * n_splits + sp;
                                pm_ptr[sl] = om[j];
                                pl_ptr[sl] = ol[j];
                            }
                        }
                    });
                    // Reduce partial splits across heads
                    for (uint32_t h = 0u; h < p.n_heads; ++h) {
                        float mmax = -std::numeric_limits<float>::infinity();
                        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
                            mmax = std::max(mmax, pm[static_cast<std::size_t>(h) * n_splits + sp]);
                        }
                        float* dst = out + static_cast<std::size_t>(h) * p.head_dim;
                        std::fill_n(dst, p.head_dim, 0.0f);
                        float ltot = 0.0f;
                        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
                            const std::size_t sl = static_cast<std::size_t>(h) * n_splits + sp;
                            const float lv = pl[sl];
                            if (lv <= 0.0f) continue;
                            const float w = std::exp(pm[sl] - mmax);
                            ltot += lv * w;
                            const float* src_o = po.data() + sl * p.head_dim;
                            for (uint32_t d = 0u; d < p.head_dim; ++d) dst[d] += src_o[d] * w;
                        }
                        const float inv = (ltot > 0.0f) ? (1.0f / ltot) : 0.0f;
                        for (uint32_t d = 0u; d < p.head_dim; ++d) dst[d] *= inv;
                    }
                }
                return;
            } else {
                // Multi-Q prefill: tile 8 consecutive Q tokens per head so each K/V unpack serves 8 Q rows!
                const uint32_t q_tiles = (p.seq_q + 7u) / 8u;
                const std::size_t n_jobs = static_cast<std::size_t>(p.n_heads) * q_tiles;
                pool.parallel_for(n_jobs, [&](std::size_t jb, std::size_t je) {
                    thread_local std::vector<float> sc_buf;
                    for (std::size_t job = jb; job < je; ++job) {
                        const uint32_t h   = static_cast<uint32_t>(job / q_tiles);
                        const uint32_t qt  = static_cast<uint32_t>(job % q_tiles);
                        const uint32_t kv_h = h / gqa_ratio;
                        const uint32_t t0  = qt * 8u;
                        const uint32_t nb  = std::min<uint32_t>(8u, p.seq_q - t0);
                        const float* q_ptrs[8];
                        float* o_ptrs[8];
                        uint32_t q_mins[8], q_maxs[8];
                        uint32_t kv_beg = p.seq_kv, kv_end = 0u;
                        for (uint32_t j = 0u; j < nb; ++j) {
                            const uint32_t tq = t0 + j;
                            q_ptrs[j] = q + (static_cast<std::size_t>(tq) * p.n_heads + h) * p.head_dim;
                            o_ptrs[j] = out + (static_cast<std::size_t>(tq) * p.n_heads + h) * p.head_dim;
                            const uint32_t mx = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + tq + 1u) : p.seq_kv;
                            const uint32_t mn = (p.sliding_window > 0u && mx > p.sliding_window) ? (mx - p.sliding_window) : 0u;
                            q_mins[j] = mn;
                            q_maxs[j] = mx;
                            if (mx > mn) {
                                kv_beg = std::min(kv_beg, mn);
                                kv_end = std::max(kv_end, mx);
                            }
                        }
                        if (kv_end <= kv_beg) {
                            for (uint32_t j = 0u; j < nb; ++j) std::fill_n(o_ptrs[j], p.head_dim, 0.0f);
                            continue;
                        }
                        const uint32_t sp_len = kv_end - kv_beg;
                        if (sc_buf.size() < static_cast<std::size_t>(nb) * sp_len) sc_buf.resize(static_cast<std::size_t>(nb) * sp_len);
                        float om[8], ol[8];
                        run_batch(nb, q_ptrs, q_mins, q_maxs, kv_h, kv_beg, kv_end, sc_buf.data(), om, ol, o_ptrs);
                        for (uint32_t j = 0u; j < nb; ++j) {
                            const float inv = (ol[j] > 0.0f) ? (1.0f / ol[j]) : 0.0f;
                            for (uint32_t d = 0u; d < p.head_dim; ++d) o_ptrs[j][d] *= inv;
                        }
                    }
                });
                return;
            }
        }
    }
#endif
    // Never dequantize FP8 / MXFP8 / MXFP4 / NVFP4 KV caches into an FP32 staging cache!
    const bool use_predeq = !is_direct_fp_kv && (span_all > 0u) &&
                            (p.seq_q >= 2u || (!has_direct_simd && gqa_ratio >= 2u)) &&
                            (cache_elems <= (32ull << 20)); // <= 128 MiB per plane (typical 4-16 MiB)
    if (use_predeq) {
        const bool same_kv = (k == v);
        thread_local std::vector<float> k_cache;
        thread_local std::vector<float> v_cache;
        if (k_cache.size() < cache_elems) k_cache.resize(cache_elems);
        if (!same_kv && v_cache.size() < cache_elems) v_cache.resize(cache_elems);
        float* const kc_mut = k_cache.data();
        float* const vc_mut = same_kv ? nullptr : v_cache.data();
        const std::size_t total_kv_rows = static_cast<std::size_t>(p.n_kv_heads) * span_all;
        pool.parallel_for(total_kv_rows, [&](std::size_t kb, std::size_t ke) {
            for (std::size_t r = kb; r < ke; ++r) {
                const uint32_t kv_h = static_cast<uint32_t>(r / span_all);
                const uint32_t s_i  = static_cast<uint32_t>(r % span_all);
                const uint32_t tk   = min_kv_all + s_i;
                const std::size_t kv_lin  = static_cast<std::size_t>(tk) * p.n_kv_heads + kv_h;
                const std::size_t src_k   = kv_lin * k_stride;
                const std::size_t src_v   = kv_lin * v_stride;
                const std::size_t dst_off = r * p.head_dim;
                if (p.kv_dtype == KVDType::F32) {
                    std::memcpy(kc_mut + dst_off, k_bytes + src_k, static_cast<std::size_t>(p.head_dim) * sizeof(float));
                    if (vc_mut) {
                        std::memcpy(vc_mut + dst_off, v_bytes + src_v, static_cast<std::size_t>(p.head_dim) * sizeof(float));
                    }
                } else {
                    kv_decode_k_head(p.kv_dtype, k_bytes + src_k, kc_mut + dst_off, p.head_dim, false);
                    if (vc_mut) {
                        kv_decode_v_head(p.kv_dtype, v_bytes + src_v, vc_mut + dst_off, p.head_dim, false);
                    }
                }
            }
        });
        const float* const kc_ptr = kc_mut;
        const float* const vc_ptr = same_kv ? kc_mut : vc_mut;
        const bool is_rot = kv_dtype_is_rotated(p.kv_dtype);
        pool.parallel_for(total, [&](std::size_t begin, std::size_t end) {
            thread_local std::vector<float> scores;
            thread_local std::vector<float> q_rot;
            if (scores.size() < span_all) scores.resize(span_all);
            if (is_rot && q_rot.size() < p.head_dim) q_rot.resize(p.head_dim);
            for (std::size_t idx = begin; idx < end; ++idx) {
                const uint32_t tq = static_cast<uint32_t>(idx / p.n_heads);
                const uint32_t h  = static_cast<uint32_t>(idx % p.n_heads);
                const uint32_t kv_h = h / gqa_ratio;
                const float* q_src = q + (static_cast<std::size_t>(tq) * p.n_heads + h) * p.head_dim;
                const float* q_vec = q_src;
                if (is_rot) {
                    std::memcpy(q_rot.data(), q_src, static_cast<std::size_t>(p.head_dim) * sizeof(float));
                    kv_fwht_rotate(q_rot.data(), p.head_dim);
                    q_vec = q_rot.data();
                }
                float* o_vec = out + (static_cast<std::size_t>(tq) * p.n_heads + h) * p.head_dim;
                const uint32_t max_kv = p.causal
                    ? std::min<uint32_t>(p.seq_kv, p.pos_offset + tq + 1u)
                    : p.seq_kv;
                const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window)
                    ? (max_kv - p.sliding_window)
                    : 0u;
                if (max_kv <= min_kv) {
                    std::fill_n(o_vec, p.head_dim, 0.0f);
                    continue;
                }
                const uint32_t s_lo = min_kv - min_kv_all;
                const uint32_t s_hi = max_kv - min_kv_all;
                const float* kh_base = kc_ptr + static_cast<std::size_t>(kv_h) * span_all * p.head_dim;
                const float* vh_base = vc_ptr + static_cast<std::size_t>(kv_h) * span_all * p.head_dim;

                float max_s = -std::numeric_limits<float>::infinity();
                for (uint32_t si = s_lo; si < s_hi; ++si) {
                    float s = dot_f32(simd, q_vec, kh_base + static_cast<std::size_t>(si) * p.head_dim, p.head_dim) * scale;
                    if (p.logit_softcap > 0.0f) {
                        s = p.logit_softcap * std::tanh(s / p.logit_softcap);
                    }
                    scores[si] = s;
                    if (s > max_s) max_s = s;
                }
                const float sum_exp = exp_sum_sub_inplace(simd, scores.data() + s_lo, s_hi - s_lo, max_s);
                const float inv = 1.0f / sum_exp;
                std::fill_n(o_vec, p.head_dim, 0.0f);
                for (uint32_t si = s_lo; si < s_hi; ++si) {
                    const float w = scores[si] * inv;
                    const float* v_vec = vh_base + static_cast<std::size_t>(si) * p.head_dim;
#if SI_X86_64
                    if (simd == SimdLevel::Avx512F) {
                        axpy_f32_avx512(o_vec, v_vec, w, p.head_dim);
                    } else if (simd == SimdLevel::Avx2Fma) {
                        axpy_f32_avx2(o_vec, v_vec, w, p.head_dim);
                    } else
#endif
                    {
                        for (uint32_t d = 0; d < p.head_dim; ++d) o_vec[d] += w * v_vec[d];
                    }
                }
                if (is_rot) {
                    kv_fwht_unrotate(o_vec, p.head_dim);
                }
            }
        });
        return;
    }

    pool.parallel_for(total, [&](std::size_t begin, std::size_t end) {
        thread_local std::vector<float> scores;
        thread_local std::vector<float> q_rot;
        thread_local std::vector<float> kv_tmp;
        if (scores.size() < p.seq_kv) scores.resize(p.seq_kv);
        const bool is_rot = kv_dtype_is_rotated(p.kv_dtype);
        if (is_rot && q_rot.size() < p.head_dim) q_rot.resize(p.head_dim);
        if (p.kv_dtype != KVDType::F32 && kv_tmp.size() < p.head_dim) kv_tmp.resize(p.head_dim);

        for (std::size_t idx = begin; idx < end; ++idx) {
            const uint32_t tq = static_cast<uint32_t>(idx / p.n_heads);
            const uint32_t h = static_cast<uint32_t>(idx % p.n_heads);
            const uint32_t kv_h = h / gqa_ratio;

            const float* q_src = q + (static_cast<std::size_t>(tq) * p.n_heads + h) * p.head_dim;
            const float* q_vec = q_src;
            if (is_rot) {
                std::memcpy(q_rot.data(), q_src, static_cast<std::size_t>(p.head_dim) * sizeof(float));
                kv_fwht_rotate(q_rot.data(), p.head_dim);
                q_vec = q_rot.data();
            }
            float* o_vec = out + (static_cast<std::size_t>(tq) * p.n_heads + h) * p.head_dim;

            const uint32_t max_kv = p.causal
                ? std::min<uint32_t>(p.seq_kv, p.pos_offset + tq + 1)
                : p.seq_kv;
            const uint32_t min_kv = (p.sliding_window > 0 && max_kv > p.sliding_window)
                ? (max_kv - p.sliding_window)
                : 0u;

            if (max_kv <= min_kv) {
                std::fill_n(o_vec, p.head_dim, 0.0f);
                continue;
            }

            float max_s = -std::numeric_limits<float>::infinity();
#if SI_X86_64
            static const bool has_avx512_vnni_kv =
                (__builtin_cpu_init(),
                 __builtin_cpu_supports("avx512f") != 0 &&
                 __builtin_cpu_supports("avx512bw") != 0 &&
                 __builtin_cpu_supports("avx512vl") != 0);
#endif
            const bool is_f16_k_mixed = (p.kv_dtype == KVDType::F16_NVFP4 ||
                                         p.kv_dtype == KVDType::F16_INT4 ||
                                         p.kv_dtype == KVDType::F16_INT4_2P ||
                                         p.kv_dtype == KVDType::F16_INT4_J2P ||
                                         p.kv_dtype == KVDType::F16_INT8);
            if (is_direct_fp_kv && !is_f16_k_mixed) {
#if SI_X86_64
                if (has_avx512_vnni_kv) {
                    switch (p.kv_dtype) {
                        case KVDType::NVFP4:       max_s = attention_scores_fp_vnni_avx512<KVDType::NVFP4>   (q_vec, k_bytes, k_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data()); break;
                        case KVDType::Q8_NVFP4:
                        case KVDType::Q8_INT4:
                        case KVDType::Q8_INT4_2P:
                        case KVDType::Q8_INT4_J2P:
                        case KVDType::Q8_INT5:
                        case KVDType::Q8_INT6:
                        case KVDType::Q8_INT8:    max_s = attention_scores_fp_vnni_avx512<KVDType::Q8_NVFP4>(q_vec, k_bytes, k_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data()); break;
                        case KVDType::MXFP4:       max_s = attention_scores_fp_vnni_avx512<KVDType::MXFP4>   (q_vec, k_bytes, k_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data()); break;
                        case KVDType::FP8:         max_s = attention_scores_fp_vnni_avx512<KVDType::FP8>     (q_vec, k_bytes, k_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data()); break;
                        default:                   max_s = attention_scores_fp_vnni_avx512<KVDType::MXFP8>   (q_vec, k_bytes, k_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data()); break;
                    }
                } else if (simd == SimdLevel::Avx2Fma && (p.head_dim & 31u) == 0u &&
                           (p.kv_dtype == KVDType::Q8_NVFP4 || p.kv_dtype == KVDType::Q8_INT4 ||
                            p.kv_dtype == KVDType::Q8_INT4_2P || p.kv_dtype == KVDType::Q8_INT4_J2P ||
                            p.kv_dtype == KVDType::Q8_INT5 || p.kv_dtype == KVDType::Q8_INT6 ||
                            p.kv_dtype == KVDType::Q8_INT8)) {
                    max_s = attention_scores_q8_blk32_avx2(q_vec, k_bytes, k_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
                } else
#endif
                {
                    switch (p.kv_dtype) {
                        case KVDType::NVFP4:       max_s = attention_scores_fp_direct_int<KVDType::NVFP4>   (q_vec, k_bytes, k_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data()); break;
                        case KVDType::Q8_NVFP4:
                        case KVDType::Q8_INT4:
                        case KVDType::Q8_INT4_2P:
                        case KVDType::Q8_INT4_J2P:
                        case KVDType::Q8_INT5:
                        case KVDType::Q8_INT6:
                        case KVDType::Q8_INT8:    max_s = attention_scores_fp_direct_int<KVDType::Q8_NVFP4>(q_vec, k_bytes, k_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data()); break;
                        case KVDType::MXFP4:       max_s = attention_scores_fp_direct_int<KVDType::MXFP4>   (q_vec, k_bytes, k_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data()); break;
                        case KVDType::FP8:         max_s = attention_scores_fp_direct_int<KVDType::FP8>     (q_vec, k_bytes, k_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data()); break;
                        default:                   max_s = attention_scores_fp_direct_int<KVDType::MXFP8>   (q_vec, k_bytes, k_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data()); break;
                    }
                }
            } else
#if SI_X86_64
            if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::F32) {
                max_s = attention_scores_f32_avx512(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                    min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx512F && (p.kv_dtype == KVDType::F16 || is_f16_k_mixed)) {
                max_s = attention_scores_f16_avx512(q_vec, k_bytes, k_stride, p.n_kv_heads, kv_h,
                                                    min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::I8) {
                max_s = attention_scores_i8_avx512(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                   min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::NVFP4 && (p.head_dim & 15u) == 0u) {
                max_s = attention_scores_nvfp4_avx512(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                      min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::F32) {
                max_s = attention_scores_f32_avx2(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                  min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx2Fma && (p.kv_dtype == KVDType::F16 || is_f16_k_mixed)) {
                max_s = attention_scores_f16_avx2(q_vec, k_bytes, k_stride, p.n_kv_heads, kv_h,
                                                  min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::I8) {
                max_s = attention_scores_i8_avx2(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                 min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::NVFP4 && (p.head_dim & 15u) == 0u) {
                max_s = attention_scores_nvfp4_avx2(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                    min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else
#endif
            {
                for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
                    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(tk) * p.n_kv_heads + kv_h) * k_stride;
                    const float* k_vec = nullptr;
                    if (p.kv_dtype == KVDType::F32) {
                        k_vec = reinterpret_cast<const float*>(kp);
                    } else {
                        kv_decode_k_head(p.kv_dtype, kp, kv_tmp.data(), p.head_dim, false);
                        k_vec = kv_tmp.data();
                    }
                    float s = dot_f32(simd, q_vec, k_vec, p.head_dim) * scale;
                    if (p.logit_softcap > 0.0f) {
                        s = p.logit_softcap * std::tanh(s / p.logit_softcap);
                    }
                    scores[tk] = s;
                    if (s > max_s) max_s = s;
                }
            }

            const float sum_exp = exp_sum_sub_inplace(simd, scores.data() + min_kv, max_kv - min_kv, max_s);
            const float inv = 1.0f / sum_exp;

            if (is_direct_fp_kv) {
#if SI_X86_64
                if (has_avx512_vnni_kv) {
                    switch (p.kv_dtype) {
                        case KVDType::NVFP4:
                        case KVDType::F16_NVFP4:    attention_accum_v_fp_vnni_avx512<KVDType::NVFP4>  (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_NVFP4:     attention_accum_v_fp_vnni_avx512<KVDType::Q8_NVFP4>(o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_INT4:
                        case KVDType::F16_INT4:     attention_accum_v_int4_1p_avx512                  (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_INT5:      attention_accum_v_int56_avx512<5>                 (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_INT6:      attention_accum_v_int56_avx512<6>                 (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_INT8:
                        case KVDType::F16_INT8:     attention_accum_v_q8_blk32_avx512                 (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_INT4_2P:
                        case KVDType::F16_INT4_2P:  attention_accum_v_int4_2p_avx512<false>           (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_INT4_J2P:
                        case KVDType::F16_INT4_J2P: attention_accum_v_int4_2p_avx512<true>            (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::MXFP4:        attention_accum_v_fp_vnni_avx512<KVDType::MXFP4>  (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::FP8:          attention_accum_v_fp_vnni_avx512<KVDType::FP8>    (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        default:                    attention_accum_v_fp_vnni_avx512<KVDType::MXFP8>  (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                    }
                } else if (simd == SimdLevel::Avx2Fma && kv_dtype_is_int4_1p(p.kv_dtype)) {
                    attention_accum_v_int4_1p_avx2(o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
                } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::Q8_INT5) {
                    attention_accum_v_int56_avx2<5>(o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
                } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::Q8_INT6) {
                    attention_accum_v_int56_avx2<6>(o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
                } else if (simd == SimdLevel::Avx2Fma && kv_dtype_is_q8_blk32_v(p.kv_dtype)) {
                    attention_accum_v_q8_blk32_avx2(o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
                } else if (simd == SimdLevel::Avx2Fma && kv_dtype_is_int4_2p(p.kv_dtype)) {
                    if (kv_dtype_is_int4_j2p(p.kv_dtype)) {
                        attention_accum_v_int4_2p_avx2<true> (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
                    } else {
                        attention_accum_v_int4_2p_avx2<false>(o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
                    }
                } else
#endif
                {
                    switch (p.kv_dtype) {
                        case KVDType::NVFP4:
                        case KVDType::F16_NVFP4:    attention_accum_v_fp_direct_int<KVDType::NVFP4>     (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_NVFP4:     attention_accum_v_fp_direct_int<KVDType::Q8_NVFP4>  (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_INT4:
                        case KVDType::F16_INT4:     attention_accum_v_fp_direct_int<KVDType::Q8_INT4>   (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_INT5:      attention_accum_v_fp_direct_int<KVDType::Q8_INT5>   (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_INT6:      attention_accum_v_fp_direct_int<KVDType::Q8_INT6>   (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_INT8:
                        case KVDType::F16_INT8:     attention_accum_v_fp_direct_int<KVDType::Q8_INT8>   (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_INT4_2P:
                        case KVDType::F16_INT4_2P:  attention_accum_v_fp_direct_int<KVDType::Q8_INT4_2P>(o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::Q8_INT4_J2P:
                        case KVDType::F16_INT4_J2P: attention_accum_v_fp_direct_int<KVDType::Q8_INT4_J2P>(o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::MXFP4:        attention_accum_v_fp_direct_int<KVDType::MXFP4>     (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        case KVDType::FP8:          attention_accum_v_fp_direct_int<KVDType::FP8>       (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                        default:                    attention_accum_v_fp_direct_int<KVDType::MXFP8>     (o_vec, scores.data(), inv, v_bytes, v_stride, p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim); break;
                    }
                }
            } else
#if SI_X86_64
            if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::F32) {
                attention_accum_v_f32_avx512(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                             p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::F16) {
                attention_accum_v_f16_avx512(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                             p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::I8) {
                attention_accum_v_i8_avx512(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                            p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::NVFP4 && (p.head_dim & 15u) == 0u) {
                attention_accum_v_nvfp4_avx512(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                               p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::F32) {
                attention_accum_v_f32_avx2(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                           p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::F16) {
                attention_accum_v_f16_avx2(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                           p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::I8) {
                attention_accum_v_i8_avx2(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                          p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::NVFP4 && (p.head_dim & 15u) == 0u) {
                attention_accum_v_nvfp4_avx2(o_vec, scores.data(), inv, v_bytes, kv_stride,
                                             p.n_kv_heads, kv_h, min_kv, max_kv, p.head_dim);
            } else
#endif
            {
                std::fill_n(o_vec, p.head_dim, 0.0f);
                for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
                    const float w = scores[tk] * inv;
                    const uint8_t* vp = v_bytes + (static_cast<std::size_t>(tk) * p.n_kv_heads + kv_h) * kv_stride;
                    const float* v_vec = nullptr;
                    if (p.kv_dtype == KVDType::F32) {
                        v_vec = reinterpret_cast<const float*>(vp);
                    } else {
                        kv_decode_head(p.kv_dtype, vp, kv_tmp.data(), p.head_dim, false);
                        v_vec = kv_tmp.data();
                    }
#if SI_X86_64
                    if (simd == SimdLevel::Avx512F) {
                        axpy_f32_avx512(o_vec, v_vec, w, p.head_dim);
                    } else if (simd == SimdLevel::Avx2Fma) {
                        axpy_f32_avx2(o_vec, v_vec, w, p.head_dim);
                    } else
#endif
                    {
                        for (uint32_t d = 0; d < p.head_dim; ++d) {
                            o_vec[d] += w * v_vec[d];
                        }
                    }
                }
            }
            if (is_rot) {
                kv_fwht_unrotate(o_vec, p.head_dim);
            }
        }
    });
}

void attention_f32(ThreadPool& pool, SimdLevel simd,
                   const float* q, const void* k, const void* v, float* out,
                   const AttentionParams& p) {
    if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
        return;
    }
    const uint32_t k_rht = kv_k_rht_block(p.kv_dtype);
    const uint32_t v_rht = kv_v_rht_block(p.kv_dtype);
    const bool do_k_rht = (k_rht > 0u && p.head_dim >= k_rht && (p.head_dim % k_rht) == 0u);
    const bool do_v_rht = (v_rht > 0u && p.head_dim >= v_rht && (p.head_dim % v_rht) == 0u);

    thread_local std::vector<float> q_rot;
    const float* q_eff = q;
    if (do_k_rht) {
        const std::size_t n_qh = static_cast<std::size_t>(p.seq_q) * p.n_heads;
        const std::size_t need = n_qh * p.head_dim;
        if (q_rot.size() < need) q_rot.resize(need);
        float* const q_rot_ptr = q_rot.data();
        if (n_qh >= 64u) {
            pool.parallel_for(n_qh, [q, q_rot_ptr, hd = p.head_dim, k_rht](std::size_t b, std::size_t e) {
                for (std::size_t idx = b; idx < e; ++idx) {
                    float* dst = q_rot_ptr + idx * hd;
                    std::memcpy(dst, q + idx * hd, hd * sizeof(float));
                    kv_rht_block_rotate(dst, hd, k_rht);
                }
            });
        } else {
            std::memcpy(q_rot_ptr, q, need * sizeof(float));
            for (std::size_t idx = 0u; idx < n_qh; ++idx) {
                kv_rht_block_rotate(q_rot_ptr + idx * p.head_dim, p.head_dim, k_rht);
            }
        }
        q_eff = q_rot_ptr;
    }

    attention_f32_impl(pool, simd, q_eff, k, v, out, p);

    if (do_v_rht) {
        const std::size_t n_oh = static_cast<std::size_t>(p.seq_q) * p.n_heads;
        if (n_oh >= 64u) {
            pool.parallel_for(n_oh, [&](std::size_t b, std::size_t e) {
                for (std::size_t idx = b; idx < e; ++idx) {
                    kv_rht_block_unrotate(out + idx * p.head_dim, p.head_dim, v_rht);
                }
            });
        } else {
            for (std::size_t idx = 0u; idx < n_oh; ++idx) {
                kv_rht_block_unrotate(out + idx * p.head_dim, p.head_dim, v_rht);
            }
        }
    }
}

} // namespace si::cpu
