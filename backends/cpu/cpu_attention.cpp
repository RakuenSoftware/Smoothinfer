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


void attention_f32(ThreadPool& pool, SimdLevel simd,
                   const float* q, const void* k, const void* v, float* out,
                   const AttentionParams& p) {
    if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
        return;
    }
    const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
    const uint32_t gqa_ratio = p.n_heads / p.n_kv_heads;
    const std::size_t total = static_cast<std::size_t>(p.seq_q) * p.n_heads;
    const std::size_t kv_stride = kv_head_stride_bytes(p.kv_dtype, p.head_dim);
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
         (p.kv_dtype == KVDType::F32 || p.kv_dtype == KVDType::F16 || p.kv_dtype == KVDType::I8)) ||
        ((simd == SimdLevel::Avx512F || simd == SimdLevel::Avx2Fma) && p.kv_dtype == KVDType::NVFP4 && (p.head_dim & 15u) == 0u);
#else
        false;
#endif
    // Use pre-dequantized staging for multi-token prefill (seq_q >= 2) or non-SIMD quantized KV with GQA;
    // for single-token decode (seq_q == 1) with direct SIMD kernels (F32/F16/I8), stream KV directly in registers
    // to avoid per-layer staging writes/reads and 2x memory traffic.
    const bool use_predeq = (span_all > 0u) &&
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
                const std::size_t src_off = (static_cast<std::size_t>(tk) * p.n_kv_heads + kv_h) * kv_stride;
                const std::size_t dst_off = r * p.head_dim;
                if (p.kv_dtype == KVDType::F32) {
                    std::memcpy(kc_mut + dst_off, k_bytes + src_off, static_cast<std::size_t>(p.head_dim) * sizeof(float));
                    if (vc_mut) {
                        std::memcpy(vc_mut + dst_off, v_bytes + src_off, static_cast<std::size_t>(p.head_dim) * sizeof(float));
                    }
                } else {
                    kv_decode_head(p.kv_dtype, k_bytes + src_off, kc_mut + dst_off, p.head_dim, false);
                    if (vc_mut) {
                        kv_decode_head(p.kv_dtype, v_bytes + src_off, vc_mut + dst_off, p.head_dim, false);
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
            if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::F32) {
                max_s = attention_scores_f32_avx512(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
                                                    min_kv, max_kv, p.head_dim, scale, p.logit_softcap, scores.data());
            } else if (simd == SimdLevel::Avx512F && p.kv_dtype == KVDType::F16) {
                max_s = attention_scores_f16_avx512(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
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
            } else if (simd == SimdLevel::Avx2Fma && p.kv_dtype == KVDType::F16) {
                max_s = attention_scores_f16_avx2(q_vec, k_bytes, kv_stride, p.n_kv_heads, kv_h,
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
                    const uint8_t* kp = k_bytes + (static_cast<std::size_t>(tk) * p.n_kv_heads + kv_h) * kv_stride;
                    const float* k_vec = nullptr;
                    if (p.kv_dtype == KVDType::F32) {
                        k_vec = reinterpret_cast<const float*>(kp);
                    } else {
                        kv_decode_head(p.kv_dtype, kp, kv_tmp.data(), p.head_dim, false);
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

} // namespace si::cpu
