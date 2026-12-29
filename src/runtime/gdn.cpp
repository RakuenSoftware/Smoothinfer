#include "runtime/gdn.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SI_GDN_X86_64 1
#else
#define SI_GDN_X86_64 0
#endif

#include "core/thread_pool.h"
#include "smoothinfer/simd_math.h"

namespace si {

namespace {

ThreadPool& default_gdn_pool() {
    static ThreadPool pool;
    return pool;
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

// Smooth-Radiance two-sided softplus (avoids overflow for large positive x).
inline float softplus_f32(float x) noexcept {
    if (x > 20.0f) return x;
    return x > 0.0f ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x));
}

// Clamps log-decay < -80 (exp(-80) ~ 1.8e-35 >> FLT_MIN) to 0 so fast-decay GDN heads
// never generate IEEE-754 subnormal floats (~150-cycle x86 microcode assists).
inline float exp_no_subnorm_f32(float x) noexcept {
    return (x < -80.0f) ? 0.0f : std::exp(x);
}

#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
inline bool gdn_has_avx512f() noexcept {
    static const bool v = (__builtin_cpu_init(), __builtin_cpu_supports("avx512f") != 0);
    return v;
}
inline bool gdn_has_avx2_fma() noexcept {
    static const bool v = (__builtin_cpu_init(),
                           __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0);
    return v;
}

__attribute__((target("avx512f,fma")))
void gdn_step_rows_scalar_avx512(float* S, uint32_t hv, uint32_t hk,
                                 const float* kh_p, const float* vh_p, const float* qh,
                                 float decay, float beta, bool is_last, float* oh) noexcept {
    const __m512 vdec = _mm512_set1_ps(decay);
    for (uint32_t iv = 0; iv < hv; ++iv) {
        float* s_row = S + static_cast<std::size_t>(iv) * hk;
        __m512 p0 = _mm512_setzero_ps();
        uint32_t ik = 0u;
        for (; ik + 16u <= hk; ik += 16u) {
            p0 = _mm512_fmadd_ps(_mm512_loadu_ps(s_row + ik), _mm512_loadu_ps(kh_p + ik), p0);
        }
        float dot_sk = _mm512_reduce_add_ps(p0);
        for (; ik < hk; ++ik) dot_sk += s_row[ik] * kh_p[ik];

        const float delta = beta * (vh_p[iv] - decay * dot_sk);
        const __m512 vdel = _mm512_set1_ps(delta);
        if (is_last) {
            __m512 a0 = _mm512_setzero_ps();
            ik = 0u;
            for (; ik + 16u <= hk; ik += 16u) {
                const __m512 upd = _mm512_fmadd_ps(
                    vdel, _mm512_loadu_ps(kh_p + ik),
                    _mm512_mul_ps(_mm512_loadu_ps(s_row + ik), vdec));
                _mm512_storeu_ps(s_row + ik, upd);
                a0 = _mm512_fmadd_ps(upd, _mm512_loadu_ps(qh + ik), a0);
            }
            float acc = _mm512_reduce_add_ps(a0);
            for (; ik < hk; ++ik) {
                const float upd = s_row[ik] * decay + delta * kh_p[ik];
                s_row[ik] = upd;
                acc += upd * qh[ik];
            }
            oh[iv] = acc;
        } else {
            ik = 0u;
            for (; ik + 16u <= hk; ik += 16u) {
                const __m512 upd = _mm512_fmadd_ps(
                    vdel, _mm512_loadu_ps(kh_p + ik),
                    _mm512_mul_ps(_mm512_loadu_ps(s_row + ik), vdec));
                _mm512_storeu_ps(s_row + ik, upd);
            }
            for (; ik < hk; ++ik) s_row[ik] = s_row[ik] * decay + delta * kh_p[ik];
        }
    }
}

__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) noexcept {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 s4 = _mm_add_ps(lo, hi);
    const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
}

__attribute__((target("avx2,fma")))
void gdn_step_rows_scalar_avx2(float* S, uint32_t hv, uint32_t hk,
                               const float* kh_p, const float* vh_p, const float* qh,
                               float decay, float beta, bool is_last, float* oh) noexcept {
    const __m256 vdec = _mm256_set1_ps(decay);
    for (uint32_t iv = 0; iv < hv; ++iv) {
        float* s_row = S + static_cast<std::size_t>(iv) * hk;
        __m256 p0 = _mm256_setzero_ps();
        __m256 p1 = _mm256_setzero_ps();
        uint32_t ik = 0u;
        for (; ik + 16u <= hk; ik += 16u) {
            p0 = _mm256_fmadd_ps(_mm256_loadu_ps(s_row + ik),      _mm256_loadu_ps(kh_p + ik),      p0);
            p1 = _mm256_fmadd_ps(_mm256_loadu_ps(s_row + ik + 8u), _mm256_loadu_ps(kh_p + ik + 8u), p1);
        }
        for (; ik + 8u <= hk; ik += 8u) {
            p0 = _mm256_fmadd_ps(_mm256_loadu_ps(s_row + ik), _mm256_loadu_ps(kh_p + ik), p0);
        }
        float dot_sk = hsum256_ps(_mm256_add_ps(p0, p1));
        for (; ik < hk; ++ik) dot_sk += s_row[ik] * kh_p[ik];

        const float delta = beta * (vh_p[iv] - decay * dot_sk);
        const __m256 vdel = _mm256_set1_ps(delta);
        if (is_last) {
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            ik = 0u;
            for (; ik + 16u <= hk; ik += 16u) {
                const __m256 u0 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh_p + ik),
                                                  _mm256_mul_ps(_mm256_loadu_ps(s_row + ik), vdec));
                const __m256 u1 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh_p + ik + 8u),
                                                  _mm256_mul_ps(_mm256_loadu_ps(s_row + ik + 8u), vdec));
                _mm256_storeu_ps(s_row + ik, u0);
                _mm256_storeu_ps(s_row + ik + 8u, u1);
                a0 = _mm256_fmadd_ps(u0, _mm256_loadu_ps(qh + ik), a0);
                a1 = _mm256_fmadd_ps(u1, _mm256_loadu_ps(qh + ik + 8u), a1);
            }
            for (; ik + 8u <= hk; ik += 8u) {
                const __m256 u0 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh_p + ik),
                                                  _mm256_mul_ps(_mm256_loadu_ps(s_row + ik), vdec));
                _mm256_storeu_ps(s_row + ik, u0);
                a0 = _mm256_fmadd_ps(u0, _mm256_loadu_ps(qh + ik), a0);
            }
            float acc = hsum256_ps(_mm256_add_ps(a0, a1));
            for (; ik < hk; ++ik) {
                const float upd = s_row[ik] * decay + delta * kh_p[ik];
                s_row[ik] = upd;
                acc += upd * qh[ik];
            }
            oh[iv] = acc;
        } else {
            ik = 0u;
            for (; ik + 16u <= hk; ik += 16u) {
                const __m256 u0 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh_p + ik),
                                                  _mm256_mul_ps(_mm256_loadu_ps(s_row + ik), vdec));
                const __m256 u1 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh_p + ik + 8u),
                                                  _mm256_mul_ps(_mm256_loadu_ps(s_row + ik + 8u), vdec));
                _mm256_storeu_ps(s_row + ik, u0);
                _mm256_storeu_ps(s_row + ik + 8u, u1);
            }
            for (; ik + 8u <= hk; ik += 8u) {
                const __m256 u0 = _mm256_fmadd_ps(vdel, _mm256_loadu_ps(kh_p + ik),
                                                  _mm256_mul_ps(_mm256_loadu_ps(s_row + ik), vdec));
                _mm256_storeu_ps(s_row + ik, u0);
            }
            for (; ik < hk; ++ik) s_row[ik] = s_row[ik] * decay + delta * kh_p[ik];
        }
    }
}

__attribute__((target("avx512f,fma")))
void gdn_step_4rows_scalar_avx512(float* s0, float* s1, float* s2, float* s3, uint32_t hk,
                                  const float* kh_p, const float* vh4, const float* qh,
                                  float decay, float beta, bool is_last, float* oh4) noexcept {
    __m512 p0 = _mm512_setzero_ps(), p1 = _mm512_setzero_ps();
    __m512 p2 = _mm512_setzero_ps(), p3 = _mm512_setzero_ps();
    uint32_t ik = 0u;
    for (; ik + 16u <= hk; ik += 16u) {
        const __m512 vk = _mm512_loadu_ps(kh_p + ik);
        p0 = _mm512_fmadd_ps(_mm512_loadu_ps(s0 + ik), vk, p0);
        p1 = _mm512_fmadd_ps(_mm512_loadu_ps(s1 + ik), vk, p1);
        p2 = _mm512_fmadd_ps(_mm512_loadu_ps(s2 + ik), vk, p2);
        p3 = _mm512_fmadd_ps(_mm512_loadu_ps(s3 + ik), vk, p3);
    }
    float d0 = _mm512_reduce_add_ps(p0), d1 = _mm512_reduce_add_ps(p1);
    float d2 = _mm512_reduce_add_ps(p2), d3 = _mm512_reduce_add_ps(p3);
    for (; ik < hk; ++ik) {
        const float kv = kh_p[ik];
        d0 += s0[ik] * kv; d1 += s1[ik] * kv; d2 += s2[ik] * kv; d3 += s3[ik] * kv;
    }
    const float del0 = beta * (vh4[0] - decay * d0);
    const float del1 = beta * (vh4[1] - decay * d1);
    const float del2 = beta * (vh4[2] - decay * d2);
    const float del3 = beta * (vh4[3] - decay * d3);
    const __m512 vdec = _mm512_set1_ps(decay);
    const __m512 vd0 = _mm512_set1_ps(del0), vd1 = _mm512_set1_ps(del1);
    const __m512 vd2 = _mm512_set1_ps(del2), vd3 = _mm512_set1_ps(del3);
    if (is_last) {
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        ik = 0u;
        for (; ik + 16u <= hk; ik += 16u) {
            const __m512 vk = _mm512_loadu_ps(kh_p + ik);
            const __m512 vq = _mm512_loadu_ps(qh + ik);
            const __m512 u0 = _mm512_fmadd_ps(vd0, vk, _mm512_mul_ps(_mm512_loadu_ps(s0 + ik), vdec));
            const __m512 u1 = _mm512_fmadd_ps(vd1, vk, _mm512_mul_ps(_mm512_loadu_ps(s1 + ik), vdec));
            const __m512 u2 = _mm512_fmadd_ps(vd2, vk, _mm512_mul_ps(_mm512_loadu_ps(s2 + ik), vdec));
            const __m512 u3 = _mm512_fmadd_ps(vd3, vk, _mm512_mul_ps(_mm512_loadu_ps(s3 + ik), vdec));
            _mm512_storeu_ps(s0 + ik, u0); _mm512_storeu_ps(s1 + ik, u1);
            _mm512_storeu_ps(s2 + ik, u2); _mm512_storeu_ps(s3 + ik, u3);
            a0 = _mm512_fmadd_ps(u0, vq, a0); a1 = _mm512_fmadd_ps(u1, vq, a1);
            a2 = _mm512_fmadd_ps(u2, vq, a2); a3 = _mm512_fmadd_ps(u3, vq, a3);
        }
        float o0 = _mm512_reduce_add_ps(a0), o1 = _mm512_reduce_add_ps(a1);
        float o2 = _mm512_reduce_add_ps(a2), o3 = _mm512_reduce_add_ps(a3);
        for (; ik < hk; ++ik) {
            const float kv = kh_p[ik], qv = qh[ik];
            const float u0 = s0[ik] * decay + del0 * kv; s0[ik] = u0; o0 += u0 * qv;
            const float u1 = s1[ik] * decay + del1 * kv; s1[ik] = u1; o1 += u1 * qv;
            const float u2 = s2[ik] * decay + del2 * kv; s2[ik] = u2; o2 += u2 * qv;
            const float u3 = s3[ik] * decay + del3 * kv; s3[ik] = u3; o3 += u3 * qv;
        }
        oh4[0] = o0; oh4[1] = o1; oh4[2] = o2; oh4[3] = o3;
    } else {
        ik = 0u;
        for (; ik + 16u <= hk; ik += 16u) {
            const __m512 vk = _mm512_loadu_ps(kh_p + ik);
            _mm512_storeu_ps(s0 + ik, _mm512_fmadd_ps(vd0, vk, _mm512_mul_ps(_mm512_loadu_ps(s0 + ik), vdec)));
            _mm512_storeu_ps(s1 + ik, _mm512_fmadd_ps(vd1, vk, _mm512_mul_ps(_mm512_loadu_ps(s1 + ik), vdec)));
            _mm512_storeu_ps(s2 + ik, _mm512_fmadd_ps(vd2, vk, _mm512_mul_ps(_mm512_loadu_ps(s2 + ik), vdec)));
            _mm512_storeu_ps(s3 + ik, _mm512_fmadd_ps(vd3, vk, _mm512_mul_ps(_mm512_loadu_ps(s3 + ik), vdec)));
        }
        for (; ik < hk; ++ik) {
            const float kv = kh_p[ik];
            s0[ik] = s0[ik] * decay + del0 * kv; s1[ik] = s1[ik] * decay + del1 * kv;
            s2[ik] = s2[ik] * decay + del2 * kv; s3[ik] = s3[ik] * decay + del3 * kv;
        }
    }
}

__attribute__((target("avx2,fma")))
void gdn_step_4rows_scalar_avx2(float* s0, float* s1, float* s2, float* s3, uint32_t hk,
                                const float* kh_p, const float* vh4, const float* qh,
                                float decay, float beta, bool is_last, float* oh4) noexcept {
    __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps();
    __m256 p2 = _mm256_setzero_ps(), p3 = _mm256_setzero_ps();
    uint32_t ik = 0u;
    for (; ik + 8u <= hk; ik += 8u) {
        const __m256 vk = _mm256_loadu_ps(kh_p + ik);
        p0 = _mm256_fmadd_ps(_mm256_loadu_ps(s0 + ik), vk, p0);
        p1 = _mm256_fmadd_ps(_mm256_loadu_ps(s1 + ik), vk, p1);
        p2 = _mm256_fmadd_ps(_mm256_loadu_ps(s2 + ik), vk, p2);
        p3 = _mm256_fmadd_ps(_mm256_loadu_ps(s3 + ik), vk, p3);
    }
    float d0 = hsum256_ps(p0), d1 = hsum256_ps(p1);
    float d2 = hsum256_ps(p2), d3 = hsum256_ps(p3);
    for (; ik < hk; ++ik) {
        const float kv = kh_p[ik];
        d0 += s0[ik] * kv; d1 += s1[ik] * kv; d2 += s2[ik] * kv; d3 += s3[ik] * kv;
    }
    const float del0 = beta * (vh4[0] - decay * d0);
    const float del1 = beta * (vh4[1] - decay * d1);
    const float del2 = beta * (vh4[2] - decay * d2);
    const float del3 = beta * (vh4[3] - decay * d3);
    const __m256 vdec = _mm256_set1_ps(decay);
    const __m256 vd0 = _mm256_set1_ps(del0), vd1 = _mm256_set1_ps(del1);
    const __m256 vd2 = _mm256_set1_ps(del2), vd3 = _mm256_set1_ps(del3);
    if (is_last) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        ik = 0u;
        for (; ik + 8u <= hk; ik += 8u) {
            const __m256 vk = _mm256_loadu_ps(kh_p + ik);
            const __m256 vq = _mm256_loadu_ps(qh + ik);
            __m256 u = _mm256_fmadd_ps(vd0, vk, _mm256_mul_ps(_mm256_loadu_ps(s0 + ik), vdec));
            _mm256_storeu_ps(s0 + ik, u); a0 = _mm256_fmadd_ps(u, vq, a0);
            u = _mm256_fmadd_ps(vd1, vk, _mm256_mul_ps(_mm256_loadu_ps(s1 + ik), vdec));
            _mm256_storeu_ps(s1 + ik, u); a1 = _mm256_fmadd_ps(u, vq, a1);
            u = _mm256_fmadd_ps(vd2, vk, _mm256_mul_ps(_mm256_loadu_ps(s2 + ik), vdec));
            _mm256_storeu_ps(s2 + ik, u); a2 = _mm256_fmadd_ps(u, vq, a2);
            u = _mm256_fmadd_ps(vd3, vk, _mm256_mul_ps(_mm256_loadu_ps(s3 + ik), vdec));
            _mm256_storeu_ps(s3 + ik, u); a3 = _mm256_fmadd_ps(u, vq, a3);
        }
        float o0 = hsum256_ps(a0), o1 = hsum256_ps(a1);
        float o2 = hsum256_ps(a2), o3 = hsum256_ps(a3);
        for (; ik < hk; ++ik) {
            const float kv = kh_p[ik], qv = qh[ik];
            const float u0 = s0[ik] * decay + del0 * kv; s0[ik] = u0; o0 += u0 * qv;
            const float u1 = s1[ik] * decay + del1 * kv; s1[ik] = u1; o1 += u1 * qv;
            const float u2 = s2[ik] * decay + del2 * kv; s2[ik] = u2; o2 += u2 * qv;
            const float u3 = s3[ik] * decay + del3 * kv; s3[ik] = u3; o3 += u3 * qv;
        }
        oh4[0] = o0; oh4[1] = o1; oh4[2] = o2; oh4[3] = o3;
    } else {
        ik = 0u;
        for (; ik + 8u <= hk; ik += 8u) {
            const __m256 vk = _mm256_loadu_ps(kh_p + ik);
            _mm256_storeu_ps(s0 + ik, _mm256_fmadd_ps(vd0, vk, _mm256_mul_ps(_mm256_loadu_ps(s0 + ik), vdec)));
            _mm256_storeu_ps(s1 + ik, _mm256_fmadd_ps(vd1, vk, _mm256_mul_ps(_mm256_loadu_ps(s1 + ik), vdec)));
            _mm256_storeu_ps(s2 + ik, _mm256_fmadd_ps(vd2, vk, _mm256_mul_ps(_mm256_loadu_ps(s2 + ik), vdec)));
            _mm256_storeu_ps(s3 + ik, _mm256_fmadd_ps(vd3, vk, _mm256_mul_ps(_mm256_loadu_ps(s3 + ik), vdec)));
        }
        for (; ik < hk; ++ik) {
            const float kv = kh_p[ik];
            s0[ik] = s0[ik] * decay + del0 * kv; s1[ik] = s1[ik] * decay + del1 * kv;
            s2[ik] = s2[ik] * decay + del2 * kv; s3[ik] = s3[ik] * decay + del3 * kv;
        }
    }
}
#endif

#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,fma")))
float gdn_dot_avx512(const float* a, const float* b, uint32_t n) noexcept {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    uint32_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),       _mm512_loadu_ps(b + i),       s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16u), _mm512_loadu_ps(b + i + 16u), s1);
    }
    for (; i + 16u <= n; i += 16u) s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

__attribute__((target("avx2,fma")))
float gdn_dot_avx2(const float* a, const float* b, uint32_t n) noexcept {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), s1);
    }
    for (; i + 8u <= n; i += 8u) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float acc = hsum256_ps(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

__attribute__((target("avx512f,fma")))
void gdn_dot_x4_avx512(const float* s_row, const float* x0, const float* x1,
                       const float* x2, const float* x3, uint32_t n, float out[4]) noexcept {
    __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
    __m512 c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m512 vs = _mm512_loadu_ps(s_row + i);
        c0 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(x0 + i), c0);
        c1 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(x1 + i), c1);
        c2 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(x2 + i), c2);
        c3 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(x3 + i), c3);
    }
    out[0] = _mm512_reduce_add_ps(c0); out[1] = _mm512_reduce_add_ps(c1);
    out[2] = _mm512_reduce_add_ps(c2); out[3] = _mm512_reduce_add_ps(c3);
    for (; i < n; ++i) {
        const float sv = s_row[i];
        out[0] += sv * x0[i]; out[1] += sv * x1[i]; out[2] += sv * x2[i]; out[3] += sv * x3[i];
    }
}

__attribute__((target("avx2,fma")))
void gdn_dot_x4_avx2(const float* s_row, const float* x0, const float* x1,
                     const float* x2, const float* x3, uint32_t n, float out[4]) noexcept {
    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        const __m256 vs = _mm256_loadu_ps(s_row + i);
        c0 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(x0 + i), c0);
        c1 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(x1 + i), c1);
        c2 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(x2 + i), c2);
        c3 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(x3 + i), c3);
    }
    out[0] = hsum256_ps(c0); out[1] = hsum256_ps(c1);
    out[2] = hsum256_ps(c2); out[3] = hsum256_ps(c3);
    for (; i < n; ++i) {
        const float sv = s_row[i];
        out[0] += sv * x0[i]; out[1] += sv * x1[i]; out[2] += sv * x2[i]; out[3] += sv * x3[i];
    }
}

__attribute__((target("avx512f,fma")))
void gdn_axpy_avx512(float* dst, const float* src, float alpha, uint32_t n) noexcept {
    const __m512 va = _mm512_set1_ps(alpha);
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(va, _mm512_loadu_ps(src + i), _mm512_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] += alpha * src[i];
}

__attribute__((target("avx2,fma")))
void gdn_axpy_avx2(float* dst, const float* src, float alpha, uint32_t n) noexcept {
    const __m256 va = _mm256_set1_ps(alpha);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] += alpha * src[i];
}

__attribute__((target("avx512f,fma")))
void gdn_axpy_x4_avx512(float* dst,
                        const float* s0, float a0, const float* s1, float a1,
                        const float* s2, float a2, const float* s3, float a3,
                        uint32_t n) noexcept {
    const __m512 va0 = _mm512_set1_ps(a0), va1 = _mm512_set1_ps(a1);
    const __m512 va2 = _mm512_set1_ps(a2), va3 = _mm512_set1_ps(a3);
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        __m512 vd = _mm512_loadu_ps(dst + i);
        vd = _mm512_fmadd_ps(va0, _mm512_loadu_ps(s0 + i), vd);
        vd = _mm512_fmadd_ps(va1, _mm512_loadu_ps(s1 + i), vd);
        vd = _mm512_fmadd_ps(va2, _mm512_loadu_ps(s2 + i), vd);
        vd = _mm512_fmadd_ps(va3, _mm512_loadu_ps(s3 + i), vd);
        _mm512_storeu_ps(dst + i, vd);
    }
    for (; i < n; ++i) dst[i] += a0 * s0[i] + a1 * s1[i] + a2 * s2[i] + a3 * s3[i];
}

__attribute__((target("avx2,fma")))
void gdn_axpy_x4_avx2(float* dst,
                      const float* s0, float a0, const float* s1, float a1,
                      const float* s2, float a2, const float* s3, float a3,
                      uint32_t n) noexcept {
    const __m256 va0 = _mm256_set1_ps(a0), va1 = _mm256_set1_ps(a1);
    const __m256 va2 = _mm256_set1_ps(a2), va3 = _mm256_set1_ps(a3);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        vd = _mm256_fmadd_ps(va0, _mm256_loadu_ps(s0 + i), vd);
        vd = _mm256_fmadd_ps(va1, _mm256_loadu_ps(s1 + i), vd);
        vd = _mm256_fmadd_ps(va2, _mm256_loadu_ps(s2 + i), vd);
        vd = _mm256_fmadd_ps(va3, _mm256_loadu_ps(s3 + i), vd);
        _mm256_storeu_ps(dst + i, vd);
    }
    for (; i < n; ++i) dst[i] += a0 * s0[i] + a1 * s1[i] + a2 * s2[i] + a3 * s3[i];
}

__attribute__((target("avx512f")))
void gdn_scale_avx512(float* dst, float s, uint32_t n) noexcept {
    const __m512 vs = _mm512_set1_ps(s);
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(dst + i), vs));
    for (; i < n; ++i) dst[i] *= s;
}

__attribute__((target("avx2")))
void gdn_scale_avx2(float* dst, float s, uint32_t n) noexcept {
    const __m256 vs = _mm256_set1_ps(s);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), vs));
    for (; i < n; ++i) dst[i] *= s;
}
#endif

inline int gdn_simd_tier() noexcept {
#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (gdn_has_avx512f()) return 2;
    if (gdn_has_avx2_fma()) return 1;
#endif
    return 0;
}

inline float gdn_dot_f32(const float* a, const float* b, uint32_t n, int simd_tier) noexcept {
#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (simd_tier == 2) return gdn_dot_avx512(a, b, n);
    if (simd_tier == 1) return gdn_dot_avx2(a, b, n);
#else
    (void)simd_tier;
#endif
    float acc = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

inline void gdn_dot_x4_f32(const float* s_row, const float* x0, const float* x1,
                           const float* x2, const float* x3, uint32_t n, float out[4], int simd_tier) noexcept {
#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (simd_tier == 2) { gdn_dot_x4_avx512(s_row, x0, x1, x2, x3, n, out); return; }
    if (simd_tier == 1) { gdn_dot_x4_avx2(s_row, x0, x1, x2, x3, n, out); return; }
#else
    (void)simd_tier;
#endif
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        const float sv = s_row[i];
        c0 += sv * x0[i]; c1 += sv * x1[i]; c2 += sv * x2[i]; c3 += sv * x3[i];
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

inline void gdn_axpy_f32(float* dst, const float* src, float alpha, uint32_t n, int simd_tier) noexcept {
#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (simd_tier == 2) { gdn_axpy_avx512(dst, src, alpha, n); return; }
    if (simd_tier == 1) { gdn_axpy_avx2(dst, src, alpha, n); return; }
#else
    (void)simd_tier;
#endif
    for (uint32_t i = 0u; i < n; ++i) dst[i] += alpha * src[i];
}

inline void gdn_axpy_x4_f32(float* dst,
                            const float* s0, float a0, const float* s1, float a1,
                            const float* s2, float a2, const float* s3, float a3,
                            uint32_t n, int simd_tier) noexcept {
#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (simd_tier == 2) { gdn_axpy_x4_avx512(dst, s0, a0, s1, a1, s2, a2, s3, a3, n); return; }
    if (simd_tier == 1) { gdn_axpy_x4_avx2(dst, s0, a0, s1, a1, s2, a2, s3, a3, n); return; }
#else
    (void)simd_tier;
#endif
    for (uint32_t i = 0u; i < n; ++i) dst[i] += a0 * s0[i] + a1 * s1[i] + a2 * s2[i] + a3 * s3[i];
}

inline void gdn_scale_f32(float* dst, float s, uint32_t n, int simd_tier) noexcept {
#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (simd_tier == 2) { gdn_scale_avx512(dst, s, n); return; }
    if (simd_tier == 1) { gdn_scale_avx2(dst, s, n); return; }
#else
    (void)simd_tier;
#endif
    for (uint32_t i = 0u; i < n; ++i) dst[i] *= s;
}

inline void l2_norm_inplace(float* v, uint32_t n, float eps, int simd_tier) noexcept {
    const float ss = gdn_dot_f32(v, v, n, simd_tier);
    const float inv = 1.0f / std::sqrt(ss + eps);
    gdn_scale_f32(v, inv, n, simd_tier);
}

inline void gdn_step_4rows_scalar_decay(float* s0, float* s1, float* s2, float* s3, uint32_t hk,
                                        const float* kh_p, const float* vh4, const float* qh,
                                        float decay, float beta, bool is_last, float* oh4,
                                        int simd_tier) noexcept {
#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (simd_tier == 2) {
        gdn_step_4rows_scalar_avx512(s0, s1, s2, s3, hk, kh_p, vh4, qh, decay, beta, is_last, oh4);
        return;
    }
    if (simd_tier == 1) {
        gdn_step_4rows_scalar_avx2(s0, s1, s2, s3, hk, kh_p, vh4, qh, decay, beta, is_last, oh4);
        return;
    }
#else
    (void)simd_tier;
#endif
    float* rows[4] = {s0, s1, s2, s3};
    for (uint32_t r = 0u; r < 4u; ++r) {
        float* sr = rows[r];
        float dot_sk = 0.0f;
        for (uint32_t ik = 0u; ik < hk; ++ik) dot_sk += sr[ik] * kh_p[ik];
        const float delta = beta * (vh4[r] - decay * dot_sk);
        float acc = 0.0f;
        for (uint32_t ik = 0u; ik < hk; ++ik) {
            const float upd = sr[ik] * decay + delta * kh_p[ik];
            sr[ik] = upd;
            if (is_last) acc += upd * qh[ik];
        }
        if (is_last) oh4[r] = acc;
    }
}

void gdn_step_rows_scalar_decay(float* S, uint32_t hv, uint32_t hk,
                                const float* kh_p, const float* vh_p, const float* qh,
                                float decay, float beta, bool is_last, float* oh) noexcept {
#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (gdn_has_avx512f()) {
        gdn_step_rows_scalar_avx512(S, hv, hk, kh_p, vh_p, qh, decay, beta, is_last, oh);
        return;
    }
    if (gdn_has_avx2_fma()) {
        gdn_step_rows_scalar_avx2(S, hv, hk, kh_p, vh_p, qh, decay, beta, is_last, oh);
        return;
    }
#endif
    for (uint32_t iv = 0; iv < hv; ++iv) {
        float* s_row = S + static_cast<std::size_t>(iv) * hk;
        float dot_sk = 0.0f;
        for (uint32_t ik = 0; ik < hk; ++ik) dot_sk += s_row[ik] * kh_p[ik];
        const float delta = beta * (vh_p[iv] - decay * dot_sk);
        float acc = 0.0f;
        for (uint32_t ik = 0; ik < hk; ++ik) {
            const float updated = s_row[ik] * decay + delta * kh_p[ik];
            s_row[ik] = updated;
            if (is_last) acc += updated * qh[ik];
        }
        if (is_last) oh[iv] = acc;
    }
}

void gdn_step_rows_ch_decay(float* S, uint32_t hv, uint32_t hk,
                            const float* kh_p, const float* vh_p, const float* qh,
                            const float* decay_vec, float beta, bool is_last, float* oh) noexcept {
    for (uint32_t iv = 0; iv < hv; ++iv) {
        float* s_row = S + static_cast<std::size_t>(iv) * hk;
        float pred = 0.0f;
        for (uint32_t ik = 0; ik < hk; ++ik) {
            const float decayed = s_row[ik] * decay_vec[ik];
            s_row[ik] = decayed;
            pred += decayed * kh_p[ik];
        }
        const float delta = beta * (vh_p[iv] - pred);
        float acc = 0.0f;
        for (uint32_t ik = 0; ik < hk; ++ik) {
            const float updated = s_row[ik] + delta * kh_p[ik];
            s_row[ik] = updated;
            if (is_last) acc += updated * qh[ik];
        }
        if (is_last) oh[iv] = acc;
    }
}

#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,fma")))
void gdn_silu_inplace_avx512(float* y, uint32_t n) noexcept {
    const __m512 one = _mm512_set1_ps(1.0f), neg1 = _mm512_set1_ps(-1.0f);
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m512 x = _mm512_loadu_ps(y + i);
        const __m512 r = _mm512_div_ps(x, _mm512_add_ps(one, si::simd::fast_exp_avx512(_mm512_mul_ps(x, neg1))));
        _mm512_storeu_ps(y + i, r);
    }
    for (; i < n; ++i) y[i] = silu_f32(y[i]);
}

__attribute__((target("avx2,fma")))
void gdn_silu_inplace_avx2(float* y, uint32_t n) noexcept {
    const __m256 one = _mm256_set1_ps(1.0f), neg1 = _mm256_set1_ps(-1.0f);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        const __m256 x = _mm256_loadu_ps(y + i);
        const __m256 r = _mm256_div_ps(x, _mm256_add_ps(one, si::simd::fast_exp_avx2(_mm256_mul_ps(x, neg1))));
        _mm256_storeu_ps(y + i, r);
    }
    for (; i < n; ++i) y[i] = silu_f32(y[i]);
}

__attribute__((target("avx512f,fma")))
void gdn_gate_mul_avx512(float* oh, const float* zh, const float* nw, float inv_rms,
                         uint32_t n, bool sigmoid_gate) noexcept {
    const __m512 one = _mm512_set1_ps(1.0f), neg1 = _mm512_set1_ps(-1.0f), vinv = _mm512_set1_ps(inv_rms);
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        __m512 o = _mm512_loadu_ps(oh + i);
        if (nw) o = _mm512_mul_ps(_mm512_mul_ps(o, vinv), _mm512_loadu_ps(nw + i));
        const __m512 z = _mm512_loadu_ps(zh + i);
        const __m512 num = sigmoid_gate ? one : z;
        const __m512 g = _mm512_div_ps(num, _mm512_add_ps(one, si::simd::fast_exp_avx512(_mm512_mul_ps(z, neg1))));
        _mm512_storeu_ps(oh + i, _mm512_mul_ps(o, g));
    }
    for (; i < n; ++i) {
        float o = nw ? (oh[i] * inv_rms * nw[i]) : oh[i];
        oh[i] = o * (sigmoid_gate ? sigmoid_f32(zh[i]) : silu_f32(zh[i]));
    }
}

__attribute__((target("avx2,fma")))
void gdn_gate_mul_avx2(float* oh, const float* zh, const float* nw, float inv_rms,
                       uint32_t n, bool sigmoid_gate) noexcept {
    const __m256 one = _mm256_set1_ps(1.0f), neg1 = _mm256_set1_ps(-1.0f), vinv = _mm256_set1_ps(inv_rms);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 o = _mm256_loadu_ps(oh + i);
        if (nw) o = _mm256_mul_ps(_mm256_mul_ps(o, vinv), _mm256_loadu_ps(nw + i));
        const __m256 z = _mm256_loadu_ps(zh + i);
        const __m256 num = sigmoid_gate ? one : z;
        const __m256 g = _mm256_div_ps(num, _mm256_add_ps(one, si::simd::fast_exp_avx2(_mm256_mul_ps(z, neg1))));
        _mm256_storeu_ps(oh + i, _mm256_mul_ps(o, g));
    }
    for (; i < n; ++i) {
        float o = nw ? (oh[i] * inv_rms * nw[i]) : oh[i];
        oh[i] = o * (sigmoid_gate ? sigmoid_f32(zh[i]) : silu_f32(zh[i]));
    }
}
#endif

inline void gdn_silu_inplace_f32(float* y, uint32_t n, int simd_tier) noexcept {
#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (simd_tier == 2) { gdn_silu_inplace_avx512(y, n); return; }
    if (simd_tier == 1) { gdn_silu_inplace_avx2(y, n); return; }
#else
    (void)simd_tier;
#endif
    for (uint32_t i = 0u; i < n; ++i) y[i] = silu_f32(y[i]);
}

inline void gdn_gate_mul_f32(float* oh, const float* zh, const float* nw, float inv_rms,
                             uint32_t n, bool sigmoid_gate, int simd_tier) noexcept {
#if SI_GDN_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (simd_tier == 2) { gdn_gate_mul_avx512(oh, zh, nw, inv_rms, n, sigmoid_gate); return; }
    if (simd_tier == 1) { gdn_gate_mul_avx2(oh, zh, nw, inv_rms, n, sigmoid_gate); return; }
#else
    (void)simd_tier;
#endif
    for (uint32_t i = 0u; i < n; ++i) {
        float o = nw ? (oh[i] * inv_rms * nw[i]) : oh[i];
        oh[i] = o * (sigmoid_gate ? sigmoid_f32(zh[i]) : silu_f32(zh[i]));
    }
}

inline void apply_output_gate_norm(float* oh, uint32_t hv, uint32_t t, uint32_t vh,
                                   uint32_t n_v_heads, const GdnStepInputs& in, int simd_tier) noexcept {
    const std::size_t z_stride = in.z_stride ? static_cast<std::size_t>(in.z_stride)
                                             : (static_cast<std::size_t>(n_v_heads) * hv);
    if (in.gate_before_norm) {
        if (in.z_gate) {
            const float* zh = in.z_gate + static_cast<std::size_t>(t) * z_stride + static_cast<std::size_t>(vh) * hv;
            gdn_gate_mul_f32(oh, zh, nullptr, 1.0f, hv, in.sigmoid_gate, simd_tier);
        }
        const float ss = gdn_dot_f32(oh, oh, hv, simd_tier);
        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(hv) + in.norm_eps);
        const float* nw = in.norm_weight ? (in.norm_weight + static_cast<std::size_t>(vh) * hv) : nullptr;
        if (nw) {
            for (uint32_t iv = 0; iv < hv; ++iv) oh[iv] = oh[iv] * inv_rms * nw[iv];
        } else {
            gdn_scale_f32(oh, inv_rms, hv, simd_tier);
        }
        return;
    }
    float inv_rms = 1.0f;
    if (in.norm_weight) {
        const float ss = gdn_dot_f32(oh, oh, hv, simd_tier);
        inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(hv) + in.norm_eps);
    }
    if (in.z_gate) {
        const float* zh = in.z_gate + static_cast<std::size_t>(t) * z_stride + static_cast<std::size_t>(vh) * hv;
        gdn_gate_mul_f32(oh, zh, in.norm_weight, inv_rms, hv, in.sigmoid_gate, simd_tier);
    } else if (in.norm_weight) {
        for (uint32_t iv = 0; iv < hv; ++iv) {
            oh[iv] = oh[iv] * inv_rms * in.norm_weight[iv];
        }
    }
}

void prepare_qkv_conv_norm(float* conv_state, uint32_t conv_dim, uint32_t conv_kernel,
                           uint32_t nk, uint32_t nv, uint32_t hk, uint32_t hv,
                           const GdnStepInputs& in, uint32_t R,
                           float* q_all, float* k_all, float* v_all,
                           ThreadPool& pool) noexcept {
    const uint32_t T_len = in.seq_len;
    const uint32_t q_dim = nk * hk;
    const uint32_t k_dim = R * q_dim;
    const uint32_t v_dim = R * nv * hv;
    const uint32_t W = conv_kernel;
    const uint32_t hist_len = (W > 1u) ? (W - 1u) : 1u;
    const uint32_t qkv_stride = in.qkv_stride ? in.qkv_stride : conv_dim;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(hk));

    const int simd_tier = gdn_simd_tier();
    // Unit-stride t-outer, contiguous-span conv1d + SIMD SiLU (eliminates per-channel Q/K/V branch
    // and scalar libm expf() bottleneck across conv_dim * T_len elements).
    auto conv_slice = [&](std::size_t c_begin, std::size_t c_end) {
        const bool has_w = (in.conv_weight != nullptr);
        const bool has_b = (in.conv_bias != nullptr);
        const std::size_t q_end = q_dim;
        const std::size_t k_end = static_cast<std::size_t>(q_dim) + k_dim;
        auto run_span = [&](std::size_t s0, std::size_t s1, const float* x_row, float* dst) {
            if (s0 >= s1) return;
            const uint32_t len = static_cast<uint32_t>(s1 - s0);
            if (!has_w) {
                std::memcpy(dst, x_row + s0, static_cast<std::size_t>(len) * sizeof(float));
            } else if (W == 4u && !has_b) {
                float* ch_hist = conv_state + s0 * 3u;
                const float* w_c = in.conv_weight + s0 * 4u;
                const float* xp = x_row + s0;
                for (uint32_t i = 0u; i < len; ++i, ch_hist += 3u, w_c += 4u) {
                    const float x_val = xp[i];
                    const float h0 = ch_hist[0], h1 = ch_hist[1], h2 = ch_hist[2];
                    dst[i] = h0 * w_c[0] + h1 * w_c[1] + h2 * w_c[2] + x_val * w_c[3];
                    ch_hist[0] = h1; ch_hist[1] = h2; ch_hist[2] = x_val;
                }
            } else {
                for (std::size_t c = s0; c < s1; ++c) {
                    const float x_val = x_row[c];
                    float* ch_hist = conv_state + c * hist_len;
                    const float* w_c = in.conv_weight + c * W;
                    float acc = has_b ? in.conv_bias[c] : 0.0f;
                    for (uint32_t j = 0; j + 1u < W; ++j) acc += ch_hist[j] * w_c[j];
                    acc += x_val * w_c[W - 1u];
                    if (W > 1u) {
                        for (uint32_t j = 0; j + 1u < hist_len; ++j) ch_hist[j] = ch_hist[j + 1u];
                        ch_hist[hist_len - 1u] = x_val;
                    }
                    dst[c - s0] = acc;
                }
            }
            gdn_silu_inplace_f32(dst, len, simd_tier);
        };
        for (uint32_t t = 0; t < T_len; ++t) {
            const float* x_row = in.qkv + static_cast<std::size_t>(t) * qkv_stride;
            float* q_row = q_all + static_cast<std::size_t>(t) * q_dim;
            float* k_row = k_all + static_cast<std::size_t>(t) * k_dim;
            float* v_row = v_all + static_cast<std::size_t>(t) * v_dim;
            const std::size_t qs0 = c_begin;
            const std::size_t qs1 = std::min(c_end, q_end);
            if (qs0 < qs1) run_span(qs0, qs1, x_row, q_row + qs0);
            const std::size_t ks0 = std::max(c_begin, q_end);
            const std::size_t ks1 = std::min(c_end, k_end);
            if (ks0 < ks1) run_span(ks0, ks1, x_row, k_row + (ks0 - q_end));
            const std::size_t vs0 = std::max(c_begin, k_end);
            const std::size_t vs1 = c_end;
            if (vs0 < vs1) run_span(vs0, vs1, x_row, v_row + (vs0 - k_end));
        }
    };
    auto norm_slice = [&](std::size_t b, std::size_t e) {
        for (std::size_t idx = b; idx < e; ++idx) {
            const std::size_t t = idx / nk;
            const std::size_t kh = idx % nk;
            float* qh = q_all + (t * nk + kh) * hk;
            const float q_ss = gdn_dot_f32(qh, qh, hk, simd_tier);
            gdn_scale_f32(qh, q_scale / std::sqrt(q_ss + 1e-6f), hk, simd_tier);
            for (uint32_t step = 0; step < R; ++step) {
                float* kh_p = k_all + ((t * R + step) * nk + kh) * hk;
                l2_norm_inplace(kh_p, hk, 1e-6f, simd_tier);
            }
        }
    };

    if (T_len >= 4u) {
        pool.parallel_for(conv_dim, conv_slice);
        pool.parallel_for(static_cast<std::size_t>(T_len) * nk, norm_slice);
    } else {
        conv_slice(0u, conv_dim);
        norm_slice(0u, static_cast<std::size_t>(T_len) * nk);
    }
}

void gdn_sequential_impl(float* conv_state, float* ssm_state,
                         uint32_t conv_dim, uint32_t conv_kernel,
                         uint32_t nk, uint32_t nv, uint32_t hk, uint32_t hv,
                         const GdnStepInputs& in, float* out,
                         std::vector<float>& scratch_q,
                         std::vector<float>& scratch_k,
                         std::vector<float>& scratch_v,
                         ThreadPool& pool) noexcept {
    if (in.seq_len == 0 || nv == 0 || hk == 0 || hv == 0) return;

    const uint32_t T_len = in.seq_len;
    const uint32_t R = std::max<uint32_t>(1u, in.householder_count);
    const uint32_t q_dim = nk * hk;
    const uint32_t k_dim = R * q_dim;
    const uint32_t v_dim = nv * hv;
    const uint32_t v_all_dim = R * v_dim;
    const uint32_t kv_repeat = (nk > 0u) ? std::max<uint32_t>(1u, nv / nk) : 1u;
    const std::size_t beta_stride = in.beta_stride ? static_cast<std::size_t>(in.beta_stride)
                                                   : (static_cast<std::size_t>(R) * nv);
    const std::size_t alpha_stride = in.alpha_stride ? static_cast<std::size_t>(in.alpha_stride)
                                                     : static_cast<std::size_t>(nv);

    const std::size_t q_need = static_cast<std::size_t>(T_len) * q_dim;
    const std::size_t k_need = static_cast<std::size_t>(T_len) * k_dim;
    const std::size_t v_need = static_cast<std::size_t>(T_len) * v_all_dim;
    if (scratch_q.size() < q_need) scratch_q.resize(q_need);
    if (scratch_k.size() < k_need) scratch_k.resize(k_need);
    if (scratch_v.size() < v_need) scratch_v.resize(v_need);
    float* q_all = scratch_q.data();
    float* k_all = scratch_k.data();
    float* v_all = scratch_v.data();

    prepare_qkv_conv_norm(conv_state, conv_dim, conv_kernel, nk, nv, hk, hv, in, R, q_all, k_all, v_all, pool);

    const int simd_tier = gdn_simd_tier();
    const bool kda_ch = (in.channel_wise_decay && in.alpha != nullptr);
    auto head_slice = [&](std::size_t vh_begin, std::size_t vh_end) {
        float stack_decay[512];
        std::vector<float> heap_decay;
        float* decay_vec = stack_decay;
        if (kda_ch && hk > 512u) {
            heap_decay.resize(hk);
            decay_vec = heap_decay.data();
        }
        for (std::size_t vh_sz = vh_begin; vh_sz < vh_end; ++vh_sz) {
            const uint32_t vh = static_cast<uint32_t>(vh_sz);
            const uint32_t kh = (in.tiled_v_heads && nk > 0u) ? (vh % nk) : (vh / kv_repeat);
            const float neg_a_exp = in.a_log
                ? (in.a_is_neg_exp ? in.a_log[vh] : -std::exp(in.a_log[vh]))
                : -1.0f;
            float* S = ssm_state + static_cast<std::size_t>(vh) * hv * hk;

            if (!kda_ch && R <= 4u) {
                // Row-tiled L1D-resident recurrence: each 4-row slab of S (2 KB at hk=128) stays
                // resident in L1D across up to 64 tokens while sharing k/q loads across 4 rows.
                constexpr uint32_t kTBlk = 64u;
                float decay0_blk[kTBlk];
                float beta_blk[kTBlk * 4u];
                const float* q_blk[kTBlk];
                const float* k_blk[kTBlk * 4u];
                const float* v_blk[kTBlk * 4u];
                float* o_blk[kTBlk];
                const float bias_v = in.dt_bias ? in.dt_bias[vh] : 0.0f;

                for (uint32_t t0 = 0u; t0 < T_len; t0 += kTBlk) {
                    const uint32_t C = std::min<uint32_t>(kTBlk, T_len - t0);
                    for (uint32_t i = 0u; i < C; ++i) {
                        const uint32_t t = t0 + i;
                        q_blk[i] = q_all + (static_cast<std::size_t>(t) * nk + kh) * hk;
                        o_blk[i] = out + (static_cast<std::size_t>(t) * nv + vh) * hv;
                        float decay0 = 1.0f;
                        if (in.alpha) {
                            const float a_val = in.alpha[static_cast<std::size_t>(t) * alpha_stride + vh];
                            float g = neg_a_exp * softplus_f32(a_val + bias_v);
                            if (in.decay_min < 0.0f) g = std::clamp(g, in.decay_min, 0.0f);
                            decay0 = exp_no_subnorm_f32(g);
                        }
                        decay0_blk[i] = decay0;
                        const float* v_t = v_all + static_cast<std::size_t>(t) * v_all_dim;
                        for (uint32_t step = 0u; step < R; ++step) {
                            const uint32_t idx = i * R + step;
                            k_blk[idx] = k_all + ((static_cast<std::size_t>(t) * R + step) * nk + kh) * hk;
                            v_blk[idx] = v_t + (static_cast<std::size_t>(step) * nv + vh) * hv;
                            beta_blk[idx] = in.beta_in
                                ? sigmoid_f32(in.beta_in[static_cast<std::size_t>(t) * beta_stride + static_cast<std::size_t>(step) * nv + vh])
                                : 1.0f;
                        }
                    }

                    uint32_t iv = 0u;
                    for (; iv + 4u <= hv; iv += 4u) {
                        float* s0 = S + static_cast<std::size_t>(iv + 0u) * hk;
                        float* s1 = S + static_cast<std::size_t>(iv + 1u) * hk;
                        float* s2 = S + static_cast<std::size_t>(iv + 2u) * hk;
                        float* s3 = S + static_cast<std::size_t>(iv + 3u) * hk;
                        if (R == 1u) {
                            for (uint32_t i = 0u; i < C; ++i) {
                                gdn_step_4rows_scalar_decay(s0, s1, s2, s3, hk,
                                                            k_blk[i], v_blk[i] + iv, q_blk[i],
                                                            decay0_blk[i], beta_blk[i], true,
                                                            o_blk[i] + iv, simd_tier);
                            }
                        } else {
                            for (uint32_t i = 0u; i < C; ++i) {
                                for (uint32_t step = 0u; step < R; ++step) {
                                    const uint32_t idx = i * R + step;
                                    gdn_step_4rows_scalar_decay(s0, s1, s2, s3, hk,
                                                                k_blk[idx], v_blk[idx] + iv, q_blk[i],
                                                                (step == 0u) ? decay0_blk[i] : 1.0f,
                                                                beta_blk[idx], (step + 1u == R),
                                                                o_blk[i] + iv, simd_tier);
                                }
                            }
                        }
                    }
                    if (iv < hv) {
                        const uint32_t rem = hv - iv;
                        float* s_rem = S + static_cast<std::size_t>(iv) * hk;
                        for (uint32_t i = 0u; i < C; ++i) {
                            for (uint32_t step = 0u; step < R; ++step) {
                                const uint32_t idx = i * R + step;
                                gdn_step_rows_scalar_decay(s_rem, rem, hk,
                                                           k_blk[idx], v_blk[idx] + iv, q_blk[i],
                                                           (step == 0u) ? decay0_blk[i] : 1.0f,
                                                           beta_blk[idx], (step + 1u == R),
                                                           o_blk[i] + iv);
                            }
                        }
                    }
                    if (in.norm_weight || in.z_gate) {
                        for (uint32_t i = 0u; i < C; ++i) {
                            apply_output_gate_norm(o_blk[i], hv, t0 + i, vh, nv, in, simd_tier);
                        }
                    }
                }
                continue;
            }

            for (uint32_t t = 0; t < T_len; ++t) {
                const float* qh = q_all + (static_cast<std::size_t>(t) * nk + kh) * hk;
                const float* v_t = v_all + static_cast<std::size_t>(t) * v_all_dim;
                float* oh = out + (static_cast<std::size_t>(t) * nv + vh) * hv;

                float decay0 = 1.0f;
                if (kda_ch) {
                    const float* a_row = in.alpha + (static_cast<std::size_t>(t) * nv + vh) * hk;
                    for (uint32_t ik = 0; ik < hk; ++ik) {
                        const float bias_v = in.dt_bias
                            ? (in.dt_bias_per_channel ? in.dt_bias[static_cast<std::size_t>(vh) * hk + ik] : in.dt_bias[vh])
                            : 0.0f;
                        float g = neg_a_exp * softplus_f32(a_row[ik] + bias_v);
                        if (in.decay_min < 0.0f) g = std::clamp(g, in.decay_min, 0.0f);
                        decay_vec[ik] = exp_no_subnorm_f32(g);
                    }
                } else if (in.alpha) {
                    const float a_val = in.alpha[static_cast<std::size_t>(t) * alpha_stride + vh];
                    const float bias_v = in.dt_bias ? in.dt_bias[vh] : 0.0f;
                    float g = neg_a_exp * softplus_f32(a_val + bias_v);
                    if (in.decay_min < 0.0f) g = std::clamp(g, in.decay_min, 0.0f);
                    decay0 = exp_no_subnorm_f32(g);
                }

                for (uint32_t step = 0; step < R; ++step) {
                    const float decay = (step == 0u) ? decay0 : 1.0f;
                    const bool use_ch_decay = (kda_ch && step == 0u);
                    const float* kh_p = k_all + ((static_cast<std::size_t>(t) * R + step) * nk + kh) * hk;
                    const float* vh_p = v_t + (static_cast<std::size_t>(step) * nv + vh) * hv;
                    const float beta = in.beta_in
                        ? sigmoid_f32(in.beta_in[static_cast<std::size_t>(t) * beta_stride + static_cast<std::size_t>(step) * nv + vh])
                        : 1.0f;
                    const bool is_last = (step + 1u == R);

                    if (use_ch_decay) {
                        gdn_step_rows_ch_decay(S, hv, hk, kh_p, vh_p, qh, decay_vec, beta, is_last, oh);
                    } else {
                        gdn_step_rows_scalar_decay(S, hv, hk, kh_p, vh_p, qh, decay, beta, is_last, oh);
                    }
                }

                if (in.norm_weight || in.z_gate) {
                    apply_output_gate_norm(oh, hv, t, vh, nv, in, simd_tier);
                }
            }
        }
    };

    if (nv >= 4u && static_cast<std::size_t>(nv) * hv * hk >= 16384u) {
        pool.parallel_for(nv, head_slice);
    } else {
        head_slice(0u, nv);
    }
}

void gdn_chunked_impl(float* conv_state, float* ssm_state,
                      uint32_t conv_dim, uint32_t conv_kernel,
                      uint32_t nk, uint32_t nv, uint32_t hk, uint32_t hv,
                      const GdnStepInputs& in, float* out,
                      uint32_t chunk_size, ThreadPool& pool) noexcept {
    if (in.seq_len == 0 || nv == 0 || hk == 0 || hv == 0) return;
    if (chunk_size == 0) chunk_size = 64u;
    chunk_size = std::min<uint32_t>(chunk_size, 64u);

    const uint32_t T_len = in.seq_len;
    const uint32_t q_dim = nk * hk;
    const uint32_t k_dim = q_dim;
    const uint32_t v_dim = nv * hv;
    const uint32_t kv_repeat = (nk > 0u) ? std::max<uint32_t>(1u, nv / nk) : 1u;
    const std::size_t beta_stride = in.beta_stride ? static_cast<std::size_t>(in.beta_stride)
                                                   : static_cast<std::size_t>(nv);
    const std::size_t alpha_stride = in.alpha_stride ? static_cast<std::size_t>(in.alpha_stride)
                                                     : static_cast<std::size_t>(nv);

    const int simd_tier = gdn_simd_tier();

    static thread_local std::vector<float> tl_q, tl_k, tl_v;
    if (tl_q.size() < static_cast<std::size_t>(T_len) * q_dim) tl_q.resize(static_cast<std::size_t>(T_len) * q_dim);
    if (tl_k.size() < static_cast<std::size_t>(T_len) * k_dim) tl_k.resize(static_cast<std::size_t>(T_len) * k_dim);
    if (tl_v.size() < static_cast<std::size_t>(T_len) * v_dim) tl_v.resize(static_cast<std::size_t>(T_len) * v_dim);
    float* const q_all = tl_q.data();
    float* const k_all = tl_k.data();
    float* const v_all = tl_v.data();
    prepare_qkv_conv_norm(conv_state, conv_dim, conv_kernel, nk, nv, hk, hv, in, 1u,
                          q_all, k_all, v_all, pool);

    pool.parallel_for(nv, [&](std::size_t vh_begin, std::size_t vh_end) {
        struct ChunkScratch {
            std::vector<float> G, eg, inv_eg, w_end, beta, A, Tmat, U_raw, W_raw, U_tilde, W_tilde, Delta, QK;
            std::vector<const float*> k_ptrs, q_ptrs;
            void ensure(uint32_t cs, uint32_t hv_, uint32_t hk_) {
                const std::size_t cc = static_cast<std::size_t>(cs) * cs;
                if (G.size() < cs) { G.resize(cs); eg.resize(cs); inv_eg.resize(cs); w_end.resize(cs); beta.resize(cs); k_ptrs.resize(cs); q_ptrs.resize(cs); }
                if (A.size() < cc) { A.resize(cc); Tmat.resize(cc); QK.resize(cc); }
                if (U_raw.size() < static_cast<std::size_t>(cs) * hv_) {
                    U_raw.resize(static_cast<std::size_t>(cs) * hv_);
                    U_tilde.resize(static_cast<std::size_t>(cs) * hv_);
                    Delta.resize(static_cast<std::size_t>(cs) * hv_);
                }
                if (W_raw.size() < static_cast<std::size_t>(cs) * hk_) {
                    W_raw.resize(static_cast<std::size_t>(cs) * hk_);
                    W_tilde.resize(static_cast<std::size_t>(cs) * hk_);
                }
            }
        };
        static thread_local ChunkScratch sc;
        sc.ensure(chunk_size, hv, hk);

        float* const G       = sc.G.data();
        float* const eg      = sc.eg.data();
        float* const inv_eg  = sc.inv_eg.data();
        float* const w_end   = sc.w_end.data();
        float* const beta    = sc.beta.data();
        float* const A       = sc.A.data();
        float* const Tmat    = sc.Tmat.data();
        float* const U_raw   = sc.U_raw.data();
        float* const W_raw   = sc.W_raw.data();
        float* const U_tilde = sc.U_tilde.data();
        float* const W_tilde = sc.W_tilde.data();
        float* const Delta   = sc.Delta.data();
        float* const QK      = sc.QK.data();
        const float** const k_ptrs = sc.k_ptrs.data();
        const float** const q_ptrs = sc.q_ptrs.data();

        for (std::size_t vh_sz = vh_begin; vh_sz < vh_end; ++vh_sz) {
            const uint32_t vh = static_cast<uint32_t>(vh_sz);
            const uint32_t kh = (in.tiled_v_heads && nk > 0u) ? (vh % nk) : (vh / kv_repeat);
            const float bias_v = in.dt_bias ? in.dt_bias[vh] : 0.0f;
            const float neg_a_exp = in.a_log
                ? (in.a_is_neg_exp ? in.a_log[vh] : -std::exp(in.a_log[vh]))
                : -1.0f;
            float* S = ssm_state + static_cast<std::size_t>(vh) * hv * hk;

            for (uint32_t t0 = 0; t0 < T_len; t0 += chunk_size) {
                const uint32_t C = std::min<uint32_t>(chunk_size, T_len - t0);

                float g_run = 0.0f;
                for (uint32_t i = 0; i < C; ++i) {
                    const uint32_t t = t0 + i;
                    float g_t = 0.0f;
                    if (in.alpha) {
                        g_t = neg_a_exp * softplus_f32(in.alpha[static_cast<std::size_t>(t) * alpha_stride + vh] + bias_v);
                    }
                    g_run += g_t;
                    G[i] = g_run;
                    eg[i] = exp_no_subnorm_f32(g_run);
                    beta[i] = in.beta_in
                        ? sigmoid_f32(in.beta_in[static_cast<std::size_t>(t) * beta_stride + vh])
                        : 1.0f;
                    k_ptrs[i] = k_all + (static_cast<std::size_t>(t) * nk + kh) * hk;
                    q_ptrs[i] = q_all + (static_cast<std::size_t>(t) * nk + kh) * hk;
                }

                const bool fast_decay_ratio = (G[C - 1u] > -40.0f && G[0] < 40.0f);
                if (fast_decay_ratio) {
                    for (uint32_t i = 0; i < C; ++i) inv_eg[i] = 1.0f / eg[i];
                }

                std::memset(A, 0, static_cast<std::size_t>(C) * C * sizeof(float));
                for (uint32_t i = 1; i < C; ++i) {
                    const float* ki = k_ptrs[i];
                    const float bi_eg = beta[i] * eg[i];
                    for (uint32_t j = 0; j < i; ++j) {
                        const float dot = gdn_dot_f32(ki, k_ptrs[j], hk, simd_tier);
                        const float ratio = fast_decay_ratio ? (bi_eg * inv_eg[j]) : (beta[i] * exp_no_subnorm_f32(G[i] - G[j]));
                        A[static_cast<std::size_t>(i) * C + j] = ratio * dot;
                    }
                }

                std::memset(Tmat, 0, static_cast<std::size_t>(C) * C * sizeof(float));
                for (uint32_t i = 0; i < C; ++i) {
                    Tmat[static_cast<std::size_t>(i) * C + i] = 1.0f;
                    for (uint32_t j = 0; j < i; ++j) {
                        float acc_s = 0.0f;
                        for (uint32_t m = j; m < i; ++m) {
                            acc_s += A[static_cast<std::size_t>(i) * C + m] *
                                     Tmat[static_cast<std::size_t>(m) * C + j];
                        }
                        Tmat[static_cast<std::size_t>(i) * C + j] = -acc_s;
                    }
                }

                for (uint32_t i = 0; i < C; ++i) {
                    const float b = beta[i];
                    const float bw = b * eg[i];
                    const float* vi = v_all + (static_cast<std::size_t>(t0 + i) * nv + vh) * hv;
                    const float* ki = k_ptrs[i];
                    float* ur = U_raw + static_cast<std::size_t>(i) * hv;
                    float* wr = W_raw + static_cast<std::size_t>(i) * hk;
                    std::memcpy(ur, vi, hv * sizeof(float));
                    gdn_scale_f32(ur, b, hv, simd_tier);
                    std::memcpy(wr, ki, hk * sizeof(float));
                    gdn_scale_f32(wr, bw, hk, simd_tier);
                }

                for (uint32_t i = 0; i < C; ++i) {
                    float* ut = U_tilde + static_cast<std::size_t>(i) * hv;
                    float* wt = W_tilde + static_cast<std::size_t>(i) * hk;
                    std::memset(ut, 0, hv * sizeof(float));
                    std::memset(wt, 0, hk * sizeof(float));
                    uint32_t j = 0u;
                    for (; j + 4u <= i + 1u; j += 4u) {
                        const float t0v = Tmat[static_cast<std::size_t>(i) * C + j + 0u];
                        const float t1v = Tmat[static_cast<std::size_t>(i) * C + j + 1u];
                        const float t2v = Tmat[static_cast<std::size_t>(i) * C + j + 2u];
                        const float t3v = Tmat[static_cast<std::size_t>(i) * C + j + 3u];
                        gdn_axpy_x4_f32(ut,
                                        U_raw + static_cast<std::size_t>(j + 0u) * hv, t0v,
                                        U_raw + static_cast<std::size_t>(j + 1u) * hv, t1v,
                                        U_raw + static_cast<std::size_t>(j + 2u) * hv, t2v,
                                        U_raw + static_cast<std::size_t>(j + 3u) * hv, t3v,
                                        hv, simd_tier);
                        gdn_axpy_x4_f32(wt,
                                        W_raw + static_cast<std::size_t>(j + 0u) * hk, t0v,
                                        W_raw + static_cast<std::size_t>(j + 1u) * hk, t1v,
                                        W_raw + static_cast<std::size_t>(j + 2u) * hk, t2v,
                                        W_raw + static_cast<std::size_t>(j + 3u) * hk, t3v,
                                        hk, simd_tier);
                    }
                    for (; j <= i; ++j) {
                        const float tij = Tmat[static_cast<std::size_t>(i) * C + j];
                        gdn_axpy_f32(ut, U_raw + static_cast<std::size_t>(j) * hv, tij, hv, simd_tier);
                        gdn_axpy_f32(wt, W_raw + static_cast<std::size_t>(j) * hk, tij, hk, simd_tier);
                    }
                }

                // Cache-blocked S @ W_tilde^T and S @ Q^T: stream each S row ONCE across all C tokens (4 tokens at a time)!
                for (uint32_t iv = 0; iv < hv; ++iv) {
                    const float* s_row = S + static_cast<std::size_t>(iv) * hk;
                    uint32_t i = 0u;
                    for (; i + 4u <= C; i += 4u) {
                        float wd4[4], qd4[4];
                        gdn_dot_x4_f32(s_row,
                                       W_tilde + static_cast<std::size_t>(i + 0u) * hk,
                                       W_tilde + static_cast<std::size_t>(i + 1u) * hk,
                                       W_tilde + static_cast<std::size_t>(i + 2u) * hk,
                                       W_tilde + static_cast<std::size_t>(i + 3u) * hk,
                                       hk, wd4, simd_tier);
                        gdn_dot_x4_f32(s_row, q_ptrs[i + 0u], q_ptrs[i + 1u], q_ptrs[i + 2u], q_ptrs[i + 3u],
                                       hk, qd4, simd_tier);
                        for (uint32_t m = 0u; m < 4u; ++m) {
                            const uint32_t im = i + m;
                            Delta[static_cast<std::size_t>(im) * hv + iv] =
                                U_tilde[static_cast<std::size_t>(im) * hv + iv] - wd4[m];
                            out[(static_cast<std::size_t>(t0 + im) * nv + vh) * hv + iv] = eg[im] * qd4[m];
                        }
                    }
                    for (; i < C; ++i) {
                        const float wd = gdn_dot_f32(s_row, W_tilde + static_cast<std::size_t>(i) * hk, hk, simd_tier);
                        const float qd = gdn_dot_f32(s_row, q_ptrs[i], hk, simd_tier);
                        Delta[static_cast<std::size_t>(i) * hv + iv] = U_tilde[static_cast<std::size_t>(i) * hv + iv] - wd;
                        out[(static_cast<std::size_t>(t0 + i) * nv + vh) * hv + iv] = eg[i] * qd;
                    }
                }

                for (uint32_t i = 0; i < C; ++i) {
                    const float* qi = q_ptrs[i];
                    const float egi = eg[i];
                    for (uint32_t j = 0; j <= i; ++j) {
                        const float dot = gdn_dot_f32(qi, k_ptrs[j], hk, simd_tier);
                        const float ratio = fast_decay_ratio ? (egi * inv_eg[j]) : exp_no_subnorm_f32(G[i] - G[j]);
                        QK[static_cast<std::size_t>(i) * C + j] = ratio * dot;
                    }
                }

                // Unit-stride SIMD intra-chunk accumulation: oh[i, :] += sum_{j<=i} QK[i,j] * Delta[j, :]
                for (uint32_t i = 0; i < C; ++i) {
                    const uint32_t t = t0 + i;
                    float* oh = out + (static_cast<std::size_t>(t) * nv + vh) * hv;
                    uint32_t j = 0u;
                    for (; j + 4u <= i + 1u; j += 4u) {
                        gdn_axpy_x4_f32(oh,
                                        Delta + static_cast<std::size_t>(j + 0u) * hv, QK[static_cast<std::size_t>(i) * C + j + 0u],
                                        Delta + static_cast<std::size_t>(j + 1u) * hv, QK[static_cast<std::size_t>(i) * C + j + 1u],
                                        Delta + static_cast<std::size_t>(j + 2u) * hv, QK[static_cast<std::size_t>(i) * C + j + 2u],
                                        Delta + static_cast<std::size_t>(j + 3u) * hv, QK[static_cast<std::size_t>(i) * C + j + 3u],
                                        hv, simd_tier);
                    }
                    for (; j <= i; ++j) {
                        gdn_axpy_f32(oh, Delta + static_cast<std::size_t>(j) * hv,
                                     QK[static_cast<std::size_t>(i) * C + j], hv, simd_tier);
                    }
                    if (in.norm_weight || in.z_gate) {
                        apply_output_gate_norm(oh, hv, t, vh, nv, in, simd_tier);
                    }
                }

                // Cache-blocked state update: keep each S[iv] row hot in L1D across all C rank-1 updates (4 at a time)!
                const float g_end = G[C - 1u];
                const float decay_end = exp_no_subnorm_f32(g_end);
                for (uint32_t j = 0; j < C; ++j) w_end[j] = exp_no_subnorm_f32(g_end - G[j]);
                for (uint32_t iv = 0; iv < hv; ++iv) {
                    float* s_row = S + static_cast<std::size_t>(iv) * hk;
                    gdn_scale_f32(s_row, decay_end, hk, simd_tier);
                    uint32_t j = 0u;
                    for (; j + 4u <= C; j += 4u) {
                        gdn_axpy_x4_f32(s_row,
                                        k_ptrs[j + 0u], w_end[j + 0u] * Delta[static_cast<std::size_t>(j + 0u) * hv + iv],
                                        k_ptrs[j + 1u], w_end[j + 1u] * Delta[static_cast<std::size_t>(j + 1u) * hv + iv],
                                        k_ptrs[j + 2u], w_end[j + 2u] * Delta[static_cast<std::size_t>(j + 2u) * hv + iv],
                                        k_ptrs[j + 3u], w_end[j + 3u] * Delta[static_cast<std::size_t>(j + 3u) * hv + iv],
                                        hk, simd_tier);
                    }
                    for (; j < C; ++j) {
                        gdn_axpy_f32(s_row, k_ptrs[j], w_end[j] * Delta[static_cast<std::size_t>(j) * hv + iv], hk, simd_tier);
                    }
                }
            }
        }
    });
}

} // namespace

void gdn_step_sequential_f32(GdnLayerState& st, const GdnStepInputs& in, float* out) noexcept {
    gdn_sequential_impl(st.conv_state.data(), st.ssm_state.data(),
                        st.conv_dim, st.conv_kernel, st.n_k_heads, st.n_v_heads,
                        st.head_k_dim, st.head_v_dim, in, out,
                        st.scratch_q, st.scratch_k, st.scratch_conv, default_gdn_pool());
}

void gdn_prefill_chunked_f32(GdnLayerState& st, const GdnStepInputs& in, float* out,
                             uint32_t chunk_size) noexcept {
    if (in.householder_count > 1u || in.gate_before_norm || in.decay_min < 0.0f || in.channel_wise_decay) {
        gdn_step_sequential_f32(st, in, out);
        return;
    }
    gdn_chunked_impl(st.conv_state.data(), st.ssm_state.data(),
                     st.conv_dim, st.conv_kernel, st.n_k_heads, st.n_v_heads,
                     st.head_k_dim, st.head_v_dim, in, out, chunk_size, default_gdn_pool());
}

void gdn_step_f32(GdnLayerState& st, const GdnStepInputs& in, float* out) noexcept {
    // Row-tiled L1D-resident gdn_sequential_impl avoids O(C^2) chunked WY overhead and
    // keeps each 4-row S slab hot in L1D across 64 tokens, outperforming chunked WY at all T on CPU.
    gdn_step_sequential_f32(st, in, out);
}

void gdn_step_raw_f32(float* conv_state, float* ssm_state,
                      uint32_t conv_dim, uint32_t conv_kernel,
                      uint32_t n_k_heads, uint32_t n_v_heads,
                      uint32_t head_k_dim, uint32_t head_v_dim,
                      const GdnStepInputs& in, float* out,
                      ThreadPool* pool) noexcept {
    ThreadPool& tp = pool ? *pool : default_gdn_pool();
    static thread_local std::vector<float> tl_q, tl_k, tl_v;
    gdn_sequential_impl(conv_state, ssm_state, conv_dim, conv_kernel,
                        n_k_heads, n_v_heads, head_k_dim, head_v_dim, in, out,
                        tl_q, tl_k, tl_v, tp);
}

} // namespace si
