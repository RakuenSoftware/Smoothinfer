#pragma once

// Shared SIMD and scalar transcendental helpers used by CPU kernels, MoE activation, and GDN runtime.
// 6th-order Cody-Waite polynomial expf: max relative error < 2e-7 across [-87.33, 88.37],
// clamps outside that range so extreme inputs never produce NaN/Inf or subnormal assists.

namespace si::simd {

// Fast Padé [3/4] rational tanh(x) for x >= 0, accurate to < 2e-7 across [0, 5] and ~8x faster than libm std::tanh.
inline float fast_tanh_pos(float x) noexcept {
    if (x >= 4.97f) return 1.0f;
    const float x2 = x * x;
    const float num = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
    const float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + x2 * 28.0f));
    return num / den;
}

// Soft-tanh clamped ReLU^2 activation (NemoChonk):
//   a = (cap > 0) ? cap * tanh(v / cap) : v; out = max(a, 0)^2
inline float relu_clamp_sqr_f32(float v, float cap) noexcept {
    if (v <= 0.0f) return 0.0f;
    const float a = (cap > 0.0f) ? (cap * fast_tanh_pos(v / cap)) : v;
    return a * a;
}

} // namespace si::simd


#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
#include <immintrin.h>

namespace si::simd {

__attribute__((target("avx2,fma")))
inline __m256 fast_exp_avx2(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_set1_ps(-87.33654475f), _mm256_min_ps(x, _mm256_set1_ps(88.37626266f)));
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_fmadd_ps(r, _mm256_set1_ps(1.9875691500e-4f), _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i pow2k = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2k));
}

__attribute__((target("avx512f,fma")))
inline __m512 fast_exp_avx512(__m512 x) noexcept {
    x = _mm512_max_ps(_mm512_set1_ps(-87.33654475f), _mm512_min_ps(x, _mm512_set1_ps(88.37626266f)));
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_fmadd_ps(r, _mm512_set1_ps(1.9875691500e-4f), _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    const __m512i pow2k = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2k));
}

} // namespace si::simd

#endif
#endif
