#pragma once

#include "smoothinfer/quant.h"

#include <array>
#include <bit>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SI_QUANT_X86_64 1
#else
#define SI_QUANT_X86_64 0
#endif

#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__)) &&     ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12) || (defined(__clang__) && __clang_major__ >= 12))
#define SI_HAS_AVXVNNI_TARGET 1
#else
#define SI_HAS_AVXVNNI_TARGET 0
#endif

namespace si::detail {

// GGML MXFP4 doubled integer E2M1 codebook (paired with e8m0_to_f32_half).
inline constexpr int8_t kValuesMxfp4[16] = {
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

inline float e8m0_to_f32_half(uint8_t e) noexcept {
    if (e == 0xFFu) return 0.0f;
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    return std::bit_cast<float>(bits);
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
inline bool quant_has_avx2_fma_f16c() noexcept {
    static const bool ok = (__builtin_cpu_init(),
                            __builtin_cpu_supports("avx2") != 0 &&
                            __builtin_cpu_supports("fma") != 0 &&
                            __builtin_cpu_supports("f16c") != 0);
    return ok;
}

inline bool quant_has_avx512_vnni() noexcept {
    static const bool ok = (__builtin_cpu_init(),
                            __builtin_cpu_supports("avx512f") != 0 &&
                            __builtin_cpu_supports("avx512bw") != 0 &&
                            __builtin_cpu_supports("avx512vl") != 0 &&
                            __builtin_cpu_supports("avx512vnni") != 0 &&
                            __builtin_cpu_supports("fma") != 0);
    return ok;
}

inline bool quant_has_avx_vnni() noexcept {
#if SI_HAS_AVXVNNI_TARGET
    static const bool ok = (__builtin_cpu_init(),
                            __builtin_cpu_supports("avx2") != 0 &&
                            __builtin_cpu_supports("avxvnni") != 0 &&
                            __builtin_cpu_supports("fma") != 0 &&
                            __builtin_cpu_supports("f16c") != 0);
    return ok;
#else
    return false;
#endif
}
#endif

inline const std::array<float, 128>& fp8_e4m3_pos_half_lut() noexcept {
    static const std::array<float, 128> kLut = []() {
        std::array<float, 128> t{};
        for (uint32_t i = 0u; i < 128u; ++i) {
            t[i] = 0.5f * fp8_e4m3_to_f32(static_cast<uint8_t>(i));
        }
        return t;
    }();
    return kLut;
}

#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
inline int32_t hsum4_i32_avx2(__m128i v) noexcept {
    __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2")))
inline int32_t hsum8_i32_avx2(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    return hsum4_i32_avx2(_mm_add_epi32(lo, hi));
}

__attribute__((target("avx2,f16c")))
inline __m128 cvt_f16x4_f16c(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) noexcept {
    const __m128i hv = _mm_setr_epi16(
        static_cast<int16_t>(h0), static_cast<int16_t>(h1),
        static_cast<int16_t>(h2), static_cast<int16_t>(h3), 0, 0, 0, 0);
    return _mm_cvtph_ps(hv);
}

__attribute__((target("avx2,fma,f16c")))
inline float hsum256_ps_avx2(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#endif

} // namespace si::detail
