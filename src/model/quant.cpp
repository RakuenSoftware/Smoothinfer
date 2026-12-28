#include "smoothinfer/quant.h"
#include "smoothinfer/ggml_decode.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SI_QUANT_X86_64 1
#else
#define SI_QUANT_X86_64 0
#endif

namespace si {

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            float v = static_cast<float>(frac) * (1.0f / 16777216.0f);  // 2^-24
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return std::bit_cast<float>(bits);
}

uint16_t f32_to_f16(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t frac = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t mant = frac | 0x00800000u;
        const uint32_t lsb = (mant >> shift) & 1u;
        const uint32_t round_bias = (1u << (shift - 1u)) - 1u + lsb;
        return static_cast<uint16_t>(sign | ((mant + round_bias) >> shift));
    }
    if (exp >= 31) {
        if ((bits & 0x7F800000u) == 0x7F800000u && frac != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u | (frac >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const uint32_t lsb = (frac >> 13) & 1u;
    const uint32_t rounded = (static_cast<uint32_t>(exp) << 10) + ((frac + 0x00000FFFu + lsb) >> 13);
    return static_cast<uint16_t>(sign | (rounded >= 0x7C00u ? 0x7C00u : rounded));
}

float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(bits);
}

uint16_t f32_to_bf16(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounded = bits + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

float fp8_e4m3_to_f32(uint8_t v) noexcept {
    const bool neg = (v & 0x80u) != 0;
    const uint32_t exp = (v >> 3) & 0x0Fu;
    const uint32_t mant = v & 0x07u;
    if (exp == 15 && mant == 7) return std::numeric_limits<float>::quiet_NaN();
    float val = 0.0f;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(mant), -9);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return neg ? -val : val;
}

uint8_t f32_to_fp8_e4m3(float f) noexcept {
    if (std::isnan(f)) return 0x7Fu;
    const uint8_t sign = std::signbit(f) ? 0x80u : 0x00u;
    float ax = std::fabs(f);
    if (ax == 0.0f) return sign;
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    int exp_unb = 0;
    float m = std::frexp(ax, &exp_unb);
    int e = exp_unb - 1 + 7;
    if (e <= 0) {
        const int mant = std::clamp(static_cast<int>(std::lround(std::ldexp(ax, 9))), 0, 7);
        return static_cast<uint8_t>(sign | mant);
    }
    int mant = static_cast<int>(std::lround((m * 2.0f - 1.0f) * 8.0f));
    if (mant >= 8) {
        mant = 0;
        ++e;
    }
    if (e >= 15 && mant >= 7) {
        e = 15;
        mant = 6;
    }
    return static_cast<uint8_t>(sign | ((e & 0x0F) << 3) | (mant & 0x07));
}

namespace {

constexpr float kFp4E2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// GGML MXFP4 doubled integer E2M1 codebook (paired with ggml_e8m0_to_fp32_half).
constexpr int8_t kValuesMxfp4[16] = {
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

inline float e8m0_to_f32_half(uint8_t e) noexcept {
    if (e == 0xFFu) return 0.0f;
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    return std::bit_cast<float>(bits);
}

inline float e8m0_to_f32(uint8_t e) noexcept {
    return 2.0f * e8m0_to_f32_half(e);
}

inline uint8_t nearest_fp4_e2m1(float v) noexcept {
    uint8_t best = 0;
    float best_d = 1e30f;
    for (uint8_t i = 0; i < 16; ++i) {
        const float d = std::fabs(v - kFp4E2M1[i]);
        if (d < best_d) {
            best_d = d;
            best = i;
        }
    }
    return best;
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

} // namespace


#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
namespace {

bool quant_has_avx512_deq() noexcept {
    static const bool supported = (__builtin_cpu_init(),
                                   __builtin_cpu_supports("avx512f") != 0 &&
                                   __builtin_cpu_supports("avx512bw") != 0 &&
                                   __builtin_cpu_supports("avx512vl") != 0 &&
                                   __builtin_cpu_supports("f16c") != 0);
    return supported;
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
void dequantize_q8_0_avx512(const BlockQ8_0* blks, float* dst, uint32_t nb) noexcept {
    for (uint32_t b = 0; b < nb; ++b) {
        const __m512 vd = _mm512_set1_ps(_cvtsh_ss(blks[b].d));
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs + 16));
        _mm512_storeu_ps(dst + b * 32,      _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), vd));
        _mm512_storeu_ps(dst + b * 32 + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), vd));
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
void dequantize_q4_k_avx512(const BlockQ4_K* blks, float* dst, uint32_t nb) noexcept {
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const float dmin = _cvtsh_ss(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        float* out = dst + b * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
            get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
            const __m512 vd1 = _mm512_set1_ps(d * sc1);
            const __m512 vm1 = _mm512_set1_ps(dmin * m1);
            const __m512 vd2 = _mm512_set1_ps(d * sc2);
            const __m512 vm2 = _mm512_set1_ps(dmin * m2);

            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16));
            const __m512 lo0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(v0, m_lo)));
            const __m512 lo1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(v1, m_lo)));
            const __m512 hi0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(v0, 4), m_lo)));
            const __m512 hi1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(v1, 4), m_lo)));

            _mm512_storeu_ps(out + j +  0, _mm512_fmsub_ps(vd1, lo0, vm1));
            _mm512_storeu_ps(out + j + 16, _mm512_fmsub_ps(vd1, lo1, vm1));
            _mm512_storeu_ps(out + j + 32, _mm512_fmsub_ps(vd2, hi0, vm2));
            _mm512_storeu_ps(out + j + 48, _mm512_fmsub_ps(vd2, hi1, vm2));
            q += 32;
            is += 2;
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
void dequantize_q6_k_avx512(const BlockQ6_K* blks, float* dst, uint32_t nb) noexcept {
    const __m128i m_lo4 = _mm_set1_epi8(0x0F);
    const __m128i m_hi2 = _mm_set1_epi8(0x03);
    const __m512i v32   = _mm512_set1_epi32(32);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const uint8_t* ql = blks[b].ql;
        const uint8_t* qh = blks[b].qh;
        const int8_t* sc = blks[b].scales;
        float* out = dst + b * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int is = 0; is < 2; ++is) {
                const int l = is * 16;
                const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l));
                const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l + 32));
                const __m128i qhv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + l));

                const __m128i q1 = _mm_or_si128(_mm_and_si128(ql0, m_lo4),
                                                _mm_slli_epi16(_mm_and_si128(qhv, m_hi2), 4));
                const __m128i q2 = _mm_or_si128(_mm_and_si128(ql1, m_lo4),
                                                _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), m_hi2), 4));
                const __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m_lo4),
                                                _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), m_hi2), 4));
                const __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m_lo4),
                                                _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), m_hi2), 4));

                const __m512 f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q1), v32));
                const __m512 f2 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q2), v32));
                const __m512 f3 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q3), v32));
                const __m512 f4 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q4), v32));

                _mm512_storeu_ps(out + n + l +  0, _mm512_mul_ps(f1, _mm512_set1_ps(d * sc[is + 0])));
                _mm512_storeu_ps(out + n + l + 32, _mm512_mul_ps(f2, _mm512_set1_ps(d * sc[is + 2])));
                _mm512_storeu_ps(out + n + l + 64, _mm512_mul_ps(f3, _mm512_set1_ps(d * sc[is + 4])));
                _mm512_storeu_ps(out + n + l + 96, _mm512_mul_ps(f4, _mm512_set1_ps(d * sc[is + 6])));
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}


inline bool quant_has_avx2_fma_f16c() noexcept {
    static const bool ok = (__builtin_cpu_init(),
                            __builtin_cpu_supports("avx2") != 0 &&
                            __builtin_cpu_supports("fma") != 0 &&
                            __builtin_cpu_supports("f16c") != 0);
    return ok;
}

bool quant_has_avx512_vnni() noexcept {
    static const bool ok = (__builtin_cpu_init(),
                            __builtin_cpu_supports("avx512f") != 0 &&
                            __builtin_cpu_supports("avx512bw") != 0 &&
                            __builtin_cpu_supports("avx512vl") != 0 &&
                            __builtin_cpu_supports("avx512vnni") != 0 &&
                            __builtin_cpu_supports("fma") != 0);
    return ok;
}

#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12) || (defined(__clang__) && __clang_major__ >= 12)
#define SI_HAS_AVXVNNI_TARGET 1
bool quant_has_avx_vnni() noexcept {
    static const bool ok = (__builtin_cpu_init(),
                            __builtin_cpu_supports("avx2") != 0 &&
                            __builtin_cpu_supports("avxvnni") != 0 &&
                            __builtin_cpu_supports("fma") != 0 &&
                            __builtin_cpu_supports("f16c") != 0);
    return ok;
}
#else
#define SI_HAS_AVXVNNI_TARGET 0
inline bool quant_has_avx_vnni() noexcept { return false; }
#endif

__attribute__((target("avx2,fma,f16c")))
inline __m256 fp8_e4m3_to_f32_avx2(__m128i bytes8) noexcept {
    const __m256i u = _mm256_cvtepu8_epi32(bytes8);
    const __m256i sign = _mm256_slli_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x80)), 24);
    const __m256i mag  = _mm256_and_si256(u, _mm256_set1_epi32(0x7F));
    const __m256i norm_bits = _mm256_or_si256(sign, _mm256_add_epi32(_mm256_slli_epi32(mag, 20), _mm256_set1_epi32(120 << 23)));
    const __m256 sub_f = _mm256_or_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(mag), _mm256_set1_ps(1.0f / 512.0f)),
                                      _mm256_castsi256_ps(sign));
    const __m256i is_norm = _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(7));
    const __m256i is_nan  = _mm256_cmpeq_epi32(mag, _mm256_set1_epi32(0x7F));
    const __m256 res = _mm256_blendv_ps(sub_f, _mm256_castsi256_ps(norm_bits), _mm256_castsi256_ps(is_norm));
    return _mm256_andnot_ps(_mm256_castsi256_ps(is_nan), res);
}

__attribute__((target("avx2,fma,f16c")))
void dequantize_mxfp8_planar_avx2(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0,
                                  float* dst, uint32_t k) noexcept {
    const uint32_t nb = k >> 5u;
    for (uint32_t b = 0u; b < nb; ++b) {
        const __m256 vsc = _mm256_set1_ps(ue8m0_to_f32(scales_ue8m0[b]));
        const uint8_t* qs = weights_e4m3 + static_cast<std::size_t>(b) * 32u;
        float* out = dst + static_cast<std::size_t>(b) * 32u;
        _mm256_storeu_ps(out +  0, _mm256_mul_ps(fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  0))), vsc));
        _mm256_storeu_ps(out +  8, _mm256_mul_ps(fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs +  8))), vsc));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16))), vsc));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24))), vsc));
    }
}

__attribute__((target("avx2,fma,f16c")))
void dequantize_f16_avx2(const uint16_t* src, float* dst, uint32_t k) noexcept {
    uint32_t i = 0;
    for (; i + 8 <= k; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
    }
    for (; i < k; ++i) dst[i] = f16_to_f32(src[i]);
}

__attribute__((target("avx2,fma,f16c")))
void dequantize_bf16_avx2(const uint16_t* src, float* dst, uint32_t k) noexcept {
    uint32_t i = 0;
    for (; i + 8 <= k; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16)));
    }
    for (; i < k; ++i) dst[i] = bf16_to_f32(src[i]);
}

__attribute__((target("avx2,fma,f16c")))
void dequantize_q8_0_avx2(const BlockQ8_0* blks, float* dst, uint32_t nb) noexcept {
    for (uint32_t b = 0; b < nb; ++b) {
        const __m256 vd = _mm256_set1_ps(_cvtsh_ss(blks[b].d));
        const __m128i lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs + 16));
        float* out = dst + b * 32;
        _mm256_storeu_ps(out +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)), vd));
        _mm256_storeu_ps(out +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))), vd));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)), vd));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))), vd));
    }
}

__attribute__((target("avx2,fma,f16c")))
void dequantize_q4_k_avx2(const BlockQ4_K* blks, float* dst, uint32_t nb) noexcept {
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const float dmin = _cvtsh_ss(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        float* out = dst + b * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
            get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
            const __m256 vd1 = _mm256_set1_ps(d * sc1), vm1 = _mm256_set1_ps(-dmin * m1);
            const __m256 vd2 = _mm256_set1_ps(d * sc2), vm2 = _mm256_set1_ps(-dmin * m2);
            for (int half = 0; half < 2; ++half) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + half * 16));
                const __m128i qlo = _mm_and_si128(raw, m_lo);
                const __m128i qhi = _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo);
                _mm256_storeu_ps(out + j + half * 16 +  0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qlo)), vd1, vm1));
                _mm256_storeu_ps(out + j + half * 16 +  8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(qlo, 8))), vd1, vm1));
                _mm256_storeu_ps(out + j + half * 16 + 32, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qhi)), vd2, vm2));
                _mm256_storeu_ps(out + j + half * 16 + 40, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(qhi, 8))), vd2, vm2));
            }
            q += 32;
            is += 2;
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
void dequantize_q5_k_avx2(const BlockQ5_K* blks, float* dst, uint32_t nb) noexcept {
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const __m128i v16  = _mm_set1_epi8(16);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const float dmin = _cvtsh_ss(blks[b].dmin);
        const uint8_t* ql = blks[b].qs;
        const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qh));
        const __m128i qh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qh + 16));
        float* out = dst + static_cast<std::size_t>(b) * 256u;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
            get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
            const __m256 vd1 = _mm256_set1_ps(d * sc1), vm1 = _mm256_set1_ps(-dmin * m1);
            const __m256 vd2 = _mm256_set1_ps(d * sc2), vm2 = _mm256_set1_ps(-dmin * m2);
            const __m128i vu1 = _mm_set1_epi8(static_cast<char>(1u << is));
            const __m128i vu2 = _mm_set1_epi8(static_cast<char>(1u << (is + 1)));
            const __m128i qhs[2] = {qh0, qh1};
            for (int half = 0; half < 2; ++half) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + half * 16));
                const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhs[half], vu1), vu1), v16);
                const __m128i h2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhs[half], vu2), vu2), v16);
                const __m128i qlo = _mm_or_si128(_mm_and_si128(raw, m_lo), h1);
                const __m128i qhi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), m_lo), h2);
                _mm256_storeu_ps(out + j + half * 16 +  0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qlo)), vd1, vm1));
                _mm256_storeu_ps(out + j + half * 16 +  8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(qlo, 8))), vd1, vm1));
                _mm256_storeu_ps(out + j + half * 16 + 32, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qhi)), vd2, vm2));
                _mm256_storeu_ps(out + j + half * 16 + 40, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(qhi, 8))), vd2, vm2));
            }
            ql += 32;
            is += 2;
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
void dequantize_q6_k_avx2(const BlockQ6_K* blks, float* dst, uint32_t nb) noexcept {
    const __m128i m_lo4 = _mm_set1_epi8(0x0F);
    const __m128i m_hi2 = _mm_set1_epi8(0x03);
    const __m256i v32   = _mm256_set1_epi32(32);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const uint8_t* ql = blks[b].ql;
        const uint8_t* qh = blks[b].qh;
        const int8_t* sc = blks[b].scales;
        float* out = dst + b * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int is = 0; is < 2; ++is) {
                const int l = is * 16;
                const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l));
                const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l + 32));
                const __m128i qhv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + l));
                const __m128i q1 = _mm_or_si128(_mm_and_si128(ql0, m_lo4), _mm_slli_epi16(_mm_and_si128(qhv, m_hi2), 4));
                const __m128i q2 = _mm_or_si128(_mm_and_si128(ql1, m_lo4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), m_hi2), 4));
                const __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m_lo4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), m_hi2), 4));
                const __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m_lo4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), m_hi2), 4));
#define SI_Q6K_ST16(qv, o, scf) do { \
                    const __m256 _vs = _mm256_set1_ps(scf); \
                    _mm256_storeu_ps((o) + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(qv), v32)), _vs)); \
                    _mm256_storeu_ps((o) + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128((qv), 8)), v32)), _vs)); \
                } while (0)
                SI_Q6K_ST16(q1, out + n + l +  0, d * sc[is + 0]);
                SI_Q6K_ST16(q2, out + n + l + 32, d * sc[is + 2]);
                SI_Q6K_ST16(q3, out + n + l + 64, d * sc[is + 4]);
                SI_Q6K_ST16(q4, out + n + l + 96, d * sc[is + 6]);
#undef SI_Q6K_ST16
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
void dequantize_mxfp8_slice_avx2(const uint8_t* w, const uint8_t* sc, float* dst, uint32_t nb) noexcept {
    for (uint32_t b = 0; b < nb; ++b) {
        const __m256 vd = _mm256_set1_ps(2.0f * e8m0_to_f32_half(sc[b]));
        const uint8_t* wb = w + b * 32u;
        float* out = dst + b * 32u;
        _mm256_storeu_ps(out +  0, _mm256_mul_ps(fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb +  0))), vd));
        _mm256_storeu_ps(out +  8, _mm256_mul_ps(fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb +  8))), vd));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb + 16))), vd));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb + 24))), vd));
    }
}

__attribute__((target("avx2,fma,f16c")))
void dequantize_nvfp4_split_slice_avx2(const uint8_t* nibs, const uint8_t* sc, float* dst, uint32_t nb) noexcept {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < nb; ++b) {
        const __m256 vd = _mm256_set1_ps(0.5f * fp8_e4m3_to_f32(sc[b]));
        const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(nibs + b * 8u));
        const __m128i lo8 = _mm_and_si128(raw8, m_lo);
        const __m128i hi8 = _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo);
        const __m128i v16 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo8, hi8));
        float* out = dst + b * 16u;
        _mm256_storeu_ps(out + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16)), vd));
        _mm256_storeu_ps(out + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8))), vd));
    }
}

__attribute__((target("avx2,fma,f16c")))
void dequantize_nvfp4_avx2(const BlockNVFP4* blks, float* dst, uint32_t nb) noexcept {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d_blk = 0.5f * blks[b].d;
        float* out = dst + b * 64u;
        for (int sb = 0; sb < 4; ++sb) {
            const __m256 vd = _mm256_set1_ps(d_blk * fp8_e4m3_to_f32(blks[b].sc[sb] & 0x7Fu));
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blks[b].qs + sb * 8));
            const __m128i lo8 = _mm_and_si128(raw8, m_lo);
            const __m128i hi8 = _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo);
            const __m128i v16 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo8, hi8));
            _mm256_storeu_ps(out + sb * 16 + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16)), vd));
            _mm256_storeu_ps(out + sb * 16 + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8))), vd));
        }
    }
}


__attribute__((target("avx2,fma,f16c")))
inline float hsum256_ps_top(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma,f16c")))
float vec_dot_mxfp8_1r_avx2(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
    const auto* w = static_cast<const uint8_t*>(b_row);
    const uint8_t* sc = w + k;
    __m256 total = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const __m256 vd = _mm256_set1_ps(2.0f * e8m0_to_f32_half(sc[b]));
        const uint8_t* wb = w + (b << 5);
        const float* ab = a + (b << 5);
        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(ab + 0), fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb + 0))));
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(ab +  8), fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb +  8))), acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 16), fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb + 16))), acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 24), fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb + 24))), acc);
        total = _mm256_fmadd_ps(acc, vd, total);
    }
    return hsum256_ps_top(total);
}

__attribute__((target("avx2,fma")))
void dequantize_mxfp4_avx2(const BlockMXFP4* blks, float* dst, uint32_t nb) noexcept {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < nb; ++b) {
        const __m256 vd = _mm256_set1_ps(e8m0_to_f32_half(blks[b].e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m128i vlo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m_lo));
        const __m128i vhi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo));
        float* out = dst + static_cast<std::size_t>(b) * 32u;
        _mm256_storeu_ps(out +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vlo)), vd));
        _mm256_storeu_ps(out +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vlo, 8))), vd));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vhi)), vd));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vhi, 8))), vd));
    }
}

} // namespace

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
void dequantize_nvfp4_avx512(const BlockNVFP4* blks, float* dst, uint32_t nb) noexcept {
    const __m512 lut = _mm512_loadu_ps(kFp4E2M1);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const __m128i shuf_even = _mm_setr_epi8(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d_blk = blks[b].d;
        float* out = dst + static_cast<std::size_t>(b) * 64u;
        for (int sb = 0; sb < 4; ++sb) {
            const float eff = d_blk * fp8_e4m3_to_f32(blks[b].sc[sb] & 0x7Fu);
            const __m512 veff = _mm512_set1_ps(eff);
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blks[b].qs + sb * 8));
            const __m128i lo = _mm_and_si128(raw8, m_lo);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo);
            // Interleave lo[j] and hi[j] -> [lo0, hi0, lo1, hi1, ..., lo7, hi7]
            const __m128i interleaved = _mm_unpacklo_epi8(lo, hi);
            const __m512i idx16 = _mm512_cvtepu8_epi32(interleaved);
            const __m512 vals = _mm512_permutexvar_ps(idx16, lut);
            _mm512_storeu_ps(out + sb * 16, _mm512_mul_ps(vals, veff));
        }
    }
    (void)shuf_even;
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
void dequantize_mxfp4_avx512(const BlockMXFP4* blks, float* dst, uint32_t nb) noexcept {
    alignas(64) static constexpr float kMxfp4F32[16] = {
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
    };
    const __m512 lut = _mm512_loadu_ps(kMxfp4F32);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < nb; ++b) {
        const __m512 vd = _mm512_set1_ps(e8m0_to_f32_half(blks[b].e));
        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m512i lo16 = _mm512_cvtepu8_epi32(_mm_and_si128(raw16, m_lo));
        const __m512i hi16 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw16, 4), m_lo));
        float* out = dst + static_cast<std::size_t>(b) * 32u;
        _mm512_storeu_ps(out + 0,  _mm512_mul_ps(_mm512_permutexvar_ps(lo16, lut), vd));
        _mm512_storeu_ps(out + 16, _mm512_mul_ps(_mm512_permutexvar_ps(hi16, lut), vd));
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
void dequantize_q5_k_avx512(const BlockQ5_K* blks, float* dst, uint32_t nb) noexcept {
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = f16_to_f32(blks[b].d);
        const float dmin = f16_to_f32(blks[b].dmin);
        const uint8_t* ql = blks[b].qs;
        const uint8_t* qh = blks[b].qh;
        float* out = dst + static_cast<std::size_t>(b) * 256u;
        const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh));
        const __m128i qh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + 16));
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
            get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
            const __m512 vd1 = _mm512_set1_ps(d * sc1), vm1 = _mm512_set1_ps(-dmin * m1);
            const __m512 vd2 = _mm512_set1_ps(d * sc2), vm2 = _mm512_set1_ps(-dmin * m2);
            const uint8_t u1 = static_cast<uint8_t>(1u << (is));
            const uint8_t u2 = static_cast<uint8_t>(1u << (is + 1));
            const __m128i vu1 = _mm_set1_epi8(static_cast<char>(u1));
            const __m128i vu2 = _mm_set1_epi8(static_cast<char>(u2));
            const __m128i v16 = _mm_set1_epi8(16);

            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 16));
            const __m128i h0_1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu1), vu1), v16);
            const __m128i h1_1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu1), vu1), v16);
            const __m128i h0_2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu2), vu2), v16);
            const __m128i h1_2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu2), vu2), v16);

            const __m512i q0_lo = _mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(b0, m_lo), h0_1));
            const __m512i q1_lo = _mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(b1, m_lo), h1_1));
            const __m512i q0_hi = _mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(b0, 4), m_lo), h0_2));
            const __m512i q1_hi = _mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(b1, 4), m_lo), h1_2));

            _mm512_storeu_ps(out + j +  0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(q0_lo), vd1, vm1));
            _mm512_storeu_ps(out + j + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(q1_lo), vd1, vm1));
            _mm512_storeu_ps(out + j + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(q0_hi), vd2, vm2));
            _mm512_storeu_ps(out + j + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(q1_hi), vd2, vm2));
            ql += 32;
            is += 2;
        }
    }
}

#endif

bool dequantize_row(DType dt, const void* src, float* dst, uint32_t k) noexcept {
    switch (dt) {
        case DType::F32:
            std::memcpy(dst, src, static_cast<std::size_t>(k) * sizeof(float));
            return true;

        case DType::F16: {
            const auto* p = static_cast<const uint16_t*>(src);
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (quant_has_avx2_fma_f16c()) { dequantize_f16_avx2(p, dst, k); return true; }
#endif
            for (uint32_t i = 0; i < k; ++i) dst[i] = f16_to_f32(p[i]);
            return true;
        }

        case DType::BF16: {
            const auto* p = static_cast<const uint16_t*>(src);
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (quant_has_avx2_fma_f16c()) { dequantize_bf16_avx2(p, dst, k); return true; }
#endif
            for (uint32_t i = 0; i < k; ++i) dst[i] = bf16_to_f32(p[i]);
            return true;
        }

        case DType::Q4_0: {
            const uint32_t nb = k / 32;
            const auto* blks = static_cast<const BlockQ4_0*>(src);
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                float* out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t v = blks[b].qs[j];
                    out[j]      = static_cast<float>(static_cast<int>(v & 0x0Fu) - 8) * d;
                    out[j + 16] = static_cast<float>(static_cast<int>(v >> 4) - 8) * d;
                }
            }
            return true;
        }

        case DType::Q8_0: {
            const uint32_t nb = k / 32;
            const auto* blks = static_cast<const BlockQ8_0*>(src);
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (quant_has_avx512_deq()) { dequantize_q8_0_avx512(blks, dst, nb); return true; }
            if (quant_has_avx2_fma_f16c()) { dequantize_q8_0_avx2(blks, dst, nb); return true; }
#endif
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                float* out = dst + b * 32;
                for (int j = 0; j < 32; ++j) {
                    out[j] = static_cast<float>(blks[b].qs[j]) * d;
                }
            }
            return true;
        }

        case DType::Q4_K: {
            const uint32_t nb = k / 256;
            const auto* blks = static_cast<const BlockQ4_K*>(src);
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (quant_has_avx512_deq()) { dequantize_q4_k_avx512(blks, dst, nb); return true; }
            if (quant_has_avx2_fma_f16c()) { dequantize_q4_k_avx2(blks, dst, nb); return true; }
#endif
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const float dmin = f16_to_f32(blks[b].dmin);
                const uint8_t* q = blks[b].qs;
                float* out = dst + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
                    get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        out[j + l]      = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
                        out[j + l + 32] = d2 * static_cast<float>(q[l] >> 4) - min2;
                    }
                    q += 32;
                    is += 2;
                }
            }
            return true;
        }

        case DType::Q5_K: {
            const uint32_t nb = k / 256;
            const auto* blks = static_cast<const BlockQ5_K*>(src);
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (quant_has_avx512_deq()) { dequantize_q5_k_avx512(blks, dst, nb); return true; }
            if (quant_has_avx2_fma_f16c()) { dequantize_q5_k_avx2(blks, dst, nb); return true; }
#endif
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const float dmin = f16_to_f32(blks[b].dmin);
                const uint8_t* ql = blks[b].qs;
                const uint8_t* qh = blks[b].qh;
                float* out = dst + b * 256;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
                    get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        out[j + l]      = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u)) - min1;
                        out[j + l + 32] = d2 * static_cast<float>((ql[l] >> 4)   + ((qh[l] & u2) ? 16u : 0u)) - min2;
                    }
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return true;
        }

        case DType::FP8_E4M3: {
            const auto* p = static_cast<const uint8_t*>(src);
            for (uint32_t i = 0; i < k; ++i) dst[i] = fp8_e4m3_to_f32(p[i]);
            return true;
        }

        case DType::I8: {
            const auto* p = static_cast<const int8_t*>(src);
            for (uint32_t i = 0; i < k; ++i) dst[i] = static_cast<float>(p[i]);
            return true;
        }

        case DType::MXFP4: {
            const uint32_t nb = k / 32;
            const auto* blks = static_cast<const BlockMXFP4*>(src);
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (quant_has_avx512_deq()) { dequantize_mxfp4_avx512(blks, dst, nb); return true; }
            if (quant_has_avx2_fma_f16c()) { dequantize_mxfp4_avx2(blks, dst, nb); return true; }
#endif
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = e8m0_to_f32_half(blks[b].e);
                float* out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t pk = blks[b].qs[j];
                    out[j]      = static_cast<float>(kValuesMxfp4[pk & 0x0Fu]) * d;
                    out[j + 16] = static_cast<float>(kValuesMxfp4[pk >> 4])    * d;
                }
            }
            return true;
        }

        case DType::MXFP8: {
            // Per-row split layout: [uint8_t fp8[k] | uint8_t e8m0[k/32]]
            const uint32_t nb = k / 32u;
            const auto* w = static_cast<const uint8_t*>(src);
            const uint8_t* sc = w + k;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (quant_has_avx2_fma_f16c()) { dequantize_mxfp8_slice_avx2(w, sc, dst, nb); return true; }
#endif
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = (sc[b] == 0xFFu) ? 0.0f : (2.0f * e8m0_to_f32_half(sc[b]));
                const uint8_t* wb = w + b * 32u;
                float* out = dst + b * 32u;
                for (uint32_t j = 0; j < 32u; ++j) {
                    out[j] = fp8_e4m3_to_f32(wb[j]) * d;
                }
            }
            return true;
        }

        case DType::NVFP4_SPLIT: {
            // Per-row split layout: [uint8_t packed_e2m1[k/2] | uint8_t fp8_scale[k/16]]
            static constexpr float kE2m1[16] = {
                 0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            const uint32_t nb = k / 16u;
            const auto* nibs = static_cast<const uint8_t*>(src);
            const uint8_t* sc = nibs + (k >> 1u);
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (quant_has_avx2_fma_f16c()) { dequantize_nvfp4_split_slice_avx2(nibs, sc, dst, nb); return true; }
#endif
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = fp8_e4m3_to_f32(sc[b]);
                const uint8_t* wb = nibs + b * 8u;
                float* out = dst + b * 16u;
                for (uint32_t j = 0; j < 8u; ++j) {
                    const uint8_t v = wb[j];
                    out[2u * j]      = kE2m1[v & 0x0Fu] * d;
                    out[2u * j + 1u] = kE2m1[v >> 4u] * d;
                }
            }
            return true;
        }

        case DType::NVFP4: {
            const uint32_t nb = k / 64;
            const auto* blks = static_cast<const BlockNVFP4*>(src);
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (quant_has_avx512_deq()) { dequantize_nvfp4_avx512(blks, dst, nb); return true; }
            if (quant_has_avx2_fma_f16c()) { dequantize_nvfp4_avx2(blks, dst, nb); return true; }
#endif
            for (uint32_t b = 0; b < nb; ++b) {
                const float d_blk = blks[b].d;
                float* out = dst + b * 64;
                for (int sb = 0; sb < 4; ++sb) {
                    const float eff = d_blk * fp8_e4m3_to_f32(blks[b].sc[sb] & 0x7Fu);
                    const uint8_t* qp = blks[b].qs + sb * 8;
                    float* o = out + sb * 16;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t pk = qp[j];
                        o[2 * j + 0] = kFp4E2M1[pk & 0x0Fu] * eff;
                        o[2 * j + 1] = kFp4E2M1[pk >> 4]    * eff;
                    }
                }
            }
            return true;
        }

        case DType::Q6_K: {
            const uint32_t nb = k / 256;
            const auto* blks = static_cast<const BlockQ6_K*>(src);
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (quant_has_avx512_deq()) { dequantize_q6_k_avx512(blks, dst, nb); return true; }
            if (quant_has_avx2_fma_f16c()) { dequantize_q6_k_avx2(blks, dst, nb); return true; }
#endif
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const uint8_t* ql = blks[b].ql;
                const uint8_t* qh = blks[b].qh;
                const int8_t* sc = blks[b].scales;
                float* out = dst + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>(((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                        const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                        const int8_t q3 = static_cast<int8_t>(((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32);
                        const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32);
                        out[n + l + 0]  = d * sc[is + 0] * q1;
                        out[n + l + 32] = d * sc[is + 2] * q2;
                        out[n + l + 64] = d * sc[is + 4] * q3;
                        out[n + l + 96] = d * sc[is + 6] * q4;
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return true;
        }

        case DType::Q4_1:
        case DType::Q5_0:
        case DType::Q5_1:
        case DType::Q2_K:
        case DType::Q3_K:
        case DType::IQ4_NL:
        case DType::IQ4_XS:
        case DType::IQ2_XXS:
        case DType::IQ2_XS:
        case DType::IQ2_S:
        case DType::IQ3_XXS:
        case DType::IQ3_S:
        case DType::IQ1_S:
        case DType::IQ1_M: {
            const auto* row = static_cast<const uint8_t*>(src);
            const uint32_t n_units = k >> 5;
            auto run = [&](auto tag) {
                constexpr int T = decltype(tag)::value;
                for (uint32_t u = 0; u < n_units; ++u) {
                    rad_ggml_decode32<T>(row, static_cast<int>(u), dst + (u << 5));
                }
            };
            switch (dt) {
                case DType::Q4_1:    run(std::integral_constant<int, RAD_GG_Q4_1>{});    return true;
                case DType::Q5_0:    run(std::integral_constant<int, RAD_GG_Q5_0>{});    return true;
                case DType::Q5_1:    run(std::integral_constant<int, RAD_GG_Q5_1>{});    return true;
                case DType::Q2_K:    run(std::integral_constant<int, RAD_GG_Q2_K>{});    return true;
                case DType::Q3_K:    run(std::integral_constant<int, RAD_GG_Q3_K>{});    return true;
                case DType::IQ4_NL:  run(std::integral_constant<int, RAD_GG_IQ4_NL>{});  return true;
                case DType::IQ4_XS:  run(std::integral_constant<int, RAD_GG_IQ4_XS>{});  return true;
                case DType::IQ2_XXS: run(std::integral_constant<int, RAD_GG_IQ2_XXS>{}); return true;
                case DType::IQ2_XS:  run(std::integral_constant<int, RAD_GG_IQ2_XS>{});  return true;
                case DType::IQ2_S:   run(std::integral_constant<int, RAD_GG_IQ2_S>{});   return true;
                case DType::IQ3_XXS: run(std::integral_constant<int, RAD_GG_IQ3_XXS>{}); return true;
                case DType::IQ3_S:   run(std::integral_constant<int, RAD_GG_IQ3_S>{});   return true;
                case DType::IQ1_S:   run(std::integral_constant<int, RAD_GG_IQ1_S>{});   return true;
                case DType::IQ1_M:   run(std::integral_constant<int, RAD_GG_IQ1_M>{});   return true;
                default: return false;
            }
        }

        default:
            return false;
    }
}

bool dequantize_row_slice(DType dt, const void* full_row, uint32_t full_k,
                          uint32_t k0, float* dst, uint32_t kc) noexcept {
    if (dt == DType::MXFP8) {
        const auto* w = static_cast<const uint8_t*>(full_row) + k0;
        const uint8_t* sc = static_cast<const uint8_t*>(full_row) + full_k + (k0 >> 5u);
        const uint32_t nb = kc >> 5u;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
        if (quant_has_avx2_fma_f16c()) { dequantize_mxfp8_slice_avx2(w, sc, dst, nb); return true; }
#endif
        for (uint32_t b = 0; b < nb; ++b) {
            const float d = 2.0f * e8m0_to_f32_half(sc[b]);
            for (uint32_t j = 0; j < 32u; ++j) dst[b * 32u + j] = fp8_e4m3_to_f32(w[b * 32u + j]) * d;
        }
        return true;
    }
    if (dt == DType::NVFP4_SPLIT) {
        const auto* nibs = static_cast<const uint8_t*>(full_row) + (k0 >> 1u);
        const uint8_t* sc = static_cast<const uint8_t*>(full_row) + (full_k >> 1u) + (k0 >> 4u);
        const uint32_t nb = kc >> 4u;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
        if (quant_has_avx2_fma_f16c()) { dequantize_nvfp4_split_slice_avx2(nibs, sc, dst, nb); return true; }
#endif
        for (uint32_t b = 0; b < nb; ++b) {
            const float d = fp8_e4m3_to_f32(sc[b]);
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint8_t v = nibs[b * 8u + j];
                dst[b * 16u + 2u * j]      = kFp4E2M1[v & 0x0Fu] * d;
                dst[b * 16u + 2u * j + 1u] = kFp4E2M1[v >> 4u] * d;
            }
        }
        return true;
    }
    const std::size_t blk_el = dtype_block_elements(dt);
    const std::size_t blk_sz = dtype_block_bytes(dt);
    const std::size_t byte_off = (static_cast<std::size_t>(k0) / blk_el) * blk_sz;
    return dequantize_row(dt, static_cast<const uint8_t*>(full_row) + byte_off, dst, kc);
}

void quantize_row_q8_0(const float* src, void* dst, uint32_t k) noexcept {
    const uint32_t nb = k / 32;
    auto* blks = static_cast<BlockQ8_0*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        blks[b].d = f32_to_f16(d);
        for (int j = 0; j < 32; ++j) {
            const int v = static_cast<int>(std::lround(x[j] * id));
            blks[b].qs[j] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }
}

void quantize_bf16_row_to_q8_0(const uint16_t* src, void* dst, uint32_t k) noexcept {
    const uint32_t nb = k / 32u;
    auto* blks = static_cast<BlockQ8_0*>(dst);
    float tmp[32];
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint16_t* s = src + static_cast<std::size_t>(b) * 32u;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const uint32_t u = static_cast<uint32_t>(s[j]) << 16u;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(float));
            tmp[j] = f;
            const float af = std::fabs(f);
            if (af > amax) amax = af;
        }
        if (amax <= 0.0f) {
            blks[b].d = 0;
            std::memset(blks[b].qs, 0, 32);
            continue;
        }
        const float d = amax * (1.0f / 127.0f);
        const float id = 127.0f / amax;
        blks[b].d = f32_to_f16(d);
        for (int j = 0; j < 32; ++j) {
            const int v = static_cast<int>(std::lround(tmp[j] * id));
            blks[b].qs[j] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }
}

void quantize_row_q4_0(const float* src, void* dst, uint32_t k) noexcept {
    const uint32_t nb = k / 32;
    auto* blks = static_cast<BlockQ4_0*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        float maxv = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float av = std::fabs(x[j]);
            if (av > amax) {
                amax = av;
                maxv = x[j];
            }
        }
        const float d = maxv / -8.0f;
        const float id = d != 0.0f ? (1.0f / d) : 0.0f;
        blks[b].d = f32_to_f16(d);
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::clamp(static_cast<int>(std::lround(x[j] * id + 8.0f)), 0, 15);
            const int q1 = std::clamp(static_cast<int>(std::lround(x[j + 16] * id + 8.0f)), 0, 15);
            blks[b].qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

void quantize_row_q4_k(const float* src, void* dst, uint32_t k) noexcept {
    const uint32_t nb = k / 256;
    auto* blks = static_cast<BlockQ4_K*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        std::memset(&blks[b], 0, sizeof(BlockQ4_K));
        const float* x = src + b * 256;
        float sub_scales[8], sub_mins[8];
        float max_sc = 0.0f, max_min = 0.0f;
        for (int s = 0; s < 8; ++s) {
            float mn = x[s * 32], mx = x[s * 32];
            for (int l = 1; l < 32; ++l) {
                mn = std::min(mn, x[s * 32 + l]);
                mx = std::max(mx, x[s * 32 + l]);
            }
            const float m_pos = std::max(0.0f, -mn);
            const float sc = (mx + m_pos) / 15.0f;
            sub_scales[s] = sc;
            sub_mins[s] = m_pos;
            max_sc = std::max(max_sc, sc);
            max_min = std::max(max_min, m_pos);
        }
        const float d = max_sc / 63.0f;
        const float dmin = max_min / 63.0f;
        blks[b].d = f32_to_f16(d);
        blks[b].dmin = f32_to_f16(dmin);
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        const float im = dmin > 0.0f ? (1.0f / dmin) : 0.0f;

        uint8_t sc_q[8], mn_q[8];
        for (int s = 0; s < 8; ++s) {
            sc_q[s] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(sub_scales[s] * id)), 0, 63));
            mn_q[s] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(sub_mins[s] * im)), 0, 63));
        }
        for (int j = 0; j < 4; ++j) {
            blks[b].scales[j] = sc_q[j] | static_cast<uint8_t>((sc_q[j + 4] >> 4) << 6);
            blks[b].scales[j + 4] = mn_q[j] | static_cast<uint8_t>((mn_q[j + 4] >> 4) << 6);
            blks[b].scales[j + 8] = (sc_q[j + 4] & 0x0Fu) | static_cast<uint8_t>((mn_q[j + 4] & 0x0Fu) << 4);
        }
        for (int s = 0; s < 8; s += 2) {
            const float d1 = f16_to_f32(blks[b].d) * sc_q[s];
            const float m1 = f16_to_f32(blks[b].dmin) * mn_q[s];
            const float d2 = f16_to_f32(blks[b].d) * sc_q[s + 1];
            const float m2 = f16_to_f32(blks[b].dmin) * mn_q[s + 1];
            const float id1 = d1 > 0.0f ? (1.0f / d1) : 0.0f;
            const float id2 = d2 > 0.0f ? (1.0f / d2) : 0.0f;
            uint8_t* qout = blks[b].qs + (s / 2) * 32;
            for (int l = 0; l < 32; ++l) {
                const int q0 = std::clamp<int>(static_cast<int>(std::lround((x[s * 32 + l] + m1) * id1)), 0, 15);
                const int q1 = std::clamp<int>(static_cast<int>(std::lround((x[(s + 1) * 32 + l] + m2) * id2)), 0, 15);
                qout[l] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
}

void quantize_row_q6_k(const float* src, void* dst, uint32_t k) noexcept {
    const uint32_t nb = k / 256;
    auto* blks = static_cast<BlockQ6_K*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        std::memset(&blks[b], 0, sizeof(BlockQ6_K));
        const float* x = src + b * 256;
        float sub_sc[16];
        float max_sc = 0.0f;
        for (int s = 0; s < 16; ++s) {
            float amax = 0.0f;
            for (int l = 0; l < 16; ++l) amax = std::max(amax, std::fabs(x[s * 16 + l]));
            sub_sc[s] = amax / 31.0f;
            max_sc = std::max(max_sc, sub_sc[s]);
        }
        const float d = max_sc / 127.0f;
        blks[b].d = f32_to_f16(d);
        const float d_eff = f16_to_f32(blks[b].d);
        const float id = d_eff > 0.0f ? (1.0f / d_eff) : 0.0f;
        int8_t sc_q[16];
        for (int s = 0; s < 16; ++s) {
            sc_q[s] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(sub_sc[s] * id)), 0, 127));
            blks[b].scales[s] = sc_q[s];
        }
        uint8_t q6[256];
        for (int s = 0; s < 16; ++s) {
            const float step = d_eff * sc_q[s];
            const float istep = step > 0.0f ? (1.0f / step) : 0.0f;
            for (int l = 0; l < 16; ++l) {
                const int v = std::clamp<int>(static_cast<int>(std::lround(x[s * 16 + l] * istep)) + 32, 0, 63);
                q6[s * 16 + l] = static_cast<uint8_t>(v);
            }
        }
        for (int n = 0; n < 256; n += 128) {
            uint8_t* ql = blks[b].ql + (n / 2);
            uint8_t* qh = blks[b].qh + (n / 4);
            for (int l = 0; l < 32; ++l) {
                const uint8_t q1 = q6[n + l + 0];
                const uint8_t q2 = q6[n + l + 32];
                const uint8_t q3 = q6[n + l + 64];
                const uint8_t q4 = q6[n + l + 96];
                ql[l + 0]  = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
                ql[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
                qh[l]      = static_cast<uint8_t>(((q1 >> 4) & 3u) | (((q2 >> 4) & 3u) << 2) |
                                                  (((q3 >> 4) & 3u) << 4) | (((q4 >> 4) & 3u) << 6));
            }
        }
    }
}

void quantize_row_mxfp4(const float* src, void* dst, uint32_t k) noexcept {
    const uint32_t nb = k / 32;
    auto* blks = static_cast<BlockMXFP4*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        int exp_unb = 0;
        if (amax > 0.0f) (void)std::frexp(amax / 6.0f, &exp_unb);
        const uint8_t e = static_cast<uint8_t>(std::clamp(exp_unb + 127, 1, 254));
        blks[b].e = e;
        const float inv_sc = 1.0f / e8m0_to_f32(e);
        for (int j = 0; j < 16; ++j) {
            const uint8_t q0 = nearest_fp4_e2m1(x[j] * inv_sc);
            const uint8_t q1 = nearest_fp4_e2m1(x[j + 16] * inv_sc);
            blks[b].qs[j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
        }
    }
}

void quantize_row_nvfp4(const float* src, void* dst, uint32_t k) noexcept {
    const uint32_t nb = k / 64;
    auto* blks = static_cast<BlockNVFP4*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * 64;
        float amax64 = 0.0f;
        for (int j = 0; j < 64; ++j) amax64 = std::max(amax64, std::fabs(x[j]));
        const float d_blk = (amax64 > 0.0f) ? (amax64 / (6.0f * 448.0f)) : 0.0f;
        blks[b].d = d_blk;
        const float inv_d6 = (d_blk > 0.0f) ? (1.0f / (6.0f * d_blk)) : 0.0f;
        for (int sb = 0; sb < 4; ++sb) {
            const float* xs = x + sb * 16;
            float bam = 0.0f;
            for (int j = 0; j < 16; ++j) bam = std::max(bam, std::fabs(xs[j]));
            const uint8_t sc_u8 = (d_blk > 0.0f) ? (f32_to_fp8_e4m3(bam * inv_d6) & 0x7Fu) : 0u;
            blks[b].sc[sb] = sc_u8;
            const float eff = d_blk * fp8_e4m3_to_f32(sc_u8);
            const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
            uint8_t* qp = blks[b].qs + sb * 8;
            for (int j = 0; j < 8; ++j) {
                const uint8_t q0 = nearest_fp4_e2m1(xs[2 * j + 0] * inv);
                const uint8_t q1 = nearest_fp4_e2m1(xs[2 * j + 1] * inv);
                qp[j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
            }
        }
    }
}

void pack_modelopt_nvfp4(const uint8_t* src_q, const uint8_t* src_s, float weight_scale_2,
                         uint8_t* dst, uint32_t N, uint32_t K) noexcept {
    const uint32_t nb = K / 64u;
    const std::size_t q_row = K / 2u;
    const std::size_t s_row = K / 16u;
    auto* out = reinterpret_cast<BlockNVFP4*>(dst);
    auto pack_rows = [&](uint32_t r_beg, uint32_t r_end) {
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const uint8_t* qr = src_q + static_cast<std::size_t>(r) * q_row;
            const uint8_t* sr = src_s + static_cast<std::size_t>(r) * s_row;
            BlockNVFP4* br = out + static_cast<std::size_t>(r) * nb;
            for (uint32_t b = 0; b < nb; ++b) {
                br[b].d = weight_scale_2;
                std::memcpy(br[b].sc, sr + b * 4u, 4);
                std::memcpy(br[b].qs, qr + b * 32u, 32);
            }
        }
    };
    if (static_cast<std::size_t>(N) * K >= (8ull * 1024ull * 1024ull) && N >= 256u) {
        const uint32_t n_thr = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        workers.reserve(n_thr);
        const uint32_t chunk = (N + n_thr - 1u) / n_thr;
        for (uint32_t t = 0u; t < n_thr; ++t) {
            const uint32_t rb = t * chunk;
            const uint32_t re = std::min<uint32_t>(N, rb + chunk);
            if (rb < re) workers.emplace_back(pack_rows, rb, re);
        }
        for (auto& w : workers) w.join();
    } else {
        pack_rows(0u, N);
    }
}

#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static inline int32_t hsum8_i32_avx2(__m256i v) noexcept {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma")))
static void quantize_row_q8_1_avx2(const float* src, BlockQ8_1* dst, uint32_t nb) noexcept {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);
    for (uint32_t b = 0u; b < nb; ++b) {
        const float* x = src + (b << 5);
        const __m256 x0 = _mm256_loadu_ps(x + 0);
        const __m256 x1 = _mm256_loadu_ps(x + 8);
        const __m256 x2 = _mm256_loadu_ps(x + 16);
        const __m256 x3 = _mm256_loadu_ps(x + 24);
        __m256 m01 = _mm256_max_ps(_mm256_and_ps(x0, abs_mask), _mm256_and_ps(x1, abs_mask));
        __m256 m23 = _mm256_max_ps(_mm256_and_ps(x2, abs_mask), _mm256_and_ps(x3, abs_mask));
        __m256 m8  = _mm256_max_ps(m01, m23);
        __m128 m4  = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float amax = _mm_cvtss_f32(m4);
        if (amax == 0.0f) {
            dst[b].d = 0.0f;
            dst[b].s = 0.0f;
            dst[b].sum_q0 = 0;
            dst[b].sum_q1 = 0;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[b].qs), _mm256_setzero_si256());
            continue;
        }
        const float d = amax * (1.0f / 127.0f);
        const __m256 vid = _mm256_set1_ps(127.0f / amax);
        const __m256i q0 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(x0, vid))));
        const __m256i q1 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(x1, vid))));
        const __m256i q2 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(x2, vid))));
        const __m256i q3 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(x3, vid))));
        const int32_t s0 = hsum8_i32_avx2(_mm256_add_epi32(q0, q1));
        const int32_t s1 = hsum8_i32_avx2(_mm256_add_epi32(q2, q3));
        const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
        const __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
        const __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs + 0),  _mm_packs_epi16(p0, p1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs + 16), _mm_packs_epi16(p2, p3));
        dst[b].d = d;
        dst[b].sum_q0 = s0;
        dst[b].sum_q1 = s1;
        dst[b].s = d * static_cast<float>(s0 + s1);
    }
}

__attribute__((target("avx512f")))
static void quantize_row_q8_1_avx512(const float* src, BlockQ8_1* dst, uint32_t nb) noexcept {
    const __m512i vmin = _mm512_set1_epi32(-127);
    const __m512i vmax = _mm512_set1_epi32(127);
    for (uint32_t b = 0u; b < nb; ++b) {
        const float* x = src + (b << 5);
        const __m512 x0 = _mm512_loadu_ps(x + 0);
        const __m512 x1 = _mm512_loadu_ps(x + 16);
        const __m512 mx = _mm512_max_ps(_mm512_abs_ps(x0), _mm512_abs_ps(x1));
        const float amax = _mm512_reduce_max_ps(mx);
        if (amax == 0.0f) {
            dst[b].d = 0.0f;
            dst[b].s = 0.0f;
            dst[b].sum_q0 = 0;
            dst[b].sum_q1 = 0;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[b].qs), _mm256_setzero_si256());
            continue;
        }
        const float d = amax * (1.0f / 127.0f);
        const __m512 vid = _mm512_set1_ps(127.0f / amax);
        const __m512i q0 = _mm512_min_epi32(vmax, _mm512_max_epi32(vmin, _mm512_cvtps_epi32(_mm512_mul_ps(x0, vid))));
        const __m512i q1 = _mm512_min_epi32(vmax, _mm512_max_epi32(vmin, _mm512_cvtps_epi32(_mm512_mul_ps(x1, vid))));
        const int32_t s0 = _mm512_reduce_add_epi32(q0);
        const int32_t s1 = _mm512_reduce_add_epi32(q1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs + 0),  _mm512_cvtsepi32_epi8(q0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs + 16), _mm512_cvtsepi32_epi8(q1));
        dst[b].d = d;
        dst[b].sum_q0 = s0;
        dst[b].sum_q1 = s1;
        dst[b].s = d * static_cast<float>(s0 + s1);
    }
}
#endif

void quantize_row_q8_1(const float* src, BlockQ8_1* dst, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512f = (__builtin_cpu_init(), __builtin_cpu_supports("avx512f") != 0);
    static const bool has_avx2    = (__builtin_cpu_init(), __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0);
    if (has_avx512f) { quantize_row_q8_1_avx512(src, dst, nb); return; }
    if (has_avx2)    { quantize_row_q8_1_avx2(src, dst, nb); return; }
#endif
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + (b << 5);
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        if (amax == 0.0f) {
            dst[b].d = 0.0f;
            dst[b].s = 0.0f;
            dst[b].sum_q0 = 0;
            dst[b].sum_q1 = 0;
            std::memset(dst[b].qs, 0, 32);
            continue;
        }
        const float d = amax * (1.0f / 127.0f);
        const float id = 127.0f / amax;
        int32_t s0 = 0, s1 = 0;
        for (int j = 0; j < 16; ++j) {
            const int q = std::clamp<int>(static_cast<int>(std::lround(x[j] * id)), -127, 127);
            dst[b].qs[j] = static_cast<int8_t>(q);
            s0 += q;
        }
        for (int j = 16; j < 32; ++j) {
            const int q = std::clamp<int>(static_cast<int>(std::lround(x[j] * id)), -127, 127);
            dst[b].qs[j] = static_cast<int8_t>(q);
            s1 += q;
        }
        dst[b].d = d;
        dst[b].sum_q0 = s0;
        dst[b].sum_q1 = s1;
        dst[b].s = d * static_cast<float>(s0 + s1);
    }
}

namespace {

#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx512f,fma,f16c")))
float vec_dot_q8_0_avx512(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockQ8_0*>(b_row);
    __m512 total = _mm512_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const float* ab = a + (b << 5);
        const int8_t* qs = blks[b].qs;
        __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs))));
        __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16))));
        __m512 s = _mm512_mul_ps(_mm512_loadu_ps(ab), q0);
        s = _mm512_fmadd_ps(_mm512_loadu_ps(ab + 16), q1, s);
        total = _mm512_fmadd_ps(s, _mm512_set1_ps(d), total);
    }
    return _mm512_reduce_add_ps(total);
}

__attribute__((target("avx512f,fma,f16c")))
float vec_dot_q4_0_avx512(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockQ4_0*>(b_row);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const __m512i v8 = _mm512_set1_epi32(8);
    __m512 total = _mm512_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const float* ab = a + (b << 5);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m128i lo = _mm_and_si128(raw, m_lo);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo);
        const __m512 q0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(lo), v8));
        const __m512 q1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(hi), v8));
        __m512 s = _mm512_mul_ps(_mm512_loadu_ps(ab), q0);
        s = _mm512_fmadd_ps(_mm512_loadu_ps(ab + 16), q1, s);
        total = _mm512_fmadd_ps(s, _mm512_set1_ps(d), total);
    }
    return _mm512_reduce_add_ps(total);
}

__attribute__((target("avx512f,fma,f16c")))
float vec_dot_q4_k_avx512(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 8;
    const auto* blks = static_cast<const BlockQ4_K*>(b_row);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    __m512 total = _mm512_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const float dmin = _cvtsh_ss(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        const float* ab = a + (b << 8);
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
            get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
            const __m512 vd1 = _mm512_set1_ps(d * static_cast<float>(sc1));
            const __m512 vm1 = _mm512_set1_ps(dmin * static_cast<float>(m1));
            const __m512 vd2 = _mm512_set1_ps(d * static_cast<float>(sc2));
            const __m512 vm2 = _mm512_set1_ps(dmin * static_cast<float>(m2));

            const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
            const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16));

            const __m512 a0 = _mm512_loadu_ps(ab + j);
            const __m512 a1 = _mm512_loadu_ps(ab + j + 16);
            const __m512 a2 = _mm512_loadu_ps(ab + j + 32);
            const __m512 a3 = _mm512_loadu_ps(ab + j + 48);

            const __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw0, m_lo)));
            const __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw1, m_lo)));
            const __m512 q2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw0, 4), m_lo)));
            const __m512 q3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw1, 4), m_lo)));

            const __m512 sq1 = _mm512_fmadd_ps(a1, q1, _mm512_mul_ps(a0, q0));
            const __m512 sa1 = _mm512_add_ps(a0, a1);
            const __m512 sq2 = _mm512_fmadd_ps(a3, q3, _mm512_mul_ps(a2, q2));
            const __m512 sa2 = _mm512_add_ps(a2, a3);

            total = _mm512_fmadd_ps(vd1, sq1, _mm512_fnmadd_ps(vm1, sa1, total));
            total = _mm512_fmadd_ps(vd2, sq2, _mm512_fnmadd_ps(vm2, sa2, total));
            q += 32;
            is += 2;
        }
    }
    return _mm512_reduce_add_ps(total);
}

__attribute__((target("avx512f,fma,f16c")))
float vec_dot_q6_k_avx512(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 8;
    const auto* blks = static_cast<const BlockQ6_K*>(b_row);
    const __m128i m_lo4 = _mm_set1_epi8(0x0F);
    const __m128i m_hi2 = _mm_set1_epi8(0x03);
    const __m512i v32 = _mm512_set1_epi32(32);
    __m512 total = _mm512_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const uint8_t* ql = blks[b].ql;
        const uint8_t* qh = blks[b].qh;
        const int8_t* sc = blks[b].scales;
        const float* ab = a + (b << 8);
        for (int n = 0; n < 256; n += 128) {
            for (int is = 0; is < 2; ++is) {
                const int l0 = is * 16;
                const __m128i ql0  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l0));
                const __m128i ql32 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l0 + 32));
                const __m128i qhv  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + l0));

                const __m512i lo1 = _mm512_cvtepu8_epi32(_mm_and_si128(ql0, m_lo4));
                const __m512i lo2 = _mm512_cvtepu8_epi32(_mm_and_si128(ql32, m_lo4));
                const __m512i lo3 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(ql0, 4), m_lo4));
                const __m512i lo4 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(ql32, 4), m_lo4));

                const __m512i hi1 = _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(qhv, m_hi2)), 4);
                const __m512i hi2 = _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qhv, 2), m_hi2)), 4);
                const __m512i hi3 = _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qhv, 4), m_hi2)), 4);
                const __m512i hi4 = _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qhv, 6), m_hi2)), 4);

                const __m512 q1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_or_si512(lo1, hi1), v32));
                const __m512 q2 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_or_si512(lo2, hi2), v32));
                const __m512 q3 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_or_si512(lo3, hi3), v32));
                const __m512 q4 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_or_si512(lo4, hi4), v32));

                const float* an = ab + n + l0;
                total = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(an +  0), q1), _mm512_set1_ps(d * sc[is + 0]), total);
                total = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(an + 32), q2), _mm512_set1_ps(d * sc[is + 2]), total);
                total = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(an + 64), q3), _mm512_set1_ps(d * sc[is + 4]), total);
                total = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(an + 96), q4), _mm512_set1_ps(d * sc[is + 6]), total);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return _mm512_reduce_add_ps(total);
}

__attribute__((target("avx512f,fma,f16c")))
float vec_dot_f16_avx512(const float* a, const void* b_row, uint32_t k) noexcept {
    const auto* b = static_cast<const uint16_t*>(b_row);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 32 <= k; i += 32) {
        __m512 b0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        __m512 b1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 16)));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), b0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), b1, acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; i + 16 <= k; i += 16) {
        __m512 b0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), b0, acc0);
    }
    float res = _mm512_reduce_add_ps(acc0);
    for (; i < k; ++i) res += a[i] * _cvtsh_ss(b[i]);
    return res;
}

__attribute__((target("avx512f,fma")))
float vec_dot_bf16_avx512(const float* a, const void* b_row, uint32_t k) noexcept {
    const auto* b = static_cast<const uint16_t*>(b_row);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 32 <= k; i += 32) {
        __m512 b0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))), 16));
        __m512 b1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 16))), 16));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), b0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), b1, acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; i + 16 <= k; i += 16) {
        __m512 b0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))), 16));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), b0, acc0);
    }
    float res = _mm512_reduce_add_ps(acc0);
    for (; i < k; ++i) res += a[i] * bf16_to_f32(b[i]);
    return res;
}

__attribute__((target("avx512f,fma,ssse3")))
float vec_dot_mxfp4_avx512(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockMXFP4*>(b_row);
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    __m512 total = _mm512_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = e8m0_to_f32_half(blks[b].e);
        const float* ab = a + (b << 5);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m128i v_lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m_lo));
        const __m128i v_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo));
        const __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v_lo));
        const __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v_hi));
        __m512 s = _mm512_mul_ps(_mm512_loadu_ps(ab), q0);
        s = _mm512_fmadd_ps(_mm512_loadu_ps(ab + 16), q1, s);
        total = _mm512_fmadd_ps(s, _mm512_set1_ps(d), total);
    }
    return _mm512_reduce_add_ps(total);
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
float vec_dot_nvfp4_avx512(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 6u;
    const auto* blks = static_cast<const BlockNVFP4*>(b_row);
    const __m512 lut = _mm512_loadu_ps(kFp4E2M1);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d_blk = blks[b].d;
        const float* ab = a + static_cast<std::size_t>(b) * 64u;
        for (int sb = 0; sb < 4; ++sb) {
            const float eff = d_blk * fp8_e4m3_to_f32(blks[b].sc[sb] & 0x7Fu);
            const __m512 veff = _mm512_set1_ps(eff);
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blks[b].qs + sb * 8));
            const __m128i lo = _mm_and_si128(raw8, m_lo);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo);
            const __m512i idx16 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi));
            const __m512 w = _mm512_mul_ps(_mm512_permutexvar_ps(idx16, lut), veff);
            const __m512 av = _mm512_loadu_ps(ab + sb * 16);
            if ((sb & 1) == 0) acc0 = _mm512_fmadd_ps(av, w, acc0);
            else               acc1 = _mm512_fmadd_ps(av, w, acc1);
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
float vec_dot_q5_k_avx512(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 8u;
    const auto* blks = static_cast<const BlockQ5_K*>(b_row);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const __m128i v16 = _mm_set1_epi8(16);
    __m512 total = _mm512_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = f16_to_f32(blks[b].d);
        const float dmin = f16_to_f32(blks[b].dmin);
        const uint8_t* ql = blks[b].qs;
        const uint8_t* qh = blks[b].qh;
        const float* ab = a + static_cast<std::size_t>(b) * 256u;
        const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh));
        const __m128i qh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + 16));
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
            get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
            const __m512 vd1 = _mm512_set1_ps(d * sc1), vm1 = _mm512_set1_ps(-dmin * m1);
            const __m512 vd2 = _mm512_set1_ps(d * sc2), vm2 = _mm512_set1_ps(-dmin * m2);
            const __m128i vu1 = _mm_set1_epi8(static_cast<char>(1u << is));
            const __m128i vu2 = _mm_set1_epi8(static_cast<char>(1u << (is + 1)));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 16));
            const __m128i h0_1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu1), vu1), v16);
            const __m128i h1_1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu1), vu1), v16);
            const __m128i h0_2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu2), vu2), v16);
            const __m128i h1_2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu2), vu2), v16);
            const __m512 w0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(b0, m_lo), h0_1))), vd1, vm1);
            const __m512 w1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(b1, m_lo), h1_1))), vd1, vm1);
            const __m512 w2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(b0, 4), m_lo), h0_2))), vd2, vm2);
            const __m512 w3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(b1, 4), m_lo), h1_2))), vd2, vm2);
            total = _mm512_fmadd_ps(_mm512_loadu_ps(ab + j +  0), w0, total);
            total = _mm512_fmadd_ps(_mm512_loadu_ps(ab + j + 16), w1, total);
            total = _mm512_fmadd_ps(_mm512_loadu_ps(ab + j + 32), w2, total);
            total = _mm512_fmadd_ps(_mm512_loadu_ps(ab + j + 48), w3, total);
            ql += 32;
            is += 2;
        }
    }
    return _mm512_reduce_add_ps(total);
}

__attribute__((target("avx2,fma,f16c")))
inline float hsum256_q(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    return _mm_cvtss_f32(_mm_add_ss(s, sh));
}

__attribute__((target("avx2,fma,f16c")))
float vec_dot_q8_0_avx2(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockQ8_0*>(b_row);
    __m256 total = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const float* ab = a + (b << 5);
        const int8_t* qs = blks[b].qs;
        __m256 s = _mm256_setzero_ps();
        for (int j = 0; j < 32; j += 8) {
            __m256 qv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + j))));
            s = _mm256_fmadd_ps(_mm256_loadu_ps(ab + j), qv, s);
        }
        total = _mm256_fmadd_ps(s, _mm256_set1_ps(d), total);
    }
    return hsum256_q(total);
}

__attribute__((target("avx2,fma,f16c")))
float vec_dot_q4_k_avx2(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 8;
    const auto* blks = static_cast<const BlockQ4_K*>(b_row);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    __m256 total = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const float dmin = _cvtsh_ss(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        const float* ab = a + (b << 8);
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
            get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
            __m256 sq1 = _mm256_setzero_ps(), sa1 = _mm256_setzero_ps();
            __m256 sq2 = _mm256_setzero_ps(), sa2 = _mm256_setzero_ps();
            for (int l = 0; l < 32; l += 8) {
                __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + l));
                __m256 qlo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(raw, m_lo)));
                __m256 qhi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)));
                __m256 xlo = _mm256_loadu_ps(ab + j + l);
                __m256 xhi = _mm256_loadu_ps(ab + j + l + 32);
                sq1 = _mm256_fmadd_ps(xlo, qlo, sq1);
                sa1 = _mm256_add_ps(sa1, xlo);
                sq2 = _mm256_fmadd_ps(xhi, qhi, sq2);
                sa2 = _mm256_add_ps(sa2, xhi);
            }
            total = _mm256_fmadd_ps(_mm256_set1_ps(d * sc1), sq1, _mm256_fnmadd_ps(_mm256_set1_ps(dmin * m1), sa1, total));
            total = _mm256_fmadd_ps(_mm256_set1_ps(d * sc2), sq2, _mm256_fnmadd_ps(_mm256_set1_ps(dmin * m2), sa2, total));
            q += 32;
            is += 2;
        }
    }
    return hsum256_q(total);
}

__attribute__((target("avx2,fma,f16c")))
float vec_dot_q5_k_avx2(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 8;
    const auto* blks = static_cast<const BlockQ5_K*>(b_row);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const __m128i v16  = _mm_set1_epi8(16);
    __m256 total = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d), dmin = _cvtsh_ss(blks[b].dmin);
        const uint8_t* ql = blks[b].qs;
        const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qh));
        const __m128i qh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qh + 16));
        const __m128i qhs[2] = {qh0, qh1};
        const float* ab = a + (b << 8);
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
            get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
            const __m256 vd1 = _mm256_set1_ps(d * sc1), vm1 = _mm256_set1_ps(dmin * m1);
            const __m256 vd2 = _mm256_set1_ps(d * sc2), vm2 = _mm256_set1_ps(dmin * m2);
            const __m128i vu1 = _mm_set1_epi8(static_cast<char>(1u << is));
            const __m128i vu2 = _mm_set1_epi8(static_cast<char>(1u << (is + 1)));
            __m256 sq1 = _mm256_setzero_ps(), sa1 = _mm256_setzero_ps();
            __m256 sq2 = _mm256_setzero_ps(), sa2 = _mm256_setzero_ps();
            for (int half = 0; half < 2; ++half) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + half * 16));
                const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhs[half], vu1), vu1), v16);
                const __m128i h2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhs[half], vu2), vu2), v16);
                const __m128i qlo = _mm_or_si128(_mm_and_si128(raw, m_lo), h1);
                const __m128i qhi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), m_lo), h2);
                const float* p1 = ab + j + half * 16;
                const float* p2 = ab + j + half * 16 + 32;
                const __m256 a10 = _mm256_loadu_ps(p1),     a11 = _mm256_loadu_ps(p1 + 8);
                const __m256 a20 = _mm256_loadu_ps(p2),     a21 = _mm256_loadu_ps(p2 + 8);
                sa1 = _mm256_add_ps(sa1, _mm256_add_ps(a10, a11));
                sa2 = _mm256_add_ps(sa2, _mm256_add_ps(a20, a21));
                sq1 = _mm256_fmadd_ps(a10, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qlo)), sq1);
                sq1 = _mm256_fmadd_ps(a11, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(qlo, 8))), sq1);
                sq2 = _mm256_fmadd_ps(a20, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qhi)), sq2);
                sq2 = _mm256_fmadd_ps(a21, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(qhi, 8))), sq2);
            }
            total = _mm256_fmadd_ps(vd1, sq1, _mm256_fnmadd_ps(vm1, sa1, total));
            total = _mm256_fmadd_ps(vd2, sq2, _mm256_fnmadd_ps(vm2, sa2, total));
            ql += 32;
            is += 2;
        }
    }
    return hsum256_q(total);
}

__attribute__((target("avx2,fma,f16c")))
float vec_dot_q4_0_avx2(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockQ4_0*>(b_row);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const __m256i v8 = _mm256_set1_epi32(8);
    __m256 total = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const float* ab = a + (b << 5);
        __m256 s = _mm256_setzero_ps();
        for (int j = 0; j < 16; j += 8) {
            const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blks[b].qs + j));
            const __m256 q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(raw, m_lo)), v8));
            const __m256 q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)), v8));
            s = _mm256_fmadd_ps(_mm256_loadu_ps(ab + j), q0, s);
            s = _mm256_fmadd_ps(_mm256_loadu_ps(ab + j + 16), q1, s);
        }
        total = _mm256_fmadd_ps(s, _mm256_set1_ps(d), total);
    }
    return hsum256_q(total);
}

__attribute__((target("avx2,fma,f16c")))
float vec_dot_q6_k_avx2(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 8;
    const auto* blks = static_cast<const BlockQ6_K*>(b_row);
    const __m128i m_lo4 = _mm_set1_epi8(0x0F);
    const __m128i m_hi2 = _mm_set1_epi8(0x03);
    const __m256i v32 = _mm256_set1_epi32(32);
    __m256 total = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const uint8_t* ql = blks[b].ql;
        const uint8_t* qh = blks[b].qh;
        const int8_t* sc = blks[b].scales;
        const float* ab = a + (b << 8);
        for (int n = 0; n < 256; n += 128) {
            for (int is = 0; is < 2; ++is) {
                const __m256 vd0 = _mm256_set1_ps(d * sc[is + 0]);
                const __m256 vd2 = _mm256_set1_ps(d * sc[is + 2]);
                const __m256 vd4 = _mm256_set1_ps(d * sc[is + 4]);
                const __m256 vd6 = _mm256_set1_ps(d * sc[is + 6]);
                for (int sub = 0; sub < 2; ++sub) {
                    const int l0 = is * 16 + sub * 8;
                    const __m128i ql0  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + l0));
                    const __m128i ql32 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + l0 + 32));
                    const __m128i qhv  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh + l0));

                    const __m256i lo1 = _mm256_cvtepu8_epi32(_mm_and_si128(ql0, m_lo4));
                    const __m256i lo2 = _mm256_cvtepu8_epi32(_mm_and_si128(ql32, m_lo4));
                    const __m256i lo3 = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(ql0, 4), m_lo4));
                    const __m256i lo4 = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(ql32, 4), m_lo4));

                    const __m256i hi1 = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(qhv, m_hi2)), 4);
                    const __m256i hi2 = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qhv, 2), m_hi2)), 4);
                    const __m256i hi3 = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qhv, 4), m_hi2)), 4);
                    const __m256i hi4 = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qhv, 6), m_hi2)), 4);

                    const __m256 q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(lo1, hi1), v32));
                    const __m256 q2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(lo2, hi2), v32));
                    const __m256 q3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(lo3, hi3), v32));
                    const __m256 q4 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(lo4, hi4), v32));

                    const float* an = ab + n + l0;
                    total = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(an +  0), q1), vd0, total);
                    total = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(an + 32), q2), vd2, total);
                    total = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(an + 64), q3), vd4, total);
                    total = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(an + 96), q4), vd6, total);
                }
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return hsum256_q(total);
}

__attribute__((target("avx2,fma,f16c")))
float vec_dot_f16_avx2(const float* a, const void* b_row, uint32_t k) noexcept {
    const auto* bp = static_cast<const uint16_t*>(b_row);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= k; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + i))),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + i + 8))), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= k; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + i))), acc0);
    }
    float res = hsum256_q(acc0);
    for (; i < k; ++i) res += a[i] * f16_to_f32(bp[i]);
    return res;
}

__attribute__((target("avx2,fma,f16c")))
float vec_dot_bf16_avx2(const float* a, const void* b_row, uint32_t k) noexcept {
    const auto* bp = static_cast<const uint16_t*>(b_row);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= k; i += 16) {
        const __m256 bv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + i))), 16));
        const __m256 bv1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + i + 8))), 16));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     bv0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), bv1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= k; i += 8) {
        const __m256 bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + i))), 16));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), bv, acc0);
    }
    float res = hsum256_q(acc0);
    for (; i < k; ++i) res += a[i] * bf16_to_f32(bp[i]);
    return res;
}

template <bool IsBF16>
__attribute__((target("avx2,fma,f16c")))
static void vec_dot_16bit_f32_x4_avx2(const float* a,
                                      const void* r0, const void* r1,
                                      const void* r2, const void* r3,
                                      uint32_t k, float out[4]) noexcept {
    const auto* b0 = static_cast<const uint16_t*>(r0);
    const auto* b1 = static_cast<const uint16_t*>(r1);
    const auto* b2 = static_cast<const uint16_t*>(r2);
    const auto* b3 = static_cast<const uint16_t*>(r3);
#define SI_LOAD_W8(ptr) (IsBF16 \
    ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr))), 16)) \
    : _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr))))
    __m256 acc0a = _mm256_setzero_ps(), acc0b = _mm256_setzero_ps();
    __m256 acc1a = _mm256_setzero_ps(), acc1b = _mm256_setzero_ps();
    __m256 acc2a = _mm256_setzero_ps(), acc2b = _mm256_setzero_ps();
    __m256 acc3a = _mm256_setzero_ps(), acc3b = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= k; i += 16) {
        const __m256 av0 = _mm256_loadu_ps(a + i);
        const __m256 av1 = _mm256_loadu_ps(a + i + 8);
        acc0a = _mm256_fmadd_ps(av0, SI_LOAD_W8(b0 + i), acc0a);
        acc1a = _mm256_fmadd_ps(av0, SI_LOAD_W8(b1 + i), acc1a);
        acc2a = _mm256_fmadd_ps(av0, SI_LOAD_W8(b2 + i), acc2a);
        acc3a = _mm256_fmadd_ps(av0, SI_LOAD_W8(b3 + i), acc3a);
        acc0b = _mm256_fmadd_ps(av1, SI_LOAD_W8(b0 + i + 8), acc0b);
        acc1b = _mm256_fmadd_ps(av1, SI_LOAD_W8(b1 + i + 8), acc1b);
        acc2b = _mm256_fmadd_ps(av1, SI_LOAD_W8(b2 + i + 8), acc2b);
        acc3b = _mm256_fmadd_ps(av1, SI_LOAD_W8(b3 + i + 8), acc3b);
    }
    acc0a = _mm256_add_ps(acc0a, acc0b);
    acc1a = _mm256_add_ps(acc1a, acc1b);
    acc2a = _mm256_add_ps(acc2a, acc2b);
    acc3a = _mm256_add_ps(acc3a, acc3b);
    for (; i + 8 <= k; i += 8) {
        const __m256 av = _mm256_loadu_ps(a + i);
        acc0a = _mm256_fmadd_ps(av, SI_LOAD_W8(b0 + i), acc0a);
        acc1a = _mm256_fmadd_ps(av, SI_LOAD_W8(b1 + i), acc1a);
        acc2a = _mm256_fmadd_ps(av, SI_LOAD_W8(b2 + i), acc2a);
        acc3a = _mm256_fmadd_ps(av, SI_LOAD_W8(b3 + i), acc3a);
    }
    float s0 = hsum256_q(acc0a), s1 = hsum256_q(acc1a), s2 = hsum256_q(acc2a), s3 = hsum256_q(acc3a);
    for (; i < k; ++i) {
        const float av = a[i];
        s0 += av * (IsBF16 ? bf16_to_f32(b0[i]) : f16_to_f32(b0[i]));
        s1 += av * (IsBF16 ? bf16_to_f32(b1[i]) : f16_to_f32(b1[i]));
        s2 += av * (IsBF16 ? bf16_to_f32(b2[i]) : f16_to_f32(b2[i]));
        s3 += av * (IsBF16 ? bf16_to_f32(b3[i]) : f16_to_f32(b3[i]));
    }
#undef SI_LOAD_W8
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

// Unified multi-token 2xMR (MR = 2..6) BF16/F16 AVX2+FMA+F16C micro-kernel.
// At MR=6: 12 accumulators + 2 weight regs + 1 activation reg = 15 YMM registers (zero spills!).
template <bool IsBF16, uint32_t MR>
__attribute__((target("avx2,fma,f16c")))
static void vec_dot_16bit_f32_2xM_avx2(const float* const* a_rows,
                                       const void* r0, const void* r1,
                                       uint32_t k, float* out0, float* out1) noexcept {
    const auto* b0 = static_cast<const uint16_t*>(r0);
    const auto* b1 = static_cast<const uint16_t*>(r1);
    __m256 c0[MR], c1[MR];
    for (uint32_t m = 0u; m < MR; ++m) {
        c0[m] = _mm256_setzero_ps();
        c1[m] = _mm256_setzero_ps();
    }
    uint32_t i = 0u;
    for (; i + 8u <= k; i += 8u) {
        const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + i));
        const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + i));
        const __m256 w0 = IsBF16
            ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16))
            : _mm256_cvtph_ps(h0);
        const __m256 w1 = IsBF16
            ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h1), 16))
            : _mm256_cvtph_ps(h1);
        for (uint32_t m = 0u; m < MR; ++m) {
            const __m256 av = _mm256_loadu_ps(a_rows[m] + i);
            c0[m] = _mm256_fmadd_ps(av, w0, c0[m]);
            c1[m] = _mm256_fmadd_ps(av, w1, c1[m]);
        }
    }
    for (uint32_t m = 0u; m < MR; ++m) {
        out0[m] = hsum256_q(c0[m]);
        out1[m] = hsum256_q(c1[m]);
    }
    for (; i < k; ++i) {
        const float w0 = IsBF16 ? bf16_to_f32(b0[i]) : f16_to_f32(b0[i]);
        const float w1 = IsBF16 ? bf16_to_f32(b1[i]) : f16_to_f32(b1[i]);
        for (uint32_t m = 0u; m < MR; ++m) {
            const float av = a_rows[m][i];
            out0[m] += av * w0;
            out1[m] += av * w1;
        }
    }
}

template <bool IsBF16, uint32_t MR>
__attribute__((target("avx512f,fma,f16c")))
static void vec_dot_16bit_f32_2xM_avx512(const float* const* a_rows,
                                         const void* r0, const void* r1,
                                         uint32_t k, float* out0, float* out1) noexcept {
    const auto* b0 = static_cast<const uint16_t*>(r0);
    const auto* b1 = static_cast<const uint16_t*>(r1);
    __m512 c0[MR], c1[MR];
    for (uint32_t m = 0u; m < MR; ++m) {
        c0[m] = _mm512_setzero_ps();
        c1[m] = _mm512_setzero_ps();
    }
    uint32_t i = 0u;
    for (; i + 16u <= k; i += 16u) {
        const __m256i h0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + i));
        const __m256i h1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + i));
        const __m512 w0 = IsBF16
            ? _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h0), 16))
            : _mm512_cvtph_ps(h0);
        const __m512 w1 = IsBF16
            ? _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h1), 16))
            : _mm512_cvtph_ps(h1);
        for (uint32_t m = 0u; m < MR; ++m) {
            const __m512 av = _mm512_loadu_ps(a_rows[m] + i);
            c0[m] = _mm512_fmadd_ps(av, w0, c0[m]);
            c1[m] = _mm512_fmadd_ps(av, w1, c1[m]);
        }
    }
    for (uint32_t m = 0u; m < MR; ++m) {
        out0[m] = _mm512_reduce_add_ps(c0[m]);
        out1[m] = _mm512_reduce_add_ps(c1[m]);
    }
    for (; i < k; ++i) {
        const float w0 = IsBF16 ? bf16_to_f32(b0[i]) : f16_to_f32(b0[i]);
        const float w1 = IsBF16 ? bf16_to_f32(b1[i]) : f16_to_f32(b1[i]);
        for (uint32_t m = 0u; m < MR; ++m) {
            const float av = a_rows[m][i];
            out0[m] += av * w0;
            out1[m] += av * w1;
        }
    }
}

template <bool IsBF16>
__attribute__((target("avx512f,fma,f16c")))
static void vec_dot_16bit_f32_x4_avx512(const float* a,
                                        const void* r0, const void* r1,
                                        const void* r2, const void* r3,
                                        uint32_t k, float out[4]) noexcept {
    const auto* b0 = static_cast<const uint16_t*>(r0);
    const auto* b1 = static_cast<const uint16_t*>(r1);
    const auto* b2 = static_cast<const uint16_t*>(r2);
    const auto* b3 = static_cast<const uint16_t*>(r3);
#define SI_LOAD_W16(ptr) (IsBF16 \
    ? _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr))), 16)) \
    : _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr))))
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= k; i += 16) {
        const __m512 av = _mm512_loadu_ps(a + i);
        acc0 = _mm512_fmadd_ps(av, SI_LOAD_W16(b0 + i), acc0);
        acc1 = _mm512_fmadd_ps(av, SI_LOAD_W16(b1 + i), acc1);
        acc2 = _mm512_fmadd_ps(av, SI_LOAD_W16(b2 + i), acc2);
        acc3 = _mm512_fmadd_ps(av, SI_LOAD_W16(b3 + i), acc3);
    }
    float s0 = _mm512_reduce_add_ps(acc0), s1 = _mm512_reduce_add_ps(acc1);
    float s2 = _mm512_reduce_add_ps(acc2), s3 = _mm512_reduce_add_ps(acc3);
    for (; i < k; ++i) {
        const float av = a[i];
        s0 += av * (IsBF16 ? bf16_to_f32(b0[i]) : f16_to_f32(b0[i]));
        s1 += av * (IsBF16 ? bf16_to_f32(b1[i]) : f16_to_f32(b1[i]));
        s2 += av * (IsBF16 ? bf16_to_f32(b2[i]) : f16_to_f32(b2[i]));
        s3 += av * (IsBF16 ? bf16_to_f32(b3[i]) : f16_to_f32(b3[i]));
    }
#undef SI_LOAD_W16
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

static const std::array<float, 128>& fp8_e4m3_pos_half_lut() noexcept {
    static const std::array<float, 128> kLut = []() {
        std::array<float, 128> t{};
        for (uint32_t i = 0u; i < 128u; ++i) {
            t[i] = 0.5f * fp8_e4m3_to_f32(static_cast<uint8_t>(i));
        }
        return t;
    }();
    return kLut;
}

__attribute__((target("avx2,fma")))
float vec_dot_nvfp4_avx2(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 6;
    const auto* blks = static_cast<const BlockNVFP4*>(b_row);
    const float* fp8_half = fp8_e4m3_pos_half_lut().data();
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d_blk = blks[b].d;
        const float* ab = a + static_cast<std::size_t>(b) * 64u;
        const __m128i raw01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m128i raw23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs + 16));
        const __m128i q01_lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw01, mask));
        const __m128i q01_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw01, 4), mask));
        const __m128i q23_lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw23, mask));
        const __m128i q23_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw23, 4), mask));
        const __m128i ws[4] = {
            _mm_unpacklo_epi8(q01_lo, q01_hi),
            _mm_unpackhi_epi8(q01_lo, q01_hi),
            _mm_unpacklo_epi8(q23_lo, q23_hi),
            _mm_unpackhi_epi8(q23_lo, q23_hi),
        };
        for (int sb = 0; sb < 4; ++sb) {
            const float sc = d_blk * fp8_half[blks[b].sc[sb] & 0x7Fu];
            const __m256 vsc = _mm256_set1_ps(sc);
            const float* as = ab + sb * 16;
            const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ws[sb]));
            const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ws[sb], 8)));
            const __m256 p0 = _mm256_mul_ps(f0, _mm256_loadu_ps(as));
            const __m256 p1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(as + 8), p0);
            acc = _mm256_fmadd_ps(vsc, p1, acc);
        }
    }
    return hsum256_q(acc);
}

__attribute__((target("avx2,fma")))
float vec_dot_nvfp4_split_avx2(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 4;
    const auto* nibs = static_cast<const uint8_t*>(b_row);
    const uint8_t* sc = nibs + (k >> 1u);
    const float* fp8_half = fp8_e4m3_pos_half_lut().data();
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    uint32_t b = 0;
    for (; b + 2u <= nb; b += 2u) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nibs + static_cast<std::size_t>(b) * 8u));
        const __m128i qlo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
        const __m128i qhi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
        const __m128i w0 = _mm_unpacklo_epi8(qlo, qhi);
        const __m128i w1 = _mm_unpackhi_epi8(qlo, qhi);
        const float* a0 = a + static_cast<std::size_t>(b) * 16u;
        const float* a1 = a0 + 16u;
        const __m256 s0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0, 8))), _mm256_loadu_ps(a0 + 8),
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0)), _mm256_loadu_ps(a0)));
        const __m256 s1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w1, 8))), _mm256_loadu_ps(a1 + 8),
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w1)), _mm256_loadu_ps(a1)));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(fp8_half[sc[b] & 0x7Fu]), s0, acc);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(fp8_half[sc[b + 1u] & 0x7Fu]), s1, acc);
    }
    float total = hsum256_q(acc);
    if (b < nb) {
        const float d = fp8_e4m3_to_f32(sc[b]);
        const uint8_t* wb = nibs + static_cast<std::size_t>(b) * 8u;
        const float* ab = a + static_cast<std::size_t>(b) * 16u;
        float bsum = 0.0f;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t v = wb[j];
            bsum += ab[2u * j] * kFp4E2M1[v & 0x0Fu] + ab[2u * j + 1u] * kFp4E2M1[v >> 4u];
        }
        total += bsum * d;
    }
    return total;
}

static inline __m128i hsum4x4_128(__m128i s0, __m128i s1, __m128i s2, __m128i s3) noexcept {
    const __m128i sum01 = _mm_add_epi32(_mm_unpacklo_epi32(s0, s1), _mm_unpackhi_epi32(s0, s1));
    const __m128i sum23 = _mm_add_epi32(_mm_unpacklo_epi32(s2, s3), _mm_unpackhi_epi32(s2, s3));
    return _mm_add_epi32(_mm_unpacklo_epi64(sum01, sum23), _mm_unpackhi_epi64(sum01, sum23));
}

#define SI_DP_VNNI256(w, av) _mm256_dpbusd_epi32(zero, (w), (av))
#define SI_DP_AVX2(w, av)    _mm256_madd_epi16(_mm256_maddubs_epi16((w), (av)), ones16)

#define SI_DEF_NVFP4_Q8_1_X4(FN_NAME, TARGET_ATTR, DP_EXPR) \
__attribute__((target(TARGET_ATTR))) \
void FN_NAME(const BlockQ8_1* a, uint32_t nb64, \
             const void* r0, const void* r1, \
             const void* r2, const void* r3, \
             float out[4]) noexcept { \
    const auto* b0 = static_cast<const BlockNVFP4*>(r0); \
    const auto* b1 = static_cast<const BlockNVFP4*>(r1); \
    const auto* b2 = static_cast<const BlockNVFP4*>(r2); \
    const auto* b3 = static_cast<const BlockNVFP4*>(r3); \
    const float* fp8_half = fp8_e4m3_pos_half_lut().data(); \
    const __m128i lut_u8 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc = _mm_setzero_ps(); \
    auto dp_row = [&](const uint8_t* qp, const __m256i& av, __m256i& dp_out) __attribute__((always_inline, target(TARGET_ATTR))) { \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp)); \
        const __m128i ql = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo)); \
        const __m128i qh = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)); \
        dp_out = DP_EXPR(_mm256_set_m128i(_mm_unpackhi_epi8(ql, qh), _mm_unpacklo_epi8(ql, qh)), av); \
    }; \
    for (uint32_t b = 0; b < nb64; ++b) { \
        const __m128 vd_blk = _mm_setr_ps(b0[b].d, b1[b].d, b2[b].d, b3[b].d); \
        for (int half = 0; half < 2; ++half) { \
            const BlockQ8_1& aq = a[b * 2u + static_cast<uint32_t>(half)]; \
            if (aq.d == 0.0f) continue; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const int qoff = half * 16; \
            __m256i dp0, dp1, dp2, dp3; \
            dp_row(b0[b].qs + qoff, av, dp0); dp_row(b1[b].qs + qoff, av, dp1); \
            dp_row(b2[b].qs + qoff, av, dp2); dp_row(b3[b].qs + qoff, av, dp3); \
            const __m128i sum_lo = _mm_sub_epi32(hsum4x4_128(_mm256_castsi256_si128(dp0), _mm256_castsi256_si128(dp1), _mm256_castsi256_si128(dp2), _mm256_castsi256_si128(dp3)), _mm_set1_epi32(12 * aq.sum_q0)); \
            const __m128i sum_hi = _mm_sub_epi32(hsum4x4_128(_mm256_extracti128_si256(dp0, 1), _mm256_extracti128_si256(dp1, 1), _mm256_extracti128_si256(dp2, 1), _mm256_extracti128_si256(dp3, 1)), _mm_set1_epi32(12 * aq.sum_q1)); \
            const int s0 = half * 2, s1 = s0 + 1; \
            const __m128 sc_lo = _mm_mul_ps(vd_blk, _mm_setr_ps(fp8_half[b0[b].sc[s0] & 0x7Fu], fp8_half[b1[b].sc[s0] & 0x7Fu], fp8_half[b2[b].sc[s0] & 0x7Fu], fp8_half[b3[b].sc[s0] & 0x7Fu])); \
            const __m128 sc_hi = _mm_mul_ps(vd_blk, _mm_setr_ps(fp8_half[b0[b].sc[s1] & 0x7Fu], fp8_half[b1[b].sc[s1] & 0x7Fu], fp8_half[b2[b].sc[s1] & 0x7Fu], fp8_half[b3[b].sc[s1] & 0x7Fu])); \
            acc = _mm_fmadd_ps(_mm_fmadd_ps(_mm_cvtepi32_ps(sum_lo), sc_lo, _mm_mul_ps(_mm_cvtepi32_ps(sum_hi), sc_hi)), _mm_set1_ps(aq.d), acc); \
        } \
    } \
    _mm_storeu_ps(out, acc); \
}

SI_DEF_NVFP4_Q8_1_X4(vec_dot_nvfp4_q8_1_x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma", SI_DP_VNNI256)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_NVFP4_Q8_1_X4(vec_dot_nvfp4_q8_1_x4_avxvnni, "avx2,avxvnni,fma", SI_DP_VNNI256)
#endif
SI_DEF_NVFP4_Q8_1_X4(vec_dot_nvfp4_q8_1_x4_avx2, "avx2,fma", SI_DP_AVX2)
#undef SI_DEF_NVFP4_Q8_1_X4

__attribute__((target("avx2,fma")))
float vec_dot_mxfp4_avx2(const float* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockMXFP4*>(b_row);
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    __m256 total = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = e8m0_to_f32_half(blks[b].e);
        const float* ab = a + (b << 5);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m128i v_lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m_lo));
        const __m128i v_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo));
        const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo));
        const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo, 8)));
        const __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi));
        const __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi, 8)));
        __m256 s = _mm256_mul_ps(_mm256_loadu_ps(ab), q0);
        s = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 8), q1, s);
        s = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 16), q2, s);
        s = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 24), q3, s);
        total = _mm256_fmadd_ps(s, _mm256_set1_ps(d), total);
    }
    return hsum256_q(total);
}

static const std::array<float, 256>& e8m0_half_lut() noexcept {
    static const std::array<float, 256> kLut = []() {
        std::array<float, 256> t{};
        for (uint32_t e = 0u; e < 256u; ++e) {
            t[e] = e8m0_to_f32_half(static_cast<uint8_t>(e));
        }
        return t;
    }();
    return kLut;
}

#define SI_DEF_MXFP4_Q8_1(FN_1R, FN_X4, TARGET_ATTR, DP_EXPR) \
[[maybe_unused]] __attribute__((target(TARGET_ATTR))) \
float FN_1R(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 5; \
    const auto* blks = static_cast<const BlockMXFP4*>(b_row); \
    const __m128i lut_u8 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    float total = 0.0f; \
    for (uint32_t b = 0; b < nb; ++b) { \
        const float da = a[b].d; \
        if (da == 0.0f) continue; \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs)); \
        const __m128i qlo = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo)); \
        const __m128i qhi = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)); \
        const __m256i p32 = DP_EXPR(_mm256_set_m128i(qhi, qlo), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs))); \
        const int32_t dot = hsum8_i32_avx2(p32) - 12 * (a[b].sum_q0 + a[b].sum_q1); \
        total += e8m0_to_f32_half(blks[b].e) * da * static_cast<float>(dot); \
    } \
    return total; \
} \
template <bool Sparse> \
__attribute__((target(TARGET_ATTR))) \
void FN_X4(const BlockQ8_1* a, const uint16_t* active_blks, uint32_t n_iter, \
           const void* r0, const void* r1, const void* r2, const void* r3, float out[4]) noexcept { \
    const auto* b0 = static_cast<const BlockMXFP4*>(r0); \
    const auto* b1 = static_cast<const BlockMXFP4*>(r1); \
    const auto* b2 = static_cast<const BlockMXFP4*>(r2); \
    const auto* b3 = static_cast<const BlockMXFP4*>(r3); \
    const float* e_lut = e8m0_half_lut().data(); \
    const __m128i lut_u8 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc = _mm_setzero_ps(); \
    auto dp_row = [&](const uint8_t* qp, const __m256i& av) __attribute__((always_inline, target(TARGET_ATTR))) -> __m128i { \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp)); \
        const __m128i qlo = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo)); \
        const __m128i qhi = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)); \
        const __m256i p32 = DP_EXPR(_mm256_set_m128i(qhi, qlo), av); \
        return _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1)); \
    }; \
    for (uint32_t idx = 0; idx < n_iter; ++idx) { \
        const uint32_t b = Sparse ? static_cast<uint32_t>(active_blks[idx]) : idx; \
        const float da = a[b].d; \
        if constexpr (!Sparse) { if (da == 0.0f) continue; } \
        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)); \
        const __m128i s0 = dp_row(b0[b].qs, av), s1 = dp_row(b1[b].qs, av); \
        const __m128i s2 = dp_row(b2[b].qs, av), s3 = dp_row(b3[b].qs, av); \
        const __m128i dots = _mm_sub_epi32(hsum4x4_128(s0, s1, s2, s3), \
                                           _mm_set1_epi32(12 * (a[b].sum_q0 + a[b].sum_q1))); \
        const __m128 scales = _mm_mul_ps( \
            _mm_set_ps(e_lut[b3[b].e], e_lut[b2[b].e], e_lut[b1[b].e], e_lut[b0[b].e]), \
            _mm_set1_ps(da)); \
        acc = _mm_fmadd_ps(scales, _mm_cvtepi32_ps(dots), acc); \
    } \
    _mm_storeu_ps(out, acc); \
}

SI_DEF_MXFP4_Q8_1(vec_dot_mxfp4_q8_1_avx512vnni, vec_dot_mxfp4_q8_1_x4_avx512vnni_impl, "avx512f,avx512bw,avx512vl,avx512vnni,fma", SI_DP_VNNI256)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_MXFP4_Q8_1(vec_dot_mxfp4_q8_1_avxvnni, vec_dot_mxfp4_q8_1_x4_avxvnni_impl, "avx2,avxvnni,fma", SI_DP_VNNI256)
#endif
SI_DEF_MXFP4_Q8_1(vec_dot_mxfp4_q8_1_avx2, vec_dot_mxfp4_q8_1_x4_avx2_impl, "avx2,fma", SI_DP_AVX2)
#undef SI_DEF_MXFP4_Q8_1

#define SI_DEF_MXFP4_4X4(FN_NAME, TARGET_ATTR, DP_EXPR) \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb, \
                    const void* r0, const void* r1, const void* r2, const void* r3, \
                    float out[4][4]) noexcept { \
    const auto* b0 = static_cast<const BlockMXFP4*>(r0); \
    const auto* b1 = static_cast<const BlockMXFP4*>(r1); \
    const auto* b2 = static_cast<const BlockMXFP4*>(r2); \
    const auto* b3 = static_cast<const BlockMXFP4*>(r3); \
    const float* e_lut = e8m0_half_lut().data(); \
    const __m128i lut_u8 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()}; \
    auto dec_w = [&](const uint8_t* qp, __m256i& dst) __attribute__((always_inline, target(TARGET_ATTR))) { \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp)); \
        dst = _mm256_set_m128i(_mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)), \
                               _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo))); \
    }; \
    for (uint32_t b = 0u; b < nb; ++b) { \
        __m256i w0, w1, w2, w3; \
        dec_w(b0[b].qs, w0); dec_w(b1[b].qs, w1); dec_w(b2[b].qs, w2); dec_w(b3[b].qs, w3); \
        const __m128 ef = _mm_set_ps(e_lut[b3[b].e], e_lut[b2[b].e], e_lut[b1[b].e], e_lut[b0[b].e]); \
        for (uint32_t m = 0u; m < m_cnt; ++m) { \
            const BlockQ8_1& aq = a_rows[m][b]; \
            if (aq.d == 0.0f) continue; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const __m256i p0 = DP_EXPR(w0, av), p1 = DP_EXPR(w1, av), p2 = DP_EXPR(w2, av), p3 = DP_EXPR(w3, av); \
            const __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1)); \
            const __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1)); \
            const __m128i s2 = _mm_add_epi32(_mm256_castsi256_si128(p2), _mm256_extracti128_si256(p2, 1)); \
            const __m128i s3 = _mm_add_epi32(_mm256_castsi256_si128(p3), _mm256_extracti128_si256(p3, 1)); \
            const __m128i dots = _mm_sub_epi32(hsum4x4_128(s0, s1, s2, s3), _mm_set1_epi32(12 * (aq.sum_q0 + aq.sum_q1))); \
            acc[m] = _mm_fmadd_ps(_mm_mul_ps(ef, _mm_set1_ps(aq.d)), _mm_cvtepi32_ps(dots), acc[m]); \
        } \
    } \
    for (uint32_t m = 0u; m < m_cnt; ++m) _mm_storeu_ps(out[m], acc[m]); \
}

SI_DEF_MXFP4_4X4(vec_dot_mxfp4_q8_1_4x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma", SI_DP_VNNI256)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_MXFP4_4X4(vec_dot_mxfp4_q8_1_4x4_avxvnni, "avx2,avxvnni,fma", SI_DP_VNNI256)
#endif
SI_DEF_MXFP4_4X4(vec_dot_mxfp4_q8_1_4x4_avx2, "avx2,fma", SI_DP_AVX2)
#undef SI_DEF_MXFP4_4X4
#undef SI_DP_VNNI256
#undef SI_DP_AVX2
#endif

} // namespace

void vec_dot_bf16_f32_x4(const float* a,
                         const void* row0, const void* row1,
                         const void* row2, const void* row3,
                         uint32_t k, float out[4]) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    static const int mode = []() -> int {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) return 2;
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) return 1;
        return 0;
    }();
    if (mode == 2) { vec_dot_16bit_f32_x4_avx512<true>(a, row0, row1, row2, row3, k, out); return; }
    if (mode == 1) { vec_dot_16bit_f32_x4_avx2<true>(a, row0, row1, row2, row3, k, out); return; }
#endif
    out[0] = vec_dot_quant_f32(DType::BF16, a, row0, k);
    out[1] = vec_dot_quant_f32(DType::BF16, a, row1, k);
    out[2] = vec_dot_quant_f32(DType::BF16, a, row2, k);
    out[3] = vec_dot_quant_f32(DType::BF16, a, row3, k);
}

void vec_dot_f16_f32_x4(const float* a,
                        const void* row0, const void* row1,
                        const void* row2, const void* row3,
                        uint32_t k, float out[4]) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    static const int mode = []() -> int {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) return 2;
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) return 1;
        return 0;
    }();
    if (mode == 2) { vec_dot_16bit_f32_x4_avx512<false>(a, row0, row1, row2, row3, k, out); return; }
    if (mode == 1) { vec_dot_16bit_f32_x4_avx2<false>(a, row0, row1, row2, row3, k, out); return; }
#endif
    out[0] = vec_dot_quant_f32(DType::F16, a, row0, k);
    out[1] = vec_dot_quant_f32(DType::F16, a, row1, k);
    out[2] = vec_dot_quant_f32(DType::F16, a, row2, k);
    out[3] = vec_dot_quant_f32(DType::F16, a, row3, k);
}

template <bool IsBF16>
static inline void vec_dot_16bit_f32_2xM_dispatch(const float* const* a_rows, uint32_t m_cnt,
                                                  const void* row0, const void* row1,
                                                  uint32_t k, float* out0, float* out1) noexcept {
    if (m_cnt == 0u) return;
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has_avx512 = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    }();
    if (has_avx512 && m_cnt >= 2u && m_cnt <= 6u) {
        switch (m_cnt) {
            case 2u: vec_dot_16bit_f32_2xM_avx512<IsBF16, 2u>(a_rows, row0, row1, k, out0, out1); return;
            case 3u: vec_dot_16bit_f32_2xM_avx512<IsBF16, 3u>(a_rows, row0, row1, k, out0, out1); return;
            case 4u: vec_dot_16bit_f32_2xM_avx512<IsBF16, 4u>(a_rows, row0, row1, k, out0, out1); return;
            case 5u: vec_dot_16bit_f32_2xM_avx512<IsBF16, 5u>(a_rows, row0, row1, k, out0, out1); return;
            case 6u: vec_dot_16bit_f32_2xM_avx512<IsBF16, 6u>(a_rows, row0, row1, k, out0, out1); return;
            default: break;
        }
    }
    static const bool has_avx2 = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    }();
    if (has_avx2 && m_cnt >= 2u && m_cnt <= 6u) {
        switch (m_cnt) {
            case 2u: vec_dot_16bit_f32_2xM_avx2<IsBF16, 2u>(a_rows, row0, row1, k, out0, out1); return;
            case 3u: vec_dot_16bit_f32_2xM_avx2<IsBF16, 3u>(a_rows, row0, row1, k, out0, out1); return;
            case 4u: vec_dot_16bit_f32_2xM_avx2<IsBF16, 4u>(a_rows, row0, row1, k, out0, out1); return;
            case 5u: vec_dot_16bit_f32_2xM_avx2<IsBF16, 5u>(a_rows, row0, row1, k, out0, out1); return;
            case 6u: vec_dot_16bit_f32_2xM_avx2<IsBF16, 6u>(a_rows, row0, row1, k, out0, out1); return;
            default: break;
        }
    }
#endif
    constexpr DType kDt = IsBF16 ? DType::BF16 : DType::F16;
    for (uint32_t t = 0u; t < m_cnt; ++t) {
        out0[t] = vec_dot_quant_f32(kDt, a_rows[t], row0, k);
        out1[t] = vec_dot_quant_f32(kDt, a_rows[t], row1, k);
    }
}

void vec_dot_bf16_f32_2xM(const float* const* a_rows, uint32_t m_cnt,
                          const void* row0, const void* row1,
                          uint32_t k, float* out0, float* out1) noexcept {
    vec_dot_16bit_f32_2xM_dispatch<true>(a_rows, m_cnt, row0, row1, k, out0, out1);
}

void vec_dot_f16_f32_2xM(const float* const* a_rows, uint32_t m_cnt,
                         const void* row0, const void* row1,
                         uint32_t k, float* out0, float* out1) noexcept {
    vec_dot_16bit_f32_2xM_dispatch<false>(a_rows, m_cnt, row0, row1, k, out0, out1);
}

void vec_dot_bf16_f32_2x4(const float* a0, const float* a1,
                          const float* a2, const float* a3,
                          const void* row0, const void* row1,
                          uint32_t k, float out0[4], float out1[4]) noexcept {
    const float* as[4] = {a0, a1, a2, a3};
    vec_dot_bf16_f32_2xM(as, 4u, row0, row1, k, out0, out1);
}

void vec_dot_f16_f32_2x4(const float* a0, const float* a1,
                         const float* a2, const float* a3,
                         const void* row0, const void* row1,
                         uint32_t k, float out0[4], float out1[4]) noexcept {
    const float* as[4] = {a0, a1, a2, a3};
    vec_dot_f16_f32_2xM(as, 4u, row0, row1, k, out0, out1);
}

void vec_dot_bf16_f32_2x5(const float* a0, const float* a1,
                          const float* a2, const float* a3, const float* a4,
                          const void* row0, const void* row1,
                          uint32_t k, float out0[5], float out1[5]) noexcept {
    const float* as[5] = {a0, a1, a2, a3, a4};
    vec_dot_bf16_f32_2xM(as, 5u, row0, row1, k, out0, out1);
}

void vec_dot_f16_f32_2x5(const float* a0, const float* a1,
                         const float* a2, const float* a3, const float* a4,
                         const void* row0, const void* row1,
                         uint32_t k, float out0[5], float out1[5]) noexcept {
    const float* as[5] = {a0, a1, a2, a3, a4};
    vec_dot_f16_f32_2xM(as, 5u, row0, row1, k, out0, out1);
}

float vec_dot_quant_f32(DType b_dt, const float* a, const void* b_row, uint32_t k) noexcept {
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512 = (__builtin_cpu_init(),
                                    __builtin_cpu_supports("avx512f") != 0 &&
                                    __builtin_cpu_supports("fma") != 0 &&
                                    __builtin_cpu_supports("f16c") != 0);
    static const bool has_avx2 = (__builtin_cpu_init(),
                                  __builtin_cpu_supports("avx2") != 0 &&
                                  __builtin_cpu_supports("fma") != 0 &&
                                  __builtin_cpu_supports("f16c") != 0);
    if (has_avx512) {
        switch (b_dt) {
            case DType::Q8_0:  return vec_dot_q8_0_avx512(a, b_row, k);
            case DType::Q4_0:  return vec_dot_q4_0_avx512(a, b_row, k);
            case DType::Q4_K:  return vec_dot_q4_k_avx512(a, b_row, k);
            case DType::Q6_K:  return vec_dot_q6_k_avx512(a, b_row, k);
            case DType::F16:   return vec_dot_f16_avx512(a, b_row, k);
            case DType::BF16:  return vec_dot_bf16_avx512(a, b_row, k);
            case DType::MXFP4:       return vec_dot_mxfp4_avx512(a, b_row, k);
            case DType::NVFP4:       return quant_has_avx512_deq() ? vec_dot_nvfp4_avx512(a, b_row, k) : vec_dot_nvfp4_avx2(a, b_row, k);
            case DType::NVFP4_SPLIT: return vec_dot_nvfp4_split_avx2(a, b_row, k);
            case DType::Q5_K:        if (quant_has_avx512_deq()) return vec_dot_q5_k_avx512(a, b_row, k); break;
            default: break;
        }
    } else if (has_avx2) {
        switch (b_dt) {
            case DType::Q8_0:        return vec_dot_q8_0_avx2(a, b_row, k);
            case DType::Q4_0:        return vec_dot_q4_0_avx2(a, b_row, k);
            case DType::Q4_K:        return vec_dot_q4_k_avx2(a, b_row, k);
            case DType::Q5_K:        return vec_dot_q5_k_avx2(a, b_row, k);
            case DType::Q6_K:        return vec_dot_q6_k_avx2(a, b_row, k);
            case DType::F16:         return vec_dot_f16_avx2(a, b_row, k);
            case DType::BF16:        return vec_dot_bf16_avx2(a, b_row, k);
            case DType::MXFP4:       return vec_dot_mxfp4_avx2(a, b_row, k);
            case DType::NVFP4:       return vec_dot_nvfp4_avx2(a, b_row, k);
            case DType::NVFP4_SPLIT: return vec_dot_nvfp4_split_avx2(a, b_row, k);
            default: break;
        }
    }
#endif
    switch (b_dt) {
        case DType::F32: {
            const auto* b = static_cast<const float*>(b_row);
            float sum = 0.0f;
            for (uint32_t i = 0; i < k; ++i) sum += a[i] * b[i];
            return sum;
        }
        case DType::F16: {
            const auto* b = static_cast<const uint16_t*>(b_row);
            float sum = 0.0f;
            for (uint32_t i = 0; i < k; ++i) sum += a[i] * f16_to_f32(b[i]);
            return sum;
        }
        case DType::BF16: {
            const auto* b = static_cast<const uint16_t*>(b_row);
            float sum = 0.0f;
            for (uint32_t i = 0; i < k; ++i) sum += a[i] * bf16_to_f32(b[i]);
            return sum;
        }
        case DType::Q8_0: {
            const uint32_t nb = k / 32;
            const auto* blks = static_cast<const BlockQ8_0*>(b_row);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const float* ab = a + b * 32;
                float s = 0.0f;
                for (int j = 0; j < 32; ++j) s += ab[j] * static_cast<float>(blks[b].qs[j]);
                total += s * d;
            }
            return total;
        }
        case DType::Q4_0: {
            const uint32_t nb = k / 32;
            const auto* blks = static_cast<const BlockQ4_0*>(b_row);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const float* ab = a + b * 32;
                float s = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t v = blks[b].qs[j];
                    s += ab[j]      * static_cast<float>(static_cast<int>(v & 0x0Fu) - 8);
                    s += ab[j + 16] * static_cast<float>(static_cast<int>(v >> 4) - 8);
                }
                total += s * d;
            }
            return total;
        }
        case DType::Q4_K: {
            const uint32_t nb = k / 256;
            const auto* blks = static_cast<const BlockQ4_K*>(b_row);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const float dmin = f16_to_f32(blks[b].dmin);
                const uint8_t* q = blks[b].qs;
                const float* ab = a + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
                    get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        total += ab[j + l]      * (d1 * static_cast<float>(q[l] & 0x0Fu) - min1);
                        total += ab[j + l + 32] * (d2 * static_cast<float>(q[l] >> 4) - min2);
                    }
                    q += 32;
                    is += 2;
                }
            }
            return total;
        }
        case DType::Q5_K: {
            const uint32_t nb = k / 256;
            const auto* blks = static_cast<const BlockQ5_K*>(b_row);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const float dmin = f16_to_f32(blks[b].dmin);
                const uint8_t* ql = blks[b].qs;
                const uint8_t* qh = blks[b].qh;
                const float* ab = a + b * 256;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, blks[b].scales, sc1, m1);
                    get_scale_min_k4(is + 1, blks[b].scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        total += ab[j + l]      * (d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u)) - min1);
                        total += ab[j + l + 32] * (d2 * static_cast<float>((ql[l] >> 4)   + ((qh[l] & u2) ? 16u : 0u)) - min2);
                    }
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return total;
        }
        case DType::FP8_E4M3: {
            const auto* p = static_cast<const uint8_t*>(b_row);
            float sum = 0.0f;
            for (uint32_t i = 0; i < k; ++i) sum += a[i] * fp8_e4m3_to_f32(p[i]);
            return sum;
        }
        case DType::MXFP8: {
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (quant_has_avx2_fma_f16c()) return vec_dot_mxfp8_1r_avx2(a, b_row, k);
#endif
            const uint32_t nb = k / 32u;
            const auto* w = static_cast<const uint8_t*>(b_row);
            const uint8_t* sc = w + k;
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = (sc[b] == 0xFFu) ? 0.0f : (2.0f * e8m0_to_f32_half(sc[b]));
                const uint8_t* wb = w + b * 32u;
                const float* ab = a + b * 32u;
                float bsum = 0.0f;
                for (uint32_t j = 0; j < 32u; ++j) bsum += ab[j] * fp8_e4m3_to_f32(wb[j]);
                sum += bsum * d;
            }
            return sum;
        }
        case DType::NVFP4_SPLIT: {
            static constexpr float kE2m1[16] = {
                 0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            const uint32_t nb = k / 16u;
            const auto* nibs = static_cast<const uint8_t*>(b_row);
            const uint8_t* sc = nibs + (k >> 1u);
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = fp8_e4m3_to_f32(sc[b]);
                const uint8_t* wb = nibs + b * 8u;
                const float* ab = a + b * 16u;
                float bsum = 0.0f;
                for (uint32_t j = 0; j < 8u; ++j) {
                    const uint8_t v = wb[j];
                    bsum += ab[2u * j] * kE2m1[v & 0x0Fu] + ab[2u * j + 1u] * kE2m1[v >> 4u];
                }
                sum += bsum * d;
            }
            return sum;
        }
        case DType::I8: {
            const auto* p = static_cast<const int8_t*>(b_row);
            float sum = 0.0f;
            for (uint32_t i = 0; i < k; ++i) sum += a[i] * static_cast<float>(p[i]);
            return sum;
        }
        case DType::MXFP4: {
            const uint32_t nb = k / 32;
            const auto* blks = static_cast<const BlockMXFP4*>(b_row);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = e8m0_to_f32_half(blks[b].e);
                const float* ab = a + b * 32;
                float s = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t pk = blks[b].qs[j];
                    s += ab[j]      * static_cast<float>(kValuesMxfp4[pk & 0x0Fu]);
                    s += ab[j + 16] * static_cast<float>(kValuesMxfp4[pk >> 4]);
                }
                total += s * d;
            }
            return total;
        }
        case DType::NVFP4: {
            const uint32_t nb = k / 64;
            const auto* blks = static_cast<const BlockNVFP4*>(b_row);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d_blk = blks[b].d;
                const float* ab = a + b * 64;
                float blk_sum = 0.0f;
                for (int sb = 0; sb < 4; ++sb) {
                    const float sc = fp8_e4m3_to_f32(blks[b].sc[sb] & 0x7Fu);
                    const uint8_t* qp = blks[b].qs + sb * 8;
                    const float* as = ab + sb * 16;
                    float s = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t pk = qp[j];
                        s += as[2 * j + 0] * kFp4E2M1[pk & 0x0Fu];
                        s += as[2 * j + 1] * kFp4E2M1[pk >> 4];
                    }
                    blk_sum += s * sc;
                }
                total += blk_sum * d_blk;
            }
            return total;
        }
        case DType::Q6_K: {
            const uint32_t nb = k / 256;
            const auto* blks = static_cast<const BlockQ6_K*>(b_row);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = f16_to_f32(blks[b].d);
                const uint8_t* ql = blks[b].ql;
                const uint8_t* qh = blks[b].qh;
                const int8_t* sc = blks[b].scales;
                const float* ab = a + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>(((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                        const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                        const int8_t q3 = static_cast<int8_t>(((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32);
                        const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32);
                        total += ab[n + l + 0]  * (d * sc[is + 0] * q1);
                        total += ab[n + l + 32] * (d * sc[is + 2] * q2);
                        total += ab[n + l + 64] * (d * sc[is + 4] * q3);
                        total += ab[n + l + 96] * (d * sc[is + 6] * q4);
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return total;
        }
        case DType::Q4_1:
        case DType::Q5_0:
        case DType::Q5_1:
        case DType::Q2_K:
        case DType::Q3_K:
        case DType::IQ4_NL:
        case DType::IQ4_XS:
        case DType::IQ2_XXS:
        case DType::IQ2_XS:
        case DType::IQ2_S:
        case DType::IQ3_XXS:
        case DType::IQ3_S:
        case DType::IQ1_S:
        case DType::IQ1_M: {
            const auto* row = static_cast<const uint8_t*>(b_row);
            const uint32_t n_units = k >> 5;
            auto run_dot = [&](auto tag) -> float {
                constexpr int T = decltype(tag)::value;
                float total = 0.0f;
                for (uint32_t u = 0; u < n_units; ++u) {
                    total += rad_ggml_dot32_f32<T>(row, static_cast<int>(u), a + (u << 5));
                }
                return total;
            };
            switch (b_dt) {
                case DType::Q4_1:    return run_dot(std::integral_constant<int, RAD_GG_Q4_1>{});
                case DType::Q5_0:    return run_dot(std::integral_constant<int, RAD_GG_Q5_0>{});
                case DType::Q5_1:    return run_dot(std::integral_constant<int, RAD_GG_Q5_1>{});
                case DType::Q2_K:    return run_dot(std::integral_constant<int, RAD_GG_Q2_K>{});
                case DType::Q3_K:    return run_dot(std::integral_constant<int, RAD_GG_Q3_K>{});
                case DType::IQ4_NL:  return run_dot(std::integral_constant<int, RAD_GG_IQ4_NL>{});
                case DType::IQ4_XS:  return run_dot(std::integral_constant<int, RAD_GG_IQ4_XS>{});
                case DType::IQ2_XXS: return run_dot(std::integral_constant<int, RAD_GG_IQ2_XXS>{});
                case DType::IQ2_XS:  return run_dot(std::integral_constant<int, RAD_GG_IQ2_XS>{});
                case DType::IQ2_S:   return run_dot(std::integral_constant<int, RAD_GG_IQ2_S>{});
                case DType::IQ3_XXS: return run_dot(std::integral_constant<int, RAD_GG_IQ3_XXS>{});
                case DType::IQ3_S:   return run_dot(std::integral_constant<int, RAD_GG_IQ3_S>{});
                case DType::IQ1_S:   return run_dot(std::integral_constant<int, RAD_GG_IQ1_S>{});
                case DType::IQ1_M:   return run_dot(std::integral_constant<int, RAD_GG_IQ1_M>{});
                default: return 0.0f;
            }
        }
        default:
            return 0.0f;
    }
}

namespace {

#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
inline int32_t hsum256_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
inline int32_t hsum128_epi32(__m128i v) noexcept {
    __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float vec_dot_q8_0_q8_1_vnni(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockQ8_0*>(b_row);
    const __m512i v_xor = _mm512_set1_epi8(static_cast<char>(0x80));
    float total = 0.0f;
    uint32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        if (a[b].d == 0.0f && a[b + 1].d == 0.0f) continue;
        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qs));
        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b + 1].qs));
        const __m512i wu = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1), v_xor);
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b + 1].qs));
        const __m512i av = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
        const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu, av);
        const int32_t d0 = hsum256_epi32(_mm512_castsi512_si256(prod)) - 128 * (a[b].sum_q0 + a[b].sum_q1);
        const int32_t d1 = hsum256_epi32(_mm512_extracti64x4_epi64(prod, 1)) - 128 * (a[b + 1].sum_q0 + a[b + 1].sum_q1);
        total += _cvtsh_ss(blks[b].d) * a[b].d * static_cast<float>(d0) +
                 _cvtsh_ss(blks[b + 1].d) * a[b + 1].d * static_cast<float>(d1);
    }
    if (b < nb) {
        const __m256i w0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qs)),
                                            _mm256_set1_epi8(static_cast<char>(0x80)));
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w0, a0);
        const int32_t d0 = hsum256_epi32(prod) - 128 * (a[b].sum_q0 + a[b].sum_q1);
        total += _cvtsh_ss(blks[b].d) * a[b].d * static_cast<float>(d0);
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float vec_dot_q4_0_q8_1_vnni(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockQ4_0*>(b_row);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    float total = 0.0f;
    uint32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        if (a[b].d == 0.0f && a[b + 1].d == 0.0f) continue;
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b + 1].qs));
        const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), m_lo), _mm_and_si128(r0, m_lo));
        const __m256i q1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), m_lo), _mm_and_si128(r1, m_lo));
        const __m512i qv = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b + 1].qs));
        const __m512i av = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
        const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qv, av);
        const int32_t d0 = hsum256_epi32(_mm512_castsi512_si256(prod)) - 8 * (a[b].sum_q0 + a[b].sum_q1);
        const int32_t d1 = hsum256_epi32(_mm512_extracti64x4_epi64(prod, 1)) - 8 * (a[b + 1].sum_q0 + a[b + 1].sum_q1);
        total += _cvtsh_ss(blks[b].d) * a[b].d * static_cast<float>(d0) +
                 _cvtsh_ss(blks[b + 1].d) * a[b + 1].d * static_cast<float>(d1);
    }
    if (b < nb) {
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), m_lo), _mm_and_si128(r0, m_lo));
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q0, a0);
        const int32_t d0 = hsum256_epi32(prod) - 8 * (a[b].sum_q0 + a[b].sum_q1);
        total += _cvtsh_ss(blks[b].d) * a[b].d * static_cast<float>(d0);
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float vec_dot_q4_k_q8_1_vnni(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 8;
    const auto* blks = static_cast<const BlockQ4_K*>(b_row);
    const __m256i m_lo = _mm256_set1_epi8(0x0F);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const float dmin = _cvtsh_ss(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        const BlockQ8_1* ab = a + (b << 3);
        float blk_acc = 0.0f;
        float min_acc = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const int s0 = g * 2;
            const int s1 = g * 2 + 1;
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(s0, blks[b].scales, sc0, m0);
            get_scale_min_k4(s1, blks[b].scales, sc1, m1);

            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + g * 32));
            const __m256i q_lo = _mm256_and_si256(raw, m_lo);
            const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m_lo);
            const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(q_lo), q_hi, 1);

            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s0].qs));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s1].qs));
            const __m512i a64 = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);

            const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, a64);
            const int32_t dot0 = hsum256_epi32(_mm512_castsi512_si256(prod));
            const int32_t dot1 = hsum256_epi32(_mm512_extracti64x4_epi64(prod, 1));

            blk_acc += static_cast<float>(sc0) * ab[s0].d * static_cast<float>(dot0) +
                       static_cast<float>(sc1) * ab[s1].d * static_cast<float>(dot1);
            min_acc += static_cast<float>(m0) * ab[s0].s +
                       static_cast<float>(m1) * ab[s1].s;
        }
        total += d * blk_acc - dmin * min_acc;
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
inline float q6k_pair_vnni(__m256i qa, __m256i qb, const BlockQ8_1* an, const int8_t* scn, int ua, int ub) noexcept {
    const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(qa), qb, 1);
    const __m512i a64 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[ua].qs))),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[ub].qs)), 1);
    const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, a64);
    const int32_t p0 = hsum128_epi32(_mm512_extracti32x4_epi32(prod, 0)) - 32 * an[ua].sum_q0;
    const int32_t p1 = hsum128_epi32(_mm512_extracti32x4_epi32(prod, 1)) - 32 * an[ua].sum_q1;
    const int32_t p2 = hsum128_epi32(_mm512_extracti32x4_epi32(prod, 2)) - 32 * an[ub].sum_q0;
    const int32_t p3 = hsum128_epi32(_mm512_extracti32x4_epi32(prod, 3)) - 32 * an[ub].sum_q1;
    return an[ua].d * static_cast<float>(scn[2 * ua + 0] * p0 + scn[2 * ua + 1] * p1) +
           an[ub].d * static_cast<float>(scn[2 * ub + 0] * p2 + scn[2 * ub + 1] * p3);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float vec_dot_q6_k_q8_1_vnni(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 8;
    const auto* blks = static_cast<const BlockQ6_K*>(b_row);
    const __m256i m_lo4 = _mm256_set1_epi8(0x0F);
    const __m256i m_hi2 = _mm256_set1_epi8(0x03);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = _cvtsh_ss(blks[b].d);
        const uint8_t* ql = blks[b].ql;
        const uint8_t* qh = blks[b].qh;
        const int8_t* sc = blks[b].scales;
        const BlockQ8_1* ab = a + (b << 3);
        float blk_acc = 0.0f;
        for (int n = 0; n < 2; ++n) {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + n * 64));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + n * 64 + 32));
            const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + n * 32));

            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m_lo4),
                                               _mm256_slli_epi16(_mm256_and_si256(qhv, m_hi2), 4));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m_lo4),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m_hi2), 4));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m_lo4),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m_hi2), 4));
            const __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m_lo4),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m_hi2), 4));

            const BlockQ8_1* an = ab + n * 4;
            const int8_t* scn = sc + n * 8;
            blk_acc += q6k_pair_vnni(q1, q2, an, scn, 0, 1);
            blk_acc += q6k_pair_vnni(q3, q4, an, scn, 2, 3);
        }
        total += d * blk_acc;
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float vec_dot_mxfp4_q8_1_vnni(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockMXFP4*>(b_row);
    const __m128i lut_u8 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    float total = 0.0f;
    uint32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        if (a[b].d == 0.0f && a[b + 1].d == 0.0f) continue;
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b + 1].qs));
        const __m256i q0 = _mm256_set_m128i(_mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(r0, 4), m_lo)),
                                            _mm_shuffle_epi8(lut_u8, _mm_and_si128(r0, m_lo)));
        const __m256i q1 = _mm256_set_m128i(_mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(r1, 4), m_lo)),
                                            _mm_shuffle_epi8(lut_u8, _mm_and_si128(r1, m_lo)));
        const __m512i qv = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b + 1].qs));
        const __m512i av = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
        const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qv, av);
        const int32_t d0 = hsum256_epi32(_mm512_castsi512_si256(prod)) - 12 * (a[b].sum_q0 + a[b].sum_q1);
        const int32_t d1 = hsum256_epi32(_mm512_extracti64x4_epi64(prod, 1)) - 12 * (a[b + 1].sum_q0 + a[b + 1].sum_q1);
        total += e8m0_to_f32_half(blks[b].e) * a[b].d * static_cast<float>(d0) +
                 e8m0_to_f32_half(blks[b + 1].e) * a[b + 1].d * static_cast<float>(d1);
    }
    if (b < nb) {
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs));
        const __m256i q0 = _mm256_set_m128i(_mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(r0, 4), m_lo)),
                                            _mm_shuffle_epi8(lut_u8, _mm_and_si128(r0, m_lo)));
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q0, a0);
        const int32_t d0 = hsum256_epi32(prod) - 12 * (a[b].sum_q0 + a[b].sum_q1);
        total += e8m0_to_f32_half(blks[b].e) * a[b].d * static_cast<float>(d0);
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
inline __m128i hsum256_x4_epi32(__m256i r0, __m256i r1, __m256i r2, __m256i r3) noexcept {
    const __m256i t01 = _mm256_hadd_epi32(r0, r1);
    const __m256i t23 = _mm256_hadd_epi32(r2, r3);
    const __m256i t0123 = _mm256_hadd_epi32(t01, t23);
    return _mm_add_epi32(_mm256_castsi256_si128(t0123), _mm256_extracti128_si256(t0123, 1));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
inline __m128 cvt_f16x4(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) noexcept {
    const __m128i hv = _mm_setr_epi16(
        static_cast<int16_t>(h0), static_cast<int16_t>(h1),
        static_cast<int16_t>(h2), static_cast<int16_t>(h3), 0, 0, 0, 0);
    return _mm_cvtph_ps(hv);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
void vec_dot_q8_0_q8_1_x4_vnni(const BlockQ8_1* a,
                               const void* r0, const void* r1,
                               const void* r2, const void* r3,
                               uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 5;
    const auto* b0 = static_cast<const BlockQ8_0*>(r0);
    const auto* b1 = static_cast<const BlockQ8_0*>(r1);
    const auto* b2 = static_cast<const BlockQ8_0*>(r2);
    const auto* b3 = static_cast<const BlockQ8_0*>(r3);
    const __m512i v_xor = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m512i v_zero = _mm512_setzero_si512();
    __m128 acc = _mm_setzero_ps();

    uint32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        if (a[b].d == 0.0f && a[b + 1].d == 0.0f) continue;
        const __m512i av = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b + 1].qs)), 1);

#define SI_DOT_Q8_PAIR(bx) _mm512_dpbusd_epi32(v_zero, _mm512_xor_si512( \
            _mm512_inserti64x4( \
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>((bx)[b].qs))), \
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>((bx)[b + 1].qs)), 1), v_xor), av)
        const __m512i p0 = SI_DOT_Q8_PAIR(b0);
        const __m512i p1 = SI_DOT_Q8_PAIR(b1);
        const __m512i p2 = SI_DOT_Q8_PAIR(b2);
        const __m512i p3 = SI_DOT_Q8_PAIR(b3);
#undef SI_DOT_Q8_PAIR

        const __m128i bias0 = _mm_set1_epi32(128 * (a[b].sum_q0 + a[b].sum_q1));
        const __m128i bias1 = _mm_set1_epi32(128 * (a[b + 1].sum_q0 + a[b + 1].sum_q1));
        const __m128i d0 = _mm_sub_epi32(
            hsum256_x4_epi32(_mm512_castsi512_si256(p0), _mm512_castsi512_si256(p1),
                             _mm512_castsi512_si256(p2), _mm512_castsi512_si256(p3)),
            bias0);
        const __m128i d1 = _mm_sub_epi32(
            hsum256_x4_epi32(_mm512_extracti64x4_epi64(p0, 1), _mm512_extracti64x4_epi64(p1, 1),
                             _mm512_extracti64x4_epi64(p2, 1), _mm512_extracti64x4_epi64(p3, 1)),
            bias1);

        const __m128 s0 = _mm_mul_ps(cvt_f16x4(b0[b].d, b1[b].d, b2[b].d, b3[b].d), _mm_set1_ps(a[b].d));
        const __m128 s1 = _mm_mul_ps(cvt_f16x4(b0[b + 1].d, b1[b + 1].d, b2[b + 1].d, b3[b + 1].d), _mm_set1_ps(a[b + 1].d));
        acc = _mm_fmadd_ps(s0, _mm_cvtepi32_ps(d0), acc);
        acc = _mm_fmadd_ps(s1, _mm_cvtepi32_ps(d1), acc);
    }
    if (b < nb) {
        const __m256i v_xor2 = _mm256_set1_epi8(static_cast<char>(0x80));
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        const __m256i z2 = _mm256_setzero_si256();
        const __m256i p0 = _mm256_dpbusd_epi32(z2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs)), v_xor2), a0);
        const __m256i p1 = _mm256_dpbusd_epi32(z2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs)), v_xor2), a0);
        const __m256i p2 = _mm256_dpbusd_epi32(z2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs)), v_xor2), a0);
        const __m256i p3 = _mm256_dpbusd_epi32(z2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs)), v_xor2), a0);
        const __m128i d0 = _mm_sub_epi32(hsum256_x4_epi32(p0, p1, p2, p3), _mm_set1_epi32(128 * (a[b].sum_q0 + a[b].sum_q1)));
        const __m128 s0 = _mm_mul_ps(cvt_f16x4(b0[b].d, b1[b].d, b2[b].d, b3[b].d), _mm_set1_ps(a[b].d));
        acc = _mm_fmadd_ps(s0, _mm_cvtepi32_ps(d0), acc);
    }
    _mm_storeu_ps(out, acc);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
void vec_dot_q4_k_q8_1_x4_vnni(const BlockQ8_1* a,
                               const void* r0, const void* r1,
                               const void* r2, const void* r3,
                               uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 8;
    const auto* b0 = static_cast<const BlockQ4_K*>(r0);
    const auto* b1 = static_cast<const BlockQ4_K*>(r1);
    const auto* b2 = static_cast<const BlockQ4_K*>(r2);
    const auto* b3 = static_cast<const BlockQ4_K*>(r3);
    const __m256i m_lo = _mm256_set1_epi8(0x0F);
    const __m512i v_zero = _mm512_setzero_si512();
    __m128 total = _mm_setzero_ps();

    for (uint32_t b = 0; b < nb; ++b) {
        const __m128 dv = cvt_f16x4(b0[b].d, b1[b].d, b2[b].d, b3[b].d);
        const __m128 dmv = cvt_f16x4(b0[b].dmin, b1[b].dmin, b2[b].dmin, b3[b].dmin);
        const BlockQ8_1* ab = a + (b << 3);
        __m128 blk_acc = _mm_setzero_ps();
        __m128 min_acc = _mm_setzero_ps();

        for (int g = 0; g < 4; ++g) {
            const int s0 = g * 2;
            const int s1 = g * 2 + 1;

            const __m512i a64 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s0].qs))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s1].qs)), 1);

            const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs + g * 32));
            const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs + g * 32));
            const __m256i raw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs + g * 32));
            const __m256i raw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs + g * 32));
            const __m512i p0 = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw0, m_lo)), _mm256_and_si256(_mm256_srli_epi16(raw0, 4), m_lo), 1), a64);
            const __m512i p1 = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw1, m_lo)), _mm256_and_si256(_mm256_srli_epi16(raw1, 4), m_lo), 1), a64);
            const __m512i p2 = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw2, m_lo)), _mm256_and_si256(_mm256_srli_epi16(raw2, 4), m_lo), 1), a64);
            const __m512i p3 = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(raw3, m_lo)), _mm256_and_si256(_mm256_srli_epi16(raw3, 4), m_lo), 1), a64);

            const __m128 d0 = _mm_cvtepi32_ps(hsum256_x4_epi32(
                _mm512_castsi512_si256(p0), _mm512_castsi512_si256(p1),
                _mm512_castsi512_si256(p2), _mm512_castsi512_si256(p3)));
            const __m128 d1 = _mm_cvtepi32_ps(hsum256_x4_epi32(
                _mm512_extracti64x4_epi64(p0, 1), _mm512_extracti64x4_epi64(p1, 1),
                _mm512_extracti64x4_epi64(p2, 1), _mm512_extracti64x4_epi64(p3, 1)));

            uint8_t sc0_0, m0_0, sc1_0, m1_0;
            uint8_t sc0_1, m0_1, sc1_1, m1_1;
            uint8_t sc0_2, m0_2, sc1_2, m1_2;
            uint8_t sc0_3, m0_3, sc1_3, m1_3;
            get_scale_min_k4(s0, b0[b].scales, sc0_0, m0_0); get_scale_min_k4(s1, b0[b].scales, sc1_0, m1_0);
            get_scale_min_k4(s0, b1[b].scales, sc0_1, m0_1); get_scale_min_k4(s1, b1[b].scales, sc1_1, m1_1);
            get_scale_min_k4(s0, b2[b].scales, sc0_2, m0_2); get_scale_min_k4(s1, b2[b].scales, sc1_2, m1_2);
            get_scale_min_k4(s0, b3[b].scales, sc0_3, m0_3); get_scale_min_k4(s1, b3[b].scales, sc1_3, m1_3);

            const __m128 sc0v = _mm_setr_ps(sc0_0, sc0_1, sc0_2, sc0_3);
            const __m128 sc1v = _mm_setr_ps(sc1_0, sc1_1, sc1_2, sc1_3);
            const __m128 m0v  = _mm_setr_ps(m0_0,  m0_1,  m0_2,  m0_3);
            const __m128 m1v  = _mm_setr_ps(m1_0,  m1_1,  m1_2,  m1_3);

            blk_acc = _mm_fmadd_ps(_mm_mul_ps(sc0v, _mm_set1_ps(ab[s0].d)), d0, blk_acc);
            blk_acc = _mm_fmadd_ps(_mm_mul_ps(sc1v, _mm_set1_ps(ab[s1].d)), d1, blk_acc);
            min_acc = _mm_fmadd_ps(m0v, _mm_set1_ps(ab[s0].s), min_acc);
            min_acc = _mm_fmadd_ps(m1v, _mm_set1_ps(ab[s1].s), min_acc);
        }
        total = _mm_fmadd_ps(dv, blk_acc, _mm_fnmadd_ps(dmv, min_acc, total));
    }
    _mm_storeu_ps(out, total);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
void vec_dot_q4_0_q8_1_x4_vnni(const BlockQ8_1* a,
                               const void* r0, const void* r1,
                               const void* r2, const void* r3,
                               uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 5;
    const auto* b0 = static_cast<const BlockQ4_0*>(r0);
    const auto* b1 = static_cast<const BlockQ4_0*>(r1);
    const auto* b2 = static_cast<const BlockQ4_0*>(r2);
    const auto* b3 = static_cast<const BlockQ4_0*>(r3);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const __m512i v_zero = _mm512_setzero_si512();
    __m128 acc = _mm_setzero_ps();

    uint32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        if (a[b].d == 0.0f && a[b + 1].d == 0.0f) continue;
        const __m512i av = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b + 1].qs)), 1);

#define SI_DOT_Q40_PAIR(bx, out_p) do { \
            const __m128i _x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>((bx)[b].qs)); \
            const __m128i _x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>((bx)[b + 1].qs)); \
            const __m256i _q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(_x0, 4), m_lo), _mm_and_si128(_x0, m_lo)); \
            const __m256i _q1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(_x1, 4), m_lo), _mm_and_si128(_x1, m_lo)); \
            (out_p) = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(_q0), _q1, 1), av); \
        } while (0)
        __m512i p0, p1, p2, p3;
        SI_DOT_Q40_PAIR(b0, p0);
        SI_DOT_Q40_PAIR(b1, p1);
        SI_DOT_Q40_PAIR(b2, p2);
        SI_DOT_Q40_PAIR(b3, p3);
#undef SI_DOT_Q40_PAIR

        const __m128i d0 = _mm_sub_epi32(
            hsum256_x4_epi32(_mm512_castsi512_si256(p0), _mm512_castsi512_si256(p1),
                             _mm512_castsi512_si256(p2), _mm512_castsi512_si256(p3)),
            _mm_set1_epi32(8 * (a[b].sum_q0 + a[b].sum_q1)));
        const __m128i d1 = _mm_sub_epi32(
            hsum256_x4_epi32(_mm512_extracti64x4_epi64(p0, 1), _mm512_extracti64x4_epi64(p1, 1),
                             _mm512_extracti64x4_epi64(p2, 1), _mm512_extracti64x4_epi64(p3, 1)),
            _mm_set1_epi32(8 * (a[b + 1].sum_q0 + a[b + 1].sum_q1)));

        const __m128 s0 = _mm_mul_ps(cvt_f16x4(b0[b].d, b1[b].d, b2[b].d, b3[b].d), _mm_set1_ps(a[b].d));
        const __m128 s1 = _mm_mul_ps(cvt_f16x4(b0[b + 1].d, b1[b + 1].d, b2[b + 1].d, b3[b + 1].d), _mm_set1_ps(a[b + 1].d));
        acc = _mm_fmadd_ps(s0, _mm_cvtepi32_ps(d0), acc);
        acc = _mm_fmadd_ps(s1, _mm_cvtepi32_ps(d1), acc);
    }
    if (b < nb) {
        out[0] = _mm_cvtss_f32(acc) + vec_dot_q4_0_q8_1_vnni(a + b, b0 + b, 32);
        float tmp[4]; _mm_storeu_ps(tmp, acc);
        out[0] = tmp[0] + vec_dot_q4_0_q8_1_vnni(a + b, b0 + b, 32);
        out[1] = tmp[1] + vec_dot_q4_0_q8_1_vnni(a + b, b1 + b, 32);
        out[2] = tmp[2] + vec_dot_q4_0_q8_1_vnni(a + b, b2 + b, 32);
        out[3] = tmp[3] + vec_dot_q4_0_q8_1_vnni(a + b, b3 + b, 32);
        return;
    }
    _mm_storeu_ps(out, acc);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
void vec_dot_q6_k_q8_1_x4_vnni(const BlockQ8_1* a,
                               const void* r0, const void* r1,
                               const void* r2, const void* r3,
                               uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 8;
    const BlockQ6_K* rows[4] = {
        static_cast<const BlockQ6_K*>(r0),
        static_cast<const BlockQ6_K*>(r1),
        static_cast<const BlockQ6_K*>(r2),
        static_cast<const BlockQ6_K*>(r3),
    };
    const __m256i m_lo4 = _mm256_set1_epi8(0x0F);
    const __m256i m_hi2 = _mm256_set1_epi8(0x03);
    const __m512i v_zero = _mm512_setzero_si512();
    __m128 acc = _mm_setzero_ps();

    for (uint32_t b = 0; b < nb; ++b) {
        const BlockQ8_1* ab = a + (b << 3);
        float blk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int n = 0; n < 2; ++n) {
            const BlockQ8_1* an = ab + n * 4;
            const __m512i a01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[0].qs))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[1].qs)), 1);
            const __m512i a23 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[2].qs))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[3].qs)), 1);
            const int32_t b00 = 32 * an[0].sum_q0, b01 = 32 * an[0].sum_q1;
            const int32_t b10 = 32 * an[1].sum_q0, b11 = 32 * an[1].sum_q1;
            const int32_t b20 = 32 * an[2].sum_q0, b21 = 32 * an[2].sum_q1;
            const int32_t b30 = 32 * an[3].sum_q0, b31 = 32 * an[3].sum_q1;
            const float ad0 = an[0].d, ad1 = an[1].d, ad2 = an[2].d, ad3 = an[3].d;

            for (int r = 0; r < 4; ++r) {
                const uint8_t* ql = rows[r][b].ql + n * 64;
                const uint8_t* qh = rows[r][b].qh + n * 32;
                const int8_t* scn = rows[r][b].scales + n * 8;

                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));

                const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m_lo4),
                                                   _mm256_slli_epi16(_mm256_and_si256(qhv, m_hi2), 4));
                const __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m_lo4),
                                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m_hi2), 4));
                const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m_lo4),
                                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m_hi2), 4));
                const __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m_lo4),
                                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m_hi2), 4));

                const __m512i p01 = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(q1), q2, 1), a01);
                const __m512i p23 = _mm512_dpbusd_epi32(v_zero, _mm512_inserti64x4(_mm512_castsi256_si512(q3), q4, 1), a23);

                const int32_t d0 = hsum128_epi32(_mm512_extracti32x4_epi32(p01, 0)) - b00;
                const int32_t d1 = hsum128_epi32(_mm512_extracti32x4_epi32(p01, 1)) - b01;
                const int32_t d2 = hsum128_epi32(_mm512_extracti32x4_epi32(p01, 2)) - b10;
                const int32_t d3 = hsum128_epi32(_mm512_extracti32x4_epi32(p01, 3)) - b11;
                const int32_t d4 = hsum128_epi32(_mm512_extracti32x4_epi32(p23, 0)) - b20;
                const int32_t d5 = hsum128_epi32(_mm512_extracti32x4_epi32(p23, 1)) - b21;
                const int32_t d6 = hsum128_epi32(_mm512_extracti32x4_epi32(p23, 2)) - b30;
                const int32_t d7 = hsum128_epi32(_mm512_extracti32x4_epi32(p23, 3)) - b31;

                blk_acc[r] += ad0 * static_cast<float>(scn[0] * d0 + scn[1] * d1)
                            + ad1 * static_cast<float>(scn[2] * d2 + scn[3] * d3)
                            + ad2 * static_cast<float>(scn[4] * d4 + scn[5] * d5)
                            + ad3 * static_cast<float>(scn[6] * d6 + scn[7] * d7);
            }
        }
        const __m128 vd = cvt_f16x4(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d);
        acc = _mm_fmadd_ps(vd, _mm_loadu_ps(blk_acc), acc);
    }
    _mm_storeu_ps(out, acc);
}

#endif

} // namespace

bool vec_dot_q8_1_quant_vnni(DType b_dt, const BlockQ8_1* a_q8, const void* b_row, uint32_t k, float& out) noexcept {
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    switch (b_dt) {
        case DType::Q8_0:  out = vec_dot_q8_0_q8_1_vnni(a_q8, b_row, k); return true;
        case DType::Q4_0:  out = vec_dot_q4_0_q8_1_vnni(a_q8, b_row, k); return true;
        case DType::Q4_K:  out = vec_dot_q4_k_q8_1_vnni(a_q8, b_row, k); return true;
        case DType::Q6_K:  out = vec_dot_q6_k_q8_1_vnni(a_q8, b_row, k); return true;
        case DType::MXFP4: out = vec_dot_mxfp4_q8_1_vnni(a_q8, b_row, k); return true;
        default: return false;
    }
#else
    (void)b_dt; (void)a_q8; (void)b_row; (void)k; (void)out;
    return false;
#endif
}

bool vec_dot_q8_1_quant_x4_vnni(DType b_dt, const BlockQ8_1* a_q8,
                                const void* row0, const void* row1,
                                const void* row2, const void* row3,
                                uint32_t k, float out[4]) noexcept {
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    switch (b_dt) {
        case DType::Q8_0: vec_dot_q8_0_q8_1_x4_vnni(a_q8, row0, row1, row2, row3, k, out); return true;
        case DType::Q4_0: vec_dot_q4_0_q8_1_x4_vnni(a_q8, row0, row1, row2, row3, k, out); return true;
        case DType::Q4_K: vec_dot_q4_k_q8_1_x4_vnni(a_q8, row0, row1, row2, row3, k, out); return true;
        case DType::Q6_K: vec_dot_q6_k_q8_1_x4_vnni(a_q8, row0, row1, row2, row3, k, out); return true;
        default: return false;
    }
#else
    (void)b_dt; (void)a_q8; (void)row0; (void)row1; (void)row2; (void)row3; (void)k; (void)out;
    return false;
#endif
}

float vec_dot_mxfp4_q8_1(const BlockQ8_1* a_q8, const void* b_row, uint32_t k) noexcept {
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni()) return vec_dot_mxfp4_q8_1_vnni(a_q8, b_row, k);
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni())    return vec_dot_mxfp4_q8_1_avxvnni(a_q8, b_row, k);
#endif
    if (quant_has_avx2_fma_f16c()) return vec_dot_mxfp4_q8_1_avx2(a_q8, b_row, k);
#endif
    const uint32_t nb = k >> 5;
    const auto* blks = static_cast<const BlockMXFP4*>(b_row);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        if (a_q8[b].d == 0.0f) continue;
        int32_t dot = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t pk = blks[b].qs[j];
            dot += static_cast<int32_t>(kValuesMxfp4[pk & 0x0Fu]) * static_cast<int32_t>(a_q8[b].qs[j]);
            dot += static_cast<int32_t>(kValuesMxfp4[pk >> 4])    * static_cast<int32_t>(a_q8[b].qs[j + 16]);
        }
        total += e8m0_to_f32_half(blks[b].e) * a_q8[b].d * static_cast<float>(dot);
    }
    return total;
}



void pack_mxfp4_split(const uint8_t* src, uint32_t N, uint32_t K,
                      std::size_t src_row_bytes, uint32_t col_blk_start,
                      uint8_t* dst) noexcept {
    const uint32_t nb = K >> 5u;
    const std::size_t nib_rb = static_cast<std::size_t>(K >> 1u);
    uint8_t* dst_nib = dst;
    uint8_t* dst_sc  = dst + static_cast<std::size_t>(N) * nib_rb;
    for (uint32_t r = 0u; r < N; ++r) {
        const uint8_t* s = src + static_cast<std::size_t>(r) * src_row_bytes
                         + static_cast<std::size_t>(col_blk_start) * 17u;
        uint8_t* dn = dst_nib + static_cast<std::size_t>(r) * nib_rb;
        uint8_t* ds = dst_sc  + static_cast<std::size_t>(r) * nb;
        for (uint32_t b = 0u; b < nb; ++b) {
            ds[b] = s[b * 17u];
            std::memcpy(dn + b * 16u, s + b * 17u + 1u, 16u);
        }
    }
}

float vec_dot_nvfp4_q8_1(const BlockQ8_1* a_q8, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb64 = k >> 6;
    const auto* blks = static_cast<const BlockNVFP4*>(b_row);
    const float* fp8_half = fp8_e4m3_pos_half_lut().data();
    static constexpr int8_t kE2m1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    float total = 0.0f;
    for (uint32_t b = 0; b < nb64; ++b) {
        const float d_blk = blks[b].d;
        for (int sb = 0; sb < 4; ++sb) {
            const BlockQ8_1& aq = a_q8[b * 2u + static_cast<uint32_t>(sb >> 1)];
            if (aq.d == 0.0f) continue;
            const int8_t* aqs = aq.qs + (sb & 1) * 16;
            const uint8_t* qp = blks[b].qs + sb * 8;
            int32_t dot = 0;
            for (int j = 0; j < 8; ++j) {
                const uint8_t pk = qp[j];
                dot += static_cast<int32_t>(kE2m1x2[pk & 0x0Fu]) * static_cast<int32_t>(aqs[2 * j + 0]);
                dot += static_cast<int32_t>(kE2m1x2[pk >> 4])    * static_cast<int32_t>(aqs[2 * j + 1]);
            }
            total += static_cast<float>(dot) * (aq.d * d_blk * fp8_half[blks[b].sc[sb] & 0x7Fu]);
        }
    }
    return total;
}

void vec_dot_nvfp4_q8_1_x4(const BlockQ8_1* a_q8,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4]) noexcept {
    const uint32_t nb64 = k >> 6;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni())   { vec_dot_nvfp4_q8_1_x4_avx512vnni(a_q8, nb64, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni())      { vec_dot_nvfp4_q8_1_x4_avxvnni(a_q8, nb64, row0, row1, row2, row3, out); return; }
#endif
    if (quant_has_avx2_fma_f16c()) { vec_dot_nvfp4_q8_1_x4_avx2(a_q8, nb64, row0, row1, row2, row3, out); return; }
#endif
    out[0] = vec_dot_nvfp4_q8_1(a_q8, row0, k);
    out[1] = vec_dot_nvfp4_q8_1(a_q8, row1, k);
    out[2] = vec_dot_nvfp4_q8_1(a_q8, row2, k);
    out[3] = vec_dot_nvfp4_q8_1(a_q8, row3, k);
}

float vec_dot_nvfp4_split_q8_1(const BlockQ8_1* a_q8, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb32 = k >> 5;
    const auto* nibs = static_cast<const uint8_t*>(b_row);
    const uint8_t* sc = nibs + (k >> 1u);
    const float* fp8_half = fp8_e4m3_pos_half_lut().data();
    static constexpr int8_t kE2M1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    float total = 0.0f;
    for (uint32_t b = 0; b < nb32; ++b) {
        const BlockQ8_1& aq = a_q8[b];
        if (aq.d == 0.0f) continue;
        const uint8_t* qs = nibs + static_cast<std::size_t>(b) * 16u;
        int32_t s0 = 0, s1 = 0;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t v = qs[j];
            s0 += static_cast<int32_t>(kE2M1x2[v & 0x0Fu]) * aq.qs[2u * j]
                + static_cast<int32_t>(kE2M1x2[v >> 4u])   * aq.qs[2u * j + 1u];
        }
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t v = qs[8u + j];
            s1 += static_cast<int32_t>(kE2M1x2[v & 0x0Fu]) * aq.qs[16u + 2u * j]
                + static_cast<int32_t>(kE2M1x2[v >> 4u])   * aq.qs[16u + 2u * j + 1u];
        }
        total += aq.d * (static_cast<float>(s0) * fp8_half[sc[b * 2u] & 0x7Fu] +
                         static_cast<float>(s1) * fp8_half[sc[b * 2u + 1u] & 0x7Fu]);
    }
    return total;
}

#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
#define SI_DEF_NVFP4_4X4(FN_BLK, FN_SPLIT, TARGET_ATTR, DP_EXPR) \
__attribute__((target(TARGET_ATTR))) \
static void FN_BLK(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb64, \
                   const void* r0, const void* r1, const void* r2, const void* r3, float out[4][4]) noexcept { \
    const auto* b0 = static_cast<const BlockNVFP4*>(r0); \
    const auto* b1 = static_cast<const BlockNVFP4*>(r1); \
    const auto* b2 = static_cast<const BlockNVFP4*>(r2); \
    const auto* b3 = static_cast<const BlockNVFP4*>(r3); \
    const float* fp8_half = fp8_e4m3_pos_half_lut().data(); \
    const __m128i lut_u8 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()}; \
    auto dec_w = [&](const uint8_t* ptr, __m256i& dst) __attribute__((always_inline, target(TARGET_ATTR))) { \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)); \
        const __m128i ql = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo)); \
        const __m128i qh = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)); \
        dst = _mm256_set_m128i(_mm_unpackhi_epi8(ql, qh), _mm_unpacklo_epi8(ql, qh)); \
    }; \
    for (uint32_t b = 0; b < nb64; ++b) { \
        const __m128 vd_blk = _mm_setr_ps(b0[b].d, b1[b].d, b2[b].d, b3[b].d); \
        for (int half = 0; half < 2; ++half) { \
            const int qoff = half * 16, s0i = half * 2, s1i = s0i + 1; \
            __m256i w0, w1, w2, w3; dec_w(b0[b].qs + qoff, w0); dec_w(b1[b].qs + qoff, w1); dec_w(b2[b].qs + qoff, w2); dec_w(b3[b].qs + qoff, w3); \
            const __m128 sc_lo = _mm_mul_ps(vd_blk, _mm_setr_ps(fp8_half[b0[b].sc[s0i] & 0x7Fu], fp8_half[b1[b].sc[s0i] & 0x7Fu], fp8_half[b2[b].sc[s0i] & 0x7Fu], fp8_half[b3[b].sc[s0i] & 0x7Fu])); \
            const __m128 sc_hi = _mm_mul_ps(vd_blk, _mm_setr_ps(fp8_half[b0[b].sc[s1i] & 0x7Fu], fp8_half[b1[b].sc[s1i] & 0x7Fu], fp8_half[b2[b].sc[s1i] & 0x7Fu], fp8_half[b3[b].sc[s1i] & 0x7Fu])); \
            const uint32_t qidx = b * 2u + static_cast<uint32_t>(half); \
            for (uint32_t m = 0; m < m_cnt; ++m) { \
                const BlockQ8_1& aq = a_rows[m][qidx]; \
                if (aq.d == 0.0f) continue; \
                const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
                const __m256i dp0 = DP_EXPR(w0, av), dp1 = DP_EXPR(w1, av), dp2 = DP_EXPR(w2, av), dp3 = DP_EXPR(w3, av); \
                const __m128i sum_lo = _mm_sub_epi32(hsum4x4_128(_mm256_castsi256_si128(dp0), _mm256_castsi256_si128(dp1), _mm256_castsi256_si128(dp2), _mm256_castsi256_si128(dp3)), _mm_set1_epi32(12 * aq.sum_q0)); \
                const __m128i sum_hi = _mm_sub_epi32(hsum4x4_128(_mm256_extracti128_si256(dp0, 1), _mm256_extracti128_si256(dp1, 1), _mm256_extracti128_si256(dp2, 1), _mm256_extracti128_si256(dp3, 1)), _mm_set1_epi32(12 * aq.sum_q1)); \
                acc[m] = _mm_fmadd_ps(_mm_fmadd_ps(_mm_cvtepi32_ps(sum_lo), sc_lo, _mm_mul_ps(_mm_cvtepi32_ps(sum_hi), sc_hi)), _mm_set1_ps(aq.d), acc[m]); \
            } \
        } \
    } \
    for (uint32_t m = 0; m < m_cnt; ++m) _mm_storeu_ps(out[m], acc[m]); \
} \
__attribute__((target(TARGET_ATTR))) \
static void FN_SPLIT(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t k, \
                     const void* r0, const void* r1, const void* r2, const void* r3, float out[4][4]) noexcept { \
    const uint32_t nb32 = k >> 5; \
    const std::size_t qbytes = k >> 1u; \
    const auto* q0 = static_cast<const uint8_t*>(r0); const uint8_t* s0 = q0 + qbytes; \
    const auto* q1 = static_cast<const uint8_t*>(r1); const uint8_t* s1 = q1 + qbytes; \
    const auto* q2 = static_cast<const uint8_t*>(r2); const uint8_t* s2 = q2 + qbytes; \
    const auto* q3 = static_cast<const uint8_t*>(r3); const uint8_t* s3 = q3 + qbytes; \
    const float* fp8_half = fp8_e4m3_pos_half_lut().data(); \
    const __m128i lut_u8 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()}; \
    auto dec_w = [&](const uint8_t* ptr, __m256i& dst) __attribute__((always_inline, target(TARGET_ATTR))) { \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)); \
        const __m128i ql = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo)); \
        const __m128i qh = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)); \
        dst = _mm256_set_m128i(_mm_unpackhi_epi8(ql, qh), _mm_unpacklo_epi8(ql, qh)); \
    }; \
    for (uint32_t b = 0; b < nb32; ++b) { \
        const std::size_t qoff = static_cast<std::size_t>(b) * 16u; \
        const uint32_t si0 = b * 2u, si1 = si0 + 1u; \
        __m256i w0, w1, w2, w3; dec_w(q0 + qoff, w0); dec_w(q1 + qoff, w1); dec_w(q2 + qoff, w2); dec_w(q3 + qoff, w3); \
        const __m128 sc_lo = _mm_setr_ps(fp8_half[s0[si0] & 0x7Fu], fp8_half[s1[si0] & 0x7Fu], fp8_half[s2[si0] & 0x7Fu], fp8_half[s3[si0] & 0x7Fu]); \
        const __m128 sc_hi = _mm_setr_ps(fp8_half[s0[si1] & 0x7Fu], fp8_half[s1[si1] & 0x7Fu], fp8_half[s2[si1] & 0x7Fu], fp8_half[s3[si1] & 0x7Fu]); \
        for (uint32_t m = 0; m < m_cnt; ++m) { \
            const BlockQ8_1& aq = a_rows[m][b]; \
            if (aq.d == 0.0f) continue; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const __m256i dp0 = DP_EXPR(w0, av), dp1 = DP_EXPR(w1, av), dp2 = DP_EXPR(w2, av), dp3 = DP_EXPR(w3, av); \
            const __m128i sum_lo = _mm_sub_epi32(hsum4x4_128(_mm256_castsi256_si128(dp0), _mm256_castsi256_si128(dp1), _mm256_castsi256_si128(dp2), _mm256_castsi256_si128(dp3)), _mm_set1_epi32(12 * aq.sum_q0)); \
            const __m128i sum_hi = _mm_sub_epi32(hsum4x4_128(_mm256_extracti128_si256(dp0, 1), _mm256_extracti128_si256(dp1, 1), _mm256_extracti128_si256(dp2, 1), _mm256_extracti128_si256(dp3, 1)), _mm_set1_epi32(12 * aq.sum_q1)); \
            acc[m] = _mm_fmadd_ps(_mm_fmadd_ps(_mm_cvtepi32_ps(sum_lo), sc_lo, _mm_mul_ps(_mm_cvtepi32_ps(sum_hi), sc_hi)), _mm_set1_ps(aq.d), acc[m]); \
        } \
    } \
    for (uint32_t m = 0; m < m_cnt; ++m) _mm_storeu_ps(out[m], acc[m]); \
}

#define SI_DP_VNNI256(w, av) _mm256_dpbusd_epi32(zero, (w), (av))
#define SI_DP_AVX2(w, av)    _mm256_madd_epi16(_mm256_maddubs_epi16((w), (av)), ones16)
SI_DEF_NVFP4_4X4(vec_dot_nvfp4_q8_1_4x4_avx512vnni, vec_dot_nvfp4_split_q8_1_4x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma", SI_DP_VNNI256)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_NVFP4_4X4(vec_dot_nvfp4_q8_1_4x4_avxvnni, vec_dot_nvfp4_split_q8_1_4x4_avxvnni, "avx2,avxvnni,fma", SI_DP_VNNI256)
#endif
SI_DEF_NVFP4_4X4(vec_dot_nvfp4_q8_1_4x4_avx2, vec_dot_nvfp4_split_q8_1_4x4_avx2, "avx2,fma", SI_DP_AVX2)
#undef SI_DEF_NVFP4_4X4
#undef SI_DP_VNNI256
#undef SI_DP_AVX2
#endif

void vec_dot_nvfp4_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                            const void* row0, const void* row1,
                            const void* row2, const void* row3,
                            uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u) {
        vec_dot_nvfp4_q8_1_x4(a_rows[0], row0, row1, row2, row3, k, out[0]);
        return;
    }
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb64 = k >> 6;
    if (nb64 > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_nvfp4_q8_1_4x4_avx512vnni(a_rows, m_cnt, nb64, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_nvfp4_q8_1_4x4_avxvnni(a_rows, m_cnt, nb64, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_nvfp4_q8_1_4x4_avx2(a_rows, m_cnt, nb64, row0, row1, row2, row3, out); return; }
    }
#endif
    for (uint32_t m = 0; m < m_cnt; ++m) {
        vec_dot_nvfp4_q8_1_x4(a_rows[m], row0, row1, row2, row3, k, out[m]);
    }
}

void vec_dot_nvfp4_split_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                                  const void* row0, const void* row1,
                                  const void* row2, const void* row3,
                                  uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if ((k & 31u) == 0u && k >= 32u) {
        if (quant_has_avx512_vnni())   { vec_dot_nvfp4_split_q8_1_4x4_avx512vnni(a_rows, m_cnt, k, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())      { vec_dot_nvfp4_split_q8_1_4x4_avxvnni(a_rows, m_cnt, k, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_nvfp4_split_q8_1_4x4_avx2(a_rows, m_cnt, k, row0, row1, row2, row3, out); return; }
    }
#endif
    for (uint32_t m = 0; m < m_cnt; ++m) {
        out[m][0] = vec_dot_nvfp4_split_q8_1(a_rows[m], row0, k);
        out[m][1] = vec_dot_nvfp4_split_q8_1(a_rows[m], row1, k);
        out[m][2] = vec_dot_nvfp4_split_q8_1(a_rows[m], row2, k);
        out[m][3] = vec_dot_nvfp4_split_q8_1(a_rows[m], row3, k);
    }
}

void vec_dot_mxfp4_q8_1_x4(const BlockQ8_1* a_q8,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 5;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni())   { vec_dot_mxfp4_q8_1_x4_avx512vnni_impl<false>(a_q8, nullptr, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni())      { vec_dot_mxfp4_q8_1_x4_avxvnni_impl<false>(a_q8, nullptr, nb, row0, row1, row2, row3, out); return; }
#endif
    if (quant_has_avx2_fma_f16c()) { vec_dot_mxfp4_q8_1_x4_avx2_impl<false>(a_q8, nullptr, nb, row0, row1, row2, row3, out); return; }
#endif
    out[0] = vec_dot_mxfp4_q8_1(a_q8, row0, k);
    out[1] = vec_dot_mxfp4_q8_1(a_q8, row1, k);
    out[2] = vec_dot_mxfp4_q8_1(a_q8, row2, k);
    out[3] = vec_dot_mxfp4_q8_1(a_q8, row3, k);
}

void vec_dot_mxfp4_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                            const void* row0, const void* row1,
                            const void* row2, const void* row3,
                            uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u) {
        vec_dot_mxfp4_q8_1_x4(a_rows[0], row0, row1, row2, row3, k, out[0]);
        return;
    }
    const uint32_t nb = k >> 5;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni())   { vec_dot_mxfp4_q8_1_4x4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni())      { vec_dot_mxfp4_q8_1_4x4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
    if (quant_has_avx2_fma_f16c()) { vec_dot_mxfp4_q8_1_4x4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        vec_dot_mxfp4_q8_1_x4(a_rows[m], row0, row1, row2, row3, k, out[m]);
    }
}

void vec_dot_mxfp4_q8_1_sparse_x4(const BlockQ8_1* a_q8,
                                  const uint16_t* active_blks, uint32_t n_active,
                                  const void* row0, const void* row1,
                                  const void* row2, const void* row3,
                                  float out[4]) noexcept {
    if (n_active == 0u) {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return;
    }
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni())   { vec_dot_mxfp4_q8_1_x4_avx512vnni_impl<true>(a_q8, active_blks, n_active, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni())      { vec_dot_mxfp4_q8_1_x4_avxvnni_impl<true>(a_q8, active_blks, n_active, row0, row1, row2, row3, out); return; }
#endif
    if (quant_has_avx2_fma_f16c()) { vec_dot_mxfp4_q8_1_x4_avx2_impl<true>(a_q8, active_blks, n_active, row0, row1, row2, row3, out); return; }
#endif
    static constexpr int8_t kMxfp4I8[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    const void* rows[4] = {row0, row1, row2, row3};
    for (int r = 0; r < 4; ++r) {
        const auto* blks = static_cast<const BlockMXFP4*>(rows[r]);
        float total = 0.0f;
        for (uint32_t idx = 0; idx < n_active; ++idx) {
            const uint32_t b = active_blks[idx];
            int32_t dot = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t pk = blks[b].qs[j];
                dot += static_cast<int32_t>(kMxfp4I8[pk & 0x0F]) * static_cast<int32_t>(a_q8[b].qs[j]);
                dot += static_cast<int32_t>(kMxfp4I8[pk >> 4])   * static_cast<int32_t>(a_q8[b].qs[j + 16]);
            }
            total += e8m0_to_f32_half(blks[b].e) * a_q8[b].d * static_cast<float>(dot);
        }
        out[r] = total;
    }
}


#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
namespace {

__attribute__((target("avx2,fma,f16c")))
inline float hsum256_ps_avx2(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma,f16c")))
inline int32_t hsum256_epi32_avx2(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma,f16c")))
inline int32_t hsum128_epi32_avx2(__m128i v) noexcept {
    __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma,f16c")))
inline __m128i hsum256_x4_epi32_avx2(__m256i r0, __m256i r1, __m256i r2, __m256i r3) noexcept {
    const __m256i t01 = _mm256_hadd_epi32(r0, r1);
    const __m256i t23 = _mm256_hadd_epi32(r2, r3);
    const __m256i t0123 = _mm256_hadd_epi32(t01, t23);
    return _mm_add_epi32(_mm256_castsi256_si128(t0123), _mm256_extracti128_si256(t0123, 1));
}

__attribute__((target("avx2,fma,f16c")))
inline __m128 cvt_f16x4_avx2(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) noexcept {
    const __m128i hv = _mm_setr_epi16(
        static_cast<int16_t>(h0), static_cast<int16_t>(h1),
        static_cast<int16_t>(h2), static_cast<int16_t>(h3), 0, 0, 0, 0);
    return _mm_cvtph_ps(hv);
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i dot_s8_s8_avx2(__m256i w, __m256i a, __m256i ones16) noexcept {
    const __m256i aw = _mm256_sign_epi8(w, w);
    const __m256i sa = _mm256_sign_epi8(a, w);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sa), ones16);
}

__attribute__((target("avx2,fma,f16c")))
inline __m256i dot_u8_s8_avx2(__m256i u, __m256i a, __m256i ones16) noexcept {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, a), ones16);
}

// Unified 256-bit GGML Q8_1 1-row & 4-row micro-kernels (AVX2+FMA+F16C and AVX-VNNI VPDPBUSD).
#define SI_DEF_GGML_256_Q8_1(SFX, TARGET_ATTR, IS_VNNI, DP_U8_S8) \
__attribute__((target(TARGET_ATTR))) \
float vec_dot_q8_0_q8_1_##SFX(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 5; \
    const auto* blks = static_cast<const BlockQ8_0*>(b_row); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i v_xor = _mm256_set1_epi8(static_cast<char>(0x80)); (void)v_xor; \
    if constexpr (IS_VNNI) { \
        float total = 0.0f; \
        for (uint32_t b = 0; b < nb; ++b) { \
            if (a[b].d == 0.0f) continue; \
            const __m256i wu = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qs)), v_xor); \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)); \
            const int32_t d0 = hsum256_epi32_avx2(DP_U8_S8(wu, av)) - 128 * (a[b].sum_q0 + a[b].sum_q1); \
            total += _cvtsh_ss(blks[b].d) * a[b].d * static_cast<float>(d0); \
        } \
        return total; \
    } else { \
        __m256 acc = _mm256_setzero_ps(); \
        for (uint32_t b = 0; b < nb; ++b) { \
            const __m256i p = dot_s8_s8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qs)), \
                                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)), ones16); \
            acc = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(blks[b].d) * a[b].d), _mm256_cvtepi32_ps(p), acc); \
        } \
        return hsum256_ps_avx2(acc); \
    } \
} \
__attribute__((target(TARGET_ATTR))) \
void vec_dot_q8_0_q8_1_x4_##SFX(const BlockQ8_1* a, const void* r0, const void* r1, \
                                const void* r2, const void* r3, uint32_t k, float out[4]) noexcept { \
    const uint32_t nb = k >> 5; \
    const auto* b0 = static_cast<const BlockQ8_0*>(r0); \
    const auto* b1 = static_cast<const BlockQ8_0*>(r1); \
    const auto* b2 = static_cast<const BlockQ8_0*>(r2); \
    const auto* b3 = static_cast<const BlockQ8_0*>(r3); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i v_xor = _mm256_set1_epi8(static_cast<char>(0x80)); (void)v_xor; \
    __m128 acc = _mm_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        if constexpr (IS_VNNI) { if (a[b].d == 0.0f) continue; } \
        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)); \
        __m128i d4; \
        if constexpr (IS_VNNI) { \
            const __m256i p0 = DP_U8_S8(_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs)), v_xor), av); \
            const __m256i p1 = DP_U8_S8(_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs)), v_xor), av); \
            const __m256i p2 = DP_U8_S8(_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs)), v_xor), av); \
            const __m256i p3 = DP_U8_S8(_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs)), v_xor), av); \
            d4 = _mm_sub_epi32(hsum256_x4_epi32_avx2(p0, p1, p2, p3), _mm_set1_epi32(128 * (a[b].sum_q0 + a[b].sum_q1))); \
        } else { \
            const __m256i p0 = dot_s8_s8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs)), av, ones16); \
            const __m256i p1 = dot_s8_s8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs)), av, ones16); \
            const __m256i p2 = dot_s8_s8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs)), av, ones16); \
            const __m256i p3 = dot_s8_s8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs)), av, ones16); \
            d4 = hsum256_x4_epi32_avx2(p0, p1, p2, p3); \
        } \
        const __m128 s4 = _mm_mul_ps(cvt_f16x4_avx2(b0[b].d, b1[b].d, b2[b].d, b3[b].d), _mm_set1_ps(a[b].d)); \
        acc = _mm_fmadd_ps(s4, _mm_cvtepi32_ps(d4), acc); \
    } \
    _mm_storeu_ps(out, acc); \
} \
__attribute__((target(TARGET_ATTR))) \
float vec_dot_q4_0_q8_1_##SFX(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 5; \
    const auto* blks = static_cast<const BlockQ4_0*>(b_row); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    float total = 0.0f; \
    for (uint32_t b = 0; b < nb; ++b) { \
        if constexpr (IS_VNNI) { if (a[b].d == 0.0f) continue; } \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].qs)); \
        const __m256i q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m_lo), _mm_and_si128(raw, m_lo)); \
        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)); \
        const int32_t dot = hsum256_epi32_avx2(DP_U8_S8(q, av)) - 8 * (a[b].sum_q0 + a[b].sum_q1); \
        total += _cvtsh_ss(blks[b].d) * a[b].d * static_cast<float>(dot); \
    } \
    return total; \
} \
__attribute__((target(TARGET_ATTR))) \
void vec_dot_q4_0_q8_1_x4_##SFX(const BlockQ8_1* a, const void* r0, const void* r1, \
                                const void* r2, const void* r3, uint32_t k, float out[4]) noexcept { \
    const uint32_t nb = k >> 5; \
    const auto* b0 = static_cast<const BlockQ4_0*>(r0); \
    const auto* b1 = static_cast<const BlockQ4_0*>(r1); \
    const auto* b2 = static_cast<const BlockQ4_0*>(r2); \
    const auto* b3 = static_cast<const BlockQ4_0*>(r3); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    __m128 acc = _mm_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        if constexpr (IS_VNNI) { if (a[b].d == 0.0f) continue; } \
        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)); \
        __m256i p4[4]; \
        const BlockQ4_0* brs[4] = {&b0[b], &b1[b], &b2[b], &b3[b]}; \
        for (int r = 0; r < 4; ++r) { \
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(brs[r]->qs)); \
            const __m256i q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m_lo), _mm_and_si128(raw, m_lo)); \
            p4[r] = DP_U8_S8(q, av); \
        } \
        const __m128i d4 = _mm_sub_epi32(hsum256_x4_epi32_avx2(p4[0], p4[1], p4[2], p4[3]), \
                                         _mm_set1_epi32(8 * (a[b].sum_q0 + a[b].sum_q1))); \
        acc = _mm_fmadd_ps(_mm_mul_ps(cvt_f16x4_avx2(b0[b].d, b1[b].d, b2[b].d, b3[b].d), _mm_set1_ps(a[b].d)), \
                           _mm_cvtepi32_ps(d4), acc); \
    } \
    _mm_storeu_ps(out, acc); \
} \
__attribute__((target(TARGET_ATTR))) \
float vec_dot_q4_k_q8_1_##SFX(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* blks = static_cast<const BlockQ4_K*>(b_row); \
    const __m256i m_lo = _mm256_set1_epi8(0x0F); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    float total = 0.0f; \
    for (uint32_t b = 0; b < nb; ++b) { \
        const float d = _cvtsh_ss(blks[b].d), dmin = _cvtsh_ss(blks[b].dmin); \
        const BlockQ8_1* ab = a + (b << 3); \
        float blk_acc = 0.0f, min_acc = 0.0f; \
        for (int g = 0; g < 4; ++g) { \
            const int s0 = g * 2, s1 = g * 2 + 1; \
            uint8_t sc0, m0, sc1, m1; \
            get_scale_min_k4(s0, blks[b].scales, sc0, m0); \
            get_scale_min_k4(s1, blks[b].scales, sc1, m1); \
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qs + g * 32)); \
            const int32_t dot0 = hsum256_epi32_avx2(DP_U8_S8(_mm256_and_si256(raw, m_lo), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s0].qs)))); \
            const int32_t dot1 = hsum256_epi32_avx2(DP_U8_S8(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m_lo), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s1].qs)))); \
            blk_acc += static_cast<float>(sc0) * ab[s0].d * static_cast<float>(dot0) + \
                       static_cast<float>(sc1) * ab[s1].d * static_cast<float>(dot1); \
            min_acc += static_cast<float>(m0) * ab[s0].s + static_cast<float>(m1) * ab[s1].s; \
        } \
        total += d * blk_acc - dmin * min_acc; \
    } \
    return total; \
} \
__attribute__((target(TARGET_ATTR))) \
void vec_dot_q4_k_q8_1_x4_##SFX(const BlockQ8_1* a, const void* r0, const void* r1, \
                                const void* r2, const void* r3, uint32_t k, float out[4]) noexcept { \
    const uint32_t nb = k >> 8; \
    const BlockQ4_K* rows[4] = { \
        static_cast<const BlockQ4_K*>(r0), static_cast<const BlockQ4_K*>(r1), \
        static_cast<const BlockQ4_K*>(r2), static_cast<const BlockQ4_K*>(r3), \
    }; \
    const __m256i m_lo = _mm256_set1_epi8(0x0F); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    __m128 acc = _mm_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        const BlockQ8_1* ab = a + (b << 3); \
        __m128 blk_acc = _mm_setzero_ps(), min_acc = _mm_setzero_ps(); \
        for (int g = 0; g < 4; ++g) { \
            const int s0 = g * 2, s1 = g * 2 + 1; \
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s0].qs)); \
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s1].qs)); \
            __m256i plo[4], phi[4]; \
            for (int r = 0; r < 4; ++r) { \
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].qs + g * 32)); \
                plo[r] = DP_U8_S8(_mm256_and_si256(raw, m_lo), a0); \
                phi[r] = DP_U8_S8(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m_lo), a1); \
            } \
            const __m128 d0 = _mm_cvtepi32_ps(hsum256_x4_epi32_avx2(plo[0], plo[1], plo[2], plo[3])); \
            const __m128 d1 = _mm_cvtepi32_ps(hsum256_x4_epi32_avx2(phi[0], phi[1], phi[2], phi[3])); \
            uint8_t sc0[4], m0[4], sc1[4], m1[4]; \
            for (int r = 0; r < 4; ++r) { \
                get_scale_min_k4(s0, rows[r][b].scales, sc0[r], m0[r]); \
                get_scale_min_k4(s1, rows[r][b].scales, sc1[r], m1[r]); \
            } \
            blk_acc = _mm_fmadd_ps(_mm_mul_ps(_mm_setr_ps(sc0[0], sc0[1], sc0[2], sc0[3]), _mm_set1_ps(ab[s0].d)), d0, blk_acc); \
            blk_acc = _mm_fmadd_ps(_mm_mul_ps(_mm_setr_ps(sc1[0], sc1[1], sc1[2], sc1[3]), _mm_set1_ps(ab[s1].d)), d1, blk_acc); \
            min_acc = _mm_fmadd_ps(_mm_setr_ps(m0[0], m0[1], m0[2], m0[3]), _mm_set1_ps(ab[s0].s), min_acc); \
            min_acc = _mm_fmadd_ps(_mm_setr_ps(m1[0], m1[1], m1[2], m1[3]), _mm_set1_ps(ab[s1].s), min_acc); \
        } \
        const __m128 vd = cvt_f16x4_avx2(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d); \
        const __m128 vm = cvt_f16x4_avx2(rows[0][b].dmin, rows[1][b].dmin, rows[2][b].dmin, rows[3][b].dmin); \
        acc = _mm_fmadd_ps(vd, blk_acc, _mm_fnmadd_ps(vm, min_acc, acc)); \
    } \
    _mm_storeu_ps(out, acc); \
} \
__attribute__((target(TARGET_ATTR))) \
inline float q6k_one_##SFX(__m256i qv, const BlockQ8_1& an, const int8_t* sc2, __m256i ones16, __m256i zero) noexcept { \
    (void)ones16; (void)zero; \
    const __m256i p = DP_U8_S8(qv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an.qs))); \
    const int32_t d0 = hsum128_epi32_avx2(_mm256_castsi256_si128(p)) - 32 * an.sum_q0; \
    const int32_t d1 = hsum128_epi32_avx2(_mm256_extracti128_si256(p, 1)) - 32 * an.sum_q1; \
    return an.d * static_cast<float>(sc2[0] * d0 + sc2[1] * d1); \
} \
__attribute__((target(TARGET_ATTR))) \
float vec_dot_q6_k_q8_1_##SFX(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* blks = static_cast<const BlockQ6_K*>(b_row); \
    const __m256i m_lo4 = _mm256_set1_epi8(0x0F), m_hi2 = _mm256_set1_epi8(0x03); \
    const __m256i ones16 = _mm256_set1_epi16(1), zero = _mm256_setzero_si256(); \
    float total = 0.0f; \
    for (uint32_t b = 0; b < nb; ++b) { \
        const float d = _cvtsh_ss(blks[b].d); \
        const BlockQ8_1* ab = a + (b << 3); \
        float blk_acc = 0.0f; \
        for (int n = 0; n < 2; ++n) { \
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].ql + n * 64)); \
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].ql + n * 64 + 32)); \
            const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qh + n * 32)); \
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m_lo4), _mm256_slli_epi16(_mm256_and_si256(qhv, m_hi2), 4)); \
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m_lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m_hi2), 4)); \
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m_lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m_hi2), 4)); \
            const __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m_lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m_hi2), 4)); \
            const BlockQ8_1* an = ab + n * 4; \
            const int8_t* scn = blks[b].scales + n * 8; \
            blk_acc += q6k_one_##SFX(q1, an[0], scn + 0, ones16, zero) + q6k_one_##SFX(q2, an[1], scn + 2, ones16, zero) \
                     + q6k_one_##SFX(q3, an[2], scn + 4, ones16, zero) + q6k_one_##SFX(q4, an[3], scn + 6, ones16, zero); \
        } \
        total += d * blk_acc; \
    } \
    return total; \
} \
__attribute__((target(TARGET_ATTR))) \
void vec_dot_q6_k_q8_1_x4_##SFX(const BlockQ8_1* a, const void* r0, const void* r1, \
                                const void* r2, const void* r3, uint32_t k, float out[4]) noexcept { \
    const uint32_t nb = k >> 8; \
    const BlockQ6_K* rows[4] = { \
        static_cast<const BlockQ6_K*>(r0), static_cast<const BlockQ6_K*>(r1), \
        static_cast<const BlockQ6_K*>(r2), static_cast<const BlockQ6_K*>(r3), \
    }; \
    const __m256i m_lo4 = _mm256_set1_epi8(0x0F), m_hi2 = _mm256_set1_epi8(0x03); \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    __m128 acc = _mm_setzero_ps(); \
    for (uint32_t b = 0; b < nb; ++b) { \
        const BlockQ8_1* ab = a + (b << 3); \
        float ba[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
        for (int n = 0; n < 2; ++n) { \
            const BlockQ8_1* an = ab + n * 4; \
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[0].qs)); \
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[1].qs)); \
            const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[2].qs)); \
            const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[3].qs)); \
            const int32_t b00 = 32 * an[0].sum_q0, b01 = 32 * an[0].sum_q1; \
            const int32_t b10 = 32 * an[1].sum_q0, b11 = 32 * an[1].sum_q1; \
            const int32_t b20 = 32 * an[2].sum_q0, b21 = 32 * an[2].sum_q1; \
            const int32_t b30 = 32 * an[3].sum_q0, b31 = 32 * an[3].sum_q1; \
            for (int r = 0; r < 4; ++r) { \
                const uint8_t* ql = rows[r][b].ql + n * 64; \
                const uint8_t* qh = rows[r][b].qh + n * 32; \
                const int8_t* scn = rows[r][b].scales + n * 8; \
                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql)); \
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32)); \
                const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh)); \
                const __m256i p0 = DP_U8_S8(_mm256_or_si256(_mm256_and_si256(ql0, m_lo4), _mm256_slli_epi16(_mm256_and_si256(qhv, m_hi2), 4)), a0); \
                const __m256i p1 = DP_U8_S8(_mm256_or_si256(_mm256_and_si256(ql1, m_lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m_hi2), 4)), a1); \
                const __m256i p2 = DP_U8_S8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m_lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m_hi2), 4)), a2); \
                const __m256i p3 = DP_U8_S8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m_lo4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m_hi2), 4)), a3); \
                const int32_t d0 = hsum128_epi32_avx2(_mm256_castsi256_si128(p0)) - b00; \
                const int32_t d1 = hsum128_epi32_avx2(_mm256_extracti128_si256(p0, 1)) - b01; \
                const int32_t d2 = hsum128_epi32_avx2(_mm256_castsi256_si128(p1)) - b10; \
                const int32_t d3 = hsum128_epi32_avx2(_mm256_extracti128_si256(p1, 1)) - b11; \
                const int32_t d4 = hsum128_epi32_avx2(_mm256_castsi256_si128(p2)) - b20; \
                const int32_t d5 = hsum128_epi32_avx2(_mm256_extracti128_si256(p2, 1)) - b21; \
                const int32_t d6 = hsum128_epi32_avx2(_mm256_castsi256_si128(p3)) - b30; \
                const int32_t d7 = hsum128_epi32_avx2(_mm256_extracti128_si256(p3, 1)) - b31; \
                ba[r] += an[0].d * static_cast<float>(scn[0] * d0 + scn[1] * d1) \
                       + an[1].d * static_cast<float>(scn[2] * d2 + scn[3] * d3) \
                       + an[2].d * static_cast<float>(scn[4] * d4 + scn[5] * d5) \
                       + an[3].d * static_cast<float>(scn[6] * d6 + scn[7] * d7); \
            } \
        } \
        const __m128 vd = cvt_f16x4_avx2(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d); \
        acc = _mm_fmadd_ps(vd, _mm_loadu_ps(ba), acc); \
    } \
    _mm_storeu_ps(out, acc); \
}

#define SI_DP256_AVX2(u, s) dot_u8_s8_avx2((u), (s), ones16)
#define SI_DP256_VNNI(u, s) _mm256_dpbusd_epi32(zero, (u), (s))
SI_DEF_GGML_256_Q8_1(avx2, "avx2,fma,f16c", false, SI_DP256_AVX2)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_GGML_256_Q8_1(avxvnni, "avx2,avxvnni,fma,f16c", true, SI_DP256_VNNI)
#endif
#undef SI_DEF_GGML_256_Q8_1
#undef SI_DP256_AVX2
#undef SI_DP256_VNNI

__attribute__((target("avx2,fma,f16c")))
void vec_dot_mxfp8_x4_avx2(const float* a,
                           const void* r0, const void* r1,
                           const void* r2, const void* r3,
                           uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 5;
    const uint8_t* w[4] = {
        static_cast<const uint8_t*>(r0), static_cast<const uint8_t*>(r1),
        static_cast<const uint8_t*>(r2), static_cast<const uint8_t*>(r3),
    };
    __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
    __m256 tot2 = _mm256_setzero_ps(), tot3 = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t off = b << 5;
        const __m256 a0 = _mm256_loadu_ps(a + off +  0);
        const __m256 a1 = _mm256_loadu_ps(a + off +  8);
        const __m256 a2 = _mm256_loadu_ps(a + off + 16);
        const __m256 a3 = _mm256_loadu_ps(a + off + 24);
#define SI_MXFP8_ACC(idx, tot) do { \
            const uint8_t* _wb = w[idx] + off; \
            __m256 _acc = _mm256_mul_ps(a0, fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(_wb +  0)))); \
            _acc = _mm256_fmadd_ps(a1, fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(_wb +  8))), _acc); \
            _acc = _mm256_fmadd_ps(a2, fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(_wb + 16))), _acc); \
            _acc = _mm256_fmadd_ps(a3, fp8_e4m3_to_f32_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(_wb + 24))), _acc); \
            (tot) = _mm256_fmadd_ps(_acc, _mm256_set1_ps(2.0f * e8m0_to_f32_half(w[idx][k + b])), (tot)); \
        } while (0)
        SI_MXFP8_ACC(0, tot0);
        SI_MXFP8_ACC(1, tot1);
        SI_MXFP8_ACC(2, tot2);
        SI_MXFP8_ACC(3, tot3);
#undef SI_MXFP8_ACC
    }
    out[0] = hsum256_ps_avx2(tot0);
    out[1] = hsum256_ps_avx2(tot1);
    out[2] = hsum256_ps_avx2(tot2);
    out[3] = hsum256_ps_avx2(tot3);
}


__attribute__((target("avx2,fma,f16c")))
void vec_dot_nvfp4_split_x4_avx2(const float* a,
                                 const void* r0, const void* r1,
                                 const void* r2, const void* r3,
                                 uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 4;
    const uint32_t half_k = k >> 1;
    const uint8_t* w[4] = {
        static_cast<const uint8_t*>(r0), static_cast<const uint8_t*>(r1),
        static_cast<const uint8_t*>(r2), static_cast<const uint8_t*>(r3),
    };
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    __m256 tot[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (uint32_t b = 0; b < nb; ++b) {
        const __m256 a0 = _mm256_loadu_ps(a + (b << 4) + 0);
        const __m256 a1 = _mm256_loadu_ps(a + (b << 4) + 8);
        for (int r = 0; r < 4; ++r) {
            const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w[r] + (b << 3)));
            const __m128i v16 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(_mm_and_si128(raw8, m_lo), _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo)));
            __m256 acc = _mm256_mul_ps(a0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16)));
            acc = _mm256_fmadd_ps(a1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8))), acc);
            tot[r] = _mm256_fmadd_ps(acc, _mm256_set1_ps(0.5f * fp8_e4m3_to_f32(w[r][half_k + b])), tot[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum256_ps_avx2(tot[r]);
}


__attribute__((target("avx2,fma,f16c")))
void vec_dot_nvfp4_x4_avx2(const float* a,
                           const void* r0, const void* r1,
                           const void* r2, const void* r3,
                           uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 6;
    const BlockNVFP4* rows[4] = {
        static_cast<const BlockNVFP4*>(r0), static_cast<const BlockNVFP4*>(r1),
        static_cast<const BlockNVFP4*>(r2), static_cast<const BlockNVFP4*>(r3),
    };
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    __m256 tot[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (uint32_t b = 0; b < nb; ++b) {
        const float* ab = a + (b << 6);
        const float db[4] = {0.5f * rows[0][b].d, 0.5f * rows[1][b].d, 0.5f * rows[2][b].d, 0.5f * rows[3][b].d};
        for (int sb = 0; sb < 4; ++sb) {
            const __m256 a0 = _mm256_loadu_ps(ab + sb * 16 + 0);
            const __m256 a1 = _mm256_loadu_ps(ab + sb * 16 + 8);
            for (int r = 0; r < 4; ++r) {
                const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(rows[r][b].qs + sb * 8));
                const __m128i v16 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(_mm_and_si128(raw8, m_lo), _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo)));
                __m256 acc = _mm256_mul_ps(a0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16)));
                acc = _mm256_fmadd_ps(a1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8))), acc);
                tot[r] = _mm256_fmadd_ps(acc, _mm256_set1_ps(db[r] * fp8_e4m3_to_f32(rows[r][b].sc[sb] & 0x7Fu)), tot[r]);
            }
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum256_ps_avx2(tot[r]);
}



// Unified 4x4 multi-token Q8_0 / Q4_K / Q6_K micro-kernels (reads 4 weight rows ONCE across up to 4 tokens).
#define SI_DEF_Q8_0_4X4(FN_NAME, TARGET_ATTR, IS_VNNI) \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb, \
                    const void* r0, const void* r1, const void* r2, const void* r3, float out[4][4]) noexcept { \
    const auto* b0 = static_cast<const BlockQ8_0*>(r0); \
    const auto* b1 = static_cast<const BlockQ8_0*>(r1); \
    const auto* b2 = static_cast<const BlockQ8_0*>(r2); \
    const auto* b3 = static_cast<const BlockQ8_0*>(r3); \
    const __m256i v_xor = _mm256_set1_epi8(static_cast<char>(0x80)); (void)v_xor; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()}; \
    for (uint32_t b = 0u; b < nb; ++b) { \
        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs)); \
        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs)); \
        __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs)); \
        __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs)); \
        if constexpr (IS_VNNI) { \
            w0 = _mm256_xor_si256(w0, v_xor); w1 = _mm256_xor_si256(w1, v_xor); \
            w2 = _mm256_xor_si256(w2, v_xor); w3 = _mm256_xor_si256(w3, v_xor); \
        } \
        const __m128 vd = cvt_f16x4_avx2(b0[b].d, b1[b].d, b2[b].d, b3[b].d); \
        for (uint32_t m = 0u; m < m_cnt; ++m) { \
            const BlockQ8_1& aq = a_rows[m][b]; \
            if (aq.d == 0.0f) continue; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            __m128i d4; \
            if constexpr (IS_VNNI) { \
                d4 = _mm_sub_epi32(hsum256_x4_epi32_avx2( \
                    _mm256_dpbusd_epi32(zero, w0, av), _mm256_dpbusd_epi32(zero, w1, av), \
                    _mm256_dpbusd_epi32(zero, w2, av), _mm256_dpbusd_epi32(zero, w3, av)), \
                    _mm_set1_epi32(128 * (aq.sum_q0 + aq.sum_q1))); \
            } else { \
                d4 = hsum256_x4_epi32_avx2( \
                    dot_s8_s8_avx2(w0, av, ones16), dot_s8_s8_avx2(w1, av, ones16), \
                    dot_s8_s8_avx2(w2, av, ones16), dot_s8_s8_avx2(w3, av, ones16)); \
            } \
            acc[m] = _mm_fmadd_ps(_mm_mul_ps(vd, _mm_set1_ps(aq.d)), _mm_cvtepi32_ps(d4), acc[m]); \
        } \
    } \
    for (uint32_t m = 0u; m < m_cnt; ++m) _mm_storeu_ps(out[m], acc[m]); \
}

SI_DEF_Q8_0_4X4(vec_dot_q8_0_q8_1_4x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", true)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_Q8_0_4X4(vec_dot_q8_0_q8_1_4x4_avxvnni, "avx2,avxvnni,fma,f16c", true)
#endif
SI_DEF_Q8_0_4X4(vec_dot_q8_0_q8_1_4x4_avx2, "avx2,fma,f16c", false)
#undef SI_DEF_Q8_0_4X4

#define SI_DEF_Q8_0_MX4(FN_NAME, TARGET_ATTR, IS_VNNI) \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME(const BlockQ8_1* a_blk_major, uint32_t m_stride, uint32_t m_cnt, uint32_t nb, \
                    const void* r0, const void* r1, const void* r2, const void* r3, float out[][4]) noexcept { \
    const auto* b0 = static_cast<const BlockQ8_0*>(r0); \
    const auto* b1 = static_cast<const BlockQ8_0*>(r1); \
    const auto* b2 = static_cast<const BlockQ8_0*>(r2); \
    const auto* b3 = static_cast<const BlockQ8_0*>(r3); \
    const __m256i v_xor = _mm256_set1_epi8(static_cast<char>(0x80)); (void)v_xor; \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    alignas(16) __m128 acc[16]; \
    for (uint32_t m = 0u; m < m_cnt; ++m) acc[m] = _mm_setzero_ps(); \
    for (uint32_t b = 0u; b < nb; ++b) { \
        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0[b].qs)); \
        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1[b].qs)); \
        __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2[b].qs)); \
        __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3[b].qs)); \
        if constexpr (IS_VNNI) { \
            w0 = _mm256_xor_si256(w0, v_xor); w1 = _mm256_xor_si256(w1, v_xor); \
            w2 = _mm256_xor_si256(w2, v_xor); w3 = _mm256_xor_si256(w3, v_xor); \
        } \
        const __m128 vd = cvt_f16x4_avx2(b0[b].d, b1[b].d, b2[b].d, b3[b].d); \
        const BlockQ8_1* a_b = a_blk_major + static_cast<std::size_t>(b) * m_stride; \
        for (uint32_t m = 0u; m < m_cnt; ++m) { \
            const BlockQ8_1& aq = a_b[m]; \
            if (aq.d == 0.0f) continue; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            __m128i d4; \
            if constexpr (IS_VNNI) { \
                d4 = _mm_sub_epi32(hsum256_x4_epi32_avx2( \
                    _mm256_dpbusd_epi32(zero, w0, av), _mm256_dpbusd_epi32(zero, w1, av), \
                    _mm256_dpbusd_epi32(zero, w2, av), _mm256_dpbusd_epi32(zero, w3, av)), \
                    _mm_set1_epi32(128 * (aq.sum_q0 + aq.sum_q1))); \
            } else { \
                d4 = hsum256_x4_epi32_avx2( \
                    dot_s8_s8_avx2(w0, av, ones16), dot_s8_s8_avx2(w1, av, ones16), \
                    dot_s8_s8_avx2(w2, av, ones16), dot_s8_s8_avx2(w3, av, ones16)); \
            } \
            acc[m] = _mm_fmadd_ps(_mm_mul_ps(vd, _mm_set1_ps(aq.d)), _mm_cvtepi32_ps(d4), acc[m]); \
        } \
    } \
    for (uint32_t m = 0u; m < m_cnt; ++m) _mm_storeu_ps(out[m], acc[m]); \
}

SI_DEF_Q8_0_MX4(vec_dot_q8_0_q8_1_mx4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", true)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_Q8_0_MX4(vec_dot_q8_0_q8_1_mx4_avxvnni, "avx2,avxvnni,fma,f16c", true)
#endif
SI_DEF_Q8_0_MX4(vec_dot_q8_0_q8_1_mx4_avx2, "avx2,fma,f16c", false)
#undef SI_DEF_Q8_0_MX4

#define SI_DEF_Q4_K_4X4(FN_NAME, TARGET_ATTR, DP_EXPR) \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb, \
                    const void* r0, const void* r1, const void* r2, const void* r3, float out[4][4]) noexcept { \
    const BlockQ4_K* rows[4] = { \
        static_cast<const BlockQ4_K*>(r0), static_cast<const BlockQ4_K*>(r1), \
        static_cast<const BlockQ4_K*>(r2), static_cast<const BlockQ4_K*>(r3), \
    }; \
    const __m256i m_lo = _mm256_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()}; \
    for (uint32_t b = 0u; b < nb; ++b) { \
        const __m128 vd = cvt_f16x4_avx2(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d); \
        const __m128 vm = cvt_f16x4_avx2(rows[0][b].dmin, rows[1][b].dmin, rows[2][b].dmin, rows[3][b].dmin); \
        /* Process one 32-elem sub-block at a time (4 YMM weights + 4 XMM acc + 2 XMM scales <= 14 regs, zero AVX2 spills!). */ \
        for (int g = 0; g < 4; ++g) { \
            const uint32_t s0 = static_cast<uint32_t>(g * 2); \
            const uint32_t s1 = s0 + 1u; \
            /* Low nibbles (sub-block s0) */ \
            { \
                uint8_t sc[4], mn[4]; \
                __m256i q[4]; \
                for (int r = 0; r < 4; ++r) { \
                    get_scale_min_k4(static_cast<int>(s0), rows[r][b].scales, sc[r], mn[r]); \
                    q[r] = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].qs + g * 32)), m_lo); \
                } \
                const __m128 v_dsc = _mm_mul_ps(vd, _mm_setr_ps(sc[0], sc[1], sc[2], sc[3])); \
                const __m128 v_dm  = _mm_mul_ps(vm, _mm_setr_ps(mn[0], mn[1], mn[2], mn[3])); \
                const uint32_t a_idx = (b << 3) + s0; \
                for (uint32_t m = 0u; m < m_cnt; ++m) { \
                    const BlockQ8_1& a = a_rows[m][a_idx]; \
                    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs)); \
                    const __m128 dp = _mm_cvtepi32_ps(hsum256_x4_epi32_avx2(DP_EXPR(q[0], av), DP_EXPR(q[1], av), DP_EXPR(q[2], av), DP_EXPR(q[3], av))); \
                    acc[m] = _mm_fmadd_ps(_mm_mul_ps(v_dsc, _mm_set1_ps(a.d)), dp, _mm_fnmadd_ps(v_dm, _mm_set1_ps(a.s), acc[m])); \
                } \
            } \
            /* High nibbles (sub-block s1) */ \
            { \
                uint8_t sc[4], mn[4]; \
                __m256i q[4]; \
                for (int r = 0; r < 4; ++r) { \
                    get_scale_min_k4(static_cast<int>(s1), rows[r][b].scales, sc[r], mn[r]); \
                    q[r] = _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].qs + g * 32)), 4), m_lo); \
                } \
                const __m128 v_dsc = _mm_mul_ps(vd, _mm_setr_ps(sc[0], sc[1], sc[2], sc[3])); \
                const __m128 v_dm  = _mm_mul_ps(vm, _mm_setr_ps(mn[0], mn[1], mn[2], mn[3])); \
                const uint32_t a_idx = (b << 3) + s1; \
                for (uint32_t m = 0u; m < m_cnt; ++m) { \
                    const BlockQ8_1& a = a_rows[m][a_idx]; \
                    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs)); \
                    const __m128 dp = _mm_cvtepi32_ps(hsum256_x4_epi32_avx2(DP_EXPR(q[0], av), DP_EXPR(q[1], av), DP_EXPR(q[2], av), DP_EXPR(q[3], av))); \
                    acc[m] = _mm_fmadd_ps(_mm_mul_ps(v_dsc, _mm_set1_ps(a.d)), dp, _mm_fnmadd_ps(v_dm, _mm_set1_ps(a.s), acc[m])); \
                } \
            } \
        } \
    } \
    for (uint32_t m = 0u; m < m_cnt; ++m) _mm_storeu_ps(out[m], acc[m]); \
}

#define SI_DP_VNNI256(w, av) _mm256_dpbusd_epi32(zero, (w), (av))
#define SI_DP_AVX2(w, av)    _mm256_madd_epi16(_mm256_maddubs_epi16((w), (av)), ones16)
SI_DEF_Q4_K_4X4(vec_dot_q4_k_q8_1_4x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_VNNI256)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_Q4_K_4X4(vec_dot_q4_k_q8_1_4x4_avxvnni, "avx2,avxvnni,fma,f16c", SI_DP_VNNI256)
#endif
SI_DEF_Q4_K_4X4(vec_dot_q4_k_q8_1_4x4_avx2, "avx2,fma,f16c", SI_DP_AVX2)
#undef SI_DEF_Q4_K_4X4

// Unified 4x4 multi-token Q6_K micro-kernel (<=14 live vector regs, zero AVX2/AVX-VNNI spills).
#define SI_DEF_Q6_K_4X4(FN_NAME, TARGET_ATTR, DP_EXPR) \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb, \
                    const void* r0, const void* r1, const void* r2, const void* r3, float out[4][4]) noexcept { \
    const BlockQ6_K* rows[4] = { \
        static_cast<const BlockQ6_K*>(r0), static_cast<const BlockQ6_K*>(r1), \
        static_cast<const BlockQ6_K*>(r2), static_cast<const BlockQ6_K*>(r3), \
    }; \
    const __m256i m_lo4 = _mm256_set1_epi8(0x0F), m_hi2 = _mm256_set1_epi8(0x03); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()}; \
    for (uint32_t b = 0u; b < nb; ++b) { \
        const __m128 vd = cvt_f16x4_avx2(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d); \
        for (int n = 0; n < 2; ++n) { \
            for (int q_idx = 0; q_idx < 4; ++q_idx) { \
                __m256i q[4]; \
                float sc_lo[4], sc_hi[4]; \
                const int ql_off = n * 64 + ((q_idx & 1) ? 32 : 0); \
                const int qh_off = n * 32; \
                const int qh_sh  = q_idx * 2; \
                const bool hi_nib = (q_idx >= 2); \
                for (int r = 0; r < 4; ++r) { \
                    const __m256i qlv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].ql + ql_off)); \
                    const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[r][b].qh + qh_off)); \
                    const __m256i lo4 = _mm256_and_si256(hi_nib ? _mm256_srli_epi16(qlv, 4) : qlv, m_lo4); \
                    const __m256i hi2 = _mm256_and_si256(qh_sh ? _mm256_srli_epi16(qhv, qh_sh) : qhv, m_hi2); \
                    q[r] = _mm256_or_si256(lo4, _mm256_slli_epi16(hi2, 4)); \
                    const int8_t* scn = rows[r][b].scales + n * 8 + q_idx * 2; \
                    sc_lo[r] = static_cast<float>(scn[0]); \
                    sc_hi[r] = static_cast<float>(scn[1]); \
                } \
                const __m128 v_slo = _mm_mul_ps(vd, _mm_loadu_ps(sc_lo)); \
                const __m128 v_shi = _mm_mul_ps(vd, _mm_loadu_ps(sc_hi)); \
                const uint32_t a_idx = (b << 3) + static_cast<uint32_t>(n * 4 + q_idx); \
                for (uint32_t m = 0u; m < m_cnt; ++m) { \
                    const BlockQ8_1& a = a_rows[m][a_idx]; \
                    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs)); \
                    const __m256i p0 = DP_EXPR(q[0], av); \
                    const __m256i p1 = DP_EXPR(q[1], av); \
                    const __m256i p2 = DP_EXPR(q[2], av); \
                    const __m256i p3 = DP_EXPR(q[3], av); \
                    const int32_t b0 = 32 * a.sum_q0, b1 = 32 * a.sum_q1; \
                    const __m128 dlo = _mm_cvtepi32_ps(_mm_setr_epi32( \
                        hsum128_epi32_avx2(_mm256_castsi256_si128(p0)) - b0, \
                        hsum128_epi32_avx2(_mm256_castsi256_si128(p1)) - b0, \
                        hsum128_epi32_avx2(_mm256_castsi256_si128(p2)) - b0, \
                        hsum128_epi32_avx2(_mm256_castsi256_si128(p3)) - b0)); \
                    const __m128 dhi = _mm_cvtepi32_ps(_mm_setr_epi32( \
                        hsum128_epi32_avx2(_mm256_extracti128_si256(p0, 1)) - b1, \
                        hsum128_epi32_avx2(_mm256_extracti128_si256(p1, 1)) - b1, \
                        hsum128_epi32_avx2(_mm256_extracti128_si256(p2, 1)) - b1, \
                        hsum128_epi32_avx2(_mm256_extracti128_si256(p3, 1)) - b1)); \
                    const __m128 vad = _mm_set1_ps(a.d); \
                    acc[m] = _mm_fmadd_ps(vad, _mm_fmadd_ps(v_slo, dlo, _mm_mul_ps(v_shi, dhi)), acc[m]); \
                } \
            } \
        } \
    } \
    for (uint32_t m = 0u; m < m_cnt; ++m) _mm_storeu_ps(out[m], acc[m]); \
}

SI_DEF_Q6_K_4X4(vec_dot_q6_k_q8_1_4x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_VNNI256)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_Q6_K_4X4(vec_dot_q6_k_q8_1_4x4_avxvnni, "avx2,avxvnni,fma,f16c", SI_DP_VNNI256)
#endif
SI_DEF_Q6_K_4X4(vec_dot_q6_k_q8_1_4x4_avx2, "avx2,fma,f16c", SI_DP_AVX2)
#undef SI_DEF_Q6_K_4X4

// Unified 256-bit Q5_K Q8_1 1-row, 4-row (x4), and 4x4 multi-token kernels (AVX-512 VNNI / AVX-VNNI / AVX2).
#define SI_DEF_Q5_K_Q8_1(SFX, TARGET_ATTR, DP_EXPR) \
__attribute__((target(TARGET_ATTR))) \
static float vec_dot_q5_k_q8_1_##SFX(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* blks = static_cast<const BlockQ5_K*>(b_row); \
    const __m256i m_lo = _mm256_set1_epi8(0x0F), v16 = _mm256_set1_epi8(16); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    float total = 0.0f; \
    for (uint32_t b = 0u; b < nb; ++b) { \
        const float d = _cvtsh_ss(blks[b].d), dmin = _cvtsh_ss(blks[b].dmin); \
        const BlockQ8_1* ab = a + (b << 3); \
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qh)); \
        float blk_acc = 0.0f, min_acc = 0.0f; \
        for (int g = 0; g < 4; ++g) { \
            const int s0 = g * 2, s1 = s0 + 1; \
            uint8_t sc0, m0, sc1, m1; \
            get_scale_min_k4(s0, blks[b].scales, sc0, m0); \
            get_scale_min_k4(s1, blks[b].scales, sc1, m1); \
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[b].qs + g * 32)); \
            const __m256i mu0 = _mm256_set1_epi8(static_cast<char>(1u << s0)); \
            const __m256i mu1 = _mm256_set1_epi8(static_cast<char>(1u << s1)); \
            const __m256i h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mu0), mu0), v16); \
            const __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mu1), mu1), v16); \
            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(raw, m_lo), h0); \
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m_lo), h1); \
            const int32_t dp0 = hsum256_epi32_avx2(DP_EXPR(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s0].qs)))); \
            const int32_t dp1 = hsum256_epi32_avx2(DP_EXPR(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s1].qs)))); \
            blk_acc += ab[s0].d * static_cast<float>(static_cast<int32_t>(sc0) * dp0) + \
                       ab[s1].d * static_cast<float>(static_cast<int32_t>(sc1) * dp1); \
            min_acc += static_cast<float>(m0) * ab[s0].s + static_cast<float>(m1) * ab[s1].s; \
        } \
        total += d * blk_acc - dmin * min_acc; \
    } \
    return total; \
} \
__attribute__((target(TARGET_ATTR))) \
static void vec_dot_q5_k_q8_1_4x4_##SFX(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb, \
                                        const void* r0, const void* r1, const void* r2, const void* r3, \
                                        float out[4][4]) noexcept { \
    const BlockQ5_K* rows[4] = { \
        static_cast<const BlockQ5_K*>(r0), static_cast<const BlockQ5_K*>(r1), \
        static_cast<const BlockQ5_K*>(r2), static_cast<const BlockQ5_K*>(r3), \
    }; \
    const __m256i m_lo = _mm256_set1_epi8(0x0F), v16 = _mm256_set1_epi8(16); \
    const __m256i zero = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()}; \
    for (uint32_t b = 0u; b < nb; ++b) { \
        const __m128 vd = cvt_f16x4_avx2(rows[0][b].d, rows[1][b].d, rows[2][b].d, rows[3][b].d); \
        const __m128 vm = cvt_f16x4_avx2(rows[0][b].dmin, rows[1][b].dmin, rows[2][b].dmin, rows[3][b].dmin); \
        const __m256i qh_b[4] = { \
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[0][b].qh)), \
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[1][b].qh)), \
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[2][b].qh)), \
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[3][b].qh)), \
        }; \
        for (int g = 0; g < 4; ++g) { \
            const __m256i raw_g[4] = { \
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[0][b].qs + g * 32)), \
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[1][b].qs + g * 32)), \
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[2][b].qs + g * 32)), \
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[3][b].qs + g * 32)), \
            }; \
            for (int half = 0; half < 2; ++half) { \
                const uint32_t s = static_cast<uint32_t>(g * 2 + half); \
                const __m256i mu = _mm256_set1_epi8(static_cast<char>(1u << s)); \
                uint8_t sc[4], mn[4]; \
                __m256i q[4]; \
                for (int r = 0; r < 4; ++r) { \
                    get_scale_min_k4(static_cast<int>(s), rows[r][b].scales, sc[r], mn[r]); \
                    const __m256i lo4 = _mm256_and_si256(half ? _mm256_srli_epi16(raw_g[r], 4) : raw_g[r], m_lo); \
                    const __m256i hi1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_b[r], mu), mu), v16); \
                    q[r] = _mm256_or_si256(lo4, hi1); \
                } \
                const __m128 v_dsc = _mm_mul_ps(vd, _mm_setr_ps(sc[0], sc[1], sc[2], sc[3])); \
                const __m128 v_dm  = _mm_mul_ps(vm, _mm_setr_ps(mn[0], mn[1], mn[2], mn[3])); \
                const uint32_t a_idx = (b << 3) + s; \
                for (uint32_t m = 0u; m < m_cnt; ++m) { \
                    const BlockQ8_1& a = a_rows[m][a_idx]; \
                    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs)); \
                    const __m128 dp = _mm_cvtepi32_ps(hsum256_x4_epi32_avx2(DP_EXPR(q[0], av), DP_EXPR(q[1], av), DP_EXPR(q[2], av), DP_EXPR(q[3], av))); \
                    acc[m] = _mm_fmadd_ps(_mm_mul_ps(v_dsc, _mm_set1_ps(a.d)), dp, _mm_fnmadd_ps(v_dm, _mm_set1_ps(a.s), acc[m])); \
                } \
            } \
        } \
    } \
    for (uint32_t m = 0u; m < m_cnt; ++m) _mm_storeu_ps(out[m], acc[m]); \
}

SI_DEF_Q5_K_Q8_1(avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_VNNI256)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_Q5_K_Q8_1(avxvnni, "avx2,avxvnni,fma,f16c", SI_DP_VNNI256)
#endif
SI_DEF_Q5_K_Q8_1(avx2, "avx2,fma,f16c", SI_DP_AVX2)
#undef SI_DEF_Q5_K_Q8_1
#undef SI_DP_VNNI256
#undef SI_DP_AVX2

} // namespace
#endif

#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
namespace {
using rad_ggml_tbl::rad_ggml_iq3xxs_grid;
using rad_ggml_tbl::rad_ggml_ksigns_iq2xs;

#define SI_DEF_IQ3_XXS_Q8_1(FN_1, FN_X4, TARGET_ATTR, DP_EXPR) \
__attribute__((target(TARGET_ATTR))) \
static float FN_1(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* bp = static_cast<const uint8_t*>(b_row); \
    const __m256i shuf_s = _mm256_setr_epi8( \
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, \
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3); \
    const __m256i bit_m = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL)); \
    const __m256i ones8 = _mm256_set1_epi8(1); \
    const __m256i zero  = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    float total = 0.0f; \
    for (uint32_t blk = 0u; blk < nb; ++blk) { \
        const uint8_t* b = bp + static_cast<std::size_t>(blk) * 98u; \
        uint16_t d16; std::memcpy(&d16, b, 2); \
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16))); \
        float blk_acc = 0.0f; \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const BlockQ8_1& aq = a[(blk << 3) + u]; \
            if (aq.d == 0.0f) continue; \
            uint32_t aux; std::memcpy(&aux, b + 66u + (u << 2), 4); \
            const uint8_t* qsp = b + 2u + (u << 3); \
            const __m256i u_grid = _mm256_setr_epi32( \
                static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[0]]), \
                static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[1]]), \
                static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[2]]), \
                static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[3]]), \
                static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[4]]), \
                static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[5]]), \
                static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[6]]), \
                static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[7]])); \
            const uint32_t smask = \
                static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[aux & 127u]) | \
                (static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[(aux >> 7) & 127u]) << 8) | \
                (static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[(aux >> 14) & 127u]) << 16) | \
                (static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[(aux >> 21) & 127u]) << 24); \
            const __m256i sb = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(smask)), shuf_s); \
            const __m256i spm1 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, bit_m), bit_m), ones8); \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const __m256i dp = DP_EXPR(u_grid, _mm256_sign_epi8(av, spm1)); \
            const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(dp), _mm256_extracti128_si256(dp, 1)); \
            const __m128i s64  = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2))); \
            const int32_t dot_i = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1)))); \
            blk_acc += (0.5f + static_cast<float>(aux >> 28)) * aq.d * static_cast<float>(dot_i); \
        } \
        total += (0.5f * d) * blk_acc; \
    } \
    return total; \
} \
__attribute__((target(TARGET_ATTR))) \
static void FN_X4(const BlockQ8_1* a, \
                  const void* r0, const void* r1, const void* r2, const void* r3, \
                  uint32_t k, float out[4]) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* bp0 = static_cast<const uint8_t*>(r0); \
    const auto* bp1 = static_cast<const uint8_t*>(r1); \
    const auto* bp2 = static_cast<const uint8_t*>(r2); \
    const auto* bp3 = static_cast<const uint8_t*>(r3); \
    const __m256i shuf_s = _mm256_setr_epi8( \
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, \
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3); \
    const __m256i bit_m = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL)); \
    const __m256i ones8 = _mm256_set1_epi8(1); \
    const __m256i zero  = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    const __m128 half_v = _mm_set1_ps(0.5f); \
    __m128 acc = _mm_setzero_ps(); \
    auto dp_unit = [&](const uint8_t* b, uint32_t u, const __m256i& av, uint32_t& aux_out) __attribute__((always_inline, target(TARGET_ATTR))) -> __m128i { \
        uint32_t aux; std::memcpy(&aux, b + 66u + (u << 2), 4); \
        aux_out = aux; \
        const uint8_t* qsp = b + 2u + (u << 3); \
        const __m256i u_grid = _mm256_setr_epi32( \
            static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[0]]), \
            static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[1]]), \
            static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[2]]), \
            static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[3]]), \
            static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[4]]), \
            static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[5]]), \
            static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[6]]), \
            static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[7]])); \
        const uint32_t smask = \
            static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[aux & 127u]) | \
            (static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[(aux >> 7) & 127u]) << 8) | \
            (static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[(aux >> 14) & 127u]) << 16) | \
            (static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[(aux >> 21) & 127u]) << 24); \
        const __m256i sb = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(smask)), shuf_s); \
        const __m256i spm1 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, bit_m), bit_m), ones8); \
        const __m256i dp = DP_EXPR(u_grid, _mm256_sign_epi8(av, spm1)); \
        return _mm_add_epi32(_mm256_castsi256_si128(dp), _mm256_extracti128_si256(dp, 1)); \
    }; \
    for (uint32_t blk = 0u; blk < nb; ++blk) { \
        const std::size_t off = static_cast<std::size_t>(blk) * 98u; \
        const uint8_t* b0 = bp0 + off; const uint8_t* b1 = bp1 + off; \
        const uint8_t* b2 = bp2 + off; const uint8_t* b3 = bp3 + off; \
        uint16_t d0, d1, d2, d3; \
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); \
        std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
        const __m128 d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_setr_epi16( \
            static_cast<short>(d0), static_cast<short>(d1), static_cast<short>(d2), static_cast<short>(d3), 0, 0, 0, 0)), half_v); \
        __m128 blk_acc = _mm_setzero_ps(); \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const BlockQ8_1& aq = a[(blk << 3) + u]; \
            if (aq.d == 0.0f) continue; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            uint32_t aux0, aux1, aux2, aux3; \
            const __m128i s0 = dp_unit(b0, u, av, aux0); \
            const __m128i s1 = dp_unit(b1, u, av, aux1); \
            const __m128i s2 = dp_unit(b2, u, av, aux2); \
            const __m128i s3 = dp_unit(b3, u, av, aux3); \
            const __m128 dots4 = _mm_cvtepi32_ps(hsum4x4_128(s0, s1, s2, s3)); \
            const __m128 sc4 = _mm_add_ps(_mm_setr_ps( \
                static_cast<float>(aux0 >> 28), static_cast<float>(aux1 >> 28), \
                static_cast<float>(aux2 >> 28), static_cast<float>(aux3 >> 28)), half_v); \
            blk_acc = _mm_fmadd_ps(_mm_mul_ps(dots4, sc4), _mm_set1_ps(aq.d), blk_acc); \
        } \
        acc = _mm_fmadd_ps(blk_acc, d4, acc); \
    } \
    _mm_storeu_ps(out, acc); \
}

#define SI_DP_IQ3_VNNI(w, av) _mm256_dpbusd_epi32(zero, (w), (av))
#define SI_DP_IQ3_AVX2(w, av) _mm256_madd_epi16(_mm256_maddubs_epi16((w), (av)), ones16)
SI_DEF_IQ3_XXS_Q8_1(vec_dot_iq3_xxs_q8_1_avx512vnni, vec_dot_iq3_xxs_q8_1_x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_IQ3_VNNI)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_IQ3_XXS_Q8_1(vec_dot_iq3_xxs_q8_1_avxvnni, vec_dot_iq3_xxs_q8_1_x4_avxvnni, "avx2,avxvnni,fma,f16c", SI_DP_IQ3_VNNI)
#endif
SI_DEF_IQ3_XXS_Q8_1(vec_dot_iq3_xxs_q8_1_avx2, vec_dot_iq3_xxs_q8_1_x4_avx2, "avx2,fma,f16c", SI_DP_IQ3_AVX2)
#undef SI_DEF_IQ3_XXS_Q8_1
#undef SI_DP_IQ3_VNNI
#undef SI_DP_IQ3_AVX2

#define SI_DEF_IQ4_XS_Q8_1_VNNI(FN_1, FN_X4, TARGET_ATTR) \
__attribute__((target(TARGET_ATTR))) \
static float FN_1(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* bp = static_cast<const uint8_t*>(b_row); \
    const __m128i lut_u8 = _mm_setr_epi8( \
        1, 24, 45, 63, 79, 93, 106, 118, \
        static_cast<char>(129), static_cast<char>(141), static_cast<char>(153), static_cast<char>(166), \
        static_cast<char>(181), static_cast<char>(197), static_cast<char>(217), static_cast<char>(241)); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); \
    float total = 0.0f; \
    for (uint32_t blk = 0u; blk < nb; ++blk) { \
        const uint8_t* b = bp + static_cast<std::size_t>(blk) * 136u; \
        uint16_t d16, sh; std::memcpy(&d16, b, 2); std::memcpy(&sh, b + 2, 2); \
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16))); \
        const uint8_t* sl = b + 4; \
        float blk_acc = 0.0f; \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const BlockQ8_1& aq = a[(blk << 3) + u]; \
            if (aq.d == 0.0f) continue; \
            const int ls = ((sl[u >> 1] >> (4u * (u & 1u))) & 0x0Fu) | (((sh >> (2u * u)) & 3u) << 4); \
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8u + (u << 4))); \
            const __m128i ql = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo)); \
            const __m128i qh = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)); \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const __m256i dp = _mm256_dpbusd_epi32(zero, _mm256_set_m128i(qh, ql), av); \
            const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(dp), _mm256_extracti128_si256(dp, 1)); \
            const __m128i s64  = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2))); \
            const int32_t dot_i = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1)))) - 128 * (aq.sum_q0 + aq.sum_q1); \
            blk_acc += static_cast<float>(ls - 32) * aq.d * static_cast<float>(dot_i); \
        } \
        total += d * blk_acc; \
    } \
    return total; \
} \
__attribute__((target(TARGET_ATTR))) \
static void FN_X4(const BlockQ8_1* a, \
                  const void* r0, const void* r1, const void* r2, const void* r3, \
                  uint32_t k, float out[4]) noexcept { \
    const uint32_t nb = k >> 8; \
    const auto* bp0 = static_cast<const uint8_t*>(r0); \
    const auto* bp1 = static_cast<const uint8_t*>(r1); \
    const auto* bp2 = static_cast<const uint8_t*>(r2); \
    const auto* bp3 = static_cast<const uint8_t*>(r3); \
    const __m128i lut_u8 = _mm_setr_epi8( \
        1, 24, 45, 63, 79, 93, 106, 118, \
        static_cast<char>(129), static_cast<char>(141), static_cast<char>(153), static_cast<char>(166), \
        static_cast<char>(181), static_cast<char>(197), static_cast<char>(217), static_cast<char>(241)); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); \
    __m128 acc = _mm_setzero_ps(); \
    auto dp_unit = [&](const uint8_t* qp, const __m256i& av) __attribute__((always_inline, target(TARGET_ATTR))) -> __m128i { \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp)); \
        const __m128i ql = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo)); \
        const __m128i qh = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)); \
        const __m256i dp = _mm256_dpbusd_epi32(zero, _mm256_set_m128i(qh, ql), av); \
        return _mm_add_epi32(_mm256_castsi256_si128(dp), _mm256_extracti128_si256(dp, 1)); \
    }; \
    for (uint32_t blk = 0u; blk < nb; ++blk) { \
        const std::size_t off = static_cast<std::size_t>(blk) * 136u; \
        const uint8_t* b0 = bp0 + off; const uint8_t* b1 = bp1 + off; \
        const uint8_t* b2 = bp2 + off; const uint8_t* b3 = bp3 + off; \
        uint16_t d0, d1, d2, d3, sh0, sh1, sh2, sh3; \
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
        std::memcpy(&sh0, b0 + 2, 2); std::memcpy(&sh1, b1 + 2, 2); std::memcpy(&sh2, b2 + 2, 2); std::memcpy(&sh3, b3 + 2, 2); \
        const __m128 d4 = _mm_cvtph_ps(_mm_setr_epi16( \
            static_cast<short>(d0), static_cast<short>(d1), static_cast<short>(d2), static_cast<short>(d3), 0, 0, 0, 0)); \
        __m128 blk_acc = _mm_setzero_ps(); \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const BlockQ8_1& aq = a[(blk << 3) + u]; \
            if (aq.d == 0.0f) continue; \
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)); \
            const uint32_t qoff = 8u + (u << 4); \
            const __m128i s0 = dp_unit(b0 + qoff, av); \
            const __m128i s1 = dp_unit(b1 + qoff, av); \
            const __m128i s2 = dp_unit(b2 + qoff, av); \
            const __m128i s3 = dp_unit(b3 + qoff, av); \
            const __m128i dots4 = _mm_sub_epi32(hsum4x4_128(s0, s1, s2, s3), _mm_set1_epi32(128 * (aq.sum_q0 + aq.sum_q1))); \
            const uint32_t sl_i = 4u + (u >> 1), sl_s = 4u * (u & 1u), sh_s = 2u * u; \
            const int ls0 = (((b0[sl_i] >> sl_s) & 0x0Fu) | (((sh0 >> sh_s) & 3u) << 4)) - 32; \
            const int ls1 = (((b1[sl_i] >> sl_s) & 0x0Fu) | (((sh1 >> sh_s) & 3u) << 4)) - 32; \
            const int ls2 = (((b2[sl_i] >> sl_s) & 0x0Fu) | (((sh2 >> sh_s) & 3u) << 4)) - 32; \
            const int ls3 = (((b3[sl_i] >> sl_s) & 0x0Fu) | (((sh3 >> sh_s) & 3u) << 4)) - 32; \
            const __m128 sc4 = _mm_cvtepi32_ps(_mm_setr_epi32(ls0, ls1, ls2, ls3)); \
            blk_acc = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(dots4), sc4), _mm_set1_ps(aq.d), blk_acc); \
        } \
        acc = _mm_fmadd_ps(blk_acc, d4, acc); \
    } \
    _mm_storeu_ps(out, acc); \
}

SI_DEF_IQ4_XS_Q8_1_VNNI(vec_dot_iq4_xs_q8_1_avx512vnni, vec_dot_iq4_xs_q8_1_x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_IQ4_XS_Q8_1_VNNI(vec_dot_iq4_xs_q8_1_avxvnni, vec_dot_iq4_xs_q8_1_x4_avxvnni, "avx2,avxvnni,fma,f16c")
#endif
#undef SI_DEF_IQ4_XS_Q8_1_VNNI

// Overflow-free AVX2 (no VNNI) IQ4_XS: abs(kvalues) in [1..127] -> max maddubs pair = 2*127*127 = 32258 < 32767!
__attribute__((target("avx2,fma,f16c")))
static float vec_dot_iq4_xs_q8_1_avx2(const BlockQ8_1* a, const void* b_row, uint32_t k) noexcept {
    const uint32_t nb = k >> 8;
    const auto* bp = static_cast<const uint8_t*>(b_row);
    const __m128i abs_lut = _mm_setr_epi8(127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113);
    const __m128i sgn_lut = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float total = 0.0f;
    for (uint32_t blk = 0u; blk < nb; ++blk) {
        const uint8_t* b = bp + static_cast<std::size_t>(blk) * 136u;
        uint16_t d16, sh; std::memcpy(&d16, b, 2); std::memcpy(&sh, b + 2, 2);
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16)));
        const uint8_t* sl = b + 4;
        float blk_acc = 0.0f;
        for (uint32_t u = 0u; u < 8u; ++u) {
            const BlockQ8_1& aq = a[(blk << 3) + u];
            if (aq.d == 0.0f) continue;
            const int ls = ((sl[u >> 1] >> (4u * (u & 1u))) & 0x0Fu) | (((sh >> (2u * u)) & 3u) << 4);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8u + (u << 4)));
            const __m128i nl = _mm_and_si128(raw, m_lo);
            const __m128i nh = _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo);
            const __m256i abs_w = _mm256_set_m128i(_mm_shuffle_epi8(abs_lut, nh), _mm_shuffle_epi8(abs_lut, nl));
            const __m256i sgn_w = _mm256_set_m128i(_mm_shuffle_epi8(sgn_lut, nh), _mm_shuffle_epi8(sgn_lut, nl));
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs));
            const __m256i dp = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(av, sgn_w)), ones16);
            const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(dp), _mm256_extracti128_si256(dp, 1));
            const __m128i s64  = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
            const int32_t dot_i = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1))));
            blk_acc += static_cast<float>(ls - 32) * aq.d * static_cast<float>(dot_i);
        }
        total += d * blk_acc;
    }
    return total;
}

__attribute__((target("avx2,fma,f16c")))
static void vec_dot_iq4_xs_q8_1_x4_avx2(const BlockQ8_1* a,
                                        const void* r0, const void* r1, const void* r2, const void* r3,
                                        uint32_t k, float out[4]) noexcept {
    const uint32_t nb = k >> 8;
    const auto* bp0 = static_cast<const uint8_t*>(r0);
    const auto* bp1 = static_cast<const uint8_t*>(r1);
    const auto* bp2 = static_cast<const uint8_t*>(r2);
    const auto* bp3 = static_cast<const uint8_t*>(r3);
    const __m128i abs_lut = _mm_setr_epi8(127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113);
    const __m128i sgn_lut = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc = _mm_setzero_ps();
    auto dp_unit = [&](const uint8_t* qp, const __m256i& av) __attribute__((always_inline, target("avx2,fma,f16c"))) -> __m128i {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
        const __m128i nl = _mm_and_si128(raw, m_lo);
        const __m128i nh = _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo);
        const __m256i abs_w = _mm256_set_m128i(_mm_shuffle_epi8(abs_lut, nh), _mm_shuffle_epi8(abs_lut, nl));
        const __m256i sgn_w = _mm256_set_m128i(_mm_shuffle_epi8(sgn_lut, nh), _mm_shuffle_epi8(sgn_lut, nl));
        const __m256i dp = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(av, sgn_w)), ones16);
        return _mm_add_epi32(_mm256_castsi256_si128(dp), _mm256_extracti128_si256(dp, 1));
    };
    for (uint32_t blk = 0u; blk < nb; ++blk) {
        const std::size_t off = static_cast<std::size_t>(blk) * 136u;
        const uint8_t* b0 = bp0 + off; const uint8_t* b1 = bp1 + off;
        const uint8_t* b2 = bp2 + off; const uint8_t* b3 = bp3 + off;
        uint16_t d0, d1, d2, d3, sh0, sh1, sh2, sh3;
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2);
        std::memcpy(&sh0, b0 + 2, 2); std::memcpy(&sh1, b1 + 2, 2); std::memcpy(&sh2, b2 + 2, 2); std::memcpy(&sh3, b3 + 2, 2);
        const __m128 d4 = _mm_cvtph_ps(_mm_setr_epi16(
            static_cast<short>(d0), static_cast<short>(d1), static_cast<short>(d2), static_cast<short>(d3), 0, 0, 0, 0));
        __m128 blk_acc = _mm_setzero_ps();
        for (uint32_t u = 0u; u < 8u; ++u) {
            const BlockQ8_1& aq = a[(blk << 3) + u];
            if (aq.d == 0.0f) continue;
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs));
            const uint32_t qoff = 8u + (u << 4);
            const __m128i s0 = dp_unit(b0 + qoff, av);
            const __m128i s1 = dp_unit(b1 + qoff, av);
            const __m128i s2 = dp_unit(b2 + qoff, av);
            const __m128i s3 = dp_unit(b3 + qoff, av);
            const __m128i dots4 = hsum4x4_128(s0, s1, s2, s3);
            const uint32_t sl_i = 4u + (u >> 1), sl_s = 4u * (u & 1u), sh_s = 2u * u;
            const int ls0 = (((b0[sl_i] >> sl_s) & 0x0Fu) | (((sh0 >> sh_s) & 3u) << 4)) - 32;
            const int ls1 = (((b1[sl_i] >> sl_s) & 0x0Fu) | (((sh1 >> sh_s) & 3u) << 4)) - 32;
            const int ls2 = (((b2[sl_i] >> sl_s) & 0x0Fu) | (((sh2 >> sh_s) & 3u) << 4)) - 32;
            const int ls3 = (((b3[sl_i] >> sl_s) & 0x0Fu) | (((sh3 >> sh_s) & 3u) << 4)) - 32;
            const __m128 sc4 = _mm_cvtepi32_ps(_mm_setr_epi32(ls0, ls1, ls2, ls3));
            blk_acc = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(dots4), sc4), _mm_set1_ps(aq.d), blk_acc);
        }
        acc = _mm_fmadd_ps(blk_acc, d4, acc);
    }
    _mm_storeu_ps(out, acc);
}

// 4x4 IQ3_XXS (decodes each 32-elem weight unit ONCE across up to 4 Q8_1 tokens; <=14 live vector regs).
#define SI_DEF_IQ3_XXS_4X4(FN_4X4, TARGET_ATTR, DP_EXPR) \
__attribute__((target(TARGET_ATTR))) \
static void FN_4X4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb, \
                   const void* r0, const void* r1, const void* r2, const void* r3, \
                   float out[4][4]) noexcept { \
    const BlockQ8_1* const ap0 = a_rows[0]; \
    const BlockQ8_1* const ap1 = (m_cnt > 1u) ? a_rows[1] : ap0; \
    const BlockQ8_1* const ap2 = (m_cnt > 2u) ? a_rows[2] : ap0; \
    const BlockQ8_1* const ap3 = (m_cnt > 3u) ? a_rows[3] : ap0; \
    const uint8_t* const bps[4] = { \
        static_cast<const uint8_t*>(r0), static_cast<const uint8_t*>(r1), \
        static_cast<const uint8_t*>(r2), static_cast<const uint8_t*>(r3) \
    }; \
    const __m256i shuf_s = _mm256_setr_epi8( \
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, \
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3); \
    const __m256i bit_m = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL)); \
    const __m256i ones8 = _mm256_set1_epi8(1); \
    const __m256i zero  = _mm256_setzero_si256(); (void)zero; \
    const __m256i ones16 = _mm256_set1_epi16(1); (void)ones16; \
    if (m_cnt == 2u) { \
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(); \
        auto dot_row_2 = [&](const uint8_t* b, uint32_t u, const __m256i& av0, const __m256i& av1, \
                             __m128i& s0_out, __m128i& s1_out, uint32_t& aux_out) __attribute__((always_inline, target(TARGET_ATTR))) { \
            uint32_t aux; std::memcpy(&aux, b + 66u + (u << 2), 4); \
            aux_out = aux; \
            const uint8_t* qsp = b + 2u + (u << 3); \
            const __m256i u_grid = _mm256_setr_epi32( \
                static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[0]]), static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[1]]), \
                static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[2]]), static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[3]]), \
                static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[4]]), static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[5]]), \
                static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[6]]), static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[7]])); \
            const uint32_t smask = \
                static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[aux & 127u]) | \
                (static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[(aux >> 7) & 127u]) << 8) | \
                (static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[(aux >> 14) & 127u]) << 16) | \
                (static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[(aux >> 21) & 127u]) << 24); \
            const __m256i sb = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(smask)), shuf_s); \
            const __m256i spm1 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, bit_m), bit_m), ones8); \
            const __m256i dp0 = DP_EXPR(u_grid, _mm256_sign_epi8(av0, spm1)); \
            const __m256i dp1 = DP_EXPR(u_grid, _mm256_sign_epi8(av1, spm1)); \
            s0_out = _mm_add_epi32(_mm256_castsi256_si128(dp0), _mm256_extracti128_si256(dp0, 1)); \
            s1_out = _mm_add_epi32(_mm256_castsi256_si128(dp1), _mm256_extracti128_si256(dp1, 1)); \
        }; \
        const __m128 half_v = _mm_set1_ps(0.5f); \
        for (uint32_t blk = 0u; blk < nb; ++blk) { \
            const std::size_t off = static_cast<std::size_t>(blk) * 98u; \
            const uint8_t* b0 = bps[0] + off; const uint8_t* b1 = bps[1] + off; \
            const uint8_t* b2 = bps[2] + off; const uint8_t* b3 = bps[3] + off; \
            uint16_t d0, d1, d2, d3; \
            std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
            const __m128 d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_setr_epi16( \
                static_cast<short>(d0), static_cast<short>(d1), static_cast<short>(d2), static_cast<short>(d3), 0, 0, 0, 0)), half_v); \
            __m128 ba0 = _mm_setzero_ps(), ba1 = _mm_setzero_ps(); \
            for (uint32_t u = 0u; u < 8u; ++u) { \
                const uint32_t bu = (blk << 3) + u; \
                const __m256i av0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap0[bu].qs)); \
                const __m256i av1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap1[bu].qs)); \
                __m128i r00, r01, r10, r11, r20, r21, r30, r31; \
                uint32_t aux0, aux1, aux2, aux3; \
                dot_row_2(b0, u, av0, av1, r00, r01, aux0); \
                dot_row_2(b1, u, av0, av1, r10, r11, aux1); \
                dot_row_2(b2, u, av0, av1, r20, r21, aux2); \
                dot_row_2(b3, u, av0, av1, r30, r31, aux3); \
                const __m128 sc4 = _mm_add_ps(_mm_setr_ps( \
                    static_cast<float>(aux0 >> 28), static_cast<float>(aux1 >> 28), \
                    static_cast<float>(aux2 >> 28), static_cast<float>(aux3 >> 28)), half_v); \
                ba0 = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(hsum4x4_128(r00, r10, r20, r30)), sc4), _mm_set1_ps(ap0[bu].d), ba0); \
                ba1 = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(hsum4x4_128(r01, r11, r21, r31)), sc4), _mm_set1_ps(ap1[bu].d), ba1); \
            } \
            acc0 = _mm_fmadd_ps(ba0, d4, acc0); \
            acc1 = _mm_fmadd_ps(ba1, d4, acc1); \
        } \
        _mm_storeu_ps(out[0], acc0); \
        _mm_storeu_ps(out[1], acc1); \
        return; \
    } \
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps(); \
    auto dot_row_u = [&](const uint8_t* b, uint32_t u, uint32_t bu, const __m128& ad4) __attribute__((always_inline, target(TARGET_ATTR))) -> __m128 { \
        uint32_t aux; std::memcpy(&aux, b + 66u + (u << 2), 4); \
        const uint8_t* qsp = b + 2u + (u << 3); \
        const __m256i u_grid = _mm256_setr_epi32( \
            static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[0]]), static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[1]]), \
            static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[2]]), static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[3]]), \
            static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[4]]), static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[5]]), \
            static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[6]]), static_cast<int32_t>(rad_ggml_iq3xxs_grid[qsp[7]])); \
        const uint32_t smask = \
            static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[aux & 127u]) | \
            (static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[(aux >> 7) & 127u]) << 8) | \
            (static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[(aux >> 14) & 127u]) << 16) | \
            (static_cast<uint32_t>(rad_ggml_ksigns_iq2xs[(aux >> 21) & 127u]) << 24); \
        const __m256i sb = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(smask)), shuf_s); \
        const __m256i spm1 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, bit_m), bit_m), ones8); \
        const __m256i dp0 = DP_EXPR(u_grid, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap0[bu].qs)), spm1)); \
        const __m256i dp1 = DP_EXPR(u_grid, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap1[bu].qs)), spm1)); \
        const __m256i dp2 = DP_EXPR(u_grid, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap2[bu].qs)), spm1)); \
        const __m256i dp3 = DP_EXPR(u_grid, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap3[bu].qs)), spm1)); \
        const __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(dp0), _mm256_extracti128_si256(dp0, 1)); \
        const __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(dp1), _mm256_extracti128_si256(dp1, 1)); \
        const __m128i s2 = _mm_add_epi32(_mm256_castsi256_si128(dp2), _mm256_extracti128_si256(dp2, 1)); \
        const __m128i s3 = _mm_add_epi32(_mm256_castsi256_si128(dp3), _mm256_extracti128_si256(dp3, 1)); \
        const __m128 dots4 = _mm_cvtepi32_ps(hsum4x4_128(s0, s1, s2, s3)); \
        return _mm_mul_ps(_mm_mul_ps(dots4, ad4), _mm_set1_ps(0.5f + static_cast<float>(aux >> 28))); \
    }; \
    for (uint32_t blk = 0u; blk < nb; ++blk) { \
        const std::size_t off = static_cast<std::size_t>(blk) * 98u; \
        const uint8_t* b0 = bps[0] + off; const uint8_t* b1 = bps[1] + off; \
        const uint8_t* b2 = bps[2] + off; const uint8_t* b3 = bps[3] + off; \
        uint16_t d0, d1, d2, d3; \
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
        const __m128 d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_setr_epi16( \
            static_cast<short>(d0), static_cast<short>(d1), static_cast<short>(d2), static_cast<short>(d3), 0, 0, 0, 0)), _mm_set1_ps(0.5f)); \
        __m128 ba0 = _mm_setzero_ps(), ba1 = _mm_setzero_ps(), ba2 = _mm_setzero_ps(), ba3 = _mm_setzero_ps(); \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const uint32_t bu = (blk << 3) + u; \
            const __m128 ad4 = _mm_setr_ps(ap0[bu].d, ap1[bu].d, ap2[bu].d, ap3[bu].d); \
            ba0 = _mm_add_ps(ba0, dot_row_u(b0, u, bu, ad4)); \
            ba1 = _mm_add_ps(ba1, dot_row_u(b1, u, bu, ad4)); \
            ba2 = _mm_add_ps(ba2, dot_row_u(b2, u, bu, ad4)); \
            ba3 = _mm_add_ps(ba3, dot_row_u(b3, u, bu, ad4)); \
        } \
        acc0 = _mm_fmadd_ps(ba0, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(0,0,0,0)), acc0); \
        acc1 = _mm_fmadd_ps(ba1, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(1,1,1,1)), acc1); \
        acc2 = _mm_fmadd_ps(ba2, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(2,2,2,2)), acc2); \
        acc3 = _mm_fmadd_ps(ba3, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(3,3,3,3)), acc3); \
    } \
    _MM_TRANSPOSE4_PS(acc0, acc1, acc2, acc3); \
    _mm_storeu_ps(out[0], acc0); \
    if (m_cnt > 1u) _mm_storeu_ps(out[1], acc1); \
    if (m_cnt > 2u) _mm_storeu_ps(out[2], acc2); \
    if (m_cnt > 3u) _mm_storeu_ps(out[3], acc3); \
}

#define SI_DP_IQ3_4X4_VNNI(w, av) _mm256_dpbusd_epi32(zero, (w), (av))
#define SI_DP_IQ3_4X4_AVX2(w, av) _mm256_madd_epi16(_mm256_maddubs_epi16((w), (av)), ones16)
SI_DEF_IQ3_XXS_4X4(vec_dot_iq3_xxs_q8_1_4x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c", SI_DP_IQ3_4X4_VNNI)
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_IQ3_XXS_4X4(vec_dot_iq3_xxs_q8_1_4x4_avxvnni, "avx2,avxvnni,fma,f16c", SI_DP_IQ3_4X4_VNNI)
#endif
SI_DEF_IQ3_XXS_4X4(vec_dot_iq3_xxs_q8_1_4x4_avx2, "avx2,fma,f16c", SI_DP_IQ3_4X4_AVX2)
#undef SI_DEF_IQ3_XXS_4X4
#undef SI_DP_IQ3_4X4_VNNI
#undef SI_DP_IQ3_4X4_AVX2

// 4x4 IQ4_XS VNNI (decodes each 32-elem nibble block ONCE across up to 4 Q8_1 tokens; <=14 live vector regs).
#define SI_DEF_IQ4_XS_4X4_VNNI(FN_4X4, TARGET_ATTR) \
__attribute__((target(TARGET_ATTR))) \
static void FN_4X4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb, \
                   const void* r0, const void* r1, const void* r2, const void* r3, \
                   float out[4][4]) noexcept { \
    const BlockQ8_1* const ap0 = a_rows[0]; \
    const BlockQ8_1* const ap1 = (m_cnt > 1u) ? a_rows[1] : ap0; \
    const BlockQ8_1* const ap2 = (m_cnt > 2u) ? a_rows[2] : ap0; \
    const BlockQ8_1* const ap3 = (m_cnt > 3u) ? a_rows[3] : ap0; \
    const uint8_t* const bps[4] = { \
        static_cast<const uint8_t*>(r0), static_cast<const uint8_t*>(r1), \
        static_cast<const uint8_t*>(r2), static_cast<const uint8_t*>(r3) \
    }; \
    const __m128i lut_u8 = _mm_setr_epi8( \
        1, 24, 45, 63, 79, 93, 106, 118, \
        static_cast<char>(129), static_cast<char>(141), static_cast<char>(153), static_cast<char>(166), \
        static_cast<char>(181), static_cast<char>(197), static_cast<char>(217), static_cast<char>(241)); \
    const __m128i m_lo = _mm_set1_epi8(0x0F); \
    const __m256i zero = _mm256_setzero_si256(); \
    if (m_cnt == 2u) { \
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(); \
        auto dot_row_2 = [&](const uint8_t* qp, const __m256i& av0, const __m256i& av1, \
                             __m128i& s0_out, __m128i& s1_out) __attribute__((always_inline, target(TARGET_ATTR))) { \
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp)); \
            const __m128i ql = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo)); \
            const __m128i qh = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)); \
            const __m256i w256 = _mm256_set_m128i(qh, ql); \
            const __m256i dp0 = _mm256_dpbusd_epi32(zero, w256, av0); \
            const __m256i dp1 = _mm256_dpbusd_epi32(zero, w256, av1); \
            s0_out = _mm_add_epi32(_mm256_castsi256_si128(dp0), _mm256_extracti128_si256(dp0, 1)); \
            s1_out = _mm_add_epi32(_mm256_castsi256_si128(dp1), _mm256_extracti128_si256(dp1, 1)); \
        }; \
        for (uint32_t blk = 0u; blk < nb; ++blk) { \
            const std::size_t off = static_cast<std::size_t>(blk) * 136u; \
            const uint8_t* b0 = bps[0] + off; const uint8_t* b1 = bps[1] + off; \
            const uint8_t* b2 = bps[2] + off; const uint8_t* b3 = bps[3] + off; \
            uint16_t d0, d1, d2, d3, sh0, sh1, sh2, sh3; \
            std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
            std::memcpy(&sh0, b0 + 2, 2); std::memcpy(&sh1, b1 + 2, 2); std::memcpy(&sh2, b2 + 2, 2); std::memcpy(&sh3, b3 + 2, 2); \
            const __m128 d4 = _mm_cvtph_ps(_mm_setr_epi16( \
                static_cast<short>(d0), static_cast<short>(d1), static_cast<short>(d2), static_cast<short>(d3), 0, 0, 0, 0)); \
            __m128 ba0 = _mm_setzero_ps(), ba1 = _mm_setzero_ps(); \
            for (uint32_t u = 0u; u < 8u; ++u) { \
                const uint32_t bu = (blk << 3) + u; \
                const __m256i av0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap0[bu].qs)); \
                const __m256i av1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap1[bu].qs)); \
                const uint32_t qoff = 8u + (u << 4); \
                __m128i r00, r01, r10, r11, r20, r21, r30, r31; \
                dot_row_2(b0 + qoff, av0, av1, r00, r01); \
                dot_row_2(b1 + qoff, av0, av1, r10, r11); \
                dot_row_2(b2 + qoff, av0, av1, r20, r21); \
                dot_row_2(b3 + qoff, av0, av1, r30, r31); \
                const uint32_t sl_i = 4u + (u >> 1), sl_s = 4u * (u & 1u), sh_s = 2u * u; \
                const __m128 sc4 = _mm_cvtepi32_ps(_mm_setr_epi32( \
                    (((b0[sl_i] >> sl_s) & 0x0Fu) | (((sh0 >> sh_s) & 3u) << 4)) - 32, \
                    (((b1[sl_i] >> sl_s) & 0x0Fu) | (((sh1 >> sh_s) & 3u) << 4)) - 32, \
                    (((b2[sl_i] >> sl_s) & 0x0Fu) | (((sh2 >> sh_s) & 3u) << 4)) - 32, \
                    (((b3[sl_i] >> sl_s) & 0x0Fu) | (((sh3 >> sh_s) & 3u) << 4)) - 32)); \
                const __m128i b0v = _mm_set1_epi32(128 * (ap0[bu].sum_q0 + ap0[bu].sum_q1)); \
                const __m128i b1v = _mm_set1_epi32(128 * (ap1[bu].sum_q0 + ap1[bu].sum_q1)); \
                ba0 = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hsum4x4_128(r00, r10, r20, r30), b0v)), sc4), _mm_set1_ps(ap0[bu].d), ba0); \
                ba1 = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hsum4x4_128(r01, r11, r21, r31), b1v)), sc4), _mm_set1_ps(ap1[bu].d), ba1); \
            } \
            acc0 = _mm_fmadd_ps(ba0, d4, acc0); \
            acc1 = _mm_fmadd_ps(ba1, d4, acc1); \
        } \
        _mm_storeu_ps(out[0], acc0); \
        _mm_storeu_ps(out[1], acc1); \
        return; \
    } \
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps(); \
    auto dot_row_u = [&](const uint8_t* qp, int ls, uint32_t bu, const __m128i& bias4, const __m128& ad4) __attribute__((always_inline, target(TARGET_ATTR))) -> __m128 { \
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp)); \
        const __m128i ql = _mm_shuffle_epi8(lut_u8, _mm_and_si128(raw, m_lo)); \
        const __m128i qh = _mm_shuffle_epi8(lut_u8, _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)); \
        const __m256i w256 = _mm256_set_m128i(qh, ql); \
        const __m256i dp0 = _mm256_dpbusd_epi32(zero, w256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap0[bu].qs))); \
        const __m256i dp1 = _mm256_dpbusd_epi32(zero, w256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap1[bu].qs))); \
        const __m256i dp2 = _mm256_dpbusd_epi32(zero, w256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap2[bu].qs))); \
        const __m256i dp3 = _mm256_dpbusd_epi32(zero, w256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ap3[bu].qs))); \
        const __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(dp0), _mm256_extracti128_si256(dp0, 1)); \
        const __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(dp1), _mm256_extracti128_si256(dp1, 1)); \
        const __m128i s2 = _mm_add_epi32(_mm256_castsi256_si128(dp2), _mm256_extracti128_si256(dp2, 1)); \
        const __m128i s3 = _mm_add_epi32(_mm256_castsi256_si128(dp3), _mm256_extracti128_si256(dp3, 1)); \
        const __m128 dots4 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x4_128(s0, s1, s2, s3), bias4)); \
        return _mm_mul_ps(_mm_mul_ps(dots4, ad4), _mm_set1_ps(static_cast<float>(ls))); \
    }; \
    for (uint32_t blk = 0u; blk < nb; ++blk) { \
        const std::size_t off = static_cast<std::size_t>(blk) * 136u; \
        const uint8_t* b0 = bps[0] + off; const uint8_t* b1 = bps[1] + off; \
        const uint8_t* b2 = bps[2] + off; const uint8_t* b3 = bps[3] + off; \
        uint16_t d0, d1, d2, d3, sh0, sh1, sh2, sh3; \
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2); \
        std::memcpy(&sh0, b0 + 2, 2); std::memcpy(&sh1, b1 + 2, 2); std::memcpy(&sh2, b2 + 2, 2); std::memcpy(&sh3, b3 + 2, 2); \
        const __m128 d4 = _mm_cvtph_ps(_mm_setr_epi16( \
            static_cast<short>(d0), static_cast<short>(d1), static_cast<short>(d2), static_cast<short>(d3), 0, 0, 0, 0)); \
        __m128 ba0 = _mm_setzero_ps(), ba1 = _mm_setzero_ps(), ba2 = _mm_setzero_ps(), ba3 = _mm_setzero_ps(); \
        for (uint32_t u = 0u; u < 8u; ++u) { \
            const uint32_t bu = (blk << 3) + u; \
            const uint32_t qoff = 8u + (u << 4); \
            const __m128 ad4 = _mm_setr_ps(ap0[bu].d, ap1[bu].d, ap2[bu].d, ap3[bu].d); \
            const __m128i bias4 = _mm_setr_epi32( \
                128 * (ap0[bu].sum_q0 + ap0[bu].sum_q1), 128 * (ap1[bu].sum_q0 + ap1[bu].sum_q1), \
                128 * (ap2[bu].sum_q0 + ap2[bu].sum_q1), 128 * (ap3[bu].sum_q0 + ap3[bu].sum_q1)); \
            const uint32_t sl_i = 4u + (u >> 1), sl_s = 4u * (u & 1u), sh_s = 2u * u; \
            const int ls0 = (((b0[sl_i] >> sl_s) & 0x0Fu) | (((sh0 >> sh_s) & 3u) << 4)) - 32; \
            const int ls1 = (((b1[sl_i] >> sl_s) & 0x0Fu) | (((sh1 >> sh_s) & 3u) << 4)) - 32; \
            const int ls2 = (((b2[sl_i] >> sl_s) & 0x0Fu) | (((sh2 >> sh_s) & 3u) << 4)) - 32; \
            const int ls3 = (((b3[sl_i] >> sl_s) & 0x0Fu) | (((sh3 >> sh_s) & 3u) << 4)) - 32; \
            ba0 = _mm_add_ps(ba0, dot_row_u(b0 + qoff, ls0, bu, bias4, ad4)); \
            ba1 = _mm_add_ps(ba1, dot_row_u(b1 + qoff, ls1, bu, bias4, ad4)); \
            ba2 = _mm_add_ps(ba2, dot_row_u(b2 + qoff, ls2, bu, bias4, ad4)); \
            ba3 = _mm_add_ps(ba3, dot_row_u(b3 + qoff, ls3, bu, bias4, ad4)); \
        } \
        acc0 = _mm_fmadd_ps(ba0, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(0,0,0,0)), acc0); \
        acc1 = _mm_fmadd_ps(ba1, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(1,1,1,1)), acc1); \
        acc2 = _mm_fmadd_ps(ba2, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(2,2,2,2)), acc2); \
        acc3 = _mm_fmadd_ps(ba3, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(3,3,3,3)), acc3); \
    } \
    _MM_TRANSPOSE4_PS(acc0, acc1, acc2, acc3); \
    _mm_storeu_ps(out[0], acc0); \
    if (m_cnt > 1u) _mm_storeu_ps(out[1], acc1); \
    if (m_cnt > 2u) _mm_storeu_ps(out[2], acc2); \
    if (m_cnt > 3u) _mm_storeu_ps(out[3], acc3); \
}

SI_DEF_IQ4_XS_4X4_VNNI(vec_dot_iq4_xs_q8_1_4x4_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")
#if SI_HAS_AVXVNNI_TARGET
SI_DEF_IQ4_XS_4X4_VNNI(vec_dot_iq4_xs_q8_1_4x4_avxvnni, "avx2,avxvnni,fma,f16c")
#endif
#undef SI_DEF_IQ4_XS_4X4_VNNI

__attribute__((target("avx2,fma,f16c")))
static void vec_dot_iq4_xs_q8_1_4x4_avx2(const BlockQ8_1* const a_rows[4], uint32_t m_cnt, uint32_t nb,
                                         const void* r0, const void* r1, const void* r2, const void* r3,
                                         float out[4][4]) noexcept {
    const BlockQ8_1* const ap0 = a_rows[0];
    const BlockQ8_1* const ap1 = (m_cnt > 1u) ? a_rows[1] : ap0;
    const BlockQ8_1* const ap2 = (m_cnt > 2u) ? a_rows[2] : ap0;
    const BlockQ8_1* const ap3 = (m_cnt > 3u) ? a_rows[3] : ap0;
    const uint8_t* const bps[4] = {
        static_cast<const uint8_t*>(r0), static_cast<const uint8_t*>(r1),
        static_cast<const uint8_t*>(r2), static_cast<const uint8_t*>(r3)
    };
    const __m128i abs_lut = _mm_setr_epi8(127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113);
    const __m128i sgn_lut = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps(), acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();
    auto dot_row_u = [&](const uint8_t* qp, int ls, uint32_t bu, const __m128& ad4) __attribute__((always_inline, target("avx2,fma,f16c"))) -> __m128 {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
        const __m128i nl = _mm_and_si128(raw, m_lo);
        const __m128i nh = _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo);
        const __m256i abs_w = _mm256_set_m128i(_mm_shuffle_epi8(abs_lut, nh), _mm_shuffle_epi8(abs_lut, nl));
        const __m256i sgn_w = _mm256_set_m128i(_mm_shuffle_epi8(sgn_lut, nh), _mm_shuffle_epi8(sgn_lut, nl));
        auto dp1 = [&](const BlockQ8_1& aq) __attribute__((always_inline, target("avx2,fma,f16c"))) -> __m128i {
            const __m256i dp = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.qs)), sgn_w)), ones16);
            return _mm_add_epi32(_mm256_castsi256_si128(dp), _mm256_extracti128_si256(dp, 1));
        };
        const __m128 dots4 = _mm_cvtepi32_ps(hsum4x4_128(dp1(ap0[bu]), dp1(ap1[bu]), dp1(ap2[bu]), dp1(ap3[bu])));
        return _mm_mul_ps(_mm_mul_ps(dots4, ad4), _mm_set1_ps(static_cast<float>(ls)));
    };
    for (uint32_t blk = 0u; blk < nb; ++blk) {
        const std::size_t off = static_cast<std::size_t>(blk) * 136u;
        const uint8_t* b0 = bps[0] + off; const uint8_t* b1 = bps[1] + off;
        const uint8_t* b2 = bps[2] + off; const uint8_t* b3 = bps[3] + off;
        uint16_t d0, d1, d2, d3, sh0, sh1, sh2, sh3;
        std::memcpy(&d0, b0, 2); std::memcpy(&d1, b1, 2); std::memcpy(&d2, b2, 2); std::memcpy(&d3, b3, 2);
        std::memcpy(&sh0, b0 + 2, 2); std::memcpy(&sh1, b1 + 2, 2); std::memcpy(&sh2, b2 + 2, 2); std::memcpy(&sh3, b3 + 2, 2);
        const __m128 d4 = _mm_cvtph_ps(_mm_setr_epi16(
            static_cast<short>(d0), static_cast<short>(d1), static_cast<short>(d2), static_cast<short>(d3), 0, 0, 0, 0));
        __m128 ba0 = _mm_setzero_ps(), ba1 = _mm_setzero_ps(), ba2 = _mm_setzero_ps(), ba3 = _mm_setzero_ps();
        for (uint32_t u = 0u; u < 8u; ++u) {
            const uint32_t bu = (blk << 3) + u;
            const uint32_t qoff = 8u + (u << 4);
            const __m128 ad4 = _mm_setr_ps(ap0[bu].d, ap1[bu].d, ap2[bu].d, ap3[bu].d);
            const uint32_t sl_i = 4u + (u >> 1), sl_s = 4u * (u & 1u), sh_s = 2u * u;
            const int ls0 = (((b0[sl_i] >> sl_s) & 0x0Fu) | (((sh0 >> sh_s) & 3u) << 4)) - 32;
            const int ls1 = (((b1[sl_i] >> sl_s) & 0x0Fu) | (((sh1 >> sh_s) & 3u) << 4)) - 32;
            const int ls2 = (((b2[sl_i] >> sl_s) & 0x0Fu) | (((sh2 >> sh_s) & 3u) << 4)) - 32;
            const int ls3 = (((b3[sl_i] >> sl_s) & 0x0Fu) | (((sh3 >> sh_s) & 3u) << 4)) - 32;
            ba0 = _mm_add_ps(ba0, dot_row_u(b0 + qoff, ls0, bu, ad4));
            ba1 = _mm_add_ps(ba1, dot_row_u(b1 + qoff, ls1, bu, ad4));
            ba2 = _mm_add_ps(ba2, dot_row_u(b2 + qoff, ls2, bu, ad4));
            ba3 = _mm_add_ps(ba3, dot_row_u(b3 + qoff, ls3, bu, ad4));
        }
        acc0 = _mm_fmadd_ps(ba0, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(0,0,0,0)), acc0);
        acc1 = _mm_fmadd_ps(ba1, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(1,1,1,1)), acc1);
        acc2 = _mm_fmadd_ps(ba2, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(2,2,2,2)), acc2);
        acc3 = _mm_fmadd_ps(ba3, _mm_shuffle_ps(d4, d4, _MM_SHUFFLE(3,3,3,3)), acc3);
    }
    _MM_TRANSPOSE4_PS(acc0, acc1, acc2, acc3);
    _mm_storeu_ps(out[0], acc0);
    if (m_cnt > 1u) _mm_storeu_ps(out[1], acc1);
    if (m_cnt > 2u) _mm_storeu_ps(out[2], acc2);
    if (m_cnt > 3u) _mm_storeu_ps(out[3], acc3);
}

} // namespace
#endif

bool vec_dot_q8_1_quant_simd(DType b_dt, const BlockQ8_1* a_q8, const void* b_row, uint32_t k, float& out) noexcept {
    if (b_dt == DType::MXFP4)       { out = vec_dot_mxfp4_q8_1(a_q8, b_row, k); return true; }
    if (b_dt == DType::NVFP4)       { out = vec_dot_nvfp4_q8_1(a_q8, b_row, k); return true; }
    if (b_dt == DType::NVFP4_SPLIT) { out = vec_dot_nvfp4_split_q8_1(a_q8, b_row, k); return true; }
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni()) {
        if (b_dt == DType::Q5_K)    { out = vec_dot_q5_k_q8_1_avx512vnni(a_q8, b_row, k); return true; }
        if (b_dt == DType::IQ3_XXS) { out = vec_dot_iq3_xxs_q8_1_avx512vnni(a_q8, b_row, k); return true; }
        if (b_dt == DType::IQ4_XS)  { out = vec_dot_iq4_xs_q8_1_avx512vnni(a_q8, b_row, k); return true; }
        return vec_dot_q8_1_quant_vnni(b_dt, a_q8, b_row, k, out);
    }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni()) {
        switch (b_dt) {
            case DType::Q8_0:    out = vec_dot_q8_0_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::Q4_0:    out = vec_dot_q4_0_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::Q4_K:    out = vec_dot_q4_k_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::Q5_K:    out = vec_dot_q5_k_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::Q6_K:    out = vec_dot_q6_k_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::IQ3_XXS: out = vec_dot_iq3_xxs_q8_1_avxvnni(a_q8, b_row, k); return true;
            case DType::IQ4_XS:  out = vec_dot_iq4_xs_q8_1_avxvnni(a_q8, b_row, k); return true;
            default: return false;
        }
    }
#endif
    if (quant_has_avx2_fma_f16c()) {
        switch (b_dt) {
            case DType::Q8_0:    out = vec_dot_q8_0_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::Q4_0:    out = vec_dot_q4_0_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::Q4_K:    out = vec_dot_q4_k_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::Q5_K:    out = vec_dot_q5_k_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::Q6_K:    out = vec_dot_q6_k_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::IQ3_XXS: out = vec_dot_iq3_xxs_q8_1_avx2(a_q8, b_row, k); return true;
            case DType::IQ4_XS:  out = vec_dot_iq4_xs_q8_1_avx2(a_q8, b_row, k); return true;
            default: return false;
        }
    }
#endif
    (void)b_dt; (void)a_q8; (void)b_row; (void)k; (void)out;
    return false;
}

bool vec_dot_q8_1_quant_x4_simd(DType b_dt, const BlockQ8_1* a_q8,
                                const void* row0, const void* row1,
                                const void* row2, const void* row3,
                                uint32_t k, float out[4]) noexcept {
    if (b_dt == DType::MXFP4) { vec_dot_mxfp4_q8_1_x4(a_q8, row0, row1, row2, row3, k, out); return true; }
    if (b_dt == DType::NVFP4) { vec_dot_nvfp4_q8_1_x4(a_q8, row0, row1, row2, row3, k, out); return true; }
    if (b_dt == DType::NVFP4_SPLIT) {
        const BlockQ8_1* a_ptrs[4] = {a_q8, a_q8, a_q8, a_q8};
        float tmp[4][4];
        vec_dot_nvfp4_split_q8_1_4x4(a_ptrs, 1u, row0, row1, row2, row3, k, tmp);
        std::memcpy(out, tmp[0], 4u * sizeof(float));
        return true;
    }
    if (b_dt == DType::Q5_K) {
        const BlockQ8_1* a_ptrs[4] = {a_q8, a_q8, a_q8, a_q8};
        float tmp[4][4];
        vec_dot_q5_k_q8_1_4x4(a_ptrs, 1u, row0, row1, row2, row3, k, tmp);
        std::memcpy(out, tmp[0], 4u * sizeof(float));
        return true;
    }
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni()) {
        if (b_dt == DType::IQ3_XXS) { vec_dot_iq3_xxs_q8_1_x4_avx512vnni(a_q8, row0, row1, row2, row3, k, out); return true; }
        if (b_dt == DType::IQ4_XS)  { vec_dot_iq4_xs_q8_1_x4_avx512vnni(a_q8, row0, row1, row2, row3, k, out); return true; }
        return vec_dot_q8_1_quant_x4_vnni(b_dt, a_q8, row0, row1, row2, row3, k, out);
    }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni()) {
        switch (b_dt) {
            case DType::Q8_0:    vec_dot_q8_0_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::Q4_0:    vec_dot_q4_0_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::Q4_K:    vec_dot_q4_k_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::Q6_K:    vec_dot_q6_k_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ3_XXS: vec_dot_iq3_xxs_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ4_XS:  vec_dot_iq4_xs_q8_1_x4_avxvnni(a_q8, row0, row1, row2, row3, k, out); return true;
            default: return false;
        }
    }
#endif
    if (quant_has_avx2_fma_f16c()) {
        switch (b_dt) {
            case DType::Q8_0:    vec_dot_q8_0_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::Q4_0:    vec_dot_q4_0_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::Q4_K:    vec_dot_q4_k_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::Q6_K:    vec_dot_q6_k_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ3_XXS: vec_dot_iq3_xxs_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            case DType::IQ4_XS:  vec_dot_iq4_xs_q8_1_x4_avx2(a_q8, row0, row1, row2, row3, k, out); return true;
            default: return false;
        }
    }
#endif
    (void)b_dt; (void)a_q8; (void)row0; (void)row1; (void)row2; (void)row3; (void)k; (void)out;
    return false;
}

void vec_dot_q4_0_q8_1_x4(const BlockQ8_1* a_q8,
                          const void* row0, const void* row1,
                          const void* row2, const void* row3,
                          uint32_t k, float out[4]) noexcept {
    if (vec_dot_q8_1_quant_x4_simd(DType::Q4_0, a_q8, row0, row1, row2, row3, k, out)) return;
    const uint32_t nb = k >> 5;
    const BlockQ4_0* rows[4] = {
        static_cast<const BlockQ4_0*>(row0), static_cast<const BlockQ4_0*>(row1),
        static_cast<const BlockQ4_0*>(row2), static_cast<const BlockQ4_0*>(row3)
    };
    for (int i = 0; i < 4; ++i) {
        float tot = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            if (a_q8[b].d == 0.0f) continue;
            int32_t dot = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t pk = rows[i][b].qs[j];
                dot += (static_cast<int32_t>(pk & 0x0Fu) - 8) * static_cast<int32_t>(a_q8[b].qs[j]);
                dot += (static_cast<int32_t>(pk >> 4)    - 8) * static_cast<int32_t>(a_q8[b].qs[j + 16]);
            }
            tot += f16_to_f32(rows[i][b].d) * a_q8[b].d * static_cast<float>(dot);
        }
        out[i] = tot;
    }
}

void vec_dot_q8_0_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u && vec_dot_q8_1_quant_x4_simd(DType::Q8_0, a_rows[0], row0, row1, row2, row3, k, out[0])) return;
    const uint32_t nb = k >> 5;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_q8_0_q8_1_4x4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_q8_0_q8_1_4x4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_q8_0_q8_1_4x4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    const void* rows[4] = {row0, row1, row2, row3};
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        for (int r = 0; r < 4; ++r) {
            const auto* blks = static_cast<const BlockQ8_0*>(rows[r]);
            float tot = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                int32_t dot = 0;
                for (int j = 0; j < 32; ++j) dot += static_cast<int32_t>(blks[b].qs[j]) * static_cast<int32_t>(a_rows[m][b].qs[j]);
                tot += f16_to_f32(blks[b].d) * a_rows[m][b].d * static_cast<float>(dot);
            }
            out[m][r] = tot;
        }
    }
}

void vec_dot_q8_0_q8_1_mx4(const BlockQ8_1* a_blk_major, uint32_t m_stride, uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[][4]) noexcept {
    if (m_cnt == 0u || m_cnt > 16u || (k & 31u) != 0u) return;
    const uint32_t nb = k >> 5;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx512_vnni()) { vec_dot_q8_0_q8_1_mx4_avx512vnni(a_blk_major, m_stride, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
    if (quant_has_avx_vnni())    { vec_dot_q8_0_q8_1_mx4_avxvnni(a_blk_major, m_stride, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
    if (quant_has_avx2_fma_f16c()) { vec_dot_q8_0_q8_1_mx4_avx2(a_blk_major, m_stride, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
    const void* rows[4] = {row0, row1, row2, row3};
    std::vector<BlockQ8_1> tmp_a(nb);
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        for (uint32_t b = 0u; b < nb; ++b) tmp_a[b] = a_blk_major[static_cast<std::size_t>(b) * m_stride + m];
        for (int r = 0; r < 4; ++r) {
            float v = 0.0f;
            if (!vec_dot_q8_1_quant_simd(DType::Q8_0, tmp_a.data(), rows[r], k, v)) {
                const auto* rb = static_cast<const BlockQ8_0*>(rows[r]);
                for (uint32_t b = 0u; b < nb; ++b) {
                    const float d = f16_to_f32(rb[b].d) * tmp_a[b].d;
                    int32_t isum = 0;
                    for (int q = 0; q < 32; ++q) isum += static_cast<int32_t>(rb[b].qs[q]) * static_cast<int32_t>(tmp_a[b].qs[q]);
                    v += d * static_cast<float>(isum);
                }
            }
            out[m][r] = v;
        }
    }
}

void vec_dot_q4_k_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u && vec_dot_q8_1_quant_x4_simd(DType::Q4_K, a_rows[0], row0, row1, row2, row3, k, out[0])) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb = k >> 8;
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_q4_k_q8_1_4x4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_q4_k_q8_1_4x4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_q4_k_q8_1_4x4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        if (!vec_dot_q8_1_quant_x4_simd(DType::Q4_K, a_rows[m], row0, row1, row2, row3, k, out[m])) {
            const void* rows[4] = {row0, row1, row2, row3};
            std::vector<float> tmp(k);
            for (int r = 0; r < 4; ++r) {
                dequantize_row(DType::Q4_K, rows[r], tmp.data(), k);
                float tot = 0.0f;
                for (uint32_t b = 0u; b < (k >> 5); ++b) {
                    const float d = a_rows[m][b].d;
                    for (uint32_t j = 0u; j < 32u; ++j) tot += tmp[b * 32u + j] * (d * static_cast<float>(a_rows[m][b].qs[j]));
                }
                out[m][r] = tot;
            }
        }
    }
}

void vec_dot_q5_k_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb = k >> 8;
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_q5_k_q8_1_4x4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_q5_k_q8_1_4x4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_q5_k_q8_1_4x4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    const void* rows[4] = {row0, row1, row2, row3};
    std::vector<float> tmp(k);
    for (int r = 0; r < 4; ++r) {
        dequantize_row(DType::Q5_K, rows[r], tmp.data(), k);
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            float tot = 0.0f;
            for (uint32_t b = 0u; b < (k >> 5); ++b) {
                const float d = a_rows[m][b].d;
                for (uint32_t j = 0u; j < 32u; ++j) tot += tmp[b * 32u + j] * (d * static_cast<float>(a_rows[m][b].qs[j]));
            }
            out[m][r] = tot;
        }
    }
}

void vec_dot_q6_k_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                           const void* row0, const void* row1,
                           const void* row2, const void* row3,
                           uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u && vec_dot_q8_1_quant_x4_simd(DType::Q6_K, a_rows[0], row0, row1, row2, row3, k, out[0])) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb = k >> 8;
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_q6_k_q8_1_4x4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_q6_k_q8_1_4x4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_q6_k_q8_1_4x4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        if (!vec_dot_q8_1_quant_x4_simd(DType::Q6_K, a_rows[m], row0, row1, row2, row3, k, out[m])) {
            const void* rows[4] = {row0, row1, row2, row3};
            std::vector<float> tmp(k);
            for (int r = 0; r < 4; ++r) {
                dequantize_row(DType::Q6_K, rows[r], tmp.data(), k);
                float tot = 0.0f;
                for (uint32_t b = 0u; b < (k >> 5); ++b) {
                    const float ad = a_rows[m][b].d;
                    for (int j = 0; j < 32; ++j) tot += tmp[b * 32u + j] * (ad * static_cast<float>(a_rows[m][b].qs[j]));
                }
                out[m][r] = tot;
            }
        }
    }
}

static void vec_dot_iq_q8_1_4x4_scalar(DType dt, const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                                       const void* row0, const void* row1,
                                       const void* row2, const void* row3,
                                       uint32_t k, float out[4][4]) noexcept {
    const void* rows[4] = {row0, row1, row2, row3};
    std::vector<float> tmp(k);
    for (int r = 0; r < 4; ++r) {
        dequantize_row(dt, rows[r], tmp.data(), k);
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            float tot = 0.0f;
            for (uint32_t b = 0u; b < (k >> 5); ++b) {
                const float ad = a_rows[m][b].d;
                for (int j = 0; j < 32; ++j) tot += tmp[b * 32u + j] * (ad * static_cast<float>(a_rows[m][b].qs[j]));
            }
            out[m][r] = tot;
        }
    }
}

void vec_dot_iq3_xxs_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                              const void* row0, const void* row1,
                              const void* row2, const void* row3,
                              uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u && vec_dot_q8_1_quant_x4_simd(DType::IQ3_XXS, a_rows[0], row0, row1, row2, row3, k, out[0])) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb = k >> 8;
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_iq3_xxs_q8_1_4x4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_iq3_xxs_q8_1_4x4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_iq3_xxs_q8_1_4x4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    vec_dot_iq_q8_1_4x4_scalar(DType::IQ3_XXS, a_rows, m_cnt, row0, row1, row2, row3, k, out);
}

void vec_dot_iq4_xs_q8_1_4x4(const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                             const void* row0, const void* row1,
                             const void* row2, const void* row3,
                             uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u) return;
    if (m_cnt == 1u && vec_dot_q8_1_quant_x4_simd(DType::IQ4_XS, a_rows[0], row0, row1, row2, row3, k, out[0])) return;
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    const uint32_t nb = k >> 8;
    if (nb > 0u) {
        if (quant_has_avx512_vnni()) { vec_dot_iq4_xs_q8_1_4x4_avx512vnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#if SI_HAS_AVXVNNI_TARGET
        if (quant_has_avx_vnni())    { vec_dot_iq4_xs_q8_1_4x4_avxvnni(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
#endif
        if (quant_has_avx2_fma_f16c()) { vec_dot_iq4_xs_q8_1_4x4_avx2(a_rows, m_cnt, nb, row0, row1, row2, row3, out); return; }
    }
#endif
    vec_dot_iq_q8_1_4x4_scalar(DType::IQ4_XS, a_rows, m_cnt, row0, row1, row2, row3, k, out);
}

bool dtype_supports_q8_1_4x4(DType b_dt, uint32_t k) noexcept {
    switch (b_dt) {
        case DType::Q8_0:
        case DType::MXFP4:       return (k & 31u) == 0u;
        case DType::NVFP4:
        case DType::NVFP4_SPLIT: return (k & 63u) == 0u;
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
        case DType::IQ3_XXS:
        case DType::IQ4_XS:      return (k & 255u) == 0u;
        default:                 return false;
    }
}

bool vec_dot_q8_1_quant_4x4_simd(DType b_dt, const BlockQ8_1* const a_rows[4], uint32_t m_cnt,
                                 const void* row0, const void* row1,
                                 const void* row2, const void* row3,
                                 uint32_t k, float out[4][4]) noexcept {
    if (m_cnt == 0u || !dtype_supports_q8_1_4x4(b_dt, k)) return false;
    switch (b_dt) {
        case DType::MXFP4:
            if (m_cnt == 1u) vec_dot_mxfp4_q8_1_x4(a_rows[0], row0, row1, row2, row3, k, out[0]);
            else             vec_dot_mxfp4_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out);
            return true;
        case DType::NVFP4_SPLIT: vec_dot_nvfp4_split_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::NVFP4:       vec_dot_nvfp4_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::Q8_0:        vec_dot_q8_0_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::Q4_K:        vec_dot_q4_k_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::Q5_K:        vec_dot_q5_k_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::Q6_K:        vec_dot_q6_k_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::IQ3_XXS:     vec_dot_iq3_xxs_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        case DType::IQ4_XS:      vec_dot_iq4_xs_q8_1_4x4(a_rows, m_cnt, row0, row1, row2, row3, k, out); return true;
        default:                 return false;
    }
}

bool vec_dot_quant_f32_x4(DType b_dt, const float* a,
                          const void* row0, const void* row1,
                          const void* row2, const void* row3,
                          uint32_t k, float out[4]) noexcept {
#if SI_QUANT_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (quant_has_avx2_fma_f16c()) {
        switch (b_dt) {
            case DType::MXFP8:       vec_dot_mxfp8_x4_avx2(a, row0, row1, row2, row3, k, out); return true;
            case DType::NVFP4_SPLIT: vec_dot_nvfp4_split_x4_avx2(a, row0, row1, row2, row3, k, out); return true;
            case DType::NVFP4:       vec_dot_nvfp4_x4_avx2(a, row0, row1, row2, row3, k, out); return true;
            case DType::BF16:        vec_dot_bf16_f32_x4(a, row0, row1, row2, row3, k, out); return true;
            case DType::F16:         vec_dot_f16_f32_x4(a, row0, row1, row2, row3, k, out); return true;
            default: break;
        }
    }
#endif
    (void)b_dt; (void)a; (void)row0; (void)row1; (void)row2; (void)row3; (void)k; (void)out;
    return false;
}

float fp8_e5m2_to_f32(uint8_t v) noexcept {
    const uint32_t sign = static_cast<uint32_t>(v & 0x80u) << 24;
    const uint32_t exp  = (v >> 2) & 0x1Fu;
    const uint32_t mant = v & 0x03u;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            const float val = std::ldexp(static_cast<float>(mant), -16);
            return sign ? -val : val;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 21);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 21);
    }
    return std::bit_cast<float>(bits);
}

static inline float fp8_fnuz_decode(uint8_t v, bool is_e5m2) noexcept {
    if (v == 0x80u || v == 0x00u) return 0.0f;  // 0x80 is NaN in FNUZ, 0x00 is +0
    const bool neg = (v & 0x80u) != 0u;
    const uint32_t ebits = is_e5m2 ? 5u : 4u;
    const uint32_t mbits = 7u - ebits;
    const int bias = is_e5m2 ? 16 : 8;
    const uint32_t e = (v >> mbits) & ((1u << ebits) - 1u);
    const uint32_t m = v & ((1u << mbits) - 1u);
    const float mag = (e == 0u)
        ? std::ldexp(static_cast<float>(m), 1 - bias - static_cast<int>(mbits))
        : std::ldexp(1.0f + static_cast<float>(m) / static_cast<float>(1u << mbits),
                     static_cast<int>(e) - bias);
    return neg ? -mag : mag;
}

float fp8_e4m3fnuz_to_f32(uint8_t v) noexcept {
    return fp8_fnuz_decode(v, false);
}

float fp8_e5m2fnuz_to_f32(uint8_t v) noexcept {
    return fp8_fnuz_decode(v, true);
}

float fp4_e2m1_to_f32(uint8_t nibble) noexcept {
    return kFp4E2M1[nibble & 0x0Fu];
}

float ue8m0_to_f32(uint8_t e) noexcept {
    if (e == 0xFFu) return 0.0f;
    return e8m0_to_f32(e);
}

void repack_mxfp4_interleaved_to_ggml(const uint8_t* blocks, const uint8_t* scales,
                                      void* dst, uint32_t k) noexcept {
    const uint32_t nb = k / 32u;
    auto* out = static_cast<BlockMXFP4*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* src = blocks + static_cast<std::size_t>(b) * 16u;
        out[b].e = scales[b];
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint8_t lo = (src[j >> 1] >> ((j & 1u) * 4u)) & 0x0Fu;
            const uint8_t hi = (src[(j + 16u) >> 1] >> ((j & 1u) * 4u)) & 0x0Fu;
            out[b].qs[j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

void dequantize_nvfp4_block_row(const void* src, float* dst, uint32_t k, float tensor_scale) noexcept {
    // GGML / Basalt NVFP4 (type 40): 64 elements in 36 bytes:
    //   d[4]: 4x UE4M3 scales (1 per 16 elems), qs[32]: 4x 8B split-half E2M1 nibbles (lo=j, hi=j+8)
    const uint32_t nb = k / 64u;
    const auto* raw = static_cast<const uint8_t*>(src);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + static_cast<std::size_t>(b) * 36u;
        const uint8_t* d = blk;
        const uint8_t* qs = blk + 4;
        float* out = dst + static_cast<std::size_t>(b) * 64u;
        for (int s = 0; s < 4; ++s) {
            const uint8_t sb = d[s] & 0x7Fu;
            float sc = 0.0f;
            if (sb != 0u && sb != 0x7Fu) {
                sc = fp8_e4m3_to_f32(sb) * 0.5f * tensor_scale;
            }
            for (int j = 0; j < 8; ++j) {
                const uint8_t pk = qs[8 * s + j];
                out[16 * s + j]     = static_cast<float>(kValuesMxfp4[pk & 0x0Fu]) * sc;
                out[16 * s + j + 8] = static_cast<float>(kValuesMxfp4[pk >> 4]) * sc;
            }
        }
    }
}

void dequantize_nvfp4_planar_row(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3,
                                 float outer_scale, float* dst, uint32_t k) noexcept {
    // Interleaved E2M1 nibbles (low = even col, high = odd col) + per-16 E4M3FN scales * outer_scale
    const uint32_t nb = k / 16u;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t sb = scales_e4m3[b];
        const float sc = ((sb & 0x7Fu) == 0x7Fu) ? 0.0f : (fp8_e4m3_to_f32(sb) * outer_scale);
        const uint8_t* p = packed_e2m1 + static_cast<std::size_t>(b) * 8u;
        float* out = dst + static_cast<std::size_t>(b) * 16u;
        for (int j = 0; j < 8; ++j) {
            const uint8_t pk = p[j];
            out[2 * j]     = kFp4E2M1[pk & 0x0Fu] * sc;
            out[2 * j + 1] = kFp4E2M1[pk >> 4] * sc;
        }
    }
}

void dequantize_mxfp8_block_row(const void* src, float* dst, uint32_t k) noexcept {
    // GGML / Basalt MXFP8 (type 46): 128 elements in 132 bytes:
    //   e[4]: 4x UE8M0 scales (1 per 32 elems), qs[128]: E4M3FN codes
    const uint32_t nb = k / 128u;
    const auto* raw = static_cast<const uint8_t*>(src);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + static_cast<std::size_t>(b) * 132u;
        const uint8_t* es = blk;
        const uint8_t* qs = blk + 4;
        float* out = dst + static_cast<std::size_t>(b) * 128u;
        for (int s = 0; s < 4; ++s) {
            const float sc = ue8m0_to_f32(es[s]);
            for (int j = 0; j < 32; ++j) {
                const uint8_t q = qs[s * 32 + j];
                const float v = ((q & 0x7Fu) == 0x7Fu) ? 0.0f : fp8_e4m3_to_f32(q);
                out[s * 32 + j] = v * sc;
            }
        }
    }
}

void dequantize_mxfp8_planar_row(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0,
                                 float* dst, uint32_t k) noexcept {
#if SI_QUANT_X86_64
    if (quant_has_avx2_fma_f16c() && (k & 31u) == 0u) {
        dequantize_mxfp8_planar_avx2(weights_e4m3, scales_ue8m0, dst, k);
        return;
    }
#endif
    const uint32_t nb = k / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float sc = ue8m0_to_f32(scales_ue8m0[b]);
        const uint8_t* qs = weights_e4m3 + static_cast<std::size_t>(b) * 32u;
        float* out = dst + static_cast<std::size_t>(b) * 32u;
        for (int j = 0; j < 32; ++j) {
            const uint8_t q = qs[j];
            const float v = ((q & 0x7Fu) == 0x7Fu) ? 0.0f : fp8_e4m3_to_f32(q);
            out[j] = v * sc;
        }
    }
}

void dequantize_q2_0_row(const void* src, float* dst, uint32_t k) noexcept {
    // GGML / Basalt / Strata Q2_0 (type 42): 64 elements in 18 bytes (fp16 d + 16B 2-bit codes)
    const uint32_t nb = k / 64u;
    const auto* raw = static_cast<const uint8_t*>(src);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + static_cast<std::size_t>(b) * 18u;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = f16_to_f32(dh);
        const uint8_t* qs = blk + 2;
        float* out = dst + static_cast<std::size_t>(b) * 64u;
        for (int j = 0; j < 64; ++j) {
            const int code = (qs[j >> 2] >> ((j & 3) * 2)) & 0x03;
            out[j] = static_cast<float>(code - 1) * d;
        }
    }
}

void dequantize_tq1_0_row(const void* src, float* dst, uint32_t k) noexcept {
    // GGML TQ1_0 (type 34): 256 elements in 54 bytes (qs[48] + qh[4] + fp16 d)
    static constexpr uint8_t kPow3[6] = {1, 3, 9, 27, 81, 243};
    const uint32_t nb = k / 256u;
    const auto* raw = static_cast<const uint8_t*>(src);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + static_cast<std::size_t>(b) * 54u;
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 48;
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 52, 2);
        const float d = f16_to_f32(dh);
        float* y = dst + static_cast<std::size_t>(b) * 256u;
        int idx = 0;
        for (int j = 0; j < 48 - (48 % 32); j += 32) {
            for (int n = 0; n < 5; ++n) {
                for (int m = 0; m < 32; ++m) {
                    const uint8_t q = static_cast<uint8_t>(qs[j + m] * kPow3[n]);
                    const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
                    y[idx++] = static_cast<float>(xi) * d;
                }
            }
        }
        for (int j = 32; j < 48; j += 16) {
            for (int n = 0; n < 5; ++n) {
                for (int m = 0; m < 16; ++m) {
                    const uint8_t q = static_cast<uint8_t>(qs[j + m] * kPow3[n]);
                    const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
                    y[idx++] = static_cast<float>(xi) * d;
                }
            }
        }
        for (int n = 0; n < 4; ++n) {
            for (int m = 0; m < 4; ++m) {
                const uint8_t q = static_cast<uint8_t>(qh[m] * kPow3[n]);
                const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
                y[idx++] = static_cast<float>(xi) * d;
            }
        }
    }
}

void dequantize_tq2_0_row(const void* src, float* dst, uint32_t k) noexcept {
    // GGML TQ2_0 (type 35): 256 elements in 66 bytes (qs[64] + fp16 d)
    const uint32_t nb = k / 256u;
    const auto* raw = static_cast<const uint8_t*>(src);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + static_cast<std::size_t>(b) * 66u;
        const uint8_t* qs = blk;
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 64, 2);
        const float d = f16_to_f32(dh);
        float* y = dst + static_cast<std::size_t>(b) * 256u;
        for (int j = 0; j < 64; j += 32) {
            for (int l = 0; l < 4; ++l) {
                for (int m = 0; m < 32; ++m) {
                    const int8_t q = static_cast<int8_t>(((qs[j + m] >> (l * 2)) & 3) - 1);
                    y[j * 4 + l * 32 + m] = static_cast<float>(q) * d;
                }
            }
        }
    }
}

} // namespace si
