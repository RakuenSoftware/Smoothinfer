#include "runtime/kv_quant.h"

#include <algorithm>
#include <cmath>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <cstring>
#include <vector>

#include "smoothinfer/quant.h"

namespace si {

namespace {

inline bool is_pow2(uint32_t n) noexcept {
    return n >= 2u && (n & (n - 1u)) == 0u;
}

inline bool sign_bit(uint32_t d) noexcept {
    return ((kKvI4rSigns[(d >> 5) & 15u] >> (d & 31u)) & 1u) != 0u;
}

// IEEE FP8 E4M3FN unsigned scale [0.0 .. 448.0] encode & decode (bit-exact across CPU/GPU).
inline uint8_t f32_to_fp8_e4m3_pos(float x) noexcept {
    if (x <= 0.0f) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    if (x < 0.015625f) {
        // Subnormal [0 .. 7/512] with round-to-nearest-even (q == 8 transitions cleanly to 0x08).
        const float scaled = x * 512.0f;
        const int fl = static_cast<int>(scaled);
        const float frac = scaled - static_cast<float>(fl);
        int q = fl;
        if (frac > 0.5f || (frac == 0.5f && (fl & 1) != 0)) ++q;
        return static_cast<uint8_t>(std::clamp(q, 0, 8));
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t rbits = bits + 0x0007FFFFu + ((bits >> 20u) & 1u);
    const uint32_t exp = ((rbits >> 23u) & 0xFFu) - 120u;
    const uint32_t man = (rbits >> 20u) & 7u;
    const uint32_t code = (exp << 3u) | man;
    return static_cast<uint8_t>(code > 0x7Eu ? 0x7Eu : code);
}

inline uint8_t f32_to_fp8_e4m3_signed(float x) noexcept {
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    return static_cast<uint8_t>(sign | f32_to_fp8_e4m3_pos(std::fabs(x)));
}

inline uint8_t kv_ue8m0_from_amax(float amax, float fmt_max) noexcept {
    if (amax <= 0.0f) return 0u;
    const float ratio = amax / fmt_max;
    uint32_t bits = 0u;
    std::memcpy(&bits, &ratio, sizeof(bits));
    uint32_t e = (bits >> 23u) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u) ++e;
    if (e < 1u) e = 1u;
    if (e > 253u) e = 253u;
    return static_cast<uint8_t>(e);
}

inline float kv_ue8m0_to_f32(uint8_t e) noexcept {
    if (e == 0u) return 0.0f;
    const uint32_t bits = static_cast<uint32_t>(e) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float kv_ue8m0_inv_f32(uint8_t e) noexcept {
    if (e == 0u) return 0.0f;
    const uint32_t bits = static_cast<uint32_t>(254u - e) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float fp8_e4m3_pos_to_f32(uint8_t u) noexcept {
    const uint32_t v = static_cast<uint32_t>(u & 0x7Fu);
    const uint32_t e = (v >> 3u) & 0xFu;
    const uint32_t m = v & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    const uint32_t bits = ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// IEEE FP4 E2M1 round-to-nearest-even encode (matches Blackwell cvt.rn.satfinite.e2m1x2.f32 bit-for-bit).
inline uint32_t f32_to_fp4_e2m1(float x) noexcept {
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = std::fabs(x);
    uint32_t mag;
    if      (a <= 0.25f) mag = 0u;
    else if (a <  0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a <  1.75f) mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a <  3.50f) mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return sign | mag;
}

inline float fp4_e2m1_to_f32_lut(uint32_t nib) noexcept {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0x0Fu];
}

void fwht_inplace(float* v, uint32_t n) noexcept {
    for (uint32_t stride = 1u; stride < n; stride <<= 1u) {
        const uint32_t step = stride << 1u;
        for (uint32_t i = 0; i < n; i += step) {
            for (uint32_t j = 0; j < stride; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + stride];
                v[i + j]          = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
}

} // namespace

void kv_fwht_rotate(float* x, uint32_t n) noexcept {
    if (!is_pow2(n)) return;
    for (uint32_t i = 0; i < n; ++i) {
        if (sign_bit(i)) x[i] = -x[i];
    }
    fwht_inplace(x, n);
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv_sqrt;
}

void kv_fwht_unrotate(float* y, uint32_t n) noexcept {
    if (!is_pow2(n)) return;
    fwht_inplace(y, n);
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t i = 0; i < n; ++i) {
        const float v = y[i] * inv_sqrt;
        y[i] = sign_bit(i) ? -v : v;
    }
}

void kv_encode_heads(KVDType dt, const float* src, uint8_t* dst,
                     uint32_t n_heads, uint32_t head_dim) noexcept {
    const std::size_t stride = kv_head_stride_bytes(dt, head_dim);
    if (dt == KVDType::F32) {
        std::memcpy(dst, src, static_cast<std::size_t>(n_heads) * stride);
        return;
    }
    if (dt == KVDType::F16) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* sp = src + static_cast<std::size_t>(h) * head_dim;
            auto* dp = reinterpret_cast<uint16_t*>(dst + static_cast<std::size_t>(h) * stride);
            for (uint32_t d = 0; d < head_dim; ++d) {
                dp[d] = f32_to_f16(sp[d]);
            }
        }
        return;
    }
    if (dt == KVDType::I8) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* sp = src + static_cast<std::size_t>(h) * head_dim;
            uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
            float amax = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) amax = std::max(amax, std::fabs(sp[d]));
            const float scale = amax / 127.0f;
            const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            std::memcpy(dp, &scale, sizeof(float));
            auto* qs = reinterpret_cast<int8_t*>(dp + 4);
            for (uint32_t d = 0; d < head_dim; ++d) {
                qs[d] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(sp[d] * inv)), -127, 127));
            }
        }
        return;
    }
    if (dt == KVDType::NVFP4) {
        const uint32_t n_blks = (head_dim + 15u) >> 4u;
        const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* sp = src + static_cast<std::size_t>(h) * head_dim;
            uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
            std::memset(dp, 0, stride);

            float head_amax = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) head_amax = std::max(head_amax, std::fabs(sp[d]));
            const float head_scale = (head_amax > 0.0f) ? (head_amax / (6.0f * 448.0f)) : 0.0f;
            std::memcpy(dp, &head_scale, sizeof(float));
            if (head_scale == 0.0f) continue;

            uint8_t* sc_p  = dp + 4;
            uint8_t* dat_p = dp + 4 + sc_bytes;
            const float inv_head_6 = 1.0f / (6.0f * head_scale);
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint32_t d0 = b << 4u;
                const uint32_t d1 = std::min(d0 + 16u, head_dim);
                float blk_amax = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) blk_amax = std::max(blk_amax, std::fabs(sp[d]));
                const uint8_t sc_fp8 = f32_to_fp8_e4m3_pos(blk_amax * inv_head_6);
                sc_p[b] = sc_fp8;
                const float eff_s = head_scale * fp8_e4m3_pos_to_f32(sc_fp8);
                const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;
                for (uint32_t d = d0; d < d1; ++d) {
                    const uint32_t nib = f32_to_fp4_e2m1(sp[d] * inv_s);
                    dat_p[d >> 1u] |= static_cast<uint8_t>((nib & 0x0Fu) << ((d & 1u) * 4u));
                }
            }
        }
        return;
    }
    if (dt == KVDType::FP8) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* sp = src + static_cast<std::size_t>(h) * head_dim;
            uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
            std::memset(dp, 0, stride);
            float amax = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) amax = std::max(amax, std::fabs(sp[d]));
            const float scale = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
            const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            std::memcpy(dp, &scale, sizeof(float));
            uint8_t* qp = dp + 4;
            for (uint32_t d = 0; d < head_dim; ++d) {
                qp[d] = f32_to_fp8_e4m3_signed(sp[d] * inv);
            }
        }
        return;
    }
    if (dt == KVDType::MXFP8) {
        const uint32_t n_blks = (head_dim + 31u) >> 5u;
        const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* sp = src + static_cast<std::size_t>(h) * head_dim;
            uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
            std::memset(dp, 0, stride);
            uint8_t* sc_p  = dp;
            uint8_t* dat_p = dp + sc_bytes;
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint32_t d0 = b << 5u;
                const uint32_t d1 = std::min(d0 + 32u, head_dim);
                float bam = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) bam = std::max(bam, std::fabs(sp[d]));
                const uint8_t e = kv_ue8m0_from_amax(bam, 448.0f);
                sc_p[b] = e;
                const float inv_s = kv_ue8m0_inv_f32(e);
                for (uint32_t d = d0; d < d1; ++d) {
                    dat_p[d] = f32_to_fp8_e4m3_signed(sp[d] * inv_s);
                }
            }
        }
        return;
    }
    if (dt == KVDType::MXFP4) {
        const uint32_t n_blks = (head_dim + 31u) >> 5u;
        const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* sp = src + static_cast<std::size_t>(h) * head_dim;
            uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
            std::memset(dp, 0, stride);
            uint8_t* sc_p  = dp;
            uint8_t* dat_p = dp + sc_bytes;
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint32_t d0 = b << 5u;
                const uint32_t d1 = std::min(d0 + 32u, head_dim);
                float bam = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) bam = std::max(bam, std::fabs(sp[d]));
                const uint8_t e = kv_ue8m0_from_amax(bam, 6.0f);
                sc_p[b] = e;
                const float inv_s = kv_ue8m0_inv_f32(e);
                for (uint32_t d = d0; d < d1; ++d) {
                    const uint32_t nib = f32_to_fp4_e2m1(sp[d] * inv_s);
                    dat_p[d >> 1u] |= static_cast<uint8_t>((nib & 0x0Fu) << ((d & 1u) * 4u));
                }
            }
        }
        return;
    }
    // KVDType::I4R / KVDType::I6R — Smooth-Radiance FWHT-rotated 4-bit / 6-bit
    // with 16-candidate MSE-optimal scale search (exact r3d_kv_i4r.h cand<BITS>).
    const bool is_6bit = (dt == KVDType::I6R);
    const float q_min = is_6bit ? -32.0f : -8.0f;
    const float q_max = is_6bit ?  31.0f :  7.0f;
    const float s_max = is_6bit ? 2048.0f : 8192.0f;
    const std::size_t lo_bytes = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));

    std::vector<float> rot(head_dim);
    for (uint32_t h = 0; h < n_heads; ++h) {
        const float* sp = src + static_cast<std::size_t>(h) * head_dim;
        std::memcpy(rot.data(), sp, static_cast<std::size_t>(head_dim) * sizeof(float));
        kv_fwht_rotate(rot.data(), head_dim);

        float amax = 0.0f;
        for (uint32_t d = 0; d < head_dim; ++d) amax = std::max(amax, std::fabs(rot[d]));

        float best_s = 0.0f;
        float best_err = 0.0f;
        for (int c = 0; c < 16; ++c) {
            const float mult = is_6bit ? (static_cast<float>(128 - c) / 4032.0f)
                                       : (static_cast<float>(32 - c) / 240.0f);
            const float s = std::min(amax * mult, s_max);
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            float err = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) {
                float diff = -rot[d];
                if (s > 0.0f) {
                    const float q = std::clamp(std::floor(rot[d] * inv), q_min, q_max);
                    diff = (q + 0.5f) * s - rot[d];
                }
                err += diff * diff;
            }
            if (c == 0 || err < best_err) {
                best_err = err;
                best_s = s;
            }
        }

        uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
        std::memset(dp, 0, stride);
        std::memcpy(dp, &best_s, sizeof(float));
        uint8_t* lo_p = dp + 4;
        uint8_t* hi_p = dp + 4 + lo_bytes;
        const float inv = (best_s > 0.0f) ? (1.0f / best_s) : 0.0f;
        const int bias = is_6bit ? 32 : 8;
        for (uint32_t d = 0; d < head_dim; ++d) {
            const int q = (best_s > 0.0f)
                ? std::clamp<int>(static_cast<int>(std::floor(rot[d] * inv)), static_cast<int>(q_min), static_cast<int>(q_max))
                : 0;
            const uint32_t u = static_cast<uint32_t>(q + bias);
            lo_p[d >> 1] |= static_cast<uint8_t>((u & 0x0Fu) << ((d & 1u) * 4u));
            if (is_6bit) {
                hi_p[d >> 2] |= static_cast<uint8_t>(((u >> 4) & 0x03u) << ((d & 3u) * 2u));
            }
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static void kv_decode_nvfp4_avx2(const uint8_t* __restrict__ sc_p,
                                 const uint8_t* __restrict__ dat_p,
                                 float* __restrict__ dst,
                                 float head_scale,
                                 uint32_t head_dim) noexcept {
    // 2x E2M1 values fit exactly in signed int8: {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_hs = 0.5f * head_scale;
    const uint32_t n_full = head_dim >> 4u;
    for (uint32_t b = 0u; b < n_full; ++b) {
        const float half_eff = half_hs * fp8_e4m3_pos_to_f32(sc_p[b]);
        const __m256 sv = _mm256_set1_ps(half_eff);
        const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(dat_p + (b << 3u)));
        const __m128i lo = _mm_and_si128(raw8, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask0f);
        const __m128i nibs = _mm_unpacklo_epi8(lo, hi); // 16 nibbles in exact d=0..15 order
        const __m128i q2 = _mm_shuffle_epi8(lut, nibs);
        const __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2)), sv);
        const __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8))), sv);
        _mm256_storeu_ps(dst + (b << 4u) + 0u, f0);
        _mm256_storeu_ps(dst + (b << 4u) + 8u, f1);
    }
    for (uint32_t d = n_full << 4u; d < head_dim; ++d) {
        const float eff_s = head_scale * fp8_e4m3_pos_to_f32(sc_p[d >> 4u]);
        const uint32_t nib = (dat_p[d >> 1u] >> ((d & 1u) * 4u)) & 0x0Fu;
        dst[d] = fp4_e2m1_to_f32_lut(nib) * eff_s;
    }
}
#endif

void kv_decode_head(KVDType dt, const uint8_t* src, float* dst,
                    uint32_t head_dim, bool unrotate_i4r) noexcept {
    if (dt == KVDType::F32) {
        std::memcpy(dst, src, static_cast<std::size_t>(head_dim) * sizeof(float));
        return;
    }
    if (dt == KVDType::F16) {
        const auto* hp = reinterpret_cast<const uint16_t*>(src);
        for (uint32_t d = 0; d < head_dim; ++d) dst[d] = f16_to_f32(hp[d]);
        return;
    }
    if (dt == KVDType::I8) {
        float scale = 0.0f;
        std::memcpy(&scale, src, sizeof(float));
        const auto* qs = reinterpret_cast<const int8_t*>(src + 4);
        for (uint32_t d = 0; d < head_dim; ++d) dst[d] = static_cast<float>(qs[d]) * scale;
        return;
    }
    if (dt == KVDType::NVFP4) {
        float head_scale = 0.0f;
        std::memcpy(&head_scale, src, sizeof(float));
        const uint32_t n_blks = (head_dim + 15u) >> 4u;
        const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
        const uint8_t* sc_p  = src + 4;
        const uint8_t* dat_p = src + 4 + sc_bytes;
#if defined(__x86_64__) || defined(_M_X64)
        static const bool has_avx2 = __builtin_cpu_supports("avx2");
        if (has_avx2 && head_dim >= 16u) {
            kv_decode_nvfp4_avx2(sc_p, dat_p, dst, head_scale, head_dim);
            return;
        }
#endif
        for (uint32_t b = 0u; b < n_blks; ++b) {
            const float eff_s = head_scale * fp8_e4m3_pos_to_f32(sc_p[b]);
            const uint32_t d0 = b << 4u;
            const uint32_t d1 = std::min(d0 + 16u, head_dim);
            for (uint32_t d = d0; d < d1; ++d) {
                const uint32_t nib = (dat_p[d >> 1u] >> ((d & 1u) * 4u)) & 0x0Fu;
                dst[d] = fp4_e2m1_to_f32_lut(nib) * eff_s;
            }
        }
        return;
    }
    if (dt == KVDType::FP8) {
        float scale = 0.0f;
        std::memcpy(&scale, src, sizeof(float));
        const uint8_t* qp = src + 4;
        for (uint32_t d = 0; d < head_dim; ++d) {
            const uint8_t u = qp[d];
            const float v = fp8_e4m3_pos_to_f32(u);
            dst[d] = ((u & 0x80u) ? -v : v) * scale;
        }
        return;
    }
    if (dt == KVDType::MXFP8) {
        const uint32_t n_blks = (head_dim + 31u) >> 5u;
        const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
        const uint8_t* sc_p  = src;
        const uint8_t* dat_p = src + sc_bytes;
        for (uint32_t b = 0u; b < n_blks; ++b) {
            const float sc = kv_ue8m0_to_f32(sc_p[b]);
            const uint32_t d0 = b << 5u;
            const uint32_t d1 = std::min(d0 + 32u, head_dim);
            for (uint32_t d = d0; d < d1; ++d) {
                const uint8_t u = dat_p[d];
                const float v = fp8_e4m3_pos_to_f32(u);
                dst[d] = ((u & 0x80u) ? -v : v) * sc;
            }
        }
        return;
    }
    if (dt == KVDType::MXFP4) {
        const uint32_t n_blks = (head_dim + 31u) >> 5u;
        const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
        const uint8_t* sc_p  = src;
        const uint8_t* dat_p = src + sc_bytes;
        for (uint32_t b = 0u; b < n_blks; ++b) {
            const float sc = kv_ue8m0_to_f32(sc_p[b]);
            const uint32_t d0 = b << 5u;
            const uint32_t d1 = std::min(d0 + 32u, head_dim);
            for (uint32_t d = d0; d < d1; ++d) {
                const uint32_t nib = (dat_p[d >> 1u] >> ((d & 1u) * 4u)) & 0x0Fu;
                dst[d] = fp4_e2m1_to_f32_lut(nib) * sc;
            }
        }
        return;
    }
    // KVDType::I4R or KVDType::I6R
    float scale = 0.0f;
    std::memcpy(&scale, src, sizeof(float));
    const uint8_t* lo_p = src + 4;
    if (dt == KVDType::I4R) {
        for (uint32_t d = 0; d < head_dim; d += 2) {
            const uint8_t pk = lo_p[d >> 1];
            dst[d] = (static_cast<float>(pk & 0x0Fu) - 7.5f) * scale;
            if (d + 1 < head_dim) {
                dst[d + 1] = (static_cast<float>(pk >> 4) - 7.5f) * scale;
            }
        }
    } else {
        const std::size_t lo_bytes = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
        const uint8_t* hi_p = src + 4 + lo_bytes;
        for (uint32_t d = 0; d < head_dim; ++d) {
            const uint32_t lo4 = (lo_p[d >> 1] >> ((d & 1u) * 4u)) & 0x0Fu;
            const uint32_t hi2 = (hi_p[d >> 2] >> ((d & 3u) * 2u)) & 0x03u;
            dst[d] = (static_cast<float>(lo4 | (hi2 << 4u)) - 31.5f) * scale;
        }
    }
    if (unrotate_i4r) {
        kv_fwht_unrotate(dst, head_dim);
    }
}


void kv_encode_nvfp4_heads_x05(const float* src, uint8_t* dst,
                               uint32_t n_heads, uint32_t head_dim) noexcept {
    static constexpr float kFp4Lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    const std::size_t stride = kv_head_stride_bytes(KVDType::NVFP4, head_dim);
    const uint32_t n_blks = (head_dim + 15u) >> 4u;
    const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
    for (uint32_t h = 0; h < n_heads; ++h) {
        const float* sp = src + static_cast<std::size_t>(h) * head_dim;
        uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
        std::memset(dp, 0, stride);

        float head_amax = 0.0f;
        for (uint32_t d = 0; d < head_dim; ++d) head_amax = std::max(head_amax, std::fabs(sp[d]));
        const float head_scale = (head_amax > 0.0f) ? (head_amax / (6.0f * 448.0f)) : 0.0f;
        std::memcpy(dp, &head_scale, sizeof(float));
        if (head_scale == 0.0f) continue;

        uint8_t* sc_p  = dp + 4;
        uint8_t* dat_p = dp + 4 + sc_bytes;
        const float inv_head_6 = 1.0f / (6.0f * head_scale);
        const float inv_head_4 = 1.0f / (4.0f * head_scale);
        for (uint32_t b = 0; b < n_blks; ++b) {
            const uint32_t d0 = b << 4u;
            const uint32_t d1 = std::min(d0 + 16u, head_dim);
            float blk_amax = 0.0f;
            for (uint32_t d = d0; d < d1; ++d) blk_amax = std::max(blk_amax, std::fabs(sp[d]));
            const uint8_t sc6 = f32_to_fp8_e4m3_pos(blk_amax * inv_head_6);
            const uint8_t sc4 = f32_to_fp8_e4m3_pos(blk_amax * inv_head_4);
            uint8_t best_sc = sc6;
            if (sc4 != sc6 && blk_amax > 0.0f) {
                const float e6 = head_scale * fp8_e4m3_pos_to_f32(sc6);
                const float e4 = head_scale * fp8_e4m3_pos_to_f32(sc4);
                const float i6 = (e6 > 0.0f) ? (1.0f / e6) : 0.0f;
                const float i4 = (e4 > 0.0f) ? (1.0f / e4) : 0.0f;
                float mse6 = 0.0f, mse4 = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) {
                    const float x = sp[d];
                    const float r6 = kFp4Lut[f32_to_fp4_e2m1(x * i6)] * e6 - x;
                    const float r4 = kFp4Lut[f32_to_fp4_e2m1(x * i4)] * e4 - x;
                    mse6 += r6 * r6;
                    mse4 += r4 * r4;
                }
                if (mse4 < mse6 * 0.9999f) best_sc = sc4;
            }
            sc_p[b] = best_sc;
            const float eff_s = head_scale * fp8_e4m3_pos_to_f32(best_sc);
            const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;
            for (uint32_t d = d0; d < d1; ++d) {
                const uint32_t nib = f32_to_fp4_e2m1(sp[d] * inv_s);
                dat_p[d >> 1u] |= static_cast<uint8_t>((nib & 0x0Fu) << ((d & 1u) * 4u));
            }
        }
    }
}

void kv_encode_k_heads(KVDType dt, const float* src, uint8_t* dst,
                       uint32_t n_heads, uint32_t head_dim) noexcept {
    kv_encode_heads(kv_k_dtype(dt), src, dst, n_heads, head_dim);
}

void kv_encode_v_heads(KVDType dt, const float* src, uint8_t* dst,
                       uint32_t n_heads, uint32_t head_dim) noexcept {
    if (dt == KVDType::Q8_NVFP4) {
        kv_encode_nvfp4_heads_x05(src, dst, n_heads, head_dim);
        return;
    }
    kv_encode_heads(kv_v_dtype(dt), src, dst, n_heads, head_dim);
}

void kv_decode_k_head(KVDType dt, const uint8_t* src, float* dst,
                      uint32_t head_dim, bool unrotate_i4r) noexcept {
    kv_decode_head(kv_k_dtype(dt), src, dst, head_dim, unrotate_i4r);
}

void kv_decode_v_head(KVDType dt, const uint8_t* src, float* dst,
                      uint32_t head_dim, bool unrotate_i4r) noexcept {
    kv_decode_head(kv_v_dtype(dt), src, dst, head_dim, unrotate_i4r);
}

void kv_compute_kq_equalizer(const float* k_calib, const float* q_calib,
                             uint32_t n_k_vecs, uint32_t n_q_vecs,
                             uint32_t head_dim, float alpha, float cap,
                             float* out_tk, float* out_inv_tk) noexcept {
    const float lo = (cap > 1.0f) ? (1.0f / cap) : 1.0f;
    const float hi = (cap > 1.0f) ? cap : 1.0f;
    std::vector<float> k_max(head_dim, 1e-6f);
    for (uint32_t i = 0; i < n_k_vecs; ++i) {
        const float* kv = k_calib + static_cast<std::size_t>(i) * head_dim;
        for (uint32_t d = 0; d < head_dim; ++d) {
            const float a = std::fabs(kv[d]);
            if (a > k_max[d]) k_max[d] = a;
        }
    }
    if (q_calib && n_q_vecs > 0u) {
        std::vector<float> q_max(head_dim, 1e-6f);
        for (uint32_t i = 0; i < n_q_vecs; ++i) {
            const float* qv = q_calib + static_cast<std::size_t>(i) * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) {
                const float a = std::fabs(qv[d]);
                if (a > q_max[d]) q_max[d] = a;
            }
        }
        for (uint32_t d = 0; d < head_dim; ++d) {
            const float r = std::pow(q_max[d] / k_max[d], alpha);
            const float tk = std::clamp(r, lo, hi);
            out_tk[d] = tk;
            out_inv_tk[d] = 1.0f / tk;
        }
    } else {
        double log_sum = 0.0;
        for (uint32_t d = 0; d < head_dim; ++d) log_sum += std::log(static_cast<double>(k_max[d]));
        const float gmean = static_cast<float>(std::exp(log_sum / std::max<uint32_t>(1u, head_dim)));
        for (uint32_t d = 0; d < head_dim; ++d) {
            const float r = std::pow(gmean / k_max[d], alpha);
            const float tk = std::clamp(r, lo, hi);
            out_tk[d] = tk;
            out_inv_tk[d] = 1.0f / tk;
        }
    }
}

void kv_apply_diag_scale(const float* src, float* dst, const float* diag,
                         uint32_t n_vecs, uint32_t head_dim) noexcept {
    for (uint32_t i = 0; i < n_vecs; ++i) {
        const float* s = src + static_cast<std::size_t>(i) * head_dim;
        float* o = dst + static_cast<std::size_t>(i) * head_dim;
        for (uint32_t d = 0; d < head_dim; ++d) o[d] = s[d] * diag[d];
    }
}

} // namespace si
