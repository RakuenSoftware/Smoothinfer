#include "runtime/kv_quant.h"

#include <algorithm>
#include <cmath>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <cstdlib>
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

inline float fp8_e4m3_signed_to_f32(uint8_t u) noexcept {
    const float v = fp8_e4m3_pos_to_f32(static_cast<uint8_t>(u & 0x7Fu));
    return (u & 0x80u) ? -v : v;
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

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
namespace {
__attribute__((target("avx2")))
inline __m256 avx2_wht8(__m256 v) noexcept {
    const __m256 s1_mask = _mm256_setr_ps(1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f);
    const __m256 s2_mask = _mm256_setr_ps(1.0f,  1.0f, -1.0f, -1.0f, 1.0f,  1.0f, -1.0f, -1.0f);
    const __m256 s4_mask = _mm256_setr_ps(1.0f,  1.0f,  1.0f,  1.0f, -1.0f, -1.0f, -1.0f, -1.0f);
    v = _mm256_add_ps(_mm256_mul_ps(v, s1_mask), _mm256_permute_ps(v, 0xB1));
    v = _mm256_add_ps(_mm256_mul_ps(v, s2_mask), _mm256_permute_ps(v, 0x4E));
    v = _mm256_add_ps(_mm256_mul_ps(v, s4_mask), _mm256_permute2f128_ps(v, v, 0x01));
    return v;
}

__attribute__((target("avx2")))
inline __m256 avx2_sign_xor(uint32_t off) noexcept {
    const uint32_t bits = kKvI4rSigns[(off >> 5) & 15u] >> (off & 31u);
    const __m256i sh = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256i b = _mm256_sllv_epi32(_mm256_set1_epi32(static_cast<int>(bits)), sh);
    return _mm256_castsi256_ps(_mm256_and_si256(b, _mm256_set1_epi32(static_cast<int>(0x80000000u))));
}

__attribute__((target("avx2")))
void kv_rht_block_avx2(float* x, uint32_t head_dim, uint32_t blk, bool fwd) noexcept {
    const __m256 v_inv = _mm256_set1_ps((blk == 16u) ? 0.25f : 0.17677669529663688f);
    if (blk == 16u) {
        for (uint32_t off = 0u; off < head_dim; off += 16u) {
            __m256 v0 = _mm256_loadu_ps(x + off);
            __m256 v1 = _mm256_loadu_ps(x + off + 8u);
            const __m256 m0 = avx2_sign_xor(off);
            const __m256 m1 = avx2_sign_xor(off + 8u);
            if (fwd) { v0 = _mm256_xor_ps(v0, m0); v1 = _mm256_xor_ps(v1, m1); }
            v0 = avx2_wht8(v0); v1 = avx2_wht8(v1);
            __m256 r0 = _mm256_mul_ps(_mm256_add_ps(v0, v1), v_inv);
            __m256 r1 = _mm256_mul_ps(_mm256_sub_ps(v0, v1), v_inv);
            if (!fwd) { r0 = _mm256_xor_ps(r0, m0); r1 = _mm256_xor_ps(r1, m1); }
            _mm256_storeu_ps(x + off, r0);
            _mm256_storeu_ps(x + off + 8u, r1);
        }
    } else {
        for (uint32_t off = 0u; off < head_dim; off += 32u) {
            __m256 v0 = _mm256_loadu_ps(x + off);
            __m256 v1 = _mm256_loadu_ps(x + off + 8u);
            __m256 v2 = _mm256_loadu_ps(x + off + 16u);
            __m256 v3 = _mm256_loadu_ps(x + off + 24u);
            const __m256 m0 = avx2_sign_xor(off);
            const __m256 m1 = avx2_sign_xor(off + 8u);
            const __m256 m2 = avx2_sign_xor(off + 16u);
            const __m256 m3 = avx2_sign_xor(off + 24u);
            if (fwd) {
                v0 = _mm256_xor_ps(v0, m0); v1 = _mm256_xor_ps(v1, m1);
                v2 = _mm256_xor_ps(v2, m2); v3 = _mm256_xor_ps(v3, m3);
            }
            v0 = avx2_wht8(v0); v1 = avx2_wht8(v1); v2 = avx2_wht8(v2); v3 = avx2_wht8(v3);
            __m256 a0 = _mm256_add_ps(v0, v1), a1 = _mm256_sub_ps(v0, v1);
            __m256 a2 = _mm256_add_ps(v2, v3), a3 = _mm256_sub_ps(v2, v3);
            __m256 r0 = _mm256_mul_ps(_mm256_add_ps(a0, a2), v_inv);
            __m256 r1 = _mm256_mul_ps(_mm256_add_ps(a1, a3), v_inv);
            __m256 r2 = _mm256_mul_ps(_mm256_sub_ps(a0, a2), v_inv);
            __m256 r3 = _mm256_mul_ps(_mm256_sub_ps(a1, a3), v_inv);
            if (!fwd) {
                r0 = _mm256_xor_ps(r0, m0); r1 = _mm256_xor_ps(r1, m1);
                r2 = _mm256_xor_ps(r2, m2); r3 = _mm256_xor_ps(r3, m3);
            }
            _mm256_storeu_ps(x + off, r0);
            _mm256_storeu_ps(x + off + 8u, r1);
            _mm256_storeu_ps(x + off + 16u, r2);
            _mm256_storeu_ps(x + off + 24u, r3);
        }
    }
}
inline bool has_cpu_avx2_rht() noexcept {
    static const bool ok = __builtin_cpu_supports("avx2");
    return ok;
}

inline bool has_cpu_avx2_fma() noexcept {
    static const bool ok = (__builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0);
    return ok;
}

__attribute__((always_inline, target("avx2,fma")))
inline float avx2_hsum8(__m256 v) noexcept {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((always_inline, target("avx2,fma")))
inline float avx2_hmax8(__m256 v) noexcept {
    __m128 s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_max_ps(s, _mm_movehl_ps(s, s));
    s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((always_inline, target("avx2,fma")))
inline float avx2_hmin8(__m256 v) noexcept {
    __m128 s = _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_min_ps(s, _mm_movehl_ps(s, s));
    s = _mm_min_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
void kv_encode_int4_1p_block16_avx2(const float* sp16, float g, float inv_g, float inv_7g,
                                    uint8_t& out_sc, uint8_t& out_zc, uint8_t* q_p8) noexcept {
    const __m256 vx0 = _mm256_loadu_ps(sp16);
    const __m256 vx1 = _mm256_loadu_ps(sp16 + 8u);
    const float vmin = avx2_hmin8(_mm256_min_ps(vx0, vx1));
    const float vmax = avx2_hmax8(_mm256_max_ps(vx0, vx1));
    const float x_sum = avx2_hsum8(_mm256_add_ps(vx0, vx1));
    const float x_mean = x_sum * (1.0f / 16.0f);
    const float mid = 0.5f * (vmin + vmax);
    if (!(vmax > vmin)) {
        out_sc = 0u;
        out_zc = f32_to_fp8_e4m3_signed(mid * inv_7g);
        std::memset(q_p8, 0, 8u);
        return;
    }
    const __m256 v_abs_mask = _mm256_set1_ps(-0.0f);
    const __m256 v7  = _mm256_set1_ps(7.0f);
    const __m256 vn7 = _mm256_set1_ps(-7.0f);
    const float z_inits[3] = { 0.0f, mid, x_mean };
    float best_err = 3.402823466e+38f;
    uint8_t best_sc = 1u, best_zc = 0u;
    __m256 best_vq0 = _mm256_setzero_ps();
    __m256 best_vq1 = _mm256_setzero_ps();
    for (int zi = 0; zi < 3; ++zi) {
        const uint8_t zc0 = (zi == 0) ? 0u : f32_to_fp8_e4m3_signed(z_inits[zi] * inv_7g);
        const float zf0 = (zi == 0) ? 0.0f : (g * 7.0f * fp8_e4m3_signed_to_f32(zc0));
        const __m256 vzf0 = _mm256_set1_ps(zf0);
        const __m256 dx0 = _mm256_sub_ps(vx0, vzf0);
        const __m256 dx1 = _mm256_sub_ps(vx1, vzf0);
        const float bmax = avx2_hmax8(_mm256_max_ps(_mm256_andnot_ps(v_abs_mask, dx0),
                                                    _mm256_andnot_ps(v_abs_mask, dx1)));
        if (!(bmax > 0.0f)) continue;
        const int base = static_cast<int>(f32_to_fp8_e4m3_pos((bmax * inv_g) * (1.0f / 7.0f)));
        for (int dd = -1; dd <= 2; ++dd) {
            const uint8_t ci = static_cast<uint8_t>(std::clamp(base + dd, 1, 0x7E));
            const float sc = g * fp8_e4m3_pos_to_f32(ci);
            const __m256 vsc  = _mm256_set1_ps(sc);
            const __m256 vinv = _mm256_set1_ps(1.0f / sc);
            const __m256 vq0 = _mm256_max_ps(vn7, _mm256_min_ps(v7,
                _mm256_round_ps(_mm256_mul_ps(dx0, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            const __m256 vq1 = _mm256_max_ps(vn7, _mm256_min_ps(v7,
                _mm256_round_ps(_mm256_mul_ps(dx1, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            const float q_sum  = avx2_hsum8(_mm256_add_ps(vq0, vq1));
            const float qq_sum = avx2_hsum8(_mm256_fmadd_ps(vq0, vq0, _mm256_mul_ps(vq1, vq1)));
            const float xq_sum = avx2_hsum8(_mm256_fmadd_ps(vx0, vq0, _mm256_mul_ps(vx1, vq1)));
            const __m256 ve0   = _mm256_fnmadd_ps(vq0, vsc, dx0);
            const __m256 ve1   = _mm256_fnmadd_ps(vq1, vsc, dx1);
            const float loss   = avx2_hsum8(_mm256_fmadd_ps(ve0, ve0, _mm256_mul_ps(ve1, ve1)));
            if (loss < best_err) {
                best_err = loss; best_sc = ci; best_zc = zc0;
                best_vq0 = vq0; best_vq1 = vq1;
            }
            const float q_mean = q_sum * (1.0f / 16.0f);
            const float var_q  = qq_sum - q_sum * q_mean;
            if (var_q > 1.0e-6f) {
                const float sc_star = (xq_sum - x_sum * q_mean) / var_q;
                if (sc_star > 0.0f) {
                    const uint8_t ls_sc = static_cast<uint8_t>(
                        std::clamp<int>(static_cast<int>(f32_to_fp8_e4m3_pos(sc_star * inv_g)), 1, 0x7E));
                    const float lsc = g * fp8_e4m3_pos_to_f32(ls_sc);
                    const float z_star = x_mean - lsc * q_mean;
                    const uint8_t ls_zc = f32_to_fp8_e4m3_signed(z_star * inv_7g);
                    const float lzf = g * 7.0f * fp8_e4m3_signed_to_f32(ls_zc);
                    const __m256 vlsc = _mm256_set1_ps(lsc);
                    const __m256 vlzf = _mm256_set1_ps(lzf);
                    const __m256 vl0  = _mm256_sub_ps(vx0, _mm256_fmadd_ps(vq0, vlsc, vlzf));
                    const __m256 vl1  = _mm256_sub_ps(vx1, _mm256_fmadd_ps(vq1, vlsc, vlzf));
                    const float err_ls = avx2_hsum8(_mm256_fmadd_ps(vl0, vl0, _mm256_mul_ps(vl1, vl1)));
                    if (err_ls < best_err) {
                        best_err = err_ls; best_sc = ls_sc; best_zc = ls_zc;
                        best_vq0 = vq0; best_vq1 = vq1;
                    }
                }
            }
        }
    }
    // Post-winner coordinate descent + 3x3 FP8 (sc, zc) neighbor polish (~-6.2% V MSE)
    {
        const uint8_t w_sc = best_sc;
        const uint8_t w_zc = best_zc;
        const uint8_t zs   = static_cast<uint8_t>(w_zc & 0x80u);
        const int     zm0  = static_cast<int>(w_zc & 0x7Fu);
        static constexpr int kDs[8] = {-1, -1, -1,  0,  0,  1,  1,  1};
        static constexpr int kDz[8] = {-1,  0,  1, -1,  1, -1,  0,  1};
        for (uint32_t nb = 0u; nb < 9u; ++nb) {
            uint8_t ci = w_sc;
            uint8_t zc = w_zc;
            if (nb > 0u) {
                ci = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(w_sc) + kDs[nb - 1u], 1, 0x7E));
                const int zm = zm0 + kDz[nb - 1u];
                if (zm < 0 || zm > 0x7E) continue;
                zc = static_cast<uint8_t>(zs | static_cast<uint8_t>(zm));
            }
            const float sc = g * fp8_e4m3_pos_to_f32(ci);
            const float zf = g * 7.0f * fp8_e4m3_signed_to_f32(zc);
            const __m256 vsc  = _mm256_set1_ps(sc);
            const __m256 vzf  = _mm256_set1_ps(zf);
            const __m256 vinv = _mm256_set1_ps(1.0f / sc);
            const __m256 dx0  = _mm256_sub_ps(vx0, vzf);
            const __m256 dx1  = _mm256_sub_ps(vx1, vzf);
            const __m256 vq0  = _mm256_max_ps(vn7, _mm256_min_ps(v7,
                _mm256_round_ps(_mm256_mul_ps(dx0, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            const __m256 vq1  = _mm256_max_ps(vn7, _mm256_min_ps(v7,
                _mm256_round_ps(_mm256_mul_ps(dx1, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            const __m256 ve0  = _mm256_fnmadd_ps(vq0, vsc, dx0);
            const __m256 ve1  = _mm256_fnmadd_ps(vq1, vsc, dx1);
            const float err   = avx2_hsum8(_mm256_fmadd_ps(ve0, ve0, _mm256_mul_ps(ve1, ve1)));
            if (err < best_err) {
                best_err = err; best_sc = ci; best_zc = zc;
                best_vq0 = vq0; best_vq1 = vq1;
            }
            if (nb == 0u) {
                const float q_sum  = avx2_hsum8(_mm256_add_ps(vq0, vq1));
                const float qq_sum = avx2_hsum8(_mm256_fmadd_ps(vq0, vq0, _mm256_mul_ps(vq1, vq1)));
                const float xq_sum = avx2_hsum8(_mm256_fmadd_ps(vx0, vq0, _mm256_mul_ps(vx1, vq1)));
                const float q_mean = q_sum * (1.0f / 16.0f);
                const float var_q  = qq_sum - q_sum * q_mean;
                if (var_q > 1.0e-6f) {
                    const float sc_star = (xq_sum - x_sum * q_mean) / var_q;
                    if (sc_star > 0.0f) {
                        const uint8_t ls_sc = static_cast<uint8_t>(
                            std::clamp<int>(static_cast<int>(f32_to_fp8_e4m3_pos(sc_star * inv_g)), 1, 0x7E));
                        const float lsc = g * fp8_e4m3_pos_to_f32(ls_sc);
                        const uint8_t ls_zc = f32_to_fp8_e4m3_signed((x_mean - lsc * q_mean) * inv_7g);
                        const float lzf = g * 7.0f * fp8_e4m3_signed_to_f32(ls_zc);
                        const __m256 vlsc = _mm256_set1_ps(lsc);
                        const __m256 vlzf = _mm256_set1_ps(lzf);
                        const __m256 vlinv = _mm256_set1_ps(1.0f / lsc);
                        const __m256 q2_0 = _mm256_max_ps(vn7, _mm256_min_ps(v7,
                            _mm256_round_ps(_mm256_mul_ps(_mm256_sub_ps(vx0, vlzf), vlinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                        const __m256 q2_1 = _mm256_max_ps(vn7, _mm256_min_ps(v7,
                            _mm256_round_ps(_mm256_mul_ps(_mm256_sub_ps(vx1, vlzf), vlinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                        const __m256 vl0  = _mm256_sub_ps(vx0, _mm256_fmadd_ps(q2_0, vlsc, vlzf));
                        const __m256 vl1  = _mm256_sub_ps(vx1, _mm256_fmadd_ps(q2_1, vlsc, vlzf));
                        const float err2  = avx2_hsum8(_mm256_fmadd_ps(vl0, vl0, _mm256_mul_ps(vl1, vl1)));
                        if (err2 < best_err) {
                            best_err = err2; best_sc = ls_sc; best_zc = ls_zc;
                            best_vq0 = q2_0; best_vq1 = q2_1;
                        }
                    }
                }
            }
        }
    }
    out_sc = best_sc;
    out_zc = best_zc;
    alignas(32) int32_t q16[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(q16 + 0u), _mm256_cvtps_epi32(best_vq0));
    _mm256_store_si256(reinterpret_cast<__m256i*>(q16 + 8u), _mm256_cvtps_epi32(best_vq1));
    for (int i = 0; i < 8; ++i) {
        const int32_t a = q16[i * 2 + 0];
        const int32_t b = q16[i * 2 + 1];
        const uint8_t n0 = (a < 0) ? static_cast<uint8_t>(8u | static_cast<uint32_t>(-a)) : static_cast<uint8_t>(a & 7u);
        const uint8_t n1 = (b < 0) ? static_cast<uint8_t>(8u | static_cast<uint32_t>(-b)) : static_cast<uint8_t>(b & 7u);
        q_p8[i] = static_cast<uint8_t>(n0 | (n1 << 4u));
    }
}

template <int BITS>
__attribute__((target("avx2,fma")))
void kv_encode_tightaff_int56_block16_fit_avx2(const float* sp16, float& out_sc, float& out_zf) noexcept {
    static_assert(BITS == 5 || BITS == 6);
    constexpr float kFLevels   = static_cast<float>(1 << BITS);
    constexpr float kInvLevels = 1.0f / kFLevels;
    constexpr float kFMin      = static_cast<float>(-(1 << (BITS - 1)));
    constexpr float kFMax      = static_cast<float>((1 << (BITS - 1)) - 1);
    const __m256 vx0 = _mm256_loadu_ps(sp16);
    const __m256 vx1 = _mm256_loadu_ps(sp16 + 8u);
    const float vmin = avx2_hmin8(_mm256_min_ps(vx0, vx1));
    const float vmax = avx2_hmax8(_mm256_max_ps(vx0, vx1));
    const float x_sum = avx2_hsum8(_mm256_add_ps(vx0, vx1));
    const float x_mean = x_sum * (1.0f / 16.0f);
    float sc = 0.0f;
    float zf = 0.5f * (vmin + vmax);
    if (vmax > vmin) {
        sc = (vmax - vmin) * kInvLevels;
        const __m256 v_min = _mm256_set1_ps(kFMin);
        const __m256 v_max = _mm256_set1_ps(kFMax);
        const __m256 v_half = _mm256_set1_ps(0.5f);
        for (int it = 0; it < 4; ++it) {
            const float inv = (sc > 1.0e-30f) ? (1.0f / sc) : 0.0f;
            const __m256 vzf  = _mm256_set1_ps(zf);
            const __m256 vinv = _mm256_set1_ps(inv);
            const __m256 fq0 = _mm256_add_ps(_mm256_max_ps(v_min, _mm256_min_ps(v_max,
                _mm256_round_ps(_mm256_mul_ps(_mm256_sub_ps(vx0, vzf), vinv), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC))), v_half);
            const __m256 fq1 = _mm256_add_ps(_mm256_max_ps(v_min, _mm256_min_ps(v_max,
                _mm256_round_ps(_mm256_mul_ps(_mm256_sub_ps(vx1, vzf), vinv), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC))), v_half);
            const float q_sum  = avx2_hsum8(_mm256_add_ps(fq0, fq1));
            const float qq_sum = avx2_hsum8(_mm256_fmadd_ps(fq0, fq0, _mm256_mul_ps(fq1, fq1)));
            const float xq_sum = avx2_hsum8(_mm256_fmadd_ps(vx0, fq0, _mm256_mul_ps(vx1, fq1)));
            const float q_mean = q_sum * (1.0f / 16.0f);
            const float var_q  = qq_sum - q_sum * q_mean;
            if (var_q > 1.0e-6f) {
                const float sc_new = (xq_sum - x_sum * q_mean) / var_q;
                if (sc_new > 1.0e-30f) {
                    sc = sc_new;
                    zf = x_mean - sc * q_mean;
                }
            }
        }
    }
    out_sc = sc;
    out_zf = zf;
}
} // namespace
#endif

void kv_rht_block_rotate(float* x, uint32_t head_dim, uint32_t blk) noexcept {
    if (blk < 2u || !is_pow2(blk) || head_dim < blk || (head_dim % blk) != 0u) return;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if ((blk == 16u || blk == 32u) && has_cpu_avx2_rht()) {
        kv_rht_block_avx2(x, head_dim, blk, true);
        return;
    }
#endif
    const float inv = 1.0f / std::sqrt(static_cast<float>(blk));
    for (uint32_t off = 0u; off < head_dim; off += blk) {
        for (uint32_t i = 0u; i < blk; ++i) {
            if (sign_bit(off + i)) x[off + i] = -x[off + i];
        }
        fwht_inplace(x + off, blk);
        for (uint32_t i = 0u; i < blk; ++i) x[off + i] *= inv;
    }
}

void kv_rht_block_unrotate(float* y, uint32_t head_dim, uint32_t blk) noexcept {
    if (blk < 2u || !is_pow2(blk) || head_dim < blk || (head_dim % blk) != 0u) return;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if ((blk == 16u || blk == 32u) && has_cpu_avx2_rht()) {
        kv_rht_block_avx2(y, head_dim, blk, false);
        return;
    }
#endif
    const float inv = 1.0f / std::sqrt(static_cast<float>(blk));
    for (uint32_t off = 0u; off < head_dim; off += blk) {
        fwht_inplace(y + off, blk);
        for (uint32_t i = 0u; i < blk; ++i) {
            const float v = y[off + i] * inv;
            y[off + i] = sign_bit(off + i) ? -v : v;
        }
    }
}

template <int BITS>
static void kv_encode_tightaff_int56_heads(const float* src, uint8_t* dst,
                                           uint32_t n_heads, uint32_t head_dim,
                                           std::size_t stride) noexcept {
    // TightAff INT5/INT6 V encoder (block size 16, zero rotation):
    //   Word 0: f16(g_span) | (f16(g_z) << 16), where g_s = g_span / (1 << BITS)
    //   +4:             sc_b bytes uint8_t s_u8[b] -> sc = g_s * (s_u8 / 255.0f)
    //   +4 + sc_b:      sc_b bytes int8_t  z_i8[b] -> zf = g_z * (z_i8 / 127.0f)
    //   +4 + 2*sc_b:    lo4 (align4(ceil(hd/2))) + hi (hi1 for BITS=5, hi2 for BITS=6)
    //   Reconstruction: x ~= (zf + 0.5f * sc) + sc * q_i, q_i = u - HALF in [-HALF .. HALF-1].
    static_assert(BITS == 5 || BITS == 6);
    constexpr int kLevels = 1 << BITS;
    constexpr int kHalf   = 1 << (BITS - 1);
    constexpr float kFLevels = static_cast<float>(kLevels);
    constexpr float kInvLevels = 1.0f / kFLevels;
    const uint32_t n_blks = (head_dim + 15u) >> 4u;
    const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
    const std::size_t lo4_bytes = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
    float sc_f[64];
    float zf_f[64];
    for (uint32_t h = 0u; h < n_heads; ++h) {
        const float* sp = src + static_cast<std::size_t>(h) * head_dim;
        uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
        std::memset(dp, 0, stride);
        float gs_max = 0.0f;
        float gz_max = 0.0f;
        for (uint32_t b = 0u; b < n_blks; ++b) {
            const uint32_t d0 = b << 4u;
            const uint32_t d1 = std::min(d0 + 16u, head_dim);
            const uint32_t blen = d1 - d0;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
            if (blen == 16u && has_cpu_avx2_fma()) {
                float sc = 0.0f, zf = 0.0f;
                kv_encode_tightaff_int56_block16_fit_avx2<BITS>(sp + d0, sc, zf);
                sc_f[b] = sc;
                zf_f[b] = zf;
                gs_max = std::max(gs_max, sc);
                gz_max = std::max(gz_max, std::fabs(zf));
                continue;
            }
#endif
            float vmin = sp[d0], vmax = sp[d0], x_sum = 0.0f;
            for (uint32_t d = d0; d < d1; ++d) {
                vmin = std::min(vmin, sp[d]);
                vmax = std::max(vmax, sp[d]);
                x_sum += sp[d];
            }
            const float x_mean = x_sum / static_cast<float>(blen);
            float sc = 0.0f;
            float zf = 0.5f * (vmin + vmax);
            if (vmax > vmin) {
                sc = (vmax - vmin) * kInvLevels;
                for (int it = 0; it < 4; ++it) {
                    const float inv = (sc > 1.0e-30f) ? (1.0f / sc) : 0.0f;
                    float q_sum = 0.0f, qq_sum = 0.0f, xq_sum = 0.0f;
                    for (uint32_t d = d0; d < d1; ++d) {
                        const int qi = std::clamp<int>(
                            static_cast<int>(std::floor((sp[d] - zf) * inv)), -kHalf, kHalf - 1);
                        const float fq = static_cast<float>(qi) + 0.5f;
                        q_sum += fq;
                        qq_sum += fq * fq;
                        xq_sum += sp[d] * fq;
                    }
                    const float q_mean = q_sum / static_cast<float>(blen);
                    const float var_q = qq_sum - q_sum * q_mean;
                    if (var_q > 1.0e-6f) {
                        const float sc_new = (xq_sum - x_sum * q_mean) / var_q;
                        if (sc_new > 1.0e-30f) {
                            sc = sc_new;
                            zf = x_mean - sc * q_mean;
                        }
                    }
                }
            }
            sc_f[b] = sc;
            zf_f[b] = zf;
            gs_max = std::max(gs_max, sc);
            gz_max = std::max(gz_max, std::fabs(zf));
        }
        const uint16_t gs_h = f32_to_f16(gs_max * kFLevels);
        const uint16_t gz_h = f32_to_f16(gz_max);
        const uint32_t hdr = static_cast<uint32_t>(gs_h) | (static_cast<uint32_t>(gz_h) << 16u);
        std::memcpy(dp, &hdr, sizeof(uint32_t));
        const float gs_f = f16_to_f32(gs_h) * kInvLevels;
        const float gz_f = f16_to_f32(gz_h);
        const float inv_gs = (gs_f > 0.0f) ? (255.0f / gs_f) : 0.0f;
        const float inv_gz = (gz_f > 0.0f) ? (127.0f / gz_f) : 0.0f;
        uint8_t* su_p = dp + 4u;
        int8_t*  zi_p = reinterpret_cast<int8_t*>(su_p + sc_bytes);
        uint8_t* lo_p = dp + 4u + 2u * sc_bytes;
        uint8_t* hi_p = lo_p + lo4_bytes;
        for (uint32_t b = 0u; b < n_blks; ++b) {
            const uint32_t d0 = b << 4u;
            const uint32_t d1 = std::min(d0 + 16u, head_dim);
            const uint32_t blen = d1 - d0;
            const uint8_t su = (gs_f > 0.0f)
                ? static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::nearbyintf(sc_f[b] * inv_gs)), 0, 255))
                : 0u;
            const float sc_q = gs_f * (static_cast<float>(su) * (1.0f / 255.0f));
            const float inv_q = (sc_q > 1.0e-30f) ? (1.0f / sc_q) : 0.0f;
            float zf_adj = zf_f[b];
            if (sc_q > 1.0e-30f && gz_f > 0.0f) {
                float x_sum = 0.0f, q_sum = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) {
                    x_sum += sp[d];
                    const int qi = std::clamp<int>(static_cast<int>(std::floor((sp[d] - zf_f[b]) * inv_q)), -kHalf, kHalf - 1);
                    q_sum += static_cast<float>(qi) + 0.5f;
                }
                zf_adj = (x_sum - sc_q * q_sum) / static_cast<float>(blen);
            }
            const int8_t zi = (gz_f > 0.0f)
                ? static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::nearbyintf(zf_adj * inv_gz)), -127, 127))
                : 0;
            su_p[b] = su;
            zi_p[b] = zi;
            const float zf_q = gz_f * (static_cast<float>(zi) * (1.0f / 127.0f));
            for (uint32_t d = d0; d < d1; ++d) {
                const int qi = (sc_q > 1.0e-30f)
                    ? std::clamp<int>(static_cast<int>(std::floor((sp[d] - zf_q) * inv_q)), -kHalf, kHalf - 1)
                    : 0;
                const uint32_t u = static_cast<uint32_t>(qi + kHalf);
                lo_p[d >> 1u] |= static_cast<uint8_t>((u & 0x0Fu) << ((d & 1u) * 4u));
                if constexpr (BITS == 5) {
                    hi_p[d >> 3u] |= static_cast<uint8_t>(((u >> 4u) & 0x01u) << (d & 7u));
                } else {
                    hi_p[d >> 2u] |= static_cast<uint8_t>(((u >> 4u) & 0x03u) << ((d & 3u) * 2u));
                }
            }
        }
    }
}

template <int BITS>
static void kv_decode_tightaff_int56_head(const uint8_t* src, float* dst, uint32_t head_dim) noexcept {
    static_assert(BITS == 5 || BITS == 6);
    constexpr int kHalf = 1 << (BITS - 1);
    constexpr float kInvLevels = 1.0f / static_cast<float>(1 << BITS);
    uint32_t hdr = 0u;
    std::memcpy(&hdr, src, sizeof(uint32_t));
    const float gs_step = f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (kInvLevels * (1.0f / 255.0f));
    const float gz_step = f16_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
    const uint32_t n_blks = (head_dim + 15u) >> 4u;
    const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
    const std::size_t lo4_bytes = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
    const uint8_t* su_p = src + 4u;
    const int8_t*  zi_p = reinterpret_cast<const int8_t*>(su_p + sc_bytes);
    const uint8_t* lo_p = src + 4u + 2u * sc_bytes;
    const uint8_t* hi_p = lo_p + lo4_bytes;
    for (uint32_t b = 0u; b < n_blks; ++b) {
        const float sc = gs_step * static_cast<float>(su_p[b]);
        const float z_eff = gz_step * static_cast<float>(zi_p[b]) + 0.5f * sc;
        const uint32_t d0 = b << 4u;
        const uint32_t d1 = std::min(d0 + 16u, head_dim);
        for (uint32_t d = d0; d < d1; ++d) {
            const uint32_t lo4 = (lo_p[d >> 1u] >> ((d & 1u) * 4u)) & 0x0Fu;
            uint32_t hi = 0u;
            if constexpr (BITS == 5) {
                hi = (hi_p[d >> 3u] >> (d & 7u)) & 0x01u;
            } else {
                hi = (hi_p[d >> 2u] >> ((d & 3u) * 2u)) & 0x03u;
            }
            const int32_t qi = static_cast<int32_t>(lo4 | (hi << 4u)) - kHalf;
            dst[d] = z_eff + static_cast<float>(qi) * sc;
        }
    }
}

template <int BITS>
static void kv_encode_sym_blk32_heads(const float* src, uint8_t* dst,
                                      uint32_t n_heads, uint32_t head_dim,
                                      std::size_t stride) noexcept {
    static_assert(BITS == 4 || BITS == 5 || BITS == 6);
    constexpr int kHalf = (1 << (BITS - 1));
    constexpr int kQMax = kHalf - 1;
    const uint32_t n_blks = (head_dim + 31u) >> 5u;
    const std::size_t sc_b  = ((static_cast<std::size_t>(n_blks) * 2u) + 3u) & ~std::size_t(3u);
    const std::size_t lo4_b = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
    for (uint32_t h = 0u; h < n_heads; ++h) {
        const float* sp = src + static_cast<std::size_t>(h) * head_dim;
        uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
        std::memset(dp, 0, stride);
        auto* sc_p = reinterpret_cast<uint16_t*>(dp);
        uint8_t* lo_p = dp + sc_b;
        uint8_t* hi_p = lo_p + lo4_b;
        for (uint32_t b = 0u; b < n_blks; ++b) {
            const uint32_t d0 = b << 5u;
            const uint32_t d1 = std::min(d0 + 32u, head_dim);
            float amax = 0.0f;
            for (uint32_t d = d0; d < d1; ++d) amax = std::max(amax, std::fabs(sp[d]));
            uint16_t sc_h = f32_to_f16(amax / static_cast<float>(kQMax));
            float sc = f16_to_f32(sc_h);
            // 1-step non-clipping LS FP16 scale polish
            if (sc > 0.0f) {
                const float inv0 = 1.0f / sc;
                float qq = 0.0f, xq = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) {
                    const float qf = static_cast<float>(std::clamp<int>(static_cast<int>(std::lrintf(sp[d] * inv0)), -kQMax, kQMax));
                    qq += qf * qf;
                    xq += sp[d] * qf;
                }
                if (qq > 0.0f && xq > 0.0f) {
                    const uint16_t ls_h = f32_to_f16(xq / qq);
                    const float sc_ls = f16_to_f32(ls_h);
                    if (sc_ls > 0.0f && ls_h != sc_h && amax <= (static_cast<float>(kQMax) + 0.5f) * sc_ls) {
                        const float inv_ls = 1.0f / sc_ls;
                        float e0 = 0.0f, e1 = 0.0f;
                        for (uint32_t d = d0; d < d1; ++d) {
                            const float d0e = sp[d] - sc * static_cast<float>(std::clamp<int>(static_cast<int>(std::lrintf(sp[d] * inv0)), -kQMax, kQMax));
                            const float d1e = sp[d] - sc_ls * static_cast<float>(std::clamp<int>(static_cast<int>(std::lrintf(sp[d] * inv_ls)), -kQMax, kQMax));
                            e0 += d0e * d0e;
                            e1 += d1e * d1e;
                        }
                        if (e1 < e0) { sc_h = ls_h; sc = sc_ls; }
                    }
                }
            }
            sc_p[b] = sc_h;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (uint32_t d = d0; d < d1; ++d) {
                const int qi = (sc > 0.0f) ? std::clamp<int>(static_cast<int>(std::lrintf(sp[d] * inv)), -kQMax, kQMax) : 0;
                const uint32_t u = static_cast<uint32_t>(qi + kHalf);
                lo_p[d >> 1u] |= static_cast<uint8_t>((u & 0x0Fu) << ((d & 1u) * 4u));
                if constexpr (BITS == 5) {
                    hi_p[d >> 3u] |= static_cast<uint8_t>(((u >> 4u) & 0x01u) << (d & 7u));
                } else if constexpr (BITS == 6) {
                    hi_p[d >> 2u] |= static_cast<uint8_t>(((u >> 4u) & 0x03u) << ((d & 3u) * 2u));
                }
            }
        }
    }
}

template <int BITS>
static void kv_decode_sym_blk32_head(const uint8_t* src, float* dst, uint32_t head_dim) noexcept {
    static_assert(BITS == 4 || BITS == 5 || BITS == 6);
    constexpr int kHalf = (1 << (BITS - 1));
    const uint32_t n_blks = (head_dim + 31u) >> 5u;
    const std::size_t sc_b  = ((static_cast<std::size_t>(n_blks) * 2u) + 3u) & ~std::size_t(3u);
    const std::size_t lo4_b = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
    const auto* sc_p = reinterpret_cast<const uint16_t*>(src);
    const uint8_t* lo_p = src + sc_b;
    const uint8_t* hi_p = lo_p + lo4_b;
    for (uint32_t b = 0u; b < n_blks; ++b) {
        const float sc = f16_to_f32(sc_p[b]);
        const uint32_t d0 = b << 5u;
        const uint32_t d1 = std::min(d0 + 32u, head_dim);
        for (uint32_t d = d0; d < d1; ++d) {
            const uint32_t lo4 = (lo_p[d >> 1u] >> ((d & 1u) * 4u)) & 0x0Fu;
            uint32_t hi = 0u;
            if constexpr (BITS == 5) {
                hi = (hi_p[d >> 3u] >> (d & 7u)) & 0x01u;
            } else if constexpr (BITS == 6) {
                hi = (hi_p[d >> 2u] >> ((d & 3u) * 2u)) & 0x03u;
            }
            const int32_t qi = static_cast<int32_t>(lo4 | (hi << 4u)) - kHalf;
            dst[d] = static_cast<float>(qi) * sc;
        }
    }
}

void kv_encode_heads(KVDType dt, const float* src, uint8_t* dst,
                     uint32_t n_heads, uint32_t head_dim) noexcept {
    const std::size_t stride = kv_head_stride_bytes(dt, head_dim);
    if (dt == KVDType::K4_INT4) { kv_encode_sym_blk32_heads<4>(src, dst, n_heads, head_dim, stride); return; }
    if (dt == KVDType::K5_INT5) { kv_encode_sym_blk32_heads<5>(src, dst, n_heads, head_dim, stride); return; }
    if (dt == KVDType::K6_INT6) { kv_encode_sym_blk32_heads<6>(src, dst, n_heads, head_dim, stride); return; }
    if (dt == KVDType::Q8_INT5) {
        kv_encode_tightaff_int56_heads<5>(src, dst, n_heads, head_dim, stride);
        return;
    }
    if (dt == KVDType::Q8_INT6) {
        kv_encode_tightaff_int56_heads<6>(src, dst, n_heads, head_dim, stride);
        return;
    }
    if (dt == KVDType::Q8_INT8) {
        // Planar FP16-per-32 Q8_0 with 1-step closed-form LS scale refinement (~-1.9% MSE vs amax/127)
        const uint32_t n_blks = (head_dim + 31u) >> 5u;
        const std::size_t sc_bytes = ((static_cast<std::size_t>(n_blks) * 2u) + 3u) & ~std::size_t(3u);
        for (uint32_t h = 0u; h < n_heads; ++h) {
            const float* sp = src + static_cast<std::size_t>(h) * head_dim;
            uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
            std::memset(dp, 0, stride);
            auto* sc_p = reinterpret_cast<uint16_t*>(dp);
            auto* q_p  = reinterpret_cast<int8_t*>(dp + sc_bytes);
            for (uint32_t b = 0u; b < n_blks; ++b) {
                const uint32_t d0 = b << 5u;
                const uint32_t d1 = std::min(d0 + 32u, head_dim);
                float amax = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) amax = std::max(amax, std::fabs(sp[d]));
                uint16_t sc_h = f32_to_f16(amax / 127.0f);
                const float sc0 = f16_to_f32(sc_h);
                const float inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
                float qq = 0.0f, xq = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) {
                    const int qv = std::clamp(static_cast<int>(std::lrintf(sp[d] * inv0)), -127, 127);
                    q_p[d] = static_cast<int8_t>(qv);
                    const float fq = static_cast<float>(qv);
                    qq += fq * fq;
                    xq += sp[d] * fq;
                }
                if (qq > 0.0f && xq > 0.0f) {
                    const uint16_t ls_h = f32_to_f16(xq / qq);
                    const float sc_ls = f16_to_f32(ls_h);
                    if (sc_ls > 0.0f && ls_h != sc_h && amax <= 127.5f * sc_ls) {
                        float err0 = 0.0f, err1 = 0.0f;
                        const float inv_ls = 1.0f / sc_ls;
                        for (uint32_t d = d0; d < d1; ++d) {
                            const float e0 = sp[d] - sc0 * static_cast<float>(q_p[d]);
                            const int q1 = std::clamp(static_cast<int>(std::lrintf(sp[d] * inv_ls)), -127, 127);
                            const float e1 = sp[d] - sc_ls * static_cast<float>(q1);
                            err0 += e0 * e0;
                            err1 += e1 * e1;
                        }
                        if (err1 < err0) {
                            sc_h = ls_h;
                            for (uint32_t d = d0; d < d1; ++d) {
                                q_p[d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(sp[d] * inv_ls)), -127, 127));
                            }
                        }
                    }
                }
                sc_p[b] = sc_h;
            }
        }
        return;
    }
    if (dt == KVDType::Q8_INT4 || dt == KVDType::F16_INT4) {
        // Canonical Single-Plane Affine Signed-Magnitude INT4 V (84 B @ d=128):
        //   V[d] = g * (ue4m3(s[b]) * q[d] + 7.0f * se4m3(z[b])), q[d] in {-7..+7}
        // Uses non-clipping dd in [0..3] + closed-form 2-parameter Affine-LS (s*, z*) over {0, mid, mean}.
        const uint32_t n_blks = (head_dim + 15u) >> 4u;
        const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
        auto q_e0m3 = [](float x) noexcept -> int32_t {
            float r = std::nearbyintf(x);
            if (r > 7.0f) r = 7.0f;
            if (r < -7.0f) r = -7.0f;
            return static_cast<int32_t>(r);
        };
        auto pack_nib = [](int32_t q) noexcept -> uint8_t {
            return (q < 0) ? static_cast<uint8_t>(8u | static_cast<uint32_t>(-q))
                           : static_cast<uint8_t>(q & 7u);
        };
        for (uint32_t h = 0u; h < n_heads; ++h) {
            const float* sp = src + static_cast<std::size_t>(h) * head_dim;
            uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
            std::memset(dp, 0, stride);
            float head_amax = 0.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) head_amax = std::max(head_amax, std::fabs(sp[d]));
            if (!(head_amax > 0.0f)) continue;
            const float g = head_amax / (448.0f * 7.0f);
            const float inv_g = 1.0f / g;
            const float inv_7g = inv_g * (1.0f / 7.0f);
            std::memcpy(dp, &g, sizeof(float));
            uint8_t* sc_p = dp + 4u;
            uint8_t* zc_p = sc_p + sc_bytes;
            uint8_t* q_p  = zc_p + sc_bytes;
            for (uint32_t b = 0u; b < n_blks; ++b) {
                const uint32_t d0 = b << 4u;
                const uint32_t d1 = std::min(d0 + 16u, head_dim);
                const uint32_t blen = d1 - d0;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
                if (blen == 16u && has_cpu_avx2_fma()) {
                    kv_encode_int4_1p_block16_avx2(sp + d0, g, inv_g, inv_7g, sc_p[b], zc_p[b], q_p + b * 8u);
                    continue;
                }
#endif
                float vmin = sp[d0], vmax = sp[d0], x_sum = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) {
                    vmin = std::min(vmin, sp[d]);
                    vmax = std::max(vmax, sp[d]);
                    x_sum += sp[d];
                }
                const float x_mean = x_sum / static_cast<float>(blen);
                const float mid = 0.5f * (vmin + vmax);
                if (!(vmax > vmin)) {
                    sc_p[b] = 0u;
                    zc_p[b] = f32_to_fp8_e4m3_signed(mid * inv_7g);
                    continue;
                }
                const float z_inits[3] = { 0.0f, mid, x_mean };
                float best_err = 3.402823466e+38f;
                uint8_t best_sc = 1u, best_zc = 0u;
                uint8_t best_n[16] = {};
                for (int zi = 0; zi < 3; ++zi) {
                    const uint8_t zc0 = (zi == 0) ? 0u : f32_to_fp8_e4m3_signed(z_inits[zi] * inv_7g);
                    const float zf0 = (zi == 0) ? 0.0f : (g * 7.0f * fp8_e4m3_signed_to_f32(zc0));
                    float bmax = 0.0f;
                    for (uint32_t d = d0; d < d1; ++d) bmax = std::max(bmax, std::fabs(sp[d] - zf0));
                    if (!(bmax > 0.0f)) continue;
                    const int base = static_cast<int>(f32_to_fp8_e4m3_pos((bmax * inv_g) / 7.0f));
                    for (int dd = -1; dd <= 2; ++dd) {
                        const uint8_t ci = static_cast<uint8_t>(std::clamp(base + dd, 1, 0x7E));
                        const float sc = g * fp8_e4m3_pos_to_f32(ci);
                        const float inv = 1.0f / sc;
                        uint8_t nibs[16];
                        int8_t qq[16];
                        float q_sum = 0.0f, qq_sum = 0.0f, xq_sum = 0.0f, loss = 0.0f;
                        for (uint32_t i = 0u; i < blen; ++i) {
                            const float x = sp[d0 + i];
                            const int32_t q = q_e0m3((x - zf0) * inv);
                            qq[i] = static_cast<int8_t>(q);
                            nibs[i] = pack_nib(q);
                            const float fq = static_cast<float>(q);
                            q_sum += fq; qq_sum += fq * fq; xq_sum += x * fq;
                            const float e = x - (zf0 + sc * fq);
                            loss += e * e;
                        }
                        if (loss < best_err) {
                            best_err = loss; best_sc = ci; best_zc = zc0;
                            std::memcpy(best_n, nibs, blen);
                        }
                        const float q_mean = q_sum / static_cast<float>(blen);
                        const float var_q = qq_sum - q_sum * q_mean;
                        if (var_q > 1.0e-6f) {
                            const float sc_star = (xq_sum - x_sum * q_mean) / var_q;
                            if (sc_star > 0.0f) {
                                const uint8_t ls_sc = static_cast<uint8_t>(
                                    std::clamp<int>(static_cast<int>(f32_to_fp8_e4m3_pos(sc_star * inv_g)), 1, 0x7E));
                                const float lsc = g * fp8_e4m3_pos_to_f32(ls_sc);
                                const float z_star = x_mean - lsc * q_mean;
                                const uint8_t ls_zc = f32_to_fp8_e4m3_signed(z_star * inv_7g);
                                const float lzf = g * 7.0f * fp8_e4m3_signed_to_f32(ls_zc);
                                float err_ls = 0.0f;
                                for (uint32_t i = 0u; i < blen; ++i) {
                                    const float e = sp[d0 + i] - (lzf + lsc * static_cast<float>(qq[i]));
                                    err_ls += e * e;
                                }
                                if (err_ls < best_err) {
                                    best_err = err_ls; best_sc = ls_sc; best_zc = ls_zc;
                                    std::memcpy(best_n, nibs, blen);
                                }
                            }
                        }
                    }
                }
                // Post-winner coordinate descent + 3x3 FP8 (sc, zc) neighbor polish
                {
                    auto eval_sc = [&](uint8_t ci, uint8_t zc, bool do_ols) {
                        const float sc = g * fp8_e4m3_pos_to_f32(ci);
                        const float zf = g * 7.0f * fp8_e4m3_signed_to_f32(zc);
                        const float inv = 1.0f / sc;
                        uint8_t nb[16];
                        float q_sum = 0.0f, qq_sum = 0.0f, xq_sum = 0.0f, err = 0.0f;
                        for (uint32_t i = 0u; i < blen; ++i) {
                            const float x = sp[d0 + i];
                            const int32_t q = q_e0m3((x - zf) * inv);
                            nb[i] = pack_nib(q);
                            const float fq = static_cast<float>(q);
                            q_sum += fq; qq_sum += fq * fq; xq_sum += x * fq;
                            const float e = x - (zf + sc * fq);
                            err += e * e;
                        }
                        if (err < best_err) {
                            best_err = err; best_sc = ci; best_zc = zc;
                            std::memcpy(best_n, nb, blen);
                        }
                        if (do_ols) {
                            const float q_mean = q_sum / static_cast<float>(blen);
                            const float var_q  = qq_sum - q_sum * q_mean;
                            if (var_q > 1.0e-6f) {
                                const float sc_star = (xq_sum - x_sum * q_mean) / var_q;
                                if (sc_star > 0.0f) {
                                    const uint8_t ls_sc = static_cast<uint8_t>(
                                        std::clamp<int>(static_cast<int>(f32_to_fp8_e4m3_pos(sc_star * inv_g)), 1, 0x7E));
                                    const float lsc = g * fp8_e4m3_pos_to_f32(ls_sc);
                                    const uint8_t ls_zc = f32_to_fp8_e4m3_signed((x_mean - lsc * q_mean) * inv_7g);
                                    const float lzf = g * 7.0f * fp8_e4m3_signed_to_f32(ls_zc);
                                    const float linv = 1.0f / lsc;
                                    float err2 = 0.0f;
                                    for (uint32_t i = 0u; i < blen; ++i) {
                                        const float x = sp[d0 + i];
                                        const int32_t q = q_e0m3((x - lzf) * linv);
                                        nb[i] = pack_nib(q);
                                        const float e = x - (lzf + lsc * static_cast<float>(q));
                                        err2 += e * e;
                                    }
                                    if (err2 < best_err) {
                                        best_err = err2; best_sc = ls_sc; best_zc = ls_zc;
                                        std::memcpy(best_n, nb, blen);
                                    }
                                }
                            }
                        }
                    };
                    eval_sc(best_sc, best_zc, true);
                    const uint8_t c0 = best_sc, z0 = best_zc;
                    const uint8_t zs = static_cast<uint8_t>(z0 & 0x80u);
                    const int zm0    = static_cast<int>(z0 & 0x7Fu);
                    for (int ds = -1; ds <= 1; ++ds) {
                        const uint8_t ci = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(c0) + ds, 1, 0x7E));
                        for (int dz = -1; dz <= 1; ++dz) {
                            if (ds == 0 && dz == 0) continue;
                            const int zm = zm0 + dz;
                            if (zm < 0 || zm > 0x7E) continue;
                            eval_sc(ci, static_cast<uint8_t>(zs | static_cast<uint8_t>(zm)), false);
                        }
                    }
                }
                sc_p[b] = best_sc;
                zc_p[b] = best_zc;
                for (uint32_t d = d0; d < d1; ++d) {
                    const uint32_t sh = (d & 1u) * 4u;
                    q_p[d >> 1u] |= static_cast<uint8_t>((best_n[d - d0] & 0x0Fu) << sh);
                }
            }
        }
        return;
    }
    if (dt == KVDType::Q8_INT4_2P || dt == KVDType::F16_INT4_2P) {
        // Option A: Shared-2P Rescaled E0M3 INT4 V (bijective radix 15, 225 levels [-112..+112], max_q = 112/15):
        //   V[d] = g * ue4m3(s[b]) * (q0[d] + (1/15) * q1[d]), q0,q1 in [-7, +7]
        constexpr float kRadix = 15.0f;
        constexpr float kInvRadix = 1.0f / 15.0f;
        constexpr float kMaxQ = 112.0f / 15.0f;
        const uint32_t n_blks = (head_dim + 15u) >> 4u;
        const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
        const std::size_t dat_bytes = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
        auto q_e0m3 = [](float x) noexcept -> int32_t {
            float r = std::nearbyintf(x);
            if (r > 7.0f) r = 7.0f;
            if (r < -7.0f) r = -7.0f;
            return static_cast<int32_t>(r);
        };
        auto pack_nib = [](int32_t q) noexcept -> uint8_t {
            return (q < 0) ? static_cast<uint8_t>(8u | static_cast<uint32_t>(-q))
                           : static_cast<uint8_t>(q & 7u);
        };
        for (uint32_t h = 0u; h < n_heads; ++h) {
            const float* sp = src + static_cast<std::size_t>(h) * head_dim;
            uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
            std::memset(dp, 0, stride);
            float head_amax = 0.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) head_amax = std::max(head_amax, std::fabs(sp[d]));
            if (!(head_amax > 0.0f)) continue;
            const float g = head_amax / (448.0f * kMaxQ);
            const float inv_g = 1.0f / g;
            std::memcpy(dp, &g, sizeof(float));
            uint8_t* sc_p = dp + 4u;
            uint8_t* p0_p = dp + 4u + sc_bytes;
            uint8_t* p1_p = p0_p + dat_bytes;
            for (uint32_t b = 0u; b < n_blks; ++b) {
                const uint32_t d0 = b << 4u;
                const uint32_t d1 = std::min(d0 + 16u, head_dim);
                const uint32_t blen = d1 - d0;
                float bmax = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) bmax = std::max(bmax, std::fabs(sp[d]));
                if (!(bmax > 0.0f)) continue;
                const int base = static_cast<int>(f32_to_fp8_e4m3_pos((bmax * inv_g) / kMaxQ));
                float best_err = 3.402823466e+38f;
                uint8_t best_sc = static_cast<uint8_t>(std::clamp(base, 1, 0x7E));
                uint8_t best_n0[16] = {}, best_n1[16] = {};
                for (int dd = 0; dd <= 3; ++dd) {
                    const uint8_t ci = static_cast<uint8_t>(std::clamp(base + dd, 1, 0x7E));
                    const float sc = g * fp8_e4m3_pos_to_f32(ci);
                    const float inv = 1.0f / sc;
                    uint8_t n0[16], n1[16];
                    float loss = 0.0f, num = 0.0f, den = 0.0f;
                    for (uint32_t i = 0u; i < blen; ++i) {
                        const float x = sp[d0 + i];
                        const float u = x * inv;
                        const int32_t q0 = q_e0m3(u);
                        const int32_t q1 = q_e0m3((u - static_cast<float>(q0)) * kRadix);
                        n0[i] = pack_nib(q0);
                        n1[i] = pack_nib(q1);
                        const float qt = static_cast<float>(q0) + kInvRadix * static_cast<float>(q1);
                        const float e = x - sc * qt;
                        loss += e * e;
                        num += x * qt;
                        den += qt * qt;
                    }
                    if (!(den > 0.0f)) continue;
                    if (loss < best_err) {
                        best_err = loss; best_sc = ci;
                        std::memcpy(best_n0, n0, blen); std::memcpy(best_n1, n1, blen);
                    }
                    if (num > 0.0f) {
                        const uint8_t ls = f32_to_fp8_e4m3_pos((num / den) * inv_g);
                        if (ls > 0u && ls != ci) {
                            const float lsc = g * fp8_e4m3_pos_to_f32(ls);
                            const float de = lsc - sc;
                            const float err_ls = loss + de * (de * den + 2.0f * (sc * den - num));
                            if (err_ls < best_err) {
                                best_err = err_ls; best_sc = ls;
                                std::memcpy(best_n0, n0, blen); std::memcpy(best_n1, n1, blen);
                            }
                        }
                    }
                }
                sc_p[b] = best_sc;
                for (uint32_t d = d0; d < d1; ++d) {
                    const uint32_t sh = (d & 1u) * 4u;
                    p0_p[d >> 1u] |= static_cast<uint8_t>((best_n0[d - d0] & 0x0Fu) << sh);
                    p1_p[d >> 1u] |= static_cast<uint8_t>((best_n1[d - d0] & 0x0Fu) << sh);
                }
            }
        }
        return;
    }
    if (dt == KVDType::Q8_INT4_J2P || dt == KVDType::F16_INT4_J2P) {
        // Option B: Joint-2P Independent-Scale Rescaled E0M3 INT4 V:
        //   V[d] = g * (ue4m3(s0[b]) * q0[d] + (1/16) * ue4m3(s1[b]) * q1[d]), q0,q1 in [-7, +7]
        const uint32_t n_blks = (head_dim + 15u) >> 4u;
        const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
        const std::size_t dat_bytes = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
        static constexpr int kD0[4] = {-1, 0, 1, 2};
        static constexpr int kD1[2] = {0, 2};
        auto q_e0m3 = [](float x) noexcept -> int32_t {
            float r = std::nearbyintf(x);
            if (r > 7.0f) r = 7.0f;
            if (r < -7.0f) r = -7.0f;
            return static_cast<int32_t>(r);
        };
        auto pack_nib = [](int32_t q) noexcept -> uint8_t {
            return (q < 0) ? static_cast<uint8_t>(8u | static_cast<uint32_t>(-q))
                           : static_cast<uint8_t>(q & 7u);
        };
        for (uint32_t h = 0u; h < n_heads; ++h) {
            const float* sp = src + static_cast<std::size_t>(h) * head_dim;
            uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
            std::memset(dp, 0, stride);
            float head_amax = 0.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) head_amax = std::max(head_amax, std::fabs(sp[d]));
            if (!(head_amax > 0.0f)) continue;
            const float g = head_amax / (448.0f * 7.0f);
            const float inv_g = 1.0f / g;
            std::memcpy(dp, &g, sizeof(float));
            uint8_t* s0_p = dp + 4u;
            uint8_t* s1_p = s0_p + sc_bytes;
            uint8_t* p0_p = s1_p + sc_bytes;
            uint8_t* p1_p = p0_p + dat_bytes;
            for (uint32_t b = 0u; b < n_blks; ++b) {
                const uint32_t d0 = b << 4u;
                const uint32_t d1 = std::min(d0 + 16u, head_dim);
                const uint32_t blen = d1 - d0;
                float bmax = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) bmax = std::max(bmax, std::fabs(sp[d]));
                if (!(bmax > 0.0f)) continue;
                const int base0 = static_cast<int>(f32_to_fp8_e4m3_pos((bmax * inv_g) / 7.0f));
                float best_err = 3.402823466e+38f;
                uint8_t best_s0 = static_cast<uint8_t>(std::clamp(base0, 1, 0x7E));
                uint8_t best_s1 = 0u;
                uint8_t best_n0[16] = {}, best_n1[16] = {};
                for (int k0 = 0; k0 < 4; ++k0) {
                    const uint8_t ci0 = static_cast<uint8_t>(std::clamp(base0 + kD0[k0], 1, 0x7E));
                    const float sc0 = g * fp8_e4m3_pos_to_f32(ci0);
                    const float inv0 = 1.0f / sc0;
                    uint8_t n0[16];
                    float r1[16], r1_max = 0.0f;
                    for (uint32_t i = 0u; i < blen; ++i) {
                        const int32_t q0 = q_e0m3(sp[d0 + i] * inv0);
                        n0[i] = pack_nib(q0);
                        r1[i] = sp[d0 + i] - static_cast<float>(q0) * sc0;
                        r1_max = std::max(r1_max, std::fabs(r1[i]));
                    }
                    if (!(r1_max > 0.0f)) {
                        best_err = 0.0f; best_s0 = ci0; best_s1 = 0u;
                        std::memcpy(best_n0, n0, blen); std::memset(best_n1, 0, blen);
                        break;
                    }
                    const int base1 = static_cast<int>(f32_to_fp8_e4m3_pos((r1_max * 16.0f * inv_g) / 7.0f));
                    for (int k1 = 0; k1 < 2; ++k1) {
                        const uint8_t ci1 = static_cast<uint8_t>(std::clamp(base1 + kD1[k1], 1, 0x7E));
                        const float sc1 = g * fp8_e4m3_pos_to_f32(ci1) * 0.0625f;
                        const float inv1 = 1.0f / sc1;
                        uint8_t n1[16];
                        float loss = 0.0f, num = 0.0f, den = 0.0f;
                        for (uint32_t i = 0u; i < blen; ++i) {
                            const int32_t q1 = q_e0m3(r1[i] * inv1);
                            n1[i] = pack_nib(q1);
                            const float fq1 = static_cast<float>(q1);
                            const float e = r1[i] - sc1 * fq1;
                            loss += e * e;
                            num += r1[i] * fq1;
                            den += fq1 * fq1;
                        }
                        if (!(den > 0.0f)) continue;
                        if (loss < best_err) {
                            best_err = loss; best_s0 = ci0; best_s1 = ci1;
                            std::memcpy(best_n0, n0, blen); std::memcpy(best_n1, n1, blen);
                        }
                        if (num > 0.0f) {
                            const uint8_t ls1 = f32_to_fp8_e4m3_pos((num / den) * 16.0f * inv_g);
                            if (ls1 > 0u && ls1 != ci1) {
                                const float lsc1 = g * fp8_e4m3_pos_to_f32(ls1) * 0.0625f;
                                const float de = lsc1 - sc1;
                                const float err_ls = loss + de * (de * den + 2.0f * (sc1 * den - num));
                                if (err_ls < best_err) {
                                    best_err = err_ls; best_s0 = ci0; best_s1 = ls1;
                                    std::memcpy(best_n0, n0, blen); std::memcpy(best_n1, n1, blen);
                                }
                            }
                        }
                    }
                }
                s0_p[b] = best_s0;
                s1_p[b] = best_s1;
                for (uint32_t d = d0; d < d1; ++d) {
                    const uint32_t sh = (d & 1u) * 4u;
                    p0_p[d >> 1u] |= static_cast<uint8_t>((best_n0[d - d0] & 0x0Fu) << sh);
                    p1_p[d >> 1u] |= static_cast<uint8_t>((best_n1[d - d0] & 0x0Fu) << sh);
                }
            }
        }
        return;
    }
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
    if (dt == KVDType::Q8_NVFP4) {
        // Planar FP16-per-32 Q8_0 key layout: [n_blk32 x uint16_t FP16 scales (4B-aligned)][head_dim x int8_t]
        const uint32_t n_blks = (head_dim + 31u) >> 5u;
        const std::size_t sc_bytes = ((static_cast<std::size_t>(n_blks) * 2u) + 3u) & ~std::size_t(3u);
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* sp = src + static_cast<std::size_t>(h) * head_dim;
            uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
            std::memset(dp, 0, stride);
            auto* sc_p = reinterpret_cast<uint16_t*>(dp);
            auto* q_p  = reinterpret_cast<int8_t*>(dp + sc_bytes);
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint32_t d0 = b << 5u;
                const uint32_t d1 = std::min(d0 + 32u, head_dim);
                float amax = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) amax = std::max(amax, std::fabs(sp[d]));
                const uint16_t sc_h = f32_to_f16(amax / 127.0f);
                sc_p[b] = sc_h;
                const float sc_f = f16_to_f32(sc_h);
                const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
                for (uint32_t d = d0; d < d1; ++d) {
                    q_p[d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(sp[d] * inv)), -127, 127));
                }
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
        static const bool use_soar = []() -> bool {
            const char* v = std::getenv("SI_KV_NVFP4_SOAR");
            return !(v && v[0] == '0');
        }();
        if (use_soar) {
            kv_encode_nvfp4_heads_x05(src, dst, n_heads, head_dim);
        } else {
            kv_encode_nvfp4_heads_plain(src, dst, n_heads, head_dim);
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
    if (dt == KVDType::K4_INT4) { kv_decode_sym_blk32_head<4>(src, dst, head_dim); return; }
    if (dt == KVDType::K5_INT5) { kv_decode_sym_blk32_head<5>(src, dst, head_dim); return; }
    if (dt == KVDType::K6_INT6) { kv_decode_sym_blk32_head<6>(src, dst, head_dim); return; }
    if (dt == KVDType::Q8_INT5) {
        kv_decode_tightaff_int56_head<5>(src, dst, head_dim);
        return;
    }
    if (dt == KVDType::Q8_INT6) {
        kv_decode_tightaff_int56_head<6>(src, dst, head_dim);
        return;
    }
    if (dt == KVDType::Q8_INT8) {
        kv_decode_head(KVDType::Q8_NVFP4, src, dst, head_dim, unrotate_i4r);
        return;
    }
    if (dt == KVDType::Q8_INT4 || dt == KVDType::F16_INT4) {
        float g = 0.0f;
        std::memcpy(&g, src, sizeof(float));
        const uint32_t n_blks = (head_dim + 15u) >> 4u;
        const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
        const uint8_t* sc_p = src + 4u;
        const uint8_t* zc_p = sc_p + sc_bytes;
        const uint8_t* q_p  = zc_p + sc_bytes;
        for (uint32_t b = 0u; b < n_blks; ++b) {
            const float eff = g * fp8_e4m3_pos_to_f32(sc_p[b]);
            const float zf  = g * 7.0f * fp8_e4m3_signed_to_f32(zc_p[b]);
            const uint32_t d0 = b << 4u;
            const uint32_t d1 = std::min(d0 + 16u, head_dim);
            for (uint32_t d = d0; d < d1; ++d) {
                const uint32_t nib = (q_p[d >> 1u] >> ((d & 1u) * 4u)) & 0x0Fu;
                const int32_t q = (nib & 8u) ? -static_cast<int32_t>(nib & 7u) : static_cast<int32_t>(nib & 7u);
                dst[d] = zf + static_cast<float>(q) * eff;
            }
        }
        return;
    }
    if (dt == KVDType::Q8_INT4_2P || dt == KVDType::F16_INT4_2P) {
        float g = 0.0f;
        std::memcpy(&g, src, sizeof(float));
        const uint32_t n_blks = (head_dim + 15u) >> 4u;
        const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
        const std::size_t dat_bytes = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
        const uint8_t* sc_p = src + 4u;
        const uint8_t* p0_p = src + 4u + sc_bytes;
        const uint8_t* p1_p = p0_p + dat_bytes;
        for (uint32_t b = 0u; b < n_blks; ++b) {
            const float eff = g * fp8_e4m3_pos_to_f32(sc_p[b]) * (1.0f / 15.0f);
            const uint32_t d0 = b << 4u;
            const uint32_t d1 = std::min(d0 + 16u, head_dim);
            for (uint32_t d = d0; d < d1; ++d) {
                const uint32_t sh = (d & 1u) * 4u;
                const uint32_t n0 = (p0_p[d >> 1u] >> sh) & 0x0Fu;
                const uint32_t n1 = (p1_p[d >> 1u] >> sh) & 0x0Fu;
                const int32_t q0 = (n0 & 8u) ? -static_cast<int32_t>(n0 & 7u) : static_cast<int32_t>(n0 & 7u);
                const int32_t q1 = (n1 & 8u) ? -static_cast<int32_t>(n1 & 7u) : static_cast<int32_t>(n1 & 7u);
                dst[d] = static_cast<float>(q0 * 15 + q1) * eff;
            }
        }
        return;
    }
    if (dt == KVDType::Q8_INT4_J2P || dt == KVDType::F16_INT4_J2P) {
        float g = 0.0f;
        std::memcpy(&g, src, sizeof(float));
        const uint32_t n_blks = (head_dim + 15u) >> 4u;
        const std::size_t sc_bytes = (static_cast<std::size_t>(n_blks) + 3u) & ~std::size_t(3u);
        const std::size_t dat_bytes = ((((static_cast<std::size_t>(head_dim) + 1u) / 2u) + 3u) & ~std::size_t(3u));
        const uint8_t* s0_p = src + 4u;
        const uint8_t* s1_p = s0_p + sc_bytes;
        const uint8_t* p0_p = s1_p + sc_bytes;
        const uint8_t* p1_p = p0_p + dat_bytes;
        for (uint32_t b = 0u; b < n_blks; ++b) {
            const float e0 = g * fp8_e4m3_pos_to_f32(s0_p[b]);
            const float e1 = g * fp8_e4m3_pos_to_f32(s1_p[b]) * 0.0625f;
            const uint32_t d0 = b << 4u;
            const uint32_t d1 = std::min(d0 + 16u, head_dim);
            for (uint32_t d = d0; d < d1; ++d) {
                const uint32_t sh = (d & 1u) * 4u;
                const uint32_t n0 = (p0_p[d >> 1u] >> sh) & 0x0Fu;
                const uint32_t n1 = (p1_p[d >> 1u] >> sh) & 0x0Fu;
                const int32_t q0 = (n0 & 8u) ? -static_cast<int32_t>(n0 & 7u) : static_cast<int32_t>(n0 & 7u);
                const int32_t q1 = (n1 & 8u) ? -static_cast<int32_t>(n1 & 7u) : static_cast<int32_t>(n1 & 7u);
                dst[d] = static_cast<float>(q0) * e0 + static_cast<float>(q1) * e1;
            }
        }
        return;
    }
    if (dt == KVDType::F32) {
        std::memcpy(dst, src, static_cast<std::size_t>(head_dim) * sizeof(float));
        return;
    }
    if (dt == KVDType::F16) {
        const auto* hp = reinterpret_cast<const uint16_t*>(src);
        for (uint32_t d = 0; d < head_dim; ++d) dst[d] = f16_to_f32(hp[d]);
        return;
    }
    if (dt == KVDType::Q8_NVFP4) {
        const uint32_t n_blks = (head_dim + 31u) >> 5u;
        const std::size_t sc_bytes = ((static_cast<std::size_t>(n_blks) * 2u) + 3u) & ~std::size_t(3u);
        const auto* sc_p = reinterpret_cast<const uint16_t*>(src);
        const auto* q_p  = reinterpret_cast<const int8_t*>(src + sc_bytes);
        for (uint32_t b = 0; b < n_blks; ++b) {
            const float sc = f16_to_f32(sc_p[b]);
            const uint32_t d0 = b << 5u;
            const uint32_t d1 = std::min(d0 + 32u, head_dim);
            for (uint32_t d = d0; d < d1; ++d) {
                dst[d] = static_cast<float>(q_p[d]) * sc;
            }
        }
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


void kv_encode_nvfp4_heads_plain(const float* src, uint8_t* dst,
                                 uint32_t n_heads, uint32_t head_dim) noexcept {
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

    auto run_pass = [&](const float* sp, uint8_t* dp, float init_hs) -> float {
        std::memset(dp, 0, stride);
        std::memcpy(dp, &init_hs, sizeof(float));
        uint8_t* sc_p  = dp + 4;
        uint8_t* dat_p = dp + 4 + sc_bytes;
        const float inv_head_6 = 1.0f / (6.0f * init_hs);
        const float inv_head_4 = 1.0f / (4.0f * init_hs);
        const float inv_hs     = 1.0f / init_hs;
        float tot_num = 0.0f, tot_den = 0.0f;
        for (uint32_t b = 0; b < n_blks; ++b) {
            const uint32_t d0 = b << 4u;
            const uint32_t d1 = std::min(d0 + 16u, head_dim);
            float blk_amax = 0.0f;
            for (uint32_t d = d0; d < d1; ++d) blk_amax = std::max(blk_amax, std::fabs(sp[d]));
            if (!(blk_amax > 0.0f)) {
                sc_p[b] = 0u;
                continue;
            }
            const uint8_t sc6  = f32_to_fp8_e4m3_pos(blk_amax * inv_head_6);
            const uint8_t sc4  = f32_to_fp8_e4m3_pos(blk_amax * inv_head_4);
            const uint8_t sc6c = (sc6 < 0x7Eu && init_hs * fp8_e4m3_pos_to_f32(sc6) * 6.0f < blk_amax)
                                 ? static_cast<uint8_t>(sc6 + 1u) : sc6;
            const uint8_t sc4c = (sc4 < 0x7Eu && init_hs * fp8_e4m3_pos_to_f32(sc4) * 4.0f < blk_amax)
                                 ? static_cast<uint8_t>(sc4 + 1u) : sc4;
            const uint8_t sc6m = (sc6 > 1u) ? static_cast<uint8_t>(sc6 - 1u) : sc6;
            const uint8_t sc4m = (sc4 > 1u) ? static_cast<uint8_t>(sc4 - 1u) : sc4;
            const uint8_t cands[6] = {sc6, sc6c, sc4, sc4c, sc6m, sc4m};
            uint8_t best_sc = sc6;
            uint8_t best_nibs[16] = {};
            float best_loss = 3.402823466e+38f;
            float best_num = 0.0f, best_den = 0.0f;
            const uint32_t blen = d1 - d0;
            float bx[16];
            for (uint32_t i = 0; i < blen; ++i) bx[i] = sp[d0 + i];
            for (int ci = 0; ci < 6; ++ci) {
                const uint8_t c = cands[ci];
                if (c == 0u) continue;
                bool dup = false;
                for (int pj = 0; pj < ci; ++pj) if (cands[pj] == c) { dup = true; break; }
                if (dup) continue;
                const float ec = init_hs * fp8_e4m3_pos_to_f32(c);
                const float ic = (ec > 0.0f) ? (1.0f / ec) : 0.0f;
                uint8_t cur_nibs[16];
                float loss = 0.0f, num = 0.0f, den = 0.0f;
                for (uint32_t i = 0; i < blen; ++i) {
                    const float x = bx[i];
                    const uint8_t nb = static_cast<uint8_t>(f32_to_fp4_e2m1(x * ic));
                    cur_nibs[i] = nb;
                    const float cv = kFp4Lut[nb];
                    const float r = cv * ec - x;
                    loss += r * r;
                    num += x * cv;
                    den += cv * cv;
                }
                if (loss < best_loss * 0.9999f || (loss <= best_loss * 1.0001f && c < best_sc)) {
                    best_loss = loss; best_sc = c; best_num = num; best_den = den;
                    std::memcpy(best_nibs, cur_nibs, blen);
                }
                // SOAR decoupled least-squares stored scale snapped to E4M3FN (exact zero-second-loop algebraic loss!)
                if (den > 0.0f && num > 0.0f) {
                    const uint8_t ls_c = f32_to_fp8_e4m3_pos((num / den) * inv_hs);
                    if (ls_c > 0u && ls_c != c) {
                        const float els = init_hs * fp8_e4m3_pos_to_f32(ls_c);
                        const float de = els - ec;
                        const float loss_ls = loss + de * (de * den + 2.0f * (ec * den - num));
                        if (loss_ls < best_loss * 0.9999f || (loss_ls <= best_loss * 1.0001f && ls_c < best_sc)) {
                            best_loss = loss_ls; best_sc = ls_c; best_num = num; best_den = den;
                            std::memcpy(best_nibs, cur_nibs, blen);
                        }
                    }
                }
            }
            sc_p[b] = best_sc;
            const float sb = fp8_e4m3_pos_to_f32(best_sc);
            tot_num += sb * best_num;
            tot_den += (sb * sb) * best_den;
            for (uint32_t d = d0; d < d1; ++d) {
                dat_p[d >> 1u] |= static_cast<uint8_t>((best_nibs[d - d0] & 0x0Fu) << ((d & 1u) * 4u));
            }
        }
        if (tot_den > 0.0f && tot_num > 0.0f) {
            const float refined_hs = tot_num / tot_den;
            std::memcpy(dp, &refined_hs, sizeof(float));
            return (tot_num * tot_num) / tot_den;
        }
        return 0.0f;
    };

    for (uint32_t h = 0; h < n_heads; ++h) {
        const float* sp = src + static_cast<std::size_t>(h) * head_dim;
        uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
        float head_amax = 0.0f;
        for (uint32_t d = 0; d < head_dim; ++d) head_amax = std::max(head_amax, std::fabs(sp[d]));
        if (!(head_amax > 0.0f)) {
            std::memset(dp, 0, stride);
            continue;
        }
        // SOAR-LS v3: joint outer-scale selection between amax/2688 (full dynamic range) and amax/1792 (unlocks 4-over-6 on peak block)
        uint8_t tmp[512];
        const float score_0 = run_pass(sp, dp,  head_amax / (6.0f * 448.0f));
        const float score_1 = run_pass(sp, tmp, head_amax / (4.0f * 448.0f));
        if (score_1 > score_0 * 1.00001f) {
            std::memcpy(dp, tmp, stride);
        }
    }
}
void kv_encode_k_heads(KVDType dt, const float* src, uint8_t* dst,
                       uint32_t n_heads, uint32_t head_dim) noexcept {
    const KVDType k_eff = (dt == KVDType::Q8_INT4 || dt == KVDType::Q8_INT5 ||
                           dt == KVDType::Q8_INT6 || dt == KVDType::Q8_INT8)
                              ? KVDType::Q8_INT8 : kv_k_dtype(dt);
    const uint32_t rht = kv_k_rht_block(dt);
    if (rht > 0u && head_dim >= rht && (head_dim % rht) == 0u) {
        std::vector<float> tmp(static_cast<std::size_t>(n_heads) * head_dim);
        std::memcpy(tmp.data(), src, tmp.size() * sizeof(float));
        for (uint32_t h = 0u; h < n_heads; ++h) {
            kv_rht_block_rotate(tmp.data() + static_cast<std::size_t>(h) * head_dim, head_dim, rht);
        }
        kv_encode_heads(k_eff, tmp.data(), dst, n_heads, head_dim);
        return;
    }
    kv_encode_heads(k_eff, src, dst, n_heads, head_dim);
}

void kv_encode_v_heads(KVDType dt, const float* src, uint8_t* dst,
                       uint32_t n_heads, uint32_t head_dim) noexcept {
    if (dt == KVDType::Q8_NVFP4 || dt == KVDType::F16_NVFP4) {
        kv_encode_nvfp4_heads_x05(src, dst, n_heads, head_dim);
        return;
    }
    const KVDType v_eff = (dt == KVDType::Q8_INT8 || dt == KVDType::F16_INT8)
                              ? KVDType::Q8_INT8 : kv_v_dtype(dt);
    const uint32_t rht = kv_v_rht_block(dt);
    if (rht > 0u && head_dim >= rht && (head_dim % rht) == 0u) {
        std::vector<float> tmp(static_cast<std::size_t>(n_heads) * head_dim);
        std::memcpy(tmp.data(), src, tmp.size() * sizeof(float));
        for (uint32_t h = 0u; h < n_heads; ++h) {
            kv_rht_block_rotate(tmp.data() + static_cast<std::size_t>(h) * head_dim, head_dim, rht);
        }
        kv_encode_heads(v_eff, tmp.data(), dst, n_heads, head_dim);
        return;
    }
    kv_encode_heads(v_eff, src, dst, n_heads, head_dim);
}

void kv_decode_k_head(KVDType dt, const uint8_t* src, float* dst,
                      uint32_t head_dim, bool unrotate_i4r) noexcept {
    kv_decode_head(kv_k_dtype(dt), src, dst, head_dim, unrotate_i4r);
    if (unrotate_i4r) {
        const uint32_t rht = kv_k_rht_block(dt);
        if (rht > 0u) kv_rht_block_unrotate(dst, head_dim, rht);
    }
}

void kv_decode_v_head(KVDType dt, const uint8_t* src, float* dst,
                      uint32_t head_dim, bool unrotate_i4r) noexcept {
    kv_decode_head(kv_v_dtype(dt), src, dst, head_dim, unrotate_i4r);
    if (unrotate_i4r) {
        const uint32_t rht = kv_v_rht_block(dt);
        if (rht > 0u) kv_rht_block_unrotate(dst, head_dim, rht);
    }
}

void kv_store_kpc_pages(KVDType dt, const float* k_src, uint8_t* k_dst_base,
                        uint32_t dst_pos_offset, uint32_t seq_q,
                        uint32_t n_kv_heads, uint32_t head_dim) noexcept {
    const uint32_t bits = kv_kpc_bits(dt);
    if (bits == 0u || seq_q == 0u || n_kv_heads == 0u || head_dim == 0u) return;
    const uint32_t levels_u = (1u << bits) - 1u;
    const float levels_f = static_cast<float>(levels_u);
    const std::size_t pg_bytes = kv_kpc_page_head_bytes(dt, head_dim);
    const std::size_t zp_off  = 0u;
    const std::size_t sc_off  = static_cast<std::size_t>(head_dim) * 2u;
    const std::size_t lo4_off = static_cast<std::size_t>(head_dim) * 4u;
    const std::size_t hi_off  = static_cast<std::size_t>(head_dim) * 20u;

    auto read_q = [&](const uint8_t* lo_row, const uint8_t* hi_row, uint32_t slot) noexcept -> uint32_t {
        uint32_t u = (lo_row[slot >> 1u] >> ((slot & 1u) * 4u)) & 0x0Fu;
        if (bits == 5u) {
            uint32_t w = 0u;
            std::memcpy(&w, hi_row, 4u);
            u |= ((w >> slot) & 1u) << 4u;
        } else if (bits == 6u) {
            uint32_t w = 0u;
            std::memcpy(&w, hi_row + ((slot >> 4u) * 4u), 4u);
            u |= ((w >> ((slot & 15u) * 2u)) & 3u) << 4u;
        }
        return u;
    };
    auto write_q = [&](uint8_t* lo_row, uint8_t* hi_row, uint32_t slot, uint32_t u) noexcept {
        const uint32_t sh = (slot & 1u) * 4u;
        lo_row[slot >> 1u] = static_cast<uint8_t>((lo_row[slot >> 1u] & ~(0x0Fu << sh)) | ((u & 0x0Fu) << sh));
        if (bits == 5u) {
            uint32_t w = 0u;
            std::memcpy(&w, hi_row, 4u);
            w = (w & ~(1u << slot)) | (((u >> 4u) & 1u) << slot);
            std::memcpy(hi_row, &w, 4u);
        } else if (bits == 6u) {
            uint32_t w = 0u;
            const std::size_t wo = (slot >> 4u) * 4u;
            const uint32_t sh2 = (slot & 15u) * 2u;
            std::memcpy(&w, hi_row + wo, 4u);
            w = (w & ~(3u << sh2)) | (((u >> 4u) & 3u) << sh2);
            std::memcpy(hi_row + wo, &w, 4u);
        }
    };

    uint32_t ti = 0u;
    while (ti < seq_q) {
        const uint32_t abs_t = dst_pos_offset + ti;
        const uint32_t pg    = abs_t >> 5u;
        const uint32_t slot0 = abs_t & 31u;
        const uint32_t cnt   = std::min<uint32_t>(32u - slot0, seq_q - ti);
        for (uint32_t h = 0u; h < n_kv_heads; ++h) {
            uint8_t* page_ptr = k_dst_base + (static_cast<std::size_t>(pg) * n_kv_heads + h) * pg_bytes;
            if (slot0 == 0u) std::memset(page_ptr, 0, pg_bytes);
            auto* zp_p = reinterpret_cast<uint16_t*>(page_ptr + zp_off);
            auto* sc_p = reinterpret_cast<uint16_t*>(page_ptr + sc_off);
            uint8_t* lo_base = page_ptr + lo4_off;
            uint8_t* hi_base = page_ptr + hi_off;
            const std::size_t hi_row_b = (bits == 5u) ? 4u : ((bits == 6u) ? 8u : 0u);

            for (uint32_t d = 0u; d < head_dim; ++d) {
                float mn = 1e30f, mx = -1e30f;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const float x = k_src[(static_cast<std::size_t>(ti + j) * n_kv_heads + h) * head_dim + d];
                    if (x < mn) mn = x;
                    if (x > mx) mx = x;
                }
                uint8_t* lo_row = lo_base + static_cast<std::size_t>(d) * 16u;
                uint8_t* hi_row = hi_base + static_cast<std::size_t>(d) * hi_row_b;
                if (slot0 == 0u) {
                    const uint16_t z_h = f32_to_f16(mn);
                    const float z = f16_to_f32(z_h);
                    const uint16_t s_h = f32_to_f16((mx > z) ? ((mx - z) / levels_f) : 0.0f);
                    const float s = f16_to_f32(s_h);
                    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                    zp_p[d] = z_h;
                    sc_p[d] = s_h;
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const float x = k_src[(static_cast<std::size_t>(ti + j) * n_kv_heads + h) * head_dim + d];
                        const uint32_t u = (s > 0.0f)
                            ? static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::lrintf((x - z) * inv)), 0, static_cast<int>(levels_u)))
                            : 0u;
                        write_q(lo_row, hi_row, j, u);
                    }
                } else {
                    const float z_old = f16_to_f32(zp_p[d]);
                    const float s_old = f16_to_f32(sc_p[d]);
                    const float mx_old = z_old + levels_f * s_old;
                    const bool fits = (mn >= z_old - 0.5f * s_old && mx <= mx_old + 0.5f * s_old &&
                                       (s_old > 0.0f || (mn == z_old && mx == z_old)));
                    if (fits) {
                        const float inv = (s_old > 0.0f) ? (1.0f / s_old) : 0.0f;
                        for (uint32_t j = 0u; j < cnt; ++j) {
                            const float x = k_src[(static_cast<std::size_t>(ti + j) * n_kv_heads + h) * head_dim + d];
                            const uint32_t u = (s_old > 0.0f)
                                ? static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::lrintf((x - z_old) * inv)), 0, static_cast<int>(levels_u)))
                                : 0u;
                            write_q(lo_row, hi_row, slot0 + j, u);
                        }
                    } else {
                        const float new_mn = std::min(z_old, mn);
                        const float new_mx = std::max(mx_old, mx);
                        const uint16_t z_h = f32_to_f16(new_mn);
                        const float z = f16_to_f32(z_h);
                        const uint16_t s_h = f32_to_f16((new_mx > z) ? ((new_mx - z) / levels_f) : 0.0f);
                        const float s = f16_to_f32(s_h);
                        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                        for (uint32_t tp = 0u; tp < slot0; ++tp) {
                            const float xp = z_old + static_cast<float>(read_q(lo_row, hi_row, tp)) * s_old;
                            const uint32_t u = (s > 0.0f)
                                ? static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::lrintf((xp - z) * inv)), 0, static_cast<int>(levels_u)))
                                : 0u;
                            write_q(lo_row, hi_row, tp, u);
                        }
                        for (uint32_t j = 0u; j < cnt; ++j) {
                            const float x = k_src[(static_cast<std::size_t>(ti + j) * n_kv_heads + h) * head_dim + d];
                            const uint32_t u = (s > 0.0f)
                                ? static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::lrintf((x - z) * inv)), 0, static_cast<int>(levels_u)))
                                : 0u;
                            write_q(lo_row, hi_row, slot0 + j, u);
                        }
                        zp_p[d] = z_h;
                        sc_p[d] = s_h;
                    }
                }
            }
        }
        ti += cnt;
    }
}

void kv_decode_kpc_head(KVDType dt, const uint8_t* k_base,
                        uint32_t token_pos, uint32_t kv_h,
                        uint32_t n_kv_heads, uint32_t head_dim,
                        float* dst) noexcept {
    const uint32_t bits = kv_kpc_bits(dt);
    if (bits == 0u || head_dim == 0u) return;
    const uint32_t pg = token_pos >> 5u;
    const uint32_t slot = token_pos & 31u;
    const std::size_t pg_bytes = kv_kpc_page_head_bytes(dt, head_dim);
    const uint8_t* page_ptr = k_base + (static_cast<std::size_t>(pg) * n_kv_heads + kv_h) * pg_bytes;
    const auto* zp_p = reinterpret_cast<const uint16_t*>(page_ptr);
    const auto* sc_p = reinterpret_cast<const uint16_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 2u);
    const uint8_t* lo_base = page_ptr + static_cast<std::size_t>(head_dim) * 4u;
    const uint8_t* hi_base = page_ptr + static_cast<std::size_t>(head_dim) * 20u;
    const std::size_t hi_row_b = (bits == 5u) ? 4u : ((bits == 6u) ? 8u : 0u);
    for (uint32_t d = 0u; d < head_dim; ++d) {
        const uint8_t* lo_row = lo_base + static_cast<std::size_t>(d) * 16u;
        uint32_t u = (lo_row[slot >> 1u] >> ((slot & 1u) * 4u)) & 0x0Fu;
        if (bits == 5u) {
            uint32_t w = 0u;
            std::memcpy(&w, hi_base + static_cast<std::size_t>(d) * hi_row_b, 4u);
            u |= ((w >> slot) & 1u) << 4u;
        } else if (bits == 6u) {
            uint32_t w = 0u;
            std::memcpy(&w, hi_base + static_cast<std::size_t>(d) * hi_row_b + ((slot >> 4u) * 4u), 4u);
            u |= ((w >> ((slot & 15u) * 2u)) & 3u) << 4u;
        }
        dst[d] = f16_to_f32(zp_p[d]) + static_cast<float>(u) * f16_to_f32(sc_p[d]);
    }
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


Q8NVFP4CalibProfile kv_fit_q8_nvfp4_profile(const float* k_calib, const float* q_calib,
                                            const float* v_calib, uint32_t n_kv_vecs,
                                            uint32_t n_q_vecs, uint32_t head_dim,
                                            const float* v_sens_opt,
                                            bool enable_centering,
                                            bool enable_kq_eq,
                                            float eq_alpha, float eq_cap) noexcept {
    Q8NVFP4CalibProfile prof;
    prof.head_dim = head_dim;
    if (head_dim == 0u) return prof;

    if (enable_centering && n_kv_vecs > 0u) {
        if (k_calib) {
            prof.k_mean.assign(head_dim, 0.0f);
            for (uint32_t i = 0; i < n_kv_vecs; ++i)
                for (uint32_t d = 0; d < head_dim; ++d)
                    prof.k_mean[d] += k_calib[static_cast<std::size_t>(i) * head_dim + d];
            const float inv_n = 1.0f / static_cast<float>(n_kv_vecs);
            for (float& m : prof.k_mean) m *= inv_n;
        }
        if (v_calib) {
            prof.v_mean.assign(head_dim, 0.0f);
            for (uint32_t i = 0; i < n_kv_vecs; ++i)
                for (uint32_t d = 0; d < head_dim; ++d)
                    prof.v_mean[d] += v_calib[static_cast<std::size_t>(i) * head_dim + d];
            const float inv_n = 1.0f / static_cast<float>(n_kv_vecs);
            for (float& m : prof.v_mean) m *= inv_n;
        }
    }
    if (enable_kq_eq && k_calib && n_kv_vecs > 0u) {
        prof.tk.assign(head_dim, 1.0f);
        prof.inv_tk.assign(head_dim, 1.0f);
        if (!prof.k_mean.empty()) {
            std::vector<float> kc(static_cast<std::size_t>(n_kv_vecs) * head_dim);
            for (uint32_t i = 0; i < n_kv_vecs; ++i)
                for (uint32_t d = 0; d < head_dim; ++d)
                    kc[static_cast<std::size_t>(i) * head_dim + d] =
                        k_calib[static_cast<std::size_t>(i) * head_dim + d] - prof.k_mean[d];
            kv_compute_kq_equalizer(kc.data(), q_calib, n_kv_vecs, n_q_vecs, head_dim,
                                    eq_alpha, eq_cap, prof.tk.data(), prof.inv_tk.data());
        } else {
            kv_compute_kq_equalizer(k_calib, q_calib, n_kv_vecs, n_q_vecs, head_dim,
                                    eq_alpha, eq_cap, prof.tk.data(), prof.inv_tk.data());
        }
    }
    if (v_sens_opt) {
        prof.v_sens.assign(v_sens_opt, v_sens_opt + head_dim);
    }
    return prof;
}

void kv_encode_q8_nvfp4_k_calibrated(const float* src, uint8_t* dst, uint32_t n_heads,
                                     const Q8NVFP4CalibProfile& prof) noexcept {
    const uint32_t hd = prof.head_dim;
    const uint32_t n_blks = (hd + 31u) >> 5u;
    const std::size_t sc_bytes = ((static_cast<std::size_t>(n_blks) * 2u) + 3u) & ~std::size_t(3u);
    const std::size_t stride = kv_k_head_stride_bytes(KVDType::Q8_NVFP4, hd);
    const bool has_mean = (prof.k_mean.size() == hd);
    const bool has_eq   = (prof.tk.size() == hd);
    std::vector<float> tmp(hd);
    for (uint32_t h = 0; h < n_heads; ++h) {
        const float* sp = src + static_cast<std::size_t>(h) * hd;
        for (uint32_t d = 0; d < hd; ++d) {
            float x = sp[d];
            if (has_mean) x -= prof.k_mean[d];
            if (has_eq)   x *= prof.tk[d];
            tmp[d] = x;
        }
        uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
        std::memset(dp, 0, stride);
        auto* sc_p = reinterpret_cast<uint16_t*>(dp);
        auto* qp   = reinterpret_cast<int8_t*>(dp + sc_bytes);
        for (uint32_t b = 0; b < n_blks; ++b) {
            const uint32_t d0 = b << 5u;
            const uint32_t d1 = std::min(d0 + 32u, hd);
            float amax = 0.0f;
            for (uint32_t d = d0; d < d1; ++d) amax = std::max(amax, std::fabs(tmp[d]));
            if (!(amax > 0.0f)) continue;
            uint16_t best_sc_h = f32_to_f16((amax * prof.k_headroom) / 127.0f);
            float best_enc_s = f16_to_f32(best_sc_h);
            if (prof.use_soar) {
                static constexpr float kGammas[4] = {1.00f, 0.98f, 0.95f, 1.02f};
                double best_err = 1e300;
                for (float g : kGammas) {
                    const float es = (amax * prof.k_headroom * g) / 127.0f;
                    const float inv = (es > 0.0f) ? (1.0f / es) : 0.0f;
                    double num = 0.0, den = 0.0;
                    for (uint32_t d = d0; d < d1; ++d) {
                        const int q = std::clamp(static_cast<int>(std::lrintf(tmp[d] * inv)), -127, 127);
                        num += static_cast<double>(tmp[d]) * static_cast<double>(q);
                        den += static_cast<double>(q) * static_cast<double>(q);
                    }
                    const uint16_t ss_h = f32_to_f16((den > 0.0) ? static_cast<float>(num / den) : es);
                    const float ss = f16_to_f32(ss_h);
                    double err = 0.0;
                    for (uint32_t d = d0; d < d1; ++d) {
                        const int q = std::clamp(static_cast<int>(std::lrintf(tmp[d] * inv)), -127, 127);
                        const double diff = static_cast<double>(q) * ss - tmp[d];
                        err += diff * diff;
                    }
                    if (err < best_err) { best_err = err; best_enc_s = es; best_sc_h = ss_h; }
                }
            }
            sc_p[b] = best_sc_h;
            const float inv = (best_enc_s > 0.0f) ? (1.0f / best_enc_s) : 0.0f;
            for (uint32_t d = d0; d < d1; ++d) {
                qp[d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[d] * inv)), -127, 127));
            }
        }
    }
}

void kv_encode_q8_nvfp4_v_calibrated(const float* src, uint8_t* dst, uint32_t n_heads,
                                     const Q8NVFP4CalibProfile& prof) noexcept {
    static constexpr float kFp4Lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    const uint32_t hd = prof.head_dim;
    const uint32_t nb = (hd + 15u) >> 4u;
    const std::size_t sc_b = (static_cast<std::size_t>(nb) + 3u) & ~std::size_t(3u);
    const std::size_t stride = kv_v_head_stride_bytes(KVDType::Q8_NVFP4, hd);
    const bool has_mean = (prof.v_mean.size() == hd);
    const bool has_sens = (prof.v_sens.size() == hd);
    if (!has_mean && !has_sens && std::fabs(prof.v_headroom - 1.0f) < 1e-6f && prof.use_soar) {
        kv_encode_nvfp4_heads_x05(src, dst, n_heads, hd);
        return;
    }
    std::vector<float> tmp(hd);
    std::vector<uint8_t> best_sc(nb), best_nibs(hd), cur_sc(nb), cur_nibs(hd);

    for (uint32_t h = 0; h < n_heads; ++h) {
        const float* sp = src + static_cast<std::size_t>(h) * hd;
        float head_amax = 0.0f;
        for (uint32_t d = 0; d < hd; ++d) {
            const float x = has_mean ? (sp[d] - prof.v_mean[d]) : sp[d];
            tmp[d] = x;
            head_amax = std::max(head_amax, std::fabs(x));
        }
        uint8_t* dp = dst + static_cast<std::size_t>(h) * stride;
        std::memset(dp, 0, stride);
        if (!(head_amax > 0.0f)) continue;

        const float base_hs = (head_amax * prof.v_headroom) / (6.0f * 448.0f);
        static constexpr float kOuterMult[6] = {1.000f, 1.030f, 1.062f, 1.095f, 0.968f, 0.938f};
        const int n_outer = prof.use_soar ? 6 : 1;

        double best_hloss = 1e300;
        float best_hs = base_hs;
        for (int oi = 0; oi < n_outer; ++oi) {
            const float hs = base_hs * kOuterMult[oi];
            const float inv6 = 1.0f / (6.0f * hs);
            const float inv4 = 1.0f / (4.0f * hs);
            double hloss = 0.0;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint32_t d0 = b << 4u;
                const uint32_t d1 = std::min(d0 + 16u, hd);
                float bam = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) bam = std::max(bam, std::fabs(tmp[d]));
                if (!(bam > 0.0f)) {
                    cur_sc[b] = 0u;
                    for (uint32_t d = d0; d < d1; ++d) cur_nibs[d] = 0u;
                    continue;
                }
                const uint8_t sc6 = f32_to_fp8_e4m3_pos(bam * inv6);
                const uint8_t sc4 = f32_to_fp8_e4m3_pos(bam * inv4);
                uint8_t cands[6];
                int nc = 0;
                auto add_c = [&](uint8_t c) {
                    if (c == 0u || c > 0x7Eu) return;
                    for (int k = 0; k < nc; ++k) if (cands[k] == c) return;
                    cands[nc++] = c;
                };
                add_c(sc6);
                if (sc6 < 0x7Eu && hs * fp8_e4m3_pos_to_f32(sc6) * 6.0f < bam) add_c(static_cast<uint8_t>(sc6 + 1u));
                add_c(sc4);
                if (prof.use_soar) {
                    if (sc6 > 1u && bam <= 6.25f * hs * fp8_e4m3_pos_to_f32(static_cast<uint8_t>(sc6 - 1u)))
                        add_c(static_cast<uint8_t>(sc6 - 1u));
                    if (sc6 < 0x7Eu) add_c(static_cast<uint8_t>(sc6 + 1u));
                    if (sc4 < 0x7Eu) add_c(static_cast<uint8_t>(sc4 + 1u));
                }

                double best_bloss = 1e300;
                uint8_t b_sc = sc6;
                uint8_t b_nibs[16] = {};
                for (int ci = 0; ci < nc; ++ci) {
                    const uint8_t ec = cands[ci];
                    const float e_eff = hs * fp8_e4m3_pos_to_f32(ec);
                    const float inv_e = 1.0f / e_eff;
                    uint8_t nibs[16];
                    double loss0 = 0.0, wnum = 0.0, wden = 0.0;
                    for (uint32_t d = d0; d < d1; ++d) {
                        const uint8_t nb_c = static_cast<uint8_t>(f32_to_fp4_e2m1(tmp[d] * inv_e));
                        nibs[d - d0] = nb_c;
                        const double w = has_sens ? static_cast<double>(prof.v_sens[d]) : 1.0;
                        const double cv = static_cast<double>(kFp4Lut[nb_c]);
                        const double diff = cv * e_eff - tmp[d];
                        loss0 += w * diff * diff;
                        wnum += w * static_cast<double>(tmp[d]) * cv;
                        wden += w * cv * cv;
                    }
                    if (loss0 < best_bloss - 1e-12 || (std::fabs(loss0 - best_bloss) <= 1e-12 && ec < b_sc)) {
                        best_bloss = loss0;
                        b_sc = ec;
                        std::memcpy(b_nibs, nibs, d1 - d0);
                    }
                    if (prof.use_soar && wden > 0.0 && wnum > 0.0) {
                        const uint8_t lsc = f32_to_fp8_e4m3_pos(static_cast<float>(wnum / wden) / hs);
                        if (lsc > 0u && lsc != ec) {
                            const double st_eff = static_cast<double>(hs * fp8_e4m3_pos_to_f32(lsc));
                            const double de = st_eff - static_cast<double>(e_eff);
                            const double loss_ls = loss0 + de * (de * wden + 2.0 * (static_cast<double>(e_eff) * wden - wnum));
                            if (loss_ls < best_bloss - 1e-12 || (std::fabs(loss_ls - best_bloss) <= 1e-12 && lsc < b_sc)) {
                                best_bloss = loss_ls;
                                b_sc = lsc;
                                std::memcpy(b_nibs, nibs, d1 - d0);
                            }
                        }
                    }
                }
                cur_sc[b] = b_sc;
                for (uint32_t d = d0; d < d1; ++d) cur_nibs[d] = b_nibs[d - d0];
                hloss += best_bloss;
            }
            if (hloss < best_hloss - 1e-12) {
                best_hloss = hloss;
                best_hs = hs;
                best_sc = cur_sc;
                best_nibs = cur_nibs;
            }
        }
        std::memcpy(dp, &best_hs, 4);
        uint8_t* sc_p = dp + 4u;
        uint8_t* dat_p = dp + 4u + sc_b;
        for (uint32_t b = 0; b < nb; ++b) sc_p[b] = best_sc[b];
        for (uint32_t d = 0; d < hd; ++d) {
            dat_p[d >> 1u] |= static_cast<uint8_t>((best_nibs[d] & 0x0Fu) << ((d & 1u) * 4u));
        }
    }
}

} // namespace si
