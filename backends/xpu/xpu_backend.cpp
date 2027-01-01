#include <sycl/sycl.hpp>
#if __has_include(<sycl/ext/oneapi/dot_product.hpp>)
#include <sycl/ext/oneapi/dot_product.hpp>
#define SI_XPU_HAS_DOT_ACC 1
#else
#define SI_XPU_HAS_DOT_ACC 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#define RAD_GGML_TABLE_QUAL static constexpr
#include "smoothinfer/ggml_decode.h"
#include "smoothinfer/hal.h"

namespace si::xpu {

namespace {

inline float f16_bits_to_f32(uint16_t h) noexcept {
    return rad_ggml_f16_to_f32(h);
}

inline uint16_t f32_to_f16_bits(float v) noexcept {
    sycl::half hv = static_cast<sycl::half>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &hv, sizeof(bits));
    return bits;
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float fp8_e4m3_to_f32(uint8_t v) noexcept {
    const bool neg = (v & 0x80u) != 0u;
    const uint32_t e = (v >> 3u) & 0x0Fu;
    const uint32_t m = v & 0x07u;
    const float val = (e == 0u)
        ? (static_cast<float>(m) * (1.0f / 512.0f))
        : ((1.0f + static_cast<float>(m) * 0.125f) * sycl::exp2(static_cast<float>(static_cast<int>(e) - 7)));
    return neg ? -val : val;
}

inline float fp4_e2m1_to_f32(uint32_t nib) noexcept {
    constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0x0Fu];
}

inline int dtype_to_rad_ggml(DType dt) noexcept {
    switch (dt) {
        case DType::Q4_0:    return RAD_GG_Q4_0;
        case DType::Q4_1:    return RAD_GG_Q4_1;
        case DType::Q5_0:    return RAD_GG_Q5_0;
        case DType::Q5_1:    return RAD_GG_Q5_1;
        case DType::Q8_0:    return RAD_GG_Q8_0;
        case DType::IQ4_NL:  return RAD_GG_IQ4_NL;
        case DType::Q2_K:    return RAD_GG_Q2_K;
        case DType::Q3_K:    return RAD_GG_Q3_K;
        case DType::Q4_K:    return RAD_GG_Q4_K;
        case DType::Q5_K:    return RAD_GG_Q5_K;
        case DType::Q6_K:    return RAD_GG_Q6_K;
        case DType::IQ4_XS:  return RAD_GG_IQ4_XS;
        case DType::IQ2_XXS: return RAD_GG_IQ2_XXS;
        case DType::IQ2_XS:  return RAD_GG_IQ2_XS;
        case DType::IQ2_S:   return RAD_GG_IQ2_S;
        case DType::IQ3_XXS: return RAD_GG_IQ3_XXS;
        case DType::IQ3_S:   return RAD_GG_IQ3_S;
        case DType::IQ1_S:   return RAD_GG_IQ1_S;
        case DType::IQ1_M:   return RAD_GG_IQ1_M;
        default:             return -1;
    }
}

inline uint32_t xpu_f32_to_fp8_e4m3_pos(float x) noexcept {
    if (x <= 0.0f) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    if (x < 0.015625f) {
        const float sc = x * 512.0f;
        const int fl = static_cast<int>(sc);
        const float fr = sc - static_cast<float>(fl);
        int q = fl + ((fr > 0.5f || (fr == 0.5f && (fl & 1) != 0)) ? 1 : 0);
        if (q < 0) q = 0;
        if (q > 8) q = 8;
        return static_cast<uint32_t>(q);
    }
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t rbits = bits + 0x0007FFFFu + ((bits >> 20u) & 1u);
    const uint32_t exp = ((rbits >> 23u) & 0xFFu) - 120u;
    const uint32_t man = (rbits >> 20u) & 7u;
    const uint32_t code = (exp << 3u) | man;
    return code > 0x7Eu ? 0x7Eu : code;
}

inline float xpu_fp8_e4m3_pos_to_f32(uint32_t u) noexcept {
    const uint32_t v = u & 0x7Fu;
    const uint32_t e = (v >> 3u) & 0xFu;
    const uint32_t m = v & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    const uint32_t bits = ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint32_t xpu_f32_to_fp4_e2m1(float x) noexcept {
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = sycl::fabs(x);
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

inline float xpu_fp4_e2m1_to_f32(uint32_t nib) noexcept {
    const uint32_t mag = nib & 7u;
    float v;
    if      (mag == 0u) v = 0.0f;
    else if (mag == 1u) v = 0.5f;
    else if (mag == 2u) v = 1.0f;
    else if (mag == 3u) v = 1.5f;
    else if (mag == 4u) v = 2.0f;
    else if (mag == 5u) v = 3.0f;
    else if (mag == 6u) v = 4.0f;
    else                v = 6.0f;
    return (nib & 8u) ? -v : v;
}

inline uint32_t xpu_f32_to_fp8_e4m3_signed(float x) noexcept {
    const uint32_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    return sign | xpu_f32_to_fp8_e4m3_pos(sycl::fabs(x));
}

inline float xpu_fp8_e4m3_signed_to_f32(uint32_t u) noexcept {
    const float mag = xpu_fp8_e4m3_pos_to_f32(u & 0x7Fu);
    return (u & 0x80u) ? -mag : mag;
}

inline uint32_t xpu_ue8m0_from_amax(float amax, float fmt_max) noexcept {
    if (amax <= 0.0f) return 0u;
    const float ratio = amax / fmt_max;
    uint32_t bits = 0u;
    std::memcpy(&bits, &ratio, sizeof(bits));
    uint32_t e = (bits >> 23u) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u) ++e;
    if (e < 1u) e = 1u;
    if (e > 253u) e = 253u;
    return e;
}

inline float xpu_ue8m0_to_f32(uint32_t e) noexcept {
    if (e == 0u) return 0.0f;
    const uint32_t bits = e << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float xpu_ue8m0_inv_f32(uint32_t e) noexcept {
    if (e == 0u) return 0.0f;
    const uint32_t bits = (254u - e) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline int32_t xpu_e2m1_to_i8(uint32_t nib) noexcept {
    static constexpr int8_t kLut[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};
    return static_cast<int32_t>(kLut[nib & 15u]);
}

inline int32_t xpu_int4_sm_to_i32(uint32_t nib) noexcept {
    const int32_t m = static_cast<int32_t>(nib & 7u);
    return (nib & 8u) ? -m : m;
}

inline int32_t xpu_fp8_to_i8(uint32_t b, uint32_t e_eff) noexcept {
    const uint32_t e = (b >> 3u) & 0xFu;
    const uint32_t m = b & 7u;
    const uint32_t e_nz = (e > 0u) ? e : 1u;
    const uint32_t sig  = (e > 0u) ? (8u | m) : m;
    const uint32_t sh   = e_eff - e_nz;
    uint32_t mag = 0u;
    if (sh == 0u)      mag = sig << 3u;
    else if (sh <= 7u) mag = ((sig << 3u) + (1u << (sh - 1u))) >> sh;
    return (b & 0x80u) ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
}

inline float xpu_exp_eff_to_scale(uint32_t e_eff) noexcept {
    const uint32_t bits = (e_eff + 114u) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline void xpu_nvfp4_soar_ls_block(const float* buf, uint32_t d0, uint32_t d1,
                                    float head_scale, float bam,
                                    uint8_t& out_sc, uint32_t& out_w0, uint32_t& out_w1,
                                    float& out_snum, float& out_sden) noexcept {
    out_sc = 0u; out_w0 = 0u; out_w1 = 0u; out_snum = 0.0f; out_sden = 0.0f;
    if (head_scale <= 0.0f || bam <= 0.0f) return;
    const uint32_t sc6  = xpu_f32_to_fp8_e4m3_pos(bam / (6.0f * head_scale));
    const uint32_t sc4  = xpu_f32_to_fp8_e4m3_pos(bam / (4.0f * head_scale));
    const uint32_t sc6c = (sc6 < 0x7Eu && head_scale * xpu_fp8_e4m3_pos_to_f32(sc6) * 6.0f < bam) ? (sc6 + 1u) : sc6;
    const uint32_t sc4c = (sc4 < 0x7Eu && head_scale * xpu_fp8_e4m3_pos_to_f32(sc4) * 4.0f < bam) ? (sc4 + 1u) : sc4;
    const uint32_t sc6m = (sc6 > 1u) ? (sc6 - 1u) : sc6;
    const uint32_t sc4m = (sc4 > 1u) ? (sc4 - 1u) : sc4;
    const uint32_t cands[6] = {sc6, sc6c, sc4, sc4c, sc6m, sc4m};
    const uint32_t blen = d1 - d0;
    float bx[16];
    for (uint32_t i = 0u; i < blen; ++i) bx[i] = buf[d0 + i];
    const float inv_hs = 1.0f / head_scale;
    uint32_t best_sc = sc6, best_w0 = 0u, best_w1 = 0u;
    float best_loss = 3.402823466e+38f, best_num = 0.0f, best_den = 0.0f;
    for (int ci = 0; ci < 6; ++ci) {
        const uint32_t c = cands[ci];
        if (c == 0u) continue;
        bool dup = false;
        for (int pj = 0; pj < ci; ++pj) if (cands[pj] == c) { dup = true; break; }
        if (dup) continue;
        const float ec = head_scale * xpu_fp8_e4m3_pos_to_f32(c);
        const float ic = (ec > 0.0f) ? (1.0f / ec) : 0.0f;
        uint32_t cur_w0 = 0u, cur_w1 = 0u;
        float loss = 0.0f, num = 0.0f, den = 0.0f;
        for (uint32_t i = 0u; i < blen; ++i) {
            const float x = bx[i];
            const uint32_t nb = xpu_f32_to_fp4_e2m1(x * ic);
            if (i < 8u) cur_w0 |= (nb & 0xFu) << (i * 4u);
            else        cur_w1 |= (nb & 0xFu) << ((i - 8u) * 4u);
            const float cv = xpu_fp4_e2m1_to_f32(nb);
            const float r = cv * ec - x;
            loss = sycl::fma(r, r, loss);
            num  = sycl::fma(x, cv, num);
            den  = sycl::fma(cv, cv, den);
        }
        if (loss < best_loss * 0.9999f || (loss <= best_loss * 1.0001f && c < best_sc)) {
            best_loss = loss; best_sc = c; best_w0 = cur_w0; best_w1 = cur_w1; best_num = num; best_den = den;
        }
        if (den > 0.0f && num > 0.0f) {
            const uint32_t ls_c = xpu_f32_to_fp8_e4m3_pos((num / den) * inv_hs);
            if (ls_c > 0u && ls_c != c) {
                const float els = head_scale * xpu_fp8_e4m3_pos_to_f32(ls_c);
                const float de = els - ec;
                const float loss_ls = sycl::fma(de, sycl::fma(de, den, 2.0f * sycl::fma(ec, den, -num)), loss);
                if (loss_ls < best_loss * 0.9999f || (loss_ls <= best_loss * 1.0001f && ls_c < best_sc)) {
                    best_loss = loss_ls; best_sc = ls_c; best_w0 = cur_w0; best_w1 = cur_w1; best_num = num; best_den = den;
                }
            }
        }
    }
    out_sc = static_cast<uint8_t>(best_sc);
    out_w0 = best_w0;
    out_w1 = best_w1;
    const float sb = xpu_fp8_e4m3_pos_to_f32(best_sc);
    out_snum = sb * best_num;
    out_sden = (sb * sb) * best_den;
}

inline int32_t xpu_dp4a_s8(uint32_t w, uint32_t a, int32_t acc) noexcept {
#if SI_XPU_HAS_DOT_ACC
    return rad_ggml_sdot4(static_cast<int32_t>(w), static_cast<int32_t>(a), acc);
#else
    const int32_t d0 = static_cast<int32_t>(static_cast<int8_t>(w & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>(a & 0xFFu));
    const int32_t d1 = static_cast<int32_t>(static_cast<int8_t>((w >> 8u) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((a >> 8u) & 0xFFu));
    const int32_t d2 = static_cast<int32_t>(static_cast<int8_t>((w >> 16u) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((a >> 16u) & 0xFFu));
    const int32_t d3 = static_cast<int32_t>(static_cast<int8_t>((w >> 24u) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((a >> 24u) & 0xFFu));
    return acc + d0 + d1 + d2 + d3;
#endif
}

inline uint32_t kv_k_dt_xpu(uint32_t kv_dt) noexcept {
    if (kv_dt == 10u || kv_dt == 12u || kv_dt == 14u || kv_dt == 16u || kv_dt == 20u) return 1u;
    if (kv_dt == 11u || kv_dt == 13u || kv_dt == 15u || kv_dt == 17u || kv_dt == 18u || kv_dt == 19u) return 9u;
    return kv_dt;
}

inline uint32_t kv_v_dt_xpu(uint32_t kv_dt) noexcept {
    if (kv_dt == 9u || kv_dt == 10u) return 5u;
    if (kv_dt == 11u || kv_dt == 12u) return 11u;
    if (kv_dt == 13u || kv_dt == 14u) return 13u;
    if (kv_dt == 15u || kv_dt == 16u) return 15u;
    if (kv_dt == 17u) return 17u;
    if (kv_dt == 18u) return 18u;
    if (kv_dt == 19u || kv_dt == 20u) return 9u;
    return kv_dt;
}

inline uint32_t kv_stride_words_xpu(uint32_t kv_dt, uint32_t hd) noexcept {
    if (kv_dt == 0u) return hd;
    if (kv_dt == 1u || kv_dt == 10u) return (hd + 1u) >> 1;
    if (kv_dt == 2u || kv_dt == 6u) return 1u + ((hd + 3u) >> 2);
    const uint32_t lo_w = (((hd + 1u) >> 1u) + 3u) >> 2u;
    if (kv_dt == 3u) return 1u + lo_w;
    if (kv_dt == 4u) return 1u + lo_w + ((hd + 15u) >> 4);
    if (kv_dt == 5u) return 1u + ((((hd + 15u) >> 4) + 3u) >> 2) + lo_w;
    if (kv_dt == 7u) return ((((hd + 31u) >> 5) + 3u) >> 2) + ((hd + 3u) >> 2);
    if (kv_dt == 8u) return ((((hd + 31u) >> 5) + 3u) >> 2) + lo_w;
    if (kv_dt == 9u) return (((((hd + 31u) >> 5u) * 2u) + 3u) >> 2u) + ((hd + 3u) >> 2u);
    if (kv_dt == 11u || kv_dt == 12u) return 1u + ((((hd + 15u) >> 4u) + 3u) >> 2u) + 2u * lo_w;
    if (kv_dt == 13u || kv_dt == 14u) return 1u + 2u * ((((hd + 15u) >> 4u) + 3u) >> 2u) + 2u * lo_w;
    if (kv_dt == 15u || kv_dt == 16u) return 1u + 2u * ((((hd + 15u) >> 4u) + 3u) >> 2u) + lo_w;
    if (kv_dt == 17u) return 1u + 2u * ((((hd + 15u) >> 4u) + 3u) >> 2u) + lo_w + ((((hd + 7u) >> 3u) + 3u) >> 2u);
    if (kv_dt == 18u) return 1u + 2u * ((((hd + 15u) >> 4u) + 3u) >> 2u) + lo_w + ((((hd + 3u) >> 2u) + 3u) >> 2u);
    if (kv_dt == 19u) return (((((hd + 31u) >> 5u) * 2u) + 3u) >> 2u) + ((hd + 3u) >> 2u);
    if (kv_dt == 20u) return (hd + 1u) >> 1;
    if (kv_dt == 21u || kv_dt == 22u || kv_dt == 23u) {
        const uint32_t sc_w = ((((hd + 31u) >> 5u) * 2u) + 3u) >> 2u;
        if (kv_dt == 21u) return sc_w + lo_w;
        if (kv_dt == 22u) return sc_w + lo_w + ((((hd + 7u) >> 3u) + 3u) >> 2u);
        return sc_w + lo_w + ((((hd + 3u) >> 2u) + 3u) >> 2u);
    }
    return hd;
}

inline float kv_load_elem_xpu(const uint32_t* buf, uint32_t base_w, uint32_t d,
                              uint32_t hd, uint32_t kv_dt) noexcept {
    if (kv_dt == 0u) {
        float f = 0.0f;
        const uint32_t u = buf[base_w + d];
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
    if (kv_dt == 1u) {
        const uint32_t w = buf[base_w + (d >> 1)];
        const uint16_t h = static_cast<uint16_t>(((d & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16));
        return f16_bits_to_f32(h);
    }
    float sc = 0.0f;
    const uint32_t sc_u = buf[base_w];
    std::memcpy(&sc, &sc_u, sizeof(sc));
    if (kv_dt == 2u) {
        const uint32_t w = buf[base_w + 1u + (d >> 2)];
        const int32_t b = static_cast<int8_t>((w >> ((d & 3u) * 8u)) & 0xFFu);
        return static_cast<float>(b) * sc;
    }
    if (kv_dt == 3u) {
        const uint32_t w = buf[base_w + 1u + (d >> 3)];
        const uint32_t nib = (w >> ((d & 7u) * 4u)) & 0x0Fu;
        return (static_cast<float>(nib) - 7.5f) * sc;
    }
    if (kv_dt == 9u) {
        const uint32_t blk  = d >> 5u;
        const uint32_t sc_w = ((((hd + 31u) >> 5u) * 2u) + 3u) >> 2u;
        const uint32_t sw   = buf[base_w + (blk >> 1u)];
        const uint16_t f16  = static_cast<uint16_t>(((blk & 1u) == 0u) ? (sw & 0xFFFFu) : (sw >> 16u));
        const int8_t q      = static_cast<int8_t>((buf[base_w + sc_w + (d >> 2u)] >> ((d & 3u) * 8u)) & 0xFFu);
        return static_cast<float>(q) * f16_bits_to_f32(f16);
    }
    if (kv_dt == 5u) {
        const uint32_t blk  = d >> 4u;
        const uint32_t sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t fp8  = (buf[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t nib  = (buf[base_w + 1u + sc_w + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
        return xpu_fp4_e2m1_to_f32(nib) * (sc * xpu_fp8_e4m3_pos_to_f32(fp8));
    }
    if (kv_dt == 11u || kv_dt == 12u) {
        const uint32_t blk  = d >> 4u;
        const uint32_t sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t lo_w = (((hd + 1u) >> 1u) + 3u) >> 2u;
        const uint32_t fp8  = (buf[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t sh   = (d & 7u) * 4u;
        const uint32_t n0   = (buf[base_w + 1u + sc_w + (d >> 3u)] >> sh) & 0x0Fu;
        const uint32_t n1   = (buf[base_w + 1u + sc_w + lo_w + (d >> 3u)] >> sh) & 0x0Fu;
        const int32_t q0    = (n0 & 8u) ? -static_cast<int32_t>(n0 & 7u) : static_cast<int32_t>(n0 & 7u);
        const int32_t q1    = (n1 & 8u) ? -static_cast<int32_t>(n1 & 7u) : static_cast<int32_t>(n1 & 7u);
        return static_cast<float>(q0 * 15 + q1) * (sc * xpu_fp8_e4m3_pos_to_f32(fp8) * (1.0f / 15.0f));
    }
    if (kv_dt == 13u || kv_dt == 14u) {
        const uint32_t blk  = d >> 4u;
        const uint32_t sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t lo_w = (((hd + 1u) >> 1u) + 3u) >> 2u;
        const uint32_t f0   = (buf[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t f1   = (buf[base_w + 1u + sc_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t sh   = (d & 7u) * 4u;
        const uint32_t n0   = (buf[base_w + 1u + 2u * sc_w + (d >> 3u)] >> sh) & 0x0Fu;
        const uint32_t n1   = (buf[base_w + 1u + 2u * sc_w + lo_w + (d >> 3u)] >> sh) & 0x0Fu;
        const int32_t q0    = (n0 & 8u) ? -static_cast<int32_t>(n0 & 7u) : static_cast<int32_t>(n0 & 7u);
        const int32_t q1    = (n1 & 8u) ? -static_cast<int32_t>(n1 & 7u) : static_cast<int32_t>(n1 & 7u);
        return sc * (xpu_fp8_e4m3_pos_to_f32(f0) * static_cast<float>(q0) +
                     0.0625f * xpu_fp8_e4m3_pos_to_f32(f1) * static_cast<float>(q1));
    }
    if (kv_dt == 15u || kv_dt == 16u) {
        const uint32_t blk  = d >> 4u;
        const uint32_t sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t f0   = (buf[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t fz   = (buf[base_w + 1u + sc_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t sh   = (d & 7u) * 4u;
        const uint32_t n0   = (buf[base_w + 1u + 2u * sc_w + (d >> 3u)] >> sh) & 0x0Fu;
        const int32_t q0    = (n0 & 8u) ? -static_cast<int32_t>(n0 & 7u) : static_cast<int32_t>(n0 & 7u);
        return sc * (xpu_fp8_e4m3_pos_to_f32(f0) * static_cast<float>(q0) +
                     7.0f * xpu_fp8_e4m3_signed_to_f32(fz));
    }
    if (kv_dt == 17u || kv_dt == 18u) {
        const bool is5      = (kv_dt == 17u);
        const uint32_t blk  = d >> 4u;
        const uint32_t sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t lo_w = (((hd + 1u) >> 1u) + 3u) >> 2u;
        const uint32_t hdr  = buf[base_w];
        const float inv_lvl = is5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
        const float gs_step = f16_bits_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (inv_lvl * (1.0f / 255.0f));
        const float gz_step = f16_bits_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
        const uint32_t su   = (buf[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const int8_t   zi   = static_cast<int8_t>((buf[base_w + 1u + sc_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu);
        const float sc_b    = gs_step * static_cast<float>(su);
        const float z_eff   = gz_step * static_cast<float>(zi) + 0.5f * sc_b;
        const uint32_t lo4  = (buf[base_w + 1u + 2u * sc_w + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
        const uint32_t hi   = is5
            ? ((buf[base_w + 1u + 2u * sc_w + lo_w + (d >> 5u)] >> (d & 31u)) & 0x01u)
            : ((buf[base_w + 1u + 2u * sc_w + lo_w + (d >> 4u)] >> ((d & 15u) * 2u)) & 0x03u);
        const int32_t half_q = is5 ? 16 : 32;
        const int32_t qi     = static_cast<int32_t>(lo4 | (hi << 4u)) - half_q;
        return z_eff + static_cast<float>(qi) * sc_b;
    }
    const uint32_t lo_w = (hd + 7u) >> 3;
    const uint32_t wl = buf[base_w + 1u + (d >> 3)];
    const uint32_t lo = (wl >> ((d & 7u) * 4u)) & 0x0Fu;
    const uint32_t wh = buf[base_w + 1u + lo_w + (d >> 4)];
    const uint32_t hi = (wh >> ((d & 15u) * 2u)) & 0x03u;
    const uint32_t u6 = lo | (hi << 4);
    return (static_cast<float>(u6) - 31.5f) * sc;
}

inline constexpr uint32_t kXpuKvI4rSigns[16] = {
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu,
    0x9d1c3a5bu, 0x2f48e163u, 0xc7a904d2u, 0x518b6e0fu,
    0xe432d987u, 0x7b6510acu, 0x0c9fa374u, 0xd8534be1u,
};

inline void fwht_rotate_xpu(float* x, uint32_t n) noexcept {
    if (n <= 1u || (n & (n - 1u)) != 0u) return;
    for (uint32_t i = 0; i < n; ++i) {
        if (((kXpuKvI4rSigns[(i >> 5) & 15u] >> (i & 31u)) & 1u) != 0u) x[i] = -x[i];
    }
    for (uint32_t h = 1u; h < n; h <<= 1) {
        for (uint32_t i = 0; i < n; i += (h << 1)) {
            for (uint32_t j = 0; j < h; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + h];
                x[i + j] = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    const float inv = sycl::rsqrt(static_cast<float>(n));
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

inline void fwht_unrotate_xpu(float* x, uint32_t n) noexcept {
    if (n <= 1u || (n & (n - 1u)) != 0u) return;
    for (uint32_t h = 1u; h < n; h <<= 1) {
        for (uint32_t i = 0; i < n; i += (h << 1)) {
            for (uint32_t j = 0; j < h; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + h];
                x[i + j] = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    const float inv = sycl::rsqrt(static_cast<float>(n));
    for (uint32_t i = 0; i < n; ++i) {
        const float s = (((kXpuKvI4rSigns[(i >> 5) & 15u] >> (i & 31u)) & 1u) != 0u) ? -inv : inv;
        x[i] *= s;
    }
}

inline uint32_t kv_k_rht_block_xpu(uint32_t kv_dt) noexcept {
    return (kv_dt == 15u || kv_dt == 17u || kv_dt == 18u || kv_dt == 19u) ? 32u : 0u;
}
inline uint32_t kv_v_rht_block_xpu(uint32_t kv_dt) noexcept {
    if (kv_dt == 15u || kv_dt == 16u || kv_dt == 17u || kv_dt == 18u) return 16u;
    if (kv_dt == 19u || kv_dt == 20u || kv_dt == 21u || kv_dt == 22u || kv_dt == 23u) return 32u;
    return 0u;
}
inline void rht_block_xpu(float* x, uint32_t hd, uint32_t blk, bool fwd) noexcept {
    if (blk < 2u || hd < blk || (hd % blk) != 0u) return;
    const float inv = (blk == 16u) ? 0.25f : 0.17677669529663688f;
    for (uint32_t off = 0u; off < hd; off += blk) {
        if (fwd) {
            for (uint32_t i = 0u; i < blk; ++i) {
                const uint32_t d = off + i;
                if (((kXpuKvI4rSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u) x[d] = -x[d];
            }
        }
        for (uint32_t h = 1u; h < blk; h <<= 1u) {
            for (uint32_t i = 0u; i < blk; i += (h << 1u)) {
                for (uint32_t j = 0u; j < h; ++j) {
                    const float u = x[off + i + j];
                    const float v = x[off + i + j + h];
                    x[off + i + j]     = u + v;
                    x[off + i + j + h] = u - v;
                }
            }
        }
        for (uint32_t i = 0u; i < blk; ++i) {
            const uint32_t d = off + i;
            float v = x[d] * inv;
            if (!fwd && (((kXpuKvI4rSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u)) v = -v;
            x[d] = v;
        }
    }
}

class XpuDevice;

class XpuBuffer final : public Buffer {
public:
    XpuBuffer(XpuDevice& dev, sycl::queue& q, void* ptr, std::size_t size, MemDomain dom, bool host_vis)
        : dev_(dev), q_(q), ptr_(ptr), size_(size), domain_(dom), host_vis_(host_vis) {}

    ~XpuBuffer() override {
        if (ptr_) {
            q_.wait();
            sycl::free(ptr_, q_);
        }
    }

    Device& device() const noexcept override;
    std::size_t size_bytes() const noexcept override { return size_; }
    MemDomain domain() const noexcept override { return domain_; }
    void* host_ptr() const noexcept override { return host_vis_ ? ptr_ : nullptr; }
    void* native_handle() const noexcept override { return ptr_; }

private:
    XpuDevice& dev_;
    sycl::queue& q_;
    void* ptr_ = nullptr;
    std::size_t size_ = 0;
    MemDomain domain_ = MemDomain::DeviceLocal;
    bool host_vis_ = false;
};

class XpuStream final : public Stream {
public:
    XpuStream(XpuDevice& dev, sycl::queue& q) : dev_(dev), q_(q) {}
    Device& device() const noexcept override;
    Status synchronize() override {
        q_.wait_and_throw();
        return Status::ok();
    }

private:
    XpuDevice& dev_;
    sycl::queue& q_;
};

class XpuDevice final : public Device {
public:
    XpuDevice(const sycl::device& sdev, uint32_t index)
        : sdev_(sdev), q_(sdev, sycl::property::queue::in_order{}), stream_(*this, q_) {
        const std::string dname = sdev.get_info<sycl::info::device::name>();
        const bool is_unified = sdev.has(sycl::aspect::usm_host_allocations) &&
                                sdev.has(sycl::aspect::usm_shared_allocations);
        auto has_sub = [&](const char* sub) { return dname.find(sub) != std::string::npos; };
        std::string arch = is_unified ? "xe_lp" : "xe_hpg";
        if (has_sub("Xe3")) arch = "xe3";
        else if (has_sub("Arc(tm) B") || has_sub("BMG")) arch = "xe2_hpg";
        else if (has_sub("Lunar Lake") || has_sub("Arc(tm) 1")) arch = "xe2_lpg";
        else if (has_sub("Arc(tm) A") || has_sub("Arc(tm) Pro A") || has_sub("DG2")) arch = "xe_hpg";
        else if (has_sub("Meteor Lake") || has_sub("Arrow Lake") || has_sub("Arc(tm) Graphics")) arch = "xe_lpg";
        else if (has_sub("UHD Graphics 7") || has_sub("Iris(R) Xe") || has_sub("Xe Graphics") || has_sub("DG1")) arch = "xe_lp";
        max_wg_size_ = std::max<std::size_t>(16u, sdev.get_info<sycl::info::device::max_work_group_size>());
        local_mem_bytes_ = sdev.get_info<sycl::info::device::local_mem_size>();
        has_fp16_ = sdev.has(sycl::aspect::fp16);

        info_.id = "xpu:" + std::to_string(index);
        info_.backend_name = "xpu";
        info_.name = dname;
        info_.vendor = "Intel";
        info_.arch = arch;
        info_.kind = is_unified ? DeviceKind::IntegratedGpu : DeviceKind::DiscreteGpu;
        info_.device_index = index;
        info_.mem_total_bytes = sdev.get_info<sycl::info::device::global_mem_size>();
        info_.mem_avail_bytes = info_.mem_total_bytes;
        info_.unified_memory = is_unified;
        info_.supports_dmabuf = false;
        info_.coherent_host_group_id = is_unified ? 1u : 0u;
        info_.compute_units = sdev.get_info<sycl::info::device::max_compute_units>();
        info_.clock_mhz = sdev.get_info<sycl::info::device::max_clock_frequency>();
        info_.supported_ops = OpBit::CoreM0 | OpBit::MoeRoute;
        info_.supported_quants = QuantBit::F32 | QuantBit::F16 | QuantBit::BF16 |
                                 QuantBit::FP8_E4M3 | QuantBit::I8 | QuantBit::MXFP4 | QuantBit::MXFP8 |
                                 QuantBit::NVFP4 | QuantBit::NVFP4_SPLIT | QuantBit::W8A8_NATIVE | QuantBit::AllGgml;
        info_.extra_info = "sycl_driver=" + sdev.get_info<sycl::info::device::driver_version>() +
                           " wg=" + std::to_string(max_wg_size_) +
                           " slm=" + std::to_string(local_mem_bytes_ / 1024u) + "KB" +
                           " fp16=" + (has_fp16_ ? "1" : "0");
    }

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }
    QsBackendCaps qs_caps() const noexcept override {
        QsBackendCaps caps{};
        caps.has_dp4a = true;
        const bool has_xmx = (info_.arch == "xe_hpg" || info_.arch == "xe2_hpg" ||
                              info_.arch == "xe2_lpg" || info_.arch == "xe3");
        caps.has_fp16_mma = has_xmx;
        caps.has_int8_mma = has_xmx;
        caps.supports_packed_int4_kv = true;
        caps.supports_multiplane_gemm = true;
        caps.max_act_planes = 2u;
        caps.preferred_kv_arith = QsArithmetic::GpuDp4a;
        caps.preferred_gemm_arith = has_xmx ? QsArithmetic::GpuInt8Mma : QsArithmetic::GpuDp4a;
        return caps;
    }
    void set_qs_policy(const QsPolicy& policy) noexcept override {
        if (qs_policy_.policy_id != policy.policy_id ||
            qs_policy_.act_levels != policy.act_levels) {
            qs_a_i8_src_ = nullptr;
        }
        qs_policy_ = policy;
    }

    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override {
        if (bytes == 0) bytes = 64;
        void* ptr = nullptr;
        bool host_vis = false;
        if (domain == MemDomain::HostPinned) {
            ptr = sycl::malloc_host(bytes, q_);
            host_vis = true;
        } else if (domain == MemDomain::UnifiedShared || info_.unified_memory) {
            ptr = sycl::malloc_shared(bytes, q_);
            host_vis = true;
        } else {
            ptr = sycl::malloc_device(bytes, q_);
        }
        if (!ptr) return Status::out_of_memory("SYCL malloc failed on " + info_.id);
        return BufferPtr(std::make_shared<XpuBuffer>(*this, q_, ptr, bytes, domain, host_vis));
    }

    Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                          const void* src, std::size_t bytes) override {
        if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("xpu copy_to_device OOB");
        if (bytes == 0) return Status::ok();
        q_.memcpy(static_cast<uint8_t*>(dst.native_handle()) + dst_offset, src, bytes).wait();
        return Status::ok();
    }

    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                            std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes()) return Status::invalid_argument("xpu copy_from_device OOB");
        if (bytes == 0) return Status::ok();
        q_.memcpy(dst, static_cast<const uint8_t*>(src.native_handle()) + src_offset, bytes).wait();
        return Status::ok();
    }

    Status copy_buffer(Stream&, const Buffer& src, std::size_t src_offset,
                       Buffer& dst, std::size_t dst_offset, std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes() || dst_offset + bytes > dst.size_bytes()) {
            return Status::invalid_argument("xpu copy_buffer OOB");
        }
        if (bytes == 0) return Status::ok();
        q_.memcpy(static_cast<uint8_t*>(dst.native_handle()) + dst_offset,
                  static_cast<const uint8_t*>(src.native_handle()) + src_offset, bytes);
        return Status::ok();
    }

    Stream& default_stream() noexcept override { return stream_; }
    Status synchronize() override { return stream_.synchronize(); }

    Status op_add(Stream&, const Buffer& a, const Buffer& b, Buffer& y, const AddParams& p) override {
        if (p.count == 0) return Status::ok();
        const auto* ap = static_cast<const float*>(a.native_handle());
        const auto* bp = static_cast<const float*>(b.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        q_.parallel_for(sycl::range<1>(p.count), [=](sycl::id<1> i) { yp[i] = ap[i] + bp[i]; });
        return Status::ok();
    }

    Status op_silu_mul(Stream&, const Buffer& gate, const Buffer& up, Buffer& y, const SiluMulParams& p) override {
        if (p.count == 0) return Status::ok();
        const auto* gp = static_cast<const float*>(gate.native_handle());
        const auto* up_p = static_cast<const float*>(up.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        const bool gelu = p.gelu;
        q_.parallel_for(sycl::range<1>(p.count), [=](sycl::id<1> i) {
            const float g = gp[i];
            float act;
            if (gelu) {
                const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                act = 0.5f * g * (1.0f + sycl::tanh(inner));
            } else {
                act = g / (1.0f + sycl::exp(-g));
            }
            yp[i] = act * up_p[i];
        });
        return Status::ok();
    }

    Status op_scale_add(Stream&, const Buffer& x, Buffer& y, const ScaleAddParams& p) override {
        if (p.count == 0) return Status::ok();
        const auto* xp = static_cast<const float*>(x.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        const float sc = p.scale;
        q_.parallel_for(sycl::range<1>(p.count), [=](sycl::id<1> i) { yp[i] += sc * xp[i]; });
        return Status::ok();
    }

    Status op_bias_add(Stream&, const Buffer& bias, Buffer& y, const BiasAddParams& p) override {
        const uint32_t total = p.rows * p.cols;
        if (total == 0) return Status::ok();
        const auto* bp = static_cast<const float*>(bias.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        const uint32_t cols = p.cols;
        q_.parallel_for(sycl::range<1>(total), [=](sycl::id<1> i) { yp[i] += bp[i % cols]; });
        return Status::ok();
    }

    Status op_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b,
                          const Buffer& w, Buffer& h_out, Buffer& y_norm,
                          const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        const auto* ap = static_cast<const float*>(a.native_handle());
        const auto* bp = static_cast<const float*>(b.native_handle());
        const auto* wp = static_cast<const float*>(w.native_handle());
        auto* hp = static_cast<float*>(h_out.native_handle());
        auto* yp = static_cast<float*>(y_norm.native_handle());
        const uint32_t cols = p.cols;
        const float eps = p.eps;
        const bool add_one = p.add_one;
        constexpr std::size_t kWg = 256;
        q_.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(p.rows) * kWg, kWg),
                        [=](sycl::nd_item<1> item) {
            const uint32_t row = static_cast<uint32_t>(item.get_group(0));
            const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
            const std::size_t base = static_cast<std::size_t>(row) * cols;
            float partial = 0.0f;
            for (uint32_t c = lid; c < cols; c += kWg) {
                const float v = ap[base + c] + bp[base + c];
                hp[base + c] = v;
                partial += v * v;
            }
            const float sum_sq = sycl::reduce_over_group(item.get_group(), partial, sycl::plus<float>{});
            const float inv = sycl::rsqrt(sum_sq / static_cast<float>(cols) + eps);
            for (uint32_t c = lid; c < cols; c += kWg) {
                const float wv = add_one ? (1.0f + wp[c]) : wp[c];
                yp[base + c] = hp[base + c] * inv * wv;
            }
        });
        return Status::ok();
    }

    Status op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y, const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        const auto* xp = static_cast<const float*>(x.native_handle());
        const auto* wp = static_cast<const float*>(w.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        const uint32_t cols = p.cols;
        const float eps = p.eps;
        const bool add_one = p.add_one;
        constexpr std::size_t kWg = 64;
        q_.parallel_for(sycl::nd_range<1>(p.rows * kWg, kWg), [=](sycl::nd_item<1> item) {
            const uint32_t r = static_cast<uint32_t>(item.get_group_linear_id());
            const uint32_t lid = static_cast<uint32_t>(item.get_local_linear_id());
            const std::size_t base = static_cast<std::size_t>(r) * cols;
            float partial = 0.0f;
            for (uint32_t c = lid; c < cols; c += kWg) {
                const float v = xp[base + c];
                partial += v * v;
            }
            const float ss = sycl::reduce_over_group(item.get_group(), partial, sycl::plus<float>{});
            const float inv = sycl::rsqrt(ss / static_cast<float>(cols) + eps);
            for (uint32_t c = lid; c < cols; c += kWg) {
                yp[base + c] = xp[base + c] * inv * (add_one ? (1.0f + wp[c]) : wp[c]);
            }
        });
        return Status::ok();
    }

    Status op_softmax(Stream&, const Buffer& x, Buffer& y, const SoftmaxParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        const auto* xp = static_cast<const float*>(x.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        const uint32_t cols = p.cols;
        constexpr std::size_t kWg = 64;
        q_.parallel_for(sycl::nd_range<1>(p.rows * kWg, kWg), [=](sycl::nd_item<1> item) {
            const uint32_t r = static_cast<uint32_t>(item.get_group_linear_id());
            const uint32_t lid = static_cast<uint32_t>(item.get_local_linear_id());
            const std::size_t base = static_cast<std::size_t>(r) * cols;
            float lmax = -3.402823466e+38f;
            for (uint32_t c = lid; c < cols; c += kWg) lmax = sycl::fmax(lmax, xp[base + c]);
            const float mx = sycl::reduce_over_group(item.get_group(), lmax, sycl::maximum<float>{});
            float lsum = 0.0f;
            for (uint32_t c = lid; c < cols; c += kWg) {
                const float e = sycl::exp(xp[base + c] - mx);
                yp[base + c] = e;
                lsum += e;
            }
            const float sum = sycl::reduce_over_group(item.get_group(), lsum, sycl::plus<float>{});
            const float inv = 1.0f / sum;
            for (uint32_t c = lid; c < cols; c += kWg) yp[base + c] *= inv;
        });
        return Status::ok();
    }

    Status op_rope(Stream&, const Buffer& x, Buffer& y, const RopeParams& p) override {
        const uint32_t half = p.head_dim >> 1;
        const uint32_t total = p.tokens * p.n_heads * half;
        if (total == 0) return Status::ok();
        const auto* xp = static_cast<const float*>(x.native_handle());
        auto* yp = static_cast<float*>(y.native_handle());
        q_.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
            const uint32_t idx = static_cast<uint32_t>(idx_id);
            const uint32_t pair = idx % half;
            const uint32_t head_lin = idx / half;
            const uint32_t tok = head_lin / p.n_heads;
            const float pos = static_cast<float>(p.pos_offset + tok);
            const float freq = sycl::pow(p.theta, -2.0f * static_cast<float>(pair) / static_cast<float>(p.head_dim));
            const float angle = pos * freq;
            const float cs = sycl::cos(angle);
            const float sn = sycl::sin(angle);
            const uint32_t base = head_lin * p.head_dim;
            if (p.neox_style) {
                const float x0 = xp[base + pair], x1 = xp[base + pair + half];
                yp[base + pair] = x0 * cs - x1 * sn;
                yp[base + pair + half] = x0 * sn + x1 * cs;
            } else {
                const float x0 = xp[base + 2 * pair], x1 = xp[base + 2 * pair + 1];
                yp[base + 2 * pair] = x0 * cs - x1 * sn;
                yp[base + 2 * pair + 1] = x0 * sn + x1 * cs;
            }
        });
        return Status::ok();
    }

    Status op_qk_norm_rope(Stream&, Buffer& q, Buffer& k,
                           const Buffer* q_norm_w, const Buffer* k_norm_w,
                           const QkNormRopeParams& p) override {
        const uint32_t total_heads = p.n_q_heads + p.n_kv_heads;
        if (p.tokens == 0 || p.head_dim == 0 || total_heads == 0) return Status::ok();
        auto* qp = static_cast<float*>(q.native_handle());
        auto* kp = static_cast<float*>(k.native_handle());
        const auto* qwp = q_norm_w ? static_cast<const float*>(q_norm_w->native_handle()) : nullptr;
        const auto* kwp = k_norm_w ? static_cast<const float*>(k_norm_w->native_handle()) : nullptr;
        const uint32_t hd = p.head_dim;
        const uint32_t rdim = (p.rope_dim > 0u && p.rope_dim < hd) ? p.rope_dim : hd;
        const uint32_t half = rdim >> 1;
        const uint32_t freq_denom = p.rope_proportional ? hd : rdim;
        const uint32_t n_qh = p.n_q_heads;
        const uint32_t n_kvh = p.n_kv_heads;
        const uint32_t pos_off = p.pos_offset;
        const float theta = p.theta;
        const float eps = p.eps;
        const bool neox = p.neox_style;
        const bool add_one = p.add_one;

        constexpr std::size_t kWg = 32;
        q_.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(p.tokens) * total_heads * kWg, kWg),
                        [=](sycl::nd_item<1> item) {
            const uint32_t g = static_cast<uint32_t>(item.get_group_linear_id());
            const uint32_t lid = static_cast<uint32_t>(item.get_local_linear_id());
            const uint32_t tok = g / total_heads;
            const uint32_t h_idx = g % total_heads;
            const bool is_k = (h_idx >= n_qh);
            float* base_ptr = is_k
                ? (kp + (static_cast<std::size_t>(tok) * n_kvh + (h_idx - n_qh)) * hd)
                : (qp + (static_cast<std::size_t>(tok) * n_qh + h_idx) * hd);
            const float* nw = is_k ? kwp : qwp;

            if (nw != nullptr) {
                float ss = 0.0f;
                for (uint32_t d = lid; d < hd; d += kWg) {
                    const float v = base_ptr[d];
                    ss += v * v;
                }
                const float tot = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>{});
                const float inv = sycl::rsqrt(tot / static_cast<float>(hd) + eps);
                for (uint32_t d = lid; d < hd; d += kWg) {
                    const float wv = add_one ? (1.0f + nw[d]) : nw[d];
                    base_ptr[d] = base_ptr[d] * inv * wv;
                }
                sycl::group_barrier(item.get_group());
            }

            const float pos = static_cast<float>(pos_off + tok);
            for (uint32_t pair = lid; pair < half; pair += kWg) {
                const float freq = sycl::pow(theta, -2.0f * static_cast<float>(pair) / static_cast<float>(freq_denom));
                const float angle = pos * freq;
                const float cs = sycl::cos(angle);
                const float sn = sycl::sin(angle);
                const uint32_t i0 = neox ? pair : (2u * pair);
                const uint32_t i1 = neox ? (pair + half) : (2u * pair + 1u);
                const float x0 = base_ptr[i0];
                const float x1 = base_ptr[i1];
                base_ptr[i0] = x0 * cs - x1 * sn;
                base_ptr[i1] = x0 * sn + x1 * cs;
            }
        });
        return Status::ok();
    }

    Status op_qk_norm_rope_kv_store(Stream& stream, Buffer& q,
                                    const Buffer& k_src, const Buffer& v_src,
                                    const Buffer* q_norm_w, const Buffer* k_norm_w,
                                    Buffer& k_dst, Buffer& v_dst,
                                    const QkNormRopeParams& p, KVDType kv_dtype) override {
        if (p.tokens == 0 || p.head_dim == 0) return Status::ok();
        const std::size_t k_bytes = static_cast<std::size_t>(p.tokens) * p.n_kv_heads * p.head_dim * sizeof(float);
        if (!k_qkn_tmp_ || k_qkn_tmp_->size_bytes() < k_bytes) {
            auto kb = allocate(k_bytes, MemDomain::DeviceLocal);
            if (!kb) return kb.status();
            k_qkn_tmp_ = std::move(*kb);
        }
        q_.memcpy(k_qkn_tmp_->native_handle(), k_src.native_handle(), k_bytes);
        Status st = op_qk_norm_rope(stream, q, *k_qkn_tmp_, q_norm_w, k_norm_w, p);
        if (!st) return st;
        const KvStoreParams ksp{
            .seq_q = p.tokens,
            .n_kv_heads = p.n_kv_heads,
            .head_dim = p.head_dim,
            .dst_pos_offset = p.pos_offset,
            .kv_dtype = kv_dtype,
        };
        return op_kv_store(stream, *k_qkn_tmp_, v_src, k_dst, v_dst, ksp);
    }

    Status op_kv_store(Stream&, const Buffer& k_src, const Buffer& v_src,
                       Buffer& k_dst, Buffer& v_dst, const KvStoreParams& p) override {
        if (p.seq_q == 0 || p.n_kv_heads == 0 || p.head_dim == 0) return Status::ok();
        const auto* ks = static_cast<const float*>(k_src.native_handle());
        const auto* vs = static_cast<const float*>(v_src.native_handle());
        auto* kd = static_cast<uint32_t*>(k_dst.native_handle());
        auto* vd = static_cast<uint32_t*>(v_dst.native_handle());
        const uint32_t seq_q = p.seq_q;
        const uint32_t n_kvh = p.n_kv_heads;
        const uint32_t hd = p.head_dim;
        const uint32_t dst_off = p.dst_pos_offset;
        const uint32_t kv_dt = static_cast<uint32_t>(p.kv_dtype);
        const uint32_t total_heads = seq_q * n_kvh;

        if (kv_dtype_is_kpc(p.kv_dtype)) {
            const uint32_t bits = kv_kpc_bits(p.kv_dtype);
            const uint32_t first_pg = dst_off >> 5u;
            const uint32_t last_pg  = (dst_off + seq_q - 1u) >> 5u;
            const uint32_t num_pages = last_pg - first_pg + 1u;
            auto* kd_b = static_cast<uint8_t*>(k_dst.native_handle());
            const std::size_t pg_bytes = kv_kpc_page_head_bytes(p.kv_dtype, hd);
            const uint32_t levels_u = (1u << bits) - 1u;
            const float levels_f = static_cast<float>(levels_u);

            // 1. K paged-32 per-channel affine in-place store
            q_.parallel_for(sycl::range<3>(num_pages, n_kvh, hd), [=](sycl::id<3> id) {
                const uint32_t pg = first_pg + static_cast<uint32_t>(id[0]);
                const uint32_t h  = static_cast<uint32_t>(id[1]);
                const uint32_t d  = static_cast<uint32_t>(id[2]);
                const uint32_t pg_start = pg << 5u;
                const uint32_t t_begin  = (pg_start > dst_off) ? pg_start : dst_off;
                const uint32_t t_end    = ((pg_start + 32u) < (dst_off + seq_q)) ? (pg_start + 32u) : (dst_off + seq_q);
                if (t_begin >= t_end) return;
                const uint32_t ti    = t_begin - dst_off;
                const uint32_t slot0 = t_begin & 31u;
                const uint32_t cnt   = t_end - t_begin;

                uint8_t* page_ptr = kd_b + (static_cast<std::size_t>(pg) * n_kvh + h) * pg_bytes;
                auto* zp_p = reinterpret_cast<uint16_t*>(page_ptr);
                auto* sc_p = reinterpret_cast<uint16_t*>(page_ptr + static_cast<std::size_t>(hd) * 2u);
                auto* lo_row = reinterpret_cast<uint32_t*>(page_ptr + static_cast<std::size_t>(hd) * 4u) + static_cast<std::size_t>(d) * 4u;
                auto* hi_base = reinterpret_cast<uint32_t*>(page_ptr + static_cast<std::size_t>(hd) * 20u);

                auto pack_s = [&](uint32_t lo[4], uint32_t& hi0, uint32_t& hi1, uint32_t slot, uint32_t u) {
                    const uint32_t lw = slot >> 3u;
                    const uint32_t ls = (slot & 7u) * 4u;
                    lo[lw] = (lo[lw] & ~(0x0Fu << ls)) | ((u & 0x0Fu) << ls);
                    if (bits == 5u) hi0 = (hi0 & ~(1u << slot)) | (((u >> 4u) & 1u) << slot);
                    else if (bits == 6u) {
                        const uint32_t sh2 = (slot & 15u) * 2u;
                        if (slot < 16u) hi0 = (hi0 & ~(3u << sh2)) | (((u >> 4u) & 3u) << sh2);
                        else            hi1 = (hi1 & ~(3u << sh2)) | (((u >> 4u) & 3u) << sh2);
                    }
                };
                auto unpack_s = [&](const uint32_t lo[4], uint32_t hi0, uint32_t hi1, uint32_t slot) -> uint32_t {
                    uint32_t u = (lo[slot >> 3u] >> ((slot & 7u) * 4u)) & 0x0Fu;
                    if (bits == 5u) u |= ((hi0 >> slot) & 1u) << 4u;
                    else if (bits == 6u) u |= ((((slot < 16u) ? hi0 : hi1) >> ((slot & 15u) * 2u)) & 3u) << 4u;
                    return u;
                };

                float mn = 1e30f, mx = -1e30f;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const float x = ks[(static_cast<std::size_t>(ti + j) * n_kvh + h) * hd + d];
                    mn = sycl::fmin(mn, x);
                    mx = sycl::fmax(mx, x);
                }
                uint32_t lo[4] = {0u, 0u, 0u, 0u};
                uint32_t hi0 = 0u, hi1 = 0u;
                if (slot0 == 0u) {
                    const uint16_t z_h = f32_to_f16_bits(mn);
                    const float z = f16_bits_to_f32(z_h);
                    const uint16_t s_h = f32_to_f16_bits((mx > z) ? ((mx - z) / levels_f) : 0.0f);
                    const float s = f16_bits_to_f32(s_h);
                    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const float x = ks[(static_cast<std::size_t>(ti + j) * n_kvh + h) * hd + d];
                        const int qi = (s > 0.0f) ? sycl::clamp(static_cast<int>(sycl::rint((x - z) * inv)), 0, static_cast<int>(levels_u)) : 0;
                        pack_s(lo, hi0, hi1, j, static_cast<uint32_t>(qi));
                    }
                    zp_p[d] = z_h; sc_p[d] = s_h;
                } else {
                    lo[0] = lo_row[0]; lo[1] = lo_row[1]; lo[2] = lo_row[2]; lo[3] = lo_row[3];
                    if (bits == 5u) hi0 = hi_base[d];
                    else if (bits == 6u) { hi0 = hi_base[static_cast<std::size_t>(d) * 2u]; hi1 = hi_base[static_cast<std::size_t>(d) * 2u + 1u]; }
                    const float z_old = f16_bits_to_f32(zp_p[d]);
                    const float s_old = f16_bits_to_f32(sc_p[d]);
                    const float mx_old = z_old + levels_f * s_old;
                    const bool fits = (mn >= z_old - 0.5f * s_old && mx <= mx_old + 0.5f * s_old &&
                                       (s_old > 0.0f || (mn == z_old && mx == z_old)));
                    if (fits) {
                        const float inv = (s_old > 0.0f) ? (1.0f / s_old) : 0.0f;
                        for (uint32_t j = 0u; j < cnt; ++j) {
                            const float x = ks[(static_cast<std::size_t>(ti + j) * n_kvh + h) * hd + d];
                            const int qi = (s_old > 0.0f) ? sycl::clamp(static_cast<int>(sycl::rint((x - z_old) * inv)), 0, static_cast<int>(levels_u)) : 0;
                            pack_s(lo, hi0, hi1, slot0 + j, static_cast<uint32_t>(qi));
                        }
                    } else {
                        const float new_mn = sycl::fmin(z_old, mn);
                        const float new_mx = sycl::fmax(mx_old, mx);
                        const uint16_t z_h = f32_to_f16_bits(new_mn);
                        const float z = f16_bits_to_f32(z_h);
                        const uint16_t s_h = f32_to_f16_bits((new_mx > z) ? ((new_mx - z) / levels_f) : 0.0f);
                        const float s = f16_bits_to_f32(s_h);
                        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                        uint32_t nlo[4] = {0u, 0u, 0u, 0u};
                        uint32_t nhi0 = 0u, nhi1 = 0u;
                        for (uint32_t tp = 0u; tp < slot0; ++tp) {
                            const float xp = sycl::fma(static_cast<float>(unpack_s(lo, hi0, hi1, tp)), s_old, z_old);
                            const int qi = (s > 0.0f) ? sycl::clamp(static_cast<int>(sycl::rint((xp - z) * inv)), 0, static_cast<int>(levels_u)) : 0;
                            pack_s(nlo, nhi0, nhi1, tp, static_cast<uint32_t>(qi));
                        }
                        for (uint32_t j = 0u; j < cnt; ++j) {
                            const float x = ks[(static_cast<std::size_t>(ti + j) * n_kvh + h) * hd + d];
                            const int qi = (s > 0.0f) ? sycl::clamp(static_cast<int>(sycl::rint((x - z) * inv)), 0, static_cast<int>(levels_u)) : 0;
                            pack_s(nlo, nhi0, nhi1, slot0 + j, static_cast<uint32_t>(qi));
                        }
                        lo[0] = nlo[0]; lo[1] = nlo[1]; lo[2] = nlo[2]; lo[3] = nlo[3];
                        hi0 = nhi0; hi1 = nhi1;
                        zp_p[d] = z_h; sc_p[d] = s_h;
                    }
                }
                lo_row[0] = lo[0]; lo_row[1] = lo[1]; lo_row[2] = lo[2]; lo_row[3] = lo[3];
                if (bits == 5u) hi_base[d] = hi0;
                else if (bits == 6u) { hi_base[static_cast<std::size_t>(d) * 2u] = hi0; hi_base[static_cast<std::size_t>(d) * 2u + 1u] = hi1; }
            });

            // 2. V per-token RHT-32 + symmetric block-32 FP16 scale (1-step non-clipping LS)
            const uint32_t v_stride_w = kv_stride_words_xpu(kv_dt, hd);
            const int32_t kHalf = 1 << (bits - 1u);
            const int32_t kQMax = kHalf - 1;
            q_.parallel_for(sycl::range<1>(total_heads), [=](sycl::id<1> id) {
                const uint32_t gh = static_cast<uint32_t>(id[0]);
                const uint32_t t  = gh / n_kvh;
                const uint32_t h  = gh % n_kvh;
                const float* src  = vs + static_cast<std::size_t>(gh) * hd;
                uint32_t* dst     = vd + (static_cast<std::size_t>(dst_off + t) * n_kvh + h) * v_stride_w;
                float buf[512];
                const uint32_t cap = (hd < 512u) ? hd : 512u;
                for (uint32_t d = 0u; d < cap; ++d) buf[d] = src[d];
                if (cap >= 32u && (cap & 31u) == 0u) rht_block_xpu(buf, cap, 32u, true);

                const uint32_t n_blks = (cap + 31u) >> 5u;
                const uint32_t sc_w   = ((n_blks * 2u) + 3u) >> 2u;
                const uint32_t lo_w   = (((cap + 1u) >> 1u) + 3u) >> 2u;
                uint16_t sc_h[16];
                float inv_s[16];
                for (uint32_t b = 0u; b < n_blks; ++b) {
                    const uint32_t d0 = b << 5u;
                    const uint32_t d1 = (d0 + 32u < cap) ? (d0 + 32u) : cap;
                    float amax = 0.0f;
                    for (uint32_t d = d0; d < d1; ++d) amax = sycl::fmax(amax, sycl::fabs(buf[d]));
                    uint16_t sh = f32_to_f16_bits(amax / static_cast<float>(kQMax));
                    float sc = f16_bits_to_f32(sh);
                    if (sc > 0.0f) {
                        const float inv0 = 1.0f / sc;
                        float qq = 0.0f, xq = 0.0f;
                        for (uint32_t d = d0; d < d1; ++d) {
                            const float qf = static_cast<float>(sycl::clamp(static_cast<int>(sycl::rint(buf[d] * inv0)), -kQMax, kQMax));
                            qq = sycl::fma(qf, qf, qq);
                            xq = sycl::fma(buf[d], qf, xq);
                        }
                        if (qq > 0.0f && xq > 0.0f) {
                            const uint16_t lsh = f32_to_f16_bits(xq / qq);
                            const float scls = f16_bits_to_f32(lsh);
                            if (scls > 0.0f && lsh != sh && amax <= (static_cast<float>(kQMax) + 0.5f) * scls) {
                                const float invls = 1.0f / scls;
                                float e0 = 0.0f, e1 = 0.0f;
                                for (uint32_t d = d0; d < d1; ++d) {
                                    const float d0e = buf[d] - sc * static_cast<float>(sycl::clamp(static_cast<int>(sycl::rint(buf[d] * inv0)), -kQMax, kQMax));
                                    const float d1e = buf[d] - scls * static_cast<float>(sycl::clamp(static_cast<int>(sycl::rint(buf[d] * invls)), -kQMax, kQMax));
                                    e0 = sycl::fma(d0e, d0e, e0);
                                    e1 = sycl::fma(d1e, d1e, e1);
                                }
                                if (e1 < e0) { sh = lsh; sc = scls; }
                            }
                        }
                    }
                    sc_h[b] = sh;
                    inv_s[b] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                }
                for (uint32_t w = 0u; w < sc_w; ++w) {
                    const uint32_t b0 = w << 1u;
                    dst[w] = static_cast<uint32_t>(sc_h[b0]) | ((b0 + 1u < n_blks) ? (static_cast<uint32_t>(sc_h[b0 + 1u]) << 16u) : 0u);
                }
                auto q_u = [&](uint32_t d) -> uint32_t {
                    if (d >= cap) return 0u;
                    const float inv = inv_s[d >> 5u];
                    const int qi = (inv > 0.0f) ? sycl::clamp(static_cast<int>(sycl::rint(buf[d] * inv)), -kQMax, kQMax) : 0;
                    return static_cast<uint32_t>(qi + kHalf);
                };
                for (uint32_t w = 0u; w < lo_w; ++w) {
                    uint32_t pk = 0u;
                    const uint32_t d0 = w << 3u;
                    for (uint32_t i = 0u; i < 8u; ++i) pk |= (q_u(d0 + i) & 0x0Fu) << (i * 4u);
                    dst[sc_w + w] = pk;
                }
                if (bits == 5u) {
                    const uint32_t hi1_w = (((cap + 7u) >> 3u) + 3u) >> 2u;
                    for (uint32_t w = 0u; w < hi1_w; ++w) {
                        uint32_t pk = 0u;
                        const uint32_t d0 = w << 5u;
                        for (uint32_t i = 0u; i < 32u; ++i) pk |= ((q_u(d0 + i) >> 4u) & 1u) << i;
                        dst[sc_w + lo_w + w] = pk;
                    }
                } else if (bits == 6u) {
                    const uint32_t hi2_w = (((cap + 3u) >> 2u) + 3u) >> 2u;
                    for (uint32_t w = 0u; w < hi2_w; ++w) {
                        uint32_t pk = 0u;
                        const uint32_t d0 = w << 4u;
                        for (uint32_t i = 0u; i < 16u; ++i) pk |= ((q_u(d0 + i) >> 4u) & 3u) << (i * 2u);
                        dst[sc_w + lo_w + w] = pk;
                    }
                }
            });
            return Status::ok();
        }

        q_.parallel_for(sycl::range<2>(total_heads, 2), [=](sycl::id<2> id) {
            const uint32_t gh = static_cast<uint32_t>(id[0]);
            const uint32_t is_v = static_cast<uint32_t>(id[1]);
            const bool use_x05 = (kv_dt == 5u) || ((kv_dt == 9u || kv_dt == 10u) && is_v != 0u);
            const uint32_t eff_dt = is_v ? kv_v_dt_xpu(kv_dt) : kv_k_dt_xpu(kv_dt);
            const uint32_t stride_w = kv_stride_words_xpu(eff_dt, hd);
            const uint32_t t = gh / n_kvh;
            const uint32_t h = gh % n_kvh;
            const float* src = (is_v ? vs : ks) + static_cast<std::size_t>(gh) * hd;
            uint32_t* dst = (is_v ? vd : kd) + (static_cast<std::size_t>(dst_off + t) * n_kvh + h) * stride_w;

            if (eff_dt == 0u) {
                for (uint32_t d = 0; d < hd; ++d) {
                    uint32_t u = 0;
                    std::memcpy(&u, &src[d], sizeof(u));
                    dst[d] = u;
                }
                return;
            }
            if (eff_dt == 1u) {
                const uint32_t nw = (hd + 1u) >> 1;
                for (uint32_t w = 0; w < nw; ++w) {
                    const uint32_t d0 = w << 1;
                    const uint16_t h0 = f32_to_f16_bits(src[d0]);
                    const uint16_t h1 = (d0 + 1u < hd) ? f32_to_f16_bits(src[d0 + 1u]) : 0u;
                    dst[w] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                }
                return;
            }

            float buf[512];
            const uint32_t cap = hd < 512u ? hd : 512u;
            for (uint32_t d = 0; d < cap; ++d) buf[d] = src[d];
            if (eff_dt == 3u || eff_dt == 4u) {
                fwht_rotate_xpu(buf, cap);
            }
            const uint32_t rht_blk = is_v ? kv_v_rht_block_xpu(kv_dt) : kv_k_rht_block_xpu(kv_dt);
            if (rht_blk > 0u && cap >= rht_blk && (cap % rht_blk) == 0u) {
                rht_block_xpu(buf, cap, rht_blk, true);
            }

            float amax = 0.0f;
            for (uint32_t d = 0; d < cap; ++d) amax = sycl::fmax(amax, sycl::fabs(buf[d]));

            if (eff_dt == 17u || eff_dt == 18u) {
                const bool is5      = (eff_dt == 17u);
                const int32_t kHalf = is5 ? 16 : 32;
                const float f_lvl   = is5 ? 32.0f : 64.0f;
                const float inv_l   = is5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
                const uint32_t n_blks = (cap + 15u) >> 4u;
                const uint32_t sc_w   = (n_blks + 3u) >> 2u;
                const uint32_t lo_w   = (((cap + 1u) >> 1u) + 3u) >> 2u;
                const uint32_t hi_w   = is5 ? ((((cap + 7u) >> 3u) + 3u) >> 2u)
                                            : ((((cap + 3u) >> 2u) + 3u) >> 2u);
                float sc_f[32], zf_f[32];
                float gs_max = 0.0f, gz_max = 0.0f;
                for (uint32_t b = 0u; b < n_blks; ++b) {
                    const uint32_t d0 = b << 4u;
                    const uint32_t d1 = (d0 + 16u < cap) ? (d0 + 16u) : cap;
                    const uint32_t blen = d1 - d0;
                    float vmin = buf[d0], vmax = buf[d0], x_sum = 0.0f;
                    for (uint32_t i = 0u; i < blen; ++i) {
                        const float v = buf[d0 + i];
                        if (v < vmin) vmin = v;
                        if (v > vmax) vmax = v;
                        x_sum += v;
                    }
                    const float x_mean = x_sum / static_cast<float>(blen);
                    float sc = 0.0f;
                    float zf = 0.5f * (vmin + vmax);
                    if (vmax > vmin) {
                        sc = (vmax - vmin) * inv_l;
                        for (int it = 0; it < 4; ++it) {
                            float inv = (sc > 1.0e-30f) ? (1.0f / sc) : 0.0f; if (inv > 0.0f) inv = sycl::fma(sycl::fma(-sc, inv, 1.0f), inv, inv);
                            float q_sum = 0.0f, qq_sum = 0.0f, xq_sum = 0.0f;
                            for (uint32_t i = 0u; i < blen; ++i) {
                                int32_t qi = static_cast<int32_t>(sycl::floor((buf[d0 + i] - zf) * inv));
                                if (qi < -kHalf) qi = -kHalf;
                                if (qi > kHalf - 1) qi = kHalf - 1;
                                const float fq = static_cast<float>(qi) + 0.5f;
                                q_sum += fq;
                                qq_sum += fq * fq;
                                xq_sum += buf[d0 + i] * fq;
                            }
                            const float q_mean = q_sum / static_cast<float>(blen);
                            const float var_q = qq_sum - q_sum * q_mean;
                            if (var_q > 1.0e-6f) {
                                float inv_vq = 1.0f / var_q; inv_vq = sycl::fma(sycl::fma(-var_q, inv_vq, 1.0f), inv_vq, inv_vq); const float sc_new = (xq_sum - x_sum * q_mean) * inv_vq;
                                if (sc_new > 1.0e-30f) {
                                    sc = sc_new;
                                    zf = x_mean - sc * q_mean;
                                }
                            }
                        }
                    }
                    sc_f[b] = sc;
                    zf_f[b] = zf;
                    gs_max = sycl::fmax(gs_max, sc);
                    gz_max = sycl::fmax(gz_max, sycl::fabs(zf));
                }
                const uint16_t gs_h = f32_to_f16_bits(gs_max * f_lvl);
                const uint16_t gz_h = f32_to_f16_bits(gz_max);
                dst[0] = static_cast<uint32_t>(gs_h) | (static_cast<uint32_t>(gz_h) << 16u);
                const float gs_f = f16_bits_to_f32(gs_h) * inv_l;
                const float gz_f = f16_bits_to_f32(gz_h);
                const float inv_gs = (gs_f > 0.0f) ? (255.0f / gs_f) : 0.0f;
                const float inv_gz = (gz_f > 0.0f) ? (127.0f / gz_f) : 0.0f;
                uint8_t su_a[32];
                int8_t  zi_a[32];
                uint16_t hi16_a[32];
                const uint32_t lo_off = 1u + 2u * sc_w;
                for (uint32_t b = 0u; b < n_blks; ++b) {
                    const uint32_t d0 = b << 4u;
                    const uint32_t d1 = (d0 + 16u < cap) ? (d0 + 16u) : cap;
                    const uint32_t blen = d1 - d0;
                    int32_t su_i = (gs_f > 0.0f) ? static_cast<int32_t>(sycl::rint(sc_f[b] * inv_gs)) : 0;
                    if (su_i < 0) su_i = 0;
                    if (su_i > 255) su_i = 255;
                    const float sc_q = gs_f * (static_cast<float>(su_i) * (1.0f / 255.0f));
                    float inv_q = (sc_q > 1.0e-30f) ? (1.0f / sc_q) : 0.0f; if (inv_q > 0.0f) inv_q = sycl::fma(sycl::fma(-sc_q, inv_q, 1.0f), inv_q, inv_q);
                    float zf_adj = zf_f[b];
                    if (sc_q > 1.0e-30f && gz_f > 0.0f) {
                        float x_sum_r = 0.0f, q_sum_r = 0.0f;
                        for (uint32_t i = 0u; i < blen; ++i) {
                            const float xv = buf[d0 + i];
                            int32_t qi = static_cast<int32_t>(sycl::floor((xv - zf_adj) * inv_q));
                            if (qi < -kHalf) qi = -kHalf;
                            if (qi > kHalf - 1) qi = kHalf - 1;
                            x_sum_r += xv;
                            q_sum_r += static_cast<float>(qi) + 0.5f;
                        }
                        zf_adj = (x_sum_r - sc_q * q_sum_r) / static_cast<float>(blen);
                    }
                    int32_t zi_i = (gz_f > 0.0f) ? static_cast<int32_t>(sycl::rint(zf_adj * inv_gz)) : 0;
                    if (zi_i < -127) zi_i = -127;
                    if (zi_i > 127) zi_i = 127;
                    su_a[b] = static_cast<uint8_t>(su_i);
                    zi_a[b] = static_cast<int8_t>(zi_i);
                    const float zf_q = gz_f * (static_cast<float>(zi_i) * (1.0f / 127.0f));
                    uint32_t lo_a = 0u, lo_b = 0u, hi_v = 0u;
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        uint32_t u = 0u;
                        if (i < blen) {
                            int32_t qi = (sc_q > 1.0e-30f) ? static_cast<int32_t>(sycl::floor((buf[d0 + i] - zf_q) * inv_q)) : 0;
                            if (qi < -kHalf) qi = -kHalf;
                            if (qi > kHalf - 1) qi = kHalf - 1;
                            u = static_cast<uint32_t>(qi + kHalf);
                        }
                        if (i < 8u) lo_a |= (u & 0x0Fu) << (i * 4u);
                        else        lo_b |= (u & 0x0Fu) << ((i - 8u) * 4u);
                        if (is5) hi_v |= ((u >> 4u) & 0x01u) << i;
                        else     hi_v |= ((u >> 4u) & 0x03u) << (i * 2u);
                    }
                    dst[lo_off + b * 2u] = lo_a;
                    if (b * 2u + 1u < lo_w) dst[lo_off + b * 2u + 1u] = lo_b;
                    if (!is5) dst[lo_off + lo_w + b] = hi_v;
                    else      hi16_a[b] = static_cast<uint16_t>(hi_v);
                }
                for (uint32_t w = 0u; w < sc_w; ++w) {
                    uint32_t pk0 = 0u, pk1 = 0u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t b = w * 4u + k;
                        if (b < n_blks) {
                            pk0 |= static_cast<uint32_t>(su_a[b]) << (k * 8u);
                            pk1 |= static_cast<uint32_t>(static_cast<uint8_t>(zi_a[b])) << (k * 8u);
                        }
                    }
                    dst[1u + w]        = pk0;
                    dst[1u + sc_w + w] = pk1;
                }
                if (is5) {
                    for (uint32_t w = 0u; w < hi_w; ++w) {
                        const uint32_t b0 = w * 2u;
                        const uint32_t v0 = (b0 < n_blks) ? static_cast<uint32_t>(hi16_a[b0]) : 0u;
                        const uint32_t v1 = (b0 + 1u < n_blks) ? static_cast<uint32_t>(hi16_a[b0 + 1u]) : 0u;
                        dst[lo_off + lo_w + w] = v0 | (v1 << 16u);
                    }
                }
                return;
            }
            if (eff_dt == 15u) {
                const uint32_t n_blks = (cap + 15u) >> 4u;
                const uint32_t sc_w   = (n_blks + 3u) >> 2u;
                const uint32_t dat_w  = (((cap + 1u) >> 1u) + 3u) >> 2u;
                const uint32_t tot_w  = 1u + 2u * sc_w + dat_w;
                if (!(amax > 0.0f)) {
                    for (uint32_t w = 0u; w < tot_w; ++w) dst[w] = 0u;
                    return;
                }
                const float g = amax / (448.0f * 7.0f);
                const float inv_g = 1.0f / g;
                const float inv_7g = inv_g * (1.0f / 7.0f);
                uint32_t gu = 0u;
                std::memcpy(&gu, &g, sizeof(gu));
                dst[0] = gu;
                uint8_t fp8_s[32];
                uint8_t fp8_z[32];
                for (uint32_t b = 0u; b < n_blks; ++b) {
                    const uint32_t d0 = b << 4u;
                    const uint32_t d1 = (d0 + 16u < cap) ? (d0 + 16u) : cap;
                    const uint32_t blen = d1 - d0;
                    float vmin = buf[d0], vmax = buf[d0], x_sum = 0.0f;
                    for (uint32_t i = 0u; i < blen; ++i) {
                        const float v = buf[d0 + i];
                        if (v < vmin) vmin = v;
                        if (v > vmax) vmax = v;
                        x_sum += v;
                    }
                    const float x_mean = x_sum / static_cast<float>(blen);
                    const float mid = 0.5f * (vmin + vmax);
                    uint32_t best_sc = 0u, best_zc = 0u, bp_lo = 0u, bp_hi = 0u;
                    if (!(vmax > vmin)) {
                        best_sc = 0u;
                        best_zc = xpu_f32_to_fp8_e4m3_signed(mid * inv_7g);
                    } else {
                        const float z_inits[3] = { 0.0f, mid, x_mean };
                        float best_err = 3.402823466e+38f;
                        best_sc = 1u; best_zc = 0u;
                        for (int zi = 0; zi < 3; ++zi) {
                            const uint32_t zc0 = (zi == 0) ? 0u : xpu_f32_to_fp8_e4m3_signed(z_inits[zi] * inv_7g);
                            const float zf0 = (zi == 0) ? 0.0f : (g * 7.0f * xpu_fp8_e4m3_signed_to_f32(zc0));
                            float bmax = 0.0f;
                            for (uint32_t i = 0u; i < blen; ++i) bmax = sycl::fmax(bmax, sycl::fabs(buf[d0 + i] - zf0));
                            if (!(bmax > 0.0f)) continue;
                            const int base = static_cast<int>(xpu_f32_to_fp8_e4m3_pos((bmax * inv_g) / 7.0f));
                            for (int dd = -1; dd <= 2; ++dd) {
                                const int c_raw = base + dd;
                                const uint32_t ci = static_cast<uint32_t>(c_raw < 1 ? 1 : (c_raw > 0x7E ? 0x7E : c_raw));
                                const float sc = g * xpu_fp8_e4m3_pos_to_f32(ci);
                                const float inv = 1.0f / sc;
                                uint32_t p_lo = 0u, p_hi = 0u;
                                float q_sum = 0.0f, qq_sum = 0.0f, xq_sum = 0.0f, loss = 0.0f, e_sum = 0.0f, eq_sum = 0.0f;
                                for (uint32_t i = 0u; i < blen; ++i) {
                                    const float x = buf[d0 + i];
                                    float r = sycl::rint((x - zf0) * inv);
                                    if (r > 7.0f) r = 7.0f; else if (r < -7.0f) r = -7.0f;
                                    const int32_t q = static_cast<int32_t>(r);
                                    const uint32_t nb = (q < 0) ? (8u | static_cast<uint32_t>(-q)) : (static_cast<uint32_t>(q) & 7u);
                                    if (i < 8u) p_lo |= (nb << (i * 4u));
                                    else        p_hi |= (nb << ((i - 8u) * 4u));
                                    const float fq = static_cast<float>(q);
                                    q_sum += fq;
                                    qq_sum = sycl::fma(fq, fq, qq_sum);
                                    xq_sum = sycl::fma(x, fq, xq_sum);
                                    const float e = x - sycl::fma(sc, fq, zf0);
                                    loss = sycl::fma(e, e, loss);
                                    e_sum += e;
                                    eq_sum = sycl::fma(e, fq, eq_sum);
                                }
                                if (loss < best_err) {
                                    best_err = loss; best_sc = ci; best_zc = zc0;
                                    bp_lo = p_lo; bp_hi = p_hi;
                                }
                                const float f_blen = static_cast<float>(blen);
                                const float q_mean = q_sum / f_blen;
                                const float var_q = qq_sum - q_sum * q_mean;
                                if (var_q > 1.0e-6f) {
                                    const float sc_star = (xq_sum - x_sum * q_mean) / var_q;
                                    if (sc_star > 0.0f) {
                                        const int ls_raw = static_cast<int>(xpu_f32_to_fp8_e4m3_pos(sc_star * inv_g));
                                        const uint32_t ls_sc = static_cast<uint32_t>(ls_raw < 1 ? 1 : (ls_raw > 0x7E ? 0x7E : ls_raw));
                                        const float lsc = g * xpu_fp8_e4m3_pos_to_f32(ls_sc);
                                        const float z_star = x_mean - lsc * q_mean;
                                        const uint32_t ls_zc = xpu_f32_to_fp8_e4m3_signed(z_star * inv_7g);
                                        const float lzf = g * 7.0f * xpu_fp8_e4m3_signed_to_f32(ls_zc);
                                        const float ds = lsc - sc;
                                        const float dz = lzf - zf0;
                                        const float err_ls = loss +
                                            ds * sycl::fma(ds, qq_sum, 2.0f * sycl::fma(dz, q_sum, -eq_sum)) +
                                            dz * sycl::fma(f_blen, dz, -2.0f * e_sum);
                                        if (err_ls < best_err) {
                                            best_err = err_ls; best_sc = ls_sc; best_zc = ls_zc;
                                            bp_lo = p_lo; bp_hi = p_hi;
                                        }
                                    }
                                }
                            }
                        }
                        // Post-winner coordinate-descent + 3x3 FP8 (sc, zc) neighbor polish
                        const uint32_t w_sc = best_sc;
                        const uint32_t w_zc = best_zc;
                        const uint32_t zs = w_zc & 0x80u;
                        const int zm0 = static_cast<int>(w_zc & 0x7Fu);
                        const float inv_blen = 1.0f / static_cast<float>(blen);
                        const int kDs[8] = {-1, -1, -1,  0,  0,  1,  1,  1};
                        const int kDz[8] = {-1,  0,  1, -1,  1, -1,  0,  1};
                        for (uint32_t nb = 0u; nb < 9u; ++nb) {
                            uint32_t ci = w_sc;
                            uint32_t zc = w_zc;
                            if (nb > 0u) {
                                const int c_raw = static_cast<int>(w_sc) + kDs[nb - 1u];
                                ci = static_cast<uint32_t>(c_raw < 1 ? 1 : (c_raw > 0x7E ? 0x7E : c_raw));
                                const int zm = zm0 + kDz[nb - 1u];
                                if (zm < 0 || zm > 0x7E) continue;
                                zc = zs | static_cast<uint32_t>(zm);
                            }
                            const float sc = g * xpu_fp8_e4m3_pos_to_f32(ci);
                            const float zf = g * 7.0f * xpu_fp8_e4m3_signed_to_f32(zc);
                            const float inv = 1.0f / sc;
                            uint32_t p_lo = 0u, p_hi = 0u;
                            float q_sum = 0.0f, qq_sum = 0.0f, xq_sum = 0.0f, err = 0.0f;
                            for (uint32_t i = 0u; i < blen; ++i) {
                                const float x = buf[d0 + i];
                                float r = sycl::rint((x - zf) * inv);
                                if (r > 7.0f) r = 7.0f; else if (r < -7.0f) r = -7.0f;
                                const int32_t q = static_cast<int32_t>(r);
                                const uint32_t nib = (q < 0) ? (8u | static_cast<uint32_t>(-q)) : (static_cast<uint32_t>(q) & 7u);
                                if (i < 8u) p_lo |= (nib << (i * 4u));
                                else        p_hi |= (nib << ((i - 8u) * 4u));
                                const float fq = static_cast<float>(q);
                                q_sum += fq; qq_sum = sycl::fma(fq, fq, qq_sum); xq_sum = sycl::fma(x, fq, xq_sum);
                                const float e = x - sycl::fma(sc, fq, zf);
                                err = sycl::fma(e, e, err);
                            }
                            if (err < best_err) {
                                best_err = err; best_sc = ci; best_zc = zc;
                                bp_lo = p_lo; bp_hi = p_hi;
                            }
                            if (nb == 0u) {
                                const float q_mean = q_sum * inv_blen;
                                const float var_q = qq_sum - q_sum * q_mean;
                                if (var_q > 1.0e-6f) {
                                    const float sc_star = (xq_sum - x_sum * q_mean) / var_q;
                                    if (sc_star > 0.0f) {
                                        const int ls_raw = static_cast<int>(xpu_f32_to_fp8_e4m3_pos(sc_star * inv_g));
                                        const uint32_t ls_sc = static_cast<uint32_t>(ls_raw < 1 ? 1 : (ls_raw > 0x7E ? 0x7E : ls_raw));
                                        const float lsc = g * xpu_fp8_e4m3_pos_to_f32(ls_sc);
                                        const uint32_t ls_zc = xpu_f32_to_fp8_e4m3_signed((x_mean - lsc * q_mean) * inv_7g);
                                        const float lzf = g * 7.0f * xpu_fp8_e4m3_signed_to_f32(ls_zc);
                                        const float linv = 1.0f / lsc;
                                        uint32_t q2_lo = 0u, q2_hi = 0u;
                                        float err2 = 0.0f;
                                        for (uint32_t i = 0u; i < blen; ++i) {
                                            const float x = buf[d0 + i];
                                            float r = sycl::rint((x - lzf) * linv);
                                            if (r > 7.0f) r = 7.0f; else if (r < -7.0f) r = -7.0f;
                                            const int32_t q = static_cast<int32_t>(r);
                                            const uint32_t nib = (q < 0) ? (8u | static_cast<uint32_t>(-q)) : (static_cast<uint32_t>(q) & 7u);
                                            if (i < 8u) q2_lo |= (nib << (i * 4u));
                                            else        q2_hi |= (nib << ((i - 8u) * 4u));
                                            const float e = x - sycl::fma(lsc, static_cast<float>(q), lzf);
                                            err2 = sycl::fma(e, e, err2);
                                        }
                                        if (err2 < best_err) {
                                            best_err = err2; best_sc = ls_sc; best_zc = ls_zc;
                                            bp_lo = q2_lo; bp_hi = q2_hi;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    fp8_s[b] = static_cast<uint8_t>(best_sc);
                    fp8_z[b] = static_cast<uint8_t>(best_zc);
                    const uint32_t p_off = 1u + 2u * sc_w;
                    dst[p_off + b * 2u] = bp_lo;
                    if (b * 2u + 1u < dat_w) dst[p_off + b * 2u + 1u] = bp_hi;
                }
                for (uint32_t w = 0u; w < sc_w; ++w) {
                    uint32_t sw = 0u, zw = 0u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t b = w * 4u + k;
                        if (b < n_blks) {
                            sw |= static_cast<uint32_t>(fp8_s[b]) << (k * 8u);
                            zw |= static_cast<uint32_t>(fp8_z[b]) << (k * 8u);
                        }
                    }
                    dst[1u + w]        = sw;
                    dst[1u + sc_w + w] = zw;
                }
                return;
            }
            if (eff_dt == 11u) {
                const uint32_t n_blks = (cap + 15u) >> 4u;
                const uint32_t sc_w   = (n_blks + 3u) >> 2u;
                const uint32_t dat_w  = (((cap + 1u) >> 1u) + 3u) >> 2u;
                const uint32_t tot_w  = 1u + sc_w + 2u * dat_w;
                if (!(amax > 0.0f)) {
                    for (uint32_t w = 0u; w < tot_w; ++w) dst[w] = 0u;
                    return;
                }
                const float g = amax / (448.0f * (112.0f / 15.0f));
                const float inv_g = 1.0f / g;
                uint32_t gu = 0u;
                std::memcpy(&gu, &g, sizeof(gu));
                dst[0] = gu;
                uint8_t fp8_s[32];
                for (uint32_t b = 0u; b < n_blks; ++b) {
                    const uint32_t d0 = b << 4u;
                    const uint32_t d1 = (d0 + 16u < cap) ? (d0 + 16u) : cap;
                    const uint32_t blen = d1 - d0;
                    float bmax = 0.0f;
                    for (uint32_t i = 0u; i < blen; ++i) bmax = sycl::fmax(bmax, sycl::fabs(buf[d0 + i]));
                    uint32_t best_sc = 0u, bp0_lo = 0u, bp0_hi = 0u, bp1_lo = 0u, bp1_hi = 0u;
                    if (bmax > 0.0f) {
                        const int base = static_cast<int>(xpu_f32_to_fp8_e4m3_pos((bmax * inv_g) / (112.0f / 15.0f)));
                        float best_err = 3.402823466e+38f;
                        best_sc = static_cast<uint32_t>(base < 1 ? 1 : (base > 0x7E ? 0x7E : base));
                        for (int dd = 0; dd <= 3; ++dd) {
                            const int c_raw = base + dd;
                            const uint32_t ci = static_cast<uint32_t>(c_raw < 1 ? 1 : (c_raw > 0x7E ? 0x7E : c_raw));
                            const float sc = g * xpu_fp8_e4m3_pos_to_f32(ci);
                            const float inv = 1.0f / sc;
                            uint32_t p0_lo = 0u, p0_hi = 0u, p1_lo = 0u, p1_hi = 0u;
                            float loss = 0.0f, num = 0.0f, den = 0.0f;
                            for (uint32_t i = 0u; i < blen; ++i) {
                                const float x = buf[d0 + i];
                                const float u = x * inv;
                                float r0 = sycl::rint(u);
                                if (r0 > 7.0f) r0 = 7.0f; else if (r0 < -7.0f) r0 = -7.0f;
                                const int32_t q0 = static_cast<int32_t>(r0);
                                float r1 = sycl::rint((u - static_cast<float>(q0)) * 15.0f);
                                if (r1 > 7.0f) r1 = 7.0f; else if (r1 < -7.0f) r1 = -7.0f;
                                const int32_t q1 = static_cast<int32_t>(r1);
                                const uint32_t n0 = (q0 < 0) ? (8u | static_cast<uint32_t>(-q0)) : (static_cast<uint32_t>(q0) & 7u);
                                const uint32_t n1 = (q1 < 0) ? (8u | static_cast<uint32_t>(-q1)) : (static_cast<uint32_t>(q1) & 7u);
                                if (i < 8u) { p0_lo |= (n0 << (i * 4u)); p1_lo |= (n1 << (i * 4u)); }
                                else        { p0_hi |= (n0 << ((i - 8u) * 4u)); p1_hi |= (n1 << ((i - 8u) * 4u)); }
                                const float qt = static_cast<float>(q0) + (1.0f / 15.0f) * static_cast<float>(q1);
                                const float e = x - sc * qt;
                                loss += e * e; num += x * qt; den += qt * qt;
                            }
                            if (!(den > 0.0f)) continue;
                            if (loss < best_err) {
                                best_err = loss; best_sc = ci;
                                bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = p1_lo; bp1_hi = p1_hi;
                            }
                            if (num > 0.0f) {
                                const uint32_t ls = xpu_f32_to_fp8_e4m3_pos((num / den) * inv_g);
                                if (ls > 0u && ls != ci) {
                                    const float lsc = g * xpu_fp8_e4m3_pos_to_f32(ls);
                                    const float de = lsc - sc;
                                    const float err_ls = loss + de * (de * den + 2.0f * (sc * den - num));
                                    if (err_ls < best_err) {
                                        best_err = err_ls; best_sc = ls;
                                        bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = p1_lo; bp1_hi = p1_hi;
                                    }
                                }
                            }
                        }
                    }
                    fp8_s[b] = static_cast<uint8_t>(best_sc);
                    const uint32_t w0 = b << 1u;
                    if (w0 < dat_w)      { dst[1u + sc_w + w0] = bp0_lo; dst[1u + sc_w + dat_w + w0] = bp1_lo; }
                    if (w0 + 1u < dat_w) { dst[1u + sc_w + w0 + 1u] = bp0_hi; dst[1u + sc_w + dat_w + w0 + 1u] = bp1_hi; }
                }
                for (uint32_t w = 0u; w < sc_w; ++w) {
                    uint32_t pk = 0u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t b = (w << 2u) + k;
                        if (b < n_blks) pk |= static_cast<uint32_t>(fp8_s[b]) << (k * 8u);
                    }
                    dst[1u + w] = pk;
                }
                return;
            }
            if (eff_dt == 13u) {
                const uint32_t n_blks = (cap + 15u) >> 4u;
                const uint32_t sc_w   = (n_blks + 3u) >> 2u;
                const uint32_t dat_w  = (((cap + 1u) >> 1u) + 3u) >> 2u;
                const uint32_t tot_w  = 1u + 2u * sc_w + 2u * dat_w;
                if (!(amax > 0.0f)) {
                    for (uint32_t w = 0u; w < tot_w; ++w) dst[w] = 0u;
                    return;
                }
                const float g = amax / (448.0f * 7.0f);
                const float inv_g = 1.0f / g;
                uint32_t gu = 0u;
                std::memcpy(&gu, &g, sizeof(gu));
                dst[0] = gu;
                uint8_t fp8_s0[32], fp8_s1[32];
                const int kD0[4] = {-1, 0, 1, 2};
                const int kD1[2] = {0, 2};
                for (uint32_t b = 0u; b < n_blks; ++b) {
                    const uint32_t d0 = b << 4u;
                    const uint32_t d1 = (d0 + 16u < cap) ? (d0 + 16u) : cap;
                    const uint32_t blen = d1 - d0;
                    float bmax = 0.0f;
                    for (uint32_t i = 0u; i < blen; ++i) bmax = sycl::fmax(bmax, sycl::fabs(buf[d0 + i]));
                    uint32_t best_s0 = 0u, best_s1 = 0u, bp0_lo = 0u, bp0_hi = 0u, bp1_lo = 0u, bp1_hi = 0u;
                    if (bmax > 0.0f) {
                        const int base0 = static_cast<int>(xpu_f32_to_fp8_e4m3_pos((bmax * inv_g) / 7.0f));
                        float best_err = 3.402823466e+38f;
                        best_s0 = static_cast<uint32_t>(base0 < 1 ? 1 : (base0 > 0x7E ? 0x7E : base0));
                        for (int k0 = 0; k0 < 4; ++k0) {
                            const int c0_r = base0 + kD0[k0];
                            const uint32_t ci0 = static_cast<uint32_t>(c0_r < 1 ? 1 : (c0_r > 0x7E ? 0x7E : c0_r));
                            const float sc0 = g * xpu_fp8_e4m3_pos_to_f32(ci0);
                            const float inv0 = 1.0f / sc0;
                            uint32_t p0_lo = 0u, p0_hi = 0u;
                            float r1[16], r1_max = 0.0f;
                            for (uint32_t i = 0u; i < blen; ++i) {
                                float r0 = sycl::rint(buf[d0 + i] * inv0);
                                if (r0 > 7.0f) r0 = 7.0f; else if (r0 < -7.0f) r0 = -7.0f;
                                const int32_t q0 = static_cast<int32_t>(r0);
                                const uint32_t n0 = (q0 < 0) ? (8u | static_cast<uint32_t>(-q0)) : (static_cast<uint32_t>(q0) & 7u);
                                if (i < 8u) p0_lo |= (n0 << (i * 4u));
                                else        p0_hi |= (n0 << ((i - 8u) * 4u));
                                r1[i] = buf[d0 + i] - static_cast<float>(q0) * sc0;
                                r1_max = sycl::fmax(r1_max, sycl::fabs(r1[i]));
                            }
                            if (!(r1_max > 0.0f)) {
                                best_err = 0.0f; best_s0 = ci0; best_s1 = 0u;
                                bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = 0u; bp1_hi = 0u;
                                break;
                            }
                            const int base1 = static_cast<int>(xpu_f32_to_fp8_e4m3_pos((r1_max * 16.0f * inv_g) / 7.0f));
                            for (int k1 = 0; k1 < 2; ++k1) {
                                const int c1_r = base1 + kD1[k1];
                                const uint32_t ci1 = static_cast<uint32_t>(c1_r < 1 ? 1 : (c1_r > 0x7E ? 0x7E : c1_r));
                                const float sc1 = g * xpu_fp8_e4m3_pos_to_f32(ci1) * 0.0625f;
                                const float inv1 = 1.0f / sc1;
                                uint32_t p1_lo = 0u, p1_hi = 0u;
                                float loss = 0.0f, num = 0.0f, den = 0.0f;
                                for (uint32_t i = 0u; i < blen; ++i) {
                                    float rr = sycl::rint(r1[i] * inv1);
                                    if (rr > 7.0f) rr = 7.0f; else if (rr < -7.0f) rr = -7.0f;
                                    const int32_t q1 = static_cast<int32_t>(rr);
                                    const uint32_t n1 = (q1 < 0) ? (8u | static_cast<uint32_t>(-q1)) : (static_cast<uint32_t>(q1) & 7u);
                                    if (i < 8u) p1_lo |= (n1 << (i * 4u));
                                    else        p1_hi |= (n1 << ((i - 8u) * 4u));
                                    const float fq1 = static_cast<float>(q1);
                                    const float e = r1[i] - sc1 * fq1;
                                    loss += e * e; num += r1[i] * fq1; den += fq1 * fq1;
                                }
                                if (!(den > 0.0f)) continue;
                                if (loss < best_err) {
                                    best_err = loss; best_s0 = ci0; best_s1 = ci1;
                                    bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = p1_lo; bp1_hi = p1_hi;
                                }
                                if (num > 0.0f) {
                                    const uint32_t ls1 = xpu_f32_to_fp8_e4m3_pos((num / den) * 16.0f * inv_g);
                                    if (ls1 > 0u && ls1 != ci1) {
                                        const float lsc1 = g * xpu_fp8_e4m3_pos_to_f32(ls1) * 0.0625f;
                                        const float de = lsc1 - sc1;
                                        const float err_ls = loss + de * (de * den + 2.0f * (sc1 * den - num));
                                        if (err_ls < best_err) {
                                            best_err = err_ls; best_s0 = ci0; best_s1 = ls1;
                                            bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = p1_lo; bp1_hi = p1_hi;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    fp8_s0[b] = static_cast<uint8_t>(best_s0);
                    fp8_s1[b] = static_cast<uint8_t>(best_s1);
                    const uint32_t w0 = b << 1u;
                    const uint32_t p0_base = 1u + 2u * sc_w;
                    if (w0 < dat_w)      { dst[p0_base + w0] = bp0_lo; dst[p0_base + dat_w + w0] = bp1_lo; }
                    if (w0 + 1u < dat_w) { dst[p0_base + w0 + 1u] = bp0_hi; dst[p0_base + dat_w + w0 + 1u] = bp1_hi; }
                }
                for (uint32_t w = 0u; w < sc_w; ++w) {
                    uint32_t pk0 = 0u, pk1 = 0u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t b = (w << 2u) + k;
                        if (b < n_blks) {
                            pk0 |= static_cast<uint32_t>(fp8_s0[b]) << (k * 8u);
                            pk1 |= static_cast<uint32_t>(fp8_s1[b]) << (k * 8u);
                        }
                    }
                    dst[1u + w] = pk0;
                    dst[1u + sc_w + w] = pk1;
                }
                return;
            }
            if (eff_dt == 9u) {
                // Planar FP16-per-32 Q8_0 key layout
                const uint32_t n_blks = (cap + 31u) >> 5u;
                const uint32_t sc_w   = ((n_blks * 2u) + 3u) >> 2u;
                uint16_t f16_s[16];
                for (uint32_t b = 0u; b < n_blks; ++b) {
                    const uint32_t d0 = b << 5u;
                    const uint32_t d1 = (d0 + 32u < cap) ? (d0 + 32u) : cap;
                    float bam = 0.0f;
                    for (uint32_t d = d0; d < d1; ++d) bam = sycl::fmax(bam, sycl::fabs(buf[d]));
                    uint16_t sc_h = f32_to_f16_bits(bam / 127.0f);
                    if (kv_dt >= 15u && kv_dt <= 20u) {
                        const float sc0 = f16_bits_to_f32(sc_h);
                        if (sc0 > 0.0f) {
                            const float inv0 = 1.0f / sc0;
                            float qq = 0.0f, xq = 0.0f;
                            for (uint32_t d = d0; d < d1; ++d) {
                                const float xv = buf[d];
                                int32_t qv = static_cast<int32_t>(sycl::rint(xv * inv0));
                                if (qv < -127) qv = -127;
                                if (qv > 127) qv = 127;
                                const float fq = static_cast<float>(qv);
                                qq = sycl::fma(fq, fq, qq);
                                xq = sycl::fma(xv, fq, xq);
                            }
                            if (qq > 0.0f && xq > 0.0f) {
                                const uint16_t ls_h = f32_to_f16_bits(xq / qq);
                                const float sc_ls = f16_bits_to_f32(ls_h);
                                if (sc_ls > 0.0f && ls_h != sc_h && bam <= 127.5f * sc_ls) {
                                    const float inv_ls = 1.0f / sc_ls;
                                    float err0 = 0.0f, err1 = 0.0f;
                                    for (uint32_t d = d0; d < d1; ++d) {
                                        const float xv = buf[d];
                                        int32_t q0 = static_cast<int32_t>(sycl::rint(xv * inv0));
                                        if (q0 < -127) q0 = -127; else if (q0 > 127) q0 = 127;
                                        int32_t q1 = static_cast<int32_t>(sycl::rint(xv * inv_ls));
                                        if (q1 < -127) q1 = -127; else if (q1 > 127) q1 = 127;
                                        const float e0 = xv - sc0 * static_cast<float>(q0);
                                        const float e1 = xv - sc_ls * static_cast<float>(q1);
                                        err0 = sycl::fma(e0, e0, err0);
                                        err1 = sycl::fma(e1, e1, err1);
                                    }
                                    if (err1 < err0) sc_h = ls_h;
                                }
                            }
                        }
                    }
                    f16_s[b] = sc_h;
                }
                for (uint32_t w = 0u; w < sc_w; ++w) {
                    const uint32_t b0 = w << 1u;
                    const uint32_t lo = (b0 < n_blks) ? static_cast<uint32_t>(f16_s[b0]) : 0u;
                    const uint32_t hi = (b0 + 1u < n_blks) ? static_cast<uint32_t>(f16_s[b0 + 1u]) : 0u;
                    dst[w] = lo | (hi << 16u);
                }
                const uint32_t nw = (cap + 3u) >> 2u;
                for (uint32_t w = 0u; w < nw; ++w) {
                    const uint32_t d_base = w << 2u;
                    const uint32_t b = d_base >> 5u;
                    const float sc_f = (b < n_blks) ? f16_bits_to_f32(f16_s[b]) : 0.0f;
                    const float inv  = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
                    uint32_t pk = 0u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t d = d_base + k;
                        int32_t qv = 0;
                        if (d < cap) {
                            qv = static_cast<int32_t>(sycl::rint(buf[d] * inv));
                            if (qv < -127) qv = -127;
                            if (qv > 127) qv = 127;
                        }
                        pk |= (static_cast<uint32_t>(qv) & 0xFFu) << (k * 8u);
                    }
                    dst[sc_w + w] = pk;
                }
                return;
            }

            if (eff_dt == 2u) {
                const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                uint32_t sc_u = 0;
                std::memcpy(&sc_u, &scale, sizeof(sc_u));
                dst[0] = sc_u;
                const uint32_t nw = (cap + 3u) >> 2;
                for (uint32_t w = 0; w < nw; ++w) {
                    uint32_t pk = 0;
                    for (uint32_t k = 0; k < 4u; ++k) {
                        const uint32_t d = (w << 2) + k;
                        int32_t qv = 0;
                        if (d < cap) {
                            qv = static_cast<int32_t>(sycl::round(buf[d] * inv));
                            if (qv < -127) qv = -127;
                            if (qv > 127) qv = 127;
                        }
                        pk |= (static_cast<uint32_t>(qv) & 0xFFu) << (k * 8u);
                    }
                    dst[1u + w] = pk;
                }
                return;
            }

            if (eff_dt == 5u) {
                const float head_scale = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 0.0f;
                uint32_t sc_u = 0u;
                std::memcpy(&sc_u, &head_scale, sizeof(sc_u));
                dst[0] = sc_u;
                const uint32_t n_blks = (cap + 15u) >> 4u;
                const uint32_t sc_w   = (n_blks + 3u) >> 2u;
                const uint32_t dat_w  = (cap + 7u) >> 3u;
                const float inv_head_6 = (head_scale > 0.0f) ? (1.0f / (6.0f * head_scale)) : 0.0f;
                uint8_t fp8_s[32];
                if (use_x05) {
                    float bam_a[32];
                    for (uint32_t b = 0u; b < n_blks; ++b) {
                        const uint32_t d0 = b << 4u;
                        const uint32_t d1 = (d0 + 16u < cap) ? (d0 + 16u) : cap;
                        float bam = 0.0f;
                        for (uint32_t d = d0; d < d1; ++d) bam = sycl::fmax(bam, sycl::fabs(buf[d]));
                        bam_a[b] = bam;
                    }
                    uint8_t fp8_1[32];
                    uint32_t w0_1[32], w1_1[32];
                    float tot_num0 = 0.0f, tot_den0 = 0.0f;
                    float tot_num1 = 0.0f, tot_den1 = 0.0f;
                    const float head_scale_1 = (amax > 0.0f) ? (amax / (4.0f * 448.0f)) : 0.0f;
                    for (uint32_t b = 0u; b < n_blks; ++b) {
                        const uint32_t d0 = b << 4u;
                        const uint32_t d1 = (d0 + 16u < cap) ? (d0 + 16u) : cap;
                        uint8_t bsc; uint32_t bw0, bw1; float snum, sden;
                        xpu_nvfp4_soar_ls_block(buf, d0, d1, head_scale, bam_a[b], bsc, bw0, bw1, snum, sden);
                        fp8_s[b] = bsc;
                        tot_num0 += snum; tot_den0 += sden;
                        if (b * 2u + 0u < dat_w) dst[1u + sc_w + b * 2u + 0u] = bw0;
                        if (b * 2u + 1u < dat_w) dst[1u + sc_w + b * 2u + 1u] = bw1;
                        if (head_scale_1 > 0.0f) {
                            xpu_nvfp4_soar_ls_block(buf, d0, d1, head_scale_1, bam_a[b], bsc, bw0, bw1, snum, sden);
                            fp8_1[b] = bsc; w0_1[b] = bw0; w1_1[b] = bw1;
                            tot_num1 += snum; tot_den1 += sden;
                        }
                    }
                    const float score0 = (tot_den0 > 0.0f && tot_num0 > 0.0f) ? ((tot_num0 * tot_num0) / tot_den0) : 0.0f;
                    const float score1 = (tot_den1 > 0.0f && tot_num1 > 0.0f) ? ((tot_num1 * tot_num1) / tot_den1) : 0.0f;
                    if (head_scale_1 > 0.0f && score1 > score0 * 1.00001f) {
                        const float refined_hs = tot_num1 / tot_den1;
                        uint32_t rsc_u = 0u;
                        std::memcpy(&rsc_u, &refined_hs, sizeof(rsc_u));
                        dst[0] = rsc_u;
                        for (uint32_t b = 0u; b < n_blks; ++b) {
                            fp8_s[b] = fp8_1[b];
                            if (b * 2u + 0u < dat_w) dst[1u + sc_w + b * 2u + 0u] = w0_1[b];
                            if (b * 2u + 1u < dat_w) dst[1u + sc_w + b * 2u + 1u] = w1_1[b];
                        }
                    } else if (tot_den0 > 0.0f && tot_num0 > 0.0f) {
                        const float refined_hs = tot_num0 / tot_den0;
                        uint32_t rsc_u = 0u;
                        std::memcpy(&rsc_u, &refined_hs, sizeof(rsc_u));
                        dst[0] = rsc_u;
                    }
                } else {
                    for (uint32_t b = 0u; b < n_blks; ++b) {
                        const uint32_t d0 = b << 4u;
                        const uint32_t d1 = (d0 + 16u < cap) ? (d0 + 16u) : cap;
                        float bam = 0.0f;
                        for (uint32_t d = d0; d < d1; ++d) bam = sycl::fmax(bam, sycl::fabs(buf[d]));
                        fp8_s[b] = static_cast<uint8_t>(head_scale > 0.0f ? xpu_f32_to_fp8_e4m3_pos(bam * inv_head_6) : 0u);
                    }
                }
                for (uint32_t w = 0u; w < sc_w; ++w) {
                    uint32_t pk = 0u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t b = (w << 2u) + k;
                        if (b < n_blks) pk |= static_cast<uint32_t>(fp8_s[b]) << (k * 8u);
                    }
                    dst[1u + w] = pk;
                }
                if (!use_x05) {
                    for (uint32_t w = 0u; w < dat_w; ++w) {
                        const uint32_t d_base = w << 3u;
                        const uint32_t b = d_base >> 4u;
                        const float eff_s = (b < n_blks) ? (head_scale * xpu_fp8_e4m3_pos_to_f32(fp8_s[b])) : 0.0f;
                        const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;
                        uint32_t pk = 0u;
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t d = d_base + j;
                            const uint32_t nib = (d < cap) ? xpu_f32_to_fp4_e2m1(buf[d] * inv_s) : 0u;
                            pk |= (nib & 0x0Fu) << (j * 4u);
                        }
                        dst[1u + sc_w + w] = pk;
                    }
                }
                return;
            }

            if (eff_dt == 6u) {
                const float scale = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
                const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                uint32_t sc_u = 0u;
                std::memcpy(&sc_u, &scale, sizeof(sc_u));
                dst[0] = sc_u;
                const uint32_t nw = (cap + 3u) >> 2u;
                for (uint32_t w = 0u; w < nw; ++w) {
                    uint32_t pk = 0u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t d = (w << 2u) + k;
                        if (d < cap) pk |= xpu_f32_to_fp8_e4m3_signed(buf[d] * inv) << (k * 8u);
                    }
                    dst[1u + w] = pk;
                }
                return;
            }

            if (eff_dt == 7u || eff_dt == 8u) {
                const uint32_t n_blks = (cap + 31u) >> 5u;
                const uint32_t sc_w   = (n_blks + 3u) >> 2u;
                const float fmt_max   = (eff_dt == 7u) ? 448.0f : 6.0f;
                uint8_t ue_s[16];
                for (uint32_t b = 0u; b < n_blks; ++b) {
                    const uint32_t d0 = b << 5u;
                    const uint32_t d1 = (d0 + 32u < cap) ? (d0 + 32u) : cap;
                    float bam = 0.0f;
                    for (uint32_t d = d0; d < d1; ++d) bam = sycl::fmax(bam, sycl::fabs(buf[d]));
                    ue_s[b] = static_cast<uint8_t>(xpu_ue8m0_from_amax(bam, fmt_max));
                }
                for (uint32_t w = 0u; w < sc_w; ++w) {
                    uint32_t pk = 0u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t b = (w << 2u) + k;
                        if (b < n_blks) pk |= static_cast<uint32_t>(ue_s[b]) << (k * 8u);
                    }
                    dst[w] = pk;
                }
                if (eff_dt == 7u) {
                    const uint32_t nw = (cap + 3u) >> 2u;
                    for (uint32_t w = 0u; w < nw; ++w) {
                        const uint32_t d_base = w << 2u;
                        const uint32_t b = d_base >> 5u;
                        const float inv_s = (b < n_blks) ? xpu_ue8m0_inv_f32(ue_s[b]) : 0.0f;
                        uint32_t pk = 0u;
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint32_t d = d_base + k;
                            if (d < cap) pk |= xpu_f32_to_fp8_e4m3_signed(buf[d] * inv_s) << (k * 8u);
                        }
                        dst[sc_w + w] = pk;
                    }
                } else {
                    const uint32_t dat_w = (cap + 7u) >> 3u;
                    for (uint32_t w = 0u; w < dat_w; ++w) {
                        const uint32_t d_base = w << 3u;
                        const uint32_t b = d_base >> 5u;
                        const float inv_s = (b < n_blks) ? xpu_ue8m0_inv_f32(ue_s[b]) : 0.0f;
                        uint32_t pk = 0u;
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const uint32_t d = d_base + j;
                            const uint32_t nib = (d < cap) ? xpu_f32_to_fp4_e2m1(buf[d] * inv_s) : 0u;
                            pk |= (nib & 0x0Fu) << (j * 4u);
                        }
                        dst[sc_w + w] = pk;
                    }
                }
                return;
            }

            // I4R (kv_dt == 3) or I6R (kv_dt == 4) — exact 16-candidate MSE-optimal scale search
            const bool is_6bit = (kv_dt == 4u);
            const float q_min = is_6bit ? -32.0f : -8.0f;
            const float q_max = is_6bit ?  31.0f :  7.0f;
            const float s_max = is_6bit ? 2048.0f : 8192.0f;
            const int bias = is_6bit ? 32 : 8;

            float best_scale = 0.0f;
            float best_err = 3.402823466e+38f;
            for (int c = 0; c < 16; ++c) {
                const float mult = is_6bit ? (static_cast<float>(128 - c) / 4032.0f)
                                           : (static_cast<float>(32 - c) / 240.0f);
                const float cand = sycl::fmin(amax * mult, s_max);
                const float inv_c = (cand > 0.0f) ? (1.0f / cand) : 0.0f;
                float err = 0.0f;
                for (uint32_t d = 0; d < cap; ++d) {
                    float diff = -buf[d];
                    if (cand > 0.0f) {
                        const float q = sycl::clamp(sycl::floor(buf[d] * inv_c), q_min, q_max);
                        diff = (q + 0.5f) * cand - buf[d];
                    }
                    err += diff * diff;
                }
                if (c == 0 || err < best_err) { best_err = err; best_scale = cand; }
            }
            const float inv = (best_scale > 0.0f) ? (1.0f / best_scale) : 0.0f;
            uint32_t sc_u = 0;
            std::memcpy(&sc_u, &best_scale, sizeof(sc_u));
            dst[0] = sc_u;
            const uint32_t lo_w = (cap + 7u) >> 3;
            for (uint32_t w = 0; w < lo_w; ++w) {
                uint32_t pk = 0;
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint32_t d = (w << 3) + k;
                    uint32_t u = 0u;
                    if (d < cap && best_scale > 0.0f) {
                        const int q = static_cast<int>(sycl::clamp(sycl::floor(buf[d] * inv), q_min, q_max));
                        u = static_cast<uint32_t>(q + bias);
                    } else if (d < cap) {
                        u = static_cast<uint32_t>(bias);
                    }
                    pk |= (u & 0x0Fu) << (k * 4u);
                }
                dst[1u + w] = pk;
            }
            if (is_6bit) {
                const uint32_t hi_w = (cap + 15u) >> 4;
                for (uint32_t w = 0; w < hi_w; ++w) {
                    uint32_t pk = 0;
                    for (uint32_t k = 0; k < 16u; ++k) {
                        const uint32_t d = (w << 4) + k;
                        uint32_t u = 0u;
                        if (d < cap && best_scale > 0.0f) {
                            const int q = static_cast<int>(sycl::clamp(sycl::floor(buf[d] * inv), q_min, q_max));
                            u = static_cast<uint32_t>(q + bias);
                        } else if (d < cap) {
                            u = static_cast<uint32_t>(bias);
                        }
                        pk |= ((u >> 4) & 0x03u) << (k * 2u);
                    }
                    dst[1u + lo_w + w] = pk;
                }
            }
        });
        return Status::ok();
    }

    Status ensure_ggml_q8_1_xpu(const float* ap, uint32_t M, uint32_t K,
                                bool reuse_a_preq, const void* cp,
                                RadGgmlQ8_1*& out_ptr) {
        const uint32_t n_units = K >> 5u;
        const std::size_t total_slabs = static_cast<std::size_t>(M) * n_units;
        const std::size_t need_bytes = total_slabs * sizeof(RadGgmlQ8_1);
        if (!ggml_a_q8_1_ || ggml_a_q8_1_->size_bytes() < need_bytes) {
            auto b = allocate(need_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            ggml_a_q8_1_ = std::move(*b);
            ggml_a_src_ = nullptr;
        }
        auto* xq8 = static_cast<RadGgmlQ8_1*>(ggml_a_q8_1_->native_handle());
        const bool cache_hit = reuse_a_preq && ggml_a_src_ == ap &&
                               ggml_a_m_ == M && ggml_a_k_ == K &&
                               static_cast<const void*>(cp) != static_cast<const void*>(ap);
        if (!cache_hit) {
            // Cooperative SIMD16 subgroup quantization: 16 adjacent lanes load 32 contiguous floats (coalesced 128B reads!)
            constexpr std::size_t kSg = 16;
            constexpr std::size_t kSlabsPerWg = 8; // 128 work-items/WG
            const std::size_t n_wg = (total_slabs + kSlabsPerWg - 1u) / kSlabsPerWg;
            q_.parallel_for(
                sycl::nd_range<1>(n_wg * kSlabsPerWg * kSg, kSlabsPerWg * kSg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t s = item.get_global_linear_id() >> 4u;
                    if (s >= total_slabs) return;
                    const uint32_t lane = static_cast<uint32_t>(item.get_local_linear_id()) & 15u;
                    const float* xp = ap + s * 32u;
                    const float v0 = xp[lane];
                    const float v1 = xp[lane + 16u];
                    auto sg = item.get_sub_group();
                    const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>{});
                    const float d = amax * (1.0f / 127.0f);
                    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    int32_t q0 = static_cast<int32_t>(sycl::rint(v0 * inv));
                    int32_t q1 = static_cast<int32_t>(sycl::rint(v1 * inv));
                    if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
                    if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
                    const int32_t sum0 = sycl::reduce_over_group(sg, q0, sycl::plus<int32_t>{});
                    const int32_t sum1 = sycl::reduce_over_group(sg, q1, sycl::plus<int32_t>{});
                    auto* dst_q = reinterpret_cast<int8_t*>(xq8[s].q);
                    dst_q[lane]       = static_cast<int8_t>(q0);
                    dst_q[lane + 16u] = static_cast<int8_t>(q1);
                    if (lane == 0u) {
                        xq8[s].d  = d;
                        xq8[s].s0 = d * static_cast<float>(sum0);
                        xq8[s].s1 = d * static_cast<float>(sum1);
                    }
                });
            if (static_cast<const void*>(cp) != static_cast<const void*>(ap)) {
                ggml_a_src_ = ap;
                ggml_a_m_ = M;
                ggml_a_k_ = K;
            }
        }
        out_ptr = xq8;
        return Status::ok();
    }

    template <int T>
    void launch_ggml_gemm_q8_1_xpu(const RadGgmlQ8_1* xq8, const uint8_t* bp, float* cp,
                                   uint32_t M, uint32_t N, uint32_t K, std::size_t rb,
                                   uint32_t stride, uint32_t col_off,
                                   float alpha, float beta) {
        const uint32_t n_units = K >> 5u;
        if (M >= 4u) {
            // Gen12/Xe SLM-tiled SIMD8 DP4A GGML GEMM:
            // - M-tiles on dim 1 (fastest WG index) -> concurrent WGs share weight rows in L3!
            // - 16xSIMD8 (128 threads/WG, 32 output cols/WG) matching Vulkan ANV!
            // - RadGgmlQ8_1 (44B = 11 dwords, gcd(11,16)=1 -> 0 bank conflicts + IGC xyzw rd:4 SLM block reads!)
            // - Non-interleaved dp0 (8x dp4a) then dp1 (8x dp4a) so both stream through Gen12 acc0!
            constexpr uint32_t kBM = (T == RAD_GG_Q8_0 || T == RAD_GG_Q4_K || T == RAD_GG_Q6_K || T == RAD_GG_Q4_0) ? 16u : 8u;
            constexpr uint32_t kBN = 2u;
            constexpr uint32_t kWgX = 8u;
            constexpr uint32_t kWgY = 16u;
            constexpr uint32_t kTileU = 8u;
            const uint32_t gm_blks = (M + kBM - 1u) / kBM;
            const uint32_t gn_blks = (N + (kWgY * kBN) - 1u) / (kWgY * kBN);
            q_.submit([&](sycl::handler& h) {
                sycl::local_accessor<RadGgmlQ8_1, 1> sX(sycl::range<1>(kBM * kTileU), h);
                h.parallel_for(
                    sycl::nd_range<2>(sycl::range<2>(gn_blks * kWgY, gm_blks * kWgX),
                                      sycl::range<2>(kWgY, kWgX)),
                    [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(8)]] {
                        const uint32_t ly = static_cast<uint32_t>(item.get_local_id(0));
                        const uint32_t lx = static_cast<uint32_t>(item.get_local_id(1));
                        const uint32_t tid = ly * kWgX + lx;
                        const uint32_t col0 = (static_cast<uint32_t>(item.get_group(0)) * kWgY + ly) * kBN;
                        const uint32_t m_base = static_cast<uint32_t>(item.get_group(1)) * kBM;
                        const bool ok0 = (col0 < N);
                        const bool ok1 = (col0 + 1u < N);
                        const uint32_t c0 = ok0 ? col0 : (N - 1u);
                        const uint32_t c1 = ok1 ? (col0 + 1u) : c0;
                        const uint8_t* w0 = bp + static_cast<std::size_t>(c0) * rb;
                        const uint8_t* w1 = bp + static_cast<std::size_t>(c1) * rb;

                        float acc0[kBM], acc1[kBM];
                        #pragma unroll
                        for (uint32_t m = 0u; m < kBM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

                        for (uint32_t u0 = 0u; u0 < n_units; u0 += kTileU) {
                            const uint32_t nu = sycl::min(kTileU, n_units - u0);
                            for (uint32_t idx = tid; idx < kBM * kTileU; idx += kWgX * kWgY) {
                                const uint32_t mm = idx >> 3u;
                                const uint32_t lu = idx & 7u;
                                if (lu < nu) {
                                    const uint32_t mr = sycl::min(m_base + mm, M - 1u);
                                    sX[idx] = xq8[static_cast<std::size_t>(mr) * n_units + u0 + lu];
                                }
                            }
                            sycl::group_barrier(item.get_group());
                            if (lx < nu) {
                                const uint32_t u = u0 + lx;
                                if constexpr (T == RAD_GG_Q8_0) {
                                    auto load_q8_0_dw = [](const uint8_t* b, float& wd, int32_t wq[8]) {
                                        const uintptr_t addr = reinterpret_cast<uintptr_t>(b);
                                        const bool unal = (addr & 2u) != 0u;
                                        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3u));
                                        uint32_t prev = p32[0];
                                        wd = rad_ggml_f16_to_f32(static_cast<uint16_t>(unal ? (prev >> 16u) : (prev & 0xFFFFu)));
                                        #pragma unroll
                                        for (int g = 0; g < 8; ++g) {
                                            const uint32_t next = (g < 7 || unal)
                                                ? p32[g + 1]
                                                : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 32u));
                                            wq[g] = static_cast<int32_t>(unal ? next : ((prev >> 16u) | (next << 16u)));
                                            prev = next;
                                        }
                                    };
                                    float wd0, wd1 = 0.0f;
                                    int32_t wq0[8], wq1[8];
                                    load_q8_0_dw(w0 + static_cast<std::size_t>(u) * 34u, wd0, wq0);
                                    if (ok1) {
                                        load_q8_0_dw(w1 + static_cast<std::size_t>(u) * 34u, wd1, wq1);
                                        #pragma unroll
                                        for (uint32_t m = 0u; m < kBM; ++m) {
                                            const RadGgmlQ8_1 xv = sX[m * kTileU + lx];
                                            const int32_t dp0 =
                                                ((rad_ggml_sdot4_0(wq0[0], xv.q[0]) + rad_ggml_sdot4_0(wq0[1], xv.q[1])) +
                                                 (rad_ggml_sdot4_0(wq0[2], xv.q[2]) + rad_ggml_sdot4_0(wq0[3], xv.q[3]))) +
                                                ((rad_ggml_sdot4_0(wq0[4], xv.q[4]) + rad_ggml_sdot4_0(wq0[5], xv.q[5])) +
                                                 (rad_ggml_sdot4_0(wq0[6], xv.q[6]) + rad_ggml_sdot4_0(wq0[7], xv.q[7])));
                                            const int32_t dp1 =
                                                ((rad_ggml_sdot4_0(wq1[0], xv.q[0]) + rad_ggml_sdot4_0(wq1[1], xv.q[1])) +
                                                 (rad_ggml_sdot4_0(wq1[2], xv.q[2]) + rad_ggml_sdot4_0(wq1[3], xv.q[3]))) +
                                                ((rad_ggml_sdot4_0(wq1[4], xv.q[4]) + rad_ggml_sdot4_0(wq1[5], xv.q[5])) +
                                                 (rad_ggml_sdot4_0(wq1[6], xv.q[6]) + rad_ggml_sdot4_0(wq1[7], xv.q[7])));
                                            acc0[m] = sycl::fma(wd0 * xv.d, static_cast<float>(dp0), acc0[m]);
                                            acc1[m] = sycl::fma(wd1 * xv.d, static_cast<float>(dp1), acc1[m]);
                                        }
                                    } else {
                                        #pragma unroll
                                        for (uint32_t m = 0u; m < kBM; ++m) {
                                            const RadGgmlQ8_1 xv = sX[m * kTileU + lx];
                                            int32_t dp0 = 0;
                                            #pragma unroll
                                            for (int g = 0; g < 8; ++g) dp0 = rad_ggml_sdot4(wq0[g], xv.q[g], dp0);
                                            acc0[m] = sycl::fma(wd0 * xv.d, static_cast<float>(dp0), acc0[m]);
                                        }
                                    }
                                } else if constexpr (T == RAD_GG_Q4_0) {
                                    auto accum_q4_0 = [&](const uint8_t* wr, float* acc) {
                                        const uint8_t* b = wr + static_cast<std::size_t>(u) * 18u;
                                        const float wd = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
                                        int32_t wq[8];
                                        #pragma unroll
                                        for (int g = 0; g < 4; ++g) {
                                            const uint32_t raw = rad_ggml_ld_u32(b + 2u + 4u * g);
                                            wq[g]     = static_cast<int32_t>(raw & 0x0F0F0F0Fu);
                                            wq[g + 4] = static_cast<int32_t>((raw >> 4) & 0x0F0F0F0Fu);
                                        }
                                        #pragma unroll
                                        for (uint32_t m = 0u; m < kBM; ++m) {
                                            const RadGgmlQ8_1 xv = sX[m * kTileU + lx];
                                            int32_t dp = 0;
                                            #pragma unroll
                                            for (int g = 0; g < 8; ++g) dp = rad_ggml_sdot4(wq[g], xv.q[g], dp);
                                            acc[m] += wd * (xv.d * static_cast<float>(dp) - 8.0f * (xv.s0 + xv.s1));
                                        }
                                    };
                                    accum_q4_0(w0, acc0);
                                    if (ok1) accum_q4_0(w1, acc1);
                                } else if constexpr (T == RAD_GG_Q4_K) {
                                    const int blk = static_cast<int>(u >> 3u);
                                    const int sub = static_cast<int>(u & 7u);
                                    auto load_q4k_dw = [&](const uint8_t* wr, float& w_sc, float& w_mn, int32_t wq[8]) {
                                        const uint8_t* b = wr + static_cast<std::size_t>(blk) * 144u;
                                        const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4*>(b);
                                        const float d = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr.x() & 0xFFFFu));
                                        const float dmin = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr.x() >> 16u));
                                        uint32_t sc, mn;
                                        if (sub < 4) {
                                            const uint32_t s8 = static_cast<uint32_t>(sub * 8);
                                            sc = (hdr.y() >> s8) & 63u;
                                            mn = (hdr.z() >> s8) & 63u;
                                        } else {
                                            const uint32_t s8 = static_cast<uint32_t>((sub - 4) * 8);
                                            sc = ((hdr.w() >> s8) & 15u) | (((hdr.y() >> (s8 + 6u)) & 3u) << 4u);
                                            mn = ((hdr.w() >> (s8 + 4u)) & 15u) | (((hdr.z() >> (s8 + 6u)) & 3u) << 4u);
                                        }
                                        w_sc = d * static_cast<float>(sc);
                                        w_mn = -dmin * static_cast<float>(mn);
                                        const sycl::uint4* q4p = reinterpret_cast<const sycl::uint4*>(b + 16u + 32u * static_cast<uint32_t>(sub >> 1));
                                        const sycl::uint4 qv0 = q4p[0];
                                        const sycl::uint4 qv1 = q4p[1];
                                        const uint32_t sh = static_cast<uint32_t>((sub & 1) * 4);
                                        wq[0] = static_cast<int32_t>((qv0.x() >> sh) & 0x0F0F0F0Fu);
                                        wq[1] = static_cast<int32_t>((qv0.y() >> sh) & 0x0F0F0F0Fu);
                                        wq[2] = static_cast<int32_t>((qv0.z() >> sh) & 0x0F0F0F0Fu);
                                        wq[3] = static_cast<int32_t>((qv0.w() >> sh) & 0x0F0F0F0Fu);
                                        wq[4] = static_cast<int32_t>((qv1.x() >> sh) & 0x0F0F0F0Fu);
                                        wq[5] = static_cast<int32_t>((qv1.y() >> sh) & 0x0F0F0F0Fu);
                                        wq[6] = static_cast<int32_t>((qv1.z() >> sh) & 0x0F0F0F0Fu);
                                        wq[7] = static_cast<int32_t>((qv1.w() >> sh) & 0x0F0F0F0Fu);
                                    };
                                    float sc0, mn0, sc1 = 0.0f, mn1 = 0.0f;
                                    int32_t wq0[8], wq1[8];
                                    load_q4k_dw(w0, sc0, mn0, wq0);
                                    if (ok1) {
                                        load_q4k_dw(w1, sc1, mn1, wq1);
                                        #pragma unroll
                                        for (uint32_t m = 0u; m < kBM; ++m) {
                                            const RadGgmlQ8_1 xv = sX[m * kTileU + lx];
                                            const int32_t dp0 =
                                                ((rad_ggml_sdot4_0(wq0[0], xv.q[0]) + rad_ggml_sdot4_0(wq0[1], xv.q[1])) +
                                                 (rad_ggml_sdot4_0(wq0[2], xv.q[2]) + rad_ggml_sdot4_0(wq0[3], xv.q[3]))) +
                                                ((rad_ggml_sdot4_0(wq0[4], xv.q[4]) + rad_ggml_sdot4_0(wq0[5], xv.q[5])) +
                                                 (rad_ggml_sdot4_0(wq0[6], xv.q[6]) + rad_ggml_sdot4_0(wq0[7], xv.q[7])));
                                            const int32_t dp1 =
                                                ((rad_ggml_sdot4_0(wq1[0], xv.q[0]) + rad_ggml_sdot4_0(wq1[1], xv.q[1])) +
                                                 (rad_ggml_sdot4_0(wq1[2], xv.q[2]) + rad_ggml_sdot4_0(wq1[3], xv.q[3]))) +
                                                ((rad_ggml_sdot4_0(wq1[4], xv.q[4]) + rad_ggml_sdot4_0(wq1[5], xv.q[5])) +
                                                 (rad_ggml_sdot4_0(wq1[6], xv.q[6]) + rad_ggml_sdot4_0(wq1[7], xv.q[7])));
                                            const float xs = xv.s0 + xv.s1;
                                            acc0[m] = sycl::fma(sc0 * xv.d, static_cast<float>(dp0), sycl::fma(mn0, xs, acc0[m]));
                                            acc1[m] = sycl::fma(sc1 * xv.d, static_cast<float>(dp1), sycl::fma(mn1, xs, acc1[m]));
                                        }
                                    } else {
                                        #pragma unroll
                                        for (uint32_t m = 0u; m < kBM; ++m) {
                                            const RadGgmlQ8_1 xv = sX[m * kTileU + lx];
                                            int32_t dp0 = 0;
                                            #pragma unroll
                                            for (int g = 0; g < 8; ++g) dp0 = rad_ggml_sdot4(wq0[g], xv.q[g], dp0);
                                            acc0[m] = sycl::fma(sc0 * xv.d, static_cast<float>(dp0), sycl::fma(mn0, xv.s0 + xv.s1, acc0[m]));
                                        }
                                    }
                                } else if constexpr (T == RAD_GG_Q6_K) {
                                    const int blk = static_cast<int>(u >> 3u);
                                    const int sub = static_cast<int>(u & 7u);
                                    const int n = sub >> 2, t = sub & 3;
                                    const int qh_sh = 2 * t;
                                    auto load_q6k_swar = [&](const uint8_t* wr, float& d0, float& d1, int32_t wq[8]) {
                                        const uint8_t* b = wr + static_cast<std::size_t>(blk) * 210u;
                                        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 208u));
                                        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192u);
                                        d0 = d * static_cast<float>(sc[8 * n + 2 * t + 0]);
                                        d1 = d * static_cast<float>(sc[8 * n + 2 * t + 1]);
                                        const uint8_t* ql_p = b + 64 * n + 32 * (t & 1);
                                        const uint8_t* qh_p = b + 128 + 32 * n;
                                        #pragma unroll
                                        for (int g = 0; g < 8; ++g) {
                                            const uint32_t lo = (t < 2)
                                                ? (rad_ggml_ld_u32(ql_p + 4 * g) & 0x0F0F0F0Fu)
                                                : ((rad_ggml_ld_u32(ql_p + 4 * g) >> 4u) & 0x0F0F0F0Fu);
                                            const uint32_t hi = ((rad_ggml_ld_u32(qh_p + 4 * g) >> qh_sh) & 0x03030303u) << 4u;
                                            const uint32_t q6 = lo | hi;
                                            wq[g] = static_cast<int32_t>(((~q6 & 0x20202020u) * 7u) | (q6 & 0x1F1F1F1Fu));
                                        }
                                    };
                                    float d0a, d1a, d0b = 0.0f, d1b = 0.0f;
                                    int32_t wq0[8], wq1[8];
                                    load_q6k_swar(w0, d0a, d1a, wq0);
                                    if (ok1) {
                                        load_q6k_swar(w1, d0b, d1b, wq1);
                                        #pragma unroll
                                        for (uint32_t m = 0u; m < kBM; ++m) {
                                            const RadGgmlQ8_1 xv = sX[m * kTileU + lx];
                                            const int32_t lo0 = (rad_ggml_sdot4_0(wq0[0], xv.q[0]) + rad_ggml_sdot4_0(wq0[1], xv.q[1])) +
                                                                (rad_ggml_sdot4_0(wq0[2], xv.q[2]) + rad_ggml_sdot4_0(wq0[3], xv.q[3]));
                                            const int32_t hi0 = (rad_ggml_sdot4_0(wq0[4], xv.q[4]) + rad_ggml_sdot4_0(wq0[5], xv.q[5])) +
                                                                (rad_ggml_sdot4_0(wq0[6], xv.q[6]) + rad_ggml_sdot4_0(wq0[7], xv.q[7]));
                                            const int32_t lo1 = (rad_ggml_sdot4_0(wq1[0], xv.q[0]) + rad_ggml_sdot4_0(wq1[1], xv.q[1])) +
                                                                (rad_ggml_sdot4_0(wq1[2], xv.q[2]) + rad_ggml_sdot4_0(wq1[3], xv.q[3]));
                                            const int32_t hi1 = (rad_ggml_sdot4_0(wq1[4], xv.q[4]) + rad_ggml_sdot4_0(wq1[5], xv.q[5])) +
                                                                (rad_ggml_sdot4_0(wq1[6], xv.q[6]) + rad_ggml_sdot4_0(wq1[7], xv.q[7]));
                                            acc0[m] = sycl::fma(d0a * xv.d, static_cast<float>(lo0), sycl::fma(d1a * xv.d, static_cast<float>(hi0), acc0[m]));
                                            acc1[m] = sycl::fma(d0b * xv.d, static_cast<float>(lo1), sycl::fma(d1b * xv.d, static_cast<float>(hi1), acc1[m]));
                                        }
                                    } else {
                                        #pragma unroll
                                        for (uint32_t m = 0u; m < kBM; ++m) {
                                            const RadGgmlQ8_1 xv = sX[m * kTileU + lx];
                                            int32_t lo0 = 0, hi0 = 0;
                                            #pragma unroll
                                            for (int g = 0; g < 4; ++g) lo0 = rad_ggml_sdot4(wq0[g],     xv.q[g],     lo0);
                                            #pragma unroll
                                            for (int g = 0; g < 4; ++g) hi0 = rad_ggml_sdot4(wq0[g + 4], xv.q[g + 4], hi0);
                                            acc0[m] = sycl::fma(d0a * xv.d, static_cast<float>(lo0), sycl::fma(d1a * xv.d, static_cast<float>(hi0), acc0[m]));
                                        }
                                    }
                                } else {
                                    auto accum_gen = [&](const uint8_t* wr, float* acc) {
                                        RadGgmlW32Q8 uw;
                                        rad_ggml_unpack_w32_q8<T>(wr, static_cast<int>(u), &uw);
                                        #pragma unroll
                                        for (uint32_t m = 0u; m < kBM; ++m) {
                                            const RadGgmlQ8_1 xv = sX[m * kTileU + lx];
                                            int32_t dp_lo = 0, dp_hi = 0;
                                            #pragma unroll
                                            for (int g = 0; g < 4; ++g) dp_lo = rad_ggml_sdot4(uw.q[g],     xv.q[g],     dp_lo);
                                            #pragma unroll
                                            for (int g = 0; g < 4; ++g) dp_hi = rad_ggml_sdot4(uw.q[g + 4], xv.q[g + 4], dp_hi);
                                            acc[m] += xv.d * (uw.d0 * static_cast<float>(dp_lo) + uw.d1 * static_cast<float>(dp_hi))
                                                    + uw.m0 * xv.s0 + uw.m1 * xv.s1;
                                        }
                                    };
                                    accum_gen(w0, acc0);
                                    if (ok1) accum_gen(w1, acc1);
                                }
                            }
                            if (u0 + kTileU < n_units) sycl::group_barrier(item.get_group());
                        }

                        auto sg = item.get_sub_group();
                        for (uint32_t m = 0u; m < kBM; ++m) {
                            const uint32_t mr = m_base + m;
                            if (mr >= M) break;
                            const float s0 = sycl::reduce_over_group(sg, acc0[m], sycl::plus<float>{});
                            const float s1 = ok1 ? sycl::reduce_over_group(sg, acc1[m], sycl::plus<float>{}) : 0.0f;
                            if (lx == 0u) {
                                const std::size_t row_off = static_cast<std::size_t>(mr) * stride + col_off;
                                if (ok0) {
                                    const std::size_t o0 = row_off + col0;
                                    cp[o0] = (beta == 0.0f) ? (alpha * s0) : (alpha * s0 + beta * cp[o0]);
                                }
                                if (ok1) {
                                    const std::size_t o1 = row_off + col0 + 1u;
                                    cp[o1] = (beta == 0.0f) ? (alpha * s1) : (alpha * s1 + beta * cp[o1]);
                                }
                            }
                        }
                    });
            });
            return;
        }

        // Decode / small-M (M = 1..3) Gen12/Xe SIMD8 DP4A GEMV: 4 subgroups/WG x 2 cols/subgroup, zero barriers!
        constexpr uint32_t kWgY = 4u;
        constexpr uint32_t kWgX = 8u;
        constexpr uint32_t kBN  = 2u;
        const uint32_t gn_blks = (N + (kWgY * kBN) - 1u) / (kWgY * kBN);
        if (M == 1u) {
            // Gen12/Xe SIMD16 SLM-cached DP4A GEMV across ALL GGML formats:
            // 4 SIMD16 subgroups (8 output cols) share 1 SLM tile of xq8 (64 slabs = 2048 K-elems) + aligned Q8_0 DWORD loads!
            constexpr uint32_t kDWgX  = 16u;
            constexpr uint32_t kDWgY  = 4u;
            constexpr uint32_t kDBN   = 2u;
            constexpr uint32_t kDTile = 64u;
            const uint32_t dgn_blks = (N + (kDWgY * kDBN) - 1u) / (kDWgY * kDBN);
            q_.submit([&](sycl::handler& h) {
                sycl::local_accessor<RadGgmlQ8_1, 1> sX(sycl::range<1>(kDTile), h);
                h.parallel_for(
                    sycl::nd_range<2>(sycl::range<2>(dgn_blks * kDWgY, kDWgX), sycl::range<2>(kDWgY, kDWgX)),
                    [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                        const uint32_t ly  = static_cast<uint32_t>(item.get_local_id(0));
                        const uint32_t lx  = static_cast<uint32_t>(item.get_local_id(1));
                        const uint32_t tid = ly * kDWgX + lx;
                        const uint32_t col0 = (static_cast<uint32_t>(item.get_group(0)) * kDWgY + ly) * kDBN;
                        const bool ok0 = (col0 < N);
                        const bool ok1 = (col0 + 1u < N);
                        const uint32_t c0 = ok0 ? col0 : (N - 1u);
                        const uint32_t c1 = ok1 ? (col0 + 1u) : c0;
                        const uint8_t* w0 = bp + static_cast<std::size_t>(c0) * rb;
                        const uint8_t* w1 = bp + static_cast<std::size_t>(c1) * rb;
                        auto dot_q8_dw = [](const uint8_t* b, const RadGgmlQ8_1& xv) -> float {
                            const uintptr_t addr = reinterpret_cast<uintptr_t>(b);
                            const bool unal = (addr & 2u) != 0u;
                            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3u));
                            uint32_t prev = p32[0];
                            const float wd = rad_ggml_f16_to_f32(static_cast<uint16_t>(unal ? (prev >> 16u) : (prev & 0xFFFFu)));
                            int32_t wq[8];
                            #pragma unroll
                            for (int g = 0; g < 8; ++g) {
                                const uint32_t next = (g < 7 || unal)
                                    ? p32[g + 1]
                                    : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 32u));
                                wq[g] = static_cast<int32_t>(unal ? next : ((prev >> 16u) | (next << 16u)));
                                prev = next;
                            }
                            const int32_t dp =
                                ((rad_ggml_sdot4_0(wq[0], xv.q[0]) + rad_ggml_sdot4_0(wq[1], xv.q[1])) +
                                 (rad_ggml_sdot4_0(wq[2], xv.q[2]) + rad_ggml_sdot4_0(wq[3], xv.q[3]))) +
                                ((rad_ggml_sdot4_0(wq[4], xv.q[4]) + rad_ggml_sdot4_0(wq[5], xv.q[5])) +
                                 (rad_ggml_sdot4_0(wq[6], xv.q[6]) + rad_ggml_sdot4_0(wq[7], xv.q[7])));
                            return (wd * xv.d) * static_cast<float>(dp);
                        };
                        float a0 = 0.0f, a1 = 0.0f;
                        for (uint32_t u0 = 0u; u0 < n_units; u0 += kDTile) {
                            const uint32_t nu = sycl::min(kDTile, n_units - u0);
                            if (tid < nu) sX[tid] = xq8[u0 + tid];
                            sycl::group_barrier(item.get_group());
                            if (ok0) {
                                for (uint32_t lu = lx; lu < nu; lu += kDWgX) {
                                    const RadGgmlQ8_1& xv = sX[lu];
                                    const uint32_t u = u0 + lu;
                                    if constexpr (T == RAD_GG_Q8_0) {
                                        const std::size_t boff = static_cast<std::size_t>(u) * 34u;
                                        a0 += dot_q8_dw(w0 + boff, xv);
                                        if (ok1) a1 += dot_q8_dw(w1 + boff, xv);
                                    } else if constexpr (T == RAD_GG_Q4_K) {
                                        const int blk = static_cast<int>(u >> 3u);
                                        const int sub = static_cast<int>(u & 7u);
                                        auto dot_q4k_dw = [&](const uint8_t* wr) -> float {
                                            const uint8_t* b = wr + static_cast<std::size_t>(blk) * 144u;
                                            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(b);
                                            const uint32_t hdr = p32[0];
                                            const float d = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu));
                                            const float dmin = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr >> 16u));
                                            uint8_t sc, mn;
                                            rad_ggml_k4_scale_min(sub, b + 4u, &sc, &mn);
                                            const sycl::uint4* q4p = reinterpret_cast<const sycl::uint4*>(b + 16u + 32u * static_cast<uint32_t>(sub >> 1));
                                            const sycl::uint4 qv0 = q4p[0];
                                            const sycl::uint4 qv1 = q4p[1];
                                            const uint32_t sh = static_cast<uint32_t>((sub & 1) * 4);
                                            const int32_t dp =
                                                ((rad_ggml_sdot4_0(static_cast<int32_t>((qv0.x() >> sh) & 0x0F0F0F0Fu), xv.q[0]) +
                                                  rad_ggml_sdot4_0(static_cast<int32_t>((qv0.y() >> sh) & 0x0F0F0F0Fu), xv.q[1])) +
                                                 (rad_ggml_sdot4_0(static_cast<int32_t>((qv0.z() >> sh) & 0x0F0F0F0Fu), xv.q[2]) +
                                                  rad_ggml_sdot4_0(static_cast<int32_t>((qv0.w() >> sh) & 0x0F0F0F0Fu), xv.q[3]))) +
                                                ((rad_ggml_sdot4_0(static_cast<int32_t>((qv1.x() >> sh) & 0x0F0F0F0Fu), xv.q[4]) +
                                                  rad_ggml_sdot4_0(static_cast<int32_t>((qv1.y() >> sh) & 0x0F0F0F0Fu), xv.q[5])) +
                                                 (rad_ggml_sdot4_0(static_cast<int32_t>((qv1.z() >> sh) & 0x0F0F0F0Fu), xv.q[6]) +
                                                  rad_ggml_sdot4_0(static_cast<int32_t>((qv1.w() >> sh) & 0x0F0F0F0Fu), xv.q[7])));
                                            return (d * static_cast<float>(sc)) * (xv.d * static_cast<float>(dp))
                                                 - (dmin * static_cast<float>(mn)) * (xv.s0 + xv.s1);
                                        };
                                        a0 += dot_q4k_dw(w0);
                                        if (ok1) a1 += dot_q4k_dw(w1);
                                    } else if constexpr (T == RAD_GG_Q6_K) {
                                        const int blk = static_cast<int>(u >> 3u);
                                        const int sub = static_cast<int>(u & 7u);
                                        const int n = sub >> 2, t = sub & 3;
                                        const int qh_sh = 2 * t;
                                        auto dot_q6k_dw = [&](const uint8_t* wr) -> float {
                                            const uint8_t* b = wr + static_cast<std::size_t>(blk) * 210u;
                                            const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 208u));
                                            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192u);
                                            const float d0 = d * static_cast<float>(sc[8 * n + 2 * t + 0]);
                                            const float d1 = d * static_cast<float>(sc[8 * n + 2 * t + 1]);
                                            const uint8_t* ql_p = b + 64 * n + 32 * (t & 1);
                                            const uint8_t* qh_p = b + 128 + 32 * n;
                                            int32_t wq[8];
                                            #pragma unroll
                                            for (int g = 0; g < 8; ++g) {
                                                const uint32_t lo = (t < 2)
                                                    ? (rad_ggml_ld_u32(ql_p + 4 * g) & 0x0F0F0F0Fu)
                                                    : ((rad_ggml_ld_u32(ql_p + 4 * g) >> 4u) & 0x0F0F0F0Fu);
                                                const uint32_t hi = ((rad_ggml_ld_u32(qh_p + 4 * g) >> qh_sh) & 0x03030303u) << 4u;
                                                const uint32_t q6 = lo | hi;
                                                wq[g] = static_cast<int32_t>(((~q6 & 0x20202020u) * 7u) | (q6 & 0x1F1F1F1Fu));
                                            }
                                            const int32_t lo0 = (rad_ggml_sdot4_0(wq[0], xv.q[0]) + rad_ggml_sdot4_0(wq[1], xv.q[1])) +
                                                                (rad_ggml_sdot4_0(wq[2], xv.q[2]) + rad_ggml_sdot4_0(wq[3], xv.q[3]));
                                            const int32_t hi0 = (rad_ggml_sdot4_0(wq[4], xv.q[4]) + rad_ggml_sdot4_0(wq[5], xv.q[5])) +
                                                                (rad_ggml_sdot4_0(wq[6], xv.q[6]) + rad_ggml_sdot4_0(wq[7], xv.q[7]));
                                            return sycl::fma(d0 * xv.d, static_cast<float>(lo0), (d1 * xv.d) * static_cast<float>(hi0));
                                        };
                                        a0 += dot_q6k_dw(w0);
                                        if (ok1) a1 += dot_q6k_dw(w1);
                                    } else {
                                        a0 += rad_ggml_dot32_q8_1<T>(w0, static_cast<int>(u), xv);
                                        if (ok1) a1 += rad_ggml_dot32_q8_1<T>(w1, static_cast<int>(u), xv);
                                    }
                                }
                            }
                            if (u0 + kDTile < n_units) sycl::group_barrier(item.get_group());
                        }
                        auto sg = item.get_sub_group();
                        const float s0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>{});
                        const float s1 = ok1 ? sycl::reduce_over_group(sg, a1, sycl::plus<float>{}) : 0.0f;
                        if (lx == 0u && ok0) {
                            const std::size_t o0 = col_off + col0;
                            cp[o0] = (beta == 0.0f) ? (alpha * s0) : (alpha * s0 + beta * cp[o0]);
                            if (ok1) cp[o0 + 1u] = (beta == 0.0f) ? (alpha * s1) : (alpha * s1 + beta * cp[o0 + 1u]);
                        }
                    });
            });
            return;
        }
        q_.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(gn_blks * kWgY, kWgX), sycl::range<2>(kWgY, kWgX)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(8)]] {
                const uint32_t ly = static_cast<uint32_t>(item.get_local_id(0));
                const uint32_t lx = static_cast<uint32_t>(item.get_local_id(1));
                const uint32_t col0 = (static_cast<uint32_t>(item.get_group(0)) * kWgY + ly) * kBN;
                const bool ok0 = (col0 < N);
                const bool ok1 = (col0 + 1u < N);
                if (!ok0) return;
                const uint8_t* w0 = bp + static_cast<std::size_t>(col0) * rb;
                const uint8_t* w1 = ok1 ? (w0 + rb) : w0;
                float a0[3] = {0.0f, 0.0f, 0.0f};
                float a1[3] = {0.0f, 0.0f, 0.0f};
                for (uint32_t u = lx; u < n_units; u += kWgX) {
                    for (uint32_t m = 0u; m < M; ++m) {
                        const RadGgmlQ8_1 xv = xq8[static_cast<std::size_t>(m) * n_units + u];
                        a0[m] += rad_ggml_dot32_q8_1<T>(w0, static_cast<int>(u), xv);
                        if (ok1) a1[m] += rad_ggml_dot32_q8_1<T>(w1, static_cast<int>(u), xv);
                    }
                }
                auto sg = item.get_sub_group();
                for (uint32_t m = 0u; m < M; ++m) {
                    const float s0 = sycl::reduce_over_group(sg, a0[m], sycl::plus<float>{});
                    const float s1 = ok1 ? sycl::reduce_over_group(sg, a1[m], sycl::plus<float>{}) : 0.0f;
                    if (lx == 0u) {
                        const std::size_t row_off = static_cast<std::size_t>(m) * stride + col_off;
                        const std::size_t o0 = row_off + col0;
                        cp[o0] = (beta == 0.0f) ? (alpha * s0) : (alpha * s0 + beta * cp[o0]);
                        if (ok1) {
                            const std::size_t o1 = row_off + col0 + 1u;
                            cp[o1] = (beta == 0.0f) ? (alpha * s1) : (alpha * s1 + beta * cp[o1]);
                        }
                    }
                }
            });
    }

    template <int T>
    void launch_ggml_gemm_xpu(const float* ap, const uint8_t* bp, float* cp,
                              uint32_t M, uint32_t N, uint32_t K, std::size_t rb,
                              float alpha, float beta) {
        constexpr std::size_t kWg = 16;
        constexpr uint32_t kRowsPass = 4;
        const uint32_t n_units = K >> 5;
        const uint32_t m_passes = (M + kRowsPass - 1u) / kRowsPass;
        q_.parallel_for(sycl::nd_range<2>({m_passes, static_cast<std::size_t>(N) * kWg}, {1, kWg}),
                        [=](sycl::nd_item<2> item) {
            const uint32_t m0 = static_cast<uint32_t>(item.get_group(0)) * kRowsPass;
            const uint32_t col = static_cast<uint32_t>(item.get_group(1));
            const uint32_t lid = static_cast<uint32_t>(item.get_local_id(1));
            const uint32_t mp = (M - m0 < kRowsPass) ? (M - m0) : kRowsPass;
            const uint8_t* w_row = bp + static_cast<std::size_t>(col) * rb;

            float acc[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t u = lid; u < n_units; u += kWg) {
                float wv[32];
                rad_ggml_decode32<T>(w_row, static_cast<int>(u), wv);
                for (uint32_t r = 0; r < mp; ++r) {
                    const float* ar = ap + static_cast<std::size_t>(m0 + r) * K + static_cast<std::size_t>(u) * 32u;
                    float s = 0.0f;
                    for (uint32_t j = 0; j < 32u; ++j) s += wv[j] * ar[j];
                    acc[r] += s;
                }
            }

            auto grp = item.get_group();
            for (uint32_t r = 0; r < mp; ++r) {
                const float tot = sycl::reduce_over_group(grp, acc[r], sycl::plus<float>{});
                if (lid == 0) {
                    const std::size_t oi = static_cast<std::size_t>(m0 + r) * N + col;
                    cp[oi] = (beta == 0.0f) ? (alpha * tot) : (alpha * tot + beta * cp[oi]);
                }
            }
        });
    }

    Status op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p) override {
        if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
        const auto* ap = static_cast<const float*>(a.native_handle());
        const auto* bp = static_cast<const uint8_t*>(b.native_handle());
        auto* cp = static_cast<float*>(c.native_handle());
        const uint32_t M = p.M, N = p.N, K = p.K;
        const float alpha = p.alpha, beta = p.beta;

        // Generalized Core QS Multi-Plane Native Integer NVFP4/NVFP4_SPLIT SYCL path (W4A8_I8 / W4A15_I8).
        if ((p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT) &&
            p.trans_b && (K & 63u) == 0u && M >= 16u &&
            p.ldc == 0u && p.c_col_offset == 0u &&
            (qs_policy_.tier != QsTier::Off || p.qs_act_levels > 0u)) {
            const uint32_t planes = qs_resolve_i8_planes(qs_policy_, M, p.qs_role, N, p.qs_act_levels);
            const uint32_t nb16 = K >> 4u;
            const std::size_t total_blk16 = static_cast<std::size_t>(M) * nb16;
            const std::size_t q_bytes = static_cast<std::size_t>(planes) * total_blk16 * 16u;
            const std::size_t d_bytes = static_cast<std::size_t>(planes) * total_blk16 * sizeof(float);
            if (!qs_a_i8_q_ || qs_a_i8_q_->size_bytes() < q_bytes) {
                auto qb = allocate(q_bytes, MemDomain::DeviceLocal);
                if (!qb) return qb.status();
                qs_a_i8_q_ = std::move(*qb);
                qs_a_i8_src_ = nullptr;
            }
            if (!qs_a_i8_d_ || qs_a_i8_d_->size_bytes() < d_bytes) {
                auto db = allocate(d_bytes, MemDomain::DeviceLocal);
                if (!db) return db.status();
                qs_a_i8_d_ = std::move(*db);
                qs_a_i8_src_ = nullptr;
            }
            const bool cache_hit = p.reuse_a_preq && qs_a_i8_src_ == ap &&
                                   qs_a_i8_m_ == M && qs_a_i8_k_ == K &&
                                   qs_a_i8_planes_ == planes &&
                                   static_cast<const void*>(cp) != static_cast<const void*>(ap);
            auto* aq = static_cast<int8_t*>(qs_a_i8_q_->native_handle());
            auto* ad = static_cast<float*>(qs_a_i8_d_->native_handle());
            if (!cache_hit) {
                q_.parallel_for(sycl::range<1>(total_blk16), [=](sycl::id<1> idx) {
                    const std::size_t blk = idx[0];
                    const float* x = ap + blk * 16u;
                    float am0 = 0.0f;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const float av = sycl::fabs(x[j]);
                        if (av > am0) am0 = av;
                    }
                    const float d0 = am0 * (1.0f / 127.0f);
                    const float inv0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
                    int8_t* q0 = aq + blk * 16u;
                    float res[16];
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        int qv = static_cast<int>(sycl::rint(x[j] * inv0));
                        if (qv > 127) qv = 127;
                        else if (qv < -127) qv = -127;
                        q0[j] = static_cast<int8_t>(qv);
                        res[j] = x[j] - static_cast<float>(qv) * d0;
                    }
                    ad[blk] = d0;
                    if (planes >= 2u) {
                        float am1 = 0.0f;
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            const float av = sycl::fabs(res[j]);
                            if (av > am1) am1 = av;
                        }
                        const float d1 = am1 * (1.0f / 127.0f);
                        const float inv1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
                        int8_t* q1 = aq + (total_blk16 + blk) * 16u;
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            int qv = static_cast<int>(sycl::rint(res[j] * inv1));
                            if (qv > 127) qv = 127;
                            else if (qv < -127) qv = -127;
                            q1[j] = static_cast<int8_t>(qv);
                        }
                        ad[total_blk16 + blk] = d1;
                    }
                });
                if (static_cast<const void*>(cp) != static_cast<const void*>(ap)) {
                    qs_a_i8_src_ = ap;
                    qs_a_i8_m_ = M;
                    qs_a_i8_k_ = K;
                    qs_a_i8_planes_ = planes;
                } else {
                    qs_a_i8_src_ = nullptr;
                }
            }
            if (static_cast<const void*>(cp) == qs_a_i8_src_) qs_a_i8_src_ = nullptr;
            const bool is_split = (p.b_dtype == DType::NVFP4_SPLIT);
            constexpr uint32_t kWg = 64u;
            constexpr uint32_t kRowsPass = 4u;
            const uint32_t m_passes = (M + kRowsPass - 1u) / kRowsPass;
            const uint32_t nb64 = K >> 6u;
            const uint32_t nib_cols = K >> 1u;
            const std::size_t split_rb = static_cast<std::size_t>(nib_cols) + nb16;
            q_.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(m_passes) * N, kWg),
                                  sycl::range<2>(1, kWg)),
                [=](sycl::nd_item<2> item) {
                    const uint32_t grp_id = static_cast<uint32_t>(item.get_group(0));
                    const uint32_t lid = static_cast<uint32_t>(item.get_local_id(1));
                    const uint32_t col = grp_id % N;
                    const uint32_t m0 = (grp_id / N) * kRowsPass;
                    const uint32_t mp = (M - m0 < kRowsPass) ? (M - m0) : kRowsPass;
                    auto nib_to_i8_x2 = [](uint32_t nib) noexcept -> int32_t {
                        const int32_t mag = static_cast<int32_t>((0xC8643210u >> ((nib & 7u) * 4u)) & 0x0Fu);
                        return (nib & 8u) ? -mag : mag;
                    };
                    float acc[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t blk16 = lid; blk16 < nb16; blk16 += kWg) {
                        int32_t w_i8[16];
                        float w_sc = 0.0f;
                        if (!is_split) {
                            const uint32_t blk64 = blk16 >> 2u;
                            const uint32_t sb = blk16 & 3u;
                            const auto* pblk = reinterpret_cast<const uint32_t*>(bp) +
                                               (static_cast<std::size_t>(col) * nb64 + blk64) * 10u;
                            float d_blk = 0.0f;
                            std::memcpy(&d_blk, &pblk[0], sizeof(d_blk));
                            w_sc = 0.5f * d_blk * fp8_e4m3_to_f32(static_cast<uint8_t>((pblk[1] >> (sb * 8u)) & 0x7Fu));
                            const uint32_t w0 = pblk[2u + (sb << 1u) + 0u];
                            const uint32_t w1 = pblk[2u + (sb << 1u) + 1u];
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                w_i8[j]      = nib_to_i8_x2((w0 >> (j * 4u)) & 0x0Fu);
                                w_i8[8u + j] = nib_to_i8_x2((w1 >> (j * 4u)) & 0x0Fu);
                            }
                        } else {
                            const uint8_t* br = bp + static_cast<std::size_t>(col) * split_rb;
                            w_sc = 0.5f * fp8_e4m3_to_f32(br[nib_cols + blk16] & 0x7Fu);
                            const uint8_t* np = br + static_cast<std::size_t>(blk16) * 8u;
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint8_t pk = np[j];
                                w_i8[2u * j + 0u] = nib_to_i8_x2(pk & 0x0Fu);
                                w_i8[2u * j + 1u] = nib_to_i8_x2(pk >> 4u);
                            }
                        }
                        for (uint32_t r = 0u; r < mp; ++r) {
                            const std::size_t a_blk = static_cast<std::size_t>(m0 + r) * nb16 + blk16;
                            const int8_t* q0 = aq + a_blk * 16u;
                            int32_t dp0 = 0;
                            for (uint32_t j = 0u; j < 16u; ++j) dp0 += static_cast<int32_t>(q0[j]) * w_i8[j];
                            acc[r] += (w_sc * ad[a_blk]) * static_cast<float>(dp0);
                            if (planes >= 2u) {
                                const int8_t* q1 = aq + (total_blk16 + a_blk) * 16u;
                                int32_t dp1 = 0;
                                for (uint32_t j = 0u; j < 16u; ++j) dp1 += static_cast<int32_t>(q1[j]) * w_i8[j];
                                acc[r] += (w_sc * ad[total_blk16 + a_blk]) * static_cast<float>(dp1);
                            }
                        }
                    }
                    auto grp = item.get_group();
                    for (uint32_t r = 0u; r < mp; ++r) {
                        const float tot = sycl::reduce_over_group(grp, acc[r], sycl::plus<float>{});
                        if (lid == 0u) {
                            const std::size_t oi = static_cast<std::size_t>(m0 + r) * N + col;
                            cp[oi] = (beta == 0.0f) ? (alpha * tot) : (alpha * tot + beta * cp[oi]);
                        }
                    }
                });
            return Status::ok();
        }

        // Native SmoothQuant W8A8 SYCL path: direct S8 x S8 -> S32 accumulation with F32[N] row scales.
        if (p.b_dtype == DType::I8 && p.w8a8_act_mode != W8A8ActMode::None) {
            if (!p.b_row_scales || !p.trans_b) {
                return Status::invalid_argument("xpu W8A8 op_gemm requires trans_b=true and b_row_scales");
            }
            const std::size_t q_bytes = static_cast<std::size_t>(M) * K;
            const std::size_t s_bytes = static_cast<std::size_t>(M) * sizeof(float);
            if (!w8a8_a_i8_ || w8a8_a_i8_->size_bytes() < q_bytes) {
                auto qb = allocate(q_bytes, MemDomain::DeviceLocal);
                if (!qb) return qb.status();
                w8a8_a_i8_ = std::move(*qb);
                w8a8_a_src_ = nullptr;
            }
            if (!w8a8_a_sc_ || w8a8_a_sc_->size_bytes() < s_bytes) {
                auto sb = allocate(s_bytes, MemDomain::DeviceLocal);
                if (!sb) return sb.status();
                w8a8_a_sc_ = std::move(*sb);
                w8a8_a_src_ = nullptr;
            }
            uint32_t sbits = 0u;
            std::memcpy(&sbits, &p.a_static_scale, sizeof(sbits));
            const bool cache_hit = p.reuse_a_preq && w8a8_a_src_ == ap &&
                                   w8a8_a_m_ == M && w8a8_a_k_ == K &&
                                   w8a8_a_mode_ == p.w8a8_act_mode &&
                                   w8a8_a_policy_ == p.a_scale_policy_id &&
                                   w8a8_a_sbits_ == sbits;
            auto* aq = static_cast<int8_t*>(w8a8_a_i8_->native_handle());
            auto* as = static_cast<float*>(w8a8_a_sc_->native_handle());
            if (!cache_hit) {
                const uint32_t mode_u = static_cast<uint32_t>(p.w8a8_act_mode);
                const float stat_s = p.a_static_scale;
                constexpr std::size_t kQWg = 64;
                q_.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(M) * kQWg, kQWg),
                                [=](sycl::nd_item<1> item) {
                    const uint32_t row = static_cast<uint32_t>(item.get_group(0));
                    const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
                    const float* a_row = ap + static_cast<std::size_t>(row) * K;
                    int8_t* q_row = aq + static_cast<std::size_t>(row) * K;
                    float sc = 0.0f;
                    float inv_s = 0.0f;
                    if (mode_u == 2u) {
                        sc = stat_s;
                        inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    } else {
                        float lmax = 0.0f;
                        for (uint32_t k = lid; k < K; k += kQWg) {
                            lmax = sycl::fmax(lmax, sycl::fabs(a_row[k]));
                        }
                        const float amax = sycl::reduce_over_group(item.get_group(), lmax, sycl::maximum<float>{});
                        if (amax > 0.0f) {
                            sc = amax * (1.0f / 127.0f);
                            inv_s = 127.0f / amax;
                        }
                    }
                    if (lid == 0u) as[row] = sc;
                    if (inv_s == 0.0f) {
                        for (uint32_t k = lid; k < K; k += kQWg) q_row[k] = 0;
                    } else {
                        for (uint32_t k = lid; k < K; k += kQWg) {
                            const int32_t qv = sycl::clamp(static_cast<int32_t>(sycl::rint(a_row[k] * inv_s)), -127, 127);
                            q_row[k] = static_cast<int8_t>(qv);
                        }
                    }
                });
                if (cp != ap) {
                    w8a8_a_src_ = ap;
                    w8a8_a_m_ = M;
                    w8a8_a_k_ = K;
                    w8a8_a_mode_ = p.w8a8_act_mode;
                    w8a8_a_policy_ = p.a_scale_policy_id;
                    w8a8_a_sbits_ = sbits;
                }
            }
            const auto* bi8 = reinterpret_cast<const int8_t*>(bp);
            const auto* bsc = static_cast<const float*>(p.b_row_scales->native_handle());
            const uint32_t stride = (p.ldc > 0u) ? p.ldc : N;
            const uint32_t col_off = p.c_col_offset;
            if ((K & 3u) == 0u && M >= 4u) {
                // High-throughput Gen12/Xe SIMD8 SLM-tiled DP4A W8A8 GEMM (BM=16, BN=4, 8x8 WG = 8 SIMD8 subgroups):
                // - 4 KB SLM caches 16 rows x 256 int8s of A, reused across 32 output columns (8 subgroups x 4 cols)
                // - Branchless 2x-unrolled inner K-loop with hardware int8x4 dot_acc (dp4a)
                // - ZERO epilogue workgroup barriers: register-only sub_group reduce_over_group!
                constexpr uint32_t kBM = 16u;
                constexpr uint32_t kBN = 4u;
                constexpr uint32_t kWgX = 8u;
                constexpr uint32_t kWgY = 8u;
                constexpr uint32_t kTileW = 64u;
                const uint32_t k_u32 = K >> 2u;
                const uint32_t gm_blks = (M + kBM - 1u) / kBM;
                const uint32_t gn_blks = (N + (kWgY * kBN) - 1u) / (kWgY * kBN);
                const auto* aq32 = reinterpret_cast<const uint32_t*>(aq);
                const auto* b32  = reinterpret_cast<const uint32_t*>(bi8);
                q_.submit([&](sycl::handler& h) {
                    sycl::local_accessor<uint32_t, 1> sAq(sycl::range<1>(kBM * kTileW), h);
                    h.parallel_for(
                        sycl::nd_range<2>(sycl::range<2>(gm_blks * kWgY, gn_blks * kWgX),
                                          sycl::range<2>(kWgY, kWgX)),
                        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(8)]] {
                            const uint32_t ly = static_cast<uint32_t>(item.get_local_id(0));
                            const uint32_t lx = static_cast<uint32_t>(item.get_local_id(1));
                            const uint32_t tid = ly * kWgX + lx;
                            const uint32_t m_base = static_cast<uint32_t>(item.get_group(0)) * kBM;
                            const uint32_t col0 = (static_cast<uint32_t>(item.get_group(1)) * kWgY + ly) * kBN;
                            const bool ok0 = (col0 < N);
                            const bool ok1 = (col0 + 1u < N);
                            const bool ok2 = (col0 + 2u < N);
                            const bool ok3 = (col0 + 3u < N);
                            const uint32_t c0s = ok0 ? col0 : (N - 1u);
                            const std::size_t b0 = static_cast<std::size_t>(c0s) * k_u32;
                            const std::size_t b1 = ok1 ? (b0 + k_u32) : b0;
                            const std::size_t b2 = ok2 ? (b0 + 2u * k_u32) : b0;
                            const std::size_t b3 = ok3 ? (b0 + 3u * k_u32) : b0;

                            int32_t acc0[kBM], acc1[kBM], acc2[kBM], acc3[kBM];
                            #pragma unroll
                            for (uint32_t m = 0u; m < kBM; ++m) {
                                acc0[m] = 0; acc1[m] = 0; acc2[m] = 0; acc3[m] = 0;
                            }

                            for (uint32_t k0 = 0u; k0 < k_u32; k0 += kTileW) {
                                const uint32_t nw = sycl::min(kTileW, k_u32 - k0);
                                for (uint32_t idx = tid; idx < kBM * kTileW; idx += kWgX * kWgY) {
                                    const uint32_t mm = idx >> 6u;
                                    const uint32_t lo = idx & 63u;
                                    if (lo < nw) {
                                        const uint32_t mr = sycl::min(m_base + mm, M - 1u);
                                        sAq[idx] = aq32[static_cast<std::size_t>(mr) * k_u32 + k0 + lo];
                                    }
                                }
                                sycl::group_barrier(item.get_group());
                                uint32_t kw = lx;
                                for (; kw + kWgX < nw; kw += 2u * kWgX) {
                                    const uint32_t gka = k0 + kw;
                                    const uint32_t gkb = gka + kWgX;
                                    const uint32_t w0a = b32[b0 + gka], w0b = b32[b0 + gkb];
                                    const uint32_t w1a = b32[b1 + gka], w1b = b32[b1 + gkb];
                                    const uint32_t w2a = b32[b2 + gka], w2b = b32[b2 + gkb];
                                    const uint32_t w3a = b32[b3 + gka], w3b = b32[b3 + gkb];
                                    #pragma unroll
                                    for (uint32_t m = 0u; m < kBM; ++m) {
                                        const uint32_t sa_off = (m << 6u) + kw;
                                        const uint32_t aaa = sAq[sa_off];
                                        const uint32_t aab = sAq[sa_off + kWgX];
                                        acc0[m] = xpu_dp4a_s8(w0b, aab, xpu_dp4a_s8(w0a, aaa, acc0[m]));
                                        acc1[m] = xpu_dp4a_s8(w1b, aab, xpu_dp4a_s8(w1a, aaa, acc1[m]));
                                        acc2[m] = xpu_dp4a_s8(w2b, aab, xpu_dp4a_s8(w2a, aaa, acc2[m]));
                                        acc3[m] = xpu_dp4a_s8(w3b, aab, xpu_dp4a_s8(w3a, aaa, acc3[m]));
                                    }
                                }
                                for (; kw < nw; kw += kWgX) {
                                    const uint32_t gk = k0 + kw;
                                    const uint32_t w0 = b32[b0 + gk];
                                    const uint32_t w1 = b32[b1 + gk];
                                    const uint32_t w2 = b32[b2 + gk];
                                    const uint32_t w3 = b32[b3 + gk];
                                    #pragma unroll
                                    for (uint32_t m = 0u; m < kBM; ++m) {
                                        const uint32_t aa = sAq[(m << 6u) + kw];
                                        acc0[m] = xpu_dp4a_s8(w0, aa, acc0[m]);
                                        acc1[m] = xpu_dp4a_s8(w1, aa, acc1[m]);
                                        acc2[m] = xpu_dp4a_s8(w2, aa, acc2[m]);
                                        acc3[m] = xpu_dp4a_s8(w3, aa, acc3[m]);
                                    }
                                }
                                if (k0 + kTileW < k_u32) sycl::group_barrier(item.get_group());
                            }

                            auto sg = item.get_sub_group();
                            const float bs0 = ok0 ? bsc[col0] : 0.0f;
                            const float bs1 = ok1 ? bsc[col0 + 1u] : 0.0f;
                            const float bs2 = ok2 ? bsc[col0 + 2u] : 0.0f;
                            const float bs3 = ok3 ? bsc[col0 + 3u] : 0.0f;
                            for (uint32_t m = 0u; m < kBM; ++m) {
                                const uint32_t mr = m_base + m;
                                if (mr >= M) break;
                                const int32_t s0 = sycl::reduce_over_group(sg, acc0[m], sycl::plus<int32_t>{});
                                const int32_t s1 = sycl::reduce_over_group(sg, acc1[m], sycl::plus<int32_t>{});
                                const int32_t s2 = sycl::reduce_over_group(sg, acc2[m], sycl::plus<int32_t>{});
                                const int32_t s3 = sycl::reduce_over_group(sg, acc3[m], sycl::plus<int32_t>{});
                                if (lx == 0u && ok0) {
                                    const float sc = alpha * as[mr];
                                    const std::size_t oi = static_cast<std::size_t>(mr) * stride + col_off + col0;
                                    const float v0 = sc * bs0 * static_cast<float>(s0);
                                    cp[oi] = (beta == 0.0f) ? v0 : (v0 + beta * cp[oi]);
                                    if (ok1) { const float v1 = sc * bs1 * static_cast<float>(s1); cp[oi + 1u] = (beta == 0.0f) ? v1 : (v1 + beta * cp[oi + 1u]); }
                                    if (ok2) { const float v2 = sc * bs2 * static_cast<float>(s2); cp[oi + 2u] = (beta == 0.0f) ? v2 : (v2 + beta * cp[oi + 2u]); }
                                    if (ok3) { const float v3 = sc * bs3 * static_cast<float>(s3); cp[oi + 3u] = (beta == 0.0f) ? v3 : (v3 + beta * cp[oi + 3u]); }
                                }
                            }
                        });
                });
            } else if ((K & 3u) == 0u) {
                // Fast packed 4-byte decode path (M=1..3): 4 columns per 16-thread workgroup
                constexpr std::size_t kWg = 16;
                const uint32_t k_u32 = K >> 2u;
                const uint32_t n_grp = (N + 3u) / 4u;
                const auto* aq32 = reinterpret_cast<const uint32_t*>(aq);
                const auto* b32  = reinterpret_cast<const uint32_t*>(bi8);
                q_.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(M) * n_grp * kWg, kWg), [=](sycl::nd_item<1> item) {
                    const std::size_t idx = item.get_group(0);
                    const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
                    const uint32_t m = static_cast<uint32_t>(idx / n_grp);
                    const uint32_t col0 = static_cast<uint32_t>(idx % n_grp) * 4u;
                    const bool ok1 = (col0 + 1u < N), ok2 = (col0 + 2u < N), ok3 = (col0 + 3u < N);
                    const uint32_t* ar = aq32 + static_cast<std::size_t>(m) * k_u32;
                    const uint32_t* br0 = b32 + static_cast<std::size_t>(col0) * k_u32;
                    const uint32_t* br1 = ok1 ? (br0 + k_u32) : br0;
                    const uint32_t* br2 = ok2 ? (br0 + 2u * k_u32) : br0;
                    const uint32_t* br3 = ok3 ? (br0 + 3u * k_u32) : br0;
                    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    for (uint32_t kw = lid; kw < k_u32; kw += kWg) {
                        const uint32_t av = ar[kw];
                        a0 = xpu_dp4a_s8(br0[kw], av, a0);
                        a1 = xpu_dp4a_s8(br1[kw], av, a1);
                        a2 = xpu_dp4a_s8(br2[kw], av, a2);
                        a3 = xpu_dp4a_s8(br3[kw], av, a3);
                    }
                    a0 = sycl::reduce_over_group(item.get_group(), a0, sycl::plus<int32_t>{});
                    a1 = sycl::reduce_over_group(item.get_group(), a1, sycl::plus<int32_t>{});
                    a2 = sycl::reduce_over_group(item.get_group(), a2, sycl::plus<int32_t>{});
                    a3 = sycl::reduce_over_group(item.get_group(), a3, sycl::plus<int32_t>{});
                    if (lid == 0u) {
                        const float sc = alpha * as[m];
                        const std::size_t oi = static_cast<std::size_t>(m) * stride + col_off + col0;
                        const float v0 = sc * bsc[col0] * static_cast<float>(a0);
                        cp[oi] = (beta == 0.0f) ? v0 : (v0 + beta * cp[oi]);
                        if (ok1) { const float v1 = sc * bsc[col0 + 1u] * static_cast<float>(a1); cp[oi + 1u] = (beta == 0.0f) ? v1 : (v1 + beta * cp[oi + 1u]); }
                        if (ok2) { const float v2 = sc * bsc[col0 + 2u] * static_cast<float>(a2); cp[oi + 2u] = (beta == 0.0f) ? v2 : (v2 + beta * cp[oi + 2u]); }
                        if (ok3) { const float v3 = sc * bsc[col0 + 3u] * static_cast<float>(a3); cp[oi + 3u] = (beta == 0.0f) ? v3 : (v3 + beta * cp[oi + 3u]); }
                    }
                });
            } else {
                constexpr std::size_t kWg = 16;
                const std::size_t total_out = static_cast<std::size_t>(M) * N;
                q_.parallel_for(sycl::nd_range<1>(total_out * kWg, kWg), [=](sycl::nd_item<1> item) {
                    const std::size_t idx = item.get_group(0);
                    const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
                    const uint32_t m = static_cast<uint32_t>(idx / N);
                    const uint32_t n = static_cast<uint32_t>(idx % N);
                    const int8_t* ar = aq + static_cast<std::size_t>(m) * K;
                    const int8_t* br = bi8 + static_cast<std::size_t>(n) * K;
                    int32_t acc = 0;
                    for (uint32_t k = lid; k < K; k += kWg) {
                        acc += static_cast<int32_t>(ar[k]) * static_cast<int32_t>(br[k]);
                    }
                    const int32_t sum = sycl::reduce_over_group(item.get_group(), acc, sycl::plus<int32_t>{});
                    if (lid == 0u) {
                        const std::size_t oi = static_cast<std::size_t>(m) * stride + col_off + n;
                        const float val = alpha * as[m] * bsc[n] * static_cast<float>(sum);
                        cp[oi] = (beta == 0.0f) ? val : (val + beta * cp[oi]);
                    }
                });
            }
            if (cp == w8a8_a_src_) w8a8_a_src_ = nullptr;
            return Status::ok();
        }

        const int rad_ty = dtype_to_rad_ggml(p.b_dtype);
        if (rad_ty >= 0) {
            const std::size_t rb = dtype_nbytes(p.b_dtype, K);
            const uint32_t stride = (p.ldc > 0u) ? p.ldc : N;
            const uint32_t col_off = p.c_col_offset;
            if (p.trans_b && (K & 31u) == 0u && rad_ggml_uses_q8_1(rad_ty)) {
                RadGgmlQ8_1* xq8 = nullptr;
                Status qst = ensure_ggml_q8_1_xpu(ap, M, K, p.reuse_a_preq, cp, xq8);
                if (!qst) return qst;
                switch (rad_ty) {
                    case RAD_GG_Q4_0:    launch_ggml_gemm_q8_1_xpu<RAD_GG_Q4_0>   (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_Q4_1:    launch_ggml_gemm_q8_1_xpu<RAD_GG_Q4_1>   (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_Q5_0:    launch_ggml_gemm_q8_1_xpu<RAD_GG_Q5_0>   (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_Q5_1:    launch_ggml_gemm_q8_1_xpu<RAD_GG_Q5_1>   (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_Q8_0:    launch_ggml_gemm_q8_1_xpu<RAD_GG_Q8_0>   (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_IQ4_NL:  launch_ggml_gemm_q8_1_xpu<RAD_GG_IQ4_NL> (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_Q2_K:    launch_ggml_gemm_q8_1_xpu<RAD_GG_Q2_K>   (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_Q3_K:    launch_ggml_gemm_q8_1_xpu<RAD_GG_Q3_K>   (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_Q4_K:    launch_ggml_gemm_q8_1_xpu<RAD_GG_Q4_K>   (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_Q5_K:    launch_ggml_gemm_q8_1_xpu<RAD_GG_Q5_K>   (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_Q6_K:    launch_ggml_gemm_q8_1_xpu<RAD_GG_Q6_K>   (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_IQ4_XS:  launch_ggml_gemm_q8_1_xpu<RAD_GG_IQ4_XS> (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_IQ2_XXS: launch_ggml_gemm_q8_1_xpu<RAD_GG_IQ2_XXS>(xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_IQ2_XS:  launch_ggml_gemm_q8_1_xpu<RAD_GG_IQ2_XS> (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_IQ2_S:   launch_ggml_gemm_q8_1_xpu<RAD_GG_IQ2_S>  (xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    case RAD_GG_IQ3_XXS: launch_ggml_gemm_q8_1_xpu<RAD_GG_IQ3_XXS>(xq8, bp, cp, M, N, K, rb, stride, col_off, alpha, beta); break;
                    default: break;
                }
                if (cp == ggml_a_src_) ggml_a_src_ = nullptr;
                return Status::ok();
            }
            switch (rad_ty) {
                case RAD_GG_Q4_0:    launch_ggml_gemm_xpu<RAD_GG_Q4_0>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q4_1:    launch_ggml_gemm_xpu<RAD_GG_Q4_1>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q5_0:    launch_ggml_gemm_xpu<RAD_GG_Q5_0>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q5_1:    launch_ggml_gemm_xpu<RAD_GG_Q5_1>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q8_0:    launch_ggml_gemm_xpu<RAD_GG_Q8_0>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ4_NL:  launch_ggml_gemm_xpu<RAD_GG_IQ4_NL>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q2_K:    launch_ggml_gemm_xpu<RAD_GG_Q2_K>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q3_K:    launch_ggml_gemm_xpu<RAD_GG_Q3_K>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q4_K:    launch_ggml_gemm_xpu<RAD_GG_Q4_K>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q5_K:    launch_ggml_gemm_xpu<RAD_GG_Q5_K>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_Q6_K:    launch_ggml_gemm_xpu<RAD_GG_Q6_K>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ4_XS:  launch_ggml_gemm_xpu<RAD_GG_IQ4_XS>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ2_XXS: launch_ggml_gemm_xpu<RAD_GG_IQ2_XXS>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ2_XS:  launch_ggml_gemm_xpu<RAD_GG_IQ2_XS>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ2_S:   launch_ggml_gemm_xpu<RAD_GG_IQ2_S>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ3_XXS: launch_ggml_gemm_xpu<RAD_GG_IQ3_XXS>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ3_S:   launch_ggml_gemm_xpu<RAD_GG_IQ3_S>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ1_S:   launch_ggml_gemm_xpu<RAD_GG_IQ1_S>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                case RAD_GG_IQ1_M:   launch_ggml_gemm_xpu<RAD_GG_IQ1_M>(ap, bp, cp, M, N, K, rb, alpha, beta); return Status::ok();
                default: break;
            }
        }

        const bool tb = p.trans_b;
        const DType dt = p.b_dtype;
        constexpr std::size_t kWg = 16;
        constexpr uint32_t kRowsPass = 4;
        const uint32_t m_passes = (M + kRowsPass - 1u) / kRowsPass;
        q_.parallel_for(sycl::nd_range<2>({m_passes, static_cast<std::size_t>(N) * kWg}, {1, kWg}),
                        [=](sycl::nd_item<2> item) {
            const uint32_t m0 = static_cast<uint32_t>(item.get_group(0)) * kRowsPass;
            const uint32_t col = static_cast<uint32_t>(item.get_group(1));
            const uint32_t lid = static_cast<uint32_t>(item.get_local_id(1));
            const uint32_t mp = (M - m0 < kRowsPass) ? (M - m0) : kRowsPass;
            float acc[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};

            if (dt == DType::F32) {
                const auto* bf = reinterpret_cast<const float*>(bp);
                for (uint32_t k = lid; k < K; k += kWg) {
                    const float bv = tb ? bf[static_cast<std::size_t>(col) * K + k]
                                        : bf[static_cast<std::size_t>(k) * N + col];
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += ap[static_cast<std::size_t>(m0 + r) * K + k] * bv;
                }
            } else if (dt == DType::F16) {
                const auto* bh = reinterpret_cast<const uint16_t*>(bp) + static_cast<std::size_t>(col) * K;
                for (uint32_t k = lid; k < K; k += kWg) {
                    const float bv = f16_bits_to_f32(bh[k]);
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += ap[static_cast<std::size_t>(m0 + r) * K + k] * bv;
                }
            } else if (dt == DType::BF16) {
                const auto* bh = reinterpret_cast<const uint16_t*>(bp) + static_cast<std::size_t>(col) * K;
                for (uint32_t k = lid; k < K; k += kWg) {
                    const float bv = bf16_bits_to_f32(bh[k]);
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += ap[static_cast<std::size_t>(m0 + r) * K + k] * bv;
                }
            } else if (dt == DType::FP8_E4M3) {
                const uint8_t* br = bp + static_cast<std::size_t>(col) * K;
                for (uint32_t k = lid; k < K; k += kWg) {
                    const float bv = fp8_e4m3_to_f32(br[k]);
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += ap[static_cast<std::size_t>(m0 + r) * K + k] * bv;
                }
            } else if (dt == DType::I8) {
                const int8_t* br = reinterpret_cast<const int8_t*>(bp) + static_cast<std::size_t>(col) * K;
                for (uint32_t k = lid; k < K; k += kWg) {
                    const float bv = static_cast<float>(br[k]);
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += ap[static_cast<std::size_t>(m0 + r) * K + k] * bv;
                }
            } else if (dt == DType::MXFP8) {
                const uint32_t nb = K >> 5;
                const uint8_t* br = bp + static_cast<std::size_t>(col) * (K + nb);
                const uint8_t* sc_row = br + K;
                for (uint32_t blk = lid; blk < nb; blk += kWg) {
                    const uint8_t e = sc_row[blk];
                    float sc = 0.0f;
                    if (e != 0xFFu) {
                        const uint32_t ebits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
                        std::memcpy(&sc, &ebits, sizeof(sc));
                    }
                    float s[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const uint32_t kk = (blk << 5) + j;
                        const float fv = fp8_e4m3_to_f32(br[kk]);
                        for (uint32_t r = 0; r < mp; ++r) s[r] += ap[static_cast<std::size_t>(m0 + r) * K + kk] * fv;
                    }
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += s[r] * sc;
                }
            } else if (dt == DType::NVFP4) {
                const uint32_t nb64 = K >> 6;
                const auto* bw = reinterpret_cast<const uint32_t*>(bp) + static_cast<std::size_t>(col) * nb64 * 10u;
                for (uint32_t blk = lid; blk < nb64; blk += kWg) {
                    const uint32_t* pblk = bw + blk * 10u;
                    float d_blk = 0.0f;
                    std::memcpy(&d_blk, &pblk[0], sizeof(d_blk));
                    const uint32_t sp = pblk[1];
                    float bsum[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t sb = 0; sb < 4u; ++sb) {
                        const float sc = fp8_e4m3_to_f32(static_cast<uint8_t>((sp >> (sb * 8u)) & 0x7Fu));
                        const uint32_t kb = (blk << 6) + (sb << 4);
                        float s[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (uint32_t g = 0; g < 2u; ++g) {
                            const uint32_t w = pblk[2u + (sb << 1) + g];
                            for (uint32_t j = 0; j < 8u; ++j) {
                                const float qv = fp4_e2m1_to_f32((w >> (j * 4u)) & 0x0Fu);
                                const uint32_t kk = kb + (g << 3) + j;
                                for (uint32_t r = 0; r < mp; ++r) s[r] += ap[static_cast<std::size_t>(m0 + r) * K + kk] * qv;
                            }
                        }
                        for (uint32_t r = 0; r < mp; ++r) bsum[r] += s[r] * sc;
                    }
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += bsum[r] * d_blk;
                }
            } else if (dt == DType::NVFP4_SPLIT) {
                const uint32_t nb16 = K >> 4;
                const uint32_t nib_cols = K >> 1;
                const uint8_t* br = bp + static_cast<std::size_t>(col) * (nib_cols + nb16);
                const uint8_t* sc_row = br + nib_cols;
                for (uint32_t blk = lid; blk < nb16; blk += kWg) {
                    const float sc = fp8_e4m3_to_f32(sc_row[blk] & 0x7Fu);
                    float s[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t j = 0; j < 8u; ++j) {
                        const uint8_t pk = br[(blk << 3) + j];
                        const float q0 = fp4_e2m1_to_f32(pk & 0x0Fu);
                        const float q1 = fp4_e2m1_to_f32(pk >> 4);
                        const uint32_t k0 = (blk << 4) + (j << 1);
                        for (uint32_t r = 0; r < mp; ++r) {
                            const float* ar = ap + static_cast<std::size_t>(m0 + r) * K;
                            s[r] += ar[k0] * q0 + ar[k0 + 1u] * q1;
                        }
                    }
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += s[r] * sc;
                }
            } else if (dt == DType::MXFP4) {
                const uint32_t nb = K >> 5;
                const uint8_t* br = bp + static_cast<std::size_t>(col) * nb * 17u;
                for (uint32_t blk = lid; blk < nb; blk += kWg) {
                    const uint8_t* pblk = br + blk * 17u;
                    const uint8_t e = pblk[0];
                    float sc = 0.0f;
                    if (e != 0xFFu) {
                        const uint32_t ebits = (e < 2u) ? (0x00400000u << e) : (static_cast<uint32_t>(e) << 23);
                        std::memcpy(&sc, &ebits, sizeof(sc));
                    }
                    float s[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint8_t pk = pblk[1u + j];
                        const float q0 = fp4_e2m1_to_f32(pk & 0x0Fu);
                        const float q1 = fp4_e2m1_to_f32(pk >> 4);
                        const uint32_t k0 = (blk << 5) + j;
                        const uint32_t k1 = k0 + 16u;
                        for (uint32_t r = 0; r < mp; ++r) {
                            const float* ar = ap + static_cast<std::size_t>(m0 + r) * K;
                            s[r] += ar[k0] * q0 + ar[k1] * q1;
                        }
                    }
                    for (uint32_t r = 0; r < mp; ++r) acc[r] += s[r] * sc;
                }
            }

            auto grp = item.get_group();
            for (uint32_t r = 0; r < mp; ++r) {
                const float tot = sycl::reduce_over_group(grp, acc[r], sycl::plus<float>{});
                if (lid == 0) {
                    const std::size_t oi = static_cast<std::size_t>(m0 + r) * N + col;
                    cp[oi] = (beta == 0.0f) ? (alpha * tot) : (alpha * tot + beta * cp[oi]);
                }
            }
        });
        return Status::ok();
    }

    template <int T>
    void launch_ggml_emb_xpu(const uint8_t* tp, const int32_t* ids, float* op,
                             uint32_t tokens, uint32_t hidden_dim, uint32_t vocab_size,
                             std::size_t rb, float scale) {
        const uint32_t units_per_tok = hidden_dim >> 5;
        q_.parallel_for(sycl::range<1>(static_cast<std::size_t>(tokens) * units_per_tok), [=](sycl::id<1> uid) {
            const uint32_t idx = static_cast<uint32_t>(uid);
            const uint32_t t = idx / units_per_tok;
            const uint32_t u = idx % units_per_tok;
            const int32_t tid = ids[t];
            float* dst = op + static_cast<std::size_t>(t) * hidden_dim + (u << 5);
            if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) {
                for (uint32_t j = 0; j < 32u; ++j) dst[j] = 0.0f;
                return;
            }
            float tmp[32];
            rad_ggml_decode32<T>(tp + static_cast<std::size_t>(tid) * rb, static_cast<int>(u), tmp);
            for (uint32_t j = 0; j < 32u; ++j) dst[j] = tmp[j] * scale;
        });
    }

    Status op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                        Buffer& out, const EmbeddingParams& p) override {
        const uint32_t total = p.tokens * p.hidden_dim;
        if (total == 0) return Status::ok();
        const auto* tp = static_cast<const uint8_t*>(table.native_handle());
        const auto* ids = static_cast<const int32_t*>(token_ids.native_handle());
        auto* op = static_cast<float*>(out.native_handle());

        const int rad_ty = dtype_to_rad_ggml(p.weight_dtype);
        if (rad_ty >= 0) {
            const std::size_t rb = dtype_nbytes(p.weight_dtype, p.hidden_dim);
            switch (rad_ty) {
                case RAD_GG_Q4_0:    launch_ggml_emb_xpu<RAD_GG_Q4_0>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q4_1:    launch_ggml_emb_xpu<RAD_GG_Q4_1>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q5_0:    launch_ggml_emb_xpu<RAD_GG_Q5_0>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q5_1:    launch_ggml_emb_xpu<RAD_GG_Q5_1>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q8_0:    launch_ggml_emb_xpu<RAD_GG_Q8_0>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ4_NL:  launch_ggml_emb_xpu<RAD_GG_IQ4_NL>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q2_K:    launch_ggml_emb_xpu<RAD_GG_Q2_K>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q3_K:    launch_ggml_emb_xpu<RAD_GG_Q3_K>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q4_K:    launch_ggml_emb_xpu<RAD_GG_Q4_K>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q5_K:    launch_ggml_emb_xpu<RAD_GG_Q5_K>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_Q6_K:    launch_ggml_emb_xpu<RAD_GG_Q6_K>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ4_XS:  launch_ggml_emb_xpu<RAD_GG_IQ4_XS>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ2_XXS: launch_ggml_emb_xpu<RAD_GG_IQ2_XXS>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ2_XS:  launch_ggml_emb_xpu<RAD_GG_IQ2_XS>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ2_S:   launch_ggml_emb_xpu<RAD_GG_IQ2_S>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ3_XXS: launch_ggml_emb_xpu<RAD_GG_IQ3_XXS>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ3_S:   launch_ggml_emb_xpu<RAD_GG_IQ3_S>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ1_S:   launch_ggml_emb_xpu<RAD_GG_IQ1_S>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                case RAD_GG_IQ1_M:   launch_ggml_emb_xpu<RAD_GG_IQ1_M>(tp, ids, op, p.tokens, p.hidden_dim, p.vocab_size, rb, p.scale); return Status::ok();
                default: break;
            }
        }

        q_.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx_id) {
            const uint32_t idx = static_cast<uint32_t>(idx_id);
            const uint32_t t = idx / p.hidden_dim;
            const uint32_t d = idx % p.hidden_dim;
            const int32_t tid = ids[t];
            if (tid < 0 || static_cast<uint32_t>(tid) >= p.vocab_size) { op[idx] = 0.0f; return; }
            const uint32_t ut = static_cast<uint32_t>(tid);
            float val = 0.0f;
            if (p.weight_dtype == DType::F32) {
                val = reinterpret_cast<const float*>(tp)[static_cast<std::size_t>(ut) * p.hidden_dim + d];
            } else if (p.weight_dtype == DType::F16) {
                val = f16_bits_to_f32(reinterpret_cast<const uint16_t*>(tp)[static_cast<std::size_t>(ut) * p.hidden_dim + d]);
            } else if (p.weight_dtype == DType::BF16) {
                val = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(tp)[static_cast<std::size_t>(ut) * p.hidden_dim + d]);
            } else if (p.weight_dtype == DType::FP8_E4M3) {
                val = fp8_e4m3_to_f32(tp[static_cast<std::size_t>(ut) * p.hidden_dim + d]);
            } else if (p.weight_dtype == DType::I8) {
                val = static_cast<float>(reinterpret_cast<const int8_t*>(tp)[static_cast<std::size_t>(ut) * p.hidden_dim + d]);
            } else if (p.weight_dtype == DType::MXFP8) {
                const uint32_t nb = p.hidden_dim >> 5;
                const uint8_t* rp = tp + static_cast<std::size_t>(ut) * (p.hidden_dim + nb);
                const uint8_t e = rp[p.hidden_dim + (d >> 5)];
                float sc = 0.0f;
                if (e != 0xFFu) {
                    const uint32_t ebits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
                    std::memcpy(&sc, &ebits, sizeof(sc));
                }
                val = fp8_e4m3_to_f32(rp[d]) * sc;
            } else if (p.weight_dtype == DType::NVFP4) {
                const uint32_t nb64 = p.hidden_dim >> 6;
                const auto* bw = reinterpret_cast<const uint32_t*>(tp) + (static_cast<std::size_t>(ut) * nb64 + (d >> 6)) * 10u;
                float d_blk = 0.0f;
                std::memcpy(&d_blk, &bw[0], sizeof(d_blk));
                const uint32_t j = d & 63u;
                const uint32_t sb = j >> 4;
                const float sc = d_blk * fp8_e4m3_to_f32(static_cast<uint8_t>((bw[1] >> (sb * 8u)) & 0x7Fu));
                const uint32_t w = bw[2u + (j >> 3)];
                val = fp4_e2m1_to_f32((w >> ((j & 7u) * 4u)) & 0x0Fu) * sc;
            } else if (p.weight_dtype == DType::NVFP4_SPLIT) {
                const uint32_t nib_cols = p.hidden_dim >> 1;
                const uint32_t nb16 = p.hidden_dim >> 4;
                const uint8_t* rp = tp + static_cast<std::size_t>(ut) * (nib_cols + nb16);
                const uint8_t pk = rp[d >> 1];
                const float sc = fp8_e4m3_to_f32(rp[nib_cols + (d >> 4)] & 0x7Fu);
                val = fp4_e2m1_to_f32(((d & 1u) == 0u) ? (pk & 0x0Fu) : (pk >> 4)) * sc;
            } else if (p.weight_dtype == DType::MXFP4) {
                const uint32_t nb = p.hidden_dim >> 5;
                const uint8_t* bp = tp + (static_cast<std::size_t>(ut) * nb + (d >> 5)) * 17u;
                const uint8_t e = bp[0];
                float sc = 0.0f;
                if (e != 0xFFu) {
                    const uint32_t ebits = (e < 2u) ? (0x00400000u << e) : (static_cast<uint32_t>(e) << 23);
                    std::memcpy(&sc, &ebits, sizeof(sc));
                }
                const uint32_t j = d & 31u;
                const uint8_t pk = bp[1u + (j & 15u)];
                val = fp4_e2m1_to_f32((j < 16u) ? (pk & 0x0Fu) : (pk >> 4)) * sc;
            }
            op[idx] = val * p.scale;
        });
        return Status::ok();
    }

    Status op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                        Buffer& out, const AttentionParams& p) override {
        if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
            return Status::ok();
        }
        const uint32_t k_rht = kv_k_rht_block(p.kv_dtype);
        const uint32_t v_rht = kv_v_rht_block(p.kv_dtype);
        const bool do_k_rht = (k_rht > 0u && p.head_dim >= k_rht && (p.head_dim % k_rht) == 0u);
        const bool do_v_rht = (v_rht > 0u && p.head_dim >= v_rht && (p.head_dim % v_rht) == 0u);
        const uint32_t kv_dt_x = static_cast<uint32_t>(p.kv_dtype);
        const bool hd_std_x = (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u);
        const uint32_t max_kv_x = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
        const uint32_t min_kv_x = (p.sliding_window > 0u && max_kv_x > p.sliding_window) ? (max_kv_x - p.sliding_window) : 0u;
        const bool xpu_sk_native = (p.seq_q == 1u) && (kv_dt_x >= 15u && kv_dt_x <= 20u) &&
                                   hd_std_x && (max_kv_x > min_kv_x) && ((max_kv_x - min_kv_x) >= 128u);
        const bool xpu_pre_native = (p.seq_q >= 2u) && (kv_dt_x >= 15u && kv_dt_x <= 20u) && hd_std_x;
        if ((!do_k_rht && !do_v_rht) || xpu_sk_native || xpu_pre_native || kv_dtype_is_kpc(p.kv_dtype)) {
            return op_attention_impl(q, k, v, out, p);
        }
        const Buffer* q_eff = &q;
        if (do_k_rht) {
            const uint32_t total_qh = p.seq_q * p.n_heads;
            const uint32_t hd = p.head_dim;
            const std::size_t need_b = static_cast<std::size_t>(total_qh) * hd * sizeof(float);
            if (!rht_q_buf_ || rht_q_buf_->size_bytes() < need_b) {
                auto rb = allocate(need_b, MemDomain::DeviceLocal);
                if (!rb) return rb.status();
                rht_q_buf_ = std::move(*rb);
            }
            const auto* q_src = static_cast<const float*>(q.native_handle());
            auto* q_dst = static_cast<float*>(rht_q_buf_->native_handle());
            const uint32_t n_blks = hd / k_rht;
            q_.parallel_for(sycl::range<2>(total_qh, n_blks), [=](sycl::id<2> id) {
                const uint32_t h = static_cast<uint32_t>(id[0]);
                const uint32_t b = static_cast<uint32_t>(id[1]);
                const uint32_t off = b * k_rht;
                const std::size_t base = static_cast<std::size_t>(h) * hd + off;
                float buf[32];
                for (uint32_t i = 0u; i < k_rht; ++i) {
                    const uint32_t d = off + i;
                    float val = q_src[base + i];
                    if (((kXpuKvI4rSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u) val = -val;
                    buf[i] = val;
                }
                for (uint32_t st = 1u; st < k_rht; st <<= 1u) {
                    for (uint32_t i = 0u; i < k_rht; i += (st << 1u)) {
                        for (uint32_t j = 0u; j < st; ++j) {
                            const float u = buf[i + j];
                            const float w = buf[i + j + st];
                            buf[i + j]      = u + w;
                            buf[i + j + st] = u - w;
                        }
                    }
                }
                const float inv = (k_rht == 16u) ? 0.25f : 0.17677669529663688f;
                for (uint32_t i = 0u; i < k_rht; ++i) q_dst[base + i] = buf[i] * inv;
            });
            q_eff = rht_q_buf_.get();
        }
        if (Status st = op_attention_impl(*q_eff, k, v, out, p); !st) return st;
        if (do_v_rht) {
            const uint32_t total_oh = p.seq_q * p.n_heads;
            const uint32_t hd = p.head_dim;
            auto* o_ptr = static_cast<float*>(out.native_handle());
            const uint32_t n_blks = hd / v_rht;
            q_.parallel_for(sycl::range<2>(total_oh, n_blks), [=](sycl::id<2> id) {
                const uint32_t h = static_cast<uint32_t>(id[0]);
                const uint32_t b = static_cast<uint32_t>(id[1]);
                const uint32_t off = b * v_rht;
                const std::size_t base = static_cast<std::size_t>(h) * hd + off;
                float buf[32];
                for (uint32_t i = 0u; i < v_rht; ++i) buf[i] = o_ptr[base + i];
                for (uint32_t st = 1u; st < v_rht; st <<= 1u) {
                    for (uint32_t i = 0u; i < v_rht; i += (st << 1u)) {
                        for (uint32_t j = 0u; j < st; ++j) {
                            const float u = buf[i + j];
                            const float w = buf[i + j + st];
                            buf[i + j]      = u + w;
                            buf[i + j + st] = u - w;
                        }
                    }
                }
                const float inv = (v_rht == 16u) ? 0.25f : 0.17677669529663688f;
                for (uint32_t i = 0u; i < v_rht; ++i) {
                    const uint32_t d = off + i;
                    float val = buf[i] * inv;
                    if (((kXpuKvI4rSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u) val = -val;
                    o_ptr[base + i] = val;
                }
            });
        }
        return Status::ok();
    }

    Status op_attention_impl(const Buffer& q, const Buffer& k, const Buffer& v,
                             Buffer& out, const AttentionParams& p) {
        const auto* qp = static_cast<const float*>(q.native_handle());
        const auto* kp = static_cast<const uint32_t*>(k.native_handle());
        const auto* vp = static_cast<const uint32_t*>(v.native_handle());
        auto* op = static_cast<float*>(out.native_handle());
        const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
        const uint32_t gqa = p.n_heads / p.n_kv_heads;
        const uint32_t kv_dt = static_cast<uint32_t>(p.kv_dtype);
        const uint32_t stride_w = kv_stride_words_xpu(kv_dt, p.head_dim);

        if (kv_dtype_is_kpc(p.kv_dtype)) {
            const uint32_t bits = kv_kpc_bits(p.kv_dtype);
            const int32_t kHalf = 1 << (bits - 1u);
            const auto* kp_b = static_cast<const uint8_t*>(k.native_handle());
            const uint32_t hd = p.head_dim;
            const std::size_t pg_bytes = kv_kpc_page_head_bytes(p.kv_dtype, hd);
            const uint32_t v_stride_w = kv_stride_words_xpu(kv_dt, hd);
            const uint32_t v_sc_w = ((((hd + 31u) >> 5u) * 2u) + 3u) >> 2u;
            const uint32_t v_lo_w = (((hd + 1u) >> 1u) + 3u) >> 2u;
            const uint32_t seq_q = p.seq_q;
            const uint32_t seq_kv = p.seq_kv;
            const uint32_t n_h = p.n_heads;
            const uint32_t n_kvh = p.n_kv_heads;
            const uint32_t pos_off = p.pos_offset;
            const bool causal = p.causal;
            const uint32_t swa = p.sliding_window;
            const float softcap = p.logit_softcap;

            // Fast Split-K decode for seq_q == 1 && span >= 64
            if (seq_q == 1u) {
                const uint32_t max_kv = causal ? std::min<uint32_t>(seq_kv, pos_off + 1u) : seq_kv;
                const uint32_t min_kv = (swa > 0u && max_kv > swa) ? (max_kv - swa) : 0u;
                const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
                const uint32_t p_start = (span > 0u) ? (min_kv >> 5u) : 0u;
                const uint32_t p_end   = (span > 0u) ? ((max_kv + 31u) >> 5u) : 0u;
                const uint32_t n_pages = (p_end > p_start) ? (p_end - p_start) : 0u;
                if (n_pages >= 2u) {
                    const uint32_t num_splits = std::min<uint32_t>(32u, n_pages);
                    const std::size_t po_b = static_cast<std::size_t>(n_h) * num_splits * hd * sizeof(float);
                    const std::size_t ml_b = static_cast<std::size_t>(n_h) * num_splits * 2u * sizeof(float);
                    if (!splitk_po_ || splitk_po_->size_bytes() < po_b) {
                        auto bo = allocate(po_b, MemDomain::DeviceLocal);
                        if (!bo) return bo.status();
                        splitk_po_ = std::move(*bo);
                    }
                    if (!splitk_ml_ || splitk_ml_->size_bytes() < ml_b) {
                        auto bm = allocate(ml_b, MemDomain::DeviceLocal);
                        if (!bm) return bm.status();
                        splitk_ml_ = std::move(*bm);
                    }
                    auto* po_p = static_cast<float*>(splitk_po_->native_handle());
                    auto* ml_p = static_cast<float*>(splitk_ml_->native_handle());
                    const uint32_t pages_per_sp = (n_pages + num_splits - 1u) / num_splits;

                    q_.parallel_for(sycl::range<2>(n_h, num_splits), [=](sycl::id<2> id) {
                        const uint32_t h  = static_cast<uint32_t>(id[0]);
                        const uint32_t sp = static_cast<uint32_t>(id[1]);
                        const uint32_t kv_h = h / gqa;
                        const uint32_t sp_p0 = p_start + sp * pages_per_sp;
                        const uint32_t sp_p1 = (sp_p0 + pages_per_sp < p_end) ? (sp_p0 + pages_per_sp) : p_end;
                        const std::size_t slot = static_cast<std::size_t>(h) * num_splits + sp;
                        if (sp_p0 >= sp_p1) {
                            ml_p[slot * 2u + 0u] = -3.402823466e+38f;
                            ml_p[slot * 2u + 1u] = 0.0f;
                            return;
                        }
                        float q_loc[512], o_loc[512];
                        const float* qh = qp + static_cast<std::size_t>(h) * hd;
                        for (uint32_t d = 0u; d < hd; ++d) { q_loc[d] = qh[d] * scale; o_loc[d] = 0.0f; }
                        float m_run = -3.402823466e+38f, l_run = 0.0f;
                        for (uint32_t pg = sp_p0; pg < sp_p1; ++pg) {
                            const uint8_t* page_ptr = kp_b + (static_cast<std::size_t>(pg) * n_kvh + kv_h) * pg_bytes;
                            const auto* zp_p = reinterpret_cast<const uint16_t*>(page_ptr);
                            const auto* sc_p = reinterpret_cast<const uint16_t*>(page_ptr + static_cast<std::size_t>(hd) * 2u);
                            const auto* lo_b = reinterpret_cast<const uint32_t*>(page_ptr + static_cast<std::size_t>(hd) * 4u);
                            const auto* hi_b = reinterpret_cast<const uint32_t*>(page_ptr + static_cast<std::size_t>(hd) * 20u);
                            float scores[32];
                            for (uint32_t s = 0u; s < 32u; ++s) scores[s] = 0.0f;
                            float base_s = 0.0f;
                            for (uint32_t d = 0u; d < hd; ++d) {
                                const float qd = q_loc[d];
                                base_s = sycl::fma(qd, f16_bits_to_f32(zp_p[d]), base_s);
                                const float qs = qd * f16_bits_to_f32(sc_p[d]);
                                const uint32_t* lr = lo_b + static_cast<std::size_t>(d) * 4u;
                                const uint32_t hi1 = (bits == 5u) ? hi_b[d] : 0u;
                                const uint32_t hi20 = (bits == 6u) ? hi_b[static_cast<std::size_t>(d) * 2u] : 0u;
                                const uint32_t hi21 = (bits == 6u) ? hi_b[static_cast<std::size_t>(d) * 2u + 1u] : 0u;
                                for (uint32_t s = 0u; s < 32u; ++s) {
                                    uint32_t u = (lr[s >> 3u] >> ((s & 7u) * 4u)) & 0x0Fu;
                                    if (bits == 5u) u |= ((hi1 >> s) & 1u) << 4u;
                                    else if (bits == 6u) u |= ((((s < 16u) ? hi20 : hi21) >> ((s & 15u) * 2u)) & 3u) << 4u;
                                    scores[s] = sycl::fma(qs, static_cast<float>(u), scores[s]);
                                }
                            }
                            const uint32_t s_beg = (min_kv > (pg << 5u)) ? (min_kv - (pg << 5u)) : 0u;
                            const uint32_t s_end = ((max_kv - (pg << 5u)) < 32u) ? (max_kv - (pg << 5u)) : 32u;
                            float mp = -3.402823466e+38f;
                            for (uint32_t s = s_beg; s < s_end; ++s) {
                                float sc = scores[s] + base_s;
                                if (softcap > 0.0f) sc = softcap * sycl::tanh(sc / softcap);
                                scores[s] = sc;
                                if (sc > mp) mp = sc;
                            }
                            if (!(mp > -1.0e30f)) continue;
                            const float m_new = sycl::fmax(m_run, mp);
                            const float alpha = (m_run > -1.0e30f) ? sycl::exp(m_run - m_new) : 0.0f;
                            if (alpha != 1.0f) { for (uint32_t d = 0u; d < hd; ++d) o_loc[d] *= alpha; }
                            float ls = 0.0f;
                            for (uint32_t s = s_beg; s < s_end; ++s) {
                                const float w = sycl::exp(scores[s] - m_new);
                                ls += w;
                                const uint32_t tok = (pg << 5u) + s;
                                const uint32_t* vptr = vp + (static_cast<std::size_t>(tok) * n_kvh + kv_h) * v_stride_w;
                                const auto* vsc = reinterpret_cast<const uint16_t*>(vptr);
                                const uint32_t* vlo = vptr + v_sc_w;
                                const uint32_t* vhi = vlo + v_lo_w;
                                for (uint32_t b = 0u; b < ((hd + 31u) >> 5u); ++b) {
                                    const float ws = w * f16_bits_to_f32(vsc[b]);
                                    const uint32_t d0 = b << 5u;
                                    const uint32_t d1 = (d0 + 32u < hd) ? (d0 + 32u) : hd;
                                    for (uint32_t d = d0; d < d1; ++d) {
                                        uint32_t uv = (vlo[d >> 3u] >> ((d & 7u) * 4u)) & 0x0Fu;
                                        if (bits == 5u) uv |= ((vhi[d >> 5u] >> (d & 31u)) & 1u) << 4u;
                                        else if (bits == 6u) uv |= ((vhi[d >> 4u] >> ((d & 15u) * 2u)) & 3u) << 4u;
                                        o_loc[d] = sycl::fma(ws, static_cast<float>(static_cast<int32_t>(uv) - kHalf), o_loc[d]);
                                    }
                                }
                            }
                            m_run = m_new;
                            l_run = sycl::fma(l_run, alpha, ls);
                        }
                        ml_p[slot * 2u + 0u] = (l_run > 0.0f) ? m_run : -3.402823466e+38f;
                        ml_p[slot * 2u + 1u] = l_run;
                        float* po_dst = po_p + slot * hd;
                        for (uint32_t d = 0u; d < hd; ++d) po_dst[d] = o_loc[d];
                    });

                    // Stage 2: reduce splits + fused RHT-32^T unrotation
                    q_.parallel_for(sycl::range<1>(n_h), [=](sycl::id<1> id) {
                        const uint32_t h = static_cast<uint32_t>(id[0]);
                        float mg = -3.402823466e+38f;
                        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
                            const std::size_t slot = static_cast<std::size_t>(h) * num_splits + sp;
                            if (ml_p[slot * 2u + 1u] > 0.0f) mg = sycl::fmax(mg, ml_p[slot * 2u + 0u]);
                        }
                        float o_acc[512];
                        for (uint32_t d = 0u; d < hd; ++d) o_acc[d] = 0.0f;
                        float lg = 0.0f;
                        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
                            const std::size_t slot = static_cast<std::size_t>(h) * num_splits + sp;
                            const float ls = ml_p[slot * 2u + 1u];
                            if (ls > 0.0f) {
                                const float sc = sycl::exp(ml_p[slot * 2u + 0u] - mg);
                                lg += ls * sc;
                                const float* po_s = po_p + slot * hd;
                                for (uint32_t d = 0u; d < hd; ++d) o_acc[d] = sycl::fma(po_s[d], sc, o_acc[d]);
                            }
                        }
                        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
                        for (uint32_t d = 0u; d < hd; ++d) o_acc[d] *= inv_l;
                        if (hd >= 32u && (hd & 31u) == 0u) rht_block_xpu(o_acc, hd, 32u, false);
                        float* od = op + static_cast<std::size_t>(h) * hd;
                        for (uint32_t d = 0u; d < hd; ++d) od[d] = o_acc[d];
                    });
                    return Status::ok();
                }
            }

            // General prefill / short-context KPC attention (parallel over seq_q x n_heads, fused RHT-32^T)
            q_.parallel_for(sycl::range<2>(seq_q, n_h), [=](sycl::id<2> id) {
                const uint32_t tq = static_cast<uint32_t>(id[0]);
                const uint32_t h  = static_cast<uint32_t>(id[1]);
                const uint32_t kv_h = h / gqa;
                const uint32_t max_kv = causal ? ((pos_off + tq + 1u < seq_kv) ? (pos_off + tq + 1u) : seq_kv) : seq_kv;
                const uint32_t min_kv = (swa > 0u && max_kv > swa) ? (max_kv - swa) : 0u;
                const uint32_t p_start = (max_kv > min_kv) ? (min_kv >> 5u) : 0u;
                const uint32_t p_end   = (max_kv > min_kv) ? ((max_kv + 31u) >> 5u) : 0u;

                float q_loc[512], o_loc[512];
                const float* qh = qp + (static_cast<std::size_t>(tq) * n_h + h) * hd;
                for (uint32_t d = 0u; d < hd; ++d) { q_loc[d] = qh[d] * scale; o_loc[d] = 0.0f; }

                float m_run = -3.402823466e+38f, l_run = 0.0f;
                for (uint32_t pg = p_start; pg < p_end; ++pg) {
                    const uint8_t* page_ptr = kp_b + (static_cast<std::size_t>(pg) * n_kvh + kv_h) * pg_bytes;
                    const auto* zp_p = reinterpret_cast<const uint16_t*>(page_ptr);
                    const auto* sc_p = reinterpret_cast<const uint16_t*>(page_ptr + static_cast<std::size_t>(hd) * 2u);
                    const auto* lo_b = reinterpret_cast<const uint32_t*>(page_ptr + static_cast<std::size_t>(hd) * 4u);
                    const auto* hi_b = reinterpret_cast<const uint32_t*>(page_ptr + static_cast<std::size_t>(hd) * 20u);
                    float scores[32];
                    for (uint32_t s = 0u; s < 32u; ++s) scores[s] = 0.0f;
                    float base_s = 0.0f;
                    for (uint32_t d = 0u; d < hd; ++d) {
                        const float qd = q_loc[d];
                        base_s = sycl::fma(qd, f16_bits_to_f32(zp_p[d]), base_s);
                        const float qs = qd * f16_bits_to_f32(sc_p[d]);
                        const uint32_t* lr = lo_b + static_cast<std::size_t>(d) * 4u;
                        const uint32_t hi1 = (bits == 5u) ? hi_b[d] : 0u;
                        const uint32_t hi20 = (bits == 6u) ? hi_b[static_cast<std::size_t>(d) * 2u] : 0u;
                        const uint32_t hi21 = (bits == 6u) ? hi_b[static_cast<std::size_t>(d) * 2u + 1u] : 0u;
                        for (uint32_t s = 0u; s < 32u; ++s) {
                            uint32_t u = (lr[s >> 3u] >> ((s & 7u) * 4u)) & 0x0Fu;
                            if (bits == 5u) u |= ((hi1 >> s) & 1u) << 4u;
                            else if (bits == 6u) u |= ((((s < 16u) ? hi20 : hi21) >> ((s & 15u) * 2u)) & 3u) << 4u;
                            scores[s] = sycl::fma(qs, static_cast<float>(u), scores[s]);
                        }
                    }
                    const uint32_t s_beg = (min_kv > (pg << 5u)) ? (min_kv - (pg << 5u)) : 0u;
                    const uint32_t s_end = ((max_kv - (pg << 5u)) < 32u) ? (max_kv - (pg << 5u)) : 32u;
                    float mp = -3.402823466e+38f;
                    for (uint32_t s = s_beg; s < s_end; ++s) {
                        float sc = scores[s] + base_s;
                        if (softcap > 0.0f) sc = softcap * sycl::tanh(sc / softcap);
                        scores[s] = sc;
                        if (sc > mp) mp = sc;
                    }
                    if (!(mp > -1.0e30f)) continue;
                    const float m_new = sycl::fmax(m_run, mp);
                    const float alpha = (m_run > -1.0e30f) ? sycl::exp(m_run - m_new) : 0.0f;
                    if (alpha != 1.0f) { for (uint32_t d = 0u; d < hd; ++d) o_loc[d] *= alpha; }
                    float ls = 0.0f;
                    for (uint32_t s = s_beg; s < s_end; ++s) {
                        const float w = sycl::exp(scores[s] - m_new);
                        ls += w;
                        const uint32_t tok = (pg << 5u) + s;
                        const uint32_t* vptr = vp + (static_cast<std::size_t>(tok) * n_kvh + kv_h) * v_stride_w;
                        const auto* vsc = reinterpret_cast<const uint16_t*>(vptr);
                        const uint32_t* vlo = vptr + v_sc_w;
                        const uint32_t* vhi = vlo + v_lo_w;
                        for (uint32_t b = 0u; b < ((hd + 31u) >> 5u); ++b) {
                            const float ws = w * f16_bits_to_f32(vsc[b]);
                            const uint32_t d0 = b << 5u;
                            const uint32_t d1 = (d0 + 32u < hd) ? (d0 + 32u) : hd;
                            for (uint32_t d = d0; d < d1; ++d) {
                                uint32_t uv = (vlo[d >> 3u] >> ((d & 7u) * 4u)) & 0x0Fu;
                                if (bits == 5u) uv |= ((vhi[d >> 5u] >> (d & 31u)) & 1u) << 4u;
                                else if (bits == 6u) uv |= ((vhi[d >> 4u] >> ((d & 15u) * 2u)) & 3u) << 4u;
                                o_loc[d] = sycl::fma(ws, static_cast<float>(static_cast<int32_t>(uv) - kHalf), o_loc[d]);
                            }
                        }
                    }
                    m_run = m_new;
                    l_run = sycl::fma(l_run, alpha, ls);
                }
                const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
                for (uint32_t d = 0u; d < hd; ++d) o_loc[d] *= inv_l;
                if (hd >= 32u && (hd & 31u) == 0u) rht_block_xpu(o_loc, hd, 32u, false);
                float* od = op + (static_cast<std::size_t>(tq) * n_h + h) * hd;
                for (uint32_t d = 0u; d < hd; ++d) od[d] = o_loc[d];
            });
            return Status::ok();
        }
        const bool rotated = (kv_dt == 3u || kv_dt == 4u);

        // Fast Split-K + SIMD16 direct-integer subgroup attention for Q8_NVFP4(9), NVFP4(5), and INT4 2P/J2P (11..14) across HD=64/128/256/512:
        // - Decode (seq_q == 1): up to 32 Split-K partitions saturating all EU threads, 1 subgroup shuffle/tok!
        // - Prefill (seq_q > 1): tiled multi-Q (Q_TILE=4 for HD<=128, Q_TILE=2 for HD=256, 4-sg D-split for HD=512) sharing loaded K/V!
        if ((kv_dt == 9u || kv_dt == 5u || (kv_dt >= 11u && kv_dt <= 20u)) &&
            (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u)) {
            const uint32_t k_dt_fast = kv_k_dt_xpu(kv_dt);
            const uint32_t v_dt_fast = kv_v_dt_xpu(kv_dt);
            if (p.seq_q == 1u) {
                const uint32_t max_kv = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
                const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window) ? (max_kv - p.sliding_window) : 0u;
                const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
                if (span >= 128u) {
                    const uint32_t hd_val = p.head_dim;
                    const uint32_t num_splits = std::min<uint32_t>(32u, std::max<uint32_t>(1u, span / 128u));
                    const std::size_t po_b = static_cast<std::size_t>(p.n_heads) * num_splits * hd_val * sizeof(float);
                    const std::size_t ml_b = static_cast<std::size_t>(p.n_heads) * num_splits * 2u * sizeof(float);
                    if (!splitk_po_ || splitk_po_->size_bytes() < po_b) {
                        auto bo = allocate(po_b, MemDomain::DeviceLocal);
                        if (!bo) return bo.status();
                        splitk_po_ = std::move(*bo);
                    }
                    if (!splitk_ml_ || splitk_ml_->size_bytes() < ml_b) {
                        auto bm = allocate(ml_b, MemDomain::DeviceLocal);
                        if (!bm) return bm.status();
                        splitk_ml_ = std::move(*bm);
                    }
                    auto* po_p = static_cast<float*>(splitk_po_->native_handle());
                    auto* ml_p = static_cast<float*>(splitk_ml_->native_handle());
                    const uint32_t k_stride_w = kv_stride_words_xpu(k_dt_fast, hd_val);
                    const uint32_t v_stride_w = kv_stride_words_xpu(v_dt_fast, hd_val);
                    const uint32_t chunk = (span + num_splits - 1u) / num_splits;
                    const uint32_t n_groups = p.n_heads * num_splits;
                    const float softcap = p.logit_softcap;
                    const uint32_t n_kv_h = p.n_kv_heads;
                    const uint32_t n_h = p.n_heads;

                    auto launch_xpu_sk = [&]<uint32_t HD_V, uint32_t K_SPEC = 0u, uint32_t V_SPEC = 0u>() {
                        constexpr uint32_t kNB16 = HD_V >> 4u;
                        constexpr uint32_t kNB32 = HD_V >> 5u;
                        constexpr uint32_t kKScW9 = ((kNB32 * 2u) + 3u) >> 2u;
                        constexpr uint32_t kVScW  = (kNB16 + 3u) >> 2u;

                        q_.submit([&](sycl::handler& cgh) {
                            cgh.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(n_groups) * 16u, 16u),
                                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                                const uint32_t gid = static_cast<uint32_t>(item.get_group(0));
                                const uint32_t h   = gid / num_splits;
                                const uint32_t sp  = gid % num_splits;
                                const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
                                const uint32_t kvh = h / gqa;
                                const uint32_t k0  = min_kv + sp * chunk;
                                const uint32_t k1  = sycl::min(max_kv, k0 + chunk);
                                auto sg = item.get_sub_group();

                                const uint32_t slot = h * num_splits + sp;
                                if (k0 >= k1) {
                                    if (lid == 0u) { ml_p[slot * 2u + 0u] = -3.402823466e+38f; ml_p[slot * 2u + 1u] = 0.0f; }
                                    return;
                                }

                                float qf[kNB16];
                                const uint32_t q_base = h * HD_V;
                                const uint32_t k_rht_b = kv_k_rht_block_xpu(kv_dt);
                                for (uint32_t b = 0u; b < kNB16; ++b) {
                                    const uint32_t d = (b << 4u) + lid;
                                    float v = qp[q_base + d];
                                    if (k_rht_b == 32u && (((kXpuKvI4rSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u)) v = -v;
                                    qf[b] = v;
                                }
                                if (k_rht_b == 32u) {
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        float x = qf[b];
                                        for (uint32_t xm = 1u; xm < 16u; xm <<= 1u) {
                                            const float o = sycl::permute_group_by_xor(sg, x, xm);
                                            x = ((lid & xm) != 0u) ? (o - x) : (x + o);
                                        }
                                        qf[b] = x;
                                    }
                                    for (uint32_t b = 0u; b < kNB16; b += 2u) {
                                        const float u = qf[b], w = qf[b + 1u];
                                        qf[b]      = (u + w) * 0.17677669529663688f;
                                        qf[b + 1u] = (u - w) * 0.17677669529663688f;
                                    }
                                }
                                float am_l = 0.0f;
                                for (uint32_t b = 0u; b < kNB16; ++b) {
                                    am_l = sycl::fmax(am_l, sycl::fabs(qf[b]));
                                }
                                const float am_h = sycl::reduce_over_group(sg, am_l, sycl::maximum<float>{});
                                const float q_sc = am_h * (1.0f / 32767.0f);
                                const float q_inv = (am_h > 0.0f) ? (32767.0f / am_h) : 0.0f;
                                int16_t q16[kNB16];
                                float o_reg[kNB16];
                                for (uint32_t b = 0u; b < kNB16; ++b) {
                                    int32_t qi = static_cast<int32_t>(sycl::round(qf[b] * q_inv));
                                    q16[b] = static_cast<int16_t>(qi > 32767 ? 32767 : (qi < -32767 ? -32767 : qi));
                                    o_reg[b] = 0.0f;
                                }
                                const float q_sc_scale = q_sc * scale;

                                float m_run = -3.402823466e+38f;
                                float l_run = 0.0f;
                                const uint32_t w_off_k = lid >> 2u;
                                const uint32_t sh_k    = (lid & 3u) * 8u;
                                const uint32_t w_off_v = lid >> 3u;
                                const uint32_t sh_v    = (lid & 7u) * 4u;

                                for (uint32_t tk = k0; tk < k1; ++tk) {
                                    const std::size_t tok_h = static_cast<std::size_t>(tk) * n_kv_h + kvh;
                                    const std::size_t kb = tok_h * k_stride_w;
                                    const std::size_t vb = tok_h * v_stride_w;

                                    const uint32_t k_eff = (K_SPEC != 0u) ? K_SPEC : k_dt_fast;
                                    const uint32_t v_eff = (V_SPEC != 0u) ? V_SPEC : v_dt_fast;
                                    float score = 0.0f;
                                    if (k_eff == 9u) {
                                        float fdot = 0.0f;
                                        for (uint32_t b32 = 0u; b32 < kNB32; ++b32) {
                                            const uint32_t ksw = kp[kb + (b32 >> 1u)];
                                            const float ksc = f16_bits_to_f32(static_cast<uint16_t>((ksw >> ((b32 & 1u) * 16u)) & 0xFFFFu));
                                            const uint32_t b0 = b32 << 1u;
                                            const uint32_t kw0 = kp[kb + kKScW9 + (b0 << 2u) + w_off_k];
                                            const uint32_t kw1 = kp[kb + kKScW9 + ((b0 + 1u) << 2u) + w_off_k];
                                            const int32_t ki0 = static_cast<int32_t>(static_cast<int8_t>((kw0 >> sh_k) & 0xFFu));
                                            const int32_t ki1 = static_cast<int32_t>(static_cast<int8_t>((kw1 >> sh_k) & 0xFFu));
                                            const int32_t idot = static_cast<int32_t>(q16[b0]) * ki0 + static_cast<int32_t>(q16[b0 + 1u]) * ki1;
                                            fdot = sycl::fma(static_cast<float>(idot), ksc, fdot);
                                        }
                                        const float tot_f = sycl::reduce_over_group(sg, fdot, sycl::plus<float>{});
                                        score = tot_f * q_sc_scale;
                                    } else if (k_eff == 1u) {
                                        float fdot = 0.0f;
                                        const uint32_t w_f16 = lid >> 1u;
                                        const uint32_t sh_f16 = (lid & 1u) * 16u;
                                        for (uint32_t b = 0u; b < kNB16; ++b) {
                                            const uint32_t kw = kp[kb + (b << 3u) + w_f16];
                                            const float kf = f16_bits_to_f32(static_cast<uint16_t>((kw >> sh_f16) & 0xFFFFu));
                                            fdot = sycl::fma(qf[b], kf, fdot);
                                        }
                                        score = sycl::reduce_over_group(sg, fdot, sycl::plus<float>{}) * scale;
                                    } else {
                                        float k_sc = 0.0f;
                                        const uint32_t khu = kp[kb];
                                        std::memcpy(&k_sc, &khu, 4);
                                        uint32_t ksw[kVScW];
                                        for (uint32_t s_i = 0u; s_i < kVScW; ++s_i) ksw[s_i] = kp[kb + 1u + s_i];
                                        float fdot = 0.0f;
                                        for (uint32_t b = 0u; b < kNB16; ++b) {
                                            const uint32_t fp8 = (ksw[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                            const uint32_t vw = kp[kb + 1u + kVScW + (b << 1u) + w_off_v];
                                            const int32_t ki = xpu_e2m1_to_i8((vw >> sh_v) & 0x0Fu);
                                            fdot = sycl::fma(static_cast<float>(static_cast<int32_t>(q16[b]) * ki),
                                                             xpu_fp8_e4m3_pos_to_f32(fp8), fdot);
                                        }
                                        const float tot_f = sycl::reduce_over_group(sg, fdot, sycl::plus<float>{});
                                        score = tot_f * (0.5f * k_sc * q_sc_scale);
                                    }
                                    if (softcap > 0.0f) score = softcap * sycl::tanh(score / softcap);
                                    const float m_new = sycl::fmax(m_run, score);
                                    const float alpha_w = sycl::native::exp(m_run - m_new);
                                    const float pv = sycl::native::exp(score - m_new);
                                    l_run = l_run * alpha_w + pv;
                                    m_run = m_new;

                                    constexpr uint32_t kDatW = HD_V >> 3u;
                                    if (v_eff == 9u) {
                                        for (uint32_t b32 = 0u; b32 < kNB32; ++b32) {
                                            const uint32_t sw = vp[vb + (b32 >> 1u)];
                                            const float pv_bsc = pv * f16_bits_to_f32(static_cast<uint16_t>((sw >> ((b32 & 1u) * 16u)) & 0xFFFFu));
                                            const uint32_t b0 = b32 << 1u;
                                            const uint32_t qw0 = vp[vb + kKScW9 + (b0 << 2u) + w_off_k];
                                            const uint32_t qw1 = vp[vb + kKScW9 + ((b0 + 1u) << 2u) + w_off_k];
                                            const int8_t q0 = static_cast<int8_t>((qw0 >> sh_k) & 0xFFu);
                                            const int8_t q1 = static_cast<int8_t>((qw1 >> sh_k) & 0xFFu);
                                            o_reg[b0]      = sycl::fma(o_reg[b0],      alpha_w, pv_bsc * static_cast<float>(q0));
                                            o_reg[b0 + 1u] = sycl::fma(o_reg[b0 + 1u], alpha_w, pv_bsc * static_cast<float>(q1));
                                        }
                                    } else if (v_eff == 17u || v_eff == 18u) {
                                        const uint32_t vhu = vp[vb];
                                        const bool is5 = (v_eff == 17u);
                                        const int32_t kHalf = is5 ? 16 : 32;
                                        const float inv_l = is5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
                                        const float gs_step = f16_bits_to_f32(static_cast<uint16_t>(vhu & 0xFFFFu)) * (inv_l * (1.0f / 255.0f));
                                        const float gz_step = f16_bits_to_f32(static_cast<uint16_t>(vhu >> 16u)) * (1.0f / 127.0f);
                                        const std::size_t lo_base = vb + 1u + 2u * kVScW;
                                        const std::size_t hi_base = lo_base + kDatW;
                                        for (uint32_t b = 0u; b < kNB16; ++b) {
                                            const uint32_t su = (vp[vb + 1u + (b >> 2u)] >> ((b & 3u) * 8u)) & 0xFFu;
                                            const int8_t   zi = static_cast<int8_t>((vp[vb + 1u + kVScW + (b >> 2u)] >> ((b & 3u) * 8u)) & 0xFFu);
                                            const float sc_b  = gs_step * static_cast<float>(su);
                                            const float z_eff = gz_step * static_cast<float>(zi) + 0.5f * sc_b;
                                            const uint32_t lo4 = (vp[lo_base + (b << 1u) + w_off_v] >> sh_v) & 0x0Fu;
                                            const uint32_t hi  = is5
                                                ? ((vp[hi_base + (b >> 1u)] >> (((b & 1u) * 16u) + lid)) & 0x01u)
                                                : ((vp[hi_base + b] >> (lid * 2u)) & 0x03u);
                                            const int32_t qi = static_cast<int32_t>(lo4 | (hi << 4u)) - kHalf;
                                            o_reg[b] = sycl::fma(o_reg[b], alpha_w, pv * (z_eff + sc_b * static_cast<float>(qi)));
                                        }
                                    } else {
                                    float v_sc = 0.0f;
                                    const uint32_t vhu = vp[vb];
                                    std::memcpy(&v_sc, &vhu, 4);
                                    uint32_t vsw[kVScW];
                                    for (uint32_t s_i = 0u; s_i < kVScW; ++s_i) vsw[s_i] = vp[vb + 1u + s_i];
                                    if (v_eff == 15u) {
                                        uint32_t vswz[kVScW];
                                        for (uint32_t s_i = 0u; s_i < kVScW; ++s_i) vswz[s_i] = vp[vb + 1u + kVScW + s_i];
                                        const float pv_g = pv * v_sc;
                                        const std::size_t p0_base = vb + 1u + 2u * kVScW;
                                        for (uint32_t b = 0u; b < kNB16; ++b) {
                                            const uint32_t s0b = (vsw[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                            const uint32_t zb  = (vswz[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                            const uint32_t w0  = vp[p0_base + (b << 1u) + w_off_v];
                                            const int32_t q0   = xpu_int4_sm_to_i32((w0 >> sh_v) & 0x0Fu);
                                            const float v_val  = xpu_fp8_e4m3_pos_to_f32(s0b) * static_cast<float>(q0)
                                                               + 7.0f * xpu_fp8_e4m3_signed_to_f32(zb);
                                            o_reg[b] = sycl::fma(o_reg[b], alpha_w, pv_g * v_val);
                                        }
                                    } else if (v_eff == 11u) {
                                        const float pv_g = pv * v_sc * (1.0f / 15.0f);
                                        const std::size_t p0_base = vb + 1u + kVScW;
                                        const std::size_t p1_base = p0_base + kDatW;
                                        for (uint32_t b = 0u; b < kNB16; ++b) {
                                            const uint32_t fp8 = (vsw[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                            const float eff = pv_g * xpu_fp8_e4m3_pos_to_f32(fp8);
                                            const uint32_t w0 = vp[p0_base + (b << 1u) + w_off_v];
                                            const uint32_t w1 = vp[p1_base + (b << 1u) + w_off_v];
                                            const int32_t q0 = xpu_int4_sm_to_i32((w0 >> sh_v) & 0x0Fu);
                                            const int32_t q1 = xpu_int4_sm_to_i32((w1 >> sh_v) & 0x0Fu);
                                            o_reg[b] = sycl::fma(o_reg[b], alpha_w, eff * static_cast<float>(q0 * 15 + q1));
                                        }
                                    } else if (v_eff == 13u) {
                                        uint32_t vsw1[kVScW];
                                        for (uint32_t s_i = 0u; s_i < kVScW; ++s_i) vsw1[s_i] = vp[vb + 1u + kVScW + s_i];
                                        const float pv_g = pv * v_sc;
                                        const std::size_t p0_base = vb + 1u + 2u * kVScW;
                                        const std::size_t p1_base = p0_base + kDatW;
                                        for (uint32_t b = 0u; b < kNB16; ++b) {
                                            const uint32_t s0b = (vsw[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                            const uint32_t s1b = (vsw1[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                            const uint32_t w0 = vp[p0_base + (b << 1u) + w_off_v];
                                            const uint32_t w1 = vp[p1_base + (b << 1u) + w_off_v];
                                            const int32_t q0 = xpu_int4_sm_to_i32((w0 >> sh_v) & 0x0Fu);
                                            const int32_t q1 = xpu_int4_sm_to_i32((w1 >> sh_v) & 0x0Fu);
                                            const float v_val = xpu_fp8_e4m3_pos_to_f32(s0b) * static_cast<float>(q0)
                                                              + (0.0625f * xpu_fp8_e4m3_pos_to_f32(s1b)) * static_cast<float>(q1);
                                            o_reg[b] = sycl::fma(o_reg[b], alpha_w, pv_g * v_val);
                                        }
                                    } else {
                                        const float pv_hs = pv * 0.5f * v_sc;
                                        for (uint32_t b = 0u; b < kNB16; ++b) {
                                            const uint32_t fp8 = (vsw[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                            const float eff = pv_hs * xpu_fp8_e4m3_pos_to_f32(fp8);
                                            const uint32_t vw = vp[vb + 1u + kVScW + (b << 1u) + w_off_v];
                                            const int32_t vi = xpu_e2m1_to_i8((vw >> sh_v) & 0x0Fu);
                                            o_reg[b] = sycl::fma(o_reg[b], alpha_w, eff * static_cast<float>(vi));
                                        }
                                    }
                                    }
                                }
                                if (lid == 0u) {
                                    ml_p[slot * 2u + 0u] = m_run;
                                    ml_p[slot * 2u + 1u] = l_run;
                                }
                                float* dst_o = po_p + static_cast<std::size_t>(slot) * HD_V;
                                for (uint32_t b = 0u; b < kNB16; ++b) dst_o[(b << 4u) + lid] = o_reg[b];
                            });
                        });

                        q_.submit([&](sycl::handler& cgh) {
                            cgh.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(n_h) * 16u, 16u),
                                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                                const uint32_t h   = static_cast<uint32_t>(item.get_group(0));
                                const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
                                const uint32_t base_slot = h * num_splits;
                                float mg = -3.402823466e+38f;
                                for (uint32_t sp = 0u; sp < num_splits; ++sp) {
                                    const float ls = ml_p[(base_slot + sp) * 2u + 1u];
                                    if (ls > 0.0f) mg = sycl::fmax(mg, ml_p[(base_slot + sp) * 2u + 0u]);
                                }
                                float lg = 0.0f;
                                float acc[kNB16];
                                for (uint32_t b = 0u; b < kNB16; ++b) acc[b] = 0.0f;
                                for (uint32_t sp = 0u; sp < num_splits; ++sp) {
                                    const float ls = ml_p[(base_slot + sp) * 2u + 1u];
                                    if (ls > 0.0f) {
                                        const float w = sycl::native::exp(ml_p[(base_slot + sp) * 2u + 0u] - mg);
                                        lg += ls * w;
                                        const float* ps = po_p + static_cast<std::size_t>(base_slot + sp) * HD_V;
                                        for (uint32_t b = 0u; b < kNB16; ++b) acc[b] = sycl::fma(ps[(b << 4u) + lid], w, acc[b]);
                                    }
                                }
                                const float inv = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
                                auto sg_r = item.get_sub_group();
                                const uint32_t v_rht_b = kv_v_rht_block_xpu(kv_dt);
                                for (uint32_t b = 0u; b < kNB16; ++b) acc[b] *= inv;
                                if (v_rht_b == 16u || v_rht_b == 32u) {
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        float x = acc[b];
                                        for (uint32_t xm = 1u; xm < 16u; xm <<= 1u) {
                                            const float o = sycl::permute_group_by_xor(sg_r, x, xm);
                                            x = ((lid & xm) != 0u) ? (o - x) : (x + o);
                                        }
                                        acc[b] = x;
                                    }
                                    if (v_rht_b == 32u) {
                                        for (uint32_t b = 0u; b < kNB16; b += 2u) {
                                            const float u = acc[b], w = acc[b + 1u];
                                            acc[b]      = (u + w) * 0.17677669529663688f;
                                            acc[b + 1u] = (u - w) * 0.17677669529663688f;
                                        }
                                    } else {
                                        for (uint32_t b = 0u; b < kNB16; ++b) acc[b] *= 0.25f;
                                    }
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        const uint32_t d = (b << 4u) + lid;
                                        if (((kXpuKvI4rSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u) acc[b] = -acc[b];
                                    }
                                }
                                float* dst = op + static_cast<std::size_t>(h) * HD_V;
                                for (uint32_t b = 0u; b < kNB16; ++b) dst[(b << 4u) + lid] = acc[b];
                            });
                        });
                    };

                    auto dispatch_sk_spec = [&]<uint32_t HD_V>() {
                        if      (k_dt_fast == 9u && v_dt_fast == 9u)  launch_xpu_sk.template operator()<HD_V, 9u, 9u>();
                        else if (k_dt_fast == 1u && v_dt_fast == 9u)  launch_xpu_sk.template operator()<HD_V, 1u, 9u>();
                        else if (k_dt_fast == 9u && v_dt_fast == 18u) launch_xpu_sk.template operator()<HD_V, 9u, 18u>();
                        else if (k_dt_fast == 9u && v_dt_fast == 15u) launch_xpu_sk.template operator()<HD_V, 9u, 15u>();
                        else if (k_dt_fast == 9u && v_dt_fast == 17u) launch_xpu_sk.template operator()<HD_V, 9u, 17u>();
                        else                                          launch_xpu_sk.template operator()<HD_V, 0u, 0u>();
                    };
                    if      (hd_val == 64u)  dispatch_sk_spec.template operator()<64u>();
                    else if (hd_val == 128u) dispatch_sk_spec.template operator()<128u>();
                    else if (hd_val == 256u) dispatch_sk_spec.template operator()<256u>();
                    else                     dispatch_sk_spec.template operator()<512u>();
                    return Status::ok();
                }
            } else if (p.seq_q >= 2u) {
                // Fast multi-Q tiled SIMD16 subgroup prefill: shares each loaded K/V token across Q_TILE queries!
                const uint32_t hd_val = p.head_dim;
                const uint32_t k_stride_w = kv_stride_words_xpu(k_dt_fast, hd_val);
                const uint32_t v_stride_w = kv_stride_words_xpu(v_dt_fast, hd_val);
                const float softcap = p.logit_softcap;
                const uint32_t n_kv_h = p.n_kv_heads;
                const uint32_t n_h = p.n_heads;
                const uint32_t seq_q = p.seq_q;
                const uint32_t seq_kv = p.seq_kv;
                const uint32_t pos_off = p.pos_offset;
                const uint32_t swin = p.sliding_window;
                const bool is_causal = p.causal;

                auto launch_xpu_prefill = [&]<uint32_t HD_V, uint32_t QT, uint32_t K_SPEC = 0u, uint32_t V_SPEC = 0u>() {
                    constexpr uint32_t kNB16 = HD_V >> 4u;
                    constexpr uint32_t kNB32 = HD_V >> 5u;
                    constexpr uint32_t kKScW9 = ((kNB32 * 2u) + 3u) >> 2u;
                    constexpr uint32_t kVScW  = (kNB16 + 3u) >> 2u;
                    constexpr uint32_t kSgPerWg = 4u;
                    const uint32_t n_q_tiles = (seq_q + QT - 1u) / QT;
                    const uint32_t total_sg  = n_q_tiles * n_h;
                    const uint32_t n_wg      = (total_sg + kSgPerWg - 1u) / kSgPerWg;

                    q_.submit([&](sycl::handler& cgh) {
                        cgh.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(n_wg) * (kSgPerWg * 16u), kSgPerWg * 16u),
                            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                            const uint32_t gid = static_cast<uint32_t>(item.get_group(0)) * kSgPerWg +
                                                 (static_cast<uint32_t>(item.get_local_id(0)) >> 4u);
                            if (gid >= total_sg) return;
                            // Head-major order: 4 adjacent Q-tiles of the same head share L1/L3 K/V lines!
                            const uint32_t h   = gid / n_q_tiles;
                            const uint32_t qt  = gid % n_q_tiles;
                            const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0)) & 15u;
                            const uint32_t k_eff = (K_SPEC != 0u) ? K_SPEC : k_dt_fast;
                            const uint32_t v_eff = (V_SPEC != 0u) ? V_SPEC : v_dt_fast;
                            const uint32_t kvh = h / gqa;
                            const uint32_t tq0 = qt * QT;
                            auto sg = item.get_sub_group();

                            int16_t q16[QT][kNB16];
                            float q_sc_s[QT];
                            float o_reg[QT][kNB16];
                            float m_run[QT], l_run[QT];
                            uint32_t q_min[QT], q_max[QT];
                            uint32_t loop_min = seq_kv, loop_max = 0u;

                            for (uint32_t qi = 0u; qi < QT; ++qi) {
                                const uint32_t tq = tq0 + qi;
                                m_run[qi] = -3.402823466e+38f;
                                l_run[qi] = 0.0f;
                                if (tq < seq_q) {
                                    const uint32_t mk = is_causal ? sycl::min(seq_kv, pos_off + tq + 1u) : seq_kv;
                                    const uint32_t mn = (swin > 0u && mk > swin) ? (mk - swin) : 0u;
                                    q_min[qi] = mn; q_max[qi] = mk;
                                    if (mn < loop_min) loop_min = mn;
                                    if (mk > loop_max) loop_max = mk;

                                    float qf[kNB16];
                                    const uint32_t k_rht_b = kv_k_rht_block_xpu(kv_dt);
                                    const std::size_t qb = (static_cast<std::size_t>(tq) * n_h + h) * HD_V;
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        const uint32_t d = (b << 4u) + lid;
                                        float v = qp[qb + d];
                                        if (k_rht_b == 32u && (((kXpuKvI4rSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u)) v = -v;
                                        qf[b] = v;
                                    }
                                    if (k_rht_b == 32u) {
                                        for (uint32_t b = 0u; b < kNB16; ++b) {
                                            float x = qf[b];
                                            for (uint32_t st = 1u; st < 16u; st <<= 1u) {
                                                const float o = sycl::permute_group_by_xor(sg, x, st);
                                                x = ((lid & st) != 0u) ? (o - x) : (x + o);
                                            }
                                            qf[b] = x;
                                        }
                                        for (uint32_t b = 0u; b < kNB16; b += 2u) {
                                            const float u = qf[b], w = qf[b + 1u];
                                            qf[b]      = (u + w) * 0.17677669529663688f;
                                            qf[b + 1u] = (u - w) * 0.17677669529663688f;
                                        }
                                    }
                                    float am_l = 0.0f;
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        am_l = sycl::fmax(am_l, sycl::fabs(qf[b]));
                                    }
                                    const float am_h = sycl::reduce_over_group(sg, am_l, sycl::maximum<float>{});
                                    q_sc_s[qi] = am_h * (1.0f / 32767.0f) * scale;
                                    const float q_inv = (am_h > 0.0f) ? (32767.0f / am_h) : 0.0f;
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        int32_t qv = static_cast<int32_t>(sycl::round(qf[b] * q_inv));
                                        q16[qi][b] = static_cast<int16_t>(qv > 32767 ? 32767 : (qv < -32767 ? -32767 : qv));
                                        o_reg[qi][b] = 0.0f;
                                    }
                                } else {
                                    q_min[qi] = 1u; q_max[qi] = 0u; q_sc_s[qi] = 0.0f;
                                    for (uint32_t b = 0u; b < kNB16; ++b) { q16[qi][b] = 0; o_reg[qi][b] = 0.0f; }
                                }
                            }

                            const uint32_t w_off_k = lid >> 2u;
                            const uint32_t sh_k    = (lid & 3u) * 8u;
                            const uint32_t w_off_v = lid >> 3u;
                            const uint32_t sh_v    = (lid & 7u) * 4u;

                            for (uint32_t tk = loop_min; tk < loop_max; ++tk) {
                                const std::size_t tok_h = static_cast<std::size_t>(tk) * n_kv_h + kvh;
                                const std::size_t kb = tok_h * k_stride_w;
                                const std::size_t vb = tok_h * v_stride_w;

                                float fdot[QT];
                                for (uint32_t qi = 0u; qi < QT; ++qi) fdot[qi] = 0.0f;

                                if (k_eff == 9u) {
                                    for (uint32_t b32 = 0u; b32 < kNB32; ++b32) {
                                        const uint32_t ksw = kp[kb + (b32 >> 1u)];
                                        const float ksc = f16_bits_to_f32(static_cast<uint16_t>((ksw >> ((b32 & 1u) * 16u)) & 0xFFFFu));
                                        const uint32_t b0 = b32 << 1u;
                                        const uint32_t kw0 = kp[kb + kKScW9 + (b0 << 2u) + w_off_k];
                                        const uint32_t kw1 = kp[kb + kKScW9 + ((b0 + 1u) << 2u) + w_off_k];
                                        const int32_t ki0 = static_cast<int32_t>(static_cast<int8_t>((kw0 >> sh_k) & 0xFFu));
                                        const int32_t ki1 = static_cast<int32_t>(static_cast<int8_t>((kw1 >> sh_k) & 0xFFu));
                                        for (uint32_t qi = 0u; qi < QT; ++qi) {
                                            const int32_t idot = static_cast<int32_t>(q16[qi][b0]) * ki0 +
                                                                 static_cast<int32_t>(q16[qi][b0 + 1u]) * ki1;
                                            fdot[qi] = sycl::fma(static_cast<float>(idot), ksc, fdot[qi]);
                                        }
                                    }
                                } else if (k_eff == 1u) {
                                    const uint32_t w_f16 = lid >> 1u;
                                    const uint32_t sh_f16 = (lid & 1u) * 16u;
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        const uint32_t kw = kp[kb + (b << 3u) + w_f16];
                                        const float kf = f16_bits_to_f32(static_cast<uint16_t>((kw >> sh_f16) & 0xFFFFu));
                                        for (uint32_t qi = 0u; qi < QT; ++qi) {
                                            fdot[qi] = sycl::fma(static_cast<float>(q16[qi][b]), kf, fdot[qi]);
                                        }
                                    }
                                } else {
                                    float k_sc = 0.0f;
                                    const uint32_t khu = kp[kb];
                                    std::memcpy(&k_sc, &khu, 4);
                                    uint32_t ksw[kVScW];
                                    for (uint32_t s_i = 0u; s_i < kVScW; ++s_i) ksw[s_i] = kp[kb + 1u + s_i];
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        const uint32_t fp8 = (ksw[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                        const float bsc = 0.5f * k_sc * xpu_fp8_e4m3_pos_to_f32(fp8);
                                        const uint32_t vw = kp[kb + 1u + kVScW + (b << 1u) + w_off_v];
                                        const int32_t ki = xpu_e2m1_to_i8((vw >> sh_v) & 0x0Fu);
                                        for (uint32_t qi = 0u; qi < QT; ++qi) {
                                            fdot[qi] = sycl::fma(static_cast<float>(static_cast<int32_t>(q16[qi][b]) * ki), bsc, fdot[qi]);
                                        }
                                    }
                                }

                                float pv_w[QT], aw[QT];
                                for (uint32_t qi = 0u; qi < QT; ++qi) {
                                    const float tot_f = sycl::reduce_over_group(sg, fdot[qi], sycl::plus<float>{});
                                    if (tk >= q_min[qi] && tk < q_max[qi]) {
                                        float score = tot_f * q_sc_s[qi];
                                        if (softcap > 0.0f) score = softcap * sycl::tanh(score / softcap);
                                        const float m_new = sycl::fmax(m_run[qi], score);
                                        aw[qi] = sycl::native::exp(m_run[qi] - m_new);
                                        pv_w[qi] = sycl::native::exp(score - m_new);
                                        l_run[qi] = l_run[qi] * aw[qi] + pv_w[qi];
                                        m_run[qi] = m_new;
                                    } else {
                                        aw[qi] = 1.0f;
                                        pv_w[qi] = 0.0f;
                                    }
                                }

                                constexpr uint32_t kDatW = HD_V >> 3u;
                                if (v_eff == 9u) {
                                    for (uint32_t b32 = 0u; b32 < kNB32; ++b32) {
                                        const uint32_t sw = vp[vb + (b32 >> 1u)];
                                        const float bsc = f16_bits_to_f32(static_cast<uint16_t>((sw >> ((b32 & 1u) * 16u)) & 0xFFFFu));
                                        const uint32_t b0 = b32 << 1u;
                                        const uint32_t qw0 = vp[vb + kKScW9 + (b0 << 2u) + w_off_k];
                                        const uint32_t qw1 = vp[vb + kKScW9 + ((b0 + 1u) << 2u) + w_off_k];
                                        const float vt0 = bsc * static_cast<float>(static_cast<int8_t>((qw0 >> sh_k) & 0xFFu));
                                        const float vt1 = bsc * static_cast<float>(static_cast<int8_t>((qw1 >> sh_k) & 0xFFu));
                                        for (uint32_t qi = 0u; qi < QT; ++qi) {
                                            o_reg[qi][b0]      = sycl::fma(o_reg[qi][b0],      aw[qi], pv_w[qi] * vt0);
                                            o_reg[qi][b0 + 1u] = sycl::fma(o_reg[qi][b0 + 1u], aw[qi], pv_w[qi] * vt1);
                                        }
                                    }
                                } else if (v_eff == 17u || v_eff == 18u) {
                                    const uint32_t vhu = vp[vb];
                                    const bool is5 = (v_eff == 17u);
                                    const int32_t kHalf = is5 ? 16 : 32;
                                    const float inv_l = is5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
                                    const float gs_step = f16_bits_to_f32(static_cast<uint16_t>(vhu & 0xFFFFu)) * (inv_l * (1.0f / 255.0f));
                                    const float gz_step = f16_bits_to_f32(static_cast<uint16_t>(vhu >> 16u)) * (1.0f / 127.0f);
                                    const std::size_t lo_base = vb + 1u + 2u * kVScW;
                                    const std::size_t hi_base = lo_base + kDatW;
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        const uint32_t su = (vp[vb + 1u + (b >> 2u)] >> ((b & 3u) * 8u)) & 0xFFu;
                                        const int8_t   zi = static_cast<int8_t>((vp[vb + 1u + kVScW + (b >> 2u)] >> ((b & 3u) * 8u)) & 0xFFu);
                                        const float sc_b  = gs_step * static_cast<float>(su);
                                        const float z_eff = gz_step * static_cast<float>(zi) + 0.5f * sc_b;
                                        const uint32_t lo4 = (vp[lo_base + (b << 1u) + w_off_v] >> sh_v) & 0x0Fu;
                                        const uint32_t hi  = is5
                                            ? ((vp[hi_base + (b >> 1u)] >> (((b & 1u) * 16u) + lid)) & 0x01u)
                                            : ((vp[hi_base + b] >> (lid * 2u)) & 0x03u);
                                        const int32_t qi_v = static_cast<int32_t>(lo4 | (hi << 4u)) - kHalf;
                                        const float v_term = z_eff + sc_b * static_cast<float>(qi_v);
                                        for (uint32_t qi = 0u; qi < QT; ++qi) {
                                            o_reg[qi][b] = sycl::fma(o_reg[qi][b], aw[qi], pv_w[qi] * v_term);
                                        }
                                    }
                                } else {
                                float v_sc = 0.0f;
                                const uint32_t vhu = vp[vb];
                                std::memcpy(&v_sc, &vhu, 4);
                                uint32_t vsw[kVScW];
                                for (uint32_t s_i = 0u; s_i < kVScW; ++s_i) vsw[s_i] = vp[vb + 1u + s_i];
                                if (v_eff == 15u) {
                                    uint32_t vswz[kVScW];
                                    for (uint32_t s_i = 0u; s_i < kVScW; ++s_i) vswz[s_i] = vp[vb + 1u + kVScW + s_i];
                                    const std::size_t p0_base = vb + 1u + 2u * kVScW;
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        const uint32_t s0b = (vsw[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                        const uint32_t zb  = (vswz[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                        const uint32_t w0  = vp[p0_base + (b << 1u) + w_off_v];
                                        const int32_t q0   = xpu_int4_sm_to_i32((w0 >> sh_v) & 0x0Fu);
                                        const float v_term = v_sc * (xpu_fp8_e4m3_pos_to_f32(s0b) * static_cast<float>(q0)
                                                                   + 7.0f * xpu_fp8_e4m3_signed_to_f32(zb));
                                        for (uint32_t qi = 0u; qi < QT; ++qi) {
                                            o_reg[qi][b] = sycl::fma(o_reg[qi][b], aw[qi], pv_w[qi] * v_term);
                                        }
                                    }
                                } else if (v_eff == 11u) {
                                    const float g15 = v_sc * (1.0f / 15.0f);
                                    const std::size_t p0_base = vb + 1u + kVScW;
                                    const std::size_t p1_base = p0_base + kDatW;
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        const uint32_t fp8 = (vsw[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                        const uint32_t w0 = vp[p0_base + (b << 1u) + w_off_v];
                                        const uint32_t w1 = vp[p1_base + (b << 1u) + w_off_v];
                                        const int32_t q0 = xpu_int4_sm_to_i32((w0 >> sh_v) & 0x0Fu);
                                        const int32_t q1 = xpu_int4_sm_to_i32((w1 >> sh_v) & 0x0Fu);
                                        const float v_term = (g15 * xpu_fp8_e4m3_pos_to_f32(fp8)) * static_cast<float>(q0 * 15 + q1);
                                        for (uint32_t qi = 0u; qi < QT; ++qi) {
                                            o_reg[qi][b] = sycl::fma(o_reg[qi][b], aw[qi], pv_w[qi] * v_term);
                                        }
                                    }
                                } else if (v_eff == 13u) {
                                    uint32_t vsw1[kVScW];
                                    for (uint32_t s_i = 0u; s_i < kVScW; ++s_i) vsw1[s_i] = vp[vb + 1u + kVScW + s_i];
                                    const std::size_t p0_base = vb + 1u + 2u * kVScW;
                                    const std::size_t p1_base = p0_base + kDatW;
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        const uint32_t s0b = (vsw[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                        const uint32_t s1b = (vsw1[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                        const uint32_t w0 = vp[p0_base + (b << 1u) + w_off_v];
                                        const uint32_t w1 = vp[p1_base + (b << 1u) + w_off_v];
                                        const int32_t q0 = xpu_int4_sm_to_i32((w0 >> sh_v) & 0x0Fu);
                                        const int32_t q1 = xpu_int4_sm_to_i32((w1 >> sh_v) & 0x0Fu);
                                        const float v_term = v_sc * (xpu_fp8_e4m3_pos_to_f32(s0b) * static_cast<float>(q0)
                                                                   + (0.0625f * xpu_fp8_e4m3_pos_to_f32(s1b)) * static_cast<float>(q1));
                                        for (uint32_t qi = 0u; qi < QT; ++qi) {
                                            o_reg[qi][b] = sycl::fma(o_reg[qi][b], aw[qi], pv_w[qi] * v_term);
                                        }
                                    }
                                } else {
                                    const float hs_v = 0.5f * v_sc;
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        const uint32_t fp8 = (vsw[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                                        const uint32_t vw = vp[vb + 1u + kVScW + (b << 1u) + w_off_v];
                                        const int32_t vi = xpu_e2m1_to_i8((vw >> sh_v) & 0x0Fu);
                                        const float v_term = (hs_v * xpu_fp8_e4m3_pos_to_f32(fp8)) * static_cast<float>(vi);
                                        for (uint32_t qi = 0u; qi < QT; ++qi) {
                                            o_reg[qi][b] = sycl::fma(o_reg[qi][b], aw[qi], pv_w[qi] * v_term);
                                        }
                                    }
                                }
                                }
                            }

                            const uint32_t v_rht_b = kv_v_rht_block_xpu(kv_dt);
                            for (uint32_t qi = 0u; qi < QT; ++qi) {
                                const uint32_t tq = tq0 + qi;
                                if (tq < seq_q) {
                                    const float inv = (l_run[qi] > 0.0f) ? (1.0f / l_run[qi]) : 0.0f;
                                    float ov[kNB16];
                                    for (uint32_t b = 0u; b < kNB16; ++b) ov[b] = o_reg[qi][b] * inv;
                                    if (v_rht_b == 16u || v_rht_b == 32u) {
                                        for (uint32_t b = 0u; b < kNB16; ++b) {
                                            float x = ov[b];
                                            for (uint32_t st = 1u; st < 16u; st <<= 1u) {
                                                const float o = sycl::permute_group_by_xor(sg, x, st);
                                                x = ((lid & st) != 0u) ? (o - x) : (x + o);
                                            }
                                            ov[b] = x;
                                        }
                                        if (v_rht_b == 32u) {
                                            for (uint32_t b = 0u; b < kNB16; b += 2u) {
                                                const float u = ov[b], w = ov[b + 1u];
                                                ov[b]      = (u + w) * 0.17677669529663688f;
                                                ov[b + 1u] = (u - w) * 0.17677669529663688f;
                                            }
                                        } else {
                                            for (uint32_t b = 0u; b < kNB16; ++b) ov[b] *= 0.25f;
                                        }
                                        for (uint32_t b = 0u; b < kNB16; ++b) {
                                            const uint32_t d = (b << 4u) + lid;
                                            if (((kXpuKvI4rSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u) ov[b] = -ov[b];
                                        }
                                    }
                                    float* dst = op + (static_cast<std::size_t>(tq) * n_h + h) * HD_V;
                                    for (uint32_t b = 0u; b < kNB16; ++b) dst[(b << 4u) + lid] = ov[b];
                                }
                            }
                        });
                    });
                };

                auto launch_xpu_prefill_hd512 = [&]() {
                    // 4-subgroup D-split HD=512 prefill: local_size=64 (4 x SIMD16), QT=4 queries/WG!
                    // Each subgroup owns 128 dims (8 blocks -> q16[4][8] + o_reg[4][8] = ~48 GRFs, ZERO spills!),
                    // loads only 1/4 of K and 1/4 of V per token, and reuses each token across 4 queries!
                    constexpr uint32_t kQT = 4u;
                    constexpr uint32_t kSubB16 = 8u;   // 128 dims per subgroup
                    constexpr uint32_t kSubB32 = 4u;   // 4 x 32-dim K blocks per subgroup
                    constexpr uint32_t kKScW9  = 8u;   // 16 FP16 scales = 8 u32 words
                    constexpr uint32_t kVScW   = 8u;   // 32 E4M3 scales = 8 u32 words
                    const uint32_t n_q_tiles = (seq_q + kQT - 1u) / kQT;
                    const uint32_t n_groups = n_q_tiles * n_h;

                    q_.submit([&](sycl::handler& cgh) {
                        sycl::local_accessor<float, 1> s_red(sycl::range<1>(4u * kQT), cgh);
                        cgh.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(n_groups) * 64u, 64u),
                            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                            const uint32_t gid = static_cast<uint32_t>(item.get_group(0));
                            const uint32_t qt  = gid / n_h;
                            const uint32_t h   = gid % n_h;
                            const uint32_t tid = static_cast<uint32_t>(item.get_local_id(0));
                            const uint32_t sg_id = tid >> 4u;  // 0..3
                            const uint32_t lid   = tid & 15u;  // 0..15
                            const uint32_t b16_off = sg_id * kSubB16;
                            const uint32_t b32_off = sg_id * kSubB32;
                            const uint32_t kvh = h / gqa;
                            const uint32_t tq0 = qt * kQT;
                            auto sg = item.get_sub_group();

                            int16_t q16[kQT][kSubB16];
                            float q_sc_s[kQT];
                            float o_reg[kQT][kSubB16];
                            float m_run[kQT], l_run[kQT];
                            uint32_t q_min[kQT], q_max[kQT];
                            uint32_t loop_min = seq_kv, loop_max = 0u;

                            float qf[kQT][kSubB16];
                            for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                const uint32_t tq = tq0 + qi;
                                m_run[qi] = -3.402823466e+38f;
                                l_run[qi] = 0.0f;
                                float am_l = 0.0f;
                                if (tq < seq_q) {
                                    const uint32_t mk = is_causal ? sycl::min(seq_kv, pos_off + tq + 1u) : seq_kv;
                                    const uint32_t mn = (swin > 0u && mk > swin) ? (mk - swin) : 0u;
                                    q_min[qi] = mn; q_max[qi] = mk;
                                    if (mn < loop_min) loop_min = mn;
                                    if (mk > loop_max) loop_max = mk;
                                    const uint32_t k_rht_b = kv_k_rht_block_xpu(kv_dt);
                                    const std::size_t qb = (static_cast<std::size_t>(tq) * n_h + h) * 512u;
                                    for (uint32_t b = 0u; b < kSubB16; ++b) {
                                        const uint32_t d = ((b16_off + b) << 4u) + lid;
                                        float v = qp[qb + d];
                                        if (k_rht_b == 32u && (((kXpuKvI4rSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u)) v = -v;
                                        qf[qi][b] = v;
                                    }
                                    if (k_rht_b == 32u) {
                                        for (uint32_t b = 0u; b < kSubB16; ++b) {
                                            float x = qf[qi][b];
                                            for (uint32_t st = 1u; st < 16u; st <<= 1u) {
                                                const float o = sycl::permute_group_by_xor(sg, x, st);
                                                x = ((lid & st) != 0u) ? (o - x) : (x + o);
                                            }
                                            qf[qi][b] = x;
                                        }
                                        for (uint32_t b = 0u; b < kSubB16; b += 2u) {
                                            const float u = qf[qi][b], w = qf[qi][b + 1u];
                                            qf[qi][b]      = (u + w) * 0.17677669529663688f;
                                            qf[qi][b + 1u] = (u - w) * 0.17677669529663688f;
                                        }
                                    }
                                    for (uint32_t b = 0u; b < kSubB16; ++b) {
                                        am_l = sycl::fmax(am_l, sycl::fabs(qf[qi][b]));
                                    }
                                } else {
                                    q_min[qi] = 1u; q_max[qi] = 0u;
                                    for (uint32_t b = 0u; b < kSubB16; ++b) qf[qi][b] = 0.0f;
                                }
                                const float am_sg = sycl::reduce_over_group(sg, am_l, sycl::maximum<float>{});
                                if (lid == 0u) s_red[sg_id * kQT + qi] = am_sg;
                            }
                            sycl::group_barrier(item.get_group());
                            for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                const float am_h = sycl::fmax(sycl::fmax(s_red[0u * kQT + qi], s_red[1u * kQT + qi]),
                                                              sycl::fmax(s_red[2u * kQT + qi], s_red[3u * kQT + qi]));
                                q_sc_s[qi] = am_h * (1.0f / 32767.0f) * scale;
                                const float q_inv = (am_h > 0.0f) ? (32767.0f / am_h) : 0.0f;
                                for (uint32_t b = 0u; b < kSubB16; ++b) {
                                    const int32_t qv = static_cast<int32_t>(sycl::round(qf[qi][b] * q_inv));
                                    q16[qi][b] = static_cast<int16_t>(qv > 32767 ? 32767 : (qv < -32767 ? -32767 : qv));
                                    o_reg[qi][b] = 0.0f;
                                }
                            }
                            sycl::group_barrier(item.get_group());

                            const uint32_t w_off_k = lid >> 2u;
                            const uint32_t sh_k    = (lid & 3u) * 8u;
                            const uint32_t w_off_v = lid >> 3u;
                            const uint32_t sh_v    = (lid & 7u) * 4u;

                            for (uint32_t tk = loop_min; tk < loop_max; ++tk) {
                                const std::size_t tok_h = static_cast<std::size_t>(tk) * n_kv_h + kvh;
                                const std::size_t kb = tok_h * k_stride_w;
                                const std::size_t vb = tok_h * v_stride_w;

                                float fdot[kQT] = {0.0f, 0.0f, 0.0f, 0.0f};
                                if (k_dt_fast == 9u) {
                                    for (uint32_t bi = 0u; bi < kSubB32; ++bi) {
                                        const uint32_t b32 = b32_off + bi;
                                        const uint32_t ksw = kp[kb + (b32 >> 1u)];
                                        const float ksc = f16_bits_to_f32(static_cast<uint16_t>((ksw >> ((b32 & 1u) * 16u)) & 0xFFFFu));
                                        const uint32_t b0 = b32 << 1u;
                                        const uint32_t kw0 = kp[kb + kKScW9 + (b0 << 2u) + w_off_k];
                                        const uint32_t kw1 = kp[kb + kKScW9 + ((b0 + 1u) << 2u) + w_off_k];
                                        const int32_t ki0 = static_cast<int32_t>(static_cast<int8_t>((kw0 >> sh_k) & 0xFFu));
                                        const int32_t ki1 = static_cast<int32_t>(static_cast<int8_t>((kw1 >> sh_k) & 0xFFu));
                                        const uint32_t lb0 = bi << 1u;
                                        for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                            const int32_t idot = static_cast<int32_t>(q16[qi][lb0]) * ki0 +
                                                                 static_cast<int32_t>(q16[qi][lb0 + 1u]) * ki1;
                                            fdot[qi] = sycl::fma(static_cast<float>(idot), ksc, fdot[qi]);
                                        }
                                    }
                                } else if (k_dt_fast == 1u) {
                                    const uint32_t w_f16 = lid >> 1u;
                                    const uint32_t sh_f16 = (lid & 1u) * 16u;
                                    for (uint32_t bi = 0u; bi < kSubB16; ++bi) {
                                        const uint32_t b = b16_off + bi;
                                        const uint32_t kw = kp[kb + (b << 3u) + w_f16];
                                        const float kf = f16_bits_to_f32(static_cast<uint16_t>((kw >> sh_f16) & 0xFFFFu));
                                        for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                            fdot[qi] = sycl::fma(static_cast<float>(q16[qi][bi]), kf, fdot[qi]);
                                        }
                                    }
                                } else {
                                    float k_sc = 0.0f;
                                    const uint32_t khu = kp[kb];
                                    std::memcpy(&k_sc, &khu, 4);
                                    const uint32_t ksw0 = kp[kb + 1u + (sg_id << 1u) + 0u];
                                    const uint32_t ksw1 = kp[kb + 1u + (sg_id << 1u) + 1u];
                                    for (uint32_t bi = 0u; bi < kSubB16; ++bi) {
                                        const uint32_t b = b16_off + bi;
                                        const uint32_t sw = (bi < 4u) ? ksw0 : ksw1;
                                        const uint32_t fp8 = (sw >> ((bi & 3u) * 8u)) & 0xFFu;
                                        const float bsc = 0.5f * k_sc * xpu_fp8_e4m3_pos_to_f32(fp8);
                                        const uint32_t vw = kp[kb + 1u + kVScW + (b << 1u) + w_off_v];
                                        const int32_t ki = xpu_e2m1_to_i8((vw >> sh_v) & 0x0Fu);
                                        for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                            fdot[qi] = sycl::fma(static_cast<float>(static_cast<int32_t>(q16[qi][bi]) * ki), bsc, fdot[qi]);
                                        }
                                    }
                                }
                                for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                    const float sg_dot = sycl::reduce_over_group(sg, fdot[qi], sycl::plus<float>{});
                                    if (lid == 0u) s_red[sg_id * kQT + qi] = sg_dot;
                                }
                                sycl::group_barrier(item.get_group());

                                float pv_w[kQT], aw[kQT];
                                for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                    const float tot_f = (s_red[0u * kQT + qi] + s_red[1u * kQT + qi]) +
                                                        (s_red[2u * kQT + qi] + s_red[3u * kQT + qi]);
                                    if (tk >= q_min[qi] && tk < q_max[qi]) {
                                        float score = tot_f * q_sc_s[qi];
                                        if (softcap > 0.0f) score = softcap * sycl::tanh(score / softcap);
                                        const float m_new = sycl::fmax(m_run[qi], score);
                                        aw[qi] = sycl::native::exp(m_run[qi] - m_new);
                                        pv_w[qi] = sycl::native::exp(score - m_new);
                                        l_run[qi] = l_run[qi] * aw[qi] + pv_w[qi];
                                        m_run[qi] = m_new;
                                    } else {
                                        aw[qi] = 1.0f;
                                        pv_w[qi] = 0.0f;
                                    }
                                }

                                float v_sc = 0.0f;
                                const uint32_t vhu = vp[vb];
                                std::memcpy(&v_sc, &vhu, 4);
                                constexpr uint32_t kDatW512 = 64u;
                                if (v_dt_fast == 9u) {
                                    for (uint32_t bi = 0u; bi < kSubB16; ++bi) {
                                        const uint32_t b = b16_off + bi;
                                        const uint32_t b32 = b >> 1u;
                                        const uint32_t sw = vp[vb + (b32 >> 1u)];
                                        const float bsc = f16_bits_to_f32(static_cast<uint16_t>((sw >> ((b32 & 1u) * 16u)) & 0xFFFFu));
                                        const uint32_t d = (b << 4u) + lid;
                                        const uint32_t qw = vp[vb + kKScW9 + (d >> 2u)];
                                        const int8_t q = static_cast<int8_t>((qw >> ((d & 3u) * 8u)) & 0xFFu);
                                        const float v_term = bsc * static_cast<float>(q);
                                        for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                            o_reg[qi][bi] = sycl::fma(o_reg[qi][bi], aw[qi], pv_w[qi] * v_term);
                                        }
                                    }
                                } else if (v_dt_fast == 17u || v_dt_fast == 18u) {
                                    const bool is5 = (v_dt_fast == 17u);
                                    const int32_t kHalf = is5 ? 16 : 32;
                                    const float inv_l = is5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
                                    const float gs_step = f16_bits_to_f32(static_cast<uint16_t>(vhu & 0xFFFFu)) * (inv_l * (1.0f / 255.0f));
                                    const float gz_step = f16_bits_to_f32(static_cast<uint16_t>(vhu >> 16u)) * (1.0f / 127.0f);
                                    const uint32_t vsw0 = vp[vb + 1u + (sg_id << 1u) + 0u];
                                    const uint32_t vsw1 = vp[vb + 1u + (sg_id << 1u) + 1u];
                                    const uint32_t vswz_0 = vp[vb + 1u + kVScW + (sg_id << 1u) + 0u];
                                    const uint32_t vswz_1 = vp[vb + 1u + kVScW + (sg_id << 1u) + 1u];
                                    const std::size_t lo_base = vb + 1u + 2u * kVScW;
                                    const std::size_t hi_base = lo_base + kDatW512;
                                    for (uint32_t bi = 0u; bi < kSubB16; ++bi) {
                                        const uint32_t b = b16_off + bi;
                                        const uint32_t su = (((bi < 4u) ? vsw0 : vsw1) >> ((bi & 3u) * 8u)) & 0xFFu;
                                        const int8_t   zi = static_cast<int8_t>((((bi < 4u) ? vswz_0 : vswz_1) >> ((bi & 3u) * 8u)) & 0xFFu);
                                        const float sc_b  = gs_step * static_cast<float>(su);
                                        const float z_eff = gz_step * static_cast<float>(zi) + 0.5f * sc_b;
                                        const uint32_t lo4 = (vp[lo_base + (b << 1u) + w_off_v] >> sh_v) & 0x0Fu;
                                        const uint32_t hi  = is5
                                            ? ((vp[hi_base + (b >> 1u)] >> (((b & 1u) * 16u) + lid)) & 0x01u)
                                            : ((vp[hi_base + b] >> (lid * 2u)) & 0x03u);
                                        const int32_t qi_v = static_cast<int32_t>(lo4 | (hi << 4u)) - kHalf;
                                        const float v_term = z_eff + sc_b * static_cast<float>(qi_v);
                                        for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                            o_reg[qi][bi] = sycl::fma(o_reg[qi][bi], aw[qi], pv_w[qi] * v_term);
                                        }
                                    }
                                } else {
                                const uint32_t vsw0 = vp[vb + 1u + (sg_id << 1u) + 0u];
                                const uint32_t vsw1 = vp[vb + 1u + (sg_id << 1u) + 1u];
                                if (v_dt_fast == 15u) {
                                    const uint32_t vswz_0 = vp[vb + 1u + kVScW + (sg_id << 1u) + 0u];
                                    const uint32_t vswz_1 = vp[vb + 1u + kVScW + (sg_id << 1u) + 1u];
                                    const std::size_t p0_base = vb + 1u + 2u * kVScW;
                                    for (uint32_t bi = 0u; bi < kSubB16; ++bi) {
                                        const uint32_t b = b16_off + bi;
                                        const uint32_t s0w = (bi < 4u) ? vsw0 : vsw1;
                                        const uint32_t zw  = (bi < 4u) ? vswz_0 : vswz_1;
                                        const uint32_t s0b = (s0w >> ((bi & 3u) * 8u)) & 0xFFu;
                                        const uint32_t zb  = (zw  >> ((bi & 3u) * 8u)) & 0xFFu;
                                        const uint32_t w0  = vp[p0_base + (b << 1u) + w_off_v];
                                        const int32_t q0   = xpu_int4_sm_to_i32((w0 >> sh_v) & 0x0Fu);
                                        const float v_term = v_sc * (xpu_fp8_e4m3_pos_to_f32(s0b) * static_cast<float>(q0)
                                                                   + 7.0f * xpu_fp8_e4m3_signed_to_f32(zb));
                                        for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                            o_reg[qi][bi] = sycl::fma(o_reg[qi][bi], aw[qi], pv_w[qi] * v_term);
                                        }
                                    }
                                } else if (v_dt_fast == 11u) {
                                    const float g15 = v_sc * (1.0f / 15.0f);
                                    const std::size_t p0_base = vb + 1u + kVScW;
                                    const std::size_t p1_base = p0_base + kDatW512;
                                    for (uint32_t bi = 0u; bi < kSubB16; ++bi) {
                                        const uint32_t b = b16_off + bi;
                                        const uint32_t sw = (bi < 4u) ? vsw0 : vsw1;
                                        const uint32_t fp8 = (sw >> ((bi & 3u) * 8u)) & 0xFFu;
                                        const uint32_t w0 = vp[p0_base + (b << 1u) + w_off_v];
                                        const uint32_t w1 = vp[p1_base + (b << 1u) + w_off_v];
                                        const int32_t q0 = xpu_int4_sm_to_i32((w0 >> sh_v) & 0x0Fu);
                                        const int32_t q1 = xpu_int4_sm_to_i32((w1 >> sh_v) & 0x0Fu);
                                        const float v_term = (g15 * xpu_fp8_e4m3_pos_to_f32(fp8)) * static_cast<float>(q0 * 15 + q1);
                                        for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                            o_reg[qi][bi] = sycl::fma(o_reg[qi][bi], aw[qi], pv_w[qi] * v_term);
                                        }
                                    }
                                } else if (v_dt_fast == 13u) {
                                    const uint32_t vsw1_0 = vp[vb + 1u + kVScW + (sg_id << 1u) + 0u];
                                    const uint32_t vsw1_1 = vp[vb + 1u + kVScW + (sg_id << 1u) + 1u];
                                    const std::size_t p0_base = vb + 1u + 2u * kVScW;
                                    const std::size_t p1_base = p0_base + kDatW512;
                                    for (uint32_t bi = 0u; bi < kSubB16; ++bi) {
                                        const uint32_t b = b16_off + bi;
                                        const uint32_t s0w = (bi < 4u) ? vsw0 : vsw1;
                                        const uint32_t s1w = (bi < 4u) ? vsw1_0 : vsw1_1;
                                        const uint32_t s0b = (s0w >> ((bi & 3u) * 8u)) & 0xFFu;
                                        const uint32_t s1b = (s1w >> ((bi & 3u) * 8u)) & 0xFFu;
                                        const uint32_t w0 = vp[p0_base + (b << 1u) + w_off_v];
                                        const uint32_t w1 = vp[p1_base + (b << 1u) + w_off_v];
                                        const int32_t q0 = xpu_int4_sm_to_i32((w0 >> sh_v) & 0x0Fu);
                                        const int32_t q1 = xpu_int4_sm_to_i32((w1 >> sh_v) & 0x0Fu);
                                        const float v_term = v_sc * (xpu_fp8_e4m3_pos_to_f32(s0b) * static_cast<float>(q0)
                                                                   + (0.0625f * xpu_fp8_e4m3_pos_to_f32(s1b)) * static_cast<float>(q1));
                                        for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                            o_reg[qi][bi] = sycl::fma(o_reg[qi][bi], aw[qi], pv_w[qi] * v_term);
                                        }
                                    }
                                } else {
                                    const float hs_v = 0.5f * v_sc;
                                    for (uint32_t bi = 0u; bi < kSubB16; ++bi) {
                                        const uint32_t b = b16_off + bi;
                                        const uint32_t sw = (bi < 4u) ? vsw0 : vsw1;
                                        const uint32_t fp8 = (sw >> ((bi & 3u) * 8u)) & 0xFFu;
                                        const uint32_t vw = vp[vb + 1u + kVScW + (b << 1u) + w_off_v];
                                        const int32_t vi = xpu_e2m1_to_i8((vw >> sh_v) & 0x0Fu);
                                        const float v_term = (hs_v * xpu_fp8_e4m3_pos_to_f32(fp8)) * static_cast<float>(vi);
                                        for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                            o_reg[qi][bi] = sycl::fma(o_reg[qi][bi], aw[qi], pv_w[qi] * v_term);
                                        }
                                    }
                                }
                                }
                                sycl::group_barrier(item.get_group());
                            }

                            const uint32_t v_rht_b = kv_v_rht_block_xpu(kv_dt);
                            for (uint32_t qi = 0u; qi < kQT; ++qi) {
                                const uint32_t tq = tq0 + qi;
                                if (tq < seq_q) {
                                    const float inv = (l_run[qi] > 0.0f) ? (1.0f / l_run[qi]) : 0.0f;
                                    float ov[kSubB16];
                                    for (uint32_t bi = 0u; bi < kSubB16; ++bi) ov[bi] = o_reg[qi][bi] * inv;
                                    if (v_rht_b == 16u || v_rht_b == 32u) {
                                        for (uint32_t bi = 0u; bi < kSubB16; ++bi) {
                                            float x = ov[bi];
                                            for (uint32_t st = 1u; st < 16u; st <<= 1u) {
                                                const float o = sycl::permute_group_by_xor(sg, x, st);
                                                x = ((lid & st) != 0u) ? (o - x) : (x + o);
                                            }
                                            ov[bi] = x;
                                        }
                                        if (v_rht_b == 32u) {
                                            for (uint32_t bi = 0u; bi < kSubB16; bi += 2u) {
                                                const float u = ov[bi], w = ov[bi + 1u];
                                                ov[bi]      = (u + w) * 0.17677669529663688f;
                                                ov[bi + 1u] = (u - w) * 0.17677669529663688f;
                                            }
                                        } else {
                                            for (uint32_t bi = 0u; bi < kSubB16; ++bi) ov[bi] *= 0.25f;
                                        }
                                        for (uint32_t bi = 0u; bi < kSubB16; ++bi) {
                                            const uint32_t d = ((b16_off + bi) << 4u) + lid;
                                            if (((kXpuKvI4rSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u) ov[bi] = -ov[bi];
                                        }
                                    }
                                    float* dst = op + (static_cast<std::size_t>(tq) * n_h + h) * 512u;
                                    for (uint32_t bi = 0u; bi < kSubB16; ++bi) {
                                        dst[((b16_off + bi) << 4u) + lid] = ov[bi];
                                    }
                                }
                            }
                        });
                    });
                };

                // Cooperative SLM FlashAttention-2 Prefill for HD=64/128/256 (qs4/5/6/8/16 & i8):
                // - Br=8 SIMD16 subgroups (128 threads/WG), 1 query/subgroup -> ~40 GRFs/thread (ZERO Xe-LP spills!)
                // - All 128 threads cooperatively decode Bc=4 KV tokens into bank-conflict-free SLM s_K/s_V (8x less decode!)
                // - Exact FP32 Q in registers (zero Q quantization error) with fused in-register RHT32 Q + RHT16/32 O!
                auto launch_xpu_prefill_slm_fa2 = [&]<uint32_t HD_V, uint32_t K_SPEC, uint32_t V_SPEC>() {
                    constexpr uint32_t kNB16  = HD_V >> 4u;
                    constexpr uint32_t kNB32  = HD_V >> 5u;
                    constexpr uint32_t kKScW9 = ((kNB32 * 2u) + 3u) >> 2u;
                    constexpr uint32_t kVScW  = (kNB16 + 3u) >> 2u;
                    constexpr uint32_t kDatW  = HD_V >> 3u;
                    constexpr uint32_t kBr    = 8u;
                    constexpr uint32_t kBc    = 4u;
                    constexpr uint32_t kWg    = kBr * 16u; // 128 threads/WG
                    const uint32_t n_q_tiles  = (seq_q + kBr - 1u) / kBr;
                    const uint32_t total_wg   = n_q_tiles * n_h;

                    q_.submit([&](sycl::handler& cgh) {
                        sycl::local_accessor<float, 1> s_K(sycl::range<1>(kBc * HD_V), cgh);
                        sycl::local_accessor<float, 1> s_V(sycl::range<1>(kBc * HD_V), cgh);
                        cgh.parallel_for(sycl::nd_range<1>(static_cast<std::size_t>(total_wg) * kWg, kWg),
                            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                            const uint32_t wg_id = static_cast<uint32_t>(item.get_group(0));
                            const uint32_t tid   = static_cast<uint32_t>(item.get_local_id(0));
                            const uint32_t ly    = tid >> 4u;   // 0..7 (query row in WG)
                            const uint32_t lid   = tid & 15u;   // 0..15 (lane in SIMD16 subgroup)
                            const uint32_t h     = wg_id / n_q_tiles;
                            const uint32_t qt    = wg_id % n_q_tiles;
                            const uint32_t kvh   = h / gqa;
                            const uint32_t q0    = qt * kBr;
                            const uint32_t tq    = q0 + ly;
                            const bool q_valid   = (tq < seq_q);
                            const uint32_t k_rht_b = kv_k_rht_block_xpu(kv_dt);
                            const uint32_t v_rht_b = kv_v_rht_block_xpu(kv_dt);
                            auto sg = item.get_sub_group();

                            float q_reg[kNB16];
                            float o_reg[kNB16];
                            #pragma unroll
                            for (uint32_t b = 0u; b < kNB16; ++b) { q_reg[b] = 0.0f; o_reg[b] = 0.0f; }

                            if (q_valid) {
                                const std::size_t qb = (static_cast<std::size_t>(tq) * n_h + h) * HD_V;
                                #pragma unroll
                                for (uint32_t b = 0u; b < kNB16; ++b) {
                                    const uint32_t d = (b << 4u) + lid;
                                    float v = qp[qb + d];
                                    if (k_rht_b == 32u && (((kXpuKvI4rSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u)) v = -v;
                                    q_reg[b] = v;
                                }
                                if (k_rht_b == 32u) {
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        float x = q_reg[b];
                                        #pragma unroll
                                        for (uint32_t st = 1u; st < 16u; st <<= 1u) {
                                            const float o = sycl::permute_group_by_xor(sg, x, st);
                                            x = ((lid & st) != 0u) ? (o - x) : (x + o);
                                        }
                                        q_reg[b] = x;
                                    }
                                    const float sc_rht = 0.17677669529663688f * scale;
                                    for (uint32_t b = 0u; b < kNB16; b += 2u) {
                                        const float u = q_reg[b], w = q_reg[b + 1u];
                                        q_reg[b]      = (u + w) * sc_rht;
                                        q_reg[b + 1u] = (u - w) * sc_rht;
                                    }
                                } else {
                                    #pragma unroll
                                    for (uint32_t b = 0u; b < kNB16; ++b) q_reg[b] *= scale;
                                }
                            }

                            const uint32_t q_last    = sycl::min(seq_q - 1u, q0 + kBr - 1u);
                            const uint32_t wg_max_kv = is_causal ? sycl::min(seq_kv, pos_off + q_last + 1u) : seq_kv;
                            const uint32_t q0_max_kv = is_causal ? sycl::min(seq_kv, pos_off + q0 + 1u) : seq_kv;
                            const uint32_t wg_min_kv = (swin > 0u && q0_max_kv > swin) ? (q0_max_kv - swin) : 0u;
                            const uint32_t my_max_kv = q_valid ? (is_causal ? sycl::min(seq_kv, pos_off + tq + 1u) : seq_kv) : 0u;
                            const uint32_t my_min_kv = (q_valid && swin > 0u && my_max_kv > swin) ? (my_max_kv - swin) : 0u;

                            float m_run = -3.402823466e+38f;
                            float l_run = 0.0f;

                            for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += kBc) {
                                const uint32_t tile_n = sycl::min(kBc, wg_max_kv - t0);
                                // Cooperative K & V decode into SLM (1 element/thread/kt for HD=128!)
                                for (uint32_t kt = 0u; kt < tile_n; ++kt) {
                                    const std::size_t tok_h = static_cast<std::size_t>(t0 + kt) * n_kv_h + kvh;
                                    const std::size_t kb = tok_h * k_stride_w;
                                    const std::size_t vb = tok_h * v_stride_w;
                                    const uint32_t s_base = kt * HD_V;

                                    for (uint32_t d = tid; d < HD_V; d += kWg) {
                                        float kv_f = 0.0f;
                                        if constexpr (K_SPEC == 9u) {
                                            const uint32_t b32 = d >> 5u;
                                            const uint32_t ksw = kp[kb + (b32 >> 1u)];
                                            const float ksc = f16_bits_to_f32(static_cast<uint16_t>((ksw >> ((b32 & 1u) * 16u)) & 0xFFFFu));
                                            const uint32_t kw = kp[kb + kKScW9 + (d >> 2u)];
                                            kv_f = ksc * static_cast<float>(static_cast<int8_t>((kw >> ((d & 3u) * 8u)) & 0xFFu));
                                        } else { // K_SPEC == 1u (F16)
                                            const uint32_t kw = kp[kb + (d >> 1u)];
                                            kv_f = f16_bits_to_f32(static_cast<uint16_t>((kw >> ((d & 1u) * 16u)) & 0xFFFFu));
                                        }
                                        s_K[s_base + d] = kv_f;

                                        float vv_f = 0.0f;
                                        if constexpr (V_SPEC == 9u) {
                                            const uint32_t b32 = d >> 5u;
                                            const uint32_t vsw = vp[vb + (b32 >> 1u)];
                                            const float vsc = f16_bits_to_f32(static_cast<uint16_t>((vsw >> ((b32 & 1u) * 16u)) & 0xFFFFu));
                                            const uint32_t vw = vp[vb + kKScW9 + (d >> 2u)];
                                            vv_f = vsc * static_cast<float>(static_cast<int8_t>((vw >> ((d & 3u) * 8u)) & 0xFFu));
                                        } else if constexpr (V_SPEC == 17u || V_SPEC == 18u) {
                                            constexpr bool is5 = (V_SPEC == 17u);
                                            constexpr int32_t kHalf = is5 ? 16 : 32;
                                            constexpr float inv_l = is5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
                                            const uint32_t vhu = vp[vb];
                                            const float gs_step = f16_bits_to_f32(static_cast<uint16_t>(vhu & 0xFFFFu)) * (inv_l * (1.0f / 255.0f));
                                            const float gz_step = f16_bits_to_f32(static_cast<uint16_t>(vhu >> 16u)) * (1.0f / 127.0f);
                                            const uint32_t b16 = d >> 4u;
                                            const uint32_t l16 = d & 15u;
                                            const uint32_t su = (vp[vb + 1u + (b16 >> 2u)] >> ((b16 & 3u) * 8u)) & 0xFFu;
                                            const int8_t   zi = static_cast<int8_t>((vp[vb + 1u + kVScW + (b16 >> 2u)] >> ((b16 & 3u) * 8u)) & 0xFFu);
                                            const float sc_b  = gs_step * static_cast<float>(su);
                                            const float z_eff = gz_step * static_cast<float>(zi) + 0.5f * sc_b;
                                            const std::size_t lo_base = vb + 1u + 2u * kVScW;
                                            const std::size_t hi_base = lo_base + kDatW;
                                            const uint32_t lo4 = (vp[lo_base + (b16 << 1u) + (l16 >> 3u)] >> ((l16 & 7u) * 4u)) & 0x0Fu;
                                            const uint32_t hi  = is5
                                                ? ((vp[hi_base + (b16 >> 1u)] >> (((b16 & 1u) * 16u) + l16)) & 0x01u)
                                                : ((vp[hi_base + b16] >> (l16 * 2u)) & 0x03u);
                                            const int32_t qi_v = static_cast<int32_t>(lo4 | (hi << 4u)) - kHalf;
                                            vv_f = sycl::fma(sc_b, static_cast<float>(qi_v), z_eff);
                                        } else { // V_SPEC == 15u (qs4)
                                            float v_sc = 0.0f;
                                            const uint32_t vhu = vp[vb];
                                            std::memcpy(&v_sc, &vhu, 4);
                                            const uint32_t b16 = d >> 4u;
                                            const uint32_t l16 = d & 15u;
                                            const uint32_t s0b = (vp[vb + 1u + (b16 >> 2u)] >> ((b16 & 3u) * 8u)) & 0xFFu;
                                            const uint32_t zb  = (vp[vb + 1u + kVScW + (b16 >> 2u)] >> ((b16 & 3u) * 8u)) & 0xFFu;
                                            const std::size_t p0_base = vb + 1u + 2u * kVScW;
                                            const uint32_t w0  = vp[p0_base + (b16 << 1u) + (l16 >> 3u)];
                                            const int32_t q0   = xpu_int4_sm_to_i32((w0 >> ((l16 & 7u) * 4u)) & 0x0Fu);
                                            vv_f = v_sc * (xpu_fp8_e4m3_pos_to_f32(s0b) * static_cast<float>(q0)
                                                         + 7.0f * xpu_fp8_e4m3_signed_to_f32(zb));
                                        }
                                        s_V[s_base + d] = vv_f;
                                    }
                                }
                                sycl::group_barrier(item.get_group());

                                for (uint32_t kt = 0u; kt < tile_n; ++kt) {
                                    const uint32_t tk = t0 + kt;
                                    const bool active = q_valid && (tk >= my_min_kv) && (tk < my_max_kv);
                                    float dot = 0.0f;
                                    if (active) {
                                        const uint32_t k_off = kt * HD_V + lid;
                                        #pragma unroll
                                        for (uint32_t b = 0u; b < kNB16; ++b) {
                                            dot = sycl::fma(q_reg[b], s_K[k_off + (b << 4u)], dot);
                                        }
                                    }
                                    float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>{});
                                    if (active) {
                                        if (softcap > 0.0f) score = softcap * sycl::tanh(score / softcap);
                                        const float m_new = sycl::fmax(m_run, score);
                                        const float aw    = sycl::native::exp(m_run - m_new);
                                        const float pv_w  = sycl::native::exp(score - m_new);
                                        l_run = sycl::fma(l_run, aw, pv_w);
                                        m_run = m_new;
                                        const uint32_t v_off = kt * HD_V + lid;
                                        #pragma unroll
                                        for (uint32_t b = 0u; b < kNB16; ++b) {
                                            o_reg[b] = sycl::fma(o_reg[b], aw, pv_w * s_V[v_off + (b << 4u)]);
                                        }
                                    }
                                }
                                if (t0 + kBc < wg_max_kv) sycl::group_barrier(item.get_group());
                            }

                            if (q_valid) {
                                const float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
                                #pragma unroll
                                for (uint32_t b = 0u; b < kNB16; ++b) o_reg[b] *= inv;
                                if (v_rht_b == 16u || v_rht_b == 32u) {
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        float x = o_reg[b];
                                        #pragma unroll
                                        for (uint32_t st = 1u; st < 16u; st <<= 1u) {
                                            const float o = sycl::permute_group_by_xor(sg, x, st);
                                            x = ((lid & st) != 0u) ? (o - x) : (x + o);
                                        }
                                        o_reg[b] = x;
                                    }
                                    if (v_rht_b == 32u) {
                                        for (uint32_t b = 0u; b < kNB16; b += 2u) {
                                            const float u = o_reg[b], w = o_reg[b + 1u];
                                            o_reg[b]      = (u + w) * 0.17677669529663688f;
                                            o_reg[b + 1u] = (u - w) * 0.17677669529663688f;
                                        }
                                    } else {
                                        #pragma unroll
                                        for (uint32_t b = 0u; b < kNB16; ++b) o_reg[b] *= 0.25f;
                                    }
                                    #pragma unroll
                                    for (uint32_t b = 0u; b < kNB16; ++b) {
                                        const uint32_t d = (b << 4u) + lid;
                                        if (((kXpuKvI4rSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u) o_reg[b] = -o_reg[b];
                                    }
                                }
                                float* dst = op + (static_cast<std::size_t>(tq) * n_h + h) * HD_V;
                                #pragma unroll
                                for (uint32_t b = 0u; b < kNB16; ++b) dst[(b << 4u) + lid] = o_reg[b];
                            }
                        });
                    });
                };

                auto dispatch_prefill_hd = [&]<uint32_t HD_V, uint32_t QT>() {
                    if      (k_dt_fast == 9u && v_dt_fast == 9u)  launch_xpu_prefill_slm_fa2.template operator()<HD_V, 9u,  9u>();
                    else if (k_dt_fast == 9u && v_dt_fast == 18u) launch_xpu_prefill_slm_fa2.template operator()<HD_V, 9u, 18u>();
                    else if (k_dt_fast == 9u && v_dt_fast == 15u) launch_xpu_prefill_slm_fa2.template operator()<HD_V, 9u, 15u>();
                    else if (k_dt_fast == 9u && v_dt_fast == 17u) launch_xpu_prefill_slm_fa2.template operator()<HD_V, 9u, 17u>();
                    else if (k_dt_fast == 1u && v_dt_fast == 9u)  launch_xpu_prefill_slm_fa2.template operator()<HD_V, 1u,  9u>();
                    else                                          launch_xpu_prefill.template operator()<HD_V, QT, 0u,  0u>();
                };
                if      (hd_val == 64u)  dispatch_prefill_hd.template operator()<64u, 4u>();
                else if (hd_val == 128u) dispatch_prefill_hd.template operator()<128u, 4u>();
                else if (hd_val == 256u) dispatch_prefill_hd.template operator()<256u, 2u>();
                else                     launch_xpu_prefill_hd512();
                return Status::ok();
            }
        }

        // Direct zero-FP16/FP32-dequant integer SIMD attention for NVFP4(5)/FP8(6)/MXFP8(7)/MXFP4(8)/Q8_NVFP4(9)!
        if (kv_dt >= 5u && kv_dt <= 9u && (p.head_dim & 15u) == 0u && p.head_dim <= 512u) {
            const uint32_t k_dt = kv_dt;
            const uint32_t v_dt = (kv_dt == 9u) ? 5u : kv_dt;
            const uint32_t k_stride_w = kv_stride_words_xpu(k_dt, p.head_dim);
            const uint32_t v_stride_w = kv_stride_words_xpu(v_dt, p.head_dim);
            constexpr std::size_t kWg = 16;
            const std::size_t n_heads_tot = static_cast<std::size_t>(p.seq_q) * p.n_heads;
            q_.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(n_heads_tot * kWg, kWg), [=](sycl::nd_item<1> item) {
                    const uint32_t w = static_cast<uint32_t>(item.get_group(0));
                    const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
                    const uint32_t tq = w / p.n_heads;
                    const uint32_t h = w % p.n_heads;
                    const uint32_t kvh = h / gqa;
                    const uint32_t hd = p.head_dim;
                    const uint32_t q_base = (tq * p.n_heads + h) * hd;
                    const uint32_t max_kv = p.causal ? sycl::min(p.seq_kv, p.pos_offset + tq + 1u) : p.seq_kv;
                    const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window) ? (max_kv - p.sliding_window) : 0u;
                    const uint32_t n_blks16 = hd >> 4u;
                    const uint32_t sc_w16 = (((hd + 15u) >> 4u) + 3u) >> 2u;
                    const uint32_t sc_w32 = (((hd + 31u) >> 5u) + 3u) >> 2u;
                    auto grp = item.get_group();

                    // Pre-quantize Q per 16-dim block to exact 15-bit signed int16 (lid owns elem lid of each block!)
                    int16_t q_s16[32];
                    float   q_sc[32];
                    float   o_reg[32];
                    for (uint32_t b = 0u; b < n_blks16; ++b) {
                        const float qv = qp[q_base + (b << 4u) + lid];
                        const float am = sycl::reduce_over_group(grp, sycl::fabs(qv), sycl::maximum<float>{});
                        const float d  = am * (1.0f / 32767.0f);
                        const float inv = (am > 0.0f) ? (32767.0f / am) : 0.0f;
                        q_sc[b] = d;
                        int32_t qi = static_cast<int32_t>(sycl::round(qv * inv));
                        if (qi > 32767) qi = 32767;
                        if (qi < -32767) qi = -32767;
                        q_s16[b] = static_cast<int16_t>(qi);
                        o_reg[b] = 0.0f;
                    }

                    auto load_i8_elem = [&](uint32_t eff_dt, const uint32_t* buf, uint32_t base_w, uint32_t b16, float& b_sc) -> int32_t {
                        const uint32_t d = (b16 << 4u) + lid;
                        if (eff_dt == 9u) {
                            const uint32_t n_blk32 = (hd + 31u) >> 5u;
                            const uint32_t sc_w9 = ((n_blk32 * 2u) + 3u) >> 2u;
                            const uint32_t b32 = b16 >> 1u;
                            const uint32_t sw = buf[base_w + (b32 >> 1u)];
                            b_sc = f16_bits_to_f32(static_cast<uint16_t>((sw >> ((b32 & 1u) * 16u)) & 0xFFFFu));
                            const uint32_t byte_v = (buf[base_w + sc_w9 + (d >> 2u)] >> ((d & 3u) * 8u)) & 0xFFu;
                            return static_cast<int32_t>(static_cast<int8_t>(byte_v));
                        } else if (eff_dt == 2u) {
                            float hsc = 0.0f; const uint32_t hu = buf[base_w]; std::memcpy(&hsc, &hu, 4);
                            b_sc = hsc;
                            const uint32_t byte_v = (buf[base_w + 1u + (d >> 2u)] >> ((d & 3u) * 8u)) & 0xFFu;
                            return static_cast<int32_t>(static_cast<int8_t>(byte_v));
                        } else if (eff_dt == 5u) {
                            float hsc = 0.0f; const uint32_t hu = buf[base_w]; std::memcpy(&hsc, &hu, 4);
                            const uint32_t fp8 = (buf[base_w + 1u + (b16 >> 2u)] >> ((b16 & 3u) * 8u)) & 0xFFu;
                            b_sc = 0.5f * hsc * xpu_fp8_e4m3_pos_to_f32(fp8);
                            const uint32_t nib = (buf[base_w + 1u + sc_w16 + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
                            return xpu_e2m1_to_i8(nib);
                        } else if (eff_dt == 8u) {
                            const uint32_t b32 = b16 >> 1u;
                            const uint32_t ue = (buf[base_w + (b32 >> 2u)] >> ((b32 & 3u) * 8u)) & 0xFFu;
                            b_sc = 0.5f * xpu_ue8m0_to_f32(ue);
                            const uint32_t nib = (buf[base_w + sc_w32 + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
                            return xpu_e2m1_to_i8(nib);
                        } else {
                            float base_s = 1.0f;
                            uint32_t dat_w = base_w + 1u;
                            if (eff_dt == 6u) {
                                const uint32_t hu = buf[base_w]; std::memcpy(&base_s, &hu, 4);
                            } else {
                                const uint32_t b32 = b16 >> 1u;
                                const uint32_t ue = (buf[base_w + (b32 >> 2u)] >> ((b32 & 3u) * 8u)) & 0xFFu;
                                base_s = xpu_ue8m0_to_f32(ue);
                                dat_w = base_w + sc_w32;
                            }
                            const uint32_t byte_v = (buf[dat_w + (d >> 2u)] >> ((d & 3u) * 8u)) & 0xFFu;
                            const uint32_t e_loc = (byte_v >> 3u) & 0xFu;
                            const uint32_t e_max = sycl::reduce_over_group(grp, e_loc, sycl::maximum<uint32_t>{});
                            const uint32_t e_eff = (e_max > 0u) ? e_max : 1u;
                            b_sc = base_s * xpu_exp_eff_to_scale(e_eff);
                            return xpu_fp8_to_i8(byte_v, e_eff);
                        }
                    };

                    float m_run = -3.402823466e+38f;
                    float l_run = 0.0f;
                    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
                        const uint32_t tok_h = tk * p.n_kv_heads + kvh;
                        const uint32_t k_base_w = tok_h * k_stride_w;
                        const uint32_t v_base_w = tok_h * v_stride_w;
                        float dot = 0.0f;
                        for (uint32_t b = 0u; b < n_blks16; ++b) {
                            float k_sc = 0.0f;
                            const int32_t ki = load_i8_elem(k_dt, kp, k_base_w, b, k_sc);
                            const int32_t prod = static_cast<int32_t>(q_s16[b]) * ki;
                            const int32_t bdot = sycl::reduce_over_group(grp, prod, sycl::plus<int32_t>{});
                            dot += static_cast<float>(bdot) * (q_sc[b] * k_sc);
                        }
                        float score = dot * scale;
                        if (p.logit_softcap > 0.0f) score = p.logit_softcap * sycl::tanh(score / p.logit_softcap);
                        const float m_new = sycl::fmax(m_run, score);
                        const float alpha_w = sycl::exp(m_run - m_new);
                        const float pv = sycl::exp(score - m_new);
                        l_run = l_run * alpha_w + pv;
                        for (uint32_t b = 0u; b < n_blks16; ++b) {
                            float v_sc = 0.0f;
                            const int32_t vi = load_i8_elem(v_dt, vp, v_base_w, b, v_sc);
                            o_reg[b] = o_reg[b] * alpha_w + (pv * v_sc) * static_cast<float>(vi);
                        }
                        m_run = m_new;
                    }
                    const float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
                    for (uint32_t b = 0u; b < n_blks16; ++b) {
                        op[q_base + (b << 4u) + lid] = o_reg[b] * inv;
                    }
                });
            });
            return Status::ok();
        }

        // Subgroup-cooperative (kWg=16) attention kernel: fits 128-GRF Intel Xe-LP & 256-GRF Alchemist/Battlemage
        // without 4 KB per-thread private register spills, while coalescing K/V loads across 16 SIMD lanes.
        constexpr std::size_t kWg = 16;
        const std::size_t n_heads_tot = static_cast<std::size_t>(p.seq_q) * p.n_heads;
        q_.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_rot(sycl::range<1>(512), cgh);
            cgh.parallel_for(sycl::nd_range<1>(n_heads_tot * kWg, kWg), [=](sycl::nd_item<1> item) {
                const uint32_t w = static_cast<uint32_t>(item.get_group(0));
                const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
                const uint32_t tq = w / p.n_heads;
                const uint32_t h = w % p.n_heads;
                const uint32_t kvh = h / gqa;
                const uint32_t hd = p.head_dim;
                const uint32_t cap = hd < 512u ? hd : 512u;
                const uint32_t q_base = (tq * p.n_heads + h) * hd;
                const uint32_t max_kv = p.causal ? sycl::min(p.seq_kv, p.pos_offset + tq + 1u) : p.seq_kv;
                const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window) ? (max_kv - p.sliding_window) : 0u;

                float q_reg[32];
                float o_reg[32];
                const uint32_t steps = (cap + kWg - 1u) / kWg;
                if (rotated) {
                    for (uint32_t d = lid; d < cap; d += kWg) s_rot[d] = qp[q_base + d];
                    sycl::group_barrier(item.get_group());
                    if (lid == 0u) fwht_rotate_xpu(&s_rot[0], cap);
                    sycl::group_barrier(item.get_group());
                    for (uint32_t s = 0; s < steps; ++s) {
                        const uint32_t d = lid + s * kWg;
                        q_reg[s] = (d < cap) ? s_rot[d] : 0.0f;
                        o_reg[s] = 0.0f;
                    }
                } else {
                    for (uint32_t s = 0; s < steps; ++s) {
                        const uint32_t d = lid + s * kWg;
                        q_reg[s] = (d < cap) ? qp[q_base + d] : 0.0f;
                        o_reg[s] = 0.0f;
                    }
                }

                float m_run = -3.402823466e+38f;
                float l_run = 0.0f;
                auto grp = item.get_group();
                const uint32_t k_dt_fb = kv_k_dt_xpu(kv_dt);
                const uint32_t v_dt_fb = kv_v_dt_xpu(kv_dt);
                const uint32_t k_sw_fb = kv_stride_words_xpu(k_dt_fb, hd);
                const uint32_t v_sw_fb = kv_stride_words_xpu(v_dt_fb, hd);
                for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
                    const uint32_t kv_base_k = (tk * p.n_kv_heads + kvh) * k_sw_fb;
                    const uint32_t kv_base_v = (tk * p.n_kv_heads + kvh) * v_sw_fb;
                    float partial = 0.0f;
                    for (uint32_t s = 0; s < steps; ++s) {
                        const uint32_t d = lid + s * kWg;
                        if (d < cap) partial += q_reg[s] * kv_load_elem_xpu(kp, kv_base_k, d, cap, k_dt_fb);
                    }
                    const float dot = sycl::reduce_over_group(grp, partial, sycl::plus<float>{});
                    float score = dot * scale;
                    if (p.logit_softcap > 0.0f) score = p.logit_softcap * sycl::tanh(score / p.logit_softcap);
                    const float m_new = sycl::fmax(m_run, score);
                    const float alpha_w = sycl::exp(m_run - m_new);
                    const float pv = sycl::exp(score - m_new);
                    l_run = l_run * alpha_w + pv;
                    for (uint32_t s = 0; s < steps; ++s) {
                        const uint32_t d = lid + s * kWg;
                        if (d < cap) o_reg[s] = o_reg[s] * alpha_w + pv * kv_load_elem_xpu(vp, kv_base_v, d, cap, v_dt_fb);
                    }
                    m_run = m_new;
                }

                const float inv = l_run > 0.0f ? (1.0f / l_run) : 0.0f;
                if (rotated) {
                    for (uint32_t s = 0; s < steps; ++s) {
                        const uint32_t d = lid + s * kWg;
                        if (d < cap) s_rot[d] = o_reg[s] * inv;
                    }
                    sycl::group_barrier(item.get_group());
                    if (lid == 0u) fwht_unrotate_xpu(&s_rot[0], cap);
                    sycl::group_barrier(item.get_group());
                    for (uint32_t d = lid; d < cap; d += kWg) op[q_base + d] = s_rot[d];
                } else {
                    for (uint32_t s = 0; s < steps; ++s) {
                        const uint32_t d = lid + s * kWg;
                        if (d < cap) op[q_base + d] = o_reg[s] * inv;
                    }
                }
            });
        });
        return Status::ok();
    }

    StatusOr<int32_t> op_argmax(Stream&, const Buffer& x, uint32_t count) override {
        if (count == 0u) return Status::invalid_argument("xpu op_argmax count=0");
        const auto* xp = static_cast<const float*>(x.native_handle());
        auto* out_idx = sycl::malloc_shared<int32_t>(1, q_);
        if (!out_idx) return Status::out_of_memory("xpu op_argmax alloc failed");
        constexpr std::size_t kWg = 256;
        q_.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_val(sycl::range<1>(kWg), cgh);
            sycl::local_accessor<int32_t, 1> s_idx(sycl::range<1>(kWg), cgh);
            cgh.parallel_for(sycl::nd_range<1>(kWg, kWg), [=](sycl::nd_item<1> item) {
                const uint32_t lid = static_cast<uint32_t>(item.get_local_id(0));
                float bv = -3.402823466e+38f;
                int32_t bi = 0;
                for (uint32_t i = lid; i < count; i += kWg) {
                    const float v = xp[i];
                    if (v > bv || (v == bv && static_cast<int32_t>(i) < bi)) { bv = v; bi = static_cast<int32_t>(i); }
                }
                s_val[lid] = bv;
                s_idx[lid] = bi;
                sycl::group_barrier(item.get_group());
                for (uint32_t s = kWg >> 1u; s > 0u; s >>= 1u) {
                    if (lid < s) {
                        const float ov = s_val[lid + s];
                        const int32_t oi = s_idx[lid + s];
                        if (ov > s_val[lid] || (ov == s_val[lid] && oi < s_idx[lid])) {
                            s_val[lid] = ov; s_idx[lid] = oi;
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }
                if (lid == 0u) *out_idx = s_idx[0];
            });
        }).wait();
        const int32_t res = *out_idx;
        sycl::free(out_idx, q_);
        return res;
    }

private:
    sycl::device sdev_;
    sycl::queue q_;
    std::size_t max_wg_size_ = 256;
    std::size_t local_mem_bytes_ = 65536;
    bool has_fp16_ = true;
    DeviceInfo info_{};
    XpuStream stream_;
    BufferPtr k_qkn_tmp_;
    BufferPtr rht_q_buf_;
    BufferPtr splitk_po_;
    BufferPtr splitk_ml_;
    BufferPtr w8a8_a_i8_;
    BufferPtr w8a8_a_sc_;
    const void* w8a8_a_src_ = nullptr;
    uint32_t w8a8_a_m_ = 0u;
    uint32_t w8a8_a_k_ = 0u;
    W8A8ActMode w8a8_a_mode_ = W8A8ActMode::None;
    uint32_t w8a8_a_policy_ = 0u;
    uint32_t w8a8_a_sbits_ = 0u;
    BufferPtr qs_a_i8_q_;
    BufferPtr qs_a_i8_d_;
    const void* qs_a_i8_src_ = nullptr;
    uint32_t qs_a_i8_m_ = 0u;
    uint32_t qs_a_i8_k_ = 0u;
    uint32_t qs_a_i8_planes_ = 0u;
    BufferPtr ggml_a_q8_1_;
    const void* ggml_a_src_ = nullptr;
    uint32_t ggml_a_m_ = 0u;
    uint32_t ggml_a_k_ = 0u;
};

Device& XpuBuffer::device() const noexcept { return dev_; }
Device& XpuStream::device() const noexcept { return dev_; }

class XpuBackend final : public Backend {
public:
    std::string name() const override { return "xpu"; }
    std::string version() const override { return SI_VERSION_STRING; }

    Status initialize() override {
        uint32_t idx = 0;
        for (const auto& plat : sycl::platform::get_platforms()) {
            for (const auto& dev : plat.get_devices()) {
                if (!dev.is_gpu()) continue;
                const std::string vendor = dev.get_info<sycl::info::device::vendor>();
                if (vendor.find("Intel") == std::string::npos) continue;
                devices_.push_back(std::make_unique<XpuDevice>(dev, idx++));
            }
        }
        if (devices_.empty()) return Status::not_found("No Intel XPU/SYCL GPU devices found");
        return Status::ok();
    }

    std::vector<Device*> devices() override {
        std::vector<Device*> out;
        out.reserve(devices_.size());
        for (auto& d : devices_) out.push_back(d.get());
        return out;
    }

private:
    std::vector<std::unique_ptr<XpuDevice>> devices_;
};

} // namespace

} // namespace si::xpu

extern "C" {

si::Backend* si_create_backend(uint32_t* out_abi_version) {
    if (out_abi_version) *out_abi_version = SI_HAL_ABI_VERSION;
    return new si::xpu::XpuBackend();
}

void si_destroy_backend(si::Backend* backend) {
    delete backend;
}

} // extern "C"
