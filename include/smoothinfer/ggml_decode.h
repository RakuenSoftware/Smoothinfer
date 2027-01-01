/* rad_ggml_decode.h -- portable HIP/CUDA/host 32-value slab decoders and Q8_1 dp4a/sdot4 dot
 * products for all 19 llama.cpp GGUF block formats + logical f32 fallback.
 *
 * Shared by libgeneric (all AMD + NVIDIA GPUs), libr3d/libhalo (RDNA3/3.5 WMMA), libcdna (MFMA),
 * and host verification tests. Every decode32 matches libquant/lq_ggml_dequant.cpp bit-for-bit.
 */
#pragma once

#include "smoothinfer/ggml_tables.h"

#include <stdint.h>
#include <string.h>

#ifndef RAD_GG_HD
#  if defined(__HIPCC__) || defined(__CUDACC__)
#    define RAD_GG_HD __host__ __device__ __forceinline__
#  else
#    define RAD_GG_HD static inline
#  endif
#endif
#ifndef RAD_GG_D
#  if defined(__HIPCC__) || defined(__CUDACC__)
#    define RAD_GG_D  __device__ __forceinline__
#  else
#    define RAD_GG_D  static inline
#  endif
#endif

enum RadGgmlType : int {
    RAD_GG_Q4_0 = 0,
    RAD_GG_Q4_1,
    RAD_GG_Q5_0,
    RAD_GG_Q5_1,
    RAD_GG_Q8_0,
    RAD_GG_IQ4_NL,
    RAD_GG_Q2_K,
    RAD_GG_Q3_K,
    RAD_GG_Q4_K,
    RAD_GG_Q5_K,
    RAD_GG_Q6_K,
    RAD_GG_IQ4_XS,
    RAD_GG_IQ2_XXS,
    RAD_GG_IQ2_XS,
    RAD_GG_IQ2_S,
    RAD_GG_IQ3_XXS,
    RAD_GG_IQ3_S,
    RAD_GG_IQ1_S,
    RAD_GG_IQ1_M,
    RAD_GG_F32,
    RAD_GG_NTYPES,
};

RAD_GG_HD int rad_ggml_type_from_name(const char* s) {
    if (!s) return -1;
    auto eq = [&](const char* a) {
        const char* p = s;
        while (*p && *a && *p == *a) { ++p; ++a; }
        return *p == '\0' && *a == '\0';
    };
    if (eq("q4_0"))    return RAD_GG_Q4_0;
    if (eq("q4_1"))    return RAD_GG_Q4_1;
    if (eq("q5_0"))    return RAD_GG_Q5_0;
    if (eq("q5_1"))    return RAD_GG_Q5_1;
    if (eq("q8_0"))    return RAD_GG_Q8_0;
    if (eq("iq4_nl"))  return RAD_GG_IQ4_NL;
    if (eq("q2_K"))    return RAD_GG_Q2_K;
    if (eq("q3_K"))    return RAD_GG_Q3_K;
    if (eq("q4_K"))    return RAD_GG_Q4_K;
    if (eq("q5_K"))    return RAD_GG_Q5_K;
    if (eq("q6_K"))    return RAD_GG_Q6_K;
    if (eq("iq4_xs"))  return RAD_GG_IQ4_XS;
    if (eq("iq2_xxs")) return RAD_GG_IQ2_XXS;
    if (eq("iq2_xs"))  return RAD_GG_IQ2_XS;
    if (eq("iq2_s"))   return RAD_GG_IQ2_S;
    if (eq("iq3_xxs")) return RAD_GG_IQ3_XXS;
    if (eq("iq3_s"))   return RAD_GG_IQ3_S;
    if (eq("iq1_s"))   return RAD_GG_IQ1_S;
    if (eq("iq1_m"))   return RAD_GG_IQ1_M;
    return -1;
}

RAD_GG_HD int rad_ggml_block_elems(int ty) {
    switch (ty) {
        case RAD_GG_Q4_0:
        case RAD_GG_Q4_1:
        case RAD_GG_Q5_0:
        case RAD_GG_Q5_1:
        case RAD_GG_Q8_0:
        case RAD_GG_IQ4_NL:
        case RAD_GG_F32:    return 32;
        default:            return 256;
    }
}

RAD_GG_HD int rad_ggml_block_bytes(int ty) {
    switch (ty) {
        case RAD_GG_Q4_0:    return 18;
        case RAD_GG_Q4_1:    return 20;
        case RAD_GG_Q5_0:    return 22;
        case RAD_GG_Q5_1:    return 24;
        case RAD_GG_Q8_0:    return 34;
        case RAD_GG_IQ4_NL:  return 18;
        case RAD_GG_Q2_K:    return 84;
        case RAD_GG_Q3_K:    return 110;
        case RAD_GG_Q4_K:    return 144;
        case RAD_GG_Q5_K:    return 176;
        case RAD_GG_Q6_K:    return 210;
        case RAD_GG_IQ4_XS:  return 136;
        case RAD_GG_IQ2_XXS: return 66;
        case RAD_GG_IQ2_XS:  return 74;
        case RAD_GG_IQ2_S:   return 82;
        case RAD_GG_IQ3_XXS: return 98;
        case RAD_GG_IQ3_S:   return 110;
        case RAD_GG_IQ1_S:   return 50;
        case RAD_GG_IQ1_M:   return 56;
        case RAD_GG_F32:     return 128;
        default:             return 0;
    }
}

RAD_GG_HD bool rad_ggml_uses_q8_1(int ty) {
    return (ty >= RAD_GG_Q4_0 && ty <= RAD_GG_IQ4_XS) ||
           ty == RAD_GG_IQ2_XXS || ty == RAD_GG_IQ2_XS || ty == RAD_GG_IQ2_S ||
           ty == RAD_GG_IQ3_XXS;
}

/* Portable exact IEEE-754 half -> float (1-cycle hardware cvt on CUDA, bit-exact fallback elsewhere). */
// Exact 16-byte register LUT for kvalues_iq4nl (0 memory loads, divergence-safe).
RAD_GG_HD uint32_t rad_ggml_iq4nl_lut_u8(uint32_t nib) {
    constexpr uint64_t kIq4Lo = 0xF6EADDCFBFAD9881ULL; // -127,-104,-83,-65,-49,-35,-22,-10
    constexpr uint64_t kIq4Hi = 0x7159453526190D01ULL; // 1,13,25,38,53,69,89,113
    const uint64_t w = (nib & 8u) ? kIq4Hi : kIq4Lo;
    return static_cast<uint32_t>((w >> ((nib & 7u) << 3u)) & 0xFFu);
}

#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
// Bit-exact 4-nibble-at-a-time PRMT + LOP3 kvalues_iq4nl decoder (~5x fewer SASS insts than 64-bit shift!).
// Input q4_masked holds 4 nibbles in bits [0..3], [8..11], [16..19], [24..27] (upper nibbles zero).
RAD_GG_HD int32_t rad_ggml_iq4nl_4nib_prmt(uint32_t q4_masked) {
    const uint32_t s_pair = (q4_masked & 0x00070007u) | ((q4_masked & 0x07000700u) >> 4u);
    const uint32_t sel    = (s_pair & 0x00FFu) | (s_pair >> 8u);
    const uint32_t vlo    = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, sel);
    const uint32_t vhi    = __byte_perm(0x26190D01u, 0x71594535u, sel);
    const uint32_t m      = ((q4_masked & 0x08080808u) >> 3u) * 0xFFu;
    return static_cast<int32_t>((vhi & m) | (vlo & ~m));
}
#endif

RAD_GG_HD float rad_ggml_f16_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#elif defined(__SYCL_DEVICE_ONLY__)
    sycl::half hv;
    memcpy(&hv, &h, sizeof(hv));
    return static_cast<float>(hv);
#else
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, bits;
    if (e == 0x1Fu) {
        bits = s | 0x7F800000u | (m << 13);
    } else if (e != 0u) {
        bits = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0u) {
        bits = s;
    } else {
        e = 113u;
        while (!(m & 0x400u)) { m <<= 1; --e; }
        bits = s | (e << 23) | ((m & 0x3FFu) << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
#endif
}

RAD_GG_HD uint16_t rad_ggml_ld_u16(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
#elif defined(__CUDA_ARCH__)
    if (((uintptr_t)p & 1u) == 0u) return *reinterpret_cast<const uint16_t*>(p);
    return (uint16_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8));
#else
    return (uint16_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8));
#endif
}

RAD_GG_HD uint32_t rad_ggml_ld_u32(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__)
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
#elif defined(__CUDA_ARCH__)
    if (((uintptr_t)p & 3u) == 0u) return *reinterpret_cast<const uint32_t*>(p);
#endif
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

RAD_GG_HD int32_t rad_ggml_pack_i8x4(int a, int b, int c, int d) {
    return (int32_t)(((uint32_t)(uint8_t)a) |
                     ((uint32_t)(uint8_t)b << 8) |
                     ((uint32_t)(uint8_t)c << 16) |
                     ((uint32_t)(uint8_t)d << 24));
}

#if defined(__SYCL_DEVICE_ONLY__) && defined(SI_XPU_HAS_SPIRV_SDOT) && SI_XPU_HAS_SPIRV_SDOT
extern SYCL_EXTERNAL int32_t __spirv_SDotKHR(int32_t, int32_t, int32_t) noexcept;
#endif

/* Signed 4x int8 dot product accumulate: c + sum_{k=0..3} int8(a[k]) * int8(b[k]). */
RAD_GG_HD int32_t rad_ggml_sdot4(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#elif defined(__SYCL_DEVICE_ONLY__) && defined(SI_XPU_HAS_SPIRV_SDOT) && SI_XPU_HAS_SPIRV_SDOT
    return c + __spirv_SDotKHR(a, b, 0);
#elif defined(__SYCL_DEVICE_ONLY__) && defined(SI_XPU_HAS_DOT_ACC) && SI_XPU_HAS_DOT_ACC
    return sycl::ext::oneapi::dot_acc(
        sycl::bit_cast<sycl::vec<int8_t, 4>>(a),
        sycl::bit_cast<sycl::vec<int8_t, 4>>(b), c);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || \
      defined(__gfx950__) || defined(__gfx1012__) || defined(__gfx1030__) || defined(__gfx1031__) || \
      defined(__gfx1032__) || defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || \
      defined(__gfx1036__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const int32_t a0 = (int8_t)(a & 0xFF), a1 = (int8_t)((a >> 8) & 0xFF),
                  a2 = (int8_t)((a >> 16) & 0xFF), a3 = (int8_t)((a >> 24) & 0xFF);
    const int32_t b0 = (int8_t)(b & 0xFF), b1 = (int8_t)((b >> 8) & 0xFF),
                  b2 = (int8_t)((b >> 16) & 0xFF), b3 = (int8_t)((b >> 24) & 0xFF);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
#else
    const int32_t a0 = (int8_t)(a & 0xFF), a1 = (int8_t)((a >> 8) & 0xFF),
                  a2 = (int8_t)((a >> 16) & 0xFF), a3 = (int8_t)((a >> 24) & 0xFF);
    const int32_t b0 = (int8_t)(b & 0xFF), b1 = (int8_t)((b >> 8) & 0xFF),
                  b2 = (int8_t)((b >> 16) & 0xFF), b3 = (int8_t)((b >> 24) & 0xFF);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

RAD_GG_HD int32_t rad_ggml_sdot4_0(int32_t a, int32_t b) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SI_XPU_HAS_SPIRV_SDOT) && SI_XPU_HAS_SPIRV_SDOT
    return __spirv_SDotKHR(a, b, 0);
#else
    return rad_ggml_sdot4(a, b, 0);
#endif
}

/* 32-element activation quantized to Q8_1 (44 bytes): 8 packed int8x4 words, scale d, and two
 * 16-element weighted sums s0 = d * sum_{0..15} q_i, s1 = d * sum_{16..31} q_i. */
struct RadGgmlQ8_1 {
    int32_t q[8];
    float   d;
    float   s0;
    float   s1;
};

RAD_GG_HD void rad_ggml_quantize_q8_1(const float x[32], RadGgmlQ8_1* out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float ax = x[i] < 0.0f ? -x[i] : x[i];
        if (ax > amax) amax = ax;
    }
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int32_t sum0 = 0, sum1 = 0;
    for (int g = 0; g < 8; ++g) {
        int qv[4];
        for (int j = 0; j < 4; ++j) {
            const float v = x[4 * g + j] * id;
            int qi = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            qv[j] = qi;
            if (g < 4) sum0 += qi;
            else       sum1 += qi;
        }
        out->q[g] = rad_ggml_pack_i8x4(qv[0], qv[1], qv[2], qv[3]);
    }
    out->d  = d;
    out->s0 = d * (float)sum0;
    out->s1 = d * (float)sum1;
}

/* Helper: unpack 6-bit scale & min for sub-block j in [0..7] of Q4_K / Q5_K. */
RAD_GG_HD void rad_ggml_k4_scale_min(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

/* ================================================================== Exact 32-value decoders */

template <int T>
RAD_GG_HD void rad_ggml_decode32(const uint8_t* row, int unit, float out[32]) {
    using namespace rad_ggml_tbl;
    if constexpr (T == RAD_GG_F32) {
        const float* p = (const float*)(row + (size_t)unit * 128u);
        for (int j = 0; j < 32; ++j) out[j] = p[j];
    } else if constexpr (T == RAD_GG_Q4_0) {
        const uint8_t* b = row + (size_t)unit * 18u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2;
        for (int j = 0; j < 16; ++j) {
            out[j]      = d * (float)((int)(qs[j] & 0x0Fu) - 8);
            out[j + 16] = d * (float)((int)(qs[j] >> 4) - 8);
        }
    } else if constexpr (T == RAD_GG_Q4_1) {
        const uint8_t* b = row + (size_t)unit * 20u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const float m = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 2));
        const uint8_t* qs = b + 4;
        for (int j = 0; j < 16; ++j) {
            out[j]      = d * (float)(qs[j] & 0x0Fu) + m;
            out[j + 16] = d * (float)(qs[j] >> 4) + m;
        }
    } else if constexpr (T == RAD_GG_Q5_0) {
        const uint8_t* b = row + (size_t)unit * 22u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint32_t qh = rad_ggml_ld_u32(b + 2);
        const uint8_t* qs = b + 6;
        for (int j = 0; j < 16; ++j) {
            const int lo = (int)((qs[j] & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16;
            const int hi = (int)((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
            out[j]      = d * (float)lo;
            out[j + 16] = d * (float)hi;
        }
    } else if constexpr (T == RAD_GG_Q5_1) {
        const uint8_t* b = row + (size_t)unit * 24u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const float m = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 2));
        const uint32_t qh = rad_ggml_ld_u32(b + 4);
        const uint8_t* qs = b + 8;
        for (int j = 0; j < 16; ++j) {
            const int lo = (int)((qs[j] & 0x0Fu) | (((qh >> j) & 1u) << 4));
            const int hi = (int)((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4));
            out[j]      = d * (float)lo + m;
            out[j + 16] = d * (float)hi + m;
        }
    } else if constexpr (T == RAD_GG_Q8_0) {
        const uint8_t* b = row + (size_t)unit * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const int8_t* qs = (const int8_t*)(b + 2);
        for (int j = 0; j < 32; ++j) out[j] = (float)qs[j] * d;
    } else if constexpr (T == RAD_GG_IQ4_NL) {
        const uint8_t* b = row + (size_t)unit * 18u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2;
        for (int j = 0; j < 16; ++j) {
            out[j]      = d * (float)rad_ggml_kvalues_iq4nl[qs[j] & 0x0Fu];
            out[j + 16] = d * (float)rad_ggml_kvalues_iq4nl[qs[j] >> 4];
        }
    } else if constexpr (T == RAD_GG_Q2_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 84u;
        const uint8_t* scales = b;          /* [16] */
        const uint8_t* qs = b + 16;         /* [64] */
        const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 80));
        const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 82));
        const int half = u >> 2, sub = u & 3;
        const int shift = 2 * sub;
        const uint8_t* q = qs + 32 * half;
        const uint8_t sc0 = scales[2 * u + 0], sc1 = scales[2 * u + 1];
        const float dl0 = d * (float)(sc0 & 0xFu), ml0 = dmin * (float)(sc0 >> 4);
        const float dl1 = d * (float)(sc1 & 0xFu), ml1 = dmin * (float)(sc1 >> 4);
        for (int l = 0; l < 16; ++l) {
            out[l]      = dl0 * (float)((q[l] >> shift) & 3u) - ml0;
            out[l + 16] = dl1 * (float)((q[l + 16] >> shift) & 3u) - ml1;
        }
    } else if constexpr (T == RAD_GG_Q3_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 110u;
        const uint8_t* hm = b;              /* [32] */
        const uint8_t* qs = b + 32;         /* [64] */
        const uint8_t* sc = b + 96;         /* [12] */
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 108));
        auto get_sc = [&](int j) -> int {
            const int lo = j < 8 ? (sc[j] & 0xFu) : (sc[j - 8] >> 4);
            return (lo | (((sc[8 + (j & 3)] >> (2 * (j >> 2))) & 3) << 4)) - 32;
        };
        const float dl0 = d * (float)get_sc(2 * u + 0);
        const float dl1 = d * (float)get_sc(2 * u + 1);
        const int half = u >> 2, sub = u & 3;
        const int shift = 2 * sub;
        const uint8_t mask = (uint8_t)(1u << u);
        const uint8_t* q = qs + 32 * half;
        for (int l = 0; l < 16; ++l) {
            const int v0 = (int)((q[l] >> shift) & 3u) - ((hm[l] & mask) ? 0 : 4);
            const int v1 = (int)((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & mask) ? 0 : 4);
            out[l]      = dl0 * (float)v0;
            out[l + 16] = dl1 * (float)v1;
        }
    } else if constexpr (T == RAD_GG_Q4_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 144u;
        const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 2));
        uint8_t sc, mn;
        rad_ggml_k4_scale_min(u, b + 4, &sc, &mn);
        const float dl = d * (float)sc, ml = dmin * (float)mn;
        const uint8_t* q = b + 16 + 32 * (u >> 1);
        if ((u & 1) == 0) {
            for (int l = 0; l < 32; ++l) out[l] = dl * (float)(q[l] & 0x0Fu) - ml;
        } else {
            for (int l = 0; l < 32; ++l) out[l] = dl * (float)(q[l] >> 4) - ml;
        }
    } else if constexpr (T == RAD_GG_Q5_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 176u;
        const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 2));
        uint8_t sc, mn;
        rad_ggml_k4_scale_min(u, b + 4, &sc, &mn);
        const float dl = d * (float)sc, ml = dmin * (float)mn;
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + 32 * (u >> 1);
        const uint8_t hm = (uint8_t)(1u << u);
        if ((u & 1) == 0) {
            for (int l = 0; l < 32; ++l)
                out[l] = dl * (float)((ql[l] & 0x0Fu) + ((qh[l] & hm) ? 16u : 0u)) - ml;
        } else {
            for (int l = 0; l < 32; ++l)
                out[l] = dl * (float)((ql[l] >> 4) + ((qh[l] & hm) ? 16u : 0u)) - ml;
        }
    } else if constexpr (T == RAD_GG_Q6_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 210u;
        const uint8_t* ql = b;              /* [128] */
        const uint8_t* qh = b + 128;        /* [64] */
        const int8_t*  sc = (const int8_t*)(b + 192); /* [16] */
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 208));
        const int n = u >> 2, t = u & 3;
        const uint8_t* ql_p = ql + 64 * n + 32 * (t & 1);
        const uint8_t* qh_p = qh + 32 * n;
        const int qh_sh = 2 * t;
        const float ds0 = d * (float)sc[8 * n + 2 * t + 0];
        const float ds1 = d * (float)sc[8 * n + 2 * t + 1];
        for (int l = 0; l < 32; ++l) {
            const uint32_t lo = t < 2 ? (ql_p[l] & 0x0Fu) : (ql_p[l] >> 4);
            const int q = (int)(lo | (((uint32_t)(qh_p[l] >> qh_sh) & 3u) << 4)) - 32;
            out[l] = (l < 16 ? ds0 : ds1) * (float)q;
        }
    } else if constexpr (T == RAD_GG_IQ4_XS) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 136u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint16_t sh = rad_ggml_ld_u16(b + 2);
        const uint8_t* sl = b + 4;
        const int ls = ((sl[u >> 1] >> (4 * (u & 1))) & 0xFu) | (((sh >> (2 * u)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        const uint8_t* qs = b + 8 + 16 * u;
        for (int j = 0; j < 16; ++j) {
            out[j]      = dl * (float)rad_ggml_kvalues_iq4nl[qs[j] & 0x0Fu];
            out[j + 16] = dl * (float)rad_ggml_kvalues_iq4nl[qs[j] >> 4];
        }
    } else if constexpr (T == RAD_GG_IQ2_XXS) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 66u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* q = b + 2 + 8 * u;
        const uint32_t a0 = rad_ggml_ld_u32(q);
        const uint32_t a1 = rad_ggml_ld_u32(q + 4);
        const float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = rad_ggml_iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
            const uint8_t sgn = rad_ggml_ksigns_iq2xs[(a1 >> (7 * l)) & 127u];
            for (int j = 0; j < 8; ++j) {
                const float gv = (float)((g >> (8 * j)) & 0xFFu);
                out[8 * l + j] = db * gv * ((sgn & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (T == RAD_GG_IQ2_XS) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 74u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t sc = b[66 + u];
        const float db0 = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const float dl = l < 2 ? db0 : db1;
            const uint16_t q = rad_ggml_ld_u16(b + 2 + 2 * (4 * u + l));
            const uint64_t g = rad_ggml_iq2xs_grid[q & 511u];
            const uint8_t sgn = rad_ggml_ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; ++j) {
                const float gv = (float)((g >> (8 * j)) & 0xFFu);
                out[8 * l + j] = dl * gv * ((sgn & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (T == RAD_GG_IQ2_S) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 82u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2;          /* [64]: 0..31 grid lo, 32..63 signs */
        const uint8_t  qh = b[66 + u];      /* [8] */
        const uint8_t  sc = b[74 + u];      /* [8] */
        const float db0 = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const float dl = l < 2 ? db0 : db1;
            const uint32_t idx = (uint32_t)qs[4 * u + l] | (((uint32_t)qh << (8 - 2 * l)) & 0x300u);
            const uint64_t g = rad_ggml_iq2s_grid[idx];
            const uint8_t sgn = qs[32 + 4 * u + l];
            for (int j = 0; j < 8; ++j) {
                const float gv = (float)((g >> (8 * j)) & 0xFFu);
                out[8 * l + j] = dl * gv * ((sgn & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (T == RAD_GG_IQ3_XXS) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 98u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2 + 8 * u;
        const uint32_t aux = rad_ggml_ld_u32(b + 2 + 64 + 4 * u);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t sgn = rad_ggml_ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t g1 = rad_ggml_iq3xxs_grid[qs[2 * l + 0]];
            const uint32_t g2 = rad_ggml_iq3xxs_grid[qs[2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                out[8 * l + j + 0] = db * (float)((g1 >> (8 * j)) & 0xFFu) *
                                     ((sgn & (1u << (j + 0))) ? -1.0f : 1.0f);
                out[8 * l + j + 4] = db * (float)((g2 >> (8 * j)) & 0xFFu) *
                                     ((sgn & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (T == RAD_GG_IQ3_S) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 110u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2;          /* [64] */
        const uint8_t* qh = b + 66;         /* [8] */
        const uint8_t* signs = b + 74;      /* [32] */
        const uint8_t* sc = b + 106;        /* [4] */
        const float dl = d * (float)(1 + 2 * ((sc[u >> 1] >> (4 * (u & 1))) & 0xFu));
        for (int l = 0; l < 4; ++l) {
            const int g0 = 8 * u + 2 * l, g1 = g0 + 1;
            const uint32_t i0 = (uint32_t)qs[g0] | (((uint32_t)(qh[g0 >> 3] >> (g0 & 7)) & 1u) << 8);
            const uint32_t i1 = (uint32_t)qs[g1] | (((uint32_t)(qh[g1 >> 3] >> (g1 & 7)) & 1u) << 8);
            const uint32_t gr0 = rad_ggml_iq3s_grid[i0];
            const uint32_t gr1 = rad_ggml_iq3s_grid[i1];
            const uint8_t sgn = signs[4 * u + l];
            for (int j = 0; j < 4; ++j) {
                out[8 * l + j + 0] = dl * (float)((gr0 >> (8 * j)) & 0xFFu) *
                                     ((sgn & (1u << (j + 0))) ? -1.0f : 1.0f);
                out[8 * l + j + 4] = dl * (float)((gr1 >> (8 * j)) & 0xFFu) *
                                     ((sgn & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (T == RAD_GG_IQ1_S) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 50u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2 + 4 * u;
        const uint16_t h = rad_ggml_ld_u16(b + 34 + 2 * u);
        const float dl = d * (float)(2 * ((h >> 12) & 7u) + 1u);
        const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (uint32_t)qs[l] | ((((uint32_t)h >> (3 * l)) & 7u) << 8);
            const uint64_t g = rad_ggml_iq1s_grid[idx];
            for (int j = 0; j < 8; ++j) {
                const int8_t gv = (int8_t)((g >> (8 * j)) & 0xFFu);
                out[8 * l + j] = dl * ((float)gv + delta);
            }
        }
    } else if constexpr (T == RAD_GG_IQ1_M) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 56u;
        const uint16_t s0 = rad_ggml_ld_u16(b + 48);
        const uint16_t s1 = rad_ggml_ld_u16(b + 50);
        const uint16_t s2 = rad_ggml_ld_u16(b + 52);
        const uint16_t s3 = rad_ggml_ld_u16(b + 54);
        const uint16_t d_u16 = (uint16_t)((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                          ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = rad_ggml_f16_to_f32(d_u16);
        const uint16_t scw = (u >> 1) == 0 ? s0 : (u >> 1) == 1 ? s1 : (u >> 1) == 2 ? s2 : s3;
        const float dl1 = d * (float)(2 * ((scw >> (6 * (u & 1) + 0)) & 7u) + 1u);
        const float dl2 = d * (float)(2 * ((scw >> (6 * (u & 1) + 3)) & 7u) + 1u);
        const uint8_t* qs = b + 4 * u;
        const uint8_t h0 = b[32 + 2 * u + 0];
        const uint8_t h1 = b[32 + 2 * u + 1];
        const uint32_t idxs[4] = {
            (uint32_t)qs[0] | (((uint32_t)h0 << 8) & 0x700u),
            (uint32_t)qs[1] | (((uint32_t)h0 << 4) & 0x700u),
            (uint32_t)qs[2] | (((uint32_t)h1 << 8) & 0x700u),
            (uint32_t)qs[3] | (((uint32_t)h1 << 4) & 0x700u),
        };
        const float deltas[4] = {
            (h0 & 0x08u) ? -0.125f : 0.125f,
            (h0 & 0x80u) ? -0.125f : 0.125f,
            (h1 & 0x08u) ? -0.125f : 0.125f,
            (h1 & 0x80u) ? -0.125f : 0.125f,
        };
        for (int l = 0; l < 4; ++l) {
            const float dl = l < 2 ? dl1 : dl2;
            const uint64_t g = rad_ggml_iq1s_grid[idxs[l]];
            for (int j = 0; j < 8; ++j) {
                const int8_t gv = (int8_t)((g >> (8 * j)) & 0xFFu);
                out[8 * l + j] = dl * ((float)gv + deltas[l]);
            }
        }
    }
}

/* ================================================================== Fast Q8_1 dp4a/sdot4 dot */

/* Integer dot product of the `unit`-th 32-value slab of weight `row` against a Q8_1 activation
 * slab. Uses hardware __dp4a (NVIDIA sm_61+) or __builtin_amdgcn_sdot4 (AMD Vega20/CDNA/RDNA2-4). */
template <int T>
RAD_GG_HD float rad_ggml_dot32_q8_1(const uint8_t* row, int unit, const RadGgmlQ8_1& x) {
    using namespace rad_ggml_tbl;
    if constexpr (T == RAD_GG_Q8_0) {
        const uint8_t* b = row + (size_t)unit * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2;
        int32_t acc = 0;
        for (int g = 0; g < 8; ++g) {
            const int32_t w4 = (int32_t)rad_ggml_ld_u32(qs + 4 * g);
            acc = rad_ggml_sdot4(w4, x.q[g], acc);
        }
        return (d * x.d) * (float)acc;
    } else if constexpr (T == RAD_GG_Q4_0) {
        const uint8_t* b = row + (size_t)unit * 18u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2;
        int32_t acc = 0;
        for (int g = 0; g < 4; ++g) {
            const uint32_t raw = rad_ggml_ld_u32(qs + 4 * g);
            const uint32_t lo = raw & 0x0F0F0F0Fu;
            const uint32_t hi = (raw >> 4) & 0x0F0F0F0Fu;
            acc = rad_ggml_sdot4((int32_t)lo, x.q[g], acc);
            acc = rad_ggml_sdot4((int32_t)hi, x.q[g + 4], acc);
        }
        return d * (x.d * (float)acc - 8.0f * (x.s0 + x.s1));
    } else if constexpr (T == RAD_GG_Q4_1) {
        const uint8_t* b = row + (size_t)unit * 20u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const float m = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 2));
        const uint8_t* qs = b + 4;
        int32_t acc = 0;
        for (int g = 0; g < 4; ++g) {
            const uint32_t raw = rad_ggml_ld_u32(qs + 4 * g);
            const uint32_t lo = raw & 0x0F0F0F0Fu;
            const uint32_t hi = (raw >> 4) & 0x0F0F0F0Fu;
            acc = rad_ggml_sdot4((int32_t)lo, x.q[g], acc);
            acc = rad_ggml_sdot4((int32_t)hi, x.q[g + 4], acc);
        }
        return (d * x.d) * (float)acc + m * (x.s0 + x.s1);
    } else if constexpr (T == RAD_GG_Q5_0) {
        const uint8_t* b = row + (size_t)unit * 22u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint32_t qh = rad_ggml_ld_u32(b + 2);
        const uint8_t* qs = b + 6;
        int32_t acc = 0;
        for (int g = 0; g < 4; ++g) {
            const int j0 = 4 * g;
            const int32_t lo = rad_ggml_pack_i8x4(
                (int)((qs[j0 + 0] & 0xFu) | (((qh >> (j0 + 0)) & 1u) << 4)) - 16,
                (int)((qs[j0 + 1] & 0xFu) | (((qh >> (j0 + 1)) & 1u) << 4)) - 16,
                (int)((qs[j0 + 2] & 0xFu) | (((qh >> (j0 + 2)) & 1u) << 4)) - 16,
                (int)((qs[j0 + 3] & 0xFu) | (((qh >> (j0 + 3)) & 1u) << 4)) - 16);
            const int32_t hi = rad_ggml_pack_i8x4(
                (int)((qs[j0 + 0] >> 4) | (((qh >> (j0 + 16)) & 1u) << 4)) - 16,
                (int)((qs[j0 + 1] >> 4) | (((qh >> (j0 + 17)) & 1u) << 4)) - 16,
                (int)((qs[j0 + 2] >> 4) | (((qh >> (j0 + 18)) & 1u) << 4)) - 16,
                (int)((qs[j0 + 3] >> 4) | (((qh >> (j0 + 19)) & 1u) << 4)) - 16);
            acc = rad_ggml_sdot4(lo, x.q[g], acc);
            acc = rad_ggml_sdot4(hi, x.q[g + 4], acc);
        }
        return (d * x.d) * (float)acc;
    } else if constexpr (T == RAD_GG_Q5_1) {
        const uint8_t* b = row + (size_t)unit * 24u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const float m = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 2));
        const uint32_t qh = rad_ggml_ld_u32(b + 4);
        const uint8_t* qs = b + 8;
        int32_t acc = 0;
        for (int g = 0; g < 4; ++g) {
            const int j0 = 4 * g;
            const int32_t lo = rad_ggml_pack_i8x4(
                (int)((qs[j0 + 0] & 0xFu) | (((qh >> (j0 + 0)) & 1u) << 4)),
                (int)((qs[j0 + 1] & 0xFu) | (((qh >> (j0 + 1)) & 1u) << 4)),
                (int)((qs[j0 + 2] & 0xFu) | (((qh >> (j0 + 2)) & 1u) << 4)),
                (int)((qs[j0 + 3] & 0xFu) | (((qh >> (j0 + 3)) & 1u) << 4)));
            const int32_t hi = rad_ggml_pack_i8x4(
                (int)((qs[j0 + 0] >> 4) | (((qh >> (j0 + 16)) & 1u) << 4)),
                (int)((qs[j0 + 1] >> 4) | (((qh >> (j0 + 17)) & 1u) << 4)),
                (int)((qs[j0 + 2] >> 4) | (((qh >> (j0 + 18)) & 1u) << 4)),
                (int)((qs[j0 + 3] >> 4) | (((qh >> (j0 + 19)) & 1u) << 4)));
            acc = rad_ggml_sdot4(lo, x.q[g], acc);
            acc = rad_ggml_sdot4(hi, x.q[g + 4], acc);
        }
        return (d * x.d) * (float)acc + m * (x.s0 + x.s1);
    } else if constexpr (T == RAD_GG_IQ4_NL) {
        const uint8_t* b = row + (size_t)unit * 18u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2;
        int32_t acc = 0;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = rad_ggml_ld_u32(qs + 4 * g);
            const int32_t lo = rad_ggml_iq4nl_4nib_prmt(q4 & 0x0F0F0F0Fu);
            const int32_t hi = rad_ggml_iq4nl_4nib_prmt((q4 >> 4u) & 0x0F0F0F0Fu);
            acc = rad_ggml_sdot4(lo, x.q[g], acc);
            acc = rad_ggml_sdot4(hi, x.q[g + 4], acc);
        }
#else
        for (int g = 0; g < 4; ++g) {
            const int j0 = 4 * g;
            const int32_t lo = rad_ggml_pack_i8x4(
                rad_ggml_kvalues_iq4nl[qs[j0 + 0] & 0xFu],
                rad_ggml_kvalues_iq4nl[qs[j0 + 1] & 0xFu],
                rad_ggml_kvalues_iq4nl[qs[j0 + 2] & 0xFu],
                rad_ggml_kvalues_iq4nl[qs[j0 + 3] & 0xFu]);
            const int32_t hi = rad_ggml_pack_i8x4(
                rad_ggml_kvalues_iq4nl[qs[j0 + 0] >> 4],
                rad_ggml_kvalues_iq4nl[qs[j0 + 1] >> 4],
                rad_ggml_kvalues_iq4nl[qs[j0 + 2] >> 4],
                rad_ggml_kvalues_iq4nl[qs[j0 + 3] >> 4]);
            acc = rad_ggml_sdot4(lo, x.q[g], acc);
            acc = rad_ggml_sdot4(hi, x.q[g + 4], acc);
        }
#endif
        return (d * x.d) * (float)acc;
    } else if constexpr (T == RAD_GG_Q2_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 84u;
        const uint8_t* scales = b;
        const uint8_t* qs = b + 16 + 32 * (u >> 2);
        const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 80));
        const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 82));
        const int shift = 2 * (u & 3);
        const uint8_t sc0 = scales[2 * u + 0], sc1 = scales[2 * u + 1];
        int32_t acc0 = 0, acc1 = 0;
        for (int g = 0; g < 4; ++g) {
            const uint32_t r0 = (rad_ggml_ld_u32(qs + 4 * g) >> shift) & 0x03030303u;
            const uint32_t r1 = (rad_ggml_ld_u32(qs + 16 + 4 * g) >> shift) & 0x03030303u;
            acc0 = rad_ggml_sdot4((int32_t)r0, x.q[g], acc0);
            acc1 = rad_ggml_sdot4((int32_t)r1, x.q[g + 4], acc1);
        }
        const float p0 = (d * (float)(sc0 & 0xFu)) * (x.d * (float)acc0) -
                         (dmin * (float)(sc0 >> 4)) * x.s0;
        const float p1 = (d * (float)(sc1 & 0xFu)) * (x.d * (float)acc1) -
                         (dmin * (float)(sc1 >> 4)) * x.s1;
        return p0 + p1;
    } else if constexpr (T == RAD_GG_Q3_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 110u;
        const uint8_t* hm = b;
        const uint8_t* qs = b + 32 + 32 * (u >> 2);
        const uint8_t* sc = b + 96;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 108));
        auto get_sc = [&](int j) -> int {
            const int lo = j < 8 ? (sc[j] & 0xFu) : (sc[j - 8] >> 4);
            return (lo | (((sc[8 + (j & 3)] >> (2 * (j >> 2))) & 3) << 4)) - 32;
        };
        const int shift = 2 * (u & 3);
        const uint8_t mask = (uint8_t)(1u << u);
        int32_t acc0 = 0, acc1 = 0;
        for (int g = 0; g < 4; ++g) {
            const int l = 4 * g;
            const int32_t w0 = rad_ggml_pack_i8x4(
                (int)((qs[l + 0] >> shift) & 3u) - ((hm[l + 0] & mask) ? 0 : 4),
                (int)((qs[l + 1] >> shift) & 3u) - ((hm[l + 1] & mask) ? 0 : 4),
                (int)((qs[l + 2] >> shift) & 3u) - ((hm[l + 2] & mask) ? 0 : 4),
                (int)((qs[l + 3] >> shift) & 3u) - ((hm[l + 3] & mask) ? 0 : 4));
            const int32_t w1 = rad_ggml_pack_i8x4(
                (int)((qs[l + 16] >> shift) & 3u) - ((hm[l + 16] & mask) ? 0 : 4),
                (int)((qs[l + 17] >> shift) & 3u) - ((hm[l + 17] & mask) ? 0 : 4),
                (int)((qs[l + 18] >> shift) & 3u) - ((hm[l + 18] & mask) ? 0 : 4),
                (int)((qs[l + 19] >> shift) & 3u) - ((hm[l + 19] & mask) ? 0 : 4));
            acc0 = rad_ggml_sdot4(w0, x.q[g], acc0);
            acc1 = rad_ggml_sdot4(w1, x.q[g + 4], acc1);
        }
        return (d * x.d) * (float)(get_sc(2 * u + 0) * acc0 + get_sc(2 * u + 1) * acc1);
    } else if constexpr (T == RAD_GG_Q4_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 144u;
        const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 2));
        uint8_t sc, mn;
        rad_ggml_k4_scale_min(u, b + 4, &sc, &mn);
        const uint8_t* q = b + 16 + 32 * (u >> 1);
        int32_t acc = 0;
        if ((u & 1) == 0) {
            for (int g = 0; g < 8; ++g) {
                const uint32_t w4 = rad_ggml_ld_u32(q + 4 * g) & 0x0F0F0F0Fu;
                acc = rad_ggml_sdot4((int32_t)w4, x.q[g], acc);
            }
        } else {
            for (int g = 0; g < 8; ++g) {
                const uint32_t w4 = (rad_ggml_ld_u32(q + 4 * g) >> 4) & 0x0F0F0F0Fu;
                acc = rad_ggml_sdot4((int32_t)w4, x.q[g], acc);
            }
        }
        return (d * (float)sc) * (x.d * (float)acc) - (dmin * (float)mn) * (x.s0 + x.s1);
    } else if constexpr (T == RAD_GG_Q5_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 176u;
        const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 2));
        uint8_t sc, mn;
        rad_ggml_k4_scale_min(u, b + 4, &sc, &mn);
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + 32 * (u >> 1);
        const int hsh = u;
        int32_t acc = 0;
        for (int g = 0; g < 8; ++g) {
            const uint32_t lo = ((u & 1) == 0)
                                    ? (rad_ggml_ld_u32(ql + 4 * g) & 0x0F0F0F0Fu)
                                    : ((rad_ggml_ld_u32(ql + 4 * g) >> 4) & 0x0F0F0F0Fu);
            const uint32_t hi = ((rad_ggml_ld_u32(qh + 4 * g) >> hsh) & 0x01010101u) << 4;
            acc = rad_ggml_sdot4((int32_t)(lo | hi), x.q[g], acc);
        }
        return (d * (float)sc) * (x.d * (float)acc) - (dmin * (float)mn) * (x.s0 + x.s1);
    } else if constexpr (T == RAD_GG_Q6_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 210u;
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        const int8_t*  sc = (const int8_t*)(b + 192);
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 208));
        const int n = u >> 2, t = u & 3;
        const uint8_t* ql_p = ql + 64 * n + 32 * (t & 1);
        const uint8_t* qh_p = qh + 32 * n;
        const int qh_sh = 2 * t;
        int32_t acc0 = 0, acc1 = 0;
        for (int g = 0; g < 8; ++g) {
            const uint32_t lo = t < 2 ? (rad_ggml_ld_u32(ql_p + 4 * g) & 0x0F0F0F0Fu)
                                      : ((rad_ggml_ld_u32(ql_p + 4 * g) >> 4) & 0x0F0F0F0Fu);
            const uint32_t hi = ((rad_ggml_ld_u32(qh_p + 4 * g) >> qh_sh) & 0x03030303u) << 4;
            const uint32_t q6 = lo | hi;  /* each byte in [0..63] */
            /* Subtract 32 per byte without cross-byte borrow (safe since byte in [0..63]). */
            const int32_t w4 = rad_ggml_pack_i8x4(
                (int)(q6 & 0xFFu) - 32, (int)((q6 >> 8) & 0xFFu) - 32,
                (int)((q6 >> 16) & 0xFFu) - 32, (int)((q6 >> 24) & 0xFFu) - 32);
            if (g < 4) acc0 = rad_ggml_sdot4(w4, x.q[g], acc0);
            else       acc1 = rad_ggml_sdot4(w4, x.q[g], acc1);
        }
        return (d * x.d) * (float)((int)sc[8 * n + 2 * t + 0] * acc0 +
                                   (int)sc[8 * n + 2 * t + 1] * acc1);
    } else if constexpr (T == RAD_GG_IQ4_XS) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 136u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint16_t sh = rad_ggml_ld_u16(b + 2);
        const uint8_t* sl = b + 4;
        const int ls = ((sl[u >> 1] >> (4 * (u & 1))) & 0xFu) | (((sh >> (2 * u)) & 3u) << 4);
        const uint8_t* qs = b + 8 + 16 * u;
        int32_t acc = 0;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
        uint32_t qw[4];
        if ((reinterpret_cast<uintptr_t>(qs) & 7u) == 0u) {
            const uint2 p0 = __ldg(reinterpret_cast<const uint2*>(qs));
            const uint2 p1 = __ldg(reinterpret_cast<const uint2*>(qs + 8));
            qw[0] = p0.x; qw[1] = p0.y; qw[2] = p1.x; qw[3] = p1.y;
        } else {
            qw[0] = rad_ggml_ld_u32(qs + 0);  qw[1] = rad_ggml_ld_u32(qs + 4);
            qw[2] = rad_ggml_ld_u32(qs + 8);  qw[3] = rad_ggml_ld_u32(qs + 12);
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = qw[g];
            const int32_t lo = rad_ggml_iq4nl_4nib_prmt(q4 & 0x0F0F0F0Fu);
            const int32_t hi = rad_ggml_iq4nl_4nib_prmt((q4 >> 4u) & 0x0F0F0F0Fu);
            acc = rad_ggml_sdot4(lo, x.q[g], acc);
            acc = rad_ggml_sdot4(hi, x.q[g + 4], acc);
        }
#else
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = rad_ggml_ld_u32(qs + 4 * g);
            const uint32_t b0 = q4 & 0xFFu;
            const uint32_t b1 = (q4 >> 8) & 0xFFu;
            const uint32_t b2 = (q4 >> 16) & 0xFFu;
            const uint32_t b3 = q4 >> 24;
            const int32_t lo = rad_ggml_pack_i8x4(
                rad_ggml_kvalues_iq4nl[b0 & 0xFu],
                rad_ggml_kvalues_iq4nl[b1 & 0xFu],
                rad_ggml_kvalues_iq4nl[b2 & 0xFu],
                rad_ggml_kvalues_iq4nl[b3 & 0xFu]);
            const int32_t hi = rad_ggml_pack_i8x4(
                rad_ggml_kvalues_iq4nl[b0 >> 4],
                rad_ggml_kvalues_iq4nl[b1 >> 4],
                rad_ggml_kvalues_iq4nl[b2 >> 4],
                rad_ggml_kvalues_iq4nl[b3 >> 4]);
            acc = rad_ggml_sdot4(lo, x.q[g], acc);
            acc = rad_ggml_sdot4(hi, x.q[g + 4], acc);
        }
#endif
        return (d * (float)(ls - 32)) * (x.d * (float)acc);
    } else if constexpr (T == RAD_GG_IQ3_XXS) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 98u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2 + 8 * u;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
        const uint8_t* auxp = b + 66 + 4 * u;
        uint32_t qlo, qhi, aux;
        if ((reinterpret_cast<uintptr_t>(qs) & 3u) == 0u) {
            qlo = __ldg(reinterpret_cast<const uint32_t*>(qs));
            qhi = __ldg(reinterpret_cast<const uint32_t*>(qs + 4));
            aux = __ldg(reinterpret_cast<const uint32_t*>(auxp));
        } else {
            const uint32_t* qp4 = reinterpret_cast<const uint32_t*>(qs - 2);
            const uint32_t a0 = __ldg(qp4);
            const uint32_t a1 = __ldg(qp4 + 1);
            const uint32_t a2 = __ldg(qp4 + 2);
            qlo = __funnelshift_r(a0, a1, 16u);
            qhi = __funnelshift_r(a1, a2, 16u);
            aux = static_cast<uint32_t>(rad_ggml_ld_u16(auxp)) |
                  (static_cast<uint32_t>(rad_ggml_ld_u16(auxp + 2)) << 16u);
        }
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        int32_t acc = 0;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        #pragma unroll
#endif
        for (int l = 0; l < 4; ++l) {
            const uint32_t s7 = (aux >> (7 * l)) & 127u;
            const uint32_t sgn = s7 | (((uint32_t)__popc(s7) & 1u) << 7);
            const uint32_t qw = (l < 2) ? qlo : qhi;
            const uint32_t qp = (qw >> ((l & 1) << 4)) & 0xFFFFu;
            const uint32_t g1 = rad_ggml_iq3xxs_grid[qp & 0xFFu];
            const uint32_t g2 = rad_ggml_iq3xxs_grid[qp >> 8];
            const uint32_t b1 = ((sgn & 0xFu) * 0x00204081u) & 0x01010101u;
            const uint32_t b2 = ((sgn >> 4)   * 0x00204081u) & 0x01010101u;
            const int32_t w1 = (int32_t)((g1 ^ (b1 * 0xFFu)) + b1);
            const int32_t w2 = (int32_t)((g2 ^ (b2 * 0xFFu)) + b2);
            acc = rad_ggml_sdot4(w1, x.q[2 * l + 0], acc);
            acc = rad_ggml_sdot4(w2, x.q[2 * l + 1], acc);
        }
        return (db * x.d) * (float)acc;
#else
        const uint32_t aux = (uint32_t)rad_ggml_ld_u16(b + 66 + 4 * u) |
                             ((uint32_t)rad_ggml_ld_u16(b + 68 + 4 * u) << 16);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        int32_t acc = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t s7 = (aux >> (7 * l)) & 127u;
            const uint8_t sgn = rad_ggml_ksigns_iq2xs[s7];
            const uint16_t qp = rad_ggml_ld_u16(qs + 2 * l);
            const uint32_t g1 = rad_ggml_iq3xxs_grid[qp & 0xFFu];
            const uint32_t g2 = rad_ggml_iq3xxs_grid[qp >> 8];
            const uint32_t b1 = ((sgn & 0xFu) * 0x00204081u) & 0x01010101u;
            const uint32_t b2 = ((sgn >> 4)   * 0x00204081u) & 0x01010101u;
            const int32_t w1 = (int32_t)((g1 ^ (b1 * 0xFFu)) + b1);
            const int32_t w2 = (int32_t)((g2 ^ (b2 * 0xFFu)) + b2);
            acc = rad_ggml_sdot4(w1, x.q[2 * l + 0], acc);
            acc = rad_ggml_sdot4(w2, x.q[2 * l + 1], acc);
        }
        return (db * x.d) * (float)acc;
#endif
    } else if constexpr (T == RAD_GG_IQ2_XXS) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 66u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* q = b + 2 + 8 * u;
        const uint32_t a0 = rad_ggml_ld_u32(q);
        const uint32_t a1 = rad_ggml_ld_u32(q + 4);
        const float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
        int32_t acc = 0;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        #pragma unroll
#endif
        for (int l = 0; l < 4; ++l) {
            const uint32_t s7 = (a1 >> (7 * l)) & 127u;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            const uint32_t sgn = s7 | (((uint32_t)__popc(s7) & 1u) << 7);
#else
            const uint32_t sgn = rad_ggml_ksigns_iq2xs[s7];
#endif
            const uint64_t g = rad_ggml_iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
            const uint32_t g1 = (uint32_t)g;
            const uint32_t g2 = (uint32_t)(g >> 32);
            const uint32_t b1 = ((sgn & 0xFu) * 0x00204081u) & 0x01010101u;
            const uint32_t b2 = ((sgn >> 4)   * 0x00204081u) & 0x01010101u;
            const int32_t w1 = (int32_t)((g1 ^ (b1 * 0xFFu)) + b1);
            const int32_t w2 = (int32_t)((g2 ^ (b2 * 0xFFu)) + b2);
            acc = rad_ggml_sdot4(w1, x.q[2 * l + 0], acc);
            acc = rad_ggml_sdot4(w2, x.q[2 * l + 1], acc);
        }
        return (db * x.d) * (float)acc;
    } else if constexpr (T == RAD_GG_IQ2_XS) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 74u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t sc = b[66 + u];
        const float db0 = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        int32_t acc0 = 0, acc1 = 0;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        #pragma unroll
#endif
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = rad_ggml_ld_u16(b + 2 + 2 * (4 * u + l));
            const uint32_t s7 = q >> 9;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            const uint32_t sgn = s7 | (((uint32_t)__popc(s7) & 1u) << 7);
#else
            const uint32_t sgn = rad_ggml_ksigns_iq2xs[s7];
#endif
            const uint64_t g = rad_ggml_iq2xs_grid[q & 511u];
            const uint32_t g1 = (uint32_t)g;
            const uint32_t g2 = (uint32_t)(g >> 32);
            const uint32_t b1 = ((sgn & 0xFu) * 0x00204081u) & 0x01010101u;
            const uint32_t b2 = ((sgn >> 4)   * 0x00204081u) & 0x01010101u;
            const int32_t w1 = (int32_t)((g1 ^ (b1 * 0xFFu)) + b1);
            const int32_t w2 = (int32_t)((g2 ^ (b2 * 0xFFu)) + b2);
            if (l < 2) {
                acc0 = rad_ggml_sdot4(w1, x.q[2 * l + 0], acc0);
                acc0 = rad_ggml_sdot4(w2, x.q[2 * l + 1], acc0);
            } else {
                acc1 = rad_ggml_sdot4(w1, x.q[2 * l + 0], acc1);
                acc1 = rad_ggml_sdot4(w2, x.q[2 * l + 1], acc1);
            }
        }
        return x.d * (db0 * (float)acc0 + db1 * (float)acc1);
    } else if constexpr (T == RAD_GG_IQ2_S) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 82u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2;
        const uint8_t  qh = b[66 + u];
        const uint8_t  sc = b[74 + u];
        const float db0 = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        int32_t acc0 = 0, acc1 = 0;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        #pragma unroll
#endif
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (uint32_t)qs[4 * u + l] | (((uint32_t)qh << (8 - 2 * l)) & 0x300u);
            const uint64_t g = rad_ggml_iq2s_grid[idx];
            const uint32_t sgn = qs[32 + 4 * u + l];
            const uint32_t g1 = (uint32_t)g;
            const uint32_t g2 = (uint32_t)(g >> 32);
            const uint32_t b1 = ((sgn & 0xFu) * 0x00204081u) & 0x01010101u;
            const uint32_t b2 = ((sgn >> 4)   * 0x00204081u) & 0x01010101u;
            const int32_t w1 = (int32_t)((g1 ^ (b1 * 0xFFu)) + b1);
            const int32_t w2 = (int32_t)((g2 ^ (b2 * 0xFFu)) + b2);
            if (l < 2) {
                acc0 = rad_ggml_sdot4(w1, x.q[2 * l + 0], acc0);
                acc0 = rad_ggml_sdot4(w2, x.q[2 * l + 1], acc0);
            } else {
                acc1 = rad_ggml_sdot4(w1, x.q[2 * l + 0], acc1);
                acc1 = rad_ggml_sdot4(w2, x.q[2 * l + 1], acc1);
            }
        }
        return x.d * (db0 * (float)acc0 + db1 * (float)acc1);
    } else {
        /* Fallback for I-quant codebook types / F32 (should call dot32_f32 instead). */
        return 0.0f;
    }
}

template <int T>
RAD_GG_HD float rad_ggml_dot32_f32(const uint8_t* row, int unit, const float x[32]) {
    float w[32];
    rad_ggml_decode32<T>(row, unit, w);
    float acc = 0.0f;
    for (int j = 0; j < 32; ++j) acc += w[j] * x[j];
    return acc;
}

/* Unpacked 32-value integer-code weight slab for tiled sdot4/dp4a, RDNA3 wmma_i8, and CDNA
 * mfma_i8 kernels:
 *   value j in [0..15]  = d0 * int8(q[j]) + m0
 *   value j in [16..31] = d1 * int8(q[j]) + m1
 */
struct RadGgmlW32Q8 {
    int32_t q[8];
    float   d0, d1;
    float   m0, m1;
};

template <int T>
RAD_GG_HD void rad_ggml_unpack_w32_q8(const uint8_t* row, int unit, RadGgmlW32Q8* out) {
    using namespace rad_ggml_tbl;
    if constexpr (T == RAD_GG_Q8_0) {
        const uint8_t* b = row + (size_t)unit * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2;
        for (int g = 0; g < 8; ++g) out->q[g] = (int32_t)rad_ggml_ld_u32(qs + 4 * g);
        out->d0 = out->d1 = d;
        out->m0 = out->m1 = 0.0f;
    } else if constexpr (T == RAD_GG_Q4_0) {
        const uint8_t* b = row + (size_t)unit * 18u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2;
        for (int g = 0; g < 4; ++g) {
            const uint32_t raw = rad_ggml_ld_u32(qs + 4 * g);
            out->q[g]     = (int32_t)(raw & 0x0F0F0F0Fu);
            out->q[g + 4] = (int32_t)((raw >> 4) & 0x0F0F0F0Fu);
        }
        out->d0 = out->d1 = d;
        out->m0 = out->m1 = -8.0f * d;
    } else if constexpr (T == RAD_GG_Q4_1) {
        const uint8_t* b = row + (size_t)unit * 20u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const float m = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 2));
        const uint8_t* qs = b + 4;
        for (int g = 0; g < 4; ++g) {
            const uint32_t raw = rad_ggml_ld_u32(qs + 4 * g);
            out->q[g]     = (int32_t)(raw & 0x0F0F0F0Fu);
            out->q[g + 4] = (int32_t)((raw >> 4) & 0x0F0F0F0Fu);
        }
        out->d0 = out->d1 = d;
        out->m0 = out->m1 = m;
    } else if constexpr (T == RAD_GG_Q5_0) {
        const uint8_t* b = row + (size_t)unit * 22u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint32_t qh = rad_ggml_ld_u32(b + 2);
        const uint8_t* qs = b + 6;
        for (int g = 0; g < 4; ++g) {
            const int j0 = 4 * g;
            out->q[g] = rad_ggml_pack_i8x4(
                (int)((qs[j0 + 0] & 0xFu) | (((qh >> (j0 + 0)) & 1u) << 4)) - 16,
                (int)((qs[j0 + 1] & 0xFu) | (((qh >> (j0 + 1)) & 1u) << 4)) - 16,
                (int)((qs[j0 + 2] & 0xFu) | (((qh >> (j0 + 2)) & 1u) << 4)) - 16,
                (int)((qs[j0 + 3] & 0xFu) | (((qh >> (j0 + 3)) & 1u) << 4)) - 16);
            out->q[g + 4] = rad_ggml_pack_i8x4(
                (int)((qs[j0 + 0] >> 4) | (((qh >> (j0 + 16)) & 1u) << 4)) - 16,
                (int)((qs[j0 + 1] >> 4) | (((qh >> (j0 + 17)) & 1u) << 4)) - 16,
                (int)((qs[j0 + 2] >> 4) | (((qh >> (j0 + 18)) & 1u) << 4)) - 16,
                (int)((qs[j0 + 3] >> 4) | (((qh >> (j0 + 19)) & 1u) << 4)) - 16);
        }
        out->d0 = out->d1 = d;
        out->m0 = out->m1 = 0.0f;
    } else if constexpr (T == RAD_GG_Q5_1) {
        const uint8_t* b = row + (size_t)unit * 24u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const float m = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 2));
        const uint32_t qh = rad_ggml_ld_u32(b + 4);
        const uint8_t* qs = b + 8;
        for (int g = 0; g < 4; ++g) {
            const int j0 = 4 * g;
            out->q[g] = rad_ggml_pack_i8x4(
                (int)((qs[j0 + 0] & 0xFu) | (((qh >> (j0 + 0)) & 1u) << 4)),
                (int)((qs[j0 + 1] & 0xFu) | (((qh >> (j0 + 1)) & 1u) << 4)),
                (int)((qs[j0 + 2] & 0xFu) | (((qh >> (j0 + 2)) & 1u) << 4)),
                (int)((qs[j0 + 3] & 0xFu) | (((qh >> (j0 + 3)) & 1u) << 4)));
            out->q[g + 4] = rad_ggml_pack_i8x4(
                (int)((qs[j0 + 0] >> 4) | (((qh >> (j0 + 16)) & 1u) << 4)),
                (int)((qs[j0 + 1] >> 4) | (((qh >> (j0 + 17)) & 1u) << 4)),
                (int)((qs[j0 + 2] >> 4) | (((qh >> (j0 + 18)) & 1u) << 4)),
                (int)((qs[j0 + 3] >> 4) | (((qh >> (j0 + 19)) & 1u) << 4)));
        }
        out->d0 = out->d1 = d;
        out->m0 = out->m1 = m;
    } else if constexpr (T == RAD_GG_IQ4_NL) {
        const uint8_t* b = row + (size_t)unit * 18u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = rad_ggml_ld_u32(qs + 4 * g);
            out->q[g]     = rad_ggml_iq4nl_4nib_prmt(q4 & 0x0F0F0F0Fu);
            out->q[g + 4] = rad_ggml_iq4nl_4nib_prmt((q4 >> 4u) & 0x0F0F0F0Fu);
        }
#else
        for (int g = 0; g < 4; ++g) {
            const int j0 = 4 * g;
            out->q[g] = rad_ggml_pack_i8x4(
                rad_ggml_kvalues_iq4nl[qs[j0 + 0] & 0xFu],
                rad_ggml_kvalues_iq4nl[qs[j0 + 1] & 0xFu],
                rad_ggml_kvalues_iq4nl[qs[j0 + 2] & 0xFu],
                rad_ggml_kvalues_iq4nl[qs[j0 + 3] & 0xFu]);
            out->q[g + 4] = rad_ggml_pack_i8x4(
                rad_ggml_kvalues_iq4nl[qs[j0 + 0] >> 4],
                rad_ggml_kvalues_iq4nl[qs[j0 + 1] >> 4],
                rad_ggml_kvalues_iq4nl[qs[j0 + 2] >> 4],
                rad_ggml_kvalues_iq4nl[qs[j0 + 3] >> 4]);
        }
#endif
        out->d0 = out->d1 = d;
        out->m0 = out->m1 = 0.0f;
    } else if constexpr (T == RAD_GG_Q2_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 84u;
        const uint8_t* scales = b;
        const uint8_t* qs = b + 16 + 32 * (u >> 2);
        const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 80));
        const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 82));
        const int shift = 2 * (u & 3);
        for (int g = 0; g < 4; ++g) {
            out->q[g]     = (int32_t)((rad_ggml_ld_u32(qs + 4 * g) >> shift) & 0x03030303u);
            out->q[g + 4] = (int32_t)((rad_ggml_ld_u32(qs + 16 + 4 * g) >> shift) & 0x03030303u);
        }
        const uint8_t sc0 = scales[2 * u + 0], sc1 = scales[2 * u + 1];
        out->d0 = d * (float)(sc0 & 0xFu);
        out->d1 = d * (float)(sc1 & 0xFu);
        out->m0 = -dmin * (float)(sc0 >> 4);
        out->m1 = -dmin * (float)(sc1 >> 4);
    } else if constexpr (T == RAD_GG_Q3_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 110u;
        const uint8_t* hm = b;
        const uint8_t* qs = b + 32 + 32 * (u >> 2);
        const uint8_t* sc = b + 96;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 108));
        auto get_sc = [&](int j) -> int {
            const int lo = j < 8 ? (sc[j] & 0xFu) : (sc[j - 8] >> 4);
            return (lo | (((sc[8 + (j & 3)] >> (2 * (j >> 2))) & 3) << 4)) - 32;
        };
        const int shift = 2 * (u & 3);
        const uint8_t mask = (uint8_t)(1u << u);
        for (int g = 0; g < 4; ++g) {
            const int l = 4 * g;
            out->q[g] = rad_ggml_pack_i8x4(
                (int)((qs[l + 0] >> shift) & 3u) - ((hm[l + 0] & mask) ? 0 : 4),
                (int)((qs[l + 1] >> shift) & 3u) - ((hm[l + 1] & mask) ? 0 : 4),
                (int)((qs[l + 2] >> shift) & 3u) - ((hm[l + 2] & mask) ? 0 : 4),
                (int)((qs[l + 3] >> shift) & 3u) - ((hm[l + 3] & mask) ? 0 : 4));
            out->q[g + 4] = rad_ggml_pack_i8x4(
                (int)((qs[l + 16] >> shift) & 3u) - ((hm[l + 16] & mask) ? 0 : 4),
                (int)((qs[l + 17] >> shift) & 3u) - ((hm[l + 17] & mask) ? 0 : 4),
                (int)((qs[l + 18] >> shift) & 3u) - ((hm[l + 18] & mask) ? 0 : 4),
                (int)((qs[l + 19] >> shift) & 3u) - ((hm[l + 19] & mask) ? 0 : 4));
        }
        out->d0 = d * (float)get_sc(2 * u + 0);
        out->d1 = d * (float)get_sc(2 * u + 1);
        out->m0 = out->m1 = 0.0f;
    } else if constexpr (T == RAD_GG_Q4_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 144u;
        const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 2));
        uint8_t sc, mn;
        rad_ggml_k4_scale_min(u, b + 4, &sc, &mn);
        const uint8_t* q = b + 16 + 32 * (u >> 1);
        if ((u & 1) == 0) {
            for (int g = 0; g < 8; ++g) out->q[g] = (int32_t)(rad_ggml_ld_u32(q + 4 * g) & 0x0F0F0F0Fu);
        } else {
            for (int g = 0; g < 8; ++g) out->q[g] = (int32_t)((rad_ggml_ld_u32(q + 4 * g) >> 4) & 0x0F0F0F0Fu);
        }
        out->d0 = out->d1 = d * (float)sc;
        out->m0 = out->m1 = -dmin * (float)mn;
    } else if constexpr (T == RAD_GG_Q5_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 176u;
        const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 2));
        uint8_t sc, mn;
        rad_ggml_k4_scale_min(u, b + 4, &sc, &mn);
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + 32 * (u >> 1);
        for (int g = 0; g < 8; ++g) {
            const uint32_t lo = ((u & 1) == 0)
                                    ? (rad_ggml_ld_u32(ql + 4 * g) & 0x0F0F0F0Fu)
                                    : ((rad_ggml_ld_u32(ql + 4 * g) >> 4) & 0x0F0F0F0Fu);
            const uint32_t hi = ((rad_ggml_ld_u32(qh + 4 * g) >> u) & 0x01010101u) << 4;
            out->q[g] = (int32_t)(lo | hi);
        }
        out->d0 = out->d1 = d * (float)sc;
        out->m0 = out->m1 = -dmin * (float)mn;
    } else if constexpr (T == RAD_GG_Q6_K) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 210u;
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        const int8_t*  sc = (const int8_t*)(b + 192);
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 208));
        const int n = u >> 2, t = u & 3;
        const uint8_t* ql_p = ql + 64 * n + 32 * (t & 1);
        const uint8_t* qh_p = qh + 32 * n;
        const int qh_sh = 2 * t;
        for (int g = 0; g < 8; ++g) {
            const uint32_t lo = t < 2 ? (rad_ggml_ld_u32(ql_p + 4 * g) & 0x0F0F0F0Fu)
                                      : ((rad_ggml_ld_u32(ql_p + 4 * g) >> 4) & 0x0F0F0F0Fu);
            const uint32_t hi = ((rad_ggml_ld_u32(qh_p + 4 * g) >> qh_sh) & 0x03030303u) << 4;
            const uint32_t q6 = lo | hi;
            out->q[g] = rad_ggml_pack_i8x4(
                (int)(q6 & 0xFFu) - 32, (int)((q6 >> 8) & 0xFFu) - 32,
                (int)((q6 >> 16) & 0xFFu) - 32, (int)((q6 >> 24) & 0xFFu) - 32);
        }
        out->d0 = d * (float)sc[8 * n + 2 * t + 0];
        out->d1 = d * (float)sc[8 * n + 2 * t + 1];
        out->m0 = out->m1 = 0.0f;
    } else if constexpr (T == RAD_GG_IQ4_XS) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 136u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint16_t sh = rad_ggml_ld_u16(b + 2);
        const uint8_t* sl = b + 4;
        const int ls = ((sl[u >> 1] >> (4 * (u & 1))) & 0xFu) | (((sh >> (2 * u)) & 3u) << 4);
        const uint8_t* qs = b + 8 + 16 * u;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = rad_ggml_ld_u32(qs + 4 * g);
            out->q[g]     = rad_ggml_iq4nl_4nib_prmt(q4 & 0x0F0F0F0Fu);
            out->q[g + 4] = rad_ggml_iq4nl_4nib_prmt((q4 >> 4u) & 0x0F0F0F0Fu);
        }
#else
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = rad_ggml_ld_u32(qs + 4 * g);
            const uint32_t b0 = q4 & 0xFFu;
            const uint32_t b1 = (q4 >> 8) & 0xFFu;
            const uint32_t b2 = (q4 >> 16) & 0xFFu;
            const uint32_t b3 = q4 >> 24;
            out->q[g] = rad_ggml_pack_i8x4(
                rad_ggml_kvalues_iq4nl[b0 & 0xFu],
                rad_ggml_kvalues_iq4nl[b1 & 0xFu],
                rad_ggml_kvalues_iq4nl[b2 & 0xFu],
                rad_ggml_kvalues_iq4nl[b3 & 0xFu]);
            out->q[g + 4] = rad_ggml_pack_i8x4(
                rad_ggml_kvalues_iq4nl[b0 >> 4],
                rad_ggml_kvalues_iq4nl[b1 >> 4],
                rad_ggml_kvalues_iq4nl[b2 >> 4],
                rad_ggml_kvalues_iq4nl[b3 >> 4]);
        }
#endif
        out->d0 = out->d1 = d * (float)(ls - 32);
        out->m0 = out->m1 = 0.0f;
    } else if constexpr (T == RAD_GG_IQ3_XXS) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 98u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2 + 8 * u;
        const uint32_t aux = (uint32_t)rad_ggml_ld_u16(b + 66 + 4 * u) |
                             ((uint32_t)rad_ggml_ld_u16(b + 68 + 4 * u) << 16);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t sgn = rad_ggml_ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint16_t qp = rad_ggml_ld_u16(qs + 2 * l);
            const uint32_t g1 = rad_ggml_iq3xxs_grid[qp & 0xFFu];
            const uint32_t g2 = rad_ggml_iq3xxs_grid[qp >> 8];
            const uint32_t m1 = ((sgn & 1u) ? 0x000000FFu : 0u) | ((sgn & 2u) ? 0x0000FF00u : 0u) |
                                ((sgn & 4u) ? 0x00FF0000u : 0u) | ((sgn & 8u) ? 0xFF000000u : 0u);
            const uint32_t m2 = ((sgn & 16u) ? 0x000000FFu : 0u) | ((sgn & 32u) ? 0x0000FF00u : 0u) |
                                ((sgn & 64u) ? 0x00FF0000u : 0u) | ((sgn & 128u) ? 0xFF000000u : 0u);
            out->q[2 * l + 0] = (int32_t)((g1 ^ m1) + (m1 & 0x01010101u));
            out->q[2 * l + 1] = (int32_t)((g2 ^ m2) + (m2 & 0x01010101u));
        }
        out->d0 = out->d1 = db;
        out->m0 = out->m1 = 0.0f;
    } else if constexpr (T == RAD_GG_IQ2_XXS) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 66u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* q = b + 2 + 8 * u;
        const uint32_t a0 = rad_ggml_ld_u32(q);
        const uint32_t a1 = rad_ggml_ld_u32(q + 4);
        const float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        #pragma unroll
#endif
        for (int l = 0; l < 4; ++l) {
            const uint32_t s7 = (a1 >> (7 * l)) & 127u;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            const uint32_t sgn = s7 | (((uint32_t)__popc(s7) & 1u) << 7);
#else
            const uint32_t sgn = rad_ggml_ksigns_iq2xs[s7];
#endif
            const uint64_t g = rad_ggml_iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
            const uint32_t g1 = (uint32_t)g, g2 = (uint32_t)(g >> 32);
            const uint32_t b1 = ((sgn & 0xFu) * 0x00204081u) & 0x01010101u;
            const uint32_t b2 = ((sgn >> 4)   * 0x00204081u) & 0x01010101u;
            out->q[2 * l + 0] = (int32_t)((g1 ^ (b1 * 0xFFu)) + b1);
            out->q[2 * l + 1] = (int32_t)((g2 ^ (b2 * 0xFFu)) + b2);
        }
        out->d0 = out->d1 = db;
        out->m0 = out->m1 = 0.0f;
    } else if constexpr (T == RAD_GG_IQ2_XS) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 74u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t sc = b[66 + u];
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        #pragma unroll
#endif
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = rad_ggml_ld_u16(b + 2 + 2 * (4 * u + l));
            const uint32_t s7 = q >> 9;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            const uint32_t sgn = s7 | (((uint32_t)__popc(s7) & 1u) << 7);
#else
            const uint32_t sgn = rad_ggml_ksigns_iq2xs[s7];
#endif
            const uint64_t g = rad_ggml_iq2xs_grid[q & 511u];
            const uint32_t g1 = (uint32_t)g, g2 = (uint32_t)(g >> 32);
            const uint32_t b1 = ((sgn & 0xFu) * 0x00204081u) & 0x01010101u;
            const uint32_t b2 = ((sgn >> 4)   * 0x00204081u) & 0x01010101u;
            out->q[2 * l + 0] = (int32_t)((g1 ^ (b1 * 0xFFu)) + b1);
            out->q[2 * l + 1] = (int32_t)((g2 ^ (b2 * 0xFFu)) + b2);
        }
        out->d0 = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
        out->d1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        out->m0 = out->m1 = 0.0f;
    } else if constexpr (T == RAD_GG_IQ2_S) {
        const int blk = unit >> 3, u = unit & 7;
        const uint8_t* b = row + (size_t)blk * 82u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs = b + 2;
        const uint8_t  qh = b[66 + u];
        const uint8_t  sc = b[74 + u];
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        #pragma unroll
#endif
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (uint32_t)qs[4 * u + l] | (((uint32_t)qh << (8 - 2 * l)) & 0x300u);
            const uint64_t g = rad_ggml_iq2s_grid[idx];
            const uint32_t sgn = qs[32 + 4 * u + l];
            const uint32_t g1 = (uint32_t)g, g2 = (uint32_t)(g >> 32);
            const uint32_t b1 = ((sgn & 0xFu) * 0x00204081u) & 0x01010101u;
            const uint32_t b2 = ((sgn >> 4)   * 0x00204081u) & 0x01010101u;
            out->q[2 * l + 0] = (int32_t)((g1 ^ (b1 * 0xFFu)) + b1);
            out->q[2 * l + 1] = (int32_t)((g2 ^ (b2 * 0xFFu)) + b2);
        }
        out->d0 = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
        out->d1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        out->m0 = out->m1 = 0.0f;
    } else if constexpr (T == RAD_GG_F32) {
        const float* fp = (const float*)(row + (size_t)unit * 128u);
        RadGgmlQ8_1 qf;
        rad_ggml_quantize_q8_1(fp, &qf);
        for (int g = 0; g < 8; ++g) out->q[g] = qf.q[g];
        out->d0 = out->d1 = qf.d;
        out->m0 = out->m1 = 0.0f;
    }
}
