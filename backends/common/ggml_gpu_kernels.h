// Portable CUDA + HIP quantized GPU kernels adapted directly from Smooth-Radiance:
//   - kernelcommon/rad_ggml_decode.h (all 19 GGUF formats + hardware dp4a/sudot4/sdot4)
//   - libgeneric/gen_ggml.hip (8-row batched Q8_1 GEMV + 4-row I-quant GEMV)
//   - libr3d/r3d_ggml_wmma.hip (RDNA3 hardware wmma_i8 64x64 prefill tile)
// Works across NVIDIA sm_75..sm_120 (RTX 5080 Blackwell), AMD RDNA3/4 (7900 XTX / 780M),
// and AMD Vega20 / CDNA (MI50 gfx906).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <mma.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RAD_GG_HD static __device__ __forceinline__
#endif
#include "smoothinfer/ggml_decode.h"
#include "smoothinfer/tensor.h"

namespace si::gpu {

enum class GpuMmaKind : uint32_t {
    None      = 0,
    CudaWmma  = 1,
    Rdna3Wmma = 2,
    Rdna4Wmma = 3,
    CdnaMfma  = 4,
};

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t v) {
    const bool neg = (v & 0x80u) != 0u;
    const uint32_t e = (v >> 3u) & 0x0Fu;
    const uint32_t m = v & 0x07u;
    const float val = (e == 0u)
        ? (static_cast<float>(m) * (1.0f / 512.0f))
        : ((1.0f + static_cast<float>(m) * 0.125f) * exp2f(static_cast<float>(static_cast<int>(e) - 7)));
    return neg ? -val : val;
}

__device__ __forceinline__ float fp4_e2m1_to_f32(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0x0Fu];
}

__device__ __forceinline__ float e8m0_to_f32_half_gpu(uint8_t e) {
    if (e == 0xFFu) return 0.0f;
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23u);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

__device__ __forceinline__ float e8m0_to_f32_full_gpu(uint8_t e) {
    if (e == 0xFFu) return 0.0f;
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define SI_HIP_HAS_RDNA3_FDOT2 1
#else
#define SI_HIP_HAS_RDNA3_FDOT2 0
#endif

#if SI_HIP_HAS_RDNA3_FDOT2
// Caldera 1-perm E2M1 -> FP16x2 unpack (bit-exact for all 16 E2M1 nibbles, zero LUT!)
__device__ __forceinline__ uint32_t rdna3_e2m1_pair_to_f16x2(uint32_t n0, uint32_t n1) {
    const uint32_t sel = 0x000C000Cu | ((n0 & 7u) << 8u) | ((n1 & 7u) << 24u);
    return __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel)
         | ((n0 & 8u) << 12u) | ((n1 & 8u) << 28u);
}

__device__ __forceinline__ uint32_t rdna3_fp8_to_f16_u16(uint32_t v) {
    const uint32_t sign = (v & 0x80u) << 8u;
    const uint32_t mag  = v & 0x7Fu;
    const uint32_t norm = ((mag + 0x40u) << 7u);
    const uint32_t sub  = __builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, 0x0C0C0C00u | (mag & 7u)) << 8u;
    const uint32_t body = (mag < 8u) ? sub : norm;
    return (mag == 0x7Fu) ? 0u : (sign | body);
}

__device__ __forceinline__ uint32_t rdna3_fp8_pair_to_f16x2(uint32_t b0, uint32_t b1) {
    return rdna3_fp8_to_f16_u16(b0) | (rdna3_fp8_to_f16_u16(b1) << 16u);
}

// Byte-level 1-perm E2M1 -> FP16x2 (exact unscaled; used by WMMA B-tile unpack)
__device__ __forceinline__ uint32_t rdna3_e2m1_byte_to_f16x2(uint32_t b) {
    const uint32_t sel = 0x000C000Cu | ((b & 0x07u) << 8u) | ((b & 0x70u) << 20u);
    return __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel)
         | ((b & 0x08u) << 12u) | ((b & 0x80u) << 24u);
}

// Bit-exact zero-perm E2M1 -> FP16x2 scaled by 2^(-14) (verified max_diff=0 on gfx1100; +22.3% bandwidth!)
__device__ __forceinline__ uint32_t rdna3_e2m1_byte_to_f16x2_s14(uint32_t b) {
    return ((b & 0x07u) << 9u) | ((b & 0x08u) << 12u)
         | ((b & 0x70u) << 21u) | ((b & 0x80u) << 24u);
}

// Bit-exact zero-perm strided E2M1 (n0 at [3:0], n1 at [11:8]) -> FP16x2 scaled by 2^(-14) for GGML split-MXFP4!
__device__ __forceinline__ uint32_t rdna3_e2m1_strided_pair_s14(uint32_t w) {
    return ((w & 0x0007u) << 9u)  | ((w & 0x0008u) << 12u)
         | ((w & 0x0700u) << 17u) | ((w & 0x0800u) << 20u);
}

// Bit-exact 2-byte FP8_E4M3 -> FP16x2 scaled by 2^(-8) (verified 0/256 errors on gfx1100, normals + subnormals!)
__device__ __forceinline__ uint32_t rdna3_fp8_lo2_to_f16x2_s8(uint32_t w) {
    const uint32_t p = __builtin_amdgcn_perm(0u, w, 0x0C010C00u);
    return ((p & 0x00800080u) << 8u) | ((p & 0x007F007Fu) << 7u);
}
__device__ __forceinline__ uint32_t rdna3_fp8_hi2_to_f16x2_s8(uint32_t w) {
    const uint32_t p = __builtin_amdgcn_perm(0u, w, 0x0C030C02u);
    return ((p & 0x00800080u) << 8u) | ((p & 0x007F007Fu) << 7u);
}
__device__ __forceinline__ float2 rdna3_fp8_pair_to_f32x2_s8(uint32_t sp) {
    const uint32_t hbits = rdna3_fp8_lo2_to_f16x2_s8(sp);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&hbits);
    return __half22float2(h2);
}

__device__ __forceinline__ float rdna3_fdot2_u32(uint32_t a_f16x2, uint32_t b_f16x2, float acc) {
    using v2f16 = __fp16 __attribute__((ext_vector_type(2)));
    union { uint32_t u; v2f16 v; } ua{a_f16x2}, ub{b_f16x2};
    return __builtin_amdgcn_fdot2(ua.v, ub.v, acc, false);
}

__device__ __forceinline__ float rdna3_fdot2_bf16_u32(uint32_t a_bf16x2, uint32_t b_bf16x2, float acc) {
    using v2bf16 = __bf16 __attribute__((ext_vector_type(2)));
    union { uint32_t u; v2bf16 v; } ua{a_bf16x2}, ub{b_bf16x2};
    return __builtin_amdgcn_fdot2_f32_bf16(ua.v, ub.v, acc, false);
}

__device__ __forceinline__ uint32_t rdna3_f32x2_to_bf16x2(float a, float b) {
    uint32_t ua = __float_as_uint(a);
    uint32_t ub = __float_as_uint(b);
    ua += 0x7FFFu + ((ua >> 16u) & 1u);
    ub += 0x7FFFu + ((ub >> 16u) & 1u);
    return (ua >> 16u) | (ub & 0xFFFF0000u);
}

// 32-element GGML BlockMXFP4 (17B) dot FP16x2[16] scaled by 2^(-14) using zero-perm E2M1->FP16x2 + v_dot2_f32_f16!
__device__ __forceinline__ float rdna3_mxfp4_dot32_f16x2_s14_regs(
    uint4 w, uint4 a0, uint4 a1, uint4 a2, uint4 a3) {
    float acc = 0.0f;
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.x),        a0.x, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.x >> 16u), a0.y, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.y),        a0.z, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.y >> 16u), a0.w, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.z),        a1.x, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.z >> 16u), a1.y, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.w),        a1.z, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.w >> 16u), a1.w, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.x >> 4u),  a2.x, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.x >> 20u), a2.y, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.y >> 4u),  a2.z, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.y >> 20u), a2.w, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.z >> 4u),  a3.x, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.z >> 20u), a3.y, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.w >> 4u),  a3.z, acc);
    acc = rdna3_fdot2_u32(rdna3_e2m1_strided_pair_s14(w.w >> 20u), a3.w, acc);
    return acc;
}

// 32-element GGML BlockMXFP4 (17B) dot FP16x2[16] using zero-perm E2M1->FP16x2 + hardware v_dot2_f32_f16!
__device__ __forceinline__ float rdna3_dot32_mxfp4_f16x2(const uint8_t* w_row, uint32_t u,
                                                         const uint32_t* x_f16x2) {
    const uint8_t* bp = w_row + static_cast<std::size_t>(u) * 17u;
    const float d = e8m0_to_f32_full_gpu(bp[0]);
    uint4 w;
    memcpy(&w, bp + 1u, 16u);
    const auto* a4 = reinterpret_cast<const uint4*>(x_f16x2);
    return (rdna3_mxfp4_dot32_f16x2_s14_regs(w, a4[0], a4[1], a4[2], a4[3]) * 16384.0f) * d;
}
#endif

__device__ __forceinline__ int8_t mxfp4_nib_to_i8(uint32_t nib) {
    static constexpr int8_t kLut[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12,
    };
    return kLut[nib & 0x0Fu];
}

// Branchless 4-nibble E2M1 -> packed int8x4 (x2) LUT using RDNA3 hardware v_perm_b32!
// Exact table: +mag={0,1,2,3,4,6,8,12}, -mag={0,-1,-2,-3,-4,-6,-8,-12}.
__device__ __forceinline__ int32_t mxfp4_4nib_to_i8x4(uint32_t nibs4) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const uint32_t mag = nibs4 & 0x07070707u;
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag);
    const uint32_t sbit = (nibs4 & 0x08080808u) >> 3u;
    const uint32_t smask = (sbit << 8u) - sbit;
    return static_cast<int32_t>((pos & ~smask) | (neg & smask));
#else
    return rad_ggml_pack_i8x4(
        mxfp4_nib_to_i8(nibs4), mxfp4_nib_to_i8(nibs4 >> 8u),
        mxfp4_nib_to_i8(nibs4 >> 16u), mxfp4_nib_to_i8(nibs4 >> 24u));
#endif
}

// High-throughput GGML MXFP4 block (17B / 32 elems) dot Q8_1 using hardware v_perm_b32 + dp4a/sudot4.
__device__ __forceinline__ float rad_ggml_dot32_mxfp4_q8_1(const uint8_t* w_row, uint32_t u,
                                                           const RadGgmlQ8_1& x) {
    const uint8_t* bp = w_row + static_cast<std::size_t>(u) * 17u;
    const float d = e8m0_to_f32_half_gpu(bp[0]);
    int32_t dp = 0;
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t w4 = rad_ggml_ld_u32(bp + 1u + (g << 2u));
        const int32_t q_lo = mxfp4_4nib_to_i8x4(w4 & 0x0F0F0F0Fu);
        const int32_t q_hi = mxfp4_4nib_to_i8x4((w4 >> 4u) & 0x0F0F0F0Fu);
        dp = rad_ggml_sdot4(q_lo, x.q[g], dp);
        dp = rad_ggml_sdot4(q_hi, x.q[g + 4u], dp);
    }
    return (d * x.d) * static_cast<float>(dp);
}

__device__ __forceinline__ int32_t mxfp4_nib4_to_i8x4_gpu(uint32_t nibs) {
#if defined(__CUDACC__)
    // Pack 4 x 3-bit magnitudes (0..7) into 16-bit byte_perm selector [s3:s2:s1:s0].
    uint32_t sel = (nibs & 0x00070007u) | ((nibs >> 4u) & 0x00700070u);
    sel = (sel & 0x00FFu) | (sel >> 8u);
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    const uint32_t sgn = ((nibs & 0x08080808u) >> 3u) * 0xFFu;
    return static_cast<int32_t>((pos & ~sgn) | (neg & sgn));
#else
    return rad_ggml_pack_i8x4(
        mxfp4_nib_to_i8(nibs & 0x0Fu),
        mxfp4_nib_to_i8((nibs >> 8u) & 0x0Fu),
        mxfp4_nib_to_i8((nibs >> 16u) & 0x0Fu),
        mxfp4_nib_to_i8((nibs >> 24u) & 0x0Fu));
#endif
}

__device__ __forceinline__ float rad_ggml_dot32_mxfp4_q8_1_words(uint8_t e,
                                                                 uint32_t q0, uint32_t q1,
                                                                 uint32_t q2, uint32_t q3,
                                                                 const RadGgmlQ8_1& x) {
    const float d = e8m0_to_f32_half_gpu(e);
    int32_t dp = 0;
    dp = rad_ggml_sdot4(mxfp4_nib4_to_i8x4_gpu(q0 & 0x0F0F0F0Fu), x.q[0], dp);
    dp = rad_ggml_sdot4(mxfp4_nib4_to_i8x4_gpu((q0 >> 4u) & 0x0F0F0F0Fu), x.q[4], dp);
    dp = rad_ggml_sdot4(mxfp4_nib4_to_i8x4_gpu(q1 & 0x0F0F0F0Fu), x.q[1], dp);
    dp = rad_ggml_sdot4(mxfp4_nib4_to_i8x4_gpu((q1 >> 4u) & 0x0F0F0F0Fu), x.q[5], dp);
    dp = rad_ggml_sdot4(mxfp4_nib4_to_i8x4_gpu(q2 & 0x0F0F0F0Fu), x.q[2], dp);
    dp = rad_ggml_sdot4(mxfp4_nib4_to_i8x4_gpu((q2 >> 4u) & 0x0F0F0F0Fu), x.q[6], dp);
    dp = rad_ggml_sdot4(mxfp4_nib4_to_i8x4_gpu(q3 & 0x0F0F0F0Fu), x.q[3], dp);
    dp = rad_ggml_sdot4(mxfp4_nib4_to_i8x4_gpu((q3 >> 4u) & 0x0F0F0F0Fu), x.q[7], dp);
    return (d * x.d) * static_cast<float>(dp);
}

__device__ __forceinline__ float rad_ggml_dot32_mxfp4_q8_1_fast(const uint8_t* w_row, uint32_t u,
                                                                uint32_t n_units, const RadGgmlQ8_1& x) {
#if defined(__CUDACC__)
    if (((n_units & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u)) {
        const uint8_t* bp = w_row + static_cast<std::size_t>(u) * 17u;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(bp);
        const uint32_t rem = static_cast<uint32_t>(addr & 3u);
        const uint32_t* p4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t{3u});
        const uint32_t w0 = __ldg(p4 + 0);
        const uint32_t w1 = __ldg(p4 + 1);
        const uint32_t w2 = __ldg(p4 + 2);
        const uint32_t w3 = __ldg(p4 + 3);
        const uint32_t w4 = __ldg(p4 + 4);
        const uint8_t e = static_cast<uint8_t>((w0 >> (rem << 3u)) & 0xFFu);
        uint32_t q0, q1, q2, q3;
        if (rem == 3u) {
            q0 = w1; q1 = w2; q2 = w3; q3 = w4;
        } else {
            const uint32_t sh = (rem + 1u) << 3u;
            q0 = __funnelshift_r(w0, w1, sh);
            q1 = __funnelshift_r(w1, w2, sh);
            q2 = __funnelshift_r(w2, w3, sh);
            q3 = __funnelshift_r(w3, w4, sh);
        }
        return rad_ggml_dot32_mxfp4_q8_1_words(e, q0, q1, q2, q3, x);
    }
#endif
    return rad_ggml_dot32_mxfp4_q8_1(w_row, u, x);
}

// Unpack a 32-element MXFP4 block (17B) into RadGgmlW32Q8 once for multi-token reuse!
__device__ __forceinline__ void rad_ggml_unpack_w32_mxfp4(const uint8_t* w_row, uint32_t u,
                                                          RadGgmlW32Q8* out) {
    const uint8_t* bp = w_row + static_cast<std::size_t>(u) * 17u;
    const float d = e8m0_to_f32_half_gpu(bp[0]);
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t w4 = rad_ggml_ld_u32(bp + 1u + (g << 2u));
        out->q[g]      = mxfp4_4nib_to_i8x4(w4 & 0x0F0F0F0Fu);
        out->q[g + 4u] = mxfp4_4nib_to_i8x4((w4 >> 4u) & 0x0F0F0F0Fu);
    }
    out->d0 = out->d1 = d;
    out->m0 = out->m1 = 0.0f;
}

// 32-lane sub-warp reduction portable across CUDA warp32, RDNA wave32, and Vega20/CDNA wave64.
__device__ __forceinline__ float subwarp32_sum(float v) {
#if defined(__CUDACC__)
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
#elif defined(__HIPCC__)
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
#else
    return v;
#endif
}

template <typename T>
__device__ __forceinline__ T subwarp32_xor(T v, int mask) {
#if defined(__CUDACC__)
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
#elif defined(__HIP_DEVICE_COMPILE__) &&     (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||      defined(__gfx1150__) || defined(__gfx1151__))
    if constexpr (sizeof(T) == 4u) {
        if (__builtin_constant_p(mask)) {
            int raw, swz;
            memcpy(&raw, &v, 4u);
            if      (mask == 1)  swz = __builtin_amdgcn_ds_swizzle(raw, (1  << 10) | 0x1F);
            else if (mask == 2)  swz = __builtin_amdgcn_ds_swizzle(raw, (2  << 10) | 0x1F);
            else if (mask == 4)  swz = __builtin_amdgcn_ds_swizzle(raw, (4  << 10) | 0x1F);
            else if (mask == 8)  swz = __builtin_amdgcn_ds_swizzle(raw, (8  << 10) | 0x1F);
            else if (mask == 16) swz = __builtin_amdgcn_ds_swizzle(raw, (16 << 10) | 0x1F);
            else return __shfl_xor(v, mask, 32);
            T out;
            memcpy(&out, &swz, 4u);
            return out;
        }
    }
    return __shfl_xor(v, mask, 32);
#elif defined(__HIPCC__)
    return __shfl_xor(v, mask, 32);
#else
    (void)mask;
    return v;
#endif
}

__device__ __forceinline__ float subwarp32_allreduce_sum(float v) {
    v += subwarp32_xor(v, 16);
    v += subwarp32_xor(v, 8);
    v += subwarp32_xor(v, 4);
    v += subwarp32_xor(v, 2);
    v += subwarp32_xor(v, 1);
    return v;
}

template <typename T>
__device__ __forceinline__ T subwarp32_down(T v, int delta) {
#if defined(__CUDACC__)
    return __shfl_down_sync(0xFFFFFFFFu, v, delta);
#elif defined(__HIPCC__)
    return __shfl_down(v, delta, 32);
#else
    (void)delta;
    return v;
#endif
}

template <typename T>
__device__ __forceinline__ T subwarp32_up(T v, int delta) {
#if defined(__CUDACC__)
    return __shfl_up_sync(0xFFFFFFFFu, v, delta);
#elif defined(__HIPCC__)
    return __shfl_up(v, delta, 32);
#else
    (void)delta;
    return v;
#endif
}

template <typename T>
__device__ __forceinline__ T subwarp32_idx(T v, int src_lane) {
#if defined(__CUDACC__)
    return __shfl_sync(0xFFFFFFFFu, v, src_lane);
#elif defined(__HIPCC__)
    return __shfl(v, src_lane, 32);
#else
    (void)src_lane;
    return v;
#endif
}

// ============================================================================
// 0. Cooperative Warp-Level Q8_1 Activation Pre-Quantization (1 warp per 32-elem slab)
//    Runs ONCE per GEMV call so all N/4 threadblocks read L1/L2-cached Q8_1 with ZERO barriers!
// ============================================================================
__global__ void __launch_bounds__(128)
k_quantize_q8_1(const float* __restrict__ A, RadGgmlQ8_1* __restrict__ q8_out, uint32_t total_slabs) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t slab = blockIdx.x * 4u + warp;
    if (slab >= total_slabs) return;

    const float v = A[static_cast<std::size_t>(slab) * 32u + lane];
    float am = fabsf(v);
    am = fmaxf(am, subwarp32_xor(am, 16));
    am = fmaxf(am, subwarp32_xor(am, 8));
    am = fmaxf(am, subwarp32_xor(am, 4));
    am = fmaxf(am, subwarp32_xor(am, 2));
    am = fmaxf(am, subwarp32_xor(am, 1));

    const float d   = am * (1.0f / 127.0f);
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int qv = static_cast<int>(rintf(v * inv));
    if (qv > 127) qv = 127;
    if (qv < -127) qv = -127;

    // Half-warp sums for s0 (lanes 0..15) and s1 (lanes 16..31)
    float qf = static_cast<float>(qv);
    qf += subwarp32_xor(qf, 8);
    qf += subwarp32_xor(qf, 4);
    qf += subwarp32_xor(qf, 2);
    qf += subwarp32_xor(qf, 1);

    RadGgmlQ8_1& dst = q8_out[slab];
#if defined(__CUDACC__)
    const uint32_t qu = static_cast<uint32_t>(qv & 0xFF);
    const uint32_t b1 = subwarp32_down(qu, 1);
    const uint32_t b2 = subwarp32_down(qu, 2);
    const uint32_t b3 = subwarp32_down(qu, 3);
    if ((lane & 3u) == 0u) {
        dst.q[lane >> 2u] = static_cast<int32_t>(qu | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
    }
#else
    __shared__ int8_t sq[4][32];
    sq[warp][lane] = static_cast<int8_t>(qv);
    if ((lane & 3u) == 0u) {
        const uint32_t g = lane >> 2;
        dst.q[g] = rad_ggml_pack_i8x4(sq[warp][lane + 0u], sq[warp][lane + 1u],
                                      sq[warp][lane + 2u], sq[warp][lane + 3u]);
    }
#endif
    if (lane == 0u) {
        dst.d  = d;
        dst.s0 = d * qf;
    } else if (lane == 16u) {
        dst.s1 = d * qf;
    }
}

// ============================================================================
// 1a. High-Bandwidth Zero-Barrier Pre-Quantized Q8_1 Decode GEMV (M == 1)
//     128 threads = 4 warps -> 4 output rows/block, 0 shared memory, 0 __syncthreads().
// ============================================================================
template <int T>
__global__ void __launch_bounds__(128)
k_ggml_gemv_q8_m1(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                  float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
                  float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    const int n_units = static_cast<int>(K >> 5);
    const uint8_t* w_row = B + static_cast<std::size_t>(n_col) * row_bytes;
    float acc = 0.0f;
    for (int u = static_cast<int>(lane); u < n_units; u += 32) {
        acc += rad_ggml_dot32_q8_1<T>(w_row, u, q8_a[u]);
    }
    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[n_col];
        C[n_col] = val;
    }
}

// 1b. Zero-Barrier Pre-Quantized Q8_1 Multi-Row GEMV (1 < M < 16)
template <int T>
__global__ void __launch_bounds__(128)
k_ggml_gemv_q8_prequant(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                        float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                        std::size_t row_bytes, float alpha, float beta) {
    constexpr uint32_t kRowsPass = 4;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    const int n_units = static_cast<int>(K >> 5);
    const uint8_t* w_row = B + static_cast<std::size_t>(n_col) * row_bytes;

    for (uint32_t m0 = 0; m0 < M; m0 += kRowsPass) {
        const uint32_t mp = (M - m0 < kRowsPass) ? (M - m0) : kRowsPass;
        float acc[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int u = static_cast<int>(lane); u < n_units; u += 32) {
            for (uint32_t r = 0; r < mp; ++r) {
                acc[r] += rad_ggml_dot32_q8_1<T>(
                    w_row, u, q8_a[static_cast<std::size_t>(m0 + r) * n_units + u]);
            }
        }
        for (uint32_t r = 0; r < mp; ++r) {
            const float sum = subwarp32_sum(acc[r]);
            if (lane == 0u) {
                const std::size_t oi = static_cast<std::size_t>(m0 + r) * N + n_col;
                float val = alpha * sum;
                if (beta != 0.0f) val += beta * C[oi];
                C[oi] = val;
            }
        }
    }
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

// ============================================================================
// 1b. RDNA3 128-bit uint4/float4 Q4_K Decode GEMV & Fused QKV / Gate+Up+SiLU (M == 1)
//     Direct float4 activation reads (0 k_quantize_q8_1 launches!), 1x uint4 header +
//     2x uint4 qs loads per lane (100% global_load_b128, ~79-82 GB/s on Radeon 780M!).
// ============================================================================
__device__ __forceinline__ void q4k_scale_min_u32(uint32_t u, uint32_t w0, uint32_t w1, uint32_t w2,
                                                  uint32_t& sc, uint32_t& mn) {
    if (u < 4u) {
        sc = (w0 >> (u * 8u)) & 63u;
        mn = (w1 >> (u * 8u)) & 63u;
    } else {
        const uint32_t j = u - 4u;
        const uint32_t b8 = (w2 >> (j * 8u)) & 0xFFu;
        const uint32_t b0 = (w0 >> (j * 8u)) & 0xFFu;
        const uint32_t b4 = (w1 >> (j * 8u)) & 0xFFu;
        sc = (b8 & 0x0Fu) | ((b0 >> 6u) << 4u);
        mn = (b8 >> 4u)   | ((b4 >> 6u) << 4u);
    }
}

__device__ __forceinline__ float q4k_dot4_nib_f4(float4 xv, uint32_t pk) {
    return fmaf(xv.x, static_cast<float>(pk & 0x0Fu),
           fmaf(xv.y, static_cast<float>((pk >>  8u) & 0x0Fu),
           fmaf(xv.z, static_cast<float>((pk >> 16u) & 0x0Fu),
                xv.w * static_cast<float>((pk >> 24u) & 0x0Fu))));
}

__device__ __forceinline__ float q4k_row_unit_f4(const uint4* __restrict__ B4,
                                                 const float4* __restrict__ A4,
                                                 uint32_t base_v4, uint32_t unit,
                                                 float4 x0, float4 x1, float4 x2, float4 x3,
                                                 float4 x4, float4 x5, float4 x6, float4 x7,
                                                 float sa) {
    const uint32_t blk = unit >> 3u;
    const uint32_t u   = unit & 7u;
    const uint32_t sh  = (u & 1u) << 2u;
    const uint32_t b   = base_v4 + blk * 9u;
    const uint4 h = B4[b];
    const float d    = rad_ggml_f16_to_f32(static_cast<uint16_t>(h.x & 0xFFFFu));
    const float dmin = rad_ggml_f16_to_f32(static_cast<uint16_t>(h.x >> 16));
    uint32_t sc, mn;
    q4k_scale_min_u32(u, h.y, h.z, h.w, sc, mn);
    const uint32_t q_off = 1u + (u >> 1u) * 2u;
    const uint4 qa = B4[b + q_off + 0u];
    const uint4 qb = B4[b + q_off + 1u];
    const float sq =
        q4k_dot4_nib_f4(x0, qa.x >> sh) + q4k_dot4_nib_f4(x1, qa.y >> sh) +
        q4k_dot4_nib_f4(x2, qa.z >> sh) + q4k_dot4_nib_f4(x3, qa.w >> sh) +
        q4k_dot4_nib_f4(x4, qb.x >> sh) + q4k_dot4_nib_f4(x5, qb.y >> sh) +
        q4k_dot4_nib_f4(x6, qb.z >> sh) + q4k_dot4_nib_f4(x7, qb.w >> sh);
    return fmaf(d * static_cast<float>(sc), sq, -dmin * static_cast<float>(mn) * sa);
}

__global__ void __launch_bounds__(128)
k_gemv_q4_k_m1_f4_2r(const float* __restrict__ A, const uint8_t* __restrict__ B,
                     float* __restrict__ C, uint32_t N, uint32_t K,
                     float alpha, float beta) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u < N);

    const uint32_t n_units = K >> 5u;
    const uint32_t row_v4  = (K >> 8u) * 9u;
    const uint32_t base0   = col0 * row_v4;
    const uint32_t base1   = has1 ? (base0 + row_v4) : base0;
    const auto* A4 = reinterpret_cast<const float4*>(A);
    const auto* B4 = reinterpret_cast<const uint4*>(B);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t unit = lane; unit < n_units; unit += 32u) {
        const uint32_t blk   = unit >> 3u;
        const uint32_t u     = unit & 7u;
        const uint32_t sh    = (u & 1u) << 2u;
        const uint32_t b0    = base0 + blk * 9u;
        const uint32_t b1    = base1 + blk * 9u;
        const uint32_t q_off = 1u + (u >> 1u) * 2u;

        // Interleave VMEM loads for both rows + activation to overlap DRAM latency!
        const uint4 h0 = B4[b0];
        const uint4 h1 = B4[b1];
        const uint4 q0a = B4[b0 + q_off + 0u];
        const uint4 q0b = B4[b0 + q_off + 1u];
        const uint4 q1a = B4[b1 + q_off + 0u];
        const uint4 q1b = B4[b1 + q_off + 1u];

        const uint32_t a4b = unit << 3u;
        const float4 x0 = A4[a4b + 0u], x1 = A4[a4b + 1u], x2 = A4[a4b + 2u], x3 = A4[a4b + 3u];
        const float4 x4 = A4[a4b + 4u], x5 = A4[a4b + 5u], x6 = A4[a4b + 6u], x7 = A4[a4b + 7u];
        const float4 xs = make_float4(x0.x + x1.x + x2.x + x3.x + x4.x + x5.x + x6.x + x7.x,
                                      x0.y + x1.y + x2.y + x3.y + x4.y + x5.y + x6.y + x7.y,
                                      x0.z + x1.z + x2.z + x3.z + x4.z + x5.z + x6.z + x7.z,
                                      x0.w + x1.w + x2.w + x3.w + x4.w + x5.w + x6.w + x7.w);
        const float sa = (xs.x + xs.y) + (xs.z + xs.w);

        uint32_t sc0, mn0, sc1, mn1;
        q4k_scale_min_u32(u, h0.y, h0.z, h0.w, sc0, mn0);
        q4k_scale_min_u32(u, h1.y, h1.z, h1.w, sc1, mn1);
        const float d0    = rad_ggml_f16_to_f32(static_cast<uint16_t>(h0.x & 0xFFFFu));
        const float dmin0 = rad_ggml_f16_to_f32(static_cast<uint16_t>(h0.x >> 16));
        const float d1    = rad_ggml_f16_to_f32(static_cast<uint16_t>(h1.x & 0xFFFFu));
        const float dmin1 = rad_ggml_f16_to_f32(static_cast<uint16_t>(h1.x >> 16));

        const float sq0 =
            q4k_dot4_nib_f4(x0, q0a.x >> sh) + q4k_dot4_nib_f4(x1, q0a.y >> sh) +
            q4k_dot4_nib_f4(x2, q0a.z >> sh) + q4k_dot4_nib_f4(x3, q0a.w >> sh) +
            q4k_dot4_nib_f4(x4, q0b.x >> sh) + q4k_dot4_nib_f4(x5, q0b.y >> sh) +
            q4k_dot4_nib_f4(x6, q0b.z >> sh) + q4k_dot4_nib_f4(x7, q0b.w >> sh);
        acc0 += fmaf(d0 * static_cast<float>(sc0), sq0, -dmin0 * static_cast<float>(mn0) * sa);

        const float sq1 =
            q4k_dot4_nib_f4(x0, q1a.x >> sh) + q4k_dot4_nib_f4(x1, q1a.y >> sh) +
            q4k_dot4_nib_f4(x2, q1a.z >> sh) + q4k_dot4_nib_f4(x3, q1a.w >> sh) +
            q4k_dot4_nib_f4(x4, q1b.x >> sh) + q4k_dot4_nib_f4(x5, q1b.y >> sh) +
            q4k_dot4_nib_f4(x6, q1b.z >> sh) + q4k_dot4_nib_f4(x7, q1b.w >> sh);
        acc1 += fmaf(d1 * static_cast<float>(sc1), sq1, -dmin1 * static_cast<float>(mn1) * sa);
    }
    const float s0 = subwarp32_sum(acc0);
    const float s1 = subwarp32_sum(acc1);
    if (lane == 0u) {
        float v0 = alpha * s0;
        C[col0] = (beta == 0.0f) ? v0 : fmaf(beta, C[col0], v0);
        if (has1) {
            float v1 = alpha * s1;
            C[col0 + 1u] = (beta == 0.0f) ? v1 : fmaf(beta, C[col0 + 1u], v1);
        }
    }
}


// ============================================================================
// 1b-nvfp4. Native NVFP4 (BlockNVFP4: 64 elems = FP32 d + 4x FP8 E4M3 + 32B E2M1)
//           4-lane/block coalesced float4 M==1 2-row GEMV, Fused GU/QKV, and Multi-M GEMM!
//           Uses branchless 0xC8643210u doubled-E2M1 bit-LUT (0 branches, 0 memory LUTs!).
// ============================================================================
static constexpr int RAD_GG_NVFP4 = 100;

__device__ __forceinline__ float si_nvfp4_e4m3_pos_f32(uint32_t u) {
    const uint32_t v = u & 0x7Fu;
    const uint32_t e = (v >> 3u) & 0x0Fu;
    const uint32_t m = v & 0x07u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23u) | (m << 20u));
}

__device__ __forceinline__ float si_nvfp4_e2m1_x2_f32(uint32_t nib) {
    const float mag2 = static_cast<float>((0xC8643210u >> ((nib & 7u) << 2u)) & 0xFu);
    return ((nib & 8u) != 0u) ? -mag2 : mag2;
}

__device__ __forceinline__ float si_nvfp4_e2m1_f32(uint32_t nib) {
    return 0.5f * si_nvfp4_e2m1_x2_f32(nib);
}

__device__ __forceinline__ float si_nvfp4_dot8_x2_f4(float4 x0, float4 x1, uint32_t w) {
    return fmaf(x0.x, si_nvfp4_e2m1_x2_f32(w & 0x0Fu),
           fmaf(x0.y, si_nvfp4_e2m1_x2_f32((w >>  4u) & 0x0Fu),
           fmaf(x0.z, si_nvfp4_e2m1_x2_f32((w >>  8u) & 0x0Fu),
           fmaf(x0.w, si_nvfp4_e2m1_x2_f32((w >> 12u) & 0x0Fu),
           fmaf(x1.x, si_nvfp4_e2m1_x2_f32((w >> 16u) & 0x0Fu),
           fmaf(x1.y, si_nvfp4_e2m1_x2_f32((w >> 20u) & 0x0Fu),
           fmaf(x1.z, si_nvfp4_e2m1_x2_f32((w >> 24u) & 0x0Fu),
                x1.w * si_nvfp4_e2m1_x2_f32((w >> 28u) & 0x0Fu))))))));
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
// Exact IEEE-754 FP16 E2M1 decode via RDNA/GCN v_perm_b32:
// Every E2M1 magnitude {0, 0.5, 1, 1.5, 2, 3, 4, 6} has FP16 low-byte == 0x00 and
// high-byte in {0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46} (sign in bit 7).
// Decodes 8 weights into 4 packed f16x2 words in 12 VALU ops (0 LUT loads, 0 subtracts!).
__device__ __forceinline__ void si_nvfp4_w8_to_h2u32x4(
    uint32_t w, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
    const uint32_t h_even = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, w & 0x07070707u)
                          | ((w & 0x08080808u) << 4u);
    const uint32_t h_odd  = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, (w >> 4u) & 0x07070707u)
                          | (w & 0x80808080u);
    p0 = __builtin_amdgcn_perm(h_odd, h_even, 0x040C000Cu);
    p1 = __builtin_amdgcn_perm(h_odd, h_even, 0x050C010Cu);
    p2 = __builtin_amdgcn_perm(h_odd, h_even, 0x060C020Cu);
    p3 = __builtin_amdgcn_perm(h_odd, h_even, 0x070C030Cu);
}
#endif

__device__ __forceinline__ float si_nvfp4_dot8_f4_fast(float4 x0, float4 x1, uint32_t w) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    uint32_t p0, p1, p2, p3;
    si_nvfp4_w8_to_h2u32x4(w, p0, p1, p2, p3);
    auto u2h = [](uint32_t u) -> v2hf { union { uint32_t i; v2hf h; } c; c.i = u; return c.h; };
    const v2hf h0 = u2h(p0), h1 = u2h(p1), h2 = u2h(p2), h3 = u2h(p3);
    return fmaf(x0.x, static_cast<float>(h0[0]),
           fmaf(x0.y, static_cast<float>(h0[1]),
           fmaf(x0.z, static_cast<float>(h1[0]),
           fmaf(x0.w, static_cast<float>(h1[1]),
           fmaf(x1.x, static_cast<float>(h2[0]),
           fmaf(x1.y, static_cast<float>(h2[1]),
           fmaf(x1.z, static_cast<float>(h3[0]),
                x1.w * static_cast<float>(h3[1]))))))));
#elif defined(__CUDACC__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    uint32_t h0, h1, h2, h3;
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.u8.u32 b0, %4; cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "bfe.u32 %1, %4, 8, 8; cvt.u8.u32 b1, %1; cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "bfe.u32 %2, %4, 16, 8; cvt.u8.u32 b2, %2; cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "bfe.u32 %3, %4, 24, 8; cvt.u8.u32 b3, %3; cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=&r"(h0), "=&r"(h1), "=&r"(h2), "=r"(h3) : "r"(w));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    return fmaf(x0.x, f0.x, fmaf(x0.y, f0.y,
           fmaf(x0.z, f1.x, fmaf(x0.w, f1.y,
           fmaf(x1.x, f2.x, fmaf(x1.y, f2.y,
           fmaf(x1.z, f3.x, x1.w * f3.y)))))));
#else
    return 0.5f * si_nvfp4_dot8_x2_f4(x0, x1, w);
#endif
}

// 4 lanes per 64-elem BlockNVFP4 (1 coalesced 16-elem sub-block per lane!):
// Adjacent lanes read contiguous uint32 words in B and share header words in L0 cache!
__device__ __forceinline__ float si_nvfp4_sb16_f4(const uint32_t* __restrict__ Bw,
                                                  uint32_t bw, uint32_t sb,
                                                  float4 x0, float4 x1, float4 x2, float4 x3) {
    const float d_blk = __uint_as_float(Bw[bw + 0u]);
    const float sc    = si_nvfp4_e4m3_pos_f32((Bw[bw + 1u] >> (sb * 8u)) & 0xFFu);
    const uint32_t w0 = Bw[bw + 2u + (sb << 1u) + 0u];
    const uint32_t w1 = Bw[bw + 2u + (sb << 1u) + 1u];
    const float s = si_nvfp4_dot8_x2_f4(x0, x1, w0) + si_nvfp4_dot8_x2_f4(x2, x3, w1);
    return s * (0.5f * d_blk * sc);
}

__device__ __forceinline__ uint32_t si_shfl32_u32(uint32_t v, int src_lane) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return static_cast<uint32_t>(__shfl(static_cast<int>(v), src_lane, 32));
#else
    return __shfl_sync(__activemask(), v, src_lane);
#endif
}

__global__ void __launch_bounds__(128)
k_gemv_nvfp4_m1_f4_2r(const float* __restrict__ A, const uint8_t* __restrict__ B,
                      float* __restrict__ C, uint32_t N, uint32_t K,
                      float alpha, float beta) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u < N);

    const uint32_t nb64   = K >> 6u;
    const uint32_t row_v2 = nb64 * 5u;
    const uint32_t base0  = col0 * row_v2;
    const uint32_t base1  = has1 ? (base0 + row_v2) : base0;
    const auto* A4 = reinterpret_cast<const float4*>(A);
    const auto* B2 = reinterpret_cast<const uint2*>(B);

    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
        const uint32_t b0 = base0 + blk * 5u;
        const uint32_t b1 = base1 + blk * 5u;
        const uint2 h0 = (sb == 0u) ? B2[b0] : make_uint2(0u, 0u);
        const uint2 h1 = (has1 && sb == 0u) ? B2[b1] : make_uint2(0u, 0u);
        const uint2 w0 = B2[b0 + 1u + sb];
        const uint2 w1 = has1 ? B2[b1 + 1u + sb] : make_uint2(0u, 0u);

        const uint32_t ab = (blk << 4u) + (sb << 2u);
        const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];

        const float d0 = __uint_as_float(si_shfl32_u32(h0.x, static_cast<int>(grp0)));
        const uint32_t sp0 = si_shfl32_u32(h0.y, static_cast<int>(grp0));
        const float sc0 = d0 * si_nvfp4_e4m3_pos_f32((sp0 >> (sb * 8u)) & 0xFFu);
        acc0 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, w0.x) + si_nvfp4_dot8_f4_fast(x2, x3, w0.y), sc0, acc0);

        if (has1) {
            const float d1 = __uint_as_float(si_shfl32_u32(h1.x, static_cast<int>(grp0)));
            const uint32_t sp1 = si_shfl32_u32(h1.y, static_cast<int>(grp0));
            const float sc1 = d1 * si_nvfp4_e4m3_pos_f32((sp1 >> (sb * 8u)) & 0xFFu);
            acc1 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, w1.x) + si_nvfp4_dot8_f4_fast(x2, x3, w1.y), sc1, acc1);
        }
    }
    const float s0 = subwarp32_sum(acc0);
    const float s1 = has1 ? subwarp32_sum(acc1) : 0.0f;
    if (lane == 0u) {
        float v0 = alpha * s0;
        C[col0] = (beta == 0.0f) ? v0 : fmaf(beta, C[col0], v0);
        if (has1) {
            float v1 = alpha * s1;
            C[col0 + 1u] = (beta == 0.0f) ? v1 : fmaf(beta, C[col0 + 1u], v1);
        }
    }
}

// High-bandwidth multi-row NVFP4 GEMV (M = 2..8): reads & unpacks weights B ONCE across all M tokens!
template <uint32_t SPEC_M>
__global__ void __launch_bounds__(128)
k_gemv_nvfp4_mrow_2r(const float* __restrict__ A, const uint8_t* __restrict__ B,
                     float* __restrict__ C, uint32_t N, uint32_t K,
                     float alpha, float beta, uint32_t ldc) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u < N);

    const uint32_t nb64   = K >> 6u;
    const uint32_t k4     = K >> 2u;
    const uint32_t row_v2 = nb64 * 5u;
    const uint32_t base0  = col0 * row_v2;
    const uint32_t base1  = has1 ? (base0 + row_v2) : base0;
    const auto* A4 = reinterpret_cast<const float4*>(A);
    const auto* B2 = reinterpret_cast<const uint2*>(B);

    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    float acc0[SPEC_M];
    float acc1[SPEC_M];
    #pragma unroll
    for (uint32_t m = 0u; m < SPEC_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    auto unpack4_f4 = [](uint32_t b16, float sc) -> float4 {
        return make_float4(
            si_nvfp4_e2m1_x2_f32( b16         & 0x0Fu) * sc,
            si_nvfp4_e2m1_x2_f32((b16 >>  4u) & 0x0Fu) * sc,
            si_nvfp4_e2m1_x2_f32((b16 >>  8u) & 0x0Fu) * sc,
            si_nvfp4_e2m1_x2_f32((b16 >> 12u) & 0x0Fu) * sc);
    };
    auto dot_f4 = [](float4 a, float4 b, float c) -> float {
        return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, c))));
    };

    for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
        const uint32_t b0 = base0 + blk * 5u;
        const uint32_t b1 = base1 + blk * 5u;
        const uint2 h0 = (sb == 0u) ? B2[b0] : make_uint2(0u, 0u);
        const uint2 h1 = (has1 && sb == 0u) ? B2[b1] : make_uint2(0u, 0u);
        const uint2 w0 = B2[b0 + 1u + sb];
        const uint2 w1 = has1 ? B2[b1 + 1u + sb] : make_uint2(0u, 0u);

        const float d0 = __uint_as_float(si_shfl32_u32(h0.x, static_cast<int>(grp0)));
        const uint32_t sp0 = si_shfl32_u32(h0.y, static_cast<int>(grp0));
        const float sc0 = 0.5f * d0 * si_nvfp4_e4m3_pos_f32((sp0 >> (sb * 8u)) & 0xFFu);

        float sc1 = 0.0f;
        if (has1) {
            const float d1 = __uint_as_float(si_shfl32_u32(h1.x, static_cast<int>(grp0)));
            const uint32_t sp1 = si_shfl32_u32(h1.y, static_cast<int>(grp0));
            sc1 = 0.5f * d1 * si_nvfp4_e4m3_pos_f32((sp1 >> (sb * 8u)) & 0xFFu);
        }

        // Unpack all 16 weights ONCE per column before looping over M tokens!
        const float4 a0 = unpack4_f4(w0.x & 0xFFFFu, sc0), a1 = unpack4_f4(w0.x >> 16u, sc0);
        const float4 a2 = unpack4_f4(w0.y & 0xFFFFu, sc0), a3 = unpack4_f4(w0.y >> 16u, sc0);
        const float4 c0 = unpack4_f4(w1.x & 0xFFFFu, sc1), c1 = unpack4_f4(w1.x >> 16u, sc1);
        const float4 c2 = unpack4_f4(w1.y & 0xFFFFu, sc1), c3 = unpack4_f4(w1.y >> 16u, sc1);

        const uint32_t a_off = (blk << 4u) + (sb << 2u);
        #pragma unroll
        for (uint32_t m = 0u; m < SPEC_M; ++m) {
            const uint32_t ab = m * k4 + a_off;
            const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];
            acc0[m] = dot_f4(x3, a3, dot_f4(x2, a2, dot_f4(x1, a1, dot_f4(x0, a0, acc0[m]))));
            if (has1) {
                acc1[m] = dot_f4(x3, c3, dot_f4(x2, c2, dot_f4(x1, c1, dot_f4(x0, c0, acc1[m]))));
            }
        }
    }
    const uint32_t stride_c = (ldc > 0u) ? ldc : N;
    #pragma unroll
    for (uint32_t m = 0u; m < SPEC_M; ++m) {
        const float s0 = subwarp32_sum(acc0[m]);
        const float s1 = has1 ? subwarp32_sum(acc1[m]) : 0.0f;
        if (lane == 0u) {
            const uint32_t idx0 = m * stride_c + col0;
            const float v0 = alpha * s0;
            C[idx0] = (beta == 0.0f) ? v0 : fmaf(beta, C[idx0], v0);
            if (has1) {
                const float v1 = alpha * s1;
                C[idx0 + 1u] = (beta == 0.0f) ? v1 : fmaf(beta, C[idx0 + 1u], v1);
            }
        }
    }
}

#if defined(__HIPCC__)
// RDNA3 Wave32 A16 + v_perm_b32 + hardware v_dot2_f32_f16 multi-row NVFP4 GEMV (M = 2..8):
// - Half A memory bandwidth (cached FP16 A16 uint4 loads), half VGPRs (v2hf weights unpacked once),
//   8x hardware v_dot2_f32_f16 per 16 elems with full FP32 scaling & accumulation (zero FP16 overflow!).
template <uint32_t SPEC_M>
__global__ void __launch_bounds__(128)
k_gemv_nvfp4_mrow_a16_2r(const uint4* __restrict__ A16, const uint8_t* __restrict__ B,
                         float* __restrict__ C, uint32_t N, uint32_t K,
                         float alpha, float beta, uint32_t ldc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u < N);

    const uint32_t nb64   = K >> 6u;
    const uint32_t k8     = K >> 3u;
    const uint32_t row_v2 = nb64 * 5u;
    const uint32_t base0  = col0 * row_v2;
    const uint32_t base1  = has1 ? (base0 + row_v2) : base0;
    const auto* B2 = reinterpret_cast<const uint2*>(B);

    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    float acc0[SPEC_M];
    float acc1[SPEC_M];
    #pragma unroll
    for (uint32_t m = 0u; m < SPEC_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    auto u2h = [](uint32_t u) -> v2hf { union { uint32_t i; v2hf h; } c; c.i = u; return c.h; };

    for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
        const uint32_t b0 = base0 + blk * 5u;
        const uint32_t b1 = base1 + blk * 5u;
        const uint2 h0 = (sb == 0u) ? B2[b0] : make_uint2(0u, 0u);
        const uint2 h1 = (has1 && sb == 0u) ? B2[b1] : make_uint2(0u, 0u);
        const uint2 w0 = B2[b0 + 1u + sb];
        const uint2 w1 = has1 ? B2[b1 + 1u + sb] : make_uint2(0u, 0u);

        const float d0 = __uint_as_float(si_shfl32_u32(h0.x, static_cast<int>(grp0)));
        const uint32_t sp0 = si_shfl32_u32(h0.y, static_cast<int>(grp0));
        const float sc0 = d0 * si_nvfp4_e4m3_pos_f32((sp0 >> (sb * 8u)) & 0xFFu);

        float sc1 = 0.0f;
        if (has1) {
            const float d1 = __uint_as_float(si_shfl32_u32(h1.x, static_cast<int>(grp0)));
            const uint32_t sp1 = si_shfl32_u32(h1.y, static_cast<int>(grp0));
            sc1 = d1 * si_nvfp4_e4m3_pos_f32((sp1 >> (sb * 8u)) & 0xFFu);
        }

        uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
        si_nvfp4_w8_to_h2u32x4(w0.x, p0, p1, p2, p3);
        si_nvfp4_w8_to_h2u32x4(w0.y, p4, p5, p6, p7);
        const v2hf a0 = u2h(p0), a1 = u2h(p1), a2 = u2h(p2), a3 = u2h(p3);
        const v2hf a4 = u2h(p4), a5 = u2h(p5), a6 = u2h(p6), a7 = u2h(p7);

        v2hf c0, c1, c2, c3, c4, c5, c6, c7;
        if (has1) {
            uint32_t q0, q1, q2, q3, q4, q5, q6, q7;
            si_nvfp4_w8_to_h2u32x4(w1.x, q0, q1, q2, q3);
            si_nvfp4_w8_to_h2u32x4(w1.y, q4, q5, q6, q7);
            c0 = u2h(q0); c1 = u2h(q1); c2 = u2h(q2); c3 = u2h(q3);
            c4 = u2h(q4); c5 = u2h(q5); c6 = u2h(q6); c7 = u2h(q7);
        }

        const uint32_t a_off = (blk << 3u) + (sb << 1u);
        #pragma unroll
        for (uint32_t m = 0u; m < SPEC_M; ++m) {
            const uint32_t ab = m * k8 + a_off;
            const uint4 xv0 = A16[ab + 0u];
            const uint4 xv1 = A16[ab + 1u];
            const v2hf x0 = u2h(xv0.x), x1 = u2h(xv0.y), x2 = u2h(xv0.z), x3 = u2h(xv0.w);
            const v2hf x4 = u2h(xv1.x), x5 = u2h(xv1.y), x6 = u2h(xv1.z), x7 = u2h(xv1.w);
            float s0 = __builtin_amdgcn_fdot2(x0, a0, 0.0f, false);
            s0 = __builtin_amdgcn_fdot2(x1, a1, s0, false);
            s0 = __builtin_amdgcn_fdot2(x2, a2, s0, false);
            s0 = __builtin_amdgcn_fdot2(x3, a3, s0, false);
            s0 = __builtin_amdgcn_fdot2(x4, a4, s0, false);
            s0 = __builtin_amdgcn_fdot2(x5, a5, s0, false);
            s0 = __builtin_amdgcn_fdot2(x6, a6, s0, false);
            s0 = __builtin_amdgcn_fdot2(x7, a7, s0, false);
            acc0[m] = fmaf(s0, sc0, acc0[m]);
            if (has1) {
                float s1 = __builtin_amdgcn_fdot2(x0, c0, 0.0f, false);
                s1 = __builtin_amdgcn_fdot2(x1, c1, s1, false);
                s1 = __builtin_amdgcn_fdot2(x2, c2, s1, false);
                s1 = __builtin_amdgcn_fdot2(x3, c3, s1, false);
                s1 = __builtin_amdgcn_fdot2(x4, c4, s1, false);
                s1 = __builtin_amdgcn_fdot2(x5, c5, s1, false);
                s1 = __builtin_amdgcn_fdot2(x6, c6, s1, false);
                s1 = __builtin_amdgcn_fdot2(x7, c7, s1, false);
                acc1[m] = fmaf(s1, sc1, acc1[m]);
            }
        }
    }
    const uint32_t stride_c = (ldc > 0u) ? ldc : N;
    #pragma unroll
    for (uint32_t m = 0u; m < SPEC_M; ++m) {
        const float s0 = subwarp32_sum(acc0[m]);
        const float s1 = has1 ? subwarp32_sum(acc1[m]) : 0.0f;
        if (lane == 0u) {
            const uint32_t idx0 = m * stride_c + col0;
            const float v0 = alpha * s0;
            C[idx0] = (beta == 0.0f) ? v0 : fmaf(beta, C[idx0], v0);
            if (has1) {
                const float v1 = alpha * s1;
                C[idx0 + 1u] = (beta == 0.0f) ? v1 : fmaf(beta, C[idx0 + 1u], v1);
            }
        }
    }
#endif
}
#endif

__global__ void __launch_bounds__(128)
k_gemv_nvfp4_multi(const float* __restrict__ A, const uint8_t* __restrict__ B,
                   float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                   float alpha, float beta, uint32_t ldc) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    const uint32_t m_row = blockIdx.y;
    if (n_col >= N || m_row >= M) return;

    const uint32_t nb64      = K >> 6u;
    const uint32_t row_words = nb64 * 10u;
    const uint32_t base      = n_col * row_words;
    const auto* A4 = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m_row) * K);
    const auto* Bw = reinterpret_cast<const uint32_t*>(B);

    const uint32_t sb = lane & 3u;
    float acc = 0.0f;
    for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
        const uint32_t ab = (blk << 4u) + (sb << 2u);
        acc += si_nvfp4_sb16_f4(Bw, base + blk * 10u, sb, A4[ab + 0u], A4[ab + 1u], A4[ab + 2u], A4[ab + 3u]);
    }
    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        const uint32_t out_stride = (ldc > 0u) ? ldc : N;
        const std::size_t idx = static_cast<std::size_t>(m_row) * out_stride + n_col;
        const float v = alpha * sum;
        C[idx] = (beta == 0.0f) ? v : fmaf(beta, C[idx], v);
    }
}

__global__ void __launch_bounds__(128)
k_fused_gate_up_silu_nvfp4_m1(const float* __restrict__ A,
                              const uint8_t* __restrict__ Wg,
                              const uint8_t* __restrict__ Wu,
                              float* __restrict__ Act,
                              uint32_t FF, uint32_t H, uint32_t gelu) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col  = blockIdx.x * 4u + warp;
    if (col >= FF) return;

    const uint32_t nb64   = H >> 6u;
    const uint32_t row_v2 = nb64 * 5u;
    const uint32_t base   = col * row_v2;
    const auto* A4  = reinterpret_cast<const float4*>(A);
    const auto* Bg2 = reinterpret_cast<const uint2*>(Wg);
    const auto* Bu2 = reinterpret_cast<const uint2*>(Wu);

    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    float ag = 0.0f, au = 0.0f;
    for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
        const uint32_t b = base + blk * 5u;
        const uint2 hg = (sb == 0u) ? Bg2[b] : make_uint2(0u, 0u);
        const uint2 hu = (sb == 0u) ? Bu2[b] : make_uint2(0u, 0u);
        const uint2 wg = Bg2[b + 1u + sb];
        const uint2 wu = Bu2[b + 1u + sb];
        const uint32_t ab = (blk << 4u) + (sb << 2u);
        const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];
        const float dg = __uint_as_float(si_shfl32_u32(hg.x, static_cast<int>(grp0)));
        const uint32_t spg = si_shfl32_u32(hg.y, static_cast<int>(grp0));
        const float scg = dg * si_nvfp4_e4m3_pos_f32((spg >> (sb * 8u)) & 0xFFu);
        ag = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wg.x) + si_nvfp4_dot8_f4_fast(x2, x3, wg.y), scg, ag);
        const float du = __uint_as_float(si_shfl32_u32(hu.x, static_cast<int>(grp0)));
        const uint32_t spu = si_shfl32_u32(hu.y, static_cast<int>(grp0));
        const float scu = du * si_nvfp4_e4m3_pos_f32((spu >> (sb * 8u)) & 0xFFu);
        au = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wu.x) + si_nvfp4_dot8_f4_fast(x2, x3, wu.y), scu, au);
    }
    const float g = subwarp32_sum(ag);
    const float u = subwarp32_sum(au);
    if (lane == 0u) {
        const float act_g = gelu
            ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
            : (g / (1.0f + expf(-g)));
        Act[col] = act_g * u;
    }
}


__global__ void __launch_bounds__(128)
k_fused_qkv_nvfp4_m1(const float* __restrict__ A,
                     const uint8_t* __restrict__ Wq,
                     const uint8_t* __restrict__ Wk,
                     const uint8_t* __restrict__ Wv,
                     float* __restrict__ Q, float* __restrict__ K_out, float* __restrict__ V,
                     uint32_t Q_dim, uint32_t KV_dim, uint32_t H) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t total_out = Q_dim + 2u * KV_dim;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= total_out) return;

    const bool is_q = (col0 < Q_dim);
    const bool is_k = (!is_q && col0 < Q_dim + KV_dim);
    const uint32_t local_col = is_q ? col0 : (is_k ? (col0 - Q_dim) : (col0 - Q_dim - KV_dim));
    const uint32_t seg_dim   = is_q ? Q_dim : KV_dim;
    const bool has1          = (local_col + 1u < seg_dim);
    const auto* B2 = reinterpret_cast<const uint2*>(is_q ? Wq : (is_k ? Wk : Wv));
    float* Out     = is_q ? Q : (is_k ? K_out : V);

    const uint32_t nb64   = H >> 6u;
    const uint32_t row_v2 = nb64 * 5u;
    const uint32_t base0  = local_col * row_v2;
    const uint32_t base1  = has1 ? (base0 + row_v2) : base0;
    const auto* A4 = reinterpret_cast<const float4*>(A);

    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
        const uint32_t b0 = base0 + blk * 5u;
        const uint32_t b1 = base1 + blk * 5u;
        const uint2 h0 = (sb == 0u) ? B2[b0] : make_uint2(0u, 0u);
        const uint2 h1 = (has1 && sb == 0u) ? B2[b1] : make_uint2(0u, 0u);
        const uint2 w0 = B2[b0 + 1u + sb];
        const uint2 w1 = has1 ? B2[b1 + 1u + sb] : make_uint2(0u, 0u);
        const uint32_t ab = (blk << 4u) + (sb << 2u);
        const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];
        const float d0 = __uint_as_float(si_shfl32_u32(h0.x, static_cast<int>(grp0)));
        const uint32_t sp0 = si_shfl32_u32(h0.y, static_cast<int>(grp0));
        const float sc0 = d0 * si_nvfp4_e4m3_pos_f32((sp0 >> (sb * 8u)) & 0xFFu);
        acc0 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, w0.x) + si_nvfp4_dot8_f4_fast(x2, x3, w0.y), sc0, acc0);
        if (has1) {
            const float d1 = __uint_as_float(si_shfl32_u32(h1.x, static_cast<int>(grp0)));
            const uint32_t sp1 = si_shfl32_u32(h1.y, static_cast<int>(grp0));
            const float sc1 = d1 * si_nvfp4_e4m3_pos_f32((sp1 >> (sb * 8u)) & 0xFFu);
            acc1 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, w1.x) + si_nvfp4_dot8_f4_fast(x2, x3, w1.y), sc1, acc1);
        }
    }
    const float s0 = subwarp32_sum(acc0);
    const float s1 = has1 ? subwarp32_sum(acc1) : 0.0f;
    if (lane == 0u) {
        Out[local_col] = s0;
        if (has1) Out[local_col + 1u] = s1;
    }
}


// ============================================================================
// 1b-nvfp4-planar. Compact Blackwell Native Planar+Swizzled NVFP4 (36 B / 64 elems!)
//   - qs: [N, K/2] contiguous E2M1 nibbles (uint2 = 16 elems, 100% coalesced 128B cache lines!)
//   - sf: [ceil(N/128), K/64, 128] cuBLASLt 128x4 swizzled UE4M3 scales (1 uint32 = 4x micro-scales!)
//   - scalar scale2 folded into alpha at epilogue (zero redundant per-64-elem FP32 d reads!)
//   - Uses native Blackwell sm_120a cvt.rn.f16x2.e2m1x2 hardware FP4 decode when available!
// ============================================================================
__device__ __forceinline__ float si_nvfp4_dot8_f4_hw(float4 x0, float4 x1, uint32_t w) {
#if defined(__CUDACC__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    uint32_t h0, h1, h2, h3;
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.u8.u32 b0, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "bfe.u32 %1, %4, 8, 8;\n\t"
        "cvt.u8.u32 b1, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "bfe.u32 %2, %4, 16, 8;\n\t"
        "cvt.u8.u32 b2, %2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "bfe.u32 %3, %4, 24, 8;\n\t"
        "cvt.u8.u32 b3, %3;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=&r"(h0), "=&r"(h1), "=&r"(h2), "=r"(h3)
        : "r"(w));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    return fmaf(x0.x, f0.x, fmaf(x0.y, f0.y,
           fmaf(x0.z, f1.x, fmaf(x0.w, f1.y,
           fmaf(x1.x, f2.x, fmaf(x1.y, f2.y,
           fmaf(x1.z, f3.x, x1.w * f3.y)))))));
#else
    return 0.5f * si_nvfp4_dot8_x2_f4(x0, x1, w);
#endif
}

__device__ __forceinline__ float4 si_nvfp4_unpack4_f4_hw(uint32_t b16, float sc) {
#if defined(__CUDACC__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    uint32_t h0, h1;
    asm("{\n\t.reg .b8 b0, b1;\n\t"
        "cvt.u8.u32 b0, %2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "bfe.u32 %1, %2, 8, 8;\n\t"
        "cvt.u8.u32 b1, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "}"
        : "=&r"(h0), "=r"(h1)
        : "r"(b16));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    return make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
#else
    const float hsc = 0.5f * sc;
    return make_float4(
        si_nvfp4_e2m1_x2_f32( b16         & 0x0Fu) * hsc,
        si_nvfp4_e2m1_x2_f32((b16 >>  4u) & 0x0Fu) * hsc,
        si_nvfp4_e2m1_x2_f32((b16 >>  8u) & 0x0Fu) * hsc,
        si_nvfp4_e2m1_x2_f32((b16 >> 12u) & 0x0Fu) * hsc);
#endif
}

__device__ __forceinline__ uint32_t si_nvfp4_planar_sf_word(
    const uint32_t* __restrict__ sf32, uint32_t row, uint32_t blk, uint32_t nb64) {
    const uint32_t r_tile   = row >> 7u;
    const uint32_t r_loc    = row & 127u;
    const uint32_t row_grp  = r_loc & 31u;
    const uint32_t row_quad = r_loc >> 5u;
    return sf32[(static_cast<std::size_t>(r_tile) * nb64 + blk) * 128u + row_grp * 4u + row_quad];
}

__global__ void __launch_bounds__(128)
k_gemv_nvfp4_planar_m1_2r(const float* __restrict__ A,
                          const uint2* __restrict__ Qs,
                          const uint32_t* __restrict__ Sf,
                          float* __restrict__ C,
                          uint32_t N, uint32_t K, float alpha_s2, float beta) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u < N);

    // 64-bit uint2 loads: 4 lanes per 64-elem superblock (16 elems/lane, 256B contiguous/warp, high occupancy!)
    const uint32_t nb64 = K >> 6u;
    const std::size_t row_v2 = static_cast<std::size_t>(K >> 4u);
    const std::size_t base0  = static_cast<std::size_t>(col0) * row_v2;
    const std::size_t base1  = has1 ? (base0 + row_v2) : base0;
    const auto* A4 = reinterpret_cast<const float4*>(A);

    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    const uint32_t nb64_8 = nb64 & ~7u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t blk = lane >> 2u; blk < nb64_8; blk += 8u) {
        const uint32_t q_off = (blk << 2u) + sb;
        const uint2 w0 = Qs[base0 + q_off];
        const uint2 w1 = has1 ? Qs[base1 + q_off] : make_uint2(0u, 0u);
        const uint32_t s0_raw = (sb == 0u) ? si_nvfp4_planar_sf_word(Sf, col0, blk, nb64) : 0u;
        const uint32_t s1_raw = (has1 && sb == 0u) ? si_nvfp4_planar_sf_word(Sf, col0 + 1u, blk, nb64) : 0u;

        const uint32_t ab = (blk << 4u) + (sb << 2u);
        const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];

        const uint32_t sp0 = si_shfl32_u32(s0_raw, static_cast<int>(grp0));
        const float sc0 = si_nvfp4_e4m3_pos_f32((sp0 >> (sb * 8u)) & 0xFFu);
        acc0 = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, w0.x) + si_nvfp4_dot8_f4_hw(x2, x3, w0.y), sc0, acc0);

        if (has1) {
            const uint32_t sp1 = si_shfl32_u32(s1_raw, static_cast<int>(grp0));
            const float sc1 = si_nvfp4_e4m3_pos_f32((sp1 >> (sb * 8u)) & 0xFFu);
            acc1 = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, w1.x) + si_nvfp4_dot8_f4_hw(x2, x3, w1.y), sc1, acc1);
        }
    }
    if (nb64_8 < nb64) {
        const uint32_t blk = nb64_8 + (lane >> 2u);
        const bool act = (blk < nb64);
        const uint32_t s0_raw = (act && sb == 0u) ? si_nvfp4_planar_sf_word(Sf, col0, blk, nb64) : 0u;
        const uint32_t s1_raw = (act && has1 && sb == 0u) ? si_nvfp4_planar_sf_word(Sf, col0 + 1u, blk, nb64) : 0u;
        const uint32_t sp0 = si_shfl32_u32(s0_raw, static_cast<int>(grp0));
        const uint32_t sp1 = has1 ? si_shfl32_u32(s1_raw, static_cast<int>(grp0)) : 0u;
        if (act) {
            const uint32_t q_off = (blk << 2u) + sb;
            const uint2 w0 = Qs[base0 + q_off];
            const uint32_t ab = (blk << 4u) + (sb << 2u);
            const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];
            const float sc0 = si_nvfp4_e4m3_pos_f32((sp0 >> (sb * 8u)) & 0xFFu);
            acc0 = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, w0.x) + si_nvfp4_dot8_f4_hw(x2, x3, w0.y), sc0, acc0);
            if (has1) {
                const uint2 w1 = Qs[base1 + q_off];
                const float sc1 = si_nvfp4_e4m3_pos_f32((sp1 >> (sb * 8u)) & 0xFFu);
                acc1 = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, w1.x) + si_nvfp4_dot8_f4_hw(x2, x3, w1.y), sc1, acc1);
            }
        }
    }
    const float s0 = subwarp32_sum(acc0);
    const float s1 = has1 ? subwarp32_sum(acc1) : 0.0f;
    if (lane == 0u) {
        const float v0 = alpha_s2 * s0;
        C[col0] = (beta == 0.0f) ? v0 : fmaf(beta, C[col0], v0);
        if (has1) {
            const float v1 = alpha_s2 * s1;
            C[col0 + 1u] = (beta == 0.0f) ? v1 : fmaf(beta, C[col0 + 1u], v1);
        }
    }
}

__global__ void __launch_bounds__(128)
k_gemv_nvfp4_planar_m1_1r(const float* __restrict__ A,
                          const uint2* __restrict__ Qs,
                          const uint32_t* __restrict__ Sf,
                          float* __restrict__ C,
                          uint32_t N, uint32_t K, float alpha_s2, float beta) {
    const uint32_t col = blockIdx.x;
    if (col >= N) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;

    const uint32_t nb64 = K >> 6u;
    const std::size_t base = static_cast<std::size_t>(col) * (K >> 4u);
    const auto* A4 = reinterpret_cast<const float4*>(A);

    float acc = 0.0f;
    for (uint32_t blk = tid >> 2u; blk < nb64; blk += 32u) {
        const uint2 w = Qs[base + (blk << 2u) + sb];
        const uint32_t s_raw = (sb == 0u) ? si_nvfp4_planar_sf_word(Sf, col, blk, nb64) : 0u;
        const uint32_t ab = (blk << 4u) + (sb << 2u);
        const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];
        const uint32_t sp = si_shfl32_u32(s_raw, static_cast<int>(grp0));
        const float sc = si_nvfp4_e4m3_pos_f32((sp >> (sb * 8u)) & 0xFFu);
        acc = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, w.x) + si_nvfp4_dot8_f4_hw(x2, x3, w.y), sc, acc);
    }
    const float ws = subwarp32_sum(acc);
    __shared__ float s_w[4];
    if (lane == 0u) s_w[warp] = ws;
    __syncthreads();
    if (tid == 0u) {
        const float v = alpha_s2 * (s_w[0] + s_w[1] + s_w[2] + s_w[3]);
        C[col] = (beta == 0.0f) ? v : fmaf(beta, C[col], v);
    }
}

template <uint32_t SPEC_M>
__global__ void __launch_bounds__(128)
k_gemv_nvfp4_planar_mb(const float* __restrict__ A,
                       const uint2* __restrict__ Qs,
                       const uint32_t* __restrict__ Sf,
                       float* __restrict__ C,
                       uint32_t N, uint32_t K, float alpha_s2, float beta) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u < N);

    const uint32_t nb64 = K >> 6u;
    const uint32_t k4   = K >> 2u;
    const std::size_t row_v2 = static_cast<std::size_t>(K >> 4u);
    const std::size_t base0  = static_cast<std::size_t>(col0) * row_v2;
    const std::size_t base1  = has1 ? (base0 + row_v2) : base0;
    const auto* A4 = reinterpret_cast<const float4*>(A);

    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    float acc0[SPEC_M], acc1[SPEC_M];
    #pragma unroll
    for (uint32_t m = 0u; m < SPEC_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    auto dot_f4 = [](float4 a, float4 b, float c) -> float {
        return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, c))));
    };

    for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
        const uint32_t q_off = (blk << 2u) + sb;
        const uint2 w0 = Qs[base0 + q_off];
        const uint2 w1 = has1 ? Qs[base1 + q_off] : make_uint2(0u, 0u);
        const uint32_t s0_raw = (sb == 0u) ? si_nvfp4_planar_sf_word(Sf, col0, blk, nb64) : 0u;
        const uint32_t s1_raw = (has1 && sb == 0u) ? si_nvfp4_planar_sf_word(Sf, col0 + 1u, blk, nb64) : 0u;
        const uint32_t sp0 = si_shfl32_u32(s0_raw, static_cast<int>(grp0));
        const float sc0 = si_nvfp4_e4m3_pos_f32((sp0 >> (sb * 8u)) & 0xFFu);
        float sc1 = 0.0f;
        if (has1) {
            const uint32_t sp1 = si_shfl32_u32(s1_raw, static_cast<int>(grp0));
            sc1 = si_nvfp4_e4m3_pos_f32((sp1 >> (sb * 8u)) & 0xFFu);
        }
        const float4 a0 = si_nvfp4_unpack4_f4_hw(w0.x & 0xFFFFu, sc0);
        const float4 a1 = si_nvfp4_unpack4_f4_hw(w0.x >> 16u, sc0);
        const float4 a2 = si_nvfp4_unpack4_f4_hw(w0.y & 0xFFFFu, sc0);
        const float4 a3 = si_nvfp4_unpack4_f4_hw(w0.y >> 16u, sc0);
        float4 c0{}, c1{}, c2{}, c3{};
        if (has1) {
            c0 = si_nvfp4_unpack4_f4_hw(w1.x & 0xFFFFu, sc1);
            c1 = si_nvfp4_unpack4_f4_hw(w1.x >> 16u, sc1);
            c2 = si_nvfp4_unpack4_f4_hw(w1.y & 0xFFFFu, sc1);
            c3 = si_nvfp4_unpack4_f4_hw(w1.y >> 16u, sc1);
        }
        const uint32_t a_off = (blk << 4u) + (sb << 2u);
        #pragma unroll
        for (uint32_t m = 0u; m < SPEC_M; ++m) {
            const uint32_t ab = m * k4 + a_off;
            const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];
            acc0[m] = dot_f4(x3, a3, dot_f4(x2, a2, dot_f4(x1, a1, dot_f4(x0, a0, acc0[m]))));
            if (has1) {
                acc1[m] = dot_f4(x3, c3, dot_f4(x2, c2, dot_f4(x1, c1, dot_f4(x0, c0, acc1[m]))));
            }
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < SPEC_M; ++m) {
        const float s0 = subwarp32_sum(acc0[m]);
        const float s1 = has1 ? subwarp32_sum(acc1[m]) : 0.0f;
        if (lane == 0u) {
            const std::size_t idx0 = static_cast<std::size_t>(m) * N + col0;
            const float v0 = alpha_s2 * s0;
            C[idx0] = (beta == 0.0f) ? v0 : fmaf(beta, C[idx0], v0);
            if (has1) {
                const float v1 = alpha_s2 * s1;
                C[idx0 + 1u] = (beta == 0.0f) ? v1 : fmaf(beta, C[idx0 + 1u], v1);
            }
        }
    }
}

__global__ void __launch_bounds__(128)
k_gemv_nvfp4_planar_multi_m(const float* __restrict__ A,
                            const uint2* __restrict__ Qs,
                            const uint32_t* __restrict__ Sf,
                            float* __restrict__ C,
                            uint32_t M, uint32_t N, uint32_t K, float alpha_s2, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    const uint32_t m_row = blockIdx.y;
    if (n_col >= N || m_row >= M) return;

    const uint32_t nb64 = K >> 6u;
    const std::size_t base = static_cast<std::size_t>(n_col) * (K >> 4u);
    const auto* A4 = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m_row) * K);

    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    float acc = 0.0f;
    for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
        const uint2 w = Qs[base + (blk << 2u) + sb];
        const uint32_t s_raw = (sb == 0u) ? si_nvfp4_planar_sf_word(Sf, n_col, blk, nb64) : 0u;
        const uint32_t ab = (blk << 4u) + (sb << 2u);
        const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];
        const uint32_t sp = si_shfl32_u32(s_raw, static_cast<int>(grp0));
        const float sc = si_nvfp4_e4m3_pos_f32((sp >> (sb * 8u)) & 0xFFu);
        acc = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, w.x) + si_nvfp4_dot8_f4_hw(x2, x3, w.y), sc, acc);
    }
    const float s = subwarp32_sum(acc);
    if (lane == 0u) {
        const std::size_t idx = static_cast<std::size_t>(m_row) * N + n_col;
        const float v = alpha_s2 * s;
        C[idx] = (beta == 0.0f) ? v : fmaf(beta, C[idx], v);
    }
}

template <uint32_t SPEC_M>
__global__ void __launch_bounds__(128)
k_fused_gate_up_silu_nvfp4_planar(const float* __restrict__ A,
                                  const uint2* __restrict__ QsG, const uint32_t* __restrict__ SfG, float s2_g,
                                  const uint2* __restrict__ QsU, const uint32_t* __restrict__ SfU, float s2_u,
                                  float* __restrict__ Act,
                                  uint32_t FF, uint32_t H, uint32_t gelu) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col  = blockIdx.x * 4u + warp;
    if (col >= FF) return;

    const uint32_t nb64 = H >> 6u;
    const uint32_t h4   = H >> 2u;
    const std::size_t base = static_cast<std::size_t>(col) * (H >> 4u);
    const auto* A4 = reinterpret_cast<const float4*>(A);
    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;

    if constexpr (SPEC_M == 1u) {
        float ag = 0.0f, au = 0.0f;
        const uint32_t nb64_8 = nb64 & ~7u;
        for (uint32_t blk = lane >> 2u; blk < nb64_8; blk += 8u) {
            const uint32_t q_off = (blk << 2u) + sb;
            const uint2 wg = QsG[base + q_off];
            const uint2 wu = QsU[base + q_off];
            const uint32_t sg_raw = (sb == 0u) ? si_nvfp4_planar_sf_word(SfG, col, blk, nb64) : 0u;
            const uint32_t su_raw = (sb == 0u) ? si_nvfp4_planar_sf_word(SfU, col, blk, nb64) : 0u;
            const uint32_t ab = (blk << 4u) + (sb << 2u);
            const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];
            const uint32_t spg = si_shfl32_u32(sg_raw, static_cast<int>(grp0));
            const uint32_t spu = si_shfl32_u32(su_raw, static_cast<int>(grp0));
            const float scg = si_nvfp4_e4m3_pos_f32((spg >> (sb * 8u)) & 0xFFu);
            const float scu = si_nvfp4_e4m3_pos_f32((spu >> (sb * 8u)) & 0xFFu);
            ag = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, wg.x) + si_nvfp4_dot8_f4_hw(x2, x3, wg.y), scg, ag);
            au = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, wu.x) + si_nvfp4_dot8_f4_hw(x2, x3, wu.y), scu, au);
        }
        if (nb64_8 < nb64) {
            const uint32_t blk = nb64_8 + (lane >> 2u);
            const bool act = (blk < nb64);
            const uint32_t sg_raw = (act && sb == 0u) ? si_nvfp4_planar_sf_word(SfG, col, blk, nb64) : 0u;
            const uint32_t su_raw = (act && sb == 0u) ? si_nvfp4_planar_sf_word(SfU, col, blk, nb64) : 0u;
            const uint32_t spg = si_shfl32_u32(sg_raw, static_cast<int>(grp0));
            const uint32_t spu = si_shfl32_u32(su_raw, static_cast<int>(grp0));
            if (act) {
                const uint32_t q_off = (blk << 2u) + sb;
                const uint2 wg = QsG[base + q_off];
                const uint2 wu = QsU[base + q_off];
                const uint32_t ab = (blk << 4u) + (sb << 2u);
                const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];
                const float scg = si_nvfp4_e4m3_pos_f32((spg >> (sb * 8u)) & 0xFFu);
                const float scu = si_nvfp4_e4m3_pos_f32((spu >> (sb * 8u)) & 0xFFu);
                ag = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, wg.x) + si_nvfp4_dot8_f4_hw(x2, x3, wg.y), scg, ag);
                au = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, wu.x) + si_nvfp4_dot8_f4_hw(x2, x3, wu.y), scu, au);
            }
        }
        const float g = s2_g * subwarp32_sum(ag);
        const float u = s2_u * subwarp32_sum(au);
        if (lane == 0u) {
            const float act_g = gelu
                ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                : (g / (1.0f + expf(-g)));
            Act[col] = act_g * u;
        }
    } else {
        float ag[SPEC_M], au[SPEC_M];
        #pragma unroll
        for (uint32_t m = 0u; m < SPEC_M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
        auto dot_f4 = [](float4 a, float4 b, float c) -> float {
            return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, c))));
        };
        for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
            const uint32_t q_off = (blk << 2u) + sb;
            const uint2 wg = QsG[base + q_off];
            const uint2 wu = QsU[base + q_off];
            const uint32_t sg_raw = (sb == 0u) ? si_nvfp4_planar_sf_word(SfG, col, blk, nb64) : 0u;
            const uint32_t su_raw = (sb == 0u) ? si_nvfp4_planar_sf_word(SfU, col, blk, nb64) : 0u;
            const uint32_t spg = si_shfl32_u32(sg_raw, static_cast<int>(grp0));
            const uint32_t spu = si_shfl32_u32(su_raw, static_cast<int>(grp0));
            const float scg = si_nvfp4_e4m3_pos_f32((spg >> (sb * 8u)) & 0xFFu);
            const float scu = si_nvfp4_e4m3_pos_f32((spu >> (sb * 8u)) & 0xFFu);
            const float4 g0 = si_nvfp4_unpack4_f4_hw(wg.x & 0xFFFFu, scg);
            const float4 g1 = si_nvfp4_unpack4_f4_hw(wg.x >> 16u, scg);
            const float4 g2 = si_nvfp4_unpack4_f4_hw(wg.y & 0xFFFFu, scg);
            const float4 g3 = si_nvfp4_unpack4_f4_hw(wg.y >> 16u, scg);
            const float4 u0 = si_nvfp4_unpack4_f4_hw(wu.x & 0xFFFFu, scu);
            const float4 u1 = si_nvfp4_unpack4_f4_hw(wu.x >> 16u, scu);
            const float4 u2 = si_nvfp4_unpack4_f4_hw(wu.y & 0xFFFFu, scu);
            const float4 u3 = si_nvfp4_unpack4_f4_hw(wu.y >> 16u, scu);
            const uint32_t a_off = (blk << 4u) + (sb << 2u);
            #pragma unroll
            for (uint32_t m = 0u; m < SPEC_M; ++m) {
                const uint32_t ab = m * h4 + a_off;
                const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];
                ag[m] = dot_f4(x3, g3, dot_f4(x2, g2, dot_f4(x1, g1, dot_f4(x0, g0, ag[m]))));
                au[m] = dot_f4(x3, u3, dot_f4(x2, u2, dot_f4(x1, u1, dot_f4(x0, u0, au[m]))));
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < SPEC_M; ++m) {
            const float g = s2_g * subwarp32_sum(ag[m]);
            const float u = s2_u * subwarp32_sum(au[m]);
            if (lane == 0u) {
                const float act_g = gelu
                    ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                    : (g / (1.0f + expf(-g)));
                Act[static_cast<std::size_t>(m) * FF + col] = act_g * u;
            }
        }
    }
}


struct Nvfp4MultiDesc {
    static constexpr uint32_t kMaxOut = 4u;
    const uint2*    Qs[kMaxOut];
    const uint32_t* Sf[kMaxOut];
    float*          C[kMaxOut];
    uint32_t        prefix[kMaxOut + 1u];
    uint32_t        c_col_off[kMaxOut];
    uint32_t        c_stride[kMaxOut];
    float           alpha_s2[kMaxOut];
    float           beta[kMaxOut];
    uint32_t        count;
};

template <uint32_t SPEC_M>
__global__ void __launch_bounds__(128)
k_gemv_nvfp4_planar_multi_out(const float* __restrict__ A,
                              Nvfp4MultiDesc desc,
                              uint32_t K) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t total_N = desc.prefix[desc.count];
    const uint32_t gcol0 = (blockIdx.x * 4u + warp) * 2u;
    if (gcol0 >= total_N) return;

    uint32_t seg = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < Nvfp4MultiDesc::kMaxOut; ++i) {
        if (i < desc.count && gcol0 >= desc.prefix[i + 1u]) seg = i + 1u;
    }
    if (seg >= desc.count) return;
    const uint32_t seg_N = desc.prefix[seg + 1u] - desc.prefix[seg];
    const uint32_t col0  = gcol0 - desc.prefix[seg];
    const bool has1 = (col0 + 1u < seg_N);

    const uint2*    Qs = desc.Qs[seg];
    const uint32_t* Sf = desc.Sf[seg];
    float*          C  = desc.C[seg];
    const uint32_t  c_off = desc.c_col_off[seg];
    const uint32_t  c_str = desc.c_stride[seg];
    const float     alpha_s2 = desc.alpha_s2[seg];
    const float     beta     = desc.beta[seg];

    const uint32_t nb64 = K >> 6u;
    const uint32_t k4   = K >> 2u;
    const std::size_t row_v2 = static_cast<std::size_t>(K >> 4u);
    const std::size_t base0  = static_cast<std::size_t>(col0) * row_v2;
    const std::size_t base1  = has1 ? (base0 + row_v2) : base0;
    const auto* A4 = reinterpret_cast<const float4*>(A);

    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;

    if constexpr (SPEC_M == 1u) {
        float acc0 = 0.0f, acc1 = 0.0f;
        const uint32_t nb64_8 = nb64 & ~7u;
        for (uint32_t blk = lane >> 2u; blk < nb64_8; blk += 8u) {
            const uint32_t q_off = (blk << 2u) + sb;
            const uint2 w0 = Qs[base0 + q_off];
            const uint2 w1 = has1 ? Qs[base1 + q_off] : make_uint2(0u, 0u);
            const uint32_t s0_raw = (sb == 0u) ? si_nvfp4_planar_sf_word(Sf, col0, blk, nb64) : 0u;
            const uint32_t s1_raw = (has1 && sb == 0u) ? si_nvfp4_planar_sf_word(Sf, col0 + 1u, blk, nb64) : 0u;
            const uint32_t ab = (blk << 4u) + (sb << 2u);
            const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];
            const uint32_t sp0 = si_shfl32_u32(s0_raw, static_cast<int>(grp0));
            const float sc0 = si_nvfp4_e4m3_pos_f32((sp0 >> (sb * 8u)) & 0xFFu);
            acc0 = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, w0.x) + si_nvfp4_dot8_f4_hw(x2, x3, w0.y), sc0, acc0);
            if (has1) {
                const uint32_t sp1 = si_shfl32_u32(s1_raw, static_cast<int>(grp0));
                const float sc1 = si_nvfp4_e4m3_pos_f32((sp1 >> (sb * 8u)) & 0xFFu);
                acc1 = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, w1.x) + si_nvfp4_dot8_f4_hw(x2, x3, w1.y), sc1, acc1);
            }
        }
        if (nb64_8 < nb64) {
            const uint32_t blk = nb64_8 + (lane >> 2u);
            const bool act = (blk < nb64);
            const uint32_t s0_raw = (act && sb == 0u) ? si_nvfp4_planar_sf_word(Sf, col0, blk, nb64) : 0u;
            const uint32_t s1_raw = (act && has1 && sb == 0u) ? si_nvfp4_planar_sf_word(Sf, col0 + 1u, blk, nb64) : 0u;
            const uint32_t sp0 = si_shfl32_u32(s0_raw, static_cast<int>(grp0));
            const uint32_t sp1 = has1 ? si_shfl32_u32(s1_raw, static_cast<int>(grp0)) : 0u;
            if (act) {
                const uint32_t q_off = (blk << 2u) + sb;
                const uint2 w0 = Qs[base0 + q_off];
                const uint32_t ab = (blk << 4u) + (sb << 2u);
                const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];
                const float sc0 = si_nvfp4_e4m3_pos_f32((sp0 >> (sb * 8u)) & 0xFFu);
                acc0 = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, w0.x) + si_nvfp4_dot8_f4_hw(x2, x3, w0.y), sc0, acc0);
                if (has1) {
                    const uint2 w1 = Qs[base1 + q_off];
                    const float sc1 = si_nvfp4_e4m3_pos_f32((sp1 >> (sb * 8u)) & 0xFFu);
                    acc1 = fmaf(si_nvfp4_dot8_f4_hw(x0, x1, w1.x) + si_nvfp4_dot8_f4_hw(x2, x3, w1.y), sc1, acc1);
                }
            }
        }
        const float s0 = subwarp32_sum(acc0);
        const float s1 = has1 ? subwarp32_sum(acc1) : 0.0f;
        if (lane == 0u) {
            const float v0 = alpha_s2 * s0;
            C[c_off + col0] = (beta == 0.0f) ? v0 : fmaf(beta, C[c_off + col0], v0);
            if (has1) {
                const float v1 = alpha_s2 * s1;
                C[c_off + col0 + 1u] = (beta == 0.0f) ? v1 : fmaf(beta, C[c_off + col0 + 1u], v1);
            }
        }
    } else {
        float acc0[SPEC_M], acc1[SPEC_M];
        #pragma unroll
        for (uint32_t m = 0u; m < SPEC_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
        auto dot_f4 = [](float4 a, float4 b, float c) -> float {
            return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, c))));
        };
        for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
            const uint32_t q_off = (blk << 2u) + sb;
            const uint2 w0 = Qs[base0 + q_off];
            const uint2 w1 = has1 ? Qs[base1 + q_off] : make_uint2(0u, 0u);
            const uint32_t s0_raw = (sb == 0u) ? si_nvfp4_planar_sf_word(Sf, col0, blk, nb64) : 0u;
            const uint32_t s1_raw = (has1 && sb == 0u) ? si_nvfp4_planar_sf_word(Sf, col0 + 1u, blk, nb64) : 0u;
            const uint32_t sp0 = si_shfl32_u32(s0_raw, static_cast<int>(grp0));
            const float sc0 = si_nvfp4_e4m3_pos_f32((sp0 >> (sb * 8u)) & 0xFFu);
            float sc1 = 0.0f;
            if (has1) {
                const uint32_t sp1 = si_shfl32_u32(s1_raw, static_cast<int>(grp0));
                sc1 = si_nvfp4_e4m3_pos_f32((sp1 >> (sb * 8u)) & 0xFFu);
            }
            const float4 a0 = si_nvfp4_unpack4_f4_hw(w0.x & 0xFFFFu, sc0);
            const float4 a1 = si_nvfp4_unpack4_f4_hw(w0.x >> 16u, sc0);
            const float4 a2 = si_nvfp4_unpack4_f4_hw(w0.y & 0xFFFFu, sc0);
            const float4 a3 = si_nvfp4_unpack4_f4_hw(w0.y >> 16u, sc0);
            float4 c0{}, c1{}, c2{}, c3{};
            if (has1) {
                c0 = si_nvfp4_unpack4_f4_hw(w1.x & 0xFFFFu, sc1);
                c1 = si_nvfp4_unpack4_f4_hw(w1.x >> 16u, sc1);
                c2 = si_nvfp4_unpack4_f4_hw(w1.y & 0xFFFFu, sc1);
                c3 = si_nvfp4_unpack4_f4_hw(w1.y >> 16u, sc1);
            }
            const uint32_t a_off = (blk << 4u) + (sb << 2u);
            #pragma unroll
            for (uint32_t m = 0u; m < SPEC_M; ++m) {
                const uint32_t ab = m * k4 + a_off;
                const float4 x0 = A4[ab + 0u], x1 = A4[ab + 1u], x2 = A4[ab + 2u], x3 = A4[ab + 3u];
                acc0[m] = dot_f4(x3, a3, dot_f4(x2, a2, dot_f4(x1, a1, dot_f4(x0, a0, acc0[m]))));
                if (has1) {
                    acc1[m] = dot_f4(x3, c3, dot_f4(x2, c2, dot_f4(x1, c1, dot_f4(x0, c0, acc1[m]))));
                }
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < SPEC_M; ++m) {
            const float s0 = subwarp32_sum(acc0[m]);
            const float s1 = has1 ? subwarp32_sum(acc1[m]) : 0.0f;
            if (lane == 0u) {
                const std::size_t idx0 = static_cast<std::size_t>(m) * c_str + c_off + col0;
                const float v0 = alpha_s2 * s0;
                C[idx0] = (beta == 0.0f) ? v0 : fmaf(beta, C[idx0], v0);
                if (has1) {
                    const float v1 = alpha_s2 * s1;
                    C[idx0 + 1u] = (beta == 0.0f) ? v1 : fmaf(beta, C[idx0 + 1u], v1);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
k_dequant_nvfp4_to_f16(const uint8_t* __restrict__ src, half* __restrict__ dst, std::size_t n_blk64) {
    const std::size_t bid = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (bid >= n_blk64) return;
    const auto* bw = reinterpret_cast<const uint32_t*>(src) + bid * 10u;
    const float d_blk = __uint_as_float(bw[0]);
    const uint32_t sp = bw[1];
    half* out = dst + bid * 64u;
    #pragma unroll
    for (uint32_t sb = 0u; sb < 4u; ++sb) {
        const float sc = 0.5f * d_blk * si_nvfp4_e4m3_pos_f32((sp >> (sb * 8u)) & 0xFFu);
        const uint32_t w0 = bw[2u + (sb << 1u) + 0u];
        const uint32_t w1 = bw[2u + (sb << 1u) + 1u];
        half* o = out + sb * 16u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            o[j]      = __float2half(si_nvfp4_e2m1_x2_f32((w0 >> (j * 4u)) & 0x0Fu) * sc);
            o[8u + j] = __float2half(si_nvfp4_e2m1_x2_f32((w1 >> (j * 4u)) & 0x0Fu) * sc);
        }
    }
}

__global__ void __launch_bounds__(128)
k_fused_gate_up_silu_q4_k_m1(const float* __restrict__ A,
                             const uint8_t* __restrict__ Wg,
                             const uint8_t* __restrict__ Wu,
                             float* __restrict__ Act,
                             uint32_t FF, uint32_t H, uint32_t gelu) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col  = blockIdx.x * 4u + warp;
    if (col >= FF) return;

    const uint32_t n_units = H >> 5u;
    const uint32_t row_v4  = (H >> 8u) * 9u;
    const uint32_t base    = col * row_v4;
    const auto* A4  = reinterpret_cast<const float4*>(A);
    const auto* Bg4 = reinterpret_cast<const uint4*>(Wg);
    const auto* Bu4 = reinterpret_cast<const uint4*>(Wu);

    float ag = 0.0f, au = 0.0f;
    for (uint32_t unit = lane; unit < n_units; unit += 32u) {
        const uint32_t a4b = unit << 3u;
        const float4 x0 = A4[a4b + 0u], x1 = A4[a4b + 1u], x2 = A4[a4b + 2u], x3 = A4[a4b + 3u];
        const float4 x4 = A4[a4b + 4u], x5 = A4[a4b + 5u], x6 = A4[a4b + 6u], x7 = A4[a4b + 7u];
        const float4 xs = make_float4(x0.x + x1.x + x2.x + x3.x + x4.x + x5.x + x6.x + x7.x,
                                      x0.y + x1.y + x2.y + x3.y + x4.y + x5.y + x6.y + x7.y,
                                      x0.z + x1.z + x2.z + x3.z + x4.z + x5.z + x6.z + x7.z,
                                      x0.w + x1.w + x2.w + x3.w + x4.w + x5.w + x6.w + x7.w);
        const float sa = (xs.x + xs.y) + (xs.z + xs.w);
        ag += q4k_row_unit_f4(Bg4, A4, base, unit, x0, x1, x2, x3, x4, x5, x6, x7, sa);
        au += q4k_row_unit_f4(Bu4, A4, base, unit, x0, x1, x2, x3, x4, x5, x6, x7, sa);
    }
    const float g = subwarp32_sum(ag);
    const float u = subwarp32_sum(au);
    if (lane == 0u) {
        float act_g;
        if (gelu) {
            act_g = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)));
        } else {
            act_g = g / (1.0f + expf(-g));
        }
        Act[col] = act_g * u;
    }
}

__global__ void __launch_bounds__(128)
k_fused_gate_up_silu_q8_0_m1(const RadGgmlQ8_1* __restrict__ q8_a,
                             const uint8_t* __restrict__ Wg,
                             const uint8_t* __restrict__ Wu,
                             float* __restrict__ Act,
                             uint32_t FF, uint32_t H, std::size_t row_bytes, uint32_t gelu) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col  = blockIdx.x * 4u + warp;
    if (col >= FF) return;

    const uint32_t n_u  = H >> 5u;
    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;
    const uint8_t* rg = Wg + static_cast<std::size_t>(col) * row_bytes;
    const uint8_t* ru = Wu + static_cast<std::size_t>(col) * row_bytes;
    float ag = 0.0f, au = 0.0f;
    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* bg = rg + static_cast<std::size_t>(u) * 34u;
        const uint8_t* bu = ru + static_cast<std::size_t>(u) * 34u;
        const float dg = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bg));
        uint4 wg, wu;
        memcpy(&wg, bg + 2u + (half << 4u), 16u);
        const float du = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bu));
        memcpy(&wu, bu + 2u + (half << 4u), 16u);
        const RadGgmlQ8_1& x = q8_a[u];
        const int32_t x0 = x.q[g0 + 0u], x1 = x.q[g0 + 1u], x2 = x.q[g0 + 2u], x3 = x.q[g0 + 3u];
        const float xd = x.d;
        int32_t dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.x), x0, 0);
        dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.y), x1, dpg);
        dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.z), x2, dpg);
        dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.w), x3, dpg);
        ag = fmaf(dg * xd, static_cast<float>(dpg), ag);

        int32_t dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.x), x0, 0);
        dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.y), x1, dpu);
        dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.z), x2, dpu);
        dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.w), x3, dpu);
        au = fmaf(du * xd, static_cast<float>(dpu), au);
    }
    const float g = subwarp32_sum(ag);
    const float u = subwarp32_sum(au);
    if (lane == 0u) {
        float act_g = gelu ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                           : (g / (1.0f + expf(-g)));
        Act[col] = act_g * u;
    }
}

__global__ void __launch_bounds__(128)
k_fused_qkv_q4_k_m1(const float* __restrict__ A,
                    const uint8_t* __restrict__ Wq,
                    const uint8_t* __restrict__ Wk,
                    const uint8_t* __restrict__ Wv,
                    float* __restrict__ Q, float* __restrict__ K_out, float* __restrict__ V,
                    uint32_t Q_dim, uint32_t KV_dim, uint32_t H, uint32_t v_is_q6k) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t total_out = Q_dim + 2u * KV_dim;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= total_out) return;

    const bool is_q = (col0 < Q_dim);
    const bool is_k = (!is_q && col0 < Q_dim + KV_dim);
    const uint32_t local_col = is_q ? col0 : (is_k ? (col0 - Q_dim) : (col0 - Q_dim - KV_dim));
    const uint32_t seg_dim   = is_q ? Q_dim : KV_dim;
    const bool has1          = (local_col + 1u < seg_dim);
    const uint8_t* W         = is_q ? Wq : (is_k ? Wk : Wv);
    float* Out               = is_q ? Q : (is_k ? K_out : V);

    const auto* A4 = reinterpret_cast<const float4*>(A);
    if (!is_q && !is_k && v_is_q6k) {
        // Mixed Q4_K + Q4_K + Q6_K V-projection (Qwen3-8B-Q4_K_M!): 2 rows/warp direct F32
        const uint32_t nb = H >> 8u;
        const std::size_t rb = static_cast<std::size_t>(nb) * 210u;
        const uint8_t* r0 = W + static_cast<std::size_t>(local_col) * rb;
        const uint8_t* r1 = has1 ? (r0 + rb) : r0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t blk = 0u; blk < nb; ++blk) {
            const uint8_t* b0 = r0 + static_cast<std::size_t>(blk) * 210u;
            const uint8_t* b1 = r1 + static_cast<std::size_t>(blk) * 210u;
            const float d0 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b0 + 208u));
            const float d1 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b1 + 208u));
            const uint32_t n = lane >> 4u;
            const uint32_t l = lane & 15u;
            #pragma unroll
            for (uint32_t half16 = 0u; half16 < 2u; ++half16) {
                const uint32_t li = l + half16 * 16u;
                const uint32_t base_k = blk * 256u + n * 128u + li;
                const float x0 = A[base_k +  0u];
                const float x1 = A[base_k + 32u];
                const float x2 = A[base_k + 64u];
                const float x3 = A[base_k + 96u];
                const uint8_t* ql0 = b0 + n * 64u;
                const uint8_t* qh0 = b0 + 128u + n * 32u;
                const int8_t*  sc0 = reinterpret_cast<const int8_t*>(b0 + 192u + n * 8u);
                const uint32_t sc_off = half16;
                const int q00 = static_cast<int>((ql0[li]      & 0xFu) | (((qh0[li] >> 0) & 3u) << 4)) - 32;
                const int q01 = static_cast<int>((ql0[li + 32] & 0xFu) | (((qh0[li] >> 2) & 3u) << 4)) - 32;
                const int q02 = static_cast<int>((ql0[li]      >> 4  ) | (((qh0[li] >> 4) & 3u) << 4)) - 32;
                const int q03 = static_cast<int>((ql0[li + 32] >> 4  ) | (((qh0[li] >> 6) & 3u) << 4)) - 32;
                acc0 += d0 * (x0 * static_cast<float>(sc0[sc_off + 0] * q00) +
                              x1 * static_cast<float>(sc0[sc_off + 2] * q01) +
                              x2 * static_cast<float>(sc0[sc_off + 4] * q02) +
                              x3 * static_cast<float>(sc0[sc_off + 6] * q03));
                if (has1) {
                    const uint8_t* ql1 = b1 + n * 64u;
                    const uint8_t* qh1 = b1 + 128u + n * 32u;
                    const int8_t*  sc1 = reinterpret_cast<const int8_t*>(b1 + 192u + n * 8u);
                    const int q10 = static_cast<int>((ql1[li]      & 0xFu) | (((qh1[li] >> 0) & 3u) << 4)) - 32;
                    const int q11 = static_cast<int>((ql1[li + 32] & 0xFu) | (((qh1[li] >> 2) & 3u) << 4)) - 32;
                    const int q12 = static_cast<int>((ql1[li]      >> 4  ) | (((qh1[li] >> 4) & 3u) << 4)) - 32;
                    const int q13 = static_cast<int>((ql1[li + 32] >> 4  ) | (((qh1[li] >> 6) & 3u) << 4)) - 32;
                    acc1 += d1 * (x0 * static_cast<float>(sc1[sc_off + 0] * q10) +
                                  x1 * static_cast<float>(sc1[sc_off + 2] * q11) +
                                  x2 * static_cast<float>(sc1[sc_off + 4] * q12) +
                                  x3 * static_cast<float>(sc1[sc_off + 6] * q13));
                }
            }
        }
        const float s0 = subwarp32_sum(acc0);
        const float s1 = subwarp32_sum(acc1);
        if (lane == 0u) {
            Out[local_col] = s0;
            if (has1) Out[local_col + 1u] = s1;
        }
        return;
    }

    const uint32_t n_units = H >> 5u;
    const uint32_t row_v4  = (H >> 8u) * 9u;
    const uint32_t base0   = local_col * row_v4;
    const uint32_t base1   = has1 ? (base0 + row_v4) : base0;
    const auto* B4 = reinterpret_cast<const uint4*>(W);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t unit = lane; unit < n_units; unit += 32u) {
        const uint32_t a4b = unit << 3u;
        const float4 x0 = A4[a4b + 0u], x1 = A4[a4b + 1u], x2 = A4[a4b + 2u], x3 = A4[a4b + 3u];
        const float4 x4 = A4[a4b + 4u], x5 = A4[a4b + 5u], x6 = A4[a4b + 6u], x7 = A4[a4b + 7u];
        const float4 xs = make_float4(x0.x + x1.x + x2.x + x3.x + x4.x + x5.x + x6.x + x7.x,
                                      x0.y + x1.y + x2.y + x3.y + x4.y + x5.y + x6.y + x7.y,
                                      x0.z + x1.z + x2.z + x3.z + x4.z + x5.z + x6.z + x7.z,
                                      x0.w + x1.w + x2.w + x3.w + x4.w + x5.w + x6.w + x7.w);
        const float sa = (xs.x + xs.y) + (xs.z + xs.w);
        acc0 += q4k_row_unit_f4(B4, A4, base0, unit, x0, x1, x2, x3, x4, x5, x6, x7, sa);
        if (has1) acc1 += q4k_row_unit_f4(B4, A4, base1, unit, x0, x1, x2, x3, x4, x5, x6, x7, sa);
    }
    const float s0 = subwarp32_sum(acc0);
    const float s1 = subwarp32_sum(acc1);
    if (lane == 0u) {
        Out[local_col] = s0;
        if (has1) Out[local_col + 1u] = s1;
    }
}

__global__ void __launch_bounds__(128)
k_fused_qkv_q8_0_m1(const RadGgmlQ8_1* __restrict__ q8_a,
                    const uint8_t* __restrict__ Wq,
                    const uint8_t* __restrict__ Wk,
                    const uint8_t* __restrict__ Wv,
                    float* __restrict__ Q, float* __restrict__ K_out, float* __restrict__ V,
                    uint32_t Q_dim, uint32_t KV_dim, uint32_t H, std::size_t row_bytes) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t total_out = Q_dim + 2u * KV_dim;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= total_out) return;
    const bool is_q = (col0 < Q_dim);
    const bool is_k = (!is_q && col0 < Q_dim + KV_dim);
    const uint32_t local_col = is_q ? col0 : (is_k ? (col0 - Q_dim) : (col0 - Q_dim - KV_dim));
    const uint32_t seg_dim   = is_q ? Q_dim : KV_dim;
    const bool has1          = (local_col + 1u < seg_dim);
    const uint8_t* W         = is_q ? Wq : (is_k ? Wk : Wv);
    float* Out               = is_q ? Q : (is_k ? K_out : V);

    const uint32_t n_blks = H >> 5u;
    const uint8_t* r0 = W + static_cast<std::size_t>(local_col) * row_bytes;
    const uint8_t* r1 = has1 ? (r0 + row_bytes) : r0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t b = lane; b < n_blks; b += 32u) {
        const RadGgmlQ8_1& x = q8_a[b];
        const uint8_t* b0 = r0 + static_cast<std::size_t>(b) * 34u;
        const uint8_t* b1 = r1 + static_cast<std::size_t>(b) * 34u;
        const float d0 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b0));
        const float d1 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b1));
        int32_t dp0 = 0, dp1 = 0;
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            int32_t w0, w1;
            memcpy(&w0, b0 + 2u + g * 4u, 4);
            memcpy(&w1, b1 + 2u + g * 4u, 4);
            dp0 = rad_ggml_sdot4(w0, x.q[g], dp0);
            dp1 = rad_ggml_sdot4(w1, x.q[g], dp1);
        }
        acc0 = fmaf(d0 * x.d, static_cast<float>(dp0), acc0);
        if (has1) acc1 = fmaf(d1 * x.d, static_cast<float>(dp1), acc1);
    }
    const float s0 = subwarp32_sum(acc0);
    const float s1 = subwarp32_sum(acc1);
    if (lane == 0u) {
        Out[local_col] = s0;
        if (has1) Out[local_col + 1u] = s1;
    }
}

// ============================================================================
// 1c. Warp-Coalesced High-Bandwidth Q4_K Decode GEMV (M == 1)
//     All 32 lanes read one Q4_K superblock's 128-byte qs[] in ONE contiguous 128B load!
//     Each lane decodes BOTH low & high nibbles (2 dp4a ops), cutting memory transactions ~8x.
// ============================================================================

// 2-row-per-warp 128-bit header Q4_K Decode GEMV (M == 1): halves q8_a reads and replaces
// 14 byte loads/superblock with 1x 128-bit uint4 header load per row.
__global__ void __launch_bounds__(128)
k_gemv_q4_k_m1_2r(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                  float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
                  float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col0  = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u < N);

    const uint32_t pair   = lane >> 3;
    const uint32_t g      = lane & 7u;
    const uint32_t u0     = pair << 1;
    const uint32_t u1     = u0 + 1u;
    const uint32_t n_blks = K >> 8;
    const uint8_t* w0_row = B + static_cast<std::size_t>(col0) * row_bytes;
    const uint8_t* w1_row = has1 ? (w0_row + row_bytes) : w0_row;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t blk = 0; blk < n_blks; ++blk) {
        const uint8_t* b0 = w0_row + static_cast<std::size_t>(blk) * 144u;
        const uint8_t* b1 = w1_row + static_cast<std::size_t>(blk) * 144u;

        // 1x 128-bit load gets (d, dmin) + all 12 scale bytes!
        const uint4 h0 = *reinterpret_cast<const uint4*>(b0);
        const uint4 h1 = *reinterpret_cast<const uint4*>(b1);
        const float d0    = rad_ggml_f16_to_f32(static_cast<uint16_t>(h0.x & 0xFFFFu));
        const float dmin0 = rad_ggml_f16_to_f32(static_cast<uint16_t>(h0.x >> 16));
        const float d1    = rad_ggml_f16_to_f32(static_cast<uint16_t>(h1.x & 0xFFFFu));
        const float dmin1 = rad_ggml_f16_to_f32(static_cast<uint16_t>(h1.x >> 16));

        uint32_t sc00, mn00, sc01, mn01, sc10, mn10, sc11, mn11;
        q4k_scale_min_u32(u0, h0.y, h0.z, h0.w, sc00, mn00);
        q4k_scale_min_u32(u1, h0.y, h0.z, h0.w, sc01, mn01);
        q4k_scale_min_u32(u0, h1.y, h1.z, h1.w, sc10, mn10);
        q4k_scale_min_u32(u1, h1.y, h1.z, h1.w, sc11, mn11);

        const uint32_t wp0 = *reinterpret_cast<const uint32_t*>(b0 + 16 + (lane << 2));
        const uint32_t wp1 = *reinterpret_cast<const uint32_t*>(b1 + 16 + (lane << 2));
        const RadGgmlQ8_1& x0 = q8_a[blk * 8u + u0];
        const RadGgmlQ8_1& x1 = q8_a[blk * 8u + u1];
        const int32_t xq0 = x0.q[g];
        const int32_t xq1 = x1.q[g];
        const float xd0 = x0.d;
        const float xd1 = x1.d;

        const int32_t dp00 = rad_ggml_sdot4(static_cast<int32_t>(wp0 & 0x0F0F0F0Fu), xq0, 0);
        const int32_t dp01 = rad_ggml_sdot4(static_cast<int32_t>((wp0 >> 4) & 0x0F0F0F0Fu), xq1, 0);
        const int32_t dp10 = rad_ggml_sdot4(static_cast<int32_t>(wp1 & 0x0F0F0F0Fu), xq0, 0);
        const int32_t dp11 = rad_ggml_sdot4(static_cast<int32_t>((wp1 >> 4) & 0x0F0F0F0Fu), xq1, 0);

        acc0 = fmaf(d0 * static_cast<float>(sc00) * xd0, static_cast<float>(dp00), acc0);
        acc0 = fmaf(d0 * static_cast<float>(sc01) * xd1, static_cast<float>(dp01), acc0);
        acc1 = fmaf(d1 * static_cast<float>(sc10) * xd0, static_cast<float>(dp10), acc1);
        acc1 = fmaf(d1 * static_cast<float>(sc11) * xd1, static_cast<float>(dp11), acc1);
        if (g == 0u) {
            const float xs0 = x0.s0 + x0.s1;
            const float xs1 = x1.s0 + x1.s1;
            acc0 = fmaf(-dmin0 * static_cast<float>(mn00), xs0, acc0);
            acc0 = fmaf(-dmin0 * static_cast<float>(mn01), xs1, acc0);
            acc1 = fmaf(-dmin1 * static_cast<float>(mn10), xs0, acc1);
            acc1 = fmaf(-dmin1 * static_cast<float>(mn11), xs1, acc1);
        }
    }

    const float sum0 = subwarp32_sum(acc0);
    const float sum1 = subwarp32_sum(acc1);
    if (lane == 0u) {
        float v0 = alpha * sum0;
        if (beta != 0.0f) v0 += beta * C[col0];
        C[col0] = v0;
        if (has1) {
            float v1 = alpha * sum1;
            if (beta != 0.0f) v1 += beta * C[col0 + 1u];
            C[col0 + 1u] = v1;
        }
    }
}

__global__ void __launch_bounds__(128)
k_gemv_q4_k_m1(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
               float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
               float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    const uint32_t pair = lane >> 3;  // 0..3 -> sub-blocks (2*pair, 2*pair+1)
    const uint32_t g    = lane & 7u;  // 0..7 -> uint32 word inside 32-byte chunk
    const uint32_t u0   = pair << 1;
    const uint32_t u1   = u0 + 1u;
    const uint32_t n_blks = K >> 8;
    const uint8_t* w_row = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < n_blks; ++blk) {
        const uint8_t* b = w_row + static_cast<std::size_t>(blk) * 144u;
        const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 2));
        uint8_t sc0, mn0, sc1, mn1;
        rad_ggml_k4_scale_min(static_cast<int>(u0), b + 4, &sc0, &mn0);
        rad_ggml_k4_scale_min(static_cast<int>(u1), b + 4, &sc1, &mn1);

        // 100%-coalesced 128-byte warp load across all 32 lanes (b+16 is 16-byte aligned!)
        const uint32_t wp = *reinterpret_cast<const uint32_t*>(b + 16 + (lane << 2));
        const RadGgmlQ8_1& x0 = q8_a[blk * 8u + u0];
        const RadGgmlQ8_1& x1 = q8_a[blk * 8u + u1];

        const int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>(wp & 0x0F0F0F0Fu), x0.q[g], 0);
        const int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>((wp >> 4) & 0x0F0F0F0Fu), x1.q[g], 0);

        acc = fmaf(d * static_cast<float>(sc0) * x0.d, static_cast<float>(dp0), acc);
        acc = fmaf(d * static_cast<float>(sc1) * x1.d, static_cast<float>(dp1), acc);
        if (g == 0u) {
            acc = fmaf(-dmin * static_cast<float>(mn0), x0.s0 + x0.s1, acc);
            acc = fmaf(-dmin * static_cast<float>(mn1), x1.s0 + x1.s1, acc);
        }
    }

    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[n_col];
        C[n_col] = val;
    }
}

// ============================================================================
// 1d. Warp-Coalesced High-Bandwidth Q6_K Decode GEMV (M == 1)
//     All 32 lanes load ql[128] & qh[64] contiguously without duplicate byte reads!
// ============================================================================
__device__ __forceinline__ uint32_t q6k_ld_u32_aligned2(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
#else
    const auto* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
#endif
}

__device__ __forceinline__ uint4 q8_ld_u32x4(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint4 v;
    memcpy(&v, p, sizeof(v));
    return v;
#else
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        const auto* p4 = reinterpret_cast<const uint32_t*>(p);
        return make_uint4(__ldg(p4 + 0u), __ldg(p4 + 1u), __ldg(p4 + 2u), __ldg(p4 + 3u));
    }
    const auto* p4 = reinterpret_cast<const uint32_t*>(p - 2u);
    const uint32_t v0 = __ldg(p4 + 0u);
    const uint32_t v1 = __ldg(p4 + 1u);
    const uint32_t v2 = __ldg(p4 + 2u);
    const uint32_t v3 = __ldg(p4 + 3u);
    const uint32_t v4 = __ldg(p4 + 4u);
    return make_uint4(
        __funnelshift_r(v0, v1, 16u),
        __funnelshift_r(v1, v2, 16u),
        __funnelshift_r(v2, v3, 16u),
        __funnelshift_r(v3, v4, 16u));
#endif
}

__device__ __forceinline__ uint16_t q8_ld_u16_nt(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(p));
#else
    return rad_ggml_ld_u16(p);
#endif
}

__device__ __forceinline__ uint4 q8_ld_u32x4_nt(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    using u32x4_u = unsigned int __attribute__((ext_vector_type(4), aligned(2)));
    const u32x4_u v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_u*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return q8_ld_u32x4(p);
#endif
}

__global__ void __launch_bounds__(128)
k_gemv_q6_k_m1(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
               float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
               float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    // Parity-grouped 8 lanes/superblock (4 superblocks/iter, lanes 0..15 even blks, 16..31 odd blks):
    // 16B aligned q8_ld_u32x4 loads, 4x fewer float/scale ops, branchless s0/s1!
    const uint32_t half_w = lane >> 4u;
    const uint32_t blk_id = (((lane & 15u) >> 3u) << 1u) | half_w; // 0,2 in lo half; 1,3 in hi half
    const uint32_t sub    = lane & 7u;
    const uint32_t n      = sub >> 2u;          // 0..1 (128-elem half)
    const uint32_t is_hi  = (sub >> 1u) & 1u;   // 0..1
    const uint32_t half   = sub & 1u;           // 0..1 (16-elem scale group: g0 = 0 or 4)
    const uint32_t t0     = is_hi;
    const uint32_t t1     = is_hi + 2u;
    const uint32_t g0     = half << 2u;
    const uint32_t sh0    = t0 << 1u;
    const uint32_t sh1    = t1 << 1u;
    const uint32_t n_blks = K >> 8;
    const uint8_t* w_row  = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc = 0.0f;
    for (uint32_t blk = blk_id; blk < n_blks; blk += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(blk) * 210u;
        const uint4 ql4 = q8_ld_u32x4(b + (n << 6u) + (is_hi << 5u) + (half << 4u));
        const uint4 qh4 = q8_ld_u32x4(b + 128u + (n << 5u) + (half << 4u));
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192u);
        const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 208u));
        const int s0     = static_cast<int>(sc[8u * n + 2u * t0 + half]);
        const int s1     = static_cast<int>(sc[8u * n + 2u * t1 + half]);

        const int32_t q6_0_0 = static_cast<int32_t>((ql4.x & 0x0F0F0F0Fu) | (((qh4.x >> sh0) & 0x03030303u) << 4u));
        const int32_t q6_0_1 = static_cast<int32_t>((ql4.y & 0x0F0F0F0Fu) | (((qh4.y >> sh0) & 0x03030303u) << 4u));
        const int32_t q6_0_2 = static_cast<int32_t>((ql4.z & 0x0F0F0F0Fu) | (((qh4.z >> sh0) & 0x03030303u) << 4u));
        const int32_t q6_0_3 = static_cast<int32_t>((ql4.w & 0x0F0F0F0Fu) | (((qh4.w >> sh0) & 0x03030303u) << 4u));
        const int32_t q6_1_0 = static_cast<int32_t>(((ql4.x >> 4u) & 0x0F0F0F0Fu) | (((qh4.x >> sh1) & 0x03030303u) << 4u));
        const int32_t q6_1_1 = static_cast<int32_t>(((ql4.y >> 4u) & 0x0F0F0F0Fu) | (((qh4.y >> sh1) & 0x03030303u) << 4u));
        const int32_t q6_1_2 = static_cast<int32_t>(((ql4.z >> 4u) & 0x0F0F0F0Fu) | (((qh4.z >> sh1) & 0x03030303u) << 4u));
        const int32_t q6_1_3 = static_cast<int32_t>(((ql4.w >> 4u) & 0x0F0F0F0Fu) | (((qh4.w >> sh1) & 0x03030303u) << 4u));

        const RadGgmlQ8_1& x0 = q8_a[blk * 8u + 4u * n + t0];
        const RadGgmlQ8_1& x1 = q8_a[blk * 8u + 4u * n + t1];
        int32_t dp0 = rad_ggml_sdot4(q6_0_0, x0.q[g0 + 0u], 0);
        dp0 = rad_ggml_sdot4(q6_0_1, x0.q[g0 + 1u], dp0);
        dp0 = rad_ggml_sdot4(q6_0_2, x0.q[g0 + 2u], dp0);
        dp0 = rad_ggml_sdot4(q6_0_3, x0.q[g0 + 3u], dp0);
        int32_t dp1 = rad_ggml_sdot4(q6_1_0, x1.q[g0 + 0u], 0);
        dp1 = rad_ggml_sdot4(q6_1_1, x1.q[g0 + 1u], dp1);
        dp1 = rad_ggml_sdot4(q6_1_2, x1.q[g0 + 2u], dp1);
        dp1 = rad_ggml_sdot4(q6_1_3, x1.q[g0 + 3u], dp1);

        const float ds0 = d * static_cast<float>(s0);
        const float ds1 = d * static_cast<float>(s1);
        acc = fmaf(ds0 * x0.d, static_cast<float>(dp0), acc);
        acc = fmaf(ds1 * x1.d, static_cast<float>(dp1), acc);
        acc = fmaf(-32.0f * ds0, half ? x0.s1 : x0.s0, acc);
        acc = fmaf(-32.0f * ds1, half ? x1.s1 : x1.s0, acc);
    }

    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[n_col];
        C[n_col] = val;
    }
}

// 2-row-per-warp Q6_K Decode GEMV (M == 1, N >= 1024): reuses Q8_1 activations across 2 rows,
// halving activation loads & loop overhead for Qwen4-35B gdn_out/attn_proj/lm_head and Q6_K dense layers!
__global__ void __launch_bounds__(128)
k_gemv_q6_k_m1_2r(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                  float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
                  float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col0  = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u < N);

    const uint32_t half_w = lane >> 4u;
    const uint32_t blk_id = (((lane & 15u) >> 3u) << 1u) | half_w;
    const uint32_t sub    = lane & 7u;
    const uint32_t n      = sub >> 2u;
    const uint32_t is_hi  = (sub >> 1u) & 1u;
    const uint32_t half   = sub & 1u;
    const uint32_t t0     = is_hi;
    const uint32_t t1     = is_hi + 2u;
    const uint32_t g0     = half << 2u;
    const uint32_t sh0    = t0 << 1u;
    const uint32_t sh1    = t1 << 1u;
    const uint32_t n_blks = K >> 8;
    const uint8_t* w0_row = B + static_cast<std::size_t>(col0) * row_bytes;
    const uint8_t* w1_row = has1 ? (w0_row + row_bytes) : w0_row;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t blk = blk_id; blk < n_blks; blk += 4u) {
        const RadGgmlQ8_1& x0 = q8_a[blk * 8u + 4u * n + t0];
        const RadGgmlQ8_1& x1 = q8_a[blk * 8u + 4u * n + t1];
        const int32_t x0q0 = x0.q[g0 + 0u], x0q1 = x0.q[g0 + 1u], x0q2 = x0.q[g0 + 2u], x0q3 = x0.q[g0 + 3u];
        const int32_t x1q0 = x1.q[g0 + 0u], x1q1 = x1.q[g0 + 1u], x1q2 = x1.q[g0 + 2u], x1q3 = x1.q[g0 + 3u];
        const float x0d = x0.d, x1d = x1.d;
        const float x0s = half ? x0.s1 : x0.s0;
        const float x1s = half ? x1.s1 : x1.s0;

        {
            const uint8_t* b = w0_row + static_cast<std::size_t>(blk) * 210u;
            const uint4 ql4 = q8_ld_u32x4(b + (n << 6u) + (is_hi << 5u) + (half << 4u));
            const uint4 qh4 = q8_ld_u32x4(b + 128u + (n << 5u) + (half << 4u));
            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192u);
            const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 208u));
            const float ds0  = d * static_cast<float>(sc[8u * n + 2u * t0 + half]);
            const float ds1  = d * static_cast<float>(sc[8u * n + 2u * t1 + half]);
            int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.x & 0x0F0F0F0Fu) | (((qh4.x >> sh0) & 0x03030303u) << 4u)), x0q0, 0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.y & 0x0F0F0F0Fu) | (((qh4.y >> sh0) & 0x03030303u) << 4u)), x0q1, dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.z & 0x0F0F0F0Fu) | (((qh4.z >> sh0) & 0x03030303u) << 4u)), x0q2, dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.w & 0x0F0F0F0Fu) | (((qh4.w >> sh0) & 0x03030303u) << 4u)), x0q3, dp0);
            int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.x >> 4u) & 0x0F0F0F0Fu) | (((qh4.x >> sh1) & 0x03030303u) << 4u)), x1q0, 0);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.y >> 4u) & 0x0F0F0F0Fu) | (((qh4.y >> sh1) & 0x03030303u) << 4u)), x1q1, dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.z >> 4u) & 0x0F0F0F0Fu) | (((qh4.z >> sh1) & 0x03030303u) << 4u)), x1q2, dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.w >> 4u) & 0x0F0F0F0Fu) | (((qh4.w >> sh1) & 0x03030303u) << 4u)), x1q3, dp1);
            acc0 = fmaf(ds0 * x0d, static_cast<float>(dp0), acc0);
            acc0 = fmaf(ds1 * x1d, static_cast<float>(dp1), acc0);
            acc0 = fmaf(-32.0f * ds0, x0s, acc0);
            acc0 = fmaf(-32.0f * ds1, x1s, acc0);
        }
        {
            const uint8_t* b = w1_row + static_cast<std::size_t>(blk) * 210u;
            const uint4 ql4 = q8_ld_u32x4(b + (n << 6u) + (is_hi << 5u) + (half << 4u));
            const uint4 qh4 = q8_ld_u32x4(b + 128u + (n << 5u) + (half << 4u));
            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192u);
            const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 208u));
            const float ds0  = d * static_cast<float>(sc[8u * n + 2u * t0 + half]);
            const float ds1  = d * static_cast<float>(sc[8u * n + 2u * t1 + half]);
            int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.x & 0x0F0F0F0Fu) | (((qh4.x >> sh0) & 0x03030303u) << 4u)), x0q0, 0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.y & 0x0F0F0F0Fu) | (((qh4.y >> sh0) & 0x03030303u) << 4u)), x0q1, dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.z & 0x0F0F0F0Fu) | (((qh4.z >> sh0) & 0x03030303u) << 4u)), x0q2, dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.w & 0x0F0F0F0Fu) | (((qh4.w >> sh0) & 0x03030303u) << 4u)), x0q3, dp0);
            int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.x >> 4u) & 0x0F0F0F0Fu) | (((qh4.x >> sh1) & 0x03030303u) << 4u)), x1q0, 0);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.y >> 4u) & 0x0F0F0F0Fu) | (((qh4.y >> sh1) & 0x03030303u) << 4u)), x1q1, dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.z >> 4u) & 0x0F0F0F0Fu) | (((qh4.z >> sh1) & 0x03030303u) << 4u)), x1q2, dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.w >> 4u) & 0x0F0F0F0Fu) | (((qh4.w >> sh1) & 0x03030303u) << 4u)), x1q3, dp1);
            acc1 = fmaf(ds0 * x0d, static_cast<float>(dp0), acc1);
            acc1 = fmaf(ds1 * x1d, static_cast<float>(dp1), acc1);
            acc1 = fmaf(-32.0f * ds0, x0s, acc1);
            acc1 = fmaf(-32.0f * ds1, x1s, acc1);
        }
    }

    const float sum0 = subwarp32_sum(acc0);
    const float sum1 = subwarp32_sum(acc1);
    if (lane == 0u) {
        float v0 = alpha * sum0;
        if (beta != 0.0f) v0 += beta * C[col0];
        C[col0] = v0;
        if (has1) {
            float v1 = alpha * sum1;
            if (beta != 0.0f) v1 += beta * C[col0 + 1u];
            C[col0 + 1u] = v1;
        }
    }
}

// Multi-token (2 <= MB <= 12) Warp-Coalesced Q6_K GEMV (1x weight read for MTP verify on Qwen4 lm_head / ssm_out!)
template <uint32_t MB>
__global__ void __launch_bounds__(128)
k_gemv_q6_k_mb(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
               float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
               float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    const uint32_t half_w = lane >> 4u;
    const uint32_t blk_id = (((lane & 15u) >> 3u) << 1u) | half_w;
    const uint32_t sub    = lane & 7u;
    const uint32_t n      = sub >> 2u;
    const uint32_t is_hi  = (sub >> 1u) & 1u;
    const uint32_t half   = sub & 1u;
    const uint32_t t0     = is_hi;
    const uint32_t t1     = is_hi + 2u;
    const uint32_t g0     = half << 2u;
    const uint32_t sh0    = t0 << 1u;
    const uint32_t sh1    = t1 << 1u;
    const uint32_t n_u    = K >> 5;
    const uint32_t n_blks = K >> 8;
    const uint8_t* w_row  = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

    for (uint32_t blk = blk_id; blk < n_blks; blk += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(blk) * 210u;
        const uint4 ql4 = q8_ld_u32x4(b + (n << 6u) + (is_hi << 5u) + (half << 4u));
        const uint4 qh4 = q8_ld_u32x4(b + 128u + (n << 5u) + (half << 4u));
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192u);
        const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 208u));
        const float ds0  = d * static_cast<float>(static_cast<int>(sc[8u * n + 2u * t0 + half]));
        const float ds1  = d * static_cast<float>(static_cast<int>(sc[8u * n + 2u * t1 + half]));
        const float ds0_neg = -32.0f * ds0;
        const float ds1_neg = -32.0f * ds1;

        const int32_t q6_0_0 = static_cast<int32_t>((ql4.x & 0x0F0F0F0Fu) | (((qh4.x >> sh0) & 0x03030303u) << 4u));
        const int32_t q6_0_1 = static_cast<int32_t>((ql4.y & 0x0F0F0F0Fu) | (((qh4.y >> sh0) & 0x03030303u) << 4u));
        const int32_t q6_0_2 = static_cast<int32_t>((ql4.z & 0x0F0F0F0Fu) | (((qh4.z >> sh0) & 0x03030303u) << 4u));
        const int32_t q6_0_3 = static_cast<int32_t>((ql4.w & 0x0F0F0F0Fu) | (((qh4.w >> sh0) & 0x03030303u) << 4u));
        const int32_t q6_1_0 = static_cast<int32_t>(((ql4.x >> 4u) & 0x0F0F0F0Fu) | (((qh4.x >> sh1) & 0x03030303u) << 4u));
        const int32_t q6_1_1 = static_cast<int32_t>(((ql4.y >> 4u) & 0x0F0F0F0Fu) | (((qh4.y >> sh1) & 0x03030303u) << 4u));
        const int32_t q6_1_2 = static_cast<int32_t>(((ql4.z >> 4u) & 0x0F0F0F0Fu) | (((qh4.z >> sh1) & 0x03030303u) << 4u));
        const int32_t q6_1_3 = static_cast<int32_t>(((ql4.w >> 4u) & 0x0F0F0F0Fu) | (((qh4.w >> sh1) & 0x03030303u) << 4u));

        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const std::size_t mb_off = static_cast<std::size_t>(m) * n_u + blk * 8u + 4u * n;
            const RadGgmlQ8_1& x0 = q8_a[mb_off + t0];
            const RadGgmlQ8_1& x1 = q8_a[mb_off + t1];
            int32_t dp0 = rad_ggml_sdot4(q6_0_0, x0.q[g0 + 0u], 0);
            dp0 = rad_ggml_sdot4(q6_0_1, x0.q[g0 + 1u], dp0);
            dp0 = rad_ggml_sdot4(q6_0_2, x0.q[g0 + 2u], dp0);
            dp0 = rad_ggml_sdot4(q6_0_3, x0.q[g0 + 3u], dp0);
            int32_t dp1 = rad_ggml_sdot4(q6_1_0, x1.q[g0 + 0u], 0);
            dp1 = rad_ggml_sdot4(q6_1_1, x1.q[g0 + 1u], dp1);
            dp1 = rad_ggml_sdot4(q6_1_2, x1.q[g0 + 2u], dp1);
            dp1 = rad_ggml_sdot4(q6_1_3, x1.q[g0 + 3u], dp1);
            acc[m] = fmaf(ds0 * x0.d, static_cast<float>(dp0), acc[m]);
            acc[m] = fmaf(ds1 * x1.d, static_cast<float>(dp1), acc[m]);
            acc[m] = fmaf(ds0_neg, half ? x0.s1 : x0.s0, acc[m]);
            acc[m] = fmaf(ds1_neg, half ? x1.s1 : x1.s0, acc[m]);
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) {
        const float sum = subwarp32_sum(acc[m]);
        if (lane == 0u) {
            const std::size_t idx = static_cast<std::size_t>(m) * N + n_col;
            float val = alpha * sum;
            if (beta != 0.0f) val += beta * C[idx];
            C[idx] = val;
        }
    }
}

// ============================================================================
// 1e. Warp-Coalesced High-Bandwidth Q8_0 Decode GEMV (M == 1)
//     8 lanes cooperate on each 34-byte Q8_0 block (4 contiguous blocks/iter = 136B/warp),
//     eliminating 34B-stride scatter reads on Qwen4-35B trunk & lm_head (84% of decode bytes!).
// ============================================================================
__global__ void __launch_bounds__(128)
k_gemv_q8_0_m1(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
               float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
               float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    const uint32_t n_u   = K >> 5;
    const uint8_t* w_row = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
    // RDNA3: 2 lanes per 34B Q8_0 block using single 16B global_load_b128 (4x fewer loop iters & scale decodes!).
    const uint32_t sub  = lane >> 1u;  // 0..15 -> 16 contiguous Q8_0 blocks per iter
    const uint32_t half = lane & 1u;   // 0..1  -> 16B half (q[0..3] or q[4..7])
    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        const RadGgmlQ8_1& x = q8_a[u];
        const uint32_t g0 = half << 2u;
        int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), x.q[g0 + 0u], 0);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), x.q[g0 + 1u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), x.q[g0 + 2u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), x.q[g0 + 3u], dp);
        acc = fmaf(d * x.d, static_cast<float>(dp), acc);
    }
#else
    // Parity-grouped 2-lane/block layout: lanes 0..15 load even blocks, lanes 16..31 load odd blocks!
    // Uniform 4-byte alignment per half-warp + 4x fewer float conversions, scale loads, and loop iters!
    const uint32_t half_w = lane >> 4u;
    const uint32_t sub    = (((lane & 15u) >> 1u) << 1u) | half_w;  // 0..15
    const uint32_t half   = lane & 1u;
    const uint32_t g0     = half << 2u;
    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        const RadGgmlQ8_1& x = q8_a[u];
        int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), x.q[g0 + 0u], 0);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), x.q[g0 + 1u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), x.q[g0 + 2u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), x.q[g0 + 3u], dp);
        acc = fmaf(d * x.d, static_cast<float>(dp), acc);
    }
#endif

    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[n_col];
        C[n_col] = val;
    }
}

// Weight-reusing small-M Q8_0 GEMM (2 <= M <= 8, e.g. MTP verify batches M=2..5):
// Loads each 34-byte Q8_0 weight block ONCE and dots against all M activation rows in registers!
__global__ void __launch_bounds__(128)
k_gemv_q8_0_msmall(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                   float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                   std::size_t row_bytes, float alpha, float beta) {
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    const uint32_t n_u   = K >> 5u;
    const uint8_t* w_row = B + static_cast<std::size_t>(n_col) * row_bytes;
    float acc[8];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) acc[m] = 0.0f;

#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;
    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        const int32_t wx = static_cast<int32_t>(w4.x);
        const int32_t wy = static_cast<int32_t>(w4.y);
        const int32_t wz = static_cast<int32_t>(w4.z);
        const int32_t ww = static_cast<int32_t>(w4.w);
        for (uint32_t m = 0u; m < M; ++m) {
            const RadGgmlQ8_1& x = q8_a[static_cast<std::size_t>(m) * n_u + u];
            int32_t dp = rad_ggml_sdot4(wx, x.q[g0 + 0u], 0);
            dp = rad_ggml_sdot4(wy, x.q[g0 + 1u], dp);
            dp = rad_ggml_sdot4(wz, x.q[g0 + 2u], dp);
            dp = rad_ggml_sdot4(ww, x.q[g0 + 3u], dp);
            acc[m] = fmaf(d * x.d, static_cast<float>(dp), acc[m]);
        }
    }
#else
    const uint32_t sub = lane >> 3u;
    const uint32_t g   = lane & 7u;
    for (uint32_t u = sub; u < n_u; u += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const int32_t wp = static_cast<int32_t>(q6k_ld_u32_aligned2(b + 2u + (g << 2u)));
        for (uint32_t m = 0u; m < M; ++m) {
            const RadGgmlQ8_1& x = q8_a[static_cast<std::size_t>(m) * n_u + u];
            const int32_t dp = rad_ggml_sdot4(wp, x.q[g], 0);
            acc[m] = fmaf(d * x.d, static_cast<float>(dp), acc[m]);
        }
    }
#endif
    for (uint32_t m = 0u; m < M; ++m) {
        const float sum = subwarp32_sum(acc[m]);
        if (lane == 0u) {
            float val = alpha * sum;
            const std::size_t idx = static_cast<std::size_t>(m) * N + n_col;
            if (beta != 0.0f) val += beta * C[idx];
            C[idx] = val;
        }
    }
}

#if defined(__HIPCC__)
// RDNA3 Zero-LDS 2-row/warp Q8_0 M=1 decode GEMV (for huge N >= 32768 like lm_head):
// 0 KB LDS, 0 __syncthreads(), q8_a hits 32 KB L0 vector cache at 100%, 2 rows/warp doubles MLP!
template <bool NT = false>
__global__ void __launch_bounds__(128)
k_gemv_q8_0_m1_2r(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                  float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
                  float alpha, float beta) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u) < N;

    const uint32_t n_u = K >> 5u;
    const uint8_t* w_row0 = B + static_cast<std::size_t>(col0) * row_bytes;
    const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b0 = w_row0 + static_cast<std::size_t>(u) * 34u;
        const uint8_t* b1 = w_row1 + static_cast<std::size_t>(u) * 34u;
        const float d0 = rad_ggml_f16_to_f32(NT ? q8_ld_u16_nt(b0) : rad_ggml_ld_u16(b0));
        const uint4 w4_0 = NT ? q8_ld_u32x4_nt(b0 + 2u + (half << 4u)) : q8_ld_u32x4(b0 + 2u + (half << 4u));
        const float d1 = has1 ? rad_ggml_f16_to_f32(NT ? q8_ld_u16_nt(b1) : rad_ggml_ld_u16(b1)) : 0.0f;
        const uint4 w4_1 = has1 ? (NT ? q8_ld_u32x4_nt(b1 + 2u + (half << 4u)) : q8_ld_u32x4(b1 + 2u + (half << 4u))) : w4_0;
        const RadGgmlQ8_1& x = q8_a[u];
        const int32_t x0 = x.q[g0 + 0u], x1 = x.q[g0 + 1u], x2 = x.q[g0 + 2u], x3 = x.q[g0 + 3u];
        int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>(w4_0.x), x0, 0);
        dp0 = rad_ggml_sdot4(static_cast<int32_t>(w4_0.y), x1, dp0);
        dp0 = rad_ggml_sdot4(static_cast<int32_t>(w4_0.z), x2, dp0);
        dp0 = rad_ggml_sdot4(static_cast<int32_t>(w4_0.w), x3, dp0);
        acc0 = fmaf(d0 * x.d, static_cast<float>(dp0), acc0);
        if (has1) {
            int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>(w4_1.x), x0, 0);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(w4_1.y), x1, dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(w4_1.z), x2, dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(w4_1.w), x3, dp1);
            acc1 = fmaf(d1 * x.d, static_cast<float>(dp1), acc1);
        }
    }
    const float sum0 = subwarp32_sum(acc0);
    const float sum1 = has1 ? subwarp32_sum(acc1) : 0.0f;
    if (lane == 0u) {
        float v0 = alpha * sum0;
        if (beta != 0.0f) v0 += beta * C[col0];
        C[col0] = v0;
        if (has1) {
            float v1 = alpha * sum1;
            if (beta != 0.0f) v1 += beta * C[col0 + 1u];
            C[col0 + 1u] = v1;
        }
    }
}

// RDNA3 LDS-quantizing 2-row/warp Q8_0 M=1 decode GEMV (F32 input, K <= 1152):
// Eliminates separate k_quantize_q8_1 launch + DRAM round-trip by quantizing A[K] into 1.58 KB LDS (100% CU occupancy!).
__global__ void __launch_bounds__(128)
k_gemv_q8_0_m1_2r_f32in(const float* __restrict__ A, const uint8_t* __restrict__ B,
                        float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
                        float alpha, float beta) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_u  = K >> 5u;

    __shared__ RadGgmlQ8_1 s_q8[36];
    for (uint32_t u = warp; u < n_u; u += 4u) {
        const float v = A[(u << 5u) + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) amax = fmaxf(amax, subwarp32_xor(amax, sh));
        const float d  = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = __float2int_rn(v * id);
        qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
        const uint32_t qb = static_cast<uint32_t>(static_cast<int8_t>(qi)) & 0xFFu;
        const uint32_t q1 = subwarp32_xor(qb, 1);
        const uint32_t q2 = subwarp32_xor(qb, 2);
        const uint32_t q3 = subwarp32_xor(q1, 2);
        if ((lane & 3u) == 0u) {
            s_q8[u].q[lane >> 2u] = static_cast<int32_t>(qb | (q1 << 8u) | (q2 << 16u) | (q3 << 24u));
        }
        if (lane == 0u) s_q8[u].d = d;
    }
    __syncthreads();

    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u) < N;

    const uint8_t* w_row0 = B + static_cast<std::size_t>(col0) * row_bytes;
    const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b0 = w_row0 + static_cast<std::size_t>(u) * 34u;
        const uint8_t* b1 = w_row1 + static_cast<std::size_t>(u) * 34u;
        const float d0 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b0));
        const uint4 w4_0 = q8_ld_u32x4(b0 + 2u + (half << 4u));
        const float d1 = has1 ? rad_ggml_f16_to_f32(rad_ggml_ld_u16(b1)) : 0.0f;
        const uint4 w4_1 = has1 ? q8_ld_u32x4(b1 + 2u + (half << 4u)) : w4_0;
        const RadGgmlQ8_1& x = s_q8[u];
        const int32_t x0 = x.q[g0 + 0u], x1 = x.q[g0 + 1u], x2 = x.q[g0 + 2u], x3 = x.q[g0 + 3u];
        int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>(w4_0.x), x0, 0);
        dp0 = rad_ggml_sdot4(static_cast<int32_t>(w4_0.y), x1, dp0);
        dp0 = rad_ggml_sdot4(static_cast<int32_t>(w4_0.z), x2, dp0);
        dp0 = rad_ggml_sdot4(static_cast<int32_t>(w4_0.w), x3, dp0);
        acc0 = fmaf(d0 * x.d, static_cast<float>(dp0), acc0);
        if (has1) {
            int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>(w4_1.x), x0, 0);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(w4_1.y), x1, dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(w4_1.z), x2, dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(w4_1.w), x3, dp1);
            acc1 = fmaf(d1 * x.d, static_cast<float>(dp1), acc1);
        }
    }
    const float sum0 = subwarp32_sum(acc0);
    const float sum1 = has1 ? subwarp32_sum(acc1) : 0.0f;
    if (lane == 0u) {
        float v0 = alpha * sum0;
        if (beta != 0.0f) v0 += beta * C[col0];
        C[col0] = v0;
        if (has1) {
            float v1 = alpha * sum1;
            if (beta != 0.0f) v1 += beta * C[col0 + 1u];
            C[col0 + 1u] = v1;
        }
    }
}

// Fused multi-output Q8_0 small-M GEMV (up to 4 outputs sharing one Q8_1 input, 1 kernel launch!)
struct Q8MultiFastDesc {
    const uint8_t* B[4];
    float*         C[4];
    uint32_t       n_end[4];
    uint32_t       c_off[4];
    uint32_t       c_str[4];
    float          alpha[4];
    float          beta[4];
    uint32_t       count;
    uint32_t       total_n;
};

template <uint32_t M_FIXED>
__global__ void __launch_bounds__(128)
k_gemv_q8_0_msmall_multi(const RadGgmlQ8_1* __restrict__ q8_a, Q8MultiFastDesc desc,
                         uint32_t K, std::size_t row_bytes) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gcol = blockIdx.x * 4u + warp;
    if (gcol >= desc.total_n) return;

    uint32_t seg = 0u;
    uint32_t prev_end = 0u;
    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (s < desc.count && gcol >= desc.n_end[s]) {
            seg = s + 1u;
            prev_end = desc.n_end[s];
        }
    }
    if (seg >= desc.count) return;
    const uint32_t col = gcol - prev_end;
    const uint8_t* w_row = desc.B[seg] + static_cast<std::size_t>(col) * row_bytes;
    float* C = desc.C[seg];
    const uint32_t c_off = desc.c_off[seg];
    const uint32_t c_str = desc.c_str[seg];
    const float alpha = desc.alpha[seg];
    const float beta  = desc.beta[seg];

    const uint32_t n_u  = K >> 5u;
    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;

    float acc[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) acc[m] = 0.0f;

    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b0 = w_row + static_cast<std::size_t>(u) * 34u;
        const float d0 = rad_ggml_f16_to_f32(q8_ld_u16_nt(b0));
        const uint4 w4 = q8_ld_u32x4_nt(b0 + 2u + (half << 4u));
        const int32_t wx = static_cast<int32_t>(w4.x), wy = static_cast<int32_t>(w4.y);
        const int32_t wz = static_cast<int32_t>(w4.z), ww = static_cast<int32_t>(w4.w);
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const RadGgmlQ8_1& x = q8_a[static_cast<std::size_t>(m) * n_u + u];
            int32_t dp = rad_ggml_sdot4(wx, x.q[g0 + 0u], 0);
            dp = rad_ggml_sdot4(wy, x.q[g0 + 1u], dp);
            dp = rad_ggml_sdot4(wz, x.q[g0 + 2u], dp);
            dp = rad_ggml_sdot4(ww, x.q[g0 + 3u], dp);
            acc[m] = fmaf(d0 * x.d, static_cast<float>(dp), acc[m]);
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        const float sum = subwarp32_sum(acc[m]);
        if (lane == 0u) {
            const std::size_t idx = static_cast<std::size_t>(m) * c_str + c_off + col;
            float v = alpha * sum;
            if (beta != 0.0f) v += beta * C[idx];
            C[idx] = v;
        }
    }
}

// Low-VGPR 16-warp (512-thread) sequential 1-row/warp Fused Q8_0 Gate + Up + GeGLU/SwiGLU + direct Q8_1 emit (M=1).
// Each block computes exactly 32 consecutive FF rows (= 1 RadGgmlQ8_1 block) with only 2 weight rows live per warp
// (high CU occupancy on both small FF=1056 and huge FF=10752!), and emits Act + ActQ8 in ONE launch.
template <bool TWO_ROW>
__global__ void __launch_bounds__(512)
k_fused_gate_up_silu_q8_0_m1_q8out(const RadGgmlQ8_1* __restrict__ q8_a,
                                   const uint8_t* __restrict__ Wg,
                                   const uint8_t* __restrict__ Wu,
                                   float* __restrict__ Act,
                                   RadGgmlQ8_1* __restrict__ ActQ8,
                                   uint32_t FF, uint32_t H, std::size_t row_bytes, uint32_t gelu) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;   // 0..15 (16 warps x 2 rows = 32 rows/block)
    const uint32_t lane = tid & 31u;
    const uint32_t blk_base = blockIdx.x * 32u;

    __shared__ float s_act[32];
    const uint32_t n_u  = H >> 5u;
    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;

    if constexpr (TWO_ROW) {
        const uint32_t col0 = blk_base + warp * 2u;
        const uint32_t col1 = col0 + 1u;
        if (col0 < FF) {
            const bool has1 = (col1 < FF);
            const uint8_t* rg0 = Wg + static_cast<std::size_t>(col0) * row_bytes;
            const uint8_t* ru0 = Wu + static_cast<std::size_t>(col0) * row_bytes;
            const uint8_t* rg1 = has1 ? (rg0 + row_bytes) : rg0;
            const uint8_t* ru1 = has1 ? (ru0 + row_bytes) : ru0;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            for (uint32_t u = sub; u < n_u; u += 16u) {
                const uint8_t* bg0 = rg0 + static_cast<std::size_t>(u) * 34u;
                const uint8_t* bu0 = ru0 + static_cast<std::size_t>(u) * 34u;
                const uint8_t* bg1 = rg1 + static_cast<std::size_t>(u) * 34u;
                const uint8_t* bu1 = ru1 + static_cast<std::size_t>(u) * 34u;
                const float dg0 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bg0));
                const uint4 wg0 = q8_ld_u32x4(bg0 + 2u + (half << 4u));
                const float du0 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bu0));
                const uint4 wu0 = q8_ld_u32x4(bu0 + 2u + (half << 4u));
                const float dg1 = has1 ? rad_ggml_f16_to_f32(rad_ggml_ld_u16(bg1)) : 0.0f;
                const uint4 wg1 = has1 ? q8_ld_u32x4(bg1 + 2u + (half << 4u)) : wg0;
                const float du1 = has1 ? rad_ggml_f16_to_f32(rad_ggml_ld_u16(bu1)) : 0.0f;
                const uint4 wu1 = has1 ? q8_ld_u32x4(bu1 + 2u + (half << 4u)) : wu0;
                const RadGgmlQ8_1& x = q8_a[u];
                const int32_t x0 = x.q[g0 + 0u], x1 = x.q[g0 + 1u], x2 = x.q[g0 + 2u], x3 = x.q[g0 + 3u];
                const float xd = x.d;
                int32_t dpg0 = rad_ggml_sdot4(static_cast<int32_t>(wg0.x), x0, 0);
                dpg0 = rad_ggml_sdot4(static_cast<int32_t>(wg0.y), x1, dpg0);
                dpg0 = rad_ggml_sdot4(static_cast<int32_t>(wg0.z), x2, dpg0);
                dpg0 = rad_ggml_sdot4(static_cast<int32_t>(wg0.w), x3, dpg0);
                ag0 = fmaf(dg0 * xd, static_cast<float>(dpg0), ag0);

                int32_t dpu0 = rad_ggml_sdot4(static_cast<int32_t>(wu0.x), x0, 0);
                dpu0 = rad_ggml_sdot4(static_cast<int32_t>(wu0.y), x1, dpu0);
                dpu0 = rad_ggml_sdot4(static_cast<int32_t>(wu0.z), x2, dpu0);
                dpu0 = rad_ggml_sdot4(static_cast<int32_t>(wu0.w), x3, dpu0);
                au0 = fmaf(du0 * xd, static_cast<float>(dpu0), au0);

                if (has1) {
                    int32_t dpg1 = rad_ggml_sdot4(static_cast<int32_t>(wg1.x), x0, 0);
                    dpg1 = rad_ggml_sdot4(static_cast<int32_t>(wg1.y), x1, dpg1);
                    dpg1 = rad_ggml_sdot4(static_cast<int32_t>(wg1.z), x2, dpg1);
                    dpg1 = rad_ggml_sdot4(static_cast<int32_t>(wg1.w), x3, dpg1);
                    ag1 = fmaf(dg1 * xd, static_cast<float>(dpg1), ag1);

                    int32_t dpu1 = rad_ggml_sdot4(static_cast<int32_t>(wu1.x), x0, 0);
                    dpu1 = rad_ggml_sdot4(static_cast<int32_t>(wu1.y), x1, dpu1);
                    dpu1 = rad_ggml_sdot4(static_cast<int32_t>(wu1.z), x2, dpu1);
                    dpu1 = rad_ggml_sdot4(static_cast<int32_t>(wu1.w), x3, dpu1);
                    au1 = fmaf(du1 * xd, static_cast<float>(dpu1), au1);
                }
            }
            const float g0v = subwarp32_sum(ag0);
            const float u0v = subwarp32_sum(au0);
            const float g1v = has1 ? subwarp32_sum(ag1) : 0.0f;
            const float u1v = has1 ? subwarp32_sum(au1) : 0.0f;
            if (lane == 0u) {
                const float a0 = (gelu ? (0.5f * g0v * (1.0f + tanhf(0.7978845608f * (g0v + 0.044715f * g0v * g0v * g0v))))
                                       : (g0v / (1.0f + expf(-g0v)))) * u0v;
                s_act[warp * 2u] = a0;
                if (Act) Act[col0] = a0;
                const float a1 = has1
                    ? ((gelu ? (0.5f * g1v * (1.0f + tanhf(0.7978845608f * (g1v + 0.044715f * g1v * g1v * g1v))))
                             : (g1v / (1.0f + expf(-g1v)))) * u1v)
                    : 0.0f;
                s_act[warp * 2u + 1u] = a1;
                if (Act && has1) Act[col1] = a1;
            }
        } else if (lane == 0u) {
            s_act[warp * 2u] = 0.0f;
            s_act[warp * 2u + 1u] = 0.0f;
        }
    } else {
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t slot = warp + (r << 4u);
            const uint32_t col  = blk_base + slot;
            if (col < FF) {
                const uint8_t* rg = Wg + static_cast<std::size_t>(col) * row_bytes;
                const uint8_t* ru = Wu + static_cast<std::size_t>(col) * row_bytes;
                float ag = 0.0f, au = 0.0f;
                for (uint32_t u = sub; u < n_u; u += 16u) {
                    const uint8_t* bg = rg + static_cast<std::size_t>(u) * 34u;
                    const uint8_t* bu = ru + static_cast<std::size_t>(u) * 34u;
                    const float dg = rad_ggml_f16_to_f32(q8_ld_u16_nt(bg));
                    const uint4 wg = q8_ld_u32x4_nt(bg + 2u + (half << 4u));
                    const float du = rad_ggml_f16_to_f32(q8_ld_u16_nt(bu));
                    const uint4 wu = q8_ld_u32x4_nt(bu + 2u + (half << 4u));
                    const RadGgmlQ8_1& x = q8_a[u];
                    const int32_t x0 = x.q[g0 + 0u], x1 = x.q[g0 + 1u], x2 = x.q[g0 + 2u], x3 = x.q[g0 + 3u];
                    const float xd = x.d;
                    int32_t dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.x), x0, 0);
                    dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.y), x1, dpg);
                    dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.z), x2, dpg);
                    dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.w), x3, dpg);
                    ag = fmaf(dg * xd, static_cast<float>(dpg), ag);

                    int32_t dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.x), x0, 0);
                    dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.y), x1, dpu);
                    dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.z), x2, dpu);
                    dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.w), x3, dpu);
                    au = fmaf(du * xd, static_cast<float>(dpu), au);
                }
                const float gv = subwarp32_sum(ag);
                const float uv = subwarp32_sum(au);
                if (lane == 0u) {
                    const float av = (gelu ? (0.5f * gv * (1.0f + tanhf(0.7978845608f * (gv + 0.044715f * gv * gv * gv))))
                                           : (gv / (1.0f + expf(-gv)))) * uv;
                    s_act[slot] = av;
                    if (Act) Act[col] = av;
                }
            } else if (lane == 0u) {
                s_act[slot] = 0.0f;
            }
        }
    }
    if (!ActQ8) return;
    __syncthreads();
    if (warp == 0u) {
        const float v = s_act[lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) amax = fmaxf(amax, subwarp32_xor(amax, sh));
        const float d  = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = __float2int_rn(v * id);
        qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
        const uint32_t qb = static_cast<uint32_t>(static_cast<int8_t>(qi)) & 0xFFu;
        const uint32_t q1 = subwarp32_xor(qb, 1);
        const uint32_t q2 = subwarp32_xor(qb, 2);
        const uint32_t q3 = subwarp32_xor(q1, 2);
        int32_t s_half = qi;
        #pragma unroll
        for (int sh = 8; sh > 0; sh >>= 1) s_half += subwarp32_xor(s_half, sh);
        const int32_t sum1 = subwarp32_xor(s_half, 16);
        RadGgmlQ8_1* dst = &ActQ8[blockIdx.x];
        if ((lane & 3u) == 0u) {
            dst->q[lane >> 2u] = static_cast<int32_t>(qb | (q1 << 8u) | (q2 << 16u) | (q3 << 24u));
        }
        if (lane == 0u) {
            dst->d  = d;
            dst->s0 = d * static_cast<float>(s_half);
            dst->s1 = d * static_cast<float>(sum1);
        }
    }
}

// RDNA3 Zero-LDS Compile-Time M-Unrolled Q8_0 Small-M GEMM (M in {2,3,4,5}):
// 0 KB LDS (max CU wave occupancy!), 0 __syncthreads(), q8_a (<=9 KB) hits L0 cache, full M unroll!
template <uint32_t M_FIXED, bool TWO_ROWS>
__global__ void __launch_bounds__(128)
k_gemv_q8_0_msmall_fast(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                        float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
                        float alpha, float beta) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_u  = K >> 5u;
    const uint32_t col0 = TWO_ROWS ? ((blockIdx.x * 4u + warp) * 2u) : (blockIdx.x * 4u + warp);
    if (col0 >= N) return;
    const bool has1 = TWO_ROWS && ((col0 + 1u) < N);

    const uint8_t* w_row0 = B + static_cast<std::size_t>(col0) * row_bytes;
    const uint8_t* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;

    float acc0[M_FIXED];
    float acc1[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b0 = w_row0 + static_cast<std::size_t>(u) * 34u;
        const float d0 = rad_ggml_f16_to_f32(q8_ld_u16_nt(b0));
        const uint4 w4_0 = q8_ld_u32x4_nt(b0 + 2u + (half << 4u));
        const int32_t w0x = static_cast<int32_t>(w4_0.x), w0y = static_cast<int32_t>(w4_0.y);
        const int32_t w0z = static_cast<int32_t>(w4_0.z), w0w = static_cast<int32_t>(w4_0.w);

        float d1 = 0.0f;
        int32_t w1x = 0, w1y = 0, w1z = 0, w1w = 0;
        if constexpr (TWO_ROWS) {
            if (has1) {
                const uint8_t* b1 = w_row1 + static_cast<std::size_t>(u) * 34u;
                d1 = rad_ggml_f16_to_f32(q8_ld_u16_nt(b1));
                const uint4 w4_1 = q8_ld_u32x4_nt(b1 + 2u + (half << 4u));
                w1x = static_cast<int32_t>(w4_1.x); w1y = static_cast<int32_t>(w4_1.y);
                w1z = static_cast<int32_t>(w4_1.z); w1w = static_cast<int32_t>(w4_1.w);
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const RadGgmlQ8_1& x = q8_a[static_cast<std::size_t>(m) * n_u + u];
            const int32_t x0 = x.q[g0 + 0u], x1 = x.q[g0 + 1u], x2 = x.q[g0 + 2u], x3 = x.q[g0 + 3u];
            int32_t dp0 = rad_ggml_sdot4(w0x, x0, 0);
            dp0 = rad_ggml_sdot4(w0y, x1, dp0);
            dp0 = rad_ggml_sdot4(w0z, x2, dp0);
            dp0 = rad_ggml_sdot4(w0w, x3, dp0);
            acc0[m] = fmaf(d0 * x.d, static_cast<float>(dp0), acc0[m]);
            if constexpr (TWO_ROWS) {
                if (has1) {
                    int32_t dp1 = rad_ggml_sdot4(w1x, x0, 0);
                    dp1 = rad_ggml_sdot4(w1y, x1, dp1);
                    dp1 = rad_ggml_sdot4(w1z, x2, dp1);
                    dp1 = rad_ggml_sdot4(w1w, x3, dp1);
                    acc1[m] = fmaf(d1 * x.d, static_cast<float>(dp1), acc1[m]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        const float sum0 = subwarp32_sum(acc0[m]);
        const float sum1 = (TWO_ROWS && has1) ? subwarp32_sum(acc1[m]) : 0.0f;
        if (lane == 0u) {
            const std::size_t idx0 = static_cast<std::size_t>(m) * N + col0;
            float v0 = alpha * sum0;
            if (beta != 0.0f) v0 += beta * C[idx0];
            C[idx0] = v0;
            if constexpr (TWO_ROWS) {
                if (has1) {
                    const std::size_t idx1 = idx0 + 1u;
                    float v1 = alpha * sum1;
                    if (beta != 0.0f) v1 += beta * C[idx1];
                    C[idx1] = v1;
                }
            }
        }
    }
}
// RDNA3 Split-K=2 (2 warps/row, 2 rows/block = 128 threads) Q8_0 Small-M GEMM for medium N (1025..3072)!
template <uint32_t M_FIXED>
__global__ void __launch_bounds__(128)
k_gemv_q8_0_msmall_sk2(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                       float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
                       float alpha, float beta) {
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t r_loc = warp >> 1u;  // 0..1
    const uint32_t ks    = warp & 1u;   // 0..1
    const uint32_t col   = blockIdx.x * 2u + r_loc;
    if (col >= N) return;

    const uint32_t n_u  = K >> 5u;
    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;
    const uint8_t* w_row = B + static_cast<std::size_t>(col) * row_bytes;

    float acc[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) acc[m] = 0.0f;

    for (uint32_t u = (ks << 4u) + sub; u < n_u; u += 32u) {
        const uint8_t* b0 = w_row + static_cast<std::size_t>(u) * 34u;
        const float d0 = rad_ggml_f16_to_f32(q8_ld_u16_nt(b0));
        const uint4 w4_0 = q8_ld_u32x4_nt(b0 + 2u + (half << 4u));
        const int32_t w0x = static_cast<int32_t>(w4_0.x), w0y = static_cast<int32_t>(w4_0.y);
        const int32_t w0z = static_cast<int32_t>(w4_0.z), w0w = static_cast<int32_t>(w4_0.w);
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const RadGgmlQ8_1& x = q8_a[static_cast<std::size_t>(m) * n_u + u];
            int32_t dp0 = rad_ggml_sdot4(w0x, x.q[g0 + 0u], 0);
            dp0 = rad_ggml_sdot4(w0y, x.q[g0 + 1u], dp0);
            dp0 = rad_ggml_sdot4(w0z, x.q[g0 + 2u], dp0);
            dp0 = rad_ggml_sdot4(w0w, x.q[g0 + 3u], dp0);
            acc[m] = fmaf(d0 * x.d, static_cast<float>(dp0), acc[m]);
        }
    }
    __shared__ float s_sk[2][M_FIXED][2];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        const float wsum = subwarp32_sum(acc[m]);
        if (lane == 0u) s_sk[r_loc][m][ks] = wsum;
    }
    __syncthreads();
    if (ks == 0u && lane < M_FIXED) {
        const float sum = s_sk[r_loc][lane][0] + s_sk[r_loc][lane][1];
        const std::size_t idx = static_cast<std::size_t>(lane) * N + col;
        float v = alpha * sum;
        if (beta != 0.0f) v += beta * C[idx];
        C[idx] = v;
    }
}

// RDNA3 1-Row-Per-Block (4 warps = 128 threads) Q8_0 Small-M GEMM for small N (N <= 1024)!
template <uint32_t M_FIXED>
__global__ void __launch_bounds__(128)
k_gemv_q8_0_msmall_1row(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                        float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
                        float alpha, float beta) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col  = blockIdx.x;
    if (col >= N) return;

    const uint32_t n_u  = K >> 5u;
    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;
    const uint8_t* w_row = B + static_cast<std::size_t>(col) * row_bytes;

    float acc[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) acc[m] = 0.0f;

    for (uint32_t u = (warp << 4u) + sub; u < n_u; u += 64u) {
        const uint8_t* b0 = w_row + static_cast<std::size_t>(u) * 34u;
        const float d0 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b0));
        const uint4 w4_0 = q8_ld_u32x4(b0 + 2u + (half << 4u));
        const int32_t w0x = static_cast<int32_t>(w4_0.x), w0y = static_cast<int32_t>(w4_0.y);
        const int32_t w0z = static_cast<int32_t>(w4_0.z), w0w = static_cast<int32_t>(w4_0.w);
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const RadGgmlQ8_1& x = q8_a[static_cast<std::size_t>(m) * n_u + u];
            int32_t dp0 = rad_ggml_sdot4(w0x, x.q[g0 + 0u], 0);
            dp0 = rad_ggml_sdot4(w0y, x.q[g0 + 1u], dp0);
            dp0 = rad_ggml_sdot4(w0z, x.q[g0 + 2u], dp0);
            dp0 = rad_ggml_sdot4(w0w, x.q[g0 + 3u], dp0);
            acc[m] = fmaf(d0 * x.d, static_cast<float>(dp0), acc[m]);
        }
    }
    __shared__ float s_w[M_FIXED][4];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        const float wsum = subwarp32_sum(acc[m]);
        if (lane == 0u) s_w[m][warp] = wsum;
    }
    __syncthreads();
    if (tid < M_FIXED) {
        const float sum = (s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3]);
        const std::size_t idx = static_cast<std::size_t>(tid) * N + col;
        float v = alpha * sum;
        if (beta != 0.0f) v += beta * C[idx];
        C[idx] = v;
    }
}

// RDNA3 1-Row-Per-Block 3-Warp (96 threads) Q8_0 Small-M GEMM for N <= 1024, K == 3072 (n_u == 96, 0 idle warps!)
template <uint32_t M_FIXED>
__global__ void __launch_bounds__(96)
k_gemv_q8_0_msmall_1row_3w(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                           float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
                           float alpha, float beta) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col  = blockIdx.x;
    if (col >= N) return;

    const uint32_t n_u  = K >> 5u;
    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;
    const uint8_t* w_row = B + static_cast<std::size_t>(col) * row_bytes;

    float acc[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) acc[m] = 0.0f;

    for (uint32_t u = (warp << 4u) + sub; u < n_u; u += 48u) {
        const uint8_t* b0 = w_row + static_cast<std::size_t>(u) * 34u;
        const float d0 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b0));
        const uint4 w4_0 = q8_ld_u32x4(b0 + 2u + (half << 4u));
        const int32_t w0x = static_cast<int32_t>(w4_0.x), w0y = static_cast<int32_t>(w4_0.y);
        const int32_t w0z = static_cast<int32_t>(w4_0.z), w0w = static_cast<int32_t>(w4_0.w);
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const RadGgmlQ8_1& x = q8_a[static_cast<std::size_t>(m) * n_u + u];
            int32_t dp0 = rad_ggml_sdot4(w0x, x.q[g0 + 0u], 0);
            dp0 = rad_ggml_sdot4(w0y, x.q[g0 + 1u], dp0);
            dp0 = rad_ggml_sdot4(w0z, x.q[g0 + 2u], dp0);
            dp0 = rad_ggml_sdot4(w0w, x.q[g0 + 3u], dp0);
            acc[m] = fmaf(d0 * x.d, static_cast<float>(dp0), acc[m]);
        }
    }
    __shared__ float s_w[M_FIXED][3];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        const float wsum = subwarp32_sum(acc[m]);
        if (lane == 0u) s_w[m][warp] = wsum;
    }
    __syncthreads();
    if (tid < M_FIXED) {
        const float sum = s_w[tid][0] + s_w[tid][1] + s_w[tid][2];
        const std::size_t idx = static_cast<std::size_t>(tid) * N + col;
        float v = alpha * sum;
        if (beta != 0.0f) v += beta * C[idx];
        C[idx] = v;
    }
}
#endif

__global__ void __launch_bounds__(128)
k_gemv_q6_k_msmall(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                   float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                   std::size_t row_bytes, float alpha, float beta) {
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    const uint32_t n     = lane >> 4u;
    const uint32_t is_hi = (lane >> 3u) & 1u;
    const uint32_t g     = lane & 7u;
    const uint32_t t0    = is_hi;
    const uint32_t t1    = is_hi + 2u;
    const uint32_t n_blks = K >> 8u;
    const uint32_t n_u    = K >> 5u;
    const uint8_t* w_row  = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc[8];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) acc[m] = 0.0f;

    for (uint32_t blk = 0u; blk < n_blks; ++blk) {
        const uint8_t* b    = w_row + static_cast<std::size_t>(blk) * 210u;
        const uint32_t ql_w = q6k_ld_u32_aligned2(b + (lane << 2u));
        const uint32_t qh_w = q6k_ld_u32_aligned2(b + 128u + (n << 5u) + (g << 2u));
        const int8_t* sc    = reinterpret_cast<const int8_t*>(b + 192u);
        const float d       = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 208u));
        const int32_t q6_0  = static_cast<int32_t>((ql_w & 0x0F0F0F0Fu) | (((qh_w >> (2u * t0)) & 0x03030303u) << 4u));
        const int32_t q6_1  = static_cast<int32_t>(((ql_w >> 4u) & 0x0F0F0F0Fu) | (((qh_w >> (2u * t1)) & 0x03030303u) << 4u));
        const int s0 = static_cast<int>(sc[8u * n + 2u * t0 + (g >> 2u)]);
        const int s1 = static_cast<int>(sc[8u * n + 2u * t1 + (g >> 2u)]);
        const uint32_t u0 = blk * 8u + 4u * n + t0;
        const uint32_t u1 = blk * 8u + 4u * n + t1;
        for (uint32_t m = 0u; m < M; ++m) {
            const RadGgmlQ8_1& x0 = q8_a[static_cast<std::size_t>(m) * n_u + u0];
            const RadGgmlQ8_1& x1 = q8_a[static_cast<std::size_t>(m) * n_u + u1];
            const int32_t dp0 = rad_ggml_sdot4(q6_0, x0.q[g], 0);
            const int32_t dp1 = rad_ggml_sdot4(q6_1, x1.q[g], 0);
            acc[m] = fmaf(d * x0.d, static_cast<float>(s0 * dp0), acc[m]);
            acc[m] = fmaf(d * x1.d, static_cast<float>(s1 * dp1), acc[m]);
            if ((g & 3u) == 0u) {
                const float xs0 = (g == 0u) ? x0.s0 : x0.s1;
                const float xs1 = (g == 0u) ? x1.s0 : x1.s1;
                acc[m] = fmaf(-32.0f * d * static_cast<float>(s0), xs0, acc[m]);
                acc[m] = fmaf(-32.0f * d * static_cast<float>(s1), xs1, acc[m]);
            }
        }
    }
    for (uint32_t m = 0u; m < M; ++m) {
        const float sum = subwarp32_sum(acc[m]);
        if (lane == 0u) {
            float val = alpha * sum;
            const std::size_t idx = static_cast<std::size_t>(m) * N + n_col;
            if (beta != 0.0f) val += beta * C[idx];
            C[idx] = val;
        }
    }
}

// 2-warp-per-block Q8_0 decode GEMV for small-N projections (e.g. attn_k/v 512x2048) -> 2x SM occupancy!
__global__ void __launch_bounds__(64)
k_gemv_q8_0_m1_2w(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                  float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
                  float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 2u + warp;
    if (n_col >= N) return;

    const uint32_t n_u   = K >> 5;
    const uint8_t* w_row = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
    // RDNA3: 2 lanes per 34B Q8_0 block using single 16B global_load_b128 (4x fewer loop iters & scale decodes!).
    const uint32_t sub  = lane >> 1u;  // 0..15 -> 16 contiguous Q8_0 blocks per iter
    const uint32_t half = lane & 1u;   // 0..1  -> 16B half (q[0..3] or q[4..7])
    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        const RadGgmlQ8_1& x = q8_a[u];
        const uint32_t g0 = half << 2u;
        int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), x.q[g0 + 0u], 0);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), x.q[g0 + 1u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), x.q[g0 + 2u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), x.q[g0 + 3u], dp);
        acc = fmaf(d * x.d, static_cast<float>(dp), acc);
    }
#else
    const uint32_t sub   = lane >> 3;  // 0..3 -> which of 4 consecutive Q8_0 blocks
    const uint32_t g     = lane & 7u;  // 0..7 -> which 4-byte int8x4 word inside block
    for (uint32_t u = sub; u < n_u; u += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint32_t wp = q6k_ld_u32_aligned2(b + 2u + (g << 2));
        const RadGgmlQ8_1& x = q8_a[u];
        const int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(wp), x.q[g], 0);
        acc = fmaf(d * x.d, static_cast<float>(dp), acc);
    }
#endif

    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[n_col];
        C[n_col] = val;
    }
}

// ============================================================================
// 1f. Warp-Coalesced High-Bandwidth Q5_K Decode GEMV (M == 1)
//     All 32 lanes read ql[128] contiguously + qh[32] per 176B superblock -> 800+ GB/s!
//     (26/30 attn_qkv_gate & 9/10 attn_q layers in Qwen4-35B-A3B-IQ3_XXS are Q5_K!)
// ============================================================================
__device__ __forceinline__ void q5k_unpack_scales_pair(const uint4& hdr, uint32_t pair,
                                                         uint32_t& sc0, uint32_t& mn0,
                                                         uint32_t& sc1, uint32_t& mn1) {
    if (pair < 2u) {
        const uint32_t sh = pair << 4u;
        sc0 = (hdr.y >> sh) & 63u;
        sc1 = (hdr.y >> (sh + 8u)) & 63u;
        mn0 = (hdr.z >> sh) & 63u;
        mn1 = (hdr.z >> (sh + 8u)) & 63u;
    } else {
        const uint32_t sh = (pair - 2u) << 4u;
        sc0 = ((hdr.w >> sh) & 15u)        | (((hdr.y >> (sh + 6u))  & 3u) << 4u);
        sc1 = ((hdr.w >> (sh + 8u)) & 15u) | (((hdr.y >> (sh + 14u)) & 3u) << 4u);
        mn0 = ((hdr.w >> (sh + 4u)) & 15u) | (((hdr.z >> (sh + 6u))  & 3u) << 4u);
        mn1 = ((hdr.w >> (sh + 12u)) & 15u)| (((hdr.z >> (sh + 14u)) & 3u) << 4u);
    }
}

__global__ void __launch_bounds__(128)
k_gemv_q5_k_m1(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
               float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
               float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    // 8 lanes/superblock (4 superblocks/iter) with 16-byte LDG.E.128 loads for hdr, qh, ql!
    const uint32_t blk_id = lane >> 3u;           // 0..3
    const uint32_t pair   = (lane & 7u) >> 1u;    // 0..3 -> sub-blocks (2*pair, 2*pair+1)
    const uint32_t half   = lane & 1u;            // 0..1 -> 16B half (q[0..3] or q[4..7])
    const uint32_t u0     = pair << 1u;
    const uint32_t u1     = u0 + 1u;
    const uint32_t g0     = half << 2u;
    const uint32_t n_blks = K >> 8;
    const uint8_t* w_row  = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc = 0.0f;
    for (uint32_t blk = blk_id; blk < n_blks; blk += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(blk) * 176u;
        const uint4 hdr  = __ldg(reinterpret_cast<const uint4*>(b));
        const uint4 qh4  = __ldg(reinterpret_cast<const uint4*>(b + 16u + (half << 4u)));
        const uint4 ql4  = __ldg(reinterpret_cast<const uint4*>(b + 48u + (pair << 5u) + (half << 4u)));
        const float d    = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const float dmin = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr.x >> 16u));
        uint32_t sc0, mn0, sc1, mn1;
        q5k_unpack_scales_pair(hdr, pair, sc0, mn0, sc1, mn1);
        const float d_sc0 = d * static_cast<float>(sc0);
        const float d_sc1 = d * static_cast<float>(sc1);
        const float n_mn0 = -dmin * static_cast<float>(mn0);
        const float n_mn1 = -dmin * static_cast<float>(mn1);

        const int32_t w0_0 = static_cast<int32_t>((ql4.x & 0x0F0F0F0Fu) | (((qh4.x >> u0) & 0x01010101u) << 4u));
        const int32_t w0_1 = static_cast<int32_t>((ql4.y & 0x0F0F0F0Fu) | (((qh4.y >> u0) & 0x01010101u) << 4u));
        const int32_t w0_2 = static_cast<int32_t>((ql4.z & 0x0F0F0F0Fu) | (((qh4.z >> u0) & 0x01010101u) << 4u));
        const int32_t w0_3 = static_cast<int32_t>((ql4.w & 0x0F0F0F0Fu) | (((qh4.w >> u0) & 0x01010101u) << 4u));
        const int32_t w1_0 = static_cast<int32_t>(((ql4.x >> 4u) & 0x0F0F0F0Fu) | (((qh4.x >> u1) & 0x01010101u) << 4u));
        const int32_t w1_1 = static_cast<int32_t>(((ql4.y >> 4u) & 0x0F0F0F0Fu) | (((qh4.y >> u1) & 0x01010101u) << 4u));
        const int32_t w1_2 = static_cast<int32_t>(((ql4.z >> 4u) & 0x0F0F0F0Fu) | (((qh4.z >> u1) & 0x01010101u) << 4u));
        const int32_t w1_3 = static_cast<int32_t>(((ql4.w >> 4u) & 0x0F0F0F0Fu) | (((qh4.w >> u1) & 0x01010101u) << 4u));

        const RadGgmlQ8_1& x0 = q8_a[blk * 8u + u0];
        const RadGgmlQ8_1& x1 = q8_a[blk * 8u + u1];
        int32_t dp0 = rad_ggml_sdot4(w0_0, x0.q[g0 + 0u], 0);
        dp0 = rad_ggml_sdot4(w0_1, x0.q[g0 + 1u], dp0);
        dp0 = rad_ggml_sdot4(w0_2, x0.q[g0 + 2u], dp0);
        dp0 = rad_ggml_sdot4(w0_3, x0.q[g0 + 3u], dp0);
        int32_t dp1 = rad_ggml_sdot4(w1_0, x1.q[g0 + 0u], 0);
        dp1 = rad_ggml_sdot4(w1_1, x1.q[g0 + 1u], dp1);
        dp1 = rad_ggml_sdot4(w1_2, x1.q[g0 + 2u], dp1);
        dp1 = rad_ggml_sdot4(w1_3, x1.q[g0 + 3u], dp1);

        acc = fmaf(d_sc0 * x0.d, static_cast<float>(dp0), acc);
        acc = fmaf(d_sc1 * x1.d, static_cast<float>(dp1), acc);
        acc = fmaf(n_mn0, half ? x0.s1 : x0.s0, acc);
        acc = fmaf(n_mn1, half ? x1.s1 : x1.s0, acc);
    }

    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[n_col];
        C[n_col] = val;
    }
}

// 2-row-per-warp Q5_K Decode GEMV (M == 1, N >= 1024): reuses Q8_1 activations across 2 rows,
// halving activation loads & loop overhead while keeping VGPRs low for full RDNA3/CUDA occupancy!
__global__ void __launch_bounds__(128)
k_gemv_q5_k_m1_2r(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                  float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
                  float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col0  = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u < N);

    const uint32_t blk_id = lane >> 3u;
    const uint32_t pair   = (lane & 7u) >> 1u;
    const uint32_t half   = lane & 1u;
    const uint32_t u0     = pair << 1u;
    const uint32_t u1     = u0 + 1u;
    const uint32_t g0     = half << 2u;
    const uint32_t n_blks = K >> 8;
    const uint8_t* w0_row = B + static_cast<std::size_t>(col0) * row_bytes;
    const uint8_t* w1_row = has1 ? (w0_row + row_bytes) : w0_row;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t blk = blk_id; blk < n_blks; blk += 4u) {
        const RadGgmlQ8_1& x0 = q8_a[blk * 8u + u0];
        const RadGgmlQ8_1& x1 = q8_a[blk * 8u + u1];
        const int32_t x0q0 = x0.q[g0 + 0u], x0q1 = x0.q[g0 + 1u], x0q2 = x0.q[g0 + 2u], x0q3 = x0.q[g0 + 3u];
        const int32_t x1q0 = x1.q[g0 + 0u], x1q1 = x1.q[g0 + 1u], x1q2 = x1.q[g0 + 2u], x1q3 = x1.q[g0 + 3u];
        const float x0d = x0.d, x1d = x1.d;
        const float x0s = half ? x0.s1 : x0.s0;
        const float x1s = half ? x1.s1 : x1.s0;

        {
            const uint8_t* b = w0_row + static_cast<std::size_t>(blk) * 176u;
            const uint4 hdr  = __ldg(reinterpret_cast<const uint4*>(b));
            const uint4 qh4  = __ldg(reinterpret_cast<const uint4*>(b + 16u + (half << 4u)));
            const uint4 ql4  = __ldg(reinterpret_cast<const uint4*>(b + 48u + (pair << 5u) + (half << 4u)));
            const float d    = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
            const float dmin = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr.x >> 16u));
            uint32_t sc0, mn0, sc1, mn1;
            q5k_unpack_scales_pair(hdr, pair, sc0, mn0, sc1, mn1);
            int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.x & 0x0F0F0F0Fu) | (((qh4.x >> u0) & 0x01010101u) << 4u)), x0q0, 0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.y & 0x0F0F0F0Fu) | (((qh4.y >> u0) & 0x01010101u) << 4u)), x0q1, dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.z & 0x0F0F0F0Fu) | (((qh4.z >> u0) & 0x01010101u) << 4u)), x0q2, dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.w & 0x0F0F0F0Fu) | (((qh4.w >> u0) & 0x01010101u) << 4u)), x0q3, dp0);
            int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.x >> 4u) & 0x0F0F0F0Fu) | (((qh4.x >> u1) & 0x01010101u) << 4u)), x1q0, 0);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.y >> 4u) & 0x0F0F0F0Fu) | (((qh4.y >> u1) & 0x01010101u) << 4u)), x1q1, dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.z >> 4u) & 0x0F0F0F0Fu) | (((qh4.z >> u1) & 0x01010101u) << 4u)), x1q2, dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.w >> 4u) & 0x0F0F0F0Fu) | (((qh4.w >> u1) & 0x01010101u) << 4u)), x1q3, dp1);
            acc0 = fmaf((d * static_cast<float>(sc0)) * x0d, static_cast<float>(dp0), acc0);
            acc0 = fmaf((d * static_cast<float>(sc1)) * x1d, static_cast<float>(dp1), acc0);
            acc0 = fmaf(-dmin * static_cast<float>(mn0), x0s, acc0);
            acc0 = fmaf(-dmin * static_cast<float>(mn1), x1s, acc0);
        }
        {
            const uint8_t* b = w1_row + static_cast<std::size_t>(blk) * 176u;
            const uint4 hdr  = __ldg(reinterpret_cast<const uint4*>(b));
            const uint4 qh4  = __ldg(reinterpret_cast<const uint4*>(b + 16u + (half << 4u)));
            const uint4 ql4  = __ldg(reinterpret_cast<const uint4*>(b + 48u + (pair << 5u) + (half << 4u)));
            const float d    = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
            const float dmin = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr.x >> 16u));
            uint32_t sc0, mn0, sc1, mn1;
            q5k_unpack_scales_pair(hdr, pair, sc0, mn0, sc1, mn1);
            int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.x & 0x0F0F0F0Fu) | (((qh4.x >> u0) & 0x01010101u) << 4u)), x0q0, 0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.y & 0x0F0F0F0Fu) | (((qh4.y >> u0) & 0x01010101u) << 4u)), x0q1, dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.z & 0x0F0F0F0Fu) | (((qh4.z >> u0) & 0x01010101u) << 4u)), x0q2, dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql4.w & 0x0F0F0F0Fu) | (((qh4.w >> u0) & 0x01010101u) << 4u)), x0q3, dp0);
            int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.x >> 4u) & 0x0F0F0F0Fu) | (((qh4.x >> u1) & 0x01010101u) << 4u)), x1q0, 0);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.y >> 4u) & 0x0F0F0F0Fu) | (((qh4.y >> u1) & 0x01010101u) << 4u)), x1q1, dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.z >> 4u) & 0x0F0F0F0Fu) | (((qh4.z >> u1) & 0x01010101u) << 4u)), x1q2, dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql4.w >> 4u) & 0x0F0F0F0Fu) | (((qh4.w >> u1) & 0x01010101u) << 4u)), x1q3, dp1);
            acc1 = fmaf((d * static_cast<float>(sc0)) * x0d, static_cast<float>(dp0), acc1);
            acc1 = fmaf((d * static_cast<float>(sc1)) * x1d, static_cast<float>(dp1), acc1);
            acc1 = fmaf(-dmin * static_cast<float>(mn0), x0s, acc1);
            acc1 = fmaf(-dmin * static_cast<float>(mn1), x1s, acc1);
        }
    }

    const float sum0 = subwarp32_sum(acc0);
    const float sum1 = subwarp32_sum(acc1);
    if (lane == 0u) {
        float v0 = alpha * sum0;
        if (beta != 0.0f) v0 += beta * C[col0];
        C[col0] = v0;
        if (has1) {
            float v1 = alpha * sum1;
            if (beta != 0.0f) v1 += beta * C[col0 + 1u];
            C[col0 + 1u] = v1;
        }
    }
}

// Multi-token (2 <= M <= 8) Warp-Coalesced Q8_0 GEMV for Speculative Decoding Verify:
// Reads every 34-byte Q8_0 weight block ONCE from DRAM and computes all MB tokens in registers (4x less DRAM traffic!).
template <uint32_t MB>
__global__ void __launch_bounds__(128)
k_gemv_q8_0_mb(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
               float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
               float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    const uint32_t half_w = lane >> 4u;
    const uint32_t sub    = (((lane & 15u) >> 1u) << 1u) | half_w;
    const uint32_t half   = lane & 1u;
    const uint32_t g0     = half << 2u;
    const uint32_t n_u    = K >> 5;
    const uint8_t* w_row  = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const RadGgmlQ8_1& x = q8_a[static_cast<std::size_t>(m) * n_u + u];
            int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), x.q[g0 + 0u], 0);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), x.q[g0 + 1u], dp);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), x.q[g0 + 2u], dp);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), x.q[g0 + 3u], dp);
            acc[m] = fmaf(d * x.d, static_cast<float>(dp), acc[m]);
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) {
        const float sum = subwarp32_sum(acc[m]);
        if (lane == 0u) {
            const std::size_t idx = static_cast<std::size_t>(m) * N + n_col;
            float val = alpha * sum;
            if (beta != 0.0f) val += beta * C[idx];
            C[idx] = val;
        }
    }
}

// ============================================================================
// 1e-multi. Fused Multi-Output Q8_0 GEMV (up to 6 outputs sharing ONE Q8_1 A!)
//           Eliminates redundant Q8_1 quantizes, tiny-N grid launches (e.g. N=24/72),
//           and D2D Q/K/V packing copies on NemoChonk GDP & standard Attention layers.
// ============================================================================
struct Q8MultiDesc {
    static constexpr uint32_t kMaxOut = 6u;
    const uint8_t* B[kMaxOut];
    float*         C[kMaxOut];
    uint32_t       prefix[kMaxOut + 1u]; // prefix[0]=0, prefix[count]=total_N
    uint32_t       c_col_off[kMaxOut];
    uint32_t       c_stride[kMaxOut];
    float          alpha[kMaxOut];
    float          beta[kMaxOut];
    uint32_t       count;
};

__global__ void __launch_bounds__(128)
k_gemv_q8_0_multi_m1(const RadGgmlQ8_1* __restrict__ q8_a, Q8MultiDesc desc,
                     uint32_t K, std::size_t row_bytes) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t g_col = blockIdx.x * 4u + warp;
    const uint32_t total_N = desc.prefix[desc.count];
    if (g_col >= total_N) return;

    uint32_t o = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < Q8MultiDesc::kMaxOut; ++i) {
        if (i < desc.count && g_col >= desc.prefix[i]) o = i;
    }
    const uint32_t local_col = g_col - desc.prefix[o];
    const uint8_t* w_row = desc.B[o] + static_cast<std::size_t>(local_col) * row_bytes;

    // Parity-grouped 2-lane/block aligned Q8_0 (lanes 0..15 even blocks, 16..31 odd blocks -> 4x fewer float ops!)
    const uint32_t half_w = lane >> 4u;
    const uint32_t sub    = (((lane & 15u) >> 1u) << 1u) | half_w;
    const uint32_t half   = lane & 1u;
    const uint32_t g0     = half << 2u;
    const uint32_t n_u    = K >> 5;

    float acc = 0.0f;
    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        const RadGgmlQ8_1& x = q8_a[u];
        int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), x.q[g0 + 0u], 0);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), x.q[g0 + 1u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), x.q[g0 + 2u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), x.q[g0 + 3u], dp);
        acc = fmaf(d * x.d, static_cast<float>(dp), acc);
    }

    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        float* c_dst = desc.C[o];
        const std::size_t idx = static_cast<std::size_t>(desc.c_col_off[o]) + local_col;
        float val = desc.alpha[o] * sum;
        if (desc.beta[o] != 0.0f) val += desc.beta[o] * c_dst[idx];
        c_dst[idx] = val;
    }
}

template <uint32_t MB>
__global__ void __launch_bounds__(128)
k_gemv_q8_0_multi_mb(const RadGgmlQ8_1* __restrict__ q8_a, Q8MultiDesc desc,
                     uint32_t K, std::size_t row_bytes) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t g_col = blockIdx.x * 4u + warp;
    const uint32_t total_N = desc.prefix[desc.count];
    if (g_col >= total_N) return;

    uint32_t o = 0u;
    #pragma unroll
    for (uint32_t i = 1u; i < Q8MultiDesc::kMaxOut; ++i) {
        if (i < desc.count && g_col >= desc.prefix[i]) o = i;
    }
    const uint32_t local_col = g_col - desc.prefix[o];
    const uint8_t* w_row = desc.B[o] + static_cast<std::size_t>(local_col) * row_bytes;

    const uint32_t half_w = lane >> 4u;
    const uint32_t sub    = (((lane & 15u) >> 1u) << 1u) | half_w;
    const uint32_t half   = lane & 1u;
    const uint32_t g0     = half << 2u;
    const uint32_t n_u    = K >> 5;

    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const RadGgmlQ8_1& x = q8_a[static_cast<std::size_t>(m) * n_u + u];
            int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), x.q[g0 + 0u], 0);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), x.q[g0 + 1u], dp);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), x.q[g0 + 2u], dp);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), x.q[g0 + 3u], dp);
            acc[m] = fmaf(d * x.d, static_cast<float>(dp), acc[m]);
        }
    }

    float* c_dst = desc.C[o];
    const uint32_t stride = desc.c_stride[o];
    const uint32_t col_off = desc.c_col_off[o] + local_col;
    const float alpha_v = desc.alpha[o];
    const float beta_v  = desc.beta[o];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) {
        const float sum = subwarp32_sum(acc[m]);
        if (lane == 0u) {
            const std::size_t idx = static_cast<std::size_t>(m) * stride + col_off;
            float val = alpha_v * sum;
            if (beta_v != 0.0f) val += beta_v * c_dst[idx];
            c_dst[idx] = val;
        }
    }
}

// Multi-token (2 <= M <= 12) Warp-Coalesced Q5_K GEMV for Speculative Decoding Verify (1x weight reads!)
template <uint32_t MB>
__global__ void __launch_bounds__(128)
k_gemv_q5_k_mb(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
               float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
               float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    // 8 lanes/superblock (4 superblocks/iter) with 16-byte LDG.E.128 loads & 4x fewer float ops!
    const uint32_t blk_id = lane >> 3u;           // 0..3
    const uint32_t pair   = (lane & 7u) >> 1u;    // 0..3
    const uint32_t half   = lane & 1u;            // 0..1
    const uint32_t u0     = pair << 1u;
    const uint32_t u1     = u0 + 1u;
    const uint32_t g0     = half << 2u;
    const uint32_t n_u    = K >> 5;
    const uint32_t n_blks = K >> 8;
    const uint8_t* w_row  = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

    for (uint32_t blk = blk_id; blk < n_blks; blk += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(blk) * 176u;
        const uint4 hdr  = __ldg(reinterpret_cast<const uint4*>(b));
        const uint4 qh4  = __ldg(reinterpret_cast<const uint4*>(b + 16u + (half << 4u)));
        const uint4 ql4  = __ldg(reinterpret_cast<const uint4*>(b + 48u + (pair << 5u) + (half << 4u)));
        const float d    = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const float dmin = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr.x >> 16u));
        uint32_t sc0, mn0, sc1, mn1;
        q5k_unpack_scales_pair(hdr, pair, sc0, mn0, sc1, mn1);
        const float d_sc0 = d * static_cast<float>(sc0);
        const float d_sc1 = d * static_cast<float>(sc1);
        const float n_mn0 = -dmin * static_cast<float>(mn0);
        const float n_mn1 = -dmin * static_cast<float>(mn1);

        const int32_t w0_0 = static_cast<int32_t>((ql4.x & 0x0F0F0F0Fu) | (((qh4.x >> u0) & 0x01010101u) << 4u));
        const int32_t w0_1 = static_cast<int32_t>((ql4.y & 0x0F0F0F0Fu) | (((qh4.y >> u0) & 0x01010101u) << 4u));
        const int32_t w0_2 = static_cast<int32_t>((ql4.z & 0x0F0F0F0Fu) | (((qh4.z >> u0) & 0x01010101u) << 4u));
        const int32_t w0_3 = static_cast<int32_t>((ql4.w & 0x0F0F0F0Fu) | (((qh4.w >> u0) & 0x01010101u) << 4u));
        const int32_t w1_0 = static_cast<int32_t>(((ql4.x >> 4u) & 0x0F0F0F0Fu) | (((qh4.x >> u1) & 0x01010101u) << 4u));
        const int32_t w1_1 = static_cast<int32_t>(((ql4.y >> 4u) & 0x0F0F0F0Fu) | (((qh4.y >> u1) & 0x01010101u) << 4u));
        const int32_t w1_2 = static_cast<int32_t>(((ql4.z >> 4u) & 0x0F0F0F0Fu) | (((qh4.z >> u1) & 0x01010101u) << 4u));
        const int32_t w1_3 = static_cast<int32_t>(((ql4.w >> 4u) & 0x0F0F0F0Fu) | (((qh4.w >> u1) & 0x01010101u) << 4u));

        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const std::size_t mb_off = static_cast<std::size_t>(m) * n_u + blk * 8u;
            const RadGgmlQ8_1& x0 = q8_a[mb_off + u0];
            const RadGgmlQ8_1& x1 = q8_a[mb_off + u1];
            int32_t dp0 = rad_ggml_sdot4(w0_0, x0.q[g0 + 0u], 0);
            dp0 = rad_ggml_sdot4(w0_1, x0.q[g0 + 1u], dp0);
            dp0 = rad_ggml_sdot4(w0_2, x0.q[g0 + 2u], dp0);
            dp0 = rad_ggml_sdot4(w0_3, x0.q[g0 + 3u], dp0);
            int32_t dp1 = rad_ggml_sdot4(w1_0, x1.q[g0 + 0u], 0);
            dp1 = rad_ggml_sdot4(w1_1, x1.q[g0 + 1u], dp1);
            dp1 = rad_ggml_sdot4(w1_2, x1.q[g0 + 2u], dp1);
            dp1 = rad_ggml_sdot4(w1_3, x1.q[g0 + 3u], dp1);
            acc[m] = fmaf(d_sc0 * x0.d, static_cast<float>(dp0), acc[m]);
            acc[m] = fmaf(d_sc1 * x1.d, static_cast<float>(dp1), acc[m]);
            acc[m] = fmaf(n_mn0, half ? x0.s1 : x0.s0, acc[m]);
            acc[m] = fmaf(n_mn1, half ? x1.s1 : x1.s0, acc[m]);
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) {
        const float sum = subwarp32_sum(acc[m]);
        if (lane == 0u) {
            const std::size_t idx = static_cast<std::size_t>(m) * N + n_col;
            float val = alpha * sum;
            if (beta != 0.0f) val += beta * C[idx];
            C[idx] = val;
        }
    }
}

// Multi-token (1 <= M <= 8) Warp-Coalesced Q4_0 GEMV (fast Qwen4 blk.40 MTP eh_proj / attn / hc!)
template <uint32_t MB>
__global__ void __launch_bounds__(128)
k_gemv_q4_0_mb(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
               float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
               float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    const uint32_t sub   = lane >> 2;  // 0..7 -> 8 consecutive Q4_0 blocks per iter
    const uint32_t g     = lane & 3u;  // 0..3 -> 4 bytes = 4 low + 4 high nibbles inside 18-byte block
    const uint32_t n_u   = K >> 5;
    const uint8_t* w_row = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

    for (uint32_t u = sub; u < n_u; u += 8u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 18u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint32_t qs = q6k_ld_u32_aligned2(b + 2u + (g << 2));
        const int32_t qlo = static_cast<int32_t>(qs & 0x0F0F0F0Fu);
        const int32_t qhi = static_cast<int32_t>((qs >> 4) & 0x0F0F0F0Fu);
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const RadGgmlQ8_1& x = q8_a[static_cast<std::size_t>(m) * n_u + u];
            int32_t dp = rad_ggml_sdot4(qlo, x.q[g], 0);
            dp = rad_ggml_sdot4(qhi, x.q[g + 4u], dp);
            acc[m] = fmaf(d * x.d, static_cast<float>(dp), acc[m]);
            if (g == 0u) {
                acc[m] = fmaf(-8.0f * d, x.s0 + x.s1, acc[m]);
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) {
        const float sum = subwarp32_sum(acc[m]);
        if (lane == 0u) {
            const std::size_t idx = static_cast<std::size_t>(m) * N + n_col;
            float val = alpha * sum;
            if (beta != 0.0f) val += beta * C[idx];
            C[idx] = val;
        }
    }
}

// ============================================================================
// 1. Batched 8-Row Q8_1 Hardware dp4a/sudot4/sdot4 GEMV (Smooth-Radiance gen_gg_gemv_q8_kernel)
//    256 threads = 8 sub-warps of 32 lanes -> 8 output columns sharing quantized Q8_1 LDS.
// ============================================================================
template <int T>
__global__ void __launch_bounds__(256)
k_ggml_gemv_q8(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
               uint32_t M, uint32_t N, uint32_t K, std::size_t row_bytes, float alpha, float beta) {
    constexpr int kRowsPass = 8;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t n_col = blockIdx.x * 8u + static_cast<uint32_t>(warp);
    const int n_units = static_cast<int>(K >> 5);
    const uint8_t* w_row = (n_col < N) ? (B + static_cast<std::size_t>(n_col) * row_bytes) : nullptr;

    __shared__ RadGgmlQ8_1 smem_q8[kRowsPass][32];

    for (uint32_t m0 = 0; m0 < M; m0 += kRowsPass) {
        const int mp = static_cast<int>((M - m0 < kRowsPass) ? (M - m0) : kRowsPass);
        float acc[kRowsPass];
        #pragma unroll
        for (int r = 0; r < kRowsPass; ++r) acc[r] = 0.0f;

        for (int u0 = 0; u0 < n_units; u0 += 32) {
            const int qr = tid >> 5;
            const int qu = tid & 31;
            if (qr < mp && (u0 + qu) < n_units) {
                const float* ap = A + static_cast<std::size_t>(m0 + qr) * K + static_cast<std::size_t>(u0 + qu) * 32u;
                rad_ggml_quantize_q8_1(ap, &smem_q8[qr][qu]);
            }
            __syncthreads();

            if (w_row && (u0 + lane) < n_units) {
                const int u = u0 + lane;
                for (int r = 0; r < mp; ++r) {
                    acc[r] += rad_ggml_dot32_q8_1<T>(w_row, u, smem_q8[r][lane]);
                }
            }
            __syncthreads();
        }

        if (n_col < N) {
            for (int r = 0; r < mp; ++r) {
                const float sum = subwarp32_sum(acc[r]);
                if (lane == 0) {
                    const std::size_t oi = static_cast<std::size_t>(m0 + r) * N + n_col;
                    float val = alpha * sum;
                    if (beta != 0.0f) val += beta * C[oi];
                    C[oi] = val;
                }
            }
        }
    }
}

// ============================================================================
// 2. RDNA3 Hardware WMMA INT8 Prefill Kernel (adapted from Smooth-Radiance r3d_ggml_wmma.hip)
//    64x64 output tile using __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 on gfx11xx!
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__))
#define SI_HIP_HAS_RDNA3_WMMA 1
#else
#define SI_HIP_HAS_RDNA3_WMMA 0
#endif

template <int T>
__global__ void __launch_bounds__(256)
k_ggml_rdna3_wmma_prefill(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                          uint32_t M, uint32_t N, uint32_t K, std::size_t row_bytes, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_WMMA
    using v4int = int __attribute__((ext_vector_type(4)));
    using v8int = int __attribute__((ext_vector_type(8)));

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int r    = lane & 15;   // 0..15
    const int half = lane >> 4;   // 0..1
    const int wy   = warp >> 2;   // 0..1 -> 32 M rows (2x16)
    const int wx   = warp & 3;    // 0..3 -> 16 N cols

    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t m_lim = (M - m0 < 64u) ? (M - m0) : 64u;
    const int n_units = static_cast<int>(K >> 5);
    const uint32_t wn_col = static_cast<uint32_t>(wx * 16 + r);

    __shared__ RadGgmlQ8_1  smem_a[64];
    __shared__ RadGgmlW32Q8 smem_w[64];

    float acc[2][8];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[mt][e] = 0.0f;

    for (int u = 0; u < n_units; ++u) {
        if (tid < 64) {
            if (static_cast<uint32_t>(tid) < m_lim) {
                rad_ggml_quantize_q8_1(A + static_cast<std::size_t>(m0 + tid) * K + static_cast<std::size_t>(u) * 32u,
                                       &smem_a[tid]);
            } else {
                smem_a[tid] = RadGgmlQ8_1{};
            }
        } else if (tid < 128) {
            const uint32_t wn = static_cast<uint32_t>(tid - 64);
            if (n0 + wn < N) {
                rad_ggml_unpack_w32_q8<T>(B + static_cast<std::size_t>(n0 + wn) * row_bytes, u, &smem_w[wn]);
            } else {
                smem_w[wn] = RadGgmlW32Q8{};
            }
        }
        __syncthreads();

        const RadGgmlW32Q8 w_reg = smem_w[wn_col];
        const v4int b0 = { w_reg.q[0], w_reg.q[1], w_reg.q[2], w_reg.q[3] };
        const v4int b1 = { w_reg.q[4], w_reg.q[5], w_reg.q[6], w_reg.q[7] };

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m_base = wy * 32 + mt * 16;
            const RadGgmlQ8_1 a_frag = smem_a[m_base + r];
            const v4int a0 = { a_frag.q[0], a_frag.q[1], a_frag.q[2], a_frag.q[3] };
            const v4int a1 = { a_frag.q[4], a_frag.q[5], a_frag.q[6], a_frag.q[7] };
            const v8int z8 = { 0, 0, 0, 0, 0, 0, 0, 0 };
            const v8int d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, z8, false);
            const v8int d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, z8, false);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = m_base + 2 * e + half;
                const float ad = smem_a[mr].d;
                acc[mt][e] += (w_reg.d0 * ad) * static_cast<float>(d0[e]) + w_reg.m0 * smem_a[mr].s0 +
                              (w_reg.d1 * ad) * static_cast<float>(d1[e]) + w_reg.m1 * smem_a[mr].s1;
            }
        }
        __syncthreads();
    }

    const uint32_t nc = n0 + wn_col;
    if (nc < N) {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const uint32_t m_base = static_cast<uint32_t>(wy * 32 + mt * 16);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t mr = m_base + static_cast<uint32_t>(2 * e + half);
                if (mr < m_lim) {
                    const std::size_t oi = static_cast<std::size_t>(m0 + mr) * N + nc;
                    float val = alpha * acc[mt][e];
                    if (beta != 0.0f) val += beta * C[oi];
                    C[oi] = val;
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

// ============================================================================
// 2b. RDNA4 Hardware WMMA INT8 Prefill Kernel (gfx1200/gfx1201, RX 9070 XT)
//     64x64 output tile using __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12!
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define SI_HIP_HAS_RDNA4_WMMA 1
#else
#define SI_HIP_HAS_RDNA4_WMMA 0
#endif

template <int T>
__global__ void __launch_bounds__(256)
k_ggml_rdna4_wmma_prefill(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                          uint32_t M, uint32_t N, uint32_t K, std::size_t row_bytes, float alpha, float beta) {
#if SI_HIP_HAS_RDNA4_WMMA
    using v2int = int __attribute__((ext_vector_type(2)));
    using v8int = int __attribute__((ext_vector_type(8)));

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane & 15;
    const int half = lane >> 4;
    const int wy   = warp >> 2;
    const int wx   = warp & 3;

    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t m_lim = (M - m0 < 64u) ? (M - m0) : 64u;
    const int n_units = static_cast<int>(K >> 5);
    const uint32_t wn_col = static_cast<uint32_t>(wx * 16 + r);

    __shared__ RadGgmlQ8_1  smem_a[64];
    __shared__ RadGgmlW32Q8 smem_w[64];

    float acc[2][8];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[mt][e] = 0.0f;

    for (int u = 0; u < n_units; ++u) {
        if (tid < 64) {
            if (static_cast<uint32_t>(tid) < m_lim) {
                rad_ggml_quantize_q8_1(A + static_cast<std::size_t>(m0 + tid) * K + static_cast<std::size_t>(u) * 32u,
                                       &smem_a[tid]);
            } else {
                smem_a[tid] = RadGgmlQ8_1{};
            }
        } else if (tid < 128) {
            const uint32_t wn = static_cast<uint32_t>(tid - 64);
            if (n0 + wn < N) {
                rad_ggml_unpack_w32_q8<T>(B + static_cast<std::size_t>(n0 + wn) * row_bytes, u, &smem_w[wn]);
            } else {
                smem_w[wn] = RadGgmlW32Q8{};
            }
        }
        __syncthreads();

        const RadGgmlW32Q8 w_reg = smem_w[wn_col];
        const v2int b0 = { w_reg.q[half * 2], w_reg.q[half * 2 + 1] };
        const v2int b1 = { w_reg.q[4 + half * 2], w_reg.q[4 + half * 2 + 1] };

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m_base = wy * 32 + mt * 16;
            const RadGgmlQ8_1 a_frag = smem_a[m_base + r];
            const v2int a0 = { a_frag.q[half * 2], a_frag.q[half * 2 + 1] };
            const v2int a1 = { a_frag.q[4 + half * 2], a_frag.q[4 + half * 2 + 1] };
            const v8int z8 = { 0, 0, 0, 0, 0, 0, 0, 0 };
            const v8int d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, z8, false);
            const v8int d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, z8, false);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mr = m_base + half * 8 + e;
                const float ad = smem_a[mr].d;
                acc[mt][e] += (w_reg.d0 * ad) * static_cast<float>(d0[e]) + w_reg.m0 * smem_a[mr].s0 +
                              (w_reg.d1 * ad) * static_cast<float>(d1[e]) + w_reg.m1 * smem_a[mr].s1;
            }
        }
        __syncthreads();
    }

    const uint32_t nc = n0 + wn_col;
    if (nc < N) {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const uint32_t m_base = static_cast<uint32_t>(wy * 32 + mt * 16);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t mr = m_base + static_cast<uint32_t>(half * 8 + e);
                if (mr < m_lim) {
                    const std::size_t oi = static_cast<std::size_t>(m0 + mr) * N + nc;
                    float val = alpha * acc[mt][e];
                    if (beta != 0.0f) val += beta * C[oi];
                    C[oi] = val;
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

// ============================================================================
// 2c. AMD CDNA Hardware MFMA INT8 Prefill Kernel (gfx908/gfx90a/gfx942, MI100/MI200/MI300)
//     Wave64 64x64 output tile using __builtin_amdgcn_mfma_i32_16x16x16i8!
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__))
#define SI_HIP_HAS_CDNA_MFMA 1
#else
#define SI_HIP_HAS_CDNA_MFMA 0
#endif

template <int T>
__global__ void __launch_bounds__(256)
k_ggml_cdna_mfma_prefill(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                         uint32_t M, uint32_t N, uint32_t K, std::size_t row_bytes, float alpha, float beta) {
#if SI_HIP_HAS_CDNA_MFMA
    using v4int = int __attribute__((ext_vector_type(4)));

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 6;     // 0..3 (wave64)
    const int lane = tid & 63;
    const int r    = lane & 15;    // 0..15
    const int g    = lane >> 4;    // 0..3
    const int wy   = warp >> 1;    // 0..1 -> 32 M rows (2x16)
    const int wx   = warp & 1;     // 0..1 -> 32 N cols (2x16)

    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t m_lim = (M - m0 < 64u) ? (M - m0) : 64u;
    const int n_units = static_cast<int>(K >> 5);

    __shared__ RadGgmlQ8_1  smem_a[64];
    __shared__ RadGgmlW32Q8 smem_w[64];

    float acc[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;

    for (int u = 0; u < n_units; ++u) {
        if (tid < 64) {
            if (static_cast<uint32_t>(tid) < m_lim) {
                rad_ggml_quantize_q8_1(A + static_cast<std::size_t>(m0 + tid) * K + static_cast<std::size_t>(u) * 32u,
                                       &smem_a[tid]);
            } else {
                smem_a[tid] = RadGgmlQ8_1{};
            }
        } else if (tid < 128) {
            const uint32_t wn = static_cast<uint32_t>(tid - 64);
            if (n0 + wn < N) {
                rad_ggml_unpack_w32_q8<T>(B + static_cast<std::size_t>(n0 + wn) * row_bytes, u, &smem_w[wn]);
            } else {
                smem_w[wn] = RadGgmlW32Q8{};
            }
        }
        __syncthreads();

        const v4int z4 = { 0, 0, 0, 0 };
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m_base = wy * 32 + mt * 16;
            const int a0 = smem_a[m_base + r].q[g];
            const int a1 = smem_a[m_base + r].q[4 + g];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int wn_col = wx * 32 + nt * 16 + r;
                const RadGgmlW32Q8 w_reg = smem_w[wn_col];
                const v4int d0 = __builtin_amdgcn_mfma_i32_16x16x16i8(a0, w_reg.q[g], z4, 0, 0, 0);
                const v4int d1 = __builtin_amdgcn_mfma_i32_16x16x16i8(a1, w_reg.q[4 + g], z4, 0, 0, 0);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int mr = m_base + 4 * g + e;
                    const float ad = smem_a[mr].d;
                    acc[mt][nt][e] += (w_reg.d0 * ad) * static_cast<float>(d0[e]) + w_reg.m0 * smem_a[mr].s0 +
                                      (w_reg.d1 * ad) * static_cast<float>(d1[e]) + w_reg.m1 * smem_a[mr].s1;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const uint32_t nc = n0 + static_cast<uint32_t>(wx * 32 + nt * 16 + r);
        if (nc < N) {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const uint32_t m_base = static_cast<uint32_t>(wy * 32 + mt * 16);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t mr = m_base + static_cast<uint32_t>(4 * g + e);
                    if (mr < m_lim) {
                        const std::size_t oi = static_cast<std::size_t>(m0 + mr) * N + nc;
                        float val = alpha * acc[mt][nt][e];
                        if (beta != 0.0f) val += beta * C[oi];
                        C[oi] = val;
                    }
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

// ============================================================================
// 2d. NVIDIA Tensor Core WMMA FP16->FP32 Tiled Prefill (sm_75..sm_120 Blackwell)
//     256 threads = 8 warps (4x2 grid of 16x32 Tensor Core warps = 64x64 output tile).
//     Overlaps 64-thread cooperative B dequantization with 192-thread A loading in the
//     same wave, with ldm=40 bank-conflict-free shared memory and union epilogue!
// ============================================================================
template <int T>
__global__ void __launch_bounds__(256)
k_ggml_cuda_wmma_prefill(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                         uint32_t M, uint32_t N, uint32_t K, std::size_t row_bytes, float alpha, float beta) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..7
    const uint32_t wy   = warp >> 1;  // 0..3 -> 16 M rows each
    const uint32_t wx   = warp & 1u;  // 0..1 -> 32 N cols each (2x 16x16 fragments)

    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const int n_units = static_cast<int>(K >> 5);

    union alignas(16) Smem64 {
        struct {
            half A[64][40];
            half B[64][40];
        } ab;
        float C[64][64];
    };
    __shared__ Smem64 smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    for (int u = 0; u < n_units; ++u) {
        if (tid < 64u) {
            // 64 threads simultaneously dequantize 64 rows x 32 cols of B!
            const uint32_t gn = n0 + tid;
            if (gn < N) {
                float wv[32];
                rad_ggml_decode32<T>(B + static_cast<std::size_t>(gn) * row_bytes, u, wv);
                #pragma unroll
                for (uint32_t j = 0; j < 32u; ++j) smem.ab.B[tid][j] = __float2half(wv[j]);
            } else {
                #pragma unroll
                for (uint32_t j = 0; j < 32u; ++j) smem.ab.B[tid][j] = __float2half(0.0f);
            }
        } else {
            // 192 threads concurrently load 64x32 = 2048 floats of A in the same wave!
            for (uint32_t idx = tid - 64u; idx < 2048u; idx += 192u) {
                const uint32_t r = idx >> 5;
                const uint32_t c = idx & 31u;
                const uint32_t gm = m0 + r;
                smem.ab.A[r][c] = (gm < M)
                    ? __float2half(A[static_cast<std::size_t>(gm) * K + static_cast<std::size_t>(u) * 32u + c])
                    : __float2half(0.0f);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1;
        wmma::load_matrix_sync(a0, &smem.ab.A[wy * 16u][0], 40);
        wmma::load_matrix_sync(a1, &smem.ab.A[wy * 16u][16], 40);

        #pragma unroll
        for (uint32_t nt = 0; nt < 2u; ++nt) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0, b1;
            const uint32_t nb = wx * 32u + nt * 16u;
            wmma::load_matrix_sync(b0, &smem.ab.B[nb][0], 40);
            wmma::mma_sync(c_frag[nt], a0, b0, c_frag[nt]);
            wmma::load_matrix_sync(b1, &smem.ab.B[nb][16], 40);
            wmma::mma_sync(c_frag[nt], a1, b1, c_frag[nt]);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.C[wy * 16u][wx * 32u],       c_frag[0], 64, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.C[wy * 16u][wx * 32u + 16u], c_frag[1], 64, wmma::mem_row_major);
    __syncthreads();

    #pragma unroll
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        const uint32_t r = idx >> 6;
        const uint32_t c = idx & 63u;
        const uint32_t gm = m0 + r;
        const uint32_t gn = n0 + c;
        if (gm < M && gn < N) {
            const std::size_t oi = static_cast<std::size_t>(gm) * N + gn;
            float val = alpha * smem.C[r][c];
            if (beta != 0.0f) val += beta * C[oi];
            C[oi] = val;
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

// ============================================================================
// 2e. Ultra-Fast Blackwell Tensor Core WMMA Prefill for Q4_K (K_tile = 64, 64x64 output tile)
//     All 256 threads cooperatively dequantize B (4 threads/row = 2 uint32 loads -> 16 halves)
//     AND load A with vectorized float4 (128-bit) loads, then run 8 Tensor Core MMAs per barrier!
// ============================================================================
__global__ void __launch_bounds__(256)
k_q4k_cuda_wmma_prefill(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                        uint32_t M, uint32_t N, uint32_t K, std::size_t row_bytes, float alpha, float beta) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t wy   = warp >> 1;   // 0..3 -> 16 M rows
    const uint32_t wx   = warp & 1u;   // 0..1 -> 32 N cols (2x 16x16 fragments)

    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t n_pairs = K >> 6;   // each pair = 64 K elements (2 sub-blocks of Q4_K)

    union alignas(16) SmemQ4K {
        struct {
            half A[64][72];  // ldm = 72 halves = 144 bytes (16B aligned, bank-conflict free)
            half B[64][72];
        } ab;
        float C[64][64];
    };
    __shared__ SmemQ4K smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    const uint32_t br  = tid >> 2;   // 0..63 (row of B tile)
    const uint32_t sub = tid & 3u;   // 0..3 (8 bytes = 2 uint32s -> 8 lo + 8 hi weights)
    const uint32_t gn_b = n0 + br;
    const uint8_t* b_row = (gn_b < N) ? (B + static_cast<std::size_t>(gn_b) * row_bytes) : nullptr;

    for (uint32_t p = 0; p < n_pairs; ++p) {
        const uint32_t k0   = p << 6;
        const uint32_t blk  = p >> 2;
        const uint32_t pair = p & 3u;
        const uint32_t u0   = pair << 1;
        const uint32_t u1   = u0 + 1u;

        // 1. All 256 threads load A[m0..m0+63, k0..k0+63] via vectorized float4 (4 float4s/thread!)
        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t f4_idx = s * 256u + tid;  // 0..1023 (64 rows * 16 float4s/row)
            const uint32_t ar = f4_idx >> 4;
            const uint32_t ac = (f4_idx & 15u) << 2;
            const uint32_t gm = m0 + ar;
            if (gm < M) {
                const float4 v = *reinterpret_cast<const float4*>(
                    A + static_cast<std::size_t>(gm) * K + k0 + ac);
                smem.ab.A[ar][ac + 0u] = __float2half(v.x);
                smem.ab.A[ar][ac + 1u] = __float2half(v.y);
                smem.ab.A[ar][ac + 2u] = __float2half(v.z);
                smem.ab.A[ar][ac + 3u] = __float2half(v.w);
            } else {
                smem.ab.A[ar][ac + 0u] = __float2half(0.0f);
                smem.ab.A[ar][ac + 1u] = __float2half(0.0f);
                smem.ab.A[ar][ac + 2u] = __float2half(0.0f);
                smem.ab.A[ar][ac + 3u] = __float2half(0.0f);
            }
        }

        // 2. All 256 threads cooperatively dequantize B[n0..n0+63, k0..k0+63] (4 threads/row!)
        if (b_row) {
            const uint8_t* blk_p = b_row + static_cast<std::size_t>(blk) * 144u;
            const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(blk_p));
            const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(blk_p + 2));
            uint8_t sc0, mn0, sc1, mn1;
            rad_ggml_k4_scale_min(static_cast<int>(u0), blk_p + 4, &sc0, &mn0);
            rad_ggml_k4_scale_min(static_cast<int>(u1), blk_p + 4, &sc1, &mn1);
            const float d0 = d * static_cast<float>(sc0);
            const float m0_v = -dmin * static_cast<float>(mn0);
            const float d1 = d * static_cast<float>(sc1);
            const float m1_v = -dmin * static_cast<float>(mn1);

            const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk_p + 16 + pair * 32u + sub * 8u);
            const uint32_t w0 = qp[0];
            const uint32_t w1 = qp[1];
            const uint32_t c_lo = sub << 3;
            const uint32_t c_hi = 32u + c_lo;
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t b0 = (w0 >> (j * 8u)) & 0xFFu;
                const uint32_t b1 = (w1 >> (j * 8u)) & 0xFFu;
                smem.ab.B[br][c_lo + j]      = __float2half(fmaf(d0, static_cast<float>(b0 & 0x0Fu), m0_v));
                smem.ab.B[br][c_lo + 4u + j] = __float2half(fmaf(d0, static_cast<float>(b1 & 0x0Fu), m0_v));
                smem.ab.B[br][c_hi + j]      = __float2half(fmaf(d1, static_cast<float>(b0 >> 4),    m1_v));
                smem.ab.B[br][c_hi + 4u + j] = __float2half(fmaf(d1, static_cast<float>(b1 >> 4),    m1_v));
            }
        } else {
            const uint32_t c_lo = sub << 3;
            const uint32_t c_hi = 32u + c_lo;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                smem.ab.B[br][c_lo + j] = __float2half(0.0f);
                smem.ab.B[br][c_hi + j] = __float2half(0.0f);
            }
        }
        __syncthreads();

        // 3. 8 Tensor Core 16x16x16 MMAs per warp covering K_tile=64!
        #pragma unroll
        for (uint32_t ks = 0; ks < 64u; ks += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::load_matrix_sync(af, &smem.ab.A[wy * 16u][ks], 72);
            #pragma unroll
            for (uint32_t nt = 0; nt < 2u; ++nt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
                wmma::load_matrix_sync(bf, &smem.ab.B[wx * 32u + nt * 16u][ks], 72);
                wmma::mma_sync(c_frag[nt], af, bf, c_frag[nt]);
            }
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.C[wy * 16u][wx * 32u],       c_frag[0], 64, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.C[wy * 16u][wx * 32u + 16u], c_frag[1], 64, wmma::mem_row_major);
    __syncthreads();

    #pragma unroll
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        const uint32_t r = idx >> 6;
        const uint32_t c = idx & 63u;
        const uint32_t gm = m0 + r;
        const uint32_t gn = n0 + c;
        if (gm < M && gn < N) {
            const std::size_t oi = static_cast<std::size_t>(gm) * N + gn;
            float val = alpha * smem.C[r][c];
            if (beta != 0.0f) val += beta * C[oi];
            C[oi] = val;
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

// ============================================================================
// 2f-int8. Native INT8 Tensor Core Prefill for Q8_0 (sm_80..sm_120 Blackwell)
//     Uses `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` directly on
//     pre-quantized RadGgmlQ8_1 activations + raw Q8_0 int8 weights:
//       - 8 threads/Q8_0-block (100% coalesced 32B sectors, 1 thread reads scale d)
//       - M-inner L2-swizzled grid (m0=blockIdx.x, n0=blockIdx.y) for 100% B L2 reuse
//       - 128x64 tile (M>=128) halves B reads + doubles MMA/barrier arithmetic intensity!
// ============================================================================
__global__ void __launch_bounds__(256)
k_q8_0_cuda_int8_mma_128x64(const RadGgmlQ8_1* __restrict__ AQ8, const uint8_t* __restrict__ B,
                            float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                            std::size_t row_bytes, float alpha, float beta) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wy   = warp >> 1;   // 0..3 -> 32 M rows (2x m16)
    const uint32_t wx   = warp & 1u;   // 0..1 -> 32 N cols (4x n8)

    // M-inner L2-swizzled grid: all M-tiles sharing B[n0..n0+63] run back-to-back in L2!
    const uint32_t m0 = blockIdx.x * 128u;
    const uint32_t n0 = blockIdx.y * 64u;
    const uint32_t n_units = K >> 5;
    const uint32_t total_p = K >> 6;
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t p_beg = (total_p * kz) / sk;
    const uint32_t p_end = (total_p * (kz + 1u)) / sk;

    __shared__ int32_t sA[128][17];
    __shared__ int32_t sB[64][17];
    __shared__ float   sDa[128][2];
    __shared__ float   sDb[64][2];

    float acc[2][4][4];
    #pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }

    const uint32_t ar   = tid >> 1;    // 0..127 rows of A
    const uint32_t au   = tid & 1u;    // 0..1 Q8_1 block
    const uint32_t bgrp = tid >> 3;    // 0..31 -> 32 Q8_0 blocks/pass
    const uint32_t bg   = tid & 7u;    // 0..7  -> 4 contiguous int8s (100% coalesced!)

    const uint32_t grp  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    for (uint32_t p = p_beg; p < p_end; ++p) {
        const uint32_t u0 = p << 1;

        // 1. Load A[128 x 64] (256 threads = 1 slab/thread)
        const uint32_t gm = m0 + ar;
        const uint32_t acol = au << 3;
        if (gm < M) {
            const RadGgmlQ8_1& aq = AQ8[static_cast<std::size_t>(gm) * n_units + u0 + au];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) sA[ar][acol + j] = aq.q[j];
            sDa[ar][au] = aq.d;
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) sA[ar][acol + j] = 0;
            sDa[ar][au] = 0.0f;
        }

        // 2. Load B[64 x 64] (8 threads/block = 100% coalesced 32B sectors across 4 passes!)
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t bidx = s * 32u + bgrp;  // 0..127
            const uint32_t br   = bidx >> 1;       // 0..63
            const uint32_t bu   = bidx & 1u;       // 0..1
            const uint32_t gn   = n0 + br;
            if (gn < N) {
                const uint8_t* bp = B + static_cast<std::size_t>(gn) * row_bytes +
                                    static_cast<std::size_t>(u0 + bu) * 34u;
                sB[br][(bu << 3) + bg] = static_cast<int32_t>(q6k_ld_u32_aligned2(bp + 2u + (bg << 2)));
                if (bg == 0u) sDb[br][bu] = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
            } else {
                sB[br][(bu << 3) + bg] = 0;
                if (bg == 0u) sDb[br][bu] = 0.0f;
            }
        }
        __syncthreads();

        // 3. 16 INT8 Tensor Core m16n8k32 MMAs per warp (reusing B across mt=0,1!)
        #pragma unroll
        for (uint32_t kb = 0u; kb < 2u; ++kb) {
            const uint32_t kbase = kb << 3;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            float da0[2], da1[2];
            #pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                const uint32_t r0 = wy * 32u + mt * 16u + grp;
                const uint32_t r1 = r0 + 8u;
                a0[mt] = static_cast<uint32_t>(sA[r0][kbase + tig]);
                a1[mt] = static_cast<uint32_t>(sA[r1][kbase + tig]);
                a2[mt] = static_cast<uint32_t>(sA[r0][kbase + 4u + tig]);
                a3[mt] = static_cast<uint32_t>(sA[r1][kbase + 4u + tig]);
                da0[mt] = sDa[r0][kb];
                da1[mt] = sDa[r1][kb];
            }
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t nbase = wx * 32u + nt * 8u;
                const uint32_t b0 = static_cast<uint32_t>(sB[nbase + grp][kbase + tig]);
                const uint32_t b1 = static_cast<uint32_t>(sB[nbase + grp][kbase + 4u + tig]);
                const float db0 = sDb[nbase + tig * 2u + 0u][kb];
                const float db1 = sDb[nbase + tig * 2u + 1u][kb];
                #pragma unroll
                for (uint32_t mt = 0u; mt < 2u; ++mt) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0[mt]), "r"(a1[mt]), "r"(a2[mt]), "r"(a3[mt]),
                          "r"(b0), "r"(b1),
                          "r"(0), "r"(0), "r"(0), "r"(0));
                    acc[mt][nt][0] = fmaf(static_cast<float>(d0), da0[mt] * db0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(static_cast<float>(d1), da0[mt] * db1, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(static_cast<float>(d2), da1[mt] * db0, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(static_cast<float>(d3), da1[mt] * db1, acc[mt][nt][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
        const uint32_t gm0 = m0 + wy * 32u + mt * 16u + grp;
        const uint32_t gm1 = gm0 + 8u;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t gn0 = n0 + wx * 32u + nt * 8u + tig * 2u;
            const uint32_t gn1 = gn0 + 1u;
            if (gm0 < M) {
                if (gn0 < N) {
                    const std::size_t oi = static_cast<std::size_t>(gm0) * N + gn0;
                    const float val = alpha * acc[mt][nt][0];
                    if (sk > 1u) atomicAdd(&C[oi], val);
                    else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
                }
                if (gn1 < N) {
                    const std::size_t oi = static_cast<std::size_t>(gm0) * N + gn1;
                    const float val = alpha * acc[mt][nt][1];
                    if (sk > 1u) atomicAdd(&C[oi], val);
                    else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
                }
            }
            if (gm1 < M) {
                if (gn0 < N) {
                    const std::size_t oi = static_cast<std::size_t>(gm1) * N + gn0;
                    const float val = alpha * acc[mt][nt][2];
                    if (sk > 1u) atomicAdd(&C[oi], val);
                    else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
                }
                if (gn1 < N) {
                    const std::size_t oi = static_cast<std::size_t>(gm1) * N + gn1;
                    const float val = alpha * acc[mt][nt][3];
                    if (sk > 1u) atomicAdd(&C[oi], val);
                    else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
                }
            }
        }
    }
#else
    (void)AQ8; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

__global__ void __launch_bounds__(256)
k_q8_0_cuda_int8_mma_64x64(const RadGgmlQ8_1* __restrict__ AQ8, const uint8_t* __restrict__ B,
                           float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                           std::size_t row_bytes, float alpha, float beta) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wy   = warp >> 1;   // 0..3 -> 16 M rows
    const uint32_t wx   = warp & 1u;   // 0..1 -> 32 N cols (4x m16n8k32 tiles)

    // M-inner L2-swizzled grid for B reuse!
    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t n0 = blockIdx.y * 64u;
    const uint32_t n_units = K >> 5;
    const uint32_t total_p = K >> 6;
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t p_beg = (total_p * kz) / sk;
    const uint32_t p_end = (total_p * (kz + 1u)) / sk;

    __shared__ int32_t sA[64][17];
    __shared__ int32_t sB[64][17];
    __shared__ float   sDa[64][2];
    __shared__ float   sDb[64][2];

    float acc[4][4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint32_t slab = tid >> 1;
    const uint32_t row  = slab >> 1;
    const uint32_t bu_a = slab & 1u;
    const uint32_t hq   = tid & 1u;
    const uint32_t col4 = (bu_a << 3) + (hq << 2);

    const uint32_t bgrp = tid >> 3;    // 0..31 -> 32 Q8_0 blocks/pass (8 threads/block coalesced!)
    const uint32_t bg   = tid & 7u;

    const uint32_t grp  = lane >> 2;
    const uint32_t tig  = lane & 3u;
    const uint32_t row0 = wy * 16u + grp;
    const uint32_t row1 = row0 + 8u;

    for (uint32_t p = p_beg; p < p_end; ++p) {
        const uint32_t u0 = p << 1;

        const uint32_t gm = m0 + row;
        if (gm < M) {
            const RadGgmlQ8_1& aq = AQ8[static_cast<std::size_t>(gm) * n_units + u0 + bu_a];
            const uint32_t qbase = hq << 2;
            sA[row][col4 + 0u] = aq.q[qbase + 0u];
            sA[row][col4 + 1u] = aq.q[qbase + 1u];
            sA[row][col4 + 2u] = aq.q[qbase + 2u];
            sA[row][col4 + 3u] = aq.q[qbase + 3u];
            if (hq == 0u) sDa[row][bu_a] = aq.d;
        } else {
            sA[row][col4 + 0u] = 0; sA[row][col4 + 1u] = 0;
            sA[row][col4 + 2u] = 0; sA[row][col4 + 3u] = 0;
            if (hq == 0u) sDa[row][bu_a] = 0.0f;
        }

        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t bidx = s * 32u + bgrp;
            const uint32_t br   = bidx >> 1;
            const uint32_t bu   = bidx & 1u;
            const uint32_t gn   = n0 + br;
            if (gn < N) {
                const uint8_t* bp = B + static_cast<std::size_t>(gn) * row_bytes +
                                    static_cast<std::size_t>(u0 + bu) * 34u;
                sB[br][(bu << 3) + bg] = static_cast<int32_t>(q6k_ld_u32_aligned2(bp + 2u + (bg << 2)));
                if (bg == 0u) sDb[br][bu] = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
            } else {
                sB[br][(bu << 3) + bg] = 0;
                if (bg == 0u) sDb[br][bu] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kb = 0u; kb < 2u; ++kb) {
            const uint32_t kbase = kb << 3;
            const uint32_t a0 = static_cast<uint32_t>(sA[row0][kbase + tig]);
            const uint32_t a1 = static_cast<uint32_t>(sA[row1][kbase + tig]);
            const uint32_t a2 = static_cast<uint32_t>(sA[row0][kbase + 4u + tig]);
            const uint32_t a3 = static_cast<uint32_t>(sA[row1][kbase + 4u + tig]);
            const float da0 = sDa[row0][kb];
            const float da1 = sDa[row1][kb];
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t nbase = wx * 32u + nt * 8u;
                const uint32_t b0 = static_cast<uint32_t>(sB[nbase + grp][kbase + tig]);
                const uint32_t b1 = static_cast<uint32_t>(sB[nbase + grp][kbase + 4u + tig]);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1),
                      "r"(0), "r"(0), "r"(0), "r"(0));
                const float db0 = sDb[nbase + tig * 2u + 0u][kb];
                const float db1 = sDb[nbase + tig * 2u + 1u][kb];
                acc[nt][0] = fmaf(static_cast<float>(d0), da0 * db0, acc[nt][0]);
                acc[nt][1] = fmaf(static_cast<float>(d1), da0 * db1, acc[nt][1]);
                acc[nt][2] = fmaf(static_cast<float>(d2), da1 * db0, acc[nt][2]);
                acc[nt][3] = fmaf(static_cast<float>(d3), da1 * db1, acc[nt][3]);
            }
        }
        __syncthreads();
    }

    const uint32_t gm0 = m0 + row0;
    const uint32_t gm1 = m0 + row1;
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t gn0 = n0 + wx * 32u + nt * 8u + tig * 2u;
        const uint32_t gn1 = gn0 + 1u;
        if (gm0 < M) {
            if (gn0 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm0) * N + gn0;
                const float val = alpha * acc[nt][0];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
            if (gn1 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm0) * N + gn1;
                const float val = alpha * acc[nt][1];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
        if (gm1 < M) {
            if (gn0 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm1) * N + gn0;
                const float val = alpha * acc[nt][2];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
            if (gn1 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm1) * N + gn1;
                const float val = alpha * acc[nt][3];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
    }
#else
    (void)AQ8; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

__global__ void __launch_bounds__(128)
k_q8_0_cuda_int8_mma_32x32(const RadGgmlQ8_1* __restrict__ AQ8, const uint8_t* __restrict__ B,
                           float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                           std::size_t row_bytes, float alpha, float beta) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wy   = warp >> 1;   // 0..1 -> 16 M rows
    const uint32_t wx   = warp & 1u;   // 0..1 -> 16 N cols (2x m16n8k32 tiles)

    const uint32_t m0 = blockIdx.x * 32u;
    const uint32_t n0 = blockIdx.y * 32u;
    const uint32_t n_units = K >> 5;
    const uint32_t total_p = K >> 6;
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t p_beg = (total_p * kz) / sk;
    const uint32_t p_end = (total_p * (kz + 1u)) / sk;

    __shared__ int32_t sA[32][17];
    __shared__ int32_t sB[32][17];
    __shared__ float   sDa[32][2];
    __shared__ float   sDb[32][2];

    float acc[2][4];
    acc[0][0] = 0.0f; acc[0][1] = 0.0f; acc[0][2] = 0.0f; acc[0][3] = 0.0f;
    acc[1][0] = 0.0f; acc[1][1] = 0.0f; acc[1][2] = 0.0f; acc[1][3] = 0.0f;

    const uint32_t slab = tid >> 1;
    const uint32_t row  = slab >> 1;
    const uint32_t bu_a = slab & 1u;
    const uint32_t hq   = tid & 1u;
    const uint32_t col4 = (bu_a << 3) + (hq << 2);

    const uint32_t bgrp = tid >> 3;    // 0..15 -> 16 Q8_0 blocks/pass (8 threads/block coalesced!)
    const uint32_t bg   = tid & 7u;

    const uint32_t grp  = lane >> 2;
    const uint32_t tig  = lane & 3u;
    const uint32_t row0 = wy * 16u + grp;
    const uint32_t row1 = row0 + 8u;

    for (uint32_t p = p_beg; p < p_end; ++p) {
        const uint32_t u0 = p << 1;

        const uint32_t gm = m0 + row;
        if (gm < M) {
            const RadGgmlQ8_1& aq = AQ8[static_cast<std::size_t>(gm) * n_units + u0 + bu_a];
            const uint32_t qbase = hq << 2;
            sA[row][col4 + 0u] = aq.q[qbase + 0u];
            sA[row][col4 + 1u] = aq.q[qbase + 1u];
            sA[row][col4 + 2u] = aq.q[qbase + 2u];
            sA[row][col4 + 3u] = aq.q[qbase + 3u];
            if (hq == 0u) sDa[row][bu_a] = aq.d;
        } else {
            sA[row][col4 + 0u] = 0; sA[row][col4 + 1u] = 0;
            sA[row][col4 + 2u] = 0; sA[row][col4 + 3u] = 0;
            if (hq == 0u) sDa[row][bu_a] = 0.0f;
        }

        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t bidx = s * 16u + bgrp;
            const uint32_t br   = bidx >> 1;
            const uint32_t bu   = bidx & 1u;
            const uint32_t gn   = n0 + br;
            if (gn < N) {
                const uint8_t* bp = B + static_cast<std::size_t>(gn) * row_bytes +
                                    static_cast<std::size_t>(u0 + bu) * 34u;
                sB[br][(bu << 3) + bg] = static_cast<int32_t>(q6k_ld_u32_aligned2(bp + 2u + (bg << 2)));
                if (bg == 0u) sDb[br][bu] = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
            } else {
                sB[br][(bu << 3) + bg] = 0;
                if (bg == 0u) sDb[br][bu] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kb = 0u; kb < 2u; ++kb) {
            const uint32_t kbase = kb << 3;
            const uint32_t a0 = static_cast<uint32_t>(sA[row0][kbase + tig]);
            const uint32_t a1 = static_cast<uint32_t>(sA[row1][kbase + tig]);
            const uint32_t a2 = static_cast<uint32_t>(sA[row0][kbase + 4u + tig]);
            const uint32_t a3 = static_cast<uint32_t>(sA[row1][kbase + 4u + tig]);
            const float da0 = sDa[row0][kb];
            const float da1 = sDa[row1][kb];
            #pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                const uint32_t nbase = wx * 16u + nt * 8u;
                const uint32_t b0 = static_cast<uint32_t>(sB[nbase + grp][kbase + tig]);
                const uint32_t b1 = static_cast<uint32_t>(sB[nbase + grp][kbase + 4u + tig]);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1),
                      "r"(0), "r"(0), "r"(0), "r"(0));
                const float db0 = sDb[nbase + tig * 2u + 0u][kb];
                const float db1 = sDb[nbase + tig * 2u + 1u][kb];
                acc[nt][0] = fmaf(static_cast<float>(d0), da0 * db0, acc[nt][0]);
                acc[nt][1] = fmaf(static_cast<float>(d1), da0 * db1, acc[nt][1]);
                acc[nt][2] = fmaf(static_cast<float>(d2), da1 * db0, acc[nt][2]);
                acc[nt][3] = fmaf(static_cast<float>(d3), da1 * db1, acc[nt][3]);
            }
        }
        __syncthreads();
    }

    const uint32_t gm0 = m0 + row0;
    const uint32_t gm1 = m0 + row1;
    #pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
        const uint32_t gn0 = n0 + wx * 16u + nt * 8u + tig * 2u;
        const uint32_t gn1 = gn0 + 1u;
        if (gm0 < M) {
            if (gn0 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm0) * N + gn0;
                const float val = alpha * acc[nt][0];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
            if (gn1 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm0) * N + gn1;
                const float val = alpha * acc[nt][1];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
        if (gm1 < M) {
            if (gn0 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm1) * N + gn0;
                const float val = alpha * acc[nt][2];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
            if (gn1 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm1) * N + gn1;
                const float val = alpha * acc[nt][3];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
    }
#else
    (void)AQ8; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

template <typename StreamT>
inline void launch_q8_0_int8_mma_preq(StreamT stream, const RadGgmlQ8_1* AQ8, const uint8_t* B,
                                      float* C, uint32_t M, uint32_t N, uint32_t K,
                                      std::size_t rb, float alpha, float beta) {
    if (M < 48u || N < 64u) {
        const uint32_t gy = (M + 31u) / 32u;
        const uint32_t gx = (N + 31u) / 32u;
        uint32_t sk = 1u;
#if defined(__CUDACC__)
        if (beta == 0.0f && (gx * gy) < 84u && K >= 512u) {
            const uint32_t max_sk = std::min<uint32_t>(8u, K >> 7);
            sk = std::min<uint32_t>(max_sk, (84u + gx * gy - 1u) / (gx * gy));
            if (sk > 1u) {
                cudaMemsetAsync(C, 0, static_cast<std::size_t>(M) * N * sizeof(float), stream);
            }
        }
#endif
        const dim3 g32(gy, gx, sk);
        k_q8_0_cuda_int8_mma_32x32<<<g32, 128u, 0, stream>>>(AQ8, B, C, M, N, K, rb, alpha, beta);
        return;
    }
    if (M >= 128u && N >= 256u) {
        const uint32_t gy = (M + 127u) / 128u;
        const uint32_t gx = (N + 63u) / 64u;
        uint32_t sk = 1u;
#if defined(__CUDACC__)
        if (beta == 0.0f && (gx * gy) < 84u && K >= 512u) {
            const uint32_t max_sk = std::min<uint32_t>(8u, K >> 7);
            sk = std::min<uint32_t>(max_sk, (84u + gx * gy - 1u) / (gx * gy));
            if (sk > 1u) {
                cudaMemsetAsync(C, 0, static_cast<std::size_t>(M) * N * sizeof(float), stream);
            }
        }
#endif
        const dim3 g128(gy, gx, sk);
        k_q8_0_cuda_int8_mma_128x64<<<g128, 256u, 0, stream>>>(AQ8, B, C, M, N, K, rb, alpha, beta);
        return;
    }
    const uint32_t gy = (M + 63u) / 64u;
    const uint32_t gx = (N + 63u) / 64u;
    uint32_t sk = 1u;
#if defined(__CUDACC__)
    if (beta == 0.0f && (gx * gy) < 84u && K >= 512u) {
        const uint32_t max_sk = std::min<uint32_t>(8u, K >> 7);
        sk = std::min<uint32_t>(max_sk, (84u + gx * gy - 1u) / (gx * gy));
        if (sk > 1u) {
            cudaMemsetAsync(C, 0, static_cast<std::size_t>(M) * N * sizeof(float), stream);
        }
    }
#endif
    const dim3 g64(gy, gx, sk);
    k_q8_0_cuda_int8_mma_64x64<<<g64, 256u, 0, stream>>>(AQ8, B, C, M, N, K, rb, alpha, beta);
}

// ============================================================================
// 2f. Ultra-Fast Blackwell Tensor Core WMMA Prefill for Q8_0 (K_tile = 64)
//     - k_q8_0_cuda_wmma_64x64: 256 threads, 64x64 tile (8 threads cooperate per 34B Q8_0 block!)
//     - k_q8_0_cuda_wmma_32x32: 128 threads, 32x32 tile + optional Split-K (gridDim.z) to saturate
//       all 84+ SMs on small-M / narrow-N layers (HC down 260x8192, shexp 512x2048, wk/wv 512x2048)!
// ============================================================================
__global__ void __launch_bounds__(256)
k_q8_0_cuda_wmma_64x64(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                       uint32_t M, uint32_t N, uint32_t K, std::size_t row_bytes, float alpha, float beta) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t wy   = warp >> 1;   // 0..3 -> 16 M rows
    const uint32_t wx   = warp & 1u;   // 0..1 -> 32 N cols (2x 16x16 fragments)

    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t total_p = K >> 6;
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t p_beg = (total_p * kz) / sk;
    const uint32_t p_end = (total_p * (kz + 1u)) / sk;

    union alignas(16) SmemQ8_64 {
        struct {
            half A[64][72];
            half B[64][72];
        } ab;
        float C[64][64];
    };
    __shared__ SmemQ8_64 smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    const uint32_t grp = tid >> 3;   // 0..31 -> 32 Q8_0 blocks in parallel per pass
    const uint32_t g   = tid & 7u;   // 0..7  -> 4 contiguous int8s per thread (100% coalesced!)

    for (uint32_t p = p_beg; p < p_end; ++p) {
        const uint32_t k0 = p << 6;
        const uint32_t u0 = p << 1;

        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t f4_idx = s * 256u + tid;
            const uint32_t ar = f4_idx >> 4;
            const uint32_t ac = (f4_idx & 15u) << 2;
            const uint32_t gm = m0 + ar;
            if (gm < M) {
                const float4 v = *reinterpret_cast<const float4*>(
                    A + static_cast<std::size_t>(gm) * K + k0 + ac);
                *reinterpret_cast<half2*>(&smem.ab.A[ar][ac + 0u]) = __floats2half2_rn(v.x, v.y);
                *reinterpret_cast<half2*>(&smem.ab.A[ar][ac + 2u]) = __floats2half2_rn(v.z, v.w);
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                *reinterpret_cast<half2*>(&smem.ab.A[ar][ac + 0u]) = z2;
                *reinterpret_cast<half2*>(&smem.ab.A[ar][ac + 2u]) = z2;
            }
        }

        // 128 Q8_0 blocks (64 rows x 2 blocks) decoded cooperatively across 4 passes of 32 blocks!
        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t bidx = s * 32u + grp;
            const uint32_t br   = bidx >> 1;
            const uint32_t bu   = bidx & 1u;
            const uint32_t col  = (bu << 5) + (g << 2);
            const uint32_t gn   = n0 + br;
            if (gn < N) {
                const uint8_t* bp = B + static_cast<std::size_t>(gn) * row_bytes +
                                    static_cast<std::size_t>(u0 + bu) * 34u;
                const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
                const uint32_t wp = q6k_ld_u32_aligned2(bp + 2u + (g << 2));
                *reinterpret_cast<half2*>(&smem.ab.B[br][col + 0u]) = __floats2half2_rn(
                    d * static_cast<float>(static_cast<int8_t>(wp & 0xFFu)),
                    d * static_cast<float>(static_cast<int8_t>((wp >> 8) & 0xFFu)));
                *reinterpret_cast<half2*>(&smem.ab.B[br][col + 2u]) = __floats2half2_rn(
                    d * static_cast<float>(static_cast<int8_t>((wp >> 16) & 0xFFu)),
                    d * static_cast<float>(static_cast<int8_t>(wp >> 24)));
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                *reinterpret_cast<half2*>(&smem.ab.B[br][col + 0u]) = z2;
                *reinterpret_cast<half2*>(&smem.ab.B[br][col + 2u]) = z2;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0; ks < 64u; ks += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::load_matrix_sync(af, &smem.ab.A[wy * 16u][ks], 72);
            #pragma unroll
            for (uint32_t nt = 0; nt < 2u; ++nt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
                wmma::load_matrix_sync(bf, &smem.ab.B[wx * 32u + nt * 16u][ks], 72);
                wmma::mma_sync(c_frag[nt], af, bf, c_frag[nt]);
            }
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.C[wy * 16u][wx * 32u],       c_frag[0], 64, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.C[wy * 16u][wx * 32u + 16u], c_frag[1], 64, wmma::mem_row_major);
    __syncthreads();

    #pragma unroll
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        const uint32_t r = idx >> 6;
        const uint32_t c = idx & 63u;
        const uint32_t gm = m0 + r;
        const uint32_t gn = n0 + c;
        if (gm < M && gn < N) {
            const std::size_t oi = static_cast<std::size_t>(gm) * N + gn;
            const float val = alpha * smem.C[r][c];
            if (sk > 1u) {
                atomicAdd(&C[oi], val);
            } else {
                C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

__global__ void __launch_bounds__(128)
k_q8_0_cuda_wmma_32x32(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                       uint32_t M, uint32_t N, uint32_t K, std::size_t row_bytes, float alpha, float beta) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t wy   = warp >> 1;   // 0..1 -> 16 M rows
    const uint32_t wx   = warp & 1u;   // 0..1 -> 16 N cols

    const uint32_t n0 = blockIdx.x * 32u;
    const uint32_t m0 = blockIdx.y * 32u;
    const uint32_t total_p = K >> 6;
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t p_beg = (total_p * kz) / sk;
    const uint32_t p_end = (total_p * (kz + 1u)) / sk;

    union alignas(16) SmemQ8_32 {
        struct {
            half A[32][72];
            half B[32][72];
        } ab;
        float C[32][32];
    };
    __shared__ SmemQ8_32 smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    const uint32_t grp = tid >> 3;   // 0..15 -> 16 Q8_0 blocks/pass
    const uint32_t g   = tid & 7u;   // 0..7  -> 4 contiguous int8s

    for (uint32_t p = p_beg; p < p_end; ++p) {
        const uint32_t k0 = p << 6;
        const uint32_t u0 = p << 1;

        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t f4_idx = s * 128u + tid;  // 0..511 (32 rows * 16 float4s)
            const uint32_t ar = f4_idx >> 4;
            const uint32_t ac = (f4_idx & 15u) << 2;
            const uint32_t gm = m0 + ar;
            if (gm < M) {
                const float4 v = *reinterpret_cast<const float4*>(
                    A + static_cast<std::size_t>(gm) * K + k0 + ac);
                *reinterpret_cast<half2*>(&smem.ab.A[ar][ac + 0u]) = __floats2half2_rn(v.x, v.y);
                *reinterpret_cast<half2*>(&smem.ab.A[ar][ac + 2u]) = __floats2half2_rn(v.z, v.w);
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                *reinterpret_cast<half2*>(&smem.ab.A[ar][ac + 0u]) = z2;
                *reinterpret_cast<half2*>(&smem.ab.A[ar][ac + 2u]) = z2;
            }
        }

        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t bidx = s * 16u + grp;  // 0..63 (32 rows * 2 blocks)
            const uint32_t br   = bidx >> 1;
            const uint32_t bu   = bidx & 1u;
            const uint32_t col  = (bu << 5) + (g << 2);
            const uint32_t gn   = n0 + br;
            if (gn < N) {
                const uint8_t* bp = B + static_cast<std::size_t>(gn) * row_bytes +
                                    static_cast<std::size_t>(u0 + bu) * 34u;
                const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
                const uint32_t wp = q6k_ld_u32_aligned2(bp + 2u + (g << 2));
                *reinterpret_cast<half2*>(&smem.ab.B[br][col + 0u]) = __floats2half2_rn(
                    d * static_cast<float>(static_cast<int8_t>(wp & 0xFFu)),
                    d * static_cast<float>(static_cast<int8_t>((wp >> 8) & 0xFFu)));
                *reinterpret_cast<half2*>(&smem.ab.B[br][col + 2u]) = __floats2half2_rn(
                    d * static_cast<float>(static_cast<int8_t>((wp >> 16) & 0xFFu)),
                    d * static_cast<float>(static_cast<int8_t>(wp >> 24)));
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                *reinterpret_cast<half2*>(&smem.ab.B[br][col + 0u]) = z2;
                *reinterpret_cast<half2*>(&smem.ab.B[br][col + 2u]) = z2;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0; ks < 64u; ks += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
            wmma::load_matrix_sync(af, &smem.ab.A[wy * 16u][ks], 72);
            wmma::load_matrix_sync(bf, &smem.ab.B[wx * 16u][ks], 72);
            wmma::mma_sync(c_frag, af, bf, c_frag);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.C[wy * 16u][wx * 16u], c_frag, 32, wmma::mem_row_major);
    __syncthreads();

    #pragma unroll
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t r = idx >> 5;
        const uint32_t c = idx & 31u;
        const uint32_t gm = m0 + r;
        const uint32_t gn = n0 + c;
        if (gm < M && gn < N) {
            const std::size_t oi = static_cast<std::size_t>(gm) * N + gn;
            const float val = alpha * smem.C[r][c];
            if (sk > 1u) {
                atomicAdd(&C[oi], val);
            } else {
                C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

// ============================================================================
// 2g. Ultra-Fast Blackwell Tensor Core WMMA Prefill for Q5_K (K_tile = 64, 64x64 tile)
// ============================================================================
__global__ void __launch_bounds__(256)
k_q5k_cuda_wmma_prefill(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                        uint32_t M, uint32_t N, uint32_t K, std::size_t row_bytes, float alpha, float beta) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t wy   = warp >> 1;
    const uint32_t wx   = warp & 1u;

    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t n_pairs = K >> 6;

    union alignas(16) SmemQ5K {
        struct {
            half A[64][72];
            half B[64][72];
        } ab;
        float C[64][64];
    };
    __shared__ SmemQ5K smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    const uint32_t br  = tid >> 2;
    const uint32_t sub = tid & 3u;
    const uint32_t gn_b = n0 + br;
    const uint8_t* b_row = (gn_b < N) ? (B + static_cast<std::size_t>(gn_b) * row_bytes) : nullptr;

    for (uint32_t p = 0; p < n_pairs; ++p) {
        const uint32_t k0   = p << 6;
        const uint32_t blk  = p >> 2;
        const uint32_t pair = p & 3u;
        const uint32_t u0   = pair << 1;
        const uint32_t u1   = u0 + 1u;

        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t f4_idx = s * 256u + tid;
            const uint32_t ar = f4_idx >> 4;
            const uint32_t ac = (f4_idx & 15u) << 2;
            const uint32_t gm = m0 + ar;
            if (gm < M) {
                const float4 v = *reinterpret_cast<const float4*>(
                    A + static_cast<std::size_t>(gm) * K + k0 + ac);
                smem.ab.A[ar][ac + 0u] = __float2half(v.x);
                smem.ab.A[ar][ac + 1u] = __float2half(v.y);
                smem.ab.A[ar][ac + 2u] = __float2half(v.z);
                smem.ab.A[ar][ac + 3u] = __float2half(v.w);
            } else {
                smem.ab.A[ar][ac + 0u] = __float2half(0.0f);
                smem.ab.A[ar][ac + 1u] = __float2half(0.0f);
                smem.ab.A[ar][ac + 2u] = __float2half(0.0f);
                smem.ab.A[ar][ac + 3u] = __float2half(0.0f);
            }
        }

        if (b_row) {
            const uint8_t* blk_p = b_row + static_cast<std::size_t>(blk) * 176u;
            const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(blk_p));
            const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(blk_p + 2));
            uint8_t sc0, mn0, sc1, mn1;
            rad_ggml_k4_scale_min(static_cast<int>(u0), blk_p + 4, &sc0, &mn0);
            rad_ggml_k4_scale_min(static_cast<int>(u1), blk_p + 4, &sc1, &mn1);
            const float d0 = d * static_cast<float>(sc0);
            const float m0_v = -dmin * static_cast<float>(mn0);
            const float d1 = d * static_cast<float>(sc1);
            const float m1_v = -dmin * static_cast<float>(mn1);

            const uint32_t* qsp = reinterpret_cast<const uint32_t*>(blk_p + 48 + pair * 32u + sub * 8u);
            const uint32_t* qhp = reinterpret_cast<const uint32_t*>(blk_p + 16 + sub * 8u);
            const uint32_t w0 = qsp[0], w1 = qsp[1];
            const uint32_t h0 = qhp[0], h1 = qhp[1];
            const uint32_t c_lo = sub << 3;
            const uint32_t c_hi = 32u + c_lo;
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t b0 = (w0 >> (j * 8u)) & 0xFFu;
                const uint32_t b1 = (w1 >> (j * 8u)) & 0xFFu;
                const uint32_t hb0 = (h0 >> (j * 8u)) & 0xFFu;
                const uint32_t hb1 = (h1 >> (j * 8u)) & 0xFFu;
                const uint32_t q0_lo = (b0 & 0x0Fu) | (((hb0 >> u0) & 1u) << 4);
                const uint32_t q1_lo = (b1 & 0x0Fu) | (((hb1 >> u0) & 1u) << 4);
                const uint32_t q0_hi = (b0 >> 4)    | (((hb0 >> u1) & 1u) << 4);
                const uint32_t q1_hi = (b1 >> 4)    | (((hb1 >> u1) & 1u) << 4);
                smem.ab.B[br][c_lo + j]      = __float2half(fmaf(d0, static_cast<float>(q0_lo), m0_v));
                smem.ab.B[br][c_lo + 4u + j] = __float2half(fmaf(d0, static_cast<float>(q1_lo), m0_v));
                smem.ab.B[br][c_hi + j]      = __float2half(fmaf(d1, static_cast<float>(q0_hi), m1_v));
                smem.ab.B[br][c_hi + 4u + j] = __float2half(fmaf(d1, static_cast<float>(q1_hi), m1_v));
            }
        } else {
            const uint32_t c_lo = sub << 3;
            const uint32_t c_hi = 32u + c_lo;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                smem.ab.B[br][c_lo + j] = __float2half(0.0f);
                smem.ab.B[br][c_hi + j] = __float2half(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0; ks < 64u; ks += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::load_matrix_sync(af, &smem.ab.A[wy * 16u][ks], 72);
            #pragma unroll
            for (uint32_t nt = 0; nt < 2u; ++nt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
                wmma::load_matrix_sync(bf, &smem.ab.B[wx * 32u + nt * 16u][ks], 72);
                wmma::mma_sync(c_frag[nt], af, bf, c_frag[nt]);
            }
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.C[wy * 16u][wx * 32u],       c_frag[0], 64, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.C[wy * 16u][wx * 32u + 16u], c_frag[1], 64, wmma::mem_row_major);
    __syncthreads();

    #pragma unroll
    for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
        const uint32_t r = idx >> 6;
        const uint32_t c = idx & 63u;
        const uint32_t gm = m0 + r;
        const uint32_t gn = n0 + c;
        if (gm < M && gn < N) {
            const std::size_t oi = static_cast<std::size_t>(gm) * N + gn;
            float val = alpha * smem.C[r][c];
            if (beta != 0.0f) val += beta * C[oi];
            C[oi] = val;
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

__global__ void __launch_bounds__(128)
k_gemm_dense_cuda_wmma(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                       uint32_t M, uint32_t N, uint32_t K, uint32_t b_dtype, float alpha, float beta) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t wy   = warp >> 1;
    const uint32_t wx   = warp & 1u;

    const uint32_t n0 = blockIdx.x * 32u;
    const uint32_t m0 = blockIdx.y * 32u;
    const uint32_t n_units = K >> 5;

    __shared__ alignas(16) half  s_A[32][32];
    __shared__ alignas(16) half  s_B[32][32];
    __shared__ alignas(16) float s_C[32][32];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t k0 = u << 5;
        #pragma unroll
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t r = idx >> 5;
            const uint32_t c = idx & 31u;
            const uint32_t gm = m0 + r;
            s_A[r][c] = (gm < M) ? __float2half(A[static_cast<std::size_t>(gm) * K + k0 + c]) : __float2half(0.0f);

            const uint32_t gn = n0 + r;
            float bv = 0.0f;
            if (gn < N) {
                if (b_dtype == 1u) {
                    bv = rad_ggml_f16_to_f32(reinterpret_cast<const uint16_t*>(B)[static_cast<std::size_t>(gn) * K + k0 + c]);
                } else if (b_dtype == 2u) {
                    bv = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(B)[static_cast<std::size_t>(gn) * K + k0 + c]);
                } else if (b_dtype == 7u) {
                    bv = fp8_e4m3_to_f32(B[static_cast<std::size_t>(gn) * K + k0 + c]);
                } else if (b_dtype == 8u) {
                    const uint8_t* bp = B + (static_cast<std::size_t>(gn) * n_units + u) * 17u;
                    const float d = e8m0_to_f32_half_gpu(bp[0]);
                    const uint8_t pk = bp[1u + (c & 15u)];
                    const int8_t qv = mxfp4_nib_to_i8((c < 16u) ? (pk & 0x0Fu) : (pk >> 4u));
                    bv = static_cast<float>(qv) * d;
                } else if (b_dtype == 11u) {
                    const std::size_t rb = (K >> 1u) + (K >> 4u);
                    const uint8_t* rp = B + static_cast<std::size_t>(gn) * rb;
                    const uint32_t kc = k0 + c;
                    const uint8_t pk = rp[kc >> 1u];
                    const float d = 0.5f * fp8_e4m3_to_f32(rp[(K >> 1u) + (kc >> 4u)]);
                    bv = static_cast<float>(mxfp4_nib_to_i8((kc & 1u) ? (pk >> 4u) : (pk & 0x0Fu))) * d;
                } else if (b_dtype == 10u) {
                    const std::size_t rb = K + (K >> 5u);
                    const uint8_t* rp = B + static_cast<std::size_t>(gn) * rb;
                    const uint32_t kc = k0 + c;
                    const uint8_t e8 = rp[K + (kc >> 5u)];
                    const float d = (e8 == 0xFFu) ? 0.0f : (2.0f * e8m0_to_f32_half_gpu(e8));
                    bv = fp8_e4m3_to_f32(rp[kc]) * d;
                } else if (b_dtype == 12u) {
                    bv = static_cast<float>(reinterpret_cast<const int8_t*>(B)[static_cast<std::size_t>(gn) * K + k0 + c]);
                }
            }
            s_B[r][c] = __float2half(bv);
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0, b1;
        wmma::load_matrix_sync(a0, &s_A[wy * 16u][0], 32);
        wmma::load_matrix_sync(b0, &s_B[wx * 16u][0], 32);
        wmma::mma_sync(c_frag, a0, b0, c_frag);
        wmma::load_matrix_sync(a1, &s_A[wy * 16u][16], 32);
        wmma::load_matrix_sync(b1, &s_B[wx * 16u][16], 32);
        wmma::mma_sync(c_frag, a1, b1, c_frag);
        __syncthreads();
    }

    wmma::store_matrix_sync(&s_C[wy * 16u][wx * 16u], c_frag, 32, wmma::mem_row_major);
    __syncthreads();

    #pragma unroll
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t r = idx >> 5;
        const uint32_t c = idx & 31u;
        const uint32_t gm = m0 + r;
        const uint32_t gn = n0 + c;
        if (gm < M && gn < N) {
            const std::size_t oi = static_cast<std::size_t>(gm) * N + gn;
            float val = alpha * s_C[r][c];
            if (beta != 0.0f) val += beta * C[oi];
            C[oi] = val;
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)b_dtype; (void)alpha; (void)beta;
#endif
}

// ============================================================================
// 3. Exact F32 Batched 4-Row GEMV for I-Quant Lattice Formats (IQ1/2/3)
// ============================================================================
template <int T>
__global__ void __launch_bounds__(256)
k_ggml_gemv_f32(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                uint32_t M, uint32_t N, uint32_t K, std::size_t row_bytes, float alpha, float beta) {
    constexpr int kRowsPass = 4;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t n_col = blockIdx.x * 8u + static_cast<uint32_t>(warp);
    const int n_units = static_cast<int>(K >> 5);
    const uint8_t* w_row = (n_col < N) ? (B + static_cast<std::size_t>(n_col) * row_bytes) : nullptr;

    __shared__ float smem_x[kRowsPass][32 * 32];

    for (uint32_t m0 = 0; m0 < M; m0 += kRowsPass) {
        const int mp = static_cast<int>((M - m0 < kRowsPass) ? (M - m0) : kRowsPass);
        float acc[kRowsPass];
        #pragma unroll
        for (int r = 0; r < kRowsPass; ++r) acc[r] = 0.0f;

        for (int u0 = 0; u0 < n_units; u0 += 32) {
            const int chunk_elems = ((n_units - u0 < 32) ? (n_units - u0) : 32) * 32;
            for (int r = 0; r < mp; ++r) {
                const float* ap = A + static_cast<std::size_t>(m0 + r) * K + static_cast<std::size_t>(u0) * 32u;
                for (int k = tid; k < chunk_elems; k += 256) smem_x[r][k] = ap[k];
            }
            __syncthreads();

            if (w_row && (u0 + lane) < n_units) {
                float wv[32];
                rad_ggml_decode32<T>(w_row, u0 + lane, wv);
                for (int r = 0; r < mp; ++r) {
                    const float* xp = &smem_x[r][lane * 32];
                    float s = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) s = fmaf(wv[j], xp[j], s);
                    acc[r] += s;
                }
            }
            __syncthreads();
        }

        if (n_col < N) {
            for (int r = 0; r < mp; ++r) {
                const float sum = subwarp32_sum(acc[r]);
                if (lane == 0) {
                    const std::size_t oi = static_cast<std::size_t>(m0 + r) * N + n_col;
                    float val = alpha * sum;
                    if (beta != 0.0f) val += beta * C[oi];
                    C[oi] = val;
                }
            }
        }
    }
}

// ============================================================================
// 4. F16 / BF16 / FP8_E4M3 / MXFP4 Non-GGML Quantized GEMM (4-row batched)
//    b_dtype: 1=F16, 2=BF16, 7=FP8_E4M3, 8=MXFP4
// ============================================================================
__global__ void __launch_bounds__(256)
k_gemm_dense_lowp(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                  uint32_t M, uint32_t N, uint32_t K, uint32_t b_dtype, float alpha, float beta) {
    constexpr int kRowsPass = 4;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t col = blockIdx.x * 8u + static_cast<uint32_t>(warp);
    if (col >= N) return;

    for (uint32_t m0 = 0; m0 < M; m0 += kRowsPass) {
        const int mp = static_cast<int>((M - m0 < kRowsPass) ? (M - m0) : kRowsPass);
        float acc[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (b_dtype == 1u) {
            const auto* brow = reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(col) * K;
            for (uint32_t k = static_cast<uint32_t>(lane); k < K; k += 32u) {
                const float bv = rad_ggml_f16_to_f32(brow[k]);
                for (int r = 0; r < mp; ++r) acc[r] = fmaf(A[static_cast<std::size_t>(m0 + r) * K + k], bv, acc[r]);
            }
        } else if (b_dtype == 2u) {
            const auto* brow = reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(col) * K;
            for (uint32_t k = static_cast<uint32_t>(lane); k < K; k += 32u) {
                const float bv = bf16_bits_to_f32(brow[k]);
                for (int r = 0; r < mp; ++r) acc[r] = fmaf(A[static_cast<std::size_t>(m0 + r) * K + k], bv, acc[r]);
            }
        } else if (b_dtype == 7u) {
            const uint8_t* brow = B + static_cast<std::size_t>(col) * K;
            for (uint32_t k = static_cast<uint32_t>(lane); k < K; k += 32u) {
                const float bv = fp8_e4m3_to_f32(brow[k]);
                for (int r = 0; r < mp; ++r) acc[r] = fmaf(A[static_cast<std::size_t>(m0 + r) * K + k], bv, acc[r]);
            }
        } else if (b_dtype == 8u) {
            const uint32_t nb = K >> 5;
            const uint8_t* brow = B + static_cast<std::size_t>(col) * nb * 17u;
            for (uint32_t blk = static_cast<uint32_t>(lane); blk < nb; blk += 32u) {
                const uint8_t* bp = brow + blk * 17u;
                const float d = e8m0_to_f32_half_gpu(bp[0]);
                float s[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t pk = bp[1u + j];
                    const float q0 = static_cast<float>(mxfp4_nib_to_i8(pk & 0x0Fu));
                    const float q1 = static_cast<float>(mxfp4_nib_to_i8(pk >> 4u));
                    const uint32_t k0 = (blk << 5u) + j;
                    const uint32_t k1 = k0 + 16u;
                    for (int r = 0; r < mp; ++r) {
                        const float* ar = A + static_cast<std::size_t>(m0 + r) * K;
                        s[r] = fmaf(ar[k0], q0, fmaf(ar[k1], q1, s[r]));
                    }
                }
                for (int r = 0; r < mp; ++r) acc[r] = fmaf(s[r], d, acc[r]);
            }
        } else if (b_dtype == 11u) {
            const uint32_t nb16 = K >> 4u;
            const std::size_t rb = (K >> 1u) + nb16;
            const uint8_t* nib_row = B + static_cast<std::size_t>(col) * rb;
            const uint8_t* sc_row  = nib_row + (K >> 1u);
            for (uint32_t blk = static_cast<uint32_t>(lane); blk < nb16; blk += 32u) {
                const float d = 0.5f * fp8_e4m3_to_f32(sc_row[blk]);
                const uint8_t* bp = nib_row + static_cast<std::size_t>(blk) * 8u;
                float s[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint8_t pk = bp[j];
                    const float q0 = static_cast<float>(mxfp4_nib_to_i8(pk & 0x0Fu));
                    const float q1 = static_cast<float>(mxfp4_nib_to_i8(pk >> 4u));
                    const uint32_t k0 = (blk << 4u) + (j << 1u);
                    for (int r = 0; r < mp; ++r) {
                        const float* ar = A + static_cast<std::size_t>(m0 + r) * K;
                        s[r] = fmaf(ar[k0], q0, fmaf(ar[k0 + 1u], q1, s[r]));
                    }
                }
                for (int r = 0; r < mp; ++r) acc[r] = fmaf(s[r], d, acc[r]);
            }
        } else if (b_dtype == 10u) {
            const uint32_t nb32 = K >> 5u;
            const std::size_t rb = K + nb32;
            const uint8_t* w_row  = B + static_cast<std::size_t>(col) * rb;
            const uint8_t* sc_row = w_row + K;
            for (uint32_t blk = static_cast<uint32_t>(lane); blk < nb32; blk += 32u) {
                const uint8_t e8 = sc_row[blk];
                const float d = (e8 == 0xFFu) ? 0.0f : (2.0f * e8m0_to_f32_half_gpu(e8));
                const uint8_t* wp = w_row + static_cast<std::size_t>(blk) * 32u;
                float s[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const float bv = fp8_e4m3_to_f32(wp[j]);
                    const uint32_t k0 = (blk << 5u) + j;
                    for (int r = 0; r < mp; ++r) {
                        s[r] = fmaf(A[static_cast<std::size_t>(m0 + r) * K + k0], bv, s[r]);
                    }
                }
                for (int r = 0; r < mp; ++r) acc[r] = fmaf(s[r], d, acc[r]);
            }
        } else if (b_dtype == 12u) {
            const int8_t* brow = reinterpret_cast<const int8_t*>(B) + static_cast<std::size_t>(col) * K;
            for (uint32_t k = static_cast<uint32_t>(lane); k < K; k += 32u) {
                const float bv = static_cast<float>(brow[k]);
                for (int r = 0; r < mp; ++r) acc[r] = fmaf(A[static_cast<std::size_t>(m0 + r) * K + k], bv, acc[r]);
            }
        }

        for (int r = 0; r < mp; ++r) {
            const float sum = subwarp32_sum(acc[r]);
            if (lane == 0) {
                const std::size_t oi = static_cast<std::size_t>(m0 + r) * N + col;
                float val = alpha * sum;
                if (beta != 0.0f) val += beta * C[oi];
                C[oi] = val;
            }
        }
    }
}

// 4b. High-Bandwidth Pre-Quantized Q8_1 x MXFP4 Decode GEMV (M == 1, hardware dp4a!)
__global__ void __launch_bounds__(128)
k_gemv_mxfp4_m1(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
                float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    const uint32_t n_units = K >> 5u;
    const uint8_t* w_row = B + static_cast<std::size_t>(n_col) * row_bytes;
    float acc = 0.0f;
    for (uint32_t u = lane; u < n_units; u += 32u) {
        acc += rad_ggml_dot32_mxfp4_q8_1(w_row, u, q8_a[u]);
    }
    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[n_col];
        C[n_col] = val;
    }
}

// ============================================================================
// 5. Universal Embedding Lookup (F32/F16/BF16/FP8/MXFP4 + ALL 19 GGUF Formats)
// ============================================================================
template <int T>
__global__ void k_embedding_ggml(const uint8_t* __restrict__ table, const int32_t* __restrict__ ids,
                                 float* __restrict__ out, uint32_t tokens, uint32_t hidden_dim,
                                 uint32_t vocab_size, std::size_t row_bytes, float scale) {
    const uint32_t unit_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t units_per_tok = hidden_dim >> 5;
    if (unit_idx >= tokens * units_per_tok) return;
    const uint32_t t = unit_idx / units_per_tok;
    const uint32_t u = unit_idx % units_per_tok;
    const int32_t tid = ids[t];
    float* dst = out + (static_cast<std::size_t>(t) * hidden_dim + (u << 5));
    if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) dst[j] = 0.0f;
        return;
    }
    float tmp[32];
    rad_ggml_decode32<T>(table + static_cast<std::size_t>(tid) * row_bytes, static_cast<int>(u), tmp);
    #pragma unroll
    for (int j = 0; j < 32; ++j) dst[j] = tmp[j] * scale;
}

__global__ void k_embedding_dense_lowp(const uint8_t* __restrict__ table, const int32_t* __restrict__ ids,
                                       float* __restrict__ out, uint32_t tokens, uint32_t hidden_dim,
                                       uint32_t vocab_size, uint32_t w_dtype, float scale) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * hidden_dim) return;
    const uint32_t t = idx / hidden_dim;
    const uint32_t d = idx % hidden_dim;
    const int32_t tid = ids[t];
    if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) {
        out[idx] = 0.0f;
        return;
    }
    const uint32_t ut = static_cast<uint32_t>(tid);
    float val = 0.0f;
    if (w_dtype == 0u) {
        val = reinterpret_cast<const float*>(table)[static_cast<std::size_t>(ut) * hidden_dim + d];
    } else if (w_dtype == 1u) {
        val = rad_ggml_f16_to_f32(reinterpret_cast<const uint16_t*>(table)[static_cast<std::size_t>(ut) * hidden_dim + d]);
    } else if (w_dtype == 2u) {
        val = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(table)[static_cast<std::size_t>(ut) * hidden_dim + d]);
    } else if (w_dtype == 7u) {
        val = fp8_e4m3_to_f32(table[static_cast<std::size_t>(ut) * hidden_dim + d]);
    } else if (w_dtype == 8u) {
        const uint32_t nb = hidden_dim >> 5;
        const uint8_t* bp = table + (static_cast<std::size_t>(ut) * nb + (d >> 5)) * 17u;
        const float sc = e8m0_to_f32_half_gpu(bp[0]);
        const uint32_t j = d & 31u;
        const uint8_t pk = bp[1u + (j & 15u)];
        val = static_cast<float>(mxfp4_nib_to_i8((j < 16u) ? (pk & 0x0Fu) : (pk >> 4u))) * sc;
    } else if (w_dtype == 9u) {
        const uint32_t nb = hidden_dim >> 6u;
        const auto* bw = reinterpret_cast<const uint32_t*>(table) + (static_cast<std::size_t>(ut) * nb + (d >> 6u)) * 10u;
        const float d_blk = __uint_as_float(bw[0]);
        const uint32_t j  = d & 63u;
        const uint32_t sb = j >> 4u;
        const float sc    = d_blk * si_nvfp4_e4m3_pos_f32((bw[1] >> (sb * 8u)) & 0xFFu);
        const uint32_t w  = bw[2u + (j >> 3u)];
        val = si_nvfp4_e2m1_f32((w >> ((j & 7u) * 4u)) & 0x0Fu) * sc;
    } else if (w_dtype == 10u) {
        const std::size_t rb = hidden_dim + (hidden_dim >> 5u);
        const uint8_t* rp = table + static_cast<std::size_t>(ut) * rb;
        const uint8_t e8 = rp[hidden_dim + (d >> 5u)];
        const float sc = (e8 == 0xFFu) ? 0.0f : (2.0f * e8m0_to_f32_half_gpu(e8));
        val = fp8_e4m3_to_f32(rp[d]) * sc;
    } else if (w_dtype == 11u) {
        const std::size_t rb = (hidden_dim >> 1u) + (hidden_dim >> 4u);
        const uint8_t* rp = table + static_cast<std::size_t>(ut) * rb;
        const uint8_t pk = rp[d >> 1u];
        const float sc = 0.5f * fp8_e4m3_to_f32(rp[(hidden_dim >> 1u) + (d >> 4u)]);
        val = static_cast<float>(mxfp4_nib_to_i8((d & 1u) ? (pk >> 4u) : (pk & 0x0Fu))) * sc;
    } else if (w_dtype == 12u) {
        val = static_cast<float>(reinterpret_cast<const int8_t*>(table)[static_cast<std::size_t>(ut) * hidden_dim + d]);
    }
    out[idx] = val * scale;
}

// ============================================================================
// 5b. High-Bandwidth Coalesced GGML/FP32 -> FP16 Dequantizers for cuBLAS Prefill
//     Runs at ~800 GB/s on RTX 5080 GDDR7 so dense projections (M >= 32) can
//     execute on cuBLAS sm_120 pipelined Tensor Cores (~95+ TFLOPs, 6-8x faster)!
// ============================================================================
__global__ void __launch_bounds__(256)
k_f32_to_f16(const float* __restrict__ src, half* __restrict__ dst, std::size_t n_elems) {
    const std::size_t idx = (static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x) * 4u;
    if (idx + 3u < n_elems) {
        const float4 v = *reinterpret_cast<const float4*>(src + idx);
        *reinterpret_cast<half2*>(dst + idx + 0u) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<half2*>(dst + idx + 2u) = __floats2half2_rn(v.z, v.w);
    } else {
        for (std::size_t i = idx; i < n_elems && i < idx + 4u; ++i) {
            dst[i] = __float2half(src[i]);
        }
    }
}

__global__ void __launch_bounds__(256)
k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, std::size_t n_elems) {
    const std::size_t idx = (static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x) * 4u;
    auto f32_to_bf16_rne = [](float f) -> uint16_t {
        uint32_t u = __float_as_uint(f);
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
            return static_cast<uint16_t>((u >> 16u) | 0x0040u);
        }
        u += 0x7FFFu + ((u >> 16u) & 1u);
        return static_cast<uint16_t>(u >> 16u);
    };
    if (idx + 3u < n_elems) {
        const float4 v = *reinterpret_cast<const float4*>(src + idx);
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
        *reinterpret_cast<uint32_t*>(dst + idx + 0u) = *reinterpret_cast<const uint32_t*>(&b01);
        *reinterpret_cast<uint32_t*>(dst + idx + 2u) = *reinterpret_cast<const uint32_t*>(&b23);
#else
        const uint32_t p01 = static_cast<uint32_t>(f32_to_bf16_rne(v.x)) | (static_cast<uint32_t>(f32_to_bf16_rne(v.y)) << 16u);
        const uint32_t p23 = static_cast<uint32_t>(f32_to_bf16_rne(v.z)) | (static_cast<uint32_t>(f32_to_bf16_rne(v.w)) << 16u);
        *reinterpret_cast<uint32_t*>(dst + idx + 0u) = p01;
        *reinterpret_cast<uint32_t*>(dst + idx + 2u) = p23;
#endif
    } else {
        for (std::size_t i = idx; i < n_elems && i < idx + 4u; ++i) {
            dst[i] = f32_to_bf16_rne(src[i]);
        }
    }
}

__global__ void __launch_bounds__(256)
k_dequant_bf16_to_f16(const uint16_t* __restrict__ src, half* __restrict__ dst, std::size_t n_elems) {
    const std::size_t idx = (static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x) * 2u;
    if (idx + 1u < n_elems) {
        const float f0 = bf16_bits_to_f32(src[idx + 0u]);
        const float f1 = bf16_bits_to_f32(src[idx + 1u]);
        *reinterpret_cast<half2*>(dst + idx) = __floats2half2_rn(f0, f1);
    } else if (idx < n_elems) {
        dst[idx] = __float2half(bf16_bits_to_f32(src[idx]));
    }
}

// 8 threads per 34-byte Q8_0 block (32 blocks/CTA = 100% coalesced 32B loads + half2 stores!)
__global__ void __launch_bounds__(256)
k_dequant_q8_0_to_f16(const uint8_t* __restrict__ src, half* __restrict__ dst, std::size_t n_blocks) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    const std::size_t blk = tid >> 3;
    const uint32_t g      = static_cast<uint32_t>(tid & 7u);
    if (blk >= n_blocks) return;
    const uint8_t* bp = src + blk * 34u;
    const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
    const uint32_t wp = q6k_ld_u32_aligned2(bp + 2u + (g << 2));
    half* out = dst + (blk << 5) + (g << 2);
    *reinterpret_cast<half2*>(out + 0u) = __floats2half2_rn(
        d * static_cast<float>(static_cast<int8_t>(wp & 0xFFu)),
        d * static_cast<float>(static_cast<int8_t>((wp >> 8) & 0xFFu)));
    *reinterpret_cast<half2*>(out + 2u) = __floats2half2_rn(
        d * static_cast<float>(static_cast<int8_t>((wp >> 16) & 0xFFu)),
        d * static_cast<float>(static_cast<int8_t>(wp >> 24)));
}

// 16 threads per 176-byte Q5_K superblock (4 pairs x 4 threads = 16 halves/thread, coalesced!)
__global__ void __launch_bounds__(256)
k_dequant_q5_k_to_f16(const uint8_t* __restrict__ src, half* __restrict__ dst, std::size_t n_sblks) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    const std::size_t sb  = tid >> 4;
    if (sb >= n_sblks) return;
    const uint32_t pair = static_cast<uint32_t>((tid >> 2) & 3u);
    const uint32_t sub  = static_cast<uint32_t>(tid & 3u);
    const uint32_t u0   = pair << 1;
    const uint32_t u1   = u0 + 1u;

    const uint8_t* bp = src + sb * 176u;
    const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
    const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp + 2));
    uint8_t sc0, mn0, sc1, mn1;
    rad_ggml_k4_scale_min(static_cast<int>(u0), bp + 4, &sc0, &mn0);
    rad_ggml_k4_scale_min(static_cast<int>(u1), bp + 4, &sc1, &mn1);
    const float d0 = d * static_cast<float>(sc0);
    const float m0 = -dmin * static_cast<float>(mn0);
    const float d1 = d * static_cast<float>(sc1);
    const float m1 = -dmin * static_cast<float>(mn1);

    const uint32_t* qp = reinterpret_cast<const uint32_t*>(bp + 48 + pair * 32u + sub * 8u);
    const uint32_t* hp = reinterpret_cast<const uint32_t*>(bp + 16 + sub * 8u);
    const uint32_t w0 = qp[0], w1 = qp[1];
    const uint32_t h0 = hp[0], h1 = hp[1];
    const uint32_t bit_lo = 1u << (pair * 2u);
    const uint32_t bit_hi = 1u << (pair * 2u + 1u);

    half* out_lo = dst + (sb << 8) + pair * 64u + sub * 8u;
    half* out_hi = out_lo + 32u;
    #pragma unroll
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t j0 = g * 2u, j1 = j0 + 1u;
        const uint32_t b00 = (w0 >> (j0 * 8u)) & 0xFFu, b01 = (w0 >> (j1 * 8u)) & 0xFFu;
        const uint32_t b10 = (w1 >> (j0 * 8u)) & 0xFFu, b11 = (w1 >> (j1 * 8u)) & 0xFFu;
        const uint32_t hb00 = (h0 >> (j0 * 8u)) & 0xFFu, hb01 = (h0 >> (j1 * 8u)) & 0xFFu;
        const uint32_t hb10 = (h1 >> (j0 * 8u)) & 0xFFu, hb11 = (h1 >> (j1 * 8u)) & 0xFFu;
        *reinterpret_cast<half2*>(out_lo + j0) = __floats2half2_rn(
            fmaf(d0, static_cast<float>((b00 & 0x0Fu) | ((hb00 & bit_lo) ? 16u : 0u)), m0),
            fmaf(d0, static_cast<float>((b01 & 0x0Fu) | ((hb01 & bit_lo) ? 16u : 0u)), m0));
        *reinterpret_cast<half2*>(out_lo + 4u + j0) = __floats2half2_rn(
            fmaf(d0, static_cast<float>((b10 & 0x0Fu) | ((hb10 & bit_lo) ? 16u : 0u)), m0),
            fmaf(d0, static_cast<float>((b11 & 0x0Fu) | ((hb11 & bit_lo) ? 16u : 0u)), m0));
        *reinterpret_cast<half2*>(out_hi + j0) = __floats2half2_rn(
            fmaf(d1, static_cast<float>((b00 >> 4) | ((hb00 & bit_hi) ? 16u : 0u)), m1),
            fmaf(d1, static_cast<float>((b01 >> 4) | ((hb01 & bit_hi) ? 16u : 0u)), m1));
        *reinterpret_cast<half2*>(out_hi + 4u + j0) = __floats2half2_rn(
            fmaf(d1, static_cast<float>((b10 >> 4) | ((hb10 & bit_hi) ? 16u : 0u)), m1),
            fmaf(d1, static_cast<float>((b11 >> 4) | ((hb11 & bit_hi) ? 16u : 0u)), m1));
    }
}

// 16 threads per 144-byte Q4_K superblock (coalesced uint32 loads + half2 stores!)
__global__ void __launch_bounds__(256)
k_dequant_q4_k_to_f16(const uint8_t* __restrict__ src, half* __restrict__ dst, std::size_t n_sblks) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    const std::size_t sb  = tid >> 4;
    if (sb >= n_sblks) return;
    const uint32_t pair = static_cast<uint32_t>((tid >> 2) & 3u);
    const uint32_t sub  = static_cast<uint32_t>(tid & 3u);
    const uint32_t u0   = pair << 1;
    const uint32_t u1   = u0 + 1u;

    const uint8_t* bp = src + sb * 144u;
    const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
    const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp + 2));
    uint8_t sc0, mn0, sc1, mn1;
    rad_ggml_k4_scale_min(static_cast<int>(u0), bp + 4, &sc0, &mn0);
    rad_ggml_k4_scale_min(static_cast<int>(u1), bp + 4, &sc1, &mn1);
    const float d0 = d * static_cast<float>(sc0);
    const float m0 = -dmin * static_cast<float>(mn0);
    const float d1 = d * static_cast<float>(sc1);
    const float m1 = -dmin * static_cast<float>(mn1);

    const uint32_t* qp = reinterpret_cast<const uint32_t*>(bp + 16 + pair * 32u + sub * 8u);
    const uint32_t w0 = qp[0], w1 = qp[1];
    half* out_lo = dst + (sb << 8) + pair * 64u + sub * 8u;
    half* out_hi = out_lo + 32u;
    #pragma unroll
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t j0 = g * 2u, j1 = j0 + 1u;
        const uint32_t b00 = (w0 >> (j0 * 8u)) & 0xFFu, b01 = (w0 >> (j1 * 8u)) & 0xFFu;
        const uint32_t b10 = (w1 >> (j0 * 8u)) & 0xFFu, b11 = (w1 >> (j1 * 8u)) & 0xFFu;
        *reinterpret_cast<half2*>(out_lo + j0) = __floats2half2_rn(
            fmaf(d0, static_cast<float>(b00 & 0x0Fu), m0),
            fmaf(d0, static_cast<float>(b01 & 0x0Fu), m0));
        *reinterpret_cast<half2*>(out_lo + 4u + j0) = __floats2half2_rn(
            fmaf(d0, static_cast<float>(b10 & 0x0Fu), m0),
            fmaf(d0, static_cast<float>(b11 & 0x0Fu), m0));
        *reinterpret_cast<half2*>(out_hi + j0) = __floats2half2_rn(
            fmaf(d1, static_cast<float>(b00 >> 4), m1),
            fmaf(d1, static_cast<float>(b01 >> 4), m1));
        *reinterpret_cast<half2*>(out_hi + 4u + j0) = __floats2half2_rn(
            fmaf(d1, static_cast<float>(b10 >> 4), m1),
            fmaf(d1, static_cast<float>(b11 >> 4), m1));
    }
}

__global__ void __launch_bounds__(256)
k_dequant_mxfp4_to_f16(const uint8_t* __restrict__ src, half* __restrict__ dst, std::size_t n_blocks) {
    const std::size_t blk = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (blk >= n_blocks) return;
    const uint8_t* bp = src + blk * 17u;
    const float sc = e8m0_to_f32_half_gpu(bp[0]);
    half* out = dst + (blk << 5);
    #pragma unroll
    for (uint32_t j = 0u; j < 16u; j += 2u) {
        const uint8_t p0 = bp[1u + j], p1 = bp[2u + j];
        *reinterpret_cast<half2*>(out + j) = __floats2half2_rn(
            static_cast<float>(mxfp4_nib_to_i8(p0 & 0x0Fu)) * sc,
            static_cast<float>(mxfp4_nib_to_i8(p1 & 0x0Fu)) * sc);
        *reinterpret_cast<half2*>(out + 16u + j) = __floats2half2_rn(
            static_cast<float>(mxfp4_nib_to_i8(p0 >> 4u)) * sc,
            static_cast<float>(mxfp4_nib_to_i8(p1 >> 4u)) * sc);
    }
}

template <int T>
__global__ void __launch_bounds__(256)
k_dequant_ggml_to_f16(const uint8_t* __restrict__ src, half* __restrict__ dst,
                      uint32_t N, uint32_t K, std::size_t row_bytes) {
    const uint32_t n_units = K >> 5;
    const std::size_t uid = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(N) * n_units;
    if (uid >= total) return;
    const uint32_t row = static_cast<uint32_t>(uid / n_units);
    const uint32_t u   = static_cast<uint32_t>(uid % n_units);
    float wv[32];
    rad_ggml_decode32<T>(src + static_cast<std::size_t>(row) * row_bytes, static_cast<int>(u), wv);
    half* out = dst + uid * 32u;
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; j += 2u) {
        *reinterpret_cast<half2*>(out + j) = __floats2half2_rn(wv[j], wv[j + 1u]);
    }
}

__global__ void __launch_bounds__(256)
k_dequant_nvfp4_split_to_f16(const uint8_t* __restrict__ src, half* __restrict__ dst,
                             uint32_t N, uint32_t K) {
    const uint32_t nb16 = K >> 4u;
    const std::size_t total_blks = static_cast<std::size_t>(N) * nb16;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (idx >= total_blks) return;
    const uint32_t row = static_cast<uint32_t>(idx / nb16);
    const uint32_t blk = static_cast<uint32_t>(idx % nb16);
    const std::size_t rb = (K >> 1u) + nb16;
    const uint8_t* rp = src + static_cast<std::size_t>(row) * rb;
    const float sc = 0.5f * fp8_e4m3_to_f32(rp[(K >> 1u) + blk]);
    const uint8_t* bp = rp + static_cast<std::size_t>(blk) * 8u;
    half* out = dst + (static_cast<std::size_t>(row) * K + (static_cast<std::size_t>(blk) << 4u));
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint8_t pk = bp[j];
        const float v0 = static_cast<float>(mxfp4_nib_to_i8(pk & 0x0Fu)) * sc;
        const float v1 = static_cast<float>(mxfp4_nib_to_i8(pk >> 4u)) * sc;
        *reinterpret_cast<half2*>(out + (j << 1u)) = __floats2half2_rn(v0, v1);
    }
}

template <typename StreamT>
inline bool launch_dequant_to_f16(DType dt, StreamT stream, const uint8_t* src, half* dst,
                                  uint32_t N, uint32_t K) {
    const std::size_t total_elems = static_cast<std::size_t>(N) * K;
    if (dt == DType::BF16) {
        const std::size_t pairs = (total_elems + 1u) / 2u;
        k_dequant_bf16_to_f16<<<static_cast<uint32_t>((pairs + 255u) / 256u), 256u, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(src), dst, total_elems);
        return true;
    }
    if (dt == DType::MXFP4 && (K & 31u) == 0u) {
        const std::size_t n_blk = total_elems >> 5;
        k_dequant_mxfp4_to_f16<<<static_cast<uint32_t>((n_blk + 255u) / 256u), 256u, 0, stream>>>(
            src, dst, n_blk);
        return true;
    }
    if (dt == DType::NVFP4 && (K & 63u) == 0u) {
        const std::size_t n_blk = total_elems >> 6;
        k_dequant_nvfp4_to_f16<<<static_cast<uint32_t>((n_blk + 255u) / 256u), 256u, 0, stream>>>(
            src, dst, n_blk);
        return true;
    }
    if (dt == DType::NVFP4_SPLIT && (K & 15u) == 0u) {
        const std::size_t n_blk16 = total_elems >> 4;
        k_dequant_nvfp4_split_to_f16<<<static_cast<uint32_t>((n_blk16 + 255u) / 256u), 256u, 0, stream>>>(
            src, dst, N, K);
        return true;
    }
    const int rad_ty = dtype_to_rad_ggml(dt);
    if (rad_ty < 0 || (K & 31u) != 0u) return false;
    if (rad_ty == RAD_GG_Q8_0) {
        const std::size_t n_blk = total_elems >> 5;
        k_dequant_q8_0_to_f16<<<static_cast<uint32_t>((n_blk * 8u + 255u) / 256u), 256u, 0, stream>>>(
            src, dst, n_blk);
        return true;
    }
    if (rad_ty == RAD_GG_Q5_K && (K & 255u) == 0u) {
        const std::size_t n_sb = total_elems >> 8;
        k_dequant_q5_k_to_f16<<<static_cast<uint32_t>((n_sb * 16u + 255u) / 256u), 256u, 0, stream>>>(
            src, dst, n_sb);
        return true;
    }
    if (rad_ty == RAD_GG_Q4_K && (K & 255u) == 0u) {
        const std::size_t n_sb = total_elems >> 8;
        k_dequant_q4_k_to_f16<<<static_cast<uint32_t>((n_sb * 16u + 255u) / 256u), 256u, 0, stream>>>(
            src, dst, n_sb);
        return true;
    }
    const std::size_t rb = dtype_nbytes(dt, K);
    const std::size_t n_units = total_elems >> 5;
    const uint32_t grd = static_cast<uint32_t>((n_units + 255u) / 256u);

#define SI_DQ16_CASE(ENUM) \
    case ENUM: k_dequant_ggml_to_f16<ENUM><<<grd, 256u, 0, stream>>>(src, dst, N, K, rb); return true;

    switch (rad_ty) {
        SI_DQ16_CASE(RAD_GG_Q4_0)
        SI_DQ16_CASE(RAD_GG_Q4_1)
        SI_DQ16_CASE(RAD_GG_Q5_0)
        SI_DQ16_CASE(RAD_GG_Q5_1)
        SI_DQ16_CASE(RAD_GG_IQ4_NL)
        SI_DQ16_CASE(RAD_GG_Q2_K)
        SI_DQ16_CASE(RAD_GG_Q3_K)
        SI_DQ16_CASE(RAD_GG_Q4_K)
        SI_DQ16_CASE(RAD_GG_Q5_K)
        SI_DQ16_CASE(RAD_GG_Q6_K)
        SI_DQ16_CASE(RAD_GG_IQ4_XS)
        SI_DQ16_CASE(RAD_GG_IQ2_XXS)
        SI_DQ16_CASE(RAD_GG_IQ2_XS)
        SI_DQ16_CASE(RAD_GG_IQ2_S)
        SI_DQ16_CASE(RAD_GG_IQ3_XXS)
        SI_DQ16_CASE(RAD_GG_IQ3_S)
        SI_DQ16_CASE(RAD_GG_IQ1_S)
        SI_DQ16_CASE(RAD_GG_IQ1_M)
        default: return false;
    }
#undef SI_DQ16_CASE
}

// ============================================================================
// 5c. Blackwell sm_120 Native NVFP4 (E2M1 + Swizzled 128x4 UE4M3 Block-16)
//     Direct quantization from FP32 / GGML (Q8_0, Q5_K, Q4_K, MXFP4, etc.)
//     into cublasLtMatmul CUDA_R_4F_E2M1 + CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3!
//     Uses 4x less scratch VRAM than FP16 and executes at ~350-450 TFLOPs on sm_120!
// ============================================================================
__device__ __forceinline__ uint8_t nvfp4_f32_to_ue4m3(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    if (x < 0.015625f) {
        const float sc = x * 512.0f;
        const int fl = static_cast<int>(sc);
        const float fr = sc - static_cast<float>(fl);
        int q = fl + ((fr > 0.5f || (fr == 0.5f && (fl & 1) != 0)) ? 1 : 0);
        if (q < 0) q = 0;
        if (q > 8) q = 8;
        return static_cast<uint8_t>(q);
    }
    const uint32_t bits  = __float_as_uint(x);
    const uint32_t rbits = bits + 0x0007FFFFu + ((bits >> 20u) & 1u);
    const uint32_t exp   = ((rbits >> 23u) & 0xFFu) - 120u;
    const uint32_t man   = (rbits >> 20u) & 7u;
    const uint32_t code  = (exp << 3u) | man;
    return static_cast<uint8_t>(code > 0x7Eu ? 0x7Eu : code);
}

__device__ __forceinline__ float nvfp4_ue4m3_to_f32(uint8_t u) {
    const uint32_t v = u & 0x7Fu;
    const uint32_t e = (v >> 3u) & 0xFu;
    const uint32_t m = v & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23u) | (m << 20u));
}

// Fast 2-instruction Blackwell/Ada hardware conversion of 2 non-negative floats -> 2x UE4M3 + decoded floats!
__device__ __forceinline__ uint16_t nvfp4_pair_f32_to_ue4m3(float a, float b, float& dec_a, float& dec_b) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t packed = 0u;
    uint32_t h2 = 0u;
    asm("{\n\t"
        ".reg .b16 e8x2;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 e8x2, %3, %2;\n\t"
        "cvt.u32.u16 %0, e8x2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, e8x2;\n\t"
        "}"
        : "=r"(packed), "=r"(h2)
        : "f"(a), "f"(b));
    const float2 dec = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    dec_a = dec.x;
    dec_b = dec.y;
    return static_cast<uint16_t>(packed & 0xFFFFu);
#else
    const uint8_t s0 = nvfp4_f32_to_ue4m3(a);
    const uint8_t s1 = nvfp4_f32_to_ue4m3(b);
    dec_a = nvfp4_ue4m3_to_f32(s0);
    dec_b = nvfp4_ue4m3_to_f32(s1);
    return static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8u);
#endif
}

__device__ __forceinline__ uint32_t nvfp4_f32_to_e2m1(float x) {
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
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

__device__ __forceinline__ uint8_t nvfp4_pack_pair(float a, float b) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL)
    uint32_t out = 0u;
    asm("{\n\t"
        ".reg .b8 byte0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n\t"
        "cvt.u32.u8 %0, byte0;\n\t"
        "}"
        : "=r"(out)
        : "f"(a), "f"(b));
    return static_cast<uint8_t>(out & 0xFFu);
#else
    return static_cast<uint8_t>(nvfp4_f32_to_e2m1(a) | (nvfp4_f32_to_e2m1(b) << 4u));
#endif
}

__device__ __forceinline__ uint32_t nvfp4_pack_8(float f0, float f1, float f2, float f3,
                                                 float f4, float f5, float f6, float f7) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL)
    uint32_t out = 0u;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "}"
        : "=r"(out)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
    return out;
#else
    return static_cast<uint32_t>(nvfp4_pack_pair(f0, f1))
         | (static_cast<uint32_t>(nvfp4_pack_pair(f2, f3)) << 8u)
         | (static_cast<uint32_t>(nvfp4_pack_pair(f4, f5)) << 16u)
         | (static_cast<uint32_t>(nvfp4_pack_pair(f6, f7)) << 24u);
#endif
}

// Official NVIDIA Blackwell cublasLt 128x4 swizzled block-scale index (VEC16_UE4M3)
__device__ __forceinline__ std::size_t nvfp4_sf_swizzle_idx(uint32_t row, uint32_t k_sf, uint32_t k_sf_pad) {
    const uint32_t r_tile   = row >> 7u;
    const uint32_t k_tile   = k_sf >> 2u;
    const uint32_t r_loc    = row & 127u;
    const uint32_t row_grp  = r_loc & 31u;
    const uint32_t row_quad = r_loc >> 5u;
    const uint32_t k_loc    = k_sf & 3u;
    return (static_cast<std::size_t>(r_tile) * (k_sf_pad >> 2u) + k_tile) * 512u
         + static_cast<std::size_t>(row_grp) * 16u
         + static_cast<std::size_t>(row_quad) * 4u
         + k_loc;
}

inline std::size_t nvfp4_sf_bytes(uint32_t rows, uint32_t K) noexcept {
    const uint32_t r_pad    = (rows + 127u) & ~127u;
    const uint32_t k_sf     = K >> 4u;
    const uint32_t k_sf_pad = (k_sf + 3u) & ~3u;
    return static_cast<std::size_t>(r_pad) * k_sf_pad;
}

__device__ __forceinline__ void nvfp4_quantize_16(const float v[16], uint8_t* dst8,
                                                  uint8_t* sf_dst, uint32_t row,
                                                  uint32_t k_sf, uint32_t k_sf_pad) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const uint8_t sf_u8 = nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sc_eff  = nvfp4_ue4m3_to_f32(sf_u8);
    const float inv_sc  = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
    sf_dst[nvfp4_sf_swizzle_idx(row, k_sf, k_sf_pad)] = sf_u8;
    const uint32_t w0 = nvfp4_pack_8(
        v[0] * inv_sc, v[1] * inv_sc, v[2] * inv_sc, v[3] * inv_sc,
        v[4] * inv_sc, v[5] * inv_sc, v[6] * inv_sc, v[7] * inv_sc);
    const uint32_t w1 = nvfp4_pack_8(
        v[8] * inv_sc, v[9] * inv_sc, v[10] * inv_sc, v[11] * inv_sc,
        v[12] * inv_sc, v[13] * inv_sc, v[14] * inv_sc, v[15] * inv_sc);
    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst8);
    d32[0] = w0;
    d32[1] = w1;
}

// 1 thread per 16-elem block (vectorized float4 loads -> 8 packed FP4 bytes + swizzled UE4M3 scale,
// zero-pads tail rows up to M_pad and r_pad = ceil(M_pad/128)*128 so Blackwell 128x4 swizzled scales have zero garbage!)
__global__ void __launch_bounds__(256)
k_f32_to_nvfp4_swizzled(const float* __restrict__ src, uint8_t* __restrict__ dst_fp4,
                        uint8_t* __restrict__ dst_sf, uint32_t M, uint32_t M_pad, uint32_t K) {
    const uint32_t k_sf     = K >> 4u;
    const uint32_t k_sf_pad = (k_sf + 3u) & ~3u;
    const uint32_t r_pad    = (M_pad + 127u) & ~127u;
    const std::size_t bid   = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(r_pad) * k_sf_pad;
    if (bid >= total) return;
    const uint32_t row = static_cast<uint32_t>(bid / k_sf_pad);
    const uint32_t blk = static_cast<uint32_t>(bid % k_sf_pad);
    if (row >= M || blk >= k_sf) {
        dst_sf[nvfp4_sf_swizzle_idx(row, blk, k_sf_pad)] = 0u;
        if (row < M_pad && blk < k_sf) {
            const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk) * 8u;
            *reinterpret_cast<uint64_t*>(dst_fp4 + fp4_off) = 0ull;
        }
        return;
    }
    const float4* sp = reinterpret_cast<const float4*>(src + (static_cast<std::size_t>(row) * K) + (blk << 4u));
    float v[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 f = sp[i];
        v[4 * i + 0] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
    }
    const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk) * 8u;
    nvfp4_quantize_16(v, dst_fp4 + fp4_off, dst_sf, row, blk, k_sf_pad);
}

// Division-free 2D grid version of k_f32_to_nvfp4_swizzled: grid = (ceil(k_sf_pad/256), r_pad)
__global__ void __launch_bounds__(256)
k_f32_to_nvfp4_swizzled_2d(const float* __restrict__ src, uint8_t* __restrict__ dst_fp4,
                           uint8_t* __restrict__ dst_sf, uint32_t M, uint32_t M_pad, uint32_t K) {
    const uint32_t k_sf     = K >> 4u;
    const uint32_t k_sf_pad = (k_sf + 3u) & ~3u;
    const uint32_t r_pad    = (M_pad + 127u) & ~127u;
    const uint32_t row      = blockIdx.y;
    const uint32_t blk      = blockIdx.x * 256u + threadIdx.x;
    if (blk >= k_sf_pad || row >= M) return;
    if (blk >= k_sf) {
        for (uint32_t pr = row; pr < r_pad; pr += M) {
            dst_sf[nvfp4_sf_swizzle_idx(pr, blk, k_sf_pad)] = 0u;
        }
        return;
    }
    const float4* sp = reinterpret_cast<const float4*>(src + (static_cast<std::size_t>(row) * K) + (blk << 4u));
    float v[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 f = sp[i];
        v[4 * i + 0] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
    }
    const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk) * 8u;
    nvfp4_quantize_16(v, dst_fp4 + fp4_off, dst_sf, row, blk, k_sf_pad);
    for (uint32_t pr = row + M; pr < r_pad; pr += M) {
        dst_sf[nvfp4_sf_swizzle_idx(pr, blk, k_sf_pad)] = 0u;
        if (pr < M_pad) {
            const std::size_t p_off = (static_cast<std::size_t>(pr) * k_sf + blk) * 8u;
            *reinterpret_cast<uint64_t*>(dst_fp4 + p_off) = 0ull;
        }
    }
}

// Fused SiLU/GELU(gate) * up -> NVFP4 + swizzled UE4M3 (skips intermediate F32 act buffer completely!).
__global__ void __launch_bounds__(256)
k_silu_mul_to_nvfp4_swizzled_2d(const float* __restrict__ gate, const float* __restrict__ up,
                                uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_sf,
                                uint32_t M, uint32_t M_pad, uint32_t K, uint32_t gelu) {
    const uint32_t k_sf     = K >> 4u;
    const uint32_t k_sf_pad = (k_sf + 3u) & ~3u;
    const uint32_t r_pad    = (M_pad + 127u) & ~127u;
    const uint32_t row      = blockIdx.y;
    const uint32_t blk      = blockIdx.x * 256u + threadIdx.x;
    if (blk >= k_sf_pad || row >= M) return;
    if (blk >= k_sf) {
        for (uint32_t pr = row; pr < r_pad; pr += M) {
            dst_sf[nvfp4_sf_swizzle_idx(pr, blk, k_sf_pad)] = 0u;
        }
        return;
    }
    const std::size_t elem_off = static_cast<std::size_t>(row) * K + (blk << 4u);
    const float4* gp = reinterpret_cast<const float4*>(gate + elem_off);
    const float4* up_p = reinterpret_cast<const float4*>(up + elem_off);
    auto act_fn = [gelu](float g, float u) -> float {
        const float ag = gelu
            ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
            : (g / (1.0f + __expf(-g)));
        return ag * u;
    };
    float v[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 gf = gp[i];
        const float4 uf = up_p[i];
        v[4 * i + 0] = act_fn(gf.x, uf.x);
        v[4 * i + 1] = act_fn(gf.y, uf.y);
        v[4 * i + 2] = act_fn(gf.z, uf.z);
        v[4 * i + 3] = act_fn(gf.w, uf.w);
    }
    const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk) * 8u;
    nvfp4_quantize_16(v, dst_fp4 + fp4_off, dst_sf, row, blk, k_sf_pad);
    for (uint32_t pr = row + M; pr < r_pad; pr += M) {
        dst_sf[nvfp4_sf_swizzle_idx(pr, blk, k_sf_pad)] = 0u;
        if (pr < M_pad) {
            const std::size_t p_off = (static_cast<std::size_t>(pr) * k_sf + blk) * 8u;
            *reinterpret_cast<uint64_t*>(dst_fp4 + p_off) = 0ull;
        }
    }
}

// Fast direct Q8_0 -> NVFP4 + swizzled UE4M3 (supports N_pad >= N for N % 16 != 0 e.g. hc_down_inject N=260!)
__global__ void __launch_bounds__(256)
k_dequant_q8_0_to_nvfp4(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst_fp4,
                        uint8_t* __restrict__ dst_sf, uint32_t N, uint32_t N_pad, uint32_t K) {
    const uint32_t k_sf     = K >> 4u;
    const uint32_t k_sf_pad = (k_sf + 3u) & ~3u;
    const uint32_t r_pad    = (N_pad + 127u) & ~127u;
    const std::size_t bid   = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(r_pad) * k_sf_pad;
    if (bid >= total) return;
    const uint32_t row = static_cast<uint32_t>(bid / k_sf_pad);
    const uint32_t blk = static_cast<uint32_t>(bid % k_sf_pad);
    if (row >= N || blk >= k_sf) {
        dst_sf[nvfp4_sf_swizzle_idx(row, blk, k_sf_pad)] = 0u;
        if (row < N_pad && blk < k_sf) {
            const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk) * 8u;
            *reinterpret_cast<uint64_t*>(dst_fp4 + fp4_off) = 0ull;
        }
        return;
    }
    const uint32_t q8_blk = blk >> 1u;
    const uint32_t half16 = blk & 1u;
    const std::size_t rb = static_cast<std::size_t>(K >> 5u) * 34u;
    const uint8_t* bp = src + static_cast<std::size_t>(row) * rb + static_cast<std::size_t>(q8_blk) * 34u;
    const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
    const uint8_t* qp = bp + 2u + (half16 << 4u);
    float v[16];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t wp = q6k_ld_u32_aligned2(qp + (g << 2));
        v[4 * g + 0] = d * static_cast<float>(static_cast<int8_t>(wp & 0xFFu));
        v[4 * g + 1] = d * static_cast<float>(static_cast<int8_t>((wp >> 8) & 0xFFu));
        v[4 * g + 2] = d * static_cast<float>(static_cast<int8_t>((wp >> 16) & 0xFFu));
        v[4 * g + 3] = d * static_cast<float>(static_cast<int8_t>(wp >> 24));
    }
    const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk) * 8u;
    nvfp4_quantize_16(v, dst_fp4 + fp4_off, dst_sf, row, blk, k_sf_pad);
}

// Fast vectorized Q5_K -> NVFP4 + swizzled UE4M3 (8 threads per 176-byte Q5_K superblock = 2x 16-elem NVFP4 blocks/thread!)
__global__ void __launch_bounds__(256)
k_dequant_q5_k_to_nvfp4(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst_fp4,
                        uint8_t* __restrict__ dst_sf, uint32_t N, uint32_t N_pad, uint32_t K) {
    const uint32_t sb_per_row = K >> 8u;
    const uint32_t k_sf       = K >> 4u;
    const uint32_t k_sf_pad   = (k_sf + 3u) & ~3u;
    const uint32_t r_pad      = (N_pad + 127u) & ~127u;
    const std::size_t tid     = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    const std::size_t total_u = static_cast<std::size_t>(r_pad) * (sb_per_row << 3u);
    if (tid >= total_u) return;
    const uint32_t row = static_cast<uint32_t>(tid / (sb_per_row << 3u));
    const uint32_t u   = static_cast<uint32_t>(tid % (sb_per_row << 3u));  // 32-elem sub-block
    const uint32_t blk0 = u << 1u;
    if (row >= N) {
        dst_sf[nvfp4_sf_swizzle_idx(row, blk0 + 0u, k_sf_pad)] = 0u;
        dst_sf[nvfp4_sf_swizzle_idx(row, blk0 + 1u, k_sf_pad)] = 0u;
        if (row < N_pad) {
            const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk0) * 8u;
            *reinterpret_cast<uint64_t*>(dst_fp4 + fp4_off + 0u) = 0ull;
            *reinterpret_cast<uint64_t*>(dst_fp4 + fp4_off + 8u) = 0ull;
        }
        return;
    }
    const uint32_t sb   = u >> 3u;
    const uint32_t usub = u & 7u;
    const uint32_t pair = usub >> 1u;
    const bool is_hi    = (usub & 1u) != 0u;
    const std::size_t rb = static_cast<std::size_t>(sb_per_row) * 176u;
    const uint8_t* bp   = src + static_cast<std::size_t>(row) * rb + static_cast<std::size_t>(sb) * 176u;
    const float d    = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
    const float dmin = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp + 2));
    uint8_t sc, mn;
    rad_ggml_k4_scale_min(static_cast<int>(usub), bp + 4, &sc, &mn);
    const float d_s = d * static_cast<float>(sc);
    const float m_s = -dmin * static_cast<float>(mn);
    const uint32_t hbit = 1u << usub;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(bp + 48 + pair * 32u);
    const uint32_t* hp = reinterpret_cast<const uint32_t*>(bp + 16);

    float v0[16], v1[16];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t w0 = qp[g], w1 = qp[g + 4];
        const uint32_t h0 = hp[g], h1 = hp[g + 4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t sh = static_cast<uint32_t>(b * 8);
            const uint32_t q0 = is_hi ? ((w0 >> (sh + 4u)) & 0x0Fu) : ((w0 >> sh) & 0x0Fu);
            const uint32_t q1 = is_hi ? ((w1 >> (sh + 4u)) & 0x0Fu) : ((w1 >> sh) & 0x0Fu);
            const uint32_t e0 = (((h0 >> sh) & hbit) ? 16u : 0u);
            const uint32_t e1 = (((h1 >> sh) & hbit) ? 16u : 0u);
            v0[g * 4 + b] = fmaf(d_s, static_cast<float>(q0 | e0), m_s);
            v1[g * 4 + b] = fmaf(d_s, static_cast<float>(q1 | e1), m_s);
        }
    }
    const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk0) * 8u;
    nvfp4_quantize_16(v0, dst_fp4 + fp4_off + 0u, dst_sf, row, blk0 + 0u, k_sf_pad);
    nvfp4_quantize_16(v1, dst_fp4 + fp4_off + 8u, dst_sf, row, blk0 + 1u, k_sf_pad);
}

// Generic GGML -> NVFP4 + swizzled UE4M3 (supports N_pad >= N, zero-pads tail rows!)
template <int T>
__global__ void __launch_bounds__(256)
k_dequant_ggml_to_nvfp4(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst_fp4,
                        uint8_t* __restrict__ dst_sf, uint32_t N, uint32_t N_pad, uint32_t K, std::size_t rb) {
    const uint32_t n_units  = K >> 5u;
    const uint32_t k_sf     = K >> 4u;
    const uint32_t k_sf_pad = (k_sf + 3u) & ~3u;
    const uint32_t r_pad    = (N_pad + 127u) & ~127u;
    const std::size_t uid   = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(r_pad) * n_units;
    if (uid >= total) return;
    const uint32_t row  = static_cast<uint32_t>(uid / n_units);
    const uint32_t u    = static_cast<uint32_t>(uid % n_units);
    const uint32_t blk0 = u << 1u;
    if (row >= N) {
        dst_sf[nvfp4_sf_swizzle_idx(row, blk0 + 0u, k_sf_pad)] = 0u;
        dst_sf[nvfp4_sf_swizzle_idx(row, blk0 + 1u, k_sf_pad)] = 0u;
        if (row < N_pad) {
            const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk0) * 8u;
            *reinterpret_cast<uint64_t*>(dst_fp4 + fp4_off + 0u) = 0ull;
            *reinterpret_cast<uint64_t*>(dst_fp4 + fp4_off + 8u) = 0ull;
        }
        return;
    }
    float wv[32];
    rad_ggml_decode32<T>(src + static_cast<std::size_t>(row) * rb, static_cast<int>(u), wv);
    const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk0) * 8u;
    nvfp4_quantize_16(wv,      dst_fp4 + fp4_off + 0u, dst_sf, row, blk0 + 0u, k_sf_pad);
    nvfp4_quantize_16(wv + 16, dst_fp4 + fp4_off + 8u, dst_sf, row, blk0 + 1u, k_sf_pad);
}

__global__ void __launch_bounds__(256)
k_copy_unpad_f32(const float* __restrict__ src, float* __restrict__ dst,
                 uint32_t M, uint32_t N, uint32_t N_pad, float beta) {
    const std::size_t idx   = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(M) * N;
    if (idx >= total) return;
    const uint32_t r = static_cast<uint32_t>(idx / N);
    const uint32_t c = static_cast<uint32_t>(idx % N);
    const float v = src[static_cast<std::size_t>(r) * N_pad + c];
    dst[idx] = (beta != 0.0f) ? (v + beta * dst[idx]) : v;
}

// Exact lossless repack from row-major NVFP4_SPLIT ([N, K/2] nibs + [N, K/16] UE4M3) -> Blackwell swizzled NVFP4!
__global__ void __launch_bounds__(256)
k_repack_nvfp4_split_to_nvfp4(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst_fp4,
                              uint8_t* __restrict__ dst_sf, uint32_t N, uint32_t N_pad, uint32_t K) {
    const uint32_t k_sf     = K >> 4u;
    const uint32_t k_sf_pad = (k_sf + 3u) & ~3u;
    const uint32_t r_pad    = (N_pad + 127u) & ~127u;
    const std::size_t qbytes = K >> 1u;
    const std::size_t rb     = qbytes + k_sf;
    const std::size_t uid    = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    const std::size_t total  = static_cast<std::size_t>(r_pad) * k_sf;
    if (uid >= total) return;
    const uint32_t row = static_cast<uint32_t>(uid / k_sf);
    const uint32_t blk = static_cast<uint32_t>(uid % k_sf);
    if (row >= N) {
        dst_sf[nvfp4_sf_swizzle_idx(row, blk, k_sf_pad)] = 0u;
        if (row < N_pad) {
            *reinterpret_cast<uint64_t*>(dst_fp4 + (static_cast<std::size_t>(row) * k_sf + blk) * 8u) = 0ull;
        }
        return;
    }
    const uint8_t* row_p = src + static_cast<std::size_t>(row) * rb;
    *reinterpret_cast<uint64_t*>(dst_fp4 + (static_cast<std::size_t>(row) * k_sf + blk) * 8u) =
        *reinterpret_cast<const uint64_t*>(row_p + static_cast<std::size_t>(blk) * 8u);
    dst_sf[nvfp4_sf_swizzle_idx(row, blk, k_sf_pad)] = row_p[qbytes + blk];
}

// BlockNVFP4 (40 B / 64 elems, optional per-block f32 d) -> Blackwell swizzled NVFP4!
__global__ void __launch_bounds__(256)
k_dequant_block_nvfp4_to_nvfp4(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst_fp4,
                               uint8_t* __restrict__ dst_sf, uint32_t N, uint32_t N_pad, uint32_t K,
                               uint32_t lossless_uniform) {
    const uint32_t nb64     = K >> 6u;
    const uint32_t k_sf     = K >> 4u;
    const uint32_t k_sf_pad = (k_sf + 3u) & ~3u;
    const uint32_t r_pad    = (N_pad + 127u) & ~127u;
    const std::size_t rb    = static_cast<std::size_t>(nb64) * 40u;
    const std::size_t uid   = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(r_pad) * nb64;
    if (uid >= total) return;
    const uint32_t row  = static_cast<uint32_t>(uid / nb64);
    const uint32_t b64  = static_cast<uint32_t>(uid % nb64);
    const uint32_t blk0 = b64 << 2u;
    if (row >= N) {
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) dst_sf[nvfp4_sf_swizzle_idx(row, blk0 + s, k_sf_pad)] = 0u;
        if (row < N_pad) {
            uint64_t* dp = reinterpret_cast<uint64_t*>(dst_fp4 + (static_cast<std::size_t>(row) * k_sf + blk0) * 8u);
            dp[0] = 0ull; dp[1] = 0ull; dp[2] = 0ull; dp[3] = 0ull;
        }
        return;
    }
    const uint8_t* bp = src + static_cast<std::size_t>(row) * rb + static_cast<std::size_t>(b64) * 40u;
    float d_blk = 1.0f;
    memcpy(&d_blk, bp, sizeof(float));
    const uint8_t* b_sc = bp + 4u;
    const uint8_t* b_qs = bp + 8u;
    const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk0) * 8u;
    if (lossless_uniform || d_blk == 1.0f) {
        const auto* sp64 = reinterpret_cast<const uint64_t*>(b_qs);
        auto* dp64 = reinterpret_cast<uint64_t*>(dst_fp4 + fp4_off);
        dp64[0] = sp64[0]; dp64[1] = sp64[1]; dp64[2] = sp64[2]; dp64[3] = sp64[3];
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) dst_sf[nvfp4_sf_swizzle_idx(row, blk0 + s, k_sf_pad)] = b_sc[s];
        return;
    }
    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const float sc = si_nvfp4_e4m3_pos_f32(b_sc[s]) * d_blk * 0.5f;
        float wv[16];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint8_t packed = b_qs[s * 8u + j];
            wv[j * 2u + 0u] = si_nvfp4_e2m1_x2_f32(packed & 0x0Fu) * sc;
            wv[j * 2u + 1u] = si_nvfp4_e2m1_x2_f32(packed >> 4u)   * sc;
        }
        nvfp4_quantize_16(wv, dst_fp4 + fp4_off + s * 8u, dst_sf, row, blk0 + s, k_sf_pad);
    }
}

inline bool can_dequant_to_nvfp4(DType dt) noexcept {
    if (dt == DType::NVFP4_SPLIT || dt == DType::NVFP4) return true;
    const int rad_ty = dtype_to_rad_ggml(dt);
    switch (rad_ty) {
        case RAD_GG_Q4_0:
        case RAD_GG_Q4_1:
        case RAD_GG_Q5_0:
        case RAD_GG_Q5_1:
        case RAD_GG_Q8_0:
        case RAD_GG_IQ4_NL:
        case RAD_GG_Q2_K:
        case RAD_GG_Q3_K:
        case RAD_GG_Q4_K:
        case RAD_GG_Q5_K:
        case RAD_GG_Q6_K:
        case RAD_GG_IQ4_XS:
        case RAD_GG_IQ3_XXS:
            return true;
        default:
            return false;
    }
}

template <typename StreamT>
inline bool launch_dequant_to_nvfp4(DType dt, StreamT stream, const uint8_t* src,
                                    uint8_t* dst_fp4, uint8_t* dst_sf,
                                    uint32_t N, uint32_t N_pad, uint32_t K,
                                    bool nvfp4_lossless_uniform = false) {
    if ((K & 63u) != 0u) return false;
    const uint32_t r_pad = (N_pad + 127u) & ~127u;
    if (dt == DType::NVFP4_SPLIT) {
        const std::size_t total = static_cast<std::size_t>(r_pad) * (K >> 4u);
        k_repack_nvfp4_split_to_nvfp4<<<static_cast<uint32_t>((total + 255u) / 256u), 256u, 0, stream>>>(
            src, dst_fp4, dst_sf, N, N_pad, K);
        return true;
    }
    if (dt == DType::NVFP4) {
        const std::size_t total = static_cast<std::size_t>(r_pad) * (K >> 6u);
        k_dequant_block_nvfp4_to_nvfp4<<<static_cast<uint32_t>((total + 255u) / 256u), 256u, 0, stream>>>(
            src, dst_fp4, dst_sf, N, N_pad, K, nvfp4_lossless_uniform ? 1u : 0u);
        return true;
    }
    const int rad_ty = dtype_to_rad_ggml(dt);
    if (rad_ty < 0) return false;
    if (rad_ty == RAD_GG_Q8_0) {
        const std::size_t total = si::gpu::nvfp4_sf_bytes(N_pad, K);
        k_dequant_q8_0_to_nvfp4<<<static_cast<uint32_t>((total + 255u) / 256u), 256u, 0, stream>>>(
            src, dst_fp4, dst_sf, N, N_pad, K);
        return true;
    }
    if (rad_ty == RAD_GG_Q5_K && (K & 255u) == 0u) {
        const std::size_t total_u = static_cast<std::size_t>(r_pad) * (K >> 5u);
        k_dequant_q5_k_to_nvfp4<<<static_cast<uint32_t>((total_u + 255u) / 256u), 256u, 0, stream>>>(
            src, dst_fp4, dst_sf, N, N_pad, K);
        return true;
    }
    const std::size_t rb = dtype_nbytes(dt, K);
    const std::size_t n_units = static_cast<std::size_t>(r_pad) * (K >> 5u);
    const uint32_t grd = static_cast<uint32_t>((n_units + 255u) / 256u);

#define SI_DQFP4_CASE(ENUM) \
    case ENUM: k_dequant_ggml_to_nvfp4<ENUM><<<grd, 256u, 0, stream>>>(src, dst_fp4, dst_sf, N, N_pad, K, rb); return true;

    switch (rad_ty) {
        SI_DQFP4_CASE(RAD_GG_Q4_0)
        SI_DQFP4_CASE(RAD_GG_Q4_1)
        SI_DQFP4_CASE(RAD_GG_Q5_0)
        SI_DQFP4_CASE(RAD_GG_Q5_1)
        SI_DQFP4_CASE(RAD_GG_IQ4_NL)
        SI_DQFP4_CASE(RAD_GG_Q2_K)
        SI_DQFP4_CASE(RAD_GG_Q3_K)
        SI_DQFP4_CASE(RAD_GG_Q4_K)
        SI_DQFP4_CASE(RAD_GG_Q5_K)
        SI_DQFP4_CASE(RAD_GG_Q6_K)
        SI_DQFP4_CASE(RAD_GG_IQ4_XS)
        SI_DQFP4_CASE(RAD_GG_IQ3_XXS)
        default: return false;
    }
#undef SI_DQFP4_CASE
}

// ============================================================================
// 6. Portable Launch Helpers (shared by CUDA & HIP backends!)
// ============================================================================

// ============================================================================
// 5. High-Bandwidth Vectorized BF16 / F16 Decode GEMV (128-bit uint4 loads!)
//    Saturates 960 GB/s per 7900 XTX on NemoChonk BF16 trunk, FFN, & 262K lm_head!
//    b_is_bf16: 1=BF16, 0=F16. Requires K % 8 == 0.
// ============================================================================
__global__ void __launch_bounds__(128)
k_gemv_dt16_m1_1row(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                    uint32_t N, uint32_t K, uint32_t b_is_bf16, float alpha, float beta) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col  = blockIdx.x;
    if (col >= N) return;

    const float4* a4 = reinterpret_cast<const float4*>(A);
    const uint4*  b8 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(col) * K);
    const uint32_t k8 = K >> 3u;
    float acc = 0.0f;

    if (b_is_bf16) {
        for (uint32_t i = tid; i < k8; i += 128u) {
            const uint4 bv = b8[i];
            const float4 va0 = a4[i * 2u + 0u];
            const float4 va1 = a4[i * 2u + 1u];
            acc = fmaf(va0.x, bf16_bits_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu)),
                  fmaf(va0.y, bf16_bits_to_f32(static_cast<uint16_t>(bv.x >> 16u)),
                  fmaf(va0.z, bf16_bits_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu)),
                  fmaf(va0.w, bf16_bits_to_f32(static_cast<uint16_t>(bv.y >> 16u)), acc))));
            acc = fmaf(va1.x, bf16_bits_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu)),
                  fmaf(va1.y, bf16_bits_to_f32(static_cast<uint16_t>(bv.z >> 16u)),
                  fmaf(va1.z, bf16_bits_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu)),
                  fmaf(va1.w, bf16_bits_to_f32(static_cast<uint16_t>(bv.w >> 16u)), acc))));
        }
    } else {
        for (uint32_t i = tid; i < k8; i += 128u) {
            const uint4 bv = b8[i];
            const float4 va0 = a4[i * 2u + 0u];
            const float4 va1 = a4[i * 2u + 1u];
            acc = fmaf(va0.x, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu)),
                  fmaf(va0.y, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.x >> 16u)),
                  fmaf(va0.z, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu)),
                  fmaf(va0.w, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.y >> 16u)), acc))));
            acc = fmaf(va1.x, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu)),
                  fmaf(va1.y, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.z >> 16u)),
                  fmaf(va1.z, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu)),
                  fmaf(va1.w, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.w >> 16u)), acc))));
        }
    }
    const float wsum = subwarp32_sum(acc);
    __shared__ float s_w[4];
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    if (tid == 0u) {
        const float tot = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
        float val = alpha * tot;
        if (beta != 0.0f) val += beta * C[col];
        C[col] = val;
    }
}

__global__ void __launch_bounds__(128)
k_gemv_dt16_m1(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
               uint32_t N, uint32_t K, uint32_t b_is_bf16, float alpha, float beta) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col  = blockIdx.x * 4u + warp;
    if (col >= N) return;

    const float4* a4 = reinterpret_cast<const float4*>(A);
    const uint4*  b8 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(col) * K);
    const uint32_t k8 = K >> 3u;
    float acc = 0.0f;

    if (b_is_bf16) {
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint4 bv = b8[i];
            const float4 va0 = a4[i * 2u + 0u];
            const float4 va1 = a4[i * 2u + 1u];
            acc = fmaf(va0.x, bf16_bits_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu)),
                  fmaf(va0.y, bf16_bits_to_f32(static_cast<uint16_t>(bv.x >> 16u)),
                  fmaf(va0.z, bf16_bits_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu)),
                  fmaf(va0.w, bf16_bits_to_f32(static_cast<uint16_t>(bv.y >> 16u)), acc))));
            acc = fmaf(va1.x, bf16_bits_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu)),
                  fmaf(va1.y, bf16_bits_to_f32(static_cast<uint16_t>(bv.z >> 16u)),
                  fmaf(va1.z, bf16_bits_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu)),
                  fmaf(va1.w, bf16_bits_to_f32(static_cast<uint16_t>(bv.w >> 16u)), acc))));
        }
    } else {
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint4 bv = b8[i];
            const float4 va0 = a4[i * 2u + 0u];
            const float4 va1 = a4[i * 2u + 1u];
            acc = fmaf(va0.x, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu)),
                  fmaf(va0.y, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.x >> 16u)),
                  fmaf(va0.z, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu)),
                  fmaf(va0.w, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.y >> 16u)), acc))));
            acc = fmaf(va1.x, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu)),
                  fmaf(va1.y, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.z >> 16u)),
                  fmaf(va1.z, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu)),
                  fmaf(va1.w, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.w >> 16u)), acc))));
        }
    }
    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[col];
        C[col] = val;
    }
}

// 2-row-per-warp BF16/F16 decode GEMV: halves A traffic & doubles B MLP across 2 independent accumulators!
__global__ void __launch_bounds__(128)
k_gemv_dt16_m1_2r(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                  uint32_t N, uint32_t K, uint32_t b_is_bf16, float alpha, float beta) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u) < N;

    const float4* a4 = reinterpret_cast<const float4*>(A);
    const uint16_t* b_base = reinterpret_cast<const uint16_t*>(B);
    const uint4* b8_0 = reinterpret_cast<const uint4*>(b_base + static_cast<std::size_t>(col0) * K);
    const uint4* b8_1 = has1 ? reinterpret_cast<const uint4*>(b_base + static_cast<std::size_t>(col0 + 1u) * K) : b8_0;
    const uint32_t k8 = K >> 3u;
    float acc0 = 0.0f, acc1 = 0.0f;

    if (b_is_bf16) {
        for (uint32_t i = lane; i < k8; i += 32u) {
            const float4 va0 = a4[i * 2u + 0u];
            const float4 va1 = a4[i * 2u + 1u];
            const uint4 bv0  = b8_0[i];
            const uint4 bv1  = has1 ? b8_1[i] : bv0;
            acc0 = fmaf(va0.x, bf16_bits_to_f32(static_cast<uint16_t>(bv0.x & 0xFFFFu)),
                   fmaf(va0.y, bf16_bits_to_f32(static_cast<uint16_t>(bv0.x >> 16u)),
                   fmaf(va0.z, bf16_bits_to_f32(static_cast<uint16_t>(bv0.y & 0xFFFFu)),
                   fmaf(va0.w, bf16_bits_to_f32(static_cast<uint16_t>(bv0.y >> 16u)), acc0))));
            acc0 = fmaf(va1.x, bf16_bits_to_f32(static_cast<uint16_t>(bv0.z & 0xFFFFu)),
                   fmaf(va1.y, bf16_bits_to_f32(static_cast<uint16_t>(bv0.z >> 16u)),
                   fmaf(va1.z, bf16_bits_to_f32(static_cast<uint16_t>(bv0.w & 0xFFFFu)),
                   fmaf(va1.w, bf16_bits_to_f32(static_cast<uint16_t>(bv0.w >> 16u)), acc0))));
            if (has1) {
                acc1 = fmaf(va0.x, bf16_bits_to_f32(static_cast<uint16_t>(bv1.x & 0xFFFFu)),
                       fmaf(va0.y, bf16_bits_to_f32(static_cast<uint16_t>(bv1.x >> 16u)),
                       fmaf(va0.z, bf16_bits_to_f32(static_cast<uint16_t>(bv1.y & 0xFFFFu)),
                       fmaf(va0.w, bf16_bits_to_f32(static_cast<uint16_t>(bv1.y >> 16u)), acc1))));
                acc1 = fmaf(va1.x, bf16_bits_to_f32(static_cast<uint16_t>(bv1.z & 0xFFFFu)),
                       fmaf(va1.y, bf16_bits_to_f32(static_cast<uint16_t>(bv1.z >> 16u)),
                       fmaf(va1.z, bf16_bits_to_f32(static_cast<uint16_t>(bv1.w & 0xFFFFu)),
                       fmaf(va1.w, bf16_bits_to_f32(static_cast<uint16_t>(bv1.w >> 16u)), acc1))));
            }
        }
    } else {
        for (uint32_t i = lane; i < k8; i += 32u) {
            const float4 va0 = a4[i * 2u + 0u];
            const float4 va1 = a4[i * 2u + 1u];
            const uint4 bv0  = b8_0[i];
            const uint4 bv1  = has1 ? b8_1[i] : bv0;
            acc0 = fmaf(va0.x, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv0.x & 0xFFFFu)),
                   fmaf(va0.y, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv0.x >> 16u)),
                   fmaf(va0.z, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv0.y & 0xFFFFu)),
                   fmaf(va0.w, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv0.y >> 16u)), acc0))));
            acc0 = fmaf(va1.x, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv0.z & 0xFFFFu)),
                   fmaf(va1.y, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv0.z >> 16u)),
                   fmaf(va1.z, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv0.w & 0xFFFFu)),
                   fmaf(va1.w, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv0.w >> 16u)), acc0))));
            if (has1) {
                acc1 = fmaf(va0.x, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv1.x & 0xFFFFu)),
                       fmaf(va0.y, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv1.x >> 16u)),
                       fmaf(va0.z, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv1.y & 0xFFFFu)),
                       fmaf(va0.w, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv1.y >> 16u)), acc1))));
                acc1 = fmaf(va1.x, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv1.z & 0xFFFFu)),
                       fmaf(va1.y, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv1.z >> 16u)),
                       fmaf(va1.z, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv1.w & 0xFFFFu)),
                       fmaf(va1.w, rad_ggml_f16_to_f32(static_cast<uint16_t>(bv1.w >> 16u)), acc1))));
            }
        }
    }
    const float sum0 = subwarp32_sum(acc0);
    const float sum1 = has1 ? subwarp32_sum(acc1) : 0.0f;
    if (lane == 0u) {
        float v0 = alpha * sum0;
        if (beta != 0.0f) v0 += beta * C[col0];
        C[col0] = v0;
        if (has1) {
            float v1 = alpha * sum1;
            if (beta != 0.0f) v1 += beta * C[col0 + 1u];
            C[col0 + 1u] = v1;
        }
    }
}

// High-occupancy small-N (N <= 1024) weight-reusing small-M BF16/F16 GEMV:
// 1 block (8 warps = 256 threads) per output row -> 8x CU utilization on gdn_in_a/b, router, latent_down!
__global__ void __launch_bounds__(256)
k_gemv_dt16_msmall_1row(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                        uint32_t M, uint32_t N, uint32_t K, uint32_t b_is_bf16, float alpha, float beta) {
    const uint32_t col = blockIdx.x;
    if (col >= N) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const uint4* b8 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(col) * K);
    const uint32_t k8 = K >> 3u;
    __shared__ float s_w[4][8];

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mp = (M - m0 < 4u) ? (M - m0) : 4u;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = tid; i < k8; i += 256u) {
            const uint4 bv = b8[i];
            float w0, w1, w2, w3, w4, w5, w6, w7;
            if (b_is_bf16) {
                w0 = bf16_bits_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu));
                w1 = bf16_bits_to_f32(static_cast<uint16_t>(bv.x >> 16u));
                w2 = bf16_bits_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu));
                w3 = bf16_bits_to_f32(static_cast<uint16_t>(bv.y >> 16u));
                w4 = bf16_bits_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu));
                w5 = bf16_bits_to_f32(static_cast<uint16_t>(bv.z >> 16u));
                w6 = bf16_bits_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu));
                w7 = bf16_bits_to_f32(static_cast<uint16_t>(bv.w >> 16u));
            } else {
                w0 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu));
                w1 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.x >> 16u));
                w2 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu));
                w3 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.y >> 16u));
                w4 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu));
                w5 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.z >> 16u));
                w6 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu));
                w7 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.w >> 16u));
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (r < mp) {
                    const float4* a4 = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m0 + r) * K);
                    const float4 va0 = a4[i * 2u + 0u];
                    const float4 va1 = a4[i * 2u + 1u];
                    acc[r] = fmaf(va0.x, w0, fmaf(va0.y, w1, fmaf(va0.z, w2, fmaf(va0.w, w3, acc[r]))));
                    acc[r] = fmaf(va1.x, w4, fmaf(va1.y, w5, fmaf(va1.z, w6, fmaf(va1.w, w7, acc[r]))));
                }
            }
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (r < mp) {
                const float wsum = subwarp32_sum(acc[r]);
                if (lane == 0u) s_w[r][warp] = wsum;
            }
        }
        __syncthreads();
        if (tid < mp) {
            const float sum = ((s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3])) +
                              ((s_w[tid][4] + s_w[tid][5]) + (s_w[tid][6] + s_w[tid][7]));
            const std::size_t oi = static_cast<std::size_t>(m0 + tid) * N + col;
            float val = alpha * sum;
            if (beta != 0.0f) val += beta * C[oi];
            C[oi] = val;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(128)
k_gemv_dt16_msmall(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                   uint32_t M, uint32_t N, uint32_t K, uint32_t b_is_bf16, float alpha, float beta) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col  = blockIdx.x * 4u + warp;
    if (col >= N) return;

    const uint4* b8 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(col) * K);
    const uint32_t k8 = K >> 3u;
    const uint32_t k4 = K >> 2u;

    for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
        const uint32_t mp = (M - m0 < 4u) ? (M - m0) : 4u;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint4 bv = b8[i];
            float w0, w1, w2, w3, w4, w5, w6, w7;
            if (b_is_bf16) {
                w0 = bf16_bits_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu));
                w1 = bf16_bits_to_f32(static_cast<uint16_t>(bv.x >> 16u));
                w2 = bf16_bits_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu));
                w3 = bf16_bits_to_f32(static_cast<uint16_t>(bv.y >> 16u));
                w4 = bf16_bits_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu));
                w5 = bf16_bits_to_f32(static_cast<uint16_t>(bv.z >> 16u));
                w6 = bf16_bits_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu));
                w7 = bf16_bits_to_f32(static_cast<uint16_t>(bv.w >> 16u));
            } else {
                w0 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu));
                w1 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.x >> 16u));
                w2 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu));
                w3 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.y >> 16u));
                w4 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu));
                w5 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.z >> 16u));
                w6 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu));
                w7 = rad_ggml_f16_to_f32(static_cast<uint16_t>(bv.w >> 16u));
            }
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (r < mp) {
                    const float4* a4 = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m0 + r) * K);
                    const float4 va0 = a4[i * 2u + 0u];
                    const float4 va1 = a4[i * 2u + 1u];
                    acc[r] = fmaf(va0.x, w0, fmaf(va0.y, w1, fmaf(va0.z, w2, fmaf(va0.w, w3, acc[r]))));
                    acc[r] = fmaf(va1.x, w4, fmaf(va1.y, w5, fmaf(va1.z, w6, fmaf(va1.w, w7, acc[r]))));
                }
            }
        }
        (void)k4;
        for (uint32_t r = 0u; r < mp; ++r) {
            const float sum = subwarp32_sum(acc[r]);
            if (lane == 0u) {
                const std::size_t oi = static_cast<std::size_t>(m0 + r) * N + col;
                float val = alpha * sum;
                if (beta != 0.0f) val += beta * C[oi];
                C[oi] = val;
            }
        }
    }
}

#if defined(__HIPCC__)
// Fast vectorized FP32 -> packed BF16x8 conversion (1.5us for 4x3072 -> 24 KB fitting in RDNA3 32 KB L0 cache!).
__global__ void __launch_bounds__(256)
k_f32_to_bf16_vec8(const float* __restrict__ src, uint4* __restrict__ dst, uint32_t count_vec8) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= count_vec8) return;
    const float4* a4 = reinterpret_cast<const float4*>(src);
    const float4 va0 = a4[i * 2u + 0u];
    const float4 va1 = a4[i * 2u + 1u];
    dst[i] = make_uint4(
        rdna3_f32x2_to_bf16x2(va0.x, va0.y),
        rdna3_f32x2_to_bf16x2(va0.z, va0.w),
        rdna3_f32x2_to_bf16x2(va1.x, va1.y),
        rdna3_f32x2_to_bf16x2(va1.z, va1.w));
#else
    (void)src; (void)dst; (void)count_vec8;
#endif
}

__device__ __forceinline__ uint4 rdna3_ld_u4_nt(const uint4* p) {
    using u32x4_nt = unsigned int __attribute__((ext_vector_type(4)));
    u32x4_nt v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint2 rdna3_ld_u2_nt(const uint2* p) {
    using u32x2_nt = unsigned int __attribute__((ext_vector_type(2)));
    u32x2_nt v = __builtin_nontemporal_load(reinterpret_cast<const u32x2_nt*>(p));
    return make_uint2(v[0], v[1]);
}

// RDNA3 Zero-LDS Zero-Barrier Nontemporal-Prefetched v_dot2_f32_bf16 GEMV on Pre-Converted BF16 Activations:
// Streaming weights use __builtin_nontemporal_load + 4x upfront prefetch so A_bf16 stays 100% in RDNA3 32 KB L0 cache!
template <uint32_t M_FIXED, bool TWO_ROWS>
__global__ void __launch_bounds__(128)
k_gemv_bf16_a16_rdna3(const uint4* __restrict__ A8, const uint8_t* __restrict__ B, float* __restrict__ C,
                      uint32_t N, uint32_t K, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col0 = TWO_ROWS ? ((blockIdx.x * 4u + warp) * 2u) : (blockIdx.x * 4u + warp);
    if (col0 >= N) return;
    const bool has1 = TWO_ROWS && ((col0 + 1u) < N);

    const uint16_t* b_base = reinterpret_cast<const uint16_t*>(B);
    const uint4* b8_0 = reinterpret_cast<const uint4*>(b_base + static_cast<std::size_t>(col0) * K);
    const uint4* b8_1 = has1 ? reinterpret_cast<const uint4*>(b_base + static_cast<std::size_t>(col0 + 1u) * K) : b8_0;
    const uint32_t k8 = K >> 3u;

    float acc0[M_FIXED];
    float acc1[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    uint32_t i = lane;
    if constexpr (!TWO_ROWS) {
        for (; i + 96u < k8; i += 128u) {
            const uint4 bv0 = rdna3_ld_u4_nt(b8_0 + i);
            const uint4 bv1 = rdna3_ld_u4_nt(b8_0 + i + 32u);
            const uint4 bv2 = rdna3_ld_u4_nt(b8_0 + i + 64u);
            const uint4 bv3 = rdna3_ld_u4_nt(b8_0 + i + 96u);
            #pragma unroll
            for (uint32_t m = 0u; m < M_FIXED; ++m) {
                const uint4* am = A8 + static_cast<std::size_t>(m) * k8 + i;
                const uint4 a0 = am[0u];
                acc0[m] = rdna3_fdot2_bf16_u32(a0.x, bv0.x, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a0.y, bv0.y, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a0.z, bv0.z, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a0.w, bv0.w, acc0[m]);
                const uint4 a1 = am[32u];
                acc0[m] = rdna3_fdot2_bf16_u32(a1.x, bv1.x, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a1.y, bv1.y, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a1.z, bv1.z, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a1.w, bv1.w, acc0[m]);
                const uint4 a2 = am[64u];
                acc0[m] = rdna3_fdot2_bf16_u32(a2.x, bv2.x, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a2.y, bv2.y, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a2.z, bv2.z, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a2.w, bv2.w, acc0[m]);
                const uint4 a3 = am[96u];
                acc0[m] = rdna3_fdot2_bf16_u32(a3.x, bv3.x, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a3.y, bv3.y, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a3.z, bv3.z, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a3.w, bv3.w, acc0[m]);
            }
        }
    } else {
        for (; i + 32u < k8; i += 64u) {
            const uint4 bv0a = rdna3_ld_u4_nt(b8_0 + i);
            const uint4 bv1a = has1 ? rdna3_ld_u4_nt(b8_1 + i) : bv0a;
            const uint4 bv0b = rdna3_ld_u4_nt(b8_0 + i + 32u);
            const uint4 bv1b = has1 ? rdna3_ld_u4_nt(b8_1 + i + 32u) : bv0b;
            #pragma unroll
            for (uint32_t m = 0u; m < M_FIXED; ++m) {
                const uint4* am = A8 + static_cast<std::size_t>(m) * k8 + i;
                const uint4 a0 = am[0u];
                acc0[m] = rdna3_fdot2_bf16_u32(a0.x, bv0a.x, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a0.y, bv0a.y, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a0.z, bv0a.z, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a0.w, bv0a.w, acc0[m]);
                if (has1) {
                    acc1[m] = rdna3_fdot2_bf16_u32(a0.x, bv1a.x, acc1[m]);
                    acc1[m] = rdna3_fdot2_bf16_u32(a0.y, bv1a.y, acc1[m]);
                    acc1[m] = rdna3_fdot2_bf16_u32(a0.z, bv1a.z, acc1[m]);
                    acc1[m] = rdna3_fdot2_bf16_u32(a0.w, bv1a.w, acc1[m]);
                }
                const uint4 a1 = am[32u];
                acc0[m] = rdna3_fdot2_bf16_u32(a1.x, bv0b.x, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a1.y, bv0b.y, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a1.z, bv0b.z, acc0[m]);
                acc0[m] = rdna3_fdot2_bf16_u32(a1.w, bv0b.w, acc0[m]);
                if (has1) {
                    acc1[m] = rdna3_fdot2_bf16_u32(a1.x, bv1b.x, acc1[m]);
                    acc1[m] = rdna3_fdot2_bf16_u32(a1.y, bv1b.y, acc1[m]);
                    acc1[m] = rdna3_fdot2_bf16_u32(a1.z, bv1b.z, acc1[m]);
                    acc1[m] = rdna3_fdot2_bf16_u32(a1.w, bv1b.w, acc1[m]);
                }
            }
        }
    }
    for (; i < k8; i += 32u) {
        const uint4 bv0 = rdna3_ld_u4_nt(b8_0 + i);
        const uint4 bv1 = has1 ? rdna3_ld_u4_nt(b8_1 + i) : bv0;
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const uint4 av = A8[static_cast<std::size_t>(m) * k8 + i];
            acc0[m] = rdna3_fdot2_bf16_u32(av.x, bv0.x, acc0[m]);
            acc0[m] = rdna3_fdot2_bf16_u32(av.y, bv0.y, acc0[m]);
            acc0[m] = rdna3_fdot2_bf16_u32(av.z, bv0.z, acc0[m]);
            acc0[m] = rdna3_fdot2_bf16_u32(av.w, bv0.w, acc0[m]);
            if constexpr (TWO_ROWS) {
                if (has1) {
                    acc1[m] = rdna3_fdot2_bf16_u32(av.x, bv1.x, acc1[m]);
                    acc1[m] = rdna3_fdot2_bf16_u32(av.y, bv1.y, acc1[m]);
                    acc1[m] = rdna3_fdot2_bf16_u32(av.z, bv1.z, acc1[m]);
                    acc1[m] = rdna3_fdot2_bf16_u32(av.w, bv1.w, acc1[m]);
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        const float sum0 = subwarp32_sum(acc0[m]);
        const float sum1 = (TWO_ROWS && has1) ? subwarp32_sum(acc1[m]) : 0.0f;
        if (lane == 0u) {
            const std::size_t oi0 = static_cast<std::size_t>(m) * N + col0;
            float v0 = alpha * sum0;
            if (beta != 0.0f) v0 += beta * C[oi0];
            C[oi0] = v0;
            if constexpr (TWO_ROWS) {
                if (has1) {
                    const std::size_t oi1 = oi0 + 1u;
                    float v1 = alpha * sum1;
                    if (beta != 0.0f) v1 += beta * C[oi1];
                    C[oi1] = v1;
                }
            }
        }
    }
#else
    (void)A8; (void)B; (void)C; (void)N; (void)K; (void)alpha; (void)beta;
#endif
}

// RDNA3 Split-K=2 (2 warps/row, 2 rows/block = 128 threads) Nontemporal-Prefetched BF16 GEMV for medium N (1025..3072)!
template <uint32_t M_FIXED>
__global__ void __launch_bounds__(128)
k_gemv_bf16_a16_rdna3_sk2(const uint4* __restrict__ A8, const uint8_t* __restrict__ B, float* __restrict__ C,
                          uint32_t N, uint32_t K, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r_loc = warp >> 1u;   // 0..1
    const uint32_t ks    = warp & 1u;    // 0..1
    const uint32_t col   = blockIdx.x * 2u + r_loc;
    if (col >= N) return;

    const uint4* b8 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(col) * K);
    const uint32_t k8 = K >> 3u;
    const uint32_t half_k8 = (k8 >> 1u) & ~31u;
    const uint32_t i_beg = (ks == 0u) ? lane : (half_k8 + lane);
    const uint32_t i_end = (ks == 0u) ? half_k8 : k8;

    float acc[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) acc[m] = 0.0f;

    uint32_t i = i_beg;
    for (; i + 96u < i_end; i += 128u) {
        const uint4 bv0 = rdna3_ld_u4_nt(b8 + i);
        const uint4 bv1 = rdna3_ld_u4_nt(b8 + i + 32u);
        const uint4 bv2 = rdna3_ld_u4_nt(b8 + i + 64u);
        const uint4 bv3 = rdna3_ld_u4_nt(b8 + i + 96u);
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const uint4* am = A8 + static_cast<std::size_t>(m) * k8 + i;
            const uint4 a0 = am[0u];
            acc[m] = rdna3_fdot2_bf16_u32(a0.x, bv0.x, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a0.y, bv0.y, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a0.z, bv0.z, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a0.w, bv0.w, acc[m]);
            const uint4 a1 = am[32u];
            acc[m] = rdna3_fdot2_bf16_u32(a1.x, bv1.x, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a1.y, bv1.y, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a1.z, bv1.z, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a1.w, bv1.w, acc[m]);
            const uint4 a2 = am[64u];
            acc[m] = rdna3_fdot2_bf16_u32(a2.x, bv2.x, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a2.y, bv2.y, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a2.z, bv2.z, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a2.w, bv2.w, acc[m]);
            const uint4 a3 = am[96u];
            acc[m] = rdna3_fdot2_bf16_u32(a3.x, bv3.x, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a3.y, bv3.y, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a3.z, bv3.z, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a3.w, bv3.w, acc[m]);
        }
    }
    for (; i < i_end; i += 32u) {
        const uint4 bv = rdna3_ld_u4_nt(b8 + i);
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const uint4 av = A8[static_cast<std::size_t>(m) * k8 + i];
            acc[m] = rdna3_fdot2_bf16_u32(av.x, bv.x, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(av.y, bv.y, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(av.z, bv.z, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(av.w, bv.w, acc[m]);
        }
    }
    __shared__ float s_sk[2][M_FIXED][2];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        const float wsum = subwarp32_sum(acc[m]);
        if (lane == 0u) s_sk[r_loc][m][ks] = wsum;
    }
    __syncthreads();
    if (ks == 0u && lane < M_FIXED) {
        const float sum = s_sk[r_loc][lane][0] + s_sk[r_loc][lane][1];
        const std::size_t oi = static_cast<std::size_t>(lane) * N + col;
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[oi];
        C[oi] = val;
    }
#else
    (void)A8; (void)B; (void)C; (void)N; (void)K; (void)alpha; (void)beta;
#endif
}

// Wave I2: RDNA3 1-Row-Per-Block (256 threads) Small-N (N <= 512) BF16 GEMV reading F32 A directly from L2!
// Eliminates the separate k_f32_to_bf16_vec8 launch on small routers (e.g. NemoChonk N=128, K=3072: -28 launches/step!).
template <uint32_t M_FIXED>
__global__ void __launch_bounds__(256)
k_gemv_bf16_f32in_rdna3_1row(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                             uint32_t N, uint32_t K, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t col = blockIdx.x;
    if (col >= N) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const uint4* b8 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(col) * K);
    const float4* a4_base = reinterpret_cast<const float4*>(A);
    const uint32_t k8 = K >> 3u;
    const uint32_t k4 = K >> 2u;
    float acc[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) acc[m] = 0.0f;

    for (uint32_t i = tid; i < k8; i += 256u) {
        const uint4 bv = rdna3_ld_u4_nt(b8 + i);
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const float4* am = a4_base + static_cast<std::size_t>(m) * k4 + (i << 1u);
            const float4 v0 = am[0u];
            const float4 v1 = am[1u];
            acc[m] = rdna3_fdot2_bf16_u32(rdna3_f32x2_to_bf16x2(v0.x, v0.y), bv.x, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(rdna3_f32x2_to_bf16x2(v0.z, v0.w), bv.y, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(rdna3_f32x2_to_bf16x2(v1.x, v1.y), bv.z, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(rdna3_f32x2_to_bf16x2(v1.z, v1.w), bv.w, acc[m]);
        }
    }
    __shared__ float s_w[M_FIXED][8];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        const float wsum = subwarp32_sum(acc[m]);
        if (lane == 0u) s_w[m][warp] = wsum;
    }
    __syncthreads();
    if (tid < M_FIXED) {
        const float sum = ((s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3])) +
                          ((s_w[tid][4] + s_w[tid][5]) + (s_w[tid][6] + s_w[tid][7]));
        const std::size_t oi = static_cast<std::size_t>(tid) * N + col;
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[oi];
        C[oi] = val;
    }
#else
    (void)A; (void)B; (void)C; (void)N; (void)K; (void)alpha; (void)beta;
#endif
}

// RDNA3 1-Row-Per-Block (256 threads) Small-N (N <= 1024) BF16 GEMV on Pre-Converted BF16 Activations!
template <uint32_t M_FIXED>
__global__ void __launch_bounds__(256)
k_gemv_bf16_a16_rdna3_1row(const uint4* __restrict__ A8, const uint8_t* __restrict__ B, float* __restrict__ C,
                           uint32_t N, uint32_t K, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t col = blockIdx.x;
    if (col >= N) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const uint4* b8 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(col) * K);
    const uint32_t k8 = K >> 3u;
    float acc[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) acc[m] = 0.0f;

    uint32_t i = tid;
    for (; i + 256u < k8; i += 512u) {
        const uint4 bv0 = rdna3_ld_u4_nt(b8 + i);
        const uint4 bv1 = rdna3_ld_u4_nt(b8 + i + 256u);
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const uint4* am = A8 + static_cast<std::size_t>(m) * k8 + i;
            const uint4 a0 = am[0u];
            acc[m] = rdna3_fdot2_bf16_u32(a0.x, bv0.x, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a0.y, bv0.y, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a0.z, bv0.z, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a0.w, bv0.w, acc[m]);
            const uint4 a1 = am[256u];
            acc[m] = rdna3_fdot2_bf16_u32(a1.x, bv1.x, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a1.y, bv1.y, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a1.z, bv1.z, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(a1.w, bv1.w, acc[m]);
        }
    }
    for (; i < k8; i += 256u) {
        const uint4 bv = rdna3_ld_u4_nt(b8 + i);
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const uint4 av = A8[static_cast<std::size_t>(m) * k8 + i];
            acc[m] = rdna3_fdot2_bf16_u32(av.x, bv.x, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(av.y, bv.y, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(av.z, bv.z, acc[m]);
            acc[m] = rdna3_fdot2_bf16_u32(av.w, bv.w, acc[m]);
        }
    }
    __shared__ float s_w[M_FIXED][8];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        const float wsum = subwarp32_sum(acc[m]);
        if (lane == 0u) s_w[m][warp] = wsum;
    }
    __syncthreads();
    if (tid < M_FIXED) {
        const float sum = ((s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3])) +
                          ((s_w[tid][4] + s_w[tid][5]) + (s_w[tid][6] + s_w[tid][7]));
        const std::size_t oi = static_cast<std::size_t>(tid) * N + col;
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[oi];
        C[oi] = val;
    }
#else
    (void)A8; (void)B; (void)C; (void)N; (void)K; (void)alpha; (void)beta;
#endif
}

// ============================================================================
// Compact 2-bit Asymmetric Group-64 (U2G64) MTP Draft-Only LM Head Kernels
// Layout inside dst buffer for [N, K] (K % 64 == 0):
//   Plane 0 [0 .. N * (K/4) bytes]:          uint4 codes[N * (K/64)] (16B/group, byte-interleaved)
//   Plane 1 [N * (K/4) .. + N * (K/64) * 4]: uint32_t scales[N * (K/64)] (half2(scale, min))
// Total: 2.5 bits/weight -> 6.4x smaller than BF16, 3.4x smaller than Q8_0!
// ============================================================================
__device__ __forceinline__ void u2g64_pack_group(const float w[64], uint4& out_codes, uint32_t& out_sm) {
    float wmin = w[0], wmax = w[0];
    #pragma unroll
    for (int i = 1; i < 64; ++i) {
        wmin = fminf(wmin, w[i]);
        wmax = fmaxf(wmax, w[i]);
    }
    const float span = wmax - wmin;
    if (span <= 1e-12f) {
        out_codes = make_uint4(0u, 0u, 0u, 0u);
        const half2 hsm = __floats2half2_rn(0.0f, wmin);
        out_sm = *reinterpret_cast<const uint32_t*>(&hsm);
        return;
    }
    const float mid = 0.5f * (wmin + wmax);
    const float half_span = 0.5f * span;
    const float shrinks[4] = {1.0f, 0.86f, 0.74f, 0.64f};
    float best_err = 3.402823466e+38f;
    float best_sc = span * (1.0f / 3.0f);
    float best_mn = wmin;
    for (int si = 0; si < 4; ++si) {
        const float hs = half_span * shrinks[si];
        const float mn0 = mid - hs;
        const float sc0 = (2.0f * hs) * (1.0f / 3.0f);
        const float inv0 = (sc0 > 1e-12f) ? (1.0f / sc0) : 0.0f;
        // One closed-form least-squares refinement of (mn, sc) for the quantized codes!
        float sq = 0.0f, sq2 = 0.0f, sw = 0.0f, sqw = 0.0f;
        for (int i = 0; i < 64; ++i) {
            float qf = rintf((w[i] - mn0) * inv0);
            qf = fminf(3.0f, fmaxf(0.0f, qf));
            sq += qf;
            sq2 += qf * qf;
            sw += w[i];
            sqw += qf * w[i];
        }
        const float det = 64.0f * sq2 - sq * sq;
        float mn1 = mn0, sc1 = sc0;
        if (det > 1e-6f) {
            sc1 = (64.0f * sqw - sq * sw) / det;
            mn1 = (sw - sc1 * sq) * (1.0f / 64.0f);
            if (sc1 < 0.0f) { sc1 = sc0; mn1 = mn0; }
        }
        const float inv1 = (sc1 > 1e-12f) ? (1.0f / sc1) : 0.0f;
        float err = 0.0f;
        for (int i = 0; i < 64; ++i) {
            float qf = rintf((w[i] - mn1) * inv1);
            qf = fminf(3.0f, fmaxf(0.0f, qf));
            const float diff = w[i] - (mn1 + sc1 * qf);
            err = fmaf(diff, diff, err);
        }
        if (err < best_err) {
            best_err = err;
            best_sc = sc1;
            best_mn = mn1;
        }
    }
    // Round (best_sc, best_mn) to FP16 BEFORE final code assignment so codes match decoded levels!
    const half2 hsm = __floats2half2_rn(best_sc, best_mn);
    out_sm = *reinterpret_cast<const uint32_t*>(&hsm);
    const float sc_q = rad_ggml_f16_to_f32(static_cast<uint16_t>(out_sm & 0xFFFFu));
    const float mn_q = rad_ggml_f16_to_f32(static_cast<uint16_t>(out_sm >> 16u));
    const float inv_q = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
    uint32_t q[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        int qi = static_cast<int>(rintf((w[i] - mn_q) * inv_q));
        if (qi < 0) qi = 0;
        if (qi > 3) qi = 3;
        q[i] = static_cast<uint32_t>(qi);
    }
    auto pack16 = [&](int base) -> uint32_t {
        uint32_t word = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t bv = q[base + b] | (q[base + 4 + b] << 2u) |
                                (q[base + 8 + b] << 4u) | (q[base + 12 + b] << 6u);
            word |= (bv << (b * 8));
        }
        return word;
    };
    out_codes = make_uint4(pack16(0), pack16(16), pack16(32), pack16(48));
}

template <int SRC_KIND>
__global__ void __launch_bounds__(256)
k_quantize_u2g64(const uint8_t* __restrict__ Src, uint8_t* __restrict__ Dst,
                 uint32_t N, uint32_t K, std::size_t src_row_bytes) {
    const uint32_t gpr = K >> 6u;
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(N) * gpr;
    if (gid >= total) return;
    const uint32_t row = static_cast<uint32_t>(gid / gpr);
    const uint32_t g   = static_cast<uint32_t>(gid % gpr);
    const uint8_t* srow = Src + static_cast<std::size_t>(row) * src_row_bytes;

    float w[64];
    if constexpr (SRC_KIND == -1) { // BF16
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(srow) + static_cast<std::size_t>(g) * 64u;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            const uint32_t bits = static_cast<uint32_t>(bp[i]) << 16u;
            w[i] = __uint_as_float(bits);
        }
    } else if constexpr (SRC_KIND == -2) { // F16
        const uint16_t* fp = reinterpret_cast<const uint16_t*>(srow) + static_cast<std::size_t>(g) * 64u;
        #pragma unroll
        for (int i = 0; i < 64; ++i) w[i] = rad_ggml_f16_to_f32(fp[i]);
    } else if constexpr (SRC_KIND == -3) { // F32
        const float* fp = reinterpret_cast<const float*>(srow) + static_cast<std::size_t>(g) * 64u;
        #pragma unroll
        for (int i = 0; i < 64; ++i) w[i] = fp[i];
    } else { // GGML quantized format (Q8_0, Q6_K, Q4_K, Q4_0, ...)
        rad_ggml_decode32<SRC_KIND>(srow, static_cast<int>(g * 2u + 0u), w);
        rad_ggml_decode32<SRC_KIND>(srow, static_cast<int>(g * 2u + 1u), w + 32);
    }

    uint4 codes;
    uint32_t sm;
    u2g64_pack_group(w, codes, sm);

    uint4* dst_codes = reinterpret_cast<uint4*>(Dst);
    uint32_t* dst_scales = reinterpret_cast<uint32_t*>(Dst + static_cast<std::size_t>(N) * (K >> 2u));
    dst_codes[gid]  = codes;
    dst_scales[gid] = sm;
}

// RDNA3 Zero-LDS 2-row/warp U2G64 M=1 GEMV:
// Reads 2.5 bits/weight via coalesced nontemporal uint4 loads + v_dot4_i32_i8 (sdot4)!
__global__ void __launch_bounds__(128)
k_gemv_u2g64_m1_2r(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                   float* __restrict__ C, uint32_t N, uint32_t K) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u) < N;

    const uint32_t gpr = K >> 6u;
    const uint4* codes_base = reinterpret_cast<const uint4*>(B);
    const uint32_t* scales_base = reinterpret_cast<const uint32_t*>(B + static_cast<std::size_t>(N) * (K >> 2u));
    const uint4* c_row0 = codes_base + static_cast<std::size_t>(col0) * gpr;
    const uint4* c_row1 = has1 ? (c_row0 + gpr) : c_row0;
    const uint32_t* s_row0 = scales_base + static_cast<std::size_t>(col0) * gpr;
    const uint32_t* s_row1 = has1 ? (s_row0 + gpr) : s_row0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t g = lane; g < gpr; g += 32u) {
        const RadGgmlQ8_1 x0 = q8_a[g * 2u + 0u];
        const RadGgmlQ8_1 x1 = q8_a[g * 2u + 1u];
        const float xsum = (x0.s0 + x0.s1) + (x1.s0 + x1.s1);

        const uint4 c0 = rdna3_ld_u4_nt(c_row0 + g);
        const uint32_t sm0 = __builtin_nontemporal_load(s_row0 + g);
        const uint4 c1 = has1 ? rdna3_ld_u4_nt(c_row1 + g) : c0;
        const uint32_t sm1 = has1 ? __builtin_nontemporal_load(s_row1 + g) : sm0;

        auto dot64 = [&](const uint4& c, uint32_t sm) -> float {
            int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>( c.x        & 0x03030303u), x0.q[0], 0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((c.x >> 2u) & 0x03030303u), x0.q[1], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((c.x >> 4u) & 0x03030303u), x0.q[2], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((c.x >> 6u) & 0x03030303u), x0.q[3], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>( c.y        & 0x03030303u), x0.q[4], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((c.y >> 2u) & 0x03030303u), x0.q[5], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((c.y >> 4u) & 0x03030303u), x0.q[6], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((c.y >> 6u) & 0x03030303u), x0.q[7], dp0);

            int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>( c.z        & 0x03030303u), x1.q[0], 0);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>((c.z >> 2u) & 0x03030303u), x1.q[1], dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>((c.z >> 4u) & 0x03030303u), x1.q[2], dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>((c.z >> 6u) & 0x03030303u), x1.q[3], dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>( c.w        & 0x03030303u), x1.q[4], dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>((c.w >> 2u) & 0x03030303u), x1.q[5], dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>((c.w >> 4u) & 0x03030303u), x1.q[6], dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>((c.w >> 6u) & 0x03030303u), x1.q[7], dp1);

            const float sc = rad_ggml_f16_to_f32(static_cast<uint16_t>(sm & 0xFFFFu));
            const float mn = rad_ggml_f16_to_f32(static_cast<uint16_t>(sm >> 16u));
            return fmaf(sc, fmaf(x0.d, static_cast<float>(dp0), x1.d * static_cast<float>(dp1)), mn * xsum);
        };
        acc0 += dot64(c0, sm0);
        if (has1) acc1 += dot64(c1, sm1);
    }

    const float sum0 = subwarp32_sum(acc0);
    const float sum1 = has1 ? subwarp32_sum(acc1) : 0.0f;
    if (lane == 0u) {
        C[col0] = sum0;
        if (has1) C[col0 + 1u] = sum1;
    }
}

inline bool launch_quantize_u2g64(DType src_dtype, hipStream_t stream,
                                  const uint8_t* src, uint8_t* dst,
                                  uint32_t N, uint32_t K) {
    if (N == 0u || K == 0u || (K & 63u) != 0u) return false;
    const uint64_t total = static_cast<uint64_t>(N) * (K >> 6u);
    const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
    const std::size_t rb = dtype_nbytes(src_dtype, K);
    switch (src_dtype) {
        case DType::BF16: k_quantize_u2g64<-1><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        case DType::F16:  k_quantize_u2g64<-2><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        case DType::F32:  k_quantize_u2g64<-3><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        case DType::Q8_0: k_quantize_u2g64<RAD_GG_Q8_0><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        case DType::Q6_K: k_quantize_u2g64<RAD_GG_Q6_K><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        case DType::Q4_K: k_quantize_u2g64<RAD_GG_Q4_K><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        case DType::Q4_0: k_quantize_u2g64<RAD_GG_Q4_0><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        default: return false;
    }
}

inline void launch_gemv_u2g64_m1(hipStream_t stream, const float* A, const uint8_t* B_u2g64,
                                 float* C, uint32_t N, uint32_t K, RadGgmlQ8_1* q8_scratch) {
    const uint32_t total_slabs = K >> 5u;
    k_quantize_q8_1<<<(total_slabs + 3u) / 4u, 128u, 0, stream>>>(A, q8_scratch, total_slabs);
    k_gemv_u2g64_m1_2r<<<(N + 7u) / 8u, 128u, 0, stream>>>(q8_scratch, B_u2g64, C, N, K);
}

// Stage 1: 128 blocks x 256 threads scan coarse 2-bit logits C[N] -> top-2 (val, idx) per block (256 candidates)!
__global__ void __launch_bounds__(256)
k_u2_top2_per_block(const float* __restrict__ C, float* __restrict__ out_val,
                    int32_t* __restrict__ out_idx, uint32_t N) {
    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint32_t nb  = gridDim.x;
    float b0 = -3.402823466e+38f, b1 = -3.402823466e+38f;
    int32_t i0 = 0, i1 = 0;
    for (uint32_t idx = bid * 256u + tid; idx < N; idx += nb * 256u) {
        const float v = C[idx];
        if (v > b0) {
            b1 = b0; i1 = i0;
            b0 = v;  i0 = static_cast<int32_t>(idx);
        } else if (v > b1) {
            b1 = v;  i1 = static_cast<int32_t>(idx);
        }
    }
    __shared__ float sv0[256], sv1[256];
    __shared__ int32_t si0[256], si1[256];
    sv0[tid] = b0; si0[tid] = i0;
    sv1[tid] = b1; si1[tid] = i1;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            // Merge (sv0[tid], sv1[tid]) with (sv0[tid+stride], sv1[tid+stride]) -> top-2
            float v_a = sv0[tid], v_b = sv1[tid];
            int32_t id_a = si0[tid], id_b = si1[tid];
            const float ov0 = sv0[tid + stride]; const int32_t oi0 = si0[tid + stride];
            if (ov0 > v_a) { v_b = v_a; id_b = id_a; v_a = ov0; id_a = oi0; }
            else if (ov0 > v_b) { v_b = ov0; id_b = oi0; }
            const float ov1 = sv1[tid + stride]; const int32_t oi1 = si1[tid + stride];
            if (ov1 > v_a) { v_b = v_a; id_b = id_a; v_a = ov1; id_a = oi1; }
            else if (ov1 > v_b) { v_b = ov1; id_b = oi1; }
            sv0[tid] = v_a; si0[tid] = id_a;
            sv1[tid] = v_b; si1[tid] = id_b;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_val[bid * 2u + 0u] = sv0[0]; out_idx[bid * 2u + 0u] = si0[0];
        out_val[bid * 2u + 1u] = sv1[0]; out_idx[bid * 2u + 1u] = si1[0];
    }
}

// Stage 2: 1 block x 512 threads (16 warps):
//   (a) Picks Top-16 candidates from 256 coarse candidates (8 warps / 256 threads in parallel).
//   (b) All 16 warps simultaneously compute EXACT full-precision dot products on those 16 rows (~2 us!).
//   (c) Writes exact argmax (idx, val) directly to out_id[0], out_val[0]!
template <int SRC_KIND>
__global__ void __launch_bounds__(512)
k_u2_rerank_top16_argmax(const float* __restrict__ A, const uint8_t* __restrict__ FullB,
                         const float* __restrict__ cand_val, const int32_t* __restrict__ cand_idx,
                         int32_t* __restrict__ out_id, float* __restrict__ out_val,
                         uint32_t n_cands, uint32_t K, std::size_t full_row_bytes) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ int32_t s_top16[16];
    __shared__ float   s_exact[16];

    // Warp 0 alone selects Top-16 from up to 256 candidates (8 elements/lane in registers -> 0 __syncthreads() in loop!)
    if (warp == 0u) {
        float lv[8];
        int32_t li[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t idx = lane + j * 32u;
            lv[j] = (idx < n_cands) ? cand_val[idx] : -3.402823466e+38f;
            li[j] = (idx < n_cands) ? cand_idx[idx] : 0;
        }
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            float bv = lv[0]; int32_t bi = li[0]; uint32_t bj = 0u;
            #pragma unroll
            for (uint32_t j = 1u; j < 8u; ++j) {
                if (lv[j] > bv) { bv = lv[j]; bi = li[j]; bj = j; }
            }
            float wv = bv; int32_t wi = bi; uint32_t wl = lane;
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) {
                const float ov = subwarp32_xor(wv, sh);
                const int32_t oi = __shfl_xor(wi, sh, 32);
                const uint32_t ol = __shfl_xor(wl, sh, 32);
                if (ov > wv || (ov == wv && ol < wl)) { wv = ov; wi = oi; wl = ol; }
            }
            if (lane == 0u) s_top16[k] = wi;
            if (lane == wl) lv[bj] = -3.402823466e+38f;
        }
    }
    __syncthreads();

    // All 16 warps evaluate 1 candidate row each at FULL precision with vectorized 128-bit loads!
    const int32_t row = s_top16[warp];
    const uint8_t* wrow = FullB + static_cast<std::size_t>(row) * full_row_bytes;
    float acc = 0.0f;
    if constexpr (SRC_KIND == -1) { // BF16: 8 BF16s/iter via uint4 + float4!
        const uint32_t k8 = K >> 3u;
        const uint4* b8 = reinterpret_cast<const uint4*>(wrow);
        const float4* a4 = reinterpret_cast<const float4*>(A);
        for (uint32_t i = lane; i < k8; i += 32u) {
            const uint4 bv = b8[i];
            const float4 x0 = a4[i * 2u + 0u];
            const float4 x1 = a4[i * 2u + 1u];
            acc = fmaf(x0.x, __uint_as_float((bv.x & 0xFFFFu) << 16u), acc);
            acc = fmaf(x0.y, __uint_as_float(bv.x & 0xFFFF0000u), acc);
            acc = fmaf(x0.z, __uint_as_float((bv.y & 0xFFFFu) << 16u), acc);
            acc = fmaf(x0.w, __uint_as_float(bv.y & 0xFFFF0000u), acc);
            acc = fmaf(x1.x, __uint_as_float((bv.z & 0xFFFFu) << 16u), acc);
            acc = fmaf(x1.y, __uint_as_float(bv.z & 0xFFFF0000u), acc);
            acc = fmaf(x1.z, __uint_as_float((bv.w & 0xFFFFu) << 16u), acc);
            acc = fmaf(x1.w, __uint_as_float(bv.w & 0xFFFF0000u), acc);
        }
    } else if constexpr (SRC_KIND == -2) { // F16
        const uint16_t* fp = reinterpret_cast<const uint16_t*>(wrow);
        for (uint32_t i = lane; i < K; i += 32u) acc = fmaf(A[i], rad_ggml_f16_to_f32(fp[i]), acc);
    } else if constexpr (SRC_KIND == -3) { // F32
        const float4* fp = reinterpret_cast<const float4*>(wrow);
        const float4* ap = reinterpret_cast<const float4*>(A);
        const uint32_t k4 = K >> 2u;
        for (uint32_t i = lane; i < k4; i += 32u) {
            const float4 wv = fp[i], av = ap[i];
            acc = fmaf(av.x, wv.x, fmaf(av.y, wv.y, fmaf(av.z, wv.z, fmaf(av.w, wv.w, acc))));
        }
    } else if constexpr (SRC_KIND == RAD_GG_Q8_0) { // Q8_0: fast direct 34B block decode + float4!
        const uint32_t n_u = K >> 5u;
        for (uint32_t u = lane; u < n_u; u += 32u) {
            const uint8_t* bp = wrow + static_cast<std::size_t>(u) * 34u;
            const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2u);
            const float4* a4 = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(u) * 32u);
            float bsum = 0.0f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const float4 av = a4[g];
                bsum = fmaf(av.x, static_cast<float>(qs[g * 4 + 0]),
                       fmaf(av.y, static_cast<float>(qs[g * 4 + 1]),
                       fmaf(av.z, static_cast<float>(qs[g * 4 + 2]),
                       fmaf(av.w, static_cast<float>(qs[g * 4 + 3]), bsum))));
            }
            acc = fmaf(d, bsum, acc);
        }
    } else {
        const uint32_t n_u = K >> 5u;
        for (uint32_t u = lane; u < n_u; u += 32u) {
            float wv[32];
            rad_ggml_decode32<SRC_KIND>(wrow, static_cast<int>(u), wv);
            const float* ap = A + static_cast<std::size_t>(u) * 32u;
            #pragma unroll
            for (int j = 0; j < 32; ++j) acc = fmaf(ap[j], wv[j], acc);
        }
    }
    const float exact_logit = subwarp32_sum(acc);
    if (lane == 0u) s_exact[warp] = exact_logit;
    __syncthreads();

    if (tid == 0u) {
        float best_v = s_exact[0];
        int32_t best_id = s_top16[0];
        for (uint32_t w = 1u; w < 16u; ++w) {
            if (s_exact[w] > best_v) { best_v = s_exact[w]; best_id = s_top16[w]; }
        }
        out_id[0]  = best_id;
        out_val[0] = best_v;
        __threadfence_system();
    }
}

inline bool launch_u2g64_rerank_argmax(DType full_dtype, hipStream_t stream,
                                       const float* A, const uint8_t* B_u2g64, const uint8_t* B_full,
                                       float* logits_scratch, float* d_cand_val, int32_t* d_cand_idx,
                                       int32_t* d_out_id, float* d_out_val,
                                       uint32_t N, uint32_t K, RadGgmlQ8_1* q8_scratch) {
    launch_gemv_u2g64_m1(stream, A, B_u2g64, logits_scratch, N, K, q8_scratch);
    const uint32_t blocks = (N >= 32768u) ? 128u : std::min<uint32_t>(128u, std::max<uint32_t>(8u, (N + 255u) / 256u));
    k_u2_top2_per_block<<<blocks, 256u, 0, stream>>>(logits_scratch, d_cand_val, d_cand_idx, N);
    const uint32_t n_cands = blocks * 2u;
    const std::size_t rb = dtype_nbytes(full_dtype, K);
    switch (full_dtype) {
        case DType::BF16: k_u2_rerank_top16_argmax<-1><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        case DType::F16:  k_u2_rerank_top16_argmax<-2><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        case DType::F32:  k_u2_rerank_top16_argmax<-3><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        case DType::Q8_0: k_u2_rerank_top16_argmax<RAD_GG_Q8_0><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        case DType::Q6_K: k_u2_rerank_top16_argmax<RAD_GG_Q6_K><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        case DType::Q4_K: k_u2_rerank_top16_argmax<RAD_GG_Q4_K><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        case DType::Q4_0: k_u2_rerank_top16_argmax<RAD_GG_Q4_0><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        default: return false;
    }
}

// ============================================================================
// 4-bit Asymmetric Group-64 (U4G64) MTP Draft-Only LM Head (4.5 bits/w, cos > 0.997!)
// Layout inside dst buffer for [N, K] (K % 64 == 0):
//   Plane 0 [0 .. N * (K/2) bytes]:          uint4 codes[N * (K/64) * 2] (32B/group, 2x uint4)
//   Plane 1 [N * (K/2) .. + N * (K/64) * 4]: uint32_t scales[N * (K/64)] (half2(scale, min))
// ============================================================================
template <int SRC_KIND>
__global__ void __launch_bounds__(256)
k_quantize_u4g64(const uint8_t* __restrict__ Src, uint8_t* __restrict__ Dst,
                 uint32_t N, uint32_t K, std::size_t src_row_bytes) {
    const uint32_t gpr = K >> 6u;
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(N) * gpr;
    if (gid >= total) return;
    const uint32_t row = static_cast<uint32_t>(gid / gpr);
    const uint32_t g   = static_cast<uint32_t>(gid % gpr);
    const uint8_t* srow = Src + static_cast<std::size_t>(row) * src_row_bytes;

    float w[64];
    if constexpr (SRC_KIND == -1) {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(srow) + static_cast<std::size_t>(g) * 64u;
        #pragma unroll
        for (int i = 0; i < 64; ++i) w[i] = __uint_as_float(static_cast<uint32_t>(bp[i]) << 16u);
    } else if constexpr (SRC_KIND == -2) {
        const uint16_t* fp = reinterpret_cast<const uint16_t*>(srow) + static_cast<std::size_t>(g) * 64u;
        #pragma unroll
        for (int i = 0; i < 64; ++i) w[i] = rad_ggml_f16_to_f32(fp[i]);
    } else if constexpr (SRC_KIND == -3) {
        const float* fp = reinterpret_cast<const float*>(srow) + static_cast<std::size_t>(g) * 64u;
        #pragma unroll
        for (int i = 0; i < 64; ++i) w[i] = fp[i];
    } else {
        rad_ggml_decode32<SRC_KIND>(srow, static_cast<int>(g * 2u + 0u), w);
        rad_ggml_decode32<SRC_KIND>(srow, static_cast<int>(g * 2u + 1u), w + 32);
    }

    float wmin = w[0], wmax = w[0];
    #pragma unroll
    for (int i = 1; i < 64; ++i) { wmin = fminf(wmin, w[i]); wmax = fmaxf(wmax, w[i]); }
    const float sc0 = (wmax - wmin) * (1.0f / 15.0f);
    const half2 hsm = __floats2half2_rn(sc0, wmin);
    const uint32_t sm = *reinterpret_cast<const uint32_t*>(&hsm);
    const float sc_q = rad_ggml_f16_to_f32(static_cast<uint16_t>(sm & 0xFFFFu));
    const float mn_q = rad_ggml_f16_to_f32(static_cast<uint16_t>(sm >> 16u));
    const float inv_q = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
    uint32_t q[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        int qi = static_cast<int>(rintf((w[i] - mn_q) * inv_q));
        if (qi < 0) qi = 0;
        if (qi > 15) qi = 15;
        q[i] = static_cast<uint32_t>(qi);
    }
    // Pack 8 weights into 1 uint32_t: low nibble of byte b = q[base + b], high nibble = q[base + 4 + b]
    auto pack8 = [&](int base) -> uint32_t {
        uint32_t word = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t bv = q[base + b] | (q[base + 4 + b] << 4u);
            word |= (bv << (b * 8));
        }
        return word;
    };
    uint4* dst_codes = reinterpret_cast<uint4*>(Dst);
    uint32_t* dst_scales = reinterpret_cast<uint32_t*>(Dst + static_cast<std::size_t>(N) * (K >> 1u));
    dst_codes[gid * 2u + 0u] = make_uint4(pack8(0), pack8(8), pack8(16), pack8(24));
    dst_codes[gid * 2u + 1u] = make_uint4(pack8(32), pack8(40), pack8(48), pack8(56));
    dst_scales[gid] = sm;
}

__global__ void __launch_bounds__(128)
k_gemv_u4g64_m1_2r(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
                   float* __restrict__ C, uint32_t N, uint32_t K) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col0 = (blockIdx.x * 4u + warp) * 2u;
    if (col0 >= N) return;
    const bool has1 = (col0 + 1u) < N;

    const uint32_t gpr = K >> 6u;
    const uint4* codes_base = reinterpret_cast<const uint4*>(B);
    const uint32_t* scales_base = reinterpret_cast<const uint32_t*>(B + static_cast<std::size_t>(N) * (K >> 1u));
    const uint4* c_row0 = codes_base + static_cast<std::size_t>(col0) * (gpr * 2u);
    const uint4* c_row1 = has1 ? (c_row0 + gpr * 2u) : c_row0;
    const uint32_t* s_row0 = scales_base + static_cast<std::size_t>(col0) * gpr;
    const uint32_t* s_row1 = has1 ? (s_row0 + gpr) : s_row0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t g = lane; g < gpr; g += 32u) {
        const RadGgmlQ8_1 x0 = q8_a[g * 2u + 0u];
        const RadGgmlQ8_1 x1 = q8_a[g * 2u + 1u];
        const float xsum = (x0.s0 + x0.s1) + (x1.s0 + x1.s1);

        const uint4 c0a = rdna3_ld_u4_nt(c_row0 + g * 2u + 0u);
        const uint4 c0b = rdna3_ld_u4_nt(c_row0 + g * 2u + 1u);
        const uint32_t sm0 = __builtin_nontemporal_load(s_row0 + g);
        const uint4 c1a = has1 ? rdna3_ld_u4_nt(c_row1 + g * 2u + 0u) : c0a;
        const uint4 c1b = has1 ? rdna3_ld_u4_nt(c_row1 + g * 2u + 1u) : c0b;
        const uint32_t sm1 = has1 ? __builtin_nontemporal_load(s_row1 + g) : sm0;

        auto dot64 = [&](const uint4& ca, const uint4& cb, uint32_t sm) -> float {
            int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>( ca.x        & 0x0F0F0F0Fu), x0.q[0], 0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ca.x >> 4u) & 0x0F0F0F0Fu), x0.q[1], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>( ca.y        & 0x0F0F0F0Fu), x0.q[2], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ca.y >> 4u) & 0x0F0F0F0Fu), x0.q[3], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>( ca.z        & 0x0F0F0F0Fu), x0.q[4], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ca.z >> 4u) & 0x0F0F0F0Fu), x0.q[5], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>( ca.w        & 0x0F0F0F0Fu), x0.q[6], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>((ca.w >> 4u) & 0x0F0F0F0Fu), x0.q[7], dp0);

            int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>( cb.x        & 0x0F0F0F0Fu), x1.q[0], 0);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>((cb.x >> 4u) & 0x0F0F0F0Fu), x1.q[1], dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>( cb.y        & 0x0F0F0F0Fu), x1.q[2], dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>((cb.y >> 4u) & 0x0F0F0F0Fu), x1.q[3], dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>( cb.z        & 0x0F0F0F0Fu), x1.q[4], dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>((cb.z >> 4u) & 0x0F0F0F0Fu), x1.q[5], dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>( cb.w        & 0x0F0F0F0Fu), x1.q[6], dp1);
            dp1 = rad_ggml_sdot4(static_cast<int32_t>((cb.w >> 4u) & 0x0F0F0F0Fu), x1.q[7], dp1);

            const float sc = rad_ggml_f16_to_f32(static_cast<uint16_t>(sm & 0xFFFFu));
            const float mn = rad_ggml_f16_to_f32(static_cast<uint16_t>(sm >> 16u));
            return fmaf(sc, fmaf(x0.d, static_cast<float>(dp0), x1.d * static_cast<float>(dp1)), mn * xsum);
        };
        acc0 += dot64(c0a, c0b, sm0);
        if (has1) acc1 += dot64(c1a, c1b, sm1);
    }

    const float sum0 = subwarp32_sum(acc0);
    const float sum1 = has1 ? subwarp32_sum(acc1) : 0.0f;
    if (lane == 0u) {
        C[col0] = sum0;
        if (has1) C[col0 + 1u] = sum1;
    }
}

inline bool launch_quantize_u4g64(DType src_dtype, hipStream_t stream,
                                  const uint8_t* src, uint8_t* dst,
                                  uint32_t N, uint32_t K) {
    if (N == 0u || K == 0u || (K & 63u) != 0u) return false;
    const uint64_t total = static_cast<uint64_t>(N) * (K >> 6u);
    const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
    const std::size_t rb = dtype_nbytes(src_dtype, K);
    switch (src_dtype) {
        case DType::BF16: k_quantize_u4g64<-1><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        case DType::F16:  k_quantize_u4g64<-2><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        case DType::F32:  k_quantize_u4g64<-3><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        case DType::Q8_0: k_quantize_u4g64<RAD_GG_Q8_0><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        case DType::Q6_K: k_quantize_u4g64<RAD_GG_Q6_K><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        case DType::Q4_K: k_quantize_u4g64<RAD_GG_Q4_K><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        case DType::Q4_0: k_quantize_u4g64<RAD_GG_Q4_0><<<blocks, 256u, 0, stream>>>(src, dst, N, K, rb); return true;
        default: return false;
    }
}

inline bool launch_u4g64_rerank_argmax(DType full_dtype, hipStream_t stream,
                                       const float* A, const uint8_t* B_u4g64, const uint8_t* B_full,
                                       float* logits_scratch, float* d_cand_val, int32_t* d_cand_idx,
                                       int32_t* d_out_id, float* d_out_val,
                                       uint32_t N, uint32_t K, RadGgmlQ8_1* q8_scratch) {
    const uint32_t total_slabs = K >> 5u;
    k_quantize_q8_1<<<(total_slabs + 3u) / 4u, 128u, 0, stream>>>(A, q8_scratch, total_slabs);
    k_gemv_u4g64_m1_2r<<<(N + 7u) / 8u, 128u, 0, stream>>>(q8_scratch, B_u4g64, logits_scratch, N, K);
    const uint32_t blocks = (N >= 32768u) ? 128u : std::min<uint32_t>(128u, std::max<uint32_t>(8u, (N + 255u) / 256u));
    k_u2_top2_per_block<<<blocks, 256u, 0, stream>>>(logits_scratch, d_cand_val, d_cand_idx, N);
    const uint32_t n_cands = blocks * 2u;
    const std::size_t rb = dtype_nbytes(full_dtype, K);
    switch (full_dtype) {
        case DType::BF16: k_u2_rerank_top16_argmax<-1><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        case DType::F16:  k_u2_rerank_top16_argmax<-2><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        case DType::F32:  k_u2_rerank_top16_argmax<-3><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        case DType::Q8_0: k_u2_rerank_top16_argmax<RAD_GG_Q8_0><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        case DType::Q6_K: k_u2_rerank_top16_argmax<RAD_GG_Q6_K><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        case DType::Q4_K: k_u2_rerank_top16_argmax<RAD_GG_Q4_K><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        case DType::Q4_0: k_u2_rerank_top16_argmax<RAD_GG_Q4_0><<<1u, 512u, 0, stream>>>(A, B_full, d_cand_val, d_cand_idx, d_out_id, d_out_val, n_cands, K, rb); return true;
        default: return false;
    }
}
#endif

// ============================================================================
// 6. RDNA3 (gfx1100 7900 XTX) Coalesced Wave32 Hardware WMMA Prefill Kernels
//    All 256/128 threads cooperate on staging with K=64 tiling + Split-K!
//    - k_gemm_dense_rdna3_wmma_64x64 / _32x32: native BF16 WMMA for BF16, FP16 WMMA for F16/FP8/MXFP4
//    - k_q8_0_rdna3_wmma_64x64 / _32x32: Q8_0 FP16 WMMA + Split-K (Qwen4 Q8_0 trunk & MTP)
//    - k_q6k_rdna3_wmma_64x64: Q6_K FP16 WMMA + Split-K (Qwen4 Q6_K trunk & lm_head!)
// ============================================================================
#if SI_HIP_HAS_RDNA3_WMMA
__device__ __forceinline__ uint32_t rdna3_pk_f16(float a, float b) {
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    union { v2hf h; uint32_t u; } q;
    q.h = __builtin_amdgcn_cvt_pkrtz(a, b);
    return q.u;
}
__device__ __forceinline__ uint16_t rdna3_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
__device__ __forceinline__ uint32_t rdna3_pk_bf16(float a, float b) {
    return static_cast<uint32_t>(rdna3_f32_to_bf16(a)) |
           (static_cast<uint32_t>(rdna3_f32_to_bf16(b)) << 16u);
}
#endif

// 6a. RDNA3 64x64x64 Wave32 WMMA for BF16 (native bf16 WMMA) / F16 / FP8 / MXFP4 + Split-K
__global__ void __launch_bounds__(256)
k_gemm_dense_rdna3_wmma_64x64(const float* __restrict__ A, const uint8_t* __restrict__ B,
                              float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                              uint32_t b_dtype, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_WMMA
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v16bf = __bf16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;   // 0..7
    const uint32_t lane = tid & 31u;
    const uint32_t r16  = lane & 15u;
    const uint32_t hw   = lane >> 4u;
    const uint32_t wy   = warp >> 1u;  // 0..3 -> 16 M rows
    const uint32_t wx   = warp & 1u;   // 0..1 -> 32 N cols (2x16)

    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t total_kt = K >> 6u;  // 64-elem tiles
    const uint32_t kt_beg = (total_kt * kz) / sk;
    const uint32_t kt_end = (total_kt * (kz + 1u)) / sk;

    __shared__ alignas(16) uint16_t sA[64][72];
    __shared__ alignas(16) uint16_t sB[64][72];

    v8f acc0 = {0,0,0,0,0,0,0,0};
    v8f acc1 = {0,0,0,0,0,0,0,0};

    const uint32_t row_id = tid >> 2u;         // 0..63
    const uint32_t sub4   = tid & 3u;          // 0..3 -> 16 elems per thread
    const uint32_t col_16 = sub4 << 4u;        // 0, 16, 32, 48
    const bool use_bf16   = (b_dtype == 2u);

    for (uint32_t kt = kt_beg; kt < kt_end; ++kt) {
        const uint32_t k0 = kt << 6u;
        // Stage A[64][64]: 256 threads x 16 floats = 4096 elems!
        const uint32_t gm = m0 + row_id;
        if (gm < M) {
            const float4* ap = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(gm) * K + k0 + col_16);
            uint32_t* dst = reinterpret_cast<uint32_t*>(&sA[row_id][col_16]);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float4 v = ap[j];
                dst[j * 2u + 0u] = use_bf16 ? rdna3_pk_bf16(v.x, v.y) : rdna3_pk_f16(v.x, v.y);
                dst[j * 2u + 1u] = use_bf16 ? rdna3_pk_bf16(v.z, v.w) : rdna3_pk_f16(v.z, v.w);
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&sA[row_id][col_16]);
            dst[0] = make_uint4(0u, 0u, 0u, 0u);
            dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }

        // Stage B[64][64]: 256 threads x 16 weights = 4096 elems!
        const uint32_t gn = n0 + row_id;
        if (gn < N) {
            if (b_dtype == 2u || b_dtype == 1u) {
                // Direct 32-byte coalesced copy (BF16 or F16 -> LDS with ZERO conversion!)
                const uint4* bp = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(gn) * K + k0 + col_16);
                uint4* dst = reinterpret_cast<uint4*>(&sB[row_id][col_16]);
                dst[0] = bp[0];
                dst[1] = bp[1];
            } else if (b_dtype == 7u) {
                const uint8_t* bp = B + static_cast<std::size_t>(gn) * K + k0 + col_16;
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    dst[j] = rdna3_pk_f16(fp8_e4m3_to_f32(bp[j * 2u]), fp8_e4m3_to_f32(bp[j * 2u + 1u]));
                }
            } else if (b_dtype == 12u) {
                const int8_t* bp = reinterpret_cast<const int8_t*>(B) + static_cast<std::size_t>(gn) * K + k0 + col_16;
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    dst[j] = rdna3_pk_f16(static_cast<float>(bp[j * 2u]), static_cast<float>(bp[j * 2u + 1u]));
                }
            } else if (b_dtype == 11u) {
                const std::size_t rb = (K >> 1u) + (K >> 4u);
                const uint8_t* rp = B + static_cast<std::size_t>(gn) * rb;
                const uint32_t kc = k0 + col_16;
                const uint8_t* np = rp + (kc >> 1u);
                const uint32_t w0 = rad_ggml_ld_u32(np + 0u);
                const uint32_t w1 = rad_ggml_ld_u32(np + 4u);
                const __half2 dh2 = __half2half2(__float2half(fp8_e4m3_to_f32(rp[(K >> 1u) + (kc >> 4u)])));
                auto sc_h2 = [&](uint32_t hbits) -> uint32_t {
                    __half2 h = *reinterpret_cast<const __half2*>(&hbits);
                    h = __hmul2(h, dh2);
                    return *reinterpret_cast<const uint32_t*>(&h);
                };
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
                dst[0] = sc_h2(rdna3_e2m1_byte_to_f16x2(w0));
                dst[1] = sc_h2(rdna3_e2m1_byte_to_f16x2(w0 >> 8u));
                dst[2] = sc_h2(rdna3_e2m1_byte_to_f16x2(w0 >> 16u));
                dst[3] = sc_h2(rdna3_e2m1_byte_to_f16x2(w0 >> 24u));
                dst[4] = sc_h2(rdna3_e2m1_byte_to_f16x2(w1));
                dst[5] = sc_h2(rdna3_e2m1_byte_to_f16x2(w1 >> 8u));
                dst[6] = sc_h2(rdna3_e2m1_byte_to_f16x2(w1 >> 16u));
                dst[7] = sc_h2(rdna3_e2m1_byte_to_f16x2(w1 >> 24u));
            } else if (b_dtype == 10u) {
                const std::size_t rb = K + (K >> 5u);
                const uint8_t* rp = B + static_cast<std::size_t>(gn) * rb;
                const uint32_t kc = k0 + col_16;
                const uint8_t* wp = rp + kc;
                const uint8_t e8 = rp[K + (kc >> 5u)];
                const float d = e8m0_to_f32_full_gpu(e8);
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
                if (e8 >= 105u && e8 <= 132u) {
                    const uint32_t w0 = rad_ggml_ld_u32(wp + 0u);
                    const uint32_t w1 = rad_ggml_ld_u32(wp + 4u);
                    const uint32_t w2 = rad_ggml_ld_u32(wp + 8u);
                    const uint32_t w3 = rad_ggml_ld_u32(wp + 12u);
                    const __half2 dh2 = __half2half2(__float2half(d * 256.0f));
                    auto sc_h2 = [&](uint32_t hbits) -> uint32_t {
                        __half2 h = *reinterpret_cast<const __half2*>(&hbits);
                        h = __hmul2(h, dh2);
                        return *reinterpret_cast<const uint32_t*>(&h);
                    };
                    dst[0] = sc_h2(rdna3_fp8_lo2_to_f16x2_s8(w0));
                    dst[1] = sc_h2(rdna3_fp8_hi2_to_f16x2_s8(w0));
                    dst[2] = sc_h2(rdna3_fp8_lo2_to_f16x2_s8(w1));
                    dst[3] = sc_h2(rdna3_fp8_hi2_to_f16x2_s8(w1));
                    dst[4] = sc_h2(rdna3_fp8_lo2_to_f16x2_s8(w2));
                    dst[5] = sc_h2(rdna3_fp8_hi2_to_f16x2_s8(w2));
                    dst[6] = sc_h2(rdna3_fp8_lo2_to_f16x2_s8(w3));
                    dst[7] = sc_h2(rdna3_fp8_hi2_to_f16x2_s8(w3));
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        dst[j] = rdna3_pk_f16(fp8_e4m3_to_f32(wp[j * 2u]) * d, fp8_e4m3_to_f32(wp[j * 2u + 1u]) * d);
                    }
                }
            } else {
                // MXFP4: 64 elems = 2 blocks of 32 (each 17B). sub4 = 0,1 -> blk0 (lo/hi 16); sub4 = 2,3 -> blk1 (lo/hi 16)
                const uint32_t nb = K >> 5u;
                const uint32_t blk_idx = (k0 >> 5u) + (sub4 >> 1u);
                const uint8_t* bp = B + (static_cast<std::size_t>(gn) * nb + blk_idx) * 17u;
                const float d = e8m0_to_f32_half_gpu(bp[0]);
                const uint32_t hi = sub4 & 1u;
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint8_t p0 = bp[1u + j * 2u];
                    const uint8_t p1 = bp[1u + j * 2u + 1u];
                    const float q0 = static_cast<float>(mxfp4_nib_to_i8(hi ? (p0 >> 4u) : (p0 & 0x0Fu))) * d;
                    const float q1 = static_cast<float>(mxfp4_nib_to_i8(hi ? (p1 >> 4u) : (p1 & 0x0Fu))) * d;
                    dst[j] = rdna3_pk_f16(q0, q1);
                }
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&sB[row_id][col_16]);
            dst[0] = make_uint4(0u, 0u, 0u, 0u);
            dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t a_r  = wy * 16u + r16;
        const uint32_t b_r0 = wx * 32u + r16;
        const uint32_t b_r1 = b_r0 + 16u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            if (use_bf16) {
                union { uint4 v[2]; v16bf f; } af, b0, b1;
                const uint4* ap = reinterpret_cast<const uint4*>(&sA[a_r][ks]);
                const uint4* p0 = reinterpret_cast<const uint4*>(&sB[b_r0][ks]);
                const uint4* p1 = reinterpret_cast<const uint4*>(&sB[b_r1][ks]);
                af.v[0] = ap[0]; af.v[1] = ap[1];
                b0.v[0] = p0[0]; b0.v[1] = p0[1];
                b1.v[0] = p1[0]; b1.v[1] = p1[1];
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af.f, b0.f, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af.f, b1.f, acc1);
            } else {
                union { uint4 v[2]; v16hf f; } af, b0, b1;
                const uint4* ap = reinterpret_cast<const uint4*>(&sA[a_r][ks]);
                const uint4* p0 = reinterpret_cast<const uint4*>(&sB[b_r0][ks]);
                const uint4* p1 = reinterpret_cast<const uint4*>(&sB[b_r1][ks]);
                af.v[0] = ap[0]; af.v[1] = ap[1];
                b0.v[0] = p0[0]; b0.v[1] = p0[1];
                b1.v[0] = p1[0]; b1.v[1] = p1[1];
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b0.f, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b1.f, acc1);
            }
        }
        __syncthreads();
    }

    const uint32_t gn0 = n0 + wx * 32u + r16;
    const uint32_t gn1 = gn0 + 16u;
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t gm = m0 + wy * 16u + 2u * e + hw;
        if (gm < M) {
            if (gn0 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm) * N + gn0;
                const float val = alpha * acc0[e];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
            if (gn1 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm) * N + gn1;
                const float val = alpha * acc1[e];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)b_dtype; (void)alpha; (void)beta;
#endif
}

// 6b. RDNA3 32x32x64 Wave32 WMMA for BF16/F16/FP8/MXFP4 + Split-K (M=8..47)
__global__ void __launch_bounds__(128)
k_gemm_dense_rdna3_wmma_32x32(const float* __restrict__ A, const uint8_t* __restrict__ B,
                              float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                              uint32_t b_dtype, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_WMMA
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v16bf = __bf16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;   // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t r16  = lane & 15u;
    const uint32_t hw   = lane >> 4u;
    const uint32_t wy   = warp >> 1u;  // 0..1 -> 16 M rows
    const uint32_t wx   = warp & 1u;   // 0..1 -> 16 N cols

    const uint32_t n0 = blockIdx.x * 32u;
    const uint32_t m0 = blockIdx.y * 32u;
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t total_kt = K >> 6u;
    const uint32_t kt_beg = (total_kt * kz) / sk;
    const uint32_t kt_end = (total_kt * (kz + 1u)) / sk;

    __shared__ alignas(16) uint16_t sA[32][72];
    __shared__ alignas(16) uint16_t sB[32][72];

    v8f acc = {0,0,0,0,0,0,0,0};

    const uint32_t row_id = tid >> 2u;   // 0..31
    const uint32_t sub4   = tid & 3u;    // 0..3 -> 16 elems
    const uint32_t col_16 = sub4 << 4u;
    const bool use_bf16   = (b_dtype == 2u);

    for (uint32_t kt = kt_beg; kt < kt_end; ++kt) {
        const uint32_t k0 = kt << 6u;
        const uint32_t gm = m0 + row_id;
        if (gm < M) {
            const float4* ap = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(gm) * K + k0 + col_16);
            uint32_t* dst = reinterpret_cast<uint32_t*>(&sA[row_id][col_16]);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float4 v = ap[j];
                dst[j * 2u + 0u] = use_bf16 ? rdna3_pk_bf16(v.x, v.y) : rdna3_pk_f16(v.x, v.y);
                dst[j * 2u + 1u] = use_bf16 ? rdna3_pk_bf16(v.z, v.w) : rdna3_pk_f16(v.z, v.w);
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&sA[row_id][col_16]);
            dst[0] = make_uint4(0u, 0u, 0u, 0u);
            dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }

        const uint32_t gn = n0 + row_id;
        if (gn < N) {
            if (b_dtype == 2u || b_dtype == 1u) {
                const uint4* bp = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(gn) * K + k0 + col_16);
                uint4* dst = reinterpret_cast<uint4*>(&sB[row_id][col_16]);
                dst[0] = bp[0];
                dst[1] = bp[1];
            } else if (b_dtype == 7u) {
                const uint8_t* bp = B + static_cast<std::size_t>(gn) * K + k0 + col_16;
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    dst[j] = rdna3_pk_f16(fp8_e4m3_to_f32(bp[j * 2u]), fp8_e4m3_to_f32(bp[j * 2u + 1u]));
                }
            } else if (b_dtype == 12u) {
                const int8_t* bp = reinterpret_cast<const int8_t*>(B) + static_cast<std::size_t>(gn) * K + k0 + col_16;
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    dst[j] = rdna3_pk_f16(static_cast<float>(bp[j * 2u]), static_cast<float>(bp[j * 2u + 1u]));
                }
            } else if (b_dtype == 11u) {
                const std::size_t rb = (K >> 1u) + (K >> 4u);
                const uint8_t* rp = B + static_cast<std::size_t>(gn) * rb;
                const uint32_t kc = k0 + col_16;
                const uint8_t* np = rp + (kc >> 1u);
                const uint32_t w0 = rad_ggml_ld_u32(np + 0u);
                const uint32_t w1 = rad_ggml_ld_u32(np + 4u);
                const __half2 dh2 = __half2half2(__float2half(fp8_e4m3_to_f32(rp[(K >> 1u) + (kc >> 4u)])));
                auto sc_h2 = [&](uint32_t hbits) -> uint32_t {
                    __half2 h = *reinterpret_cast<const __half2*>(&hbits);
                    h = __hmul2(h, dh2);
                    return *reinterpret_cast<const uint32_t*>(&h);
                };
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
                dst[0] = sc_h2(rdna3_e2m1_byte_to_f16x2(w0));
                dst[1] = sc_h2(rdna3_e2m1_byte_to_f16x2(w0 >> 8u));
                dst[2] = sc_h2(rdna3_e2m1_byte_to_f16x2(w0 >> 16u));
                dst[3] = sc_h2(rdna3_e2m1_byte_to_f16x2(w0 >> 24u));
                dst[4] = sc_h2(rdna3_e2m1_byte_to_f16x2(w1));
                dst[5] = sc_h2(rdna3_e2m1_byte_to_f16x2(w1 >> 8u));
                dst[6] = sc_h2(rdna3_e2m1_byte_to_f16x2(w1 >> 16u));
                dst[7] = sc_h2(rdna3_e2m1_byte_to_f16x2(w1 >> 24u));
            } else if (b_dtype == 10u) {
                const std::size_t rb = K + (K >> 5u);
                const uint8_t* rp = B + static_cast<std::size_t>(gn) * rb;
                const uint32_t kc = k0 + col_16;
                const uint8_t* wp = rp + kc;
                const uint8_t e8 = rp[K + (kc >> 5u)];
                const float d = e8m0_to_f32_full_gpu(e8);
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
                if (e8 >= 105u && e8 <= 132u) {
                    const uint32_t w0 = rad_ggml_ld_u32(wp + 0u);
                    const uint32_t w1 = rad_ggml_ld_u32(wp + 4u);
                    const uint32_t w2 = rad_ggml_ld_u32(wp + 8u);
                    const uint32_t w3 = rad_ggml_ld_u32(wp + 12u);
                    const __half2 dh2 = __half2half2(__float2half(d * 256.0f));
                    auto sc_h2 = [&](uint32_t hbits) -> uint32_t {
                        __half2 h = *reinterpret_cast<const __half2*>(&hbits);
                        h = __hmul2(h, dh2);
                        return *reinterpret_cast<const uint32_t*>(&h);
                    };
                    dst[0] = sc_h2(rdna3_fp8_lo2_to_f16x2_s8(w0));
                    dst[1] = sc_h2(rdna3_fp8_hi2_to_f16x2_s8(w0));
                    dst[2] = sc_h2(rdna3_fp8_lo2_to_f16x2_s8(w1));
                    dst[3] = sc_h2(rdna3_fp8_hi2_to_f16x2_s8(w1));
                    dst[4] = sc_h2(rdna3_fp8_lo2_to_f16x2_s8(w2));
                    dst[5] = sc_h2(rdna3_fp8_hi2_to_f16x2_s8(w2));
                    dst[6] = sc_h2(rdna3_fp8_lo2_to_f16x2_s8(w3));
                    dst[7] = sc_h2(rdna3_fp8_hi2_to_f16x2_s8(w3));
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        dst[j] = rdna3_pk_f16(fp8_e4m3_to_f32(wp[j * 2u]) * d, fp8_e4m3_to_f32(wp[j * 2u + 1u]) * d);
                    }
                }
            } else {
                const uint32_t nb = K >> 5u;
                const uint32_t blk_idx = (k0 >> 5u) + (sub4 >> 1u);
                const uint8_t* bp = B + (static_cast<std::size_t>(gn) * nb + blk_idx) * 17u;
                const float d = e8m0_to_f32_half_gpu(bp[0]);
                const uint32_t hi = sub4 & 1u;
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint8_t p0 = bp[1u + j * 2u];
                    const uint8_t p1 = bp[1u + j * 2u + 1u];
                    const float q0 = static_cast<float>(mxfp4_nib_to_i8(hi ? (p0 >> 4u) : (p0 & 0x0Fu))) * d;
                    const float q1 = static_cast<float>(mxfp4_nib_to_i8(hi ? (p1 >> 4u) : (p1 & 0x0Fu))) * d;
                    dst[j] = rdna3_pk_f16(q0, q1);
                }
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&sB[row_id][col_16]);
            dst[0] = make_uint4(0u, 0u, 0u, 0u);
            dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t a_r = wy * 16u + r16;
        const uint32_t b_r = wx * 16u + r16;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            if (use_bf16) {
                union { uint4 v[2]; v16bf f; } af, bf;
                const uint4* ap = reinterpret_cast<const uint4*>(&sA[a_r][ks]);
                const uint4* bp = reinterpret_cast<const uint4*>(&sB[b_r][ks]);
                af.v[0] = ap[0]; af.v[1] = ap[1];
                bf.v[0] = bp[0]; bf.v[1] = bp[1];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af.f, bf.f, acc);
            } else {
                union { uint4 v[2]; v16hf f; } af, bf;
                const uint4* ap = reinterpret_cast<const uint4*>(&sA[a_r][ks]);
                const uint4* bp = reinterpret_cast<const uint4*>(&sB[b_r][ks]);
                af.v[0] = ap[0]; af.v[1] = ap[1];
                bf.v[0] = bp[0]; bf.v[1] = bp[1];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, bf.f, acc);
            }
        }
        __syncthreads();
    }

    const uint32_t gn = n0 + wx * 16u + r16;
    if (gn < N) {
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t gm = m0 + wy * 16u + 2u * e + hw;
            if (gm < M) {
                const std::size_t oi = static_cast<std::size_t>(gm) * N + gn;
                const float val = alpha * acc[e];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)b_dtype; (void)alpha; (void)beta;
#endif
}

// 6c. RDNA3 64x64x64 Q8_0 FP16 WMMA + Split-K (all 256 threads cooperate, K%64==0)
__global__ void __launch_bounds__(256)
k_q8_0_rdna3_wmma_64x64(const float* __restrict__ A, const uint8_t* __restrict__ B,
                        float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                        std::size_t row_bytes, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_WMMA
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t r16  = lane & 15u;
    const uint32_t hw   = lane >> 4u;
    const uint32_t wy   = warp >> 1u;  // 0..3 -> 16 M rows
    const uint32_t wx   = warp & 1u;   // 0..1 -> 32 N cols (2x16)

    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t total_kt = K >> 6u;
    const uint32_t kt_beg = (total_kt * kz) / sk;
    const uint32_t kt_end = (total_kt * (kz + 1u)) / sk;

    __shared__ alignas(16) __fp16 sA[64][72];
    __shared__ alignas(16) __fp16 sB[64][72];

    v8f acc0 = {0,0,0,0,0,0,0,0};
    v8f acc1 = {0,0,0,0,0,0,0,0};

    const uint32_t row_id = tid >> 2u;   // 0..63
    const uint32_t sub4   = tid & 3u;    // 0..3 -> 16 elems
    const uint32_t col_16 = sub4 << 4u;

    for (uint32_t kt = kt_beg; kt < kt_end; ++kt) {
        const uint32_t k0 = kt << 6u;
        const uint32_t gm = m0 + row_id;
        if (gm < M) {
            const float4* ap = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(gm) * K + k0 + col_16);
            uint32_t* dst = reinterpret_cast<uint32_t*>(&sA[row_id][col_16]);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float4 v = ap[j];
                dst[j * 2u + 0u] = rdna3_pk_f16(v.x, v.y);
                dst[j * 2u + 1u] = rdna3_pk_f16(v.z, v.w);
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&sA[row_id][col_16]);
            dst[0] = make_uint4(0u, 0u, 0u, 0u);
            dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }

        const uint32_t gn = n0 + row_id;
        if (gn < N) {
            const uint32_t blk_u = (kt << 1u) + (sub4 >> 1u);
            const uint32_t half_off = (sub4 & 1u) << 4u;
            const uint8_t* bp = B + static_cast<std::size_t>(gn) * row_bytes + static_cast<std::size_t>(blk_u) * 34u;
            const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
            const uint8_t* qp = bp + 2u + half_off;
            uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t w = rad_ggml_ld_u32(qp + j * 4u);
                const float v0 = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * d;
                const float v1 = static_cast<float>(static_cast<int8_t>((w >> 8u) & 0xFFu)) * d;
                const float v2 = static_cast<float>(static_cast<int8_t>((w >> 16u) & 0xFFu)) * d;
                const float v3 = static_cast<float>(static_cast<int8_t>((w >> 24u) & 0xFFu)) * d;
                dst[j * 2u + 0u] = rdna3_pk_f16(v0, v1);
                dst[j * 2u + 1u] = rdna3_pk_f16(v2, v3);
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&sB[row_id][col_16]);
            dst[0] = make_uint4(0u, 0u, 0u, 0u);
            dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t a_r  = wy * 16u + r16;
        const uint32_t b_r0 = wx * 32u + r16;
        const uint32_t b_r1 = b_r0 + 16u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            union { uint4 v[2]; v16hf f; } af, b0, b1;
            const uint4* ap = reinterpret_cast<const uint4*>(&sA[a_r][ks]);
            const uint4* p0 = reinterpret_cast<const uint4*>(&sB[b_r0][ks]);
            const uint4* p1 = reinterpret_cast<const uint4*>(&sB[b_r1][ks]);
            af.v[0] = ap[0]; af.v[1] = ap[1];
            b0.v[0] = p0[0]; b0.v[1] = p0[1];
            b1.v[0] = p1[0]; b1.v[1] = p1[1];
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b0.f, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b1.f, acc1);
        }
        __syncthreads();
    }

    const uint32_t gn0 = n0 + wx * 32u + r16;
    const uint32_t gn1 = gn0 + 16u;
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t gm = m0 + wy * 16u + 2u * e + hw;
        if (gm < M) {
            if (gn0 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm) * N + gn0;
                const float val = alpha * acc0[e];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
            if (gn1 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm) * N + gn1;
                const float val = alpha * acc1[e];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

// 6d. RDNA3 32x32x64 Q8_0 FP16 WMMA + Split-K (M=8..47)
__global__ void __launch_bounds__(128)
k_q8_0_rdna3_wmma_32x32(const float* __restrict__ A, const uint8_t* __restrict__ B,
                        float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                        std::size_t row_bytes, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_WMMA
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t r16  = lane & 15u;
    const uint32_t hw   = lane >> 4u;
    const uint32_t wy   = warp >> 1u;
    const uint32_t wx   = warp & 1u;

    const uint32_t n0 = blockIdx.x * 32u;
    const uint32_t m0 = blockIdx.y * 32u;
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t total_kt = K >> 6u;
    const uint32_t kt_beg = (total_kt * kz) / sk;
    const uint32_t kt_end = (total_kt * (kz + 1u)) / sk;

    __shared__ alignas(16) __fp16 sA[32][72];
    __shared__ alignas(16) __fp16 sB[32][72];

    v8f acc = {0,0,0,0,0,0,0,0};

    const uint32_t row_id = tid >> 2u;   // 0..31
    const uint32_t sub4   = tid & 3u;
    const uint32_t col_16 = sub4 << 4u;

    for (uint32_t kt = kt_beg; kt < kt_end; ++kt) {
        const uint32_t k0 = kt << 6u;
        const uint32_t gm = m0 + row_id;
        if (gm < M) {
            const float4* ap = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(gm) * K + k0 + col_16);
            uint32_t* dst = reinterpret_cast<uint32_t*>(&sA[row_id][col_16]);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float4 v = ap[j];
                dst[j * 2u + 0u] = rdna3_pk_f16(v.x, v.y);
                dst[j * 2u + 1u] = rdna3_pk_f16(v.z, v.w);
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&sA[row_id][col_16]);
            dst[0] = make_uint4(0u, 0u, 0u, 0u);
            dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }

        const uint32_t gn = n0 + row_id;
        if (gn < N) {
            const uint32_t blk_u = (kt << 1u) + (sub4 >> 1u);
            const uint32_t half_off = (sub4 & 1u) << 4u;
            const uint8_t* bp = B + static_cast<std::size_t>(gn) * row_bytes + static_cast<std::size_t>(blk_u) * 34u;
            const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
            const uint8_t* qp = bp + 2u + half_off;
            uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t w = rad_ggml_ld_u32(qp + j * 4u);
                const float v0 = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * d;
                const float v1 = static_cast<float>(static_cast<int8_t>((w >> 8u) & 0xFFu)) * d;
                const float v2 = static_cast<float>(static_cast<int8_t>((w >> 16u) & 0xFFu)) * d;
                const float v3 = static_cast<float>(static_cast<int8_t>((w >> 24u) & 0xFFu)) * d;
                dst[j * 2u + 0u] = rdna3_pk_f16(v0, v1);
                dst[j * 2u + 1u] = rdna3_pk_f16(v2, v3);
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&sB[row_id][col_16]);
            dst[0] = make_uint4(0u, 0u, 0u, 0u);
            dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t a_r = wy * 16u + r16;
        const uint32_t b_r = wx * 16u + r16;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            union { uint4 v[2]; v16hf f; } af, bf;
            const uint4* ap = reinterpret_cast<const uint4*>(&sA[a_r][ks]);
            const uint4* bp = reinterpret_cast<const uint4*>(&sB[b_r][ks]);
            af.v[0] = ap[0]; af.v[1] = ap[1];
            bf.v[0] = bp[0]; bf.v[1] = bp[1];
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, bf.f, acc);
        }
        __syncthreads();
    }

    const uint32_t gn = n0 + wx * 16u + r16;
    if (gn < N) {
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t gm = m0 + wy * 16u + 2u * e + hw;
            if (gm < M) {
                const std::size_t oi = static_cast<std::size_t>(gm) * N + gn;
                const float val = alpha * acc[e];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

// 6e. RDNA3 64x64x64 Q6_K FP16 WMMA + Split-K (Qwen4-35B Q6_K prefill beast! K%256==0)
//     All 256 threads cooperate: 4 threads/row unpack 16 Q6_K weights each -> 4 WMMAs per barrier!
__global__ void __launch_bounds__(256)
k_q6k_rdna3_wmma_64x64(const float* __restrict__ A, const uint8_t* __restrict__ B,
                       float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                       std::size_t row_bytes, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_WMMA
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t r16  = lane & 15u;
    const uint32_t hw   = lane >> 4u;
    const uint32_t wy   = warp >> 1u;
    const uint32_t wx   = warp & 1u;

    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t total_sb = K >> 8u;  // 256-elem superblocks
    const uint32_t sb_beg = (total_sb * kz) / sk;
    const uint32_t sb_end = (total_sb * (kz + 1u)) / sk;

    __shared__ alignas(16) __fp16 sA[64][72];
    __shared__ alignas(16) __fp16 sB[64][72];

    v8f acc0 = {0,0,0,0,0,0,0,0};
    v8f acc1 = {0,0,0,0,0,0,0,0};

    const uint32_t row_id = tid >> 2u;   // 0..63
    const uint32_t sub4   = tid & 3u;    // 0..3 -> 16 elems (one Q6_K sub-scale group!)
    const uint32_t col_16 = sub4 << 4u;

    for (uint32_t sb = sb_beg; sb < sb_end; ++sb) {
        const uint8_t* b_sb = (n0 + row_id < N)
            ? (B + static_cast<std::size_t>(n0 + row_id) * row_bytes + static_cast<std::size_t>(sb) * 210u)
            : nullptr;
        const float d_sb = b_sb ? rad_ggml_f16_to_f32(rad_ggml_ld_u16(b_sb + 208u)) : 0.0f;

        // 4 K-chunks of 64 elements per 256-element Q6_K superblock
        #pragma unroll
        for (uint32_t chunk = 0u; chunk < 4u; ++chunk) {
            const uint32_t k0 = (sb << 8u) + (chunk << 6u);

            // Stage A[64][64]
            const uint32_t gm = m0 + row_id;
            if (gm < M) {
                const float4* ap = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(gm) * K + k0 + col_16);
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sA[row_id][col_16]);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float4 v = ap[j];
                    dst[j * 2u + 0u] = rdna3_pk_f16(v.x, v.y);
                    dst[j * 2u + 1u] = rdna3_pk_f16(v.z, v.w);
                }
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&sA[row_id][col_16]);
                dst[0] = make_uint4(0u, 0u, 0u, 0u);
                dst[1] = make_uint4(0u, 0u, 0u, 0u);
            }

            // Stage B[64][64] from Q6_K: each sub4 owns exactly 16 contiguous elements with 1 int8 scale!
            // chunk=0..3 -> half_128 = chunk >> 1 (0 or 1), q_quad = ((chunk & 1) << 1) + (sub4 >> 1) (0..3)!
            // Wait: in Q6_K, elements 0..127 are split into 4 groups of 32:
            //   l in 0..31:
            //     el[l +  0] = (ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4) - 32, scale sc[is + 0]
            //     el[l + 32] = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4) - 32, scale sc[is + 2]
            //     el[l + 64] = (ql[l]      >> 4 ) | (((qh[l] >> 4) & 3) << 4) - 32, scale sc[is + 4]
            //     el[l + 96] = (ql[l + 32] >> 4 ) | (((qh[l] >> 6) & 3) << 4) - 32, scale sc[is + 6]
            //   where is = l / 16 (0 or 1)!
            if (b_sb) {
                const uint32_t h128   = chunk >> 1u;            // 0 or 1 (which 128-elem half)
                const uint32_t g64    = chunk & 1u;             // 0 -> [0..63], 1 -> [64..127]
                const uint32_t g32    = sub4 >> 1u;             // 0 -> first 32 of chunk, 1 -> second 32 of chunk
                const uint32_t is16   = sub4 & 1u;              // 0 -> l=0..15, 1 -> l=16..31
                const uint32_t sc_idx = h128 * 8u + g64 * 4u + g32 * 2u + is16;
                const float ds = d_sb * static_cast<float>(reinterpret_cast<const int8_t*>(b_sb + 192u)[sc_idx]);
                const uint8_t* ql_p = b_sb + h128 * 64u + g32 * 32u + is16 * 16u;
                const uint8_t* qh_p = b_sb + 128u + h128 * 32u + is16 * 16u;
                const uint32_t ql_sh = g64 * 4u;
                const uint32_t qh_sh = (g64 * 2u + g32) * 2u;
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t l0 = j * 2u;
                    const uint32_t l1 = l0 + 1u;
                    const int q0 = static_cast<int>(((ql_p[l0] >> ql_sh) & 0x0Fu) | (((qh_p[l0] >> qh_sh) & 3u) << 4u)) - 32;
                    const int q1 = static_cast<int>(((ql_p[l1] >> ql_sh) & 0x0Fu) | (((qh_p[l1] >> qh_sh) & 3u) << 4u)) - 32;
                    dst[j] = rdna3_pk_f16(static_cast<float>(q0) * ds, static_cast<float>(q1) * ds);
                }
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&sB[row_id][col_16]);
                dst[0] = make_uint4(0u, 0u, 0u, 0u);
                dst[1] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const uint32_t a_r  = wy * 16u + r16;
            const uint32_t b_r0 = wx * 32u + r16;
            const uint32_t b_r1 = b_r0 + 16u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                union { uint4 v[2]; v16hf f; } af, b0, b1;
                const uint4* ap = reinterpret_cast<const uint4*>(&sA[a_r][ks]);
                const uint4* p0 = reinterpret_cast<const uint4*>(&sB[b_r0][ks]);
                const uint4* p1 = reinterpret_cast<const uint4*>(&sB[b_r1][ks]);
                af.v[0] = ap[0]; af.v[1] = ap[1];
                b0.v[0] = p0[0]; b0.v[1] = p0[1];
                b1.v[0] = p1[0]; b1.v[1] = p1[1];
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b0.f, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b1.f, acc1);
            }
            __syncthreads();
        }
    }

    const uint32_t gn0 = n0 + wx * 32u + r16;
    const uint32_t gn1 = gn0 + 16u;
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t gm = m0 + wy * 16u + 2u * e + hw;
        if (gm < M) {
            if (gn0 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm) * N + gn0;
                const float val = alpha * acc0[e];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
            if (gn1 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm) * N + gn1;
                const float val = alpha * acc1[e];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}

// 6f. RDNA3 64x64x64 Q4_K FP16 WMMA + Split-K (K%256==0)
//     256 threads = 64 rows x 4 threads/row; each thread unpacks 16 Q4_K nibbles per 64-K chunk
//     using a hoisted 128-bit uint4 header load + 1x 128-bit qs load -> 4 WMMAs per barrier!
__global__ void __launch_bounds__(256)
k_q4k_rdna3_wmma_64x64(const float* __restrict__ A, const uint8_t* __restrict__ B,
                       float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                       std::size_t row_bytes, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_WMMA
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t r16  = lane & 15u;
    const uint32_t hw   = lane >> 4u;
    const uint32_t wy   = warp >> 1u;
    const uint32_t wx   = warp & 1u;

    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t total_sb = K >> 8u;
    const uint32_t sb_beg = (total_sb * kz) / sk;
    const uint32_t sb_end = (total_sb * (kz + 1u)) / sk;

    __shared__ alignas(16) __fp16 sA[64][72];
    __shared__ alignas(16) __fp16 sB[64][72];

    v8f acc0 = {0,0,0,0,0,0,0,0};
    v8f acc1 = {0,0,0,0,0,0,0,0};

    const uint32_t row_id = tid >> 2u;   // 0..63
    const uint32_t sub4   = tid & 3u;    // 0..3 -> 16 elems
    const uint32_t col_16 = sub4 << 4u;
    const uint32_t hi_nib = sub4 >> 1u;  // 0 -> low nibbles (u=2*chunk), 1 -> high nibbles (u=2*chunk+1)
    const uint32_t half16 = sub4 & 1u;   // 0 -> bytes 0..15, 1 -> bytes 16..31 of chunk qs
    const uint32_t sh_nib = hi_nib << 2u;

    for (uint32_t sb = sb_beg; sb < sb_end; ++sb) {
        const uint8_t* b_sb = (n0 + row_id < N)
            ? (B + static_cast<std::size_t>(n0 + row_id) * row_bytes + static_cast<std::size_t>(sb) * 144u)
            : nullptr;
        uint4 hdr = make_uint4(0u, 0u, 0u, 0u);
        float d_sb = 0.0f, dmin_sb = 0.0f;
        if (b_sb) {
            hdr = *reinterpret_cast<const uint4*>(b_sb);
            d_sb    = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
            dmin_sb = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
        }

        #pragma unroll
        for (uint32_t chunk = 0u; chunk < 4u; ++chunk) {
            const uint32_t k0 = (sb << 8u) + (chunk << 6u);

            const uint32_t gm = m0 + row_id;
            if (gm < M) {
                const float4* ap = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(gm) * K + k0 + col_16);
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sA[row_id][col_16]);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float4 v = ap[j];
                    dst[j * 2u + 0u] = rdna3_pk_f16(v.x, v.y);
                    dst[j * 2u + 1u] = rdna3_pk_f16(v.z, v.w);
                }
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&sA[row_id][col_16]);
                dst[0] = make_uint4(0u, 0u, 0u, 0u);
                dst[1] = make_uint4(0u, 0u, 0u, 0u);
            }

            if (b_sb) {
                const uint32_t u = (chunk << 1u) + hi_nib;
                uint32_t sc, mn;
                q4k_scale_min_u32(u, hdr.y, hdr.z, hdr.w, sc, mn);
                const float ds = d_sb * static_cast<float>(sc);
                const float dm = -dmin_sb * static_cast<float>(mn);
                const uint4 qv = *reinterpret_cast<const uint4*>(b_sb + 16u + chunk * 32u + half16 * 16u);
                const uint32_t qw[4] = { qv.x >> sh_nib, qv.y >> sh_nib, qv.z >> sh_nib, qv.w >> sh_nib };
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[row_id][col_16]);
                #pragma unroll
                for (uint32_t w = 0u; w < 4u; ++w) {
                    const uint32_t x = qw[w];
                    const float f0 = fmaf(static_cast<float>(x & 0x0Fu), ds, dm);
                    const float f1 = fmaf(static_cast<float>((x >> 8u) & 0x0Fu), ds, dm);
                    const float f2 = fmaf(static_cast<float>((x >> 16u) & 0x0Fu), ds, dm);
                    const float f3 = fmaf(static_cast<float>((x >> 24u) & 0x0Fu), ds, dm);
                    dst[w * 2u + 0u] = rdna3_pk_f16(f0, f1);
                    dst[w * 2u + 1u] = rdna3_pk_f16(f2, f3);
                }
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&sB[row_id][col_16]);
                dst[0] = make_uint4(0u, 0u, 0u, 0u);
                dst[1] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const uint32_t a_r  = wy * 16u + r16;
            const uint32_t b_r0 = wx * 32u + r16;
            const uint32_t b_r1 = b_r0 + 16u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                union { uint4 v[2]; v16hf f; } af, b0, b1;
                const uint4* ap = reinterpret_cast<const uint4*>(&sA[a_r][ks]);
                const uint4* p0 = reinterpret_cast<const uint4*>(&sB[b_r0][ks]);
                const uint4* p1 = reinterpret_cast<const uint4*>(&sB[b_r1][ks]);
                af.v[0] = ap[0]; af.v[1] = ap[1];
                b0.v[0] = p0[0]; b0.v[1] = p0[1];
                b1.v[0] = p1[0]; b1.v[1] = p1[1];
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b0.f, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b1.f, acc1);
            }
            __syncthreads();
        }
    }

    const uint32_t gn0 = n0 + wx * 32u + r16;
    const uint32_t gn1 = gn0 + 16u;
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t gm = m0 + wy * 16u + 2u * e + hw;
        if (gm < M) {
            if (gn0 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm) * N + gn0;
                const float val = alpha * acc0[e];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
            if (gn1 < N) {
                const std::size_t oi = static_cast<std::size_t>(gm) * N + gn1;
                const float val = alpha * acc1[e];
                if (sk > 1u) atomicAdd(&C[oi], val);
                else C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta;
#endif
}


// ============================================================================
// 6c. RDNA3 High-Bandwidth NVFP4_SPLIT & MXFP8 Decode GEMV (M = 1..6, K % 32 == 0)
//     Uses bit-exact 2-op/weight FP8->FP16*2^-8 (folding 256.0f into alpha),
//     byte-level 1-perm E2M1, coalesced uint16_t FP8 scale unpack, 1-row 2x
//     nontemporal prefetch, plus fused Gate+Up+SiLU->F16 and fused QKVG.
// ============================================================================
#if defined(__HIPCC__)
__global__ void __launch_bounds__(256)
k_f32_to_f16_vec8(const float* __restrict__ A, uint4* __restrict__ out, uint32_t n_vec8) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= n_vec8) return;
    const float4* a4 = reinterpret_cast<const float4*>(A) + idx * 2u;
    const float4 v0 = a4[0];
    const float4 v1 = a4[1];
    auto pk = [](float a, float b) -> uint32_t {
        const __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    };
    out[idx] = make_uint4(pk(v0.x, v0.y), pk(v0.z, v0.w),
                          pk(v1.x, v1.y), pk(v1.z, v1.w));
}

#if SI_HIP_HAS_RDNA3_FDOT2
__device__ __forceinline__ void rdna3_nvfp4_dot32_f16x2_regs(uint4 w4, uint4 a0, uint4 a1, uint4 a2, uint4 a3,
                                                             float d0, float d1, float& acc) {
    float p0 = 0.0f, p1 = 0.0f;
    p0 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.x),        a0.x, p0);
    p1 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.x >>  8u), a0.y, p1);
    p0 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.x >> 16u), a0.z, p0);
    p1 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.x >> 24u), a0.w, p1);
    p0 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.y),        a1.x, p0);
    p1 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.y >>  8u), a1.y, p1);
    p0 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.y >> 16u), a1.z, p0);
    p1 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.y >> 24u), a1.w, p1);
    acc = fmaf(p0 + p1, d0, acc);

    float q0 = 0.0f, q1 = 0.0f;
    q0 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.z),        a2.x, q0);
    q1 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.z >>  8u), a2.y, q1);
    q0 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.z >> 16u), a2.z, q0);
    q1 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.z >> 24u), a2.w, q1);
    q0 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.w),        a3.x, q0);
    q1 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.w >>  8u), a3.y, q1);
    q0 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.w >> 16u), a3.z, q0);
    q1 = rdna3_fdot2_u32(rdna3_e2m1_byte_to_f16x2_s14(w4.w >> 24u), a3.w, q1);
    acc = fmaf(q0 + q1, d1, acc);
}

__device__ __forceinline__ void rdna3_nvfp4_dot32_f16x2(uint4 w4, const uint4* a4,
                                                        float d0, float d1, float& acc) {
    rdna3_nvfp4_dot32_f16x2_regs(w4, a4[0], a4[1], a4[2], a4[3], d0, d1, acc);
}

// Accumulates dot(fp8_e4m3 * 2^-8, a_f16) * d; caller scales final sum by 256.0f!
__device__ __forceinline__ void rdna3_mxfp8_dot32_f16x2_s8_regs(uint4 w0, uint4 w1,
                                                                uint4 a0, uint4 a1, uint4 a2, uint4 a3,
                                                                float d, float& acc) {
    float p0 = 0.0f, p1 = 0.0f;
    p0 = rdna3_fdot2_u32(rdna3_fp8_lo2_to_f16x2_s8(w0.x), a0.x, p0);
    p1 = rdna3_fdot2_u32(rdna3_fp8_hi2_to_f16x2_s8(w0.x), a0.y, p1);
    p0 = rdna3_fdot2_u32(rdna3_fp8_lo2_to_f16x2_s8(w0.y), a0.z, p0);
    p1 = rdna3_fdot2_u32(rdna3_fp8_hi2_to_f16x2_s8(w0.y), a0.w, p1);
    p0 = rdna3_fdot2_u32(rdna3_fp8_lo2_to_f16x2_s8(w0.z), a1.x, p0);
    p1 = rdna3_fdot2_u32(rdna3_fp8_hi2_to_f16x2_s8(w0.z), a1.y, p1);
    p0 = rdna3_fdot2_u32(rdna3_fp8_lo2_to_f16x2_s8(w0.w), a1.z, p0);
    p1 = rdna3_fdot2_u32(rdna3_fp8_hi2_to_f16x2_s8(w0.w), a1.w, p1);
    p0 = rdna3_fdot2_u32(rdna3_fp8_lo2_to_f16x2_s8(w1.x), a2.x, p0);
    p1 = rdna3_fdot2_u32(rdna3_fp8_hi2_to_f16x2_s8(w1.x), a2.y, p1);
    p0 = rdna3_fdot2_u32(rdna3_fp8_lo2_to_f16x2_s8(w1.y), a2.z, p0);
    p1 = rdna3_fdot2_u32(rdna3_fp8_hi2_to_f16x2_s8(w1.y), a2.w, p1);
    p0 = rdna3_fdot2_u32(rdna3_fp8_lo2_to_f16x2_s8(w1.z), a3.x, p0);
    p1 = rdna3_fdot2_u32(rdna3_fp8_hi2_to_f16x2_s8(w1.z), a3.y, p1);
    p0 = rdna3_fdot2_u32(rdna3_fp8_lo2_to_f16x2_s8(w1.w), a3.z, p0);
    p1 = rdna3_fdot2_u32(rdna3_fp8_hi2_to_f16x2_s8(w1.w), a3.w, p1);
    acc = fmaf(p0 + p1, d, acc);
}

__device__ __forceinline__ void rdna3_mxfp8_dot32_f16x2_s8(uint4 w0, uint4 w1, const uint4* a4,
                                                           float d, float& acc) {
    rdna3_mxfp8_dot32_f16x2_s8_regs(w0, w1, a4[0], a4[1], a4[2], a4[3], d, acc);
}

__device__ __forceinline__ void rdna3_ld_mx8_32_nt(const uint8_t* base, uint32_t blk,
                                                   bool aligned16, bool aligned8,
                                                   uint4& o0, uint4& o1) {
    if (aligned16) {
        const uint4* p = reinterpret_cast<const uint4*>(base) + blk * 2u;
        o0 = rdna3_ld_u4_nt(p + 0u);
        o1 = rdna3_ld_u4_nt(p + 1u);
    } else if (aligned8) {
        const uint2* q = reinterpret_cast<const uint2*>(base + static_cast<std::size_t>(blk) * 32u);
        const uint2 q0 = rdna3_ld_u2_nt(q + 0u);
        const uint2 q1 = rdna3_ld_u2_nt(q + 1u);
        const uint2 q2 = rdna3_ld_u2_nt(q + 2u);
        const uint2 q3 = rdna3_ld_u2_nt(q + 3u);
        o0 = make_uint4(q0.x, q0.y, q1.x, q1.y);
        o1 = make_uint4(q2.x, q2.y, q3.x, q3.y);
    } else {
        memcpy(&o0, base + static_cast<std::size_t>(blk) * 32u, 16u);
        memcpy(&o1, base + static_cast<std::size_t>(blk) * 32u + 16u, 16u);
    }
}
#endif

template <uint32_t MF>
__global__ void __launch_bounds__(256)
k_gemv_nvfp4_rdna3_1row(const uint4* __restrict__ A_f16, const uint8_t* __restrict__ B,
                        float* __restrict__ C, uint32_t N, uint32_t K, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t n = blockIdx.x;
    if (n >= N) return;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t nb32  = K >> 5u;
    const uint32_t k_v8  = K >> 3u;
    const std::size_t nib_b = K >> 1u;
    const std::size_t rb    = nib_b + (K >> 4u);
    const uint8_t* nib_row  = B + static_cast<std::size_t>(n) * rb;
    const uint16_t* sc16    = reinterpret_cast<const uint16_t*>(nib_row + nib_b);
    const bool aligned16    = ((reinterpret_cast<std::uintptr_t>(nib_row) & 15u) == 0u);

    float acc[MF];
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) acc[m] = 0.0f;

    for (uint32_t blk = tid; blk < nb32; blk += 256u) {
        uint4 w4;
        if (aligned16) w4 = rdna3_ld_u4_nt(reinterpret_cast<const uint4*>(nib_row) + blk);
        else memcpy(&w4, nib_row + static_cast<std::size_t>(blk) * 16u, 16u);
        const float2 ds = rdna3_fp8_pair_to_f32x2_s8(sc16[blk]);
        #pragma unroll
        for (uint32_t m = 0u; m < MF; ++m) {
            rdna3_nvfp4_dot32_f16x2(w4, A_f16 + static_cast<std::size_t>(m) * k_v8 + blk * 4u, ds.x, ds.y, acc[m]);
        }
    }
    __shared__ float s_w[MF][8];
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) {
        const float ws = subwarp32_sum(acc[m]);
        if (lane == 0u) s_w[m][warp] = ws;
    }
    __syncthreads();
    if (tid < MF) {
        float tot = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3]
                  + s_w[tid][4] + s_w[tid][5] + s_w[tid][6] + s_w[tid][7];
        const std::size_t oi = static_cast<std::size_t>(tid) * N + n;
        float val = (alpha * 4194304.0f) * tot;
        if (beta != 0.0f) val += beta * C[oi];
        C[oi] = val;
    }
#else
    (void)A_f16; (void)B; (void)C; (void)N; (void)K; (void)alpha; (void)beta;
#endif
}

template <uint32_t MF, bool TWO_ROWS>
__global__ void __launch_bounds__(TWO_ROWS ? 128 : 256)
k_gemv_nvfp4_rdna3(const uint4* __restrict__ A_f16, const uint8_t* __restrict__ B,
                   float* __restrict__ C, uint32_t N, uint32_t K, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = TWO_ROWS ? (blockIdx.x * 8u + warp * 2u) : (blockIdx.x * 8u + warp);
    if (n0 >= N) return;
    const bool has1 = TWO_ROWS && (n0 + 1u < N);

    const uint32_t nb32     = K >> 5u;
    const uint32_t k_v8     = K >> 3u;
    const std::size_t nib_b = K >> 1u;
    const std::size_t rb    = nib_b + (K >> 4u);
    const uint8_t* nib0     = B + static_cast<std::size_t>(n0) * rb;
    const uint16_t* sc0     = reinterpret_cast<const uint16_t*>(nib0 + nib_b);
    const uint8_t* nib1     = has1 ? (nib0 + rb) : nib0;
    const uint16_t* sc1     = reinterpret_cast<const uint16_t*>(nib1 + nib_b);
    const bool aligned16    = ((rb & 15u) == 0u && (reinterpret_cast<std::uintptr_t>(B) & 15u) == 0u);

    float acc0[MF], acc1[MF];
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    if (aligned16) {
        const uint4* p0 = reinterpret_cast<const uint4*>(nib0);
        const uint4* p1 = reinterpret_cast<const uint4*>(nib1);
        for (uint32_t blk = lane; blk < nb32; blk += 32u) {
            const uint4 w0 = p0[blk];
            const uint4 w1 = (TWO_ROWS && has1) ? p1[blk] : make_uint4(0u, 0u, 0u, 0u);
            const float2 d0 = rdna3_fp8_pair_to_f32x2_s8(sc0[blk]);
            const float2 d1 = (TWO_ROWS && has1) ? rdna3_fp8_pair_to_f32x2_s8(sc1[blk]) : make_float2(0.0f, 0.0f);
            #pragma unroll
            for (uint32_t m = 0u; m < MF; ++m) {
                const uint4* am = A_f16 + static_cast<std::size_t>(m) * k_v8 + blk * 4u;
                const uint4 a0 = am[0], a1 = am[1], a2 = am[2], a3 = am[3];
                rdna3_nvfp4_dot32_f16x2_regs(w0, a0, a1, a2, a3, d0.x, d0.y, acc0[m]);
                if (TWO_ROWS && has1) rdna3_nvfp4_dot32_f16x2_regs(w1, a0, a1, a2, a3, d1.x, d1.y, acc1[m]);
            }
        }
    } else {
        for (uint32_t blk = lane; blk < nb32; blk += 32u) {
            uint4 w0, w1;
            memcpy(&w0, nib0 + static_cast<std::size_t>(blk) * 16u, 16u);
            if (TWO_ROWS && has1) memcpy(&w1, nib1 + static_cast<std::size_t>(blk) * 16u, 16u);
            const float2 d0 = rdna3_fp8_pair_to_f32x2_s8(sc0[blk]);
            const float2 d1 = (TWO_ROWS && has1) ? rdna3_fp8_pair_to_f32x2_s8(sc1[blk]) : make_float2(0.0f, 0.0f);
            #pragma unroll
            for (uint32_t m = 0u; m < MF; ++m) {
                const uint4* am = A_f16 + static_cast<std::size_t>(m) * k_v8 + blk * 4u;
                const uint4 a0 = am[0], a1 = am[1], a2 = am[2], a3 = am[3];
                rdna3_nvfp4_dot32_f16x2_regs(w0, a0, a1, a2, a3, d0.x, d0.y, acc0[m]);
                if (TWO_ROWS && has1) rdna3_nvfp4_dot32_f16x2_regs(w1, a0, a1, a2, a3, d1.x, d1.y, acc1[m]);
            }
        }
    }
    const float alpha_s8 = alpha * 4194304.0f;
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) {
        const float s0 = subwarp32_sum(acc0[m]);
        const float s1 = (TWO_ROWS && has1) ? subwarp32_sum(acc1[m]) : 0.0f;
        if (lane == 0u) {
            const std::size_t oi0 = static_cast<std::size_t>(m) * N + n0;
            float v0 = alpha_s8 * s0;
            if (beta != 0.0f) v0 += beta * C[oi0];
            C[oi0] = v0;
            if (TWO_ROWS && has1) {
                float v1 = alpha_s8 * s1;
                if (beta != 0.0f) v1 += beta * C[oi0 + 1u];
                C[oi0 + 1u] = v1;
            }
        }
    }
#else
    (void)A_f16; (void)B; (void)C; (void)N; (void)K; (void)alpha; (void)beta;
#endif
}

template <uint32_t MF>
__global__ void __launch_bounds__(256)
k_gemv_mxfp8_rdna3_1row(const uint4* __restrict__ A_f16, const uint8_t* __restrict__ B,
                        float* __restrict__ C, uint32_t N, uint32_t K, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t n = blockIdx.x;
    if (n >= N) return;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t nb32  = K >> 5u;
    const uint32_t k_v8  = K >> 3u;
    const std::size_t rb = static_cast<std::size_t>(K) + nb32;
    const uint8_t* w_row  = B + static_cast<std::size_t>(n) * rb;
    const uint8_t* sc_row = w_row + K;
    const bool aligned16  = ((reinterpret_cast<std::uintptr_t>(w_row) & 15u) == 0u);
    const bool aligned8   = ((reinterpret_cast<std::uintptr_t>(w_row) & 7u) == 0u);

    float acc[MF];
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) acc[m] = 0.0f;

    for (uint32_t blk = tid; blk < nb32; blk += 256u) {
        uint4 w0, w1;
        rdna3_ld_mx8_32_nt(w_row, blk, aligned16, aligned8, w0, w1);
        const float d = e8m0_to_f32_full_gpu(sc_row[blk]);
        #pragma unroll
        for (uint32_t m = 0u; m < MF; ++m) {
            rdna3_mxfp8_dot32_f16x2_s8(w0, w1, A_f16 + static_cast<std::size_t>(m) * k_v8 + blk * 4u, d, acc[m]);
        }
    }
    __shared__ float s_w[MF][8];
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) {
        const float ws = subwarp32_sum(acc[m]);
        if (lane == 0u) s_w[m][warp] = ws;
    }
    __syncthreads();
    if (tid < MF) {
        float tot = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3]
                  + s_w[tid][4] + s_w[tid][5] + s_w[tid][6] + s_w[tid][7];
        const std::size_t oi = static_cast<std::size_t>(tid) * N + n;
        float val = (alpha * 256.0f) * tot;
        if (beta != 0.0f) val += beta * C[oi];
        C[oi] = val;
    }
#else
    (void)A_f16; (void)B; (void)C; (void)N; (void)K; (void)alpha; (void)beta;
#endif
}

template <uint32_t MF, bool TWO_ROWS>
__global__ void __launch_bounds__(128)
k_gemv_mxfp8_rdna3(const uint4* __restrict__ A_f16, const uint8_t* __restrict__ B,
                   float* __restrict__ C, uint32_t N, uint32_t K, float alpha, float beta) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = TWO_ROWS ? (blockIdx.x * 8u + warp * 2u) : (blockIdx.x * 4u + warp);
    if (n0 >= N) return;
    const bool has1 = TWO_ROWS && (n0 + 1u < N);

    const uint32_t nb32   = K >> 5u;
    const uint32_t k_v8   = K >> 3u;
    const std::size_t rb  = static_cast<std::size_t>(K) + nb32;
    const uint8_t* w0_row = B + static_cast<std::size_t>(n0) * rb;
    const uint8_t* sc0    = w0_row + K;
    const uint8_t* w1_row = has1 ? (w0_row + rb) : w0_row;
    const uint8_t* sc1    = w1_row + K;
    const bool aligned16  = ((rb & 15u) == 0u && (reinterpret_cast<std::uintptr_t>(B) & 15u) == 0u);
    const bool aligned8   = ((rb & 7u) == 0u && (reinterpret_cast<std::uintptr_t>(B) & 7u) == 0u);

    float acc0[MF], acc1[MF];
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    uint32_t blk = lane;
    if constexpr (!TWO_ROWS) {
        for (; blk + 32u < nb32; blk += 64u) {
            uint4 a0, a1, b0, b1;
            rdna3_ld_mx8_32_nt(w0_row, blk, aligned16, aligned8, a0, a1);
            rdna3_ld_mx8_32_nt(w0_row, blk + 32u, aligned16, aligned8, b0, b1);
            const float da = e8m0_to_f32_full_gpu(sc0[blk]);
            const float db = e8m0_to_f32_full_gpu(sc0[blk + 32u]);
            #pragma unroll
            for (uint32_t m = 0u; m < MF; ++m) {
                const uint4* am = A_f16 + static_cast<std::size_t>(m) * k_v8;
                rdna3_mxfp8_dot32_f16x2_s8(a0, a1, am + blk * 4u, da, acc0[m]);
                rdna3_mxfp8_dot32_f16x2_s8(b0, b1, am + (blk + 32u) * 4u, db, acc0[m]);
            }
        }
    }
    for (; blk < nb32; blk += 32u) {
        uint4 a_w0, a_w1, b_w0, b_w1;
        rdna3_ld_mx8_32_nt(w0_row, blk, aligned16, aligned8, a_w0, a_w1);
        if (TWO_ROWS && has1) rdna3_ld_mx8_32_nt(w1_row, blk, aligned16, aligned8, b_w0, b_w1);
        const float d0 = e8m0_to_f32_full_gpu(sc0[blk]);
        const float d1 = (TWO_ROWS && has1) ? e8m0_to_f32_full_gpu(sc1[blk]) : 0.0f;
        #pragma unroll
        for (uint32_t m = 0u; m < MF; ++m) {
            const uint4* am = A_f16 + static_cast<std::size_t>(m) * k_v8 + blk * 4u;
            const uint4 a0 = am[0], a1 = am[1], a2 = am[2], a3 = am[3];
            rdna3_mxfp8_dot32_f16x2_s8_regs(a_w0, a_w1, a0, a1, a2, a3, d0, acc0[m]);
            if (TWO_ROWS && has1) rdna3_mxfp8_dot32_f16x2_s8_regs(b_w0, b_w1, a0, a1, a2, a3, d1, acc1[m]);
        }
    }
    const float alpha_s8 = alpha * 256.0f;
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) {
        const float s0 = subwarp32_sum(acc0[m]);
        const float s1 = (TWO_ROWS && has1) ? subwarp32_sum(acc1[m]) : 0.0f;
        if (lane == 0u) {
            const std::size_t oi0 = static_cast<std::size_t>(m) * N + n0;
            float v0 = alpha_s8 * s0;
            if (beta != 0.0f) v0 += beta * C[oi0];
            C[oi0] = v0;
            if (TWO_ROWS && has1) {
                float v1 = alpha_s8 * s1;
                if (beta != 0.0f) v1 += beta * C[oi0 + 1u];
                C[oi0 + 1u] = v1;
            }
        }
    }
#else
    (void)A_f16; (void)B; (void)C; (void)N; (void)K; (void)alpha; (void)beta;
#endif
}

#if defined(__HIPCC__)
// High-bandwidth RDNA3 GGML BlockMXFP4 (17B/32) GEMV (M = 1..6) using zero-perm E2M1->FP16x2 + v_dot2_f32_f16!
template <uint32_t MF>
__global__ void __launch_bounds__(256)
k_gemv_mxfp4_rdna3_1row(const uint4* __restrict__ A_f16, const uint8_t* __restrict__ B,
                        float* __restrict__ C, uint32_t N, uint32_t K, float alpha, float beta,
                        uint32_t ldc = 0u) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t n = blockIdx.x;
    if (n >= N) return;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t nb32  = K >> 5u;
    const uint32_t k_v8  = K >> 3u;
    const std::size_t rb = static_cast<std::size_t>(nb32) * 17u;
    const uint8_t* row   = B + static_cast<std::size_t>(n) * rb;

    float acc[MF];
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) acc[m] = 0.0f;

    for (uint32_t blk = tid; blk < nb32; blk += 256u) {
        const uint8_t* bp = row + static_cast<std::size_t>(blk) * 17u;
        const float d = e8m0_to_f32_full_gpu(bp[0]);
        uint4 w;
        memcpy(&w, bp + 1u, 16u);
        #pragma unroll
        for (uint32_t m = 0u; m < MF; ++m) {
            const uint4* am = A_f16 + static_cast<std::size_t>(m) * k_v8 + blk * 4u;
            const float t = rdna3_mxfp4_dot32_f16x2_s14_regs(w, am[0], am[1], am[2], am[3]);
            acc[m] = fmaf(t, d, acc[m]);
        }
    }
    __shared__ float s_w[MF][8];
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) {
        const float ws = subwarp32_sum(acc[m]);
        if (lane == 0u) s_w[m][warp] = ws;
    }
    __syncthreads();
    if (tid < MF) {
        const float tot = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3]
                        + s_w[tid][4] + s_w[tid][5] + s_w[tid][6] + s_w[tid][7];
        const uint32_t stride = (ldc > 0u) ? ldc : N;
        const std::size_t oi = static_cast<std::size_t>(tid) * stride + n;
        float val = (alpha * 16384.0f) * tot;
        if (beta != 0.0f) val += beta * C[oi];
        C[oi] = val;
    }
#else
    (void)A_f16; (void)B; (void)C; (void)N; (void)K; (void)alpha; (void)beta; (void)ldc;
#endif
}

template <uint32_t MF, bool TWO_ROWS>
__global__ void __launch_bounds__(128)
k_gemv_mxfp4_rdna3(const uint4* __restrict__ A_f16, const uint8_t* __restrict__ B,
                   float* __restrict__ C, uint32_t N, uint32_t K, float alpha, float beta,
                   uint32_t ldc = 0u) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = TWO_ROWS ? (blockIdx.x * 8u + warp * 2u) : (blockIdx.x * 4u + warp);
    if (n0 >= N) return;
    const bool has1 = TWO_ROWS && (n0 + 1u < N);

    const uint32_t nb32   = K >> 5u;
    const uint32_t k_v8   = K >> 3u;
    const std::size_t rb  = static_cast<std::size_t>(nb32) * 17u;
    const uint8_t* row0   = B + static_cast<std::size_t>(n0) * rb;
    const uint8_t* row1   = has1 ? (row0 + rb) : row0;

    float acc0[MF], acc1[MF];
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    uint32_t blk = lane;
    if constexpr (!TWO_ROWS) {
        for (; blk + 32u < nb32; blk += 64u) {
            const uint8_t* bpa = row0 + static_cast<std::size_t>(blk) * 17u;
            const uint8_t* bpb = row0 + static_cast<std::size_t>(blk + 32u) * 17u;
            const float da = e8m0_to_f32_full_gpu(bpa[0]);
            const float db = e8m0_to_f32_full_gpu(bpb[0]);
            uint4 wa, wb;
            memcpy(&wa, bpa + 1u, 16u);
            memcpy(&wb, bpb + 1u, 16u);
            #pragma unroll
            for (uint32_t m = 0u; m < MF; ++m) {
                const uint4* am = A_f16 + static_cast<std::size_t>(m) * k_v8;
                const uint4* aa = am + blk * 4u;
                const uint4* ab = am + (blk + 32u) * 4u;
                acc0[m] = fmaf(rdna3_mxfp4_dot32_f16x2_s14_regs(wa, aa[0], aa[1], aa[2], aa[3]), da, acc0[m]);
                acc0[m] = fmaf(rdna3_mxfp4_dot32_f16x2_s14_regs(wb, ab[0], ab[1], ab[2], ab[3]), db, acc0[m]);
            }
        }
    }
    for (; blk < nb32; blk += 32u) {
        const uint8_t* bp0 = row0 + static_cast<std::size_t>(blk) * 17u;
        const float d0 = e8m0_to_f32_full_gpu(bp0[0]);
        uint4 w0, w1;
        memcpy(&w0, bp0 + 1u, 16u);
        float d1 = 0.0f;
        if (TWO_ROWS && has1) {
            const uint8_t* bp1 = row1 + static_cast<std::size_t>(blk) * 17u;
            d1 = e8m0_to_f32_full_gpu(bp1[0]);
            memcpy(&w1, bp1 + 1u, 16u);
        }
        #pragma unroll
        for (uint32_t m = 0u; m < MF; ++m) {
            const uint4* am = A_f16 + static_cast<std::size_t>(m) * k_v8 + blk * 4u;
            const uint4 a0 = am[0], a1 = am[1], a2 = am[2], a3 = am[3];
            acc0[m] = fmaf(rdna3_mxfp4_dot32_f16x2_s14_regs(w0, a0, a1, a2, a3), d0, acc0[m]);
            if (TWO_ROWS && has1) {
                acc1[m] = fmaf(rdna3_mxfp4_dot32_f16x2_s14_regs(w1, a0, a1, a2, a3), d1, acc1[m]);
            }
        }
    }
    const float alpha_s14 = alpha * 16384.0f;
    const uint32_t stride = (ldc > 0u) ? ldc : N;
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) {
        const float s0 = subwarp32_sum(acc0[m]);
        const float s1 = (TWO_ROWS && has1) ? subwarp32_sum(acc1[m]) : 0.0f;
        if (lane == 0u) {
            const std::size_t oi0 = static_cast<std::size_t>(m) * stride + n0;
            float v0 = alpha_s14 * s0;
            if (beta != 0.0f) v0 += beta * C[oi0];
            C[oi0] = v0;
            if (TWO_ROWS && has1) {
                float v1 = alpha_s14 * s1;
                if (beta != 0.0f) v1 += beta * C[oi0 + 1u];
                C[oi0 + 1u] = v1;
            }
        }
    }
#else
    (void)A_f16; (void)B; (void)C; (void)N; (void)K; (void)alpha; (void)beta; (void)ldc;
#endif
}

// Fused Gate + Up + SiLU/GeLU (+ optional FP16 output into ping-pong buffer) for GGML BlockMXFP4!
template <uint32_t MF>
__global__ void __launch_bounds__(128)
k_gemv_mxfp4_gate_up_act_rdna3(const uint4* __restrict__ A_f16,
                               const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                               float* __restrict__ Out, __fp16* __restrict__ Out_f16,
                               uint32_t N, uint32_t K, float alpha_g, float alpha_u, uint32_t gelu) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    if (n >= N) return;

    const uint32_t nb32  = K >> 5u;
    const uint32_t k_v8  = K >> 3u;
    const std::size_t rb = static_cast<std::size_t>(nb32) * 17u;
    const uint8_t* wg_r  = Wg + static_cast<std::size_t>(n) * rb;
    const uint8_t* wu_r  = Wu + static_cast<std::size_t>(n) * rb;

    float acc_g[MF], acc_u[MF];
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    for (uint32_t blk = lane; blk < nb32; blk += 32u) {
        const uint8_t* bpg = wg_r + static_cast<std::size_t>(blk) * 17u;
        const uint8_t* bpu = wu_r + static_cast<std::size_t>(blk) * 17u;
        const float dg = e8m0_to_f32_full_gpu(bpg[0]);
        const float du = e8m0_to_f32_full_gpu(bpu[0]);
        uint4 wg4, wu4;
        memcpy(&wg4, bpg + 1u, 16u);
        memcpy(&wu4, bpu + 1u, 16u);
        #pragma unroll
        for (uint32_t m = 0u; m < MF; ++m) {
            const uint4* am = A_f16 + static_cast<std::size_t>(m) * k_v8 + blk * 4u;
            const uint4 a0 = am[0], a1 = am[1], a2 = am[2], a3 = am[3];
            acc_g[m] = fmaf(rdna3_mxfp4_dot32_f16x2_s14_regs(wg4, a0, a1, a2, a3), dg, acc_g[m]);
            acc_u[m] = fmaf(rdna3_mxfp4_dot32_f16x2_s14_regs(wu4, a0, a1, a2, a3), du, acc_u[m]);
        }
    }
    const float ag_s14 = alpha_g * 16384.0f;
    const float au_s14 = alpha_u * 16384.0f;
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) {
        const float sg_sum = subwarp32_sum(acc_g[m]);
        const float su_sum = subwarp32_sum(acc_u[m]);
        if (lane == 0u) {
            const float gv = ag_s14 * sg_sum;
            const float uv = au_s14 * su_sum;
            const float act = gelu
                ? (0.5f * gv * (1.0f + tanhf(0.7978845608f * (gv + 0.044715f * gv * gv * gv))))
                : (gv / (1.0f + expf(-gv)));
            const float v = act * uv;
            const std::size_t oi = static_cast<std::size_t>(m) * N + n;
            Out[oi] = v;
            if (Out_f16) Out_f16[oi] = static_cast<__fp16>(v);
        }
    }
#else
    (void)A_f16; (void)Wg; (void)Wu; (void)Out; (void)Out_f16;
    (void)N; (void)K; (void)alpha_g; (void)alpha_u; (void)gelu;
#endif
}
#endif

// Fused Gate + Up + SiLU*Mul (+ optional FP16 output into ping-pong buffer) for NVFP4 & MXFP8!
template <uint32_t MF, bool IS_NVFP4>
__global__ void __launch_bounds__(IS_NVFP4 ? 256 : 128)
k_gemv_mxnv_gate_up_silu_rdna3(const uint4* __restrict__ A_f16,
                               const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                               float* __restrict__ Out, __fp16* __restrict__ Out_f16,
                               uint32_t N, uint32_t K, float alpha_g, float alpha_u) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * (IS_NVFP4 ? 8u : 4u) + warp;
    if (n >= N) return;

    const uint32_t nb32 = K >> 5u;
    const uint32_t k_v8 = K >> 3u;
    float acc_g[MF], acc_u[MF];
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    if constexpr (IS_NVFP4) {
        const std::size_t nib_b = K >> 1u;
        const std::size_t rb    = nib_b + (K >> 4u);
        const uint8_t* ng = Wg + static_cast<std::size_t>(n) * rb;
        const uint16_t* sg = reinterpret_cast<const uint16_t*>(ng + nib_b);
        const uint8_t* nu = Wu + static_cast<std::size_t>(n) * rb;
        const uint16_t* su = reinterpret_cast<const uint16_t*>(nu + nib_b);
        const bool aligned16 = ((rb & 15u) == 0u &&
                                ((reinterpret_cast<std::uintptr_t>(Wg) | reinterpret_cast<std::uintptr_t>(Wu)) & 15u) == 0u);
        for (uint32_t blk = lane; blk < nb32; blk += 32u) {
            uint4 wg4, wu4;
            if (aligned16) {
                wg4 = reinterpret_cast<const uint4*>(ng)[blk];
                wu4 = reinterpret_cast<const uint4*>(nu)[blk];
            } else {
                memcpy(&wg4, ng + static_cast<std::size_t>(blk) * 16u, 16u);
                memcpy(&wu4, nu + static_cast<std::size_t>(blk) * 16u, 16u);
            }
            const float2 dg = rdna3_fp8_pair_to_f32x2_s8(sg[blk]);
            const float2 du = rdna3_fp8_pair_to_f32x2_s8(su[blk]);
            #pragma unroll
            for (uint32_t m = 0u; m < MF; ++m) {
                const uint4* am = A_f16 + static_cast<std::size_t>(m) * k_v8 + blk * 4u;
                const uint4 a0 = am[0], a1 = am[1], a2 = am[2], a3 = am[3];
                rdna3_nvfp4_dot32_f16x2_regs(wg4, a0, a1, a2, a3, dg.x, dg.y, acc_g[m]);
                rdna3_nvfp4_dot32_f16x2_regs(wu4, a0, a1, a2, a3, du.x, du.y, acc_u[m]);
            }
        }
    } else {
        const std::size_t rb = static_cast<std::size_t>(K) + nb32;
        const uint8_t* wg_r = Wg + static_cast<std::size_t>(n) * rb;
        const uint8_t* sg   = wg_r + K;
        const uint8_t* wu_r = Wu + static_cast<std::size_t>(n) * rb;
        const uint8_t* su   = wu_r + K;
        const std::uintptr_t or_ptr = reinterpret_cast<std::uintptr_t>(Wg) | reinterpret_cast<std::uintptr_t>(Wu);
        const bool aligned16 = ((rb & 15u) == 0u && (or_ptr & 15u) == 0u);
        const bool aligned8  = ((rb & 7u) == 0u && (or_ptr & 7u) == 0u);
        for (uint32_t blk = lane; blk < nb32; blk += 32u) {
            uint4 g0, g1, u0, u1;
            rdna3_ld_mx8_32_nt(wg_r, blk, aligned16, aligned8, g0, g1);
            rdna3_ld_mx8_32_nt(wu_r, blk, aligned16, aligned8, u0, u1);
            const float dg = e8m0_to_f32_full_gpu(sg[blk]);
            const float du = e8m0_to_f32_full_gpu(su[blk]);
            #pragma unroll
            for (uint32_t m = 0u; m < MF; ++m) {
                const uint4* am = A_f16 + static_cast<std::size_t>(m) * k_v8 + blk * 4u;
                const uint4 a0 = am[0], a1 = am[1], a2 = am[2], a3 = am[3];
                rdna3_mxfp8_dot32_f16x2_s8_regs(g0, g1, a0, a1, a2, a3, dg, acc_g[m]);
                rdna3_mxfp8_dot32_f16x2_s8_regs(u0, u1, a0, a1, a2, a3, du, acc_u[m]);
            }
        }
    }

    const float s_fac = IS_NVFP4 ? 4194304.0f : 256.0f;
    const float ag_s8 = alpha_g * s_fac;
    const float au_s8 = alpha_u * s_fac;
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) {
        const float sg_sum = subwarp32_sum(acc_g[m]);
        const float su_sum = subwarp32_sum(acc_u[m]);
        if (lane == 0u) {
            const float gv = ag_s8 * sg_sum;
            const float uv = au_s8 * su_sum;
            const float v  = (gv / (1.0f + expf(-gv))) * uv;
            const std::size_t oi = static_cast<std::size_t>(m) * N + n;
            Out[oi] = v;
            if (Out_f16) Out_f16[oi] = static_cast<__fp16>(v);
        }
    }
#else
    (void)A_f16; (void)Wg; (void)Wu; (void)Out; (void)Out_f16; (void)N; (void)K; (void)alpha_g; (void)alpha_u;
#endif
}

// Fused Q + (optional Gate) + K + V projection in 1 kernel launch (zero warp divergence + 2x prefetch)!
template <uint32_t MF, bool IS_NVFP4>
__global__ void __launch_bounds__(IS_NVFP4 ? 256 : 128)
k_gemv_mxnv_qkvg_rdna3(const uint4* __restrict__ A_f16,
                       const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wg,
                       const uint8_t* __restrict__ Wk, const uint8_t* __restrict__ Wv,
                       float* __restrict__ Q, float* __restrict__ Gate,
                       float* __restrict__ K_out, float* __restrict__ V_out,
                       uint32_t nq, uint32_t ng, uint32_t nk, uint32_t nv, uint32_t K,
                       float aq, float ag, float ak, float av) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g_n  = blockIdx.x * (IS_NVFP4 ? 8u : 4u) + warp;
    const uint32_t n_tot = nq + ng + nk + nv;
    if (g_n >= n_tot) return;

    const uint8_t* B;
    float* C;
    uint32_t row, seg_n;
    float alpha;
    if (g_n < nq) {
        B = Wq; C = Q; row = g_n; seg_n = nq; alpha = aq;
    } else if (g_n < nq + ng) {
        B = Wg; C = Gate; row = g_n - nq; seg_n = ng; alpha = ag;
    } else if (g_n < nq + ng + nk) {
        B = Wk; C = K_out; row = g_n - nq - ng; seg_n = nk; alpha = ak;
    } else {
        B = Wv; C = V_out; row = g_n - nq - ng - nk; seg_n = nv; alpha = av;
    }

    const uint32_t nb32 = K >> 5u;
    const uint32_t k_v8 = K >> 3u;
    float acc[MF];
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) acc[m] = 0.0f;

    uint32_t blk = lane;
    if constexpr (IS_NVFP4) {
        const std::size_t nib_b = K >> 1u;
        const std::size_t rb    = nib_b + (K >> 4u);
        const uint8_t* nib_row  = B + static_cast<std::size_t>(row) * rb;
        const uint16_t* sc16    = reinterpret_cast<const uint16_t*>(nib_row + nib_b);
        const bool aligned16    = ((reinterpret_cast<std::uintptr_t>(nib_row) & 15u) == 0u);
        if (aligned16) {
            const uint4* p = reinterpret_cast<const uint4*>(nib_row);
            for (; blk < nb32; blk += 32u) {
                const uint4 w4 = p[blk];
                const float2 ds = rdna3_fp8_pair_to_f32x2_s8(sc16[blk]);
                #pragma unroll
                for (uint32_t m = 0u; m < MF; ++m) {
                    rdna3_nvfp4_dot32_f16x2(w4, A_f16 + static_cast<std::size_t>(m) * k_v8 + blk * 4u, ds.x, ds.y, acc[m]);
                }
            }
        } else {
            for (; blk < nb32; blk += 32u) {
                uint4 w4;
                memcpy(&w4, nib_row + static_cast<std::size_t>(blk) * 16u, 16u);
                const float2 ds = rdna3_fp8_pair_to_f32x2_s8(sc16[blk]);
                #pragma unroll
                for (uint32_t m = 0u; m < MF; ++m) {
                    rdna3_nvfp4_dot32_f16x2(w4, A_f16 + static_cast<std::size_t>(m) * k_v8 + blk * 4u, ds.x, ds.y, acc[m]);
                }
            }
        }
    } else {
        const std::size_t rb  = static_cast<std::size_t>(K) + nb32;
        const uint8_t* w_row  = B + static_cast<std::size_t>(row) * rb;
        const uint8_t* sc_row = w_row + K;
        const bool aligned16  = ((reinterpret_cast<std::uintptr_t>(w_row) & 15u) == 0u);
        const bool aligned8   = ((reinterpret_cast<std::uintptr_t>(w_row) & 7u) == 0u);
        for (; blk + 32u < nb32; blk += 64u) {
            uint4 a0, a1, b0, b1;
            rdna3_ld_mx8_32_nt(w_row, blk, aligned16, aligned8, a0, a1);
            rdna3_ld_mx8_32_nt(w_row, blk + 32u, aligned16, aligned8, b0, b1);
            const float da = e8m0_to_f32_full_gpu(sc_row[blk]);
            const float db = e8m0_to_f32_full_gpu(sc_row[blk + 32u]);
            #pragma unroll
            for (uint32_t m = 0u; m < MF; ++m) {
                const uint4* am = A_f16 + static_cast<std::size_t>(m) * k_v8;
                rdna3_mxfp8_dot32_f16x2_s8(a0, a1, am + blk * 4u, da, acc[m]);
                rdna3_mxfp8_dot32_f16x2_s8(b0, b1, am + (blk + 32u) * 4u, db, acc[m]);
            }
        }
        for (; blk < nb32; blk += 32u) {
            uint4 w0, w1;
            rdna3_ld_mx8_32_nt(w_row, blk, aligned16, aligned8, w0, w1);
            const float d = e8m0_to_f32_full_gpu(sc_row[blk]);
            #pragma unroll
            for (uint32_t m = 0u; m < MF; ++m) {
                rdna3_mxfp8_dot32_f16x2_s8(w0, w1, A_f16 + static_cast<std::size_t>(m) * k_v8 + blk * 4u, d, acc[m]);
            }
        }
    }

    const float alpha_s = alpha * (IS_NVFP4 ? 4194304.0f : 256.0f);
    #pragma unroll
    for (uint32_t m = 0u; m < MF; ++m) {
        const float s = subwarp32_sum(acc[m]);
        if (lane == 0u) C[static_cast<std::size_t>(m) * seg_n + row] = alpha_s * s;
    }
#else
    (void)A_f16; (void)Wq; (void)Wg; (void)Wk; (void)Wv;
    (void)Q; (void)Gate; (void)K_out; (void)V_out;
    (void)nq; (void)ng; (void)nk; (void)nv; (void)K;
    (void)aq; (void)ag; (void)ak; (void)av;
#endif
}
#endif

// 6g. RDNA3 64x128x64 L2-swizzled FP16 WMMA + ldc for Q8_0 and Q4_K:
//     256 threads = 8 Wave32s (4 M x 2 N), each wave computes 16x64 (4x v8f accumulators).
//     LDS = sA[64][72] (9.2 KB) + sB[128][72] (18.4 KB) = 27.6 KB < 32 KB -> 2 WGs/CU!
//     Halves sA global/LDS traffic and doubles WMMA arithmetic intensity vs 64x64!
__global__ void __launch_bounds__(256)
k_q8_0_rdna3_wmma_64x128(const float* __restrict__ A, const uint8_t* __restrict__ B,
                         float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                         std::size_t row_bytes, float alpha, float beta, uint32_t ldc) {
#if SI_HIP_HAS_RDNA3_WMMA
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    // L2-cache swizzle: group 4 adjacent N-tiles across M so A16 stays hot in 2 MB L2
    const uint32_t tiles_n = gridDim.x;
    const uint32_t tiles_m = gridDim.y;
    const uint32_t lin = blockIdx.y * tiles_n + blockIdx.x;
    const uint32_t grp = 4u;
    const uint32_t grp_sz = grp * tiles_m;
    const uint32_t gid = lin / grp_sz;
    const uint32_t rem = lin - gid * grp_sz;
    const uint32_t gn_start = gid * grp;
    const uint32_t gw = (gn_start + grp <= tiles_n) ? grp : (tiles_n - gn_start);
    const uint32_t tn = gn_start + (rem % gw);
    const uint32_t tm = rem / gw;

    const uint32_t n0 = tn * 128u;
    const uint32_t m0 = tm * 64u;
    const uint32_t out_stride = (ldc > 0u) ? ldc : N;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t r16  = lane & 15u;
    const uint32_t hw   = lane >> 4u;
    const uint32_t wy   = warp >> 1u;  // 0..3 -> 16 M rows
    const uint32_t wx   = warp & 1u;   // 0..1 -> 64 N cols (4x16)

    __shared__ alignas(16) __fp16 sA[64][72];
    __shared__ alignas(16) __fp16 sB[128][72];

    v8f acc0 = {0,0,0,0,0,0,0,0};
    v8f acc1 = {0,0,0,0,0,0,0,0};
    v8f acc2 = {0,0,0,0,0,0,0,0};
    v8f acc3 = {0,0,0,0,0,0,0,0};

    const uint32_t row_id = tid >> 2u;   // 0..63
    const uint32_t sub4   = tid & 3u;    // 0..3 -> 16 elems
    const uint32_t col_16 = sub4 << 4u;
    const uint32_t total_kt = K >> 6u;

    for (uint32_t kt = 0u; kt < total_kt; ++kt) {
        const uint32_t k0 = kt << 6u;
        const uint32_t gm = m0 + row_id;
        if (gm < M) {
            const float4* ap = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(gm) * K + k0 + col_16);
            uint32_t* dst = reinterpret_cast<uint32_t*>(&sA[row_id][col_16]);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float4 v = ap[j];
                dst[j * 2u + 0u] = rdna3_pk_f16(v.x, v.y);
                dst[j * 2u + 1u] = rdna3_pk_f16(v.z, v.w);
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&sA[row_id][col_16]);
            dst[0] = make_uint4(0u, 0u, 0u, 0u);
            dst[1] = make_uint4(0u, 0u, 0u, 0u);
        }

        const uint32_t blk_u = (kt << 1u) + (sub4 >> 1u);
        const uint32_t half_off = (sub4 & 1u) << 4u;
        #pragma unroll
        for (uint32_t nb_i = 0u; nb_i < 2u; ++nb_i) {
            const uint32_t br = nb_i * 64u + row_id;
            const uint32_t gn = n0 + br;
            if (gn < N) {
                const uint8_t* bp = B + static_cast<std::size_t>(gn) * row_bytes + static_cast<std::size_t>(blk_u) * 34u;
                const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bp));
                const uint8_t* qp = bp + 2u + half_off;
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[br][col_16]);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float q0 = static_cast<float>(static_cast<int8_t>(qp[j * 2u + 0u])) * d;
                    const float q1 = static_cast<float>(static_cast<int8_t>(qp[j * 2u + 1u])) * d;
                    dst[j] = rdna3_pk_f16(q0, q1);
                }
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&sB[br][col_16]);
                dst[0] = make_uint4(0u, 0u, 0u, 0u);
                dst[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t a_r  = wy * 16u + r16;
        const uint32_t b_r0 = wx * 64u + r16;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            union { uint4 v[2]; v16hf f; } af, b0, b1, b2, b3;
            const uint4* ap = reinterpret_cast<const uint4*>(&sA[a_r][ks]);
            const uint4* p0 = reinterpret_cast<const uint4*>(&sB[b_r0 +  0u][ks]);
            const uint4* p1 = reinterpret_cast<const uint4*>(&sB[b_r0 + 16u][ks]);
            const uint4* p2 = reinterpret_cast<const uint4*>(&sB[b_r0 + 32u][ks]);
            const uint4* p3 = reinterpret_cast<const uint4*>(&sB[b_r0 + 48u][ks]);
            af.v[0] = ap[0]; af.v[1] = ap[1];
            b0.v[0] = p0[0]; b0.v[1] = p0[1];
            b1.v[0] = p1[0]; b1.v[1] = p1[1];
            b2.v[0] = p2[0]; b2.v[1] = p2[1];
            b3.v[0] = p3[0]; b3.v[1] = p3[1];
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b0.f, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b1.f, acc1);
            acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b2.f, acc2);
            acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b3.f, acc3);
        }
        __syncthreads();
    }

    const uint32_t gn0 = n0 + wx * 64u + r16;
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t gm = m0 + wy * 16u + 2u * e + hw;
        if (gm < M) {
            const std::size_t row_off = static_cast<std::size_t>(gm) * out_stride;
            auto st_col = [&](uint32_t gn, float v) {
                if (gn < N) {
                    const float val = alpha * v;
                    C[row_off + gn] = (beta != 0.0f) ? (val + beta * C[row_off + gn]) : val;
                }
            };
            st_col(gn0 +  0u, acc0[e]);
            st_col(gn0 + 16u, acc1[e]);
            st_col(gn0 + 32u, acc2[e]);
            st_col(gn0 + 48u, acc3[e]);
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta; (void)ldc;
#endif
}

__global__ void __launch_bounds__(256)
k_q4k_rdna3_wmma_64x128(const float* __restrict__ A, const uint8_t* __restrict__ B,
                        float* __restrict__ C, uint32_t M, uint32_t N, uint32_t K,
                        std::size_t row_bytes, float alpha, float beta, uint32_t ldc) {
#if SI_HIP_HAS_RDNA3_WMMA
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    const uint32_t tiles_n = gridDim.x;
    const uint32_t tiles_m = gridDim.y;
    const uint32_t lin = blockIdx.y * tiles_n + blockIdx.x;
    const uint32_t grp = 4u;
    const uint32_t grp_sz = grp * tiles_m;
    const uint32_t gid = lin / grp_sz;
    const uint32_t rem = lin - gid * grp_sz;
    const uint32_t gn_start = gid * grp;
    const uint32_t gw = (gn_start + grp <= tiles_n) ? grp : (tiles_n - gn_start);
    const uint32_t tn = gn_start + (rem % gw);
    const uint32_t tm = rem / gw;

    const uint32_t n0 = tn * 128u;
    const uint32_t m0 = tm * 64u;
    const uint32_t out_stride = (ldc > 0u) ? ldc : N;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t r16  = lane & 15u;
    const uint32_t hw   = lane >> 4u;
    const uint32_t wy   = warp >> 1u;
    const uint32_t wx   = warp & 1u;

    __shared__ alignas(16) __fp16 sA[64][72];
    __shared__ alignas(16) __fp16 sB[128][72];

    v8f acc0 = {0,0,0,0,0,0,0,0};
    v8f acc1 = {0,0,0,0,0,0,0,0};
    v8f acc2 = {0,0,0,0,0,0,0,0};
    v8f acc3 = {0,0,0,0,0,0,0,0};

    const uint32_t row_id = tid >> 2u;   // 0..63
    const uint32_t sub4   = tid & 3u;    // 0..3
    const uint32_t col_16 = sub4 << 4u;
    const uint32_t hi_nib = sub4 >> 1u;
    const uint32_t half16 = sub4 & 1u;
    const uint32_t sh_nib = hi_nib << 2u;
    const uint32_t total_sb = K >> 8u;

    for (uint32_t sb = 0u; sb < total_sb; ++sb) {
        const uint8_t* b_sb0 = (n0 + row_id < N)
            ? (B + static_cast<std::size_t>(n0 + row_id) * row_bytes + static_cast<std::size_t>(sb) * 144u)
            : nullptr;
        const uint8_t* b_sb1 = (n0 + 64u + row_id < N)
            ? (B + static_cast<std::size_t>(n0 + 64u + row_id) * row_bytes + static_cast<std::size_t>(sb) * 144u)
            : nullptr;
        uint4 hdr0 = make_uint4(0u, 0u, 0u, 0u), hdr1 = make_uint4(0u, 0u, 0u, 0u);
        float d0 = 0.0f, dmin0 = 0.0f, d1 = 0.0f, dmin1 = 0.0f;
        if (b_sb0) {
            hdr0  = *reinterpret_cast<const uint4*>(b_sb0);
            d0    = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr0.x & 0xFFFFu));
            dmin0 = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr0.x >> 16));
        }
        if (b_sb1) {
            hdr1  = *reinterpret_cast<const uint4*>(b_sb1);
            d1    = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr1.x & 0xFFFFu));
            dmin1 = rad_ggml_f16_to_f32(static_cast<uint16_t>(hdr1.x >> 16));
        }

        #pragma unroll
        for (uint32_t chunk = 0u; chunk < 4u; ++chunk) {
            const uint32_t k0 = (sb << 8u) + (chunk << 6u);
            const uint32_t gm = m0 + row_id;
            if (gm < M) {
                const float4* ap = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(gm) * K + k0 + col_16);
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sA[row_id][col_16]);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float4 v = ap[j];
                    dst[j * 2u + 0u] = rdna3_pk_f16(v.x, v.y);
                    dst[j * 2u + 1u] = rdna3_pk_f16(v.z, v.w);
                }
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&sA[row_id][col_16]);
                dst[0] = make_uint4(0u, 0u, 0u, 0u);
                dst[1] = make_uint4(0u, 0u, 0u, 0u);
            }

            const uint32_t u = (chunk << 1u) + hi_nib;
            auto unpack_row = [&](const uint8_t* b_sb, const uint4& hdr, float d_sb, float dmin_sb, uint32_t br) {
                if (b_sb) {
                    uint32_t sc, mn;
                    q4k_scale_min_u32(u, hdr.y, hdr.z, hdr.w, sc, mn);
                    const float ds = d_sb * static_cast<float>(sc);
                    const float dm = -dmin_sb * static_cast<float>(mn);
                    const uint4 qv = *reinterpret_cast<const uint4*>(b_sb + 16u + chunk * 32u + half16 * 16u);
                    const uint32_t qw[4] = { qv.x >> sh_nib, qv.y >> sh_nib, qv.z >> sh_nib, qv.w >> sh_nib };
                    uint32_t* dst = reinterpret_cast<uint32_t*>(&sB[br][col_16]);
                    #pragma unroll
                    for (uint32_t w = 0u; w < 4u; ++w) {
                        const uint32_t x = qw[w];
                        dst[w * 2u + 0u] = rdna3_pk_f16(fmaf(static_cast<float>(x & 0x0Fu), ds, dm),
                                                        fmaf(static_cast<float>((x >> 8u) & 0x0Fu), ds, dm));
                        dst[w * 2u + 1u] = rdna3_pk_f16(fmaf(static_cast<float>((x >> 16u) & 0x0Fu), ds, dm),
                                                        fmaf(static_cast<float>((x >> 24u) & 0x0Fu), ds, dm));
                    }
                } else {
                    uint4* dst = reinterpret_cast<uint4*>(&sB[br][col_16]);
                    dst[0] = make_uint4(0u, 0u, 0u, 0u);
                    dst[1] = make_uint4(0u, 0u, 0u, 0u);
                }
            };
            unpack_row(b_sb0, hdr0, d0, dmin0, row_id);
            unpack_row(b_sb1, hdr1, d1, dmin1, row_id + 64u);
            __syncthreads();

            const uint32_t a_r  = wy * 16u + r16;
            const uint32_t b_r0 = wx * 64u + r16;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                union { uint4 v[2]; v16hf f; } af, b0, b1, b2, b3;
                const uint4* ap = reinterpret_cast<const uint4*>(&sA[a_r][ks]);
                const uint4* p0 = reinterpret_cast<const uint4*>(&sB[b_r0 +  0u][ks]);
                const uint4* p1 = reinterpret_cast<const uint4*>(&sB[b_r0 + 16u][ks]);
                const uint4* p2 = reinterpret_cast<const uint4*>(&sB[b_r0 + 32u][ks]);
                const uint4* p3 = reinterpret_cast<const uint4*>(&sB[b_r0 + 48u][ks]);
                af.v[0] = ap[0]; af.v[1] = ap[1];
                b0.v[0] = p0[0]; b0.v[1] = p0[1];
                b1.v[0] = p1[0]; b1.v[1] = p1[1];
                b2.v[0] = p2[0]; b2.v[1] = p2[1];
                b3.v[0] = p3[0]; b3.v[1] = p3[1];
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b0.f, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b1.f, acc1);
                acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b2.f, acc2);
                acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af.f, b3.f, acc3);
            }
            __syncthreads();
        }
    }

    const uint32_t gn0 = n0 + wx * 64u + r16;
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t gm = m0 + wy * 16u + 2u * e + hw;
        if (gm < M) {
            const std::size_t row_off = static_cast<std::size_t>(gm) * out_stride;
            auto st_col = [&](uint32_t gn, float v) {
                if (gn < N) {
                    const float val = alpha * v;
                    C[row_off + gn] = (beta != 0.0f) ? (val + beta * C[row_off + gn]) : val;
                }
            };
            st_col(gn0 +  0u, acc0[e]);
            st_col(gn0 + 16u, acc1[e]);
            st_col(gn0 + 32u, acc2[e]);
            st_col(gn0 + 48u, acc3[e]);
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)row_bytes; (void)alpha; (void)beta; (void)ldc;
#endif
}


// Vectorized F32 -> F16 pre-conversion for RDNA3 WMMA (cached across Q/K/V and gate/up!)
__global__ void __launch_bounds__(256)
k_f32_to_f16_rdna3(const float* __restrict__ src, uint32_t* __restrict__ dst_u32, uint32_t count) {
#if SI_HIP_HAS_RDNA3_WMMA
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t n4  = count >> 2u;
    if (idx < n4) {
        const float4 v = reinterpret_cast<const float4*>(src)[idx];
        uint2 out;
        out.x = rdna3_pk_f16(v.x, v.y);
        out.y = rdna3_pk_f16(v.z, v.w);
        reinterpret_cast<uint2*>(dst_u32)[idx] = out;
    }
#else
    (void)src; (void)dst_u32; (void)count;
#endif
}

#if SI_HIP_HAS_RDNA3_WMMA
__device__ __forceinline__ uint32_t rdna3_h2_to_u32(__fp16 __attribute__((ext_vector_type(2))) h) {
    union { __fp16 __attribute__((ext_vector_type(2))) v; uint32_t u; } x;
    x.v = h;
    return x.u;
}
__device__ __forceinline__ __fp16 __attribute__((ext_vector_type(2))) rdna3_u32_to_h2(uint32_t u) {
    union { __fp16 __attribute__((ext_vector_type(2))) v; uint32_t u; } x;
    x.u = u;
    return x.v;
}
#endif

// High-Throughput Software-Pipelined Double-Buffered RDNA3 WMMA (BM=64, BN=128, BK=32):
// - 128 threads = 4 Wave32s (2 M x 2 N), 8 FP32 accumulators/wave (32x64 per wave!).
// - Double-buffered zero-bank-conflict LDS (stride=18 uint32, total 27,648 B < 32 KB -> 2 WGs/CU!).
// - 1 single __syncthreads() per 32-K step + A16 uint4 VMEM prefetch overlapped with all 16 v_wmma!
// - Bit-exact IEEE-754 0x64006400 FP16 packed v_pk_fma_f16 dequant (0 v_cvt!) + reg-cached Q4_K/Q6_K.
// - L2-swizzled grid (group_m = 4 keeps B columns hot in 2 MB L2!) + ldc strided output.
template <int RAD_TY>
__global__ void __launch_bounds__(128, 2)
k_rdna3_wmma_64x128_db(const uint4* __restrict__ A16,
                       const uint32_t* __restrict__ B,
                       float* __restrict__ C,
                       uint32_t M, uint32_t N, uint32_t K,
                       float alpha, float beta, uint32_t ldc) {
#if SI_HIP_HAS_RDNA3_WMMA
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v2hf  = __fp16 __attribute__((ext_vector_type(2)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    constexpr uint32_t SA_STRIDE = 18u;             // 18 uint32 = 36 fp16 (gcd(18,32)=2 -> 0 bank conflicts!)
    constexpr uint32_t SB_STRIDE = 18u;
    constexpr uint32_t SA_BUF    = 64u * SA_STRIDE; // 1,152 uint32 = 4,608 B
    constexpr uint32_t SB_BUF    = 128u * SB_STRIDE;// 2,304 uint32 = 9,216 B

    __shared__ alignas(16) uint32_t sA[2u * SA_BUF]; // 9,216 B
    __shared__ alignas(16) uint32_t sB[2u * SB_BUF]; // 18,432 B -> Total 27,648 B (< 32 KB -> 2 WGs/CU!)

    const uint32_t tid  = threadIdx.x; // 0..127
    const uint32_t sg   = tid >> 5u;   // 0..3
    const uint32_t lane = tid & 31u;   // 0..31
    const uint32_t r16  = lane & 15u;
    const uint32_t hw   = lane >> 4u;

    // L2-friendly workgroup swizzle: group 4 M-tiles across N so B columns stay hot in 2 MB L2!
    const uint32_t grid_x = gridDim.x;
    const uint32_t grid_y = gridDim.y;
    const uint32_t linear = blockIdx.y * grid_x + blockIdx.x;
    const uint32_t group_m = 4u;
    const uint32_t group_size = group_m * grid_x;
    const uint32_t group_id = linear / group_size;
    const uint32_t first_m = group_id * group_m;
    const uint32_t cur_gm = (first_m + group_m <= grid_y) ? group_m : (grid_y - first_m);
    const uint32_t in_group = linear - group_id * group_size;
    const uint32_t tile_m = first_m + (in_group % cur_gm);
    const uint32_t tile_n = in_group / cur_gm;

    const uint32_t m_wg = tile_m * 64u;
    const uint32_t n_wg = tile_n * 128u;
    if (m_wg >= M || n_wg >= N) return;

    v8f c00 = {0,0,0,0,0,0,0,0}, c01 = {0,0,0,0,0,0,0,0}, c02 = {0,0,0,0,0,0,0,0}, c03 = {0,0,0,0,0,0,0,0};
    v8f c10 = {0,0,0,0,0,0,0,0}, c11 = {0,0,0,0,0,0,0,0}, c12 = {0,0,0,0,0,0,0,0}, c13 = {0,0,0,0,0,0,0,0};

    const uint32_t a_row_loc = tid >> 1u; // 0..63
    const uint32_t a_half    = tid & 1u;  // 0..1 -> 16 fp16 = 8 uint32 = 2 uint4
    const uint32_t m_g       = m_wg + a_row_loc;
    const bool m_ok          = (m_g < M);
    const uint32_t sa_base   = a_row_loc * SA_STRIDE + (a_half << 3u);
    const std::size_t a16_row = static_cast<std::size_t>(m_g) * (K >> 3u) + (a_half << 1u);

    const uint32_t n_g     = n_wg + tid;
    const bool n_ok        = (n_g < N);
    const uint32_t sb_base = tid * SB_STRIDE;

    const uint32_t nb32  = K >> 5u;
    const uint32_t nb256 = K >> 8u;
    const std::size_t b_row_bytes =
        (RAD_TY == RAD_GG_Q4_K)  ? (static_cast<std::size_t>(n_g) * nb256 * 144u) :
        (RAD_TY == RAD_GG_Q5_K)  ? (static_cast<std::size_t>(n_g) * nb256 * 176u) :
        (RAD_TY == RAD_GG_Q6_K)  ? (static_cast<std::size_t>(n_g) * nb256 * 210u) :
        (RAD_TY == RAD_GG_Q8_0)  ? (static_cast<std::size_t>(n_g) * nb32  * 34u)  :
                                   (static_cast<std::size_t>(n_g) * (nb32 >> 1u) * 40u);
    const uint32_t* B_row = B + (b_row_bytes >> 2u);
    const bool b_row_unal = (b_row_bytes & 2u) != 0u;

    const uint32_t sg_m = (sg >> 1u) * 32u;
    const uint32_t sg_n = (sg & 1u) * 64u;
    const uint32_t sa_m0 = (sg_m +  0u + r16) * SA_STRIDE;
    const uint32_t sa_m1 = (sg_m + 16u + r16) * SA_STRIDE;
    const uint32_t sb_n0 = (sg_n +  0u + r16) * SB_STRIDE;
    const uint32_t sb_n1 = (sg_n + 16u + r16) * SB_STRIDE;
    const uint32_t sb_n2 = (sg_n + 32u + r16) * SB_STRIDE;
    const uint32_t sb_n3 = (sg_n + 48u + r16) * SB_STRIDE;

    uint32_t q4_h0 = 0u, q4_h1 = 0u, q4_h2 = 0u, q4_h3 = 0u;
    uint32_t q4_q0 = 0u, q4_q1 = 0u, q4_q2 = 0u, q4_q3 = 0u;
    uint32_t q4_q4 = 0u, q4_q5 = 0u, q4_q6 = 0u, q4_q7 = 0u;
    float q6_d = 0.0f;

    auto dequant_store_b = [&](uint32_t k0, uint32_t sb_dst) {
        if (!n_ok) {
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) sB[sb_dst + i] = 0u;
            return;
        }
        if constexpr (RAD_TY == RAD_GG_Q4_K) {
            const uint32_t blk = k0 >> 8u;
            const uint32_t u   = (k0 >> 5u) & 7u;
            const std::size_t bw = (static_cast<std::size_t>(n_g) * nb256 + blk) * 36u;
            if (u == 0u) {
                const uint4 hdr = *reinterpret_cast<const uint4*>(B + bw);
                q4_h0 = hdr.x; q4_h1 = hdr.y; q4_h2 = hdr.z; q4_h3 = hdr.w;
            }
            if ((u & 1u) == 0u) {
                const std::size_t qw = bw + 4u + static_cast<std::size_t>(u >> 1u) * 8u;
                const uint4 qa = *reinterpret_cast<const uint4*>(B + qw);
                const uint4 qb = *reinterpret_cast<const uint4*>(B + qw + 4u);
                q4_q0 = qa.x; q4_q1 = qa.y; q4_q2 = qa.z; q4_q3 = qa.w;
                q4_q4 = qb.x; q4_q5 = qb.y; q4_q6 = qb.z; q4_q7 = qb.w;
            }
            const float d    = rad_ggml_f16_to_f32(static_cast<uint16_t>(q4_h0 & 0xFFFFu));
            const float dmin = rad_ggml_f16_to_f32(static_cast<uint16_t>(q4_h0 >> 16u));
            uint32_t sc, mn;
            q4k_scale_min_u32(u, q4_h1, q4_h2, q4_h3, sc, mn);
            const __fp16 hds_s = static_cast<__fp16>(d * static_cast<float>(sc));
            const __fp16 hdm_s = static_cast<__fp16>(-dmin * static_cast<float>(mn));
            const v2hf hds   = {hds_s, hds_s};
            const v2hf hdm   = {hdm_s, hdm_s};
            const v2hf k1024 = {static_cast<__fp16>(1024.0f), static_cast<__fp16>(1024.0f)};
            const uint32_t sh = (u & 1u) << 2u;
            const uint32_t qw_arr[8] = {q4_q0, q4_q1, q4_q2, q4_q3, q4_q4, q4_q5, q4_q6, q4_q7};
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t pk = qw_arr[g] >> sh;
                const uint32_t p01 = ((pk & 0x0Fu) | ((pk & 0x0F00u) << 8u)) | 0x64006400u;
                const uint32_t p23 = (((pk >> 16u) & 0x0Fu) | ((pk >> 8u) & 0x000F0000u)) | 0x64006400u;
                sB[sb_dst + (g << 1u) + 0u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p01) - k1024) * hds + hdm);
                sB[sb_dst + (g << 1u) + 1u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p23) - k1024) * hds + hdm);
            }
        } else if constexpr (RAD_TY == RAD_GG_Q5_K) {
            const uint32_t blk = k0 >> 8u;
            const uint32_t u   = (k0 >> 5u) & 7u;
            const std::size_t bw = (static_cast<std::size_t>(n_g) * nb256 + blk) * 44u;
            if (u == 0u) {
                const uint4 hdr = *reinterpret_cast<const uint4*>(B + bw);
                q4_h0 = hdr.x; q4_h1 = hdr.y; q4_h2 = hdr.z; q4_h3 = hdr.w;
            }
            if ((u & 1u) == 0u) {
                const std::size_t qw = bw + 12u + static_cast<std::size_t>(u >> 1u) * 8u;
                const uint4 qa = *reinterpret_cast<const uint4*>(B + qw);
                const uint4 qb = *reinterpret_cast<const uint4*>(B + qw + 4u);
                q4_q0 = qa.x; q4_q1 = qa.y; q4_q2 = qa.z; q4_q3 = qa.w;
                q4_q4 = qb.x; q4_q5 = qb.y; q4_q6 = qb.z; q4_q7 = qb.w;
            }
            const float d    = rad_ggml_f16_to_f32(static_cast<uint16_t>(q4_h0 & 0xFFFFu));
            const float dmin = rad_ggml_f16_to_f32(static_cast<uint16_t>(q4_h0 >> 16u));
            uint32_t sc, mn;
            q4k_scale_min_u32(u, q4_h1, q4_h2, q4_h3, sc, mn);
            const __fp16 hds_s = static_cast<__fp16>(d * static_cast<float>(sc));
            const __fp16 hdm_s = static_cast<__fp16>(-dmin * static_cast<float>(mn));
            const v2hf hds   = {hds_s, hds_s};
            const v2hf hdm   = {hdm_s, hdm_s};
            const v2hf k1024 = {static_cast<__fp16>(1024.0f), static_cast<__fp16>(1024.0f)};
            const uint32_t sh = (u & 1u) << 2u;
            auto emit_q5 = [&](uint32_t g, uint32_t qw, uint32_t qh_w) {
                const uint32_t qhb_u = (qh_w >> u) & 0x01010101u;
                const uint32_t q5    = ((qw >> sh) & 0x0F0F0F0Fu) | (qhb_u << 4u);
                const uint32_t p01   = ((q5 & 0x0000001Fu) | ((q5 & 0x00001F00u) << 8u)) | 0x64006400u;
                const uint32_t p23   = (((q5 >> 16u) & 0x0000001Fu) | ((q5 >> 8u) & 0x001F0000u)) | 0x64006400u;
                sB[sb_dst + (g << 1u) + 0u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p01) - k1024) * hds + hdm);
                sB[sb_dst + (g << 1u) + 1u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p23) - k1024) * hds + hdm);
            };
            const uint4 qha = *reinterpret_cast<const uint4*>(B + bw + 4u);
            emit_q5(0u, q4_q0, qha.x); emit_q5(1u, q4_q1, qha.y);
            emit_q5(2u, q4_q2, qha.z); emit_q5(3u, q4_q3, qha.w);
            const uint4 qhb = *reinterpret_cast<const uint4*>(B + bw + 8u);
            emit_q5(4u, q4_q4, qhb.x); emit_q5(5u, q4_q5, qhb.y);
            emit_q5(6u, q4_q6, qhb.z); emit_q5(7u, q4_q7, qhb.w);
        } else if constexpr (RAD_TY == RAD_GG_Q8_0) {
            const uint32_t blk = k0 >> 5u;
            const std::size_t boff = (static_cast<std::size_t>(n_g) * nb32 + blk) * 34u;
            const bool unal = (boff & 2u) != 0u;
            const std::size_t wi = boff >> 2u;
            uint32_t prev = B[wi];
            const __fp16 hd_s = static_cast<__fp16>(rad_ggml_f16_to_f32(
                static_cast<uint16_t>(unal ? (prev >> 16u) : (prev & 0xFFFFu))));
            const v2hf hd    = {hd_s, hd_s};
            const v2hf k1152 = {static_cast<__fp16>(1152.0f), static_cast<__fp16>(1152.0f)};
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t next = B[wi + 1u + g];
                const uint32_t u = (unal ? next : ((prev >> 16u) | (next << 16u))) ^ 0x80808080u;
                prev = next;
                const uint32_t p01 = ((u & 0x000000FFu) | ((u & 0x0000FF00u) << 8u)) | 0x64006400u;
                const uint32_t p23 = (((u >> 16u) & 0x000000FFu) | ((u >> 8u) & 0x00FF0000u)) | 0x64006400u;
                sB[sb_dst + (g << 1u) + 0u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p01) - k1152) * hd);
                sB[sb_dst + (g << 1u) + 1u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p23) - k1152) * hd);
            }
        } else if constexpr (RAD_TY == RAD_GG_Q6_K) {
            const uint32_t blk = k0 >> 8u;
            const uint32_t u   = (k0 >> 5u) & 7u;
            const uint32_t boff = blk * 210u + (b_row_unal ? 2u : 0u);
            const bool unal = (boff & 2u) != 0u;
            if (u == 0u) {
                const uint32_t dw = B_row[(boff + 208u) >> 2u];
                q6_d = rad_ggml_f16_to_f32(static_cast<uint16_t>(unal ? (dw >> 16u) : (dw & 0xFFFFu)));
            }
            const uint32_t s_boff = boff + 192u + (u << 1u);
            const uint32_t spair_w = B_row[s_boff >> 2u];
            const uint32_t spair = ((s_boff & 2u) != 0u) ? (spair_w >> 16u) : (spair_w & 0xFFFFu);
            const __fp16 s0_h = static_cast<__fp16>(q6_d * static_cast<float>(static_cast<int8_t>(spair & 0xFFu)));
            const __fp16 s1_h = static_cast<__fp16>(q6_d * static_cast<float>(static_cast<int8_t>((spair >> 8u) & 0xFFu)));
            const v2hf hds0 = {s0_h, s0_h};
            const v2hf hds1 = {s1_h, s1_h};
            const v2hf k1056 = {static_cast<__fp16>(1056.0f), static_cast<__fp16>(1056.0f)};

            const uint32_t n = u >> 2u;
            const uint32_t t = u & 3u;
            const uint32_t ql_wi = (boff + n * 64u + (t & 1u) * 32u) >> 2u;
            const uint32_t qh_wi = (boff + 128u + n * 32u) >> 2u;
            const uint32_t lo_sh = (t >= 2u) ? 4u : 0u;
            const uint32_t qh_sh = t * 2u;
            auto emit_q6 = [&](uint32_t g, uint32_t ql4, uint32_t qh4, v2hf hds) {
                const uint32_t q6  = ((ql4 >> lo_sh) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh) & 0x03030303u) << 4u);
                const uint32_t p01 = ((q6 & 0x0000003Fu) | ((q6 & 0x00003F00u) << 8u)) | 0x64006400u;
                const uint32_t p23 = (((q6 >> 16u) & 0x0000003Fu) | ((q6 >> 8u) & 0x003F0000u)) | 0x64006400u;
                sB[sb_dst + (g << 1u) + 0u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p01) - k1056) * hds);
                sB[sb_dst + (g << 1u) + 1u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p23) - k1056) * hds);
            };
            const uint32_t l0 = B_row[ql_wi + 0u], l1 = B_row[ql_wi + 1u], l2 = B_row[ql_wi + 2u], l3 = B_row[ql_wi + 3u], l4 = B_row[ql_wi + 4u];
            const uint32_t h0 = B_row[qh_wi + 0u], h1 = B_row[qh_wi + 1u], h2 = B_row[qh_wi + 2u], h3 = B_row[qh_wi + 3u], h4 = B_row[qh_wi + 4u];
            emit_q6(0u, unal ? ((l0 >> 16u) | (l1 << 16u)) : l0, unal ? ((h0 >> 16u) | (h1 << 16u)) : h0, hds0);
            emit_q6(1u, unal ? ((l1 >> 16u) | (l2 << 16u)) : l1, unal ? ((h1 >> 16u) | (h2 << 16u)) : h1, hds0);
            emit_q6(2u, unal ? ((l2 >> 16u) | (l3 << 16u)) : l2, unal ? ((h2 >> 16u) | (h3 << 16u)) : h2, hds0);
            emit_q6(3u, unal ? ((l3 >> 16u) | (l4 << 16u)) : l3, unal ? ((h3 >> 16u) | (h4 << 16u)) : h3, hds0);

            const uint32_t l5 = B_row[ql_wi + 5u], l6 = B_row[ql_wi + 6u], l7 = B_row[ql_wi + 7u], l8 = unal ? B_row[ql_wi + 8u] : 0u;
            const uint32_t h5 = B_row[qh_wi + 5u], h6 = B_row[qh_wi + 6u], h7 = B_row[qh_wi + 7u], h8 = unal ? B_row[qh_wi + 8u] : 0u;
            emit_q6(4u, unal ? ((l4 >> 16u) | (l5 << 16u)) : l4, unal ? ((h4 >> 16u) | (h5 << 16u)) : h4, hds1);
            emit_q6(5u, unal ? ((l5 >> 16u) | (l6 << 16u)) : l5, unal ? ((h5 >> 16u) | (h6 << 16u)) : h5, hds1);
            emit_q6(6u, unal ? ((l6 >> 16u) | (l7 << 16u)) : l6, unal ? ((h6 >> 16u) | (h7 << 16u)) : h6, hds1);
            emit_q6(7u, unal ? ((l7 >> 16u) | (l8 << 16u)) : l7, unal ? ((h7 >> 16u) | (h8 << 16u)) : h7, hds1);
        } else if constexpr (RAD_TY == RAD_GG_NVFP4) {
            const uint32_t blk  = k0 >> 6u;
            const uint32_t half = (k0 >> 5u) & 1u;
            uint32_t w0, w1, w2, w3;
            if (half == 0u) {
                const uint2* Bp2 = reinterpret_cast<const uint2*>(&B_row[blk * 10u]);
                const uint2 hdr = Bp2[0];
                const uint2 q01 = Bp2[1];
                const uint2 q23 = Bp2[2];
                const uint2 q45 = Bp2[3];
                const uint2 q67 = Bp2[4];
                q4_h0 = hdr.x; q4_h1 = hdr.y;
                w0 = q01.x; w1 = q01.y; w2 = q23.x; w3 = q23.y;
                q4_q4 = q45.x; q4_q5 = q45.y; q4_q6 = q67.x; q4_q7 = q67.y;
            } else {
                w0 = q4_q4; w1 = q4_q5; w2 = q4_q6; w3 = q4_q7;
            }
            const float d_blk = __uint_as_float(q4_h0);
            const uint32_t sp = q4_h1 >> (half * 16u);
            const __fp16 s0_h = static_cast<__fp16>(d_blk * si_nvfp4_e4m3_pos_f32(sp & 0xFFu));
            const __fp16 s1_h = static_cast<__fp16>(d_blk * si_nvfp4_e4m3_pos_f32((sp >> 8u) & 0xFFu));
            const v2hf hsc0 = {s0_h, s0_h};
            const v2hf hsc1 = {s1_h, s1_h};
            auto emit_w = [&](uint32_t g, uint32_t w, v2hf hsc) {
                uint32_t p0, p1, p2, p3;
                si_nvfp4_w8_to_h2u32x4(w, p0, p1, p2, p3);
                sB[sb_dst + (g << 2u) + 0u] = rdna3_h2_to_u32(rdna3_u32_to_h2(p0) * hsc);
                sB[sb_dst + (g << 2u) + 1u] = rdna3_h2_to_u32(rdna3_u32_to_h2(p1) * hsc);
                sB[sb_dst + (g << 2u) + 2u] = rdna3_h2_to_u32(rdna3_u32_to_h2(p2) * hsc);
                sB[sb_dst + (g << 2u) + 3u] = rdna3_h2_to_u32(rdna3_u32_to_h2(p3) * hsc);
            };
            emit_w(0u, w0, hsc0);
            emit_w(1u, w1, hsc0);
            emit_w(2u, w2, hsc1);
            emit_w(3u, w3, hsc1);
        }
    };

    auto ld_frag = [](const uint32_t* p) -> v16hf {
        union { uint2 v[4]; v16hf f; } u;
        const auto* p2 = reinterpret_cast<const uint2*>(p);
        u.v[0] = p2[0]; u.v[1] = p2[1]; u.v[2] = p2[2]; u.v[3] = p2[3];
        return u.f;
    };

    auto wmma_step = [&](uint32_t sa_rd, uint32_t sb_rd) {
        v16hf mA0 = ld_frag(&sA[sa_rd + sa_m0]);
        v16hf mA1 = ld_frag(&sA[sa_rd + sa_m1]);
        v16hf mB0 = ld_frag(&sB[sb_rd + sb_n0]);
        v16hf mB1 = ld_frag(&sB[sb_rd + sb_n1]);
        c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA0, mB0, c00);
        c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA1, mB0, c10);

        mB0 = ld_frag(&sB[sb_rd + sb_n2]);
        c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA0, mB1, c01);
        c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA1, mB1, c11);

        mB1 = ld_frag(&sB[sb_rd + sb_n3]);
        c02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA0, mB0, c02);
        c12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA1, mB0, c12);

        mB0 = ld_frag(&sB[sb_rd + sb_n0 + 8u]);
        c03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA0, mB1, c03);
        c13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA1, mB1, c13);

        mA0 = ld_frag(&sA[sa_rd + sa_m0 + 8u]);
        mA1 = ld_frag(&sA[sa_rd + sa_m1 + 8u]);
        mB1 = ld_frag(&sB[sb_rd + sb_n1 + 8u]);
        c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA0, mB0, c00);
        c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA1, mB0, c10);

        mB0 = ld_frag(&sB[sb_rd + sb_n2 + 8u]);
        c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA0, mB1, c01);
        c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA1, mB1, c11);

        mB1 = ld_frag(&sB[sb_rd + sb_n3 + 8u]);
        c02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA0, mB0, c02);
        c12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA1, mB0, c12);

        c03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA0, mB1, c03);
        c13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mA1, mB1, c13);
    };

    if (m_ok) {
        const uint4 v0 = A16[a16_row];
        const uint4 v1 = A16[a16_row + 1u];
        sA[sa_base + 0u] = v0.x; sA[sa_base + 1u] = v0.y; sA[sa_base + 2u] = v0.z; sA[sa_base + 3u] = v0.w;
        sA[sa_base + 4u] = v1.x; sA[sa_base + 5u] = v1.y; sA[sa_base + 6u] = v1.z; sA[sa_base + 7u] = v1.w;
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) sA[sa_base + i] = 0u;
    }
    dequant_store_b(0u, sb_base);
    __syncthreads();

    uint32_t rd = 0u;
    for (uint32_t k0 = 32u; k0 < K; k0 += 32u) {
        const uint32_t wr = 1u - rd;
        uint4 next_a0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 next_a1 = make_uint4(0u, 0u, 0u, 0u);
        if (m_ok) {
            const std::size_t a_idx = a16_row + (k0 >> 3u);
            next_a0 = A16[a_idx];
            next_a1 = A16[a_idx + 1u];
        }

        wmma_step(rd * SA_BUF, rd * SB_BUF);

        const uint32_t sa_wr = wr * SA_BUF + sa_base;
        sA[sa_wr + 0u] = next_a0.x; sA[sa_wr + 1u] = next_a0.y; sA[sa_wr + 2u] = next_a0.z; sA[sa_wr + 3u] = next_a0.w;
        sA[sa_wr + 4u] = next_a1.x; sA[sa_wr + 5u] = next_a1.y; sA[sa_wr + 6u] = next_a1.z; sA[sa_wr + 7u] = next_a1.w;
        dequant_store_b(k0, wr * SB_BUF + sb_base);
        __syncthreads();
        rd = wr;
    }

    wmma_step(rd * SA_BUF, rd * SB_BUF);

    const uint32_t out_stride = (ldc > 0u) ? ldc : N;
    const uint32_t gn0 = n_wg + sg_n + r16;
    auto store_16 = [&](uint32_t m_off, const v8f& a0, const v8f& a1, const v8f& a2, const v8f& a3) {
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t gm = m_wg + m_off + 2u * e + hw;
            if (gm < M) {
                const std::size_t row_off = static_cast<std::size_t>(gm) * out_stride;
                auto st = [&](uint32_t gn, float v) {
                    if (gn < N) {
                        const float val = alpha * v;
                        C[row_off + gn] = (beta != 0.0f) ? fmaf(beta, C[row_off + gn], val) : val;
                    }
                };
                st(gn0 +  0u, a0[e]);
                st(gn0 + 16u, a1[e]);
                st(gn0 + 32u, a2[e]);
                st(gn0 + 48u, a3[e]);
            }
        }
    };
    store_16(sg_m +  0u, c00, c01, c02, c03);
    store_16(sg_m + 16u, c10, c11, c12, c13);
#else
    (void)A16; (void)B; (void)C; (void)M; (void)N; (void)K; (void)alpha; (void)beta; (void)ldc;
#endif
}

// Compact High-Occupancy RDNA3 Wave32 Double-Buffered 16x64x32 WMMA for Small Batches (M = 8..31):
// - 4 Wave32 subgroups x 16 N-cols = 16x64 tile (zero wasted empty M rows, 2x more N workgroups!).
// - Only 11,520 B LDS + ~64 VGPRs -> 4+ WGs/CU occupancy! Supports Q8_0, Q4_K, Q6_K, NVFP4 + ldc.
template <int RAD_TY>
__global__ void __launch_bounds__(128, 4)
k_rdna3_wmma_16x64_db(const uint4* __restrict__ A16,
                      const uint32_t* __restrict__ B,
                      float* __restrict__ C,
                      uint32_t M, uint32_t N, uint32_t K,
                      float alpha, float beta, uint32_t ldc) {
#if SI_HIP_HAS_RDNA3_WMMA
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v2hf  = __fp16 __attribute__((ext_vector_type(2)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    constexpr uint32_t SA_STRIDE = 18u;
    constexpr uint32_t SB_STRIDE = 18u;
    constexpr uint32_t SA_BUF    = 16u * SA_STRIDE; // 288 uint32 = 1,152 B
    constexpr uint32_t SB_BUF    = 64u * SB_STRIDE; // 1,152 uint32 = 4,608 B
    __shared__ alignas(16) uint32_t sA[2u * SA_BUF]; // 2,304 B
    __shared__ alignas(16) uint32_t sB[2u * SB_BUF]; // 9,216 B -> Total 11,520 B!

    const uint32_t tid  = threadIdx.x; // 0..127
    const uint32_t sg   = tid >> 5u;   // 0..3
    const uint32_t lane = tid & 31u;   // 0..31
    const uint32_t r16  = lane & 15u;
    const uint32_t hw   = lane >> 4u;

    const uint32_t m_wg = blockIdx.y * 16u;
    const uint32_t n_wg = blockIdx.x * 64u;
    if (m_wg >= M || n_wg >= N) return;

    v8f acc = {0,0,0,0,0,0,0,0};

    // 64 threads load 16 rows x 32 fp16 (4 uint4 per row = 64 uint4 total!)
    const uint32_t a_row_loc = tid >> 2u;  // 0..31 (valid for tid < 64 -> 0..15)
    const uint32_t a_q4      = tid & 3u;   // 0..3 (8 fp16 = 4 uint32 = 1 uint4)
    const uint32_t m_g       = m_wg + a_row_loc;
    const bool a_active      = (tid < 64u);
    const bool m_ok          = a_active && (m_g < M);
    const uint32_t sa_base   = a_row_loc * SA_STRIDE + (a_q4 << 2u);
    const std::size_t a16_row = static_cast<std::size_t>(m_g) * (K >> 3u) + a_q4;

    // First 64 threads dequantize 64 B rows x 32 K elements into sB (1 row/thread, identical fast path!)
    const uint32_t b_row = tid;
    const uint32_t n_g   = n_wg + b_row;
    const bool b_active  = (tid < 64u);
    const bool n_ok      = b_active && (n_g < N);
    const uint32_t sb_base = b_row * SB_STRIDE;

    const uint32_t nb32  = K >> 5u;
    const uint32_t nb256 = K >> 8u;
    const std::size_t b_row_bytes =
        (RAD_TY == RAD_GG_Q4_K)  ? (static_cast<std::size_t>(n_g) * nb256 * 144u) :
        (RAD_TY == RAD_GG_Q5_K)  ? (static_cast<std::size_t>(n_g) * nb256 * 176u) :
        (RAD_TY == RAD_GG_Q6_K)  ? (static_cast<std::size_t>(n_g) * nb256 * 210u) :
        (RAD_TY == RAD_GG_Q8_0)  ? (static_cast<std::size_t>(n_g) * nb32  * 34u)  :
                                   (static_cast<std::size_t>(n_g) * (nb32 >> 1u) * 40u);
    const uint32_t* B_row = B + (b_row_bytes >> 2u);

    const uint32_t sa_m0 = r16 * SA_STRIDE;
    const uint32_t sb_n0 = (sg * 16u + r16) * SB_STRIDE;

    uint32_t q4_h0 = 0u, q4_h1 = 0u, q4_h2 = 0u, q4_h3 = 0u;
    uint32_t q4_q0 = 0u, q4_q1 = 0u, q4_q2 = 0u, q4_q3 = 0u;
    uint32_t q4_q4 = 0u, q4_q5 = 0u, q4_q6 = 0u, q4_q7 = 0u;
    float q6_d = 0.0f;

    auto dequant_store_b = [&](uint32_t k0, uint32_t sb_dst) {
        if (!b_active) return;
        if (!n_ok) {
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) sB[sb_dst + i] = 0u;
            return;
        }
        if constexpr (RAD_TY == RAD_GG_Q4_K) {
            const uint32_t blk = k0 >> 8u;
            const uint32_t u   = (k0 >> 5u) & 7u;
            const std::size_t bw = (static_cast<std::size_t>(n_g) * nb256 + blk) * 36u;
            if (u == 0u) {
                const uint4 hdr = *reinterpret_cast<const uint4*>(B + bw);
                q4_h0 = hdr.x; q4_h1 = hdr.y; q4_h2 = hdr.z; q4_h3 = hdr.w;
            }
            if ((u & 1u) == 0u) {
                const std::size_t qoff = bw + 4u + (u >> 1u) * 8u;
                const uint4 v0 = *reinterpret_cast<const uint4*>(B + qoff);
                const uint4 v1 = *reinterpret_cast<const uint4*>(B + qoff + 4u);
                q4_q0 = v0.x; q4_q1 = v0.y; q4_q2 = v0.z; q4_q3 = v0.w;
                q4_q4 = v1.x; q4_q5 = v1.y; q4_q6 = v1.z; q4_q7 = v1.w;
            }
            const float d    = rad_ggml_f16_to_f32(static_cast<uint16_t>(q4_h0 & 0xFFFFu));
            const float dmin = rad_ggml_f16_to_f32(static_cast<uint16_t>(q4_h0 >> 16u));
            uint32_t sc, mn;
            if (u < 4u) {
                sc = (q4_h1 >> (u * 8u)) & 63u;
                mn = (q4_h2 >> (u * 8u)) & 63u;
            } else {
                const uint32_t j = u - 4u;
                const uint32_t b8 = (q4_h3 >> (j * 8u)) & 0xFFu;
                const uint32_t b0 = (q4_h1 >> (j * 8u)) & 0xFFu;
                const uint32_t b4 = (q4_h2 >> (j * 8u)) & 0xFFu;
                sc = (b8 & 0x0Fu) | ((b0 >> 6u) << 4u);
                mn = (b8 >> 4u)   | ((b4 >> 6u) << 4u);
            }
            const __fp16 ds_h = static_cast<__fp16>(d * static_cast<float>(sc));
            const __fp16 dm_h = static_cast<__fp16>(-dmin * static_cast<float>(mn));
            const v2hf hds = {ds_h, ds_h};
            const v2hf hdm = {dm_h, dm_h};
            const v2hf k1024 = {static_cast<__fp16>(1024.0f), static_cast<__fp16>(1024.0f)};
            const uint32_t sh = (u & 1u) * 4u;
            auto emit = [&](uint32_t g, uint32_t raw) {
                const uint32_t pk = raw >> sh;
                const uint32_t p01 = ((pk & 0x0000000Fu) | ((pk & 0x00000F00u) << 8u)) | 0x64006400u;
                const uint32_t p23 = (((pk >> 16u) & 0x0000000Fu) | ((pk >> 8u) & 0x000F0000u)) | 0x64006400u;
                sB[sb_dst + (g << 1u) + 0u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p01) - k1024) * hds + hdm);
                sB[sb_dst + (g << 1u) + 1u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p23) - k1024) * hds + hdm);
            };
            emit(0u, q4_q0); emit(1u, q4_q1); emit(2u, q4_q2); emit(3u, q4_q3);
            emit(4u, q4_q4); emit(5u, q4_q5); emit(6u, q4_q6); emit(7u, q4_q7);
        } else if constexpr (RAD_TY == RAD_GG_Q5_K) {
            const uint32_t blk = k0 >> 8u;
            const uint32_t u   = (k0 >> 5u) & 7u;
            const std::size_t bw = (static_cast<std::size_t>(n_g) * nb256 + blk) * 44u;
            if (u == 0u) {
                const uint4 hdr = *reinterpret_cast<const uint4*>(B + bw);
                q4_h0 = hdr.x; q4_h1 = hdr.y; q4_h2 = hdr.z; q4_h3 = hdr.w;
            }
            if ((u & 1u) == 0u) {
                const std::size_t qoff = bw + 12u + static_cast<std::size_t>(u >> 1u) * 8u;
                const uint4 v0 = *reinterpret_cast<const uint4*>(B + qoff);
                const uint4 v1 = *reinterpret_cast<const uint4*>(B + qoff + 4u);
                q4_q0 = v0.x; q4_q1 = v0.y; q4_q2 = v0.z; q4_q3 = v0.w;
                q4_q4 = v1.x; q4_q5 = v1.y; q4_q6 = v1.z; q4_q7 = v1.w;
            }
            const uint4 qha = *reinterpret_cast<const uint4*>(B + bw + 4u);
            const uint4 qhb = *reinterpret_cast<const uint4*>(B + bw + 8u);
            const float d    = rad_ggml_f16_to_f32(static_cast<uint16_t>(q4_h0 & 0xFFFFu));
            const float dmin = rad_ggml_f16_to_f32(static_cast<uint16_t>(q4_h0 >> 16u));
            uint32_t sc, mn;
            q4k_scale_min_u32(u, q4_h1, q4_h2, q4_h3, sc, mn);
            const __fp16 ds_h = static_cast<__fp16>(d * static_cast<float>(sc));
            const __fp16 dm_h = static_cast<__fp16>(-dmin * static_cast<float>(mn));
            const v2hf hds = {ds_h, ds_h};
            const v2hf hdm = {dm_h, dm_h};
            const v2hf k1024 = {static_cast<__fp16>(1024.0f), static_cast<__fp16>(1024.0f)};
            const uint32_t sh = (u & 1u) * 4u;
            const uint32_t qw_arr[8] = {q4_q0, q4_q1, q4_q2, q4_q3, q4_q4, q4_q5, q4_q6, q4_q7};
            const uint32_t qh_arr[8] = {qha.x, qha.y, qha.z, qha.w, qhb.x, qhb.y, qhb.z, qhb.w};
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t qhb_u = (qh_arr[g] >> u) & 0x01010101u;
                const uint32_t q5    = ((qw_arr[g] >> sh) & 0x0F0F0F0Fu) | (qhb_u << 4u);
                const uint32_t p01   = ((q5 & 0x0000001Fu) | ((q5 & 0x00001F00u) << 8u)) | 0x64006400u;
                const uint32_t p23   = (((q5 >> 16u) & 0x0000001Fu) | ((q5 >> 8u) & 0x001F0000u)) | 0x64006400u;
                sB[sb_dst + (g << 1u) + 0u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p01) - k1024) * hds + hdm);
                sB[sb_dst + (g << 1u) + 1u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p23) - k1024) * hds + hdm);
            }
        } else if constexpr (RAD_TY == RAD_GG_Q8_0) {
            const uint32_t blk = k0 >> 5u;
            const std::size_t boff = (static_cast<std::size_t>(n_g) * nb32 + blk) * 34u;
            const std::size_t wi = boff >> 2u;
            const bool unal = (boff & 2u) != 0u;
            uint32_t prev = B[wi];
            const __fp16 d_h = static_cast<__fp16>(rad_ggml_f16_to_f32(static_cast<uint16_t>(unal ? (prev >> 16u) : (prev & 0xFFFFu))));
            const v2hf hd = {d_h, d_h};
            const v2hf k1152 = {static_cast<__fp16>(1152.0f), static_cast<__fp16>(1152.0f)};
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                const uint32_t next = B[wi + g + 1u];
                const uint32_t u = (unal ? next : ((prev >> 16u) | (next << 16u))) ^ 0x80808080u;
                prev = next;
                const uint32_t p01 = ((u & 0x000000FFu) | ((u & 0x0000FF00u) << 8u)) | 0x64006400u;
                const uint32_t p23 = (((u >> 16u) & 0x000000FFu) | ((u >> 8u) & 0x00FF0000u)) | 0x64006400u;
                sB[sb_dst + (g << 1u) + 0u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p01) - k1152) * hd);
                sB[sb_dst + (g << 1u) + 1u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p23) - k1152) * hd);
            }
        } else if constexpr (RAD_TY == RAD_GG_Q6_K) {
            const uint32_t blk = k0 >> 8u;
            const uint32_t u   = (k0 >> 5u) & 7u;
            const std::size_t boff = (static_cast<std::size_t>(n_g) * nb256 + blk) * 210u;
            const bool unal = (boff & 2u) != 0u;
            if (u == 0u) {
                const uint32_t dw = B[(boff + 208u) >> 2u];
                q6_d = rad_ggml_f16_to_f32(static_cast<uint16_t>(unal ? (dw >> 16u) : (dw & 0xFFFFu)));
            }
            const std::size_t s_boff = boff + 192u + (u << 1u);
            const uint32_t spair_w = B[s_boff >> 2u];
            const uint32_t spair = ((s_boff & 2u) != 0u) ? (spair_w >> 16u) : (spair_w & 0xFFFFu);
            const __fp16 s0_h = static_cast<__fp16>(q6_d * static_cast<float>(static_cast<int8_t>(spair & 0xFFu)));
            const __fp16 s1_h = static_cast<__fp16>(q6_d * static_cast<float>(static_cast<int8_t>((spair >> 8u) & 0xFFu)));
            const v2hf hds0 = {s0_h, s0_h};
            const v2hf hds1 = {s1_h, s1_h};
            const v2hf k1056 = {static_cast<__fp16>(1056.0f), static_cast<__fp16>(1056.0f)};
            const uint32_t n = u >> 2u;
            const uint32_t t = u & 3u;
            const std::size_t ql_wi = (boff + n * 64u + (t & 1u) * 32u) >> 2u;
            const std::size_t qh_wi = (boff + 128u + n * 32u) >> 2u;
            const uint32_t lo_sh = (t >= 2u) ? 4u : 0u;
            const uint32_t qh_sh = t * 2u;
            auto emit_q6 = [&](uint32_t g, uint32_t ql4, uint32_t qh4, v2hf hds) {
                const uint32_t q6  = ((ql4 >> lo_sh) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh) & 0x03030303u) << 4u);
                const uint32_t p01 = ((q6 & 0x0000003Fu) | ((q6 & 0x00003F00u) << 8u)) | 0x64006400u;
                const uint32_t p23 = (((q6 >> 16u) & 0x0000003Fu) | ((q6 >> 8u) & 0x003F0000u)) | 0x64006400u;
                sB[sb_dst + (g << 1u) + 0u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p01) - k1056) * hds);
                sB[sb_dst + (g << 1u) + 1u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p23) - k1056) * hds);
            };
            const uint32_t l0 = B[ql_wi + 0u], l1 = B[ql_wi + 1u], l2 = B[ql_wi + 2u], l3 = B[ql_wi + 3u], l4 = B[ql_wi + 4u];
            const uint32_t h0 = B[qh_wi + 0u], h1 = B[qh_wi + 1u], h2 = B[qh_wi + 2u], h3 = B[qh_wi + 3u], h4 = B[qh_wi + 4u];
            emit_q6(0u, unal ? ((l0 >> 16u) | (l1 << 16u)) : l0, unal ? ((h0 >> 16u) | (h1 << 16u)) : h0, hds0);
            emit_q6(1u, unal ? ((l1 >> 16u) | (l2 << 16u)) : l1, unal ? ((h1 >> 16u) | (h2 << 16u)) : h1, hds0);
            emit_q6(2u, unal ? ((l2 >> 16u) | (l3 << 16u)) : l2, unal ? ((h2 >> 16u) | (h3 << 16u)) : h2, hds0);
            emit_q6(3u, unal ? ((l3 >> 16u) | (l4 << 16u)) : l3, unal ? ((h3 >> 16u) | (h4 << 16u)) : h3, hds0);
            const uint32_t l5 = B[ql_wi + 5u], l6 = B[ql_wi + 6u], l7 = B[ql_wi + 7u], l8 = unal ? B[ql_wi + 8u] : 0u;
            const uint32_t h5 = B[qh_wi + 5u], h6 = B[qh_wi + 6u], h7 = B[qh_wi + 7u], h8 = unal ? B[qh_wi + 8u] : 0u;
            emit_q6(4u, unal ? ((l4 >> 16u) | (l5 << 16u)) : l4, unal ? ((h4 >> 16u) | (h5 << 16u)) : h4, hds1);
            emit_q6(5u, unal ? ((l5 >> 16u) | (l6 << 16u)) : l5, unal ? ((h5 >> 16u) | (h6 << 16u)) : h5, hds1);
            emit_q6(6u, unal ? ((l6 >> 16u) | (l7 << 16u)) : l6, unal ? ((h6 >> 16u) | (h7 << 16u)) : h6, hds1);
            emit_q6(7u, unal ? ((l7 >> 16u) | (l8 << 16u)) : l7, unal ? ((h7 >> 16u) | (h8 << 16u)) : h7, hds1);
        } else if constexpr (RAD_TY == RAD_GG_NVFP4) {
            const uint32_t blk  = k0 >> 6u;
            const uint32_t half = (k0 >> 5u) & 1u;
            uint32_t w0, w1, w2, w3;
            if (half == 0u) {
                const uint2* Bp2 = reinterpret_cast<const uint2*>(&B_row[blk * 10u]);
                const uint2 hdr = Bp2[0];
                const uint2 q01 = Bp2[1];
                const uint2 q23 = Bp2[2];
                const uint2 q45 = Bp2[3];
                const uint2 q67 = Bp2[4];
                q4_h0 = hdr.x; q4_h1 = hdr.y;
                w0 = q01.x; w1 = q01.y; w2 = q23.x; w3 = q23.y;
                q4_q4 = q45.x; q4_q5 = q45.y; q4_q6 = q67.x; q4_q7 = q67.y;
            } else {
                w0 = q4_q4; w1 = q4_q5; w2 = q4_q6; w3 = q4_q7;
            }
            const float d_blk = __uint_as_float(q4_h0);
            const uint32_t sp = q4_h1 >> (half * 16u);
            const __fp16 s0_h = static_cast<__fp16>(d_blk * si_nvfp4_e4m3_pos_f32(sp & 0xFFu));
            const __fp16 s1_h = static_cast<__fp16>(d_blk * si_nvfp4_e4m3_pos_f32((sp >> 8u) & 0xFFu));
            const v2hf hsc0 = {s0_h, s0_h};
            const v2hf hsc1 = {s1_h, s1_h};
            auto emit_w = [&](uint32_t g, uint32_t w, v2hf hsc) {
                uint32_t p0, p1, p2, p3;
                si_nvfp4_w8_to_h2u32x4(w, p0, p1, p2, p3);
                sB[sb_dst + (g << 2u) + 0u] = rdna3_h2_to_u32(rdna3_u32_to_h2(p0) * hsc);
                sB[sb_dst + (g << 2u) + 1u] = rdna3_h2_to_u32(rdna3_u32_to_h2(p1) * hsc);
                sB[sb_dst + (g << 2u) + 2u] = rdna3_h2_to_u32(rdna3_u32_to_h2(p2) * hsc);
                sB[sb_dst + (g << 2u) + 3u] = rdna3_h2_to_u32(rdna3_u32_to_h2(p3) * hsc);
            };
            emit_w(0u, w0, hsc0); emit_w(1u, w1, hsc0);
            emit_w(2u, w2, hsc1); emit_w(3u, w3, hsc1);
        }
    };

    auto ld_frag = [](const uint32_t* p) -> v16hf {
        union { uint2 v[4]; v16hf f; } u;
        const auto* p2 = reinterpret_cast<const uint2*>(p);
        u.v[0] = p2[0]; u.v[1] = p2[1]; u.v[2] = p2[2]; u.v[3] = p2[3];
        return u.f;
    };

    // Prologue: load tile 0
    if (a_active) {
        const uint4 av = m_ok ? A16[a16_row] : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sA[sa_base]) = av;
    }
    dequant_store_b(0u, sb_base);
    __syncthreads();

    uint32_t cur = 0u;
    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        const uint32_t nxt = cur ^ 1u;
        const uint32_t k_next = k0 + 32u;
        uint4 av_next = make_uint4(0u, 0u, 0u, 0u);
        if (k_next < K && m_ok) av_next = A16[a16_row + (k_next >> 3u)];

        const uint32_t sa_rd = cur * SA_BUF;
        const uint32_t sb_rd = cur * SB_BUF;
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ld_frag(&sA[sa_rd + sa_m0 + 0u]), ld_frag(&sB[sb_rd + sb_n0 + 0u]), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ld_frag(&sA[sa_rd + sa_m0 + 8u]), ld_frag(&sB[sb_rd + sb_n0 + 8u]), acc);

        if (k_next < K) {
            if (a_active) *reinterpret_cast<uint4*>(&sA[nxt * SA_BUF + sa_base]) = av_next;
            dequant_store_b(k_next, nxt * SB_BUF + sb_base);
            __syncthreads();
            cur = nxt;
        }
    }

    const uint32_t stride_c = (ldc > 0u) ? ldc : N;
    const uint32_t gn = n_wg + sg * 16u + r16;
    if (gn < N) {
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t gm = m_wg + 2u * e + hw;
            if (gm < M) {
                const std::size_t idx = static_cast<std::size_t>(gm) * stride_c + gn;
                const float v = alpha * acc[e];
                C[idx] = (beta == 0.0f) ? v : fmaf(beta, C[idx], v);
            }
        }
    }
#else
    (void)A16; (void)B; (void)C; (void)M; (void)N; (void)K; (void)alpha; (void)beta; (void)ldc;
#endif
}

template <typename StreamT>
inline bool launch_ggml_gemm(DType dt, StreamT stream, GpuMmaKind mma_kind,
                             const float* A, const uint8_t* B, float* C,
                             uint32_t M, uint32_t N, uint32_t K, float alpha, float beta,
                             RadGgmlQ8_1* q8_scratch = nullptr,
                             bool use_int8_mma = false,
                             bool skip_a_preq = false,
                             uint32_t ldc = 0u) {
    const int rad_ty = dtype_to_rad_ggml(dt);
    const dim3 dense_wmma_grd((N + 31u) / 32u, (M + 31u) / 32u, 1u);
    if (rad_ty < 0) {
        if (dt == DType::NVFP4 && (K & 63u) == 0u) {
#if defined(__HIPCC__)
            if (mma_kind == GpuMmaKind::Rdna3Wmma && q8_scratch != nullptr && M >= 2u) {
                auto* a16_u32 = reinterpret_cast<uint32_t*>(q8_scratch);
                if (!skip_a_preq) {
                    const uint32_t n4 = (M * K) >> 2u;
                    k_f32_to_f16_rdna3<<<(n4 + 255u) / 256u, 256u, 0, stream>>>(A, a16_u32, M * K);
                }
                const auto* a16_v4 = reinterpret_cast<const uint4*>(a16_u32);
                if (M <= 8u) {
                    const dim3 gr((N + 7u) / 8u, 1u, 1u);
                    switch (M) {
                        case 2u: k_gemv_nvfp4_mrow_a16_2r<2u><<<gr, 128u, 0, stream>>>(a16_v4, B, C, N, K, alpha, beta, ldc); return true;
                        case 3u: k_gemv_nvfp4_mrow_a16_2r<3u><<<gr, 128u, 0, stream>>>(a16_v4, B, C, N, K, alpha, beta, ldc); return true;
                        case 4u: k_gemv_nvfp4_mrow_a16_2r<4u><<<gr, 128u, 0, stream>>>(a16_v4, B, C, N, K, alpha, beta, ldc); return true;
                        case 5u: k_gemv_nvfp4_mrow_a16_2r<5u><<<gr, 128u, 0, stream>>>(a16_v4, B, C, N, K, alpha, beta, ldc); return true;
                        case 6u: k_gemv_nvfp4_mrow_a16_2r<6u><<<gr, 128u, 0, stream>>>(a16_v4, B, C, N, K, alpha, beta, ldc); return true;
                        case 7u: k_gemv_nvfp4_mrow_a16_2r<7u><<<gr, 128u, 0, stream>>>(a16_v4, B, C, N, K, alpha, beta, ldc); return true;
                        case 8u: k_gemv_nvfp4_mrow_a16_2r<8u><<<gr, 128u, 0, stream>>>(a16_v4, B, C, N, K, alpha, beta, ldc); return true;
                    }
                }
                if (M < 32u) {
                    const dim3 grd((N + 63u) / 64u, (M + 15u) / 16u, 1u);
                    k_rdna3_wmma_16x64_db<RAD_GG_NVFP4><<<grd, 128u, 0, stream>>>(
                        a16_v4,
                        reinterpret_cast<const uint32_t*>(B),
                        C, M, N, K, alpha, beta, ldc);
                } else {
                    const dim3 grd((N + 127u) / 128u, (M + 63u) / 64u, 1u);
                    k_rdna3_wmma_64x128_db<RAD_GG_NVFP4><<<grd, 128u, 0, stream>>>(
                        a16_v4,
                        reinterpret_cast<const uint32_t*>(B),
                        C, M, N, K, alpha, beta, ldc);
                }
                return true;
            }
#endif
            if (M == 1u && ldc == 0u) {
                k_gemv_nvfp4_m1_f4_2r<<<(N + 7u) / 8u, 128u, 0, stream>>>(A, B, C, N, K, alpha, beta);
                return true;
            }
            if (M >= 2u && M <= 8u) {
                const dim3 gr((N + 7u) / 8u, 1u, 1u);
                switch (M) {
                    case 2u: k_gemv_nvfp4_mrow_2r<2u><<<gr, 128u, 0, stream>>>(A, B, C, N, K, alpha, beta, ldc); return true;
                    case 3u: k_gemv_nvfp4_mrow_2r<3u><<<gr, 128u, 0, stream>>>(A, B, C, N, K, alpha, beta, ldc); return true;
                    case 4u: k_gemv_nvfp4_mrow_2r<4u><<<gr, 128u, 0, stream>>>(A, B, C, N, K, alpha, beta, ldc); return true;
                    case 5u: k_gemv_nvfp4_mrow_2r<5u><<<gr, 128u, 0, stream>>>(A, B, C, N, K, alpha, beta, ldc); return true;
                    case 6u: k_gemv_nvfp4_mrow_2r<6u><<<gr, 128u, 0, stream>>>(A, B, C, N, K, alpha, beta, ldc); return true;
                    case 7u: k_gemv_nvfp4_mrow_2r<7u><<<gr, 128u, 0, stream>>>(A, B, C, N, K, alpha, beta, ldc); return true;
                    case 8u: k_gemv_nvfp4_mrow_2r<8u><<<gr, 128u, 0, stream>>>(A, B, C, N, K, alpha, beta, ldc); return true;
                }
            }
            k_gemv_nvfp4_multi<<<dim3((N + 3u) / 4u, M, 1u), 128u, 0, stream>>>(A, B, C, M, N, K, alpha, beta, ldc);
            return true;
        }
        uint32_t code = 0xFFFFFFFFu;
        if (dt == DType::F16) code = 1u;
        else if (dt == DType::BF16) code = 2u;
        else if (dt == DType::FP8_E4M3) code = 7u;
        else if (dt == DType::MXFP4) code = 8u;
        else if (dt == DType::MXFP8) code = 10u;
        else if (dt == DType::NVFP4_SPLIT) code = 11u;
        else if (dt == DType::I8) code = 12u;
        else return false;
        if (mma_kind == GpuMmaKind::Rdna3Wmma && M >= 7u && (K & 63u) == 0u) {
            if (M < 48u || N <= 256u) {
                const uint32_t gx = (N + 31u) / 32u;
                const uint32_t gy = (M + 31u) / 32u;
                uint32_t sk = 1u;
#if defined(__HIPCC__)
                if (beta == 0.0f && (gx * gy) < 96u && K >= 512u) {
                    const uint32_t max_sk = std::min<uint32_t>(16u, K >> 7);
                    sk = std::min<uint32_t>(max_sk, (192u + gx * gy - 1u) / (gx * gy));
                    if (sk > 1u) {
                        (void)hipMemsetAsync(C, 0, static_cast<std::size_t>(M) * N * sizeof(float), stream);
                    }
                }
#endif
                k_gemm_dense_rdna3_wmma_32x32<<<dim3(gx, gy, sk), 128u, 0, stream>>>(A, B, C, M, N, K, code, alpha, beta);
                return true;
            }
            const uint32_t gx = (N + 63u) / 64u;
            const uint32_t gy = (M + 63u) / 64u;
            uint32_t sk = 1u;
#if defined(__HIPCC__)
            if (beta == 0.0f && (gx * gy) < 96u && K >= 1024u) {
                const uint32_t max_sk = std::min<uint32_t>(8u, K >> 8);
                sk = std::min<uint32_t>(max_sk, (128u + gx * gy - 1u) / (gx * gy));
                if (sk > 1u) {
                    (void)hipMemsetAsync(C, 0, static_cast<std::size_t>(M) * N * sizeof(float), stream);
                }
            }
#endif
            k_gemm_dense_rdna3_wmma_64x64<<<dim3(gx, gy, sk), 256u, 0, stream>>>(A, B, C, M, N, K, code, alpha, beta);
            return true;
        }
        if (mma_kind == GpuMmaKind::CudaWmma && M >= 16u && (K & 31u) == 0u) {
            k_gemm_dense_cuda_wmma<<<dense_wmma_grd, 128u, 0, stream>>>(A, B, C, M, N, K, code, alpha, beta);
            return true;
        }
        if ((dt == DType::BF16 || dt == DType::F16) && (K & 7u) == 0u && M < 16u) {
#if defined(__HIPCC__)
            if (dt == DType::BF16 && mma_kind == GpuMmaKind::Rdna3Wmma && M >= 1u && M <= 6u && N <= 512u && !skip_a_preq) {
                auto launch_bf16_f32 = [&]<uint32_t MF>() {
                    k_gemv_bf16_f32in_rdna3_1row<MF><<<N, 256u, 0, stream>>>(A, B, C, N, K, alpha, beta);
                };
                if (M == 1u) { launch_bf16_f32.template operator()<1u>(); return true; }
                if (M == 2u) { launch_bf16_f32.template operator()<2u>(); return true; }
                if (M == 3u) { launch_bf16_f32.template operator()<3u>(); return true; }
                if (M == 4u) { launch_bf16_f32.template operator()<4u>(); return true; }
                if (M == 5u) { launch_bf16_f32.template operator()<5u>(); return true; }
                if (M == 6u) { launch_bf16_f32.template operator()<6u>(); return true; }
            }
            if (dt == DType::BF16 && mma_kind == GpuMmaKind::Rdna3Wmma && q8_scratch != nullptr && M >= 1u && M <= 6u) {
                uint4* a_bf16 = reinterpret_cast<uint4*>(q8_scratch);
                if (!skip_a_preq) {
                    const uint32_t n_vec8 = (M * K) >> 3u;
                    k_f32_to_bf16_vec8<<<(n_vec8 + 255u) / 256u, 256u, 0, stream>>>(A, a_bf16, n_vec8);
                }
                auto launch_bf16 = [&]<uint32_t MF>() {
                    if (N <= 1024u) {
                        k_gemv_bf16_a16_rdna3_1row<MF><<<N, 256u, 0, stream>>>(a_bf16, B, C, N, K, alpha, beta);
                    } else if (N <= 3072u && K >= 2048u) {
                        k_gemv_bf16_a16_rdna3_sk2<MF><<<(N + 1u) / 2u, 128u, 0, stream>>>(a_bf16, B, C, N, K, alpha, beta);
                    } else if (N >= 32768u) {
                        k_gemv_bf16_a16_rdna3<MF, true><<<(N + 7u) / 8u, 128u, 0, stream>>>(a_bf16, B, C, N, K, alpha, beta);
                    } else {
                        k_gemv_bf16_a16_rdna3<MF, false><<<(N + 3u) / 4u, 128u, 0, stream>>>(a_bf16, B, C, N, K, alpha, beta);
                    }
                };
                if (M == 1u) { launch_bf16.template operator()<1u>(); return true; }
                if (M == 2u) { launch_bf16.template operator()<2u>(); return true; }
                if (M == 3u) { launch_bf16.template operator()<3u>(); return true; }
                if (M == 4u) { launch_bf16.template operator()<4u>(); return true; }
                if (M == 5u) { launch_bf16.template operator()<5u>(); return true; }
                if (M == 6u) { launch_bf16.template operator()<6u>(); return true; }
            }
#endif
            const uint32_t is_bf = (dt == DType::BF16) ? 1u : 0u;
            if (M == 1u) {
                if (N <= 1024u) {
                    k_gemv_dt16_m1_1row<<<N, 128u, 0, stream>>>(A, B, C, N, K, is_bf, alpha, beta);
                } else if (N >= 2048u) {
                    k_gemv_dt16_m1_2r<<<(N + 7u) / 8u, 128u, 0, stream>>>(A, B, C, N, K, is_bf, alpha, beta);
                } else {
                    k_gemv_dt16_m1<<<(N + 3u) / 4u, 128u, 0, stream>>>(A, B, C, N, K, is_bf, alpha, beta);
                }
                return true;
            }
            if (N <= 1024u) {
                k_gemv_dt16_msmall_1row<<<N, 256u, 0, stream>>>(A, B, C, M, N, K, is_bf, alpha, beta);
            } else {
                k_gemv_dt16_msmall<<<(N + 3u) / 4u, 128u, 0, stream>>>(A, B, C, M, N, K, is_bf, alpha, beta);
            }
            return true;
        }
#if defined(__HIPCC__)
        if ((dt == DType::MXFP4 || dt == DType::NVFP4_SPLIT || dt == DType::MXFP8) &&
            mma_kind == GpuMmaKind::Rdna3Wmma &&
            q8_scratch != nullptr && M >= 1u && M <= 6u && (K & 31u) == 0u) {
            uint4* a_f16 = reinterpret_cast<uint4*>(q8_scratch);
            if (!skip_a_preq) {
                const uint32_t n_vec8 = (M * K) >> 3u;
                k_f32_to_f16_vec8<<<(n_vec8 + 255u) / 256u, 256u, 0, stream>>>(A, a_f16, n_vec8);
            }
            if (dt == DType::MXFP4) {
                auto launch_mx4 = [&]<uint32_t MF>() {
                    if (N <= 1024u) {
                        k_gemv_mxfp4_rdna3_1row<MF><<<N, 256u, 0, stream>>>(a_f16, B, C, N, K, alpha, beta, ldc);
                    } else {
                        k_gemv_mxfp4_rdna3<MF, true><<<(N + 7u) / 8u, 128u, 0, stream>>>(a_f16, B, C, N, K, alpha, beta, ldc);
                    }
                };
                if (M == 1u) { launch_mx4.template operator()<1u>(); return true; }
                if (M == 2u) { launch_mx4.template operator()<2u>(); return true; }
                if (M == 3u) { launch_mx4.template operator()<3u>(); return true; }
                if (M == 4u) { launch_mx4.template operator()<4u>(); return true; }
                if (M == 5u) { launch_mx4.template operator()<5u>(); return true; }
                if (M == 6u) { launch_mx4.template operator()<6u>(); return true; }
            } else if (dt == DType::NVFP4_SPLIT) {
                auto launch_nv = [&]<uint32_t MF>() {
                    if (N <= 1024u) {
                        k_gemv_nvfp4_rdna3_1row<MF><<<N, 256u, 0, stream>>>(a_f16, B, C, N, K, alpha, beta);
                    } else if (N >= 32768u) {
                        k_gemv_nvfp4_rdna3<MF, true><<<(N + 7u) / 8u, 128u, 0, stream>>>(a_f16, B, C, N, K, alpha, beta);
                    } else {
                        k_gemv_nvfp4_rdna3<MF, false><<<(N + 7u) / 8u, 256u, 0, stream>>>(a_f16, B, C, N, K, alpha, beta);
                    }
                };
                if (M == 1u) { launch_nv.template operator()<1u>(); return true; }
                if (M == 2u) { launch_nv.template operator()<2u>(); return true; }
                if (M == 3u) { launch_nv.template operator()<3u>(); return true; }
                if (M == 4u) { launch_nv.template operator()<4u>(); return true; }
                if (M == 5u) { launch_nv.template operator()<5u>(); return true; }
                if (M == 6u) { launch_nv.template operator()<6u>(); return true; }
            } else {
                auto launch_mx8 = [&]<uint32_t MF>() {
                    if (N <= 1024u) {
                        k_gemv_mxfp8_rdna3_1row<MF><<<N, 256u, 0, stream>>>(a_f16, B, C, N, K, alpha, beta);
                    } else if (N >= 32768u) {
                        k_gemv_mxfp8_rdna3<MF, true><<<(N + 7u) / 8u, 128u, 0, stream>>>(a_f16, B, C, N, K, alpha, beta);
                    } else {
                        k_gemv_mxfp8_rdna3<MF, false><<<(N + 3u) / 4u, 128u, 0, stream>>>(a_f16, B, C, N, K, alpha, beta);
                    }
                };
                if (M == 1u) { launch_mx8.template operator()<1u>(); return true; }
                if (M == 2u) { launch_mx8.template operator()<2u>(); return true; }
                if (M == 3u) { launch_mx8.template operator()<3u>(); return true; }
                if (M == 4u) { launch_mx8.template operator()<4u>(); return true; }
                if (M == 5u) { launch_mx8.template operator()<5u>(); return true; }
                if (M == 6u) { launch_mx8.template operator()<6u>(); return true; }
            }
        }
#endif
                if (dt == DType::MXFP4 && M == 1u && q8_scratch != nullptr && (K & 31u) == 0u) {
            const uint32_t total_slabs = K >> 5u;
            k_quantize_q8_1<<<(total_slabs + 3u) / 4u, 128u, 0, stream>>>(A, q8_scratch, total_slabs);
            const std::size_t rb_mx = dtype_nbytes(DType::MXFP4, K);
            k_gemv_mxfp4_m1<<<(N + 3u) / 4u, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb_mx, alpha, beta);
            return true;
        }
        const dim3 grd((N + 7u) / 8u, 1u, 1u);
        k_gemm_dense_lowp<<<grd, 256u, 0, stream>>>(A, B, C, M, N, K, code, alpha, beta);
        return true;
    }

    const std::size_t rb = dtype_nbytes(dt, K);
    const dim3 gemv_grd((N + 7u) / 8u, 1u, 1u);
    const dim3 preq_grd((N + 3u) / 4u, 1u, 1u);
    const dim3 mma64_grd((N + 63u) / 64u, (M + 63u) / 64u, 1u);
    const bool allow_mma = (M >= 16u && (K & 31u) == 0u);
    const bool is_q8_fmt = (rad_ty >= RAD_GG_Q4_0 && rad_ty <= RAD_GG_IQ4_XS) ||
                           (rad_ty >= RAD_GG_IQ2_XXS && rad_ty <= RAD_GG_IQ3_XXS);

    // Direct 128-bit float4 M==1 decode GEMV on RDNA3 (0 k_quantize_q8_1 launch!)
    if (M == 1u && mma_kind == GpuMmaKind::Rdna3Wmma) {
        if (rad_ty == RAD_GG_Q4_K && (K & 255u) == 0u) {
            k_gemv_q4_k_m1_f4_2r<<<(N + 7u) / 8u, 128u, 0, stream>>>(A, B, C, N, K, alpha, beta);
            return true;
        }

    }
    // Fast specialized RDNA3 Wave32 Double-Buffered Software-Pipelined FP16 WMMA (Q8_0, Q6_K, Q4_K)!
#if defined(__HIPCC__)
    if (mma_kind == GpuMmaKind::Rdna3Wmma && q8_scratch != nullptr &&
        ((rad_ty == RAD_GG_Q8_0 && (K & 31u) == 0u) ||
         (rad_ty == RAD_GG_Q4_K && (K & 255u) == 0u) ||
         (rad_ty == RAD_GG_Q5_K && (K & 255u) == 0u) ||
         (rad_ty == RAD_GG_Q6_K && (K & 255u) == 0u)) &&
        M >= 8u) {
        auto* a16_u32 = reinterpret_cast<uint32_t*>(q8_scratch);
        if (!skip_a_preq) {
            const uint32_t n4 = (M * K) >> 2u;
            k_f32_to_f16_rdna3<<<(n4 + 255u) / 256u, 256u, 0, stream>>>(A, a16_u32, M * K);
        }
        const auto* a16_v4 = reinterpret_cast<const uint4*>(a16_u32);
        const auto* b_u32  = reinterpret_cast<const uint32_t*>(B);
        const uint32_t wg64 = ((N + 127u) / 128u) * ((M + 63u) / 64u);
        if (M < 32u || wg64 < 24u) {
            const dim3 grd((N + 63u) / 64u, (M + 15u) / 16u, 1u);
            if (rad_ty == RAD_GG_Q8_0) {
                k_rdna3_wmma_16x64_db<RAD_GG_Q8_0><<<grd, 128u, 0, stream>>>(a16_v4, b_u32, C, M, N, K, alpha, beta, ldc);
            } else if (rad_ty == RAD_GG_Q4_K) {
                k_rdna3_wmma_16x64_db<RAD_GG_Q4_K><<<grd, 128u, 0, stream>>>(a16_v4, b_u32, C, M, N, K, alpha, beta, ldc);
            } else if (rad_ty == RAD_GG_Q5_K) {
                k_rdna3_wmma_16x64_db<RAD_GG_Q5_K><<<grd, 128u, 0, stream>>>(a16_v4, b_u32, C, M, N, K, alpha, beta, ldc);
            } else {
                k_rdna3_wmma_16x64_db<RAD_GG_Q6_K><<<grd, 128u, 0, stream>>>(a16_v4, b_u32, C, M, N, K, alpha, beta, ldc);
            }
        } else {
            const dim3 grd((N + 127u) / 128u, (M + 63u) / 64u, 1u);
            if (rad_ty == RAD_GG_Q8_0) {
                k_rdna3_wmma_64x128_db<RAD_GG_Q8_0><<<grd, 128u, 0, stream>>>(a16_v4, b_u32, C, M, N, K, alpha, beta, ldc);
            } else if (rad_ty == RAD_GG_Q4_K) {
                k_rdna3_wmma_64x128_db<RAD_GG_Q4_K><<<grd, 128u, 0, stream>>>(a16_v4, b_u32, C, M, N, K, alpha, beta, ldc);
            } else if (rad_ty == RAD_GG_Q5_K) {
                k_rdna3_wmma_64x128_db<RAD_GG_Q5_K><<<grd, 128u, 0, stream>>>(a16_v4, b_u32, C, M, N, K, alpha, beta, ldc);
            } else {
                k_rdna3_wmma_64x128_db<RAD_GG_Q6_K><<<grd, 128u, 0, stream>>>(a16_v4, b_u32, C, M, N, K, alpha, beta, ldc);
            }
        }
        return true;
    }
#endif
    if (rad_ty == RAD_GG_Q8_0 && mma_kind == GpuMmaKind::Rdna3Wmma && M >= 8u && (K & 63u) == 0u) {
        if (M < 48u) {
            const uint32_t gx = (N + 31u) / 32u;
            const uint32_t gy = (M + 31u) / 32u;
            uint32_t sk = 1u;
#if defined(__HIPCC__)
            if (ldc == 0u && beta == 0.0f && (gx * gy) < 24u && K >= 1024u) {
                const uint32_t max_sk = std::min<uint32_t>(4u, K >> 8);
                sk = std::min<uint32_t>(max_sk, (32u + gx * gy - 1u) / (gx * gy));
                if (sk > 1u) {
                    (void)hipMemsetAsync(C, 0, static_cast<std::size_t>(M) * N * sizeof(float), stream);
                }
            }
#endif
            k_q8_0_rdna3_wmma_32x32<<<dim3(gx, gy, sk), 128u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta);
            return true;
        }
        const uint32_t gy = (M + 63u) / 64u;
        k_q8_0_rdna3_wmma_64x128<<<dim3((N + 127u) / 128u, gy, 1u), 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta, ldc);
        return true;
    }
    if (rad_ty == RAD_GG_Q6_K && mma_kind == GpuMmaKind::Rdna3Wmma && M >= 8u && (K & 255u) == 0u) {
        const uint32_t gx = (N + 63u) / 64u;
        const uint32_t gy = (M + 63u) / 64u;
        k_q6k_rdna3_wmma_64x64<<<dim3(gx, gy, 1u), 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta);
        return true;
    }

    // Fast specialized Blackwell Tensor Core prefill for Q8_0 (K%64==0, M>=8):
    // Prefer native sm_80+ INT8 MMA (m16n8k32.s32.s8.s8.s32: 0 weight dequant, 2x TOPS!),
    // with FP16 WMMA fallback for sm_75 or when q8_scratch is unavailable.
    if (rad_ty == RAD_GG_Q8_0 && mma_kind == GpuMmaKind::CudaWmma && M >= 13u && (K & 63u) == 0u) {
        if (use_int8_mma && q8_scratch != nullptr) {
            const uint32_t total_slabs = M * (K >> 5);
            k_quantize_q8_1<<<(total_slabs + 3u) / 4u, 128u, 0, stream>>>(A, q8_scratch, total_slabs);
            launch_q8_0_int8_mma_preq(stream, q8_scratch, B, C, M, N, K, rb, alpha, beta);
            return true;
        }
        if (M < 48u) {
            const uint32_t gx = (N + 31u) / 32u;
            const uint32_t gy = (M + 31u) / 32u;
            uint32_t sk = 1u;
#if defined(__CUDACC__)
            if (beta == 0.0f && (gx * gy) < 42u && K >= 1024u) {
                const uint32_t max_sk = std::min<uint32_t>(8u, K >> 8);
                sk = std::min<uint32_t>(max_sk, (64u + gx * gy - 1u) / (gx * gy));
                if (sk > 1u) {
                    cudaMemsetAsync(C, 0, static_cast<std::size_t>(M) * N * sizeof(float), stream);
                }
            }
#endif
            const dim3 g32(gx, gy, sk);
            k_q8_0_cuda_wmma_32x32<<<g32, 128u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta);
            return true;
        }
        const uint32_t gx = (N + 63u) / 64u;
        const uint32_t gy = (M + 63u) / 64u;
        uint32_t sk = 1u;
#if defined(__CUDACC__)
        if (beta == 0.0f && (gx * gy) < 42u && K >= 1024u) {
            const uint32_t max_sk = std::min<uint32_t>(8u, K >> 8);
            sk = std::min<uint32_t>(max_sk, (64u + gx * gy - 1u) / (gx * gy));
            if (sk > 1u) {
                cudaMemsetAsync(C, 0, static_cast<std::size_t>(M) * N * sizeof(float), stream);
            }
        }
#endif
        const dim3 g64(gx, gy, sk);
        k_q8_0_cuda_wmma_64x64<<<g64, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta);
        return true;
    }

#if defined(__HIPCC__)
    if (rad_ty == RAD_GG_Q8_0 && M == 1u && !skip_a_preq && !allow_mma &&
        (K & 31u) == 0u && K > 0u && K <= 1152u && N >= 1024u && N < 32768u) {
        k_gemv_q8_0_m1_2r_f32in<<<(N + 7u) / 8u, 128u, 0, stream>>>(A, B, C, N, K, rb, alpha, beta);
        return true;
    }
#endif
    const bool use_preq = (q8_scratch != nullptr && !allow_mma && (K & 31u) == 0u && is_q8_fmt);
    if (use_preq && !skip_a_preq) {
        const uint32_t total_slabs = M * (K >> 5);
        k_quantize_q8_1<<<(total_slabs + 3u) / 4u, 128u, 0, stream>>>(A, q8_scratch, total_slabs);
    }

    // Fast specialized warp-coalesced & WMMA kernels for Q4_K, Q5_K, Q6_K!
    if (rad_ty == RAD_GG_Q4_K && (K & 255u) == 0u) {
        if (M >= 8u && mma_kind == GpuMmaKind::Rdna3Wmma) {
            const uint32_t gx = (N + 63u) / 64u;
            const uint32_t gy = (M + 63u) / 64u;
            uint32_t sk = 1u;
#if defined(__HIPCC__)
            if (ldc == 0u && beta == 0.0f && (gx * gy) < 96u && K >= 1024u) {
                const uint32_t max_sk = std::min<uint32_t>(4u, K >> 8);
                sk = std::min<uint32_t>(max_sk, (96u + gx * gy - 1u) / (gx * gy));
                if (sk > 1u) {
                    (void)hipMemsetAsync(C, 0, static_cast<std::size_t>(M) * N * sizeof(float), stream);
                }
            }
#endif
            if (sk == 1u && N >= 256u && M >= 64u) {
                k_q4k_rdna3_wmma_64x128<<<dim3((N + 127u) / 128u, gy, 1u), 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta, ldc);
                return true;
            }
            k_q4k_rdna3_wmma_64x64<<<dim3(gx, gy, sk), 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta);
            return true;
        }
        if (M >= 8u && mma_kind == GpuMmaKind::CudaWmma) {
            k_q4k_cuda_wmma_prefill<<<mma64_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta);
            return true;
        }
        if (M == 1u && mma_kind == GpuMmaKind::Rdna3Wmma) {
            k_gemv_q4_k_m1_f4_2r<<<(N + 7u) / 8u, 128u, 0, stream>>>(A, B, C, N, K, alpha, beta);
            return true;
        }
        if (use_preq && M == 1u) {
            if (N >= 1024u) {
                k_gemv_q4_k_m1_2r<<<(N + 7u) / 8u, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
            } else {
                k_gemv_q4_k_m1<<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
            }
            return true;
        }
    }
    if (rad_ty == RAD_GG_Q5_K && (K & 255u) == 0u) {
        if (M >= 13u && mma_kind == GpuMmaKind::CudaWmma) {
            k_q5k_cuda_wmma_prefill<<<mma64_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta);
            return true;
        }
        if (use_preq && M == 1u) {
            if (N >= 1024u) {
                k_gemv_q5_k_m1_2r<<<(N + 7u) / 8u, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
            } else {
                k_gemv_q5_k_m1<<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
            }
            return true;
        }
        if (use_preq && M >= 2u && M <= 12u) {
            switch (M) {
                case 2u:  k_gemv_q5_k_mb<2u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 3u:  k_gemv_q5_k_mb<3u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 4u:  k_gemv_q5_k_mb<4u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 5u:  k_gemv_q5_k_mb<5u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 6u:  k_gemv_q5_k_mb<6u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 7u:  k_gemv_q5_k_mb<7u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 8u:  k_gemv_q5_k_mb<8u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 9u:  k_gemv_q5_k_mb<9u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 10u: k_gemv_q5_k_mb<10u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 11u: k_gemv_q5_k_mb<11u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 12u: k_gemv_q5_k_mb<12u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                default: break;
            }
        }
    }
    if (rad_ty == RAD_GG_Q6_K && (K & 255u) == 0u && use_preq) {
        if (M == 1u) {
            if (N >= 1024u) {
                k_gemv_q6_k_m1_2r<<<(N + 7u) / 8u, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
            } else {
                k_gemv_q6_k_m1<<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
            }
            return true;
        }
        if (M >= 2u && M <= 12u) {
            switch (M) {
                case 2u:  k_gemv_q6_k_mb<2u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 3u:  k_gemv_q6_k_mb<3u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 4u:  k_gemv_q6_k_mb<4u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 5u:  k_gemv_q6_k_mb<5u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 6u:  k_gemv_q6_k_mb<6u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 7u:  k_gemv_q6_k_mb<7u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 8u:  k_gemv_q6_k_mb<8u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 9u:  k_gemv_q6_k_mb<9u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 10u: k_gemv_q6_k_mb<10u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 11u: k_gemv_q6_k_mb<11u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 12u: k_gemv_q6_k_mb<12u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                default: break;
            }
        }
    }
    if (rad_ty == RAD_GG_Q4_0 && (K & 31u) == 0u && use_preq && M >= 1u && M <= 12u) {
        switch (M) {
            case 1u:  k_gemv_q4_0_mb<1u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
            case 2u:  k_gemv_q4_0_mb<2u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
            case 3u:  k_gemv_q4_0_mb<3u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
            case 4u:  k_gemv_q4_0_mb<4u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
            case 5u:  k_gemv_q4_0_mb<5u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
            case 6u:  k_gemv_q4_0_mb<6u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
            case 7u:  k_gemv_q4_0_mb<7u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
            case 8u:  k_gemv_q4_0_mb<8u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
            case 9u:  k_gemv_q4_0_mb<9u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
            case 10u: k_gemv_q4_0_mb<10u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
            case 11u: k_gemv_q4_0_mb<11u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
            case 12u: k_gemv_q4_0_mb<12u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
            default: break;
        }
    }
    if (rad_ty == RAD_GG_Q8_0 && (K & 31u) == 0u && use_preq) {
        if (M == 1u) {
            if (N <= 1024u) {
                k_gemv_q8_0_m1_2w<<<(N + 1u) / 2u, 64u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
            }
#if defined(__HIPCC__)
            else if (N >= 32768u) {
                k_gemv_q8_0_m1_2r<true><<<(N + 7u) / 8u, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
            }
            else if (N >= 1024u) {
                k_gemv_q8_0_m1_2r<false><<<(N + 7u) / 8u, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
            }
#endif
            else {
                k_gemv_q8_0_m1<<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
            }
            return true;
        }
        if (M >= 2u && M <= 12u) {
#if defined(__HIPCC__)
            if (M >= 2u && M <= 6u) {
                auto launch_q8_fast = [&]<uint32_t MF>() {
                    if (N <= 1024u && K == 3072u) {
                        k_gemv_q8_0_msmall_1row_3w<MF><<<N, 96u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
                    } else if (N <= 1024u && K >= 1024u) {
                        k_gemv_q8_0_msmall_1row<MF><<<N, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
                    } else if (N <= 3072u && K >= 2048u) {
                        k_gemv_q8_0_msmall_sk2<MF><<<(N + 1u) / 2u, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
                    } else {
                        k_gemv_q8_0_msmall_fast<MF, false><<<(N + 3u) / 4u, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
                    }
                };
                if (M == 2u) { launch_q8_fast.template operator()<2u>(); return true; }
                if (M == 3u) { launch_q8_fast.template operator()<3u>(); return true; }
                if (M == 4u) { launch_q8_fast.template operator()<4u>(); return true; }
                if (M == 5u) { launch_q8_fast.template operator()<5u>(); return true; }
                if (M == 6u) { launch_q8_fast.template operator()<6u>(); return true; }
            }
#endif

            switch (M) {
                case 2u:  k_gemv_q8_0_mb<2u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 3u:  k_gemv_q8_0_mb<3u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 4u:  k_gemv_q8_0_mb<4u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 5u:  k_gemv_q8_0_mb<5u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 6u:  k_gemv_q8_0_mb<6u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 7u:  k_gemv_q8_0_mb<7u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 8u:  k_gemv_q8_0_mb<8u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 9u:  k_gemv_q8_0_mb<9u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 10u: k_gemv_q8_0_mb<10u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 11u: k_gemv_q8_0_mb<11u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                case 12u: k_gemv_q8_0_mb<12u><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); return true;
                default: break;
            }
        }
    }

#define SI_GG_Q8_CASE(ENUM) \
    case ENUM: \
        if (allow_mma && mma_kind == GpuMmaKind::CudaWmma) \
            k_ggml_cuda_wmma_prefill<ENUM><<<mma64_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta); \
        else if (allow_mma && mma_kind == GpuMmaKind::Rdna3Wmma) \
            k_ggml_rdna3_wmma_prefill<ENUM><<<mma64_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta); \
        else if (allow_mma && mma_kind == GpuMmaKind::Rdna4Wmma) \
            k_ggml_rdna4_wmma_prefill<ENUM><<<mma64_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta); \
        else if (allow_mma && mma_kind == GpuMmaKind::CdnaMfma) \
            k_ggml_cdna_mfma_prefill<ENUM><<<mma64_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta); \
        else if (use_preq && M == 1u) \
            k_ggml_gemv_q8_m1<ENUM><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta); \
        else if (use_preq) \
            k_ggml_gemv_q8_prequant<ENUM><<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, M, N, K, rb, alpha, beta); \
        else \
            k_ggml_gemv_q8<ENUM><<<gemv_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta); \
        return true;

#define SI_GG_IQ_CASE(ENUM) \
    case ENUM: \
        if (allow_mma && mma_kind == GpuMmaKind::CudaWmma) \
            k_ggml_cuda_wmma_prefill<ENUM><<<mma64_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta); \
        else \
            k_ggml_gemv_f32<ENUM><<<gemv_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta); \
        return true;

    switch (rad_ty) {
        SI_GG_Q8_CASE(RAD_GG_Q4_0)
        SI_GG_Q8_CASE(RAD_GG_Q4_1)
        SI_GG_Q8_CASE(RAD_GG_Q5_0)
        SI_GG_Q8_CASE(RAD_GG_Q5_1)
        SI_GG_Q8_CASE(RAD_GG_Q8_0)
        SI_GG_Q8_CASE(RAD_GG_IQ4_NL)
        SI_GG_Q8_CASE(RAD_GG_Q2_K)
        SI_GG_Q8_CASE(RAD_GG_Q3_K)
        SI_GG_Q8_CASE(RAD_GG_Q4_K)
        SI_GG_Q8_CASE(RAD_GG_Q5_K)
        SI_GG_Q8_CASE(RAD_GG_Q6_K)
        SI_GG_Q8_CASE(RAD_GG_IQ4_XS)
        SI_GG_Q8_CASE(RAD_GG_IQ2_XXS)
        SI_GG_Q8_CASE(RAD_GG_IQ2_XS)
        SI_GG_Q8_CASE(RAD_GG_IQ2_S)
        SI_GG_Q8_CASE(RAD_GG_IQ3_XXS)
        SI_GG_IQ_CASE(RAD_GG_IQ3_S)
        SI_GG_IQ_CASE(RAD_GG_IQ1_S)
        SI_GG_IQ_CASE(RAD_GG_IQ1_M)
        default: return false;
    }
#undef SI_GG_Q8_CASE
#undef SI_GG_IQ_CASE
}

template <typename StreamT>
inline bool launch_ggml_q8_0_multi(StreamT stream, const float* A,
                                   const Q8MultiDesc& desc,
                                   uint32_t M, uint32_t K,
                                   RadGgmlQ8_1* q8_scratch) {
    if (!q8_scratch || desc.count == 0u || desc.count > Q8MultiDesc::kMaxOut ||
        M == 0u || M > 12u || K == 0u || (K & 31u) != 0u) {
        return false;
    }
    const uint32_t total_N = desc.prefix[desc.count];
    if (total_N == 0u) return true;
    const uint32_t n_u = K >> 5;
    const uint32_t total_slabs = M * n_u;
    k_quantize_q8_1<<<(total_slabs + 3u) / 4u, 128u, 0, stream>>>(A, q8_scratch, total_slabs);
    const std::size_t rb = static_cast<std::size_t>(n_u) * 34u;
    const uint32_t grd = (total_N + 3u) / 4u;
    switch (M) {
        case 1u:  k_gemv_q8_0_multi_m1<<<grd, 128u, 0, stream>>>(q8_scratch, desc, K, rb); return true;
        case 2u:  k_gemv_q8_0_multi_mb<2u><<<grd, 128u, 0, stream>>>(q8_scratch, desc, K, rb); return true;
        case 3u:  k_gemv_q8_0_multi_mb<3u><<<grd, 128u, 0, stream>>>(q8_scratch, desc, K, rb); return true;
        case 4u:  k_gemv_q8_0_multi_mb<4u><<<grd, 128u, 0, stream>>>(q8_scratch, desc, K, rb); return true;
        case 5u:  k_gemv_q8_0_multi_mb<5u><<<grd, 128u, 0, stream>>>(q8_scratch, desc, K, rb); return true;
        case 6u:  k_gemv_q8_0_multi_mb<6u><<<grd, 128u, 0, stream>>>(q8_scratch, desc, K, rb); return true;
        case 7u:  k_gemv_q8_0_multi_mb<7u><<<grd, 128u, 0, stream>>>(q8_scratch, desc, K, rb); return true;
        case 8u:  k_gemv_q8_0_multi_mb<8u><<<grd, 128u, 0, stream>>>(q8_scratch, desc, K, rb); return true;
        case 9u:  k_gemv_q8_0_multi_mb<9u><<<grd, 128u, 0, stream>>>(q8_scratch, desc, K, rb); return true;
        case 10u: k_gemv_q8_0_multi_mb<10u><<<grd, 128u, 0, stream>>>(q8_scratch, desc, K, rb); return true;
        case 11u: k_gemv_q8_0_multi_mb<11u><<<grd, 128u, 0, stream>>>(q8_scratch, desc, K, rb); return true;
        case 12u: k_gemv_q8_0_multi_mb<12u><<<grd, 128u, 0, stream>>>(q8_scratch, desc, K, rb); return true;
        default:  return false;
    }
}

template <typename StreamT>
inline bool launch_ggml_embedding(DType dt, StreamT stream,
                                  const uint8_t* table, const int32_t* ids, float* out,
                                  uint32_t tokens, uint32_t hidden_dim, uint32_t vocab_size, float scale) {
    const int rad_ty = dtype_to_rad_ggml(dt);
    if (rad_ty < 0) {
        uint32_t code = 0xFFFFFFFFu;
        if (dt == DType::F32) code = 0u;
        else if (dt == DType::F16) code = 1u;
        else if (dt == DType::BF16) code = 2u;
        else if (dt == DType::FP8_E4M3) code = 7u;
        else if (dt == DType::MXFP4) code = 8u;
        else if (dt == DType::NVFP4 && (hidden_dim & 63u) == 0u) code = 9u;
        else if (dt == DType::MXFP8) code = 10u;
        else if (dt == DType::NVFP4_SPLIT) code = 11u;
        else if (dt == DType::I8) code = 12u;
        else return false;
        const uint32_t total = tokens * hidden_dim;
        k_embedding_dense_lowp<<<(total + 255u) / 256u, 256u, 0, stream>>>(
            table, ids, out, tokens, hidden_dim, vocab_size, code, scale);
        return true;
    }

    const std::size_t rb = dtype_nbytes(dt, hidden_dim);
    const uint32_t total_units = tokens * (hidden_dim >> 5);
    const uint32_t grd = (total_units + 255u) / 256u;

#define SI_EMB_CASE(ENUM) \
    case ENUM: \
        k_embedding_ggml<ENUM><<<grd, 256u, 0, stream>>>(table, ids, out, tokens, hidden_dim, vocab_size, rb, scale); \
        return true;

    switch (rad_ty) {
        SI_EMB_CASE(RAD_GG_Q4_0)
        SI_EMB_CASE(RAD_GG_Q4_1)
        SI_EMB_CASE(RAD_GG_Q5_0)
        SI_EMB_CASE(RAD_GG_Q5_1)
        SI_EMB_CASE(RAD_GG_Q8_0)
        SI_EMB_CASE(RAD_GG_IQ4_NL)
        SI_EMB_CASE(RAD_GG_Q2_K)
        SI_EMB_CASE(RAD_GG_Q3_K)
        SI_EMB_CASE(RAD_GG_Q4_K)
        SI_EMB_CASE(RAD_GG_Q5_K)
        SI_EMB_CASE(RAD_GG_Q6_K)
        SI_EMB_CASE(RAD_GG_IQ4_XS)
        SI_EMB_CASE(RAD_GG_IQ2_XXS)
        SI_EMB_CASE(RAD_GG_IQ2_XS)
        SI_EMB_CASE(RAD_GG_IQ2_S)
        SI_EMB_CASE(RAD_GG_IQ3_XXS)
        SI_EMB_CASE(RAD_GG_IQ3_S)
        SI_EMB_CASE(RAD_GG_IQ1_S)
        SI_EMB_CASE(RAD_GG_IQ1_M)
        default: return false;
    }
#undef SI_EMB_CASE
}

} // namespace si::gpu
