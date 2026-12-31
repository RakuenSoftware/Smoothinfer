// Shared portable CUDA + HIP device-side quantization/math helpers used by both
// ggml_gpu_kernels.h (GEMM/dequant kernels) and qwen4_gpu_kernels.h (HC/GDN/MoE kernels).
// Contains ONLY __device__/__forceinline__ and host inline helpers (zero __global__ kernels)
// so separate CUDA translation units can include ggml_gpu_kernels.h and qwen4_gpu_kernels.h
// independently without duplicate-symbol link errors.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__CUDACC__)
#include <mma.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RAD_GG_HD static __device__ __forceinline__
#endif
#include "smoothinfer/ggml_decode.h"
#include "smoothinfer/tensor.h"
#include "gpu_primitives.h"

namespace si::gpu {

enum class GpuMmaKind : uint32_t {
    None      = 0,
    CudaWmma  = 1,
    Rdna3Wmma = 2,
    Rdna4Wmma = 3,
    CdnaMfma  = 4,
};

// Bit-exact branchless FP8 E4M3 -> FP32 across all 256 byte values (0, subnormals, normals):
// Placing (u + (u & 0x80)) << 7 into FP16 yields exact value * 2^(-8) (bias 15 vs 7, mantissa 10 vs 3).
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t v) {
    const uint32_t u = static_cast<uint32_t>(v);
    const uint16_t h_bits = static_cast<uint16_t>((u + (u & 0x80u)) << 7u);
    const __half h = *reinterpret_cast<const __half*>(&h_bits);
    return __half2float(h) * 256.0f;
}

__device__ __forceinline__ uint32_t fp8_e4m3_lo2_to_f16x2_s8(uint32_t w) {
#if defined(__CUDA_ARCH__)
    const uint32_t p = __byte_perm(w, 0u, 0x4140u);
#elif defined(__HIP_DEVICE_COMPILE__)
    const uint32_t p = __builtin_amdgcn_perm(0u, w, 0x0C010C00u);
#else
    const uint32_t p = (w & 0x000000FFu) | ((w & 0x0000FF00u) << 8u);
#endif
    return (p + (p & 0x00800080u)) << 7u;
}

__device__ __forceinline__ uint32_t fp8_e4m3_hi2_to_f16x2_s8(uint32_t w) {
#if defined(__CUDA_ARCH__)
    const uint32_t p = __byte_perm(w, 0u, 0x4342u);
#elif defined(__HIP_DEVICE_COMPILE__)
    const uint32_t p = __builtin_amdgcn_perm(0u, w, 0x0C030C02u);
#else
    const uint32_t p = ((w >> 16u) & 0x000000FFu) | ((w >> 8u) & 0x00FF0000u);
#endif
    return (p + (p & 0x00800080u)) << 7u;
}

__device__ __forceinline__ float fp8_e4m3_dot4_s8(uint32_t w, float4 a, float acc) {
    const uint32_t h0 = fp8_e4m3_lo2_to_f16x2_s8(w);
    const uint32_t h1 = fp8_e4m3_hi2_to_f16x2_s8(w);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    return fmaf(a.w, f1.y, fmaf(a.z, f1.x, fmaf(a.y, f0.y, fmaf(a.x, f0.x, acc))));
}

__device__ __forceinline__ float fp8_e4m3_dot16_s8(uint4 b16, float4 a0, float4 a1, float4 a2, float4 a3, float acc) {
    acc = fp8_e4m3_dot4_s8(b16.x, a0, acc);
    acc = fp8_e4m3_dot4_s8(b16.y, a1, acc);
    acc = fp8_e4m3_dot4_s8(b16.z, a2, acc);
    return fp8_e4m3_dot4_s8(b16.w, a3, acc);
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

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx1200__) || defined(__gfx1201__))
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

// Bit-exact 3-op 2-byte FP8_E4M3 -> FP16x2 scaled by 2^(-8) (uses RDNA3 v_add_lshl_u32, 0/65536 errors!)
__device__ __forceinline__ uint32_t rdna3_fp8_lo2_to_f16x2_s8(uint32_t w) {
    const uint32_t p = __builtin_amdgcn_perm(0u, w, 0x0C010C00u);
    return (p + (p & 0x00800080u)) << 7u;
}
__device__ __forceinline__ uint32_t rdna3_fp8_hi2_to_f16x2_s8(uint32_t w) {
    const uint32_t p = __builtin_amdgcn_perm(0u, w, 0x0C030C02u);
    return (p + (p & 0x00800080u)) << 7u;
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

// Bit-exact v_perm_b32 strided E2M1 (4 bytes in w -> 4 low nibbles dot alo, 4 high nibbles dot ahi), scaled by 2^(-14).
// Reuses p0/p1 across both low & high nibbles: 10 VALU ops per 8 weights (vs 44 ops scalar shift/mask)!
__device__ __forceinline__ void rdna3_mxfp4_u32_dot8_s14(
    uint32_t w, uint32_t alo0, uint32_t alo1, uint32_t ahi0, uint32_t ahi1,
    float& d0, float& d1) {
    const uint32_t p0 = __builtin_amdgcn_perm(0u, w, 0x0C010C00u);
    const uint32_t p1 = __builtin_amdgcn_perm(0u, w, 0x0C030C02u);
    d0 = rdna3_fdot2_u32(((p0 & 0x00070007u) << 9u) | ((p0 & 0x00080008u) << 12u), alo0, d0);
    d1 = rdna3_fdot2_u32(((p1 & 0x00070007u) << 9u) | ((p1 & 0x00080008u) << 12u), alo1, d1);
    d0 = rdna3_fdot2_u32(((p0 & 0x00700070u) << 5u) | ((p0 & 0x00800080u) << 8u),  ahi0, d0);
    d1 = rdna3_fdot2_u32(((p1 & 0x00700070u) << 5u) | ((p1 & 0x00800080u) << 8u),  ahi1, d1);
}

// 32-element GGML BlockMXFP4 (17B) / Split-MXFP4 (16B) dot FP16x2[16] scaled by 2^(-14) via v_perm_b32 + v_dot2_f32_f16!
__device__ __forceinline__ float rdna3_mxfp4_dot32_f16x2_s14_regs(
    uint4 w, uint4 a0, uint4 a1, uint4 a2, uint4 a3) {
    float d0 = 0.0f, d1 = 0.0f;
    rdna3_mxfp4_u32_dot8_s14(w.x, a0.x, a0.y, a2.x, a2.y, d0, d1);
    rdna3_mxfp4_u32_dot8_s14(w.y, a0.z, a0.w, a2.z, a2.w, d0, d1);
    rdna3_mxfp4_u32_dot8_s14(w.z, a1.x, a1.y, a3.x, a3.y, d0, d1);
    rdna3_mxfp4_u32_dot8_s14(w.w, a1.z, a1.w, a3.z, a3.w, d0, d1);
    return d0 + d1;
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
__device__ __forceinline__ uint32_t subwarp8_bcast0(uint32_t v) {
#if defined(__CUDACC__)
    return __shfl_sync(0xFFFFFFFFu, v, 0, 8);
#else
    return __shfl(v, 0, 8);
#endif
}


// Unified 32-lane warp -> 1 RadGgmlQ8_1 block quantizer (1 float per lane, 0 LDS!).
// Set WithSums=false for Q8_0-only consumers (skips s0/s1 half-warp sum shuffles).
template <bool WithSums = true>
__device__ __forceinline__ void q8_1_emit_warp32(float v, RadGgmlQ8_1* dst, uint32_t lane) {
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
        dst->q[lane >> 2u] = static_cast<int32_t>(qb | (q1 << 8u) | (q2 << 16u) | (q3 << 24u));
    }
    if constexpr (WithSums) {
        int32_t s_half = qi;
        #pragma unroll
        for (int sh = 8; sh > 0; sh >>= 1) s_half += subwarp32_xor(s_half, sh);
        const int32_t sum1 = subwarp32_xor(s_half, 16);
        if (lane == 0u) {
            dst->d  = d;
            dst->s0 = d * static_cast<float>(s_half);
            dst->s1 = d * static_cast<float>(sum1);
        }
    } else {
        if (lane == 0u) {
            dst->d  = d;
            dst->s0 = 0.0f;
            dst->s1 = 0.0f;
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


__device__ __forceinline__ float si_nvfp4_e4m3_pos_f32(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    // Bit-exact branchless: ((u & 0x7F) << 7) is IEEE-754 FP16 value * 2^-8 for all 0..0x7E (incl. subnormals & 0)!
    const uint16_t hbits = static_cast<uint16_t>((u & 0x7Fu) << 7u);
    union { uint16_t bits; __fp16 h; } cvt{hbits};
    return 256.0f * static_cast<float>(cvt.h);
#else
    const uint32_t v = u & 0x7Fu;
    const uint32_t e = (v >> 3u) & 0x0Fu;
    const uint32_t m = v & 0x07u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23u) | (m << 20u));
#endif
}

__device__ __forceinline__ float si_nvfp4_e2m1_x2_f32(uint32_t nib) {
    const float mag2 = static_cast<float>((0xC8643210u >> ((nib & 7u) << 2u)) & 0xFu);
    return ((nib & 8u) != 0u) ? -mag2 : mag2;
}

__device__ __forceinline__ float si_nvfp4_e2m1_f32(uint32_t nib) {
    return 0.5f * si_nvfp4_e2m1_x2_f32(nib);
}

// Branchless exact unpack of 8 consecutive E2M1 nibbles in a uint32_t word into two packed
// int8x4 words containing 2 * E2M1 in [-12..+12] (hardware v_perm_b32 on AMD / __byte_perm on CUDA).
__device__ __forceinline__ void si_nvfp4_w8_to_i8x4x2(uint32_t w, int32_t& lo_i8x4, int32_t& hi_i8x4) {
    const uint32_t n_lo = (w & 0x000Fu) | ((w & 0x00F0u) << 4u) |
                          ((w & 0x0F00u) << 8u) | ((w & 0xF000u) << 12u);
    const uint32_t w_hi = w >> 16u;
    const uint32_t n_hi = (w_hi & 0x000Fu) | ((w_hi & 0x00F0u) << 4u) |
                          ((w_hi & 0x0F00u) << 8u) | ((w_hi & 0xF000u) << 12u);
#if defined(__CUDACC__)
    lo_i8x4 = mxfp4_nib4_to_i8x4_gpu(n_lo);
    hi_i8x4 = mxfp4_nib4_to_i8x4_gpu(n_hi);
#else
    lo_i8x4 = mxfp4_4nib_to_i8x4(n_lo);
    hi_i8x4 = mxfp4_4nib_to_i8x4(n_hi);
#endif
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
#elif defined(__CUDACC__) && ((defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)))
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

__device__ __forceinline__ uint2 si_nvfp4_ld_u2_nt(const uint2* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using u32x2_nt = unsigned int __attribute__((ext_vector_type(2)));
    const u32x2_nt v = __builtin_nontemporal_load(reinterpret_cast<const u32x2_nt*>(p));
    return make_uint2(v[0], v[1]);
#else
    return *p;
#endif
}

#if SI_HIP_HAS_RDNA3_FDOT2
__device__ __forceinline__ float si_nvfp4_dot16_fdot2_u2(
    uint2 w,
    __fp16 __attribute__((ext_vector_type(2))) xh0,
    __fp16 __attribute__((ext_vector_type(2))) xh1,
    __fp16 __attribute__((ext_vector_type(2))) xh2,
    __fp16 __attribute__((ext_vector_type(2))) xh3,
    __fp16 __attribute__((ext_vector_type(2))) xh4,
    __fp16 __attribute__((ext_vector_type(2))) xh5,
    __fp16 __attribute__((ext_vector_type(2))) xh6,
    __fp16 __attribute__((ext_vector_type(2))) xh7) {
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    auto u2h = [](uint32_t u) -> v2hf { union { uint32_t i; v2hf h; } c; c.i = u; return c.h; };
    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    si_nvfp4_w8_to_h2u32x4(w.x, p0, p1, p2, p3);
    si_nvfp4_w8_to_h2u32x4(w.y, p4, p5, p6, p7);
    float s0 = __builtin_amdgcn_fdot2(xh0, u2h(p0), 0.0f, false);
    float s1 = __builtin_amdgcn_fdot2(xh1, u2h(p1), 0.0f, false);
    s0 = __builtin_amdgcn_fdot2(xh2, u2h(p2), s0, false);
    s1 = __builtin_amdgcn_fdot2(xh3, u2h(p3), s1, false);
    s0 = __builtin_amdgcn_fdot2(xh4, u2h(p4), s0, false);
    s1 = __builtin_amdgcn_fdot2(xh5, u2h(p5), s1, false);
    s0 = __builtin_amdgcn_fdot2(xh6, u2h(p6), s0, false);
    s1 = __builtin_amdgcn_fdot2(xh7, u2h(p7), s1, false);
    return s0 + s1;
}
#endif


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

__device__ __forceinline__ float q8_0_sdot4_half(
    float d0, uint4 w4, int32_t x0, int32_t x1, int32_t x2, int32_t x3, float xd, float acc) {
    int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), x0, 0);
    dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), x1, dp);
    dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), x2, dp);
    dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), x3, dp);
    return fmaf(d0 * xd, static_cast<float>(dp), acc);
}

template <uint32_t M_FIXED>
__device__ __forceinline__ void q8_0_sdot4_accum_m(
    float d0, uint4 w4, const RadGgmlQ8_1* __restrict__ q8_a,
    uint32_t n_u, uint32_t u, uint32_t g0, float (&acc)[M_FIXED]) {
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        const RadGgmlQ8_1& x = q8_a[static_cast<std::size_t>(m) * n_u + u];
        acc[m] = q8_0_sdot4_half(d0, w4, x.q[g0 + 0u], x.q[g0 + 1u], x.q[g0 + 2u], x.q[g0 + 3u], x.d, acc[m]);
    }
}

// Unified NT-load hardware sdot4 Q6_K superblock helpers (split load/eval for sm_90+ early PDL weight prefetch).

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
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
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
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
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


#if defined(__HIPCC__)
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

#endif

#ifndef SI_HIP_HAS_RDNA3_WMMA
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
#define SI_HIP_HAS_RDNA3_WMMA 1
#else
#define SI_HIP_HAS_RDNA3_WMMA 0
#endif
#endif

#ifndef SI_HIP_HAS_RDNA4_WMMA
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define SI_HIP_HAS_RDNA4_WMMA 1
#else
#define SI_HIP_HAS_RDNA4_WMMA 0
#endif
#endif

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

} // namespace si::gpu
