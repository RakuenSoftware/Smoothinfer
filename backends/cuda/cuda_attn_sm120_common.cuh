#pragma once
#include <cstddef>
#include <cuda_fp16.h>
#include <cstdint>

namespace si::gpu {
namespace {

__device__ __forceinline__ float sm120_f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float fa2_rcp_approx(float x) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return 1.0f / x;
#endif
}

__device__ __forceinline__ float fa2_exp2_approx(float x) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float sm120_fp8_e4m3_pos_to_f32(uint32_t b) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    const uint16_t e4 = static_cast<uint16_t>(min(b & 0x7Fu, 0x7Eu));
    uint32_t h2 = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e4));
    return __half2float(*reinterpret_cast<const __half*>(&h2));
#else
    const uint32_t e = (b >> 3u) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    if (e == 15u && m == 7u) return 448.0f;
    const uint32_t bits = ((e + 120u) << 23u) | (m << 20u);
    return __uint_as_float(bits);
#endif
}

__device__ __forceinline__ float sm120_fp8_e4m3_signed_to_f32(uint32_t u) {
    const float v = sm120_fp8_e4m3_pos_to_f32(u & 0x7Fu);
    return (u & 0x80u) ? -v : v;
}

__device__ __forceinline__ uint32_t sm120_kv_head_words(uint32_t kv_dt, uint32_t hd) {
    if (kv_dt == 10u) return hd >> 1u;
    if (kv_dt == 9u) {
        const uint32_t nblk = (hd + 31u) >> 5u;
        const uint32_t sc_w = ((nblk * 2u) + 3u) >> 2u;
        return sc_w + ((hd + 3u) >> 2u);
    }
    const uint32_t nblk = (hd + 15u) >> 4u;
    const uint32_t sc_w = (nblk + 3u) >> 2u;
    const uint32_t dat_w = (hd + 7u) >> 3u;
    if (kv_dt == 11u || kv_dt == 12u) return 1u + sc_w + 2u * dat_w;
    if (kv_dt == 13u || kv_dt == 14u) return 1u + 2u * sc_w + 2u * dat_w;
    if (kv_dt == 15u || kv_dt == 16u) return 1u + 2u * sc_w + dat_w;
    // KV_DT == 5 (NVFP4): 1 word outer f32 scale + ceil(ceil(hd/16)/4) u32 ue4m3 scales + hd/8 u32 nibbles
    return 1u + sc_w + dat_w;
}

__device__ __forceinline__ void sm120_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}


__device__ __forceinline__ void sm120_mma_m16n8k16_f16(float& d0, float& d1, float& d2, float& d3,
                                                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sm120_mma_m16n8k32_s8(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                       uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

} // namespace

// ============================================================================
// Blackwell SM120/SM121 Native FP4 Tensor Core Hybrid Attention Kernel
//   (OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X — ZERO Historical V Re-Quantization!)
//
// Canonical packed KV preserved bit-for-bit (212 B/head/tok @ HD=128 for Q8_NVFP4):
//   - KV_DT == 9 (Q8_NVFP4): X08 high-precision INT8 QK (IMMA.16832.S8.S8 + optional 15-bit Q)
//                            + FP32 online softmax (Bc=64)
//                            + Native SM120 FP4 Tensor Core PV (OMMA.SF.16864.UE4M3.4X)
//   - KV_DT == 5 (NVFP4/NVFP4): Native SM120 FP4 Tensor Core QK AND PV (100% OMMA.SF.16864!)
//
// Scale-orientation solution for canonical V[t, d] = g_t * s_{t, d>>4} * q_{t, d}:
//   - Raw canonical E2M1 nibbles q_{t, d} are transposed 8x8 in registers (0.44 ops/elem)
//     and fed UNTOUCHED as B to OMMA.SF.16864 with unit sfb = 0x38383838u (1.0 in UE4M3).
//   - Each 16-channel block b = d >> 4 shares the exact per-token scale w_{t,b} = g_t * s_{t,b}
//     across both N-tiles (nt = 2*b, 2*b+1); we fold w_{t,b} into P[q, t] and quantize
//     P_tilde_b[q, 0..63] along the K=64 token contraction axis in 4x16-token micro-blocks:
//       * DUAL_P == false (X09): FP32 outer scale + 4xUE4M3 inner scales -> 1 OMMA / N-tile
//       * DUAL_P == true  (Dual-FP4 residual P = P_hi + P_lo): 2 OMMA / N-tile (~7.5-bit mantissa)
// ============================================================================
__device__ __forceinline__ void fa2_mma_m16n8k64_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ uint32_t fa2_pack8_e2m1(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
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
    (void)f0; (void)f1; (void)f2; (void)f3; (void)f4; (void)f5; (void)f6; (void)f7;
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t fa2_pack8_e2m1_res(float x[8]) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    uint32_t out = 0u;
    uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %6, %5;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %8, %7;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %10, %9;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b2;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %12, %11;\n\t"
        "cvt.rn.f16x2.e2m1x2 %4, b3;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "}"
        : "=r"(out), "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]),
          "f"(x[4]), "f"(x[5]), "f"(x[6]), "f"(x[7]));
    const float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 d2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 d3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    x[0] = fmaf(d0.x, -8.0f, x[0] * 8.0f); x[1] = fmaf(d0.y, -8.0f, x[1] * 8.0f);
    x[2] = fmaf(d1.x, -8.0f, x[2] * 8.0f); x[3] = fmaf(d1.y, -8.0f, x[3] * 8.0f);
    x[4] = fmaf(d2.x, -8.0f, x[4] * 8.0f); x[5] = fmaf(d2.y, -8.0f, x[5] * 8.0f);
    x[6] = fmaf(d3.x, -8.0f, x[6] * 8.0f); x[7] = fmaf(d3.y, -8.0f, x[7] * 8.0f);
    return out;
#else
    (void)x;
    return 0u;
#endif
}

__device__ __forceinline__ void fa2_unpack8_e2m1(uint32_t pk, float out[8]) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    uint32_t h0, h1, h2, h3;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(pk));
    const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    out[0] = v0.x; out[1] = v0.y;
    out[2] = v1.x; out[3] = v1.y;
    out[4] = v2.x; out[5] = v2.y;
    out[6] = v3.x; out[7] = v3.y;
#else
    (void)pk;
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = 0.0f;
#endif
}


__device__ __forceinline__ void fa2_pack2_ue4m3_decode(
    float s_lo, float s_hi,
    uint32_t& b_lo, uint32_t& b_hi,
    float& q_lo, float& q_hi) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    // Branchless ceiling bias: guarantees ue4m3_rn(s_up) >= s across [0, 448] (incl. subnormals),
    // eliminating the 100%-taken warp branch and second cvt.f16x2.e4m3x2!
    const float u_lo = (s_lo > 0.0f) ? fmaf(s_lo, 1.063f, 1.0f / 1024.0f) : 0.0f;
    const float u_hi = (s_hi > 0.0f) ? fmaf(s_hi, 1.063f, 1.0f / 1024.0f) : 0.0f;
    uint16_t e4_pair = 0u;
    uint32_t h2_u = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %3, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, %0;\n\t"
        : "=&h"(e4_pair), "=r"(h2_u)
        : "f"(u_lo), "f"(u_hi));
    b_lo = static_cast<uint32_t>(e4_pair) & 0x7Fu;
    b_hi = (static_cast<uint32_t>(e4_pair) >> 8u) & 0x7Fu;
    const float2 qf = __half22float2(*reinterpret_cast<const __half2*>(&h2_u));
    q_lo = qf.x;
    q_hi = qf.y;
#else
    (void)s_lo; (void)s_hi;
    b_lo = 0u; b_hi = 0u; q_lo = 0.0f; q_hi = 0.0f;
#endif
}

__device__ __forceinline__ void fa2_transpose_8x8_nibbles(const uint32_t r[8], uint32_t c[8]) {
#if defined(__CUDACC__)
    uint32_t lo[4], hi[4];
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t a = r[2u * k];
        const uint32_t b = r[2u * k + 1u];
        lo[k] = (a & 0x0F0F0F0Fu) | ((b & 0x0F0F0F0Fu) << 4u);
        hi[k] = ((a >> 4u) & 0x0F0F0F0Fu) | (b & 0xF0F0F0F0u);
    }
    const uint32_t l0 = __byte_perm(lo[0], lo[1], 0x5140u);
    const uint32_t l1 = __byte_perm(lo[2], lo[3], 0x5140u);
    const uint32_t l2 = __byte_perm(lo[0], lo[1], 0x7362u);
    const uint32_t l3 = __byte_perm(lo[2], lo[3], 0x7362u);
    c[0] = __byte_perm(l0, l1, 0x5410u);
    c[2] = __byte_perm(l0, l1, 0x7632u);
    c[4] = __byte_perm(l2, l3, 0x5410u);
    c[6] = __byte_perm(l2, l3, 0x7632u);

    const uint32_t h0 = __byte_perm(hi[0], hi[1], 0x5140u);
    const uint32_t h1 = __byte_perm(hi[2], hi[3], 0x5140u);
    const uint32_t h2 = __byte_perm(hi[0], hi[1], 0x7362u);
    const uint32_t h3 = __byte_perm(hi[2], hi[3], 0x7362u);
    c[1] = __byte_perm(h0, h1, 0x5410u);
    c[3] = __byte_perm(h0, h1, 0x7632u);
    c[5] = __byte_perm(h2, h3, 0x5410u);
    c[7] = __byte_perm(h2, h3, 0x7632u);
#else
    (void)r;
    for (uint32_t i = 0u; i < 8u; ++i) c[i] = 0u;
#endif
}

// 4x4 butterfly register transpose across 4 lanes tig = 0..3:
//   Input:  lane t holds pair(nt=k, pair_idx=t) for k = 0..3 in (x[k][0], x[k][1])
//   Output: lane t holds all 8 floats of nt=t in out[0..7]
__device__ __forceinline__ void fa2_transpose_p4_lanes(
    const float x0_0, const float x0_1,
    const float x1_0, const float x1_1,
    const float x2_0, const float x2_1,
    const float x3_0, const float x3_1,
    uint32_t tig,
    float out[8]) {
#if defined(__CUDACC__)
    const bool odd = (tig & 1u) != 0u;
    const float s1_a0 = odd ? x0_0 : x1_0;
    const float s1_a1 = odd ? x0_1 : x1_1;
    const float s1_b0 = odd ? x2_0 : x3_0;
    const float s1_b1 = odd ? x2_1 : x3_1;
    const float r1_a0 = __shfl_xor_sync(0xFFFFFFFFu, s1_a0, 1);
    const float r1_a1 = __shfl_xor_sync(0xFFFFFFFFu, s1_a1, 1);
    const float r1_b0 = __shfl_xor_sync(0xFFFFFFFFu, s1_b0, 1);
    const float r1_b1 = __shfl_xor_sync(0xFFFFFFFFu, s1_b1, 1);

    const float a0_0 = odd ? r1_a0 : x0_0;
    const float a0_1 = odd ? r1_a1 : x0_1;
    const float a1_0 = odd ? x1_0  : r1_a0;
    const float a1_1 = odd ? x1_1  : r1_a1;
    const float a2_0 = odd ? r1_b0 : x2_0;
    const float a2_1 = odd ? r1_b1 : x2_1;
    const float a3_0 = odd ? x3_0  : r1_b0;
    const float a3_1 = odd ? x3_1  : r1_b1;

    const bool hi2 = (tig & 2u) != 0u;
    const float s2_a0 = hi2 ? a0_0 : a2_0;
    const float s2_a1 = hi2 ? a0_1 : a2_1;
    const float s2_b0 = hi2 ? a1_0 : a3_0;
    const float s2_b1 = hi2 ? a1_1 : a3_1;
    const float r2_a0 = __shfl_xor_sync(0xFFFFFFFFu, s2_a0, 2);
    const float r2_a1 = __shfl_xor_sync(0xFFFFFFFFu, s2_a1, 2);
    const float r2_b0 = __shfl_xor_sync(0xFFFFFFFFu, s2_b0, 2);
    const float r2_b1 = __shfl_xor_sync(0xFFFFFFFFu, s2_b1, 2);

    out[0] = hi2 ? r2_a0 : a0_0;
    out[1] = hi2 ? r2_a1 : a0_1;
    out[2] = hi2 ? r2_b0 : a1_0;
    out[3] = hi2 ? r2_b1 : a1_1;
    out[4] = hi2 ? a2_0  : r2_a0;
    out[5] = hi2 ? a2_1  : r2_a1;
    out[6] = hi2 ? a3_0  : r2_b0;
    out[7] = hi2 ? a3_1  : r2_b1;
#else
    (void)x0_0; (void)x0_1; (void)x1_0; (void)x1_1;
    (void)x2_0; (void)x2_1; (void)x3_0; (void)x3_1; (void)tig;
    for (int i = 0; i < 8; ++i) out[i] = 0.0f;
#endif
}

template <uint32_t HD, uint32_t KV_DT, bool HI_PREC_Q, int E0M3_MODE = 0>
__host__ __device__ constexpr uint32_t sm120_fp4_d_warps() {
    if constexpr (HD == 64u)        return 1u; // kBr=128, kNTiles=8  (zero spills, 2 CTAs/SM!)
    else if constexpr (HD == 128u)  return (KV_DT == 9u) ? 2u : 1u; // dt=9: kBr=64 (2 CTAs/SM); dt=10/5: kBr=128 (2x Q-rows, zero s_S sync!)
    else if constexpr (HD == 256u)  return 4u; // kBr=32,  kNTiles=8  (eliminates 544B spills, 2 CTAs/SM for dt=5/9!)
    else if constexpr (KV_DT == 10u) return 8u; // HD=512 FP16 K: kBr=16, kNTiles=8 (91.7 KB SMEM <= 99 KB, native OMMA.SF!)
    else                            return 4u; // HD=512 dt=5/9: kBr=32, kNTiles=16 (zero spills, 1 CTA/SM)
}

template <uint32_t HD_V, uint32_t DT_V, bool HQ, int E0M3_MODE = 0>
__host__ __device__ constexpr std::size_t sm120_fa2_dyn_smem() {
    constexpr uint32_t kDWarps  = sm120_fp4_d_warps<HD_V, DT_V, HQ, E0M3_MODE>();
    constexpr uint32_t kBr      = (8u / kDWarps) * 16u;
    constexpr uint32_t kKChunkH = (HD_V == 512u && DT_V == 10u) ? 256u : HD_V;
    constexpr uint32_t kQPlanes = (DT_V == 5u) ? (HQ ? 6u : 1u) : (HQ ? 2u : 1u);
    constexpr std::size_t kQBytes = (DT_V == 10u)
        ? (static_cast<std::size_t>(kQPlanes) * kBr * (HD_V + 8u) * sizeof(half))
        : ((DT_V == 9u)
            ? (static_cast<std::size_t>(kQPlanes) * kBr * (HD_V + 16u))
            : (static_cast<std::size_t>(kQPlanes) * kBr * ((HD_V >> 3u) + 1u) * sizeof(uint32_t)));
    constexpr std::size_t kKBytes = (DT_V == 10u)
        ? (static_cast<std::size_t>(64u) * (kKChunkH + 8u) * sizeof(half))
        : ((DT_V == 9u)
            ? (static_cast<std::size_t>(64u) * (HD_V + 16u))
            : (static_cast<std::size_t>(64u) * ((HD_V >> 3u) + 1u) * sizeof(uint32_t)));
    constexpr bool kAliasKV = (HD_V == 512u) || (HD_V == 256u && DT_V == 10u) || (HD_V == 128u && DT_V == 10u && (E0M3_MODE == 1 || E0M3_MODE == 2));
    constexpr std::size_t kKRegionBytes = (kDWarps > 1u && kKBytes < 16384u) ? std::size_t{16384u} : kKBytes;
    constexpr std::size_t kVtPlanes = ((E0M3_MODE == 1 || E0M3_MODE == 2) && HD_V <= 256u) ? 2u : 1u;
    constexpr std::size_t kVtBytes = kVtPlanes * static_cast<std::size_t>(HD_V) * 9u * sizeof(uint32_t);
    if constexpr (kAliasKV) {
        const std::size_t off = (kQBytes + 15u) & ~std::size_t{15u};
        return off + ((kKRegionBytes > kVtBytes) ? kKRegionBytes : kVtBytes);
    } else {
        constexpr std::size_t kVtOff = (kQBytes + kKRegionBytes + 15u) & ~std::size_t{15u};
        return kVtOff + kVtBytes;
    }
}

__device__ __forceinline__ bool sm120_rht_sign_bit(uint32_t d) {
    static constexpr uint32_t kSigns[16] = {
        0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
        0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu,
        0x9d1c3a5bu, 0x2f48e163u, 0xc7a904d2u, 0x518b6e0fu,
        0xe432d987u, 0x7b6510acu, 0x0c9fa374u, 0xd8534be1u,
    };
    return ((kSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u;
}

__device__ __forceinline__ void sm120_rht32_reg_fwd4(float q[4], uint32_t d0) {
#if defined(__CUDACC__)
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        if (sm120_rht_sign_bit(d0 + e)) q[e] = -q[e];
    }
    {
        float a0 = q[0] + q[1], a1 = q[0] - q[1];
        float a2 = q[2] + q[3], a3 = q[2] - q[3];
        q[0] = a0 + a2; q[1] = a1 + a3; q[2] = a0 - a2; q[3] = a1 - a3;
    }
    #pragma unroll
    for (uint32_t st = 4u; st < 32u; st <<= 1u) {
        const int xm = static_cast<int>(st >> 2u);
        const bool hi = (d0 & st) != 0u;
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, q[e], xm);
            q[e] = hi ? (o - q[e]) : (q[e] + o);
        }
    }
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) q[e] *= 0.17677669529663688f;
#else
    (void)q; (void)d0;
#endif
}

template <uint32_t NTILES, uint32_t ROW_STRIDE = 4u, bool DO_R1 = (ROW_STRIDE == 4u)>
__device__ __forceinline__ void sm120_rht16_mma_epilogue_inv(float o_acc[NTILES][ROW_STRIDE],
                                                             uint32_t d_tile_base, uint32_t tig) {
#if defined(__CUDACC__)
    const bool hi1 = (tig & 1u) != 0u;
    const bool hi2 = (tig & 2u) != 0u;
    auto wht16_pair = [&](uint32_t nt0, uint32_t nt1, uint32_t r_off) {
        float a0 = o_acc[nt0][r_off + 0u], a1 = o_acc[nt0][r_off + 1u];
        float b0 = o_acc[nt1][r_off + 0u], b1 = o_acc[nt1][r_off + 1u];
        float t0 = a0 + a1, t1 = a0 - a1; a0 = t0; a1 = t1;
        float t2 = b0 + b1, t3 = b0 - b1; b0 = t2; b1 = t3;
        float oa0 = __shfl_xor_sync(0xFFFFFFFFu, a0, 1), oa1 = __shfl_xor_sync(0xFFFFFFFFu, a1, 1);
        float ob0 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1), ob1 = __shfl_xor_sync(0xFFFFFFFFu, b1, 1);
        a0 = hi1 ? (oa0 - a0) : (a0 + oa0); a1 = hi1 ? (oa1 - a1) : (a1 + oa1);
        b0 = hi1 ? (ob0 - b0) : (b0 + ob0); b1 = hi1 ? (ob1 - b1) : (b1 + ob1);
        oa0 = __shfl_xor_sync(0xFFFFFFFFu, a0, 2); oa1 = __shfl_xor_sync(0xFFFFFFFFu, a1, 2);
        ob0 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2); ob1 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
        a0 = hi2 ? (oa0 - a0) : (a0 + oa0); a1 = hi2 ? (oa1 - a1) : (a1 + oa1);
        b0 = hi2 ? (ob0 - b0) : (b0 + ob0); b1 = hi2 ? (ob1 - b1) : (b1 + ob1);
        o_acc[nt0][r_off + 0u] = a0 + b0; o_acc[nt1][r_off + 0u] = a0 - b0;
        o_acc[nt0][r_off + 1u] = a1 + b1; o_acc[nt1][r_off + 1u] = a1 - b1;
    };
    #pragma unroll
    for (uint32_t nt = 0u; nt < NTILES; nt += 2u) {
        wht16_pair(nt, nt + 1u, 0u);
        if constexpr (DO_R1) wht16_pair(nt, nt + 1u, 2u);
    }
    #pragma unroll
    for (uint32_t nt = 0u; nt < NTILES; ++nt) {
        const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
        const float s0 = sm120_rht_sign_bit(dc)      ? -0.25f : 0.25f;
        const float s1 = sm120_rht_sign_bit(dc + 1u) ? -0.25f : 0.25f;
        o_acc[nt][0] *= s0; o_acc[nt][1] *= s1;
        if constexpr (DO_R1) { o_acc[nt][2] *= s0; o_acc[nt][3] *= s1; }
    }
#else
    (void)o_acc; (void)d_tile_base; (void)tig;
#endif
}

template <uint32_t HD, uint32_t KV_DT, bool SPLIT_K = false, bool HI_PREC_Q = false, int P_LEVELS = 2, int E0M3_MODE = 0>
__device__ __forceinline__ void
sm120_prefill_body(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                   const uint32_t* __restrict__ V, float* __restrict__ O,
                   uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                   uint32_t n_kv_heads, uint32_t pos_offset,
                   float scale, uint32_t causal, uint32_t sliding_window,
                   float logit_softcap, uint32_t g_pack,
                   uint32_t num_splits, float* __restrict__ PartialO,
                   float* __restrict__ PartialML, const uint32_t* __restrict__ pos_ptr) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    static_assert(KV_DT == 10u || KV_DT == 9u || KV_DT == 5u, "k_attention_prefill_fa2_sm120_fp4 supports KV_DT=10 (F16_NVFP4), 9 (Q8_NVFP4), 5 (NVFP4)");
    constexpr uint32_t kDWarps    = sm120_fp4_d_warps<HD, KV_DT, HI_PREC_Q, E0M3_MODE>();
    constexpr uint32_t kRowWarps  = 8u / kDWarps;
    constexpr uint32_t kBr        = kRowWarps * 16u;        // 128 / 64 / 32 / 32
    constexpr uint32_t kBc        = 64u;
    const uint32_t kGShift        = (g_pack == 16u) ? 4u : ((g_pack == 8u) ? 3u : ((g_pack == 4u) ? 2u : 0u));
    const uint32_t kGMask         = g_pack - 1u;
    const uint32_t kQPerBlk       = kBr >> kGShift;
    constexpr uint32_t kLdmB      = HD + 16u;               // for KV_DT == 9 INT8 Q/K
    constexpr uint32_t kWords     = HD >> 2u;               // uint32s of INT8 per row
    constexpr uint32_t kNBlk32    = HD >> 5u;               // 32-elem K blocks for Q8_0
    constexpr uint32_t kKScW9     = ((kNBlk32 * 2u) + 3u) >> 2u;
    constexpr uint32_t kNBlk16    = HD >> 4u;               // 16-elem NVFP4 blocks
    constexpr uint32_t kVScW      = (kNBlk16 + 3u) >> 2u;   // uint32 scale words per token (1/2/4/8)
    constexpr uint32_t kVDataW    = HD >> 3u;               // uint32 E2M1 words per token (8/16/32/64)
    constexpr uint32_t kFp4LdmW   = kVDataW + 1u;           // bank-conflict padded stride for FP4 Q/K
    constexpr uint32_t kNTiles    = (HD >> 3u) / kDWarps;   // 8 / 8 / 8 / 16 N-tiles per warp!
    constexpr uint32_t kBPerWarp  = kNTiles >> 1u;          // 4 / 4 / 4 / 8 16-channel V blocks per warp

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t warp_r = warp / kDWarps;
    const uint32_t warp_d = warp % kDWarps;
    const uint32_t d_tile_base = warp_d * kNTiles;
    const uint32_t b_base = warp_d * kBPerWarp;
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2u;                      // 0..7
    const uint32_t tig   = lane & 3u;                       // 0..3

    const uint32_t q0     = blockIdx.x * kQPerBlk;
    const uint32_t gqa    = n_heads / n_kv_heads;
    const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa >> kGShift);
    const uint32_t kv_h   = (g_pack == 1u) ? (blockIdx.y / gqa) : (blockIdx.y / g_grps);
    const uint32_t hg     = (g_pack == 1u) ? (blockIdx.y % gqa) : (blockIdx.y % g_grps);
    const uint32_t h_base = kv_h * gqa + ((g_pack == 1u) ? hg : (hg << kGShift));
    if (q0 >= seq_q || kv_h >= n_kv_heads) return;

    const uint32_t m_base_w   = warp_r * 16u;
    const uint32_t r0_w       = m_base_w + grp;
    const uint32_t r1_w       = r0_w + 8u;
    const uint32_t tq0        = q0 + (r0_w >> kGShift);
    const uint32_t tq1        = q0 + (r1_w >> kGShift);
    const uint32_t h0         = h_base + (r0_w & kGMask);
    const uint32_t h1         = h_base + (r1_w & kGMask);
    const uint32_t eff_pos    = pos_ptr ? *pos_ptr : pos_offset;
    const uint32_t eff_seq_kv = pos_ptr ? (eff_pos + seq_q) : seq_kv;
    const uint32_t q_last     = min(seq_q - 1u, q0 + kQPerBlk - 1u);
    const uint32_t wg_max_kv  = causal ? min(eff_seq_kv, eff_pos + q_last + 1u) : eff_seq_kv;
    const uint32_t q0_max     = causal ? min(eff_seq_kv, eff_pos + q0 + 1u) : eff_seq_kv;
    const uint32_t wg_min_kv  = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

    uint32_t loop_min = wg_min_kv;
    uint32_t loop_max = wg_max_kv;
    if constexpr (SPLIT_K) {
        const uint32_t sp = blockIdx.z;
        const uint32_t span = (wg_max_kv > wg_min_kv) ? (wg_max_kv - wg_min_kv) : 0u;
        const uint32_t n_tiles_kv = (span + 63u) >> 6u;
        const uint32_t tiles_per_sp = (n_tiles_kv + num_splits - 1u) / num_splits;
        loop_min = wg_min_kv + (sp * tiles_per_sp) * 64u;
        loop_max = min(wg_max_kv, loop_min + tiles_per_sp * 64u);
        if (loop_min >= loop_max) {
            if (tig == 0u && warp_d == 0u) {
                if (tq0 < seq_q) {
                    const std::size_t slot0 = (static_cast<std::size_t>(tq0) * n_heads + h0) * num_splits + sp;
                    reinterpret_cast<float2*>(PartialML)[slot0] = make_float2(-3.402823466e+38f, 0.0f);
                }
                if (tq1 < seq_q) {
                    const std::size_t slot1 = (static_cast<std::size_t>(tq1) * n_heads + h1) * num_splits + sp;
                    reinterpret_cast<float2*>(PartialML)[slot1] = make_float2(-3.402823466e+38f, 0.0f);
                }
            }
            return;
        }
    }

    constexpr uint32_t kVDtLocal = (E0M3_MODE == 3) ? 15u : ((E0M3_MODE == 1) ? 11u : ((E0M3_MODE == 2) ? 13u : 5u));
    constexpr uint32_t kVDatBase0 = 1u + ((E0M3_MODE == 2 || E0M3_MODE == 3) ? (2u * kVScW) : kVScW);
    constexpr uint32_t kVDatBase1 = kVDatBase0 + kVDataW;
    constexpr bool kKeepVT1 = (E0M3_MODE == 1 || E0M3_MODE == 2) && (HD <= 256u);
    const uint32_t h_words_k = sm120_kv_head_words(KV_DT, HD);
    const uint32_t h_words_v = sm120_kv_head_words(kVDtLocal, HD);

    // Dynamic shared memory layout (zero K/V aliasing @ HD=64/128/256-i8/fp4 -> overlaps K+V loads & 2 CTAs/SM!)
    extern __shared__ __align__(16) uint8_t fa2_fp4_smem[];
    constexpr uint32_t kLdmH    = HD + 8u;
    constexpr uint32_t kKChunkH = (HD == 512u && KV_DT == 10u) ? 256u : HD;
    constexpr uint32_t kLdmKh   = kKChunkH + 8u;
    constexpr uint32_t kQPlanes = (KV_DT == 5u) ? (HI_PREC_Q ? 6u : 1u)
                                : (HI_PREC_Q ? 2u : 1u);
    constexpr std::size_t kQBytes = (KV_DT == 10u)
        ? (static_cast<std::size_t>(kQPlanes) * kBr * kLdmH * sizeof(half))
        : ((KV_DT == 9u)
            ? (static_cast<std::size_t>(kQPlanes) * kBr * kLdmB)
            : (static_cast<std::size_t>(kQPlanes) * kBr * kFp4LdmW * sizeof(uint32_t)));
    constexpr std::size_t kKBytes = (KV_DT == 10u)
        ? (static_cast<std::size_t>(kBc) * kLdmKh * sizeof(half))
        : ((KV_DT == 9u)
            ? (static_cast<std::size_t>(kBc) * kLdmB)
            : (static_cast<std::size_t>(kBc) * kFp4LdmW * sizeof(uint32_t)));
    constexpr bool kAliasKV = (HD == 512u) || (HD == 256u && KV_DT == 10u) || (HD == 128u && KV_DT == 10u && (E0M3_MODE == 1 || E0M3_MODE == 2));
    constexpr std::size_t kKRegionBytes = (kDWarps > 1u && kKBytes < 16384u) ? std::size_t{16384u} : kKBytes;
    constexpr std::size_t kVtOff = kAliasKV
        ? ((kQBytes + 15u) & ~std::size_t{15u})
        : ((kQBytes + kKRegionBytes + 15u) & ~std::size_t{15u});

    half     (*s_Qh)[kLdmH]         = reinterpret_cast<half (*)[kLdmH]>(fa2_fp4_smem);
    half     (*s_Qh_lo)[kLdmH]      = reinterpret_cast<half (*)[kLdmH]>(fa2_fp4_smem + (HI_PREC_Q ? (static_cast<std::size_t>(kBr) * kLdmH * sizeof(half)) : 0u));
    half     (*s_Kh)[kLdmKh]        = reinterpret_cast<half (*)[kLdmKh]>(fa2_fp4_smem + kQBytes);

    int8_t   (*s_Qi8)[kLdmB]        = reinterpret_cast<int8_t (*)[kLdmB]>(fa2_fp4_smem);
    int8_t   (*s_Qi8_lo)[kLdmB]     = reinterpret_cast<int8_t (*)[kLdmB]>(fa2_fp4_smem + (HI_PREC_Q ? (static_cast<std::size_t>(kBr) * kLdmB) : 0u));
    int8_t   (*s_Ki8)[kLdmB]        = reinterpret_cast<int8_t (*)[kLdmB]>(fa2_fp4_smem + kQBytes);

    constexpr std::size_t kQfp4PlaneBytes = static_cast<std::size_t>(kBr) * kFp4LdmW * sizeof(uint32_t);
    uint32_t (*s_Qfp4_0)[kFp4LdmW]  = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(fa2_fp4_smem);
    uint32_t (*s_Qfp4_1)[kFp4LdmW]  = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(fa2_fp4_smem + (HI_PREC_Q ? kQfp4PlaneBytes : 0u));
    uint32_t (*s_Qfp4_2)[kFp4LdmW]  = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(fa2_fp4_smem + (HI_PREC_Q ? 2u * kQfp4PlaneBytes : 0u));
    uint32_t (*s_Qfp4_3)[kFp4LdmW]  = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(fa2_fp4_smem + (HI_PREC_Q ? 3u * kQfp4PlaneBytes : 0u));
    uint32_t (*s_Qfp4_4)[kFp4LdmW]  = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(fa2_fp4_smem + (HI_PREC_Q ? 4u * kQfp4PlaneBytes : 0u));
    uint32_t (*s_Qfp4_5)[kFp4LdmW]  = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(fa2_fp4_smem + (HI_PREC_Q ? 5u * kQfp4PlaneBytes : 0u));
    uint32_t (*s_Kfp4)[kFp4LdmW]    = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(fa2_fp4_smem + kQBytes);

    uint32_t (*s_VT_fp4)[9]         = reinterpret_cast<uint32_t (*)[9]>(fa2_fp4_smem + kVtOff);
    uint32_t (*s_VT1_fp4)[9]        = reinterpret_cast<uint32_t (*)[9]>(fa2_fp4_smem + kVtOff + (kKeepVT1 ? (static_cast<std::size_t>(HD) * 9u * sizeof(uint32_t)) : 0u));

    constexpr uint32_t kKScCols = (KV_DT == 9u) ? kNBlk32 : 1u;
    __shared__ float    s_qsc[kBr];
    __shared__ uint32_t s_Q_sf[(KV_DT == 5u) ? kBr : 1u][(KV_DT == 5u) ? kVScW : 1u];
    __shared__ uint32_t s_K_sf[(KV_DT == 5u) ? kBc : 1u][(KV_DT == 5u) ? kVScW : 1u];
    __shared__ float    s_ksc[kBc][kKScCols];
    __shared__ float    s_vsc[kNBlk16][kBc];
    __shared__ float    s_vsc1[((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) ? kNBlk16 : 1u][((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) ? kBc : 1u];

    // 1. Load Q[kBr][HD] ONCE (native 2-plane FP16 for KV_DT==10u; 15-bit INT8 for 9u; Quad-FP4 for 5u)
    if constexpr (KV_DT == 10u) {
        for (uint32_t r = warp; r < kBr; r += 8u) {
            const uint32_t tq = q0 + (r >> kGShift);
            const uint32_t h  = h_base + (r & kGMask);
            if (lane == 0u) s_qsc[r] = 1.0f;
            if (tq < seq_q) {
                const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    const float4 f4 = *reinterpret_cast<const float4*>(qp + (w << 2u));
                    const half2 h01 = __float22half2_rn(make_float2(f4.x, f4.y));
                    const half2 h23 = __float22half2_rn(make_float2(f4.z, f4.w));
                    *reinterpret_cast<uint2*>(&s_Qh[r][w << 2u]) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23));
                    if constexpr (HI_PREC_Q) {
                        const float2 d01 = __half22float2(h01);
                        const float2 d23 = __half22float2(h23);
                        const half2 l01 = __float22half2_rn(make_float2(f4.x - d01.x, f4.y - d01.y));
                        const half2 l23 = __float22half2_rn(make_float2(f4.z - d23.x, f4.w - d23.y));
                        *reinterpret_cast<uint2*>(&s_Qh_lo[r][w << 2u]) = make_uint2(
                            *reinterpret_cast<const uint32_t*>(&l01),
                            *reinterpret_cast<const uint32_t*>(&l23));
                    }
                }
            } else {
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    *reinterpret_cast<uint2*>(&s_Qh[r][w << 2u]) = make_uint2(0u, 0u);
                    if constexpr (HI_PREC_Q) {
                        *reinterpret_cast<uint2*>(&s_Qh_lo[r][w << 2u]) = make_uint2(0u, 0u);
                    }
                }
            }
        }
    } else if constexpr (KV_DT == 9u) {
        for (uint32_t r = warp; r < kBr; r += 8u) {
            const uint32_t tq = q0 + (r >> kGShift);
            const uint32_t h  = h_base + (r & kGMask);
            if (tq < seq_q) {
                const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
                float amax = 0.0f;
                if constexpr (kWords >= 32u) {
                    float q_tmp[HD >> 5u];
                    #pragma unroll
                    for (uint32_t b = 0u; b < (kWords >> 5u); ++b) {
                        const uint32_t d_base = (b * 32u + lane) << 2u;
                        const float4 f4 = *reinterpret_cast<const float4*>(qp + d_base);
                        q_tmp[b * 4u + 0u] = f4.x; q_tmp[b * 4u + 1u] = f4.y;
                        q_tmp[b * 4u + 2u] = f4.z; q_tmp[b * 4u + 3u] = f4.w;
                        if constexpr (E0M3_MODE == 3) {
                            sm120_rht32_reg_fwd4(&q_tmp[b * 4u], d_base);
                        }
                        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(q_tmp[b * 4u + 0u]), fabsf(q_tmp[b * 4u + 1u])),
                                                 fmaxf(fabsf(q_tmp[b * 4u + 2u]), fabsf(q_tmp[b * 4u + 3u]))));
                    }
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                    const float q_sc = amax * (1.0f / 127.0f);
                    const float inv  = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
                    if (lane == 0u) s_qsc[r] = q_sc;
                    #pragma unroll
                    for (uint32_t b = 0u; b < (kWords >> 5u); ++b) {
                        const uint32_t w = b * 32u + lane;
                        uint32_t pk = 0u, pk_lo = 0u;
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const float qs = q_tmp[b * 4u + j] * inv;
                            const int qi = max(-127, min(127, __float2int_rn(qs)));
                            pk |= (static_cast<uint32_t>(qi) & 0xFFu) << (j * 8u);
                            if constexpr (HI_PREC_Q) {
                                const int qlo = max(-127, min(127, __float2int_rn((qs - static_cast<float>(qi)) * 128.0f)));
                                pk_lo |= (static_cast<uint32_t>(qlo) & 0xFFu) << (j * 8u);
                            }
                        }
                        *reinterpret_cast<uint32_t*>(&s_Qi8[r][w << 2u]) = pk;
                        if constexpr (HI_PREC_Q) {
                            *reinterpret_cast<uint32_t*>(&s_Qi8_lo[r][w << 2u]) = pk_lo;
                        }
                    }
                } else {
                    float4 f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (lane < kWords) {
                        f4 = *reinterpret_cast<const float4*>(qp + (lane << 2u));
                    }
                    if constexpr (E0M3_MODE == 3) {
                        float q4[4] = {f4.x, f4.y, f4.z, f4.w};
                        sm120_rht32_reg_fwd4(q4, lane << 2u);
                        f4 = make_float4(q4[0], q4[1], q4[2], q4[3]);
                    }
                    if (lane < kWords) {
                        amax = fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f4.z), fabsf(f4.w)));
                    }
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                    const float q_sc = amax * (1.0f / 127.0f);
                    const float inv  = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
                    if (lane == 0u) s_qsc[r] = q_sc;
                    if (lane < kWords) {
                        const float s0 = f4.x * inv, s1 = f4.y * inv, s2 = f4.z * inv, s3 = f4.w * inv;
                        const int q0i = max(-127, min(127, __float2int_rn(s0)));
                        const int q1i = max(-127, min(127, __float2int_rn(s1)));
                        const int q2i = max(-127, min(127, __float2int_rn(s2)));
                        const int q3i = max(-127, min(127, __float2int_rn(s3)));
                        *reinterpret_cast<uint32_t*>(&s_Qi8[r][lane << 2u]) =
                            (static_cast<uint32_t>(q0i) & 0xFFu) |
                            ((static_cast<uint32_t>(q1i) & 0xFFu) << 8u) |
                            ((static_cast<uint32_t>(q2i) & 0xFFu) << 16u) |
                            ((static_cast<uint32_t>(q3i) & 0xFFu) << 24u);
                        if constexpr (HI_PREC_Q) {
                            const float r0 = (s0 - static_cast<float>(q0i)) * 128.0f;
                            const float r1 = (s1 - static_cast<float>(q1i)) * 128.0f;
                            const float r2 = (s2 - static_cast<float>(q2i)) * 128.0f;
                            const float r3 = (s3 - static_cast<float>(q3i)) * 128.0f;
                            const int l0i = max(-127, min(127, __float2int_rn(r0)));
                            const int l1i = max(-127, min(127, __float2int_rn(r1)));
                            const int l2i = max(-127, min(127, __float2int_rn(r2)));
                            const int l3i = max(-127, min(127, __float2int_rn(r3)));
                            *reinterpret_cast<uint32_t*>(&s_Qi8_lo[r][lane << 2u]) =
                                (static_cast<uint32_t>(l0i) & 0xFFu) |
                                ((static_cast<uint32_t>(l1i) & 0xFFu) << 8u) |
                                ((static_cast<uint32_t>(l2i) & 0xFFu) << 16u) |
                                ((static_cast<uint32_t>(l3i) & 0xFFu) << 24u);
                        }
                    }
                }
            } else {
                if (lane == 0u) s_qsc[r] = 0.0f;
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    *reinterpret_cast<uint32_t*>(&s_Qi8[r][w << 2u]) = 0u;
                    if constexpr (HI_PREC_Q) {
                        *reinterpret_cast<uint32_t*>(&s_Qi8_lo[r][w << 2u]) = 0u;
                    }
                }
            }
        }
    } else {
        // KV_DT == 5: Native SM120 NVFP4 Q quantization (1 lane per 16-elem block, kNBlk16 <= 32!)
        for (uint32_t r = warp; r < kBr; r += 8u) {
            const uint32_t tq = q0 + (r >> kGShift);
            const uint32_t h  = h_base + (r & kGMask);
            if (tq < seq_q) {
                const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
                float qv[16];
                float bmax = 0.0f;
                if (lane < kNBlk16) {
                    const float4* q4 = reinterpret_cast<const float4*>(qp + (lane << 4u));
                    const float4 a = q4[0], b = q4[1], c = q4[2], d = q4[3];
                    qv[0]=a.x; qv[1]=a.y; qv[2]=a.z; qv[3]=a.w;
                    qv[4]=b.x; qv[5]=b.y; qv[6]=b.z; qv[7]=b.w;
                    qv[8]=c.x; qv[9]=c.y; qv[10]=c.z; qv[11]=c.w;
                    qv[12]=d.x; qv[13]=d.y; qv[14]=d.z; qv[15]=d.w;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(qv[i]));
                }
                float rmax = bmax;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 16));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
                const bool q_nz = (rmax > 1.0e-28f);
                const float q_outer = q_nz ? (rmax * (1.0f / (448.0f * 4.0f))) : 0.0f;
                const float inv_row = q_nz ? (448.0f * fa2_rcp_approx(rmax)) : 0.0f;
                if (lane == 0u) s_qsc[r] = q_outer;

                uint32_t sb = 0u, dummy_b = 0u;
                float sq = 0.0f, dummy_q = 0.0f;
                if (q_nz) fa2_pack2_ue4m3_decode(bmax * inv_row, 0.0f, sb, dummy_b, sq, dummy_q);
                const float qmul = (q_nz && sq > 0.0f) ? (4.0f * inv_row * fa2_rcp_approx(sq)) : 0.0f;
                if (lane < kNBlk16) {
                    float rem[16];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) rem[i] = qv[i] * qmul;
                    const uint32_t p0a = fa2_pack8_e2m1(rem[0],rem[1],rem[2],rem[3],rem[4],rem[5],rem[6],rem[7]);
                    const uint32_t p0b = fa2_pack8_e2m1(rem[8],rem[9],rem[10],rem[11],rem[12],rem[13],rem[14],rem[15]);
                    s_Qfp4_0[r][lane * 2u + 0u] = p0a;
                    s_Qfp4_0[r][lane * 2u + 1u] = p0b;
                    if constexpr (HI_PREC_Q) {
                        float d0[8], d1[8];
                        fa2_unpack8_e2m1(p0a, d0); fa2_unpack8_e2m1(p0b, d1);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            rem[i]     = fmaf(d0[i], -8.0f, rem[i] * 8.0f);
                            rem[i + 8] = fmaf(d1[i], -8.0f, rem[i + 8] * 8.0f);
                        }
                        const uint32_t p1a = fa2_pack8_e2m1(rem[0],rem[1],rem[2],rem[3],rem[4],rem[5],rem[6],rem[7]);
                        const uint32_t p1b = fa2_pack8_e2m1(rem[8],rem[9],rem[10],rem[11],rem[12],rem[13],rem[14],rem[15]);
                        s_Qfp4_1[r][lane * 2u + 0u] = p1a;
                        s_Qfp4_1[r][lane * 2u + 1u] = p1b;
                        fa2_unpack8_e2m1(p1a, d0); fa2_unpack8_e2m1(p1b, d1);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            rem[i]     = fmaf(d0[i], -8.0f, rem[i] * 8.0f);
                            rem[i + 8] = fmaf(d1[i], -8.0f, rem[i + 8] * 8.0f);
                        }
                        const uint32_t p2a = fa2_pack8_e2m1(rem[0],rem[1],rem[2],rem[3],rem[4],rem[5],rem[6],rem[7]);
                        const uint32_t p2b = fa2_pack8_e2m1(rem[8],rem[9],rem[10],rem[11],rem[12],rem[13],rem[14],rem[15]);
                        s_Qfp4_2[r][lane * 2u + 0u] = p2a;
                        s_Qfp4_2[r][lane * 2u + 1u] = p2b;
                        fa2_unpack8_e2m1(p2a, d0); fa2_unpack8_e2m1(p2b, d1);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            rem[i]     = fmaf(d0[i], -8.0f, rem[i] * 8.0f);
                            rem[i + 8] = fmaf(d1[i], -8.0f, rem[i + 8] * 8.0f);
                        }
                        const uint32_t p3a = fa2_pack8_e2m1(rem[0],rem[1],rem[2],rem[3],rem[4],rem[5],rem[6],rem[7]);
                        const uint32_t p3b = fa2_pack8_e2m1(rem[8],rem[9],rem[10],rem[11],rem[12],rem[13],rem[14],rem[15]);
                        s_Qfp4_3[r][lane * 2u + 0u] = p3a;
                        s_Qfp4_3[r][lane * 2u + 1u] = p3b;
                        fa2_unpack8_e2m1(p3a, d0); fa2_unpack8_e2m1(p3b, d1);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            rem[i]     = fmaf(d0[i], -8.0f, rem[i] * 8.0f);
                            rem[i + 8] = fmaf(d1[i], -8.0f, rem[i + 8] * 8.0f);
                        }
                        const uint32_t p4a = fa2_pack8_e2m1(rem[0],rem[1],rem[2],rem[3],rem[4],rem[5],rem[6],rem[7]);
                        const uint32_t p4b = fa2_pack8_e2m1(rem[8],rem[9],rem[10],rem[11],rem[12],rem[13],rem[14],rem[15]);
                        s_Qfp4_4[r][lane * 2u + 0u] = p4a;
                        s_Qfp4_4[r][lane * 2u + 1u] = p4b;
                        fa2_unpack8_e2m1(p4a, d0); fa2_unpack8_e2m1(p4b, d1);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            rem[i]     = fmaf(d0[i], -8.0f, rem[i] * 8.0f);
                            rem[i + 8] = fmaf(d1[i], -8.0f, rem[i + 8] * 8.0f);
                        }
                        s_Qfp4_5[r][lane * 2u + 0u] = fa2_pack8_e2m1(rem[0],rem[1],rem[2],rem[3],rem[4],rem[5],rem[6],rem[7]);
                        s_Qfp4_5[r][lane * 2u + 1u] = fa2_pack8_e2m1(rem[8],rem[9],rem[10],rem[11],rem[12],rem[13],rem[14],rem[15]);
                    }
                }
                const uint32_t s0 = sb;
                const uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, sb, 1);
                const uint32_t s2 = __shfl_xor_sync(0xFFFFFFFFu, sb, 2);
                const uint32_t s3 = __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
                if ((lane & 3u) == 0u && (lane >> 2u) < kVScW) {
                    s_Q_sf[r][lane >> 2u] = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
                }
            } else {
                if (lane == 0u) s_qsc[r] = 0.0f;
                if (lane < kNBlk16) {
                    s_Qfp4_0[r][lane * 2u + 0u] = 0u; s_Qfp4_0[r][lane * 2u + 1u] = 0u;
                    if constexpr (HI_PREC_Q) {
                        s_Qfp4_1[r][lane * 2u + 0u] = 0u; s_Qfp4_1[r][lane * 2u + 1u] = 0u;
                        s_Qfp4_2[r][lane * 2u + 0u] = 0u; s_Qfp4_2[r][lane * 2u + 1u] = 0u;
                        s_Qfp4_3[r][lane * 2u + 0u] = 0u; s_Qfp4_3[r][lane * 2u + 1u] = 0u;
                        s_Qfp4_4[r][lane * 2u + 0u] = 0u; s_Qfp4_4[r][lane * 2u + 1u] = 0u;
                        s_Qfp4_5[r][lane * 2u + 0u] = 0u; s_Qfp4_5[r][lane * 2u + 1u] = 0u;
                    }
                }
                if (lane < kVScW) s_Q_sf[r][lane] = 0u;
            }
        }
    }
    __syncthreads();

    float o_acc[kNTiles][4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    float m0 = -3.402823466e+38f, l0 = 0.0f;
    float m1 = -3.402823466e+38f, l1 = 0.0f;

    const uint32_t max_kv0      = causal ? min(eff_seq_kv, eff_pos + tq0 + 1u) : eff_seq_kv;
    const uint32_t max_kv1      = causal ? min(eff_seq_kv, eff_pos + tq1 + 1u) : eff_seq_kv;
    const uint32_t min_kv0      = (sliding_window > 0u && max_kv0 > sliding_window) ? (max_kv0 - sliding_window) : 0u;
    const uint32_t min_kv1      = (sliding_window > 0u && max_kv1 > sliding_window) ? (max_kv1 - sliding_window) : 0u;
    const bool     use_softcap  = (logit_softcap > 0.0f);
    constexpr float kLog2E      = 1.4426950408889634f;
    const float    scale_eff    = use_softcap ? scale : (scale * kLog2E);
    const float    qsc0_s       = s_qsc[r0_w] * scale_eff;
    const float    qsc1_s       = s_qsc[r1_w] * scale_eff;

    const uint32_t a_ld_row     = m_base_w + (lane & 15u);
    const uint32_t a_ld_col_off = (lane >> 4u) << 4u;
    const uint32_t k_ld_col_off = ((lane >> 3u) & 1u) << 4u;

    // 2. Main KV-tile loop (Bc = 64 tokens per iteration!)
    for (uint32_t t0 = loop_min; t0 < loop_max; t0 += kBc) {
        const uint32_t tile_n = min(kBc, loop_max - t0);

        // 2a. Cooperative load of 64 K & V tokens (each warp handles 8 tokens: kt0 = warp*8 .. warp*8+7)
        {
            const uint32_t kt0 = warp * 8u;
            uint32_t kb[8], vb[8];
            bool ok[8];
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                const uint32_t tk = t0 + kt0 + t;
                ok[t] = (tk < loop_max);
                kb[t] = (tk * n_kv_heads + kv_h) * h_words_k;
                vb[t] = (tk * n_kv_heads + kv_h) * h_words_v;
            }

            // Load K (native FP16 for KV_DT==10u; raw Q8_0 for KV_DT==9u; raw NVFP4 for KV_DT==5u)
            if constexpr (KV_DT == 10u) {
                constexpr uint32_t kKLoadWords = kKChunkH >> 2u;
                for (uint32_t w = lane; w < kKLoadWords; w += 32u) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        *reinterpret_cast<uint2*>(&s_Kh[kt0 + t][w << 2u]) =
                            ok[t] ? __ldg(reinterpret_cast<const uint2*>(K + kb[t]) + w) : make_uint2(0u, 0u);
                    }
                }
            } else if constexpr (KV_DT == 9u) {
                if (lane < kKScW9) {
                    const uint32_t bb = lane << 1u;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        const uint32_t wv = ok[t] ? __ldg(K + kb[t] + lane) : 0u;
                        if (bb < kNBlk32)      s_ksc[kt0 + t][bb]      = sm120_f16_to_f32(static_cast<uint16_t>(wv & 0xFFFFu));
                        if (bb + 1u < kNBlk32) s_ksc[kt0 + t][bb + 1u] = sm120_f16_to_f32(static_cast<uint16_t>(wv >> 16u));
                    }
                }
                if constexpr (HD == 128u) {
                    const uint32_t sub_t = lane >> 4u;
                    const uint32_t w2    = lane & 15u;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const uint32_t t = p * 2u + sub_t;
                        *reinterpret_cast<uint2*>(&s_Ki8[kt0 + t][w2 << 3u]) =
                            ok[t] ? __ldg(reinterpret_cast<const uint2*>(K + kb[t] + kKScW9) + w2) : make_uint2(0u, 0u);
                    }
                } else if constexpr (HD == 256u) {
                    const uint32_t sub_t = lane >> 4u;
                    const uint32_t w4    = lane & 15u;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const uint32_t t = p * 2u + sub_t;
                        *reinterpret_cast<uint4*>(&s_Ki8[kt0 + t][w4 << 4u]) =
                            ok[t] ? __ldg(reinterpret_cast<const uint4*>(K + kb[t] + kKScW9) + w4) : make_uint4(0u, 0u, 0u, 0u);
                    }
                } else if constexpr (HD == 512u) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        *reinterpret_cast<uint4*>(&s_Ki8[kt0 + t][lane << 4u]) =
                            ok[t] ? __ldg(reinterpret_cast<const uint4*>(K + kb[t] + kKScW9) + lane) : make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    for (uint32_t w = lane; w < kWords; w += 32u) {
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            *reinterpret_cast<uint32_t*>(&s_Ki8[kt0 + t][w << 2u]) =
                                ok[t] ? __ldg(K + kb[t] + kKScW9 + w) : 0u;
                        }
                    }
                }
            } else {
                // KV_DT == 5: direct raw canonical NVFP4 K load (ZERO unpack!)
                if (lane < 8u) {
                    const uint32_t tk_l = t0 + kt0 + lane; s_ksc[kt0 + lane][0u] = (tk_l < loop_max) ? __uint_as_float(__ldg(K + (tk_l * n_kv_heads + kv_h) * h_words_k)) : 0.0f;
                }
                if (lane < kVScW) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        s_K_sf[kt0 + t][lane] = ok[t] ? __ldg(K + kb[t] + 1u + lane) : 0u;
                    }
                }
                for (uint32_t dw = lane; dw < kVDataW; dw += 32u) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        s_Kfp4[kt0 + t][dw] = ok[t] ? __ldg(K + kb[t] + 1u + kVScW + dw) : 0u;
                    }
                }
            }

            // Load V scales s_vsc[b][kt0 + t] = g_t * ue4m3(s_{t,b}) in parallel across all 32 lanes (2 scales/cvt!)
            if constexpr (kNBlk16 == 8u) {
                // HD=128: 8 tokens x 4 scale-pairs = 32 lanes -> 1 lane per (token, pair)!
                const uint32_t t  = lane >> 2u;
                const uint32_t bp = lane & 3u;
                const uint32_t b0 = bp << 1u;
                const uint32_t tk = t0 + kt0 + t;
                if (tk < loop_max) {
                    const uint32_t vbt = (tk * n_kv_heads + kv_h) * h_words_v;
                    const float gt = __uint_as_float(__ldg(V + vbt));
                    const uint32_t sw = __ldg(V + vbt + 1u + (bp >> 1u));
                    const uint32_t pair_u = (sw >> ((bp & 1u) * 16u)) & 0x7F7Fu;
                    const uint16_t e4_pair = static_cast<uint16_t>(
                        min(pair_u & 0x7Fu, 0x7Eu) | (min((pair_u >> 8u) & 0x7Fu, 0x7Eu) << 8u));
                    uint32_t h2 = 0u;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e4_pair));
                    const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                    s_vsc[b0][kt0 + t]      = gt * sf2.x;
                    s_vsc[b0 + 1u][kt0 + t] = gt * sf2.y;
                    if constexpr ((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) {
                        const uint32_t sw1 = __ldg(V + vbt + 1u + kVScW + (bp >> 1u));
                        const uint32_t p1_u = (sw1 >> ((bp & 1u) * 16u)) & ((E0M3_MODE == 3) ? 0xFFFFu : 0x7F7Fu);
                        const uint16_t e4_1 = static_cast<uint16_t>(
                            ((p1_u & 0x80u) | min(p1_u & 0x7Fu, 0x7Eu)) |
                            ((((p1_u >> 8u) & 0x80u) | min((p1_u >> 8u) & 0x7Fu, 0x7Eu)) << 8u));
                        uint32_t h2_1 = 0u;
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_1) : "h"(e4_1));
                        const float2 sf2_1 = __half22float2(*reinterpret_cast<const __half2*>(&h2_1));
                        const float gt1 = (E0M3_MODE == 3) ? (gt * 7.0f) : (gt * 0.0625f);
                        s_vsc1[b0][kt0 + t]      = gt1 * sf2_1.x;
                        s_vsc1[b0 + 1u][kt0 + t] = gt1 * sf2_1.y;
                    }
                } else {
                    s_vsc[b0][kt0 + t]      = 0.0f;
                    s_vsc[b0 + 1u][kt0 + t] = 0.0f;
                    if constexpr ((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) {
                        s_vsc1[b0][kt0 + t]      = 0.0f;
                        s_vsc1[b0 + 1u][kt0 + t] = 0.0f;
                    }
                }
            } else if constexpr (kNBlk16 == 4u) {
                // HD=64: 8 tokens x 2 scale-pairs = 16 lanes
                if (lane < 16u) {
                    const uint32_t t  = lane >> 1u;
                    const uint32_t bp = lane & 1u;
                    const uint32_t b0 = bp << 1u;
                    const uint32_t tk = t0 + kt0 + t;
                    if (tk < loop_max) {
                        const uint32_t vbt = (tk * n_kv_heads + kv_h) * h_words_v;
                        const float gt = __uint_as_float(__ldg(V + vbt));
                        const uint32_t sw = __ldg(V + vbt + 1u);
                        const uint32_t pair_u = (sw >> (bp * 16u)) & 0x7F7Fu;
                        const uint16_t e4_pair = static_cast<uint16_t>(
                            min(pair_u & 0x7Fu, 0x7Eu) | (min((pair_u >> 8u) & 0x7Fu, 0x7Eu) << 8u));
                        uint32_t h2 = 0u;
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e4_pair));
                        const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                        s_vsc[b0][kt0 + t]      = gt * sf2.x;
                        s_vsc[b0 + 1u][kt0 + t] = gt * sf2.y;
                        if constexpr ((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) {
                            const uint32_t sw1 = __ldg(V + vbt + 1u + kVScW);
                            const uint32_t p1_u = (sw1 >> (bp * 16u)) & ((E0M3_MODE == 3) ? 0xFFFFu : 0x7F7Fu);
                            const uint16_t e4_1 = static_cast<uint16_t>(
                                ((p1_u & 0x80u) | min(p1_u & 0x7Fu, 0x7Eu)) |
                                ((((p1_u >> 8u) & 0x80u) | min((p1_u >> 8u) & 0x7Fu, 0x7Eu)) << 8u));
                            uint32_t h2_1 = 0u;
                            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_1) : "h"(e4_1));
                            const float2 sf2_1 = __half22float2(*reinterpret_cast<const __half2*>(&h2_1));
                            const float gt1 = (E0M3_MODE == 3) ? (gt * 7.0f) : (gt * 0.0625f);
                            s_vsc1[b0][kt0 + t]      = gt1 * sf2_1.x;
                            s_vsc1[b0 + 1u][kt0 + t] = gt1 * sf2_1.y;
                        }
                    } else {
                        s_vsc[b0][kt0 + t]      = 0.0f;
                        s_vsc[b0 + 1u][kt0 + t] = 0.0f;
                        if constexpr ((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) {
                            s_vsc1[b0][kt0 + t]      = 0.0f;
                            s_vsc1[b0 + 1u][kt0 + t] = 0.0f;
                        }
                    }
                }
            } else {
                if (lane < kNBlk16) {
                    const uint32_t sc_w = lane >> 2u;
                    const uint32_t sc_sh = (lane & 3u) * 8u;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        if (ok[t]) {
                            const float gt = __uint_as_float(__ldg(V + vb[t]));
                            const uint32_t sw = __ldg(V + vb[t] + 1u + sc_w);
                            const uint32_t f8 = (sw >> sc_sh) & 0x7Fu;
                            s_vsc[lane][kt0 + t] = gt * sm120_fp8_e4m3_pos_to_f32(f8);
                            if constexpr ((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) {
                                const uint32_t sw1 = __ldg(V + vb[t] + 1u + kVScW + sc_w);
                                if constexpr (E0M3_MODE == 3) {
                                    s_vsc1[lane][kt0 + t] = (gt * 7.0f) * sm120_fp8_e4m3_signed_to_f32((sw1 >> sc_sh) & 0xFFu);
                                } else {
                                    s_vsc1[lane][kt0 + t] = (gt * 0.0625f) * sm120_fp8_e4m3_pos_to_f32((sw1 >> sc_sh) & 0x7Fu);
                                }
                            }
                        } else {
                            s_vsc[lane][kt0 + t] = 0.0f;
                            if constexpr ((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) s_vsc1[lane][kt0 + t] = 0.0f;
                        }
                    }
                }
            }

            // For non-aliased HD<=256, load V nibbles overlapped with K (zero extra sync!)
            if constexpr (!kAliasKV) {
                if constexpr (kKeepVT1 && kVDataW <= 16u) {
                    if (lane < (2u * kVDataW)) {
                        const bool is_v1 = (lane >= kVDataW);
                        const uint32_t dw = is_v1 ? (lane - kVDataW) : lane;
                        const uint32_t vbase = is_v1 ? kVDatBase1 : kVDatBase0;
                        uint32_t r[8];
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            r[t] = ok[t] ? __ldg(V + vb[t] + vbase + dw) : 0u;
                        }
                        uint32_t c[8];
                        fa2_transpose_8x8_nibbles(r, c);
                        const uint32_t d0 = dw << 3u;
                        uint32_t (*dst_vt)[9] = is_v1 ? s_VT1_fp4 : s_VT_fp4;
                        #pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            dst_vt[d0 + j][warp] = c[j];
                        }
                    }
                } else {
                    for (uint32_t dw_base = 0u; dw_base < kVDataW; dw_base += 32u) {
                        const uint32_t dw = dw_base + lane;
                        if (dw < kVDataW) {
                            uint32_t r[8];
                            #pragma unroll
                            for (uint32_t t = 0u; t < 8u; ++t) {
                                r[t] = ok[t] ? __ldg(V + vb[t] + kVDatBase0 + dw) : 0u;
                            }
                            uint32_t c[8];
                            fa2_transpose_8x8_nibbles(r, c);
                            const uint32_t d0 = dw << 3u;
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                s_VT_fp4[d0 + j][warp] = c[j];
                            }
                            if constexpr (kKeepVT1) {
                                #pragma unroll
                                for (uint32_t t = 0u; t < 8u; ++t) {
                                    r[t] = ok[t] ? __ldg(V + vb[t] + kVDatBase1 + dw) : 0u;
                                }
                                fa2_transpose_8x8_nibbles(r, c);
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    s_VT1_fp4[d0 + j][warp] = c[j];
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        // 3. QK^T -> sf_acc[8][4] (Bc = 64 = 8 N-tiles of 8 tokens)
        float sf_acc[8][4];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            sf_acc[nt][0] = 0.0f; sf_acc[nt][1] = 0.0f;
            sf_acc[nt][2] = 0.0f; sf_acc[nt][3] = 0.0f;
        }

        if constexpr (KV_DT == 10u) {
            // Native FP16 Tensor Core QK (HMMA.16816.F32 — 2-plane 22-bit Q when HI_PREC_Q, zero K scales!)
            constexpr uint32_t kKkStepCntH = (HD >> 4u) / kDWarps;
            const uint32_t a_col_h = (lane >> 4u) << 3u;
            const uint32_t k_col_h = ((lane >> 3u) & 1u) << 3u;
            const uint32_t k_row_p = ((lane >> 4u) << 3u) + (lane & 7u);
            auto mma_h_blk = [&](uint32_t kk_q, uint32_t kk_k) {
                uint32_t a0, a1, a2, a3;
                sm120_ldmatrix_x4(a0, a1, a2, a3, &s_Qh[a_ld_row][kk_q + a_col_h]);
                uint32_t l0_r = 0u, l1_r = 0u, l2_r = 0u, l3_r = 0u;
                if constexpr (HI_PREC_Q) {
                    sm120_ldmatrix_x4(l0_r, l1_r, l2_r, l3_r, &s_Qh_lo[a_ld_row][kk_q + a_col_h]);
                }
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; nt += 2u) {
                    uint32_t b0, b1, b2, b3;
                    sm120_ldmatrix_x4(b0, b1, b2, b3, &s_Kh[nt * 8u + k_row_p][kk_k + k_col_h]);
                    sm120_mma_m16n8k16_f16(sf_acc[nt][0], sf_acc[nt][1], sf_acc[nt][2], sf_acc[nt][3],
                                           a0, a1, a2, a3, b0, b1);
                    if constexpr (HI_PREC_Q) {
                        sm120_mma_m16n8k16_f16(sf_acc[nt][0], sf_acc[nt][1], sf_acc[nt][2], sf_acc[nt][3],
                                               l0_r, l1_r, l2_r, l3_r, b0, b1);
                    }
                    sm120_mma_m16n8k16_f16(sf_acc[nt + 1u][0], sf_acc[nt + 1u][1], sf_acc[nt + 1u][2], sf_acc[nt + 1u][3],
                                           a0, a1, a2, a3, b2, b3);
                    if constexpr (HI_PREC_Q) {
                        sm120_mma_m16n8k16_f16(sf_acc[nt + 1u][0], sf_acc[nt + 1u][1], sf_acc[nt + 1u][2], sf_acc[nt + 1u][3],
                                               l0_r, l1_r, l2_r, l3_r, b2, b3);
                    }
                }
            };
            if constexpr (HD == 512u) {
                if (warp_d < 4u) {
                    const uint32_t kk_beg = warp_d * 64u;
                    #pragma unroll
                    for (uint32_t kks = 0u; kks < 4u; ++kks) mma_h_blk(kk_beg + (kks << 4u), kk_beg + (kks << 4u));
                }
                __syncthreads();
                {
                    const uint32_t kt0 = warp * 8u;
                    for (uint32_t w = lane; w < 64u; w += 32u) {
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            const uint32_t tk = t0 + kt0 + t;
                            const uint32_t kb_t = (tk * n_kv_heads + kv_h) * h_words_k;
                            *reinterpret_cast<uint2*>(&s_Kh[kt0 + t][w << 2u]) =
                                (tk < loop_max) ? __ldg(reinterpret_cast<const uint2*>(K + kb_t) + 64u + w) : make_uint2(0u, 0u);
                        }
                    }
                }
                __syncthreads();
                if (warp_d >= 4u) {
                    const uint32_t kk_local = (warp_d - 4u) * 64u;
                    const uint32_t kk_q     = warp_d * 64u;
                    #pragma unroll
                    for (uint32_t kks = 0u; kks < 4u; ++kks) mma_h_blk(kk_q + (kks << 4u), kk_local + (kks << 4u));
                }
            } else {
                const uint32_t kk_beg = warp_d * (HD / kDWarps);
                #pragma unroll
                for (uint32_t kks = 0u; kks < kKkStepCntH; ++kks) {
                    const uint32_t kk = kk_beg + (kks << 4u);
                    mma_h_blk(kk, kk);
                }
            }
        } else if constexpr (KV_DT == 9u) {
            // X08 high-precision INT8 Tensor Core QK (1:1 per-32 K scale alignment!)
            constexpr uint32_t kKkStepCnt = (HD >> 5u) / kDWarps;
            const uint32_t kk_beg = warp_d * (HD / kDWarps);
            #pragma unroll
            for (uint32_t kks = 0u; kks < kKkStepCnt; ++kks) {
                const uint32_t kk = kk_beg + (kks << 5u);
                uint32_t a0, a1, a2, a3;
                sm120_ldmatrix_x4(a0, a1, a2, a3, &s_Qi8[a_ld_row][kk + a_ld_col_off]);
                uint32_t a0l = 0u, a1l = 0u, a2l = 0u, a3l = 0u;
                if constexpr (HI_PREC_Q) {
                    sm120_ldmatrix_x4(a0l, a1l, a2l, a3l, &s_Qi8_lo[a_ld_row][kk + a_ld_col_off]);
                }
                const uint32_t b32 = kk >> 5u;
                const uint32_t k_row_p = ((lane >> 4u) << 3u) + (lane & 7u);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; nt += 2u) {
                    uint32_t b0, b1, b2, b3;
                    sm120_ldmatrix_x4(b0, b1, b2, b3, &s_Ki8[nt * 8u + k_row_p][kk + k_ld_col_off]);
                    #pragma unroll
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        const uint32_t nti = nt + sub;
                        const uint32_t bx0 = (sub == 0u) ? b0 : b2;
                        const uint32_t bx1 = (sub == 0u) ? b1 : b3;
                        int32_t sb[4] = {0, 0, 0, 0};
                        sm120_mma_m16n8k32_s8(sb[0], sb[1], sb[2], sb[3], a0, a1, a2, a3, bx0, bx1);
                        int32_t sbl[4] = {0, 0, 0, 0};
                        if constexpr (HI_PREC_Q) {
                            sm120_mma_m16n8k32_s8(sbl[0], sbl[1], sbl[2], sbl[3], a0l, a1l, a2l, a3l, bx0, bx1);
                        }
                        const uint32_t c0 = nti * 8u + (tig << 1u);
                        const float ks0 = s_ksc[c0][b32];
                        const float ks1 = s_ksc[c0 + 1u][b32];
                        const float f0 = HI_PREC_Q ? fmaf(static_cast<float>(sbl[0]), 1.0f / 128.0f, static_cast<float>(sb[0])) : static_cast<float>(sb[0]);
                        const float f1 = HI_PREC_Q ? fmaf(static_cast<float>(sbl[1]), 1.0f / 128.0f, static_cast<float>(sb[1])) : static_cast<float>(sb[1]);
                        const float f2 = HI_PREC_Q ? fmaf(static_cast<float>(sbl[2]), 1.0f / 128.0f, static_cast<float>(sb[2])) : static_cast<float>(sb[2]);
                        const float f3 = HI_PREC_Q ? fmaf(static_cast<float>(sbl[3]), 1.0f / 128.0f, static_cast<float>(sb[3])) : static_cast<float>(sb[3]);
                        sf_acc[nti][0] = fmaf(f0, ks0, sf_acc[nti][0]);
                        sf_acc[nti][1] = fmaf(f1, ks1, sf_acc[nti][1]);
                        sf_acc[nti][2] = fmaf(f2, ks0, sf_acc[nti][2]);
                        sf_acc[nti][3] = fmaf(f3, ks1, sf_acc[nti][3]);
                    }
                }
            }
        } else {
            // KV_DT == 5: Native SM120 FP4 Tensor Core QK (OMMA.SF.16864.UE4M3.4X Quad-Q — ZERO unpack!)
            constexpr uint32_t kKbCnt = (HD >> 6u) / kDWarps;
            const uint32_t kb_beg = warp_d * kKbCnt;
            const uint32_t sfa_row = r0_w + ((tig & 1u) << 3u);
            #pragma unroll
            for (uint32_t kbi = 0u; kbi < kKbCnt; ++kbi) {
                const uint32_t kb = kb_beg + kbi;
                const uint32_t kw = kb << 3u;
                const uint32_t sfa = s_Q_sf[sfa_row][kb];
                auto run_q_plane = [&](uint32_t (*s_Qp)[kFp4LdmW], float acc_p[8][4], bool do_scale) {
                    const uint32_t a0 = s_Qp[r0_w][kw + tig], a1 = s_Qp[r1_w][kw + tig];
                    const uint32_t a2 = s_Qp[r0_w][kw + 4u + tig], a3 = s_Qp[r1_w][kw + 4u + tig];
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 8u; ++nt) {
                        const uint32_t kr  = nt * 8u + grp;
                        const uint32_t b0  = s_Kfp4[kr][kw + tig];
                        const uint32_t b1  = s_Kfp4[kr][kw + 4u + tig];
                        const uint32_t sfb = s_K_sf[kr][kb];
                        if (do_scale) {
                            acc_p[nt][0] *= 0.125f; acc_p[nt][1] *= 0.125f;
                            acc_p[nt][2] *= 0.125f; acc_p[nt][3] *= 0.125f;
                        }
                        fa2_mma_m16n8k64_e2m1(acc_p[nt][0], acc_p[nt][1], acc_p[nt][2], acc_p[nt][3],
                                              a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                };
                if constexpr (HI_PREC_Q) {
                    float d_p[8][4];
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 8u; ++nt) { d_p[nt][0]=0; d_p[nt][1]=0; d_p[nt][2]=0; d_p[nt][3]=0; }
                    run_q_plane(s_Qfp4_5, d_p, false);
                    run_q_plane(s_Qfp4_4, d_p, true);
                    run_q_plane(s_Qfp4_3, d_p, true);
                    run_q_plane(s_Qfp4_2, d_p, true);
                    run_q_plane(s_Qfp4_1, d_p, true);
                    run_q_plane(s_Qfp4_0, d_p, true);
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 8u; ++nt) {
                        sf_acc[nt][0] += d_p[nt][0]; sf_acc[nt][1] += d_p[nt][1];
                        sf_acc[nt][2] += d_p[nt][2]; sf_acc[nt][3] += d_p[nt][3];
                    }
                } else {
                    run_q_plane(s_Qfp4_0, sf_acc, false);
                }
            }
            // Fold Q outer scales before optional cross-D-warp reduction
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                sf_acc[nt][0] *= qsc0_s;
                sf_acc[nt][1] *= qsc0_s;
                sf_acc[nt][2] *= qsc1_s;
                sf_acc[nt][3] *= qsc1_s;
            }
        }

        constexpr bool kPInSmem = (kDWarps == 2u && !kAliasKV);
        float p0_lo[kPInSmem ? 1u : 8u], p0_hi[kPInSmem ? 1u : 8u];
        float p1_lo[kPInSmem ? 1u : 8u], p1_hi[kPInSmem ? 1u : 8u];
        float a0_scale = 1.0f, a1_scale = 1.0f;

        if constexpr (kDWarps == 2u) {
            // Symmetric r0/r1 split using plain __syncthreads() + dead s_ksc (2 barriers instead of 3, 2x fewer exp2/shfl, 0 extra SMEM!)
            __syncthreads();
            float (*s_S)[32][32] = reinterpret_cast<float (*)[32][32]>(fa2_fp4_smem + kQBytes);
            float* s_asc_flat = &s_ksc[0][0]; // 64 floats always allocated (dead after QK!) -> 4 row_warps * 2 d_warps * 8 grp = 64 floats!
            if (warp_d == 0u) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    s_S[warp_r][16u + nt * 2u + 0u][lane] = sf_acc[nt][2];
                    s_S[warp_r][16u + nt * 2u + 1u][lane] = sf_acc[nt][3];
                }
            } else {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    s_S[warp_r][nt * 2u + 0u][lane] = sf_acc[nt][0];
                    s_S[warp_r][nt * 2u + 1u][lane] = sf_acc[nt][1];
                }
            }
            __syncthreads();

            float sr[8][2];
            const uint32_t s_off = warp_d * 16u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                sr[nt][0] = ((warp_d == 0u) ? sf_acc[nt][0] : sf_acc[nt][2]) + s_S[warp_r][s_off + nt * 2u + 0u][lane];
                sr[nt][1] = ((warp_d == 0u) ? sf_acc[nt][1] : sf_acc[nt][3]) + s_S[warp_r][s_off + nt * 2u + 1u][lane];
            }

            const bool tile_unmasked =
                (tile_n == kBc) && (q0 + kQPerBlk <= seq_q) && !use_softcap &&
                (!causal || (t0 + kBc <= eff_pos + q0 + 1u)) &&
                (sliding_window == 0u || (eff_pos + q_last + 1u <= sliding_window) ||
                 (t0 >= eff_pos + q_last + 1u - sliding_window));

            const float qsc_own = (warp_d == 0u) ? qsc0_s : qsc1_s;
            const uint32_t tq_own  = (warp_d == 0u) ? tq0 : tq1;
            const uint32_t min_own = (warp_d == 0u) ? min_kv0 : min_kv1;
            const uint32_t max_own = (warp_d == 0u) ? max_kv0 : max_kv1;

            float rmax = -3.402823466e+38f;
            if (tile_unmasked) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    if constexpr (KV_DT == 9u || KV_DT == 10u) {
                        sr[nt][0] *= qsc_own;
                        sr[nt][1] *= qsc_own;
                    } else {
                        const uint32_t c0 = nt * 8u + (tig << 1u);
                        sr[nt][0] *= s_ksc[c0][0u];
                        sr[nt][1] *= s_ksc[c0 + 1u][0u];
                    }
                    rmax = fmaxf(rmax, fmaxf(sr[nt][0], sr[nt][1]));
                }
            } else {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    const uint32_t c0  = nt * 8u + (tig << 1u);
                    const uint32_t c1  = c0 + 1u;
                    const uint32_t tk0 = t0 + c0;
                    const uint32_t tk1 = t0 + c1;
                    const bool act0 = (tq_own < seq_q) && (c0 < tile_n) && (tk0 >= min_own) && (tk0 < max_own);
                    const bool act1 = (tq_own < seq_q) && (c1 < tile_n) && (tk1 >= min_own) && (tk1 < max_own);
                    float v0, v1;
                    if constexpr (KV_DT == 9u || KV_DT == 10u) {
                        v0 = sr[nt][0] * qsc_own;
                        v1 = sr[nt][1] * qsc_own;
                    } else {
                        v0 = sr[nt][0] * s_ksc[c0][0u];
                        v1 = sr[nt][1] * s_ksc[c1][0u];
                    }
                    if (use_softcap) {
                        v0 = logit_softcap * tanhf(v0 / logit_softcap);
                        v1 = logit_softcap * tanhf(v1 / logit_softcap);
                    }
                    sr[nt][0] = act0 ? v0 : -3.402823466e+38f;
                    sr[nt][1] = act1 ? v1 : -3.402823466e+38f;
                    rmax = fmaxf(rmax, fmaxf(sr[nt][0], sr[nt][1]));
                }
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));

            float m_own = (warp_d == 0u) ? m0 : m1;
            float l_own = (warp_d == 0u) ? l0 : l1;
            float a_own = 1.0f;
            {
                float rsum = 0.0f;
                const bool valid = (rmax > -1.0e30f);
                if (valid) {
                    const float m_new = fmaxf(m_own, rmax);
                    a_own = (m_own > -1.0e30f) ? (use_softcap ? expf(m_own - m_new) : fa2_exp2_approx(m_own - m_new)) : 0.0f;
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 8u; ++nt) {
                        const float p0v = (sr[nt][0] > -1.0e30f) ? (use_softcap ? expf(sr[nt][0] - m_new) : fa2_exp2_approx(sr[nt][0] - m_new)) : 0.0f;
                        const float p1v = (sr[nt][1] > -1.0e30f) ? (use_softcap ? expf(sr[nt][1] - m_new) : fa2_exp2_approx(sr[nt][1] - m_new)) : 0.0f;
                        sr[nt][0] = p0v;
                        sr[nt][1] = p1v;
                        rsum += p0v + p1v;
                    }
                    m_own = m_new;
                } else {
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 8u; ++nt) { sr[nt][0] = 0.0f; sr[nt][1] = 0.0f; }
                }
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                if (valid) l_own = l_own * a_own + rsum;
            }
            if (warp_d == 0u) { m0 = m_own; l0 = l_own; } else { m1 = m_own; l1 = l_own; }

            float p_own_lo[8], p_own_hi[8];
            fa2_transpose_p4_lanes(sr[0][0], sr[0][1], sr[1][0], sr[1][1],
                                   sr[2][0], sr[2][1], sr[3][0], sr[3][1], tig, p_own_lo);
            fa2_transpose_p4_lanes(sr[4][0], sr[4][1], sr[5][0], sr[5][1],
                                   sr[6][0], sr[6][1], sr[7][0], sr[7][1], tig, p_own_hi);

            // Sync before writing s_ksc (for KV_DT==5 which reads s_ksc above) and s_S
            if constexpr (KV_DT == 5u) __syncthreads();
            if constexpr (kPInSmem) {
                // Bank-conflict-free XOR-swizzled float4 layout: s_P4[warp_r][lane][slot ^ (lane & 7)]
                // 4x fewer SMEM ops (4 STS.128 & 4 LDS.128 per row instead of 16 STS.32 & 16 LDS.32)!
                float4 (*s_P4)[32][8] = reinterpret_cast<float4 (*)[32][8]>(fa2_fp4_smem + kQBytes);
                const uint32_t swz = lane & 7u;
                const uint32_t b4 = warp_d * 4u;
                s_P4[warp_r][lane][(b4 + 0u) ^ swz] = make_float4(p_own_lo[0], p_own_lo[1], p_own_lo[2], p_own_lo[3]);
                s_P4[warp_r][lane][(b4 + 1u) ^ swz] = make_float4(p_own_lo[4], p_own_lo[5], p_own_lo[6], p_own_lo[7]);
                s_P4[warp_r][lane][(b4 + 2u) ^ swz] = make_float4(p_own_hi[0], p_own_hi[1], p_own_hi[2], p_own_hi[3]);
                s_P4[warp_r][lane][(b4 + 3u) ^ swz] = make_float4(p_own_hi[4], p_own_hi[5], p_own_hi[6], p_own_hi[7]);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_S[warp_r][s_off + i][lane]      = p_own_lo[i];
                    s_S[warp_r][s_off + 8u + i][lane] = p_own_hi[i];
                }
            }
            if (tig == 0u) s_asc_flat[(warp_r * 2u + warp_d) * 8u + grp] = a_own;
            __syncthreads();

            if (warp_d == 0u) {
                a0_scale = a_own;
                a1_scale = s_asc_flat[(warp_r * 2u + 1u) * 8u + grp];
            } else {
                a0_scale = s_asc_flat[(warp_r * 2u + 0u) * 8u + grp];
                a1_scale = a_own;
            }
            if constexpr (!kPInSmem) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    p0_lo[i] = s_S[warp_r][i][lane];
                    p0_hi[i] = s_S[warp_r][8u + i][lane];
                    p1_lo[i] = s_S[warp_r][16u + i][lane];
                    p1_hi[i] = s_S[warp_r][24u + i][lane];
                }
            }
        } else {
            if constexpr (kDWarps > 2u) {
                __syncthreads();
                float (*s_S)[kDWarps][16][32] = reinterpret_cast<float (*)[kDWarps][16][32]>(fa2_fp4_smem + kQBytes);
                #pragma unroll
                for (uint32_t half_p = 0u; half_p < 2u; ++half_p) {
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            s_S[warp_r][warp_d][nt * 4u + j][lane] = sf_acc[half_p * 4u + nt][j];
                        }
                    }
                    __syncthreads();
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const uint32_t idx = nt * 4u + j;
                            float sum = s_S[warp_r][0u][idx][lane];
                            #pragma unroll
                            for (uint32_t d = 1u; d < kDWarps; ++d) {
                                sum += s_S[warp_r][d][idx][lane];
                            }
                            sf_acc[half_p * 4u + nt][j] = sum;
                        }
                    }
                    if (half_p == 0u) __syncthreads();
                }
            }

            const bool tile_unmasked =
                (tile_n == kBc) && (q0 + kQPerBlk <= seq_q) && !use_softcap &&
                (!causal || (t0 + kBc <= eff_pos + q0 + 1u)) &&
                (sliding_window == 0u || (eff_pos + q_last + 1u <= sliding_window) ||
                 (t0 >= eff_pos + q_last + 1u - sliding_window));

            float rmax0 = -3.402823466e+38f;
            float rmax1 = -3.402823466e+38f;
            if (tile_unmasked) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    const uint32_t c0 = nt * 8u + (tig << 1u);
                    if constexpr (KV_DT == 9u || KV_DT == 10u) {
                        sf_acc[nt][0] *= qsc0_s;
                        sf_acc[nt][1] *= qsc0_s;
                        sf_acc[nt][2] *= qsc1_s;
                        sf_acc[nt][3] *= qsc1_s;
                    } else {
                        const float ks0 = s_ksc[c0][0u];
                        const float ks1 = s_ksc[c0 + 1u][0u];
                        sf_acc[nt][0] *= ks0;
                        sf_acc[nt][1] *= ks1;
                        sf_acc[nt][2] *= ks0;
                        sf_acc[nt][3] *= ks1;
                    }
                    rmax0 = fmaxf(rmax0, fmaxf(sf_acc[nt][0], sf_acc[nt][1]));
                    rmax1 = fmaxf(rmax1, fmaxf(sf_acc[nt][2], sf_acc[nt][3]));
                }
            } else {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    const uint32_t c0  = nt * 8u + (tig << 1u);
                    const uint32_t c1  = c0 + 1u;
                    const uint32_t tk0 = t0 + c0;
                    const uint32_t tk1 = t0 + c1;
                    const bool act00 = (tq0 < seq_q) && (c0 < tile_n) && (tk0 >= min_kv0) && (tk0 < max_kv0);
                    const bool act01 = (tq0 < seq_q) && (c1 < tile_n) && (tk1 >= min_kv0) && (tk1 < max_kv0);
                    const bool act10 = (tq1 < seq_q) && (c0 < tile_n) && (tk0 >= min_kv1) && (tk0 < max_kv1);
                    const bool act11 = (tq1 < seq_q) && (c1 < tile_n) && (tk1 >= min_kv1) && (tk1 < max_kv1);
                    float v00, v01, v10, v11;
                    if constexpr (KV_DT == 9u || KV_DT == 10u) {
                        v00 = sf_acc[nt][0] * qsc0_s;
                        v01 = sf_acc[nt][1] * qsc0_s;
                        v10 = sf_acc[nt][2] * qsc1_s;
                        v11 = sf_acc[nt][3] * qsc1_s;
                    } else {
                        const float ks0 = s_ksc[c0][0u];
                        const float ks1 = s_ksc[c1][0u];
                        v00 = sf_acc[nt][0] * ks0;
                        v01 = sf_acc[nt][1] * ks1;
                        v10 = sf_acc[nt][2] * ks0;
                        v11 = sf_acc[nt][3] * ks1;
                    }
                    if (use_softcap) {
                        v00 = logit_softcap * tanhf(v00 / logit_softcap);
                        v01 = logit_softcap * tanhf(v01 / logit_softcap);
                        v10 = logit_softcap * tanhf(v10 / logit_softcap);
                        v11 = logit_softcap * tanhf(v11 / logit_softcap);
                    }
                    sf_acc[nt][0] = act00 ? v00 : -3.402823466e+38f;
                    sf_acc[nt][1] = act01 ? v01 : -3.402823466e+38f;
                    sf_acc[nt][2] = act10 ? v10 : -3.402823466e+38f;
                    sf_acc[nt][3] = act11 ? v11 : -3.402823466e+38f;
                    rmax0 = fmaxf(rmax0, fmaxf(sf_acc[nt][0], sf_acc[nt][1]));
                    rmax1 = fmaxf(rmax1, fmaxf(sf_acc[nt][2], sf_acc[nt][3]));
                }
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

            {
                float rsum = 0.0f;
                const bool valid0 = (rmax0 > -1.0e30f);
                if (valid0) {
                    const float m_new = fmaxf(m0, rmax0);
                    a0_scale = (m0 > -1.0e30f) ? (use_softcap ? expf(m0 - m_new) : fa2_exp2_approx(m0 - m_new)) : 0.0f;
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 8u; ++nt) {
                        const float p0 = (sf_acc[nt][0] > -1.0e30f) ? (use_softcap ? expf(sf_acc[nt][0] - m_new) : fa2_exp2_approx(sf_acc[nt][0] - m_new)) : 0.0f;
                        const float p1 = (sf_acc[nt][1] > -1.0e30f) ? (use_softcap ? expf(sf_acc[nt][1] - m_new) : fa2_exp2_approx(sf_acc[nt][1] - m_new)) : 0.0f;
                        sf_acc[nt][0] = p0;
                        sf_acc[nt][1] = p1;
                        rsum += p0 + p1;
                    }
                    m0 = m_new;
                } else {
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 8u; ++nt) { sf_acc[nt][0] = 0.0f; sf_acc[nt][1] = 0.0f; }
                }
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                if (valid0) l0 = l0 * a0_scale + rsum;
            }
            {
                float rsum = 0.0f;
                const bool valid1 = (rmax1 > -1.0e30f);
                if (valid1) {
                    const float m_new = fmaxf(m1, rmax1);
                    a1_scale = (m1 > -1.0e30f) ? (use_softcap ? expf(m1 - m_new) : fa2_exp2_approx(m1 - m_new)) : 0.0f;
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 8u; ++nt) {
                        const float p0 = (sf_acc[nt][2] > -1.0e30f) ? (use_softcap ? expf(sf_acc[nt][2] - m_new) : fa2_exp2_approx(sf_acc[nt][2] - m_new)) : 0.0f;
                        const float p1 = (sf_acc[nt][3] > -1.0e30f) ? (use_softcap ? expf(sf_acc[nt][3] - m_new) : fa2_exp2_approx(sf_acc[nt][3] - m_new)) : 0.0f;
                        sf_acc[nt][2] = p0;
                        sf_acc[nt][3] = p1;
                        rsum += p0 + p1;
                    }
                    m1 = m_new;
                } else {
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 8u; ++nt) { sf_acc[nt][2] = 0.0f; sf_acc[nt][3] = 0.0f; }
                }
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                if (valid1) l1 = l1 * a1_scale + rsum;
            }

            fa2_transpose_p4_lanes(sf_acc[0][0], sf_acc[0][1], sf_acc[1][0], sf_acc[1][1],
                                   sf_acc[2][0], sf_acc[2][1], sf_acc[3][0], sf_acc[3][1], tig, p0_lo);
            fa2_transpose_p4_lanes(sf_acc[4][0], sf_acc[4][1], sf_acc[5][0], sf_acc[5][1],
                                   sf_acc[6][0], sf_acc[6][1], sf_acc[7][0], sf_acc[7][1], tig, p0_hi);
            fa2_transpose_p4_lanes(sf_acc[0][2], sf_acc[0][3], sf_acc[1][2], sf_acc[1][3],
                                   sf_acc[2][2], sf_acc[2][3], sf_acc[3][2], sf_acc[3][3], tig, p1_lo);
            fa2_transpose_p4_lanes(sf_acc[4][2], sf_acc[4][3], sf_acc[5][2], sf_acc[5][3],
                                   sf_acc[6][2], sf_acc[6][3], sf_acc[7][2], sf_acc[7][3], tig, p1_hi);
        }

        // Rescale o_acc BEFORE PV accumulation (skipped when running max is unchanged)
        if (a0_scale != 1.0f) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                o_acc[nt][0] *= a0_scale;
                o_acc[nt][1] *= a0_scale;
            }
        }
        if (a1_scale != 1.0f) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                o_acc[nt][2] *= a1_scale;
                o_acc[nt][3] *= a1_scale;
            }
        }

        // For aliased HD>=128, s_K is now dead -> load raw canonical V nibbles into s_VT_fp4 (reusing s_K smem!)
        if constexpr (kAliasKV) {
            __syncthreads();
            const uint32_t kt0 = warp * 8u;
            uint32_t vb[8];
            bool ok[8];
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                const uint32_t tk = t0 + kt0 + t;
                ok[t] = (tk < loop_max);
                vb[t] = (tk * n_kv_heads + kv_h) * h_words_v;
            }
            if constexpr (kKeepVT1 && kVDataW <= 16u) {
                if (lane < (2u * kVDataW)) {
                    const bool is_v1 = (lane >= kVDataW);
                    const uint32_t dw = is_v1 ? (lane - kVDataW) : lane;
                    const uint32_t vbase = is_v1 ? kVDatBase1 : kVDatBase0;
                    uint32_t r[8];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        r[t] = ok[t] ? __ldg(V + vb[t] + vbase + dw) : 0u;
                    }
                    uint32_t c[8];
                    fa2_transpose_8x8_nibbles(r, c);
                    const uint32_t d0 = dw << 3u;
                    uint32_t (*dst_vt)[9] = is_v1 ? s_VT1_fp4 : s_VT_fp4;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        dst_vt[d0 + j][warp] = c[j];
                    }
                }
            } else {
                for (uint32_t dw_base = 0u; dw_base < kVDataW; dw_base += 32u) {
                    const uint32_t dw = dw_base + lane;
                    if (dw < kVDataW) {
                        uint32_t r[8];
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            r[t] = ok[t] ? __ldg(V + vb[t] + kVDatBase0 + dw) : 0u;
                        }
                        uint32_t c[8];
                        fa2_transpose_8x8_nibbles(r, c);
                        const uint32_t d0 = dw << 3u;
                        #pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            s_VT_fp4[d0 + j][warp] = c[j];
                        }
                        if constexpr (kKeepVT1) {
                            #pragma unroll
                            for (uint32_t t = 0u; t < 8u; ++t) {
                                r[t] = ok[t] ? __ldg(V + vb[t] + kVDatBase1 + dw) : 0u;
                            }
                            fa2_transpose_8x8_nibbles(r, c);
                            #pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                s_VT1_fp4[d0 + j][warp] = c[j];
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        // 6. Native SM120 FP4 Tensor Core PV (OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X)!
        //    Raw canonical V nibbles (sfb = 1.0 = 0x38383838u); exact per-block V scale folded into P!
        constexpr uint32_t kUnitSfb = 0x38383838u; // 4 x UE4M3(1.0)
        const uint32_t v_lo_off = tig << 3u;
        const uint32_t v_hi_off = 32u + (tig << 3u);

        // Peak-4.0 E2M1 + shared-sfa 8x residual Dual/Triple/Quad-P (P_LEVELS=2/3/4):
        // Guarded row_max > 1e-28f + IEEE __frcp_rn + (pv*v)*qmul prevents subnormal/FLT_MAX Inf*0=NaN!
        auto quant_row_x09 = [&](const float p_lo[8], const float p_hi[8],
                                 const float4& vl0, const float4& vl1,
                                 const float4& vh0, const float4& vh1,
                                 uint32_t& a_lo, uint32_t& a_hi,
                                 uint32_t& a_lo1, uint32_t& a_hi1,
                                 uint32_t& a_lo2, uint32_t& a_hi2,
                                 uint32_t& a_lo3, uint32_t& a_hi3,
                                 uint32_t& sfa_row,
                                 float& outer_sc) {
            float xl[8] = {
                p_lo[0]*vl0.x, p_lo[1]*vl0.y, p_lo[2]*vl0.z, p_lo[3]*vl0.w,
                p_lo[4]*vl1.x, p_lo[5]*vl1.y, p_lo[6]*vl1.z, p_lo[7]*vl1.w
            };
            float xh[8] = {
                p_hi[0]*vh0.x, p_hi[1]*vh0.y, p_hi[2]*vh0.z, p_hi[3]*vh0.w,
                p_hi[4]*vh1.x, p_hi[5]*vh1.y, p_hi[6]*vh1.z, p_hi[7]*vh1.w
            };
            float m_lo = fmaxf(fmaxf(fmaxf(xl[0], xl[1]), fmaxf(xl[2], xl[3])),
                               fmaxf(fmaxf(xl[4], xl[5]), fmaxf(xl[6], xl[7])));
            float m_hi = fmaxf(fmaxf(fmaxf(xh[0], xh[1]), fmaxf(xh[2], xh[3])),
                               fmaxf(fmaxf(xh[4], xh[5]), fmaxf(xh[6], xh[7])));
            m_lo = fmaxf(m_lo, __shfl_xor_sync(0xFFFFFFFFu, m_lo, 1));
            m_hi = fmaxf(m_hi, __shfl_xor_sync(0xFFFFFFFFu, m_hi, 1));
            float row_max = fmaxf(m_lo, m_hi);
            row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));

            const bool nz = (row_max > 1.0e-28f);
            outer_sc = nz ? (row_max * (1.0f / (448.0f * 4.0f))) : 0.0f;
            const float inv_row = nz ? (448.0f * fa2_rcp_approx(row_max)) : 0.0f;
            uint32_t b_lo = 0u, b_hi = 0u;
            float q_lo = 0.0f, q_hi = 0.0f;
            fa2_pack2_ue4m3_decode(m_lo * inv_row, m_hi * inv_row, b_lo, b_hi, q_lo, q_hi);

            const uint32_t sp_me = b_lo | (b_hi << 16u);
            const uint32_t sp_ot = __shfl_xor_sync(0xFFFFFFFFu, sp_me, 2);
            sfa_row = (tig < 2u) ? (sp_me | (sp_ot << 8u)) : (sp_ot | (sp_me << 8u));

            const float qmul_lo = (nz && q_lo > 0.0f) ? (4.0f * inv_row * fa2_rcp_approx(q_lo)) : 0.0f;
            const float qmul_hi = (nz && q_hi > 0.0f) ? (4.0f * inv_row * fa2_rcp_approx(q_hi)) : 0.0f;
            auto quant_half = [&](float x[8], float qmul, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) x[i] *= qmul;
                if constexpr (P_LEVELS == 1) {
                    p0 = fa2_pack8_e2m1(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
                } else if constexpr (P_LEVELS == 2) {
                    p0 = fa2_pack8_e2m1_res(x);
                    p1 = fa2_pack8_e2m1(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
                } else if constexpr (P_LEVELS == 3) {
                    p0 = fa2_pack8_e2m1_res(x);
                    p1 = fa2_pack8_e2m1_res(x);
                    p2 = fa2_pack8_e2m1(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
                } else {
                    p0 = fa2_pack8_e2m1_res(x);
                    p1 = fa2_pack8_e2m1_res(x);
                    p2 = fa2_pack8_e2m1_res(x);
                    p3 = fa2_pack8_e2m1(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
                }
            };
            quant_half(xl, qmul_lo, a_lo, a_lo1, a_lo2, a_lo3);
            quant_half(xh, qmul_hi, a_hi, a_hi1, a_hi2, a_hi3);
        };

        // Direct SMEM-sourced P*vsc quantizer (eliminates rp_lo/rp_hi + vl0..vh1 -> -32 regs/thread, 0 spills!)
        auto quant_row_smem = [&]<int LVLS>(uint32_t p_slot_base, const float* vsc_row,
                                            uint32_t& a_lo, uint32_t& a_hi,
                                            uint32_t& a_lo1, uint32_t& a_hi1,
                                            uint32_t& a_lo2, uint32_t& a_hi2,
                                            uint32_t& a_lo3, uint32_t& a_hi3,
                                            uint32_t& sfa_row, float& outer_sc) {
            const float4 (*s_P4)[32][8] = reinterpret_cast<const float4 (*)[32][8]>(fa2_fp4_smem + kQBytes);
            const uint32_t swz = lane & 7u;
            float xl[8], xh[8];
            {
                const float4 pl0 = s_P4[warp_r][lane][(p_slot_base + 0u) ^ swz];
                const float4 vl0 = *reinterpret_cast<const float4*>(vsc_row + v_lo_off);
                xl[0] = pl0.x * vl0.x; xl[1] = pl0.y * vl0.y; xl[2] = pl0.z * vl0.z; xl[3] = pl0.w * vl0.w;
            }
            {
                const float4 pl1 = s_P4[warp_r][lane][(p_slot_base + 1u) ^ swz];
                const float4 vl1 = *reinterpret_cast<const float4*>(vsc_row + v_lo_off + 4u);
                xl[4] = pl1.x * vl1.x; xl[5] = pl1.y * vl1.y; xl[6] = pl1.z * vl1.z; xl[7] = pl1.w * vl1.w;
            }
            {
                const float4 ph0 = s_P4[warp_r][lane][(p_slot_base + 2u) ^ swz];
                const float4 vh0 = *reinterpret_cast<const float4*>(vsc_row + v_hi_off);
                xh[0] = ph0.x * vh0.x; xh[1] = ph0.y * vh0.y; xh[2] = ph0.z * vh0.z; xh[3] = ph0.w * vh0.w;
            }
            {
                const float4 ph1 = s_P4[warp_r][lane][(p_slot_base + 3u) ^ swz];
                const float4 vh1 = *reinterpret_cast<const float4*>(vsc_row + v_hi_off + 4u);
                xh[4] = ph1.x * vh1.x; xh[5] = ph1.y * vh1.y; xh[6] = ph1.z * vh1.z; xh[7] = ph1.w * vh1.w;
            }
            float m_lo = fmaxf(fmaxf(fmaxf(xl[0], xl[1]), fmaxf(xl[2], xl[3])),
                               fmaxf(fmaxf(xl[4], xl[5]), fmaxf(xl[6], xl[7])));
            float m_hi = fmaxf(fmaxf(fmaxf(xh[0], xh[1]), fmaxf(xh[2], xh[3])),
                               fmaxf(fmaxf(xh[4], xh[5]), fmaxf(xh[6], xh[7])));
            m_lo = fmaxf(m_lo, __shfl_xor_sync(0xFFFFFFFFu, m_lo, 1));
            m_hi = fmaxf(m_hi, __shfl_xor_sync(0xFFFFFFFFu, m_hi, 1));
            float row_max = fmaxf(m_lo, m_hi);
            row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));

            const bool nz = (row_max > 1.0e-28f);
            outer_sc = nz ? (row_max * (1.0f / (448.0f * 4.0f))) : 0.0f;
            const float inv_row = nz ? (448.0f * fa2_rcp_approx(row_max)) : 0.0f;
            uint32_t b_lo = 0u, b_hi = 0u;
            float q_lo = 0.0f, q_hi = 0.0f;
            fa2_pack2_ue4m3_decode(m_lo * inv_row, m_hi * inv_row, b_lo, b_hi, q_lo, q_hi);
            const uint32_t sp_me = b_lo | (b_hi << 16u);
            const uint32_t sp_ot = __shfl_xor_sync(0xFFFFFFFFu, sp_me, 2);
            sfa_row = (tig < 2u) ? (sp_me | (sp_ot << 8u)) : (sp_ot | (sp_me << 8u));
            const float qmul_lo = (nz && q_lo > 0.0f) ? (4.0f * inv_row * fa2_rcp_approx(q_lo)) : 0.0f;
            const float qmul_hi = (nz && q_hi > 0.0f) ? (4.0f * inv_row * fa2_rcp_approx(q_hi)) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { xl[i] *= qmul_lo; xh[i] *= qmul_hi; }
            if constexpr (LVLS == 3) {
                a_lo  = fa2_pack8_e2m1_res(xl);
                a_lo1 = fa2_pack8_e2m1_res(xl);
                a_lo2 = fa2_pack8_e2m1(xl[0], xl[1], xl[2], xl[3], xl[4], xl[5], xl[6], xl[7]);
                a_hi  = fa2_pack8_e2m1_res(xh);
                a_hi1 = fa2_pack8_e2m1_res(xh);
                a_hi2 = fa2_pack8_e2m1(xh[0], xh[1], xh[2], xh[3], xh[4], xh[5], xh[6], xh[7]);
            } else {
                a_lo  = fa2_pack8_e2m1_res(xl);
                a_lo1 = fa2_pack8_e2m1_res(xl);
                a_lo2 = fa2_pack8_e2m1_res(xl);
                a_lo3 = fa2_pack8_e2m1(xl[0], xl[1], xl[2], xl[3], xl[4], xl[5], xl[6], xl[7]);
                a_hi  = fa2_pack8_e2m1_res(xh);
                a_hi1 = fa2_pack8_e2m1_res(xh);
                a_hi2 = fa2_pack8_e2m1_res(xh);
                a_hi3 = fa2_pack8_e2m1(xh[0], xh[1], xh[2], xh[3], xh[4], xh[5], xh[6], xh[7]);
            }
        };

        auto fma_o_pair = [&](uint32_t bi_idx,
                              float r00, float r01, float r02, float r03,
                              float r10, float r11, float r12, float r13,
                              float sc0, float sc1) {
            auto upd = [&]<uint32_t BI>() {
                if constexpr (BI < kBPerWarp) {
                    constexpr uint32_t NT0 = BI * 2u;
                    constexpr uint32_t NT1 = NT0 + 1u;
                    o_acc[NT0][0] = fmaf(r00, sc0, o_acc[NT0][0]);
                    o_acc[NT0][1] = fmaf(r01, sc0, o_acc[NT0][1]);
                    o_acc[NT0][2] = fmaf(r02, sc1, o_acc[NT0][2]);
                    o_acc[NT0][3] = fmaf(r03, sc1, o_acc[NT0][3]);
                    o_acc[NT1][0] = fmaf(r10, sc0, o_acc[NT1][0]);
                    o_acc[NT1][1] = fmaf(r11, sc0, o_acc[NT1][1]);
                    o_acc[NT1][2] = fmaf(r12, sc1, o_acc[NT1][2]);
                    o_acc[NT1][3] = fmaf(r13, sc1, o_acc[NT1][3]);
                }
            };
            switch (bi_idx) {
                case 0u: upd.template operator()<0u>(); break;
                case 1u: upd.template operator()<1u>(); break;
                case 2u: upd.template operator()<2u>(); break;
                case 3u: upd.template operator()<3u>(); break;
                case 4u: upd.template operator()<4u>(); break;
                case 5u: upd.template operator()<5u>(); break;
                case 6u: upd.template operator()<6u>(); break;
                case 7u: upd.template operator()<7u>(); break;
                default: break;
            }
        };

        constexpr int kPvUnroll = (E0M3_MODE >= 1) ? 1 : 8;
        #pragma unroll kPvUnroll
        for (uint32_t bi = 0u; bi < kBPerWarp; ++bi) {
            const uint32_t b_blk = b_base + bi;
            const uint32_t nt0 = bi * 2u;
            const uint32_t nt1 = nt0 + 1u;
            const uint32_t dc0 = (d_tile_base + nt0) * 8u + grp;
            const uint32_t dc1 = (d_tile_base + nt1) * 8u + grp;

            // Plane 0 (and Shared-2P Plane 1 reusing the exact same A-planes & d00..d13 accumulators)
            {
                uint32_t a0, a1, a2, a3, sfa_r0, sfa_r1;
                uint32_t a0l = 0u, a1l = 0u, a2l = 0u, a3l = 0u;
                uint32_t a0t = 0u, a1t = 0u, a2t = 0u, a3t = 0u;
                uint32_t a0q = 0u, a1q = 0u, a2q = 0u, a3q = 0u;
                float out_sc0, out_sc1;

                if constexpr (kPInSmem && P_LEVELS == 4) {
                    quant_row_smem.template operator()<4>(0u,  s_vsc[b_blk], a0, a2, a0l, a2l, a0t, a2t, a0q, a2q, sfa_r0, out_sc0);
                    quant_row_smem.template operator()<4>(4u,  s_vsc[b_blk], a1, a3, a1l, a3l, a1t, a3t, a1q, a3q, sfa_r1, out_sc1);
                } else if constexpr (kPInSmem) {
                    const float4 vl0 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_lo_off]);
                    const float4 vl1 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_lo_off + 4u]);
                    const float4 vh0 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_hi_off]);
                    const float4 vh1 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_hi_off + 4u]);
                    const float4 (*s_P4)[32][8] = reinterpret_cast<const float4 (*)[32][8]>(fa2_fp4_smem + kQBytes);
                    const uint32_t swz = lane & 7u;
                    float rp_lo[8], rp_hi[8];
                    {
                        const float4 q0v = s_P4[warp_r][lane][0u ^ swz], q1v = s_P4[warp_r][lane][1u ^ swz];
                        const float4 q2v = s_P4[warp_r][lane][2u ^ swz], q3v = s_P4[warp_r][lane][3u ^ swz];
                        rp_lo[0]=q0v.x; rp_lo[1]=q0v.y; rp_lo[2]=q0v.z; rp_lo[3]=q0v.w;
                        rp_lo[4]=q1v.x; rp_lo[5]=q1v.y; rp_lo[6]=q1v.z; rp_lo[7]=q1v.w;
                        rp_hi[0]=q2v.x; rp_hi[1]=q2v.y; rp_hi[2]=q2v.z; rp_hi[3]=q2v.w;
                        rp_hi[4]=q3v.x; rp_hi[5]=q3v.y; rp_hi[6]=q3v.z; rp_hi[7]=q3v.w;
                    }
                    quant_row_x09(rp_lo, rp_hi, vl0, vl1, vh0, vh1, a0, a2, a0l, a2l, a0t, a2t, a0q, a2q, sfa_r0, out_sc0);
                    {
                        const float4 q0v = s_P4[warp_r][lane][4u ^ swz], q1v = s_P4[warp_r][lane][5u ^ swz];
                        const float4 q2v = s_P4[warp_r][lane][6u ^ swz], q3v = s_P4[warp_r][lane][7u ^ swz];
                        rp_lo[0]=q0v.x; rp_lo[1]=q0v.y; rp_lo[2]=q0v.z; rp_lo[3]=q0v.w;
                        rp_lo[4]=q1v.x; rp_lo[5]=q1v.y; rp_lo[6]=q1v.z; rp_lo[7]=q1v.w;
                        rp_hi[0]=q2v.x; rp_hi[1]=q2v.y; rp_hi[2]=q2v.z; rp_hi[3]=q2v.w;
                        rp_hi[4]=q3v.x; rp_hi[5]=q3v.y; rp_hi[6]=q3v.z; rp_hi[7]=q3v.w;
                    }
                    quant_row_x09(rp_lo, rp_hi, vl0, vl1, vh0, vh1, a1, a3, a1l, a3l, a1t, a3t, a1q, a3q, sfa_r1, out_sc1);
                } else {
                    const float4 vl0 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_lo_off]);
                    const float4 vl1 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_lo_off + 4u]);
                    const float4 vh0 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_hi_off]);
                    const float4 vh1 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_hi_off + 4u]);
                    quant_row_x09(p0_lo, p0_hi, vl0, vl1, vh0, vh1, a0, a2, a0l, a2l, a0t, a2t, a0q, a2q, sfa_r0, out_sc0);
                    quant_row_x09(p1_lo, p1_hi, vl0, vl1, vh0, vh1, a1, a3, a1l, a3l, a1t, a3t, a1q, a3q, sfa_r1, out_sc1);
                }
                const uint32_t sfa = (tig & 1u) ? sfa_r1 : sfa_r0;

                const uint32_t b00 = s_VT_fp4[dc0][tig];
                const uint32_t b01 = s_VT_fp4[dc0][4u + tig];
                const uint32_t b10 = s_VT_fp4[dc1][tig];
                const uint32_t b11 = s_VT_fp4[dc1][4u + tig];

                // Reverse Horner accumulation: ((((P3*V)*0.125 + P2*V)*0.125 + P1*V)*0.125 + P0*V) with SAME sfa!
                float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
                float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
                if constexpr (P_LEVELS >= 4) {
                    fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0q, a1q, a2q, a3q, b00, b01, sfa, kUnitSfb);
                    fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0q, a1q, a2q, a3q, b10, b11, sfa, kUnitSfb);
                    d00 *= 0.125f; d01 *= 0.125f; d02 *= 0.125f; d03 *= 0.125f;
                    d10 *= 0.125f; d11 *= 0.125f; d12 *= 0.125f; d13 *= 0.125f;
                }
                if constexpr (P_LEVELS >= 3) {
                    fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0t, a1t, a2t, a3t, b00, b01, sfa, kUnitSfb);
                    fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0t, a1t, a2t, a3t, b10, b11, sfa, kUnitSfb);
                    d00 *= 0.125f; d01 *= 0.125f; d02 *= 0.125f; d03 *= 0.125f;
                    d10 *= 0.125f; d11 *= 0.125f; d12 *= 0.125f; d13 *= 0.125f;
                }
                if constexpr (P_LEVELS >= 2) {
                    fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0l, a1l, a2l, a3l, b00, b01, sfa, kUnitSfb);
                    fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0l, a1l, a2l, a3l, b10, b11, sfa, kUnitSfb);
                    d00 *= 0.125f; d01 *= 0.125f; d02 *= 0.125f; d03 *= 0.125f;
                    d10 *= 0.125f; d11 *= 0.125f; d12 *= 0.125f; d13 *= 0.125f;
                }
                fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01, sfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11, sfa, kUnitSfb);

                fma_o_pair(bi, d00, d01, d02, d03, d10, d11, d12, d13, out_sc0, out_sc1);

                if constexpr (E0M3_MODE == 3) {
                    const float4 zl0 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_lo_off]);
                    const float4 zl1 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_lo_off + 4u]);
                    const float4 zh0 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_hi_off]);
                    const float4 zh1 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_hi_off + 4u]);
                    float z0 = 0.0f, z1 = 0.0f;
                    if constexpr (kPInSmem) {
                        const float4 (*s_P4)[32][8] = reinterpret_cast<const float4 (*)[32][8]>(fa2_fp4_smem + kQBytes);
                        const uint32_t swz = lane & 7u;
                        auto dot_p4 = [&](uint32_t p_base) -> float {
                            const float4 pl0 = s_P4[warp_r][lane][(p_base + 0u) ^ swz];
                            const float4 pl1 = s_P4[warp_r][lane][(p_base + 1u) ^ swz];
                            const float4 ph0 = s_P4[warp_r][lane][(p_base + 2u) ^ swz];
                            const float4 ph1 = s_P4[warp_r][lane][(p_base + 3u) ^ swz];
                            float s = fmaf(pl0.x, zl0.x, fmaf(pl0.y, zl0.y, fmaf(pl0.z, zl0.z, pl0.w * zl0.w)));
                            s = fmaf(pl1.x, zl1.x, fmaf(pl1.y, zl1.y, fmaf(pl1.z, zl1.z, fmaf(pl1.w, zl1.w, s))));
                            s = fmaf(ph0.x, zh0.x, fmaf(ph0.y, zh0.y, fmaf(ph0.z, zh0.z, fmaf(ph0.w, zh0.w, s))));
                            s = fmaf(ph1.x, zh1.x, fmaf(ph1.y, zh1.y, fmaf(ph1.z, zh1.z, fmaf(ph1.w, zh1.w, s))));
                            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                            return s;
                        };
                        z0 = dot_p4(0u);
                        z1 = dot_p4(4u);
                    } else {
                        auto dot_reg = [&](const float p_lo[8], const float p_hi[8]) -> float {
                            float s = fmaf(p_lo[0], zl0.x, fmaf(p_lo[1], zl0.y, fmaf(p_lo[2], zl0.z, p_lo[3] * zl0.w)));
                            s = fmaf(p_lo[4], zl1.x, fmaf(p_lo[5], zl1.y, fmaf(p_lo[6], zl1.z, fmaf(p_lo[7], zl1.w, s))));
                            s = fmaf(p_hi[0], zh0.x, fmaf(p_hi[1], zh0.y, fmaf(p_hi[2], zh0.z, fmaf(p_hi[3], zh0.w, s))));
                            s = fmaf(p_hi[4], zh1.x, fmaf(p_hi[5], zh1.y, fmaf(p_hi[6], zh1.z, fmaf(p_hi[7], zh1.w, s))));
                            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                            return s;
                        };
                        z0 = dot_reg(p0_lo, p0_hi);
                        z1 = dot_reg(p1_lo, p1_hi);
                    }
                    fma_o_pair(bi, z0, z0, z1, z1, z0, z0, z1, z1, 1.0f, 1.0f);
                }

                if constexpr (kKeepVT1 && E0M3_MODE == 1) {
                    const uint32_t c00 = s_VT1_fp4[dc0][tig];
                    const uint32_t c01 = s_VT1_fp4[dc0][4u + tig];
                    const uint32_t c10 = s_VT1_fp4[dc1][tig];
                    const uint32_t c11 = s_VT1_fp4[dc1][4u + tig];
                    d00 = 0.0f; d01 = 0.0f; d02 = 0.0f; d03 = 0.0f;
                    d10 = 0.0f; d11 = 0.0f; d12 = 0.0f; d13 = 0.0f;
                    if constexpr (P_LEVELS >= 4) {
                        fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0t, a1t, a2t, a3t, c00, c01, sfa, kUnitSfb);
                        fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0t, a1t, a2t, a3t, c10, c11, sfa, kUnitSfb);
                        d00 *= 0.125f; d01 *= 0.125f; d02 *= 0.125f; d03 *= 0.125f;
                        d10 *= 0.125f; d11 *= 0.125f; d12 *= 0.125f; d13 *= 0.125f;
                    }
                    if constexpr (P_LEVELS >= 2) {
                        fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0l, a1l, a2l, a3l, c00, c01, sfa, kUnitSfb);
                        fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0l, a1l, a2l, a3l, c10, c11, sfa, kUnitSfb);
                        d00 *= 0.125f; d01 *= 0.125f; d02 *= 0.125f; d03 *= 0.125f;
                        d10 *= 0.125f; d11 *= 0.125f; d12 *= 0.125f; d13 *= 0.125f;
                    }
                    fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0, a1, a2, a3, c00, c01, sfa, kUnitSfb);
                    fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0, a1, a2, a3, c10, c11, sfa, kUnitSfb);
                    constexpr float kInv15 = 1.0f / 15.0f;
                    const float sc0_15 = out_sc0 * kInv15;
                    const float sc1_15 = out_sc1 * kInv15;
                    fma_o_pair(bi, d00, d01, d02, d03, d10, d11, d12, d13, sc0_15, sc1_15);
                }
            }

        }

        // Separate #pragma unroll 1 loop for Joint-2P Plane 1 (V0 pointers/regs 100% dead -> ZERO spills!)
        if constexpr (kKeepVT1 && E0M3_MODE == 2) {
            #pragma unroll 1
            for (uint32_t bi = 0u; bi < kBPerWarp; ++bi) {
                const uint32_t b_blk = b_base + bi;
                const uint32_t nt0 = bi * 2u;
                const uint32_t nt1 = nt0 + 1u;
                const uint32_t dc0 = (d_tile_base + nt0) * 8u + grp;
                const uint32_t dc1 = (d_tile_base + nt1) * 8u + grp;
                uint32_t u0, u1, u2, u3, u0l, u1l, u2l, u3l, u0t, u1t, u2t, u3t, usfa0, usfa1;
                uint32_t dum0 = 0u, dum1 = 0u;
                float uosc0, uosc1;
                if constexpr (kPInSmem) {
                    quant_row_smem.template operator()<3>(0u,  s_vsc1[b_blk], u0, u2, u0l, u2l, u0t, u2t, dum0, dum1, usfa0, uosc0);
                    quant_row_smem.template operator()<3>(4u,  s_vsc1[b_blk], u1, u3, u1l, u3l, u1t, u3t, dum0, dum1, usfa1, uosc1);
                } else {
                    const float4 u_vl0 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_lo_off]);
                    const float4 u_vl1 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_lo_off + 4u]);
                    const float4 u_vh0 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_hi_off]);
                    const float4 u_vh1 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_hi_off + 4u]);
                    auto quant_row_3p = [&](const float p_lo[8], const float p_hi[8],
                                            uint32_t& q_lo0, uint32_t& q_hi0,
                                            uint32_t& q_lo1, uint32_t& q_hi1,
                                            uint32_t& q_lo2, uint32_t& q_hi2,
                                            uint32_t& sfa_r, float& osc) {
                        float xl[8] = {
                            p_lo[0]*u_vl0.x, p_lo[1]*u_vl0.y, p_lo[2]*u_vl0.z, p_lo[3]*u_vl0.w,
                            p_lo[4]*u_vl1.x, p_lo[5]*u_vl1.y, p_lo[6]*u_vl1.z, p_lo[7]*u_vl1.w
                        };
                        float xh[8] = {
                            p_hi[0]*u_vh0.x, p_hi[1]*u_vh0.y, p_hi[2]*u_vh0.z, p_hi[3]*u_vh0.w,
                            p_hi[4]*u_vh1.x, p_hi[5]*u_vh1.y, p_hi[6]*u_vh1.z, p_hi[7]*u_vh1.w
                        };
                        float m_lo = fmaxf(fmaxf(fmaxf(xl[0], xl[1]), fmaxf(xl[2], xl[3])),
                                           fmaxf(fmaxf(xl[4], xl[5]), fmaxf(xl[6], xl[7])));
                        float m_hi = fmaxf(fmaxf(fmaxf(xh[0], xh[1]), fmaxf(xh[2], xh[3])),
                                           fmaxf(fmaxf(xh[4], xh[5]), fmaxf(xh[6], xh[7])));
                        m_lo = fmaxf(m_lo, __shfl_xor_sync(0xFFFFFFFFu, m_lo, 1));
                        m_hi = fmaxf(m_hi, __shfl_xor_sync(0xFFFFFFFFu, m_hi, 1));
                        float row_max = fmaxf(m_lo, m_hi);
                        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));
                        const bool nz = (row_max > 1.0e-28f);
                        osc = nz ? (row_max * (1.0f / (448.0f * 4.0f))) : 0.0f;
                        const float inv_row = nz ? (448.0f * fa2_rcp_approx(row_max)) : 0.0f;
                        uint32_t b_lo = 0u, b_hi = 0u;
                        float q_lo = 0.0f, q_hi = 0.0f;
                        fa2_pack2_ue4m3_decode(m_lo * inv_row, m_hi * inv_row, b_lo, b_hi, q_lo, q_hi);
                        const uint32_t sp_me = b_lo | (b_hi << 16u);
                        const uint32_t sp_ot = __shfl_xor_sync(0xFFFFFFFFu, sp_me, 2);
                        sfa_r = (tig < 2u) ? (sp_me | (sp_ot << 8u)) : (sp_ot | (sp_me << 8u));
                        const float qmul_lo = (nz && q_lo > 0.0f) ? (4.0f * inv_row * fa2_rcp_approx(q_lo)) : 0.0f;
                        const float qmul_hi = (nz && q_hi > 0.0f) ? (4.0f * inv_row * fa2_rcp_approx(q_hi)) : 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) { xl[i] *= qmul_lo; xh[i] *= qmul_hi; }
                        q_lo0 = fa2_pack8_e2m1_res(xl);
                        q_lo1 = fa2_pack8_e2m1_res(xl);
                        q_lo2 = fa2_pack8_e2m1(xl[0], xl[1], xl[2], xl[3], xl[4], xl[5], xl[6], xl[7]);
                        q_hi0 = fa2_pack8_e2m1_res(xh);
                        q_hi1 = fa2_pack8_e2m1_res(xh);
                        q_hi2 = fa2_pack8_e2m1(xh[0], xh[1], xh[2], xh[3], xh[4], xh[5], xh[6], xh[7]);
                    };
                    quant_row_3p(p0_lo, p0_hi, u0, u2, u0l, u2l, u0t, u2t, usfa0, uosc0);
                    quant_row_3p(p1_lo, p1_hi, u1, u3, u1l, u3l, u1t, u3t, usfa1, uosc1);
                }
                const uint32_t usfa = (tig & 1u) ? usfa1 : usfa0;
                const uint32_t c00 = s_VT1_fp4[dc0][tig];
                const uint32_t c01 = s_VT1_fp4[dc0][4u + tig];
                const uint32_t c10 = s_VT1_fp4[dc1][tig];
                const uint32_t c11 = s_VT1_fp4[dc1][4u + tig];
                float e00 = 0.0f, e01 = 0.0f, e02 = 0.0f, e03 = 0.0f;
                float e10 = 0.0f, e11 = 0.0f, e12 = 0.0f, e13 = 0.0f;
                fa2_mma_m16n8k64_e2m1(e00, e01, e02, e03, u0t, u1t, u2t, u3t, c00, c01, usfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(e10, e11, e12, e13, u0t, u1t, u2t, u3t, c10, c11, usfa, kUnitSfb);
                e00 *= 0.125f; e01 *= 0.125f; e02 *= 0.125f; e03 *= 0.125f;
                e10 *= 0.125f; e11 *= 0.125f; e12 *= 0.125f; e13 *= 0.125f;
                fa2_mma_m16n8k64_e2m1(e00, e01, e02, e03, u0l, u1l, u2l, u3l, c00, c01, usfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(e10, e11, e12, e13, u0l, u1l, u2l, u3l, c10, c11, usfa, kUnitSfb);
                e00 *= 0.125f; e01 *= 0.125f; e02 *= 0.125f; e03 *= 0.125f;
                e10 *= 0.125f; e11 *= 0.125f; e12 *= 0.125f; e13 *= 0.125f;
                fa2_mma_m16n8k64_e2m1(e00, e01, e02, e03, u0, u1, u2, u3, c00, c01, usfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(e10, e11, e12, e13, u0, u1, u2, u3, c10, c11, usfa, kUnitSfb);
                fma_o_pair(bi, e00, e01, e02, e03, e10, e11, e12, e13, uosc0, uosc1);
            }
        }

        if constexpr ((E0M3_MODE == 1 || E0M3_MODE == 2) && !kKeepVT1) {
            __syncthreads();
            const uint32_t kt0 = warp * 8u;
            uint32_t vb[8];
            bool ok[8];
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                const uint32_t tk = t0 + kt0 + t;
                ok[t] = (tk < loop_max);
                vb[t] = (tk * n_kv_heads + kv_h) * h_words_v;
            }
            if constexpr (E0M3_MODE == 2) {
                if constexpr (kNBlk16 == 8u) {
                    const uint32_t t  = lane >> 2u;
                    const uint32_t bp = lane & 3u;
                    const uint32_t b0 = bp << 1u;
                    const uint32_t tk = t0 + kt0 + t;
                    if (tk < loop_max) {
                        const uint32_t vbt = (tk * n_kv_heads + kv_h) * h_words_v;
                        const float gt = __uint_as_float(__ldg(V + vbt)) * 0.0625f;
                        const uint32_t sw = __ldg(V + vbt + 1u + kVScW + (bp >> 1u));
                        const uint32_t pair_u = (sw >> ((bp & 1u) * 16u)) & 0x7F7Fu;
                        const uint16_t e4_pair = static_cast<uint16_t>(
                            min(pair_u & 0x7Fu, 0x7Eu) | (min((pair_u >> 8u) & 0x7Fu, 0x7Eu) << 8u));
                        uint32_t h2 = 0u;
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e4_pair));
                        const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                        s_vsc[b0][kt0 + t]      = gt * sf2.x;
                        s_vsc[b0 + 1u][kt0 + t] = gt * sf2.y;
                    } else {
                        s_vsc[b0][kt0 + t] = 0.0f; s_vsc[b0 + 1u][kt0 + t] = 0.0f;
                    }
                } else if constexpr (kNBlk16 == 4u) {
                    if (lane < 16u) {
                        const uint32_t t  = lane >> 1u;
                        const uint32_t bp = lane & 1u;
                        const uint32_t b0 = bp << 1u;
                        const uint32_t tk = t0 + kt0 + t;
                        if (tk < loop_max) {
                            const uint32_t vbt = (tk * n_kv_heads + kv_h) * h_words_v;
                            const float gt = __uint_as_float(__ldg(V + vbt)) * 0.0625f;
                            const uint32_t sw = __ldg(V + vbt + 1u + kVScW);
                            const uint32_t pair_u = (sw >> (bp * 16u)) & 0x7F7Fu;
                            const uint16_t e4_pair = static_cast<uint16_t>(
                                min(pair_u & 0x7Fu, 0x7Eu) | (min((pair_u >> 8u) & 0x7Fu, 0x7Eu) << 8u));
                            uint32_t h2 = 0u;
                            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e4_pair));
                            const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                            s_vsc[b0][kt0 + t]      = gt * sf2.x;
                            s_vsc[b0 + 1u][kt0 + t] = gt * sf2.y;
                        } else {
                            s_vsc[b0][kt0 + t] = 0.0f; s_vsc[b0 + 1u][kt0 + t] = 0.0f;
                        }
                    }
                } else {
                    if (lane < kNBlk16) {
                        const uint32_t sc_w = lane >> 2u;
                        const uint32_t sc_sh = (lane & 3u) * 8u;
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            if (ok[t]) {
                                const float gt = __uint_as_float(__ldg(V + vb[t])) * 0.0625f;
                                const uint32_t sw = __ldg(V + vb[t] + 1u + kVScW + sc_w);
                                s_vsc[lane][kt0 + t] = gt * sm120_fp8_e4m3_pos_to_f32((sw >> sc_sh) & 0x7Fu);
                            } else {
                                s_vsc[lane][kt0 + t] = 0.0f;
                            }
                        }
                    }
                }
            }
            for (uint32_t dw_base = 0u; dw_base < kVDataW; dw_base += 32u) {
                const uint32_t dw = dw_base + lane;
                if (dw < kVDataW) {
                    uint32_t r[8];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        r[t] = ok[t] ? __ldg(V + vb[t] + kVDatBase1 + dw) : 0u;
                    }
                    uint32_t c[8];
                    fa2_transpose_8x8_nibbles(r, c);
                    const uint32_t d0 = dw << 3u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        s_VT_fp4[d0 + j][warp] = c[j];
                    }
                }
            }
            __syncthreads();

            constexpr float kP1Mul = (E0M3_MODE == 1) ? (1.0f / 15.0f) : 1.0f;
            #pragma unroll kPvUnroll
            for (uint32_t bi = 0u; bi < kBPerWarp; ++bi) {
                const uint32_t b_blk = b_base + bi;
                const float4 vl0 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_lo_off]);
                const float4 vl1 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_lo_off + 4u]);
                const float4 vh0 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_hi_off]);
                const float4 vh1 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_hi_off + 4u]);

                uint32_t a0, a1, a2, a3, sfa_r0, sfa_r1;
                uint32_t a0l = 0u, a1l = 0u, a2l = 0u, a3l = 0u;
                uint32_t a0t = 0u, a1t = 0u, a2t = 0u, a3t = 0u;
                uint32_t a0q = 0u, a1q = 0u, a2q = 0u, a3q = 0u;
                float out_sc0, out_sc1;
                if constexpr (kPInSmem) {
                    const float4 (*s_P4)[32][8] = reinterpret_cast<const float4 (*)[32][8]>(fa2_fp4_smem + kQBytes);
                    const uint32_t swz = lane & 7u;
                    float rp_lo[8], rp_hi[8];
                    {
                        const float4 q0v = s_P4[warp_r][lane][0u ^ swz], q1v = s_P4[warp_r][lane][1u ^ swz];
                        const float4 q2v = s_P4[warp_r][lane][2u ^ swz], q3v = s_P4[warp_r][lane][3u ^ swz];
                        rp_lo[0]=q0v.x; rp_lo[1]=q0v.y; rp_lo[2]=q0v.z; rp_lo[3]=q0v.w;
                        rp_lo[4]=q1v.x; rp_lo[5]=q1v.y; rp_lo[6]=q1v.z; rp_lo[7]=q1v.w;
                        rp_hi[0]=q2v.x; rp_hi[1]=q2v.y; rp_hi[2]=q2v.z; rp_hi[3]=q2v.w;
                        rp_hi[4]=q3v.x; rp_hi[5]=q3v.y; rp_hi[6]=q3v.z; rp_hi[7]=q3v.w;
                    }
                    quant_row_x09(rp_lo, rp_hi, vl0, vl1, vh0, vh1, a0, a2, a0l, a2l, a0t, a2t, a0q, a2q, sfa_r0, out_sc0);
                    {
                        const float4 q0v = s_P4[warp_r][lane][4u ^ swz], q1v = s_P4[warp_r][lane][5u ^ swz];
                        const float4 q2v = s_P4[warp_r][lane][6u ^ swz], q3v = s_P4[warp_r][lane][7u ^ swz];
                        rp_lo[0]=q0v.x; rp_lo[1]=q0v.y; rp_lo[2]=q0v.z; rp_lo[3]=q0v.w;
                        rp_lo[4]=q1v.x; rp_lo[5]=q1v.y; rp_lo[6]=q1v.z; rp_lo[7]=q1v.w;
                        rp_hi[0]=q2v.x; rp_hi[1]=q2v.y; rp_hi[2]=q2v.z; rp_hi[3]=q2v.w;
                        rp_hi[4]=q3v.x; rp_hi[5]=q3v.y; rp_hi[6]=q3v.z; rp_hi[7]=q3v.w;
                    }
                    quant_row_x09(rp_lo, rp_hi, vl0, vl1, vh0, vh1, a1, a3, a1l, a3l, a1t, a3t, a1q, a3q, sfa_r1, out_sc1);
                } else {
                    quant_row_x09(p0_lo, p0_hi, vl0, vl1, vh0, vh1, a0, a2, a0l, a2l, a0t, a2t, a0q, a2q, sfa_r0, out_sc0);
                    quant_row_x09(p1_lo, p1_hi, vl0, vl1, vh0, vh1, a1, a3, a1l, a3l, a1t, a3t, a1q, a3q, sfa_r1, out_sc1);
                }
                const uint32_t sfa = (tig & 1u) ? sfa_r1 : sfa_r0;
                const uint32_t nt0 = bi * 2u, nt1 = nt0 + 1u;
                const uint32_t dc0 = (d_tile_base + nt0) * 8u + grp;
                const uint32_t dc1 = (d_tile_base + nt1) * 8u + grp;
                const uint32_t b00 = s_VT_fp4[dc0][tig], b01 = s_VT_fp4[dc0][4u + tig];
                const uint32_t b10 = s_VT_fp4[dc1][tig], b11 = s_VT_fp4[dc1][4u + tig];
                float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
                float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
                if constexpr (P_LEVELS >= 3) {
                    fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0t, a1t, a2t, a3t, b00, b01, sfa, kUnitSfb);
                    fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0t, a1t, a2t, a3t, b10, b11, sfa, kUnitSfb);
                    d00 *= 0.125f; d01 *= 0.125f; d02 *= 0.125f; d03 *= 0.125f;
                    d10 *= 0.125f; d11 *= 0.125f; d12 *= 0.125f; d13 *= 0.125f;
                }
                if constexpr (P_LEVELS >= 2) {
                    fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0l, a1l, a2l, a3l, b00, b01, sfa, kUnitSfb);
                    fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0l, a1l, a2l, a3l, b10, b11, sfa, kUnitSfb);
                    d00 *= 0.125f; d01 *= 0.125f; d02 *= 0.125f; d03 *= 0.125f;
                    d10 *= 0.125f; d11 *= 0.125f; d12 *= 0.125f; d13 *= 0.125f;
                }
                fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01, sfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11, sfa, kUnitSfb);
                const float s0 = out_sc0 * kP1Mul;
                const float s1 = out_sc1 * kP1Mul;
                fma_o_pair(bi, d00, d01, d02, d03, d10, d11, d12, d13, s0, s1);
            }
        }
        __syncthreads();
    }

    if constexpr (kDWarps == 2u) {
        float* s_ml = reinterpret_cast<float*>(fa2_fp4_smem + kQBytes);
        if (tig == 0u) {
            if (warp_d == 0u) {
                s_ml[(warp_r * 2u + 0u) * 16u + grp]      = m0;
                s_ml[(warp_r * 2u + 0u) * 16u + 8u + grp] = l0;
            } else {
                s_ml[(warp_r * 2u + 1u) * 16u + grp]      = m1;
                s_ml[(warp_r * 2u + 1u) * 16u + 8u + grp] = l1;
            }
        }
        __syncthreads();
        if (warp_d == 0u) {
            m1 = s_ml[(warp_r * 2u + 1u) * 16u + grp];
            l1 = s_ml[(warp_r * 2u + 1u) * 16u + 8u + grp];
        } else {
            m0 = s_ml[(warp_r * 2u + 0u) * 16u + grp];
            l0 = s_ml[(warp_r * 2u + 0u) * 16u + 8u + grp];
        }
    }

    if constexpr (SPLIT_K) {
        const uint32_t sp = blockIdx.z;
        constexpr float kLn2 = 0.6931471805599453f;
        if (tq0 < seq_q) {
            const std::size_t slot0 = (static_cast<std::size_t>(tq0) * n_heads + h0) * num_splits + sp;
            if (tig == 0u && warp_d == 0u) {
                const float m0_ln = (l0 > 0.0f) ? (use_softcap ? m0 : (m0 * kLn2)) : -3.402823466e+38f;
                reinterpret_cast<float2*>(PartialML)[slot0] = make_float2(m0_ln, l0);
            }
            if (l0 > 0.0f) {
                float* po0 = PartialO + slot0 * HD;
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
                    *reinterpret_cast<float2*>(po0 + dc) = make_float2(o_acc[nt][0], o_acc[nt][1]);
                }
            }
        }
        if (tq1 < seq_q) {
            const std::size_t slot1 = (static_cast<std::size_t>(tq1) * n_heads + h1) * num_splits + sp;
            if (tig == 0u && warp_d == 0u) {
                const float m1_ln = (l1 > 0.0f) ? (use_softcap ? m1 : (m1 * kLn2)) : -3.402823466e+38f;
                reinterpret_cast<float2*>(PartialML)[slot1] = make_float2(m1_ln, l1);
            }
            if (l1 > 0.0f) {
                float* po1 = PartialO + slot1 * HD;
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
                    *reinterpret_cast<float2*>(po1 + dc) = make_float2(o_acc[nt][2], o_acc[nt][3]);
                }
            }
        }
        return;
    }

    if constexpr (E0M3_MODE == 3) {
        sm120_rht16_mma_epilogue_inv<kNTiles, 4u, true>(o_acc, d_tile_base, tig);
    }
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (tq0 < seq_q) {
        float* o_dst0 = O + (static_cast<std::size_t>(tq0) * n_heads + h0) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
            *reinterpret_cast<float2*>(o_dst0 + dc) = make_float2(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        }
    }
    if (tq1 < seq_q) {
        float* o_dst1 = O + (static_cast<std::size_t>(tq1) * n_heads + h1) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
            *reinterpret_cast<float2*>(o_dst1 + dc) = make_float2(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)seq_q; (void)seq_kv; (void)n_heads;
    (void)n_kv_heads; (void)pos_offset; (void)scale; (void)causal; (void)sliding_window; (void)pos_ptr;
    (void)logit_softcap; (void)g_pack; (void)num_splits; (void)PartialO; (void)PartialML;
#endif
}

template <uint32_t HD, uint32_t KV_DT, bool SPLIT_K = false, bool HI_PREC_Q = false, int P_LEVELS = 2, int E0M3_MODE = 0>
__global__ void __launch_bounds__(256, ((HD == 64u) || (HD == 128u && KV_DT == 9u)) ? 2 : 1)
k_attention_prefill_fa2_sm120_fp4(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                                  const uint32_t* __restrict__ V, float* __restrict__ O,
                                  uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                                  uint32_t n_kv_heads, uint32_t pos_offset,
                                  float scale, uint32_t causal, uint32_t sliding_window,
                                  float logit_softcap, uint32_t g_pack,
                                  uint32_t num_splits = 1u,
                                  float* __restrict__ PartialO = nullptr,
                                  float* __restrict__ PartialML = nullptr,
                                  const uint32_t* __restrict__ pos_ptr = nullptr) {
    sm120_prefill_body<HD, KV_DT, SPLIT_K, HI_PREC_Q, P_LEVELS, E0M3_MODE>(
        Q, K, V, O, seq_q, seq_kv, n_heads, n_kv_heads, pos_offset,
        scale, causal, sliding_window, logit_softcap, g_pack,
        num_splits, PartialO, PartialML, pos_ptr);
}



// ============================================================================
// Blackwell SM120/SM121 Native Packed FP4 Single-Token & Multi-Token Decode
//   (k_attention_decode_sm120_fp4 — 100% OMMA.SF.16864 Quad-P on Raw E2M1 KV!)
//
// Zero float extraction (`cvt.rn.f16x2.e2m1x2`) and zero INT8/FP16 expansion on
// historical NVFP4 KV: raw canonical E2M1 nibbles flow untouched (8x8 lossless
// nibble transpose only) directly into OMMA.SF.16864 (m16n8k64, UE4M3.4X).
//   - kBr = 16 (packs all GQA heads of a KV head into one m16 tile; seq_q=1..16)
//   - kBc = 64 (exact k64 contraction axis of OMMA.SF.16864)
//   - kWarps = 2 (HD=64), 4 (HD=128/256), 8 (HD=512) -> kDWarps = kWarps, kRowWarps = 1
//   - Q*K^T:
//       * KV_DT==10 (QS4): 2-plane FP16 Q (22-bit FP32-exact) x FP16 K via HMMA.16816
//                          (HD=512 stages K in two 256-dim halves -> 75.3 KB SMEM <= 99 KB)
//       * KV_DT==9  (QS1-QS3): 15-bit Q x Q8_0 K via IMMA.16832 (exact per-32 K scales)
//       * KV_DT==5  (NVFP4): 3-plane NVFP4 Q x raw canonical NVFP4 K via OMMA.SF.16864
//   - P*V: Quad-P (4 residual E2M1 planes, IEEE __frcp_rn, ~15-bit P -> <0.0001 diff)
//          via forward plane-by-plane OMMA.SF.16864 (only 4 A-regs live -> STACK:0!).
// ============================================================================
template <uint32_t HD, uint32_t KV_DT>
__host__ __device__ constexpr uint32_t sm120_dec_warps() {
    if constexpr (HD == 64u)       return 2u;
    else if constexpr (HD == 512u) return 8u;
    else                           return 4u;
}

template <uint32_t HD, uint32_t KV_DT, bool HAS_R1, int E0M3_MODE = 0>
__host__ __device__ constexpr std::size_t sm120_dec_dyn_smem() {
    constexpr uint32_t kWarps    = sm120_dec_warps<HD, KV_DT>();
    constexpr uint32_t kBr       = 16u;
    constexpr uint32_t kBc       = 64u;
    constexpr uint32_t kLdmH     = HD + 8u;
    constexpr uint32_t kKChunkH  = (HD == 512u) ? 256u : HD;
    constexpr uint32_t kLdmKh    = kKChunkH + 8u;
    constexpr uint32_t kLdmB     = HD + 16u;
    constexpr uint32_t kFp4LdmW  = (HD >> 3u) + 1u;
    constexpr std::size_t kQBytes = (KV_DT == 10u)
        ? (2u * static_cast<std::size_t>(kBr) * kLdmH * sizeof(half))
        : ((KV_DT == 9u)
            ? (2u * static_cast<std::size_t>(kBr) * kLdmB)
            : (6u * static_cast<std::size_t>(kBr) * kFp4LdmW * sizeof(uint32_t)));
    constexpr std::size_t kKBytes = (KV_DT == 10u)
        ? (static_cast<std::size_t>(kBc) * kLdmKh * sizeof(half))
        : ((KV_DT == 9u)
            ? (static_cast<std::size_t>(kBc) * kLdmB)
            : (static_cast<std::size_t>(kBc) * kFp4LdmW * sizeof(uint32_t)));
    constexpr uint32_t kSRedRows = HAS_R1 ? 32u : 16u;
    constexpr std::size_t kSRedBytes = static_cast<std::size_t>(kWarps) * kSRedRows * 32u * sizeof(float);
    constexpr std::size_t kKRegBytes = (kKBytes > kSRedBytes) ? kKBytes : kSRedBytes;
    constexpr std::size_t kVtPlanes  = ((E0M3_MODE == 1 || E0M3_MODE == 2) && HD <= 256u) ? 2u : 1u;
    constexpr std::size_t kVtBytes   = kVtPlanes * static_cast<std::size_t>(HD) * 9u * sizeof(uint32_t);
    constexpr bool kAliasKV = (HD >= 256u && KV_DT == 10u);
    if constexpr (kAliasKV) {
        constexpr std::size_t kSharedOff = (kQBytes + 15u) & ~std::size_t{15u};
        return kSharedOff + ((kKRegBytes > kVtBytes) ? kKRegBytes : kVtBytes);
    } else {
        constexpr std::size_t kVtOff = (kQBytes + kKRegBytes + 15u) & ~std::size_t{15u};
        return kVtOff + kVtBytes;
    }
}

template <uint32_t HD, uint32_t KV_DT, bool SPLIT_K, bool HAS_R1, int E0M3_MODE = 0>
__device__ __forceinline__ void
sm120_decode_body(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                  const uint32_t* __restrict__ V, float* __restrict__ O,
                  uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                  uint32_t n_kv_heads, uint32_t pos_offset,
                  float scale, uint32_t causal, uint32_t sliding_window,
                  float logit_softcap, uint32_t num_splits,
                  float* __restrict__ PartialO, float* __restrict__ PartialML,
                  const uint32_t* __restrict__ pos_ptr) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    static_assert(KV_DT == 10u || KV_DT == 9u || KV_DT == 5u, "k_attention_decode_sm120_fp4 supports KV_DT=10,9,5");
    constexpr uint32_t kWarps     = sm120_dec_warps<HD, KV_DT>();
    constexpr uint32_t kDWarps    = kWarps;
    constexpr uint32_t kBr        = 16u;
    constexpr uint32_t kBc        = 64u;
    constexpr uint32_t kLdmH      = HD + 8u;
    constexpr uint32_t kKChunkH   = (HD == 512u) ? 256u : HD;
    constexpr uint32_t kLdmKh     = kKChunkH + 8u;
    constexpr uint32_t kLdmB      = HD + 16u;
    constexpr uint32_t kWords     = HD >> 2u;
    constexpr uint32_t kNBlk32    = HD >> 5u;
    constexpr uint32_t kKScW9     = ((kNBlk32 * 2u) + 3u) >> 2u;
    constexpr uint32_t kNBlk16    = HD >> 4u;
    constexpr uint32_t kVScW      = (kNBlk16 + 3u) >> 2u;
    constexpr uint32_t kVDataW    = HD >> 3u;
    constexpr uint32_t kFp4LdmW   = kVDataW + 1u;
    constexpr uint32_t kNTiles    = (HD >> 3u) / kDWarps;   // 4 / 4 / 8 / 8
    constexpr uint32_t kBPerWarp  = kNTiles >> 1u;          // 2 / 2 / 4 / 4
    constexpr uint32_t kSRedRows  = HAS_R1 ? 32u : 16u;
    constexpr uint32_t kRowStride = HAS_R1 ? 4u : 2u;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2u;                      // 0..7
    const uint32_t tig   = lane & 3u;                       // 0..3
    const uint32_t d_tile_base = warp * kNTiles;
    const uint32_t b_base      = warp * kBPerWarp;

    const uint32_t gqa = n_heads / n_kv_heads;
    uint32_t q_per_blk, kv_h, h_off, active_rows;
    if (gqa <= 16u) {
        q_per_blk   = 16u / gqa;
        kv_h        = blockIdx.y;
        h_off       = 0u;
        active_rows = q_per_blk * gqa;
    } else {
        const uint32_t h_groups = (gqa + 15u) >> 4u;
        q_per_blk   = 1u;
        kv_h        = blockIdx.y / h_groups;
        h_off       = (blockIdx.y % h_groups) * 16u;
        active_rows = min(16u, gqa - h_off);
    }
    const uint32_t q0 = blockIdx.x * q_per_blk;
    if (q0 >= seq_q || kv_h >= n_kv_heads) return;

    auto map_row = [&](uint32_t r, uint32_t& tq_o, uint32_t& h_o) -> bool {
        if (r >= active_rows) { tq_o = seq_q; h_o = 0u; return false; }
        if (gqa <= 16u) {
            tq_o = q0 + (r / gqa);
            h_o  = kv_h * gqa + (r % gqa);
        } else {
            tq_o = q0;
            h_o  = kv_h * gqa + h_off + r;
        }
        return (tq_o < seq_q);
    };

    const uint32_t r0_w = grp;
    const uint32_t r1_w = grp + 8u;
    uint32_t tq0 = 0u, h0 = 0u, tq1 = 0u, h1 = 0u;
    const bool valid0 = map_row(r0_w, tq0, h0);
    const bool valid1 = HAS_R1 ? map_row(r1_w, tq1, h1) : false;

    const uint32_t eff_pos    = pos_ptr ? *pos_ptr : pos_offset;
    const uint32_t eff_seq_kv = pos_ptr ? (eff_pos + seq_q) : seq_kv;
    const uint32_t q_last     = min(seq_q - 1u, q0 + q_per_blk - 1u);
    const uint32_t wg_max_kv  = causal ? min(eff_seq_kv, eff_pos + q_last + 1u) : eff_seq_kv;
    const uint32_t q0_max     = causal ? min(eff_seq_kv, eff_pos + q0 + 1u) : eff_seq_kv;
    const uint32_t wg_min_kv  = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

    uint32_t loop_min = wg_min_kv;
    uint32_t loop_max = wg_max_kv;
    if constexpr (SPLIT_K) {
        const uint32_t sp = blockIdx.z;
        const uint32_t span = (wg_max_kv > wg_min_kv) ? (wg_max_kv - wg_min_kv) : 0u;
        const uint32_t n_tiles_kv = (span + 63u) >> 6u;
        const uint32_t tiles_per_sp = (n_tiles_kv + num_splits - 1u) / num_splits;
        loop_min = wg_min_kv + (sp * tiles_per_sp) * 64u;
        loop_max = min(wg_max_kv, loop_min + tiles_per_sp * 64u);
        if (loop_min >= loop_max) {
            if (tig == 0u && warp == 0u) {
                if (valid0) {
                    const std::size_t slot0 = (static_cast<std::size_t>(tq0) * n_heads + h0) * num_splits + sp;
                    reinterpret_cast<float2*>(PartialML)[slot0] = make_float2(-3.402823466e+38f, 0.0f);
                }
                if constexpr (HAS_R1) {
                    if (valid1) {
                        const std::size_t slot1 = (static_cast<std::size_t>(tq1) * n_heads + h1) * num_splits + sp;
                        reinterpret_cast<float2*>(PartialML)[slot1] = make_float2(-3.402823466e+38f, 0.0f);
                    }
                }
            }
            return;
        }
    }

    constexpr uint32_t kVDtLocal = (E0M3_MODE == 3) ? 15u : ((E0M3_MODE == 1) ? 11u : ((E0M3_MODE == 2) ? 13u : 5u));
    constexpr uint32_t kVDatBase0 = 1u + ((E0M3_MODE == 2 || E0M3_MODE == 3) ? (2u * kVScW) : kVScW);
    constexpr uint32_t kVDatBase1 = kVDatBase0 + kVDataW;
    constexpr bool kKeepVT1 = (E0M3_MODE == 1 || E0M3_MODE == 2) && (HD <= 256u);
    const uint32_t h_words_k = sm120_kv_head_words(KV_DT, HD);
    const uint32_t h_words_v = sm120_kv_head_words(kVDtLocal, HD);

    extern __shared__ __align__(16) uint8_t dec_fp4_smem[];
    constexpr std::size_t kQBytes = (KV_DT == 10u)
        ? (2u * static_cast<std::size_t>(kBr) * kLdmH * sizeof(half))
        : ((KV_DT == 9u)
            ? (2u * static_cast<std::size_t>(kBr) * kLdmB)
            : (6u * static_cast<std::size_t>(kBr) * kFp4LdmW * sizeof(uint32_t)));
    constexpr std::size_t kKBytes = (KV_DT == 10u)
        ? (static_cast<std::size_t>(kBc) * kLdmKh * sizeof(half))
        : ((KV_DT == 9u)
            ? (static_cast<std::size_t>(kBc) * kLdmB)
            : (static_cast<std::size_t>(kBc) * kFp4LdmW * sizeof(uint32_t)));
    constexpr std::size_t kSRedBytes = static_cast<std::size_t>(kWarps) * kSRedRows * 32u * sizeof(float);
    constexpr std::size_t kKRegBytes = (kKBytes > kSRedBytes) ? kKBytes : kSRedBytes;
    constexpr bool kAliasKV = (HD >= 256u && KV_DT == 10u);
    constexpr std::size_t kKOff  = (kQBytes + 15u) & ~std::size_t{15u};
    constexpr std::size_t kVtOff = kAliasKV ? kKOff : ((kKOff + kKRegBytes + 15u) & ~std::size_t{15u});

    half     (*s_Qh_hi)[kLdmH]      = reinterpret_cast<half (*)[kLdmH]>(dec_fp4_smem);
    half     (*s_Qh_lo)[kLdmH]      = reinterpret_cast<half (*)[kLdmH]>(dec_fp4_smem + static_cast<std::size_t>(kBr) * kLdmH * sizeof(half));
    half     (*s_Kh)[kLdmKh]        = reinterpret_cast<half (*)[kLdmKh]>(dec_fp4_smem + kKOff);

    int8_t   (*s_Qi8)[kLdmB]        = reinterpret_cast<int8_t (*)[kLdmB]>(dec_fp4_smem);
    int8_t   (*s_Qi8_lo)[kLdmB]     = reinterpret_cast<int8_t (*)[kLdmB]>(dec_fp4_smem + static_cast<std::size_t>(kBr) * kLdmB);
    int8_t   (*s_Ki8)[kLdmB]        = reinterpret_cast<int8_t (*)[kLdmB]>(dec_fp4_smem + kKOff);

    constexpr std::size_t kDecFp4P  = static_cast<std::size_t>(kBr) * kFp4LdmW * sizeof(uint32_t);
    uint32_t (*s_Qfp4_0)[kFp4LdmW]  = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(dec_fp4_smem);
    uint32_t (*s_Qfp4_1)[kFp4LdmW]  = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(dec_fp4_smem + kDecFp4P);
    uint32_t (*s_Qfp4_2)[kFp4LdmW]  = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(dec_fp4_smem + 2u * kDecFp4P);
    uint32_t (*s_Qfp4_3)[kFp4LdmW]  = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(dec_fp4_smem + 3u * kDecFp4P);
    uint32_t (*s_Qfp4_4)[kFp4LdmW]  = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(dec_fp4_smem + 4u * kDecFp4P);
    uint32_t (*s_Qfp4_5)[kFp4LdmW]  = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(dec_fp4_smem + 5u * kDecFp4P);
    uint32_t (*s_Kfp4)[kFp4LdmW]    = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(dec_fp4_smem + kKOff);

    float    (*s_S_red)[kSRedRows][32] = reinterpret_cast<float (*)[kSRedRows][32]>(dec_fp4_smem + kKOff);
    uint32_t (*s_VT_fp4)[9]            = reinterpret_cast<uint32_t (*)[9]>(dec_fp4_smem + kVtOff);
    uint32_t (*s_VT1_fp4)[9]           = reinterpret_cast<uint32_t (*)[9]>(dec_fp4_smem + kVtOff + (kKeepVT1 ? (static_cast<std::size_t>(HD) * 9u * sizeof(uint32_t)) : 0u));

    constexpr uint32_t kKScCols = (KV_DT == 9u) ? kNBlk32 : 1u;
    __shared__ float    s_qsc[kBr];
    __shared__ uint32_t s_Q_sf[(KV_DT == 5u) ? kBr : 1u][(KV_DT == 5u) ? kVScW : 1u];
    __shared__ uint32_t s_K_sf[(KV_DT == 5u) ? kBc : 1u][(KV_DT == 5u) ? kVScW : 1u];
    __shared__ float    s_ksc[kBc][kKScCols];
    __shared__ float    s_vsc[kNBlk16][kBc];
    __shared__ float    s_vsc1[((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) ? kNBlk16 : 1u][((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) ? kBc : 1u];

    // 1. Load Q[16][HD] ONCE
    if constexpr (KV_DT == 10u) {
        for (uint32_t r = warp; r < kBr; r += kWarps) {
            uint32_t tq = 0u, h = 0u;
            const bool rv = (HAS_R1 || r < 8u) ? map_row(r, tq, h) : false;
            if (lane == 0u) s_qsc[r] = 1.0f;
            if (rv) {
                const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    const float4 f4 = *reinterpret_cast<const float4*>(qp + (w << 2u));
                    const half2 h01 = __float22half2_rn(make_float2(f4.x, f4.y));
                    const half2 h23 = __float22half2_rn(make_float2(f4.z, f4.w));
                    const float2 d01 = __half22float2(h01);
                    const float2 d23 = __half22float2(h23);
                    const half2 l01 = __float22half2_rn(make_float2(f4.x - d01.x, f4.y - d01.y));
                    const half2 l23 = __float22half2_rn(make_float2(f4.z - d23.x, f4.w - d23.y));
                    *reinterpret_cast<uint2*>(&s_Qh_hi[r][w << 2u]) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                    *reinterpret_cast<uint2*>(&s_Qh_lo[r][w << 2u]) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&l01), *reinterpret_cast<const uint32_t*>(&l23));
                }
            } else {
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    *reinterpret_cast<uint2*>(&s_Qh_hi[r][w << 2u]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&s_Qh_lo[r][w << 2u]) = make_uint2(0u, 0u);
                }
            }
        }
    } else if constexpr (KV_DT == 9u) {
        for (uint32_t r = warp; r < kBr; r += kWarps) {
            uint32_t tq = 0u, h = 0u;
            const bool rv = (HAS_R1 || r < 8u) ? map_row(r, tq, h) : false;
            if (rv) {
                const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
                float amax = 0.0f;
                constexpr uint32_t kQReps = (kWords + 31u) >> 5u;
                float q_rot[kQReps][4];
                #pragma unroll
                for (uint32_t rep = 0u; rep < kQReps; ++rep) {
                    const uint32_t w = rep * 32u + lane;
                    float4 f4 = (w < kWords) ? *reinterpret_cast<const float4*>(qp + (w << 2u)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    q_rot[rep][0] = f4.x; q_rot[rep][1] = f4.y; q_rot[rep][2] = f4.z; q_rot[rep][3] = f4.w;
                    if constexpr (E0M3_MODE == 3) {
                        sm120_rht32_reg_fwd4(q_rot[rep], w << 2u);
                    }
                    if (w < kWords) {
                        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(q_rot[rep][0]), fabsf(q_rot[rep][1])),
                                                 fmaxf(fabsf(q_rot[rep][2]), fabsf(q_rot[rep][3]))));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                const float q_sc = amax * (1.0f / 127.0f);
                const float inv  = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
                if (lane == 0u) s_qsc[r] = q_sc;
                #pragma unroll
                for (uint32_t rep = 0u; rep < kQReps; ++rep) {
                    const uint32_t w = rep * 32u + lane;
                    if (w >= kWords) continue;
                    const float s0 = q_rot[rep][0] * inv, s1 = q_rot[rep][1] * inv, s2 = q_rot[rep][2] * inv, s3 = q_rot[rep][3] * inv;
                    const int q0i = max(-127, min(127, __float2int_rn(s0)));
                    const int q1i = max(-127, min(127, __float2int_rn(s1)));
                    const int q2i = max(-127, min(127, __float2int_rn(s2)));
                    const int q3i = max(-127, min(127, __float2int_rn(s3)));
                    const float r0 = (s0 - static_cast<float>(q0i)) * 128.0f;
                    const float r1 = (s1 - static_cast<float>(q1i)) * 128.0f;
                    const float r2 = (s2 - static_cast<float>(q2i)) * 128.0f;
                    const float r3 = (s3 - static_cast<float>(q3i)) * 128.0f;
                    const int l0i = max(-127, min(127, __float2int_rn(r0)));
                    const int l1i = max(-127, min(127, __float2int_rn(r1)));
                    const int l2i = max(-127, min(127, __float2int_rn(r2)));
                    const int l3i = max(-127, min(127, __float2int_rn(r3)));
                    *reinterpret_cast<uint32_t*>(&s_Qi8[r][w << 2u]) =
                        (static_cast<uint32_t>(q0i) & 0xFFu) | ((static_cast<uint32_t>(q1i) & 0xFFu) << 8u) |
                        ((static_cast<uint32_t>(q2i) & 0xFFu) << 16u) | ((static_cast<uint32_t>(q3i) & 0xFFu) << 24u);
                    *reinterpret_cast<uint32_t*>(&s_Qi8_lo[r][w << 2u]) =
                        (static_cast<uint32_t>(l0i) & 0xFFu) | ((static_cast<uint32_t>(l1i) & 0xFFu) << 8u) |
                        ((static_cast<uint32_t>(l2i) & 0xFFu) << 16u) | ((static_cast<uint32_t>(l3i) & 0xFFu) << 24u);
                }
            } else {
                if (lane == 0u) s_qsc[r] = 0.0f;
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    *reinterpret_cast<uint32_t*>(&s_Qi8[r][w << 2u])    = 0u;
                    *reinterpret_cast<uint32_t*>(&s_Qi8_lo[r][w << 2u]) = 0u;
                }
            }
        }
    } else {
        for (uint32_t r = warp; r < kBr; r += kWarps) {
            uint32_t tq = 0u, h = 0u;
            const bool rv = (HAS_R1 || r < 8u) ? map_row(r, tq, h) : false;
            if (rv) {
                const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
                float qv[16];
                float bmax = 0.0f;
                if (lane < kNBlk16) {
                    const float4* q4 = reinterpret_cast<const float4*>(qp + (lane << 4u));
                    const float4 a = q4[0], b = q4[1], c = q4[2], d = q4[3];
                    qv[0]=a.x; qv[1]=a.y; qv[2]=a.z; qv[3]=a.w;
                    qv[4]=b.x; qv[5]=b.y; qv[6]=b.z; qv[7]=b.w;
                    qv[8]=c.x; qv[9]=c.y; qv[10]=c.z; qv[11]=c.w;
                    qv[12]=d.x; qv[13]=d.y; qv[14]=d.z; qv[15]=d.w;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(qv[i]));
                }
                float rmax = bmax;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 16));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
                const bool q_nz = (rmax > 1.0e-28f);
                const float q_outer = q_nz ? (rmax * (1.0f / (448.0f * 4.0f))) : 0.0f;
                const float inv_row = q_nz ? (448.0f * fa2_rcp_approx(rmax)) : 0.0f;
                if (lane == 0u) s_qsc[r] = q_outer;

                uint32_t sb = 0u, dummy_b = 0u;
                float sq = 0.0f, dummy_q = 0.0f;
                if (q_nz) fa2_pack2_ue4m3_decode(bmax * inv_row, 0.0f, sb, dummy_b, sq, dummy_q);
                const float qmul = (q_nz && sq > 0.0f) ? (4.0f * inv_row * fa2_rcp_approx(sq)) : 0.0f;
                if (lane < kNBlk16) {
                    float rem[16];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) rem[i] = qv[i] * qmul;
                    const uint32_t p0a = fa2_pack8_e2m1(rem[0],rem[1],rem[2],rem[3],rem[4],rem[5],rem[6],rem[7]);
                    const uint32_t p0b = fa2_pack8_e2m1(rem[8],rem[9],rem[10],rem[11],rem[12],rem[13],rem[14],rem[15]);
                    s_Qfp4_0[r][lane * 2u + 0u] = p0a;
                    s_Qfp4_0[r][lane * 2u + 1u] = p0b;
                    float d0[8], d1[8];
                    fa2_unpack8_e2m1(p0a, d0); fa2_unpack8_e2m1(p0b, d1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        rem[i]     = fmaf(d0[i], -8.0f, rem[i] * 8.0f);
                        rem[i + 8] = fmaf(d1[i], -8.0f, rem[i + 8] * 8.0f);
                    }
                    const uint32_t p1a = fa2_pack8_e2m1(rem[0],rem[1],rem[2],rem[3],rem[4],rem[5],rem[6],rem[7]);
                    const uint32_t p1b = fa2_pack8_e2m1(rem[8],rem[9],rem[10],rem[11],rem[12],rem[13],rem[14],rem[15]);
                    s_Qfp4_1[r][lane * 2u + 0u] = p1a;
                    s_Qfp4_1[r][lane * 2u + 1u] = p1b;
                    fa2_unpack8_e2m1(p1a, d0); fa2_unpack8_e2m1(p1b, d1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        rem[i]     = fmaf(d0[i], -8.0f, rem[i] * 8.0f);
                        rem[i + 8] = fmaf(d1[i], -8.0f, rem[i + 8] * 8.0f);
                    }
                    const uint32_t p2a = fa2_pack8_e2m1(rem[0],rem[1],rem[2],rem[3],rem[4],rem[5],rem[6],rem[7]);
                    const uint32_t p2b = fa2_pack8_e2m1(rem[8],rem[9],rem[10],rem[11],rem[12],rem[13],rem[14],rem[15]);
                    s_Qfp4_2[r][lane * 2u + 0u] = p2a;
                    s_Qfp4_2[r][lane * 2u + 1u] = p2b;
                    fa2_unpack8_e2m1(p2a, d0); fa2_unpack8_e2m1(p2b, d1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        rem[i]     = fmaf(d0[i], -8.0f, rem[i] * 8.0f);
                        rem[i + 8] = fmaf(d1[i], -8.0f, rem[i + 8] * 8.0f);
                    }
                    const uint32_t p3a = fa2_pack8_e2m1(rem[0],rem[1],rem[2],rem[3],rem[4],rem[5],rem[6],rem[7]);
                    const uint32_t p3b = fa2_pack8_e2m1(rem[8],rem[9],rem[10],rem[11],rem[12],rem[13],rem[14],rem[15]);
                    s_Qfp4_3[r][lane * 2u + 0u] = p3a;
                    s_Qfp4_3[r][lane * 2u + 1u] = p3b;
                    fa2_unpack8_e2m1(p3a, d0); fa2_unpack8_e2m1(p3b, d1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        rem[i]     = fmaf(d0[i], -8.0f, rem[i] * 8.0f);
                        rem[i + 8] = fmaf(d1[i], -8.0f, rem[i + 8] * 8.0f);
                    }
                    const uint32_t p4a = fa2_pack8_e2m1(rem[0],rem[1],rem[2],rem[3],rem[4],rem[5],rem[6],rem[7]);
                    const uint32_t p4b = fa2_pack8_e2m1(rem[8],rem[9],rem[10],rem[11],rem[12],rem[13],rem[14],rem[15]);
                    s_Qfp4_4[r][lane * 2u + 0u] = p4a;
                    s_Qfp4_4[r][lane * 2u + 1u] = p4b;
                    fa2_unpack8_e2m1(p4a, d0); fa2_unpack8_e2m1(p4b, d1);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        rem[i]     = fmaf(d0[i], -8.0f, rem[i] * 8.0f);
                        rem[i + 8] = fmaf(d1[i], -8.0f, rem[i + 8] * 8.0f);
                    }
                    s_Qfp4_5[r][lane * 2u + 0u] = fa2_pack8_e2m1(rem[0],rem[1],rem[2],rem[3],rem[4],rem[5],rem[6],rem[7]);
                    s_Qfp4_5[r][lane * 2u + 1u] = fa2_pack8_e2m1(rem[8],rem[9],rem[10],rem[11],rem[12],rem[13],rem[14],rem[15]);
                }
                const uint32_t s0 = sb;
                const uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, sb, 1);
                const uint32_t s2 = __shfl_xor_sync(0xFFFFFFFFu, sb, 2);
                const uint32_t s3 = __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
                if ((lane & 3u) == 0u && (lane >> 2u) < kVScW) {
                    s_Q_sf[r][lane >> 2u] = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
                }
            } else {
                if (lane == 0u) s_qsc[r] = 0.0f;
                if (lane < kNBlk16) {
                    s_Qfp4_0[r][lane * 2u + 0u] = 0u; s_Qfp4_0[r][lane * 2u + 1u] = 0u;
                    s_Qfp4_1[r][lane * 2u + 0u] = 0u; s_Qfp4_1[r][lane * 2u + 1u] = 0u;
                    s_Qfp4_2[r][lane * 2u + 0u] = 0u; s_Qfp4_2[r][lane * 2u + 1u] = 0u;
                    s_Qfp4_3[r][lane * 2u + 0u] = 0u; s_Qfp4_3[r][lane * 2u + 1u] = 0u;
                    s_Qfp4_4[r][lane * 2u + 0u] = 0u; s_Qfp4_4[r][lane * 2u + 1u] = 0u;
                    s_Qfp4_5[r][lane * 2u + 0u] = 0u; s_Qfp4_5[r][lane * 2u + 1u] = 0u;
                }
                if (lane < kVScW) s_Q_sf[r][lane] = 0u;
            }
        }
    }
    __syncthreads();

    float o_acc[kNTiles][kRowStride];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        if constexpr (HAS_R1) { o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f; }
    }
    float m0 = -3.402823466e+38f, l0 = 0.0f;
    float m1 = -3.402823466e+38f, l1 = 0.0f;

    const uint32_t max_kv0      = causal ? min(eff_seq_kv, eff_pos + tq0 + 1u) : eff_seq_kv;
    const uint32_t max_kv1      = HAS_R1 ? (causal ? min(eff_seq_kv, eff_pos + tq1 + 1u) : eff_seq_kv) : 0u;
    const uint32_t min_kv0      = (sliding_window > 0u && max_kv0 > sliding_window) ? (max_kv0 - sliding_window) : 0u;
    const uint32_t min_kv1      = HAS_R1 ? ((sliding_window > 0u && max_kv1 > sliding_window) ? (max_kv1 - sliding_window) : 0u) : 0u;
    const bool     use_softcap  = (logit_softcap > 0.0f);
    constexpr float kLog2E      = 1.4426950408889634f;
    const float    scale_eff    = use_softcap ? scale : (scale * kLog2E);
    const float    qsc0_s       = s_qsc[r0_w] * scale_eff;
    const float    qsc1_s       = HAS_R1 ? (s_qsc[r1_w] * scale_eff) : 0.0f;

    const uint32_t a_ld_row     = lane & 15u;
    const uint32_t a_ld_col_off = (lane >> 4u) << 4u;
    const uint32_t k_ld_col_off = ((lane >> 3u) & 1u) << 4u;

    // Full-warp (32/32 lanes active!) lossless 8x8 nibble transpose V loader!
    auto load_vt_plane = [&](uint32_t t0_tile, uint32_t v_dat_base, uint32_t (*dst_vt)[9]) {
        if constexpr (HD == 128u) {
            const uint32_t tg = warp * 2u + (lane >> 4u);
            const uint32_t dw = lane & 15u;
            const uint32_t kt0 = tg * 8u;
            uint32_t r[8];
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                const uint32_t tk = t0_tile + kt0 + t;
                const std::size_t vb = (static_cast<std::size_t>(tk) * n_kv_heads + kv_h) * h_words_v;
                r[t] = (tk < loop_max) ? __ldg(V + vb + v_dat_base + dw) : 0u;
            }
            uint32_t c[8];
            fa2_transpose_8x8_nibbles(r, c);
            const uint32_t d0 = dw << 3u;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) dst_vt[d0 + j][tg] = c[j];
        } else if constexpr (HD == 64u) {
            const uint32_t tg = warp * 4u + (lane >> 3u);
            const uint32_t dw = lane & 7u;
            const uint32_t kt0 = tg * 8u;
            uint32_t r[8];
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                const uint32_t tk = t0_tile + kt0 + t;
                const std::size_t vb = (static_cast<std::size_t>(tk) * n_kv_heads + kv_h) * h_words_v;
                r[t] = (tk < loop_max) ? __ldg(V + vb + v_dat_base + dw) : 0u;
            }
            uint32_t c[8];
            fa2_transpose_8x8_nibbles(r, c);
            const uint32_t d0 = dw << 3u;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) dst_vt[d0 + j][tg] = c[j];
        } else {
            for (uint32_t tg = warp; tg < 8u; tg += kWarps) {
                const uint32_t kt0 = tg * 8u;
                std::size_t vb[8];
                bool ok[8];
                #pragma unroll
                for (uint32_t t = 0u; t < 8u; ++t) {
                    const uint32_t tk = t0_tile + kt0 + t;
                    ok[t] = (tk < loop_max);
                    vb[t] = (static_cast<std::size_t>(tk) * n_kv_heads + kv_h) * h_words_v;
                }
                for (uint32_t dw_base = 0u; dw_base < kVDataW; dw_base += 32u) {
                    const uint32_t dw = dw_base + lane;
                    uint32_t r[8];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        r[t] = ok[t] ? __ldg(V + vb[t] + v_dat_base + dw) : 0u;
                    }
                    uint32_t c[8];
                    fa2_transpose_8x8_nibbles(r, c);
                    const uint32_t d0 = dw << 3u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) dst_vt[d0 + j][tg] = c[j];
                }
            }
        }
    };
    auto load_vt_fp4 = [&](uint32_t t0_tile) {
        load_vt_plane(t0_tile, kVDatBase0, s_VT_fp4);
        if constexpr (kKeepVT1) {
            load_vt_plane(t0_tile, kVDatBase1, s_VT1_fp4);
        }
    };

    // 2. Main KV-tile loop (Bc = 64 tokens per iteration!)
    for (uint32_t t0 = loop_min; t0 < loop_max; t0 += kBc) {
        // 2a. Vectorized full-warp K + V-scale loads + non-aliased V nibbles (ZERO stack arrays!)
        for (uint32_t tg = warp; tg < 8u; tg += kWarps) {
            const uint32_t kt0 = tg * 8u;
            auto t_ok = [&](uint32_t t) -> bool { return (t0 + kt0 + t) < loop_max; };
            auto k_base = [&](uint32_t t) -> std::size_t {
                return (static_cast<std::size_t>(t0 + kt0 + t) * n_kv_heads + kv_h) * h_words_k;
            };
            auto v_base = [&](uint32_t t) -> std::size_t {
                return (static_cast<std::size_t>(t0 + kt0 + t) * n_kv_heads + kv_h) * h_words_v;
            };

            if constexpr (KV_DT == 10u) {
                constexpr uint32_t kChunkU4 = kKChunkH >> 3u;
                if constexpr (kChunkU4 == 16u) {
                    const uint32_t sub_t = lane >> 4u;
                    const uint32_t w4    = lane & 15u;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const uint32_t t = p * 2u + sub_t;
                        *reinterpret_cast<uint4*>(&s_Kh[kt0 + t][w4 << 3u]) =
                            t_ok(t) ? __ldg(reinterpret_cast<const uint4*>(K + k_base(t)) + w4) : make_uint4(0u, 0u, 0u, 0u);
                    }
                } else if constexpr (kChunkU4 == 8u) {
                    const uint32_t sub_t = lane >> 3u;
                    const uint32_t w4    = lane & 7u;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 2u; ++p) {
                        const uint32_t t = p * 4u + sub_t;
                        *reinterpret_cast<uint4*>(&s_Kh[kt0 + t][w4 << 3u]) =
                            t_ok(t) ? __ldg(reinterpret_cast<const uint4*>(K + k_base(t)) + w4) : make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        *reinterpret_cast<uint4*>(&s_Kh[kt0 + t][lane << 3u]) =
                            t_ok(t) ? __ldg(reinterpret_cast<const uint4*>(K + k_base(t)) + lane) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            } else if constexpr (KV_DT == 9u) {
                if constexpr (kKScW9 == 2u) {
                    if (lane < 16u) {
                        const uint32_t t  = lane >> 1u;
                        const uint32_t sw = lane & 1u;
                        const uint32_t wv = t_ok(t) ? __ldg(K + k_base(t) + sw) : 0u;
                        s_ksc[kt0 + t][sw * 2u + 0u] = sm120_f16_to_f32(static_cast<uint16_t>(wv & 0xFFFFu));
                        s_ksc[kt0 + t][sw * 2u + 1u] = sm120_f16_to_f32(static_cast<uint16_t>(wv >> 16u));
                    }
                } else if constexpr (kKScW9 == 1u) {
                    if (lane < 8u) {
                        const uint32_t wv = t_ok(lane) ? __ldg(K + k_base(lane)) : 0u;
                        s_ksc[kt0 + lane][0u] = sm120_f16_to_f32(static_cast<uint16_t>(wv & 0xFFFFu));
                        s_ksc[kt0 + lane][1u] = sm120_f16_to_f32(static_cast<uint16_t>(wv >> 16u));
                    }
                } else if constexpr (kKScW9 == 4u) {
                    const uint32_t t  = lane >> 2u;
                    const uint32_t sw = lane & 3u;
                    const uint32_t wv = t_ok(t) ? __ldg(K + k_base(t) + sw) : 0u;
                    s_ksc[kt0 + t][sw * 2u + 0u] = sm120_f16_to_f32(static_cast<uint16_t>(wv & 0xFFFFu));
                    s_ksc[kt0 + t][sw * 2u + 1u] = sm120_f16_to_f32(static_cast<uint16_t>(wv >> 16u));
                } else {
                    #pragma unroll
                    for (uint32_t p = 0u; p < 2u; ++p) {
                        const uint32_t t  = p * 4u + (lane >> 3u);
                        const uint32_t sw = lane & 7u;
                        const uint32_t wv = t_ok(t) ? __ldg(K + k_base(t) + sw) : 0u;
                        s_ksc[kt0 + t][sw * 2u + 0u] = sm120_f16_to_f32(static_cast<uint16_t>(wv & 0xFFFFu));
                        s_ksc[kt0 + t][sw * 2u + 1u] = sm120_f16_to_f32(static_cast<uint16_t>(wv >> 16u));
                    }
                }
                if constexpr (HD == 128u) {
                    const uint32_t sub_t = lane >> 4u;
                    const uint32_t w2    = lane & 15u;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const uint32_t t = p * 2u + sub_t;
                        *reinterpret_cast<uint2*>(&s_Ki8[kt0 + t][w2 << 3u]) =
                            t_ok(t) ? __ldg(reinterpret_cast<const uint2*>(K + k_base(t) + kKScW9) + w2) : make_uint2(0u, 0u);
                    }
                } else if constexpr (HD == 256u) {
                    const uint32_t sub_t = lane >> 4u;
                    const uint32_t w4    = lane & 15u;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const uint32_t t = p * 2u + sub_t;
                        *reinterpret_cast<uint4*>(&s_Ki8[kt0 + t][w4 << 4u]) =
                            t_ok(t) ? __ldg(reinterpret_cast<const uint4*>(K + k_base(t) + kKScW9) + w4) : make_uint4(0u, 0u, 0u, 0u);
                    }
                } else if constexpr (HD == 512u) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        *reinterpret_cast<uint4*>(&s_Ki8[kt0 + t][lane << 4u]) =
                            t_ok(t) ? __ldg(reinterpret_cast<const uint4*>(K + k_base(t) + kKScW9) + lane) : make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    const uint32_t sub_t = lane >> 4u;
                    const uint32_t w1    = lane & 15u;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const uint32_t t = p * 2u + sub_t;
                        *reinterpret_cast<uint32_t*>(&s_Ki8[kt0 + t][w1 << 2u]) =
                            t_ok(t) ? __ldg(K + k_base(t) + kKScW9 + w1) : 0u;
                    }
                }
            } else {
                if (lane < 8u) {
                    s_ksc[kt0 + lane][0u] = t_ok(lane) ? __uint_as_float(__ldg(K + k_base(lane))) : 0.0f;
                }
                if constexpr (kVScW == 2u) {
                    if (lane < 16u) {
                        const uint32_t t  = lane >> 1u;
                        const uint32_t sw = lane & 1u;
                        s_K_sf[kt0 + t][sw] = t_ok(t) ? __ldg(K + k_base(t) + 1u + sw) : 0u;
                    }
                } else if constexpr (kVScW == 1u) {
                    if (lane < 8u) s_K_sf[kt0 + lane][0u] = t_ok(lane) ? __ldg(K + k_base(lane) + 1u) : 0u;
                } else if constexpr (kVScW == 4u) {
                    const uint32_t t  = lane >> 2u;
                    const uint32_t sw = lane & 3u;
                    s_K_sf[kt0 + t][sw] = t_ok(t) ? __ldg(K + k_base(t) + 1u + sw) : 0u;
                } else {
                    #pragma unroll
                    for (uint32_t p = 0u; p < 2u; ++p) {
                        const uint32_t t  = p * 4u + (lane >> 3u);
                        const uint32_t sw = lane & 7u;
                        s_K_sf[kt0 + t][sw] = t_ok(t) ? __ldg(K + k_base(t) + 1u + sw) : 0u;
                    }
                }
                if constexpr (HD == 128u) {
                    const uint32_t sub_t = lane >> 4u;
                    const uint32_t dw    = lane & 15u;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const uint32_t t = p * 2u + sub_t;
                        s_Kfp4[kt0 + t][dw] = t_ok(t) ? __ldg(K + k_base(t) + 1u + kVScW + dw) : 0u;
                    }
                } else if constexpr (HD == 64u) {
                    const uint32_t sub_t = lane >> 3u;
                    const uint32_t dw    = lane & 7u;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 2u; ++p) {
                        const uint32_t t = p * 4u + sub_t;
                        s_Kfp4[kt0 + t][dw] = t_ok(t) ? __ldg(K + k_base(t) + 1u + kVScW + dw) : 0u;
                    }
                } else {
                    for (uint32_t dw = lane; dw < kVDataW; dw += 32u) {
                        #pragma unroll
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            s_Kfp4[kt0 + t][dw] = t_ok(t) ? __ldg(K + k_base(t) + 1u + kVScW + dw) : 0u;
                        }
                    }
                }
            }

            // Load V scales s_vsc[b][kt0 + t] = g_t * ue4m3(s_{t,b})
            if constexpr (kNBlk16 == 8u) {
                const uint32_t t  = lane >> 2u;
                const uint32_t bp = lane & 3u;
                const uint32_t b0 = bp << 1u;
                if (t_ok(t)) {
                    const std::size_t vbt = v_base(t);
                    const float gt = __uint_as_float(__ldg(V + vbt));
                    const uint32_t sw = __ldg(V + vbt + 1u + (bp >> 1u));
                    const uint32_t pair_u = (sw >> ((bp & 1u) * 16u)) & 0x7F7Fu;
                    const uint16_t e4_pair = static_cast<uint16_t>(
                        min(pair_u & 0x7Fu, 0x7Eu) | (min((pair_u >> 8u) & 0x7Fu, 0x7Eu) << 8u));
                    uint32_t h2 = 0u;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e4_pair));
                    const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                    s_vsc[b0][kt0 + t]      = gt * sf2.x;
                    s_vsc[b0 + 1u][kt0 + t] = gt * sf2.y;
                    if constexpr ((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) {
                        const uint32_t sw1 = __ldg(V + vbt + 1u + kVScW + (bp >> 1u));
                        const uint32_t p1_u = (sw1 >> ((bp & 1u) * 16u)) & ((E0M3_MODE == 3) ? 0xFFFFu : 0x7F7Fu);
                        const uint16_t e4_1 = static_cast<uint16_t>(
                            ((p1_u & 0x80u) | min(p1_u & 0x7Fu, 0x7Eu)) |
                            ((((p1_u >> 8u) & 0x80u) | min((p1_u >> 8u) & 0x7Fu, 0x7Eu)) << 8u));
                        uint32_t h2_1 = 0u;
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_1) : "h"(e4_1));
                        const float2 sf2_1 = __half22float2(*reinterpret_cast<const __half2*>(&h2_1));
                        const float gt1 = (E0M3_MODE == 3) ? (gt * 7.0f) : (gt * 0.0625f);
                        s_vsc1[b0][kt0 + t]      = gt1 * sf2_1.x;
                        s_vsc1[b0 + 1u][kt0 + t] = gt1 * sf2_1.y;
                    }
                } else {
                    s_vsc[b0][kt0 + t]      = 0.0f;
                    s_vsc[b0 + 1u][kt0 + t] = 0.0f;
                    if constexpr ((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) {
                        s_vsc1[b0][kt0 + t]      = 0.0f;
                        s_vsc1[b0 + 1u][kt0 + t] = 0.0f;
                    }
                }
            } else if constexpr (kNBlk16 == 4u) {
                if (lane < 16u) {
                    const uint32_t t  = lane >> 1u;
                    const uint32_t bp = lane & 1u;
                    const uint32_t b0 = bp << 1u;
                    if (t_ok(t)) {
                        const std::size_t vbt = v_base(t);
                        const float gt = __uint_as_float(__ldg(V + vbt));
                        const uint32_t sw = __ldg(V + vbt + 1u);
                        const uint32_t pair_u = (sw >> (bp * 16u)) & 0x7F7Fu;
                        const uint16_t e4_pair = static_cast<uint16_t>(
                            min(pair_u & 0x7Fu, 0x7Eu) | (min((pair_u >> 8u) & 0x7Fu, 0x7Eu) << 8u));
                        uint32_t h2 = 0u;
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e4_pair));
                        const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                        s_vsc[b0][kt0 + t]      = gt * sf2.x;
                        s_vsc[b0 + 1u][kt0 + t] = gt * sf2.y;
                        if constexpr ((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) {
                            const uint32_t sw1 = __ldg(V + vbt + 1u + kVScW);
                            const uint32_t p1_u = (sw1 >> (bp * 16u)) & ((E0M3_MODE == 3) ? 0xFFFFu : 0x7F7Fu);
                            const uint16_t e4_1 = static_cast<uint16_t>(
                                ((p1_u & 0x80u) | min(p1_u & 0x7Fu, 0x7Eu)) |
                                ((((p1_u >> 8u) & 0x80u) | min((p1_u >> 8u) & 0x7Fu, 0x7Eu)) << 8u));
                            uint32_t h2_1 = 0u;
                            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_1) : "h"(e4_1));
                            const float2 sf2_1 = __half22float2(*reinterpret_cast<const __half2*>(&h2_1));
                            const float gt1 = (E0M3_MODE == 3) ? (gt * 7.0f) : (gt * 0.0625f);
                            s_vsc1[b0][kt0 + t]      = gt1 * sf2_1.x;
                            s_vsc1[b0 + 1u][kt0 + t] = gt1 * sf2_1.y;
                        }
                    } else {
                        s_vsc[b0][kt0 + t]      = 0.0f;
                        s_vsc[b0 + 1u][kt0 + t] = 0.0f;
                        if constexpr ((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) {
                            s_vsc1[b0][kt0 + t]      = 0.0f;
                            s_vsc1[b0 + 1u][kt0 + t] = 0.0f;
                        }
                    }
                }
            } else {
                if (lane < kNBlk16) {
                    const uint32_t sc_w  = lane >> 2u;
                    const uint32_t sc_sh = (lane & 3u) * 8u;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        if (t_ok(t)) {
                            const std::size_t vbt = v_base(t);
                            const float gt = __uint_as_float(__ldg(V + vbt));
                            const uint32_t sw = __ldg(V + vbt + 1u + sc_w);
                            s_vsc[lane][kt0 + t] = gt * sm120_fp8_e4m3_pos_to_f32((sw >> sc_sh) & 0x7Fu);
                            if constexpr ((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) {
                                const uint32_t sw1 = __ldg(V + vbt + 1u + kVScW + sc_w);
                                if constexpr (E0M3_MODE == 3) {
                                    s_vsc1[lane][kt0 + t] = (gt * 7.0f) * sm120_fp8_e4m3_signed_to_f32((sw1 >> sc_sh) & 0xFFu);
                                } else {
                                    s_vsc1[lane][kt0 + t] = (gt * 0.0625f) * sm120_fp8_e4m3_pos_to_f32((sw1 >> sc_sh) & 0x7Fu);
                                }
                            }
                        } else {
                            s_vsc[lane][kt0 + t] = 0.0f;
                            if constexpr ((E0M3_MODE == 2 && kKeepVT1) || E0M3_MODE == 3) s_vsc1[lane][kt0 + t] = 0.0f;
                        }
                    }
                }
            }
        }
        if constexpr (!kAliasKV) {
            load_vt_fp4(t0);
        }
        __syncthreads();

        // 2b. QK^T -> sf_acc[8][kRowStride]
        float sf_acc[8][kRowStride];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            sf_acc[nt][0] = 0.0f; sf_acc[nt][1] = 0.0f;
            if constexpr (HAS_R1) { sf_acc[nt][2] = 0.0f; sf_acc[nt][3] = 0.0f; }
        }

        if constexpr (KV_DT == 10u) {
            constexpr uint32_t kKkStepCntH = (HD >> 4u) / kDWarps;
            const uint32_t a_col_h = (lane >> 4u) << 3u;
            const uint32_t k_col_h = ((lane >> 3u) & 1u) << 3u;
            const uint32_t k_row_p = ((lane >> 4u) << 3u) + (lane & 7u);
            auto mma_h_pair = [&](uint32_t nt, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                  uint32_t l0_r, uint32_t l1_r, uint32_t l2_r, uint32_t l3_r,
                                  uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
                if constexpr (HAS_R1) {
                    sm120_mma_m16n8k16_f16(sf_acc[nt][0], sf_acc[nt][1], sf_acc[nt][2], sf_acc[nt][3], a0, a1, a2, a3, b0, b1);
                    sm120_mma_m16n8k16_f16(sf_acc[nt][0], sf_acc[nt][1], sf_acc[nt][2], sf_acc[nt][3], l0_r, l1_r, l2_r, l3_r, b0, b1);
                    sm120_mma_m16n8k16_f16(sf_acc[nt+1u][0], sf_acc[nt+1u][1], sf_acc[nt+1u][2], sf_acc[nt+1u][3], a0, a1, a2, a3, b2, b3);
                    sm120_mma_m16n8k16_f16(sf_acc[nt+1u][0], sf_acc[nt+1u][1], sf_acc[nt+1u][2], sf_acc[nt+1u][3], l0_r, l1_r, l2_r, l3_r, b2, b3);
                } else {
                    float s2 = 0.0f, s3 = 0.0f;
                    sm120_mma_m16n8k16_f16(sf_acc[nt][0], sf_acc[nt][1], s2, s3, a0, a1, a2, a3, b0, b1);
                    sm120_mma_m16n8k16_f16(sf_acc[nt][0], sf_acc[nt][1], s2, s3, l0_r, l1_r, l2_r, l3_r, b0, b1);
                    sm120_mma_m16n8k16_f16(sf_acc[nt+1u][0], sf_acc[nt+1u][1], s2, s3, a0, a1, a2, a3, b2, b3);
                    sm120_mma_m16n8k16_f16(sf_acc[nt+1u][0], sf_acc[nt+1u][1], s2, s3, l0_r, l1_r, l2_r, l3_r, b2, b3);
                }
            };
            if constexpr (HD == 512u) {
                if (warp < 4u) {
                    const uint32_t kk_beg = warp * 64u;
                    #pragma unroll
                    for (uint32_t kks = 0u; kks < 4u; ++kks) {
                        const uint32_t kk = kk_beg + (kks << 4u);
                        uint32_t a0, a1, a2, a3, l0_r, l1_r, l2_r, l3_r;
                        sm120_ldmatrix_x4(a0, a1, a2, a3, &s_Qh_hi[a_ld_row][kk + a_col_h]);
                        sm120_ldmatrix_x4(l0_r, l1_r, l2_r, l3_r, &s_Qh_lo[a_ld_row][kk + a_col_h]);
                        #pragma unroll
                        for (uint32_t nt = 0u; nt < 8u; nt += 2u) {
                            uint32_t b0, b1, b2, b3;
                            sm120_ldmatrix_x4(b0, b1, b2, b3, &s_Kh[nt * 8u + k_row_p][kk + k_col_h]);
                            mma_h_pair(nt, a0, a1, a2, a3, l0_r, l1_r, l2_r, l3_r, b0, b1, b2, b3);
                        }
                    }
                }
                __syncthreads();
                {
                    const uint32_t kt0 = warp * 8u;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        const uint32_t tk = t0 + kt0 + t;
                        const std::size_t kb = (static_cast<std::size_t>(tk) * n_kv_heads + kv_h) * h_words_k;
                        *reinterpret_cast<uint4*>(&s_Kh[kt0 + t][lane << 3u]) =
                            (tk < loop_max) ? __ldg(reinterpret_cast<const uint4*>(K + kb) + 32u + lane) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
                if (warp >= 4u) {
                    const uint32_t kk_local = (warp - 4u) * 64u;
                    const uint32_t kk_q     = warp * 64u;
                    #pragma unroll
                    for (uint32_t kks = 0u; kks < 4u; ++kks) {
                        const uint32_t kkl = kk_local + (kks << 4u);
                        const uint32_t kkq = kk_q     + (kks << 4u);
                        uint32_t a0, a1, a2, a3, l0_r, l1_r, l2_r, l3_r;
                        sm120_ldmatrix_x4(a0, a1, a2, a3, &s_Qh_hi[a_ld_row][kkq + a_col_h]);
                        sm120_ldmatrix_x4(l0_r, l1_r, l2_r, l3_r, &s_Qh_lo[a_ld_row][kkq + a_col_h]);
                        #pragma unroll
                        for (uint32_t nt = 0u; nt < 8u; nt += 2u) {
                            uint32_t b0, b1, b2, b3;
                            sm120_ldmatrix_x4(b0, b1, b2, b3, &s_Kh[nt * 8u + k_row_p][kkl + k_col_h]);
                            mma_h_pair(nt, a0, a1, a2, a3, l0_r, l1_r, l2_r, l3_r, b0, b1, b2, b3);
                        }
                    }
                }
            } else {
                const uint32_t kk_beg = warp * (HD / kDWarps);
                #pragma unroll
                for (uint32_t kks = 0u; kks < kKkStepCntH; ++kks) {
                    const uint32_t kk = kk_beg + (kks << 4u);
                    uint32_t a0, a1, a2, a3, l0_r, l1_r, l2_r, l3_r;
                    sm120_ldmatrix_x4(a0, a1, a2, a3, &s_Qh_hi[a_ld_row][kk + a_col_h]);
                    sm120_ldmatrix_x4(l0_r, l1_r, l2_r, l3_r, &s_Qh_lo[a_ld_row][kk + a_col_h]);
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 8u; nt += 2u) {
                        uint32_t b0, b1, b2, b3;
                        sm120_ldmatrix_x4(b0, b1, b2, b3, &s_Kh[nt * 8u + k_row_p][kk + k_col_h]);
                        mma_h_pair(nt, a0, a1, a2, a3, l0_r, l1_r, l2_r, l3_r, b0, b1, b2, b3);
                    }
                }
            }
        } else if constexpr (KV_DT == 9u) {
            constexpr uint32_t kKkStepCnt = (HD >> 5u) / kDWarps;
            const uint32_t kk_beg = warp * (HD / kDWarps);
            const uint32_t k_row_p = ((lane >> 4u) << 3u) + (lane & 7u);
            #pragma unroll
            for (uint32_t kks = 0u; kks < kKkStepCnt; ++kks) {
                const uint32_t kk = kk_beg + (kks << 5u);
                uint32_t a0, a1, a2, a3, a0l, a1l, a2l, a3l;
                sm120_ldmatrix_x4(a0, a1, a2, a3, &s_Qi8[a_ld_row][kk + a_ld_col_off]);
                sm120_ldmatrix_x4(a0l, a1l, a2l, a3l, &s_Qi8_lo[a_ld_row][kk + a_ld_col_off]);
                const uint32_t b32 = kk >> 5u;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; nt += 2u) {
                    uint32_t b0, b1, b2, b3;
                    sm120_ldmatrix_x4(b0, b1, b2, b3, &s_Ki8[nt * 8u + k_row_p][kk + k_ld_col_off]);
                    #pragma unroll
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        const uint32_t nti = nt + sub;
                        const uint32_t bx0 = (sub == 0u) ? b0 : b2;
                        const uint32_t bx1 = (sub == 0u) ? b1 : b3;
                        int32_t sb[4] = {0, 0, 0, 0};
                        int32_t sbl[4] = {0, 0, 0, 0};
                        sm120_mma_m16n8k32_s8(sb[0], sb[1], sb[2], sb[3], a0, a1, a2, a3, bx0, bx1);
                        sm120_mma_m16n8k32_s8(sbl[0], sbl[1], sbl[2], sbl[3], a0l, a1l, a2l, a3l, bx0, bx1);
                        const uint32_t c0 = nti * 8u + (tig << 1u);
                        const float ks0 = s_ksc[c0][b32];
                        const float ks1 = s_ksc[c0 + 1u][b32];
                        sf_acc[nti][0] = fmaf(fmaf(static_cast<float>(sbl[0]), 1.0f/128.0f, static_cast<float>(sb[0])), ks0, sf_acc[nti][0]);
                        sf_acc[nti][1] = fmaf(fmaf(static_cast<float>(sbl[1]), 1.0f/128.0f, static_cast<float>(sb[1])), ks1, sf_acc[nti][1]);
                        if constexpr (HAS_R1) {
                            sf_acc[nti][2] = fmaf(fmaf(static_cast<float>(sbl[2]), 1.0f/128.0f, static_cast<float>(sb[2])), ks0, sf_acc[nti][2]);
                            sf_acc[nti][3] = fmaf(fmaf(static_cast<float>(sbl[3]), 1.0f/128.0f, static_cast<float>(sb[3])), ks1, sf_acc[nti][3]);
                        }
                    }
                }
            }
        } else {
            // KV_DT == 5: Native SM120 OMMA.SF.16864 6-plane 18-bit Q x raw NVFP4 K (ZERO unpack!)
            constexpr uint32_t kTotalKb = HD >> 6u;
            const uint32_t sfa_row = r0_w + ((tig & 1u) << 3u);
            if (warp < kTotalKb) {
                const uint32_t kb = warp;
                const uint32_t kw = kb << 3u;
                const uint32_t sfa = (HAS_R1 || ((tig & 1u) == 0u)) ? s_Q_sf[sfa_row][kb] : 0u;
                auto run_dec_qp = [&](uint32_t (*s_Qp)[kFp4LdmW], bool do_scale) {
                    const uint32_t a0 = s_Qp[r0_w][kw + tig], a1 = HAS_R1 ? s_Qp[r1_w][kw + tig] : 0u;
                    const uint32_t a2 = s_Qp[r0_w][kw + 4u + tig], a3 = HAS_R1 ? s_Qp[r1_w][kw + 4u + tig] : 0u;
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 8u; ++nt) {
                        const uint32_t kr  = nt * 8u + grp;
                        const uint32_t b0  = s_Kfp4[kr][kw + tig];
                        const uint32_t b1  = s_Kfp4[kr][kw + 4u + tig];
                        const uint32_t sfb = s_K_sf[kr][kb];
                        if (do_scale) {
                            sf_acc[nt][0] *= 0.125f; sf_acc[nt][1] *= 0.125f;
                            if constexpr (HAS_R1) { sf_acc[nt][2] *= 0.125f; sf_acc[nt][3] *= 0.125f; }
                        }
                        if constexpr (HAS_R1) {
                            fa2_mma_m16n8k64_e2m1(sf_acc[nt][0], sf_acc[nt][1], sf_acc[nt][2], sf_acc[nt][3],
                                                  a0, a1, a2, a3, b0, b1, sfa, sfb);
                        } else {
                            float d2 = 0.0f, d3 = 0.0f;
                            fa2_mma_m16n8k64_e2m1(sf_acc[nt][0], sf_acc[nt][1], d2, d3,
                                                  a0, a1, a2, a3, b0, b1, sfa, sfb);
                        }
                    }
                };
                run_dec_qp(s_Qfp4_5, false);
                run_dec_qp(s_Qfp4_4, true);
                run_dec_qp(s_Qfp4_3, true);
                run_dec_qp(s_Qfp4_2, true);
                run_dec_qp(s_Qfp4_1, true);
                run_dec_qp(s_Qfp4_0, true);
            }
        }

        // 2c. Cross-D-warp QK partial-sum reduction (reuses dead s_K region, zero bank conflicts!)
        __syncthreads();
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            s_S_red[warp][nt * kRowStride + 0u][lane] = sf_acc[nt][0];
            s_S_red[warp][nt * kRowStride + 1u][lane] = sf_acc[nt][1];
            if constexpr (HAS_R1) {
                s_S_red[warp][nt * kRowStride + 2u][lane] = sf_acc[nt][2];
                s_S_red[warp][nt * kRowStride + 3u][lane] = sf_acc[nt][3];
            }
        }
        __syncthreads();

        float rmax0 = -3.402823466e+38f;
        float rmax1 = -3.402823466e+38f;
        constexpr uint32_t kActiveKW = (KV_DT == 5u && (HD >> 6u) < kDWarps) ? (HD >> 6u) : kDWarps;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < kActiveKW; ++w) {
                v00 += s_S_red[w][nt * kRowStride + 0u][lane];
                v01 += s_S_red[w][nt * kRowStride + 1u][lane];
                if constexpr (HAS_R1) {
                    v10 += s_S_red[w][nt * kRowStride + 2u][lane];
                    v11 += s_S_red[w][nt * kRowStride + 3u][lane];
                }
            }
            const uint32_t c0 = nt * 8u + (tig << 1u);
            const uint32_t c1 = c0 + 1u;
            if constexpr (KV_DT == 5u) {
                const float ks0 = s_ksc[c0][0u];
                const float ks1 = s_ksc[c1][0u];
                v00 *= qsc0_s * ks0; v01 *= qsc0_s * ks1;
                if constexpr (HAS_R1) { v10 *= qsc1_s * ks0; v11 *= qsc1_s * ks1; }
            } else {
                v00 *= qsc0_s; v01 *= qsc0_s;
                if constexpr (HAS_R1) { v10 *= qsc1_s; v11 *= qsc1_s; }
            }
            if (use_softcap) {
                v00 = logit_softcap * tanhf(v00 / logit_softcap);
                v01 = logit_softcap * tanhf(v01 / logit_softcap);
                if constexpr (HAS_R1) {
                    v10 = logit_softcap * tanhf(v10 / logit_softcap);
                    v11 = logit_softcap * tanhf(v11 / logit_softcap);
                }
            }
            const uint32_t tk0 = t0 + c0;
            const uint32_t tk1 = t0 + c1;
            const bool m00 = valid0 && (tk0 >= min_kv0 && tk0 < max_kv0 && tk0 < loop_max);
            const bool m01 = valid0 && (tk1 >= min_kv0 && tk1 < max_kv0 && tk1 < loop_max);
            sf_acc[nt][0] = m00 ? v00 : -3.402823466e+38f;
            sf_acc[nt][1] = m01 ? v01 : -3.402823466e+38f;
            rmax0 = fmaxf(rmax0, fmaxf(sf_acc[nt][0], sf_acc[nt][1]));
            if constexpr (HAS_R1) {
                const bool m10 = valid1 && (tk0 >= min_kv1 && tk0 < max_kv1 && tk0 < loop_max);
                const bool m11 = valid1 && (tk1 >= min_kv1 && tk1 < max_kv1 && tk1 < loop_max);
                sf_acc[nt][2] = m10 ? v10 : -3.402823466e+38f;
                sf_acc[nt][3] = m11 ? v11 : -3.402823466e+38f;
                rmax1 = fmaxf(rmax1, fmaxf(sf_acc[nt][2], sf_acc[nt][3]));
            }
        }

        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        if constexpr (HAS_R1) {
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
        }

        float a0_scale = 1.0f, a1_scale = 1.0f;
        {
            float rsum = 0.0f;
            if (valid0 && rmax0 > -1.0e30f) {
                const float m_new = fmaxf(m0, rmax0);
                a0_scale = (m0 > -1.0e30f) ? (use_softcap ? expf(m0 - m_new) : fa2_exp2_approx(m0 - m_new)) : 0.0f;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    const float p0 = (sf_acc[nt][0] > -1.0e30f) ? (use_softcap ? expf(sf_acc[nt][0] - m_new) : fa2_exp2_approx(sf_acc[nt][0] - m_new)) : 0.0f;
                    const float p1 = (sf_acc[nt][1] > -1.0e30f) ? (use_softcap ? expf(sf_acc[nt][1] - m_new) : fa2_exp2_approx(sf_acc[nt][1] - m_new)) : 0.0f;
                    sf_acc[nt][0] = p0; sf_acc[nt][1] = p1;
                    rsum += p0 + p1;
                }
                m0 = m_new;
            } else {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) { sf_acc[nt][0] = 0.0f; sf_acc[nt][1] = 0.0f; }
            }
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            if (valid0) l0 = l0 * a0_scale + rsum;
        }
        if constexpr (HAS_R1) {
            float rsum = 0.0f;
            if (valid1 && rmax1 > -1.0e30f) {
                const float m_new = fmaxf(m1, rmax1);
                a1_scale = (m1 > -1.0e30f) ? (use_softcap ? expf(m1 - m_new) : fa2_exp2_approx(m1 - m_new)) : 0.0f;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    const float p0 = (sf_acc[nt][2] > -1.0e30f) ? (use_softcap ? expf(sf_acc[nt][2] - m_new) : fa2_exp2_approx(sf_acc[nt][2] - m_new)) : 0.0f;
                    const float p1 = (sf_acc[nt][3] > -1.0e30f) ? (use_softcap ? expf(sf_acc[nt][3] - m_new) : fa2_exp2_approx(sf_acc[nt][3] - m_new)) : 0.0f;
                    sf_acc[nt][2] = p0; sf_acc[nt][3] = p1;
                    rsum += p0 + p1;
                }
                m1 = m_new;
            } else {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) { sf_acc[nt][2] = 0.0f; sf_acc[nt][3] = 0.0f; }
            }
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            if (valid1) l1 = l1 * a1_scale + rsum;
        }

        float p0_lo[8], p0_hi[8];
        float p1_lo[HAS_R1 ? 8u : 1u], p1_hi[HAS_R1 ? 8u : 1u];
        fa2_transpose_p4_lanes(sf_acc[0][0], sf_acc[0][1], sf_acc[1][0], sf_acc[1][1],
                               sf_acc[2][0], sf_acc[2][1], sf_acc[3][0], sf_acc[3][1], tig, p0_lo);
        fa2_transpose_p4_lanes(sf_acc[4][0], sf_acc[4][1], sf_acc[5][0], sf_acc[5][1],
                               sf_acc[6][0], sf_acc[6][1], sf_acc[7][0], sf_acc[7][1], tig, p0_hi);
        if constexpr (HAS_R1) {
            fa2_transpose_p4_lanes(sf_acc[0][2], sf_acc[0][3], sf_acc[1][2], sf_acc[1][3],
                                   sf_acc[2][2], sf_acc[2][3], sf_acc[3][2], sf_acc[3][3], tig, p1_lo);
            fa2_transpose_p4_lanes(sf_acc[4][2], sf_acc[4][3], sf_acc[5][2], sf_acc[5][3],
                                   sf_acc[6][2], sf_acc[6][3], sf_acc[7][2], sf_acc[7][3], tig, p1_hi);
        }

        if (a0_scale != 1.0f) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) { o_acc[nt][0] *= a0_scale; o_acc[nt][1] *= a0_scale; }
        }
        if constexpr (HAS_R1) {
            if (a1_scale != 1.0f) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) { o_acc[nt][2] *= a1_scale; o_acc[nt][3] *= a1_scale; }
            }
        }

        if constexpr (kAliasKV) {
            __syncthreads();
            load_vt_fp4(t0);
            __syncthreads();
        }

        // 2d. Native Blackwell OMMA.SF.16864 Quad-P (4 residual E2M1 planes, IEEE __frcp_rn, ~15-bit P)
        // on RAW UNTOUCHED packed E2M1 V nibbles!
        constexpr uint32_t kUnitSfb = 0x38383838u;
        const uint32_t v_lo_off = tig << 3u;
        const uint32_t v_hi_off = 32u + (tig << 3u);

        auto quant_row_4p = [&](const float p_lo[8], const float p_hi[8],
                                const float4& vl0, const float4& vl1,
                                const float4& vh0, const float4& vh1,
                                uint32_t& a_lo0, uint32_t& a_hi0,
                                uint32_t& a_lo1, uint32_t& a_hi1,
                                uint32_t& a_lo2, uint32_t& a_hi2,
                                uint32_t& a_lo3, uint32_t& a_hi3,
                                uint32_t& sfa_row, float& outer_sc) {
            float xl[8] = {
                p_lo[0]*vl0.x, p_lo[1]*vl0.y, p_lo[2]*vl0.z, p_lo[3]*vl0.w,
                p_lo[4]*vl1.x, p_lo[5]*vl1.y, p_lo[6]*vl1.z, p_lo[7]*vl1.w
            };
            float xh[8] = {
                p_hi[0]*vh0.x, p_hi[1]*vh0.y, p_hi[2]*vh0.z, p_hi[3]*vh0.w,
                p_hi[4]*vh1.x, p_hi[5]*vh1.y, p_hi[6]*vh1.z, p_hi[7]*vh1.w
            };
            float m_lo = fmaxf(fmaxf(fmaxf(xl[0], xl[1]), fmaxf(xl[2], xl[3])),
                               fmaxf(fmaxf(xl[4], xl[5]), fmaxf(xl[6], xl[7])));
            float m_hi = fmaxf(fmaxf(fmaxf(xh[0], xh[1]), fmaxf(xh[2], xh[3])),
                               fmaxf(fmaxf(xh[4], xh[5]), fmaxf(xh[6], xh[7])));
            m_lo = fmaxf(m_lo, __shfl_xor_sync(0xFFFFFFFFu, m_lo, 1));
            m_hi = fmaxf(m_hi, __shfl_xor_sync(0xFFFFFFFFu, m_hi, 1));
            float row_max = fmaxf(m_lo, m_hi);
            row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));

            const bool nz = (row_max > 1.0e-28f);
            outer_sc = nz ? (row_max * (1.0f / (448.0f * 4.0f))) : 0.0f;
            const float inv_row = nz ? (448.0f * fa2_rcp_approx(row_max)) : 0.0f;
            uint32_t b_lo = 0u, b_hi = 0u;
            float q_lo = 0.0f, q_hi = 0.0f;
            fa2_pack2_ue4m3_decode(m_lo * inv_row, m_hi * inv_row, b_lo, b_hi, q_lo, q_hi);
            const uint32_t sp_me = b_lo | (b_hi << 16u);
            const uint32_t sp_ot = __shfl_xor_sync(0xFFFFFFFFu, sp_me, 2);
            sfa_row = (tig < 2u) ? (sp_me | (sp_ot << 8u)) : (sp_ot | (sp_me << 8u));

            const float qmul_lo = (nz && q_lo > 0.0f) ? (4.0f * inv_row * fa2_rcp_approx(q_lo)) : 0.0f;
            const float qmul_hi = (nz && q_hi > 0.0f) ? (4.0f * inv_row * fa2_rcp_approx(q_hi)) : 0.0f;
            auto quant_h = [&](float x[8], float qmul, uint32_t& q0_w, uint32_t& q1_w, uint32_t& q2_w, uint32_t& q3_w) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) x[i] *= qmul;
                q0_w = fa2_pack8_e2m1_res(x);
                q1_w = fa2_pack8_e2m1_res(x);
                q2_w = fa2_pack8_e2m1_res(x);
                q3_w = fa2_pack8_e2m1(x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7]);
            };
            quant_h(xl, qmul_lo, a_lo0, a_lo1, a_lo2, a_lo3);
            quant_h(xh, qmul_hi, a_hi0, a_hi1, a_hi2, a_hi3);
        };

        #pragma unroll
        for (uint32_t bi = 0u; bi < kBPerWarp; ++bi) {
            const uint32_t b_blk = b_base + bi;
            const float4 vl0 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_lo_off]);
            const float4 vl1 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_lo_off + 4u]);
            const float4 vh0 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_hi_off]);
            const float4 vh1 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_hi_off + 4u]);

            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            uint32_t a0l = 0u, a1l = 0u, a2l = 0u, a3l = 0u;
            uint32_t a0t = 0u, a1t = 0u, a2t = 0u, a3t = 0u;
            uint32_t a0q = 0u, a1q = 0u, a2q = 0u, a3q = 0u;
            uint32_t sfa_r0 = 0u, sfa_r1 = 0u;
            float out_sc0 = 0.0f, out_sc1 = 0.0f;

            quant_row_4p(p0_lo, p0_hi, vl0, vl1, vh0, vh1, a0, a2, a0l, a2l, a0t, a2t, a0q, a2q, sfa_r0, out_sc0);
            if constexpr (HAS_R1) {
                quant_row_4p(p1_lo, p1_hi, vl0, vl1, vh0, vh1, a1, a3, a1l, a3l, a1t, a3t, a1q, a3q, sfa_r1, out_sc1);
            }
            const uint32_t sfa = (tig & 1u) ? sfa_r1 : sfa_r0;

            const uint32_t nt0 = bi * 2u;
            const uint32_t nt1 = nt0 + 1u;
            const uint32_t dc0 = (d_tile_base + nt0) * 8u + grp;
            const uint32_t dc1 = (d_tile_base + nt1) * 8u + grp;
            const uint32_t b00 = s_VT_fp4[dc0][tig];
            const uint32_t b01 = s_VT_fp4[dc0][4u + tig];
            const uint32_t b10 = s_VT_fp4[dc1][tig];
            const uint32_t b11 = s_VT_fp4[dc1][4u + tig];

            float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
            float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
            fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0q, a1q, a2q, a3q, b00, b01, sfa, kUnitSfb);
            fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0q, a1q, a2q, a3q, b10, b11, sfa, kUnitSfb);
            d00 *= 0.125f; d01 *= 0.125f; d10 *= 0.125f; d11 *= 0.125f;
            if constexpr (HAS_R1) { d02 *= 0.125f; d03 *= 0.125f; d12 *= 0.125f; d13 *= 0.125f; }
            fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0t, a1t, a2t, a3t, b00, b01, sfa, kUnitSfb);
            fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0t, a1t, a2t, a3t, b10, b11, sfa, kUnitSfb);
            d00 *= 0.125f; d01 *= 0.125f; d10 *= 0.125f; d11 *= 0.125f;
            if constexpr (HAS_R1) { d02 *= 0.125f; d03 *= 0.125f; d12 *= 0.125f; d13 *= 0.125f; }
            fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0l, a1l, a2l, a3l, b00, b01, sfa, kUnitSfb);
            fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0l, a1l, a2l, a3l, b10, b11, sfa, kUnitSfb);
            d00 *= 0.125f; d01 *= 0.125f; d10 *= 0.125f; d11 *= 0.125f;
            if constexpr (HAS_R1) { d02 *= 0.125f; d03 *= 0.125f; d12 *= 0.125f; d13 *= 0.125f; }
            fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01, sfa, kUnitSfb);
            fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11, sfa, kUnitSfb);

            if constexpr (kKeepVT1 && E0M3_MODE == 1) {
                const uint32_t c00 = s_VT1_fp4[dc0][tig];
                const uint32_t c01 = s_VT1_fp4[dc0][4u + tig];
                const uint32_t c10 = s_VT1_fp4[dc1][tig];
                const uint32_t c11 = s_VT1_fp4[dc1][4u + tig];
                float e00 = 0.0f, e01 = 0.0f, e02 = 0.0f, e03 = 0.0f;
                float e10 = 0.0f, e11 = 0.0f, e12 = 0.0f, e13 = 0.0f;
                fa2_mma_m16n8k64_e2m1(e00, e01, e02, e03, a0t, a1t, a2t, a3t, c00, c01, sfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(e10, e11, e12, e13, a0t, a1t, a2t, a3t, c10, c11, sfa, kUnitSfb);
                e00 *= 0.125f; e01 *= 0.125f; e10 *= 0.125f; e11 *= 0.125f;
                if constexpr (HAS_R1) { e02 *= 0.125f; e03 *= 0.125f; e12 *= 0.125f; e13 *= 0.125f; }
                fa2_mma_m16n8k64_e2m1(e00, e01, e02, e03, a0l, a1l, a2l, a3l, c00, c01, sfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(e10, e11, e12, e13, a0l, a1l, a2l, a3l, c10, c11, sfa, kUnitSfb);
                e00 *= 0.125f; e01 *= 0.125f; e10 *= 0.125f; e11 *= 0.125f;
                if constexpr (HAS_R1) { e02 *= 0.125f; e03 *= 0.125f; e12 *= 0.125f; e13 *= 0.125f; }
                fa2_mma_m16n8k64_e2m1(e00, e01, e02, e03, a0, a1, a2, a3, c00, c01, sfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(e10, e11, e12, e13, a0, a1, a2, a3, c10, c11, sfa, kUnitSfb);
                constexpr float kInv15 = 1.0f / 15.0f;
                d00 = fmaf(e00, kInv15, d00); d01 = fmaf(e01, kInv15, d01);
                d10 = fmaf(e10, kInv15, d10); d11 = fmaf(e11, kInv15, d11);
                if constexpr (HAS_R1) {
                    d02 = fmaf(e02, kInv15, d02); d03 = fmaf(e03, kInv15, d03);
                    d12 = fmaf(e12, kInv15, d12); d13 = fmaf(e13, kInv15, d13);
                }
            }

            o_acc[nt0][0] = fmaf(d00, out_sc0, o_acc[nt0][0]);
            o_acc[nt0][1] = fmaf(d01, out_sc0, o_acc[nt0][1]);
            o_acc[nt1][0] = fmaf(d10, out_sc0, o_acc[nt1][0]);
            o_acc[nt1][1] = fmaf(d11, out_sc0, o_acc[nt1][1]);
            if constexpr (HAS_R1) {
                o_acc[nt0][2] = fmaf(d02, out_sc1, o_acc[nt0][2]);
                o_acc[nt0][3] = fmaf(d03, out_sc1, o_acc[nt0][3]);
                o_acc[nt1][2] = fmaf(d12, out_sc1, o_acc[nt1][2]);
                o_acc[nt1][3] = fmaf(d13, out_sc1, o_acc[nt1][3]);
            }

            if constexpr (E0M3_MODE == 3) {
                const float4 zl0 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_lo_off]);
                const float4 zl1 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_lo_off + 4u]);
                const float4 zh0 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_hi_off]);
                const float4 zh1 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_hi_off + 4u]);
                auto dot_z = [&](const float p_lo[8], const float p_hi[8]) -> float {
                    float s = fmaf(p_lo[0], zl0.x, fmaf(p_lo[1], zl0.y, fmaf(p_lo[2], zl0.z, p_lo[3] * zl0.w)));
                    s = fmaf(p_lo[4], zl1.x, fmaf(p_lo[5], zl1.y, fmaf(p_lo[6], zl1.z, fmaf(p_lo[7], zl1.w, s))));
                    s = fmaf(p_hi[0], zh0.x, fmaf(p_hi[1], zh0.y, fmaf(p_hi[2], zh0.z, fmaf(p_hi[3], zh0.w, s))));
                    s = fmaf(p_hi[4], zh1.x, fmaf(p_hi[5], zh1.y, fmaf(p_hi[6], zh1.z, fmaf(p_hi[7], zh1.w, s))));
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                    return s;
                };
                const float z0 = dot_z(p0_lo, p0_hi);
                o_acc[nt0][0] += z0; o_acc[nt0][1] += z0;
                o_acc[nt1][0] += z0; o_acc[nt1][1] += z0;
                if constexpr (HAS_R1) {
                    const float z1 = dot_z(p1_lo, p1_hi);
                    o_acc[nt0][2] += z1; o_acc[nt0][3] += z1;
                    o_acc[nt1][2] += z1; o_acc[nt1][3] += z1;
                }
            }

            if constexpr (kKeepVT1 && E0M3_MODE == 2) {
                const float4 u_vl0 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_lo_off]);
                const float4 u_vl1 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_lo_off + 4u]);
                const float4 u_vh0 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_hi_off]);
                const float4 u_vh1 = *reinterpret_cast<const float4*>(&s_vsc1[b_blk][v_hi_off + 4u]);
                auto quant_row_3p = [&](const float p_lo[8], const float p_hi[8],
                                        uint32_t& q_lo0, uint32_t& q_hi0,
                                        uint32_t& q_lo1, uint32_t& q_hi1,
                                        uint32_t& q_lo2, uint32_t& q_hi2,
                                        uint32_t& sfa_r, float& osc) {
                    float xl[8] = {
                        p_lo[0]*u_vl0.x, p_lo[1]*u_vl0.y, p_lo[2]*u_vl0.z, p_lo[3]*u_vl0.w,
                        p_lo[4]*u_vl1.x, p_lo[5]*u_vl1.y, p_lo[6]*u_vl1.z, p_lo[7]*u_vl1.w
                    };
                    float xh[8] = {
                        p_hi[0]*u_vh0.x, p_hi[1]*u_vh0.y, p_hi[2]*u_vh0.z, p_hi[3]*u_vh0.w,
                        p_hi[4]*u_vh1.x, p_hi[5]*u_vh1.y, p_hi[6]*u_vh1.z, p_hi[7]*u_vh1.w
                    };
                    float m_lo = fmaxf(fmaxf(fmaxf(xl[0], xl[1]), fmaxf(xl[2], xl[3])),
                                       fmaxf(fmaxf(xl[4], xl[5]), fmaxf(xl[6], xl[7])));
                    float m_hi = fmaxf(fmaxf(fmaxf(xh[0], xh[1]), fmaxf(xh[2], xh[3])),
                                       fmaxf(fmaxf(xh[4], xh[5]), fmaxf(xh[6], xh[7])));
                    m_lo = fmaxf(m_lo, __shfl_xor_sync(0xFFFFFFFFu, m_lo, 1));
                    m_hi = fmaxf(m_hi, __shfl_xor_sync(0xFFFFFFFFu, m_hi, 1));
                    float row_max = fmaxf(m_lo, m_hi);
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));
                    const bool nz = (row_max > 1.0e-28f);
                    osc = nz ? (row_max * (1.0f / (448.0f * 4.0f))) : 0.0f;
                    const float inv_row = nz ? (448.0f * fa2_rcp_approx(row_max)) : 0.0f;
                    uint32_t b_lo = 0u, b_hi = 0u;
                    float q_lo = 0.0f, q_hi = 0.0f;
                    fa2_pack2_ue4m3_decode(m_lo * inv_row, m_hi * inv_row, b_lo, b_hi, q_lo, q_hi);
                    const uint32_t sp_me = b_lo | (b_hi << 16u);
                    const uint32_t sp_ot = __shfl_xor_sync(0xFFFFFFFFu, sp_me, 2);
                    sfa_r = (tig < 2u) ? (sp_me | (sp_ot << 8u)) : (sp_ot | (sp_me << 8u));
                    const float qmul_lo = (nz && q_lo > 0.0f) ? (4.0f * inv_row * fa2_rcp_approx(q_lo)) : 0.0f;
                    const float qmul_hi = (nz && q_hi > 0.0f) ? (4.0f * inv_row * fa2_rcp_approx(q_hi)) : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) { xl[i] *= qmul_lo; xh[i] *= qmul_hi; }
                    q_lo0 = fa2_pack8_e2m1_res(xl);
                    q_lo1 = fa2_pack8_e2m1_res(xl);
                    q_lo2 = fa2_pack8_e2m1(xl[0], xl[1], xl[2], xl[3], xl[4], xl[5], xl[6], xl[7]);
                    q_hi0 = fa2_pack8_e2m1_res(xh);
                    q_hi1 = fa2_pack8_e2m1_res(xh);
                    q_hi2 = fa2_pack8_e2m1(xh[0], xh[1], xh[2], xh[3], xh[4], xh[5], xh[6], xh[7]);
                };
                uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u, u0l = 0u, u1l = 0u, u2l = 0u, u3l = 0u;
                uint32_t u0t = 0u, u1t = 0u, u2t = 0u, u3t = 0u;
                uint32_t usfa0 = 0u, usfa1 = 0u;
                float uosc0 = 0.0f, uosc1 = 0.0f;
                quant_row_3p(p0_lo, p0_hi, u0, u2, u0l, u2l, u0t, u2t, usfa0, uosc0);
                if constexpr (HAS_R1) {
                    quant_row_3p(p1_lo, p1_hi, u1, u3, u1l, u3l, u1t, u3t, usfa1, uosc1);
                }
                const uint32_t usfa = (tig & 1u) ? usfa1 : usfa0;
                const uint32_t c00 = s_VT1_fp4[dc0][tig];
                const uint32_t c01 = s_VT1_fp4[dc0][4u + tig];
                const uint32_t c10 = s_VT1_fp4[dc1][tig];
                const uint32_t c11 = s_VT1_fp4[dc1][4u + tig];
                float e00 = 0.0f, e01 = 0.0f, e02 = 0.0f, e03 = 0.0f;
                float e10 = 0.0f, e11 = 0.0f, e12 = 0.0f, e13 = 0.0f;
                fa2_mma_m16n8k64_e2m1(e00, e01, e02, e03, u0t, u1t, u2t, u3t, c00, c01, usfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(e10, e11, e12, e13, u0t, u1t, u2t, u3t, c10, c11, usfa, kUnitSfb);
                e00 *= 0.125f; e01 *= 0.125f; e10 *= 0.125f; e11 *= 0.125f;
                if constexpr (HAS_R1) { e02 *= 0.125f; e03 *= 0.125f; e12 *= 0.125f; e13 *= 0.125f; }
                fa2_mma_m16n8k64_e2m1(e00, e01, e02, e03, u0l, u1l, u2l, u3l, c00, c01, usfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(e10, e11, e12, e13, u0l, u1l, u2l, u3l, c10, c11, usfa, kUnitSfb);
                e00 *= 0.125f; e01 *= 0.125f; e10 *= 0.125f; e11 *= 0.125f;
                if constexpr (HAS_R1) { e02 *= 0.125f; e03 *= 0.125f; e12 *= 0.125f; e13 *= 0.125f; }
                fa2_mma_m16n8k64_e2m1(e00, e01, e02, e03, u0, u1, u2, u3, c00, c01, usfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(e10, e11, e12, e13, u0, u1, u2, u3, c10, c11, usfa, kUnitSfb);
                o_acc[nt0][0] = fmaf(e00, uosc0, o_acc[nt0][0]); o_acc[nt0][1] = fmaf(e01, uosc0, o_acc[nt0][1]);
                o_acc[nt1][0] = fmaf(e10, uosc0, o_acc[nt1][0]); o_acc[nt1][1] = fmaf(e11, uosc0, o_acc[nt1][1]);
                if constexpr (HAS_R1) {
                    o_acc[nt0][2] = fmaf(e02, uosc1, o_acc[nt0][2]); o_acc[nt0][3] = fmaf(e03, uosc1, o_acc[nt0][3]);
                    o_acc[nt1][2] = fmaf(e12, uosc1, o_acc[nt1][2]); o_acc[nt1][3] = fmaf(e13, uosc1, o_acc[nt1][3]);
                }
            }
        }

        if constexpr ((E0M3_MODE == 1 || E0M3_MODE == 2) && !kKeepVT1) {
            __syncthreads();
            if constexpr (E0M3_MODE == 2) {
                for (uint32_t tg = warp; tg < 8u; tg += kWarps) {
                    const uint32_t kt0 = tg * 8u;
                    auto t_ok = [&](uint32_t t) -> bool { return (t0 + kt0 + t) < loop_max; };
                    auto v_base = [&](uint32_t t) -> std::size_t {
                        return (static_cast<std::size_t>(t0 + kt0 + t) * n_kv_heads + kv_h) * h_words_v;
                    };
                    if constexpr (kNBlk16 == 8u) {
                        const uint32_t t = lane >> 2u, bp = lane & 3u, b0 = bp << 1u;
                        if (t_ok(t)) {
                            const std::size_t vbt = v_base(t);
                            const float gt = __uint_as_float(__ldg(V + vbt)) * 0.0625f;
                            const uint32_t sw = __ldg(V + vbt + 1u + kVScW + (bp >> 1u));
                            const uint32_t pair_u = (sw >> ((bp & 1u) * 16u)) & 0x7F7Fu;
                            const uint16_t e4_pair = static_cast<uint16_t>(
                                min(pair_u & 0x7Fu, 0x7Eu) | (min((pair_u >> 8u) & 0x7Fu, 0x7Eu) << 8u));
                            uint32_t h2 = 0u;
                            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e4_pair));
                            const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                            s_vsc[b0][kt0 + t] = gt * sf2.x; s_vsc[b0 + 1u][kt0 + t] = gt * sf2.y;
                        } else { s_vsc[b0][kt0 + t] = 0.0f; s_vsc[b0 + 1u][kt0 + t] = 0.0f; }
                    } else if constexpr (kNBlk16 == 4u) {
                        if (lane < 16u) {
                            const uint32_t t = lane >> 1u, bp = lane & 1u, b0 = bp << 1u;
                            if (t_ok(t)) {
                                const std::size_t vbt = v_base(t);
                                const float gt = __uint_as_float(__ldg(V + vbt)) * 0.0625f;
                                const uint32_t sw = __ldg(V + vbt + 1u + kVScW);
                                const uint32_t pair_u = (sw >> (bp * 16u)) & 0x7F7Fu;
                                const uint16_t e4_pair = static_cast<uint16_t>(
                                    min(pair_u & 0x7Fu, 0x7Eu) | (min((pair_u >> 8u) & 0x7Fu, 0x7Eu) << 8u));
                                uint32_t h2 = 0u;
                                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e4_pair));
                                const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                                s_vsc[b0][kt0 + t] = gt * sf2.x; s_vsc[b0 + 1u][kt0 + t] = gt * sf2.y;
                            } else { s_vsc[b0][kt0 + t] = 0.0f; s_vsc[b0 + 1u][kt0 + t] = 0.0f; }
                        }
                    } else {
                        if (lane < kNBlk16) {
                            const uint32_t sc_w = lane >> 2u, sc_sh = (lane & 3u) * 8u;
                            #pragma unroll
                            for (uint32_t t = 0u; t < 8u; ++t) {
                                if (t_ok(t)) {
                                    const std::size_t vbt = v_base(t);
                                    const float gt = __uint_as_float(__ldg(V + vbt)) * 0.0625f;
                                    const uint32_t sw = __ldg(V + vbt + 1u + kVScW + sc_w);
                                    s_vsc[lane][kt0 + t] = gt * sm120_fp8_e4m3_pos_to_f32((sw >> sc_sh) & 0x7Fu);
                                } else { s_vsc[lane][kt0 + t] = 0.0f; }
                            }
                        }
                    }
                }
            }
            load_vt_plane(t0, kVDatBase1, s_VT_fp4);
            __syncthreads();

            constexpr float kP1Mul = (E0M3_MODE == 1) ? (1.0f / 15.0f) : 1.0f;
            #pragma unroll
            for (uint32_t bi = 0u; bi < kBPerWarp; ++bi) {
                const uint32_t b_blk = b_base + bi;
                const float4 vl0 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_lo_off]);
                const float4 vl1 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_lo_off + 4u]);
                const float4 vh0 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_hi_off]);
                const float4 vh1 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_hi_off + 4u]);
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                uint32_t a0l = 0u, a1l = 0u, a2l = 0u, a3l = 0u;
                uint32_t a0t = 0u, a1t = 0u, a2t = 0u, a3t = 0u;
                uint32_t a0q = 0u, a1q = 0u, a2q = 0u, a3q = 0u;
                uint32_t sfa_r0 = 0u, sfa_r1 = 0u;
                float out_sc0 = 0.0f, out_sc1 = 0.0f;
                quant_row_4p(p0_lo, p0_hi, vl0, vl1, vh0, vh1, a0, a2, a0l, a2l, a0t, a2t, a0q, a2q, sfa_r0, out_sc0);
                if constexpr (HAS_R1) {
                    quant_row_4p(p1_lo, p1_hi, vl0, vl1, vh0, vh1, a1, a3, a1l, a3l, a1t, a3t, a1q, a3q, sfa_r1, out_sc1);
                }
                const uint32_t sfa = (tig & 1u) ? sfa_r1 : sfa_r0;
                const uint32_t nt0 = bi * 2u, nt1 = nt0 + 1u;
                const uint32_t dc0 = (d_tile_base + nt0) * 8u + grp;
                const uint32_t dc1 = (d_tile_base + nt1) * 8u + grp;
                const uint32_t b00 = s_VT_fp4[dc0][tig], b01 = s_VT_fp4[dc0][4u + tig];
                const uint32_t b10 = s_VT_fp4[dc1][tig], b11 = s_VT_fp4[dc1][4u + tig];
                float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
                float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
                fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0t, a1t, a2t, a3t, b00, b01, sfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0t, a1t, a2t, a3t, b10, b11, sfa, kUnitSfb);
                d00 *= 0.125f; d01 *= 0.125f; d10 *= 0.125f; d11 *= 0.125f;
                if constexpr (HAS_R1) { d02 *= 0.125f; d03 *= 0.125f; d12 *= 0.125f; d13 *= 0.125f; }
                fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0l, a1l, a2l, a3l, b00, b01, sfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0l, a1l, a2l, a3l, b10, b11, sfa, kUnitSfb);
                d00 *= 0.125f; d01 *= 0.125f; d10 *= 0.125f; d11 *= 0.125f;
                if constexpr (HAS_R1) { d02 *= 0.125f; d03 *= 0.125f; d12 *= 0.125f; d13 *= 0.125f; }
                fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01, sfa, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11, sfa, kUnitSfb);
                const float s0 = out_sc0 * kP1Mul;
                o_acc[nt0][0] = fmaf(d00, s0, o_acc[nt0][0]); o_acc[nt0][1] = fmaf(d01, s0, o_acc[nt0][1]);
                o_acc[nt1][0] = fmaf(d10, s0, o_acc[nt1][0]); o_acc[nt1][1] = fmaf(d11, s0, o_acc[nt1][1]);
                if constexpr (HAS_R1) {
                    const float s1 = out_sc1 * kP1Mul;
                    o_acc[nt0][2] = fmaf(d02, s1, o_acc[nt0][2]); o_acc[nt0][3] = fmaf(d03, s1, o_acc[nt0][3]);
                    o_acc[nt1][2] = fmaf(d12, s1, o_acc[nt1][2]); o_acc[nt1][3] = fmaf(d13, s1, o_acc[nt1][3]);
                }
            }
        }
        __syncthreads();
    }

    // 3. Epilogue
    if constexpr (SPLIT_K) {
        const uint32_t sp = blockIdx.z;
        constexpr float kLn2 = 0.6931471805599453f;
        if (valid0) {
            const std::size_t slot0 = (static_cast<std::size_t>(tq0) * n_heads + h0) * num_splits + sp;
            if (tig == 0u && warp == 0u) {
                const float m0_ln = (l0 > 0.0f) ? (use_softcap ? m0 : (m0 * kLn2)) : -3.402823466e+38f;
                reinterpret_cast<float2*>(PartialML)[slot0] = make_float2(m0_ln, l0);
            }
            if (l0 > 0.0f) {
                float* po0 = PartialO + slot0 * HD;
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
                    *reinterpret_cast<float2*>(po0 + dc) = make_float2(o_acc[nt][0], o_acc[nt][1]);
                }
            }
        }
        if constexpr (HAS_R1) {
            if (valid1) {
                const std::size_t slot1 = (static_cast<std::size_t>(tq1) * n_heads + h1) * num_splits + sp;
                if (tig == 0u && warp == 0u) {
                    const float m1_ln = (l1 > 0.0f) ? (use_softcap ? m1 : (m1 * kLn2)) : -3.402823466e+38f;
                    reinterpret_cast<float2*>(PartialML)[slot1] = make_float2(m1_ln, l1);
                }
                if (l1 > 0.0f) {
                    float* po1 = PartialO + slot1 * HD;
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                        const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
                        *reinterpret_cast<float2*>(po1 + dc) = make_float2(o_acc[nt][2], o_acc[nt][3]);
                    }
                }
            }
        }
    } else {
        if constexpr (E0M3_MODE == 3) {
            sm120_rht16_mma_epilogue_inv<kNTiles, kRowStride, HAS_R1>(o_acc, d_tile_base, tig);
        }
        const float inv0 = (l0 > 0.0f) ? fa2_rcp_approx(l0) : 0.0f;
        if (valid0) {
            float* out0 = O + (static_cast<std::size_t>(tq0) * n_heads + h0) * HD;
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
                *reinterpret_cast<float2*>(out0 + dc) = make_float2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            }
        }
        if constexpr (HAS_R1) {
            const float inv1 = (l1 > 0.0f) ? fa2_rcp_approx(l1) : 0.0f;
            if (valid1) {
                float* out1 = O + (static_cast<std::size_t>(tq1) * n_heads + h1) * HD;
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
                    *reinterpret_cast<float2*>(out1 + dc) = make_float2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
                }
            }
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)seq_q; (void)seq_kv; (void)n_heads; (void)n_kv_heads;
    (void)pos_offset; (void)scale; (void)causal; (void)sliding_window; (void)logit_softcap;
    (void)num_splits; (void)PartialO; (void)PartialML; (void)pos_ptr;
#endif
}

template <uint32_t HD, uint32_t KV_DT, bool SPLIT_K, bool HAS_R1, int E0M3_MODE = 0>
__global__ void __launch_bounds__(
    sm120_dec_warps<HD, KV_DT>() * 32u,
    (!HAS_R1 && HD <= 128u) ? 4 : ((HD <= 128u || (HD == 256u && KV_DT != 10u && !HAS_R1)) ? 2 : 1))
k_attention_decode_sm120_fp4(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                             const uint32_t* __restrict__ V, float* __restrict__ O,
                             uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                             uint32_t n_kv_heads, uint32_t pos_offset,
                             float scale, uint32_t causal, uint32_t sliding_window,
                             float logit_softcap, uint32_t num_splits,
                             float* __restrict__ PartialO, float* __restrict__ PartialML,
                             const uint32_t* __restrict__ pos_ptr) {
    sm120_decode_body<HD, KV_DT, SPLIT_K, HAS_R1, E0M3_MODE>(
        Q, K, V, O, seq_q, seq_kv, n_heads, n_kv_heads, pos_offset,
        scale, causal, sliding_window, logit_softcap, num_splits,
        PartialO, PartialML, pos_ptr);
}
} // namespace si::gpu

