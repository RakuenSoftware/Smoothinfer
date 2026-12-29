#include "cuda_device.h"
#include <cuda_fp16.h>
#include <cstdint>

namespace si::gpu {
namespace {

__device__ __forceinline__ float sm120_f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float sm120_fp8_e4m3_pos_to_f32(uint32_t b) {
    const uint32_t e = (b >> 3u) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    if (e == 15u && m == 7u) return 448.0f;
    const uint32_t bits = ((e + 120u) << 23u) | (m << 20u);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t sm120_kv_head_words(uint32_t kv_dt, uint32_t hd) {
    if (kv_dt == 9u) {
        const uint32_t nblk = (hd + 31u) >> 5u;
        const uint32_t sc_w = ((nblk * 2u) + 3u) >> 2u;
        return sc_w + ((hd + 3u) >> 2u);
    }
    // KV_DT == 5 (NVFP4): 1 word outer f32 scale + ceil(ceil(hd/16)/4) u32 ue4m3 scales + hd/8 u32 nibbles
    const uint32_t nblk = (hd + 15u) >> 4u;
    const uint32_t sc_w = (nblk + 3u) >> 2u;
    return 1u + sc_w + ((hd + 7u) >> 3u);
}

__device__ __forceinline__ void sm120_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void sm120_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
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
    uint16_t e4_pair = 0u;
    uint32_t h2_u = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %3, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, %0;\n\t"
        : "=&h"(e4_pair), "=r"(h2_u)
        : "f"(s_lo), "f"(s_hi));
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

template <uint32_t HD, uint32_t KV_DT, bool SPLIT_K = false, bool HI_PREC_Q = false, bool DUAL_P = false>
__global__ void __launch_bounds__(256, (HD <= 128u && !HI_PREC_Q) ? 2 : 1)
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
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    static_assert(KV_DT == 9u || KV_DT == 5u, "k_attention_prefill_fa2_sm120_fp4 supports KV_DT=9 (Q8_NVFP4) and KV_DT=5 (NVFP4/NVFP4)");
    constexpr bool     kSplitD4   = (HD == 512u);
    constexpr uint32_t kBr        = kSplitD4 ? 32u : 128u;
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
    constexpr uint32_t kNTiles    = kSplitD4 ? 16u : (HD >> 3u); // 8 / 16 / 32 / 16(x4 warps)
    constexpr uint32_t kBPerWarp  = kNTiles >> 1u;          // 4 / 8 / 16 / 8 16-channel V blocks per warp

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t warp_r = kSplitD4 ? (warp >> 2u) : warp;
    const uint32_t warp_d = kSplitD4 ? (warp & 3u) : 0u;
    const uint32_t d_tile_base = kSplitD4 ? (warp_d * 16u) : 0u;
    const uint32_t b_base = kSplitD4 ? (warp_d * 8u) : 0u;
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

    const uint32_t h_words_k = sm120_kv_head_words(KV_DT, HD);
    const uint32_t h_words_v = sm120_kv_head_words(5u, HD);

    // Dynamic shared memory layout (compact; fits 2 CTAs/SM at HD=64/128, 1 CTA/SM at HD=256/512!)
    extern __shared__ __align__(16) uint8_t fa2_fp4_smem[];
    constexpr uint32_t kQPlanes = HI_PREC_Q ? 2u : 1u;
    constexpr std::size_t kQBytes = (KV_DT == 9u)
        ? (static_cast<std::size_t>(kQPlanes) * kBr * kLdmB)
        : (static_cast<std::size_t>(kQPlanes) * kBr * kFp4LdmW * sizeof(uint32_t));
    constexpr std::size_t kKBytes = (KV_DT == 9u)
        ? (static_cast<std::size_t>(kBc) * kLdmB)
        : (static_cast<std::size_t>(kBc) * kFp4LdmW * sizeof(uint32_t));
    // Align s_VT_fp4 to 16 bytes
    constexpr std::size_t kVtOff = (kQBytes + kKBytes + 15u) & ~std::size_t{15u};

    int8_t   (*s_Qi8)[kLdmB]        = reinterpret_cast<int8_t (*)[kLdmB]>(fa2_fp4_smem);
    int8_t   (*s_Qi8_lo)[kLdmB]     = reinterpret_cast<int8_t (*)[kLdmB]>(fa2_fp4_smem + (HI_PREC_Q ? (kBr * kLdmB) : 0u));
    int8_t   (*s_Ki8)[kLdmB]        = reinterpret_cast<int8_t (*)[kLdmB]>(fa2_fp4_smem + kQBytes);

    uint32_t (*s_Qfp4)[kFp4LdmW]    = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(fa2_fp4_smem);
    uint32_t (*s_Qfp4_lo)[kFp4LdmW] = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(fa2_fp4_smem + (HI_PREC_Q ? (kBr * kFp4LdmW * sizeof(uint32_t)) : 0u));
    uint32_t (*s_Kfp4)[kFp4LdmW]    = reinterpret_cast<uint32_t (*)[kFp4LdmW]>(fa2_fp4_smem + kQBytes);

    uint32_t (*s_VT_fp4)[9]         = reinterpret_cast<uint32_t (*)[9]>(fa2_fp4_smem + kVtOff);

    constexpr uint32_t kKScCols = (KV_DT == 9u) ? kNBlk32 : 1u;
    __shared__ float    s_qsc[kBr];
    __shared__ float    s_qsc_lo[(KV_DT == 5u && HI_PREC_Q) ? kBr : 1u];
    __shared__ uint32_t s_Q_sf[(KV_DT == 5u) ? kBr : 1u][(KV_DT == 5u) ? kVScW : 1u];
    __shared__ uint32_t s_Q_lo_sf[(KV_DT == 5u && HI_PREC_Q) ? kBr : 1u][(KV_DT == 5u && HI_PREC_Q) ? kVScW : 1u];
    __shared__ uint32_t s_K_sf[(KV_DT == 5u) ? kBc : 1u][(KV_DT == 5u) ? kVScW : 1u];
    __shared__ float    s_ksc[kBc][kKScCols];
    __shared__ float    s_vsc[kNBlk16][kBc];

    // 1. Load & quantize Q[kBr][HD] ONCE
    if constexpr (KV_DT == 9u) {
        for (uint32_t r = warp; r < kBr; r += 8u) {
            const uint32_t tq = q0 + (r >> kGShift);
            const uint32_t h  = h_base + (r & kGMask);
            if (tq < seq_q) {
                const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
                float amax = 0.0f;
                if constexpr (kWords >= 32u) {
                    float q_tmp[HD >> 5u];
                    #pragma unroll
                    for (uint32_t s = 0u; s < (HD >> 5u); ++s) {
                        const uint32_t d = (lane << 2u) + (s >> 2u) * 128u + (s & 3u);
                        const float v = qp[d];
                        q_tmp[s] = v;
                        amax = fmaxf(amax, fabsf(v));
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
                        if constexpr (HI_PREC_Q) *reinterpret_cast<uint32_t*>(&s_Qi8_lo[r][w << 2u]) = pk_lo;
                    }
                } else {
                    float4 f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (lane < kWords) {
                        f4 = *reinterpret_cast<const float4*>(qp + (lane << 2u));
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
                            const int l0i = max(-127, min(127, __float2int_rn((s0 - static_cast<float>(q0i)) * 128.0f)));
                            const int l1i = max(-127, min(127, __float2int_rn((s1 - static_cast<float>(q1i)) * 128.0f)));
                            const int l2i = max(-127, min(127, __float2int_rn((s2 - static_cast<float>(q2i)) * 128.0f)));
                            const int l3i = max(-127, min(127, __float2int_rn((s3 - static_cast<float>(q3i)) * 128.0f)));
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
                    if constexpr (HI_PREC_Q) *reinterpret_cast<uint32_t*>(&s_Qi8_lo[r][w << 2u]) = 0u;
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
                const float q_outer = rmax * (1.0f / (448.0f * 4.0f));
                const float inv_row = (rmax > 0.0f) ? (448.0f * __frcp_rn(rmax)) : 0.0f;
                if (lane == 0u) s_qsc[r] = q_outer;

                uint32_t sb = 0u;
                float sq = 0.0f;
                uint32_t dummy_b = 0u;
                float dummy_q = 0.0f;
                fa2_pack2_ue4m3_decode(bmax * inv_row, 0.0f, sb, dummy_b, sq, dummy_q);
                const float qmul = (sq > 0.0f) ? (4.0f * inv_row * __frcp_rn(sq)) : 0.0f;
                uint32_t pk0 = 0u, pk1 = 0u;
                if (lane < kNBlk16) {
                    pk0 = fa2_pack8_e2m1(qv[0]*qmul, qv[1]*qmul, qv[2]*qmul, qv[3]*qmul,
                                         qv[4]*qmul, qv[5]*qmul, qv[6]*qmul, qv[7]*qmul);
                    pk1 = fa2_pack8_e2m1(qv[8]*qmul, qv[9]*qmul, qv[10]*qmul, qv[11]*qmul,
                                         qv[12]*qmul, qv[13]*qmul, qv[14]*qmul, qv[15]*qmul);
                    s_Qfp4[r][lane * 2u + 0u] = pk0;
                    s_Qfp4[r][lane * 2u + 1u] = pk1;
                }
                // Pack 4 consecutive UE4M3 scale bytes into s_Q_sf[r][lane >> 2]
                const uint32_t s0 = sb;
                const uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, sb, 1);
                const uint32_t s2 = __shfl_xor_sync(0xFFFFFFFFu, sb, 2);
                const uint32_t s3 = __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
                if ((lane & 3u) == 0u && (lane >> 2u) < kVScW) {
                    s_Q_sf[r][lane >> 2u] = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
                }

                if constexpr (HI_PREC_Q) {
                    float res[16];
                    float rbmax = 0.0f;
                    if (lane < kNBlk16) {
                        float d0[8], d1[8];
                        fa2_unpack8_e2m1(pk0, d0);
                        fa2_unpack8_e2m1(pk1, d1);
                        const float eff = q_outer * sq;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            res[i]      = fmaf(-eff, d0[i], qv[i]);
                            res[i + 8]  = fmaf(-eff, d1[i], qv[i + 8]);
                            rbmax = fmaxf(rbmax, fmaxf(fabsf(res[i]), fabsf(res[i + 8])));
                        }
                    }
                    float rrmax = rbmax;
                    rrmax = fmaxf(rrmax, __shfl_xor_sync(0xFFFFFFFFu, rrmax, 16));
                    rrmax = fmaxf(rrmax, __shfl_xor_sync(0xFFFFFFFFu, rrmax, 8));
                    rrmax = fmaxf(rrmax, __shfl_xor_sync(0xFFFFFFFFu, rrmax, 4));
                    rrmax = fmaxf(rrmax, __shfl_xor_sync(0xFFFFFFFFu, rrmax, 2));
                    rrmax = fmaxf(rrmax, __shfl_xor_sync(0xFFFFFFFFu, rrmax, 1));
                    const float q_outer_lo = rrmax * (1.0f / (448.0f * 4.0f));
                    const float inv_row_lo = (rrmax > 0.0f) ? (448.0f * __frcp_rn(rrmax)) : 0.0f;
                    if (lane == 0u) s_qsc_lo[r] = q_outer_lo;
                    uint32_t sbl = 0u;
                    float sql = 0.0f;
                    fa2_pack2_ue4m3_decode(rbmax * inv_row_lo, 0.0f, sbl, dummy_b, sql, dummy_q);
                    const float qmull = (sql > 0.0f) ? (4.0f * inv_row_lo * __frcp_rn(sql)) : 0.0f;
                    if (lane < kNBlk16) {
                        s_Qfp4_lo[r][lane * 2u + 0u] = fa2_pack8_e2m1(
                            res[0]*qmull, res[1]*qmull, res[2]*qmull, res[3]*qmull,
                            res[4]*qmull, res[5]*qmull, res[6]*qmull, res[7]*qmull);
                        s_Qfp4_lo[r][lane * 2u + 1u] = fa2_pack8_e2m1(
                            res[8]*qmull, res[9]*qmull, res[10]*qmull, res[11]*qmull,
                            res[12]*qmull, res[13]*qmull, res[14]*qmull, res[15]*qmull);
                    }
                    const uint32_t l0 = sbl;
                    const uint32_t l1 = __shfl_xor_sync(0xFFFFFFFFu, sbl, 1);
                    const uint32_t l2 = __shfl_xor_sync(0xFFFFFFFFu, sbl, 2);
                    const uint32_t l3 = __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
                    if ((lane & 3u) == 0u && (lane >> 2u) < kVScW) {
                        s_Q_lo_sf[r][lane >> 2u] = l0 | (l1 << 8u) | (l2 << 16u) | (l3 << 24u);
                    }
                }
            } else {
                if (lane == 0u) {
                    s_qsc[r] = 0.0f;
                    if constexpr (HI_PREC_Q) s_qsc_lo[r] = 0.0f;
                }
                if (lane < kNBlk16) {
                    s_Qfp4[r][lane * 2u + 0u] = 0u;
                    s_Qfp4[r][lane * 2u + 1u] = 0u;
                    if constexpr (HI_PREC_Q) {
                        s_Qfp4_lo[r][lane * 2u + 0u] = 0u;
                        s_Qfp4_lo[r][lane * 2u + 1u] = 0u;
                    }
                }
                if (lane < kVScW) {
                    s_Q_sf[r][lane] = 0u;
                    if constexpr (HI_PREC_Q) s_Q_lo_sf[r][lane] = 0u;
                }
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
    const float    qsc0_lo_s    = (KV_DT == 5u && HI_PREC_Q) ? (s_qsc_lo[r0_w] * scale_eff) : 0.0f;
    const float    qsc1_lo_s    = (KV_DT == 5u && HI_PREC_Q) ? (s_qsc_lo[r1_w] * scale_eff) : 0.0f;

    const uint32_t a_ld_row     = m_base_w + (lane & 15u);
    const uint32_t a_ld_col_off = (lane >> 4u) << 4u;
    const uint32_t k_ld_off     = lane & 7u;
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

            // Load K
            if constexpr (KV_DT == 9u) {
                if (lane < kKScW9) {
                    const uint32_t bb = lane << 1u;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        const uint32_t wv = ok[t] ? __ldg(K + kb[t] + lane) : 0u;
                        if (bb < kNBlk32)      s_ksc[kt0 + t][bb]      = sm120_f16_to_f32(static_cast<uint16_t>(wv & 0xFFFFu));
                        if (bb + 1u < kNBlk32) s_ksc[kt0 + t][bb + 1u] = sm120_f16_to_f32(static_cast<uint16_t>(wv >> 16u));
                    }
                }
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        *reinterpret_cast<uint32_t*>(&s_Ki8[kt0 + t][w << 2u]) =
                            ok[t] ? __ldg(K + kb[t] + kKScW9 + w) : 0u;
                    }
                }
            } else {
                // KV_DT == 5: direct raw canonical NVFP4 K load (ZERO unpack!)
                if (lane < 8u) {
                    s_ksc[kt0 + lane][0u] = ok[lane] ? __uint_as_float(__ldg(K + kb[lane])) : 0.0f;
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

            // Load V scales s_vsc[b][kt0 + t] = g_t * ue4m3(s_{t,b})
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
                    } else {
                        s_vsc[lane][kt0 + t] = 0.0f;
                    }
                }
            }

            // Load raw canonical NVFP4 V nibbles & transpose 8x8 -> s_VT_fp4[d][warp] (ZERO re-quantization!)
            for (uint32_t dw_base = 0u; dw_base < kVDataW; dw_base += 32u) {
                const uint32_t dw = dw_base + lane;
                if (dw < kVDataW) {
                    uint32_t r[8];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 8u; ++t) {
                        r[t] = ok[t] ? __ldg(V + vb[t] + 1u + kVScW + dw) : 0u;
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
        }
        __syncthreads();

        // 3. QK^T -> sf_acc[8][4] (Bc = 64 = 8 N-tiles of 8 tokens)
        float sf_acc[8][4];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            sf_acc[nt][0] = 0.0f; sf_acc[nt][1] = 0.0f;
            sf_acc[nt][2] = 0.0f; sf_acc[nt][3] = 0.0f;
        }

        if constexpr (KV_DT == 9u) {
            // X08 high-precision INT8 Tensor Core QK (1:1 per-32 K scale alignment!)
            const uint32_t kk_beg = kSplitD4 ? (warp_d * 128u) : 0u;
            constexpr uint32_t kKkStepCnt = kSplitD4 ? 4u : (HD >> 5u);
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
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    uint32_t b0, b1;
                    sm120_ldmatrix_x2(b0, b1, &s_Ki8[nt * 8u + k_ld_off][kk + k_ld_col_off]);
                    int32_t sb[4] = {0, 0, 0, 0};
                    sm120_mma_m16n8k32_s8(sb[0], sb[1], sb[2], sb[3], a0, a1, a2, a3, b0, b1);
                    int32_t sbl[4] = {0, 0, 0, 0};
                    if constexpr (HI_PREC_Q) {
                        sm120_mma_m16n8k32_s8(sbl[0], sbl[1], sbl[2], sbl[3], a0l, a1l, a2l, a3l, b0, b1);
                    }
                    const uint32_t c0 = nt * 8u + (tig << 1u);
                    const float ks0 = s_ksc[c0][b32];
                    const float ks1 = s_ksc[c0 + 1u][b32];
                    const float f0 = HI_PREC_Q ? fmaf(static_cast<float>(sbl[0]), (1.0f / 128.0f), static_cast<float>(sb[0])) : static_cast<float>(sb[0]);
                    const float f1 = HI_PREC_Q ? fmaf(static_cast<float>(sbl[1]), (1.0f / 128.0f), static_cast<float>(sb[1])) : static_cast<float>(sb[1]);
                    const float f2 = HI_PREC_Q ? fmaf(static_cast<float>(sbl[2]), (1.0f / 128.0f), static_cast<float>(sb[2])) : static_cast<float>(sb[2]);
                    const float f3 = HI_PREC_Q ? fmaf(static_cast<float>(sbl[3]), (1.0f / 128.0f), static_cast<float>(sb[3])) : static_cast<float>(sb[3]);
                    sf_acc[nt][0] = fmaf(f0, ks0, sf_acc[nt][0]);
                    sf_acc[nt][1] = fmaf(f1, ks1, sf_acc[nt][1]);
                    sf_acc[nt][2] = fmaf(f2, ks0, sf_acc[nt][2]);
                    sf_acc[nt][3] = fmaf(f3, ks1, sf_acc[nt][3]);
                }
            }
        } else {
            // KV_DT == 5: Native SM120 FP4 Tensor Core QK (OMMA.SF.16864.UE4M3.4X — ZERO unpack!)
            float sf_acc_lo[8][4];
            if constexpr (HI_PREC_Q) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    sf_acc_lo[nt][0] = 0.0f; sf_acc_lo[nt][1] = 0.0f;
                    sf_acc_lo[nt][2] = 0.0f; sf_acc_lo[nt][3] = 0.0f;
                }
            }
            const uint32_t kb_beg = kSplitD4 ? (warp_d * 2u) : 0u;
            constexpr uint32_t kKbCnt = kSplitD4 ? 2u : (HD >> 6u);
            const uint32_t sfa_row = r0_w + ((tig & 1u) << 3u);
            #pragma unroll
            for (uint32_t kbi = 0u; kbi < kKbCnt; ++kbi) {
                const uint32_t kb = kb_beg + kbi;
                const uint32_t kw = kb << 3u;
                const uint32_t a0  = s_Qfp4[r0_w][kw + tig];
                const uint32_t a1  = s_Qfp4[r1_w][kw + tig];
                const uint32_t a2  = s_Qfp4[r0_w][kw + 4u + tig];
                const uint32_t a3  = s_Qfp4[r1_w][kw + 4u + tig];
                const uint32_t sfa = s_Q_sf[sfa_row][kb];
                uint32_t a0l = 0u, a1l = 0u, a2l = 0u, a3l = 0u, sfal = 0u;
                if constexpr (HI_PREC_Q) {
                    a0l  = s_Qfp4_lo[r0_w][kw + tig];
                    a1l  = s_Qfp4_lo[r1_w][kw + tig];
                    a2l  = s_Qfp4_lo[r0_w][kw + 4u + tig];
                    a3l  = s_Qfp4_lo[r1_w][kw + 4u + tig];
                    sfal = s_Q_lo_sf[sfa_row][kb];
                }
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    const uint32_t kr  = nt * 8u + grp;
                    const uint32_t b0  = s_Kfp4[kr][kw + tig];
                    const uint32_t b1  = s_Kfp4[kr][kw + 4u + tig];
                    const uint32_t sfb = s_K_sf[kr][kb];
                    fa2_mma_m16n8k64_e2m1(sf_acc[nt][0], sf_acc[nt][1], sf_acc[nt][2], sf_acc[nt][3],
                                          a0, a1, a2, a3, b0, b1, sfa, sfb);
                    if constexpr (HI_PREC_Q) {
                        fa2_mma_m16n8k64_e2m1(sf_acc_lo[nt][0], sf_acc_lo[nt][1], sf_acc_lo[nt][2], sf_acc_lo[nt][3],
                                              a0l, a1l, a2l, a3l, b0, b1, sfal, sfb);
                    }
                }
            }
            // Fold Q outer scales before optional kSplitD4 reduction
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                if constexpr (HI_PREC_Q) {
                    sf_acc[nt][0] = fmaf(sf_acc_lo[nt][0], qsc0_lo_s, sf_acc[nt][0] * qsc0_s);
                    sf_acc[nt][1] = fmaf(sf_acc_lo[nt][1], qsc0_lo_s, sf_acc[nt][1] * qsc0_s);
                    sf_acc[nt][2] = fmaf(sf_acc_lo[nt][2], qsc1_lo_s, sf_acc[nt][2] * qsc1_s);
                    sf_acc[nt][3] = fmaf(sf_acc_lo[nt][3], qsc1_lo_s, sf_acc[nt][3] * qsc1_s);
                } else {
                    sf_acc[nt][0] *= qsc0_s;
                    sf_acc[nt][1] *= qsc0_s;
                    sf_acc[nt][2] *= qsc1_s;
                    sf_acc[nt][3] *= qsc1_s;
                }
            }
        }

        // For HD=512 (kSplitD4), reduce partial QK scores across the 4 D-quarter warps reusing dead s_K smem!
        if constexpr (kSplitD4) {
            __syncthreads(); // s_K is dead for this tile; reuse its smem (33.8 KB for DT=9, 16.6 KB for DT=5)
            float (*s_S)[4][32][16] = reinterpret_cast<float (*)[4][32][16]>(fa2_fp4_smem + kQBytes);
            #pragma unroll
            for (uint32_t half_p = 0u; half_p < 2u; ++half_p) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        s_S[warp_r][warp_d][lane][nt * 4u + j] = sf_acc[half_p * 4u + nt][j];
                    }
                }
                __syncthreads();
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t idx = nt * 4u + j;
                        sf_acc[half_p * 4u + nt][j] =
                            s_S[warp_r][0u][lane][idx] + s_S[warp_r][1u][lane][idx] +
                            s_S[warp_r][2u][lane][idx] + s_S[warp_r][3u][lane][idx];
                    }
                }
                if (half_p == 0u) __syncthreads();
            }
        }

        // 4. Exact FP32 Online Softmax (recycling sf_acc[8][4] registers in-place!)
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
                if constexpr (KV_DT == 9u) {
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
                if constexpr (KV_DT == 9u) {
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

        float a0_scale = 1.0f, a1_scale = 1.0f;
        {
            float rsum = 0.0f;
            const bool valid0 = (rmax0 > -1.0e30f);
            if (valid0) {
                const float m_new = fmaxf(m0, rmax0);
                a0_scale = (m0 > -1.0e30f) ? (use_softcap ? expf(m0 - m_new) : exp2f(m0 - m_new)) : 0.0f;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    const float p0 = (sf_acc[nt][0] > -1.0e30f) ? (use_softcap ? expf(sf_acc[nt][0] - m_new) : exp2f(sf_acc[nt][0] - m_new)) : 0.0f;
                    const float p1 = (sf_acc[nt][1] > -1.0e30f) ? (use_softcap ? expf(sf_acc[nt][1] - m_new) : exp2f(sf_acc[nt][1] - m_new)) : 0.0f;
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
                a1_scale = (m1 > -1.0e30f) ? (use_softcap ? expf(m1 - m_new) : exp2f(m1 - m_new)) : 0.0f;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    const float p0 = (sf_acc[nt][2] > -1.0e30f) ? (use_softcap ? expf(sf_acc[nt][2] - m_new) : exp2f(sf_acc[nt][2] - m_new)) : 0.0f;
                    const float p1 = (sf_acc[nt][3] > -1.0e30f) ? (use_softcap ? expf(sf_acc[nt][3] - m_new) : exp2f(sf_acc[nt][3] - m_new)) : 0.0f;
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

        // 5. Transpose FP32 probabilities from QK layout -> OMMA.SF.16864 A layout in registers!
        float p0_lo[8], p0_hi[8], p1_lo[8], p1_hi[8];
        fa2_transpose_p4_lanes(sf_acc[0][0], sf_acc[0][1], sf_acc[1][0], sf_acc[1][1],
                               sf_acc[2][0], sf_acc[2][1], sf_acc[3][0], sf_acc[3][1], tig, p0_lo);
        fa2_transpose_p4_lanes(sf_acc[4][0], sf_acc[4][1], sf_acc[5][0], sf_acc[5][1],
                               sf_acc[6][0], sf_acc[6][1], sf_acc[7][0], sf_acc[7][1], tig, p0_hi);
        fa2_transpose_p4_lanes(sf_acc[0][2], sf_acc[0][3], sf_acc[1][2], sf_acc[1][3],
                               sf_acc[2][2], sf_acc[2][3], sf_acc[3][2], sf_acc[3][3], tig, p1_lo);
        fa2_transpose_p4_lanes(sf_acc[4][2], sf_acc[4][3], sf_acc[5][2], sf_acc[5][3],
                               sf_acc[6][2], sf_acc[6][3], sf_acc[7][2], sf_acc[7][3], tig, p1_hi);

        // 6. Native SM120 FP4 Tensor Core PV (OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X)!
        //    Raw canonical V nibbles (sfb = 1.0 = 0x38383838u); exact per-block V scale folded into P!
        constexpr uint32_t kUnitSfb = 0x38383838u; // 4 x UE4M3(1.0)
        const uint32_t v_lo_off = tig << 3u;
        const uint32_t v_hi_off = 32u + (tig << 3u);

        auto quant_row_x09 = [&](const float u_lo[8], const float u_hi[8],
                                 bool is_signed,
                                 uint32_t& a_lo, uint32_t& a_hi,
                                 uint32_t& sfa_row, float& outer_sc,
                                 float& eff_lo, float& eff_hi) {
            float m_lo = 0.0f, m_hi = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float vl = is_signed ? fabsf(u_lo[i]) : u_lo[i];
                const float vh = is_signed ? fabsf(u_hi[i]) : u_hi[i];
                m_lo = fmaxf(m_lo, vl);
                m_hi = fmaxf(m_hi, vh);
            }
            // 16-token micro-block max across (tig, tig^1): {0,1} -> t=0..15 / 32..47; {2,3} -> t=16..31 / 48..63
            m_lo = fmaxf(m_lo, __shfl_xor_sync(0xFFFFFFFFu, m_lo, 1));
            m_hi = fmaxf(m_hi, __shfl_xor_sync(0xFFFFFFFFu, m_hi, 1));
            // 64-token row outer max across (tig, tig^2)
            float row_max = fmaxf(m_lo, m_hi);
            row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, 2));

            // Peak-4.0 E2M1 scaling: max quantization step drops from 1/6 (16.7%) to 1/8 (12.5%),
            // cutting Dual-FP4 worst-case error by 1.78x ((1/8)^2 = 1.56% vs (1/6)^2 = 2.78%) at zero cost!
            outer_sc = row_max * (1.0f / (448.0f * 4.0f));
            const float inv_row = (row_max > 0.0f) ? (448.0f * __frcp_rn(row_max)) : 0.0f;
            uint32_t b_lo = 0u, b_hi = 0u;
            float q_lo = 0.0f, q_hi = 0.0f;
            fa2_pack2_ue4m3_decode(m_lo * inv_row, m_hi * inv_row, b_lo, b_hi, q_lo, q_hi);
            eff_lo = outer_sc * q_lo;
            eff_hi = outer_sc * q_hi;

            const float qmul_lo = (q_lo > 0.0f) ? (4.0f * inv_row * __frcp_rn(q_lo)) : 0.0f;
            const float qmul_hi = (q_hi > 0.0f) ? (4.0f * inv_row * __frcp_rn(q_hi)) : 0.0f;
            a_lo = fa2_pack8_e2m1(u_lo[0]*qmul_lo, u_lo[1]*qmul_lo, u_lo[2]*qmul_lo, u_lo[3]*qmul_lo,
                                  u_lo[4]*qmul_lo, u_lo[5]*qmul_lo, u_lo[6]*qmul_lo, u_lo[7]*qmul_lo);
            a_hi = fa2_pack8_e2m1(u_hi[0]*qmul_hi, u_hi[1]*qmul_hi, u_hi[2]*qmul_hi, u_hi[3]*qmul_hi,
                                  u_hi[4]*qmul_hi, u_hi[5]*qmul_hi, u_hi[6]*qmul_hi, u_hi[7]*qmul_hi);

            // Pack 4xUE4M3 bytes [b(0..15), b(16..31), b(32..47), b(48..63)] across tig^2
            const uint32_t sp_me = b_lo | (b_hi << 16u);
            const uint32_t sp_ot = __shfl_xor_sync(0xFFFFFFFFu, sp_me, 2);
            sfa_row = (tig < 2u) ? (sp_me | (sp_ot << 8u)) : (sp_ot | (sp_me << 8u));
        };

        #pragma unroll
        for (uint32_t bi = 0u; bi < kBPerWarp; ++bi) {
            const uint32_t b_blk = b_base + bi;
            // Coalesced broadcast LDS.128 of 16 V scales for block b_blk
            const float4 vl0 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_lo_off]);
            const float4 vl1 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_lo_off + 4u]);
            const float4 vh0 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_hi_off]);
            const float4 vh1 = *reinterpret_cast<const float4*>(&s_vsc[b_blk][v_hi_off + 4u]);

            uint32_t a0, a1, a2, a3, sfa_r0, sfa_r1;
            uint32_t a0l = 0u, a1l = 0u, a2l = 0u, a3l = 0u, sfa_r0l = 0u, sfa_r1l = 0u;
            float out_sc0, out_sc1, out_sc0l = 0.0f, out_sc1l = 0.0f;

            // Register-recycled row quantization: quantize r0 (and optional residual) -> release 16 float regs -> quantize r1!
            {
                float u_lo[8] = {p0_lo[0]*vl0.x, p0_lo[1]*vl0.y, p0_lo[2]*vl0.z, p0_lo[3]*vl0.w,
                                 p0_lo[4]*vl1.x, p0_lo[5]*vl1.y, p0_lo[6]*vl1.z, p0_lo[7]*vl1.w};
                float u_hi[8] = {p0_hi[0]*vh0.x, p0_hi[1]*vh0.y, p0_hi[2]*vh0.z, p0_hi[3]*vh0.w,
                                 p0_hi[4]*vh1.x, p0_hi[5]*vh1.y, p0_hi[6]*vh1.z, p0_hi[7]*vh1.w};
                float eff_lo, eff_hi;
                quant_row_x09(u_lo, u_hi, false, a0, a2, sfa_r0, out_sc0, eff_lo, eff_hi);
                if constexpr (DUAL_P) {
                    float dq_lo[8], dq_hi[8];
                    fa2_unpack8_e2m1(a0, dq_lo);
                    fa2_unpack8_e2m1(a2, dq_hi);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        u_lo[i] = fmaf(-eff_lo, dq_lo[i], u_lo[i]);
                        u_hi[i] = fmaf(-eff_hi, dq_hi[i], u_hi[i]);
                    }
                    float dm0, dm1;
                    quant_row_x09(u_lo, u_hi, true, a0l, a2l, sfa_r0l, out_sc0l, dm0, dm1);
                }
            }
            {
                float u_lo[8] = {p1_lo[0]*vl0.x, p1_lo[1]*vl0.y, p1_lo[2]*vl0.z, p1_lo[3]*vl0.w,
                                 p1_lo[4]*vl1.x, p1_lo[5]*vl1.y, p1_lo[6]*vl1.z, p1_lo[7]*vl1.w};
                float u_hi[8] = {p1_hi[0]*vh0.x, p1_hi[1]*vh0.y, p1_hi[2]*vh0.z, p1_hi[3]*vh0.w,
                                 p1_hi[4]*vh1.x, p1_hi[5]*vh1.y, p1_hi[6]*vh1.z, p1_hi[7]*vh1.w};
                float eff_lo, eff_hi;
                quant_row_x09(u_lo, u_hi, false, a1, a3, sfa_r1, out_sc1, eff_lo, eff_hi);
                if constexpr (DUAL_P) {
                    float dq_lo[8], dq_hi[8];
                    fa2_unpack8_e2m1(a1, dq_lo);
                    fa2_unpack8_e2m1(a3, dq_hi);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        u_lo[i] = fmaf(-eff_lo, dq_lo[i], u_lo[i]);
                        u_hi[i] = fmaf(-eff_hi, dq_hi[i], u_hi[i]);
                    }
                    float dm0, dm1;
                    quant_row_x09(u_lo, u_hi, true, a1l, a3l, sfa_r1l, out_sc1l, dm0, dm1);
                }
            }
            const uint32_t sfa = (tig & 1u) ? sfa_r1 : sfa_r0;

            // Load raw canonical V nibbles for the 2 N-tiles (16 channels) belonging to block b_blk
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
            fa2_mma_m16n8k64_e2m1(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01, sfa, kUnitSfb);
            fa2_mma_m16n8k64_e2m1(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11, sfa, kUnitSfb);

            o_acc[nt0][0] = fmaf(d00, out_sc0, o_acc[nt0][0]);
            o_acc[nt0][1] = fmaf(d01, out_sc0, o_acc[nt0][1]);
            o_acc[nt0][2] = fmaf(d02, out_sc1, o_acc[nt0][2]);
            o_acc[nt0][3] = fmaf(d03, out_sc1, o_acc[nt0][3]);

            o_acc[nt1][0] = fmaf(d10, out_sc0, o_acc[nt1][0]);
            o_acc[nt1][1] = fmaf(d11, out_sc0, o_acc[nt1][1]);
            o_acc[nt1][2] = fmaf(d12, out_sc1, o_acc[nt1][2]);
            o_acc[nt1][3] = fmaf(d13, out_sc1, o_acc[nt1][3]);

            if constexpr (DUAL_P) {
                const uint32_t sfal = (tig & 1u) ? sfa_r1l : sfa_r0l;
                float r00 = 0.0f, r01 = 0.0f, r02 = 0.0f, r03 = 0.0f;
                float r10 = 0.0f, r11 = 0.0f, r12 = 0.0f, r13 = 0.0f;
                fa2_mma_m16n8k64_e2m1(r00, r01, r02, r03, a0l, a1l, a2l, a3l, b00, b01, sfal, kUnitSfb);
                fa2_mma_m16n8k64_e2m1(r10, r11, r12, r13, a0l, a1l, a2l, a3l, b10, b11, sfal, kUnitSfb);

                o_acc[nt0][0] = fmaf(r00, out_sc0l, o_acc[nt0][0]);
                o_acc[nt0][1] = fmaf(r01, out_sc0l, o_acc[nt0][1]);
                o_acc[nt0][2] = fmaf(r02, out_sc1l, o_acc[nt0][2]);
                o_acc[nt0][3] = fmaf(r03, out_sc1l, o_acc[nt0][3]);

                o_acc[nt1][0] = fmaf(r10, out_sc0l, o_acc[nt1][0]);
                o_acc[nt1][1] = fmaf(r11, out_sc0l, o_acc[nt1][1]);
                o_acc[nt1][2] = fmaf(r12, out_sc1l, o_acc[nt1][2]);
                o_acc[nt1][3] = fmaf(r13, out_sc1l, o_acc[nt1][3]);
            }
        }
        __syncthreads();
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


} // namespace si::gpu

namespace si::cuda {

namespace {
template <uint32_t HD_V, uint32_t DT_V, bool HQ>
constexpr std::size_t sm120_fp4_dyn_smem() {
    constexpr uint32_t kBr = (HD_V == 512u) ? 32u : 128u;
    constexpr uint32_t kQPlanes = HQ ? 2u : 1u;
    constexpr std::size_t kQBytes = (DT_V == 9u)
        ? (static_cast<std::size_t>(kQPlanes) * kBr * (HD_V + 16u))
        : (static_cast<std::size_t>(kQPlanes) * kBr * ((HD_V >> 3u) + 1u) * sizeof(uint32_t));
    constexpr std::size_t kKBytes = (DT_V == 9u)
        ? (static_cast<std::size_t>(64u) * (HD_V + 16u))
        : (static_cast<std::size_t>(64u) * ((HD_V >> 3u) + 1u) * sizeof(uint32_t));
    constexpr std::size_t kVtOff = (kQBytes + kKBytes + 15u) & ~std::size_t{15u};
    return kVtOff + static_cast<std::size_t>(HD_V) * 9u * sizeof(uint32_t);
}
} // namespace

void launch_fa2_sm120_fp4(
    cudaStream_t stream, dim3 grd,
    const float* q, const uint32_t* k, const uint32_t* v, float* out,
    uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads, uint32_t n_kv_heads,
    uint32_t pos_offset, float scale, uint32_t causal, uint32_t sliding_window,
    float logit_softcap, uint32_t head_dim, uint32_t kv_dt, uint32_t g_pack,
    bool split_k, bool hi_prec_q, bool dual_p,
    uint32_t num_splits, float* partial_o, float* partial_ml, const uint32_t* pos_ptr) {

    auto launch_one = [&]<uint32_t HD_V, uint32_t DT_V, bool SK, bool HQ, bool DP>() {
        constexpr std::size_t kDynSmem = sm120_fp4_dyn_smem<HD_V, DT_V, HQ>();
        static bool s_attr_set = false;
        if constexpr (kDynSmem > 32768u) {
            if (!s_attr_set) {
                cudaFuncSetAttribute(si::gpu::k_attention_prefill_fa2_sm120_fp4<HD_V, DT_V, SK, HQ, DP>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(kDynSmem));
                s_attr_set = true;
            }
        }
        si::gpu::k_attention_prefill_fa2_sm120_fp4<HD_V, DT_V, SK, HQ, DP><<<grd, 256u, kDynSmem, stream>>>(
            q, k, v, out, seq_q, seq_kv, n_heads, n_kv_heads, pos_offset, scale, causal,
            sliding_window, logit_softcap, g_pack, num_splits, partial_o, partial_ml, pos_ptr);
    };

    auto disp_dp = [&]<uint32_t HD_V, uint32_t DT_V, bool SK, bool HQ>() {
        if (dual_p) launch_one.template operator()<HD_V, DT_V, SK, HQ, true>();
        else        launch_one.template operator()<HD_V, DT_V, SK, HQ, false>();
    };

    auto disp_hq = [&]<uint32_t HD_V, uint32_t DT_V, bool SK>() {
        if constexpr (HD_V == 256u && DT_V == 9u) {
            disp_dp.template operator()<HD_V, DT_V, SK, false>();
        } else {
            if (hi_prec_q) disp_dp.template operator()<HD_V, DT_V, SK, true>();
            else           disp_dp.template operator()<HD_V, DT_V, SK, false>();
        }
    };

    auto disp_sk = [&]<uint32_t HD_V, uint32_t DT_V>() {
        if constexpr (HD_V == 512u) {
            disp_hq.template operator()<HD_V, DT_V, false>();
        } else {
            if (split_k) disp_hq.template operator()<HD_V, DT_V, true>();
            else         disp_hq.template operator()<HD_V, DT_V, false>();
        }
    };

    auto disp_dt = [&]<uint32_t HD_V>() {
        if (kv_dt == 9u) disp_sk.template operator()<HD_V, 9u>();
        else             disp_sk.template operator()<HD_V, 5u>();
    };

    if      (head_dim == 512u) disp_dt.template operator()<512u>();
    else if (head_dim == 256u) disp_dt.template operator()<256u>();
    else if (head_dim == 128u) disp_dt.template operator()<128u>();
    else                       disp_dt.template operator()<64u>();
}

} // namespace si::cuda
