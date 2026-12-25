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
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23u);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

__device__ __forceinline__ int8_t mxfp4_nib_to_i8(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const int32_t v = (mag < 5u) ? static_cast<int32_t>(mag)
                                 : ((mag == 5u) ? 6 : ((mag == 6u) ? 8 : 12));
    return static_cast<int8_t>((nib & 8u) ? -v : v);
}

// High-throughput GGML MXFP4 block (17B / 32 elems) dot Q8_1 using hardware dp4a/sdot4.
__device__ __forceinline__ float rad_ggml_dot32_mxfp4_q8_1(const uint8_t* w_row, uint32_t u,
                                                           const RadGgmlQ8_1& x) {
    const uint8_t* bp = w_row + static_cast<std::size_t>(u) * 17u;
    const float d = e8m0_to_f32_half_gpu(bp[0]);
    int32_t dp = 0;
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint8_t b0 = bp[1u + (g << 2u) + 0u];
        const uint8_t b1 = bp[1u + (g << 2u) + 1u];
        const uint8_t b2 = bp[1u + (g << 2u) + 2u];
        const uint8_t b3 = bp[1u + (g << 2u) + 3u];
        const int32_t q_lo = rad_ggml_pack_i8x4(
            mxfp4_nib_to_i8(b0 & 0x0Fu), mxfp4_nib_to_i8(b1 & 0x0Fu),
            mxfp4_nib_to_i8(b2 & 0x0Fu), mxfp4_nib_to_i8(b3 & 0x0Fu));
        const int32_t q_hi = rad_ggml_pack_i8x4(
            mxfp4_nib_to_i8(b0 >> 4u), mxfp4_nib_to_i8(b1 >> 4u),
            mxfp4_nib_to_i8(b2 >> 4u), mxfp4_nib_to_i8(b3 >> 4u));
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
        const uint8_t b0 = bp[1u + (g << 2u) + 0u];
        const uint8_t b1 = bp[1u + (g << 2u) + 1u];
        const uint8_t b2 = bp[1u + (g << 2u) + 2u];
        const uint8_t b3 = bp[1u + (g << 2u) + 3u];
        out->q[g] = rad_ggml_pack_i8x4(
            mxfp4_nib_to_i8(b0 & 0x0Fu), mxfp4_nib_to_i8(b1 & 0x0Fu),
            mxfp4_nib_to_i8(b2 & 0x0Fu), mxfp4_nib_to_i8(b3 & 0x0Fu));
        out->q[g + 4u] = rad_ggml_pack_i8x4(
            mxfp4_nib_to_i8(b0 >> 4u), mxfp4_nib_to_i8(b1 >> 4u),
            mxfp4_nib_to_i8(b2 >> 4u), mxfp4_nib_to_i8(b3 >> 4u));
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

__device__ __forceinline__ float subwarp32_xor(float v, int mask) {
#if defined(__CUDACC__)
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
#elif defined(__HIPCC__)
    return __shfl_xor(v, mask, 32);
#else
    (void)mask;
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
    const uint32_t b1 = __shfl_down_sync(0xffffffffu, qu, 1);
    const uint32_t b2 = __shfl_down_sync(0xffffffffu, qu, 2);
    const uint32_t b3 = __shfl_down_sync(0xffffffffu, qu, 3);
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
// 1c. Warp-Coalesced High-Bandwidth Q4_K Decode GEMV (M == 1)
//     All 32 lanes read one Q4_K superblock's 128-byte qs[] in ONE contiguous 128B load!
//     Each lane decodes BOTH low & high nibbles (2 dp4a ops), cutting memory transactions ~8x.
// ============================================================================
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
    const auto* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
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

    const uint32_t n     = lane >> 4;          // 0..1 (128-elem half)
    const uint32_t is_hi = (lane >> 3) & 1u;   // 0..1 (t & 1)
    const uint32_t g     = lane & 7u;          // 0..7 (4-byte word within 32-byte stripe)
    const uint32_t t0    = is_hi;              // 0 or 1
    const uint32_t t1    = is_hi + 2u;         // 2 or 3
    const uint32_t n_blks = K >> 8;
    const uint8_t* w_row = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < n_blks; ++blk) {
        const uint8_t* b = w_row + static_cast<std::size_t>(blk) * 210u;
        const uint32_t ql_w = q6k_ld_u32_aligned2(b + (lane << 2));
        const uint32_t qh_w = q6k_ld_u32_aligned2(b + 128 + (n << 5) + (g << 2));
        const int8_t* sc    = reinterpret_cast<const int8_t*>(b + 192);
        const float d       = rad_ggml_f16_to_f32(*reinterpret_cast<const uint16_t*>(b + 208));

        const uint32_t q6_0 = (ql_w & 0x0F0F0F0Fu) | (((qh_w >> (2u * t0)) & 0x03030303u) << 4);
        const uint32_t q6_1 = ((ql_w >> 4) & 0x0F0F0F0Fu) | (((qh_w >> (2u * t1)) & 0x03030303u) << 4);

        const RadGgmlQ8_1& x0 = q8_a[blk * 8u + 4u * n + t0];
        const RadGgmlQ8_1& x1 = q8_a[blk * 8u + 4u * n + t1];
        // q6 bytes are in [0..63] <= 127, so direct sdot4(q6, x) - 32 * sum(x) eliminates 48 unpack/repack ops!
        const int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>(q6_0), x0.q[g], 0);
        const int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>(q6_1), x1.q[g], 0);

        const int s0 = static_cast<int>(sc[8u * n + 2u * t0 + (g >> 2)]);
        const int s1 = static_cast<int>(sc[8u * n + 2u * t1 + (g >> 2)]);
        acc = fmaf(d * x0.d, static_cast<float>(s0 * dp0), acc);
        acc = fmaf(d * x1.d, static_cast<float>(s1 * dp1), acc);
        if ((g & 3u) == 0u) {
            const float xs0 = (g == 0u) ? x0.s0 : x0.s1;
            const float xs1 = (g == 0u) ? x1.s0 : x1.s1;
            acc = fmaf(-32.0f * d * static_cast<float>(s0), xs0, acc);
            acc = fmaf(-32.0f * d * static_cast<float>(s1), xs1, acc);
        }
    }

    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[n_col];
        C[n_col] = val;
    }
}

// Multi-token (2 <= MB <= 7) Warp-Coalesced Q6_K GEMV (1x weight read for MTP verify on Qwen4 ssm_out!)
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

    const uint32_t n      = lane >> 4;
    const uint32_t is_hi  = (lane >> 3) & 1u;
    const uint32_t g      = lane & 7u;
    const uint32_t t0     = is_hi;
    const uint32_t t1     = is_hi + 2u;
    const uint32_t n_u    = K >> 5;
    const uint32_t n_blks = K >> 8;
    const uint8_t* w_row  = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

    for (uint32_t blk = 0; blk < n_blks; ++blk) {
        const uint8_t* b = w_row + static_cast<std::size_t>(blk) * 210u;
        const uint32_t ql_w = q6k_ld_u32_aligned2(b + (lane << 2));
        const uint32_t qh_w = q6k_ld_u32_aligned2(b + 128 + (n << 5) + (g << 2));
        const int8_t* sc    = reinterpret_cast<const int8_t*>(b + 192);
        const float d       = rad_ggml_f16_to_f32(*reinterpret_cast<const uint16_t*>(b + 208));

        const int32_t q6_0 = static_cast<int32_t>((ql_w & 0x0F0F0F0Fu) | (((qh_w >> (2u * t0)) & 0x03030303u) << 4));
        const int32_t q6_1 = static_cast<int32_t>(((ql_w >> 4) & 0x0F0F0F0Fu) | (((qh_w >> (2u * t1)) & 0x03030303u) << 4));
        const int s0 = static_cast<int>(sc[8u * n + 2u * t0 + (g >> 2)]);
        const int s1 = static_cast<int>(sc[8u * n + 2u * t1 + (g >> 2)]);
        const float ds0_neg = -32.0f * d * static_cast<float>(s0);
        const float ds1_neg = -32.0f * d * static_cast<float>(s1);

        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const std::size_t mb_off = static_cast<std::size_t>(m) * n_u + blk * 8u + 4u * n;
            const RadGgmlQ8_1& x0 = q8_a[mb_off + t0];
            const RadGgmlQ8_1& x1 = q8_a[mb_off + t1];
            const int32_t dp0 = rad_ggml_sdot4(q6_0, x0.q[g], 0);
            const int32_t dp1 = rad_ggml_sdot4(q6_1, x1.q[g], 0);
            acc[m] = fmaf(d * x0.d, static_cast<float>(s0 * dp0), acc[m]);
            acc[m] = fmaf(d * x1.d, static_cast<float>(s1 * dp1), acc[m]);
            if ((g & 3u) == 0u) {
                const float xs0 = (g == 0u) ? x0.s0 : x0.s1;
                const float xs1 = (g == 0u) ? x1.s0 : x1.s1;
                acc[m] = fmaf(ds0_neg, xs0, acc[m]);
                acc[m] = fmaf(ds1_neg, xs1, acc[m]);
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

    const uint32_t sub   = lane >> 3;  // 0..3 -> which of 4 consecutive Q8_0 blocks
    const uint32_t g     = lane & 7u;  // 0..7 -> which 4-byte int8x4 word inside block
    const uint32_t n_u   = K >> 5;
    const uint8_t* w_row = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc = 0.0f;
    for (uint32_t u = sub; u < n_u; u += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint32_t wp = q6k_ld_u32_aligned2(b + 2u + (g << 2));
        const RadGgmlQ8_1& x = q8_a[u];
        const int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(wp), x.q[g], 0);
        acc = fmaf(d * x.d, static_cast<float>(dp), acc);
    }

    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[n_col];
        C[n_col] = val;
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

    const uint32_t sub   = lane >> 3;
    const uint32_t g     = lane & 7u;
    const uint32_t n_u   = K >> 5;
    const uint8_t* w_row = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc = 0.0f;
    for (uint32_t u = sub; u < n_u; u += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint32_t wp = q6k_ld_u32_aligned2(b + 2u + (g << 2));
        const RadGgmlQ8_1& x = q8_a[u];
        const int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(wp), x.q[g], 0);
        acc = fmaf(d * x.d, static_cast<float>(dp), acc);
    }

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
__global__ void __launch_bounds__(128)
k_gemv_q5_k_m1(const RadGgmlQ8_1* __restrict__ q8_a, const uint8_t* __restrict__ B,
               float* __restrict__ C, uint32_t N, uint32_t K, std::size_t row_bytes,
               float alpha, float beta) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_col = blockIdx.x * 4u + warp;
    if (n_col >= N) return;

    const uint32_t pair = lane >> 3;  // 0..3 -> sub-blocks (2*pair, 2*pair+1)
    const uint32_t g    = lane & 7u;  // 0..7 -> 4-byte word inside 32-byte chunk
    const uint32_t u0   = pair << 1;
    const uint32_t u1   = u0 + 1u;
    const uint32_t n_blks = K >> 8;
    const uint8_t* w_row = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < n_blks; ++blk) {
        const uint8_t* b = w_row + static_cast<std::size_t>(blk) * 176u;
        float d_sc0 = 0.0f, d_sc1 = 0.0f;
        float dmin_v = 0.0f;
        uint8_t mn0 = 0u, mn1 = 0u;
        if (g == 0u) {
            const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(b));
            const float d    = rad_ggml_f16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
            dmin_v           = rad_ggml_f16_to_f32(static_cast<uint16_t>(dm >> 16u));
            uint8_t sc0, sc1;
            rad_ggml_k4_scale_min(static_cast<int>(u0), b + 4, &sc0, &mn0);
            rad_ggml_k4_scale_min(static_cast<int>(u1), b + 4, &sc1, &mn1);
            d_sc0 = d * static_cast<float>(sc0);
            d_sc1 = d * static_cast<float>(sc1);
        }
        const int src_l = static_cast<int>(pair << 3u);
        d_sc0 = __shfl_sync(0xffffffffu, d_sc0, src_l);
        d_sc1 = __shfl_sync(0xffffffffu, d_sc1, src_l);

        // b + 48 is 16-byte aligned (176 = 11 * 16), b + 16 is 16-byte aligned!
        const uint32_t ql_w = __ldg(reinterpret_cast<const uint32_t*>(b + 48 + (lane << 2)));
        const uint32_t qh_w = __ldg(reinterpret_cast<const uint32_t*>(b + 16 + (g << 2)));
        const uint32_t hi0  = ((qh_w >> u0) & 0x01010101u) << 4;
        const uint32_t hi1  = ((qh_w >> u1) & 0x01010101u) << 4;

        const RadGgmlQ8_1& x0 = q8_a[blk * 8u + u0];
        const RadGgmlQ8_1& x1 = q8_a[blk * 8u + u1];
        const int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>((ql_w & 0x0F0F0F0Fu) | hi0), x0.q[g], 0);
        const int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>(((ql_w >> 4) & 0x0F0F0F0Fu) | hi1), x1.q[g], 0);

        acc = fmaf(d_sc0 * x0.d, static_cast<float>(dp0), acc);
        acc = fmaf(d_sc1 * x1.d, static_cast<float>(dp1), acc);
        if (g == 0u) {
            acc = fmaf(-dmin_v * static_cast<float>(mn0), x0.s0 + x0.s1, acc);
            acc = fmaf(-dmin_v * static_cast<float>(mn1), x1.s0 + x1.s1, acc);
        }
    }

    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[n_col];
        C[n_col] = val;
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

    const uint32_t sub   = lane >> 3;
    const uint32_t g     = lane & 7u;
    const uint32_t n_u   = K >> 5;
    const uint8_t* w_row = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

    for (uint32_t u = sub; u < n_u; u += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const int32_t wp = static_cast<int32_t>(q6k_ld_u32_aligned2(b + 2u + (g << 2)));
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const RadGgmlQ8_1& x = q8_a[static_cast<std::size_t>(m) * n_u + u];
            const int32_t dp = rad_ggml_sdot4(wp, x.q[g], 0);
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

    const uint32_t sub = lane >> 3;
    const uint32_t g   = lane & 7u;
    const uint32_t n_u = K >> 5;

    float acc = 0.0f;
    for (uint32_t u = sub; u < n_u; u += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint32_t wp = q6k_ld_u32_aligned2(b + 2u + (g << 2));
        const RadGgmlQ8_1& x = q8_a[u];
        const int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(wp), x.q[g], 0);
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

    const uint32_t sub = lane >> 3;
    const uint32_t g   = lane & 7u;
    const uint32_t n_u = K >> 5;

    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

    for (uint32_t u = sub; u < n_u; u += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const int32_t wp = static_cast<int32_t>(q6k_ld_u32_aligned2(b + 2u + (g << 2)));
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const RadGgmlQ8_1& x = q8_a[static_cast<std::size_t>(m) * n_u + u];
            const int32_t dp = rad_ggml_sdot4(wp, x.q[g], 0);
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

// Multi-token (2 <= M <= 8) Warp-Coalesced Q5_K GEMV for Speculative Decoding Verify (1x weight reads!)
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

    const uint32_t pair   = lane >> 3;
    const uint32_t g      = lane & 7u;
    const uint32_t u0     = pair << 1;
    const uint32_t u1     = u0 + 1u;
    const uint32_t n_u    = K >> 5;
    const uint32_t n_blks = K >> 8;
    const uint8_t* w_row  = B + static_cast<std::size_t>(n_col) * row_bytes;

    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

    for (uint32_t blk = 0; blk < n_blks; ++blk) {
        const uint8_t* b = w_row + static_cast<std::size_t>(blk) * 176u;
        const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(b));
        const float d     = rad_ggml_f16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        const float dmin  = rad_ggml_f16_to_f32(static_cast<uint16_t>(dm >> 16u));
        uint8_t sc0, mn0, sc1, mn1;
        rad_ggml_k4_scale_min(static_cast<int>(u0), b + 4, &sc0, &mn0);
        rad_ggml_k4_scale_min(static_cast<int>(u1), b + 4, &sc1, &mn1);
        const float d_sc0 = d * static_cast<float>(sc0);
        const float d_sc1 = d * static_cast<float>(sc1);
        const float n_mn0 = -dmin * static_cast<float>(mn0);
        const float n_mn1 = -dmin * static_cast<float>(mn1);

        const uint32_t ql_w = __ldg(reinterpret_cast<const uint32_t*>(b + 48 + (lane << 2)));
        const uint32_t qh_w = __ldg(reinterpret_cast<const uint32_t*>(b + 16 + (g << 2)));
        const int32_t w0 = static_cast<int32_t>((ql_w & 0x0F0F0F0Fu) | (((qh_w >> u0) & 0x01010101u) << 4));
        const int32_t w1 = static_cast<int32_t>(((ql_w >> 4) & 0x0F0F0F0Fu) | (((qh_w >> u1) & 0x01010101u) << 4));

        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const std::size_t mb_off = static_cast<std::size_t>(m) * n_u + blk * 8u;
            const RadGgmlQ8_1& x0 = q8_a[mb_off + u0];
            const RadGgmlQ8_1& x1 = q8_a[mb_off + u1];
            const int32_t dp0 = rad_ggml_sdot4(w0, x0.q[g], 0);
            const int32_t dp1 = rad_ggml_sdot4(w1, x1.q[g], 0);
            acc[m] = fmaf(d_sc0 * x0.d, static_cast<float>(dp0), acc[m]);
            acc[m] = fmaf(d_sc1 * x1.d, static_cast<float>(dp1), acc[m]);
            if (g == 0u) {
                acc[m] = fmaf(n_mn0, x0.s0 + x0.s1, acc[m]);
                acc[m] = fmaf(n_mn1, x1.s0 + x1.s1, acc[m]);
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

template <typename StreamT>
inline bool launch_dequant_to_nvfp4(DType dt, StreamT stream, const uint8_t* src,
                                    uint8_t* dst_fp4, uint8_t* dst_sf,
                                    uint32_t N, uint32_t N_pad, uint32_t K) {
    if ((K & 63u) != 0u) return false;
    const int rad_ty = dtype_to_rad_ggml(dt);
    if (rad_ty < 0) return false;
    const uint32_t r_pad = (N_pad + 127u) & ~127u;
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
template <typename StreamT>
inline bool launch_ggml_gemm(DType dt, StreamT stream, GpuMmaKind mma_kind,
                             const float* A, const uint8_t* B, float* C,
                             uint32_t M, uint32_t N, uint32_t K, float alpha, float beta,
                             RadGgmlQ8_1* q8_scratch = nullptr, bool use_int8_mma = false) {
    const int rad_ty = dtype_to_rad_ggml(dt);
    const dim3 dense_wmma_grd((N + 31u) / 32u, (M + 31u) / 32u, 1u);
    if (rad_ty < 0) {
        uint32_t code = 0xFFFFFFFFu;
        if (dt == DType::F16) code = 1u;
        else if (dt == DType::BF16) code = 2u;
        else if (dt == DType::FP8_E4M3) code = 7u;
        else if (dt == DType::MXFP4) code = 8u;
        else return false;
        if (mma_kind == GpuMmaKind::CudaWmma && M >= 16u && (K & 31u) == 0u) {
            k_gemm_dense_cuda_wmma<<<dense_wmma_grd, 128u, 0, stream>>>(A, B, C, M, N, K, code, alpha, beta);
            return true;
        }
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
                           (rad_ty == RAD_GG_IQ3_XXS);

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

    const bool use_preq = (q8_scratch != nullptr && !allow_mma && (K & 31u) == 0u && is_q8_fmt);
    if (use_preq) {
        const uint32_t total_slabs = M * (K >> 5);
        k_quantize_q8_1<<<(total_slabs + 3u) / 4u, 128u, 0, stream>>>(A, q8_scratch, total_slabs);
    }

    // Fast specialized warp-coalesced & Blackwell Tensor Core WMMA kernels for Q4_K, Q5_K, Q6_K!
    if (rad_ty == RAD_GG_Q4_K && (K & 255u) == 0u) {
        if (M >= 8u && mma_kind == GpuMmaKind::CudaWmma) {
            k_q4k_cuda_wmma_prefill<<<mma64_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta);
            return true;
        }
        if (use_preq && M == 1u) {
            k_gemv_q4_k_m1<<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
            return true;
        }
    }
    if (rad_ty == RAD_GG_Q5_K && (K & 255u) == 0u) {
        if (M >= 13u && mma_kind == GpuMmaKind::CudaWmma) {
            k_q5k_cuda_wmma_prefill<<<mma64_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta);
            return true;
        }
        if (use_preq && M == 1u) {
            k_gemv_q5_k_m1<<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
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
            k_gemv_q6_k_m1<<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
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
            } else {
                k_gemv_q8_0_m1<<<preq_grd, 128u, 0, stream>>>(q8_scratch, B, C, N, K, rb, alpha, beta);
            }
            return true;
        }
        if (M >= 2u && M <= 12u) {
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
        SI_GG_IQ_CASE(RAD_GG_IQ2_XXS)
        SI_GG_IQ_CASE(RAD_GG_IQ2_XS)
        SI_GG_IQ_CASE(RAD_GG_IQ2_S)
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
