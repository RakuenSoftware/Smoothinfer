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
//     128 threads = 4 warps (2x2 grid of 16x16 Tensor Core tiles = 32x32 output tile).
//     Cooperatively dequantizes ANY of the 19 GGUF formats into FP16 shared memory and
//     accumulates in FP32 via nvcuda::wmma::mma_sync!
// ============================================================================
template <int T>
__global__ void __launch_bounds__(128)
k_ggml_cuda_wmma_prefill(const float* __restrict__ A, const uint8_t* __restrict__ B, float* __restrict__ C,
                         uint32_t M, uint32_t N, uint32_t K, std::size_t row_bytes, float alpha, float beta) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3
    const uint32_t wy   = warp >> 1;  // 0..1 -> M tile (16 rows each)
    const uint32_t wx   = warp & 1u;  // 0..1 -> N tile (16 cols each)

    const uint32_t n0 = blockIdx.x * 32u;
    const uint32_t m0 = blockIdx.y * 32u;
    const int n_units = static_cast<int>(K >> 5);

    __shared__ alignas(16) half  s_A[32][32];
    __shared__ alignas(16) half  s_B[32][32];
    __shared__ alignas(16) float s_C[32][32];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int u = 0; u < n_units; ++u) {
        // Cooperatively load A[m0..m0+31, u*32..u*32+31] -> s_A[32][32] (1024 elems / 128 threads = 8/thread)
        #pragma unroll
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t r = idx >> 5;
            const uint32_t c = idx & 31u;
            const uint32_t gm = m0 + r;
            s_A[r][c] = (gm < M) ? __float2half(A[static_cast<std::size_t>(gm) * K + static_cast<std::size_t>(u) * 32u + c])
                                 : __float2half(0.0f);
        }
        // Cooperatively dequantize B[n0..n0+31, u*32..u*32+31] -> s_B[32][32]
        if (tid < 32u) {
            const uint32_t gn = n0 + tid;
            if (gn < N) {
                float wv[32];
                rad_ggml_decode32<T>(B + static_cast<std::size_t>(gn) * row_bytes, u, wv);
                #pragma unroll
                for (uint32_t j = 0; j < 32u; ++j) s_B[tid][j] = __float2half(wv[j]);
            } else {
                #pragma unroll
                for (uint32_t j = 0; j < 32u; ++j) s_B[tid][j] = __float2half(0.0f);
            }
        }
        __syncthreads();

        // 2x Tensor Core 16x16x16 MMAs across K_tile=32 (s_B[n][k] is col_major KxN with ldm=32!)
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
                    const uint32_t ebits = static_cast<uint32_t>(bp[0]) << 23;
                    float sc;
                    std::memcpy(&sc, &ebits, sizeof(sc));
                    const uint8_t pk = bp[1 + (c >> 1)];
                    bv = fp4_e2m1_to_f32(((c & 1u) == 0u) ? (pk & 0x0Fu) : (pk >> 4)) * sc;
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
                const uint32_t ebits = static_cast<uint32_t>(bp[0]) << 23;
                float sc;
                std::memcpy(&sc, &ebits, sizeof(sc));
                float s[kRowsPass] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t pk = bp[1 + j];
                    const float q0 = fp4_e2m1_to_f32(pk & 0x0Fu);
                    const float q1 = fp4_e2m1_to_f32(pk >> 4);
                    const uint32_t k0 = (blk << 5) + 2 * j;
                    for (int r = 0; r < mp; ++r) {
                        const float* ar = A + static_cast<std::size_t>(m0 + r) * K;
                        s[r] = fmaf(ar[k0], q0, fmaf(ar[k0 + 1], q1, s[r]));
                    }
                }
                for (int r = 0; r < mp; ++r) acc[r] = fmaf(s[r], sc, acc[r]);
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
        const uint32_t ebits = static_cast<uint32_t>(bp[0]) << 23;
        float sc;
        std::memcpy(&sc, &ebits, sizeof(sc));
        const uint32_t j = d & 31u;
        const uint8_t pk = bp[1 + (j >> 1)];
        val = fp4_e2m1_to_f32(((j & 1u) == 0u) ? (pk & 0x0Fu) : (pk >> 4)) * sc;
    }
    out[idx] = val * scale;
}

// ============================================================================
// 6. Portable Launch Helpers (shared by CUDA & HIP backends!)
// ============================================================================
template <typename StreamT>
inline bool launch_ggml_gemm(DType dt, StreamT stream, GpuMmaKind mma_kind,
                             const float* A, const uint8_t* B, float* C,
                             uint32_t M, uint32_t N, uint32_t K, float alpha, float beta) {
    const int rad_ty = dtype_to_rad_ggml(dt);
    const dim3 cuda_wmma_grd((N + 31u) / 32u, (M + 31u) / 32u, 1u);
    if (rad_ty < 0) {
        uint32_t code = 0xFFFFFFFFu;
        if (dt == DType::F16) code = 1u;
        else if (dt == DType::BF16) code = 2u;
        else if (dt == DType::FP8_E4M3) code = 7u;
        else if (dt == DType::MXFP4) code = 8u;
        else return false;
        if (mma_kind == GpuMmaKind::CudaWmma && M >= 16u && (K & 31u) == 0u) {
            k_gemm_dense_cuda_wmma<<<cuda_wmma_grd, 128u, 0, stream>>>(A, B, C, M, N, K, code, alpha, beta);
            return true;
        }
        const dim3 grd((N + 7u) / 8u, 1u, 1u);
        k_gemm_dense_lowp<<<grd, 256u, 0, stream>>>(A, B, C, M, N, K, code, alpha, beta);
        return true;
    }

    const std::size_t rb = dtype_nbytes(dt, K);
    const dim3 gemv_grd((N + 7u) / 8u, 1u, 1u);
    const dim3 amd_mma_grd((N + 63u) / 64u, (M + 63u) / 64u, 1u);
    const bool allow_mma = (M >= 16u && (K & 31u) == 0u);

#define SI_GG_Q8_CASE(ENUM) \
    case ENUM: \
        if (allow_mma && mma_kind == GpuMmaKind::CudaWmma) \
            k_ggml_cuda_wmma_prefill<ENUM><<<cuda_wmma_grd, 128u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta); \
        else if (allow_mma && mma_kind == GpuMmaKind::Rdna3Wmma) \
            k_ggml_rdna3_wmma_prefill<ENUM><<<amd_mma_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta); \
        else if (allow_mma && mma_kind == GpuMmaKind::Rdna4Wmma) \
            k_ggml_rdna4_wmma_prefill<ENUM><<<amd_mma_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta); \
        else if (allow_mma && mma_kind == GpuMmaKind::CdnaMfma) \
            k_ggml_cdna_mfma_prefill<ENUM><<<amd_mma_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta); \
        else \
            k_ggml_gemv_q8<ENUM><<<gemv_grd, 256u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta); \
        return true;

#define SI_GG_IQ_CASE(ENUM) \
    case ENUM: \
        if (allow_mma && mma_kind == GpuMmaKind::CudaWmma) \
            k_ggml_cuda_wmma_prefill<ENUM><<<cuda_wmma_grd, 128u, 0, stream>>>(A, B, C, M, N, K, rb, alpha, beta); \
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
        SI_GG_IQ_CASE(RAD_GG_IQ3_XXS)
        SI_GG_IQ_CASE(RAD_GG_IQ3_S)
        SI_GG_IQ_CASE(RAD_GG_IQ1_S)
        SI_GG_IQ_CASE(RAD_GG_IQ1_M)
        default: return false;
    }
#undef SI_GG_Q8_CASE
#undef SI_GG_IQ_CASE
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
