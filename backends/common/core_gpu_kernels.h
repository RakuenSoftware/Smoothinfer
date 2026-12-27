#pragma once

// Portable CUDA + HIP core GPU kernels (elementwise, norms, softmax, RoPE,
// argmax, logit filtering, and F32 GEMV/GEMM). Single source of truth shared
// by backends/cuda/cuda_backend.cu and backends/hip/hip_backend.hip so neither
// backend can drift.

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "smoothinfer/hal.h"
#include "ggml_gpu_kernels.h"

namespace si::gpu {

__device__ __forceinline__ float4 core_ldg_f4(const float4* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return *p;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float core_block_sum_f32(float v, float* s_warp) {
    const uint32_t tid = threadIdx.x;
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t lane = tid % static_cast<uint32_t>(warpSize);
    const uint32_t warp = tid / static_cast<uint32_t>(warpSize);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    v += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x401Fu));
    v += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x201Fu));
    v += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x101Fu));
    v += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x081Fu));
    v += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x041Fu));
#else
    for (int off = warpSize >> 1; off > 0; off >>= 1) v += __shfl_xor(v, off);
#endif
    if (lane == 0u) s_warp[warp] = v;
    __syncthreads();
    const uint32_t nwarps = blockDim.x / static_cast<uint32_t>(warpSize);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0u; w < nwarps; ++w) total += s_warp[w];
        s_warp[0] = total;
    }
    __syncthreads();
    return s_warp[0];
#else
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nw   = blockDim.x >> 5u;
    v = subwarp32_sum(v);
    if (lane == 0u) s_warp[warp] = v;
    __syncthreads();
    float tot = (tid < nw) ? s_warp[tid] : 0.0f;
    if (warp == 0u) {
        tot = subwarp32_sum(tot);
        if (lane == 0u) s_warp[0] = tot;
    }
    __syncthreads();
    return s_warp[0];
#endif
}

__device__ __forceinline__ void core_store_f16_x4(uint2* __restrict__ dst, std::size_t idx, float4 yv) {
#if defined(__HIP_DEVICE_COMPILE__)
    union { __fp16 h[2]; uint32_t u; } p0, p1;
    p0.h[0] = static_cast<__fp16>(yv.x); p0.h[1] = static_cast<__fp16>(yv.y);
    p1.h[0] = static_cast<__fp16>(yv.z); p1.h[1] = static_cast<__fp16>(yv.w);
    dst[idx] = make_uint2(p0.u, p1.u);
#else
    const __half2 h0 = __floats2half2_rn(yv.x, yv.y);
    const __half2 h1 = __floats2half2_rn(yv.z, yv.w);
    uint32_t u0, u1;
    memcpy(&u0, &h0, sizeof(u0));
    memcpy(&u1, &h1, sizeof(u1));
    dst[idx] = make_uint2(u0, u1);
#endif
}

// ============================================================================
// Elementwise ops
// ============================================================================

__global__ void k_add(const float* a, const float* b, float* y, uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = a[i] + b[i];
}

__global__ void k_silu_mul(const float* gate, const float* up, float* y, uint32_t count, uint32_t use_gelu) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float g = gate[i];
        float act;
        if (use_gelu) {
            const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
            act = 0.5f * g * (1.0f + tanhf(inner));
        } else {
            act = g / (1.0f + expf(-g));
        }
        y[i] = act * up[i];
    }
}

__global__ void k_scale_add(const float* x, float* y, uint32_t count, float scale) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] += scale * x[i];
}

__global__ void k_bias_add(const float* bias, float* y, uint32_t total, uint32_t cols) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] += bias[i % cols];
}

// ============================================================================
// RMSNorm family (plain, residual-fused, post-norm + next pre-norm fused)
// ============================================================================

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                          uint32_t rows, uint32_t cols, float eps, uint32_t add_one,
                          uint32_t slice_off = 0u, uint32_t slice_cols = 0u,
                          uint2* __restrict__ y_f16 = nullptr) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[16];
    const uint32_t tid = threadIdx.x;
    const std::size_t base = static_cast<std::size_t>(row) * cols;

    float partial = 0.0f;
    if ((cols & 3u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const uint32_t c4 = cols >> 2u;
        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 v = x4[i];
            partial = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, partial))));
        }
    } else {
        for (uint32_t c = tid; c < cols; c += blockDim.x) {
            const float v = x[base + c];
            partial = fmaf(v, v, partial);
        }
    }
    const float inv_rms = rsqrtf(core_block_sum_f32(partial, s_warp) / static_cast<float>(cols) + eps);

    if (slice_cols > 0u) {
        const std::size_t y_base = static_cast<std::size_t>(row) * slice_cols;
        if (((slice_off | slice_cols) & 3u) == 0u) {
            const float4* x4 = reinterpret_cast<const float4*>(x + base + slice_off);
            const float4* w4 = reinterpret_cast<const float4*>(w + slice_off);
            float4* y4 = reinterpret_cast<float4*>(y + y_base);
            const uint32_t sc4 = slice_cols >> 2u;
            for (uint32_t i = tid; i < sc4; i += blockDim.x) {
                const float4 xv = x4[i];
                const float4 wv = w4[i];
                const float w0 = add_one ? (1.0f + wv.x) : wv.x;
                const float w1 = add_one ? (1.0f + wv.y) : wv.y;
                const float w2 = add_one ? (1.0f + wv.z) : wv.z;
                const float w3 = add_one ? (1.0f + wv.w) : wv.w;
                y4[i] = make_float4(xv.x * inv_rms * w0, xv.y * inv_rms * w1,
                                    xv.z * inv_rms * w2, xv.w * inv_rms * w3);
            }
        } else {
            for (uint32_t c = tid; c < slice_cols; c += blockDim.x) {
                const float g = add_one ? (1.0f + w[slice_off + c]) : w[slice_off + c];
                y[y_base + c] = x[base + slice_off + c] * inv_rms * g;
            }
        }
        return;
    }

    if ((cols & 3u) == 0u) {
        const uint32_t c4 = cols >> 2u;
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y + base);
        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 v = x4[i];
            const float4 ww = w4[i];
            const float w0 = add_one ? (1.0f + ww.x) : ww.x;
            const float w1 = add_one ? (1.0f + ww.y) : ww.y;
            const float w2 = add_one ? (1.0f + ww.z) : ww.z;
            const float w3 = add_one ? (1.0f + ww.w) : ww.w;
            const float4 yv = make_float4(v.x * inv_rms * w0, v.y * inv_rms * w1,
                                          v.z * inv_rms * w2, v.w * inv_rms * w3);
            y4[i] = yv;
            if (y_f16) core_store_f16_x4(y_f16, static_cast<std::size_t>(row) * c4 + i, yv);
        }
        return;
    }
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float weight = add_one ? (1.0f + w[c]) : w[c];
        y[base + c] = x[base + c] * inv_rms * weight;
    }
}

__global__ void k_add_rmsnorm(const float* __restrict__ a, const float* __restrict__ b,
                              const float* __restrict__ w, float* __restrict__ h_out,
                              float* __restrict__ y_norm,
                              uint32_t rows, uint32_t cols, float eps, uint32_t add_one,
                              uint2* __restrict__ y_f16 = nullptr) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[16];
    const uint32_t tid = threadIdx.x;
    const std::size_t base = static_cast<std::size_t>(row) * cols;

    if ((cols & 3u) == 0u) {
        const uint32_t c4 = cols >> 2u;
        const float4* a4 = reinterpret_cast<const float4*>(a + base);
        const float4* b4 = reinterpret_cast<const float4*>(b + base);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* h4 = reinterpret_cast<float4*>(h_out + base);
        float4* y4 = reinterpret_cast<float4*>(y_norm + base);
        float partial = 0.0f;
        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 av = a4[i];
            const float4 bv = b4[i];
            const float4 hv = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
            h4[i] = hv;
            partial = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, partial))));
        }
        const float inv_rms = rsqrtf(core_block_sum_f32(partial, s_warp) / static_cast<float>(cols) + eps);
        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 hv = h4[i];
            const float4 ww = w4[i];
            const float w0 = add_one ? (1.0f + ww.x) : ww.x;
            const float w1 = add_one ? (1.0f + ww.y) : ww.y;
            const float w2 = add_one ? (1.0f + ww.z) : ww.z;
            const float w3 = add_one ? (1.0f + ww.w) : ww.w;
            const float4 yv = make_float4(hv.x * inv_rms * w0, hv.y * inv_rms * w1,
                                          hv.z * inv_rms * w2, hv.w * inv_rms * w3);
            y4[i] = yv;
            if (y_f16) core_store_f16_x4(y_f16, static_cast<std::size_t>(row) * c4 + i, yv);
        }
        return;
    }
    float partial = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float hv = a[base + c] + b[base + c];
        h_out[base + c] = hv;
        partial = fmaf(hv, hv, partial);
    }
    const float inv_rms = rsqrtf(core_block_sum_f32(partial, s_warp) / static_cast<float>(cols) + eps);
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float weight = add_one ? (1.0f + w[c]) : w[c];
        y_norm[base + c] = h_out[base + c] * inv_rms * weight;
    }
}

__global__ void k_postnorm_add_rmsnorm(const float* __restrict__ a, const float* __restrict__ b,
                                       const float* __restrict__ w_post, const float* __restrict__ w_next,
                                       float* __restrict__ h_out, float* __restrict__ y_norm,
                                       uint32_t rows, uint32_t cols,
                                       float post_eps, uint32_t post_add_one,
                                       float next_eps, uint32_t next_add_one,
                                       uint2* __restrict__ y_f16 = nullptr) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[16];
    const uint32_t tid = threadIdx.x;
    const std::size_t base = static_cast<std::size_t>(row) * cols;

    if ((cols & 3u) == 0u) {
        const uint32_t c4 = cols >> 2u;
        const float4* a4  = reinterpret_cast<const float4*>(a + base);
        const float4* b4  = reinterpret_cast<const float4*>(b + base);
        const float4* wp4 = reinterpret_cast<const float4*>(w_post);
        const float4* wn4 = reinterpret_cast<const float4*>(w_next);
        float4* h4 = reinterpret_cast<float4*>(h_out + base);
        float4* y4 = reinterpret_cast<float4*>(y_norm + base);
        // Register-cached fast path (0 redundant HBM reads of b & h_out for cols <= 4 * blockDim.x * 4, e.g. <= 8192 @ 512t).
        if (c4 <= blockDim.x * 4u) {
            float4 br[4];
            float sum_b = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t i = tid + k * blockDim.x;
                if (i < c4) {
                    const float4 bv = b4[i];
                    br[k] = bv;
                    sum_b = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, sum_b))));
                }
            }
            const float inv_post = rsqrtf(core_block_sum_f32(sum_b, s_warp) / static_cast<float>(cols) + post_eps);

            float4 hr[4];
            float sum_h = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t i = tid + k * blockDim.x;
                if (i < c4) {
                    const float4 av = a4[i];
                    const float4 bv = br[k];
                    const float4 wp = wp4[i];
                    const float p0 = post_add_one ? (1.0f + wp.x) : wp.x;
                    const float p1 = post_add_one ? (1.0f + wp.y) : wp.y;
                    const float p2 = post_add_one ? (1.0f + wp.z) : wp.z;
                    const float p3 = post_add_one ? (1.0f + wp.w) : wp.w;
                    const float4 hv = make_float4(
                        fmaf(bv.x * inv_post, p0, av.x),
                        fmaf(bv.y * inv_post, p1, av.y),
                        fmaf(bv.z * inv_post, p2, av.z),
                        fmaf(bv.w * inv_post, p3, av.w));
                    hr[k] = hv;
                    h4[i] = hv;
                    sum_h = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sum_h))));
                }
            }
            const float inv_next = rsqrtf(core_block_sum_f32(sum_h, s_warp) / static_cast<float>(cols) + next_eps);

            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t i = tid + k * blockDim.x;
                if (i < c4) {
                    const float4 hv = hr[k];
                    const float4 wn = wn4[i];
                    const float n0 = next_add_one ? (1.0f + wn.x) : wn.x;
                    const float n1 = next_add_one ? (1.0f + wn.y) : wn.y;
                    const float n2 = next_add_one ? (1.0f + wn.z) : wn.z;
                    const float n3 = next_add_one ? (1.0f + wn.w) : wn.w;
                    const float4 yv = make_float4(hv.x * inv_next * n0, hv.y * inv_next * n1,
                                                  hv.z * inv_next * n2, hv.w * inv_next * n3);
                    y4[i] = yv;
                    if (y_f16) core_store_f16_x4(y_f16, static_cast<std::size_t>(row) * c4 + i, yv);
                }
            }
            return;
        }
        float sum_b = 0.0f;
        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 bv = b4[i];
            sum_b = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, sum_b))));
        }
        const float inv_post = rsqrtf(core_block_sum_f32(sum_b, s_warp) / static_cast<float>(cols) + post_eps);

        float sum_h = 0.0f;
        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 av = a4[i];
            const float4 bv = b4[i];
            const float4 wp = wp4[i];
            const float p0 = post_add_one ? (1.0f + wp.x) : wp.x;
            const float p1 = post_add_one ? (1.0f + wp.y) : wp.y;
            const float p2 = post_add_one ? (1.0f + wp.z) : wp.z;
            const float p3 = post_add_one ? (1.0f + wp.w) : wp.w;
            const float4 hv = make_float4(
                fmaf(bv.x * inv_post, p0, av.x),
                fmaf(bv.y * inv_post, p1, av.y),
                fmaf(bv.z * inv_post, p2, av.z),
                fmaf(bv.w * inv_post, p3, av.w));
            h4[i] = hv;
            sum_h = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sum_h))));
        }
        const float inv_next = rsqrtf(core_block_sum_f32(sum_h, s_warp) / static_cast<float>(cols) + next_eps);

        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 hv = h4[i];
            const float4 wn = wn4[i];
            const float n0 = next_add_one ? (1.0f + wn.x) : wn.x;
            const float n1 = next_add_one ? (1.0f + wn.y) : wn.y;
            const float n2 = next_add_one ? (1.0f + wn.z) : wn.z;
            const float n3 = next_add_one ? (1.0f + wn.w) : wn.w;
            const float4 yv = make_float4(hv.x * inv_next * n0, hv.y * inv_next * n1,
                                          hv.z * inv_next * n2, hv.w * inv_next * n3);
            y4[i] = yv;
            if (y_f16) core_store_f16_x4(y_f16, static_cast<std::size_t>(row) * c4 + i, yv);
        }
        return;
    }
    float sum_b = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float bv = b[base + c];
        sum_b = fmaf(bv, bv, sum_b);
    }
    const float inv_post = rsqrtf(core_block_sum_f32(sum_b, s_warp) / static_cast<float>(cols) + post_eps);
    float sum_h = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float wp = post_add_one ? (1.0f + w_post[c]) : w_post[c];
        const float hv = fmaf(b[base + c] * inv_post, wp, a[base + c]);
        h_out[base + c] = hv;
        sum_h = fmaf(hv, hv, sum_h);
    }
    const float inv_next = rsqrtf(core_block_sum_f32(sum_h, s_warp) / static_cast<float>(cols) + next_eps);
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float wn = next_add_one ? (1.0f + w_next[c]) : w_next[c];
        y_norm[base + c] = h_out[base + c] * inv_next * wn;
    }
}

// ============================================================================
// Softmax & RoPE
// ============================================================================

__global__ void k_softmax(const float* x, float* y, uint32_t rows, uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_buf[256];
    const uint32_t tid = threadIdx.x;
    const uint32_t base = row * cols;

    float lmax = -3.402823466e+38f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        lmax = fmaxf(lmax, x[base + c]);
    }
    s_buf[tid] = lmax;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + s]);
        __syncthreads();
    }
    const float rmax = s_buf[0];
    __syncthreads();

    float lsum = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        lsum += expf(x[base + c] - rmax);
    }
    s_buf[tid] = lsum;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_buf[0];
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        y[base + c] = expf(x[base + c] - rmax) * inv_sum;
    }
}

__global__ void k_rope(const float* x, float* y, uint32_t tokens, uint32_t n_heads,
                       uint32_t head_dim, uint32_t pos_offset, float theta, uint32_t neox,
                       uint32_t rope_dim, uint32_t proportional = 0u) {
    const uint32_t rot = (rope_dim > 0u && rope_dim <= head_dim) ? rope_dim : head_dim;
    const uint32_t half = rot >> 1u;
    const uint32_t full_half = head_dim >> 1u;
    const uint32_t total = tokens * n_heads * full_half;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t pair = idx % full_half;
    const uint32_t head_lin = idx / full_half;
    const uint32_t base = head_lin * head_dim;

    const bool is_neox = (neox & 1u) != 0u;
    const bool prop_rope = (((neox & 2u) != 0u) || (proportional != 0u)) && is_neox && (rot < head_dim);
    if (pair >= half) {
        if (prop_rope) {
            y[base + pair] = x[base + pair];
            y[base + pair + full_half] = x[base + pair + full_half];
        } else {
            const uint32_t d0 = rot + (pair - half) * 2u;
            if (d0 < head_dim) y[base + d0] = x[base + d0];
            if (d0 + 1u < head_dim) y[base + d0 + 1u] = x[base + d0 + 1u];
        }
        return;
    }

    const uint32_t tok = head_lin / n_heads;
    const float pos = static_cast<float>(pos_offset + tok);
    const float freq_denom = prop_rope ? static_cast<float>(head_dim) : static_cast<float>(rot);
    const uint32_t pair_stride = prop_rope ? full_half : half;
    const float freq = powf(theta, -2.0f * static_cast<float>(pair) / freq_denom);
    float sn, cs;
    sincosf(pos * freq, &sn, &cs);

    if (is_neox) {
        const float x0 = x[base + pair];
        const float x1 = x[base + pair + pair_stride];
        y[base + pair] = x0 * cs - x1 * sn;
        y[base + pair + pair_stride] = x0 * sn + x1 * cs;
    } else {
        const float x0 = x[base + 2u * pair];
        const float x1 = x[base + 2u * pair + 1u];
        y[base + 2u * pair] = x0 * cs - x1 * sn;
        y[base + 2u * pair + 1u] = x0 * sn + x1 * cs;
    }
}

// ============================================================================
// Deterministic 2-stage Argmax & Batched Argmax + Logit Filtering
// ============================================================================

__global__ void __launch_bounds__(256)
k_argmax_stage1(const float* __restrict__ X, float* __restrict__ OutVal, int32_t* __restrict__ OutIdx,
                uint32_t count) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t stride = gridDim.x * 256u;

    float bv = -3.402823466e+38f;
    int32_t bi = 0;
    bool has = false;
    for (uint32_t i = blockIdx.x * 256u + tid; i < count; i += stride) {
        const float v = X[i];
        if (!has || v > bv || (v == bv && static_cast<int32_t>(i) < bi)) {
            bv = v; bi = static_cast<int32_t>(i); has = true;
        }
    }
    if (!has) bi = 0x7fffffff;

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = subwarp32_xor(bv, sh);
        const int32_t oi = subwarp32_xor(bi, sh);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0]; int32_t gi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        OutVal[blockIdx.x] = gv;
        OutIdx[blockIdx.x] = gi;
    }
}

__global__ void __launch_bounds__(128)
k_argmax_stage2(const float* __restrict__ InVal, const int32_t* __restrict__ InIdx,
                int32_t* __restrict__ OutIdx, uint32_t n) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    float bv = (tid < n) ? InVal[tid] : -3.402823466e+38f;
    int32_t bi = (tid < n) ? InIdx[tid] : 0x7fffffff;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = subwarp32_xor(bv, sh);
        const int32_t oi = subwarp32_xor(bi, sh);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0]; int32_t gi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        *OutIdx = gi;
#if defined(__HIP_PLATFORM_AMD__)
        __threadfence_system();
#endif
    }
}

// Batched 2-stage F32 argmax over [rows, cols] -> OutIdx[rows], OutVal[rows] (graph-capturable).
// Launch stage1 with grid=dim3(blocks, rows), stage2 with grid=dim3(1u, rows).
__global__ void __launch_bounds__(256)
k_argmax_batch_stage1(const float* __restrict__ X, float* __restrict__ TmpVal, int32_t* __restrict__ TmpIdx,
                      uint32_t cols) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.y;
    const uint32_t stride = gridDim.x * 256u;
    const float* Xr = X + static_cast<std::size_t>(row) * cols;

    float bv = -3.402823466e+38f;
    int32_t bi = 0;
    bool has = false;
    for (uint32_t i = blockIdx.x * 256u + tid; i < cols; i += stride) {
        const float v = Xr[i];
        if (!has || v > bv || (v == bv && static_cast<int32_t>(i) < bi)) {
            bv = v; bi = static_cast<int32_t>(i); has = true;
        }
    }
    if (!has) bi = 0x7fffffff;

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = subwarp32_xor(bv, sh);
        const int32_t oi = subwarp32_xor(bi, sh);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0]; int32_t gi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        const uint32_t out_off = row * gridDim.x + blockIdx.x;
        TmpVal[out_off] = gv;
        TmpIdx[out_off] = gi;
    }
}

__global__ void __launch_bounds__(128)
k_argmax_batch_stage2(const float* __restrict__ InVal, const int32_t* __restrict__ InIdx,
                      int32_t* __restrict__ OutIdx, float* __restrict__ OutVal, uint32_t n) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.y;
    const uint32_t base = row * n;
    float bv = (tid < n) ? InVal[base + tid] : -3.402823466e+38f;
    int32_t bi = (tid < n) ? InIdx[base + tid] : 0x7fffffff;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = subwarp32_xor(bv, sh);
        const int32_t oi = subwarp32_xor(bi, sh);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0]; int32_t gi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        OutIdx[row] = gi;
        if (OutVal) OutVal[row] = gv;
#if defined(__HIP_PLATFORM_AMD__)
        __threadfence_system();
#endif
    }
}

__global__ void __launch_bounds__(256)
k_logit_filter_stage1(const float* __restrict__ X, float* __restrict__ TmpVal,
                      si::Device::LogitFilterRow* __restrict__ OutRows,
                      uint32_t cols, float softcap) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.y;
    const uint32_t stride = gridDim.x * 256u;
    const float* Xr = X + static_cast<std::size_t>(row) * cols;

    float bv = -3.402823466e+38f;
    for (uint32_t i = blockIdx.x * 256u + tid; i < cols; i += stride) {
        float v = Xr[i];
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        if (isfinite(v) && v > bv) bv = v;
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = subwarp32_xor(bv, sh);
        if (ov > bv) bv = ov;
    }
    __shared__ float s_v[8];
    if (lane == 0u) s_v[warp] = bv;
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv) gv = s_v[w];
        }
        TmpVal[row * gridDim.x + blockIdx.x] = gv;
        if (blockIdx.x == 0u) {
            OutRows[row].sum_exp = 0.0f;
            OutRows[row].count   = 0u;
        }
    }
}

__global__ void __launch_bounds__(256)
k_logit_filter_stage2(const float* __restrict__ X, const float* __restrict__ TmpVal,
                      si::Device::LogitFilterRow* __restrict__ OutRows,
                      uint32_t cols, uint32_t n_blocks,
                      float inv_temp, float keep_delta, float tail_delta, float softcap) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.y;

    __shared__ float s_v[8];
    __shared__ float s_row_max;
    float mv = (tid < n_blocks) ? TmpVal[row * n_blocks + tid] : -3.402823466e+38f;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = subwarp32_xor(mv, sh);
        if (ov > mv) mv = ov;
    }
    if (lane == 0u) s_v[warp] = mv;
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv) gv = s_v[w];
        }
        s_row_max = gv;
        if (blockIdx.x == 0u) OutRows[row].max_val = gv;
    }
    __syncthreads();

    const float rmax = s_row_max;
    if (!isfinite(rmax) || rmax <= -3.0e+38f) return;
    const float keep_cut = rmax - keep_delta;
    const float tail_cut = rmax - tail_delta;
    const uint32_t stride = gridDim.x * 256u;
    const float* Xr = X + static_cast<std::size_t>(row) * cols;

    float local_sum = 0.0f;
    for (uint32_t i = blockIdx.x * 256u + tid; i < cols; i += stride) {
        float v = Xr[i];
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        if (!isfinite(v)) continue;
        if (v >= tail_cut) local_sum += __expf((v - rmax) * inv_temp);
        if (v >= keep_cut) {
            const uint32_t pos = atomicAdd(&OutRows[row].count, 1u);
            if (pos < si::Device::LogitFilterRow::kCap) {
                OutRows[row].ids[pos]  = static_cast<int32_t>(i);
                OutRows[row].vals[pos] = v;
            }
        }
    }
    local_sum = subwarp32_sum(local_sum);
    if (lane == 0u) s_v[warp] = local_sum;
    __syncthreads();
    if (tid == 0u) {
        float bsum = s_v[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) bsum += s_v[w];
        if (bsum > 0.0f) atomicAdd(&OutRows[row].sum_exp, bsum);
    }
}

// ============================================================================
// F32 GEMV / Tiled GEMM family (trans_b=true + general fallback)
// ============================================================================

// High-MLP 1-block-per-row F32 GEMV for small-N decode (moe_router, ssm_beta_alpha, etc.)
template <uint32_t NW = 4u>
__global__ void __launch_bounds__(NW * 32u)
k_gemv_f32_tb_1row(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                   uint32_t N, uint32_t K, float alpha, float beta) {
    constexpr uint32_t NT = NW * 32u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col  = blockIdx.x;
    if (col >= N) return;

    const float4* a4 = reinterpret_cast<const float4*>(A);
    const float4* b4 = reinterpret_cast<const float4*>(B + static_cast<std::size_t>(col) * K);
    const uint32_t k4 = K >> 2u;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t i = tid;
    for (; i + NT < k4; i += NT * 2u) {
        const float4 vb0 = core_ldg_f4(b4 + i);
        const float4 vb1 = core_ldg_f4(b4 + i + NT);
        const float4 va0 = a4[i];
        const float4 va1 = a4[i + NT];
        acc0 = fmaf(va0.x, vb0.x, fmaf(va0.y, vb0.y, fmaf(va0.z, vb0.z, fmaf(va0.w, vb0.w, acc0))));
        acc1 = fmaf(va1.x, vb1.x, fmaf(va1.y, vb1.y, fmaf(va1.z, vb1.z, fmaf(va1.w, vb1.w, acc1))));
    }
    if (i < k4) {
        const float4 vb0 = core_ldg_f4(b4 + i);
        const float4 va0 = a4[i];
        acc0 = fmaf(va0.x, vb0.x, fmaf(va0.y, vb0.y, fmaf(va0.z, vb0.z, fmaf(va0.w, vb0.w, acc0))));
    }
    const float acc = subwarp32_sum(acc0 + acc1);
    __shared__ float s_w[NW];
    if (lane == 0u) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        float sum = s_w[0];
        #pragma unroll
        for (uint32_t w = 1u; w < NW; ++w) sum += s_w[w];
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[col];
        C[col] = val;
    }
}

// Multi-token (2 <= MB <= 12) weight-reusing 1-block-per-row F32 GEMV (reads B ONCE across MB tokens!)
template <uint32_t MB, uint32_t NW = 4u>
__global__ void __launch_bounds__(NW * 32u)
k_gemv_f32_tb_mb(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                 uint32_t N, uint32_t K, float alpha, float beta) {
    constexpr uint32_t NT = NW * 32u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col  = blockIdx.x;
    if (col >= N) return;

    const float4* b4 = reinterpret_cast<const float4*>(B + static_cast<std::size_t>(col) * K);
    const uint32_t k4 = K >> 2u;
    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

    uint32_t i = tid;
    for (; i + NT < k4; i += NT * 2u) {
        const float4 vb0 = core_ldg_f4(b4 + i);
        const float4 vb1 = core_ldg_f4(b4 + i + NT);
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const float4* am4 = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m) * K);
            const float4 va0 = am4[i];
            const float4 va1 = am4[i + NT];
            float t = fmaf(va0.x, vb0.x, fmaf(va0.y, vb0.y, fmaf(va0.z, vb0.z, fmaf(va0.w, vb0.w, acc[m]))));
            acc[m] = fmaf(va1.x, vb1.x, fmaf(va1.y, vb1.y, fmaf(va1.z, vb1.z, fmaf(va1.w, vb1.w, t))));
        }
    }
    if (i < k4) {
        const float4 vb = core_ldg_f4(b4 + i);
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const float4 va = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m) * K)[i];
            acc[m] = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, acc[m]))));
        }
    }
    __shared__ float s_w[MB][NW];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) {
        const float s = subwarp32_sum(acc[m]);
        if (lane == 0u) s_w[m][warp] = s;
    }
    __syncthreads();
    if (tid < MB) {
        const uint32_t m = tid;
        float sum = s_w[m][0];
        #pragma unroll
        for (uint32_t w = 1u; w < NW; ++w) sum += s_w[m][w];
        const std::size_t idx = static_cast<std::size_t>(m) * N + col;
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[idx];
        C[idx] = val;
    }
}

__global__ void __launch_bounds__(128)
k_gemv_f32_tb(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
              uint32_t M, uint32_t N, uint32_t K, float alpha, float beta) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (col >= N || m >= M) return;

    const float4* a4 = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m) * K);
    const float4* b4 = reinterpret_cast<const float4*>(B + static_cast<std::size_t>(col) * K);
    const uint32_t k4 = K >> 2u;
    float acc = 0.0f;
    for (uint32_t i = lane; i < k4; i += 32u) {
        const float4 va = a4[i];
        const float4 vb = b4[i];
        acc = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, acc))));
    }
    acc = subwarp32_sum(acc);
    if (lane == 0u) {
        const std::size_t oi = static_cast<std::size_t>(m) * N + col;
        float val = alpha * acc;
        if (beta != 0.0f) val += beta * C[oi];
        C[oi] = val;
    }
}

__global__ void __launch_bounds__(256)
k_gemm_f32_tb_tiled(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                    uint32_t M, uint32_t N, uint32_t K, float alpha, float beta) {
    const uint32_t tid = threadIdx.x;
    const uint32_t ty  = tid >> 4u;
    const uint32_t tx  = tid & 15u;
    const uint32_t n0  = blockIdx.x * 32u;
    const uint32_t m0  = blockIdx.y * 32u;

    const uint32_t total_t = K >> 5u;
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t t_beg = (total_t * kz) / sk;
    const uint32_t t_end = (total_t * (kz + 1u)) / sk;

    __shared__ float As[32][33];
    __shared__ float Bs[32][33];

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    const uint32_t load_r = tid >> 3u;
    const uint32_t load_c = (tid & 7u) << 2u;

    for (uint32_t t = t_beg; t < t_end; ++t) {
        const uint32_t k0 = t << 5u;
        const uint32_t gm = m0 + load_r;
        if (gm < M) {
            const float4 va = *reinterpret_cast<const float4*>(A + static_cast<std::size_t>(gm) * K + k0 + load_c);
            As[load_r][load_c + 0u] = va.x;
            As[load_r][load_c + 1u] = va.y;
            As[load_r][load_c + 2u] = va.z;
            As[load_r][load_c + 3u] = va.w;
        } else {
            As[load_r][load_c + 0u] = 0.0f;
            As[load_r][load_c + 1u] = 0.0f;
            As[load_r][load_c + 2u] = 0.0f;
            As[load_r][load_c + 3u] = 0.0f;
        }

        const uint32_t gn = n0 + load_r;
        if (gn < N) {
            const float4 vb = *reinterpret_cast<const float4*>(B + static_cast<std::size_t>(gn) * K + k0 + load_c);
            Bs[load_r][load_c + 0u] = vb.x;
            Bs[load_r][load_c + 1u] = vb.y;
            Bs[load_r][load_c + 2u] = vb.z;
            Bs[load_r][load_c + 3u] = vb.w;
        } else {
            Bs[load_r][load_c + 0u] = 0.0f;
            Bs[load_r][load_c + 1u] = 0.0f;
            Bs[load_r][load_c + 2u] = 0.0f;
            Bs[load_r][load_c + 3u] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t k = 0u; k < 32u; ++k) {
            const float a0 = As[ty][k];
            const float a1 = As[ty + 16u][k];
            const float b0 = Bs[tx][k];
            const float b1 = Bs[tx + 16u][k];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }

    auto store_c = [&](uint32_t r, uint32_t c, float acc) {
        const uint32_t gm = m0 + r;
        const uint32_t gn = n0 + c;
        if (gm < M && gn < N) {
            const std::size_t oi = static_cast<std::size_t>(gm) * N + gn;
            const float val = alpha * acc;
            if (sk > 1u) {
                atomicAdd(&C[oi], val);
            } else {
                C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
    };
    store_c(ty,       tx,       c00);
    store_c(ty,       tx + 16u, c01);
    store_c(ty + 16u, tx,       c10);
    store_c(ty + 16u, tx + 16u, c11);
}

__global__ void k_gemm_f32(const float* A, const float* B, float* C,
                           uint32_t M, uint32_t N, uint32_t K,
                           uint32_t trans_b, float alpha, float beta) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    const uint32_t row = blockIdx.y * 16u + threadIdx.y;
    const uint32_t col = blockIdx.x * 16u + threadIdx.x;
    float acc = 0.0f;

    const uint32_t tiles = (K + 15u) / 16u;
    for (uint32_t t = 0; t < tiles; ++t) {
        const uint32_t ka = t * 16u + threadIdx.x;
        As[threadIdx.y][threadIdx.x] = (row < M && ka < K) ? A[row * K + ka] : 0.0f;

        const uint32_t kb = t * 16u + threadIdx.y;
        if (col < N && kb < K) {
            Bs[threadIdx.y][threadIdx.x] = trans_b ? B[col * K + kb] : B[kb * N + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t k = 0; k < 16u; ++k) {
            acc = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        float val = alpha * acc;
        if (beta != 0.0f) val += beta * C[row * N + col];
        C[row * N + col] = val;
    }
}

} // namespace si::gpu
