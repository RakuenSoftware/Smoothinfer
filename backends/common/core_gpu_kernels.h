// Portable CUDA + HIP core elementwise, normalization, RoPE, argmax, logit-filter,
// and FP32 GEMV/GEMM kernels shared by cuda_backend.cu and hip_backend.hip.
// Works across NVIDIA sm_75..sm_120, AMD RDNA3/4 (wave32), and AMD Vega20/CDNA (wave64).
#pragma once

#include <cmath>
#include <cstdint>

#include "smoothinfer/hal.h"
#include "gpu_primitives.h"

namespace si::gpu {

__device__ __forceinline__ float4 core_ldg_f4(const float4* p) {
#if defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}

// Block-wide FP32 sum reduction for blockDim.x <= 512 (multiple of 32).
// s_warp must have at least 16 floats.
__device__ __forceinline__ float block_sum_f32(float v, float* s_warp) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nw   = blockDim.x >> 5u;
    v = subwarp32_allreduce_sum(v);
    if (lane == 0u) s_warp[warp] = v;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < nw; ++w) tot += s_warp[w];
        s_warp[0] = tot;
    }
    __syncthreads();
    return s_warp[0];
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

__global__ void k_add(const float* a, const float* b, float* y, uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = a[i] + b[i];
}

__global__ void k_add_col_slice(const float* a, const float* b, float* y,
                                uint32_t count, uint32_t dst_stride, uint32_t src_stride,
                                uint32_t dst_col_off) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const uint32_t row = i / src_stride;
        const uint32_t col = i - row * src_stride;
        const uint32_t di  = row * dst_stride + dst_col_off + col;
        y[di] = a[di] + b[i];
    }
}

__global__ void k_silu_mul(const float* gate, const float* up, float* y, uint32_t count, uint32_t use_gelu) {
    si_pdl_launch_dependents();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    si_pdl_wait();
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

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                          uint32_t rows, uint32_t cols, float eps, uint32_t add_one,
                          uint32_t slice_off = 0u, uint32_t slice_cols = 0u,
                          uint2* __restrict__ y_f16 = nullptr,
                          RadGgmlQ8_1* __restrict__ y_q8 = nullptr) {
    si_pdl_launch_dependents();
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    si_pdl_wait();
    __shared__ float s_warp[16];
    const uint32_t tid = threadIdx.x;
    const std::size_t base = static_cast<std::size_t>(row) * cols;

    float partial = 0.0f;
    if ((cols & 3u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const uint32_t c4 = cols >> 2u;
        for (uint32_t c = tid; c < c4; c += blockDim.x) {
            const float4 v = x4[c];
            partial = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, partial))));
        }
    } else {
        for (uint32_t c = tid; c < cols; c += blockDim.x) {
            const float v = x[base + c];
            partial = fmaf(v, v, partial);
        }
    }
    const float inv_rms = rsqrtf(block_sum_f32(partial, s_warp) / static_cast<float>(cols) + eps);

    if (slice_cols > 0u) {
        const std::size_t y_base = static_cast<std::size_t>(row) * slice_cols;
        if (((slice_off | slice_cols) & 3u) == 0u) {
            const float4* x4 = reinterpret_cast<const float4*>(x + base + slice_off);
            const float4* w4 = reinterpret_cast<const float4*>(w + slice_off);
            float4* y4 = reinterpret_cast<float4*>(y + y_base);
            const uint32_t sc4 = slice_cols >> 2u;
            for (uint32_t c = tid; c < sc4; c += blockDim.x) {
                const float4 xv = x4[c];
                const float4 wv = w4[c];
                if (add_one) {
                    y4[c] = make_float4(xv.x * inv_rms * (1.0f + wv.x), xv.y * inv_rms * (1.0f + wv.y),
                                        xv.z * inv_rms * (1.0f + wv.z), xv.w * inv_rms * (1.0f + wv.w));
                } else {
                    y4[c] = make_float4(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y,
                                        xv.z * inv_rms * wv.z, xv.w * inv_rms * wv.w);
                }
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
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y + base);
        const uint32_t c4 = cols >> 2u;
        for (uint32_t c = tid; c < c4; c += blockDim.x) {
            const float4 vx = x4[c];
            const float4 vw = w4[c];
            const float4 wy = add_one
                ? make_float4(vx.x * inv_rms * (1.0f + vw.x), vx.y * inv_rms * (1.0f + vw.y),
                              vx.z * inv_rms * (1.0f + vw.z), vx.w * inv_rms * (1.0f + vw.w))
                : make_float4(vx.x * inv_rms * vw.x, vx.y * inv_rms * vw.y,
                              vx.z * inv_rms * vw.z, vx.w * inv_rms * vw.w);
            y4[c] = wy;
            if (y_f16) {
#if defined(__HIP_DEVICE_COMPILE__)
                union { __fp16 h[2]; uint32_t u; } p0, p1;
                p0.h[0] = static_cast<__fp16>(wy.x); p0.h[1] = static_cast<__fp16>(wy.y);
                p1.h[0] = static_cast<__fp16>(wy.z); p1.h[1] = static_cast<__fp16>(wy.w);
                y_f16[static_cast<std::size_t>(row) * c4 + c] = make_uint2(p0.u, p1.u);
#endif
            }
            if (y_q8) {
                q8_1_emit_8lane_f4(wy, &y_q8[static_cast<std::size_t>(row) * (cols >> 5u) + (c >> 3u)], c & 7u);
            }
        }
    } else {
        for (uint32_t c = tid; c < cols; c += blockDim.x) {
            const float weight = add_one ? (1.0f + w[c]) : w[c];
            y[base + c] = x[base + c] * inv_rms * weight;
        }
    }
}

__global__ void k_add_rmsnorm(const float* __restrict__ a, const float* __restrict__ b,
                              const float* __restrict__ w, float* __restrict__ h_out,
                              float* __restrict__ y_norm, uint32_t rows, uint32_t cols,
                              float eps, uint32_t add_one, uint2* __restrict__ y_f16 = nullptr,
                              RadGgmlQ8_1* __restrict__ y_q8 = nullptr) {
    si_pdl_launch_dependents();
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    si_pdl_wait();
    __shared__ float s_warp[16];
    const uint32_t tid = threadIdx.x;
    const std::size_t off = static_cast<std::size_t>(row) * cols;

    if ((cols & 3u) == 0u) {
        const uint32_t c4 = cols >> 2u;
        const float4* a4 = reinterpret_cast<const float4*>(a + off);
        const float4* b4 = reinterpret_cast<const float4*>(b + off);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* h4 = reinterpret_cast<float4*>(h_out + off);
        float4* y4 = reinterpret_cast<float4*>(y_norm + off);
        float sum_sq = 0.0f;
        for (uint32_t c = tid; c < c4; c += blockDim.x) {
            const float4 av = a4[c];
            const float4 bv = b4[c];
            const float4 hv = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
            h4[c] = hv;
            sum_sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sum_sq))));
        }
        const float inv_rms = rsqrtf(block_sum_f32(sum_sq, s_warp) / static_cast<float>(cols) + eps);
        for (uint32_t c = tid; c < c4; c += blockDim.x) {
            const float4 hv = h4[c];
            const float4 wv = w4[c];
            const float4 yv = add_one
                ? make_float4(hv.x * inv_rms * (1.0f + wv.x), hv.y * inv_rms * (1.0f + wv.y),
                              hv.z * inv_rms * (1.0f + wv.z), hv.w * inv_rms * (1.0f + wv.w))
                : make_float4(hv.x * inv_rms * wv.x, hv.y * inv_rms * wv.y,
                              hv.z * inv_rms * wv.z, hv.w * inv_rms * wv.w);
            y4[c] = yv;
            if (y_f16) {
#if defined(__HIP_DEVICE_COMPILE__)
                union { __fp16 h[2]; uint32_t u; } p0, p1;
                p0.h[0] = static_cast<__fp16>(yv.x); p0.h[1] = static_cast<__fp16>(yv.y);
                p1.h[0] = static_cast<__fp16>(yv.z); p1.h[1] = static_cast<__fp16>(yv.w);
                y_f16[static_cast<std::size_t>(row) * c4 + c] = make_uint2(p0.u, p1.u);
#endif
            }
            if (y_q8) {
                q8_1_emit_8lane_f4(yv, &y_q8[static_cast<std::size_t>(row) * (cols >> 5u) + (c >> 3u)], c & 7u);
            }
        }
        return;
    }

    const float* ra = a + off;
    const float* rb = b + off;
    float* rh = h_out + off;
    float* ry = y_norm + off;
    float sum_sq = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float v = ra[c] + rb[c];
        rh[c] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float inv_rms = rsqrtf(block_sum_f32(sum_sq, s_warp) / static_cast<float>(cols) + eps);
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float g = add_one ? (1.0f + w[c]) : w[c];
        ry[c] = rh[c] * inv_rms * g;
    }
}

__global__ void k_postnorm_add_rmsnorm(const float* __restrict__ a, const float* __restrict__ b,
                                       const float* __restrict__ w_post, const float* __restrict__ w_next,
                                       float* __restrict__ h_out, float* __restrict__ y_norm,
                                       uint32_t rows, uint32_t cols,
                                       float post_eps, uint32_t post_add_one,
                                       float next_eps, uint32_t next_add_one,
                                       uint2* __restrict__ y_f16 = nullptr,
                                       RadGgmlQ8_1* __restrict__ y_q8 = nullptr) {
    si_pdl_launch_dependents();
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    si_pdl_wait();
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
            const float inv_post = rsqrtf(block_sum_f32(sum_b, s_warp) / static_cast<float>(cols) + post_eps);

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
            const float inv_next = rsqrtf(block_sum_f32(sum_h, s_warp) / static_cast<float>(cols) + next_eps);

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
                    if (y_q8) q8_1_emit_8lane_f4(yv, &y_q8[static_cast<std::size_t>(row) * (cols >> 5u) + (i >> 3u)], i & 7u);
                }
            }
            return;
        }
        float sum_b = 0.0f;
        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 bv = b4[i];
            sum_b = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, sum_b))));
        }
        const float inv_post = rsqrtf(block_sum_f32(sum_b, s_warp) / static_cast<float>(cols) + post_eps);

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
        const float inv_next = rsqrtf(block_sum_f32(sum_h, s_warp) / static_cast<float>(cols) + next_eps);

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
            if (y_q8) q8_1_emit_8lane_f4(yv, &y_q8[static_cast<std::size_t>(row) * (cols >> 5u) + (i >> 3u)], i & 7u);
        }
        return;
    }
    float sum_b = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float bv = b[base + c];
        sum_b = fmaf(bv, bv, sum_b);
    }
    const float inv_post = rsqrtf(block_sum_f32(sum_b, s_warp) / static_cast<float>(cols) + post_eps);
    float sum_h = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float wp = post_add_one ? (1.0f + w_post[c]) : w_post[c];
        const float hv = fmaf(b[base + c] * inv_post, wp, a[base + c]);
        h_out[base + c] = hv;
        sum_h = fmaf(hv, hv, sum_h);
    }
    const float inv_next = rsqrtf(block_sum_f32(sum_h, s_warp) / static_cast<float>(cols) + next_eps);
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

// Unified 2-stage on-device F32 argmax (M >= 1; single-row uses grid.y = 1, OutVal = nullptr).
// Batched 2-stage F32 argmax over [rows, cols] -> OutIdx[rows], OutVal[rows] (graph-capturable).
// Launch stage1 with grid=(blocks, rows), stage2 with grid=(1, rows) and n=blocks.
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
        const std::size_t out_off = static_cast<std::size_t>(row) * gridDim.x + blockIdx.x;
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
    const std::size_t base = static_cast<std::size_t>(row) * n;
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
#if defined(__HIP_DEVICE_COMPILE__)
        if (gridDim.y == 1u) __threadfence_system();
#endif
#if defined(__HIP_DEVICE_COMPILE__)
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
    local_sum = subwarp32_allreduce_sum(local_sum);
    if (lane == 0u) s_v[warp] = local_sum;
    __syncthreads();
    if (tid == 0u) {
        float bsum = s_v[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) bsum += s_v[w];
        if (bsum > 0.0f) atomicAdd(&OutRows[row].sum_exp, bsum);
    }
}

// High-MLP 1-block-per-row F32 GEMV for small-N decode (moe_router, ssm_beta_alpha, PLE).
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
    // Early-trigger PDL: prefetch first 2 immutable weight float4s (covers 100% of K<=2048!)
    // while upstream kernel completes before waiting for dynamic activation A.
    const float4* a4 = reinterpret_cast<const float4*>(A);
    const float4* b4 = reinterpret_cast<const float4*>(B + static_cast<std::size_t>(col) * K);
    const uint32_t k4 = K >> 2u;
    const float4 pre_b0 = (tid < k4) ? core_ldg_f4(b4 + tid) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 pre_b1 = (tid + NT < k4) ? core_ldg_f4(b4 + tid + NT) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    si_pdl_launch_dependents();
    si_pdl_wait();

    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t i = tid;
    if (i + NT < k4) {
        const float4 va0 = a4[i];
        const float4 va1 = a4[i + NT];
        acc0 = fmaf(va0.x, pre_b0.x, fmaf(va0.y, pre_b0.y, fmaf(va0.z, pre_b0.z, fmaf(va0.w, pre_b0.w, acc0))));
        acc1 = fmaf(va1.x, pre_b1.x, fmaf(va1.y, pre_b1.y, fmaf(va1.z, pre_b1.z, fmaf(va1.w, pre_b1.w, acc1))));
        i += NT * 2u;
        for (; i + NT < k4; i += NT * 2u) {
            const float4 vb0 = core_ldg_f4(b4 + i);
            const float4 vb1 = core_ldg_f4(b4 + i + NT);
            const float4 wa0 = a4[i];
            const float4 wa1 = a4[i + NT];
            acc0 = fmaf(wa0.x, vb0.x, fmaf(wa0.y, vb0.y, fmaf(wa0.z, vb0.z, fmaf(wa0.w, vb0.w, acc0))));
            acc1 = fmaf(wa1.x, vb1.x, fmaf(wa1.y, vb1.y, fmaf(wa1.z, vb1.z, fmaf(wa1.w, vb1.w, acc1))));
        }
        if (i < k4) {
            const float4 vb0 = core_ldg_f4(b4 + i);
            const float4 wa0 = a4[i];
            acc0 = fmaf(wa0.x, vb0.x, fmaf(wa0.y, vb0.y, fmaf(wa0.z, vb0.z, fmaf(wa0.w, vb0.w, acc0))));
        }
    } else if (i < k4) {
        const float4 va0 = a4[i];
        acc0 = fmaf(va0.x, pre_b0.x, fmaf(va0.y, pre_b0.y, fmaf(va0.z, pre_b0.z, fmaf(va0.w, pre_b0.w, acc0))));
    }
    const float acc = subwarp32_allreduce_sum(acc0 + acc1);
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

// M-parallel 1-block-per-token F32 dot-product kernel for N == 1 (e.g. shared-expert scalar gate):
// Keeps the single weight row B[K] L2-resident across all M blocks and avoids cuBLAS N=1 overhead.
template <uint32_t NW = 8u>
__global__ void __launch_bounds__(NW * 32u)
k_gemv_f32_n1_batched(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                      uint32_t M, uint32_t K, float alpha, float beta) {
    constexpr uint32_t NT = NW * 32u;
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float4* a4 = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m) * K);
    const float4* b4 = reinterpret_cast<const float4*>(B);
    const uint32_t k4 = K >> 2u;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t i = tid;
    for (; i + NT < k4; i += NT * 2u) {
        const float4 va0 = a4[i];
        const float4 va1 = a4[i + NT];
        const float4 vb0 = core_ldg_f4(b4 + i);
        const float4 vb1 = core_ldg_f4(b4 + i + NT);
        acc0 = fmaf(va0.x, vb0.x, fmaf(va0.y, vb0.y, fmaf(va0.z, vb0.z, fmaf(va0.w, vb0.w, acc0))));
        acc1 = fmaf(va1.x, vb1.x, fmaf(va1.y, vb1.y, fmaf(va1.z, vb1.z, fmaf(va1.w, vb1.w, acc1))));
    }
    if (i < k4) {
        const float4 va0 = a4[i];
        const float4 vb0 = core_ldg_f4(b4 + i);
        acc0 = fmaf(va0.x, vb0.x, fmaf(va0.y, vb0.y, fmaf(va0.z, vb0.z, fmaf(va0.w, vb0.w, acc0))));
    }
    const float wsum = subwarp32_allreduce_sum(acc0 + acc1);
    __shared__ float s_w[NW];
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    if (tid == 0u) {
        float sum = s_w[0];
        #pragma unroll
        for (uint32_t w = 1u; w < NW; ++w) sum += s_w[w];
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[m];
        C[m] = val;
    }
}

// Multi-token (2 <= MB <= 12) weight-reusing 1-block-per-row F32 GEMV (reads B ONCE across MB tokens).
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
        const float s = subwarp32_allreduce_sum(acc[m]);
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

// Fused F32 GEMV + GeLU(gate) * strided U slice (Gemma 4 PLE: eliminates slice copy + gate GEMV + GeLU*mul).
// Grid = (N, M), block = 128 (4 warps per row), K % 4 == 0.
__global__ void __launch_bounds__(128)
k_gemv_f32_gelu_mul(const float* __restrict__ A, const float* __restrict__ B,
                    const float* __restrict__ U, float* __restrict__ C,
                    uint32_t N, uint32_t K, uint32_t u_off, uint32_t u_stride) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col  = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    if (col >= N) return;
    const uint32_t k4 = K >> 2u;
    const float4* a4 = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m) * K);
    const float4* b4 = reinterpret_cast<const float4*>(B + static_cast<std::size_t>(col) * K);
    float acc = 0.0f;
    for (uint32_t i = tid; i < k4; i += 128u) {
        const float4 av = a4[i];
        const float4 bv = b4[i];
        acc = fmaf(av.x, bv.x, fmaf(av.y, bv.y, fmaf(av.z, bv.z, fmaf(av.w, bv.w, acc))));
    }
    acc = subwarp32_sum(acc);
    __shared__ float s_w[4];
    if (lane == 0u) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        const float g = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        const float act = 0.5f * g * (1.0f + tanhf(inner));
        C[static_cast<std::size_t>(m) * N + col] =
            act * U[static_cast<std::size_t>(m) * u_stride + u_off + col];
    }
}

// Warp-coalesced float4 F32 GEMV for decode / small-M (trans_b=true, K%4==0).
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
    acc = subwarp32_allreduce_sum(acc);
    if (lane == 0u) {
        const std::size_t oi = static_cast<std::size_t>(m) * N + col;
        float val = alpha * acc;
        if (beta != 0.0f) val += beta * C[oi];
        C[oi] = val;
    }
}

// Coalesced 32x32 FP32 GEMM (trans_b=true, K%32==0) with float4 loads + optional Split-K (gridDim.z).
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
        const uint32_t out_idx = row * N + col;
        float val = alpha * acc;
        if (beta != 0.0f) val += beta * C[out_idx];
        C[out_idx] = val;
    }
}


// ============================================================================
// Portable Batch Copy, Fused Activation/Norm+Quant, and PostNorm+Add+PreNorm
// ============================================================================

struct BatchCopyU4Arg {
    static constexpr uint32_t kMaxOps = 16u;
    uint64_t dst[kMaxOps];
    uint64_t src[kMaxOps];
    uint32_t q4_end[kMaxOps];
    uint32_t n_ops;
};

__global__ void __launch_bounds__(256)
k_batch_copy_u4(BatchCopyU4Arg arg) {
    const uint32_t n = arg.n_ops;
    if (n == 0u) return;
    const uint32_t total_q4 = arg.q4_end[n - 1u];
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t idx = blockIdx.x * 256u + threadIdx.x; idx < total_q4; idx += stride) {
        uint32_t lo = 0u, hi = n - 1u;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1u;
            if (idx < arg.q4_end[mid]) hi = mid;
            else lo = mid + 1u;
        }
        const uint32_t base = (lo > 0u) ? arg.q4_end[lo - 1u] : 0u;
        const uint32_t local = idx - base;
        reinterpret_cast<uint4*>(arg.dst[lo])[local] = reinterpret_cast<const uint4*>(arg.src[lo])[local];
    }
}

__global__ void __launch_bounds__(256)
k_silu_mul_f16(const float* __restrict__ gate, const float* __restrict__ up,
               float* __restrict__ y, uint32_t* __restrict__ y_f16_u32,
               uint32_t count4, uint32_t gelu) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= count4) return;
    const float4 g = reinterpret_cast<const float4*>(gate)[idx];
    const float4 u = reinterpret_cast<const float4*>(up)[idx];
    auto act_fn = [&](float v) -> float {
        return gelu ? (0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))))
                    : (v / (1.0f + expf(-v)));
    };
    const float4 o = make_float4(act_fn(g.x) * u.x, act_fn(g.y) * u.y,
                                 act_fn(g.z) * u.z, act_fn(g.w) * u.w);
    reinterpret_cast<float4*>(y)[idx] = o;
    const __half2 h0 = __floats2half2_rn(o.x, o.y);
    const __half2 h1 = __floats2half2_rn(o.z, o.w);
    reinterpret_cast<uint2*>(y_f16_u32)[idx] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1));
}

__global__ void __launch_bounds__(256)
k_silu_mul_q8(const float* __restrict__ gate, const float* __restrict__ up,
              float* __restrict__ y, RadGgmlQ8_1* __restrict__ q8_out,
              uint32_t count4, uint32_t use_gelu) {
    si_pdl_launch_dependents();
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= count4) return;
    si_pdl_wait();
    const float4 g = reinterpret_cast<const float4*>(gate)[idx];
    const float4 u = reinterpret_cast<const float4*>(up)[idx];
    auto act_fn = [&](float v) -> float {
        return use_gelu ? (0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))))
                        : (v / (1.0f + expf(-v)));
    };
    const float4 o = make_float4(act_fn(g.x) * u.x, act_fn(g.y) * u.y,
                                 act_fn(g.z) * u.z, act_fn(g.w) * u.w);
    reinterpret_cast<float4*>(y)[idx] = o;
    q8_1_emit_8lane_f4(o, &q8_out[idx >> 3u], idx & 7u);
}

__global__ void __launch_bounds__(256)
k_rmsnorm_q8_small(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                   RadGgmlQ8_1* __restrict__ q8_out, uint32_t rows, uint32_t cols, float eps, uint32_t add_one) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t c4   = cols >> 2u;
    const std::size_t base = static_cast<std::size_t>(row) * cols;

    float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float partial = 0.0f;
    if (tid < c4) {
        xv = reinterpret_cast<const float4*>(x + base)[tid];
        partial = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
    }
    partial = subwarp32_sum(partial);
    if (lane == 0u) s_warp[warp] = partial;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) tot += s_warp[i];
        s_warp[0] = rsqrtf(tot / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];
    if (tid < c4) {
        const float4 wv = reinterpret_cast<const float4*>(w)[tid];
        const float4 yv = add_one
            ? make_float4(xv.x * inv_rms * (1.0f + wv.x), xv.y * inv_rms * (1.0f + wv.y),
                          xv.z * inv_rms * (1.0f + wv.z), xv.w * inv_rms * (1.0f + wv.w))
            : make_float4(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y,
                          xv.z * inv_rms * wv.z, xv.w * inv_rms * wv.w);
        reinterpret_cast<float4*>(y + base)[tid] = yv;
        const uint32_t n_blks = cols >> 5u;
        q8_1_emit_8lane_f4(yv, &q8_out[static_cast<std::size_t>(row) * n_blks + (tid >> 3u)], tid & 7u);
    }
}

__global__ void __launch_bounds__(512)
k_postnorm_add_prenorm(const float* __restrict__ x, const float* __restrict__ h_in,
                       const float* __restrict__ w_post, const float* __restrict__ w_pre,
                       float* __restrict__ h_out, float* __restrict__ y_out,
                       uint2* __restrict__ y_f16_u2,
                       RadGgmlQ8_1* __restrict__ y_q8,
                       uint32_t rows, uint32_t cols,
                       float post_eps, float pre_eps,
                       uint32_t post_add_one, uint32_t pre_add_one,
                       float layer_scalar = 1.0f) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[16];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const std::size_t base = static_cast<std::size_t>(row) * cols;
    const uint32_t c4 = cols >> 2u;
    const float4* x4 = reinterpret_cast<const float4*>(x + base);
    const float4* h4 = reinterpret_cast<const float4*>(h_in + base);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_pre);
    float4* ho4 = reinterpret_cast<float4*>(h_out + base);
    float4* yo4 = y_out ? reinterpret_cast<float4*>(y_out + base) : nullptr;
    uint2* f16_row = y_f16_u2 ? (y_f16_u2 + static_cast<std::size_t>(row) * c4) : nullptr;
    RadGgmlQ8_1* q8_row = y_q8 ? (y_q8 + static_cast<std::size_t>(row) * (cols >> 5u)) : nullptr;

    auto pk_u2 = [](float4 v) -> uint2 {
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                          *reinterpret_cast<const uint32_t*>(&h1));
    };

    if ((cols & 3u) == 0u && c4 <= 2048u) {
        float4 xr[4];
        float ss_x = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t c = tid + k * 512u;
            if (c < c4) {
                const float4 v = x4[c];
                xr[k] = v;
                ss_x = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss_x))));
            }
        }
        ss_x = subwarp32_sum(ss_x);
        if (lane == 0u) s_warp[warp] = ss_x;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) tot += s_warp[i];
            s_warp[0] = rsqrtf(tot / static_cast<float>(cols) + post_eps);
        }
        __syncthreads();
        const float inv_post = s_warp[0];

        float4 hr[4];
        float ss_h = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t c = tid + k * 512u;
            if (c < c4) {
                const float4 xv = xr[k];
                const float4 hv = h4[c];
                const float4 wp = wp4[c];
                float4 nh;
                if (post_add_one) {
                    nh = make_float4(fmaf(xv.x * inv_post, 1.0f + wp.x, hv.x),
                                     fmaf(xv.y * inv_post, 1.0f + wp.y, hv.y),
                                     fmaf(xv.z * inv_post, 1.0f + wp.z, hv.z),
                                     fmaf(xv.w * inv_post, 1.0f + wp.w, hv.w));
                } else {
                    nh = make_float4(fmaf(xv.x * inv_post, wp.x, hv.x),
                                     fmaf(xv.y * inv_post, wp.y, hv.y),
                                     fmaf(xv.z * inv_post, wp.z, hv.z),
                                     fmaf(xv.w * inv_post, wp.w, hv.w));
                }
                if (layer_scalar != 1.0f) {
                    nh = make_float4(nh.x * layer_scalar, nh.y * layer_scalar,
                                     nh.z * layer_scalar, nh.w * layer_scalar);
                }
                hr[k] = nh;
                ho4[c] = nh;
                ss_h = fmaf(nh.x, nh.x, fmaf(nh.y, nh.y, fmaf(nh.z, nh.z, fmaf(nh.w, nh.w, ss_h))));
            }
        }
        if (!w_pre || !y_out) return;
        ss_h = subwarp32_sum(ss_h);
        if (lane == 0u) s_warp[warp] = ss_h;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) tot += s_warp[i];
            s_warp[0] = rsqrtf(tot / static_cast<float>(cols) + pre_eps);
        }
        __syncthreads();
        const float inv_pre = s_warp[0];

        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t c = tid + k * 512u;
            if (c < c4) {
                const float4 nh = hr[k];
                const float4 wn = wn4[c];
                float4 yv;
                if (pre_add_one) {
                    yv = make_float4(nh.x * inv_pre * (1.0f + wn.x), nh.y * inv_pre * (1.0f + wn.y),
                                     nh.z * inv_pre * (1.0f + wn.z), nh.w * inv_pre * (1.0f + wn.w));
                } else {
                    yv = make_float4(nh.x * inv_pre * wn.x, nh.y * inv_pre * wn.y,
                                     nh.z * inv_pre * wn.z, nh.w * inv_pre * wn.w);
                }
                yo4[c] = yv;
                if (f16_row) f16_row[c] = pk_u2(yv);
                if (q8_row) q8_1_emit_8lane_f4(yv, &q8_row[c >> 3u], c & 7u);
            }
        }
        return;
    }

    float ss_x = 0.0f;
    for (uint32_t c = tid; c < cols; c += 512u) {
        const float v = x[base + c];
        ss_x = fmaf(v, v, ss_x);
    }
    ss_x = subwarp32_sum(ss_x);
    if (lane == 0u) s_warp[warp] = ss_x;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) tot += s_warp[i];
        s_warp[0] = rsqrtf(tot / static_cast<float>(cols) + post_eps);
    }
    __syncthreads();
    const float inv_post = s_warp[0];

    float ss_h = 0.0f;
    for (uint32_t c = tid; c < cols; c += 512u) {
        const float wp = post_add_one ? (1.0f + w_post[c]) : w_post[c];
        float nh = fmaf(x[base + c] * inv_post, wp, h_in[base + c]);
        if (layer_scalar != 1.0f) nh *= layer_scalar;
        h_out[base + c] = nh;
        ss_h = fmaf(nh, nh, ss_h);
    }
    if (!w_pre || !y_out) return;
    ss_h = subwarp32_sum(ss_h);
    if (lane == 0u) s_warp[warp] = ss_h;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) tot += s_warp[i];
        s_warp[0] = rsqrtf(tot / static_cast<float>(cols) + pre_eps);
    }
    __syncthreads();
    const float inv_pre = s_warp[0];

    for (uint32_t c = tid; c < cols; c += 512u) {
        const float wn = pre_add_one ? (1.0f + w_pre[c]) : w_pre[c];
        const float yv = h_out[base + c] * inv_pre * wn;
        y_out[base + c] = yv;
        if (y_f16_u2) reinterpret_cast<__half*>(y_f16_u2)[base + c] = __float2half(yv);
    }
}

} // namespace si::gpu
