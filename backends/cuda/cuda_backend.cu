#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "smoothinfer/hal.h"
#include "smoothinfer/quant.h"
#include "../common/ggml_gpu_kernels.h"
#include "../common/attn_gpu_kernels.h"
#include "../common/qwen4_gpu_kernels.h"
#include "../common/dflash2_gpu_kernels.h"
#include "../common/inkling2_gpu_kernels.h"

namespace si::cuda {

namespace {

std::string cuda_err_str(cudaError_t e) {
    return std::string(cudaGetErrorName(e)) + ": " + cudaGetErrorString(e);
}

// ============================================================================
// Native CUDA Kernels (sm_75 .. sm_120 Blackwell)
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

__device__ __forceinline__ float warp_sum_f32(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float block_sum_f32(float v, float* s_warp) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nw   = blockDim.x >> 5u;
    v = warp_sum_f32(v);
    if (lane == 0u) s_warp[warp] = v;
    __syncthreads();
    float tot = (tid < nw) ? s_warp[tid] : 0.0f;
    if (warp == 0u) {
        tot = warp_sum_f32(tot);
        if (lane == 0u) s_warp[0] = tot;
    }
    __syncthreads();
    return s_warp[0];
}

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                          uint32_t rows, uint32_t cols, float eps, uint32_t add_one) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[16];
    const uint32_t tid  = threadIdx.x;
    const std::size_t base = static_cast<std::size_t>(row) * cols;

    if ((cols & 3u) == 0u) {
        const uint32_t c4 = cols >> 2u;
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y + base);
        float partial = 0.0f;
        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 v = x4[i];
            partial = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, partial))));
        }
        const float inv_rms = rsqrtf(block_sum_f32(partial, s_warp) / static_cast<float>(cols) + eps);
        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 v = x4[i];
            const float4 ww = w4[i];
            const float w0 = add_one ? (1.0f + ww.x) : ww.x;
            const float w1 = add_one ? (1.0f + ww.y) : ww.y;
            const float w2 = add_one ? (1.0f + ww.z) : ww.z;
            const float w3 = add_one ? (1.0f + ww.w) : ww.w;
            y4[i] = make_float4(v.x * inv_rms * w0, v.y * inv_rms * w1,
                                v.z * inv_rms * w2, v.w * inv_rms * w3);
        }
        return;
    }
    float partial = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float v = x[base + c];
        partial = fmaf(v, v, partial);
    }
    const float inv_rms = rsqrtf(block_sum_f32(partial, s_warp) / static_cast<float>(cols) + eps);
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float weight = add_one ? (1.0f + w[c]) : w[c];
        y[base + c] = x[base + c] * inv_rms * weight;
    }
}

__global__ void k_add_rmsnorm(const float* __restrict__ a, const float* __restrict__ b,
                              const float* __restrict__ w, float* __restrict__ h_out,
                              float* __restrict__ y_norm,
                              uint32_t rows, uint32_t cols, float eps, uint32_t add_one) {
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
        const float inv_rms = rsqrtf(block_sum_f32(partial, s_warp) / static_cast<float>(cols) + eps);
        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 hv = h4[i];
            const float4 ww = w4[i];
            const float w0 = add_one ? (1.0f + ww.x) : ww.x;
            const float w1 = add_one ? (1.0f + ww.y) : ww.y;
            const float w2 = add_one ? (1.0f + ww.z) : ww.z;
            const float w3 = add_one ? (1.0f + ww.w) : ww.w;
            y4[i] = make_float4(hv.x * inv_rms * w0, hv.y * inv_rms * w1,
                                hv.z * inv_rms * w2, hv.w * inv_rms * w3);
        }
        return;
    }
    float partial = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float hv = a[base + c] + b[base + c];
        h_out[base + c] = hv;
        partial = fmaf(hv, hv, partial);
    }
    const float inv_rms = rsqrtf(block_sum_f32(partial, s_warp) / static_cast<float>(cols) + eps);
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
                                       float next_eps, uint32_t next_add_one) {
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
            y4[i] = make_float4(hv.x * inv_next * n0, hv.y * inv_next * n1,
                                hv.z * inv_next * n2, hv.w * inv_next * n3);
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
    const bool prop = (proportional != 0u) && (rot < head_dim);
    const uint32_t full_half = head_dim >> 1u;
    const uint32_t freq_denom = prop ? head_dim : rot;
    const uint32_t pair_stride = (prop && neox) ? full_half : half;
    const uint32_t total = tokens * n_heads * full_half;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t pair = idx % full_half;
    const uint32_t head_lin = idx / full_half;
    const uint32_t base = head_lin * head_dim;

    if (pair >= half) {
        if (prop && neox) {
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
    const float freq = powf(theta, -2.0f * static_cast<float>(pair) / static_cast<float>(freq_denom));
    float sn, cs;
    sincosf(pos * freq, &sn, &cs);

    if (neox) {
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

// 2-stage on-device F32 argmax (deterministic: lower index wins ties).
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
        const float ov = __shfl_xor_sync(0xffffffffu, bv, sh);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, sh);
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
        const float ov = __shfl_xor_sync(0xffffffffu, bv, sh);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, sh);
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
    }
}

__global__ void __launch_bounds__(256)
k_argmax_batch_stage1(const float* __restrict__ X, float* __restrict__ OutVal, int32_t* __restrict__ OutIdx,
                      uint32_t rows, uint32_t count) {
    const uint32_t row  = blockIdx.y;
    if (row >= rows) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t stride = gridDim.x * 256u;
    const float* xr = X + static_cast<std::size_t>(row) * count;

    float bv = -3.402823466e+38f;
    int32_t bi = 0;
    bool has = false;
    for (uint32_t i = blockIdx.x * 256u + tid; i < count; i += stride) {
        const float v = xr[i];
        if (!has || v > bv || (v == bv && static_cast<int32_t>(i) < bi)) {
            bv = v; bi = static_cast<int32_t>(i); has = true;
        }
    }
    if (!has) bi = 0x7fffffff;

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, sh);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, sh);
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
        const std::size_t off = static_cast<std::size_t>(row) * 128u + blockIdx.x;
        OutVal[off] = gv;
        OutIdx[off] = gi;
    }
}

__global__ void __launch_bounds__(128)
k_argmax_batch_stage2(const float* __restrict__ InVal, const int32_t* __restrict__ InIdx,
                      int32_t* __restrict__ OutIdx, float* __restrict__ OutVal,
                      uint32_t rows, uint32_t n) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const std::size_t off = static_cast<std::size_t>(row) * 128u;
    float bv = (tid < n) ? InVal[off + tid] : -3.402823466e+38f;
    int32_t bi = (tid < n) ? InIdx[off + tid] : 0x7fffffff;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, sh);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, sh);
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
        const float ov = __shfl_xor_sync(0xffffffffu, bv, sh);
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
        const float ov = __shfl_xor_sync(0xffffffffu, mv, sh);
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
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, sh);
    }
    if (lane == 0u) s_v[warp] = local_sum;
    __syncthreads();
    if (tid == 0u) {
        float bsum = s_v[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) bsum += s_v[w];
        if (bsum > 0.0f) atomicAdd(&OutRows[row].sum_exp, bsum);
    }
}

// High-MLP 1-block-per-row F32 GEMV for small-N decode (moe_router 256x2048, ssm_beta_alpha 64x2048):
// NW=2 (64T, 8 float4s/thread) for N>=128, NW=4 (128T, 4 float4s/thread) for N<128 -> higher MLP & faster reduction!
template <uint32_t NW>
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
        const float4 vb0 = __ldg(b4 + i);
        const float4 vb1 = __ldg(b4 + i + NT);
        const float4 va0 = a4[i];
        const float4 va1 = a4[i + NT];
        acc0 = fmaf(va0.x, vb0.x, fmaf(va0.y, vb0.y, fmaf(va0.z, vb0.z, fmaf(va0.w, vb0.w, acc0))));
        acc1 = fmaf(va1.x, vb1.x, fmaf(va1.y, vb1.y, fmaf(va1.z, vb1.z, fmaf(va1.w, vb1.w, acc1))));
    }
    if (i < k4) {
        const float4 vb0 = __ldg(b4 + i);
        const float4 va0 = a4[i];
        acc0 = fmaf(va0.x, vb0.x, fmaf(va0.y, vb0.y, fmaf(va0.z, vb0.z, fmaf(va0.w, vb0.w, acc0))));
    }
    float acc = acc0 + acc1;
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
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


// Multi-token (2 <= MB <= 12) high-MLP 1-block-per-row F32 GEMV (2x unrolled float4 loads, 1x B reads!)
template <uint32_t MB, uint32_t NW>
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
        const float4 vb0 = __ldg(b4 + i);
        const float4 vb1 = __ldg(b4 + i + NT);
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
        const float4 vb = __ldg(b4 + i);
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const float4 va = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m) * K)[i];
            acc[m] = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, acc[m]))));
        }
    }
    __shared__ float s_w[MB][NW];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) {
        float s = acc[m];
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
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

// High-bandwidth warp-coalesced float4 F32 GEMV for decode / small-M (trans_b=true, K%4==0).
// Eliminates 93.75% thread waste of 16x16 tiled k_gemm_f32 on moe_router, ssm_beta_alpha, shexp_gate!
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
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0u) {
        const std::size_t oi = static_cast<std::size_t>(m) * N + col;
        float val = alpha * acc;
        if (beta != 0.0f) val += beta * C[oi];
        C[oi] = val;
    }
}

// Coalesced 32x32 FP32 GEMM (trans_b=true, K%32==0) with float4 loads + optional Split-K (gridDim.z)!
// Eliminates uncoalesced K-strided B reads in k_gemm_f32 for moe_router (256x2048) & gdn_in_ba (64x2048).
__global__ void __launch_bounds__(256)
k_gemm_f32_tb_tiled(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                    uint32_t M, uint32_t N, uint32_t K, float alpha, float beta) {
    const uint32_t tid = threadIdx.x;
    const uint32_t ty  = tid >> 4u;    // 0..15 -> 2 M rows per thread (ty, ty+16)
    const uint32_t tx  = tid & 15u;    // 0..15 -> 2 N cols per thread (tx, tx+16)
    const uint32_t n0  = blockIdx.x * 32u;
    const uint32_t m0  = blockIdx.y * 32u;

    const uint32_t total_t = K >> 5u;  // 32-elem K tiles
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t t_beg = (total_t * kz) / sk;
    const uint32_t t_end = (total_t * (kz + 1u)) / sk;

    __shared__ float As[32][33];
    __shared__ float Bs[32][33];

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    const uint32_t load_r = tid >> 3u;       // 0..31 row
    const uint32_t load_c = (tid & 7u) << 2u; // 0..28 col (float4)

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
// HAL Device / Buffer / Stream implementation
// ============================================================================

class CudaDevice;

class CudaBuffer final : public Buffer {
public:
    CudaBuffer(CudaDevice& dev, int dev_id, void* ptr, std::size_t size, MemDomain dom,
               bool host_visible, bool async_alloc = false, cudaStream_t free_stream = nullptr,
               bool owned = true)
        : dev_(dev), dev_id_(dev_id), ptr_(ptr), size_(size), domain_(dom),
          host_visible_(host_visible), async_alloc_(async_alloc), free_stream_(free_stream),
          owned_(owned) {}

    ~CudaBuffer() override {
        if (!ptr_ || !owned_) return;
        cudaSetDevice(dev_id_);
        if (domain_ == MemDomain::HostPinned) {
            cudaFreeHost(ptr_);
        } else if (async_alloc_) {
            (void)cudaFreeAsync(ptr_, free_stream_);
        } else {
            cudaFree(ptr_);
        }
    }

    Device& device() const noexcept override;
    std::size_t size_bytes() const noexcept override { return size_; }
    MemDomain domain() const noexcept override { return domain_; }
    void* host_ptr() const noexcept override { return host_visible_ ? ptr_ : nullptr; }
    void* native_handle() const noexcept override { return ptr_; }
    int cuda_dev_id() const noexcept { return dev_id_; }

    struct Nvfp4PlanarMeta {
        bool active = false;
        uint32_t N = 0;
        uint32_t N_pad = 0;
        uint32_t K = 0;
        std::size_t sf_offset = 0;
        float scale2 = 1.0f;
    };
    const Nvfp4PlanarMeta& nvfp4_meta() const noexcept { return nvfp4_; }
    void set_nvfp4_meta(const Nvfp4PlanarMeta& m) noexcept { nvfp4_ = m; }
    const uint2* nvfp4_qs_ptr() const noexcept { return static_cast<const uint2*>(ptr_); }
    const uint32_t* nvfp4_sf_ptr() const noexcept {
        return reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(ptr_) + nvfp4_.sf_offset);
    }
    const void* nvfp4_sf_raw() const noexcept {
        return static_cast<const uint8_t*>(ptr_) + nvfp4_.sf_offset;
    }

private:
    CudaDevice& dev_;
    int dev_id_ = 0;
    void* ptr_ = nullptr;
    std::size_t size_ = 0;
    MemDomain domain_ = MemDomain::DeviceLocal;
    bool host_visible_ = false;
    bool async_alloc_ = false;
    cudaStream_t free_stream_ = nullptr;
    bool owned_ = true;
    Nvfp4PlanarMeta nvfp4_{};
};

class CudaStream final : public Stream {
public:
    CudaStream(CudaDevice& dev, int dev_id, cudaStream_t stream)
        : dev_(dev), dev_id_(dev_id), stream_(stream) {}
    ~CudaStream() override {
        if (stream_) {
            cudaSetDevice(dev_id_);
            cudaStreamDestroy(stream_);
        }
    }
    Device& device() const noexcept override;
    cudaStream_t handle() const noexcept { return stream_; }
    Status synchronize() override {
        cudaSetDevice(dev_id_);
        cudaError_t e = cudaStreamSynchronize(stream_);
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

private:
    CudaDevice& dev_;
    int dev_id_ = 0;
    cudaStream_t stream_ = nullptr;
};

class CudaDevice final : public Device {
public:
    explicit CudaDevice(int dev_id) : dev_id_(dev_id) {}

    Status init() {
        cudaError_t e = cudaSetDevice(dev_id_);
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));

        cudaDeviceProp prop{};
        if ((e = cudaGetDeviceProperties(&prop, dev_id_)) != cudaSuccess) {
            return Status::device_error(cuda_err_str(e));
        }
        cudaStream_t s = nullptr;
        if ((e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)) != cudaSuccess) {
            return Status::device_error(cuda_err_str(e));
        }
        stream_ = std::make_unique<CudaStream>(*this, dev_id_, s);

        std::size_t mem_free = 0, mem_total = prop.totalGlobalMem;
        (void)cudaMemGetInfo(&mem_free, &mem_total);

        info_.id = "cuda:" + std::to_string(dev_id_);
        info_.backend_name = "cuda";
        info_.name = prop.name;
        info_.vendor = "NVIDIA";
        info_.arch = "sm_" + std::to_string(prop.major * 10 + prop.minor);
        info_.kind = prop.integrated ? DeviceKind::IntegratedGpu : DeviceKind::DiscreteGpu;
        info_.device_index = static_cast<uint32_t>(dev_id_);
        info_.mem_total_bytes = mem_total;
        info_.mem_avail_bytes = mem_free;
        info_.unified_memory = prop.integrated != 0;
        info_.supports_dmabuf = false;
        info_.coherent_host_group_id = info_.unified_memory ? 1u : 0u;
        info_.compute_units = static_cast<uint32_t>(prop.multiProcessorCount);
        int clock_khz = 0;
        (void)cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev_id_);
        info_.clock_mhz = clock_khz > 0 ? static_cast<uint32_t>(clock_khz / 1000) : 0u;
        info_.supported_ops = OpBit::CoreM0 | OpBit::MoeRoute;
        info_.supported_quants = QuantBit::F32 | QuantBit::F16 | QuantBit::BF16 |
                                 QuantBit::FP8_E4M3 | QuantBit::I8 | QuantBit::MXFP4 | QuantBit::MXFP8 |
                                 QuantBit::NVFP4 | QuantBit::NVFP4_SPLIT | QuantBit::AllGgml;
        has_tensor_cores_ = (prop.major > 7) || (prop.major == 7 && prop.minor >= 5);
        has_int8_mma_ = (prop.major >= 8);
        has_fp4_tc_ = (prop.major >= 12);
        if (cublasCreate(&cublas_) == CUBLAS_STATUS_SUCCESS && cublas_) {
            (void)cublasSetStream(cublas_, stream_->handle());
            (void)cublasSetMathMode(cublas_, CUBLAS_TENSOR_OP_MATH);
            // Pre-warm cuBLAS TF32/FP32 cubin ONCE at init to eliminate ~50ms cold spike on Chunk-1 F32 GEMM (e.g. GDN ba)!
            void* dw = nullptr;
            if (cudaMalloc(&dw, 64u * 64u * 3u * sizeof(float)) == cudaSuccess && dw) {
                cudaMemsetAsync(dw, 0, 64u * 64u * 3u * sizeof(float), stream_->handle());
                const float* wa = static_cast<const float*>(dw);
                const float* wb = wa + 64u * 64u;
                float* wc = static_cast<float*>(dw) + 2u * 64u * 64u;
                const float a1 = 1.0f, b0 = 0.0f;
                (void)cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 64, &a1,
                                   wb, CUDA_R_32F, 64, wa, CUDA_R_32F, 64, &b0, wc, CUDA_R_32F, 64,
                                   has_int8_mma_ ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                (void)cudaStreamSynchronize(stream_->handle());
                (void)cudaFree(dw);
            }
        } else {
            cublas_ = nullptr;
        }
        if (has_fp4_tc_) {
            if (cublasLtCreate(&cublaslt_) != CUBLAS_STATUS_SUCCESS) {
                cublaslt_ = nullptr;
            }
            int* d_flag = nullptr;
            if (cudaMalloc(&d_flag, sizeof(int)) == cudaSuccess && d_flag) {
                int h_flag = 0;
                si::gpu::k_probe_sm120a<<<1u, 1u, 0, stream_->handle()>>>(d_flag);
                if (cudaMemcpyAsync(&h_flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost, stream_->handle()) == cudaSuccess &&
                    cudaStreamSynchronize(stream_->handle()) == cudaSuccess) {
                    has_fp4_mma_ = (h_flag == 1);
                }
                (void)cudaFree(d_flag);
            }
        }
        int mem_pools = 0;
        (void)cudaDeviceGetAttribute(&mem_pools, cudaDevAttrMemoryPoolsSupported, dev_id_);
        use_mem_pool_ = (mem_pools != 0);
        if (use_mem_pool_) {
            cudaMemPool_t pool = nullptr;
            if (cudaDeviceGetDefaultMemPool(&pool, dev_id_) == cudaSuccess && pool) {
                uint64_t thresh = UINT64_MAX;
                (void)cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thresh);
            }
        }
        (void)cudaMallocHost(&pinned_h2d_, kPinnedH2DBytes * kH2DRingSlots);
        for (uint32_t i = 0; i < kH2DRingSlots; ++i) {
            (void)cudaEventCreateWithFlags(&h2d_ev_[i], cudaEventDisableTiming);
            h2d_in_flight_[i] = false;
        }
        (void)cudaMallocHost(&pinned_d2h_, kPinnedD2HBytes);
        (void)cudaMalloc(&d_pos_, sizeof(uint32_t));
        (void)cudaMallocHost(&h_pos_pinned_, sizeof(uint32_t) * kH2DRingSlots);
        (void)cudaMalloc(&d_argmax_val_, 16u * 128u * sizeof(float));
        (void)cudaMalloc(&d_argmax_idx_, 16u * 128u * sizeof(int32_t));
        (void)cudaMalloc(&d_argmax_out_, 16u * sizeof(int32_t));
        (void)cudaMalloc(&d_argmax_out_val_, 16u * sizeof(float));
        (void)cudaMallocHost(&h_argmax_pinned_, 16u * sizeof(int32_t));
        (void)cudaMallocHost(&h_argmax_val_pinned_, 16u * sizeof(float));
        (void)cudaMalloc(&d_lf_rows_, 16u * sizeof(LogitFilterRow));
        (void)cudaMallocHost(&h_lf_rows_pinned_, 16u * sizeof(LogitFilterRow));

        char extra[256];
        std::snprintf(extra, sizeof(extra), "cc=%d.%d sms=%d mem_bus=%dbit tc_wmma=%d",
                      prop.major, prop.minor, prop.multiProcessorCount, prop.memoryBusWidth,
                      has_tensor_cores_ ? 1 : 0);
        info_.extra_info = extra;
        num_sms_ = static_cast<uint32_t>(prop.multiProcessorCount);
        const char* dis_coop = std::getenv("SI_DISABLE_COOP");
        has_coop_launch_ = (prop.cooperativeLaunch != 0) && !(dis_coop && dis_coop[0] == '1');
        if (has_coop_launch_ && num_sms_ > 0u) {
            gdn_coop_grd_ = si::gpu::coop_grid_size(reinterpret_cast<const void*>(si::gpu::k_gdn_m1_coop), 128u, num_sms_, 2u);
            gdn_mb_coop_grd_ = si::gpu::coop_grid_size(reinterpret_cast<const void*>(si::gpu::k_gdn_mb_coop), 128u, num_sms_, 2u);
        }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        // Pre-warm cuBLASLt Blackwell NVFP4 cubin/JIT ONCE at init so Chunk 1 of prefill has ZERO 80ms cold spike!
        if (cublaslt_ && has_fp4_tc_) {
            constexpr uint32_t kWm = 1024u, kWn = 12288u, kWk = 2048u;
            constexpr std::size_t kWs = 8ull * 1024ull * 1024ull;
            void *da = nullptr, *db = nullptr, *dc = nullptr, *dsa = nullptr, *dsb = nullptr, *dws = nullptr;
            if (cudaMalloc(&da, (kWm * kWk) / 2u) == cudaSuccess &&
                cudaMalloc(&db, (kWn * kWk) / 2u) == cudaSuccess &&
                cudaMalloc(&dc, kWm * kWn * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&dsa, si::gpu::nvfp4_sf_bytes(kWm, kWk)) == cudaSuccess &&
                cudaMalloc(&dsb, si::gpu::nvfp4_sf_bytes(kWn, kWk)) == cudaSuccess &&
                cudaMalloc(&dws, kWs) == cudaSuccess) {
                cudaMemsetAsync(da, 0, (kWm * kWk) / 2u, stream_->handle());
                cudaMemsetAsync(db, 0, (kWn * kWk) / 2u, stream_->handle());
                cudaMemsetAsync(dsa, 0, si::gpu::nvfp4_sf_bytes(kWm, kWk), stream_->handle());
                cudaMemsetAsync(dsb, 0, si::gpu::nvfp4_sf_bytes(kWn, kWk), stream_->handle());
                cublasLtMatmulDesc_t desc = nullptr;
                cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
                if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                    const cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
                    const cublasLtMatmulMatrixScale_t sc = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                    (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
                    (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
                    (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc, sizeof(sc));
                    (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc, sizeof(sc));
                    (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dsb, sizeof(dsb));
                    (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dsa, sizeof(dsa));
                    if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, kWk, kWn, kWk) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, kWk, kWm, kWk) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatrixLayoutCreate(&layC, CUDA_R_32F, kWn, kWm, kWn) == CUBLAS_STATUS_SUCCESS) {
                        cublasLtMatmulPreference_t pref = nullptr;
                        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                            (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kWs, sizeof(kWs));
                            cublasLtMatmulHeuristicResult_t heur{};
                            int found = 0;
                            if (cublasLtMatmulAlgoGetHeuristic(cublaslt_, desc, layA, layB, layC, layC, pref, 1, &heur, &found) == CUBLAS_STATUS_SUCCESS && found > 0) {
                                const float alpha_v = 1.0f, beta_v = 0.0f;
                                (void)cublasLtMatmul(cublaslt_, desc, &alpha_v, db, layA, da, layB, &beta_v, dc, layC, dc, layC, &heur.algo, dws, kWs, stream_->handle());
                                (void)cudaStreamSynchronize(stream_->handle());
                            }
                            cublasLtMatmulPreferenceDestroy(pref);
                        }
                    }
                    if (layC) cublasLtMatrixLayoutDestroy(layC);
                    if (layB) cublasLtMatrixLayoutDestroy(layB);
                    if (layA) cublasLtMatrixLayoutDestroy(layA);
                    cublasLtMatmulDescDestroy(desc);
                }
            }
            if (dws) cudaFree(dws);
            if (dsb) cudaFree(dsb);
            if (dsa) cudaFree(dsa);
            if (dc)  cudaFree(dc);
            if (db)  cudaFree(db);
            if (da)  cudaFree(da);
        }
#endif
        return Status::ok();
    }

    ~CudaDevice() override {
        cudaSetDevice(dev_id_);
        invalidate_decode_graph();
        for (auto& r : prof_recs_) {
            if (r.s) cudaEventDestroy(r.s);
            if (r.e) cudaEventDestroy(r.e);
        }
        prof_recs_.clear();
        q8_act_.reset();
        splitk_po_.reset();
        splitk_ml_.reset();
        fa2_splitk_po_.reset();
        fa2_splitk_ml_.reset();
        gdn_conv_out_.reset();
        gdn_c16_ws_.reset();
        moe_top_ids_.reset();
        moe_top_w_.reset();
        moe_gate_tmp_.reset();
        moe_act_.reset();
        moe_q8_act_.reset();
        moe_exp_off_.reset();
        moe_sorted_pair_.reset();
        hc_n_.reset();
        hc_lo_.reset();
        hc_lo_inj_.reset();
        hc_gate_.reset();
        cublas_a_f16_.reset();
        cublas_b_f16_.reset();
        nvfp4_a_.reset();
        nvfp4_a_sf_.reset();
        nvfp4_b_.reset();
        nvfp4_b_sf_.reset();
        nvfp4_c_pad_.reset();
        cublaslt_ws_.reset();
        for (auto& [k, pl] : nvfp4_plan_cache_) {
            if (pl.layC) cublasLtMatrixLayoutDestroy(pl.layC);
            if (pl.layB) cublasLtMatrixLayoutDestroy(pl.layB);
            if (pl.layA) cublasLtMatrixLayoutDestroy(pl.layA);
            if (pl.desc) cublasLtMatmulDescDestroy(pl.desc);
        }
        nvfp4_plan_cache_.clear();
        nvfp4_algo_cache_.clear();
        phase_arena_.reset();
        shexp_act_.reset();
        shexp_scale_.reset();
        ple_gv_.reset();
        ple_gvn_.reset();
        if (cublaslt_) {
            (void)cublasLtDestroy(cublaslt_);
            cublaslt_ = nullptr;
        }
        if (cublas_) {
            (void)cublasDestroy(cublas_);
            cublas_ = nullptr;
        }
        if (stream_) (void)stream_->synchronize();
        for (uint32_t i = 0; i < kH2DRingSlots; ++i) {
            if (h2d_ev_[i]) cudaEventDestroy(h2d_ev_[i]);
            if (large_h2d_ev_[i]) cudaEventDestroy(large_h2d_ev_[i]);
        }
        if (pinned_h2d_) cudaFreeHost(pinned_h2d_);
        if (large_pinned_h2d_) cudaFreeHost(large_pinned_h2d_);
        if (bg_pinned_h2d_) cudaFreeHost(bg_pinned_h2d_);
        for (uint32_t i = 0; i < 4u; ++i) {
            if (bg_ev_[i]) cudaEventDestroy(bg_ev_[i]);
            if (bg_compute_ev_[i]) cudaEventDestroy(bg_compute_ev_[i]);
        }
        if (bg_sync_ev_) cudaEventDestroy(bg_sync_ev_);
        if (bg_h2d_stream_) cudaStreamDestroy(bg_h2d_stream_);
        if (pinned_d2h_) cudaFreeHost(pinned_d2h_);
        if (d_pos_) cudaFree(d_pos_);
        if (h_pos_pinned_) cudaFreeHost(h_pos_pinned_);
        if (d_argmax_val_) cudaFree(d_argmax_val_);
        if (d_argmax_idx_) cudaFree(d_argmax_idx_);
        if (d_argmax_out_) cudaFree(d_argmax_out_);
        if (d_argmax_out_val_) cudaFree(d_argmax_out_val_);
        if (h_argmax_pinned_) cudaFreeHost(h_argmax_pinned_);
        if (h_argmax_val_pinned_) cudaFreeHost(h_argmax_val_pinned_);
        if (d_lf_rows_) cudaFree(d_lf_rows_);
        if (h_lf_rows_pinned_) cudaFreeHost(h_lf_rows_pinned_);
    }

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }
    uint64_t query_free_mem_bytes() const noexcept override {
        cudaSetDevice(dev_id_);
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            return static_cast<uint64_t>(free_b);
        }
        return info_.mem_avail_bytes;
    }

    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override {
        if (capturing_graph_) {
            return Status::device_error("CUDA allocation attempted during decode graph capture");
        }
        if (bytes == 0) bytes = 64;
        cudaSetDevice(dev_id_);
        void* ptr = nullptr;
        bool host_vis = false;
        bool async_alloc = false;
        cudaError_t e = cudaSuccess;
        if (domain == MemDomain::HostPinned) {
            e = cudaMallocHost(&ptr, bytes);
            host_vis = true;
        } else if (domain == MemDomain::UnifiedShared) {
            e = cudaMallocManaged(&ptr, bytes);
            host_vis = true;
        } else if (use_mem_pool_) {
            e = cudaMallocAsync(&ptr, bytes, stream_->handle());
            async_alloc = (e == cudaSuccess);
            if (!async_alloc) {
                e = cudaMalloc(&ptr, bytes);
            }
        } else {
            e = cudaMalloc(&ptr, bytes);
        }
        if (e != cudaSuccess) return Status::out_of_memory(cuda_err_str(e));
        return BufferPtr(std::make_shared<CudaBuffer>(*this, dev_id_, ptr, bytes, domain, host_vis,
                                                      async_alloc, stream_->handle()));
    }

    Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                          const void* src, std::size_t bytes) override {
        if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("cuda copy_to_device OOB");
        if (bytes == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        auto* dst_ptr = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
        if (pinned_h2d_ && bytes <= kPinnedH2DBytes) {
            const uint32_t slot = h2d_slot_++ & (kH2DRingSlots - 1u);
            if (h2d_in_flight_[slot] && h2d_ev_[slot]) {
                (void)cudaEventSynchronize(h2d_ev_[slot]);
            }
            auto* slot_ptr = static_cast<uint8_t*>(pinned_h2d_) + static_cast<std::size_t>(slot) * kPinnedH2DBytes;
            std::memcpy(slot_ptr, src, bytes);
            cudaError_t e = cudaMemcpyAsync(dst_ptr, slot_ptr, bytes, cudaMemcpyHostToDevice, stream_->handle());
            if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
            if (h2d_ev_[slot]) {
                (void)cudaEventRecord(h2d_ev_[slot], stream_->handle());
                h2d_in_flight_[slot] = true;
                return Status::ok();
            }
            return stream_->synchronize();
        }
        cudaError_t e = cudaMemcpyAsync(dst_ptr, src, bytes, cudaMemcpyHostToDevice, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        return stream_->synchronize();
    }

    Status copy_to_device_async(Stream&, Buffer& dst, std::size_t dst_offset,
                                const void* src, std::size_t bytes) override {
        if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("cuda copy_to_device_async OOB");
        if (bytes == 0) return Status::ok();
        if (bytes <= kPinnedH2DBytes) {
            return copy_to_device(dst, dst_offset, src, bytes);
        }
        if (bytes > kLargePinnedH2DBytes) {
            return copy_to_device(dst, dst_offset, src, bytes);
        }
        cudaSetDevice(dev_id_);
        if (!large_pinned_h2d_) {
            if (cudaMallocHost(&large_pinned_h2d_, static_cast<std::size_t>(kH2DRingSlots) * kLargePinnedH2DBytes) != cudaSuccess) {
                large_pinned_h2d_ = nullptr;
                return copy_to_device(dst, dst_offset, src, bytes);
            }
            for (uint32_t i = 0; i < kH2DRingSlots; ++i) {
                if (cudaEventCreateWithFlags(&large_h2d_ev_[i], cudaEventDisableTiming) != cudaSuccess) {
                    large_h2d_ev_[i] = nullptr;
                }
                large_h2d_in_flight_[i] = false;
            }
        }
        const uint32_t slot = large_h2d_slot_++ & (kH2DRingSlots - 1u);
        if (large_h2d_in_flight_[slot] && large_h2d_ev_[slot]) {
            (void)cudaEventSynchronize(large_h2d_ev_[slot]);
        }
        auto* slot_ptr = static_cast<uint8_t*>(large_pinned_h2d_) + static_cast<std::size_t>(slot) * kLargePinnedH2DBytes;
        std::memcpy(slot_ptr, src, bytes);
        auto* dst_ptr = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
        cudaError_t e = cudaMemcpyAsync(dst_ptr, slot_ptr, bytes, cudaMemcpyHostToDevice, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        if (large_h2d_ev_[slot]) {
            (void)cudaEventRecord(large_h2d_ev_[slot], stream_->handle());
            large_h2d_in_flight_[slot] = true;
            return Status::ok();
        }
        return stream_->synchronize();
    }

    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                            std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes()) return Status::invalid_argument("cuda copy_from_device OOB");
        if (bytes == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        const auto* src_ptr = static_cast<const uint8_t*>(src.native_handle()) + src_offset;
        if (pinned_d2h_ && bytes <= kPinnedD2HBytes) {
            cudaError_t e = cudaMemcpyAsync(pinned_d2h_, src_ptr, bytes, cudaMemcpyDeviceToHost, stream_->handle());
            if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
            Status st = stream_->synchronize();
            if (!st) return st;
            std::memcpy(dst, pinned_d2h_, bytes);
            return Status::ok();
        }
        cudaError_t e = cudaMemcpyAsync(dst, src_ptr, bytes, cudaMemcpyDeviceToHost, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        return stream_->synchronize();
    }

    Status copy_from_device_async(Stream&, void* dst, const Buffer& src,
                                  std::size_t src_offset, std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes()) return Status::invalid_argument("cuda copy_from_device_async OOB");
        if (bytes == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        const auto* src_ptr = static_cast<const uint8_t*>(src.native_handle()) + src_offset;
        cudaError_t e = cudaMemcpyAsync(dst, src_ptr, bytes, cudaMemcpyDeviceToHost, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        return Status::ok();
    }

    bool register_host_memory(void* ptr, std::size_t bytes) override {
        if (!ptr || bytes == 0) return false;
        cudaSetDevice(dev_id_);
        cudaError_t e = cudaHostRegister(ptr, bytes, cudaHostRegisterDefault);
        if (e == cudaErrorHostMemoryAlreadyRegistered) {
            (void)cudaGetLastError();
            return true;
        }
        if (e != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }

    void unregister_host_memory(void* ptr) override {
        if (!ptr) return;
        cudaSetDevice(dev_id_);
        (void)cudaHostUnregister(ptr);
        cudaGetLastError();
    }

    Status copy_to_device_bg_async(Buffer& dst, std::size_t dst_offset,
                                   const void* src, std::size_t bytes,
                                   uint32_t event_slot, bool src_is_pinned = false) override {
        if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("cuda copy_to_device_bg_async OOB");
        if (bytes == 0) return Status::ok();
        if (!src_is_pinned) {
            return copy_to_device_bg(dst, dst_offset, src, bytes, false);
        }
        std::lock_guard<std::mutex> lk(bg_h2d_mu_);
        cudaSetDevice(dev_id_);
        if (!bg_h2d_stream_) {
            if (cudaStreamCreateWithFlags(&bg_h2d_stream_, cudaStreamNonBlocking) != cudaSuccess) {
                bg_h2d_stream_ = nullptr;
                return copy_to_device(dst, dst_offset, src, bytes);
            }
        }
        const uint32_t sidx = event_slot & 3u;
        if (!bg_ev_[sidx]) {
            (void)cudaEventCreateWithFlags(&bg_ev_[sidx], cudaEventDisableTiming);
        }
        auto* dst_base = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
        cudaError_t e = cudaMemcpyAsync(dst_base, src, bytes, cudaMemcpyHostToDevice, bg_h2d_stream_);
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        if (bg_ev_[sidx]) {
            (void)cudaEventRecord(bg_ev_[sidx], bg_h2d_stream_);
        }
        return Status::ok();
    }

    Status wait_bg_copy_on_stream(Stream&, uint32_t event_slot) override {
        const uint32_t sidx = event_slot & 3u;
        if (!bg_ev_[sidx]) return Status::ok();
        cudaSetDevice(dev_id_);
        cudaError_t e = cudaStreamWaitEvent(stream_->handle(), bg_ev_[sidx], 0);
        return (e == cudaSuccess) ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    Status record_compute_event(Stream&, uint32_t event_slot) override {
        const uint32_t sidx = event_slot & 3u;
        cudaSetDevice(dev_id_);
        if (!bg_compute_ev_[sidx]) {
            if (cudaEventCreateWithFlags(&bg_compute_ev_[sidx], cudaEventDisableTiming) != cudaSuccess) {
                bg_compute_ev_[sidx] = nullptr;
                return Status::ok();
            }
        }
        cudaError_t e = cudaEventRecord(bg_compute_ev_[sidx], stream_->handle());
        return (e == cudaSuccess) ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    Status wait_compute_event_on_bg(uint32_t event_slot) override {
        const uint32_t sidx = event_slot & 3u;
        if (!bg_compute_ev_[sidx]) return Status::ok();
        std::lock_guard<std::mutex> lk(bg_h2d_mu_);
        cudaSetDevice(dev_id_);
        if (!bg_h2d_stream_) {
            if (cudaStreamCreateWithFlags(&bg_h2d_stream_, cudaStreamNonBlocking) != cudaSuccess) {
                bg_h2d_stream_ = nullptr;
                return Status::ok();
            }
        }
        cudaError_t e = cudaStreamWaitEvent(bg_h2d_stream_, bg_compute_ev_[sidx], 0);
        return (e == cudaSuccess) ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    Status wait_compute_event_host(uint32_t event_slot) override {
        const uint32_t sidx = event_slot & 3u;
        if (!bg_compute_ev_[sidx]) return stream_->synchronize();
        cudaSetDevice(dev_id_);
        cudaError_t e = cudaEventSynchronize(bg_compute_ev_[sidx]);
        return (e == cudaSuccess) ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    Status copy_to_device_bg(Buffer& dst, std::size_t dst_offset,
                             const void* src, std::size_t bytes,
                             bool src_is_pinned = false) override {
        if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("cuda copy_to_device_bg OOB");
        if (bytes == 0) return Status::ok();
        std::lock_guard<std::mutex> lk(bg_h2d_mu_);
        cudaSetDevice(dev_id_);
        if (!bg_h2d_stream_) {
            if (cudaStreamCreateWithFlags(&bg_h2d_stream_, cudaStreamNonBlocking) != cudaSuccess) {
                bg_h2d_stream_ = nullptr;
                return copy_to_device(dst, dst_offset, src, bytes);
            }
        }
        if (!bg_sync_ev_) {
            (void)cudaEventCreateWithFlags(&bg_sync_ev_, cudaEventBlockingSync | cudaEventDisableTiming);
        }
        auto sync_bg = [&]() -> cudaError_t {
            if (bg_sync_ev_) {
                cudaError_t er = cudaEventRecord(bg_sync_ev_, bg_h2d_stream_);
                if (er != cudaSuccess) return er;
                return cudaEventSynchronize(bg_sync_ev_);
            }
            return cudaStreamSynchronize(bg_h2d_stream_);
        };
        auto* dst_base = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
        const auto* src_base = static_cast<const uint8_t*>(src);
        if (src_is_pinned) {
            cudaError_t e = cudaMemcpyAsync(dst_base, src_base, bytes, cudaMemcpyHostToDevice, bg_h2d_stream_);
            if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
            e = sync_bg();
            return (e == cudaSuccess) ? Status::ok() : Status::device_error(cuda_err_str(e));
        }
        if (!bg_pinned_h2d_) {
            if (cudaMallocHost(&bg_pinned_h2d_, kBgPinnedH2DBytes) != cudaSuccess) {
                bg_pinned_h2d_ = nullptr;
            }
        }
        if (bg_pinned_h2d_) {
            std::size_t off = 0u;
            while (off < bytes) {
                const std::size_t chunk = std::min(kBgPinnedH2DBytes, bytes - off);
                std::memcpy(bg_pinned_h2d_, src_base + off, chunk);
                cudaError_t e = cudaMemcpyAsync(dst_base + off, bg_pinned_h2d_, chunk,
                                                cudaMemcpyHostToDevice, bg_h2d_stream_);
                if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
                e = sync_bg();
                if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
                off += chunk;
            }
            return Status::ok();
        }
        cudaError_t e = cudaMemcpyAsync(dst_base, src_base, bytes, cudaMemcpyHostToDevice, bg_h2d_stream_);
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        e = sync_bg();
        return (e == cudaSuccess) ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    bool can_access_peer(const Device& other) const noexcept override {
        if (other.info().backend_name != "cuda") return false;
        const auto* peer = dynamic_cast<const CudaDevice*>(&other);
        if (!peer || peer->dev_id_ == dev_id_) return false;
        int can = 0;
        return cudaDeviceCanAccessPeer(&can, dev_id_, peer->dev_id_) == cudaSuccess && can != 0;
    }

    Status copy_from_peer(Buffer& dst, std::size_t dst_offset,
                          const Buffer& src, std::size_t src_offset,
                          std::size_t bytes) override {
        const auto* src_cb = dynamic_cast<const CudaBuffer*>(&src);
        if (!src_cb) return Status::invalid_argument("Non-CUDA source buffer in copy_from_peer");
        cudaSetDevice(dev_id_);
        (void)cudaDeviceEnablePeerAccess(src_cb->cuda_dev_id(), 0);
        cudaError_t e = cudaMemcpyPeerAsync(
            static_cast<uint8_t*>(dst.native_handle()) + dst_offset, dev_id_,
            static_cast<const uint8_t*>(src.native_handle()) + src_offset, src_cb->cuda_dev_id(),
            bytes, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        return stream_->synchronize();
    }

    Status copy_buffer(Stream&, const Buffer& src, std::size_t src_offset,
                       Buffer& dst, std::size_t dst_offset, std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes() || dst_offset + bytes > dst.size_bytes()) {
            return Status::invalid_argument("cuda copy_buffer OOB");
        }
        if (bytes == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        cudaError_t e = cudaMemcpyAsync(
            static_cast<uint8_t*>(dst.native_handle()) + dst_offset,
            static_cast<const uint8_t*>(src.native_handle()) + src_offset,
            bytes, cudaMemcpyDeviceToDevice, stream_->handle());
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    Status copy_buffer_2d(Stream&,
                          const Buffer& src, std::size_t src_offset, std::size_t src_pitch,
                          Buffer& dst, std::size_t dst_offset, std::size_t dst_pitch,
                          std::size_t width_bytes, std::size_t height) override {
        if (width_bytes == 0u || height == 0u) return Status::ok();
        cudaSetDevice(dev_id_);
        cudaError_t e = cudaMemcpy2DAsync(
            static_cast<uint8_t*>(dst.native_handle()) + dst_offset, dst_pitch,
            static_cast<const uint8_t*>(src.native_handle()) + src_offset, src_pitch,
            width_bytes, height, cudaMemcpyDeviceToDevice, stream_->handle());
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    Stream& default_stream() noexcept override { return *stream_; }
    Status synchronize() override { return stream_->synchronize(); }

    Status fill_zero(Stream&, Buffer& dst, std::size_t offset, std::size_t bytes) override {
        if (bytes == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        cudaError_t e = cudaMemsetAsync(
            static_cast<uint8_t*>(dst.native_handle()) + offset,
            0, bytes, stream_->handle());
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    Status check_launch() {
        cudaError_t e = cudaGetLastError();
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    Status op_add(Stream&, const Buffer& a, const Buffer& b, Buffer& y, const AddParams& p) override {
        if (p.count == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        k_add<<<(p.count + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()),
            static_cast<const float*>(b.native_handle()),
            static_cast<float*>(y.native_handle()), p.count);
        return check_launch();
    }

    Status op_silu_mul(Stream&, const Buffer& gate, const Buffer& up, Buffer& y, const SiluMulParams& p) override {
        if (p.count == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        k_silu_mul<<<(p.count + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(gate.native_handle()),
            static_cast<const float*>(up.native_handle()),
            static_cast<float*>(y.native_handle()), p.count, p.gelu ? 1u : 0u);
        return check_launch();
    }

    Status op_scale_add(Stream&, const Buffer& x, Buffer& y, const ScaleAddParams& p) override {
        if (p.count == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        k_scale_add<<<(p.count + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<float*>(y.native_handle()), p.count, p.scale);
        return check_launch();
    }

    Status op_bias_add(Stream&, const Buffer& bias, Buffer& y, const BiasAddParams& p) override {
        const uint32_t total = p.rows * p.cols;
        if (total == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        k_bias_add<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(bias.native_handle()),
            static_cast<float*>(y.native_handle()), total, p.cols);
        return check_launch();
    }

    StatusOr<BufferPtr> upload_quantized_weight(DType dt, const void* src,
                                                uint64_t rows, uint64_t cols,
                                                MemDomain domain = MemDomain::DeviceLocal) override {
        if (dt != DType::NVFP4 || domain != MemDomain::DeviceLocal ||
            !src || rows == 0u || cols == 0u || (cols & 63u) != 0u) {
            return Status::unimplemented("cuda upload_quantized_weight: fallback to raw");
        }
        const uint32_t N = static_cast<uint32_t>(rows);
        const uint32_t K = static_cast<uint32_t>(cols);
        const uint32_t nb64 = K >> 6u;
        const std::size_t total_blks = static_cast<std::size_t>(N) * nb64;
        const auto* blks = static_cast<const BlockNVFP4*>(src);
        const float d0 = blks[0].d;
        uint32_t d0_bits = 0u;
        std::memcpy(&d0_bits, &d0, sizeof(uint32_t));
        bool uniform_d = true;
        for (std::size_t i = 1u; i < total_blks; ++i) {
            uint32_t bi = 0u;
            std::memcpy(&bi, &blks[i].d, sizeof(uint32_t));
            if (bi != d0_bits) { uniform_d = false; break; }
        }
        if (!uniform_d) {
            return Status::unimplemented("cuda upload_quantized_weight: non-uniform NVFP4 d");
        }

        const uint32_t N_pad = (N + 15u) & ~15u;
        const std::size_t row_qs_b = static_cast<std::size_t>(K >> 1u);
        const std::size_t qs_bytes = (static_cast<std::size_t>(N_pad) * row_qs_b + 255ull) & ~255ull;
        const std::size_t sf_bytes = si::gpu::nvfp4_sf_bytes(N_pad, K);
        const std::size_t tot_bytes = qs_bytes + sf_bytes;

        std::vector<uint8_t> staged(tot_bytes, 0u);
        uint8_t* qs_dst = staged.data();
        auto* sf_dst32 = reinterpret_cast<uint32_t*>(staged.data() + qs_bytes);

        auto pack_rows = [&](uint32_t r_beg, uint32_t r_end) {
            for (uint32_t r = r_beg; r < r_end; ++r) {
                const BlockNVFP4* brow = blks + static_cast<std::size_t>(r) * nb64;
                uint8_t* qrow = qs_dst + static_cast<std::size_t>(r) * row_qs_b;
                const uint32_t r_tile   = r >> 7u;
                const uint32_t r_loc    = r & 127u;
                const uint32_t row_grp  = r_loc & 31u;
                const uint32_t row_quad = r_loc >> 5u;
                const std::size_t tile_base = static_cast<std::size_t>(r_tile) * nb64;
                const std::size_t lane_off  = static_cast<std::size_t>(row_grp) * 4u + row_quad;
                for (uint32_t b = 0u; b < nb64; ++b) {
                    std::memcpy(qrow + static_cast<std::size_t>(b) * 32u, brow[b].qs, 32u);
                    uint32_t sw = 0u;
                    std::memcpy(&sw, brow[b].sc, 4u);
                    sf_dst32[(tile_base + b) * 128u + lane_off] = sw;
                }
            }
        };

        if (tot_bytes >= (4ull * 1024ull * 1024ull) && N >= 256u) {
            const uint32_t n_thr = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
            std::vector<std::thread> workers;
            workers.reserve(n_thr);
            const uint32_t chunk = (N + n_thr - 1u) / n_thr;
            for (uint32_t t = 0u; t < n_thr; ++t) {
                const uint32_t rb = t * chunk;
                const uint32_t re = std::min<uint32_t>(N, rb + chunk);
                if (rb < re) workers.emplace_back(pack_rows, rb, re);
            }
            for (auto& w : workers) w.join();
        } else {
            pack_rows(0u, N);
        }

        auto buf_or = allocate(tot_bytes, MemDomain::DeviceLocal);
        if (!buf_or) return buf_or.status();
        Status st = copy_to_device(**buf_or, 0, staged.data(), tot_bytes);
        if (!st) return st;
        auto* cb = static_cast<CudaBuffer*>(buf_or->get());
        cb->set_nvfp4_meta(CudaBuffer::Nvfp4PlanarMeta{
            .active = true,
            .N = N,
            .N_pad = N_pad,
            .K = K,
            .sf_offset = qs_bytes,
            .scale2 = d0,
        });
        return buf_or;
    }

    Status op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y, const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        const uint32_t blk = (p.cols >= 2048u) ? 512u : 256u;
        k_rmsnorm<<<p.rows, blk, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const float*>(w.native_handle()),
            static_cast<float*>(y.native_handle()), p.rows, p.cols, p.eps, p.add_one ? 1u : 0u);
        return check_launch();
    }

    Status op_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b,
                          const Buffer& w, Buffer& h_out, Buffer& y_norm,
                          const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        const uint32_t blk = (p.cols >= 2048u) ? 512u : 256u;
        k_add_rmsnorm<<<p.rows, blk, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()),
            static_cast<const float*>(b.native_handle()),
            static_cast<const float*>(w.native_handle()),
            static_cast<float*>(h_out.native_handle()),
            static_cast<float*>(y_norm.native_handle()),
            p.rows, p.cols, p.eps, p.add_one ? 1u : 0u);
        return check_launch();
    }

    Status op_postnorm_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b,
                                   const Buffer& w_post, const Buffer& w_next,
                                   Buffer& h_out, Buffer& y_norm,
                                   uint32_t rows, uint32_t cols,
                                   float post_eps, bool post_add_one,
                                   float next_eps, bool next_add_one) override {
        if (rows == 0 || cols == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        const uint32_t blk = (cols >= 2048u) ? 512u : 256u;
        k_postnorm_add_rmsnorm<<<rows, blk, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()),
            static_cast<const float*>(b.native_handle()),
            static_cast<const float*>(w_post.native_handle()),
            static_cast<const float*>(w_next.native_handle()),
            static_cast<float*>(h_out.native_handle()),
            static_cast<float*>(y_norm.native_handle()),
            rows, cols, post_eps, post_add_one ? 1u : 0u, next_eps, next_add_one ? 1u : 0u);
        return check_launch();
    }

    Status op_softmax(Stream&, const Buffer& x, Buffer& y, const SoftmaxParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        k_softmax<<<p.rows, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<float*>(y.native_handle()), p.rows, p.cols);
        return check_launch();
    }

    Status op_rope(Stream&, const Buffer& x, Buffer& y, const RopeParams& p) override {
        const uint32_t total = p.tokens * p.n_heads * (p.head_dim >> 1);
        if (total == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        k_rope<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<float*>(y.native_handle()),
            p.tokens, p.n_heads, p.head_dim, p.pos_offset, p.theta, p.neox_style ? 1u : 0u, p.rope_dim,
            p.rope_proportional ? 1u : 0u);
        return check_launch();
    }

    struct ProfRec { int tag; cudaEvent_t s; cudaEvent_t e; };
    struct ScopedEv {
        CudaDevice& d;
        uint32_t idx;
        bool active;
        ScopedEv(CudaDevice& dev, int tag, bool want) : d(dev), idx(0u), active(false) {
            if (!dev.prof_ops_ || !want || dev.capturing_graph_) return;
            if (dev.prof_recs_.empty()) {
                dev.prof_recs_.resize(kMaxProfRecs);
                for (auto& r : dev.prof_recs_) {
                    cudaEventCreate(&r.s);
                    cudaEventCreate(&r.e);
                }
            }
            if (dev.prof_count_ >= kMaxProfRecs) return;
            idx = dev.prof_count_++;
            dev.prof_recs_[idx].tag = tag;
            cudaEventRecord(dev.prof_recs_[idx].s, dev.stream_->handle());
            active = true;
        }
        ~ScopedEv() {
            if (active) cudaEventRecord(d.prof_recs_[idx].e, d.stream_->handle());
        }
    };

    void prof_flush() {
        if (!prof_ops_ || prof_count_ == 0u) return;
        cudaStreamSynchronize(stream_->handle());
        double ms[8]{};
        uint32_t cnt[8]{};
        for (uint32_t i = 0u; i < prof_count_; ++i) {
            float dt = 0.0f;
            cudaEventElapsedTime(&dt, prof_recs_[i].s, prof_recs_[i].e);
            const int t = prof_recs_[i].tag;
            if (t >= 0 && t < 8) { ms[t] += dt; cnt[t]++; }
        }
        prof_count_ = 0u;
        ++prof_tokens_;
        if (prof_tokens_ <= 4u || (prof_tokens_ % 16u) == 0u) {
            double tot = 0.0;
            for (int i = 0; i < 8; ++i) tot += ms[i];
            std::fprintf(stderr,
                "[cuda-ops tok=%u] sum=%.3fms (%.1f tok/s) | hc=%.3f(%u) q8=%.3f(%u) q5=%.3f(%u) f32=%.3f(%u) moe=%.3f(%u) lm=%.3f(%u) gdn=%.3f(%u) attn=%.3f(%u)\n",
                prof_tokens_, tot, tot > 0.0 ? 1000.0 / tot : 0.0,
                ms[0], cnt[0], ms[1], cnt[1], ms[2], cnt[2], ms[3], cnt[3],
                ms[4], cnt[4], ms[5], cnt[5], ms[6], cnt[6], ms[7], cnt[7]);
        }
    }

    Status op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p) override {
        if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        const int prof_tag = (p.N >= 100000u) ? 5
                           : (p.b_dtype == DType::F32) ? 3
                           : (p.b_dtype == DType::Q5_K) ? 2
                           : 1;
        struct FlushOnExit {
            CudaDevice* d;
            bool do_flush;
            ~FlushOnExit() { if (do_flush) d->prof_flush(); }
        } flush_guard{this, prof_ops_ && p.N >= 100000u && p.M == prof_m_ && !capturing_graph_};
        ScopedEv ev_guard(*this, prof_tag, p.M == prof_m_);
        if (p.b_dtype == DType::F32) {
            if (cublas_ && p.trans_b && p.M >= 16u && !capturing_graph_) {
                const float alpha_v = p.alpha;
                const float beta_v  = p.beta;
                const cublasStatus_t cb = cublasGemmEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(p.N), static_cast<int>(p.M), static_cast<int>(p.K),
                    &alpha_v,
                    b.native_handle(), CUDA_R_32F, static_cast<int>(p.K),
                    a.native_handle(), CUDA_R_32F, static_cast<int>(p.K),
                    &beta_v,
                    c.native_handle(), CUDA_R_32F, static_cast<int>(p.N),
                    has_int8_mma_ ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (cb == CUBLAS_STATUS_SUCCESS) return Status::ok();
            }
            if (p.trans_b && p.M == 1u && p.N <= 512u && (p.K & 3u) == 0u) {
                k_gemv_f32_tb_1row<8u><<<p.N, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(a.native_handle()),
                    static_cast<const float*>(b.native_handle()),
                    static_cast<float*>(c.native_handle()),
                    p.N, p.K, p.alpha, p.beta);
                return check_launch();
            }
            if (p.trans_b && p.M >= 2u && p.M <= 12u && (p.K & 3u) == 0u) {
                const uint32_t gx = p.N;
                auto launch_f32_mb = [&]<uint32_t MB>() {
                    k_gemv_f32_tb_mb<MB, 8u><<<gx, 256u, 0, stream_->handle()>>>(
                        static_cast<const float*>(a.native_handle()),
                        static_cast<const float*>(b.native_handle()),
                        static_cast<float*>(c.native_handle()),
                        p.N, p.K, p.alpha, p.beta);
                };
                switch (p.M) {
                    case 2u:  launch_f32_mb.template operator()<2u>(); break;
                    case 3u:  launch_f32_mb.template operator()<3u>(); break;
                    case 4u:  launch_f32_mb.template operator()<4u>(); break;
                    case 5u:  launch_f32_mb.template operator()<5u>(); break;
                    case 6u:  launch_f32_mb.template operator()<6u>(); break;
                    case 7u:  launch_f32_mb.template operator()<7u>(); break;
                    case 8u:  launch_f32_mb.template operator()<8u>(); break;
                    case 9u:  launch_f32_mb.template operator()<9u>(); break;
                    case 10u: launch_f32_mb.template operator()<10u>(); break;
                    case 11u: launch_f32_mb.template operator()<11u>(); break;
                    case 12u: launch_f32_mb.template operator()<12u>(); break;
                    default: break;
                }
                return check_launch();
            }
            if (p.trans_b && p.M < 8u && (p.K & 3u) == 0u) {
                dim3 grd((p.N + 3u) / 4u, p.M);
                k_gemv_f32_tb<<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(a.native_handle()),
                    static_cast<const float*>(b.native_handle()),
                    static_cast<float*>(c.native_handle()),
                    p.M, p.N, p.K, p.alpha, p.beta);
                return check_launch();
            }
            if (p.trans_b && p.M >= 8u && (p.K & 31u) == 0u) {
                const uint32_t gx = (p.N + 31u) / 32u;
                const uint32_t gy = (p.M + 31u) / 32u;
                uint32_t sk = 1u;
                if (p.beta == 0.0f && (gx * gy) < 42u && p.K >= 1024u) {
                    const uint32_t max_sk = std::min<uint32_t>(8u, p.K >> 8);
                    sk = std::min<uint32_t>(max_sk, (64u + gx * gy - 1u) / (gx * gy));
                    if (sk > 1u) {
                        cudaMemsetAsync(c.native_handle(), 0,
                                        static_cast<std::size_t>(p.M) * p.N * sizeof(float),
                                        stream_->handle());
                    }
                }
                dim3 grd(gx, gy, sk);
                k_gemm_f32_tb_tiled<<<grd, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(a.native_handle()),
                    static_cast<const float*>(b.native_handle()),
                    static_cast<float*>(c.native_handle()),
                    p.M, p.N, p.K, p.alpha, p.beta);
                return check_launch();
            }
            if (p.trans_b && p.M < 16u && (p.K & 3u) == 0u) {
                dim3 grd((p.N + 3u) / 4u, p.M);
                k_gemv_f32_tb<<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(a.native_handle()),
                    static_cast<const float*>(b.native_handle()),
                    static_cast<float*>(c.native_handle()),
                    p.M, p.N, p.K, p.alpha, p.beta);
                return check_launch();
            }
            dim3 blk(16, 16);
            dim3 grd((p.N + 15u) / 16u, (p.M + 15u) / 16u);
            k_gemm_f32<<<grd, blk, 0, stream_->handle()>>>(
                static_cast<const float*>(a.native_handle()),
                static_cast<const float*>(b.native_handle()),
                static_cast<float*>(c.native_handle()),
                p.M, p.N, p.K, p.trans_b ? 1u : 0u, p.alpha, p.beta);
            return check_launch();
        }
        // Native Compact Planar+Swizzled Blackwell NVFP4 path (36 B / 64 elems):
        //   - M >= 16: ZERO weight conversion! Passes qs & swizzled sf directly to cuBLASLt FP4 TC!
        //   - M = 1..15: Blackwell sm_120a cvt.rn.f16x2.e2m1x2 coalesced GEMV!
        if (p.b_dtype == DType::NVFP4 && p.trans_b && (p.K & 63u) == 0u) {
            const auto& cb = static_cast<const CudaBuffer&>(b);
            const auto& pm = cb.nvfp4_meta();
            if (pm.active && pm.N == p.N && pm.K == p.K) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
                static const bool disable_nvfp4_planar_lt = []() {
                    const char* v = std::getenv("SI_DISABLE_NVFP4_GEMM");
                    return v && v[0] == '1';
                }();
                if (!disable_nvfp4_planar_lt && cublaslt_ && has_fp4_tc_ &&
                    p.M >= 13u && p.N >= 16u) {
                    const uint32_t M_pad = (p.M + 15u) & ~15u;
                    const uint32_t N_pad = pm.N_pad;
                    const bool can_write_direct = (N_pad == p.N) && (p.beta == 0.0f) &&
                                                  (c.size_bytes() >= static_cast<std::size_t>(M_pad) * p.N * sizeof(float));
                    const bool need_pad = !can_write_direct && (M_pad != p.M || N_pad != p.N);
                    const std::size_t a_fp4_b = (static_cast<std::size_t>(M_pad) * p.K) >> 1u;
                    const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, p.K);
                    const std::size_t c_pad_b = need_pad ? (static_cast<std::size_t>(M_pad) * N_pad * sizeof(float)) : 0u;
                    constexpr std::size_t kWsBytes = 8ull * 1024ull * 1024ull;
                    const uint64_t key = (static_cast<uint64_t>(M_pad) << 40) |
                                         (static_cast<uint64_t>(N_pad) << 20) |
                                         static_cast<uint64_t>(p.K);
                    if (!capturing_graph_) {
                        const std::size_t alloc_a_b  = std::max<std::size_t>(a_fp4_b, (16u * 33280u) >> 1u);
                        const std::size_t alloc_sf_b = std::max<std::size_t>(a_sf_b, si::gpu::nvfp4_sf_bytes(16u, 33280u));
                        if (!nvfp4_a_ || nvfp4_a_->size_bytes() < a_fp4_b) {
                            if (nvfp4_a_) invalidate_decode_graph();
                            auto x = allocate(alloc_a_b, MemDomain::DeviceLocal);
                            if (x) nvfp4_a_ = std::move(*x);
                        }
                        if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < a_sf_b) {
                            if (nvfp4_a_sf_) invalidate_decode_graph();
                            auto x = allocate(alloc_sf_b, MemDomain::DeviceLocal);
                            if (x) nvfp4_a_sf_ = std::move(*x);
                        }
                        if (!cublaslt_ws_) {
                            auto x = allocate(kWsBytes, MemDomain::DeviceLocal);
                            if (x) cublaslt_ws_ = std::move(*x);
                        }
                        if (need_pad && (!nvfp4_c_pad_ || nvfp4_c_pad_->size_bytes() < c_pad_b)) {
                            if (nvfp4_c_pad_) invalidate_decode_graph();
                            auto x = allocate(c_pad_b, MemDomain::DeviceLocal);
                            if (x) nvfp4_c_pad_ = std::move(*x);
                        }
                    }
                    const bool lt_ready = nvfp4_a_ && nvfp4_a_->size_bytes() >= a_fp4_b &&
                                          nvfp4_a_sf_ && nvfp4_a_sf_->size_bytes() >= a_sf_b &&
                                          cublaslt_ws_ &&
                                          (!need_pad || (nvfp4_c_pad_ && nvfp4_c_pad_->size_bytes() >= c_pad_b)) &&
                                          (!capturing_graph_ || nvfp4_plan_cache_.find(key) != nvfp4_plan_cache_.end());
                    if (lt_ready) {
                        const uint32_t k_sf_pad = ((p.K >> 4u) + 3u) & ~3u;
                        dim3 qgrd((k_sf_pad + 255u) / 256u, p.M);
                        si::gpu::k_f32_to_nvfp4_swizzled_2d<<<qgrd, 256u, 0, stream_->handle()>>>(
                            static_cast<const float*>(a.native_handle()),
                            static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                            static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), p.M, M_pad, p.K);

                        void* c_dst_tune = need_pad ? nvfp4_c_pad_->native_handle() : c.native_handle();
                        const bool tune_ok = (need_pad || p.beta == 0.0f);
                        if (Nvfp4Plan* plan_ptr = get_or_create_nvfp4_plan(
                                M_pad, N_pad, p.K, false,
                                cb.native_handle(), cb.nvfp4_sf_raw(),
                                nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                                c_dst_tune, kWsBytes, tune_ok)) {
                            Nvfp4Plan& plan = *plan_ptr;
                            const void* a_sc_ptr = cb.nvfp4_sf_raw();
                            const void* b_sc_ptr = nvfp4_a_sf_->native_handle();
                            if (plan.a_sf_ptr != a_sc_ptr) {
                                (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr));
                                plan.a_sf_ptr = a_sc_ptr;
                            }
                            if (plan.b_sf_ptr != b_sc_ptr) {
                                (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof(b_sc_ptr));
                                plan.b_sf_ptr = b_sc_ptr;
                            }
                            const float alpha_v = p.alpha * pm.scale2;
                            const float beta_v  = need_pad ? 0.0f : p.beta;
                            void* c_dst = need_pad ? nvfp4_c_pad_->native_handle() : c.native_handle();
                            if (cublasLtMatmul(cublaslt_, plan.desc, &alpha_v,
                                               cb.native_handle(), plan.layA,
                                               nvfp4_a_->native_handle(), plan.layB,
                                               &beta_v,
                                               c_dst, plan.layC, c_dst, plan.layC,
                                               &plan.algo, cublaslt_ws_->native_handle(), kWsBytes,
                                               stream_->handle()) == CUBLAS_STATUS_SUCCESS) {
                                if (need_pad) {
                                    const std::size_t out_n = static_cast<std::size_t>(p.M) * p.N;
                                    si::gpu::k_copy_unpad_f32<<<static_cast<uint32_t>((out_n + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                                        static_cast<const float*>(c_dst),
                                        static_cast<float*>(c.native_handle()),
                                        p.M, p.N, N_pad, p.beta);
                                }
                                return check_launch();
                            }
                        }
                    }
                }
#endif
                const float alpha_s2 = p.alpha * pm.scale2;
                const auto* a_ptr = static_cast<const float*>(a.native_handle());
                auto* c_ptr = static_cast<float*>(c.native_handle());
                if (p.M == 1u) {
                    if (p.N <= 512u) {
                        si::gpu::k_gemv_nvfp4_planar_m1_1r<<<p.N, 128u, 0, stream_->handle()>>>(
                            a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.N, p.K, alpha_s2, p.beta);
                    } else {
                        si::gpu::k_gemv_nvfp4_planar_m1_2r<<<(p.N + 7u) / 8u, 128u, 0, stream_->handle()>>>(
                            a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.N, p.K, alpha_s2, p.beta);
                    }
                    return check_launch();
                }
                if (p.M >= 2u && p.M <= 16u) {
                    const uint32_t gx = (p.N + 7u) / 8u;
                    auto launch_mb = [&]<uint32_t MB>() {
                        si::gpu::k_gemv_nvfp4_planar_mb<MB><<<gx, 128u, 0, stream_->handle()>>>(
                            a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.N, p.K, alpha_s2, p.beta);
                    };
                    switch (p.M) {
                        case 2u:  launch_mb.template operator()<2u>(); break;
                        case 3u:  launch_mb.template operator()<3u>(); break;
                        case 4u:  launch_mb.template operator()<4u>(); break;
                        case 5u:  launch_mb.template operator()<5u>(); break;
                        case 6u:  launch_mb.template operator()<6u>(); break;
                        case 7u:  launch_mb.template operator()<7u>(); break;
                        case 8u:  launch_mb.template operator()<8u>(); break;
                        case 9u:  launch_mb.template operator()<9u>(); break;
                        case 10u: launch_mb.template operator()<10u>(); break;
                        case 11u: launch_mb.template operator()<11u>(); break;
                        case 12u: launch_mb.template operator()<12u>(); break;
                        case 13u: launch_mb.template operator()<13u>(); break;
                        case 14u: launch_mb.template operator()<14u>(); break;
                        case 15u: launch_mb.template operator()<15u>(); break;
                        case 16u: launch_mb.template operator()<16u>(); break;
                        default: break;
                    }
                    return check_launch();
                }
                si::gpu::k_gemv_nvfp4_planar_multi_m<<<dim3((p.N + 3u) / 4u, p.M), 128u, 0, stream_->handle()>>>(
                    a_ptr, cb.nvfp4_qs_ptr(), cb.nvfp4_sf_ptr(), c_ptr, p.M, p.N, p.K, alpha_s2, p.beta);
                return check_launch();
            }
        }

        // Native CUDA MXFP8 GEMM: Blackwell/SM80+ FP16 Tensor Core BM=64,BN=64 (M >= 16) + fast vectorized GEMV (M < 16)
        if (p.trans_b && p.b_dtype == DType::MXFP8 && (p.K & 31u) == 0u && p.ldc == 0u && p.c_col_offset == 0u) {
            const auto* a_ptr = static_cast<const float*>(a.native_handle());
            const auto* b_ptr = static_cast<const uint8_t*>(b.native_handle());
            auto* c_ptr       = static_cast<float*>(c.native_handle());
            if (has_tensor_cores_ && has_int8_mma_ && p.M >= 16u && (p.K & 63u) == 0u) {
                const dim3 grd((p.N + 63u) / 64u, (p.M + 63u) / 64u);
                si::gpu::k_gemm_mxfp8_f16_tc<<<grd, 256u, 0, stream_->handle()>>>(
                    a_ptr, b_ptr, c_ptr, p.M, p.N, p.K, p.alpha, p.beta);
                return check_launch();
            }
            const dim3 grd((p.N + 3u) / 4u, p.M);
            si::gpu::k_gemv_mxfp8_cuda<<<grd, 128u, 0, stream_->handle()>>>(
                a_ptr, b_ptr, c_ptr, p.M, p.N, p.K, p.alpha, p.beta);
            return check_launch();
        }

        // Direct zero-weight-copy cuBLAS Tensor Core BF16 / F16 GEMM (M >= 8):
        // Converts ONLY A (M*K*2 B) and passes B directly to cublasGemmEx with ZERO weight copy,
        // ZERO 96 MiB cap (handles Gemma 4 12B/31B 118-220 MiB FFNs & 2 GB lm_head!), and exact precision!
        // Gate on M >= 32 or (M >= 16 && N >= 1024) so tiny BF16 projections (e.g. DFlash2 sel_hidden_proj M=15,N=256)
        // stay on zero-overhead k_gemm_bf16 without triggering cuBLAS BF16 kernel lazy-load & ~200 MiB VRAM workspace!
        if (cublas_ && has_tensor_cores_ && p.trans_b && !capturing_graph_ &&
            (p.M >= 32u || (p.M >= 16u && p.N >= 1024u)) &&
            (p.b_dtype == DType::BF16 || p.b_dtype == DType::F16)) {
            const bool is_bf16 = (p.b_dtype == DType::BF16);
            // Native BF16 Tensor Cores require SM80+ (Ampere/Ada/Hopper/Blackwell).
            if (!is_bf16 || has_int8_mma_) {
                const std::size_t a_16_bytes = static_cast<std::size_t>(p.M) * p.K * sizeof(uint16_t);
                if (!cublas_a_f16_ || cublas_a_f16_->size_bytes() < a_16_bytes) {
                    auto ab = allocate(a_16_bytes, MemDomain::DeviceLocal);
                    if (ab) cublas_a_f16_ = std::move(*ab);
                }
                if (cublas_a_f16_) {
                    const std::size_t a_elems = static_cast<std::size_t>(p.M) * p.K;
                    const uint32_t a_grd = static_cast<uint32_t>(((a_elems + 3u) / 4u + 255u) / 256u);
                    if (is_bf16) {
                        si::gpu::k_f32_to_bf16<<<a_grd, 256u, 0, stream_->handle()>>>(
                            static_cast<const float*>(a.native_handle()),
                            static_cast<uint16_t*>(cublas_a_f16_->native_handle()), a_elems);
                    } else {
                        si::gpu::k_f32_to_f16<<<a_grd, 256u, 0, stream_->handle()>>>(
                            static_cast<const float*>(a.native_handle()),
                            static_cast<half*>(cublas_a_f16_->native_handle()), a_elems);
                    }
                    const float alpha_v = p.alpha;
                    const float beta_v  = p.beta;
                    const cudaDataType_t dt16 = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
                    const cublasStatus_t cb = cublasGemmEx(
                        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                        static_cast<int>(p.N), static_cast<int>(p.M), static_cast<int>(p.K),
                        &alpha_v,
                        b.native_handle(), dt16, static_cast<int>(p.K),
                        cublas_a_f16_->native_handle(), dt16, static_cast<int>(p.K),
                        &beta_v,
                        c.native_handle(), CUDA_R_32F, static_cast<int>(p.N),
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (cb == CUBLAS_STATUS_SUCCESS) return check_launch();
                }
            }
        }

        // Blackwell sm_120+ Native NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) cublasLtMatmul path!
        // Runs at ~350-450 TFLOPs with 4x smaller scratch VRAM than FP16 (12 MiB vs 48 MiB),
        // pads M & N to multiples of 16 so ALL M>=64 & N>=256 (including hc_down_inject N=260!)
        // fly on Blackwell FP4 Tensor Cores, and caches cublasLtMatmulAlgo_t per shape!
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        static const bool disable_nvfp4_gemm = []() {
            const char* v = std::getenv("SI_DISABLE_NVFP4_GEMM");
            return v && v[0] == '1';
        }();
        if (!disable_nvfp4_gemm && cublaslt_ && has_fp4_tc_ && p.trans_b && !capturing_graph_ &&
            si::gpu::can_dequant_to_nvfp4(p.b_dtype) &&
            (p.M >= 64u || (p.M >= 32u && (p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT))) &&
            p.N >= 256u && (p.K & 63u) == 0u) {
            const uint32_t M_pad = (p.M + 15u) & ~15u;
            const uint32_t N_pad = (p.N + 15u) & ~15u;
            const bool can_write_direct = (N_pad == p.N) && (p.beta == 0.0f) &&
                                          (c.size_bytes() >= static_cast<std::size_t>(M_pad) * p.N * sizeof(float));
            const bool need_pad  = !can_write_direct && (M_pad != p.M || N_pad != p.N);
            const std::size_t a_fp4_b = (static_cast<std::size_t>(M_pad) * p.K) >> 1u;
            const std::size_t b_fp4_b = (static_cast<std::size_t>(N_pad) * p.K) >> 1u;
            const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, p.K);
            const std::size_t b_sf_b  = si::gpu::nvfp4_sf_bytes(N_pad, p.K);
            constexpr std::size_t kWsBytes = 8ull * 1024ull * 1024ull;
            if (!nvfp4_a_ || nvfp4_a_->size_bytes() < a_fp4_b) {
                auto x = allocate(a_fp4_b, MemDomain::DeviceLocal);
                if (x) nvfp4_a_ = std::move(*x);
            }
            if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < a_sf_b) {
                auto x = allocate(a_sf_b, MemDomain::DeviceLocal);
                if (x) nvfp4_a_sf_ = std::move(*x);
            }
            if (!nvfp4_b_ || nvfp4_b_->size_bytes() < b_fp4_b) {
                auto x = allocate(b_fp4_b, MemDomain::DeviceLocal);
                if (x) nvfp4_b_ = std::move(*x);
            }
            if (!nvfp4_b_sf_ || nvfp4_b_sf_->size_bytes() < b_sf_b) {
                auto x = allocate(b_sf_b, MemDomain::DeviceLocal);
                if (x) nvfp4_b_sf_ = std::move(*x);
            }
            if (!cublaslt_ws_) {
                auto x = allocate(kWsBytes, MemDomain::DeviceLocal);
                if (x) cublaslt_ws_ = std::move(*x);
            }
            if (need_pad) {
                const std::size_t c_pad_b = static_cast<std::size_t>(M_pad) * N_pad * sizeof(float);
                if (!nvfp4_c_pad_ || nvfp4_c_pad_->size_bytes() < c_pad_b) {
                    auto x = allocate(c_pad_b, MemDomain::DeviceLocal);
                    if (x) nvfp4_c_pad_ = std::move(*x);
                }
            }
            if (nvfp4_a_ && nvfp4_a_sf_ && nvfp4_b_ && nvfp4_b_sf_ && cublaslt_ws_ &&
                (!need_pad || nvfp4_c_pad_) &&
                si::gpu::launch_dequant_to_nvfp4(
                    p.b_dtype, stream_->handle(),
                    static_cast<const uint8_t*>(b.native_handle()),
                    static_cast<uint8_t*>(nvfp4_b_->native_handle()),
                    static_cast<uint8_t*>(nvfp4_b_sf_->native_handle()), p.N, N_pad, p.K, p.nvfp4_uniform_d > 0.0f)) {
                const std::size_t a_blks = si::gpu::nvfp4_sf_bytes(M_pad, p.K);
                si::gpu::k_f32_to_nvfp4_swizzled<<<static_cast<uint32_t>((a_blks + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(a.native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), p.M, M_pad, p.K);

                void* c_dst_tune = need_pad ? nvfp4_c_pad_->native_handle() : c.native_handle();
                const bool tune_ok = (need_pad || p.beta == 0.0f);
                Nvfp4Plan* plan_ptr = get_or_create_nvfp4_plan(
                    M_pad, N_pad, p.K, false,
                    nvfp4_b_->native_handle(), nvfp4_b_sf_->native_handle(),
                    nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                    c_dst_tune, kWsBytes, tune_ok);
                bool ok_lt = false;
                if (plan_ptr != nullptr) {
                    Nvfp4Plan& plan = *plan_ptr;
                    const void* a_sc_ptr = nvfp4_b_sf_->native_handle();
                    const void* b_sc_ptr = nvfp4_a_sf_->native_handle();
                    if (plan.a_sf_ptr != a_sc_ptr) {
                        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr));
                        plan.a_sf_ptr = a_sc_ptr;
                    }
                    if (plan.b_sf_ptr != b_sc_ptr) {
                        (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof(b_sc_ptr));
                        plan.b_sf_ptr = b_sc_ptr;
                    }
                    const float alpha_v = (p.b_dtype == DType::NVFP4 && p.nvfp4_uniform_d > 0.0f)
                                              ? (p.alpha * p.nvfp4_uniform_d) : p.alpha;
                    const float beta_v  = need_pad ? 0.0f : p.beta;
                    void* c_dst = need_pad ? nvfp4_c_pad_->native_handle() : c.native_handle();
                    if (cublasLtMatmul(cublaslt_, plan.desc, &alpha_v,
                                       nvfp4_b_->native_handle(), plan.layA,
                                       nvfp4_a_->native_handle(), plan.layB,
                                       &beta_v,
                                       c_dst, plan.layC, c_dst, plan.layC,
                                       &plan.algo, cublaslt_ws_->native_handle(), kWsBytes,
                                       stream_->handle()) == CUBLAS_STATUS_SUCCESS) {
                        if (need_pad) {
                            const std::size_t out_n = static_cast<std::size_t>(p.M) * p.N;
                            si::gpu::k_copy_unpad_f32<<<static_cast<uint32_t>((out_n + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                                static_cast<const float*>(c_dst),
                                static_cast<float*>(c.native_handle()),
                                p.M, p.N, N_pad, p.beta);
                        }
                        ok_lt = true;
                    }
                }
                if (ok_lt) return check_launch();
            }
        }
#endif

        // Ultra-fast cuBLAS Tensor Core FP16 path for quantized/low-precision prefill GEMMs (M >= 32):
        // Dequantizes B into a small reusable FP16 scratch buffer (~800 GB/s) and runs cuBLAS sm_120
        // pipelined Tensor Core GEMM (~95+ TFLOPs, 6-8x faster than non-pipelined custom WMMA!).
        if (cublas_ && has_tensor_cores_ && p.trans_b && p.M >= 32u && !capturing_graph_) {
            const std::size_t a_f16_bytes = static_cast<std::size_t>(p.M) * p.K * sizeof(half);
            const std::size_t b_f16_bytes = static_cast<std::size_t>(p.N) * p.K * sizeof(half);
            constexpr std::size_t kMaxCublasDeqBytes = 96ull * 1024ull * 1024ull;
            const bool direct_f16 = (p.b_dtype == DType::F16);
            if (direct_f16 || b_f16_bytes <= kMaxCublasDeqBytes) {
                if (!cublas_a_f16_ || cublas_a_f16_->size_bytes() < a_f16_bytes) {
                    auto ab = allocate(a_f16_bytes, MemDomain::DeviceLocal);
                    if (ab) cublas_a_f16_ = std::move(*ab);
                }
                bool b_ready = direct_f16;
                const void* b_f16_ptr = direct_f16 ? b.native_handle() : nullptr;
                if (!direct_f16 && cublas_a_f16_) {
                    if (!cublas_b_f16_ || cublas_b_f16_->size_bytes() < b_f16_bytes) {
                        auto bb = allocate(b_f16_bytes, MemDomain::DeviceLocal);
                        if (bb) cublas_b_f16_ = std::move(*bb);
                    }
                    if (cublas_b_f16_) {
                        auto* b_dst = static_cast<half*>(cublas_b_f16_->native_handle());
                        b_ready = si::gpu::launch_dequant_to_f16(
                            p.b_dtype, stream_->handle(),
                            static_cast<const uint8_t*>(b.native_handle()), b_dst, p.N, p.K);
                        b_f16_ptr = b_dst;
                    }
                }
                if (b_ready && cublas_a_f16_ && b_f16_ptr) {
                    const std::size_t a_elems = static_cast<std::size_t>(p.M) * p.K;
                    const uint32_t a_grd = static_cast<uint32_t>(((a_elems + 3u) / 4u + 255u) / 256u);
                    si::gpu::k_f32_to_f16<<<a_grd, 256u, 0, stream_->handle()>>>(
                        static_cast<const float*>(a.native_handle()),
                        static_cast<half*>(cublas_a_f16_->native_handle()), a_elems);
                    const float alpha_v = p.alpha;
                    const float beta_v  = p.beta;
                    const cublasStatus_t cb = cublasGemmEx(
                        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                        static_cast<int>(p.N), static_cast<int>(p.M), static_cast<int>(p.K),
                        &alpha_v,
                        b_f16_ptr, CUDA_R_16F, static_cast<int>(p.K),
                        cublas_a_f16_->native_handle(), CUDA_R_16F, static_cast<int>(p.K),
                        &beta_v,
                        c.native_handle(), CUDA_R_32F, static_cast<int>(p.N),
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (cb == CUBLAS_STATUS_SUCCESS) return check_launch();
                }
            }
        }

        const auto mma = has_tensor_cores_ ? si::gpu::GpuMmaKind::CudaWmma : si::gpu::GpuMmaKind::None;
        const bool want_q8_int8_mma = (p.b_dtype == DType::Q8_0 && has_int8_mma_ && p.M >= 13u && (p.K & 63u) == 0u);
        RadGgmlQ8_1* q8_ptr = nullptr;
        if ((p.M < 16u || want_q8_int8_mma) && (p.K & 31u) == 0u) {
            const std::size_t q8_bytes = static_cast<std::size_t>(p.M) * (p.K >> 5) * sizeof(RadGgmlQ8_1);
            const std::size_t q8_alloc = (p.M <= 12u)
                ? std::max<std::size_t>(q8_bytes, static_cast<std::size_t>(12u) * (p.K >> 5) * sizeof(RadGgmlQ8_1))
                : q8_bytes;
            if (!q8_act_ || q8_act_->size_bytes() < q8_bytes) {
                auto qb = allocate(q8_alloc, MemDomain::DeviceLocal);
                if (qb) q8_act_ = std::move(*qb);
            }
            if (q8_act_) q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
        }
        if (!si::gpu::launch_ggml_gemm(p.b_dtype, stream_->handle(), mma,
                                       static_cast<const float*>(a.native_handle()),
                                       static_cast<const uint8_t*>(b.native_handle()),
                                       static_cast<float*>(c.native_handle()),
                                       p.M, p.N, p.K, p.alpha, p.beta, q8_ptr, has_int8_mma_)) {
            return Status::unimplemented(std::string("cuda op_gemm unsupported b_dtype: ") + dtype_name(p.b_dtype));
        }
        return check_launch();
    }

    Status op_gemm_multi(Stream&, const Buffer& a,
                         const GemmMultiOut* outs, uint32_t count,
                         uint32_t M, uint32_t K) override {
        if (!outs || count < 2u || M == 0u || K == 0u || (K & 31u) != 0u) {
            return Status::unimplemented("cuda op_gemm_multi unsupported shape");
        }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        // Prefill / batch (M >= 16) planar NVFP4 multi-output GEMM: quantizes A ONCE -> fires cuBLASLt FP4 TC for all outputs!
        static const bool disable_nvfp4_multi_lt = []() {
            const char* v = std::getenv("SI_DISABLE_NVFP4_GEMM");
            return v && v[0] == '1';
        }();
        ScopedEv ev_multi_guard(*this, 1, M == prof_m_);
        if (!disable_nvfp4_multi_lt && M >= 16u && cublaslt_ && has_fp4_tc_ &&
            outs[0].b_dtype == DType::NVFP4 && (K & 63u) == 0u) {
            bool all_ok = true;
            uint32_t max_n_pad = 0u;
            const uint32_t M_pad = (M + 15u) & ~15u;
            for (uint32_t i = 0u; i < count; ++i) {
                if (!outs[i].b || !outs[i].c || outs[i].b_dtype != DType::NVFP4 ||
                    outs[i].N < 16u || outs[i].c_col_offset != 0u ||
                    (outs[i].c_row_stride != 0u && outs[i].c_row_stride != outs[i].N)) {
                    all_ok = false; break;
                }
                const auto& cb = static_cast<const CudaBuffer&>(*outs[i].b);
                const auto& pm = cb.nvfp4_meta();
                if (!pm.active || pm.N != outs[i].N || pm.K != K) { all_ok = false; break; }
                if (capturing_graph_) {
                    const uint64_t key = (static_cast<uint64_t>(M_pad) << 40) |
                                         (static_cast<uint64_t>(pm.N_pad) << 20) |
                                         static_cast<uint64_t>(K);
                    if (nvfp4_plan_cache_.find(key) == nvfp4_plan_cache_.end()) { all_ok = false; break; }
                }
                max_n_pad = std::max(max_n_pad, pm.N_pad);
            }
            if (all_ok) {
                cudaSetDevice(dev_id_);
                const std::size_t a_fp4_b = (static_cast<std::size_t>(M_pad) * K) >> 1u;
                const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, K);
                constexpr std::size_t kWsBytes = 8ull * 1024ull * 1024ull;
                bool any_pad = false;
                for (uint32_t i = 0u; i < count; ++i) {
                    const auto& pm = static_cast<const CudaBuffer&>(*outs[i].b).nvfp4_meta();
                    const bool can_dir = (pm.N_pad == outs[i].N) && (outs[i].beta == 0.0f) &&
                                         (outs[i].c->size_bytes() >= static_cast<std::size_t>(M_pad) * outs[i].N * sizeof(float));
                    if (!can_dir && (M_pad != M || pm.N_pad != outs[i].N)) any_pad = true;
                }
                const std::size_t c_pad_b = any_pad ? (static_cast<std::size_t>(M_pad) * max_n_pad * sizeof(float)) : 0u;
                if (!capturing_graph_) {
                    const std::size_t alloc_a_b  = std::max<std::size_t>(a_fp4_b, (16u * 33280u) >> 1u);
                    const std::size_t alloc_sf_b = std::max<std::size_t>(a_sf_b, si::gpu::nvfp4_sf_bytes(16u, 33280u));
                    if (!nvfp4_a_ || nvfp4_a_->size_bytes() < a_fp4_b) {
                        if (nvfp4_a_) invalidate_decode_graph();
                        auto x = allocate(alloc_a_b, MemDomain::DeviceLocal);
                        if (x) nvfp4_a_ = std::move(*x);
                    }
                    if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < a_sf_b) {
                        if (nvfp4_a_sf_) invalidate_decode_graph();
                        auto x = allocate(alloc_sf_b, MemDomain::DeviceLocal);
                        if (x) nvfp4_a_sf_ = std::move(*x);
                    }
                    if (!cublaslt_ws_) {
                        auto x = allocate(kWsBytes, MemDomain::DeviceLocal);
                        if (x) cublaslt_ws_ = std::move(*x);
                    }
                    if (any_pad && (!nvfp4_c_pad_ || nvfp4_c_pad_->size_bytes() < c_pad_b)) {
                        if (nvfp4_c_pad_) invalidate_decode_graph();
                        auto x = allocate(c_pad_b, MemDomain::DeviceLocal);
                        if (x) nvfp4_c_pad_ = std::move(*x);
                    }
                }
                const bool multi_lt_ready = nvfp4_a_ && nvfp4_a_->size_bytes() >= a_fp4_b &&
                                            nvfp4_a_sf_ && nvfp4_a_sf_->size_bytes() >= a_sf_b &&
                                            cublaslt_ws_ &&
                                            (!any_pad || (nvfp4_c_pad_ && nvfp4_c_pad_->size_bytes() >= c_pad_b));
                if (multi_lt_ready) {
                    const uint32_t k_sf_pad = ((K >> 4u) + 3u) & ~3u;
                    dim3 qgrd((k_sf_pad + 255u) / 256u, M);
                    si::gpu::k_f32_to_nvfp4_swizzled_2d<<<qgrd, 256u, 0, stream_->handle()>>>(
                        static_cast<const float*>(a.native_handle()),
                        static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                        static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K);

                    bool all_lt_ok = true;
                    for (uint32_t i = 0u; i < count; ++i) {
                        const auto& cb = static_cast<const CudaBuffer&>(*outs[i].b);
                        const auto& pm = cb.nvfp4_meta();
                        const uint32_t N_pad = pm.N_pad;
                        const bool can_dir = (N_pad == outs[i].N) && (outs[i].beta == 0.0f) &&
                                             (outs[i].c->size_bytes() >= static_cast<std::size_t>(M_pad) * outs[i].N * sizeof(float));
                        const bool need_pad = !can_dir && (M_pad != M || N_pad != outs[i].N);
                        void* c_dst_tune = need_pad ? nvfp4_c_pad_->native_handle() : outs[i].c->native_handle();
                        const bool tune_ok = (need_pad || outs[i].beta == 0.0f);
                        Nvfp4Plan* plan_ptr = get_or_create_nvfp4_plan(
                            M_pad, N_pad, K, false,
                            cb.native_handle(), cb.nvfp4_sf_raw(),
                            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
                            c_dst_tune, kWsBytes, tune_ok);
                        if (!plan_ptr) { all_lt_ok = false; break; }
                        Nvfp4Plan& plan = *plan_ptr;
                        const void* a_sc_ptr = cb.nvfp4_sf_raw();
                        const void* b_sc_ptr = nvfp4_a_sf_->native_handle();
                        if (plan.a_sf_ptr != a_sc_ptr) {
                            (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr));
                            plan.a_sf_ptr = a_sc_ptr;
                        }
                        if (plan.b_sf_ptr != b_sc_ptr) {
                            (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof(b_sc_ptr));
                            plan.b_sf_ptr = b_sc_ptr;
                        }
                        const float alpha_v = outs[i].alpha * pm.scale2;
                        const float beta_v  = need_pad ? 0.0f : outs[i].beta;
                        void* c_dst = need_pad ? nvfp4_c_pad_->native_handle() : outs[i].c->native_handle();
                        if (cublasLtMatmul(cublaslt_, plan.desc, &alpha_v,
                                           cb.native_handle(), plan.layA,
                                           nvfp4_a_->native_handle(), plan.layB,
                                           &beta_v,
                                           c_dst, plan.layC, c_dst, plan.layC,
                                           &plan.algo, cublaslt_ws_->native_handle(), kWsBytes,
                                           stream_->handle()) != CUBLAS_STATUS_SUCCESS) {
                            all_lt_ok = false; break;
                        }
                        if (need_pad) {
                            const std::size_t out_n = static_cast<std::size_t>(M) * outs[i].N;
                            si::gpu::k_copy_unpad_f32<<<static_cast<uint32_t>((out_n + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                                static_cast<const float*>(c_dst),
                                static_cast<float*>(outs[i].c->native_handle()),
                                M, outs[i].N, N_pad, outs[i].beta);
                        }
                    }
                    if (all_lt_ok) return check_launch();
                }
            }
        }
#endif
        if (M > 12u) {
            return Status::unimplemented("cuda op_gemm_multi unsupported M > 12");
        }
        if (outs[0].b_dtype == DType::NVFP4 && count <= si::gpu::Nvfp4MultiDesc::kMaxOut && (K & 63u) == 0u) {
            si::gpu::Nvfp4MultiDesc desc{};
            desc.count = count;
            desc.prefix[0] = 0u;
            bool all_ok = true;
            for (uint32_t i = 0u; i < count; ++i) {
                if (!outs[i].b || !outs[i].c || outs[i].b_dtype != DType::NVFP4 ||
                    outs[i].N == 0u || (outs[i].N & 1u) != 0u) {
                    all_ok = false; break;
                }
                const auto& cb = static_cast<const CudaBuffer&>(*outs[i].b);
                const auto& pm = cb.nvfp4_meta();
                if (!pm.active || pm.N != outs[i].N || pm.K != K) { all_ok = false; break; }
                desc.Qs[i]        = cb.nvfp4_qs_ptr();
                desc.Sf[i]        = cb.nvfp4_sf_ptr();
                desc.C[i]         = static_cast<float*>(outs[i].c->native_handle());
                desc.prefix[i+1u] = desc.prefix[i] + outs[i].N;
                desc.c_col_off[i] = outs[i].c_col_offset;
                desc.c_stride[i]  = (outs[i].c_row_stride > 0u) ? outs[i].c_row_stride : outs[i].N;
                desc.alpha_s2[i]  = outs[i].alpha * pm.scale2;
                desc.beta[i]      = outs[i].beta;
            }
            if (all_ok) {
                cudaSetDevice(dev_id_);
                const uint32_t total_N = desc.prefix[count];
                const uint32_t gx = (total_N + 7u) / 8u;
                const auto* a_ptr = static_cast<const float*>(a.native_handle());
                auto launch_m = [&]<uint32_t MB>() {
                    si::gpu::k_gemv_nvfp4_planar_multi_out<MB><<<gx, 128u, 0, stream_->handle()>>>(a_ptr, desc, K);
                };
                switch (M) {
                    case 1u:  launch_m.template operator()<1u>(); break;
                    case 2u:  launch_m.template operator()<2u>(); break;
                    case 3u:  launch_m.template operator()<3u>(); break;
                    case 4u:  launch_m.template operator()<4u>(); break;
                    case 5u:  launch_m.template operator()<5u>(); break;
                    case 6u:  launch_m.template operator()<6u>(); break;
                    case 7u:  launch_m.template operator()<7u>(); break;
                    case 8u:  launch_m.template operator()<8u>(); break;
                    case 9u:  launch_m.template operator()<9u>(); break;
                    case 10u: launch_m.template operator()<10u>(); break;
                    case 11u: launch_m.template operator()<11u>(); break;
                    case 12u: launch_m.template operator()<12u>(); break;
                    default: break;
                }
                return check_launch();
            }
            return Status::unimplemented("cuda op_gemm_multi NVFP4 requires planar weights with even N");
        }
        if (count > si::gpu::Q8MultiDesc::kMaxOut) {
            return Status::unimplemented("cuda op_gemm_multi unsupported count");
        }
        si::gpu::Q8MultiDesc desc{};
        desc.count = count;
        desc.prefix[0] = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!outs[i].b || !outs[i].c || outs[i].b_dtype != DType::Q8_0 || outs[i].N == 0u) {
                return Status::unimplemented("cuda op_gemm_multi requires non-empty Q8_0 outputs");
            }
            desc.B[i]         = static_cast<const uint8_t*>(outs[i].b->native_handle());
            desc.C[i]         = static_cast<float*>(outs[i].c->native_handle());
            desc.prefix[i+1u] = desc.prefix[i] + outs[i].N;
            desc.c_col_off[i] = outs[i].c_col_offset;
            desc.c_stride[i]  = (outs[i].c_row_stride > 0u) ? outs[i].c_row_stride : outs[i].N;
            desc.alpha[i]     = outs[i].alpha;
            desc.beta[i]      = outs[i].beta;
        }
        cudaSetDevice(dev_id_);
        const std::size_t q8_bytes = static_cast<std::size_t>(M) * (K >> 5) * sizeof(RadGgmlQ8_1);
        const std::size_t q8_alloc = std::max<std::size_t>(
            q8_bytes, static_cast<std::size_t>(12u) * (K >> 5) * sizeof(RadGgmlQ8_1));
        if (!q8_act_ || q8_act_->size_bytes() < q8_bytes) {
            auto qb = allocate(q8_alloc, MemDomain::DeviceLocal);
            if (!qb) return qb.status();
            q8_act_ = std::move(*qb);
        }
        if (!si::gpu::launch_ggml_q8_0_multi(stream_->handle(),
                                             static_cast<const float*>(a.native_handle()),
                                             desc, M, K,
                                             static_cast<RadGgmlQ8_1*>(q8_act_->native_handle()))) {
            return Status::unimplemented("cuda op_gemm_multi launch failed");
        }
        return check_launch();
    }

    Status op_silu_mul_gemm(Stream&, const Buffer& gate, const Buffer& up,
                            const Buffer& w_down, Buffer& out,
                            uint32_t M, uint32_t N, uint32_t K,
                            DType down_dt, float alpha, bool gelu) override {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        static const bool disable_nvfp4_lt = []() {
            const char* v = std::getenv("SI_DISABLE_NVFP4_GEMM");
            return v && v[0] == '1';
        }();
        if (disable_nvfp4_lt || down_dt != DType::NVFP4 || !cublaslt_ || !has_fp4_tc_ ||
            M < 13u || N < 16u || (K & 63u) != 0u) {
            return Status::unimplemented("cuda op_silu_mul_gemm unsupported");
        }
        const auto& cb = static_cast<const CudaBuffer&>(w_down);
        const auto& pm = cb.nvfp4_meta();
        if (!pm.active || pm.N != N || pm.K != K) {
            return Status::unimplemented("cuda op_silu_mul_gemm requires planar NVFP4");
        }
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 1, M == prof_m_);
        const uint32_t M_pad = (M + 15u) & ~15u;
        const uint32_t N_pad = pm.N_pad;
        const bool can_write_direct = (N_pad == N) &&
                                      (out.size_bytes() >= static_cast<std::size_t>(M_pad) * N * sizeof(float));
        const bool need_pad = !can_write_direct && (M_pad != M || N_pad != N);
        const std::size_t a_fp4_b = (static_cast<std::size_t>(M_pad) * K) >> 1u;
        const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, K);
        const std::size_t c_pad_b = need_pad ? (static_cast<std::size_t>(M_pad) * N_pad * sizeof(float)) : 0u;
        constexpr std::size_t kWsBytes = 8ull * 1024ull * 1024ull;
        if (!capturing_graph_) {
            const std::size_t alloc_a_b  = std::max<std::size_t>(a_fp4_b, (16u * 33280u) >> 1u);
            const std::size_t alloc_sf_b = std::max<std::size_t>(a_sf_b, si::gpu::nvfp4_sf_bytes(16u, 33280u));
            if (!nvfp4_a_ || nvfp4_a_->size_bytes() < a_fp4_b) {
                if (nvfp4_a_) invalidate_decode_graph();
                auto x = allocate(alloc_a_b, MemDomain::DeviceLocal);
                if (x) nvfp4_a_ = std::move(*x);
            }
            if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < a_sf_b) {
                if (nvfp4_a_sf_) invalidate_decode_graph();
                auto x = allocate(alloc_sf_b, MemDomain::DeviceLocal);
                if (x) nvfp4_a_sf_ = std::move(*x);
            }
            if (!cublaslt_ws_) {
                auto x = allocate(kWsBytes, MemDomain::DeviceLocal);
                if (x) cublaslt_ws_ = std::move(*x);
            }
            if (need_pad && (!nvfp4_c_pad_ || nvfp4_c_pad_->size_bytes() < c_pad_b)) {
                if (nvfp4_c_pad_) invalidate_decode_graph();
                auto x = allocate(c_pad_b, MemDomain::DeviceLocal);
                if (x) nvfp4_c_pad_ = std::move(*x);
            }
        }
        if (!nvfp4_a_ || nvfp4_a_->size_bytes() < a_fp4_b ||
            !nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < a_sf_b ||
            !cublaslt_ws_ || (need_pad && (!nvfp4_c_pad_ || nvfp4_c_pad_->size_bytes() < c_pad_b))) {
            return Status::unimplemented("cuda op_silu_mul_gemm scratch unavailable");
        }
        const uint32_t k_sf_pad = ((K >> 4u) + 3u) & ~3u;
        dim3 qgrd((k_sf_pad + 255u) / 256u, M);
        si::gpu::k_silu_mul_to_nvfp4_swizzled_2d<<<qgrd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(gate.native_handle()),
            static_cast<const float*>(up.native_handle()),
            static_cast<uint8_t*>(nvfp4_a_->native_handle()),
            static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()),
            M, M_pad, K, gelu ? 1u : 0u);
        void* c_dst_tune = need_pad ? nvfp4_c_pad_->native_handle() : out.native_handle();
        Nvfp4Plan* plan_ptr = get_or_create_nvfp4_plan(
            M_pad, N_pad, K, false,
            cb.native_handle(), cb.nvfp4_sf_raw(),
            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
            c_dst_tune, kWsBytes, true);
        if (!plan_ptr) return Status::unimplemented("cuda op_silu_mul_gemm plan creation failed");
        Nvfp4Plan& plan = *plan_ptr;
        const void* a_sc_ptr = cb.nvfp4_sf_raw();
        const void* b_sc_ptr = nvfp4_a_sf_->native_handle();
        if (plan.a_sf_ptr != a_sc_ptr) {
            (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr));
            plan.a_sf_ptr = a_sc_ptr;
        }
        if (plan.b_sf_ptr != b_sc_ptr) {
            (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof(b_sc_ptr));
            plan.b_sf_ptr = b_sc_ptr;
        }
        const float alpha_v = alpha * pm.scale2;
        const float beta_v  = 0.0f;
        void* c_dst = need_pad ? nvfp4_c_pad_->native_handle() : out.native_handle();
        if (cublasLtMatmul(cublaslt_, plan.desc, &alpha_v,
                           cb.native_handle(), plan.layA,
                           nvfp4_a_->native_handle(), plan.layB,
                           &beta_v,
                           c_dst, plan.layC, c_dst, plan.layC,
                           &plan.algo, cublaslt_ws_->native_handle(), kWsBytes,
                           stream_->handle()) != CUBLAS_STATUS_SUCCESS) {
            return Status::device_error("cuda op_silu_mul_gemm cublasLtMatmul failed");
        }
        if (need_pad) {
            const std::size_t out_n = static_cast<std::size_t>(M) * N;
            si::gpu::k_copy_unpad_f32<<<static_cast<uint32_t>((out_n + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(c_dst), static_cast<float*>(out.native_handle()),
                M, N, N_pad, 0.0f);
        }
        return check_launch();
#else
        (void)gate; (void)up; (void)w_down; (void)out;
        (void)M; (void)N; (void)K; (void)down_dt; (void)alpha; (void)gelu;
        return Status::unimplemented("cuda op_silu_mul_gemm requires CUDA 12.8+");
#endif
    }

    Status op_fused_gate_up_silu(Stream&, const Buffer& x,
                                 const Buffer& w_gate, const Buffer& w_up, Buffer& act,
                                 uint32_t M, uint32_t FF, uint32_t H,
                                 DType gate_dt, DType up_dt, bool gelu) override {
        if (gate_dt != DType::NVFP4 || up_dt != DType::NVFP4 ||
            M == 0u || M > 8u || FF == 0u || H == 0u || (H & 63u) != 0u) {
            return Status::unimplemented("cuda op_fused_gate_up_silu unsupported shape/dtype");
        }
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 1, M == prof_m_);
        const auto& cbg = static_cast<const CudaBuffer&>(w_gate);
        const auto& cbu = static_cast<const CudaBuffer&>(w_up);
        const auto& pmg = cbg.nvfp4_meta();
        const auto& pmu = cbu.nvfp4_meta();
        if (pmg.active && pmu.active && pmg.N == FF && pmg.K == H && pmu.N == FF && pmu.K == H) {
            const uint32_t gx = (FF + 3u) / 4u;
            const auto* x_ptr = static_cast<const float*>(x.native_handle());
            auto* act_ptr = static_cast<float*>(act.native_handle());
            const uint32_t gf = gelu ? 1u : 0u;
            auto launch_gu = [&]<uint32_t MB>() {
                si::gpu::k_fused_gate_up_silu_nvfp4_planar<MB><<<gx, 128u, 0, stream_->handle()>>>(
                    x_ptr, cbg.nvfp4_qs_ptr(), cbg.nvfp4_sf_ptr(), pmg.scale2,
                    cbu.nvfp4_qs_ptr(), cbu.nvfp4_sf_ptr(), pmu.scale2,
                    act_ptr, FF, H, gf);
            };
            switch (M) {
                case 1u: launch_gu.template operator()<1u>(); break;
                case 2u: launch_gu.template operator()<2u>(); break;
                case 3u: launch_gu.template operator()<3u>(); break;
                case 4u: launch_gu.template operator()<4u>(); break;
                case 5u: launch_gu.template operator()<5u>(); break;
                case 6u: launch_gu.template operator()<6u>(); break;
                case 7u: launch_gu.template operator()<7u>(); break;
                case 8u: launch_gu.template operator()<8u>(); break;
                default: break;
            }
            return check_launch();
        }
        if (M == 1u && !pmg.active && !pmu.active) {
            si::gpu::k_fused_gate_up_silu_nvfp4_m1<<<(FF + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()),
                static_cast<const uint8_t*>(w_gate.native_handle()),
                static_cast<const uint8_t*>(w_up.native_handle()),
                static_cast<float*>(act.native_handle()),
                FF, H, gelu ? 1u : 0u);
            return check_launch();
        }
        return Status::unimplemented("cuda op_fused_gate_up_silu unsupported layout");
    }

    Status op_fused_qkv(Stream& s, const Buffer& x,
                        const Buffer& wq, const Buffer& wk, const Buffer& wv,
                        Buffer& q, Buffer& k, Buffer& v,
                        uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                        DType q_dt, DType k_dt, DType v_dt) override {
        if (q_dt != DType::NVFP4 || k_dt != DType::NVFP4 || v_dt != DType::NVFP4 ||
            M == 0u || M > 12u || (H & 63u) != 0u || (Q_dim & 1u) != 0u || (KV_dim & 1u) != 0u) {
            return Status::unimplemented("cuda op_fused_qkv unsupported shape/dtype");
        }
        const auto& cbq = static_cast<const CudaBuffer&>(wq);
        if (cbq.nvfp4_meta().active) {
            const GemmMultiOut outs[3] = {
                {&wq, &q, Q_dim, 0u, Q_dim, q_dt, 1.0f, 0.0f},
                {&wk, &k, KV_dim, 0u, KV_dim, k_dt, 1.0f, 0.0f},
                {&wv, &v, KV_dim, 0u, KV_dim, v_dt, 1.0f, 0.0f},
            };
            return op_gemm_multi(s, x, outs, 3u, M, H);
        }
        if (M == 1u) {
            cudaSetDevice(dev_id_);
            ScopedEv ev_guard(*this, 1, true);
            si::gpu::k_fused_qkv_nvfp4_m1<<<(Q_dim + 2u * KV_dim + 7u) / 8u, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()),
                static_cast<const uint8_t*>(wq.native_handle()),
                static_cast<const uint8_t*>(wk.native_handle()),
                static_cast<const uint8_t*>(wv.native_handle()),
                static_cast<float*>(q.native_handle()),
                static_cast<float*>(k.native_handle()),
                static_cast<float*>(v.native_handle()),
                Q_dim, KV_dim, H);
            return check_launch();
        }
        return Status::unimplemented("cuda op_fused_qkv unsupported layout");
    }

    Status op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                        Buffer& out, const EmbeddingParams& p) override {
        if (p.tokens == 0 || p.hidden_dim == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        if (!si::gpu::launch_ggml_embedding(p.weight_dtype, stream_->handle(),
                                            static_cast<const uint8_t*>(table.native_handle()),
                                            static_cast<const int32_t*>(token_ids.native_handle()),
                                            static_cast<float*>(out.native_handle()),
                                            p.tokens, p.hidden_dim, p.vocab_size, p.scale)) {
            return Status::unimplemented(std::string("cuda op_embedding unsupported dtype: ") + dtype_name(p.weight_dtype));
        }
        return check_launch();
    }

    Status op_qk_norm_rope(Stream&, Buffer& q, Buffer& k,
                           const Buffer* q_norm_w, const Buffer* k_norm_w,
                           const QkNormRopeParams& p) override {
        if (p.tokens == 0 || p.head_dim == 0 || (p.n_q_heads + p.n_kv_heads) == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        const uint32_t flags = (p.neox_style ? 1u : 0u) | (p.add_one ? 2u : 0u) |
                               (q_norm_w ? 4u : 0u) | (k_norm_w ? 8u : 0u) |
                               (p.weightless_qk_norm ? 16u : 0u) | (p.skip_rope ? 32u : 0u) |
                               (p.rope_proportional ? 128u : 0u);
        dim3 grd(p.tokens, p.n_q_heads + p.n_kv_heads);
        si::gpu::k_qk_norm_rope<<<grd, 64u, 0, stream_->handle()>>>(
            static_cast<float*>(q.native_handle()),
            static_cast<float*>(k.native_handle()),
            q_norm_w ? static_cast<const float*>(q_norm_w->native_handle()) : nullptr,
            k_norm_w ? static_cast<const float*>(k_norm_w->native_handle()) : nullptr,
            p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset, p.theta, p.eps, flags,
            p.rope_dim, capturing_graph_ ? d_pos_ : nullptr);
        return check_launch();
    }

    Status op_qk_norm_rope_kv_store(Stream&, Buffer& q,
                                    const Buffer& k_src, const Buffer& v_src,
                                    const Buffer* q_norm_w, const Buffer* k_norm_w,
                                    Buffer& k_dst, Buffer& v_dst,
                                    const QkNormRopeParams& p, KVDType kv_dtype) override {
        const uint32_t dt = static_cast<uint32_t>(kv_dtype);
        if (p.tokens == 0u || p.head_dim == 0u || p.head_dim > 512u || (p.head_dim & 1u) != 0u ||
            (dt != 0u && dt != 1u && dt != 2u && dt != 5u)) {
            return Status::unimplemented("cuda op_qk_norm_rope_kv_store: unsupported kv_dtype/head_dim");
        }
        cudaSetDevice(dev_id_);
        const uint32_t flags = (p.neox_style ? 1u : 0u) | (p.add_one ? 2u : 0u) |
                               (q_norm_w ? 4u : 0u) | (k_norm_w ? 8u : 0u) |
                               (p.weightless_qk_norm ? 16u : 0u) | (p.skip_rope ? 32u : 0u) |
                               (p.v_norm ? 64u : 0u) | (p.rope_proportional ? 128u : 0u);
        dim3 grd(p.tokens, p.n_q_heads + 2u * p.n_kv_heads);
        si::gpu::k_qk_norm_rope_kv_store<<<grd, 64u, 0, stream_->handle()>>>(
            static_cast<float*>(q.native_handle()),
            static_cast<const float*>(k_src.native_handle()),
            static_cast<const float*>(v_src.native_handle()),
            q_norm_w ? static_cast<const float*>(q_norm_w->native_handle()) : nullptr,
            k_norm_w ? static_cast<const float*>(k_norm_w->native_handle()) : nullptr,
            static_cast<uint32_t*>(k_dst.native_handle()),
            static_cast<uint32_t*>(v_dst.native_handle()),
            p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset, p.theta, p.eps, flags,
            p.rope_dim, dt, capturing_graph_ ? d_pos_ : nullptr);
        return check_launch();
    }

    Status op_kv_store(Stream&, const Buffer& k_src, const Buffer& v_src,
                       Buffer& k_dst, Buffer& v_dst, const KvStoreParams& p) override {
        if (p.seq_q == 0 || p.n_kv_heads == 0 || p.head_dim == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        dim3 grd(p.seq_q * p.n_kv_heads, 2u);
        si::gpu::k_kv_store<<<grd, 64u, 0, stream_->handle()>>>(
            static_cast<const float*>(k_src.native_handle()),
            static_cast<const float*>(v_src.native_handle()),
            static_cast<uint32_t*>(k_dst.native_handle()),
            static_cast<uint32_t*>(v_dst.native_handle()),
            p.seq_q, p.n_kv_heads, p.head_dim, p.dst_pos_offset, static_cast<uint32_t>(p.kv_dtype),
            capturing_graph_ ? d_pos_ : nullptr);
        return check_launch();
    }

    Status op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                        Buffer& out, const AttentionParams& p) override {
        if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
            return Status::ok();
        }
        const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
        const uint32_t kv_dt = static_cast<uint32_t>(p.kv_dtype);
        cudaSetDevice(dev_id_);
        ScopedEv ev_guard(*this, 7, p.seq_q == prof_m_);

        if (p.seq_q >= 1u && p.seq_q <= 16u) {
            // Split-K Multi-Q INT8 Tensor Core FlashDecoding for seq_q=8..16 (e.g., DFlash2 M=16 verify):
            // reads K/V ONCE per q_per_blk (8x less KV bandwidth than k_attention_splitk_gqa) + 450 TFLOPS INT8 TC!
            static const bool disable_nvfp4_fa2_sk = []() {
                const char* v = std::getenv("SI_DISABLE_NVFP4_FA2_I8");
                return v && v[0] == '1';
            }();
            static const bool disable_splitk_fa2_i8 = []() {
                const char* v = std::getenv("SI_DISABLE_SPLITK_FA2_I8");
                return v && v[0] == '1';
            }();
            if (!capturing_graph_ && !disable_splitk_fa2_i8 &&
                has_tensor_cores_ && has_int8_mma_ &&
                p.seq_q >= 8u && p.seq_q <= 16u &&
                (kv_dt == 2u || (kv_dt == 5u && !disable_nvfp4_fa2_sk)) &&
                (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u) &&
                (p.n_heads % p.n_kv_heads == 0u)) {
                const uint32_t gqa = p.n_heads / p.n_kv_heads;
                const uint32_t g_pack = (gqa >= 16u && (gqa % 16u == 0u)) ? 16u
                                      : (gqa >= 8u && (gqa % 8u == 0u)) ? 8u
                                      : (gqa >= 4u && (gqa % 4u == 0u)) ? 4u : 1u;
                const uint32_t q_per_blk = 128u / g_pack;
                const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa / g_pack);
                const uint32_t q_blks = (p.seq_q + q_per_blk - 1u) / q_per_blk;
                const uint32_t h_blks = p.n_kv_heads * g_grps;
                const uint32_t base_blks = q_blks * h_blks;
                const uint32_t max_kv_all = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + p.seq_q) : p.seq_kv;
                const uint32_t q0_max = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
                const uint32_t min_kv_all = (p.sliding_window > 0u && q0_max > p.sliding_window)
                                                ? (q0_max - p.sliding_window) : 0u;
                const uint32_t eff_span = (max_kv_all > min_kv_all) ? (max_kv_all - min_kv_all) : 0u;
                if (eff_span >= 128u) {
                const uint32_t n_tiles_kv = (eff_span + 31u) >> 5u;
                const uint32_t target_splits = std::min<uint32_t>(
                    32u, std::max<uint32_t>(1u, (84u + base_blks - 1u) / base_blks));
                const uint32_t num_splits = std::min<uint32_t>(target_splits, std::max<uint32_t>(1u, n_tiles_kv));
                if (num_splits > 1u) {
                    const std::size_t need_po = static_cast<std::size_t>(p.seq_q) * p.n_heads * num_splits * p.head_dim * sizeof(float);
                    const std::size_t need_ml = static_cast<std::size_t>(p.seq_q) * p.n_heads * num_splits * 2u * sizeof(float);
                    const std::size_t alloc_po = std::max<std::size_t>(need_po, static_cast<std::size_t>(p.seq_q) * p.n_heads * target_splits * p.head_dim * sizeof(float));
                    const std::size_t alloc_ml = std::max<std::size_t>(need_ml, static_cast<std::size_t>(p.seq_q) * p.n_heads * target_splits * 2u * sizeof(float));
                    if (!fa2_splitk_po_ || fa2_splitk_po_->size_bytes() < need_po) {
                        auto bo = allocate(alloc_po, MemDomain::DeviceLocal);
                        if (!bo) return bo.status();
                        fa2_splitk_po_ = std::move(*bo);
                    }
                    if (!fa2_splitk_ml_ || fa2_splitk_ml_->size_bytes() < need_ml) {
                        auto bm = allocate(alloc_ml, MemDomain::DeviceLocal);
                        if (!bm) return bm.status();
                        fa2_splitk_ml_ = std::move(*bm);
                    }
                }
                dim3 grd(q_blks, h_blks, num_splits);
                auto launch_sk = [&]<uint32_t HD_V, uint32_t GP, uint32_t DT_V, bool SK>() {
                    constexpr std::size_t kDynSmem = (128u + 32u) * (HD_V + 16u) + HD_V * 9u * sizeof(uint32_t);
                    static bool s_attr_set = false;
                    if constexpr (kDynSmem > 49152u) {
                        if (!s_attr_set) {
                            cudaFuncSetAttribute(si::gpu::k_attention_prefill_fa2_i8_tc<HD_V, GP, DT_V, SK>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 static_cast<int>(kDynSmem));
                            s_attr_set = true;
                        }
                    }
                    si::gpu::k_attention_prefill_fa2_i8_tc<HD_V, GP, DT_V, SK><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                        static_cast<const float*>(q.native_handle()),
                        static_cast<const uint32_t*>(k.native_handle()),
                        static_cast<const uint32_t*>(v.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                        p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap,
                        num_splits,
                        SK ? static_cast<float*>(fa2_splitk_po_->native_handle()) : nullptr,
                        SK ? static_cast<float*>(fa2_splitk_ml_->native_handle()) : nullptr);
                };
                auto dispatch_sk = [&]<uint32_t HD_V, uint32_t GP, uint32_t DT_V>() {
                    if (num_splits > 1u) launch_sk.template operator()<HD_V, GP, DT_V, true>();
                    else                 launch_sk.template operator()<HD_V, GP, DT_V, false>();
                };
                auto dispatch_dt = [&]<uint32_t HD_V, uint32_t GP>() {
                    if (kv_dt == 5u) dispatch_sk.template operator()<HD_V, GP, 5u>();
                    else             dispatch_sk.template operator()<HD_V, GP, 2u>();
                };
                auto dispatch_gp = [&]<uint32_t HD_V>() {
                    if      (g_pack == 16u) dispatch_dt.template operator()<HD_V, 16u>();
                    else if (g_pack == 8u)  dispatch_dt.template operator()<HD_V, 8u>();
                    else if (g_pack == 4u)  dispatch_dt.template operator()<HD_V, 4u>();
                    else                    dispatch_dt.template operator()<HD_V, 1u>();
                };
                if      (p.head_dim == 256u) dispatch_gp.template operator()<256u>();
                else if (p.head_dim == 128u) dispatch_gp.template operator()<128u>();
                else                         dispatch_gp.template operator()<64u>();
                Status st = check_launch();
                if (!st) return st;
                if (num_splits > 1u) {
                    const uint32_t red_blk = (p.head_dim <= 256u) ? p.head_dim : 256u;
                    dim3 red_grd(p.n_heads, p.seq_q);
                    si::gpu::k_attention_reduce<<<red_grd, red_blk, 0, stream_->handle()>>>(
                        static_cast<const float*>(fa2_splitk_po_->native_handle()),
                        static_cast<const float*>(fa2_splitk_ml_->native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.n_heads, p.head_dim, num_splits, kv_dt);
                    return check_launch();
                }
                return Status::ok();
                }
            }

            // Pre-warm split-K scratch for seq_q=1..16 (12*16 = 16*12 = 192 splits) so multi-slot graphs never reallocate!
            const uint32_t kMaxSplits = (p.seq_q == 1u) ? 64u : ((p.seq_q <= 12u) ? 16u : 12u);
            const uint32_t split_q = (p.seq_q == 1u) ? 1u : p.seq_q;
            const std::size_t max_po_bytes = static_cast<std::size_t>(split_q) * p.n_heads * kMaxSplits * p.head_dim * sizeof(float);
            const std::size_t max_ml_bytes = static_cast<std::size_t>(split_q) * p.n_heads * kMaxSplits * 2u * sizeof(float);
            const std::size_t alloc_po_b = std::max<std::size_t>(max_po_bytes, static_cast<std::size_t>(12u * 16u) * p.n_heads * p.head_dim * sizeof(float));
            const std::size_t alloc_ml_b = std::max<std::size_t>(max_ml_bytes, static_cast<std::size_t>(12u * 16u) * p.n_heads * 2u * sizeof(float));
            if (!splitk_po_ || splitk_po_->size_bytes() < max_po_bytes) {
                auto bo = allocate(alloc_po_b, MemDomain::DeviceLocal);
                if (!bo) return bo.status();
                splitk_po_ = std::move(*bo);
            }
            if (!splitk_ml_ || splitk_ml_->size_bytes() < max_ml_bytes) {
                auto bm = allocate(alloc_ml_b, MemDomain::DeviceLocal);
                if (!bm) return bm.status();
                splitk_ml_ = std::move(*bm);
            }

            const uint32_t max_kv = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
            const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window)
                                        ? (max_kv - p.sliding_window) : 0u;
            const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
            const uint32_t gqa = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 0u;
            const bool use_gqa_fast = (p.seq_q == 1u || p.causal) &&
                (gqa >= 1u && gqa <= 16u && (p.n_heads % p.n_kv_heads == 0u)) &&
                (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u) &&
                (kv_dt == 0u || kv_dt == 1u || kv_dt == 2u || kv_dt == 5u);

            if (use_gqa_fast) {
                // Saturate all SMs without excessive empty splits in CUDA Graphs (sliding window <= 2048 -> 32 splits max!)
                const uint32_t eff_heads = p.n_kv_heads * p.seq_q;
                const uint32_t cap_splits = (p.seq_q == 1u && p.sliding_window > 0u && p.sliding_window <= 2048u)
                    ? 32u : kMaxSplits;
                const uint32_t target_splits = std::min<uint32_t>(
                    cap_splits, std::max<uint32_t>(p.seq_q == 1u ? 16u : 8u, (96u + eff_heads - 1u) / eff_heads));
                const uint32_t eff_span = span + (p.seq_q > 1u ? (p.seq_q - 1u) : 0u);
                const uint32_t num_splits = capturing_graph_
                    ? target_splits
                    : std::min<uint32_t>(target_splits, std::max<uint32_t>(1u, (eff_span + 31u) / 32u));
                dim3 grd(p.n_kv_heads, num_splits, p.seq_q);
                auto launch_gqa = [&]<uint32_t HD_V, uint32_t DT_V>() {
                    si::gpu::k_attention_splitk_gqa<HD_V, DT_V><<<grd, 256u, 0, stream_->handle()>>>(
                        static_cast<const float*>(q.native_handle()),
                        static_cast<const uint32_t*>(k.native_handle()),
                        static_cast<const uint32_t*>(v.native_handle()),
                        static_cast<float*>(splitk_po_->native_handle()),
                        static_cast<float*>(splitk_ml_->native_handle()),
                        min_kv, max_kv, p.n_heads, p.n_kv_heads, num_splits,
                        scale, p.logit_softcap, p.sliding_window,
                        capturing_graph_ ? d_pos_ : nullptr);
                };
                auto dispatch_dt = [&]<uint32_t HD_V>() {
                    if      (kv_dt == 2u) launch_gqa.template operator()<HD_V, 2u>();
                    else if (kv_dt == 5u) launch_gqa.template operator()<HD_V, 5u>();
                    else if (kv_dt == 1u) launch_gqa.template operator()<HD_V, 1u>();
                    else                  launch_gqa.template operator()<HD_V, 0u>();
                };
                if      (p.head_dim == 512u) dispatch_dt.template operator()<512u>();
                else if (p.head_dim == 256u) dispatch_dt.template operator()<256u>();
                else if (p.head_dim == 128u) dispatch_dt.template operator()<128u>();
                else                         dispatch_dt.template operator()<64u>();
                Status st = check_launch();
                if (!st) return st;
                const uint32_t red_blk = (p.head_dim <= 256u) ? p.head_dim : 256u;
                dim3 red_grd(p.n_heads, p.seq_q);
                si::gpu::k_attention_reduce<<<red_grd, red_blk, 0, stream_->handle()>>>(
                    static_cast<const float*>(splitk_po_->native_handle()),
                    static_cast<const float*>(splitk_ml_->native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.n_heads, p.head_dim, num_splits, kv_dt);
                return check_launch();
            }

            if (p.seq_q == 1u && (capturing_graph_ || span >= 64u)) {
                const uint32_t num_splits = capturing_graph_ ? 16u : std::min<uint32_t>(32u, (span + 31u) / 32u);
                dim3 grd(p.n_heads, num_splits);
                si::gpu::k_attention_splitk<<<grd, 64u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(splitk_po_->native_handle()),
                    static_cast<float*>(splitk_ml_->native_handle()),
                    min_kv, max_kv, p.n_heads, p.n_kv_heads, p.head_dim, num_splits,
                    scale, p.logit_softcap, kv_dt, p.sliding_window,
                    capturing_graph_ ? d_pos_ : nullptr);
                Status st = check_launch();
                if (!st) return st;
                si::gpu::k_attention_reduce<<<p.n_heads, 64u, 0, stream_->handle()>>>(
                    static_cast<const float*>(splitk_po_->native_handle()),
                    static_cast<const float*>(splitk_ml_->native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.n_heads, p.head_dim, num_splits, kv_dt);
                return check_launch();
            }
        }

        if (has_tensor_cores_ && p.seq_q >= 8u && p.head_dim == 512u &&
            (kv_dt == 0u || kv_dt == 1u || kv_dt == 2u || kv_dt == 5u) &&
            p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads == 0u)) {
            const uint32_t gqa = p.n_heads / p.n_kv_heads;
            const uint32_t g_pack = (gqa >= 8u && (gqa % 8u == 0u)) ? 8u
                                  : (gqa >= 4u && (gqa % 4u == 0u)) ? 4u : 1u;
            const uint32_t q_per_blk = 32u / g_pack;
            const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa / g_pack);
            dim3 grd((p.seq_q + q_per_blk - 1u) / q_per_blk, p.n_kv_heads * g_grps);
            constexpr std::size_t kDynSmem512 = 2u * 32u * (512u + 8u) * sizeof(half);
            auto launch_512 = [&]<uint32_t GP>() {
                static bool s_cfg = false;
                if (!s_cfg) {
                    (void)cudaFuncSetAttribute(si::gpu::k_attention_prefill_wmma_gqa<512u, GP>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(kDynSmem512));
                    s_cfg = true;
                }
                si::gpu::k_attention_prefill_wmma_gqa<512u, GP><<<grd, 256u, kDynSmem512, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            };
            if      (g_pack == 8u) launch_512.template operator()<8u>();
            else if (g_pack == 4u) launch_512.template operator()<4u>();
            else                   launch_512.template operator()<1u>();
            return check_launch();
        }

        if (has_tensor_cores_ && p.seq_q >= 8u &&
            (kv_dt == 0u || kv_dt == 1u || kv_dt == 2u || kv_dt == 5u) &&
            (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u)) {
            const uint32_t gqa = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 0u;
            // Native INT8 Tensor Core FA2 for I8 and NVFP4 KV caches (450 TFLOPS s8/u8 MMA, 4x faster than FP16-FP32-acc on RTX 5080!):
            static const bool disable_nvfp4_fa2_i8 = []() {
                const char* v = std::getenv("SI_DISABLE_NVFP4_FA2_I8");
                return v && v[0] == '1';
            }();
            if (has_int8_mma_ && (kv_dt == 2u || (kv_dt == 5u && !disable_nvfp4_fa2_i8)) &&
                p.seq_q >= 32u && (p.n_heads % p.n_kv_heads == 0u)) {
                const uint32_t g_pack = (gqa >= 16u && (gqa % 16u == 0u)) ? 16u
                                      : (gqa >= 8u && (gqa % 8u == 0u)) ? 8u
                                      : (gqa >= 4u && (gqa % 4u == 0u)) ? 4u : 1u;
                const uint32_t q_per_blk = 128u / g_pack;
                const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa / g_pack);
                dim3 grd((p.seq_q + q_per_blk - 1u) / q_per_blk, p.n_kv_heads * g_grps);
                auto launch_i8 = [&]<uint32_t HD_V, uint32_t GP, uint32_t DT_V>() {
                    constexpr std::size_t kDynSmem = (128u + 32u) * (HD_V + 16u) + HD_V * 9u * sizeof(uint32_t);
                    static bool s_attr_set = false;
                    if constexpr (kDynSmem > 49152u) {
                        if (!s_attr_set) {
                            cudaFuncSetAttribute(si::gpu::k_attention_prefill_fa2_i8_tc<HD_V, GP, DT_V>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 static_cast<int>(kDynSmem));
                            s_attr_set = true;
                        }
                    }
                    si::gpu::k_attention_prefill_fa2_i8_tc<HD_V, GP, DT_V><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                        static_cast<const float*>(q.native_handle()),
                        static_cast<const uint32_t*>(k.native_handle()),
                        static_cast<const uint32_t*>(v.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                        p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap);
                };
                auto dispatch_dt = [&]<uint32_t HD_V, uint32_t GP>() {
                    if (kv_dt == 5u) launch_i8.template operator()<HD_V, GP, 5u>();
                    else             launch_i8.template operator()<HD_V, GP, 2u>();
                };
                auto dispatch_gp = [&]<uint32_t HD_V>() {
                    if      (g_pack == 16u) dispatch_dt.template operator()<HD_V, 16u>();
                    else if (g_pack == 8u)  dispatch_dt.template operator()<HD_V, 8u>();
                    else if (g_pack == 4u)  dispatch_dt.template operator()<HD_V, 4u>();
                    else                    dispatch_dt.template operator()<HD_V, 1u>();
                };
                if      (p.head_dim == 256u) dispatch_gp.template operator()<256u>();
                else if (p.head_dim == 128u) dispatch_gp.template operator()<128u>();
                else                         dispatch_gp.template operator()<64u>();
                return check_launch();
            }
            const bool use_br128 = (p.seq_q >= 64u) && (p.n_heads % p.n_kv_heads == 0u);
            if (use_br128) {
                const uint32_t g_pack = (gqa >= 16u && (gqa % 16u == 0u)) ? 16u
                                      : (gqa >= 8u && (gqa % 8u == 0u)) ? 8u
                                      : (gqa >= 4u && (gqa % 4u == 0u)) ? 4u : 1u;
                const uint32_t q_per_blk = 128u / g_pack;
                const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa / g_pack);
                dim3 grd((p.seq_q + q_per_blk - 1u) / q_per_blk, p.n_kv_heads * g_grps);
                const std::size_t dyn_smem = (128u + 32u) * (p.head_dim + 8u) * sizeof(half);
                auto launch_br128 = [&]<uint32_t HD_V, uint32_t GP>() {
                    static bool configured = false;
                    if (!configured) {
                        (void)cudaFuncSetAttribute(
                            si::gpu::k_attention_prefill_fa2_br128<HD_V, GP>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(dyn_smem));
                        configured = true;
                    }
                    si::gpu::k_attention_prefill_fa2_br128<HD_V, GP><<<grd, 256u, dyn_smem, stream_->handle()>>>(
                        static_cast<const float*>(q.native_handle()),
                        static_cast<const uint32_t*>(k.native_handle()),
                        static_cast<const uint32_t*>(v.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                        p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
                };
                auto dispatch_gp = [&]<uint32_t HD_V>() {
                    if      (g_pack == 16u) launch_br128.template operator()<HD_V, 16u>();
                    else if (g_pack == 8u)  launch_br128.template operator()<HD_V, 8u>();
                    else if (g_pack == 4u)  launch_br128.template operator()<HD_V, 4u>();
                    else                    launch_br128.template operator()<HD_V, 1u>();
                };
                if      (p.head_dim == 256u) dispatch_gp.template operator()<256u>();
                else if (p.head_dim == 128u) dispatch_gp.template operator()<128u>();
                else                         dispatch_gp.template operator()<64u>();
                return check_launch();
            }
            const bool use_gqa_fa2 = (p.seq_q >= 32u) && (p.n_heads % p.n_kv_heads == 0u) && (gqa >= 4u) &&
                                     ((gqa % 8u == 0u) || (gqa % 4u == 0u));
            if (use_gqa_fa2) {
                const bool g8 = (gqa % 8u == 0u);
                const uint32_t q_per_blk = g8 ? 4u : 8u;
                const uint32_t g_grps = g8 ? (gqa / 8u) : (gqa / 4u);
                dim3 grd((p.seq_q + q_per_blk - 1u) / q_per_blk, p.n_kv_heads * g_grps);
                auto launch_gqa_fa2 = [&]<uint32_t HD_V>() {
                    constexpr std::size_t kDynSmem = 2u * 32u * (HD_V + 8u) * sizeof(half);
                    if (g8) {
                        si::gpu::k_attention_prefill_wmma_gqa<HD_V, 8u><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                            static_cast<const float*>(q.native_handle()),
                            static_cast<const uint32_t*>(k.native_handle()),
                            static_cast<const uint32_t*>(v.native_handle()),
                            static_cast<float*>(out.native_handle()),
                            p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                            p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
                    } else {
                        si::gpu::k_attention_prefill_wmma_gqa<HD_V, 4u><<<grd, 256u, kDynSmem, stream_->handle()>>>(
                            static_cast<const float*>(q.native_handle()),
                            static_cast<const uint32_t*>(k.native_handle()),
                            static_cast<const uint32_t*>(v.native_handle()),
                            static_cast<float*>(out.native_handle()),
                            p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                            p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
                    }
                };
                if      (p.head_dim == 256u) launch_gqa_fa2.template operator()<256u>();
                else if (p.head_dim == 128u) launch_gqa_fa2.template operator()<128u>();
                else                         launch_gqa_fa2.template operator()<64u>();
                return check_launch();
            }
            dim3 grd((p.seq_q + 31u) / 32u, p.n_heads);
            if (p.head_dim == 64u) {
                si::gpu::k_attention_prefill_wmma<64u><<<grd, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            } else if (p.head_dim == 128u) {
                si::gpu::k_attention_prefill_wmma<128u><<<grd, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            } else {
                si::gpu::k_attention_prefill_wmma<256u><<<grd, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            }
            return check_launch();
        }

        if (p.seq_q >= 2u && p.head_dim <= 256u) {
            dim3 grd((p.seq_q + 3u) / 4u, p.n_heads);
            dim3 blk(32u, 4u);
            si::gpu::k_attention_prefill<<<grd, blk, 0, stream_->handle()>>>(
                static_cast<const float*>(q.native_handle()),
                static_cast<const uint32_t*>(k.native_handle()),
                static_cast<const uint32_t*>(v.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim,
                p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt,
                capturing_graph_ ? d_pos_ : nullptr);
            return check_launch();
        }

        si::gpu::k_attention_quant<<<p.seq_q * p.n_heads, 64u, 0, stream_->handle()>>>(
            static_cast<const float*>(q.native_handle()),
            static_cast<const uint32_t*>(k.native_handle()),
            static_cast<const uint32_t*>(v.native_handle()),
            static_cast<float*>(out.native_handle()),
            p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim,
            p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
        return check_launch();
    }

    Status op_hc_enter(Stream&, const Buffer& x, Buffer& h, const HcParams& p) override {
        const uint32_t total = p.tokens * p.hc_count * p.hidden_dim;
        if (total == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        si::gpu::k_hc_enter<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<float*>(h.native_handle()),
            p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }

    Status op_hc_norm(Stream&, const Buffer& h, const Buffer& w, Buffer& n_out, const HcParams& p) override {
        const uint32_t blocks = p.tokens * p.hc_count;
        if (blocks == 0 || p.hidden_dim == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        si::gpu::k_hc_norm<<<blocks, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(h.native_handle()),
            static_cast<const float*>(w.native_handle()),
            static_cast<float*>(n_out.native_handle()),
            p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
        return check_launch();
    }

    Status op_hc_split_gate(Stream&, const Buffer& lo_inj, Buffer& lo, Buffer* inj, const HcParams& p) override {
        const uint32_t stride = inj ? (p.low_rank + p.hc_count) : p.low_rank;
        const uint32_t total = p.tokens * stride;
        if (total == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        si::gpu::k_hc_split_gate<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(lo_inj.native_handle()),
            static_cast<float*>(lo.native_handle()),
            inj ? static_cast<float*>(inj->native_handle()) : nullptr,
            p.tokens, p.low_rank, p.hc_count);
        return check_launch();
    }

    Status op_hc_mix(Stream&, const Buffer& n_in, const Buffer& gate, Buffer& x_out, const HcParams& p) override {
        const uint32_t total = p.tokens * p.hidden_dim;
        if (total == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        if ((p.hidden_dim & 3u) == 0u) {
            const uint32_t total4 = total >> 2u;
            si::gpu::k_hc_mix_f4<<<(total4 + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(n_in.native_handle()),
                static_cast<const float*>(gate.native_handle()),
                static_cast<float*>(x_out.native_handle()),
                p.tokens, p.hidden_dim, p.hc_count);
            return check_launch();
        }
        si::gpu::k_hc_mix<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(n_in.native_handle()),
            static_cast<const float*>(gate.native_handle()),
            static_cast<float*>(x_out.native_handle()),
            p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }

    Status op_hc_write(Stream&, const Buffer& y, const Buffer& inj, Buffer& h, const HcParams& p) override {
        const uint32_t total = p.tokens * p.hc_count * p.hidden_dim;
        if (total == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        if ((p.hidden_dim & 3u) == 0u) {
            const uint32_t total4 = total >> 2u;
            si::gpu::k_hc_write_f4<<<(total4 + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(y.native_handle()),
                static_cast<const float*>(inj.native_handle()),
                static_cast<float*>(h.native_handle()),
                p.tokens, p.hidden_dim, p.hc_count);
            return check_launch();
        }
        si::gpu::k_hc_write<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(y.native_handle()),
            static_cast<const float*>(inj.native_handle()),
            static_cast<float*>(h.native_handle()),
            p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }

    Status op_hc_static_read(Stream&, const Buffer& h_streams,
                             const Buffer& w_read, const Buffer& norm_w,
                             Buffer& x_out, const HcParams& p) override {
        if (p.tokens == 0 || p.hidden_dim == 0 || p.hc_count == 0 || p.hc_count > 8u) {
            return Status::unimplemented("cuda op_hc_static_read unsupported shape");
        }
        cudaSetDevice(dev_id_);
        si::gpu::k_hc_static_read<<<p.tokens, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(h_streams.native_handle()),
            static_cast<const float*>(w_read.native_handle()),
            static_cast<const float*>(norm_w.native_handle()),
            static_cast<float*>(x_out.native_handle()),
            p.tokens, p.hidden_dim, p.hc_count, p.eps);
        return check_launch();
    }

    Status op_hc_static_write(Stream&, Buffer& h_streams,
                              const Buffer& mix_w, const Buffer& w_write,
                              const Buffer& y, const HcParams& p) override {
        const uint32_t total = p.tokens * p.hidden_dim;
        if (total == 0 || p.hc_count == 0 || p.hc_count > 8u) return Status::ok();
        cudaSetDevice(dev_id_);
        const uint32_t n_work = ((p.hidden_dim & 3u) == 0u && p.hc_count == 3u) ? (total >> 2u) : total;
        si::gpu::k_hc_static_write<<<(n_work + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<float*>(h_streams.native_handle()),
            static_cast<const float*>(mix_w.native_handle()),
            static_cast<const float*>(w_write.native_handle()),
            static_cast<const float*>(y.native_handle()),
            p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }

    Status op_relu_clamp_sqr(Stream&, const Buffer& x, Buffer& y, uint32_t count, float cap) override {
        if (count == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        si::gpu::k_relu_clamp_sqr<<<(count + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<float*>(y.native_handle()),
            count, cap);
        return check_launch();
    }

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    bool try_nvfp4_gemm_raw(const void* a_ptr, bool a_is_f16,
                            const void* b_ptr, DType b_dtype,
                            void* c_ptr, bool c_is_f16,
                            uint32_t M, uint32_t N, uint32_t K,
                            float alpha_v, float beta_v,
                            bool a_already_nvfp4 = false) {
        static const bool disable_nvfp4_gemm = []() {
            const char* v = std::getenv("SI_DISABLE_NVFP4_GEMM");
            return v && v[0] == '1';
        }();
        if (disable_nvfp4_gemm || !cublaslt_ || !has_fp4_tc_ || capturing_graph_ ||
            M < 64u || N < 256u || (K & 63u) != 0u) {
            return false;
        }
        const uint32_t M_pad = (M + 15u) & ~15u;
        const uint32_t N_pad = (N + 15u) & ~15u;
        const bool direct_f16_m = c_is_f16 && (N_pad == N) && (beta_v == 0.0f);
        const bool need_pad  = !direct_f16_m && (M_pad != M || N_pad != N);
        if (c_is_f16 && need_pad) return false;
        const std::size_t a_fp4_b = (static_cast<std::size_t>(M_pad) * K) >> 1u;
        const std::size_t b_fp4_b = (static_cast<std::size_t>(N_pad) * K) >> 1u;
        const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(M_pad, K);
        const std::size_t b_sf_b  = si::gpu::nvfp4_sf_bytes(N_pad, K);
        constexpr std::size_t kWsBytes = 8ull * 1024ull * 1024ull;
        if (!nvfp4_a_ || nvfp4_a_->size_bytes() < a_fp4_b) {
            auto x = allocate(a_fp4_b, MemDomain::DeviceLocal);
            if (x) nvfp4_a_ = std::move(*x);
        }
        if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < a_sf_b) {
            auto x = allocate(a_sf_b, MemDomain::DeviceLocal);
            if (x) nvfp4_a_sf_ = std::move(*x);
        }
        if (!nvfp4_b_ || nvfp4_b_->size_bytes() < b_fp4_b) {
            auto x = allocate(b_fp4_b, MemDomain::DeviceLocal);
            if (x) nvfp4_b_ = std::move(*x);
        }
        if (!nvfp4_b_sf_ || nvfp4_b_sf_->size_bytes() < b_sf_b) {
            auto x = allocate(b_sf_b, MemDomain::DeviceLocal);
            if (x) nvfp4_b_sf_ = std::move(*x);
        }
        if (!cublaslt_ws_) {
            auto x = allocate(kWsBytes, MemDomain::DeviceLocal);
            if (x) cublaslt_ws_ = std::move(*x);
        }
        if (need_pad) {
            const std::size_t c_pad_b = static_cast<std::size_t>(M_pad) * N_pad * sizeof(float);
            if (!nvfp4_c_pad_ || nvfp4_c_pad_->size_bytes() < c_pad_b) {
                auto x = allocate(c_pad_b, MemDomain::DeviceLocal);
                if (x) nvfp4_c_pad_ = std::move(*x);
            }
        }
        if (!nvfp4_a_ || !nvfp4_a_sf_ || !nvfp4_b_ || !nvfp4_b_sf_ || !cublaslt_ws_ ||
            (need_pad && !nvfp4_c_pad_)) {
            return false;
        }
        if (!si::gpu::launch_dequant_to_nvfp4(
                b_dtype, stream_->handle(),
                static_cast<const uint8_t*>(b_ptr),
                static_cast<uint8_t*>(nvfp4_b_->native_handle()),
                static_cast<uint8_t*>(nvfp4_b_sf_->native_handle()), N, N_pad, K)) {
            return false;
        }
        if (!a_already_nvfp4) {
            const std::size_t a_blks = si::gpu::nvfp4_sf_bytes(M_pad, K);
            if (a_is_f16) {
                si::gpu::k_f16_to_nvfp4_swizzled<<<static_cast<uint32_t>((a_blks + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                    static_cast<const __half*>(a_ptr),
                    static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K);
            } else {
                si::gpu::k_f32_to_nvfp4_swizzled<<<static_cast<uint32_t>((a_blks + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(a_ptr),
                    static_cast<uint8_t*>(nvfp4_a_->native_handle()),
                    static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()), M, M_pad, K);
            }
        }
        void* c_dst_tune = need_pad ? nvfp4_c_pad_->native_handle() : c_ptr;
        const bool tune_ok = (need_pad || beta_v == 0.0f);
        Nvfp4Plan* plan_ptr = get_or_create_nvfp4_plan(
            M_pad, N_pad, K, c_is_f16,
            nvfp4_b_->native_handle(), nvfp4_b_sf_->native_handle(),
            nvfp4_a_->native_handle(), nvfp4_a_sf_->native_handle(),
            c_dst_tune, kWsBytes, tune_ok);
        if (!plan_ptr) return false;
        Nvfp4Plan& plan = *plan_ptr;
        const void* a_sc_ptr = nvfp4_b_sf_->native_handle();
        const void* b_sc_ptr = nvfp4_a_sf_->native_handle();
        if (plan.a_sf_ptr != a_sc_ptr) {
            (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr));
            plan.a_sf_ptr = a_sc_ptr;
        }
        if (plan.b_sf_ptr != b_sc_ptr) {
            (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof(b_sc_ptr));
            plan.b_sf_ptr = b_sc_ptr;
        }
        const float eff_beta = need_pad ? 0.0f : beta_v;
        void* c_dst = need_pad ? nvfp4_c_pad_->native_handle() : c_ptr;
        if (cublasLtMatmul(cublaslt_, plan.desc, &alpha_v,
                           nvfp4_b_->native_handle(), plan.layA,
                           nvfp4_a_->native_handle(), plan.layB,
                           &eff_beta,
                           c_dst, plan.layC, c_dst, plan.layC,
                           &plan.algo, cublaslt_ws_->native_handle(), kWsBytes,
                           stream_->handle()) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        if (need_pad) {
            if (c_is_f16) {
                // Only M was padded (N = hn is multiple of 64), so first M*N half elements are contiguous!
                cudaMemcpyAsync(c_ptr, c_dst, static_cast<std::size_t>(M) * N * sizeof(__half),
                                cudaMemcpyDeviceToDevice, stream_->handle());
            } else {
                const std::size_t out_n = static_cast<std::size_t>(M) * N;
                si::gpu::k_copy_unpad_f32<<<static_cast<uint32_t>((out_n + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(c_dst),
                    static_cast<float*>(c_ptr),
                    M, N, N_pad, beta_v);
            }
        }
        return true;
    }
#endif

    Status op_hc_read_fused(Stream& s, Buffer& h,
                            const Buffer* prev_y, const Buffer* prev_inj,
                            const Buffer& w_norm, const Buffer& w_down_inj, const Buffer& w_up,
                            Buffer& x_out, Buffer& inj_out, const HcParams& p) override {
        if (p.tokens == 0u || p.hc_count == 0u || p.hidden_dim == 0u ||
            p.low_rank == 0u || (p.hidden_dim & 31u) != 0u) {
            return Status::unimplemented("cuda op_hc_read_fused invalid dims");
        }
        ScopedEv ev_guard(*this, 0, p.tokens == prof_m_);
        if (p.tokens > 1u) {
            cudaSetDevice(dev_id_);
            const uint32_t hn = p.hc_count * p.hidden_dim;
            const uint32_t out_cols = p.low_rank + p.hc_count;
            auto align256 = [](std::size_t x) { return (x + 255u) & ~std::size_t{255u}; };

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
            // Ultra-fast FP16 intermediate HC path for Blackwell prefill (M >= 64):
            // Cuts HC DRAM traffic & VRAM footprint in HALF (16 MB vs 32 MB at M=1024)!
            if (cublaslt_ && has_fp4_tc_ && !capturing_graph_ &&
                p.tokens >= 64u &&
                (hn & 63u) == 0u && (p.low_rank & 63u) == 0u && (p.hidden_dim & 15u) == 0u) {
                const uint32_t m_pad_hc = (p.tokens + 15u) & ~15u;
                const uint32_t r_pad_hc = (m_pad_hc + 127u) & ~127u;
                const bool use_fused_up_mix = (p.up_dtype == DType::Q8_0 && p.low_rank <= 256u &&
                                               (p.hidden_dim & 1u) == 0u);
                const std::size_t n_f16_bytes = align256(static_cast<std::size_t>(m_pad_hc) * hn * sizeof(__half));
                const std::size_t li_bytes    = align256(static_cast<std::size_t>(m_pad_hc) * ((out_cols + 15u) & ~15u) * sizeof(float));
                const std::size_t lo_bytes    = align256(static_cast<std::size_t>(m_pad_hc) * p.low_rank * sizeof(float));
                const std::size_t lo_fp4_b    = align256((static_cast<std::size_t>(m_pad_hc) * p.low_rank) >> 1u);
                const std::size_t lo_sf_b     = align256(static_cast<std::size_t>(m_pad_hc) * (p.low_rank >> 4u));
                // Fused k_hc_up_mix_{q8_,}nvfp4_tc eliminates gate_f16 (saves 25 MiB VRAM + 3.15 GB DRAM/chunk)!
                const std::size_t total_arena = use_fused_up_mix
                    ? (n_f16_bytes + li_bytes + lo_bytes + lo_fp4_b + lo_sf_b)
                    : (n_f16_bytes * 2u + li_bytes + lo_bytes);
                if (!phase_arena_ || phase_arena_->size_bytes() < total_arena) {
                    phase_arena_.reset();
                    auto b = allocate(total_arena, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    phase_arena_ = std::move(*b);
                }
                // Pre-ensure nvfp4_a_ / nvfp4_a_sf_ so k_hc_write_norm_f16_batched emits NVFP4 directly!
                const std::size_t a_fp4_b = (static_cast<std::size_t>(m_pad_hc) * hn) >> 1u;
                const std::size_t a_sf_b  = si::gpu::nvfp4_sf_bytes(m_pad_hc, hn);
                if (!nvfp4_a_ || nvfp4_a_->size_bytes() < a_fp4_b) {
                    auto x = allocate(a_fp4_b, MemDomain::DeviceLocal);
                    if (x) nvfp4_a_ = std::move(*x);
                }
                if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < a_sf_b) {
                    auto x = allocate(a_sf_b, MemDomain::DeviceLocal);
                    if (x) nvfp4_a_sf_ = std::move(*x);
                }
                const bool direct_fp4 = (nvfp4_a_ && nvfp4_a_sf_ &&
                                         nvfp4_a_->size_bytes() >= a_fp4_b &&
                                         nvfp4_a_sf_->size_bytes() >= a_sf_b &&
                                         (p.hidden_dim & 63u) == 0u);
                auto* abase = static_cast<uint8_t*>(phase_arena_->native_handle());
                auto* n_f16 = reinterpret_cast<__half*>(abase);
                const std::size_t off_li = use_fused_up_mix ? n_f16_bytes : (2u * n_f16_bytes);
                CudaBuffer view_li(*this, dev_id_, abase + off_li, li_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);
                CudaBuffer view_lo(*this, dev_id_, abase + off_li + li_bytes, lo_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);

                si::gpu::k_hc_write_norm_f16_batched<<<(direct_fp4 ? r_pad_hc : p.tokens) * p.hc_count, 256u, 0, stream_->handle()>>>(
                    static_cast<float*>(h.native_handle()),
                    prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
                    prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
                    static_cast<const float*>(w_norm.native_handle()),
                    n_f16, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u,
                    direct_fp4 ? static_cast<uint8_t*>(nvfp4_a_->native_handle()) : nullptr,
                    direct_fp4 ? static_cast<uint8_t*>(nvfp4_a_sf_->native_handle()) : nullptr,
                    m_pad_hc);
                Status st = check_launch();
                if (!st) return st;

                if (try_nvfp4_gemm_raw(n_f16, true, w_down_inj.native_handle(), p.down_inj_dtype,
                                       view_li.native_handle(), false, p.tokens, out_cols, hn, 1.0f, 0.0f,
                                       direct_fp4)) {
                    st = op_hc_split_gate(s, view_li, view_lo, &inj_out, p);
                    if (!st) return st;
                    if (use_fused_up_mix) {
                        auto* lo_fp4 = reinterpret_cast<uint32_t*>(abase + off_li + li_bytes + lo_bytes);
                        auto* lo_sf  = reinterpret_cast<uint32_t*>(abase + off_li + li_bytes + lo_bytes + lo_fp4_b);
                        const std::size_t lo_blks = static_cast<std::size_t>(p.tokens) * (p.low_rank >> 4u);
                        si::gpu::k_f32_to_nvfp4_rowmajor<<<static_cast<uint32_t>((lo_blks + 255u) / 256u), 256u, 0, stream_->handle()>>>(
                            static_cast<const float*>(view_lo.native_handle()), lo_fp4, lo_sf, p.tokens, p.low_rank);
                        const dim3 grd_um((p.hidden_dim + 63u) / 64u, (p.tokens + 63u) / 64u);
                        const std::size_t wup_fp4_b = (static_cast<std::size_t>(hn) * p.low_rank) >> 1u;
                        const std::size_t wup_sf_b  = static_cast<std::size_t>(hn) * (p.low_rank >> 4u);
                        if (nvfp4_b_ && nvfp4_b_sf_ &&
                            nvfp4_b_->size_bytes() >= wup_fp4_b && nvfp4_b_sf_->size_bytes() >= wup_sf_b &&
                            p.tokens >= 128u) {
                            auto* wup_fp4 = static_cast<uint32_t*>(nvfp4_b_->native_handle());
                            auto* wup_sf  = static_cast<uint32_t*>(nvfp4_b_sf_->native_handle());
                            const uint32_t wup_blks = hn * (p.low_rank >> 5u);
                            si::gpu::k_q8_to_nvfp4_rowmajor<<<(wup_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                                static_cast<const uint8_t*>(w_up.native_handle()), wup_fp4, wup_sf, hn, p.low_rank);
                            si::gpu::k_hc_up_mix_nvfp4_tc<<<grd_um, 256u, 0, stream_->handle()>>>(
                                lo_fp4, lo_sf, wup_fp4, wup_sf,
                                n_f16, static_cast<float*>(x_out.native_handle()),
                                p.tokens, p.hidden_dim, p.hc_count, p.low_rank);
                        } else {
                            si::gpu::k_hc_up_mix_q8_nvfp4_tc<<<grd_um, 256u, 0, stream_->handle()>>>(
                                lo_fp4, lo_sf,
                                static_cast<const uint8_t*>(w_up.native_handle()),
                                n_f16, static_cast<float*>(x_out.native_handle()),
                                p.tokens, p.hidden_dim, p.hc_count, p.low_rank);
                        }
                        return check_launch();
                    }
                    auto* gate_f16 = reinterpret_cast<__half*>(abase + n_f16_bytes);
                    if (try_nvfp4_gemm_raw(view_lo.native_handle(), false, w_up.native_handle(), p.up_dtype,
                                           gate_f16, true, p.tokens, hn, p.low_rank, 1.0f, 0.0f)) {
                        const uint32_t total4 = (p.tokens * p.hidden_dim) >> 2u;
                        si::gpu::k_hc_mix_f16<<<(total4 + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                            n_f16, gate_f16, static_cast<float*>(x_out.native_handle()),
                            p.tokens, p.hidden_dim, p.hc_count);
                        return check_launch();
                    }
                }
            }
#endif

            // Ultra-fast Fused M = 2..12 HC path for MTP/Suffix speculative verify (3 launches, 1x weight reads, 0 hc_gate DRAM!):
            if (p.tokens >= 2u && p.tokens <= 12u &&
                p.down_inj_dtype == DType::Q8_0 && p.up_dtype == DType::Q8_0 &&
                p.hc_count == 4u && p.low_rank == 256u) {
                const std::size_t n_bytes  = static_cast<std::size_t>(p.tokens) * hn * sizeof(float);
                const std::size_t q8_bytes = static_cast<std::size_t>(p.tokens) * (hn >> 5u) * sizeof(RadGgmlQ8_1);
                const std::size_t lo_bytes = static_cast<std::size_t>(p.tokens) * p.low_rank * sizeof(float);
                const std::size_t n_alloc  = std::max<std::size_t>(n_bytes,  static_cast<std::size_t>(12u) * hn * sizeof(float));
                const std::size_t q8_alloc = std::max<std::size_t>(q8_bytes, static_cast<std::size_t>(12u) * (hn >> 5u) * sizeof(RadGgmlQ8_1));
                const std::size_t lo_alloc = std::max<std::size_t>(lo_bytes, static_cast<std::size_t>(12u) * p.low_rank * sizeof(float));
                if (!hc_n_ || hc_n_->size_bytes() < n_bytes) {
                    auto b = allocate(n_alloc, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    hc_n_ = std::move(*b);
                }
                if (!q8_act_ || q8_act_->size_bytes() < q8_bytes) {
                    auto b = allocate(q8_alloc, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    q8_act_ = std::move(*b);
                }
                if (!hc_lo_ || hc_lo_->size_bytes() < lo_bytes) {
                    auto b = allocate(lo_alloc, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    hc_lo_ = std::move(*b);
                }
                auto* n_ptr  = static_cast<float*>(hc_n_->native_handle());
                auto* n_q8   = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
                auto* lo_ptr = static_cast<float*>(hc_lo_->native_handle());

                if (p.hidden_dim <= 2048u && (p.hidden_dim & 31u) == 0u) {
                    si::gpu::k_hc_write_norm_q8_1_mb_1024<<<p.tokens * p.hc_count, 1024u, 0, stream_->handle()>>>(
                        static_cast<float*>(h.native_handle()),
                        prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
                        prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
                        static_cast<const float*>(w_norm.native_handle()),
                        n_ptr, n_q8, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
                } else {
                    si::gpu::k_hc_write_norm_q8_1_batched<<<p.tokens * p.hc_count, 256u, 0, stream_->handle()>>>(
                        static_cast<float*>(h.native_handle()),
                        prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
                        prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
                        static_cast<const float*>(w_norm.native_handle()),
                        n_ptr, n_q8, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
                }
                Status st = check_launch();
                if (!st) return st;

                const std::size_t down_rb = dtype_nbytes(DType::Q8_0, hn);
                auto launch_mb = [&]<uint32_t MB>() -> Status {
                    si::gpu::k_hc_down_inj_split_q8_0_mb<MB><<<out_cols, 256u, 0, stream_->handle()>>>(
                        n_q8, static_cast<const uint8_t*>(w_down_inj.native_handle()),
                        lo_ptr, static_cast<float*>(inj_out.native_handle()),
                        p.low_rank, p.hc_count, hn, down_rb);
                    Status s1 = check_launch();
                    if (!s1) return s1;
                    si::gpu::k_hc_up_mix_q8_0_mb_hc4_lr256<MB><<<(p.hidden_dim + 7u) / 8u, 256u, 0, stream_->handle()>>>(
                        lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
                        static_cast<float*>(x_out.native_handle()), p.hidden_dim);
                    return check_launch();
                };
                switch (p.tokens) {
                    case 2u:  return launch_mb.template operator()<2u>();
                    case 3u:  return launch_mb.template operator()<3u>();
                    case 4u:  return launch_mb.template operator()<4u>();
                    case 5u:  return launch_mb.template operator()<5u>();
                    case 6u:  return launch_mb.template operator()<6u>();
                    case 7u:  return launch_mb.template operator()<7u>();
                    case 8u:  return launch_mb.template operator()<8u>();
                    case 9u:  return launch_mb.template operator()<9u>();
                    case 10u: return launch_mb.template operator()<10u>();
                    case 11u: return launch_mb.template operator()<11u>();
                    case 12u: return launch_mb.template operator()<12u>();
                    default: break;
                }
            }

            const bool use_preq_int8 = (p.down_inj_dtype == DType::Q8_0 && has_int8_mma_ &&
                                        p.tokens >= 13u && p.tokens < 32u && (hn & 63u) == 0u);
            const std::size_t n_bytes  = align256(static_cast<std::size_t>(p.tokens) * hn * sizeof(float));
            const std::size_t li_bytes = align256(static_cast<std::size_t>(p.tokens) * out_cols * sizeof(float));
            const std::size_t lo_bytes = align256(static_cast<std::size_t>(p.tokens) * p.low_rank * sizeof(float));
            const std::size_t total_arena = n_bytes * 2u + li_bytes + lo_bytes;
            if (!phase_arena_ || phase_arena_->size_bytes() < total_arena) {
                phase_arena_.reset();
                auto b = allocate(total_arena, MemDomain::DeviceLocal);
                if (!b) return b.status();
                phase_arena_ = std::move(*b);
            }
            auto* abase = static_cast<uint8_t*>(phase_arena_->native_handle());
            CudaBuffer view_n(*this, dev_id_, abase, n_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);
            CudaBuffer view_gate(*this, dev_id_, abase + n_bytes, n_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);
            CudaBuffer view_li(*this, dev_id_, abase + 2u * n_bytes, li_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);
            CudaBuffer view_lo(*this, dev_id_, abase + 2u * n_bytes + li_bytes, lo_bytes, MemDomain::DeviceLocal, false, false, nullptr, false);

            RadGgmlQ8_1* n_q8 = nullptr;
            if (use_preq_int8) {
                const std::size_t q8_bytes = static_cast<std::size_t>(p.tokens) * (hn >> 5u) * sizeof(RadGgmlQ8_1);
                if (!q8_act_ || q8_act_->size_bytes() < q8_bytes) {
                    auto b = allocate(q8_bytes, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    q8_act_ = std::move(*b);
                }
                n_q8 = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
            }

            si::gpu::k_hc_write_norm_q8_1_batched<<<p.tokens * p.hc_count, 256u, 0, stream_->handle()>>>(
                static_cast<float*>(h.native_handle()),
                prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
                prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
                static_cast<const float*>(w_norm.native_handle()),
                static_cast<float*>(view_n.native_handle()),
                n_q8, p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
            Status st = check_launch();
            if (!st) return st;

            if (use_preq_int8 && n_q8) {
                const std::size_t down_rb = dtype_nbytes(DType::Q8_0, hn);
                si::gpu::launch_q8_0_int8_mma_preq(
                    stream_->handle(), n_q8,
                    static_cast<const uint8_t*>(w_down_inj.native_handle()),
                    static_cast<float*>(view_li.native_handle()),
                    p.tokens, out_cols, hn, down_rb, 1.0f, 0.0f);
                st = check_launch();
                if (!st) return st;
            } else {
                st = op_gemm(s, view_n, w_down_inj, view_li,
                             {.M = p.tokens, .N = out_cols, .K = hn, .trans_b = true, .b_dtype = p.down_inj_dtype});
                if (!st) return st;
            }

            st = op_hc_split_gate(s, view_li, view_lo, &inj_out, p);
            if (!st) return st;
            st = op_gemm(s, view_lo, w_up, view_gate,
                         {.M = p.tokens, .N = hn, .K = p.low_rank, .trans_b = true, .b_dtype = p.up_dtype});
            if (!st) return st;
            return op_hc_mix(s, view_n, view_gate, x_out, p);
        }

        if (p.down_inj_dtype != DType::Q8_0 || p.up_dtype != DType::Q8_0 ||
            p.low_rank > 512u || (p.low_rank & 31u) != 0u) {
            return Status::unimplemented("cuda op_hc_read_fused M==1 requires Q8_0, low_rank<=512");
        }
        cudaSetDevice(dev_id_);
        const uint32_t hn = p.hc_count * p.hidden_dim;
        const std::size_t n_bytes = static_cast<std::size_t>(hn) * sizeof(float);
        const std::size_t q8_bytes = static_cast<std::size_t>(hn >> 5u) * sizeof(RadGgmlQ8_1);
        const std::size_t lo_bytes = static_cast<std::size_t>(p.low_rank) * sizeof(float);
        const std::size_t n_alloc  = static_cast<std::size_t>(12u) * n_bytes;
        const std::size_t q8_alloc = static_cast<std::size_t>(12u) * q8_bytes;
        const std::size_t lo_alloc = static_cast<std::size_t>(12u) * lo_bytes;
        if (!hc_n_ || hc_n_->size_bytes() < n_bytes) {
            auto b = allocate(n_alloc, MemDomain::DeviceLocal);
            if (!b) return b.status();
            hc_n_ = std::move(*b);
        }
        if (!q8_act_ || q8_act_->size_bytes() < q8_bytes) {
            auto b = allocate(q8_alloc, MemDomain::DeviceLocal);
            if (!b) return b.status();
            q8_act_ = std::move(*b);
        }
        if (!hc_lo_ || hc_lo_->size_bytes() < lo_bytes) {
            auto b = allocate(lo_alloc, MemDomain::DeviceLocal);
            if (!b) return b.status();
            hc_lo_ = std::move(*b);
        }

        auto* n_ptr  = static_cast<float*>(hc_n_->native_handle());
        auto* n_q8   = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
        auto* lo_ptr = static_cast<float*>(hc_lo_->native_handle());

        // 1. Optional prev hc_write + grouped RMSNorm + Q8_1 quantize (1024-thread 2.4x faster path!)
        if (p.hidden_dim <= 2048u && (p.hidden_dim & 31u) == 0u) {
            si::gpu::k_hc_write_norm_q8_1_m1_1024<<<p.hc_count, 1024u, 0, stream_->handle()>>>(
                static_cast<float*>(h.native_handle()),
                prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
                prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
                static_cast<const float*>(w_norm.native_handle()),
                n_ptr, n_q8, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
        } else {
            si::gpu::k_hc_write_norm_q8_1_m1<<<p.hc_count, 256u, 0, stream_->handle()>>>(
                static_cast<float*>(h.native_handle()),
                prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
                prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
                static_cast<const float*>(w_norm.native_handle()),
                n_ptr, n_q8, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
        }
        Status st = check_launch();
        if (!st) return st;

        // 2. hc_down_inject (Q8_0) + silu/2*sigmoid split (8 warps/row = 24% faster on RTX 5080!)
        const uint32_t out_cols = p.low_rank + p.hc_count;
        const std::size_t down_rb = dtype_nbytes(DType::Q8_0, hn);
        si::gpu::k_hc_down_inj_split_q8_0_m1_256<<<out_cols, 256u, 0, stream_->handle()>>>(
            n_q8, static_cast<const uint8_t*>(w_down_inj.native_handle()),
            lo_ptr, static_cast<float*>(inj_out.native_handle()),
            p.low_rank, p.hc_count, hn, down_rb);
        st = check_launch();
        if (!st) return st;

        // 3. Shared-mem Lo Q8_1 quantize + hc_up (Q8_0) + sigmoid*N stream average in 1 launch
        if (p.hc_count == 4u && p.low_rank == 256u) {
            si::gpu::k_hc_up_mix_q8_0_m1_hc4_lr256<<<(p.hidden_dim + 7u) / 8u, 256u, 0, stream_->handle()>>>(
                lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
                static_cast<float*>(x_out.native_handle()), p.hidden_dim);
            return check_launch();
        }
        const std::size_t up_rb = dtype_nbytes(DType::Q8_0, p.low_rank);
        si::gpu::k_hc_up_mix_q8_0_m1<<<(p.hidden_dim + 3u) / 4u, 128u, 0, stream_->handle()>>>(
            lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
            static_cast<float*>(x_out.native_handle()),
            p.hidden_dim, p.hc_count, p.low_rank, up_rb);
        return check_launch();
    }

    Status op_q_gate_split(Stream&, const Buffer& qg, Buffer& q, Buffer& gate, const QGateSplitParams& p) override {
        const uint32_t total = p.tokens * p.n_heads * p.head_dim;
        if (total == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        si::gpu::k_q_gate_split<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(qg.native_handle()),
            static_cast<float*>(q.native_handle()),
            static_cast<float*>(gate.native_handle()),
            p.tokens, p.n_heads, p.head_dim);
        return check_launch();
    }

    Status op_sigmoid_mul(Stream&, const Buffer& gate, Buffer& y, const SigmoidMulParams& p) override {
        const uint32_t total = p.rows * p.cols;
        if (total == 0) return Status::ok();
        cudaSetDevice(dev_id_);
        si::gpu::k_sigmoid_mul<<<(total + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(gate.native_handle()),
            static_cast<float*>(y.native_handle()),
            p.rows, p.cols, p.scalar_gate ? 1u : 0u);
        return check_launch();
    }

    Status op_gdn_step(Stream&,
                       const Buffer& qkvz, const Buffer* z_sep,
                       const Buffer& ba, const Buffer* alpha_sep,
                       const Buffer& conv_w, const Buffer* a_log,
                       const Buffer* dt_bias, const Buffer* norm_w,
                       Buffer& conv_state, Buffer& ssm_state,
                       Buffer& out, const GdnGpuParams& p,
                       Buffer* snap_conv = nullptr, Buffer* snap_ssm = nullptr) override {
        if (p.seq_len == 0 || p.n_v_heads == 0 || p.conv_dim == 0) return Status::ok();
        if (p.head_k_dim > 256u || p.head_v_dim > 256u) {
            return Status::unimplemented("cuda op_gdn_step head_dim > 256");
        }
        cudaSetDevice(dev_id_);
        if (snap_conv) {
            cudaMemcpyAsync(snap_conv->native_handle(), conv_state.native_handle(),
                            conv_state.size_bytes(), cudaMemcpyDeviceToDevice, stream_->handle());
        }
        if (snap_ssm) {
            cudaMemcpyAsync(snap_ssm->native_handle(), ssm_state.native_handle(),
                            ssm_state.size_bytes(), cudaMemcpyDeviceToDevice, stream_->handle());
        }
        ScopedEv ev_guard(*this, 6, p.seq_len == prof_m_);
        const uint32_t R_pre = std::max<uint32_t>(1u, p.householder_count);
        const bool want_c16_pre = (p.seq_len >= 16u && p.head_k_dim == 128u &&
                                   (p.head_v_dim == 128u || p.head_v_dim == 64u) &&
                                   has_int8_mma_);
        const uint32_t gdn_slice_len = (want_c16_pre && p.seq_len > 512u) ? 512u : p.seq_len;
        const std::size_t co_bytes = static_cast<std::size_t>(gdn_slice_len) * p.conv_dim * sizeof(float);
        const std::size_t co_aligned = (co_bytes + 255u) & ~std::size_t{255u};
        float* co_ptr = nullptr;
        uint8_t* c16_ws_base = nullptr;
        std::size_t c16_ws_bytes = 0u;
        if (want_c16_pre) {
            const uint32_t n_chunks = (gdn_slice_len * R_pre + 15u) >> 4u;
            const std::size_t n_blk = static_cast<std::size_t>(p.n_v_heads) * n_chunks;
            c16_ws_bytes = n_blk * (2048u + 16u * p.head_v_dim + 2048u + 2048u + 256u) * sizeof(__half) +
                           n_blk * sizeof(float) + 256u;
        }
        if (p.seq_len > 12u && !capturing_graph_) {
            const std::size_t need = co_aligned + c16_ws_bytes;
            if (!phase_arena_ || phase_arena_->size_bytes() < need) {
                phase_arena_.reset();
                auto b = allocate(need, MemDomain::DeviceLocal);
                if (!b) return b.status();
                phase_arena_ = std::move(*b);
            }
            auto* ab = static_cast<uint8_t*>(phase_arena_->native_handle());
            co_ptr = reinterpret_cast<float*>(ab);
            c16_ws_base = ab + co_aligned;
        } else {
            const std::size_t alloc_co = (p.seq_len <= 12u)
                ? std::max<std::size_t>(co_bytes, static_cast<std::size_t>(12u) * p.conv_dim * sizeof(float))
                : co_bytes;
            if (!gdn_conv_out_ || gdn_conv_out_->size_bytes() < co_bytes) {
                auto b = allocate(alloc_co, MemDomain::DeviceLocal);
                if (!b) return b.status();
                gdn_conv_out_ = std::move(*b);
            }
            co_ptr = static_cast<float*>(gdn_conv_out_->native_handle());
        }

        // Cooperative single-launch M==1 GDN mega-kernel (conv1d + l2norm + 4-way split recurrence + rmsnorm_gate):
        uint32_t R_coop = std::max<uint32_t>(1u, p.householder_count);
        if (has_coop_launch_ && gdn_coop_grd_ >= 4u && p.seq_len == 1u &&
            p.head_k_dim == 128u && (p.head_v_dim & 31u) == 0u && p.head_v_dim <= 128u) {
            const float* qkvz_p = static_cast<const float*>(qkvz.native_handle());
            uint32_t qkvz_s     = p.qkvz_stride;
            const float* zsep_p = z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr;
            const float* ba_p   = static_cast<const float*>(ba.native_handle());
            uint32_t ba_s       = p.ba_stride;
            const float* asep_p = alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr;
            const float* cw_p   = static_cast<const float*>(conv_w.native_handle());
            const float* alog_p = a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr;
            const float* dtb_p  = dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr;
            const float* nw_p   = norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr;
            float* cstate_p     = static_cast<float*>(conv_state.native_handle());
            float* sstate_p     = static_cast<float*>(ssm_state.native_handle());
            float* out_p        = static_cast<float*>(out.native_handle());
            uint32_t cdim       = p.conv_dim;
            uint32_t cwk        = p.conv_kernel;
            uint32_t nkh        = p.n_k_heads;
            uint32_t nvh        = p.n_v_heads;
            uint32_t hvd        = p.head_v_dim;
            float neps          = p.norm_eps;
            uint32_t aneg       = p.a_is_neg_exp ? 1u : 0u;
            uint32_t sgate      = p.sigmoid_gate ? 1u : 0u;
            uint32_t tv         = p.tiled_v_heads ? 1u : 0u;
            float dmin          = p.decay_min;
            uint32_t gbn        = p.gate_before_norm ? 1u : 0u;
            void* args[] = {
                &qkvz_p, &qkvz_s, &zsep_p, &ba_p, &ba_s, &asep_p,
                &cw_p, &alog_p, &dtb_p, &nw_p, &cstate_p, &co_ptr, &sstate_p, &out_p,
                &cdim, &cwk, &nkh, &nvh, &hvd, &neps, &aneg, &sgate, &tv, &dmin, &gbn, &R_coop
            };
            cudaError_t ce = cudaLaunchCooperativeKernel(
                reinterpret_cast<const void*>(si::gpu::k_gdn_m1_coop),
                dim3(gdn_coop_grd_), dim3(128u), args, 0, stream_->handle());
            if (ce == cudaSuccess) return Status::ok();
        }
        if (has_coop_launch_ && gdn_mb_coop_grd_ >= 4u && p.seq_len >= 2u && p.seq_len <= 12u && R_coop == 1u &&
            p.head_k_dim == 128u && (p.head_v_dim & 31u) == 0u && p.head_v_dim <= 128u) {
            const float* qkvz_p = static_cast<const float*>(qkvz.native_handle());
            uint32_t qkvz_s     = p.qkvz_stride;
            const float* zsep_p = z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr;
            const float* ba_p   = static_cast<const float*>(ba.native_handle());
            uint32_t ba_s       = p.ba_stride;
            const float* asep_p = alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr;
            const float* cw_p   = static_cast<const float*>(conv_w.native_handle());
            const float* alog_p = a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr;
            const float* dtb_p  = dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr;
            const float* nw_p   = norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr;
            float* cstate_p     = static_cast<float*>(conv_state.native_handle());
            float* sstate_p     = static_cast<float*>(ssm_state.native_handle());
            float* out_p        = static_cast<float*>(out.native_handle());
            uint32_t slen       = p.seq_len;
            uint32_t cdim       = p.conv_dim;
            uint32_t cwk        = p.conv_kernel;
            uint32_t nkh        = p.n_k_heads;
            uint32_t nvh        = p.n_v_heads;
            uint32_t hvd        = p.head_v_dim;
            float neps          = p.norm_eps;
            uint32_t aneg       = p.a_is_neg_exp ? 1u : 0u;
            uint32_t sgate      = p.sigmoid_gate ? 1u : 0u;
            uint32_t tv         = p.tiled_v_heads ? 1u : 0u;
            float dmin          = p.decay_min;
            uint32_t gbn        = p.gate_before_norm ? 1u : 0u;
            void* args[] = {
                &qkvz_p, &qkvz_s, &zsep_p, &ba_p, &ba_s, &asep_p,
                &cw_p, &alog_p, &dtb_p, &nw_p, &cstate_p, &co_ptr, &sstate_p, &out_p,
                &slen, &cdim, &cwk, &nkh, &nvh, &hvd, &neps, &aneg, &sgate, &tv, &dmin, &gbn
            };
            cudaError_t ce = cudaLaunchCooperativeKernel(
                reinterpret_cast<const void*>(si::gpu::k_gdn_mb_coop),
                dim3(gdn_mb_coop_grd_), dim3(128u), args, 0, stream_->handle());
            if (ce == cudaSuccess) return Status::ok();
        }
        Status st = Status::ok();
        const uint32_t R = (p.householder_count > 0u) ? p.householder_count : 1u;
        static const bool disable_gdn_c16 = []() {
            const char* e = std::getenv("SI_DISABLE_GDN_C16");
            return e && e[0] == '1';
        }();
        const bool try_c16 = (!disable_gdn_c16 && has_int8_mma_ && p.seq_len >= 16u &&
                              p.head_k_dim == 128u && (p.head_v_dim == 128u || p.head_v_dim == 64u));
        if (try_c16) {
            const uint32_t max_n_chunks = (gdn_slice_len * R + 15u) >> 4u;
            const std::size_t max_n_blk = static_cast<std::size_t>(p.n_v_heads) * max_n_chunks;
            const std::size_t max_ws_bytes =
                max_n_blk * (2048u + 16u * p.head_v_dim + 2048u + 2048u + 256u) * sizeof(__half) +
                max_n_blk * sizeof(float) + 256u;
            uint8_t* c16_base = c16_ws_base;
            if (!c16_base) {
                if (!gdn_c16_ws_ || gdn_c16_ws_->size_bytes() < max_ws_bytes) {
                    auto b = allocate(max_ws_bytes, MemDomain::DeviceLocal);
                    if (b) gdn_c16_ws_ = std::move(*b);
                }
                if (gdn_c16_ws_) c16_base = static_cast<uint8_t*>(gdn_c16_ws_->native_handle());
            }
            if (c16_base) {
                const auto* qkvz_base = static_cast<const float*>(qkvz.native_handle());
                const auto* zsep_base = z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr;
                const auto* ba_base   = static_cast<const float*>(ba.native_handle());
                const auto* asep_base = alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr;
                auto*       out_base  = static_cast<float*>(out.native_handle());
                const std::size_t v_dim = static_cast<std::size_t>(p.n_v_heads) * p.head_v_dim;
                for (uint32_t off = 0u; off < p.seq_len; off += gdn_slice_len) {
                    const uint32_t sn = std::min<uint32_t>(gdn_slice_len, p.seq_len - off);
                    const float* qkvz_s = qkvz_base + static_cast<std::size_t>(off) * p.qkvz_stride;
                    const float* zsep_s = zsep_base ? (zsep_base + static_cast<std::size_t>(off) * v_dim) : nullptr;
                    const float* ba_s   = ba_base + static_cast<std::size_t>(off) * p.ba_stride;
                    const float* asep_s = asep_base ? (asep_base + static_cast<std::size_t>(off) * p.n_v_heads) : nullptr;
                    float*       out_s  = out_base + static_cast<std::size_t>(off) * v_dim;

                    if (sn >= 16u && p.conv_kernel <= 4u) {
                        dim3 cgrd((p.conv_dim + 255u) / 256u, (sn + 7u) / 8u);
                        si::gpu::k_gdn_conv1d_prefill<<<cgrd, 256u, 0, stream_->handle()>>>(
                            qkvz_s, p.qkvz_stride,
                            static_cast<const float*>(conv_w.native_handle()),
                            static_cast<const float*>(conv_state.native_handle()),
                            co_ptr, sn, p.conv_dim, p.conv_kernel);
                        st = check_launch();
                        if (!st) return st;
                        si::gpu::k_gdn_conv1d_state_upd<<<(p.conv_dim + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                            qkvz_s, p.qkvz_stride,
                            static_cast<float*>(conv_state.native_handle()),
                            sn, p.conv_dim, p.conv_kernel);
                        st = check_launch();
                        if (!st) return st;
                    } else {
                        si::gpu::k_gdn_conv1d<<<(p.conv_dim + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                            qkvz_s, p.qkvz_stride,
                            static_cast<const float*>(conv_w.native_handle()),
                            static_cast<float*>(conv_state.native_handle()),
                            co_ptr, sn, p.conv_dim, p.conv_kernel);
                        st = check_launch();
                        if (!st) return st;
                    }

                    const uint32_t n_chunks = (sn * R + 15u) >> 4u;
                    const std::size_t n_blk = static_cast<std::size_t>(p.n_v_heads) * n_chunks;
                    const std::size_t sz_w   = n_blk * 2048u * sizeof(__half);
                    const std::size_t sz_u0  = n_blk * 16u * p.head_v_dim * sizeof(__half);
                    const std::size_t sz_qd  = n_blk * 2048u * sizeof(__half);
                    const std::size_t sz_kd  = n_blk * 2048u * sizeof(__half);
                    const std::size_t sz_mqk = n_blk * 256u * sizeof(__half);
                    uint8_t* base = c16_base;
                    auto* d_w    = reinterpret_cast<__half*>(base);
                    auto* d_u0   = reinterpret_cast<__half*>(base + sz_w);
                    auto* d_qd   = reinterpret_cast<__half*>(base + sz_w + sz_u0);
                    auto* d_kd   = reinterpret_cast<__half*>(base + sz_w + sz_u0 + sz_qd);
                    auto* d_mqk  = reinterpret_cast<__half*>(base + sz_w + sz_u0 + sz_qd + sz_kd);
                    auto* d_gend = reinterpret_cast<float*>(base + ((sz_w + sz_u0 + sz_qd + sz_kd + sz_mqk + 15u) & ~std::size_t{15u}));

                    si::gpu::k_gdn_chunk16_prep<<<dim3(p.n_v_heads, n_chunks), 128u, 0, stream_->handle()>>>(
                        co_ptr, ba_s, p.ba_stride, asep_s,
                        a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
                        dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
                        d_w, d_u0, d_qd, d_kd, d_mqk, d_gend,
                        sn, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_v_dim,
                        p.a_is_neg_exp ? 1u : 0u, p.tiled_v_heads ? 1u : 0u, p.decay_min, 1u, R);
                    st = check_launch();
                    if (!st) return st;
                    if ((p.head_v_dim & 31u) == 0u) {
                        si::gpu::k_gdn_chunk16_recurrence_v32<<<dim3(p.n_v_heads, p.head_v_dim >> 5u), 256u, 0, stream_->handle()>>>(
                            d_w, d_u0, d_qd, d_kd, d_mqk, d_gend,
                            static_cast<float*>(ssm_state.native_handle()),
                            out_s, sn, p.n_v_heads, p.head_v_dim, R);
                    } else {
                        si::gpu::k_gdn_chunk16_recurrence<<<dim3(p.n_v_heads, p.head_v_dim >> 4u), 128u, 0, stream_->handle()>>>(
                            d_w, d_u0, d_qd, d_kd, d_mqk, d_gend,
                            static_cast<float*>(ssm_state.native_handle()),
                            out_s, sn, p.n_v_heads, p.head_v_dim, R);
                    }
                    st = check_launch();
                    if (!st) return st;
                    si::gpu::k_gdn_rmsnorm_gate<<<sn * p.n_v_heads, 128u, 0, stream_->handle()>>>(
                        out_s, qkvz_s, p.qkvz_stride, zsep_s,
                        norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr,
                        sn, p.conv_dim, p.n_v_heads, p.head_v_dim,
                        p.norm_eps, p.sigmoid_gate ? 1u : 0u, p.gate_before_norm ? 1u : 0u);
                    st = check_launch();
                    if (!st) return st;
                }
                return Status::ok();
            }
        }

        // Non-c16 fallback requires full-length co_ptr!
        if (gdn_slice_len < p.seq_len) {
            const std::size_t full_co = static_cast<std::size_t>(p.seq_len) * p.conv_dim * sizeof(float);
            if (!gdn_conv_out_ || gdn_conv_out_->size_bytes() < full_co) {
                auto b = allocate(full_co, MemDomain::DeviceLocal);
                if (!b) return b.status();
                gdn_conv_out_ = std::move(*b);
            }
            co_ptr = static_cast<float*>(gdn_conv_out_->native_handle());
        }
        if (p.seq_len >= 16u && p.conv_kernel <= 4u) {
            dim3 cgrd((p.conv_dim + 255u) / 256u, (p.seq_len + 7u) / 8u);
            si::gpu::k_gdn_conv1d_prefill<<<cgrd, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
                static_cast<const float*>(conv_w.native_handle()),
                static_cast<const float*>(conv_state.native_handle()),
                co_ptr, p.seq_len, p.conv_dim, p.conv_kernel);
            st = check_launch();
            if (!st) return st;
            si::gpu::k_gdn_conv1d_state_upd<<<(p.conv_dim + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
                static_cast<float*>(conv_state.native_handle()),
                p.seq_len, p.conv_dim, p.conv_kernel);
            st = check_launch();
            if (!st) return st;
        } else {
            si::gpu::k_gdn_conv1d<<<(p.conv_dim + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
                static_cast<const float*>(conv_w.native_handle()),
                static_cast<float*>(conv_state.native_handle()),
                co_ptr, p.seq_len, p.conv_dim, p.conv_kernel);
            st = check_launch();
            if (!st) return st;
        }

        {
            dim3 norm_grd(p.seq_len, (1u + R) * p.n_k_heads);
            si::gpu::k_gdn_l2norm_qk<<<norm_grd, 64u, 0, stream_->handle()>>>(
                co_ptr, p.seq_len, p.conv_dim, p.n_k_heads, p.head_k_dim, R);
            st = check_launch();
            if (!st) return st;
        }

        if (p.seq_len >= 8u && p.head_k_dim == 128u && (p.head_v_dim == 128u || p.head_v_dim == 64u)) {
            dim3 vt_grd(p.n_v_heads, p.head_v_dim >> 3u);
            si::gpu::k_gdn_recurrence_prefill_vtile<<<vt_grd, 128u, 0, stream_->handle()>>>(
                co_ptr,
                static_cast<const float*>(ba.native_handle()), p.ba_stride,
                alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr,
                a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
                dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
                static_cast<float*>(ssm_state.native_handle()),
                static_cast<float*>(out.native_handle()),
                p.seq_len, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_v_dim,
                p.a_is_neg_exp ? 1u : 0u, p.tiled_v_heads ? 1u : 0u, R, p.decay_min);
            st = check_launch();
            if (!st) return st;

            si::gpu::k_gdn_rmsnorm_gate<<<p.seq_len * p.n_v_heads, 128u, 0, stream_->handle()>>>(
                static_cast<float*>(out.native_handle()),
                static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
                z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr,
                norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr,
                p.seq_len, p.conv_dim, p.n_v_heads, p.head_v_dim,
                p.norm_eps, p.sigmoid_gate ? 1u : 0u, p.gate_before_norm ? 1u : 0u);
            return check_launch();
        }

        si::gpu::k_gdn_recurrence<<<p.n_v_heads, 256u, 0, stream_->handle()>>>(
            co_ptr,
            static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
            z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr,
            static_cast<const float*>(ba.native_handle()), p.ba_stride,
            alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr,
            a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
            dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
            norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr,
            static_cast<float*>(ssm_state.native_handle()),
            static_cast<float*>(out.native_handle()),
            p.seq_len, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_k_dim, p.head_v_dim,
            p.norm_eps, p.a_is_neg_exp ? 1u : 0u, p.sigmoid_gate ? 1u : 0u, p.tiled_v_heads ? 1u : 0u,
            R, p.decay_min, p.gate_before_norm ? 1u : 0u);
        return check_launch();
    }

    Status op_ple_gate_conv_add(Stream&,
                                const Buffer& k_proj, const Buffer& v_proj,
                                const Buffer& w_norm_key, const Buffer& w_norm_query,
                                const Buffer& w_norm_conv, const Buffer& w_conv1d,
                                Buffer& conv_hist, Buffer& h_stream,
                                const PleGpuParams& p) override {
        if (p.seq_len == 0 || p.hidden_dim == 0 || p.hc_count == 0) return Status::ok();
        const uint32_t hlen = (p.conv_width > 1u) ? (p.conv_width - 1u) * p.dilation : 0u;
        if (hlen > 32u) return Status::unimplemented("cuda op_ple_gate_conv_add hist_len > 32");
        cudaSetDevice(dev_id_);
        const uint32_t hn = p.hc_count * p.hidden_dim;
        const std::size_t buf_bytes = (static_cast<std::size_t>(p.seq_len) * hn * sizeof(float) + 255u) & ~std::size_t{255u};
        float* gv_ptr = nullptr;
        float* gvn_ptr = nullptr;
        if (p.seq_len > 12u && !capturing_graph_) {
            if (!phase_arena_ || phase_arena_->size_bytes() < 2u * buf_bytes) {
                phase_arena_.reset();
                auto b = allocate(2u * buf_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                phase_arena_ = std::move(*b);
            }
            auto* ab = static_cast<uint8_t*>(phase_arena_->native_handle());
            gv_ptr  = reinterpret_cast<float*>(ab);
            gvn_ptr = reinterpret_cast<float*>(ab + buf_bytes);
        } else {
            const std::size_t alloc_ple_b = (p.seq_len <= 12u)
                ? std::max<std::size_t>(buf_bytes, static_cast<std::size_t>(12u) * p.hc_count * p.hidden_dim * sizeof(float))
                : buf_bytes;
            if (!ple_gv_ || ple_gv_->size_bytes() < buf_bytes) {
                auto b = allocate(alloc_ple_b, MemDomain::DeviceLocal);
                if (!b) return b.status();
                ple_gv_ = std::move(*b);
            }
            if (!ple_gvn_ || ple_gvn_->size_bytes() < buf_bytes) {
                auto b = allocate(alloc_ple_b, MemDomain::DeviceLocal);
                if (!b) return b.status();
                ple_gvn_ = std::move(*b);
            }
            gv_ptr  = static_cast<float*>(ple_gv_->native_handle());
            gvn_ptr = static_cast<float*>(ple_gvn_->native_handle());
        }
        dim3 g1(p.seq_len, p.hc_count);
        si::gpu::k_ple_gate<<<g1, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(k_proj.native_handle()),
            static_cast<const float*>(v_proj.native_handle()),
            static_cast<const float*>(h_stream.native_handle()),
            static_cast<const float*>(w_norm_key.native_handle()),
            static_cast<const float*>(w_norm_query.native_handle()),
            static_cast<const float*>(w_norm_conv.native_handle()),
            gv_ptr, gvn_ptr, p.seq_len, p.hidden_dim, p.hc_count, p.rms_eps, p.add_one ? 1u : 0u);
        Status st = check_launch();
        if (!st) return st;
        si::gpu::k_ple_conv_add<<<(hn + 255u) / 256u, 256u, 0, stream_->handle()>>>(
            gv_ptr, gvn_ptr,
            static_cast<const float*>(w_conv1d.native_handle()),
            static_cast<float*>(conv_hist.native_handle()),
            static_cast<float*>(h_stream.native_handle()),
            p.seq_len, hn, p.conv_width, p.dilation);
        return check_launch();
    }

    Status op_moe_fused_ffn(Stream&,
                            const Buffer& x, const Buffer& router_logits,
                            const Buffer& gate_exps, const Buffer& up_exps,
                            const Buffer& down_exps, Buffer& out,
                            const MoeFusedParams& p,
                            const Buffer* shexp_gate = nullptr,
                            const Buffer* shexp_up = nullptr,
                            const Buffer* shexp_down = nullptr,
                            const Buffer* shexp_gate_inp = nullptr,
                            const Buffer* router_bias = nullptr,
                            const Buffer* expert_slot_map = nullptr,
                            const Buffer* host_up_exps = nullptr,
                            const Buffer* host_down_exps = nullptr,
                            void* cputail_slot_dev = nullptr,
                            uint32_t* cputail_dseq = nullptr,
                            uint32_t* cputail_hits = nullptr,
                            const Buffer* host_gate_exps = nullptr) override {
        (void)expert_slot_map; (void)host_up_exps; (void)host_down_exps; (void)host_gate_exps;
        (void)cputail_slot_dev; (void)cputail_dseq; (void)cputail_hits;
        if (p.M == 0 || p.H == 0 || p.FF == 0 || p.num_experts == 0 || p.top_k == 0) return Status::ok();
        ScopedEv ev_guard(*this, 4, p.M == prof_m_);
        if (!p.preselected_topk && p.num_experts > 512u) {
            return Status::unimplemented("cuda op_moe_fused_ffn num_experts > 512");
        }
        if (p.preselected_topk && router_bias == nullptr) {
            return Status::invalid_argument("cuda op_moe_fused_ffn preselected_topk requires top_weights in router_bias");
        }
        const bool want_shexp = (shexp_gate != nullptr && shexp_up != nullptr &&
                                 shexp_down != nullptr && p.shexp_ff > 0u);
        if (want_shexp) {
            if (p.M > 12u || p.shexp_dtype != DType::Q8_0 ||
                (p.M == 1u ? (p.shexp_ff > 1024u) : (p.shexp_ff > 512u)) ||
                (p.shexp_ff & 31u) != 0u || (p.H & 31u) != 0u) {
                return Status::unimplemented("cuda op_moe_fused_ffn fused shexp requires M<=12, Q8_0");
            }
        }
        cudaSetDevice(dev_id_);

        static const bool disable_fp4_moe_alloc = []() {
            const char* e = std::getenv("SI_DISABLE_NVFP4_MOE");
            return e && e[0] == '1';
        }();
        const uint32_t max_grouped_e_alloc = p.preselected_topk ? 4096u : 512u;
        const bool skip_f32_act_alloc =
            has_fp4_mma_ && !disable_fp4_moe_alloc && !want_shexp && (p.M >= 64u) && !capturing_graph_ &&
            (p.num_experts <= max_grouped_e_alloc) && ((p.H & 255u) == 0u) && ((p.FF & 63u) == 0u) &&
            (p.non_gated ? (p.up_dtype == DType::MXFP4 && (p.FF & 127u) == 0u)
                         : (p.FF <= 512u && si::gpu::moe_dtype_supports_grouped(p.gate_dtype) &&
                            p.gate_dtype != DType::MXFP4 && p.gate_dtype != DType::NVFP4 &&
                            si::gpu::moe_dtype_supports_grouped(p.up_dtype) &&
                            p.up_dtype != DType::MXFP4 && p.up_dtype != DType::NVFP4 &&
                            si::gpu::moe_dtype_supports_grouped(p.down_dtype) && p.down_dtype != DType::NVFP4));

        const std::size_t act_bytes = static_cast<std::size_t>(p.M) * p.top_k * p.FF * sizeof(float);
        float* act_ptr = nullptr;
        if (!skip_f32_act_alloc) {
            if (p.M > 12u && !capturing_graph_) {
                if (!phase_arena_ || phase_arena_->size_bytes() < act_bytes) {
                    phase_arena_.reset();
                    auto b = allocate(act_bytes, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    phase_arena_ = std::move(*b);
                }
                act_ptr = static_cast<float*>(phase_arena_->native_handle());
            } else {
                const std::size_t alloc_act_b = std::max<std::size_t>(
                    act_bytes, static_cast<std::size_t>(12u) * p.top_k * p.FF * sizeof(float));
                if (!moe_act_ || moe_act_->size_bytes() < act_bytes) {
                    auto b = allocate(alloc_act_b, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    moe_act_ = std::move(*b);
                }
                act_ptr = static_cast<float*>(moe_act_->native_handle());
            }
        }

        const int32_t* top_ids = nullptr;
        const float* top_w = nullptr;
        Status st = Status::ok();
        if (p.preselected_topk) {
            top_ids = static_cast<const int32_t*>(router_logits.native_handle());
            top_w   = static_cast<const float*>(router_bias->native_handle());
        } else {
            const std::size_t ids_bytes = static_cast<std::size_t>(p.M) * p.top_k * sizeof(int32_t);
            const std::size_t w_bytes   = static_cast<std::size_t>(p.M) * p.top_k * sizeof(float);
            const std::size_t alloc_ids = (p.M <= 12u) ? std::max<std::size_t>(ids_bytes, static_cast<std::size_t>(12u) * p.top_k * sizeof(int32_t)) : ids_bytes;
            const std::size_t alloc_w   = (p.M <= 12u) ? std::max<std::size_t>(w_bytes,   static_cast<std::size_t>(12u) * p.top_k * sizeof(float))   : w_bytes;
            if (!moe_top_ids_ || moe_top_ids_->size_bytes() < ids_bytes) {
                auto b = allocate(alloc_ids, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_top_ids_ = std::move(*b);
            }
            if (!moe_top_w_ || moe_top_w_->size_bytes() < w_bytes) {
                auto b = allocate(alloc_w, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_top_w_ = std::move(*b);
            }
            auto* tids_mut = static_cast<int32_t*>(moe_top_ids_->native_handle());
            auto* tw_mut   = static_cast<float*>(moe_top_w_->native_handle());
            if (p.sigmoid_gating) {
                si::gpu::k_moe_topk_sigmoid<<<p.M, 256u, 0, stream_->handle()>>>(
                    static_cast<const float*>(router_logits.native_handle()),
                    router_bias ? static_cast<const float*>(router_bias->native_handle()) : nullptr,
                    tids_mut, tw_mut, p.M, p.num_experts, p.top_k,
                    p.norm_topk_prob ? 1u : 0u, p.router_bias_on_logits ? 1u : 0u, p.weights_scale,
                    p.ep_start, p.ep_count);
            } else {
                const float* ps_ptr = (p.post_topk_expert_scale && router_bias)
                                          ? static_cast<const float*>(router_bias->native_handle()) : nullptr;
                if (p.M == 1u && p.num_experts <= 256u) {
                    si::gpu::k_moe_topk_softmax_m1_warp<<<1u, 32u, 0, stream_->handle()>>>(
                        static_cast<const float*>(router_logits.native_handle()),
                        tids_mut, tw_mut, p.num_experts, p.top_k, p.norm_topk_prob ? 1u : 0u, ps_ptr,
                        p.ep_start, p.ep_count);
                } else {
                    si::gpu::k_moe_topk_softmax<<<p.M, 256u, 0, stream_->handle()>>>(
                        static_cast<const float*>(router_logits.native_handle()),
                        tids_mut, tw_mut, p.M, p.num_experts, p.top_k, p.norm_topk_prob ? 1u : 0u, ps_ptr,
                        p.ep_start, p.ep_count);
                }
            }
            st = check_launch();
            if (!st) return st;
            top_ids = tids_mut;
            top_w   = tw_mut;
        }

        auto uses_q8_1 = [](DType dt, int rad_ty) {
            return dt == DType::MXFP4 || (rad_ty >= RAD_GG_Q4_0 && rad_ty <= RAD_GG_IQ4_XS) || (rad_ty == RAD_GG_IQ3_XXS);
        };
        const int g_rad = si::gpu::dtype_to_rad_ggml(p.gate_dtype);
        const int u_rad = si::gpu::dtype_to_rad_ggml(p.up_dtype);
        const int d_rad = si::gpu::dtype_to_rad_ggml(p.down_dtype);

        static const bool disable_fp4_moe_pre = []() {
            const char* e = std::getenv("SI_DISABLE_NVFP4_MOE");
            return e && e[0] == '1';
        }();
        const uint32_t max_grouped_e = p.preselected_topk ? 4096u : 512u;
        const bool nvfp4_grouped = !p.non_gated && p.gate_dtype == DType::NVFP4 &&
                                   p.up_dtype == DType::NVFP4 && p.down_dtype == DType::NVFP4 &&
                                   ((p.H & 63u) == 0u) && ((p.FF & 63u) == 0u);
        const bool likely_fp4_moe =
            has_fp4_mma_ && !disable_fp4_moe_pre && !want_shexp && (p.M >= 64u) &&
            (p.num_experts <= max_grouped_e) && ((p.H & 255u) == 0u) && ((p.FF & 63u) == 0u) &&
            (p.non_gated ? (p.up_dtype == DType::MXFP4 && (p.FF & 127u) == 0u)
                         : (p.FF <= 512u && si::gpu::moe_dtype_supports_grouped(p.gate_dtype) &&
                            p.gate_dtype != DType::MXFP4 && p.gate_dtype != DType::NVFP4 &&
                            si::gpu::moe_dtype_supports_grouped(p.up_dtype) &&
                            p.up_dtype != DType::MXFP4 && p.up_dtype != DType::NVFP4 &&
                            si::gpu::moe_dtype_supports_grouped(p.down_dtype) && p.down_dtype != DType::NVFP4));

        RadGgmlQ8_1* x_q8_ptr = nullptr;
        if (!likely_fp4_moe && (uses_q8_1(p.gate_dtype, g_rad) || uses_q8_1(p.up_dtype, u_rad) || want_shexp) && (p.H & 31u) == 0u) {
            const uint32_t slabs = p.M * (p.H >> 5u);
            const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
            const std::size_t q8_alloc = (p.M <= 12u)
                ? std::max<std::size_t>(q8_b, static_cast<std::size_t>(12u) * (p.H >> 5u) * sizeof(RadGgmlQ8_1))
                : q8_b;
            if (!q8_act_ || q8_act_->size_bytes() < q8_b) {
                auto b = allocate(q8_alloc, MemDomain::DeviceLocal);
                if (b) q8_act_ = std::move(*b);
            }
            if (q8_act_) {
                x_q8_ptr = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
                si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(x.native_handle()), x_q8_ptr, slabs);
            }
        }

        static const bool enable_small_dedup_early = []() {
            const char* e = std::getenv("SI_DISABLE_SMALL_DEDUP_MOE");
            return !(e && e[0] == '1');
        }();
        static const uint32_t small_dedup_min_m = []() {
            const char* e = std::getenv("SI_SMALL_DEDUP_MIN_M");
            int v = e ? std::atoi(e) : 4;
            return (v >= 2 && v <= 7) ? static_cast<uint32_t>(v) : 4u;
        }();
        const bool prefer_small_dedup = enable_small_dedup_early && !p.non_gated &&
                                        p.M >= small_dedup_min_m && p.M <= 7u && (p.M * p.top_k) <= 96u;
        const bool can_grouped =
            (p.M >= 8u) && !prefer_small_dedup && (p.num_experts <= max_grouped_e) &&
            ((p.H & 31u) == 0u) && ((p.FF & 31u) == 0u) &&
            (nvfp4_grouped || likely_fp4_moe || x_q8_ptr != nullptr) &&
            (p.non_gated ? (p.up_dtype == DType::MXFP4)
                         : (si::gpu::moe_dtype_supports_grouped(p.gate_dtype) &&
                            p.gate_dtype != DType::MXFP4 &&
                            si::gpu::moe_dtype_supports_grouped(p.up_dtype) &&
                            p.up_dtype != DType::MXFP4)) &&
            si::gpu::moe_dtype_supports_grouped(p.down_dtype);

        if (can_grouped) {
            const uint32_t eff_E = (p.ep_count > 0u) ? p.ep_count : p.num_experts;
            const uint32_t n_pairs = p.M * p.top_k;
            const std::size_t off_bytes = std::max<std::size_t>(
                static_cast<std::size_t>(eff_E + 1u) * sizeof(uint32_t), 512u * sizeof(uint32_t));
            const std::size_t sp_bytes  = static_cast<std::size_t>(n_pairs) * sizeof(int32_t);
            const std::size_t alloc_sp  = (p.M <= 12u)
                ? std::max<std::size_t>(sp_bytes, static_cast<std::size_t>(12u) * p.top_k * sizeof(int32_t))
                : sp_bytes;
            if (!moe_exp_off_ || moe_exp_off_->size_bytes() < off_bytes) {
                auto b = allocate(off_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_exp_off_ = std::move(*b);
            }
            if (!moe_sorted_pair_ || moe_sorted_pair_->size_bytes() < sp_bytes) {
                auto b = allocate(alloc_sp, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_sorted_pair_ = std::move(*b);
            }
            auto* exp_off_ptr = static_cast<uint32_t*>(moe_exp_off_->native_handle());
            auto* sp_ptr      = static_cast<int32_t*>(moe_sorted_pair_->native_handle());

            if (eff_E > 512u) {
                si::gpu::k_moe_group_by_expert_large<<<1u, 256u, 0, stream_->handle()>>>(
                    top_ids, exp_off_ptr, sp_ptr, n_pairs, eff_E);
            } else {
                si::gpu::k_moe_group_by_expert<<<1u, 256u, 0, stream_->handle()>>>(
                    top_ids, exp_off_ptr, sp_ptr, n_pairs, eff_E);
            }
            st = check_launch();
            if (!st) return st;

            static const bool disable_fp4_moe = []() {
                const char* e = std::getenv("SI_DISABLE_NVFP4_MOE");
                return e && e[0] == '1';
            }();
            if (nvfp4_grouped) {
                const std::size_t gu_rb = dtype_nbytes(DType::NVFP4, p.H);
                const std::size_t gu_eb = static_cast<std::size_t>(p.FF) * gu_rb;
                const std::size_t dn_rb = dtype_nbytes(DType::NVFP4, p.FF);
                const std::size_t dn_eb = static_cast<std::size_t>(p.H) * dn_rb;
                const uint64_t eff_e = p.preselected_topk ? std::min<uint64_t>(eff_E, 128u) : static_cast<uint64_t>(eff_E);
                if (has_tensor_cores_ && has_int8_mma_ && p.M >= 16u &&
                    static_cast<uint64_t>(p.M) * p.top_k >= eff_e * 3u) {
                    dim3 grd_gu((p.FF + 63u) / 64u, eff_E, 1u);
                    si::gpu::k_moe_grouped_nvfp4_f16_tc_gate_up<<<grd_gu, 256u, 0, stream_->handle()>>>(
                        static_cast<const float*>(x.native_handle()), exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, p.H, p.FF, p.top_k, gu_rb, gu_eb, p.gelu ? 1u : 0u);
                    st = check_launch();
                    if (!st) return st;
                    if (!p.accumulate_out) {
                        cudaMemsetAsync(out.native_handle(), 0,
                                        static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                        stream_->handle());
                    }
                    dim3 grd_dn((p.H + 63u) / 64u, eff_E, 1u);
                    si::gpu::k_moe_grouped_nvfp4_f16_tc_down<<<grd_dn, 256u, 0, stream_->handle()>>>(
                        act_ptr, exp_off_ptr, sp_ptr, top_w,
                        static_cast<const uint8_t*>(down_exps.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.H, p.FF, p.top_k, dn_rb, dn_eb);
                    return check_launch();
                }
                dim3 grd_gu((p.FF + 3u) / 4u, eff_E, 1u);
                si::gpu::k_moe_grouped_gate_up_act_nvfp4<<<grd_gu, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(x.native_handle()), exp_off_ptr, sp_ptr,
                    static_cast<const uint8_t*>(gate_exps.native_handle()),
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    act_ptr, p.H, p.FF, p.top_k, gu_rb, gu_eb, p.gelu ? 1u : 0u);
                st = check_launch();
                if (!st) return st;
                if (!p.accumulate_out) {
                    cudaMemsetAsync(out.native_handle(), 0,
                                    static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                    stream_->handle());
                }
                dim3 grd_dn((p.H + 3u) / 4u, eff_E, 1u);
                si::gpu::k_moe_grouped_down_scatter_nvfp4<<<grd_dn, 128u, 0, stream_->handle()>>>(
                    act_ptr, exp_off_ptr, sp_ptr, top_w,
                    static_cast<const uint8_t*>(down_exps.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.H, p.FF, p.top_k, dn_rb, dn_eb);
                return check_launch();
            }

            const bool use_fp4_moe = has_fp4_mma_ && !disable_fp4_moe && (p.M >= 64u) &&
                                     ((p.H & 255u) == 0u) && ((p.FF & 63u) == 0u);

            bool fused_act_fp4 = false;
            uint32_t* fused_a_fp4_ptr = nullptr;
            uint32_t* fused_a_sf_ptr  = nullptr;
            if (p.non_gated) {
                const std::size_t rb = dtype_nbytes(DType::MXFP4, p.H);
                const std::size_t eb = static_cast<std::size_t>(p.FF) * rb;
                if (use_fp4_moe && (p.FF & 127u) == 0u) {
                    const std::size_t x_fp4_b = static_cast<std::size_t>(p.M) * (p.H >> 1u);
                    const std::size_t x_sf_b  = static_cast<std::size_t>(p.M) * (p.H >> 6u) * sizeof(uint32_t);
                    if (!nvfp4_a_ || nvfp4_a_->size_bytes() < x_fp4_b) {
                        auto b = allocate(x_fp4_b, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        nvfp4_a_ = std::move(*b);
                    }
                    if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < x_sf_b) {
                        auto b = allocate(x_sf_b, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        nvfp4_a_sf_ = std::move(*b);
                    }
                    auto* x_fp4_ptr = static_cast<uint32_t*>(nvfp4_a_->native_handle());
                    auto* x_sf_ptr  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
                    const uint32_t x_blks = p.M * (p.H >> 5u);
                    si::gpu::k_f32_to_mxfp4_rowmajor<<<(x_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                        static_cast<const float*>(x.native_handle()), x_fp4_ptr, x_sf_ptr, p.M, p.H);
                    dim3 grd((p.FF + 63u) / 64u, eff_E, 1u);
                    const uint32_t a_rows = p.M * p.top_k;
                    const std::size_t a_fp4_b = (static_cast<std::size_t>(a_rows) * (p.FF >> 1u) + 255u) & ~std::size_t{255u};
                    const std::size_t a_sf_b  = (static_cast<std::size_t>(a_rows) * (p.FF >> 6u) * sizeof(uint32_t) + 255u) & ~std::size_t{255u};
                    const std::size_t need_act_arena = a_fp4_b + a_sf_b;
                    if (!phase_arena_ || phase_arena_->size_bytes() < need_act_arena) {
                        phase_arena_.reset();
                        auto b = allocate(need_act_arena, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        phase_arena_ = std::move(*b);
                    }
                    auto* arena_b   = static_cast<uint8_t*>(phase_arena_->native_handle());
                    auto* a_fp4_ptr = reinterpret_cast<uint32_t*>(arena_b);
                    auto* a_sf_ptr  = reinterpret_cast<uint32_t*>(arena_b + a_fp4_b);
                    si::gpu::k_moe_grouped_mxfp4_mma_up_relu_sqr<<<grd, 256u, 0, stream_->handle()>>>(
                        x_fp4_ptr, x_sf_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        nullptr, a_fp4_ptr, a_sf_ptr, p.H, p.FF, p.top_k, rb, eb, p.relu_clamp);
                    st = check_launch();
                    if (!st) return st;
                    if (!p.accumulate_out) {
                        cudaMemsetAsync(out.native_handle(), 0,
                                        static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                        stream_->handle());
                    }
                    const std::size_t drb = dtype_nbytes(DType::MXFP4, p.FF);
                    const std::size_t deb = static_cast<std::size_t>(p.H) * drb;
                    dim3 dgrd((p.H + 63u) / 64u, eff_E, 1u);
                    si::gpu::k_moe_grouped_mxfp4_mma_down<<<dgrd, 256u, 0, stream_->handle()>>>(
                        a_fp4_ptr, a_sf_ptr, exp_off_ptr, sp_ptr, top_w,
                        static_cast<const uint8_t*>(down_exps.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.H, p.FF, p.top_k, drb, deb);
                    return check_launch();
                }
                dim3 grd((p.FF + 3u) / 4u, eff_E, 1u);
                si::gpu::k_moe_grouped_up_relu_sqr_mxfp4<<<grd, 128u, 0, stream_->handle()>>>(
                    x_q8_ptr, exp_off_ptr, sp_ptr,
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    act_ptr, p.H, p.FF, p.top_k, rb, eb, p.relu_clamp);
            } else {
                bool did_gu = false;
                if (use_fp4_moe) {
                    const std::size_t x_fp4_b = static_cast<std::size_t>(p.M) * (p.H >> 1u);
                    const std::size_t x_sf_b  = static_cast<std::size_t>(p.M) * (p.H >> 6u) * sizeof(uint32_t);
                    if (!nvfp4_a_ || nvfp4_a_->size_bytes() < x_fp4_b) {
                        auto b = allocate(x_fp4_b, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        nvfp4_a_ = std::move(*b);
                    }
                    if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < x_sf_b) {
                        auto b = allocate(x_sf_b, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        nvfp4_a_sf_ = std::move(*b);
                    }
                    auto* x_fp4_ptr = static_cast<uint32_t*>(nvfp4_a_->native_handle());
                    auto* x_sf_ptr  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
                    const uint32_t x_blks = p.M * (p.H >> 4u);
                    si::gpu::k_f32_to_nvfp4_rowmajor<<<(x_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                        static_cast<const float*>(x.native_handle()), x_fp4_ptr, x_sf_ptr, p.M, p.H);
                    if (p.FF <= 512u && p.down_dtype != DType::MXFP4 && (p.FF & 63u) == 0u) {
                        const uint32_t a_rows = p.M * p.top_k;
                        const std::size_t a_fp4_b = static_cast<std::size_t>(a_rows) * (p.FF >> 1u);
                        const std::size_t a_sf_b  = static_cast<std::size_t>(a_rows) * (p.FF >> 6u) * sizeof(uint32_t);
                        if (!nvfp4_b_ || nvfp4_b_->size_bytes() < a_fp4_b) {
                            auto b = allocate(a_fp4_b, MemDomain::DeviceLocal);
                            if (b) nvfp4_b_ = std::move(*b);
                        }
                        if (!nvfp4_b_sf_ || nvfp4_b_sf_->size_bytes() < a_sf_b) {
                            auto b = allocate(a_sf_b, MemDomain::DeviceLocal);
                            if (b) nvfp4_b_sf_ = std::move(*b);
                        }
                        if (nvfp4_b_ && nvfp4_b_sf_ && nvfp4_b_->size_bytes() >= a_fp4_b && nvfp4_b_sf_->size_bytes() >= a_sf_b) {
                            fused_a_fp4_ptr = static_cast<uint32_t*>(nvfp4_b_->native_handle());
                            fused_a_sf_ptr  = static_cast<uint32_t*>(nvfp4_b_sf_->native_handle());
                        }
                    }
                    did_gu = si::gpu::launch_moe_grouped_nvfp4_mma_gate_up(
                        p.gate_dtype, p.up_dtype, stream_->handle(),
                        x_fp4_ptr, x_sf_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, eff_E, p.H, p.FF, p.top_k, p.gelu,
                        fused_a_fp4_ptr, fused_a_sf_ptr);
                    if (did_gu && fused_a_fp4_ptr && fused_a_sf_ptr) fused_act_fp4 = true;
                }
                if (!did_gu && has_int8_mma_ && p.M >= 64u) {
                    did_gu = si::gpu::launch_moe_grouped_int8_mma_gate_up(
                        p.gate_dtype, p.up_dtype, stream_->handle(),
                        x_q8_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, eff_E, p.H, p.FF, p.top_k, p.gelu);
                }
                if (!did_gu && p.gate_dtype == p.up_dtype) {
                    did_gu = si::gpu::launch_moe_grouped_gate_up_act(
                        p.gate_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, eff_E, p.H, p.FF, p.top_k, p.gelu);
                }
                if (!did_gu && p.H == 2048u && p.gate_dtype == DType::IQ3_XXS && p.up_dtype == DType::IQ4_XS) {
                    const std::size_t g_rb = dtype_nbytes(DType::IQ3_XXS, 2048u);
                    const std::size_t g_eb = static_cast<std::size_t>(p.FF) * g_rb;
                    const std::size_t u_rb = dtype_nbytes(DType::IQ4_XS, 2048u);
                    const std::size_t u_eb = static_cast<std::size_t>(p.FF) * u_rb;
                    dim3 grd((p.FF + 7u) / 8u, eff_E, 1u);
                    si::gpu::k_moe_grouped_gate_up_mixed_h2048<RAD_GG_IQ3_XXS, RAD_GG_IQ4_XS>
                        <<<grd, 256u, 0, stream_->handle()>>>(
                            x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(gate_exps.native_handle()),
                            static_cast<const uint8_t*>(up_exps.native_handle()),
                            act_ptr, p.FF, p.top_k, g_rb, g_eb, u_rb, u_eb, p.gelu ? 1u : 0u);
                    did_gu = true;
                }
                if (!did_gu) {
                    if (!moe_gate_tmp_ || moe_gate_tmp_->size_bytes() < act_bytes) {
                        auto b = allocate(act_bytes, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        moe_gate_tmp_ = std::move(*b);
                    }
                    auto* g_ptr = static_cast<float*>(moe_gate_tmp_->native_handle());
                    if (!si::gpu::launch_moe_grouped_single_proj(
                            p.gate_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(gate_exps.native_handle()),
                            g_ptr, nullptr, eff_E, p.H, p.FF, p.top_k, false, false)) {
                        return Status::unimplemented("cuda grouped MoE unsupported gate dtype");
                    }
                    st = check_launch();
                    if (!st) return st;
                    if (!si::gpu::launch_moe_grouped_single_proj(
                            p.up_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(up_exps.native_handle()),
                            act_ptr, g_ptr, eff_E, p.H, p.FF, p.top_k, true, p.gelu)) {
                        return Status::unimplemented("cuda grouped MoE unsupported up dtype");
                    }
                }
            }
            st = check_launch();
            if (!st) return st;

            if (use_fp4_moe && p.FF <= 512u && p.down_dtype != DType::MXFP4) {
                uint32_t* a_fp4_ptr = nullptr;
                uint32_t* a_sf_ptr  = nullptr;
                if (!p.non_gated && fused_act_fp4 && fused_a_fp4_ptr && fused_a_sf_ptr) {
                    a_fp4_ptr = fused_a_fp4_ptr;
                    a_sf_ptr  = fused_a_sf_ptr;
                } else {
                    const uint32_t a_rows = p.M * p.top_k;
                    const std::size_t a_fp4_b = static_cast<std::size_t>(a_rows) * (p.FF >> 1u);
                    const std::size_t a_sf_b  = static_cast<std::size_t>(a_rows) * (p.FF >> 6u) * sizeof(uint32_t);
                    if (!nvfp4_a_ || nvfp4_a_->size_bytes() < a_fp4_b) {
                        auto b = allocate(a_fp4_b, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        nvfp4_a_ = std::move(*b);
                    }
                    if (!nvfp4_a_sf_ || nvfp4_a_sf_->size_bytes() < a_sf_b) {
                        auto b = allocate(a_sf_b, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        nvfp4_a_sf_ = std::move(*b);
                    }
                    a_fp4_ptr = static_cast<uint32_t*>(nvfp4_a_->native_handle());
                    a_sf_ptr  = static_cast<uint32_t*>(nvfp4_a_sf_->native_handle());
                    const uint32_t a_blks = a_rows * (p.FF >> 4u);
                    si::gpu::k_f32_to_nvfp4_rowmajor<<<(a_blks + 255u) / 256u, 256u, 0, stream_->handle()>>>(
                        act_ptr, a_fp4_ptr, a_sf_ptr, a_rows, p.FF);
                }
                if (!p.accumulate_out) {
                    cudaMemsetAsync(out.native_handle(), 0,
                                    static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                    stream_->handle());
                }
                if (si::gpu::launch_moe_grouped_nvfp4_mma_down(
                        p.down_dtype, stream_->handle(), a_fp4_ptr, a_sf_ptr, exp_off_ptr, sp_ptr, top_w,
                        static_cast<const uint8_t*>(down_exps.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        eff_E, p.H, p.FF, p.top_k)) {
                    return check_launch();
                }
            }

            const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
            const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
            if (!moe_q8_act_ || moe_q8_act_->size_bytes() < q8_b) {
                auto b = allocate(q8_b, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_q8_act_ = std::move(*b);
            }
            auto* act_q8_ptr = static_cast<RadGgmlQ8_1*>(moe_q8_act_->native_handle());
            si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                act_ptr, act_q8_ptr, slabs);
            st = check_launch();
            if (!st) return st;

            if (!p.accumulate_out) {
                cudaMemsetAsync(out.native_handle(), 0,
                                static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                stream_->handle());
            }
            const bool did_imma_dn = (has_int8_mma_ && p.M >= 64u) &&
                si::gpu::launch_moe_grouped_int8_mma_down(
                    p.down_dtype, stream_->handle(), act_q8_ptr, exp_off_ptr, sp_ptr, top_w,
                    static_cast<const uint8_t*>(down_exps.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    eff_E, p.H, p.FF, p.top_k);
            if (!did_imma_dn && !si::gpu::launch_moe_grouped_down_scatter(
                    p.down_dtype, stream_->handle(), act_q8_ptr, exp_off_ptr, sp_ptr, top_w,
                    static_cast<const uint8_t*>(down_exps.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    eff_E, p.H, p.FF, p.top_k)) {
                return Status::unimplemented("cuda grouped MoE unsupported down dtype");
            }
            st = check_launch();
            if (!st) return st;
            if (!want_shexp) return Status::ok();
        } else {

        RadGgmlQ8_1* act_q8_ptr = nullptr;
        if (uses_q8_1(p.down_dtype, d_rad) && (p.FF & 31u) == 0u) {
            const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
            const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
            const std::size_t q8_alloc = (p.M <= 12u)
                ? std::max<std::size_t>(q8_b, static_cast<std::size_t>(12u) * p.top_k * (p.FF >> 5u) * sizeof(RadGgmlQ8_1))
                : q8_b;
            if (!moe_q8_act_ || moe_q8_act_->size_bytes() < q8_b) {
                auto b = allocate(q8_alloc, MemDomain::DeviceLocal);
                if (b) moe_q8_act_ = std::move(*b);
            }
            if (moe_q8_act_) act_q8_ptr = static_cast<RadGgmlQ8_1*>(moe_q8_act_->native_handle());
        }

        // Small-batch (2 <= M <= 6) deduplicated-expert path ON by default (opt-out via SI_DISABLE_SMALL_DEDUP_MOE=1)
        static const bool enable_small_dedup = []() {
            const char* e = std::getenv("SI_DISABLE_SMALL_DEDUP_MOE");
            return !(e && e[0] == '1');
        }();
        bool did_small_dedup = false;
        if (enable_small_dedup && !p.non_gated && p.M >= small_dedup_min_m && p.M <= 6u && (p.M * p.top_k) <= 96u &&
            x_q8_ptr != nullptr && act_q8_ptr != nullptr &&
            (p.H & 31u) == 0u && (p.FF & 31u) == 0u) {
            const uint32_t np = p.M * p.top_k;
            const std::size_t sm_bytes = 512u * sizeof(uint32_t); // UniqEid[96]+UniqOff[97]+UniqPairs[96]+UniqCnt[1]
            if (!moe_exp_off_ || moe_exp_off_->size_bytes() < sm_bytes) {
                auto b = allocate(sm_bytes, MemDomain::DeviceLocal);
                if (b) moe_exp_off_ = std::move(*b);
            }
            if (moe_exp_off_) {
                auto* base = static_cast<uint32_t*>(moe_exp_off_->native_handle());
                int32_t*  u_eid   = reinterpret_cast<int32_t*>(base);
                uint32_t* u_off   = base + 128u;
                int32_t*  u_pairs = reinterpret_cast<int32_t*>(base + 256u);
                uint32_t* u_cnt   = base + 384u;
                si::gpu::k_moe_small_group_uniq<<<1u, 32u, 0, stream_->handle()>>>(
                    top_ids, u_eid, u_off, u_pairs, u_cnt, np);
                if (si::gpu::launch_moe_small_gate_up_mixed(
                        p.gate_dtype, p.up_dtype, stream_->handle(),
                        x_q8_ptr, u_eid, u_off, u_pairs, u_cnt,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, p.M, p.H, p.FF, p.top_k, p.gelu)) {
                    st = check_launch();
                    if (!st) return st;
                    const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
                    si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                        act_ptr, act_q8_ptr, slabs);
                    if (!p.accumulate_out) {
                        cudaMemsetAsync(out.native_handle(), 0,
                                        static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                        stream_->handle());
                    }
                    if (si::gpu::launch_moe_small_down(
                            p.down_dtype, stream_->handle(), act_q8_ptr,
                            u_eid, u_off, u_pairs, u_cnt, top_w,
                            static_cast<const uint8_t*>(down_exps.native_handle()),
                            static_cast<float*>(out.native_handle()),
                            p.M, p.H, p.FF, p.top_k)) {
                        st = check_launch();
                        if (!st) return st;
                        did_small_dedup = true;
                    }
                }
            }
        }
        bool did_fused_mxfp4_up_q8 = false;
        if (did_small_dedup) {
            // Skip duplicate non-grouped fallback!
        } else if (p.non_gated) {
            if (p.up_dtype == DType::MXFP4 && act_q8_ptr &&
                si::gpu::launch_moe_up_relu_sqr_q8_mxfp4(
                    stream_->handle(), x_q8_ptr, top_ids,
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    act_q8_ptr, p.M, p.H, p.FF, p.top_k, p.relu_clamp)) {
                did_fused_mxfp4_up_q8 = true;
            } else if (!si::gpu::launch_moe_up_relu_sqr(p.up_dtype, stream_->handle(),
                                                        static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                                        top_ids, static_cast<const uint8_t*>(up_exps.native_handle()),
                                                        act_ptr, p.M, p.H, p.FF, p.top_k, p.relu_clamp)) {
                return Status::unimplemented("cuda op_moe_fused_ffn unsupported non-gated up dtype");
            }
        } else if (p.gate_dtype == p.up_dtype) {
            if (!si::gpu::launch_moe_gate_up_act(p.gate_dtype, stream_->handle(),
                                                 static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                                 top_ids,
                                                 static_cast<const uint8_t*>(gate_exps.native_handle()),
                                                 static_cast<const uint8_t*>(up_exps.native_handle()),
                                                 act_ptr, p.M, p.H, p.FF, p.top_k, p.gelu)) {
                return Status::unimplemented("cuda op_moe_fused_ffn unsupported gate/up dtype");
            }
        } else if (si::gpu::launch_moe_gate_up_act_mixed(p.gate_dtype, p.up_dtype, stream_->handle(),
                                                         static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                                         top_ids,
                                                         static_cast<const uint8_t*>(gate_exps.native_handle()),
                                                         static_cast<const uint8_t*>(up_exps.native_handle()),
                                                         act_ptr, p.M, p.H, p.FF, p.top_k, p.gelu)) {
            // Fused zero-smem mixed-dtype Gate+Up+Activation!
        } else {
            // Mixed-quant MoE layer (e.g. gate=IQ3_XXS, up=IQ4_XS/Q4_K): stays 100% on GPU!
            const std::size_t alloc_gt = (p.M <= 12u)
                ? std::max<std::size_t>(act_bytes, static_cast<std::size_t>(12u) * p.top_k * p.FF * sizeof(float))
                : act_bytes;
            if (!moe_gate_tmp_ || moe_gate_tmp_->size_bytes() < act_bytes) {
                auto b = allocate(alloc_gt, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_gate_tmp_ = std::move(*b);
            }
            auto* g_ptr = static_cast<float*>(moe_gate_tmp_->native_handle());
            if (!si::gpu::launch_moe_single_proj(p.gate_dtype, stream_->handle(),
                                                 static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                                 top_ids,
                                                 static_cast<const uint8_t*>(gate_exps.native_handle()),
                                                 g_ptr, nullptr, p.M, p.H, p.FF, p.top_k, false, false)) {
                return Status::unimplemented("cuda op_moe_fused_ffn unsupported gate dtype");
            }
            st = check_launch();
            if (!st) return st;
            if (!si::gpu::launch_moe_single_proj(p.up_dtype, stream_->handle(),
                                                 static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                                 top_ids,
                                                 static_cast<const uint8_t*>(up_exps.native_handle()),
                                                 act_ptr, g_ptr, p.M, p.H, p.FF, p.top_k, true, p.gelu)) {
                return Status::unimplemented("cuda op_moe_fused_ffn unsupported up dtype");
            }
        }
        st = check_launch();
        if (!st) return st;

        if (!did_small_dedup) {
            if (act_q8_ptr && !did_fused_mxfp4_up_q8) {
                const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
                si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                    act_ptr, act_q8_ptr, slabs);
            }

            if (!si::gpu::launch_moe_down_reduce(p.down_dtype, stream_->handle(),
                                                 act_ptr, act_q8_ptr, top_ids, top_w,
                                                 static_cast<const uint8_t*>(down_exps.native_handle()),
                                                 static_cast<float*>(out.native_handle()),
                                                 p.M, p.H, p.FF, p.top_k)) {
                return Status::unimplemented("cuda op_moe_fused_ffn unsupported down dtype");
            }
            st = check_launch();
            if (!st) return st;
        }
        } // end else (!can_grouped)

        if (want_shexp && x_q8_ptr) {
            const std::size_t sa_bytes = static_cast<std::size_t>(p.M) * p.shexp_ff * sizeof(float);
            const std::size_t alloc_sa = (p.M <= 12u)
                ? std::max<std::size_t>(sa_bytes, static_cast<std::size_t>(12u) * p.shexp_ff * sizeof(float))
                : sa_bytes;
            if (!shexp_act_ || shexp_act_->size_bytes() < sa_bytes) {
                auto b = allocate(alloc_sa, MemDomain::DeviceLocal);
                if (!b) return b.status();
                shexp_act_ = std::move(*b);
            }
            if (!shexp_scale_) {
                auto b = allocate(64u, MemDomain::DeviceLocal);
                if (!b) return b.status();
                shexp_scale_ = std::move(*b);
            }
            auto* sa_ptr = static_cast<float*>(shexp_act_->native_handle());
            auto* sc_ptr = static_cast<float*>(shexp_scale_->native_handle());
            const std::size_t gu_rb = dtype_nbytes(DType::Q8_0, p.H);
            const std::size_t dn_rb = dtype_nbytes(DType::Q8_0, p.shexp_ff);
            if (p.M == 1u) {
                si::gpu::k_shexp_gu_silu_sg_q8_0_m1<<<((p.shexp_ff + 1u) / 2u) + 1u, 64u, 0, stream_->handle()>>>(
                    x_q8_ptr, static_cast<const float*>(x.native_handle()),
                    static_cast<const uint8_t*>(shexp_gate->native_handle()),
                    static_cast<const uint8_t*>(shexp_up->native_handle()),
                    shexp_gate_inp ? static_cast<const float*>(shexp_gate_inp->native_handle()) : nullptr,
                    sa_ptr, sc_ptr, p.H, p.shexp_ff, gu_rb, p.gelu ? 1u : 0u);
                st = check_launch();
                if (!st) return st;
                si::gpu::k_shexp_down_add_q8_0_m1<<<(p.H + 7u) / 8u, 256u, 0, stream_->handle()>>>(
                    sa_ptr, sc_ptr, static_cast<const uint8_t*>(shexp_down->native_handle()),
                    static_cast<float*>(out.native_handle()), p.H, p.shexp_ff, dn_rb);
                return check_launch();
            }
            auto launch_sh_mb = [&]<uint32_t MB>() -> Status {
                si::gpu::k_shexp_gu_silu_sg_q8_0_mb<MB><<<((p.shexp_ff + 1u) / 2u) + 1u, 64u, 0, stream_->handle()>>>(
                    x_q8_ptr, static_cast<const float*>(x.native_handle()),
                    static_cast<const uint8_t*>(shexp_gate->native_handle()),
                    static_cast<const uint8_t*>(shexp_up->native_handle()),
                    shexp_gate_inp ? static_cast<const float*>(shexp_gate_inp->native_handle()) : nullptr,
                    sa_ptr, sc_ptr, p.H, p.shexp_ff, gu_rb, p.gelu ? 1u : 0u);
                Status s1 = check_launch();
                if (!s1) return s1;
                if (p.shexp_ff <= p.H && (p.shexp_ff & 31u) == 0u) {
                    const uint32_t sa_slabs = MB * (p.shexp_ff >> 5u);
                    si::gpu::k_quantize_q8_1<<<(sa_slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                        sa_ptr, x_q8_ptr, sa_slabs);
                    si::gpu::k_shexp_down_add_q8_0_preq_mb<MB><<<(p.H + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                        x_q8_ptr, sc_ptr, static_cast<const uint8_t*>(shexp_down->native_handle()),
                        static_cast<float*>(out.native_handle()), p.H, p.shexp_ff, dn_rb);
                } else {
                    si::gpu::k_shexp_down_add_q8_0_mb<MB><<<(p.H + 7u) / 8u, 256u, 0, stream_->handle()>>>(
                        sa_ptr, sc_ptr, static_cast<const uint8_t*>(shexp_down->native_handle()),
                        static_cast<float*>(out.native_handle()), p.H, p.shexp_ff, dn_rb);
                }
                return check_launch();
            };
            switch (p.M) {
                case 2u:  return launch_sh_mb.template operator()<2u>();
                case 3u:  return launch_sh_mb.template operator()<3u>();
                case 4u:  return launch_sh_mb.template operator()<4u>();
                case 5u:  return launch_sh_mb.template operator()<5u>();
                case 6u:  return launch_sh_mb.template operator()<6u>();
                case 7u:  return launch_sh_mb.template operator()<7u>();
                case 8u:  return launch_sh_mb.template operator()<8u>();
                case 9u:  return launch_sh_mb.template operator()<9u>();
                case 10u: return launch_sh_mb.template operator()<10u>();
                case 11u: return launch_sh_mb.template operator()<11u>();
                case 12u: return launch_sh_mb.template operator()<12u>();
                default: break;
            }
        }
        return Status::ok();
    }

    bool supports_decode_graph() const noexcept override {
        return d_pos_ != nullptr && h_pos_pinned_ != nullptr;
    }

    Status begin_decode_graph_capture(uint32_t pos_offset, uint32_t slot = 0u) override {
        if (prof_ops_) return Status::unimplemented("disabled during SI_PROFILE_CUDA_OPS");
        if (!supports_decode_graph() || slot >= kMaxGraphSlots) return Status::unimplemented("CUDA decode graph unavailable");
        cudaSetDevice(dev_id_);
        if (decode_graph_exec_[slot]) {
            (void)cudaGraphExecDestroy(decode_graph_exec_[slot]);
            decode_graph_exec_[slot] = nullptr;
        }
        Status st = stream_->synchronize();
        if (!st) return st;
        const uint32_t pslot = pos_slot_++ & (kH2DRingSlots - 1u);
        h_pos_pinned_[pslot] = pos_offset;
        cudaError_t e = cudaMemcpyAsync(d_pos_, &h_pos_pinned_[pslot], sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        e = cudaStreamBeginCapture(stream_->handle(), cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        capturing_graph_ = true;
        return Status::ok();
    }

    Status end_decode_graph_capture(uint32_t slot = 0u) override {
        if (!capturing_graph_ || slot >= kMaxGraphSlots) return Status::invalid_argument("not capturing decode graph");
        cudaSetDevice(dev_id_);
        capturing_graph_ = false;
        cudaGraph_t graph = nullptr;
        cudaError_t e = cudaStreamEndCapture(stream_->handle(), &graph);
        if (e != cudaSuccess || !graph) {
            if (graph) cudaGraphDestroy(graph);
            return Status::device_error(e != cudaSuccess ? cuda_err_str(e) : "empty CUDA graph");
        }
        e = cudaGraphInstantiate(&decode_graph_exec_[slot], graph, 0);
        cudaGraphDestroy(graph);
        if (e != cudaSuccess || !decode_graph_exec_[slot]) {
            decode_graph_exec_[slot] = nullptr;
            return Status::device_error(cuda_err_str(e));
        }
        return Status::ok();
    }

    Status launch_decode_graph(uint32_t pos_offset, uint32_t slot = 0u) override {
        if (slot >= kMaxGraphSlots || !decode_graph_exec_[slot]) return Status::invalid_argument("no captured decode graph");
        cudaSetDevice(dev_id_);
        const uint32_t pslot = pos_slot_++ & (kH2DRingSlots - 1u);
        h_pos_pinned_[pslot] = pos_offset;
        cudaError_t e = cudaMemcpyAsync(d_pos_, &h_pos_pinned_[pslot], sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        e = cudaGraphLaunch(decode_graph_exec_[slot], stream_->handle());
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    void invalidate_decode_graph(uint32_t slot = 0xFFFFFFFFu) noexcept override {
        if (capturing_graph_) {
            cudaSetDevice(dev_id_);
            cudaGraph_t g = nullptr;
            (void)cudaStreamEndCapture(stream_->handle(), &g);
            if (g) cudaGraphDestroy(g);
            capturing_graph_ = false;
        }
        if (slot < kMaxGraphSlots) {
            if (decode_graph_exec_[slot]) {
                cudaSetDevice(dev_id_);
                (void)cudaGraphExecDestroy(decode_graph_exec_[slot]);
                decode_graph_exec_[slot] = nullptr;
            }
            return;
        }
        for (uint32_t i = 0u; i < kMaxGraphSlots; ++i) {
            if (decode_graph_exec_[i]) {
                cudaSetDevice(dev_id_);
                (void)cudaGraphExecDestroy(decode_graph_exec_[i]);
                decode_graph_exec_[i] = nullptr;
            }
        }
    }

    void trim_prefill_scratch() noexcept override {
        if (stream_) (void)stream_->synchronize();
        phase_arena_.reset();
        cublas_a_f16_.reset();
        cublas_b_f16_.reset();
        nvfp4_a_.reset();
        nvfp4_a_sf_.reset();
        nvfp4_b_.reset();
        nvfp4_b_sf_.reset();
        nvfp4_c_pad_.reset();
        cublaslt_ws_.reset();
        gdn_c16_ws_.reset();
        fa2_splitk_po_.reset();
        fa2_splitk_ml_.reset();
        if (gdn_conv_out_ && gdn_conv_out_->size_bytes() > 1024u * 1024u) gdn_conv_out_.reset();
        if (q8_act_ && q8_act_->size_bytes() > 1024u * 1024u) q8_act_.reset();
        if (moe_q8_act_ && moe_q8_act_->size_bytes() > 1024u * 1024u) moe_q8_act_.reset();
        if (use_mem_pool_) {
            cudaSetDevice(dev_id_);
            if (stream_) (void)stream_->synchronize();
            cudaMemPool_t pool = nullptr;
            if (cudaDeviceGetDefaultMemPool(&pool, dev_id_) == cudaSuccess && pool) {
                (void)cudaMemPoolTrimTo(pool, 0);
            }
        }
    }

    Status op_build_draft_head_1bit(Stream&, const Buffer& lm_head_w, DType w_dtype,
                                    uint32_t vocab, uint32_t K,
                                    Buffer& out_signs, Buffer& out_scales) override {
        if (w_dtype != DType::Q8_0 || K != 2048u || vocab == 0u) {
            return Status::unimplemented("cuda 2-bit draft head requires Q8_0, K=2048");
        }
        cudaSetDevice(dev_id_);
        const std::size_t rb = dtype_nbytes(DType::Q8_0, K);
        si::gpu::k_draft_head_2bit_build_q8_0<<<vocab, 64u, 0, stream_->handle()>>>(
            static_cast<const uint8_t*>(lm_head_w.native_handle()),
            static_cast<uint32_t*>(out_signs.native_handle()),
            static_cast<__half*>(out_scales.native_handle()),
            vocab, K, rb);
        return check_launch();
    }

    Status op_draft_head_1bit_argmax_launch(Stream&, const Buffer& x,
                                            const Buffer& signs, const Buffer& scales,
                                            const Buffer& lm_head_w, DType w_dtype,
                                            uint32_t vocab, uint32_t K) override {
        if (w_dtype != DType::Q8_0 || K != 2048u || vocab == 0u ||
            !d_argmax_val_ || !d_argmax_idx_ || !d_argmax_out_ || !h_argmax_pinned_) {
            return Status::unimplemented("cuda 2-bit draft head argmax unavailable");
        }
        cudaSetDevice(dev_id_);
        constexpr uint32_t kCands = 128u;
        si::gpu::k_draft_head_2bit_screen_k2048<<<kCands, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const uint32_t*>(signs.native_handle()),
            static_cast<const __half*>(scales.native_handle()),
            d_argmax_idx_, vocab);
        Status st = check_launch();
        if (!st) return st;

        const uint32_t slabs = K >> 5u;
        const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
        const std::size_t q8_alloc = std::max<std::size_t>(q8_b, static_cast<std::size_t>(12u) * slabs * sizeof(RadGgmlQ8_1));
        if (!q8_act_ || q8_act_->size_bytes() < q8_b) {
            auto b = allocate(q8_alloc, MemDomain::DeviceLocal);
            if (!b) return b.status();
            q8_act_ = std::move(*b);
        }
        auto* x_q8 = static_cast<RadGgmlQ8_1*>(q8_act_->native_handle());
        si::gpu::k_quantize_q8_1<<<(slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()), x_q8, slabs);
        const std::size_t rb = dtype_nbytes(DType::Q8_0, K);
        si::gpu::k_draft_head_rerank_q8_0<<<kCands / 4u, 128u, 0, stream_->handle()>>>(
            x_q8, static_cast<const uint8_t*>(lm_head_w.native_handle()),
            d_argmax_idx_, d_argmax_val_, kCands, K, rb);
        st = check_launch();
        if (!st) return st;

        k_argmax_stage2<<<1u, 128u, 0, stream_->handle()>>>(d_argmax_val_, d_argmax_idx_, d_argmax_out_, kCands);
        st = check_launch();
        if (!st) return st;
        cudaError_t e = cudaMemcpyAsync(h_argmax_pinned_, d_argmax_out_, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream_->handle());
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    StatusOr<int32_t> op_draft_head_1bit_argmax(Stream& s, const Buffer& x,
                                                const Buffer& signs, const Buffer& scales,
                                                const Buffer& lm_head_w, DType w_dtype,
                                                uint32_t vocab, uint32_t K) override {
        Status st = op_draft_head_1bit_argmax_launch(s, x, signs, scales, lm_head_w, w_dtype, vocab, K);
        if (!st) return st;
        st = stream_->synchronize();
        if (!st) return st;
        return *h_argmax_pinned_;
    }

    Status op_argmax_batch_launch(Stream&, const Buffer& x, uint32_t rows, uint32_t count) override {
        if (rows == 0u || rows > 16u || count == 0u ||
            !d_argmax_val_ || !d_argmax_idx_ || !d_argmax_out_ || !d_argmax_out_val_ ||
            !h_argmax_pinned_ || !h_argmax_val_pinned_) {
            return Status::unimplemented("cuda op_argmax_batch_launch unavailable");
        }
        cudaSetDevice(dev_id_);
        const uint32_t blocks = std::min<uint32_t>(128u, (count + 255u) / 256u);
        dim3 grd(blocks, rows);
        k_argmax_batch_stage1<<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()), d_argmax_val_, d_argmax_idx_, rows, count);
        Status st = check_launch();
        if (!st) return st;
        k_argmax_batch_stage2<<<rows, 128u, 0, stream_->handle()>>>(
            d_argmax_val_, d_argmax_idx_, d_argmax_out_, d_argmax_out_val_, rows, blocks);
        st = check_launch();
        if (!st) return st;
        cudaError_t e = cudaMemcpyAsync(h_argmax_pinned_, d_argmax_out_,
                                        static_cast<std::size_t>(rows) * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        e = cudaMemcpyAsync(h_argmax_val_pinned_, d_argmax_out_val_,
                            static_cast<std::size_t>(rows) * sizeof(float),
                            cudaMemcpyDeviceToHost, stream_->handle());
        return e == cudaSuccess ? Status::ok() : Status::device_error(cuda_err_str(e));
    }

    Status op_argmax_batch_read(Stream&, uint32_t rows, int32_t* out_ids, float* out_vals) override {
        if (rows == 0u || rows > 16u || !h_argmax_pinned_ || !h_argmax_val_pinned_) {
            return Status::invalid_argument("cuda op_argmax_batch_read invalid");
        }
        Status st = stream_->synchronize();
        if (!st) return st;
        if (out_ids) std::memcpy(out_ids, h_argmax_pinned_, static_cast<std::size_t>(rows) * sizeof(int32_t));
        if (out_vals) std::memcpy(out_vals, h_argmax_val_pinned_, static_cast<std::size_t>(rows) * sizeof(float));
        return Status::ok();
    }

    Status read_argmax_results(Stream&, int32_t* dst, uint32_t rows) override {
        if (rows == 0u || rows > 16u || !h_argmax_pinned_) {
            return Status::invalid_argument("cuda read_argmax_results invalid");
        }
        Status st = stream_->synchronize();
        if (!st) return st;
        std::memcpy(dst, h_argmax_pinned_, static_cast<std::size_t>(rows) * sizeof(int32_t));
        return Status::ok();
    }

    StatusOr<std::vector<int32_t>> op_argmax_rows(Stream& s, const Buffer& x,
                                                  uint32_t rows, uint32_t cols) override {
        if (rows == 0u || rows > 16u || cols == 0u || !d_argmax_val_ || !d_argmax_idx_ ||
            !d_argmax_out_ || !h_argmax_pinned_) {
            return Status::unimplemented("cuda op_argmax_rows unavailable");
        }
        Status st = op_argmax_batch_launch(s, x, rows, cols);
        if (!st) return st;
        std::vector<int32_t> out(rows);
        st = read_argmax_results(s, out.data(), rows);
        if (!st) return st;
        return out;
    }

    Status op_logit_filter_batch_launch(Stream&, const Buffer& x, uint32_t rows, uint32_t cols,
                                        float inv_temp, float keep_delta, float tail_delta,
                                        float softcap) override {
        if (rows == 0u || rows > 16u || cols == 0u || !d_argmax_val_ || !d_lf_rows_) {
            return Status::unimplemented("cuda op_logit_filter_batch unavailable");
        }
        cudaSetDevice(dev_id_);
        const uint32_t blocks = std::min<uint32_t>(64u, (cols + 255u) / 256u);
        dim3 grd(blocks, rows);
        k_logit_filter_stage1<<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()), d_argmax_val_, d_lf_rows_, cols, softcap);
        Status st = check_launch();
        if (!st) return st;
        k_logit_filter_stage2<<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()), d_argmax_val_, d_lf_rows_,
            cols, blocks, inv_temp, keep_delta, tail_delta, softcap);
        return check_launch();
    }

    Status op_logit_filter_batch_read(Stream&, uint32_t rows, LogitFilterRow* out_rows) override {
        if (rows == 0u || rows > 16u || !d_lf_rows_ || !h_lf_rows_pinned_ || !out_rows) {
            return Status::invalid_argument("cuda op_logit_filter_batch_read invalid rows");
        }
        cudaSetDevice(dev_id_);
        const std::size_t bytes = static_cast<std::size_t>(rows) * sizeof(LogitFilterRow);
        cudaError_t e = cudaMemcpyAsync(h_lf_rows_pinned_, d_lf_rows_, bytes,
                                        cudaMemcpyDeviceToHost, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        Status st = stream_->synchronize();
        if (!st) return st;
        std::memcpy(out_rows, h_lf_rows_pinned_, bytes);
        return Status::ok();
    }

    StatusOr<int32_t> op_argmax(Stream& s, const Buffer& x, uint32_t count) override {
        return op_argmax_offset(s, x, 0u, count);
    }

    StatusOr<int32_t> op_argmax_offset(Stream&, const Buffer& x,
                                       std::size_t elem_offset, uint32_t count) override {
        if (count == 0 || !d_argmax_val_ || !d_argmax_idx_ || !d_argmax_out_ || !h_argmax_pinned_) {
            return Status::unimplemented("cuda op_argmax unavailable");
        }
        cudaSetDevice(dev_id_);
        const uint32_t blocks = std::min<uint32_t>(128u, (count + 255u) / 256u);
        k_argmax_stage1<<<blocks, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()) + elem_offset, d_argmax_val_, d_argmax_idx_, count);
        Status st = check_launch();
        if (!st) return st;
        k_argmax_stage2<<<1u, 128u, 0, stream_->handle()>>>(d_argmax_val_, d_argmax_idx_, d_argmax_out_, blocks);
        st = check_launch();
        if (!st) return st;
        cudaError_t e = cudaMemcpyAsync(h_argmax_pinned_, d_argmax_out_, sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream_->handle());
        if (e != cudaSuccess) return Status::device_error(cuda_err_str(e));
        st = stream_->synchronize();
        if (!st) return st;
        return *h_argmax_pinned_;
    }

    StatusOr<Nvfp4PlanarInfo> get_nvfp4_planar_info(const Buffer& buf) const override {
        const auto& cb = static_cast<const CudaBuffer&>(buf);
        const auto& m = cb.nvfp4_meta();
        Nvfp4PlanarInfo out{};
        out.active = m.active;
        out.N = m.N;
        out.N_pad = m.N_pad;
        out.K = m.K;
        out.sf_offset = m.sf_offset;
        out.scale2 = m.scale2;
        return out;
    }

    Status set_nvfp4_planar_info(Buffer& buf, const Nvfp4PlanarInfo& pinfo) override {
        auto& cb = static_cast<CudaBuffer&>(buf);
        cb.set_nvfp4_meta(CudaBuffer::Nvfp4PlanarMeta{
            pinfo.active, pinfo.N, pinfo.N_pad, pinfo.K, pinfo.sf_offset, pinfo.scale2});
        return Status::ok();
    }

    Status op_dflash_tap_copy(Stream&, const Buffer& residual, Buffer& tap_src,
                              uint32_t src_row_start, uint32_t rows, uint32_t hidden,
                              uint32_t tap_idx, uint32_t n_taps) override {
        if (rows == 0u || hidden == 0u || tap_idx >= n_taps) return Status::ok();
        cudaSetDevice(dev_id_);
        const uint32_t work = ((hidden & 3u) == 0u) ? (hidden >> 2u) : hidden;
        dim3 grd((work + 255u) / 256u, rows);
        si::gpu::k_dflash_tap_copy<<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(residual.native_handle()),
            static_cast<float*>(tap_src.native_handle()),
            src_row_start, rows, hidden, tap_idx, n_taps);
        return check_launch();
    }

    Status op_dflash_conv(Stream&, const Buffer& x, const Buffer& coef,
                          const Buffer& base_kernel, Buffer& out,
                          uint32_t rows, uint32_t hidden, uint32_t coef_pitch,
                          uint32_t coef_col_off, uint32_t base_row_off,
                          uint32_t taps, uint32_t group_size, uint32_t block_size) override {
        if (rows == 0u || hidden == 0u) return Status::ok();
        cudaSetDevice(dev_id_);
        const uint32_t work = ((hidden & 3u) == 0u && (group_size & 3u) == 0u) ? (hidden >> 2u) : hidden;
        dim3 grd((work + 255u) / 256u, rows);
        si::gpu::k_dflash_conv<<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const float*>(coef.native_handle()),
            static_cast<const float*>(base_kernel.native_handle()),
            static_cast<float*>(out.native_handle()),
            rows, hidden, coef_pitch, coef_col_off, base_row_off, taps, group_size, block_size);
        return check_launch();
    }

    Status op_dflash_conv_add_rmsnorm(Stream&, const Buffer& h, const Buffer& coef,
                                      const Buffer& base_kernel, Buffer& x_res,
                                      const Buffer& norm_w, Buffer& y_norm,
                                      uint32_t rows, uint32_t hidden, uint32_t coef_pitch,
                                      uint32_t coef_col_off, uint32_t base_row_off,
                                      uint32_t taps, uint32_t group_size, uint32_t block_size,
                                      float eps) override {
        if (rows == 0u || hidden == 0u) return Status::ok();
        cudaSetDevice(dev_id_);
        si::gpu::k_dflash_conv_add_rmsnorm<<<rows, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(h.native_handle()),
            static_cast<const float*>(coef.native_handle()),
            static_cast<const float*>(base_kernel.native_handle()),
            static_cast<float*>(x_res.native_handle()),
            static_cast<const float*>(norm_w.native_handle()),
            static_cast<float*>(y_norm.native_handle()),
            rows, hidden, coef_pitch, coef_col_off, base_row_off, taps, group_size, block_size, eps);
        return check_launch();
    }

    Status op_dflash_kv_store(Stream&, const Buffer& k_f32, const Buffer& v_f32,
                              Buffer& ctx_k_f16, Buffer& ctx_v_f16,
                              uint32_t rows, uint32_t kv_dim,
                              uint32_t pos_start, uint32_t window) override {
        if (rows == 0u || kv_dim == 0u || window == 0u) return Status::ok();
        cudaSetDevice(dev_id_);
        dim3 grd((kv_dim + 255u) / 256u, rows);
        si::gpu::k_dflash_kv_store_f16<<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(k_f32.native_handle()),
            static_cast<const float*>(v_f32.native_handle()),
            static_cast<half*>(ctx_k_f16.native_handle()),
            static_cast<half*>(ctx_v_f16.native_handle()),
            rows, kv_dim, pos_start, window);
        return check_launch();
    }

    Status op_dflash_attn(Stream&, const Buffer& q_f32,
                          const Buffer& ctx_k_f16, const Buffer& ctx_v_f16,
                          const Buffer& blk_k_f32, const Buffer& blk_v_f32,
                          Buffer& out_f32, uint32_t rows,
                          uint32_t ctx_start_pos, uint32_t ctx_end_pos,
                          uint32_t q_pos_start, uint32_t window,
                          uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                          float scale) override {
        if (rows == 0u || n_heads == 0u || n_kv_heads == 0u) return Status::ok();
        if (head_dim != 64u && head_dim != 128u && head_dim != 256u) {
            return Status::unimplemented("cuda op_dflash_attn supports head_dim 64/128/256");
        }
        cudaSetDevice(dev_id_);
        static const bool disable_df_attn_tc = []() {
            const char* v = std::getenv("SI_DISABLE_DFLASH_ATTN_TC");
            return v && v[0] == '1';
        }();
        const uint32_t gqa = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 0u;
        if (!disable_df_attn_tc && has_tensor_cores_ && head_dim == 128u && rows <= 16u &&
            (n_heads % n_kv_heads == 0u) && gqa >= 1u && gqa <= 4u) {
            const uint32_t blk_win_lo = (window > 0u && q_pos_start + 1u > window) ? (q_pos_start + 1u - window) : 0u;
            const uint32_t blk_p_lo = std::max(blk_win_lo, ctx_start_pos);
            const uint32_t n_ctx_blk = (ctx_end_pos > blk_p_lo) ? (ctx_end_pos - blk_p_lo) : 0u;
            const uint32_t total_kv = n_ctx_blk + rows;
            const uint32_t n_tiles_kv = (total_kv + 31u) >> 5u;
            const uint32_t target_splits = std::min<uint32_t>(
                16u, std::max<uint32_t>(1u, (84u + n_kv_heads - 1u) / n_kv_heads));
            const uint32_t num_splits = (n_tiles_kv <= 2u) ? 1u : std::min<uint32_t>(target_splits, n_tiles_kv);
            if (num_splits > 1u) {
                const std::size_t need_po = static_cast<std::size_t>(rows) * n_heads * num_splits * head_dim * sizeof(float);
                const std::size_t need_ml = static_cast<std::size_t>(rows) * n_heads * num_splits * 2u * sizeof(float);
                if (!fa2_splitk_po_ || fa2_splitk_po_->size_bytes() < need_po) {
                    auto bo = allocate(need_po, MemDomain::DeviceLocal);
                    if (!bo) return bo.status();
                    fa2_splitk_po_ = std::move(*bo);
                }
                if (!fa2_splitk_ml_ || fa2_splitk_ml_->size_bytes() < need_ml) {
                    auto bm = allocate(need_ml, MemDomain::DeviceLocal);
                    if (!bm) return bm.status();
                    fa2_splitk_ml_ = std::move(*bm);
                }
                dim3 tc_grd(n_kv_heads, num_splits);
                si::gpu::k_dflash_attn_f16_tc<128u, true><<<tc_grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q_f32.native_handle()),
                    static_cast<const half*>(ctx_k_f16.native_handle()),
                    static_cast<const half*>(ctx_v_f16.native_handle()),
                    static_cast<const float*>(blk_k_f32.native_handle()),
                    static_cast<const float*>(blk_v_f32.native_handle()),
                    static_cast<float*>(out_f32.native_handle()),
                    rows, ctx_start_pos, ctx_end_pos, q_pos_start, window, n_heads, n_kv_heads, scale,
                    num_splits,
                    static_cast<float*>(fa2_splitk_po_->native_handle()),
                    static_cast<float*>(fa2_splitk_ml_->native_handle()));
                Status st = check_launch();
                if (!st) return st;
                dim3 red_grd(n_heads, rows);
                si::gpu::k_attention_reduce<<<red_grd, 64u, 0, stream_->handle()>>>(
                    static_cast<const float*>(fa2_splitk_po_->native_handle()),
                    static_cast<const float*>(fa2_splitk_ml_->native_handle()),
                    static_cast<float*>(out_f32.native_handle()),
                    n_heads, head_dim, num_splits, 0u);
                return check_launch();
            }
            dim3 tc_grd(n_kv_heads, 1u);
            si::gpu::k_dflash_attn_f16_tc<128u, false><<<tc_grd, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(q_f32.native_handle()),
                static_cast<const half*>(ctx_k_f16.native_handle()),
                static_cast<const half*>(ctx_v_f16.native_handle()),
                static_cast<const float*>(blk_k_f32.native_handle()),
                static_cast<const float*>(blk_v_f32.native_handle()),
                static_cast<float*>(out_f32.native_handle()),
                rows, ctx_start_pos, ctx_end_pos, q_pos_start, window, n_heads, n_kv_heads, scale);
            return check_launch();
        }
        dim3 grd(n_heads, rows);
        if (head_dim == 128u) {
            si::gpu::k_dflash_attn_f16<128u><<<grd, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(q_f32.native_handle()),
                static_cast<const half*>(ctx_k_f16.native_handle()),
                static_cast<const half*>(ctx_v_f16.native_handle()),
                static_cast<const float*>(blk_k_f32.native_handle()),
                static_cast<const float*>(blk_v_f32.native_handle()),
                static_cast<float*>(out_f32.native_handle()),
                rows, ctx_start_pos, ctx_end_pos, q_pos_start, window, n_heads, n_kv_heads, scale);
        } else if (head_dim == 64u) {
            si::gpu::k_dflash_attn_f16<64u><<<grd, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(q_f32.native_handle()),
                static_cast<const half*>(ctx_k_f16.native_handle()),
                static_cast<const half*>(ctx_v_f16.native_handle()),
                static_cast<const float*>(blk_k_f32.native_handle()),
                static_cast<const float*>(blk_v_f32.native_handle()),
                static_cast<float*>(out_f32.native_handle()),
                rows, ctx_start_pos, ctx_end_pos, q_pos_start, window, n_heads, n_kv_heads, scale);
        } else {
            si::gpu::k_dflash_attn_f16<256u><<<grd, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(q_f32.native_handle()),
                static_cast<const half*>(ctx_k_f16.native_handle()),
                static_cast<const half*>(ctx_v_f16.native_handle()),
                static_cast<const float*>(blk_k_f32.native_handle()),
                static_cast<const float*>(blk_v_f32.native_handle()),
                static_cast<float*>(out_f32.native_handle()),
                rows, ctx_start_pos, ctx_end_pos, q_pos_start, window, n_heads, n_kv_heads, scale);
        }
        return check_launch();
    }

    Status op_row_topk(Stream&, const Buffer& logits,
                       Buffer& out_ids, Buffer& out_vals,
                       uint32_t rows, uint32_t cols, uint32_t k) override {
        if (rows == 0u || cols == 0u || k == 0u || k > 32u) {
            return Status::invalid_argument("cuda op_row_topk invalid shape");
        }
        const uint32_t blocks = (cols + 2047u) / 2048u;
        const uint32_t n_cand = blocks * k;
        if (n_cand > 4096u) {
            return Status::unimplemented("cuda op_row_topk: blocks*k exceeds 4096");
        }
        const std::size_t part_id_b = static_cast<std::size_t>(rows) * n_cand * sizeof(int32_t);
        const std::size_t part_val_b = static_cast<std::size_t>(rows) * n_cand * sizeof(float);
        if (!topk_part_ids_ || topk_part_ids_->size_bytes() < part_id_b) {
            auto b = allocate(part_id_b, MemDomain::DeviceLocal);
            if (!b) return b.status();
            topk_part_ids_ = std::move(*b);
        }
        if (!topk_part_vals_ || topk_part_vals_->size_bytes() < part_val_b) {
            auto b = allocate(part_val_b, MemDomain::DeviceLocal);
            if (!b) return b.status();
            topk_part_vals_ = std::move(*b);
        }
        cudaSetDevice(dev_id_);
        dim3 g1(blocks, rows);
        si::gpu::k_row_topk_stage1<<<g1, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(logits.native_handle()),
            static_cast<int32_t*>(topk_part_ids_->native_handle()),
            static_cast<float*>(topk_part_vals_->native_handle()),
            rows, cols, k, blocks);
        Status st = check_launch();
        if (!st) return st;
        dim3 g2(1u, rows);
        si::gpu::k_row_topk_stage2<<<g2, 256u, 0, stream_->handle()>>>(
            static_cast<const int32_t*>(topk_part_ids_->native_handle()),
            static_cast<const float*>(topk_part_vals_->native_handle()),
            static_cast<int32_t*>(out_ids.native_handle()),
            static_cast<float*>(out_vals.native_handle()),
            rows, n_cand, k);
        return check_launch();
    }

    Status op_gemm_nf2g32(Stream&, const Buffer& a, const Buffer& b_nf2,
                          Buffer& c, uint32_t M, uint32_t N, uint32_t K,
                          std::size_t sc_offset, float alpha = 1.0f) override {
        if (M == 0u || N == 0u || K == 0u || (K & 31u) != 0u) {
            return Status::invalid_argument("cuda op_gemm_nf2g32 invalid shape");
        }
        cudaSetDevice(dev_id_);
        const auto* a_base = static_cast<const float*>(a.native_handle());
        const auto* qs_u8 = static_cast<const uint8_t*>(b_nf2.native_handle());
        const auto* qs = static_cast<const uint2*>(b_nf2.native_handle());
        const auto* sc = reinterpret_cast<const half*>(qs_u8 + sc_offset);
        auto* c_base = static_cast<float*>(c.native_handle());
        if (has_tensor_cores_ && has_int8_mma_ && M > 16u) {
            const uint32_t n_blks = (N + 63u) / 64u;
            const uint32_t m_blks = (M + 63u) / 64u;
            si::gpu::k_gemm_nf2g32_tc_m64<<<dim3(n_blks, m_blks), 256u, 0, stream_->handle()>>>(
                a_base, qs, sc, c_base, M, N, K, alpha);
            return check_launch();
        }
        if (has_tensor_cores_ && M >= 2u) {
            const uint32_t n_blks = (N + 63u) / 64u;
            const uint32_t n_ktiles = (K + 127u) >> 7u;
            uint32_t sk = 1u;
            if (n_blks < 84u && n_ktiles >= 32u) {
                sk = std::min<uint32_t>(4u, std::max<uint32_t>(1u, (252u + n_blks - 1u) / n_blks));
            }
            uint32_t m0 = 0u;
            while (m0 < M) {
                const uint32_t chunk = std::min<uint32_t>(16u, M - m0);
                float* c_dst = c_base + static_cast<std::size_t>(m0) * N;
                if (sk > 1u) {
                    cudaMemsetAsync(c_dst, 0, static_cast<std::size_t>(chunk) * N * sizeof(float), stream_->handle());
                    si::gpu::k_gemm_nf2g32_tc_m16<true><<<dim3(n_blks, sk), 256u, 0, stream_->handle()>>>(
                        a_base + static_cast<std::size_t>(m0) * K, qs, sc, c_dst, chunk, N, K, alpha);
                } else {
                    si::gpu::k_gemm_nf2g32_tc_m16<false><<<n_blks, 256u, 0, stream_->handle()>>>(
                        a_base + static_cast<std::size_t>(m0) * K, qs, sc, c_dst, chunk, N, K, alpha);
                }
                Status st = check_launch();
                if (!st) return st;
                m0 += chunk;
            }
            return Status::ok();
        }
        const uint32_t grd = (N + 3u) / 4u;
        uint32_t m0 = 0u;
        while (m0 < M) {
            const uint32_t chunk = std::min<uint32_t>(16u, M - m0);
            const float* ap = a_base + static_cast<std::size_t>(m0) * K;
            float* cp = c_base + static_cast<std::size_t>(m0) * N;
            auto go = [&]<uint32_t MB>() {
                si::gpu::k_gemm_nf2g32_mb<MB><<<grd, 128u, 0, stream_->handle()>>>(ap, qs, sc, cp, N, K, alpha);
            };
            switch (chunk) {
                case 1u:  go.template operator()<1u>();  break;
                case 2u:  go.template operator()<2u>();  break;
                case 3u:  go.template operator()<3u>();  break;
                case 4u:  go.template operator()<4u>();  break;
                case 5u:  go.template operator()<5u>();  break;
                case 6u:  go.template operator()<6u>();  break;
                case 7u:  go.template operator()<7u>();  break;
                case 8u:  go.template operator()<8u>();  break;
                case 9u:  go.template operator()<9u>();  break;
                case 10u: go.template operator()<10u>(); break;
                case 11u: go.template operator()<11u>(); break;
                case 12u: go.template operator()<12u>(); break;
                case 13u: go.template operator()<13u>(); break;
                case 14u: go.template operator()<14u>(); break;
                case 15u: go.template operator()<15u>(); break;
                case 16u: go.template operator()<16u>(); break;
                default: break;
            }
            Status st = check_launch();
            if (!st) return st;
            m0 += chunk;
        }
        return Status::ok();
    }

    Status op_fused_gate_up_silu_nf2g32(Stream&, const Buffer& a,
                                        const Buffer& w_gate, std::size_t sc_off_g,
                                        const Buffer& w_up, std::size_t sc_off_u,
                                        Buffer& act_out, uint32_t M, uint32_t N, uint32_t K) override {
        if (!has_tensor_cores_ || M == 0u || M > 16u || N == 0u || (K & 31u) != 0u) {
            return Status::unimplemented("cuda op_fused_gate_up_silu_nf2g32 unsupported");
        }
        cudaSetDevice(dev_id_);
        const auto* qg = static_cast<const uint2*>(w_gate.native_handle());
        const auto* sg = reinterpret_cast<const half*>(static_cast<const uint8_t*>(w_gate.native_handle()) + sc_off_g);
        const auto* qu = static_cast<const uint2*>(w_up.native_handle());
        const auto* su = reinterpret_cast<const half*>(static_cast<const uint8_t*>(w_up.native_handle()) + sc_off_u);
        const uint32_t grd = (N + 63u) / 64u;
        si::gpu::k_fused_gate_up_silu_nf2g32_tc_m16<<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(a.native_handle()), qg, sg, qu, su,
            static_cast<float*>(act_out.native_handle()), M, N, K);
        return check_launch();
    }

    Status op_inkling2_attn_res_mix(Stream&, const Buffer* const* states, uint32_t n_states,
                                    const Buffer& query, Buffer& out,
                                    uint32_t M, uint32_t n_queries, uint32_t H, float eps) override {
        if (M == 0u || n_queries == 0u || H == 0u || n_states == 0u ||
            n_states > si::gpu::Inkling2StatePtrs::kMaxStates) {
            return Status::invalid_argument("cuda op_inkling2_attn_res_mix invalid shape");
        }
        cudaSetDevice(dev_id_);
        si::gpu::Inkling2StatePtrs ptrs{};
        for (uint32_t i = 0u; i < n_states; ++i) {
            ptrs.ptrs[i] = static_cast<const float*>(states[i]->native_handle());
        }
        const dim3 grid(M, n_queries, 1u);
        si::gpu::k_inkling2_attn_res_mix<<<grid, 256u, 0, stream_->handle()>>>(
            ptrs, n_states,
            static_cast<const float*>(query.native_handle()),
            static_cast<float*>(out.native_handle()),
            M, n_queries, H, eps);
        return check_launch();
    }

    Status op_inkling2_sconv_res(Stream&, const Buffer& x, const Buffer& taps,
                                 const Buffer* dyn_taps, Buffer& state, Buffer& out,
                                 uint32_t M, uint32_t C, uint32_t n_heads, uint32_t kconv,
                                 bool advance_state) override {
        if (M == 0u || C == 0u || kconv == 0u || kconv > 8u) {
            return Status::invalid_argument("cuda op_inkling2_sconv_res invalid shape");
        }
        cudaSetDevice(dev_id_);
        const uint32_t grd = (C + 255u) / 256u;
        si::gpu::k_inkling2_sconv_res<<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const float*>(taps.native_handle()),
            dyn_taps ? static_cast<const float*>(dyn_taps->native_handle()) : nullptr,
            static_cast<float*>(state.native_handle()),
            static_cast<float*>(out.native_handle()),
            M, C, n_heads, kconv, advance_state ? 1u : 0u);
        return check_launch();
    }

    Status op_inkling2_l2clip_vnorm_kv_store(Stream&,
                                             Buffer& q, const Buffer& q_scale,
                                             const Buffer& k_src, const Buffer& v_src,
                                             Buffer& r, const Buffer& r_scale,
                                             Buffer& k_dst, Buffer& v_dst,
                                             uint32_t M, uint32_t pos_offset,
                                             uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                             float qk_clip, float rel_clip,
                                             float log_n_floor, float log_alpha, float eps,
                                             KVDType kv_dtype) override {
        if (M == 0u || nh == 0u || nkv == 0u || hd == 0u || hd > 512u) {
            return Status::invalid_argument("cuda op_inkling2_l2clip_vnorm_kv_store invalid shape");
        }
        if (kv_dtype != KVDType::F32 && kv_dtype != KVDType::F16 &&
            kv_dtype != KVDType::I8 && kv_dtype != KVDType::NVFP4) {
            return Status::unimplemented("cuda op_inkling2_l2clip_vnorm_kv_store unsupported KVDType");
        }
        cudaSetDevice(dev_id_);
        const dim3 grid(M, nh + 2u * nkv, 1u);
        si::gpu::k_inkling2_l2clip_vnorm_kv_store<<<grid, 64u, 0, stream_->handle()>>>(
            static_cast<float*>(q.native_handle()),
            q_scale.size_bytes() ? static_cast<const float*>(q_scale.native_handle()) : nullptr,
            static_cast<const float*>(k_src.native_handle()),
            static_cast<const float*>(v_src.native_handle()),
            (d_rel > 0u && r.size_bytes()) ? static_cast<float*>(r.native_handle()) : nullptr,
            (d_rel > 0u && r_scale.size_bytes()) ? static_cast<const float*>(r_scale.native_handle()) : nullptr,
            static_cast<uint32_t*>(k_dst.native_handle()),
            static_cast<uint32_t*>(v_dst.native_handle()),
            M, pos_offset, nh, nkv, hd, d_rel,
            qk_clip, rel_clip, log_n_floor, log_alpha, eps,
            static_cast<uint32_t>(kv_dtype));
        return check_launch();
    }

    Status op_inkling2_attn_rel_sink(Stream&, const Buffer& q,
                                     const Buffer& k_cache, const Buffer& v_cache,
                                     const Buffer& r, const Buffer& rel_proj,
                                     const Buffer& sink, const Buffer& gate, Buffer& out,
                                     uint32_t M, uint32_t seq_kv, uint32_t pos_offset,
                                     uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                     uint32_t extent, uint32_t window, KVDType kv_dtype) override {
        if (M == 0u || nh == 0u || nkv == 0u || hd == 0u || hd > 256u) {
            return Status::invalid_argument("cuda op_inkling2_attn_rel_sink invalid shape");
        }
        if (kv_dtype != KVDType::F32 && kv_dtype != KVDType::F16 &&
            kv_dtype != KVDType::I8 && kv_dtype != KVDType::NVFP4) {
            return Status::unimplemented("cuda op_inkling2_attn_rel_sink unsupported KVDType");
        }
        cudaSetDevice(dev_id_);
        const auto* qp    = static_cast<const float*>(q.native_handle());
        const auto* kcp   = static_cast<const uint32_t*>(k_cache.native_handle());
        const auto* vcp   = static_cast<const uint32_t*>(v_cache.native_handle());
        const auto* rp    = (d_rel > 0u && r.size_bytes()) ? static_cast<const float*>(r.native_handle()) : nullptr;
        const auto* relp  = (d_rel > 0u && rel_proj.size_bytes()) ? static_cast<const float*>(rel_proj.native_handle()) : nullptr;
        const auto* sinkp = sink.size_bytes() ? static_cast<const float*>(sink.native_handle()) : nullptr;
        const auto* gatep = gate.size_bytes() ? static_cast<const float*>(gate.native_handle()) : nullptr;
        auto* op          = static_cast<float*>(out.native_handle());

        const uint32_t eff_kv = (window > 0u) ? std::min(seq_kv, window) : seq_kv;
        if (M <= 4u && eff_kv >= 256u) {
            const uint32_t base_blks = std::max<uint32_t>(1u, M * nh);
            const uint32_t target_sp = std::min<uint32_t>(16u, std::max<uint32_t>(2u, (std::max<uint32_t>(num_sms_, 32u) * 2u) / base_blks));
            const uint32_t n_splits  = std::min<uint32_t>(target_sp, std::max<uint32_t>(1u, eff_kv / 64u));
            if (n_splits >= 2u) {
                const std::size_t need_po = static_cast<std::size_t>(M) * nh * n_splits * hd * sizeof(float);
                const std::size_t need_ml = static_cast<std::size_t>(M) * nh * n_splits * 2u * sizeof(float);
                if (!splitk_po_ || splitk_po_->size_bytes() < need_po) {
                    auto bo = allocate(need_po, MemDomain::DeviceLocal);
                    if (!bo) return bo.status();
                    splitk_po_ = std::move(*bo);
                }
                if (!splitk_ml_ || splitk_ml_->size_bytes() < need_ml) {
                    auto bm = allocate(need_ml, MemDomain::DeviceLocal);
                    if (!bm) return bm.status();
                    splitk_ml_ = std::move(*bm);
                }
                const dim3 g1(n_splits, nh, M);
                auto* po = static_cast<float*>(splitk_po_->native_handle());
                auto* ml = static_cast<float*>(splitk_ml_->native_handle());
                switch (kv_dtype) {
                    case KVDType::F32:
                        si::gpu::k_inkling2_attn_rel_sink_splitk_p1<0u><<<g1, 128u, 0, stream_->handle()>>>(
                            qp, kcp, vcp, rp, relp, po, ml, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window, n_splits);
                        break;
                    case KVDType::F16:
                        si::gpu::k_inkling2_attn_rel_sink_splitk_p1<1u><<<g1, 128u, 0, stream_->handle()>>>(
                            qp, kcp, vcp, rp, relp, po, ml, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window, n_splits);
                        break;
                    case KVDType::I8:
                        si::gpu::k_inkling2_attn_rel_sink_splitk_p1<2u><<<g1, 128u, 0, stream_->handle()>>>(
                            qp, kcp, vcp, rp, relp, po, ml, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window, n_splits);
                        break;
                    case KVDType::NVFP4:
                        si::gpu::k_inkling2_attn_rel_sink_splitk_p1<5u><<<g1, 128u, 0, stream_->handle()>>>(
                            qp, kcp, vcp, rp, relp, po, ml, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window, n_splits);
                        break;
                    default: break;
                }
                const dim3 g2(M, nh, 1u);
                si::gpu::k_inkling2_attn_rel_sink_splitk_p2<<<g2, 128u, 0, stream_->handle()>>>(
                    po, ml, sinkp, gatep, op, M, nh, hd, n_splits);
                return check_launch();
            }
        }

        if (has_tensor_cores_ && has_int8_mma_ && M >= 16u && hd <= 128u && (hd & 15u) == 0u) {
            const dim3 fgrid((M + 63u) / 64u, nh, 1u);
            switch (kv_dtype) {
                case KVDType::F32:
                    si::gpu::k_inkling2_attn_rel_sink_fa2_tc<0u><<<fgrid, 128u, 0, stream_->handle()>>>(
                        qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                    break;
                case KVDType::F16:
                    si::gpu::k_inkling2_attn_rel_sink_fa2_tc<1u><<<fgrid, 128u, 0, stream_->handle()>>>(
                        qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                    break;
                case KVDType::I8:
                    si::gpu::k_inkling2_attn_rel_sink_fa2_tc<2u><<<fgrid, 128u, 0, stream_->handle()>>>(
                        qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                    break;
                case KVDType::NVFP4:
                    si::gpu::k_inkling2_attn_rel_sink_fa2_tc<5u><<<fgrid, 128u, 0, stream_->handle()>>>(
                        qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                    break;
                default: break;
            }
            return check_launch();
        }
        if (M >= 16u && hd <= 128u) {
            const dim3 pgrid((M + 3u) / 4u, nh, 1u);
            switch (kv_dtype) {
                case KVDType::F32:
                    si::gpu::k_inkling2_attn_rel_sink_prefill<0u><<<pgrid, 128u, 0, stream_->handle()>>>(
                        qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                    break;
                case KVDType::F16:
                    si::gpu::k_inkling2_attn_rel_sink_prefill<1u><<<pgrid, 128u, 0, stream_->handle()>>>(
                        qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                    break;
                case KVDType::I8:
                    si::gpu::k_inkling2_attn_rel_sink_prefill<2u><<<pgrid, 128u, 0, stream_->handle()>>>(
                        qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                    break;
                case KVDType::NVFP4:
                    si::gpu::k_inkling2_attn_rel_sink_prefill<5u><<<pgrid, 128u, 0, stream_->handle()>>>(
                        qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                    break;
                default: break;
            }
            return check_launch();
        }

        const dim3 grid(M, nh, 1u);
        switch (kv_dtype) {
            case KVDType::F32:
                si::gpu::k_inkling2_attn_rel_sink<0u><<<grid, 128u, 0, stream_->handle()>>>(
                    qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                break;
            case KVDType::F16:
                si::gpu::k_inkling2_attn_rel_sink<1u><<<grid, 128u, 0, stream_->handle()>>>(
                    qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                break;
            case KVDType::I8:
                si::gpu::k_inkling2_attn_rel_sink<2u><<<grid, 128u, 0, stream_->handle()>>>(
                    qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                break;
            case KVDType::NVFP4:
                si::gpu::k_inkling2_attn_rel_sink<5u><<<grid, 128u, 0, stream_->handle()>>>(
                    qp, kcp, vcp, rp, relp, sinkp, gatep, op, M, seq_kv, pos_offset, nh, nkv, hd, d_rel, extent, window);
                break;
            default: break;
        }
        return check_launch();
    }

    Status op_inkling2_rms_concat(Stream&, const Buffer& x, const Buffer& msg,
                                  Buffer& out, uint32_t M, uint32_t H, float eps) override {
        if (M == 0u || H == 0u) return Status::ok();
        cudaSetDevice(dev_id_);
        const dim3 grid(M, 2u, 1u);
        si::gpu::k_inkling2_rms_concat<<<grid, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const float*>(msg.native_handle()),
            static_cast<float*>(out.native_handle()),
            M, H, eps);
        return check_launch();
    }

    Status op_inkling2_controller_blend(Stream&, const Buffer& x, const Buffer& msg,
                                        const Buffer& forget_in, const Buffer& gain_in,
                                        Buffer& out, uint32_t M, uint32_t H) override {
        const std::size_t count = static_cast<std::size_t>(M) * H;
        if (count == 0u) return Status::ok();
        cudaSetDevice(dev_id_);
        const uint32_t grd = static_cast<uint32_t>((count + 255u) / 256u);
        si::gpu::k_inkling2_controller_blend<<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(x.native_handle()),
            static_cast<const float*>(msg.native_handle()),
            static_cast<const float*>(forget_in.native_handle()),
            static_cast<const float*>(gain_in.native_handle()),
            static_cast<float*>(out.native_handle()),
            count);
        return check_launch();
    }

    Status op_inkling2_situ_mul(Stream&, const Buffer& gate, const Buffer& up,
                                Buffer& out, std::size_t count,
                                float gate_cap, float up_cap) override {
        if (count == 0u) return Status::ok();
        cudaSetDevice(dev_id_);
        const uint32_t grd = static_cast<uint32_t>((count + 255u) / 256u);
        si::gpu::k_inkling2_situ_mul<<<grd, 256u, 0, stream_->handle()>>>(
            static_cast<const float*>(gate.native_handle()),
            static_cast<const float*>(up.native_handle()),
            static_cast<float*>(out.native_handle()),
            count, gate_cap, up_cap);
        return check_launch();
    }

private:
    static constexpr std::size_t kPinnedH2DBytes = 64u * 1024u;
    static constexpr std::size_t kLargePinnedH2DBytes = 2u * 1024u * 1024u;
    static constexpr std::size_t kBgPinnedH2DBytes = 4u * 1024u * 1024u;
    static constexpr uint32_t kH2DRingSlots = 8u;
    static constexpr std::size_t kPinnedD2HBytes = 1024u * 1024u;
    int dev_id_ = 0;
    bool has_tensor_cores_ = false;
    bool has_int8_mma_ = false;
    bool has_fp4_tc_ = false;
    bool has_fp4_mma_ = false;
    bool has_coop_launch_ = false;
    uint32_t num_sms_ = 0u;
    uint32_t gdn_coop_grd_ = 0u;
    uint32_t gdn_mb_coop_grd_ = 0u;
    cublasHandle_t cublas_ = nullptr;
    cublasLtHandle_t cublaslt_ = nullptr;
    bool use_mem_pool_ = false;
    void* pinned_h2d_ = nullptr;
    cudaEvent_t h2d_ev_[kH2DRingSlots]{};
    bool h2d_in_flight_[kH2DRingSlots]{};
    uint32_t h2d_slot_ = 0u;
    void* large_pinned_h2d_ = nullptr;
    cudaEvent_t large_h2d_ev_[kH2DRingSlots]{};
    bool large_h2d_in_flight_[kH2DRingSlots]{};
    uint32_t large_h2d_slot_ = 0u;
    std::mutex bg_h2d_mu_;
    cudaStream_t bg_h2d_stream_ = nullptr;
    cudaEvent_t bg_ev_[4]{};
    cudaEvent_t bg_compute_ev_[4]{};
    cudaEvent_t bg_sync_ev_ = nullptr;
    void* bg_pinned_h2d_ = nullptr;
    void* pinned_d2h_ = nullptr;
    DeviceInfo info_{};
    std::unique_ptr<CudaStream> stream_;
    BufferPtr q8_act_;
    BufferPtr splitk_po_;
    BufferPtr splitk_ml_;
    BufferPtr fa2_splitk_po_;
    BufferPtr fa2_splitk_ml_;
    BufferPtr gdn_conv_out_;
    BufferPtr gdn_c16_ws_;
    BufferPtr moe_top_ids_;
    BufferPtr moe_top_w_;
    BufferPtr moe_gate_tmp_;
    BufferPtr moe_act_;
    BufferPtr moe_q8_act_;
    BufferPtr moe_exp_off_;
    BufferPtr moe_sorted_pair_;
    BufferPtr hc_n_;
    BufferPtr hc_lo_;
    BufferPtr hc_lo_inj_;
    BufferPtr hc_gate_;
    BufferPtr cublas_a_f16_;
    BufferPtr cublas_b_f16_;
    BufferPtr nvfp4_a_;
    BufferPtr nvfp4_a_sf_;
    BufferPtr nvfp4_b_;
    BufferPtr nvfp4_b_sf_;
    BufferPtr nvfp4_c_pad_;
    BufferPtr cublaslt_ws_;
    struct Nvfp4Plan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr;
        cublasLtMatrixLayout_t layB = nullptr;
        cublasLtMatrixLayout_t layC = nullptr;
        cublasLtMatmulAlgo_t algo{};
        const void* a_sf_ptr = nullptr;
        const void* b_sf_ptr = nullptr;
        bool valid = false;
    };
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    static uint32_t nvfp4_m_bucket(uint32_t M_pad) noexcept {
        if (M_pad <= 16u)  return 0u;
        if (M_pad <= 32u)  return 1u;
        if (M_pad <= 64u)  return 2u;
        if (M_pad <= 128u) return 3u;
        if (M_pad <= 256u) return 4u;
        if (M_pad <= 512u) return 5u;
        return 6u;
    }

    Nvfp4Plan* get_or_create_nvfp4_plan(uint32_t M_pad, uint32_t N_pad, uint32_t K,
                                        bool c_is_f16,
                                        const void* a_mat, const void* a_sc_ptr,
                                        const void* b_mat, const void* b_sc_ptr,
                                        void* c_mat, std::size_t ws_bytes,
                                        bool can_autotune) {
        const uint64_t key = (c_is_f16 ? (1ULL << 63) : 0ULL) |
                             (static_cast<uint64_t>(M_pad) << 40) |
                             (static_cast<uint64_t>(N_pad) << 20) |
                             static_cast<uint64_t>(K);
        if (auto it = nvfp4_plan_cache_.find(key); it != nvfp4_plan_cache_.end()) {
            return &it->second;
        }
        if (capturing_graph_) return nullptr;
        Nvfp4Plan plan{};
        if (cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
            const cublasOperation_t opA = CUBLAS_OP_T;
            const cublasOperation_t opB = CUBLAS_OP_N;
            const cublasLtMatmulMatrixScale_t sc_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
            (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
            (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc_mode, sizeof(sc_mode));
            (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc_mode, sizeof(sc_mode));
            (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc_ptr, sizeof(a_sc_ptr));
            (void)cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc_ptr, sizeof(b_sc_ptr));
            plan.a_sf_ptr = a_sc_ptr;
            plan.b_sf_ptr = b_sc_ptr;
            const cudaDataType_t c_type = c_is_f16 ? CUDA_R_16F : CUDA_R_32F;
            if (cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_4F_E2M1, K, N_pad, K) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_4F_E2M1, K, M_pad, K) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&plan.layC, c_type, N_pad, M_pad, N_pad) == CUBLAS_STATUS_SUCCESS) {
                const uint64_t akey = (c_is_f16 ? (1ULL << 63) : 0ULL) |
                                      (static_cast<uint64_t>(nvfp4_m_bucket(M_pad)) << 40) |
                                      (static_cast<uint64_t>(N_pad) << 20) |
                                      static_cast<uint64_t>(K);
                if (auto ait = nvfp4_algo_cache_.find(akey); ait != nvfp4_algo_cache_.end()) {
                    plan.algo = ait->second;
                    plan.valid = true;
                } else {
                    cublasLtMatmulPreference_t pref = nullptr;
                    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                        (void)cublasLtMatmulPreferenceSetAttribute(
                            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                        constexpr int kMaxHeur = 8;
                        cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
                        int found = 0;
                        if (cublasLtMatmulAlgoGetHeuristic(cublaslt_, plan.desc, plan.layA, plan.layB,
                                                           plan.layC, plan.layC, pref, kMaxHeur,
                                                           heurs, &found) == CUBLAS_STATUS_SUCCESS &&
                            found > 0) {
                            int best_idx = 0;
                            static const bool disable_tune = []() {
                                const char* v = std::getenv("SI_DISABLE_NVFP4_AUTOTUNE");
                                return v && v[0] == '1';
                            }();
                            static const bool log_tune = []() {
                                const char* v = std::getenv("SI_PROFILE_NVFP4_TUNE");
                                return v && v[0] == '1';
                            }();
                            // Autotune compute-bound large-M prefill (K > N); DRAM-bound M<=32 uses heurs[0]
                            // to avoid L2-warm single-matrix autotune bias on cold multi-layer DRAM traffic.
                            const bool should_tune = (M_pad >= 128u && N_pad >= 1024u && K > N_pad);
                            if (!disable_tune && can_autotune && found > 1 && should_tune &&
                                a_mat && b_mat && c_mat && cublaslt_ws_) {
                                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                                if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                                    const float alpha_t = 1.0f, beta_t = 0.0f;
                                    float best_ms = 1e30f;
                                    float h0_ms = -1.0f;
                                    // Warm clocks/caches twice with heuristic 0 before single-shot timing each candidate
                                    for (int wi = 0; wi < 2; ++wi) {
                                        (void)cublasLtMatmul(cublaslt_, plan.desc, &alpha_t,
                                                             a_mat, plan.layA, b_mat, plan.layB,
                                                             &beta_t, c_mat, plan.layC, c_mat, plan.layC,
                                                             &heurs[0].algo, cublaslt_ws_->native_handle(),
                                                             ws_bytes, stream_->handle());
                                    }
                                    for (int hi = 0; hi < found; ++hi) {
                                        if (heurs[hi].workspaceSize > ws_bytes) continue;
                                        cudaEventRecord(ev0, stream_->handle());
                                        const cublasStatus_t tst = cublasLtMatmul(
                                            cublaslt_, plan.desc, &alpha_t,
                                            a_mat, plan.layA, b_mat, plan.layB,
                                            &beta_t, c_mat, plan.layC, c_mat, plan.layC,
                                            &heurs[hi].algo, cublaslt_ws_->native_handle(),
                                            ws_bytes, stream_->handle());
                                        cudaEventRecord(ev1, stream_->handle());
                                        if (tst != CUBLAS_STATUS_SUCCESS) continue;
                                        cudaEventSynchronize(ev1);
                                        float ms = 0.0f;
                                        if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f) {
                                            if (hi == 0) h0_ms = ms;
                                            if (ms < best_ms) {
                                                best_ms = ms;
                                                best_idx = hi;
                                            }
                                        }
                                    }
                                    if (log_tune) {
                                        std::fprintf(stderr,
                                            "[nvfp4-tune] M=%u N=%u K=%u f16c=%d found=%d best=%d h0=%.4fms best=%.4fms\n",
                                            M_pad, N_pad, K, c_is_f16 ? 1 : 0, found, best_idx, h0_ms, best_ms);
                                    }
                                }
                                if (ev0) cudaEventDestroy(ev0);
                                if (ev1) cudaEventDestroy(ev1);
                            }
                            plan.algo = heurs[best_idx].algo;
                            plan.valid = true;
                            nvfp4_algo_cache_.emplace(akey, plan.algo);
                        }
                        cublasLtMatmulPreferenceDestroy(pref);
                    }
                }
            }
        }
        if (plan.valid) {
            return &nvfp4_plan_cache_.emplace(key, plan).first->second;
        }
        if (plan.layC) cublasLtMatrixLayoutDestroy(plan.layC);
        if (plan.layB) cublasLtMatrixLayoutDestroy(plan.layB);
        if (plan.layA) cublasLtMatrixLayoutDestroy(plan.layA);
        if (plan.desc) cublasLtMatmulDescDestroy(plan.desc);
        return nullptr;
    }
#endif
    std::unordered_map<uint64_t, Nvfp4Plan> nvfp4_plan_cache_;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> nvfp4_algo_cache_;
    BufferPtr phase_arena_;
    BufferPtr shexp_act_;
    BufferPtr shexp_scale_;
    BufferPtr ple_gv_;
    BufferPtr ple_gvn_;
    BufferPtr topk_part_ids_;
    BufferPtr topk_part_vals_;
    static constexpr uint32_t kMaxGraphSlots = 16u;
    cudaGraphExec_t decode_graph_exec_[kMaxGraphSlots]{};
    bool capturing_graph_ = false;
    uint32_t* d_pos_ = nullptr;
    uint32_t* h_pos_pinned_ = nullptr;
    uint32_t pos_slot_ = 0u;
    float* d_argmax_val_ = nullptr;
    int32_t* d_argmax_idx_ = nullptr;
    int32_t* d_argmax_out_ = nullptr;
    float* d_argmax_out_val_ = nullptr;
    int32_t* h_argmax_pinned_ = nullptr;
    float* h_argmax_val_pinned_ = nullptr;
    LogitFilterRow* d_lf_rows_ = nullptr;
    LogitFilterRow* h_lf_rows_pinned_ = nullptr;
    static constexpr uint32_t kMaxProfRecs = 1024u;
    bool prof_ops_ = []() {
        const char* v = std::getenv("SI_PROFILE_CUDA_OPS");
        return v && v[0] == '1';
    }();
    uint32_t prof_m_ = []() {
        const char* v = std::getenv("SI_PROFILE_CUDA_OPS_M");
        int m = v ? std::atoi(v) : 1;
        return (m >= 1 && m <= 2048) ? static_cast<uint32_t>(m) : 1u;
    }();
    std::vector<ProfRec> prof_recs_;
    uint32_t prof_count_ = 0u;
    uint32_t prof_tokens_ = 0u;
};

Device& CudaBuffer::device() const noexcept { return dev_; }
Device& CudaStream::device() const noexcept { return dev_; }

class CudaBackend final : public Backend {
public:
    std::string name() const override { return "cuda"; }
    std::string version() const override { return SI_VERSION_STRING; }

    Status initialize() override {
        int count = 0;
        cudaError_t e = cudaGetDeviceCount(&count);
        if (e != cudaSuccess || count <= 0) {
            return Status::not_found("No CUDA devices found");
        }
        for (int i = 0; i < count; ++i) {
            auto dev = std::make_unique<CudaDevice>(i);
            if (dev->init()) {
                devices_.push_back(std::move(dev));
            }
        }
        if (devices_.empty()) return Status::not_found("No usable CUDA devices");
        return Status::ok();
    }

    std::vector<Device*> devices() override {
        std::vector<Device*> out;
        out.reserve(devices_.size());
        for (auto& d : devices_) out.push_back(d.get());
        return out;
    }

private:
    std::vector<std::unique_ptr<CudaDevice>> devices_;
};

} // namespace

} // namespace si::cuda

extern "C" {

si::Backend* si_create_backend(uint32_t* out_abi_version) {
    if (out_abi_version) *out_abi_version = SI_HAL_ABI_VERSION;
    return new si::cuda::CudaBackend();
}

void si_destroy_backend(si::Backend* backend) {
    delete backend;
}

} // extern "C"
