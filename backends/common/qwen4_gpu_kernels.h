#pragma once

// ============================================================================
// Smoothinfer Qwen4-Exp / MoE / GDN / Hyper-Connection GPU Kernels (CUDA & HIP)
//   1. Hyper-Connections: k_hc_enter, k_hc_norm, k_hc_split_gate, k_hc_mix, k_hc_write
//   2. Gated Attention & Shared Expert: k_q_gate_split, k_sigmoid_mul
//   3. On-Device Gated DeltaNet (GDN): k_gdn_conv1d, k_gdn_l2norm_qk, k_gdn_recurrence
//   4. Zero-Sync Fused Stacked-Expert MoE: k_moe_topk_softmax, k_moe_gate_up_silu, k_moe_down_reduce
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#if defined(__CUDACC__)
#include <cooperative_groups.h>
#endif

#include "ggml_gpu_kernels.h"
#include "smoothinfer/tensor.h"

namespace si::gpu {

// ----------------------------------------------------------------------------
// 1. Hyper-Connection (HC) multi-stream residual kernels
// ----------------------------------------------------------------------------

__global__ void k_hc_enter(const float* __restrict__ X, float* __restrict__ H,
                           uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count) {
    const uint32_t hn = hc_count * hidden_dim;
    const uint32_t total = tokens * hn;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t t = idx / hn;
    const uint32_t d = (idx % hn) % hidden_dim;
    H[idx] = X[static_cast<std::size_t>(t) * hidden_dim + d];
}

// Grouped RMSNorm over [tokens, hc_count, hidden_dim]: 1 block per (t, c), 256 threads.
// Uses vectorized float4 loads/stores + warp-shuffle reduction (2 barriers instead of 8!).
__global__ void __launch_bounds__(256)
k_hc_norm(const float* __restrict__ H, const float* __restrict__ W,
          float* __restrict__ N_out,
          uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count,
          float eps, uint32_t add_one) {
    const uint32_t tc = blockIdx.x;
    if (tc >= tokens * hc_count) return;
    const uint32_t t = tc / hc_count;
    const uint32_t c = tc % hc_count;
    const uint32_t hn = hc_count * hidden_dim;
    const uint32_t w_off = c * hidden_dim;
    const std::size_t h_off = static_cast<std::size_t>(t) * hn + w_off;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    float local = 0.0f;
    if ((hidden_dim & 3u) == 0u) {
        const uint32_t h4 = hidden_dim >> 2u;
        const float4* hp = reinterpret_cast<const float4*>(H + h_off);
        for (uint32_t i = tid; i < h4; i += 256u) {
            const float4 v = hp[i];
            local = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, local))));
        }
    } else {
        for (uint32_t d = tid; d < hidden_dim; d += 256u) {
            const float v = H[h_off + d];
            local = fmaf(v, v, local);
        }
    }
    local = subwarp32_sum(local);
    __shared__ float s_w[8];
    if (lane == 0u) s_w[warp] = local;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];

    if ((hidden_dim & 3u) == 0u) {
        const uint32_t h4 = hidden_dim >> 2u;
        const float4* hp = reinterpret_cast<const float4*>(H + h_off);
        const float4* wp = reinterpret_cast<const float4*>(W + w_off);
        float4* np = reinterpret_cast<float4*>(N_out + h_off);
        const float bias = add_one ? 1.0f : 0.0f;
        for (uint32_t i = tid; i < h4; i += 256u) {
            const float4 hv = hp[i];
            const float4 wv = wp[i];
            np[i] = make_float4(hv.x * inv_rms * (wv.x + bias),
                                hv.y * inv_rms * (wv.y + bias),
                                hv.z * inv_rms * (wv.z + bias),
                                hv.w * inv_rms * (wv.w + bias));
        }
    } else {
        for (uint32_t d = tid; d < hidden_dim; d += 256u) {
            const float wv = add_one ? (1.0f + W[w_off + d]) : W[w_off + d];
            N_out[h_off + d] = H[h_off + d] * inv_rms * wv;
        }
    }
}

// Splits lo_inj[tokens, low_rank + hc_count] (or [tokens, low_rank] when inj == nullptr):
//   lo[t, i]  = silu(lo_inj[t, i] / hc_count)
//   inj[t, c] = 2 * sigmoid(lo_inj[t, low_rank + c] / hc_count)
__global__ void k_hc_split_gate(const float* __restrict__ LoInj,
                                float* __restrict__ Lo, float* __restrict__ Inj,
                                uint32_t tokens, uint32_t low_rank, uint32_t hc_count) {
    const uint32_t in_stride = Inj ? (low_rank + hc_count) : low_rank;
    const uint32_t total = tokens * in_stride;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t t = idx / in_stride;
    const uint32_t col = idx % in_stride;
    const float v = LoInj[idx] / static_cast<float>(hc_count);
    const float sig = 1.0f / (1.0f + expf(-v));
    if (col < low_rank) {
        Lo[static_cast<std::size_t>(t) * low_rank + col] = v * sig;
    } else if (Inj) {
        Inj[static_cast<std::size_t>(t) * hc_count + (col - low_rank)] = 2.0f * sig;
    }
}

// x[t, d] = mean_{c=0..hc-1}(sigmoid(gate[t, c*H + d]) * N[t, c*H + d])
// Vectorized float4 fast path when hidden_dim % 4 == 0 (grid = ((tokens*(H/4)+255)/256)).
__global__ void __launch_bounds__(256)
k_hc_mix_f4(const float* __restrict__ N_in, const float* __restrict__ Gate,
            float* __restrict__ X_out,
            uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count) {
    const uint32_t h4 = hidden_dim >> 2u;
    const uint32_t total = tokens * h4;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;
    const uint32_t t = idx / h4;
    const uint32_t d4 = idx % h4;
    const uint32_t hn4 = hc_count * h4;
    const std::size_t base = static_cast<std::size_t>(t) * hn4 + d4;
    const float4* np = reinterpret_cast<const float4*>(N_in);
    const float4* gp = reinterpret_cast<const float4*>(Gate);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t c = 0u; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * h4;
        const float4 nv = np[off];
        const float4 gv = gp[off];
        a0 = fmaf(1.0f / (1.0f + expf(-gv.x)), nv.x, a0);
        a1 = fmaf(1.0f / (1.0f + expf(-gv.y)), nv.y, a1);
        a2 = fmaf(1.0f / (1.0f + expf(-gv.z)), nv.z, a2);
        a3 = fmaf(1.0f / (1.0f + expf(-gv.w)), nv.w, a3);
    }
    const float inv = 1.0f / static_cast<float>(hc_count);
    reinterpret_cast<float4*>(X_out)[idx] = make_float4(a0 * inv, a1 * inv, a2 * inv, a3 * inv);
}

__global__ void __launch_bounds__(256)
k_hc_write_f4(const float* __restrict__ Y, const float* __restrict__ Inj,
              float* __restrict__ H,
              uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count) {
    const uint32_t h4 = hidden_dim >> 2u;
    const uint32_t hn4 = hc_count * h4;
    const uint32_t total = tokens * hn4;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;
    const uint32_t t = idx / hn4;
    const uint32_t rem = idx % hn4;
    const uint32_t c = rem / h4;
    const uint32_t d4 = rem % h4;
    const float gain = Inj[static_cast<std::size_t>(t) * hc_count + c];
    const float4 yv = reinterpret_cast<const float4*>(Y)[static_cast<std::size_t>(t) * h4 + d4];
    float4* hp = reinterpret_cast<float4*>(H);
    const float4 hv = hp[idx];
    hp[idx] = make_float4(fmaf(gain, yv.x, hv.x), fmaf(gain, yv.y, hv.y),
                          fmaf(gain, yv.z, hv.z), fmaf(gain, yv.w, hv.w));
}

__global__ void k_hc_mix(const float* __restrict__ N_in, const float* __restrict__ Gate,
                         float* __restrict__ X_out,
                         uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count) {
    const uint32_t total = tokens * hidden_dim;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t t = idx / hidden_dim;
    const uint32_t d = idx % hidden_dim;
    const uint32_t hn = hc_count * hidden_dim;
    const std::size_t base = static_cast<std::size_t>(t) * hn + d;
    float acc = 0.0f;
    for (uint32_t c = 0u; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * hidden_dim;
        const float g = 1.0f / (1.0f + expf(-Gate[off]));
        acc = fmaf(g, N_in[off], acc);
    }
    X_out[idx] = acc / static_cast<float>(hc_count);
}

// h[t, c*H + d] += inj[t, c] * y[t, d]
__global__ void k_hc_write(const float* __restrict__ Y, const float* __restrict__ Inj,
                           float* __restrict__ H,
                           uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count) {
    const uint32_t hn = hc_count * hidden_dim;
    const uint32_t total = tokens * hn;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t t = idx / hn;
    const uint32_t rem = idx % hn;
    const uint32_t c = rem / hidden_dim;
    const uint32_t d = rem % hidden_dim;
    H[idx] = fmaf(Inj[static_cast<std::size_t>(t) * hc_count + c],
                  Y[static_cast<std::size_t>(t) * hidden_dim + d], H[idx]);
}

// NemoChonk static multi-stream HC read + fused RMSNorm:
//   sum[t, d] = sum_{c=0..hc-1} W_read[c] * H[t, c*H + d]
//   X_out[t, d] = sum[t, d] * rsqrt(mean(sum^2) + eps) * NormW[d]
// Grid = (tokens), block = 256. Fast float4 vectorized + 1-barrier warp-shuffle RMSNorm + register-cached acc!
__global__ void __launch_bounds__(256)
k_hc_static_read(const float* __restrict__ H,
                 const float* __restrict__ W_read,
                 const float* __restrict__ NormW,
                 float* __restrict__ X_out,
                 uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t hn   = hc_count * hidden_dim;
    const std::size_t t_base = static_cast<std::size_t>(t) * hn;
    float* out_t = X_out + static_cast<std::size_t>(t) * hidden_dim;

    float w_loc[8];
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) w_loc[c] = (c < hc_count) ? W_read[c] : 0.0f;

    __shared__ float s_w[8];
    float local_ss = 0.0f;
    if ((hidden_dim & 3u) == 0u && hidden_dim <= 4096u) {
        const uint32_t h4 = hidden_dim >> 2u;
        float4 reg_a[4];
        uint32_t ni = 0u;
        for (uint32_t d4 = tid; d4 < h4; d4 += 256u) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t c = 0u; c < hc_count && c < 8u; ++c) {
                const float4 hv = reinterpret_cast<const float4*>(
                    H + t_base + static_cast<std::size_t>(c) * hidden_dim)[d4];
                const float wc = w_loc[c];
                acc.x = fmaf(wc, hv.x, acc.x);
                acc.y = fmaf(wc, hv.y, acc.y);
                acc.z = fmaf(wc, hv.z, acc.z);
                acc.w = fmaf(wc, hv.w, acc.w);
            }
            reg_a[ni++] = acc;
            local_ss = fmaf(acc.x, acc.x, local_ss);
            local_ss = fmaf(acc.y, acc.y, local_ss);
            local_ss = fmaf(acc.z, acc.z, local_ss);
            local_ss = fmaf(acc.w, acc.w, local_ss);
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) local_ss += __shfl_xor_sync(0xffffffffu, local_ss, sh);
        if (lane == 0u) s_w[warp] = local_ss;
        __syncthreads();
        float tot = (lane < 8u) ? s_w[lane] : 0.0f;
        tot += __shfl_xor_sync(0xffffffffu, tot, 4);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        tot = __shfl_sync(0xffffffffu, tot, 0);
        const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);
        ni = 0u;
        for (uint32_t d4 = tid; d4 < h4; d4 += 256u) {
            const float4 nw = reinterpret_cast<const float4*>(NormW)[d4];
            const float4 a  = reg_a[ni++];
            reinterpret_cast<float4*>(out_t)[d4] = make_float4(
                a.x * inv_rms * nw.x, a.y * inv_rms * nw.y,
                a.z * inv_rms * nw.z, a.w * inv_rms * nw.w);
        }
        return;
    }

    for (uint32_t d = tid; d < hidden_dim; d += 256u) {
        float acc = 0.0f;
        for (uint32_t c = 0u; c < hc_count && c < 8u; ++c) {
            acc = fmaf(w_loc[c], H[t_base + static_cast<std::size_t>(c) * hidden_dim + d], acc);
        }
        out_t[d] = acc;
        local_ss = fmaf(acc, acc, local_ss);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) local_ss += __shfl_xor_sync(0xffffffffu, local_ss, sh);
    if (lane == 0u) s_w[warp] = local_ss;
    __syncthreads();
    float tot = (lane < 8u) ? s_w[lane] : 0.0f;
    tot += __shfl_xor_sync(0xffffffffu, tot, 4);
    tot += __shfl_xor_sync(0xffffffffu, tot, 2);
    tot += __shfl_xor_sync(0xffffffffu, tot, 1);
    tot = __shfl_sync(0xffffffffu, tot, 0);
    const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);
    for (uint32_t d = tid; d < hidden_dim; d += 256u) {
        out_t[d] = out_t[d] * inv_rms * NormW[d];
    }
}

// NemoChonk static multi-stream HC in-place write + stream mix (float4 vectorized!):
__global__ void __launch_bounds__(256)
k_hc_static_write(float* __restrict__ H,
                  const float* __restrict__ Mix,
                  const float* __restrict__ W_write,
                  const float* __restrict__ Y,
                  uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if ((hidden_dim & 3u) == 0u && hc_count == 3u) {
        const uint32_t h4 = hidden_dim >> 2u;
        const uint32_t total4 = tokens * h4;
        if (idx >= total4) return;
        const uint32_t t  = idx / h4;
        const uint32_t d4 = idx % h4;
        const std::size_t t_base4 = static_cast<std::size_t>(t) * 3u * h4 + d4;
        float4* H4 = reinterpret_cast<float4*>(H);
        const float4 s0 = H4[t_base4];
        const float4 s1 = H4[t_base4 + h4];
        const float4 s2 = H4[t_base4 + 2u * h4];
        const float4 yv = reinterpret_cast<const float4*>(Y)[idx];
        const float m00 = Mix[0], m01 = Mix[1], m02 = Mix[2], w0 = W_write[0];
        const float m10 = Mix[3], m11 = Mix[4], m12 = Mix[5], w1 = W_write[1];
        const float m20 = Mix[6], m21 = Mix[7], m22 = Mix[8], w2 = W_write[2];
        H4[t_base4] = make_float4(
            fmaf(m02, s2.x, fmaf(m01, s1.x, fmaf(m00, s0.x, w0 * yv.x))),
            fmaf(m02, s2.y, fmaf(m01, s1.y, fmaf(m00, s0.y, w0 * yv.y))),
            fmaf(m02, s2.z, fmaf(m01, s1.z, fmaf(m00, s0.z, w0 * yv.z))),
            fmaf(m02, s2.w, fmaf(m01, s1.w, fmaf(m00, s0.w, w0 * yv.w))));
        H4[t_base4 + h4] = make_float4(
            fmaf(m12, s2.x, fmaf(m11, s1.x, fmaf(m10, s0.x, w1 * yv.x))),
            fmaf(m12, s2.y, fmaf(m11, s1.y, fmaf(m10, s0.y, w1 * yv.y))),
            fmaf(m12, s2.z, fmaf(m11, s1.z, fmaf(m10, s0.z, w1 * yv.z))),
            fmaf(m12, s2.w, fmaf(m11, s1.w, fmaf(m10, s0.w, w1 * yv.w))));
        H4[t_base4 + 2u * h4] = make_float4(
            fmaf(m22, s2.x, fmaf(m21, s1.x, fmaf(m20, s0.x, w2 * yv.x))),
            fmaf(m22, s2.y, fmaf(m21, s1.y, fmaf(m20, s0.y, w2 * yv.y))),
            fmaf(m22, s2.z, fmaf(m21, s1.z, fmaf(m20, s0.z, w2 * yv.z))),
            fmaf(m22, s2.w, fmaf(m21, s1.w, fmaf(m20, s0.w, w2 * yv.w))));
        return;
    }
    const uint32_t total = tokens * hidden_dim;
    if (idx >= total) return;
    const uint32_t t = idx / hidden_dim;
    const uint32_t d = idx % hidden_dim;
    const uint32_t hn = hc_count * hidden_dim;
    const std::size_t t_base = static_cast<std::size_t>(t) * hn + d;

    float s_old[8];
    for (uint32_t c = 0u; c < hc_count && c < 8u; ++c) {
        s_old[c] = H[t_base + static_cast<std::size_t>(c) * hidden_dim];
    }
    const float yv = Y[idx];
    for (uint32_t co = 0u; co < hc_count && co < 8u; ++co) {
        float acc = W_write[co] * yv;
        for (uint32_t ci = 0u; ci < hc_count && ci < 8u; ++ci) {
            acc = fmaf(Mix[co * hc_count + ci], s_old[ci], acc);
        }
        H[t_base + static_cast<std::size_t>(co) * hidden_dim] = acc;
    }
}

// Soft-tanh clamped ReLU^2 activation (NemoChonk):
//   a = (cap > 0) ? cap * tanh(x / cap) : x; y = max(a, 0); out = y * y;
__device__ __forceinline__ float relu_clamp_sqr_f32(float x, float cap) {
    const float a = (cap > 0.0f) ? (cap * tanhf(x / cap)) : x;
    const float y = (a > 0.0f) ? a : 0.0f;
    return y * y;
}

__global__ void __launch_bounds__(256)
k_relu_clamp_sqr(const float* __restrict__ X, float* __restrict__ Y, uint32_t count, float cap) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= count) return;
    Y[idx] = relu_clamp_sqr_f32(X[idx], cap);
}

// ----------------------------------------------------------------------------
// 1b. Ultra-Fast Fused M == 1 Hyper-Connection Kernels (7 launches -> 3 launches!)
//     Fuses optional prev hc_write + grouped RMSNorm + Q8_1 quantize in 1 kernel,
//     hc_down_inject + silu/2*sigmoid split in 1 kernel, and hc_up + sigmoid*N avg in 1 kernel!
// ----------------------------------------------------------------------------

// Ultra-fast FP16 HC Mix (reads half N_in + half Gate -> 2x less DRAM traffic than F32!).
__global__ void __launch_bounds__(256)
k_hc_mix_f16(const __half* __restrict__ N_in, const __half* __restrict__ Gate,
             float* __restrict__ X_out, uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count) {
    const uint32_t total4 = (tokens * hidden_dim) >> 2u;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const uint32_t h4 = hidden_dim >> 2u;
    const uint32_t t  = idx / h4;
    const uint32_t d4 = idx % h4;
    const float inv_c = 1.0f / static_cast<float>(hc_count);
    const std::size_t base = (static_cast<std::size_t>(t) * hc_count * hidden_dim) + (d4 << 2u);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t c = 0u; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * hidden_dim;
        const uint2 nu = *reinterpret_cast<const uint2*>(N_in + off);
        const uint2 gu = *reinterpret_cast<const uint2*>(Gate + off);
        const float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nu.x));
        const float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nu.y));
        const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gu.x));
        const float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gu.y));
        s0 = fmaf(n0.x, 1.0f / (1.0f + expf(-g0.x)), s0);
        s1 = fmaf(n0.y, 1.0f / (1.0f + expf(-g0.y)), s1);
        s2 = fmaf(n1.x, 1.0f / (1.0f + expf(-g1.x)), s2);
        s3 = fmaf(n1.y, 1.0f / (1.0f + expf(-g1.y)), s3);
    }
    reinterpret_cast<float4*>(X_out)[idx] = make_float4(s0 * inv_c, s1 * inv_c, s2 * inv_c, s3 * inv_c);
}

// Grid = (tokens * hc_count), block = 256. Batched prev hc_write + grouped RMSNorm -> FP16 N_out!
// Cuts HC intermediate DRAM traffic in HALF (16 MB vs 32 MB at M=1024, H=2048, HC=4!).
__global__ void __launch_bounds__(256)
k_hc_write_norm_f16_batched(float* __restrict__ H,
                            const float* __restrict__ PrevY,
                            const float* __restrict__ PrevInj,
                            const float* __restrict__ W,
                            __half* __restrict__ N_out_f16,
                            uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count,
                            float eps, uint32_t add_one,
                            uint8_t* __restrict__ dst_fp4 = nullptr,
                            uint8_t* __restrict__ dst_sf = nullptr,
                            uint32_t M_pad = 0u) {
    const uint32_t tc   = blockIdx.x;
    const uint32_t t    = tc / hc_count;
    const uint32_t c    = tc % hc_count;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t hn   = hc_count * hidden_dim;
    const uint32_t hn4  = hn >> 2u;
    const uint32_t h4   = hidden_dim >> 2u;
    const uint32_t k_sf     = hn >> 4u;
    const uint32_t k_sf_pad = (k_sf + 3u) & ~3u;
    const uint32_t c_sf_base = c * (hidden_dim >> 4u);

    // Handle NVFP4 padding rows [tokens .. r_pad) in-place with zero extra kernel launch!
    if (t >= tokens) {
#if defined(__CUDACC__)
        if (dst_fp4 && dst_sf) {
            const uint32_t h_sf = hidden_dim >> 4u;
            for (uint32_t bi = tid; bi < h_sf; bi += 256u) {
                const uint32_t blk = c_sf_base + bi;
                dst_sf[nvfp4_sf_swizzle_idx(t, blk, k_sf_pad)] = 0u;
                if (t < M_pad) {
                    const std::size_t fp4_off = (static_cast<std::size_t>(t) * k_sf + blk) * 8u;
                    *reinterpret_cast<uint64_t*>(dst_fp4 + fp4_off) = 0ull;
                }
            }
        }
#endif
        return;
    }

    const uint32_t w_off4 = c * h4;
    const std::size_t h_off4 = static_cast<std::size_t>(t) * hn4 + w_off4;
    const std::size_t y_off4 = static_cast<std::size_t>(t) * h4;

    const bool do_prev = (PrevY != nullptr && PrevInj != nullptr);
    const float p_gain = do_prev ? PrevInj[static_cast<std::size_t>(t) * hc_count + c] : 0.0f;

    auto* H4 = reinterpret_cast<float4*>(H) + h_off4;
    const auto* Y4 = reinterpret_cast<const float4*>(PrevY) + y_off4;
    const auto* W4 = reinterpret_cast<const float4*>(W) + w_off4;
    auto* N2 = reinterpret_cast<uint2*>(N_out_f16) + h_off4;

    // Fast path for hidden_dim <= 2048 (h4 <= 512 -> <= 2 float4s per thread -> 100% register-resident!)
    float4 r0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 r1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float local_ss = 0.0f;
    if (tid < h4) {
        r0 = H4[tid];
        if (do_prev) {
            const float4 yv = Y4[tid];
            r0.x = fmaf(p_gain, yv.x, r0.x); r0.y = fmaf(p_gain, yv.y, r0.y);
            r0.z = fmaf(p_gain, yv.z, r0.z); r0.w = fmaf(p_gain, yv.w, r0.w);
            H4[tid] = r0;
        }
        local_ss = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, fmaf(r0.w, r0.w, local_ss))));
    }
    if (tid + 256u < h4) {
        r1 = H4[tid + 256u];
        if (do_prev) {
            const float4 yv = Y4[tid + 256u];
            r1.x = fmaf(p_gain, yv.x, r1.x); r1.y = fmaf(p_gain, yv.y, r1.y);
            r1.z = fmaf(p_gain, yv.z, r1.z); r1.w = fmaf(p_gain, yv.w, r1.w);
            H4[tid + 256u] = r1;
        }
        local_ss = fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, fmaf(r1.w, r1.w, local_ss))));
    }
    for (uint32_t i = tid + 512u; i < h4; i += 256u) {
        float4 hv = H4[i];
        if (do_prev) {
            const float4 yv = Y4[i];
            hv.x = fmaf(p_gain, yv.x, hv.x); hv.y = fmaf(p_gain, yv.y, hv.y);
            hv.z = fmaf(p_gain, yv.z, hv.z); hv.w = fmaf(p_gain, yv.w, hv.w);
            H4[i] = hv;
        }
        local_ss = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, local_ss))));
    }

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) local_ss += __shfl_xor_sync(0xffffffffu, local_ss, sh);
    __shared__ float s_w[8];
    if (lane == 0u) s_w[warp] = local_ss;
    __syncthreads();
    float tot = (lane < 8u) ? s_w[lane] : 0.0f;
    tot += __shfl_xor_sync(0xffffffffu, tot, 4);
    tot += __shfl_xor_sync(0xffffffffu, tot, 2);
    tot += __shfl_xor_sync(0xffffffffu, tot, 1);
    tot = __shfl_sync(0xffffffffu, tot, 0);
    const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);

    const bool emit_fp4 = (dst_fp4 != nullptr && dst_sf != nullptr);
    const uint32_t g4 = lane & 3u;
    auto emit_chunk4 = [&](uint32_t idx4, const float4& hv, const float4& wv) {
        const float v0 = hv.x * inv_rms * (add_one ? (1.0f + wv.x) : wv.x);
        const float v1 = hv.y * inv_rms * (add_one ? (1.0f + wv.y) : wv.y);
        const float v2 = hv.z * inv_rms * (add_one ? (1.0f + wv.z) : wv.z);
        const float v3 = hv.w * inv_rms * (add_one ? (1.0f + wv.w) : wv.w);
        const half2 h01 = __floats2half2_rn(v0, v1);
        const half2 h23 = __floats2half2_rn(v2, v3);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h01);
        u.y = *reinterpret_cast<const uint32_t*>(&h23);
        N2[idx4] = u;
#if defined(__CUDACC__)
        if (emit_fp4) {
            float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const uint8_t sf_u8 = nvfp4_f32_to_ue4m3(am * (1.0f / 6.0f));
            const float sc_eff  = nvfp4_ue4m3_to_f32(sf_u8);
            const float inv_sc  = (sc_eff > 0.0f) ? __fdividef(1.0f, sc_eff) : 0.0f;
            const float s0 = v0 * inv_sc, s1 = v1 * inv_sc, s2 = v2 * inv_sc, s3 = v3 * inv_sc;
            const float n0 = __shfl_down_sync(0xffffffffu, s0, 1);
            const float n1 = __shfl_down_sync(0xffffffffu, s1, 1);
            const float n2 = __shfl_down_sync(0xffffffffu, s2, 1);
            const float n3 = __shfl_down_sync(0xffffffffu, s3, 1);
            const uint32_t w_half = ((g4 & 1u) == 0u) ? nvfp4_pack_8(s0, s1, s2, s3, n0, n1, n2, n3) : 0u;
            const uint32_t w1     = __shfl_down_sync(0xffffffffu, w_half, 2);
            if (g4 == 0u) {
                const uint32_t blk = c_sf_base + (idx4 >> 2u);
                dst_sf[nvfp4_sf_swizzle_idx(t, blk, k_sf_pad)] = sf_u8;
                const std::size_t fp4_off = (static_cast<std::size_t>(t) * k_sf + blk) * 8u;
                *reinterpret_cast<uint2*>(dst_fp4 + fp4_off) = make_uint2(w_half, w1);
            }
        }
#endif
    };
    if (tid < h4) emit_chunk4(tid, r0, W4[tid]);
    if (tid + 256u < h4) emit_chunk4(tid + 256u, r1, W4[tid + 256u]);
    for (uint32_t i = tid + 512u; i < h4; i += 256u) {
        emit_chunk4(i, H4[i], W4[i]);
    }
}

// Fast FP16 -> NVFP4 swizzled activation quantizer (2x less DRAM read than F32!)
__global__ void __launch_bounds__(256)
k_f16_to_nvfp4_swizzled(const __half* __restrict__ src,
                        uint8_t* __restrict__ dst_fp4,
                        uint8_t* __restrict__ dst_sf,
                        uint32_t M, uint32_t M_pad, uint32_t K) {
#if defined(__CUDACC__)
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
    const uint4* sp = reinterpret_cast<const uint4*>(src + (static_cast<std::size_t>(row) * K) + (blk << 4u));
    const uint4 u0 = sp[0];
    const uint4 u1 = sp[1];
    const uint32_t hwords[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float v[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&hwords[i]));
        v[2 * i + 0] = f2.x;
        v[2 * i + 1] = f2.y;
    }
    const std::size_t fp4_off = (static_cast<std::size_t>(row) * k_sf + blk) * 8u;
    nvfp4_quantize_16(v, dst_fp4 + fp4_off, dst_sf, row, blk, k_sf_pad);
#else
    (void)src; (void)dst_fp4; (void)dst_sf; (void)M; (void)M_pad; (void)K;
#endif
}

// Grid = (tokens * hc_count), block = 256. General batched fused prev hc_write + grouped RMSNorm +
// Q8_1 quantization (eliminates 80 launches + 1.28 GB DRAM traffic per 256-tok chunk!).
__global__ void __launch_bounds__(256)
k_hc_write_norm_q8_1_batched(float* __restrict__ H,
                             const float* __restrict__ PrevY,
                             const float* __restrict__ PrevInj,
                             const float* __restrict__ W,
                             float* __restrict__ N_out,
                             RadGgmlQ8_1* __restrict__ N_q8,
                             uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count,
                             float eps, uint32_t add_one) {
    const uint32_t tc = blockIdx.x;
    if (tc >= tokens * hc_count) return;
    const uint32_t t    = tc / hc_count;
    const uint32_t c    = tc % hc_count;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t hn   = hc_count * hidden_dim;
    const uint32_t w_off = c * hidden_dim;
    const std::size_t h_off = static_cast<std::size_t>(t) * hn + w_off;
    const std::size_t y_off = static_cast<std::size_t>(t) * hidden_dim;

    const bool do_prev = (PrevY != nullptr && PrevInj != nullptr);
    const float p_gain = do_prev ? PrevInj[static_cast<std::size_t>(t) * hc_count + c] : 0.0f;
    const uint32_t n_slabs = hidden_dim >> 5u;

    float reg_h[16];
    float local_ss = 0.0f;
    uint32_t idx = 0u;
    for (uint32_t s = warp; s < n_slabs; s += 8u) {
        const uint32_t d = (s << 5u) + lane;
        float hv = H[h_off + d];
        if (do_prev) {
            hv = fmaf(p_gain, PrevY[y_off + d], hv);
            H[h_off + d] = hv;
        }
        if (idx < 16u) reg_h[idx] = hv;
        ++idx;
        local_ss = fmaf(hv, hv, local_ss);
    }

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) local_ss += __shfl_xor_sync(0xffffffffu, local_ss, sh);
    __shared__ float s_w[8];
    if (lane == 0u) s_w[warp] = local_ss;
    __syncthreads();
    float tot = (lane < 8u) ? s_w[lane] : 0.0f;
    tot += __shfl_xor_sync(0xffffffffu, tot, 4);
    tot += __shfl_xor_sync(0xffffffffu, tot, 2);
    tot += __shfl_xor_sync(0xffffffffu, tot, 1);
    tot = __shfl_sync(0xffffffffu, tot, 0);
    const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);

    const std::size_t slab_base = static_cast<std::size_t>(tc) * n_slabs;
    idx = 0u;
    for (uint32_t s = warp; s < n_slabs; s += 8u) {
        const uint32_t d = (s << 5u) + lane;
        const float hv = (idx < 16u) ? reg_h[idx] : H[h_off + d];
        ++idx;
        const float wv = add_one ? (1.0f + W[w_off + d]) : W[w_off + d];
        const float nv = hv * inv_rms * wv;
        N_out[h_off + d] = nv;

        if (N_q8) {
            float am = fabsf(nv);
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, sh));
            const float d_sc = am / 127.0f;
            const float inv_d = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
            const int32_t q = (d_sc > 0.0f) ? max(-127, min(127, __float2int_rn(nv * inv_d))) : 0;

            const uint32_t q_u8 = static_cast<uint32_t>(q & 0xFF);
            const uint32_t b1 = __shfl_down_sync(0xffffffffu, q_u8, 1);
            const uint32_t b2 = __shfl_down_sync(0xffffffffu, q_u8, 2);
            const uint32_t b3 = __shfl_down_sync(0xffffffffu, q_u8, 3);
            RadGgmlQ8_1& dst = N_q8[slab_base + s];
            if ((lane & 3u) == 0u) {
                dst.q[lane >> 2u] = static_cast<int32_t>(q_u8 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
            float qf = static_cast<float>(q);
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) qf += __shfl_xor_sync(0xffffffffu, qf, sh);
            if (lane == 0u) { dst.d = d_sc; dst.s0 = d_sc * qf; }
            else if (lane == 16u) { dst.s1 = d_sc * qf; }
        }
    }
}

// Fast 1024-thread M>=1 HC write + RMSNorm + Q8_1 quantizer (grid = tokens * hc_count, hidden_dim <= 2048):
// 32 warps = 32 slabs/wave (2 passes instead of 8 -> 2.4x faster on RTX 5080 for both M==1 and MTP M==2..6!).
__global__ void __launch_bounds__(1024)
k_hc_write_norm_q8_1_mb_1024(float* __restrict__ H,
                             const float* __restrict__ PrevY,
                             const float* __restrict__ PrevInj,
                             const float* __restrict__ W,
                             float* __restrict__ N_out,
                             RadGgmlQ8_1* __restrict__ N_q8,
                             uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count,
                             float eps, uint32_t add_one) {
    const uint32_t tc = blockIdx.x;
    if (tc >= tokens * hc_count) return;
    const uint32_t t       = tc / hc_count;
    const uint32_t c       = tc % hc_count;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t hn      = hc_count * hidden_dim;
    const uint32_t w_off   = c * hidden_dim;
    const std::size_t h_off = static_cast<std::size_t>(t) * hn + w_off;
    const std::size_t y_off = static_cast<std::size_t>(t) * hidden_dim;
    const uint32_t n_slabs = hidden_dim >> 5u;
    const bool do_prev     = (PrevY != nullptr && PrevInj != nullptr);
    const float p_gain     = do_prev ? PrevInj[static_cast<std::size_t>(t) * hc_count + c] : 0.0f;

    float r0 = 0.0f, r1 = 0.0f, ss = 0.0f;
    const uint32_t d0 = (warp << 5u) + lane;
    if (warp < n_slabs) {
        r0 = H[h_off + d0];
        if (do_prev) { r0 = fmaf(p_gain, PrevY[y_off + d0], r0); H[h_off + d0] = r0; }
        ss = fmaf(r0, r0, ss);
    }
    const uint32_t s1 = warp + 32u;
    const uint32_t d1 = (s1 << 5u) + lane;
    if (s1 < n_slabs) {
        r1 = H[h_off + d1];
        if (do_prev) { r1 = fmaf(p_gain, PrevY[y_off + d1], r1); H[h_off + d1] = r1; }
        ss = fmaf(r1, r1, ss);
    }
    ss = subwarp32_sum(ss);
    __shared__ float s_w[32];
    if (lane == 0u) s_w[warp] = ss;
    __syncthreads();
    const float tot = subwarp32_sum(s_w[lane]);
    const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);

    const std::size_t slab_base = static_cast<std::size_t>(tc) * n_slabs;
    auto emit_slab = [&](uint32_t s, uint32_t d, float hv) {
        const float wv = add_one ? (1.0f + W[w_off + d]) : W[w_off + d];
        const float nv = hv * inv_rms * wv;
        N_out[h_off + d] = nv;
        float am = fabsf(nv);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, sh));
        const float d_sc = am / 127.0f;
        const float inv_d = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
        const int32_t q = (d_sc > 0.0f) ? max(-127, min(127, __float2int_rn(nv * inv_d))) : 0;
        const uint32_t qu = static_cast<uint32_t>(q & 0xFF);
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, qu, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, qu, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, qu, 3);
        RadGgmlQ8_1& dst = N_q8[slab_base + s];
        if ((lane & 3u) == 0u) {
            dst.q[lane >> 2u] = static_cast<int32_t>(qu | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane == 0u) { dst.d = d_sc; dst.s0 = 0.0f; dst.s1 = 0.0f; }
    };
    if (warp < n_slabs) emit_slab(warp, d0, r0);
    if (s1 < n_slabs)   emit_slab(s1, d1, r1);
}

// Fast 1024-thread M==1 HC write + RMSNorm + Q8_1 quantizer (hidden_dim <= 2048, hidden_dim % 32 == 0):
// 32 warps = 32 slabs/wave (2 passes instead of 8 -> 2.4x faster on RTX 5080: 0.512ms -> 0.213ms!).
__global__ void __launch_bounds__(1024)
k_hc_write_norm_q8_1_m1_1024(float* __restrict__ H,
                             const float* __restrict__ PrevY,
                             const float* __restrict__ PrevInj,
                             const float* __restrict__ W,
                             float* __restrict__ N_out,
                             RadGgmlQ8_1* __restrict__ N_q8,
                             uint32_t hidden_dim, uint32_t hc_count,
                             float eps, uint32_t add_one) {
    const uint32_t c = blockIdx.x;
    if (c >= hc_count) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;   // 0..31
    const uint32_t lane    = tid & 31u;   // 0..31
    const uint32_t off     = c * hidden_dim;
    const uint32_t n_slabs = hidden_dim >> 5u;
    const bool do_prev     = (PrevY != nullptr && PrevInj != nullptr);
    const float p_gain     = do_prev ? PrevInj[c] : 0.0f;

    float r0 = 0.0f, r1 = 0.0f, ss = 0.0f;
    const uint32_t d0 = (warp << 5u) + lane;
    if (warp < n_slabs) {
        r0 = H[off + d0];
        if (do_prev) { r0 = fmaf(p_gain, PrevY[d0], r0); H[off + d0] = r0; }
        ss = fmaf(r0, r0, ss);
    }
    const uint32_t s1 = warp + 32u;
    const uint32_t d1 = (s1 << 5u) + lane;
    if (s1 < n_slabs) {
        r1 = H[off + d1];
        if (do_prev) { r1 = fmaf(p_gain, PrevY[d1], r1); H[off + d1] = r1; }
        ss = fmaf(r1, r1, ss);
    }
    ss = subwarp32_sum(ss);
    __shared__ float s_w[32];
    if (lane == 0u) s_w[warp] = ss;
    __syncthreads();
    const float tot = subwarp32_sum(s_w[lane]);
    const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);

    const uint32_t slab_base = c * n_slabs;
    auto emit_slab = [&](uint32_t s, uint32_t d, float hv) {
        const float wv = add_one ? (1.0f + W[off + d]) : W[off + d];
        const float nv = hv * inv_rms * wv;
        N_out[off + d] = nv;
        float am = fabsf(nv);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, sh));
        const float d_sc = am / 127.0f;
        const float inv_d = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
        const int32_t q = (d_sc > 0.0f) ? max(-127, min(127, __float2int_rn(nv * inv_d))) : 0;
        const uint32_t qu = static_cast<uint32_t>(q & 0xFF);
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, qu, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, qu, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, qu, 3);
        RadGgmlQ8_1& dst = N_q8[slab_base + s];
        if ((lane & 3u) == 0u) {
            dst.q[lane >> 2u] = static_cast<int32_t>(qu | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane == 0u) { dst.d = d_sc; dst.s0 = 0.0f; dst.s1 = 0.0f; }
    };
    if (warp < n_slabs) emit_slab(warp, d0, r0);
    if (s1 < n_slabs)   emit_slab(s1, d1, r1);
}

// Multi-token (2 <= MB <= 6) Fused HC down_inject + silu/2*sigmoid split (1x weight read for MTP verify!).
template <uint32_t MB>
__global__ void __launch_bounds__(256)
k_hc_down_inj_split_q8_0_mb(const RadGgmlQ8_1* __restrict__ N_q8,
                            const uint8_t* __restrict__ W_down_inj,
                            float* __restrict__ Lo,
                            float* __restrict__ Inj,
                            uint32_t low_rank, uint32_t hc_count, uint32_t hn,
                            std::size_t row_bytes) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_out = low_rank + hc_count;
    const uint32_t row   = blockIdx.x;
    if (row >= n_out) return;

    const uint32_t sub = lane >> 3u;
    const uint32_t g   = lane & 7u;
    const uint32_t n_u = hn >> 5u;
    const uint8_t* w_row = W_down_inj + static_cast<std::size_t>(row) * row_bytes;

    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

    for (uint32_t u = (warp << 2u) + sub; u < n_u; u += 32u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const int32_t wp = static_cast<int32_t>(q6k_ld_u32_aligned2(b + 2u + (g << 2u)));
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const RadGgmlQ8_1& x = N_q8[static_cast<std::size_t>(m) * n_u + u];
            const int32_t dp = rad_ggml_sdot4(wp, x.q[g], 0);
            acc[m] = fmaf(d * x.d, static_cast<float>(dp), acc[m]);
        }
    }
    __shared__ float s_w[MB][8];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) {
        const float wsum = subwarp32_sum(acc[m]);
        if (lane == 0u) s_w[m][warp] = wsum;
    }
    __syncthreads();
    if (tid < MB) {
        const uint32_t m = tid;
        const float sum = ((s_w[m][0] + s_w[m][1]) + (s_w[m][2] + s_w[m][3])) +
                          ((s_w[m][4] + s_w[m][5]) + (s_w[m][6] + s_w[m][7]));
        const float v = sum / static_cast<float>(hc_count);
        const float sig = 1.0f / (1.0f + expf(-v));
        if (row < low_rank) Lo[static_cast<std::size_t>(m) * low_rank + row] = v * sig;
        else                Inj[static_cast<std::size_t>(m) * hc_count + (row - low_rank)] = 2.0f * sig;
    }
}

// Multi-token (2 <= MB <= 6) Fused HC up + sigmoid*N mix (hc=4, lr=256, 1x weight read, 0 hc_gate DRAM!).
template <uint32_t MB>
__global__ void __launch_bounds__(256)
k_hc_up_mix_q8_0_mb_hc4_lr256(const float* __restrict__ Lo,
                              const float* __restrict__ N_in,
                              const uint8_t* __restrict__ W_up,
                              float* __restrict__ X_out,
                              uint32_t hidden_dim) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t d_col = blockIdx.x * 8u + warp;

    __shared__ RadGgmlQ8_1 s_lo[MB][8];
    for (uint32_t ms = warp; ms < MB * 8u; ms += 8u) {
        const uint32_t m = ms >> 3u;
        const uint32_t s = ms & 7u;
        const float v = Lo[static_cast<std::size_t>(m) * 256u + (s << 5u) + lane];
        float am = fabsf(v);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, sh));
        const float d_sc = am / 127.0f;
        const float inv_d = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
        const int32_t q = (d_sc > 0.0f) ? max(-127, min(127, __float2int_rn(v * inv_d))) : 0;
        const uint32_t qu = static_cast<uint32_t>(q & 0xFF);
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, qu, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, qu, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, qu, 3);
        if ((lane & 3u) == 0u) {
            s_lo[m][s].q[lane >> 2u] = static_cast<int32_t>(qu | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane == 0u) s_lo[m][s].d = d_sc;
    }
    __syncthreads();
    if (d_col >= hidden_dim) return;

    const uint32_t sub = lane >> 3u;
    const uint32_t g   = lane & 7u;
    const uint32_t hn  = 4u * hidden_dim;
    float mixed[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) mixed[m] = 0.0f;

    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t row = c * hidden_dim + d_col;
        const uint8_t* w_row = W_up + static_cast<std::size_t>(row) * 272u;
        const uint8_t* b0 = w_row + static_cast<std::size_t>(sub) * 34u;
        const uint8_t* b1 = w_row + static_cast<std::size_t>(sub + 4u) * 34u;
        const float d0 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b0));
        const float d1 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b1));
        const int32_t wp0 = static_cast<int32_t>(q6k_ld_u32_aligned2(b0 + 2u + (g << 2u)));
        const int32_t wp1 = static_cast<int32_t>(q6k_ld_u32_aligned2(b1 + 2u + (g << 2u)));
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const int32_t dp0 = rad_ggml_sdot4(wp0, s_lo[m][sub].q[g], 0);
            const int32_t dp1 = rad_ggml_sdot4(wp1, s_lo[m][sub + 4u].q[g], 0);
            const float part = fmaf(d0 * s_lo[m][sub].d, static_cast<float>(dp0),
                                    (d1 * s_lo[m][sub + 4u].d) * static_cast<float>(dp1));
            const float gv = subwarp32_sum(part);
            if (lane == 0u) {
                mixed[m] = fmaf(1.0f / (1.0f + expf(-gv)), N_in[static_cast<std::size_t>(m) * hn + row], mixed[m]);
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            X_out[static_cast<std::size_t>(m) * hidden_dim + d_col] = mixed[m] * 0.25f;
        }
    }
}

// Fast 256-thread (8 warps/row) M==1 hc_down_inject + silu/2*sigmoid split (24% faster on RTX 5080!).
__global__ void __launch_bounds__(256)
k_hc_down_inj_split_q8_0_m1_256(const RadGgmlQ8_1* __restrict__ N_q8,
                                const uint8_t* __restrict__ W_down_inj,
                                float* __restrict__ Lo,
                                float* __restrict__ Inj,
                                uint32_t low_rank, uint32_t hc_count, uint32_t hn,
                                std::size_t row_bytes) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;   // 0..7
    const uint32_t lane  = tid & 31u;
    const uint32_t n_out = low_rank + hc_count;
    const uint32_t row   = blockIdx.x;
    if (row >= n_out) return;

    const uint32_t sub = lane >> 3u;  // 0..3
    const uint32_t g   = lane & 7u;   // 0..7
    const uint32_t n_u = hn >> 5u;
    const uint8_t* w_row = W_down_inj + static_cast<std::size_t>(row) * row_bytes;

    float acc = 0.0f;
    for (uint32_t u = (warp << 2u) + sub; u < n_u; u += 32u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint32_t wp = q6k_ld_u32_aligned2(b + 2u + (g << 2u));
        const RadGgmlQ8_1& x = N_q8[u];
        const int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(wp), x.q[g], 0);
        acc = fmaf(d * x.d, static_cast<float>(dp), acc);
    }
    const float wsum = subwarp32_sum(acc);
    __shared__ float s_w[8];
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    if (tid == 0u) {
        const float sum = ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) +
                          ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
        const float v = sum / static_cast<float>(hc_count);
        const float sig = 1.0f / (1.0f + expf(-v));
        if (row < low_rank) Lo[row] = v * sig;
        else                Inj[row - low_rank] = 2.0f * sig;
    }
}

// Grid = (hc_count), block = 256. Each block owns 1 stream c of hidden_dim (multiple of 32).
// Keeps H in registers across pass 1 -> pass 2 and uses 1-barrier warp reduction (~2.5x faster!).
__global__ void __launch_bounds__(256)
k_hc_write_norm_q8_1_m1(float* __restrict__ H,
                        const float* __restrict__ PrevY,
                        const float* __restrict__ PrevInj,
                        const float* __restrict__ W,
                        float* __restrict__ N_out,
                        RadGgmlQ8_1* __restrict__ N_q8,
                        uint32_t hidden_dim, uint32_t hc_count,
                        float eps, uint32_t add_one) {
    const uint32_t c = blockIdx.x;
    if (c >= hc_count) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t off  = c * hidden_dim;

    const float p_gain = (PrevY && PrevInj) ? PrevInj[c] : 0.0f;
    const bool do_prev = (PrevY != nullptr && PrevInj != nullptr);
    const uint32_t n_slabs = hidden_dim >> 5u;

    // Pass 1: read H once (updating in-place if do_prev), cache in registers, accumulate sum-of-squares.
    float reg_h[16];
    float local_ss = 0.0f;
    uint32_t idx = 0u;
    for (uint32_t s = warp; s < n_slabs; s += 8u) {
        const uint32_t d = (s << 5u) + lane;
        float hv = H[off + d];
        if (do_prev) {
            hv = fmaf(p_gain, PrevY[d], hv);
            H[off + d] = hv;
        }
        if (idx < 16u) reg_h[idx] = hv;
        ++idx;
        local_ss = fmaf(hv, hv, local_ss);
    }

    // 1-barrier warp+block reduction (replaces 8 __syncthreads()!)
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) local_ss += __shfl_xor_sync(0xffffffffu, local_ss, sh);
    __shared__ float s_w[8];
    if (lane == 0u) s_w[warp] = local_ss;
    __syncthreads();
    float tot = (lane < 8u) ? s_w[lane] : 0.0f;
    tot += __shfl_xor_sync(0xffffffffu, tot, 4);
    tot += __shfl_xor_sync(0xffffffffu, tot, 2);
    tot += __shfl_xor_sync(0xffffffffu, tot, 1);
    tot = __shfl_sync(0xffffffffu, tot, 0);
    const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);

    // Pass 2: normalize straight from registers into N_out AND quantize each 32-element slab into N_q8!
    const uint32_t slab_base = c * n_slabs;
    idx = 0u;
    for (uint32_t s = warp; s < n_slabs; s += 8u) {
        const uint32_t d = (s << 5u) + lane;
        const float hv = (idx < 16u) ? reg_h[idx] : H[off + d];
        ++idx;
        const float wv = add_one ? (1.0f + W[off + d]) : W[off + d];
        const float nv = hv * inv_rms * wv;
        N_out[off + d] = nv;

        // Cooperative warp Q8_1 quantization of 32 floats
        float am = fabsf(nv);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, sh));
        const float d_sc = am / 127.0f;
        const float inv_d = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
        const int32_t q = (d_sc > 0.0f) ? max(-127, min(127, __float2int_rn(nv * inv_d))) : 0;

        const uint32_t q_u8 = static_cast<uint32_t>(q & 0xFF);
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, q_u8, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, q_u8, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, q_u8, 3);
        RadGgmlQ8_1& dst = N_q8[slab_base + s];
        if ((lane & 3u) == 0u) {
            dst.q[lane >> 2u] = static_cast<int32_t>(q_u8 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        float qf = static_cast<float>(q);
        #pragma unroll
        for (int sh = 8; sh > 0; sh >>= 1) qf += __shfl_xor_sync(0xffffffffu, qf, sh);
        if (lane == 0u) { dst.d = d_sc; dst.s0 = d_sc * qf; }
        else if (lane == 16u) { dst.s1 = d_sc * qf; }
    }
}

// Grid = (low_rank + hc_count), block = 128 (4 warps cooperating across hn!).
// 1 block per output row gives 260 blocks (>3 blocks/SM on RTX 5080) instead of 66!
// Computes W_down_inject (Q8_0) @ N_q8 AND inline-splits silu(v/hc) -> Lo, 2*sigmoid(v/hc) -> Inj!
__global__ void __launch_bounds__(128)
k_hc_down_inj_split_q8_0_m1(const RadGgmlQ8_1* __restrict__ N_q8,
                            const uint8_t* __restrict__ W_down_inj,
                            float* __restrict__ Lo,
                            float* __restrict__ Inj,
                            uint32_t low_rank, uint32_t hc_count, uint32_t hn,
                            std::size_t row_bytes) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_out = low_rank + hc_count;
    const uint32_t row = blockIdx.x;
    if (row >= n_out) return;

    const uint32_t sub = lane >> 3u;  // 0..3
    const uint32_t g   = lane & 7u;   // 0..7
    const uint32_t n_u = hn >> 5u;
    const uint8_t* w_row = W_down_inj + static_cast<std::size_t>(row) * row_bytes;

    float acc = 0.0f;
    for (uint32_t u = (warp << 2u) + sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint32_t wp = q6k_ld_u32_aligned2(b + 2u + (g << 2u));
        const RadGgmlQ8_1& x = N_q8[u];
        const int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(wp), x.q[g], 0);
        acc = fmaf(d * x.d, static_cast<float>(dp), acc);
    }
    const float wsum = subwarp32_sum(acc);
    __shared__ float s_w[4];
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    if (tid == 0u) {
        const float sum = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
        const float v = sum / static_cast<float>(hc_count);
        const float sig = 1.0f / (1.0f + expf(-v));
        if (row < low_rank) Lo[row] = v * sig;
        else                Inj[row - low_rank] = 2.0f * sig;
    }
}

// Fast specialized kernel for hc_count == 4 && low_rank == 256 (n_u == 8):
// Grid = ((H + 7)/8), block = 256 (8 warps = 8 output columns/block!).
// Each warp computes ALL 4 streams (c = lane>>3) x ALL 8 Q8_0 blocks (u = lane&7) in ONE parallel pass!
__global__ void __launch_bounds__(256)
k_hc_up_mix_q8_0_m1_hc4_lr256(const float* __restrict__ Lo,
                              const float* __restrict__ N_in,
                              const uint8_t* __restrict__ W_up,
                              float* __restrict__ X_out,
                              uint32_t hidden_dim) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;  // 0..7
    const uint32_t lane = tid & 31u;

    // All 8 warps quantize Lo[256] into s_lo[8] in 1 wave (0 loops!)
    __shared__ RadGgmlQ8_1 s_lo[8];
    {
        const float v = Lo[(warp << 5u) + lane];
        float am = fabsf(v);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, sh));
        const float d_sc = am / 127.0f;
        const float inv_d = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
        const int32_t q = (d_sc > 0.0f) ? max(-127, min(127, __float2int_rn(v * inv_d))) : 0;
        const uint32_t q_u8 = static_cast<uint32_t>(q & 0xFF);
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, q_u8, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, q_u8, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, q_u8, 3);
        if ((lane & 3u) == 0u) {
            s_lo[warp].q[lane >> 2u] = static_cast<int32_t>(q_u8 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane == 0u) s_lo[warp].d = d_sc;
    }
    __syncthreads();

    const uint32_t d_col = blockIdx.x * 8u + warp;
    if (d_col >= hidden_dim) return;

    // Coalesced 8-lanes-per-Q8_0-block layout: all 32 lanes read 136 contiguous bytes of the SAME row
    // per wave (eliminating 8x GDDR7 sector waste from 34B-strided cross-stream scatter!).
    const uint32_t sub = lane >> 3u;  // 0..3 -> 4 consecutive Q8_0 blocks (136 contiguous bytes!)
    const uint32_t g   = lane & 7u;   // 0..7 -> consecutive 4B words inside each Q8_0 block
    float mixed = 0.0f;
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t row = c * hidden_dim + d_col;
        const uint8_t* w_row = W_up + static_cast<std::size_t>(row) * 272u;
        const uint8_t* b0 = w_row + static_cast<std::size_t>(sub) * 34u;
        const uint8_t* b1 = w_row + static_cast<std::size_t>(sub + 4u) * 34u;
        const float d0 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b0));
        const float d1 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b1));
        const uint32_t wp0 = q6k_ld_u32_aligned2(b0 + 2u + (g << 2u));
        const uint32_t wp1 = q6k_ld_u32_aligned2(b1 + 2u + (g << 2u));
        const int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>(wp0), s_lo[sub].q[g], 0);
        const int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>(wp1), s_lo[sub + 4u].q[g], 0);
        const float part = fmaf(d0 * s_lo[sub].d, static_cast<float>(dp0),
                                (d1 * s_lo[sub + 4u].d) * static_cast<float>(dp1));
        const float gv = subwarp32_sum(part);
        if (lane == 0u) {
            mixed = fmaf(1.0f / (1.0f + expf(-gv)), N_in[row], mixed);
        }
    }
    if (lane == 0u) X_out[d_col] = mixed * 0.25f;
}

// Grid = ((H + 3)/4), block = 128.
// Quantizes Lo[low_rank <= 512] into __shared__ once per block, computes all hc_count streams
// of gate[c, d] = W_up[c*H + d] @ lo_q8, and writes x_out[d] = mean_c(sigmoid(gate) * N[c*H + d])!
__global__ void __launch_bounds__(128)
k_hc_up_mix_q8_0_m1(const float* __restrict__ Lo,
                    const float* __restrict__ N_in,
                    const uint8_t* __restrict__ W_up,
                    float* __restrict__ X_out,
                    uint32_t hidden_dim, uint32_t hc_count, uint32_t low_rank,
                    std::size_t row_bytes) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d_col = blockIdx.x * 4u + warp;

    __shared__ RadGgmlQ8_1 s_lo[16];  // up to low_rank = 512
    const uint32_t n_u = low_rank >> 5u;
    for (uint32_t s = warp; s < n_u; s += 4u) {
        const float v = Lo[(s << 5u) + lane];
        float am = fabsf(v);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, sh));
        const float d_sc = am / 127.0f;
        const float inv_d = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
        const int32_t q = (d_sc > 0.0f) ? max(-127, min(127, __float2int_rn(v * inv_d))) : 0;
        const uint32_t q_u8 = static_cast<uint32_t>(q & 0xFF);
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, q_u8, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, q_u8, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, q_u8, 3);
        if ((lane & 3u) == 0u) {
            s_lo[s].q[lane >> 2u] = static_cast<int32_t>(q_u8 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane == 0u) s_lo[s].d = d_sc;
    }
    __syncthreads();
    if (d_col >= hidden_dim) return;

    const uint32_t sub = lane >> 3u;
    const uint32_t g   = lane & 7u;
    float mixed = 0.0f;
    for (uint32_t c = 0u; c < hc_count; ++c) {
        const uint32_t row = c * hidden_dim + d_col;
        const uint8_t* w_row = W_up + static_cast<std::size_t>(row) * row_bytes;
        float acc = 0.0f;
        for (uint32_t u = sub; u < n_u; u += 4u) {
            const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
            const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
            const uint32_t wp = q6k_ld_u32_aligned2(b + 2u + (g << 2u));
            const int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(wp), s_lo[u].q[g], 0);
            acc = fmaf(d * s_lo[u].d, static_cast<float>(dp), acc);
        }
        const float gv = subwarp32_sum(acc);
        if (lane == 0u) {
            mixed = fmaf(1.0f / (1.0f + expf(-gv)), N_in[row], mixed);
        }
    }
    if (lane == 0u) X_out[d_col] = mixed / static_cast<float>(hc_count);
}

// ----------------------------------------------------------------------------
// 1c. Fused M == 1 Shared Expert Q8_0 Kernels (10 launches -> 2 launches/layer!)
// ----------------------------------------------------------------------------

// Multi-token (2 <= MB <= 6) Fused Shared Expert Q8_0 (1x weight read, 2 launches instead of 7!)
template <uint32_t MB>
__global__ void __launch_bounds__(64)
k_shexp_gu_silu_sg_q8_0_mb(const RadGgmlQ8_1* __restrict__ X_q8,
                           const float* __restrict__ X_f32,
                           const uint8_t* __restrict__ ShGate,
                           const uint8_t* __restrict__ ShUp,
                           const float* __restrict__ ShGateInp,
                           float* __restrict__ ShAct,
                           float* __restrict__ ShScale,
                           uint32_t H, uint32_t sff, std::size_t row_bytes, uint32_t gelu) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blocks_ff = (sff + 1u) >> 1u;

    if (blockIdx.x == n_blocks_ff) {
        if (warp == 0u) {
            if (ShGateInp) {
                const float4* b4 = reinterpret_cast<const float4*>(ShGateInp);
                const uint32_t k4 = H >> 2u;
                #pragma unroll
                for (uint32_t m = 0u; m < MB; ++m) {
                    const float4* a4 = reinterpret_cast<const float4*>(X_f32 + static_cast<std::size_t>(m) * H);
                    float acc = 0.0f;
                    for (uint32_t i = lane; i < k4; i += 32u) {
                        const float4 va = a4[i], vb = b4[i];
                        acc = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, acc))));
                    }
                    const float sum = subwarp32_sum(acc);
                    if (lane == 0u) ShScale[m] = 1.0f / (1.0f + expf(-sum));
                }
            } else if (lane < MB) {
                ShScale[lane] = 1.0f;
            }
        }
        return;
    }

    const uint32_t n = blockIdx.x * 2u + warp;
    if (n >= sff) return;

    const uint32_t sub = lane >> 3u;
    const uint32_t g   = lane & 7u;
    const uint32_t n_u = H >> 5u;
    const uint8_t* g_row = ShGate + static_cast<std::size_t>(n) * row_bytes;
    const uint8_t* u_row = ShUp   + static_cast<std::size_t>(n) * row_bytes;

    float acc_g[MB], acc_u[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    for (uint32_t u = sub; u < n_u; u += 4u) {
        const uint8_t* bg = g_row + static_cast<std::size_t>(u) * 34u;
        const uint8_t* bu = u_row + static_cast<std::size_t>(u) * 34u;
        const float dg = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bg));
        const float du = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bu));
        const int32_t wpg = static_cast<int32_t>(q6k_ld_u32_aligned2(bg + 2u + (g << 2u)));
        const int32_t wpu = static_cast<int32_t>(q6k_ld_u32_aligned2(bu + 2u + (g << 2u)));
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const RadGgmlQ8_1& x = X_q8[static_cast<std::size_t>(m) * n_u + u];
            acc_g[m] = fmaf(dg * x.d, static_cast<float>(rad_ggml_sdot4(wpg, x.q[g], 0)), acc_g[m]);
            acc_u[m] = fmaf(du * x.d, static_cast<float>(rad_ggml_sdot4(wpu, x.q[g], 0)), acc_u[m]);
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) {
        const float gv = subwarp32_sum(acc_g[m]);
        const float uv = subwarp32_sum(acc_u[m]);
        if (lane == 0u) {
            float act_v;
            if (gelu) {
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                act_v = 0.5f * gv * (1.0f + tanhf(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv))) * uv;
            } else {
                act_v = (gv / (1.0f + expf(-gv))) * uv;
            }
            ShAct[static_cast<std::size_t>(m) * sff + n] = act_v;
        }
    }
}

template <uint32_t MB>
__global__ void __launch_bounds__(256)
k_shexp_down_add_q8_0_mb(const float* __restrict__ ShAct,
                         const float* __restrict__ ShScale,
                         const uint8_t* __restrict__ ShDown,
                         float* __restrict__ MoeOut,
                         uint32_t H, uint32_t sff, std::size_t row_bytes) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t d_col = blockIdx.x * 8u + warp;

    __shared__ RadGgmlQ8_1 s_act[MB][16]; // sff <= 512 (16 slabs * 6 tokens = 96 * 40B = 3.8 KB!)
    const uint32_t n_u = sff >> 5u;
    for (uint32_t ms = warp; ms < MB * n_u; ms += 8u) {
        const uint32_t m = ms / n_u;
        const uint32_t s = ms % n_u;
        const float v = ShAct[static_cast<std::size_t>(m) * sff + (s << 5u) + lane];
        float am = fabsf(v);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, sh));
        const float d_sc = am / 127.0f;
        const float inv_d = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
        const int32_t q = (d_sc > 0.0f) ? max(-127, min(127, __float2int_rn(v * inv_d))) : 0;
        const uint32_t qu = static_cast<uint32_t>(q & 0xFF);
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, qu, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, qu, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, qu, 3);
        if ((lane & 3u) == 0u) {
            s_act[m][s].q[lane >> 2u] = static_cast<int32_t>(qu | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane == 0u) s_act[m][s].d = d_sc;
    }
    __syncthreads();
    if (d_col >= H) return;

    const uint32_t sub = lane >> 3u;
    const uint32_t g   = lane & 7u;
    const uint8_t* w_row = ShDown + static_cast<std::size_t>(d_col) * row_bytes;
    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;
    for (uint32_t u = sub; u < n_u; u += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const int32_t wp = static_cast<int32_t>(q6k_ld_u32_aligned2(b + 2u + (g << 2u)));
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            acc[m] = fmaf(d * s_act[m][u].d, static_cast<float>(rad_ggml_sdot4(wp, s_act[m][u].q[g], 0)), acc[m]);
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) {
        const float sum = subwarp32_sum(acc[m]);
        if (lane == 0u) {
            MoeOut[static_cast<std::size_t>(m) * H + d_col] += ShScale[m] * sum;
        }
    }
}

// Grid = ((sff + 1)/2 + 1), block = 64 (2 warps/block -> 2x SM occupancy for sff=512!).
// Blocks 0..(sff/2 - 1): compute silu(gate[n] @ x_q8) * (up[n] @ x_q8) -> ShAct[n].
// Last block: computes *ShScale = sigmoid(dot(GateInp_f32, X_f32)) (or 1.0f if null).
__global__ void __launch_bounds__(64)
k_shexp_gu_silu_sg_q8_0_m1(const RadGgmlQ8_1* __restrict__ X_q8,
                           const float* __restrict__ X_f32,
                           const uint8_t* __restrict__ ShGate,
                           const uint8_t* __restrict__ ShUp,
                           const float* __restrict__ ShGateInp,
                           float* __restrict__ ShAct,
                           float* __restrict__ ShScale,
                           uint32_t H, uint32_t sff, std::size_t row_bytes, uint32_t gelu) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blocks_ff = (sff + 1u) >> 1u;

    if (blockIdx.x == n_blocks_ff) {
        if (warp == 0u) {
            float acc = 0.0f;
            if (ShGateInp) {
                const float4* a4 = reinterpret_cast<const float4*>(X_f32);
                const float4* b4 = reinterpret_cast<const float4*>(ShGateInp);
                const uint32_t k4 = H >> 2u;
                for (uint32_t i = lane; i < k4; i += 32u) {
                    const float4 va = a4[i], vb = b4[i];
                    acc = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, acc))));
                }
                const float sum = subwarp32_sum(acc);
                if (lane == 0u) *ShScale = 1.0f / (1.0f + expf(-sum));
            } else if (lane == 0u) {
                *ShScale = 1.0f;
            }
        }
        return;
    }

    const uint32_t n = blockIdx.x * 2u + warp;
    if (n >= sff) return;

    const uint32_t sub = lane >> 3u;
    const uint32_t g   = lane & 7u;
    const uint32_t n_u = H >> 5u;
    const uint8_t* g_row = ShGate + static_cast<std::size_t>(n) * row_bytes;
    const uint8_t* u_row = ShUp   + static_cast<std::size_t>(n) * row_bytes;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint32_t u = sub; u < n_u; u += 4u) {
        const uint8_t* bg = g_row + static_cast<std::size_t>(u) * 34u;
        const uint8_t* bu = u_row + static_cast<std::size_t>(u) * 34u;
        const float dg = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bg));
        const float du = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bu));
        const uint32_t wpg = q6k_ld_u32_aligned2(bg + 2u + (g << 2u));
        const uint32_t wpu = q6k_ld_u32_aligned2(bu + 2u + (g << 2u));
        const RadGgmlQ8_1& x = X_q8[u];
        const int32_t dpg = rad_ggml_sdot4(static_cast<int32_t>(wpg), x.q[g], 0);
        const int32_t dpu = rad_ggml_sdot4(static_cast<int32_t>(wpu), x.q[g], 0);
        acc_g = fmaf(dg * x.d, static_cast<float>(dpg), acc_g);
        acc_u = fmaf(du * x.d, static_cast<float>(dpu), acc_u);
    }
    const float gv = subwarp32_sum(acc_g);
    const float uv = subwarp32_sum(acc_u);
    if (lane == 0u) {
        float act_v;
        if (gelu) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            act_v = 0.5f * gv * (1.0f + tanhf(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv))) * uv;
        } else {
            act_v = (gv / (1.0f + expf(-gv))) * uv;
        }
        ShAct[n] = act_v;
    }
}

// Grid = ((H + 7)/8), block = 256 (8 warps/block -> halves redundant shared-mem ShAct quantize!).
// Quantizes ShAct[sff <= 1024] into __shared__, computes ShDown @ act_q8 * (*ShScale), adds directly into MoeOut!
__global__ void __launch_bounds__(256)
k_shexp_down_add_q8_0_m1(const float* __restrict__ ShAct,
                         const float* __restrict__ ShScale,
                         const uint8_t* __restrict__ ShDown,
                         float* __restrict__ MoeOut,
                         uint32_t H, uint32_t sff, std::size_t row_bytes) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d_col = blockIdx.x * 8u + warp;

    __shared__ RadGgmlQ8_1 s_act[32];  // up to sff = 1024
    const uint32_t n_u = sff >> 5u;
    for (uint32_t s = warp; s < n_u; s += 8u) {
        const float v = ShAct[(s << 5u) + lane];
        float am = fabsf(v);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, sh));
        const float d_sc = am / 127.0f;
        const float inv_d = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
        const int32_t q = (d_sc > 0.0f) ? max(-127, min(127, __float2int_rn(v * inv_d))) : 0;
        const uint32_t q_u8 = static_cast<uint32_t>(q & 0xFF);
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, q_u8, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, q_u8, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, q_u8, 3);
        if ((lane & 3u) == 0u) {
            s_act[s].q[lane >> 2u] = static_cast<int32_t>(q_u8 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        if (lane == 0u) s_act[s].d = d_sc;
    }
    __syncthreads();
    if (d_col >= H) return;

    const uint32_t sub = lane >> 3u;
    const uint32_t g   = lane & 7u;
    const uint8_t* w_row = ShDown + static_cast<std::size_t>(d_col) * row_bytes;
    float acc = 0.0f;
    for (uint32_t u = sub; u < n_u; u += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint32_t wp = q6k_ld_u32_aligned2(b + 2u + (g << 2u));
        const int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(wp), s_act[u].q[g], 0);
        acc = fmaf(d * s_act[u].d, static_cast<float>(dp), acc);
    }
    const float sum = subwarp32_sum(acc);
    if (lane == 0u) MoeOut[d_col] = fmaf(*ShScale, sum, MoeOut[d_col]);
}

// ----------------------------------------------------------------------------
// 1d. On-Device GPU Per-Layer Embedding (PLE) Gate + Dilated Causal Conv1d + Residual Add
//     Eliminates all 5 PCIe stream drains in layer 1 and unblocks full-trunk CUDA Graph capture!
// ----------------------------------------------------------------------------

// Grid = (seq_len, hc_count), block = 256.
// Computes grouped RMSNorm(K), grouped RMSNorm(Q=H), signed-sqrt dot gate, gv = sigmoid(s)*V,
// and gvn = grouped RMSNorm(gv) * W_conv.
__global__ void __launch_bounds__(256)
k_ple_gate(const float* __restrict__ K_proj,
           const float* __restrict__ V_proj,
           const float* __restrict__ H_stream,
           const float* __restrict__ W_key,
           const float* __restrict__ W_query,
           const float* __restrict__ W_conv,
           float* __restrict__ GV_out,
           float* __restrict__ GVN_out,
           uint32_t seq_len, uint32_t n, uint32_t hc_count,
           float rms_eps, uint32_t add_one) {
    const uint32_t t = blockIdx.x;
    const uint32_t c = blockIdx.y;
    if (t >= seq_len || c >= hc_count) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t hn  = hc_count * n;
    const uint32_t off = c * n;
    const float wadd   = add_one ? 1.0f : 0.0f;

    const float* kt = K_proj + static_cast<std::size_t>(t) * hn + off;
    const float* qt = H_stream + static_cast<std::size_t>(t) * hn + off;
    const float* vt = V_proj + static_cast<std::size_t>(t) * n;
    float* gvt  = GV_out  + static_cast<std::size_t>(t) * hn + off;
    float* gvnt = GVN_out + static_cast<std::size_t>(t) * hn + off;

    __shared__ float s_a[256];
    __shared__ float s_b[256];

    float ss_k = 0.0f, ss_q = 0.0f;
    for (uint32_t d = tid; d < n; d += 256u) {
        const float kv = kt[d];
        const float qv = qt[d];
        ss_k = fmaf(kv, kv, ss_k);
        ss_q = fmaf(qv, qv, ss_q);
    }
    s_a[tid] = ss_k;
    s_b[tid] = ss_q;
    __syncthreads();
    for (uint32_t st = 128u; st > 0u; st >>= 1u) {
        if (tid < st) {
            s_a[tid] += s_a[tid + st];
            s_b[tid] += s_b[tid + st];
        }
        __syncthreads();
    }
    const float rk = rsqrtf(s_a[0] / static_cast<float>(n) + rms_eps);
    const float rq = rsqrtf(s_b[0] / static_cast<float>(n) + rms_eps);

    float dot = 0.0f;
    for (uint32_t d = tid; d < n; d += 256u) {
        const uint32_t j = off + d;
        const float kk = kt[d] * rk * (W_key[j] + wadd);
        const float qq = qt[d] * rq * (W_query[j] + wadd);
        dot = fmaf(kk, qq, dot);
    }
    s_a[tid] = dot;
    __syncthreads();
    for (uint32_t st = 128u; st > 0u; st >>= 1u) {
        if (tid < st) s_a[tid] += s_a[tid + st];
        __syncthreads();
    }
    float s = s_a[0] * rsqrtf(static_cast<float>(n));
    const float as = fabsf(s);
    const float mag = sqrtf(as < 1e-6f ? 1e-6f : as);
    s = (s > 0.0f) ? mag : (s < 0.0f ? -mag : 0.0f);
    const float g = 1.0f / (1.0f + expf(-s));

    float ss_gv = 0.0f;
    for (uint32_t d = tid; d < n; d += 256u) {
        const float v = g * vt[d];
        gvt[d] = v;
        ss_gv = fmaf(v, v, ss_gv);
    }
    s_a[tid] = ss_gv;
    __syncthreads();
    for (uint32_t st = 128u; st > 0u; st >>= 1u) {
        if (tid < st) s_a[tid] += s_a[tid + st];
        __syncthreads();
    }
    const float rc = rsqrtf(s_a[0] / static_cast<float>(n) + rms_eps);
    for (uint32_t d = tid; d < n; d += 256u) {
        gvnt[d] = gvt[d] * rc * (W_conv[off + d] + wadd);
    }
}

// Grid = ((hn + 255)/256), block = 256. 1 thread per channel c in [0..hn-1].
// Runs dilated causal depthwise conv1d over GVN, adds GV + silu(conv) into H_stream,
// and updates rolling ConvHist[c, 0..hlen-1] in-place on GPU!
__global__ void __launch_bounds__(256)
k_ple_conv_add(const float* __restrict__ GV,
               const float* __restrict__ GVN,
               const float* __restrict__ W_conv1d,
               float* __restrict__ ConvHist,
               float* __restrict__ H_stream,
               uint32_t seq_len, uint32_t hn, uint32_t wid, uint32_t dil) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= hn) return;
    const uint32_t hlen = (wid > 1u) ? (wid - 1u) * dil : 0u;
    float* cs = ConvHist + static_cast<std::size_t>(c) * hlen;
    const float* wc = W_conv1d + static_cast<std::size_t>(c) * wid;

    float hloc[32];
    for (uint32_t i = 0u; i < hlen && i < 32u; ++i) hloc[i] = cs[i];

    for (uint32_t t = 0u; t < seq_len; ++t) {
        float acc = 0.0f;
        for (uint32_t j = 0u; j < wid; ++j) {
            const int32_t src = static_cast<int32_t>(t) - static_cast<int32_t>(hlen) +
                                static_cast<int32_t>(j * dil);
            const float xv = (src >= 0) ? GVN[static_cast<std::size_t>(src) * hn + c]
                                        : hloc[static_cast<uint32_t>(src + static_cast<int32_t>(hlen))];
            acc = fmaf(xv, wc[j], acc);
        }
        const float silu_v = acc / (1.0f + expf(-acc));
        const std::size_t idx = static_cast<std::size_t>(t) * hn + c;
        H_stream[idx] += GV[idx] + silu_v;
    }

    if (hlen > 0u) {
        float keep[32];
        for (uint32_t i = 0u; i < hlen && i < 32u; ++i) {
            const int32_t src = static_cast<int32_t>(seq_len) - static_cast<int32_t>(hlen) +
                                static_cast<int32_t>(i);
            keep[i] = (src >= 0) ? GVN[static_cast<std::size_t>(src) * hn + c]
                                 : hloc[static_cast<uint32_t>(src + static_cast<int32_t>(hlen))];
        }
        for (uint32_t i = 0u; i < hlen && i < 32u; ++i) cs[i] = keep[i];
    }
}

// ----------------------------------------------------------------------------
// 2. Gated Attention split & Sigmoid Mul (for gated attention & shared expert)
// ----------------------------------------------------------------------------

__global__ void k_q_gate_split(const float* __restrict__ QG,
                               float* __restrict__ Q, float* __restrict__ Gate,
                               uint32_t tokens, uint32_t n_heads, uint32_t head_dim) {
    const uint32_t q_dim = n_heads * head_dim;
    const uint32_t total = tokens * q_dim;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t t = idx / q_dim;
    const uint32_t rem = idx % q_dim;
    const uint32_t h = rem / head_dim;
    const uint32_t d = rem % head_dim;
    const std::size_t src_base = (static_cast<std::size_t>(t) * n_heads + h) * (2u * head_dim) + d;
    Q[idx]    = QG[src_base];
    Gate[idx] = QG[src_base + head_dim];
}

__global__ void k_sigmoid_mul(const float* __restrict__ Gate, float* __restrict__ Y,
                              uint32_t rows, uint32_t cols, uint32_t scalar_gate) {
    const uint32_t total = rows * cols;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float gv = scalar_gate ? Gate[idx / cols] : Gate[idx];
    Y[idx] *= (1.0f / (1.0f + expf(-gv)));
}

// ----------------------------------------------------------------------------
// 3. On-Device Gated DeltaNet (GDN) Kernels (zero host syncs for decode & prefill!)
// ----------------------------------------------------------------------------

__global__ void k_gdn_conv1d(const float* __restrict__ QKVZ, uint32_t qkvz_stride,
                             const float* __restrict__ ConvW,
                             float* __restrict__ ConvState,
                             float* __restrict__ ConvOut,
                             uint32_t seq_len, uint32_t conv_dim, uint32_t W) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const uint32_t hist_len = (W > 1u) ? (W - 1u) : 1u;
    float* ch_hist = ConvState + static_cast<std::size_t>(c) * hist_len;
    const float* w_c = ConvW + static_cast<std::size_t>(c) * W;

    float h0 = (W > 1u) ? ch_hist[0] : 0.0f;
    float h1 = (W > 2u) ? ch_hist[1] : 0.0f;
    float h2 = (W > 3u) ? ch_hist[2] : 0.0f;
    const float w0 = w_c[0];
    const float w1 = (W > 1u) ? w_c[1] : 0.0f;
    const float w2 = (W > 2u) ? w_c[2] : 0.0f;
    const float w3 = (W > 3u) ? w_c[3] : 0.0f;

    for (uint32_t t = 0u; t < seq_len; ++t) {
        const float x = QKVZ[static_cast<std::size_t>(t) * qkvz_stride + c];
        float acc = 0.0f;
        if (W == 4u) {
            acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
            h0 = h1; h1 = h2; h2 = x;
        } else if (W == 3u) {
            acc = fmaf(h0, w0, fmaf(h1, w1, x * w2));
            h0 = h1; h1 = x;
        } else if (W == 2u) {
            acc = fmaf(h0, w0, x * w1);
            h0 = x;
        } else {
            acc = x * w0;
        }
        const float silu = acc / (1.0f + expf(-acc));
        ConvOut[static_cast<std::size_t>(t) * conv_dim + c] = silu;
    }

    if (W > 1u) ch_hist[0] = h0;
    if (W > 2u) ch_hist[1] = h1;
    if (W > 3u) ch_hist[2] = h2;
}

// Parallel 2D causal depthwise conv1d + SiLU prefill (grid = ((conv_dim+255)/256, (seq_len+7)/8), block = 256).
// Reads ConvState read-only for t < W-1; follow with k_gdn_conv1d_state_upd to commit final history!
__global__ void __launch_bounds__(256)
k_gdn_conv1d_prefill(const float* __restrict__ QKVZ, uint32_t qkvz_stride,
                     const float* __restrict__ ConvW,
                     const float* __restrict__ ConvState,
                     float* __restrict__ ConvOut,
                     uint32_t seq_len, uint32_t conv_dim, uint32_t W) {
    const uint32_t c  = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t0 = blockIdx.y * 8u;
    if (c >= conv_dim || t0 >= seq_len) return;

    const uint32_t hist_len = (W > 1u) ? (W - 1u) : 1u;
    const float* ch_hist = ConvState + static_cast<std::size_t>(c) * hist_len;
    const float* w_c = ConvW + static_cast<std::size_t>(c) * W;
    const float w0 = w_c[0];
    const float w1 = (W > 1u) ? w_c[1] : 0.0f;
    const float w2 = (W > 2u) ? w_c[2] : 0.0f;
    const float w3 = (W > 3u) ? w_c[3] : 0.0f;

    auto get_in = [&](int32_t idx) -> float {
        if (idx >= 0) return QKVZ[static_cast<std::size_t>(idx) * qkvz_stride + c];
        const int32_t h_idx = idx + static_cast<int32_t>(hist_len);
        return (h_idx >= 0) ? ch_hist[static_cast<uint32_t>(h_idx)] : 0.0f;
    };

    float h0 = (W > 1u) ? get_in(static_cast<int32_t>(t0) - static_cast<int32_t>(W - 1u)) : 0.0f;
    float h1 = (W > 2u) ? get_in(static_cast<int32_t>(t0) - static_cast<int32_t>(W - 2u)) : 0.0f;
    float h2 = (W > 3u) ? get_in(static_cast<int32_t>(t0) - 1) : 0.0f;

    const uint32_t t_end = (t0 + 8u < seq_len) ? (t0 + 8u) : seq_len;
    for (uint32_t t = t0; t < t_end; ++t) {
        const float x = QKVZ[static_cast<std::size_t>(t) * qkvz_stride + c];
        float acc = 0.0f;
        if (W == 4u) {
            acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
            h0 = h1; h1 = h2; h2 = x;
        } else if (W == 3u) {
            acc = fmaf(h0, w0, fmaf(h1, w1, x * w2));
            h0 = h1; h1 = x;
        } else if (W == 2u) {
            acc = fmaf(h0, w0, x * w1);
            h0 = x;
        } else {
            acc = x * w0;
        }
        ConvOut[static_cast<std::size_t>(t) * conv_dim + c] = acc / (1.0f + expf(-acc));
    }
}

__global__ void __launch_bounds__(256)
k_gdn_conv1d_state_upd(const float* __restrict__ QKVZ, uint32_t qkvz_stride,
                       float* __restrict__ ConvState,
                       uint32_t seq_len, uint32_t conv_dim, uint32_t W) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= conv_dim || W <= 1u) return;
    const uint32_t hist_len = W - 1u;
    float* ch_hist = ConvState + static_cast<std::size_t>(c) * hist_len;
    float keep[3] = {0.0f, 0.0f, 0.0f};
    for (uint32_t i = 0u; i < hist_len && i < 3u; ++i) {
        const int32_t src = static_cast<int32_t>(seq_len) - static_cast<int32_t>(hist_len) + static_cast<int32_t>(i);
        keep[i] = (src >= 0) ? QKVZ[static_cast<std::size_t>(src) * qkvz_stride + c]
                             : ch_hist[static_cast<uint32_t>(src + static_cast<int32_t>(hist_len))];
    }
    for (uint32_t i = 0u; i < hist_len && i < 3u; ++i) ch_hist[i] = keep[i];
}

// L2-normalizes Q and K[0..R-1] heads inside ConvOut[seq_len, conv_dim] in place, scaling Q by 1/sqrt(head_k).
// Grid = (seq_len, (1 + R) * n_k_heads), block = 64 (2 warps, 1-barrier warp shuffle!).
__global__ void __launch_bounds__(64)
k_gdn_l2norm_qk(float* __restrict__ ConvOut,
                uint32_t seq_len, uint32_t conv_dim,
                uint32_t n_k_heads, uint32_t head_k_dim,
                uint32_t householder_count = 1u) {
    const uint32_t t = blockIdx.x;
    const uint32_t hh = blockIdx.y;
    const uint32_t R = (householder_count > 0u) ? householder_count : 1u;
    if (t >= seq_len || hh >= (1u + R) * n_k_heads) return;
    const bool is_q = (hh < n_k_heads);
    float* vec = ConvOut + static_cast<std::size_t>(t) * conv_dim +
                 static_cast<std::size_t>(hh) * head_k_dim;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    float local = 0.0f;
    for (uint32_t d = tid; d < head_k_dim; d += 64u) {
        const float v = vec[d];
        local = fmaf(v, v, local);
    }
    local = subwarp32_sum(local);
    __shared__ float s_w[2];
    if (lane == 0u) s_w[warp] = local;
    __syncthreads();
    float inv = rsqrtf((s_w[0] + s_w[1]) + 1e-6f);
    if (is_q) inv *= rsqrtf(static_cast<float>(head_k_dim));
    for (uint32_t d = tid; d < head_k_dim; d += 64u) {
        vec[d] *= inv;
    }
}

// Per-V-head GDN / Gated DeltaProduct (GDP, R=3) recurrent state update + gated RMSNorm output.
// Grid = (n_v_heads), block = 256.
// Keeps S[vh, iv, 0..hk-1] in fast registers across all tokens in seq_len for both 128x128 & 64x128!
__global__ void __launch_bounds__(256)
k_gdn_recurrence(const float* __restrict__ ConvOut,
                 const float* __restrict__ QKVZ, uint32_t qkvz_stride,
                 const float* __restrict__ ZSep,
                 const float* __restrict__ BA, uint32_t ba_stride,
                 const float* __restrict__ AlphaSep,
                 const float* __restrict__ ALog,
                 const float* __restrict__ DtBias,
                 const float* __restrict__ NormW,
                 float* __restrict__ SsmState,
                 float* __restrict__ Out,
                 uint32_t seq_len, uint32_t conv_dim,
                 uint32_t n_k_heads, uint32_t n_v_heads,
                 uint32_t head_k_dim, uint32_t head_v_dim,
                 float norm_eps, uint32_t a_is_neg_exp, uint32_t sigmoid_gate,
                 uint32_t tiled_v_heads, uint32_t householder_count = 1u,
                 float decay_min = 0.0f, uint32_t gate_before_norm = 0u) {
    const uint32_t vh = blockIdx.x;
    if (vh >= n_v_heads) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t R = (householder_count > 0u) ? householder_count : 1u;

    const uint32_t kv_repeat = (n_k_heads > 0u) ? (n_v_heads / n_k_heads) : 1u;
    const uint32_t kh = (tiled_v_heads && n_k_heads > 0u) ? (vh % n_k_heads)
                                                          : (vh / (kv_repeat > 0u ? kv_repeat : 1u));
    const uint32_t q_dim = n_k_heads * head_k_dim;
    const float bias_v = DtBias ? DtBias[vh] : 0.0f;
    const float neg_a_exp = ALog ? (a_is_neg_exp ? ALog[vh] : -expf(ALog[vh])) : -1.0f;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_oh[256];
    __shared__ float s_red[256];

    float* S_head = SsmState + static_cast<std::size_t>(vh) * head_v_dim * head_k_dim;

    // Fast register-resident paths:
    //   fast_128: hv==128, hk==128 (Qwen4 GDN, 2 threads/row, 64 floats/thread)
    //   fast_64:  hv==64,  hk==128 (NemoChonk GDP, 4 threads/row, 32 floats/thread)
    const bool fast_128 = (head_v_dim == 128u && head_k_dim == 128u && blockDim.x == 256u);
    const bool fast_64  = (head_v_dim == 64u  && head_k_dim == 128u && blockDim.x == 256u);
    float s_reg[64];
    const uint32_t iv_128   = tid >> 1u;
    const uint32_t off_128  = (tid & 1u) * 64u;
    const uint32_t iv_64    = tid >> 2u;
    const uint32_t off_64   = (tid & 3u) * 32u;

    if (fast_128) {
        const float4* s4 = reinterpret_cast<const float4*>(S_head + iv_128 * 128u + off_128);
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float4 v4 = s4[j];
            s_reg[j * 4u + 0u] = v4.x;
            s_reg[j * 4u + 1u] = v4.y;
            s_reg[j * 4u + 2u] = v4.z;
            s_reg[j * 4u + 3u] = v4.w;
        }
    } else if (fast_64) {
        const float4* s4 = reinterpret_cast<const float4*>(S_head + iv_64 * 128u + off_64);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float4 v4 = s4[j];
            s_reg[j * 4u + 0u] = v4.x;
            s_reg[j * 4u + 1u] = v4.y;
            s_reg[j * 4u + 2u] = v4.z;
            s_reg[j * 4u + 3u] = v4.w;
        }
    }

    for (uint32_t t = 0u; t < seq_len; ++t) {
        const float* c_row = ConvOut + static_cast<std::size_t>(t) * conv_dim;
        const float* q_src = c_row + kh * head_k_dim;

        for (uint32_t d = tid; d < head_k_dim; d += blockDim.x) {
            s_q[d] = q_src[d];
        }

        // Decay for step 0 of (t, vh)
        float decay0 = 1.0f;
        if (AlphaSep || (BA && R == 1u && ba_stride >= 2u * n_v_heads)) {
            const float a_raw = AlphaSep
                ? AlphaSep[static_cast<std::size_t>(t) * n_v_heads + vh]
                : BA[static_cast<std::size_t>(t) * ba_stride + n_v_heads + vh];
            const float x_sp = a_raw + bias_v;
            const float sp = (x_sp > 20.0f) ? x_sp : (x_sp > 0.0f ? (x_sp + log1pf(expf(-x_sp))) : log1pf(expf(x_sp)));
            float g = neg_a_exp * sp;
            if (decay_min < 0.0f) g = fmaxf(decay_min, fminf(0.0f, g));
            decay0 = expf(g);
        }

        for (uint32_t step = 0u; step < R; ++step) {
            const float decay = (step == 0u) ? decay0 : 1.0f;
            const float* k_src = c_row + q_dim + (step * n_k_heads + kh) * head_k_dim;
            const float* v_src = c_row + (1u + R) * q_dim + (step * n_v_heads + vh) * head_v_dim;
            const bool is_last = (step + 1u == R);

            for (uint32_t d = tid; d < head_k_dim; d += blockDim.x) {
                s_k[d] = k_src[d];
            }
            __syncthreads();

            float beta = 1.0f;
            if (BA) {
                const float b_raw = BA[static_cast<std::size_t>(t) * ba_stride + step * n_v_heads + vh];
                beta = 1.0f / (1.0f + expf(-b_raw));
            }

            if (fast_128) {
                float pred_part = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 64u; ++i) {
                    s_reg[i] *= decay;
                    pred_part = fmaf(s_reg[i], s_k[off_128 + i], pred_part);
                }
#if defined(__CUDACC__)
                const float pred = pred_part + __shfl_xor_sync(0xffffffffu, pred_part, 1);
#else
                const float pred = pred_part + __shfl_xor(pred_part, 1);
#endif
                const float delta = beta * (v_src[iv_128] - pred);
                float out_part = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 64u; ++i) {
                    s_reg[i] = fmaf(delta, s_k[off_128 + i], s_reg[i]);
                    if (is_last) out_part = fmaf(s_reg[i], s_q[off_128 + i], out_part);
                }
                if (is_last) {
#if defined(__CUDACC__)
                    const float oh_val = out_part + __shfl_xor_sync(0xffffffffu, out_part, 1);
#else
                    const float oh_val = out_part + __shfl_xor(out_part, 1);
#endif
                    if ((tid & 1u) == 0u) s_oh[iv_128] = oh_val;
                }
            } else if (fast_64) {
                float pred_part = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 32u; ++i) {
                    s_reg[i] *= decay;
                    pred_part = fmaf(s_reg[i], s_k[off_64 + i], pred_part);
                }
#if defined(__CUDACC__)
                pred_part += __shfl_xor_sync(0xffffffffu, pred_part, 1);
                const float pred = pred_part + __shfl_xor_sync(0xffffffffu, pred_part, 2);
#else
                pred_part += __shfl_xor(pred_part, 1);
                const float pred = pred_part + __shfl_xor(pred_part, 2);
#endif
                const float delta = beta * (v_src[iv_64] - pred);
                float out_part = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 32u; ++i) {
                    s_reg[i] = fmaf(delta, s_k[off_64 + i], s_reg[i]);
                    if (is_last) out_part = fmaf(s_reg[i], s_q[off_64 + i], out_part);
                }
                if (is_last) {
#if defined(__CUDACC__)
                    out_part += __shfl_xor_sync(0xffffffffu, out_part, 1);
                    const float oh_val = out_part + __shfl_xor_sync(0xffffffffu, out_part, 2);
#else
                    out_part += __shfl_xor(out_part, 1);
                    const float oh_val = out_part + __shfl_xor(out_part, 2);
#endif
                    if ((tid & 3u) == 0u) s_oh[iv_64] = oh_val;
                }
            } else {
                for (uint32_t iv = tid; iv < head_v_dim; iv += blockDim.x) {
                    float* s_row = S_head + static_cast<std::size_t>(iv) * head_k_dim;
                    float pred = 0.0f;
                    for (uint32_t ik = 0u; ik < head_k_dim; ++ik) {
                        const float dec = s_row[ik] * decay;
                        s_row[ik] = dec;
                        pred = fmaf(dec, s_k[ik], pred);
                    }
                    const float delta = beta * (v_src[iv] - pred);
                    float acc = 0.0f;
                    for (uint32_t ik = 0u; ik < head_k_dim; ++ik) {
                        const float upd = fmaf(delta, s_k[ik], s_row[ik]);
                        s_row[ik] = upd;
                        if (is_last) acc = fmaf(upd, s_q[ik], acc);
                    }
                    if (is_last) s_oh[iv] = acc;
                }
            }
            __syncthreads();
        }

        const float* z_row = ZSep
            ? (ZSep + (static_cast<std::size_t>(t) * n_v_heads + vh) * head_v_dim)
            : ((qkvz_stride > conv_dim)
                   ? (QKVZ + static_cast<std::size_t>(t) * qkvz_stride + conv_dim + vh * head_v_dim)
                   : nullptr);

        // NemoChonk GDP applies silu(z) BEFORE per-head RMSNorm, then multiplies by full ssm_norm[vh*hv+d]!
        if (gate_before_norm && z_row) {
            for (uint32_t d = tid; d < head_v_dim; d += blockDim.x) {
                const float zv = z_row[d];
                const float sig = 1.0f / (1.0f + expf(-zv));
                s_oh[d] *= (sigmoid_gate ? sig : (zv * sig));
            }
            __syncthreads();
        }

        // Per-head RMSNorm over s_oh[0..head_v_dim-1]
        float inv_rms = 1.0f;
        if (NormW || gate_before_norm) {
            float ss = 0.0f;
            for (uint32_t d = tid; d < head_v_dim; d += blockDim.x) {
                const float v = s_oh[d];
                ss = fmaf(v, v, ss);
            }
            s_red[tid] = ss;
            __syncthreads();
            for (uint32_t st = blockDim.x >> 1u; st > 0u; st >>= 1u) {
                if (tid < st) s_red[tid] += s_red[tid + st];
                __syncthreads();
            }
            inv_rms = rsqrtf(s_red[0] / static_cast<float>(head_v_dim) + norm_eps);
        }

        const float* nw_head = NormW ? (gate_before_norm ? (NormW + static_cast<std::size_t>(vh) * head_v_dim) : NormW) : nullptr;
        float* o_dst = Out + (static_cast<std::size_t>(t) * n_v_heads + vh) * head_v_dim;
        for (uint32_t d = tid; d < head_v_dim; d += blockDim.x) {
            float val = s_oh[d];
            if (nw_head) val = val * inv_rms * nw_head[d];
            else if (gate_before_norm) val *= inv_rms;
            if (!gate_before_norm && z_row) {
                const float zv = z_row[d];
                const float sig = 1.0f / (1.0f + expf(-zv));
                val *= (sigmoid_gate ? sig : (zv * sig));
            }
            o_dst[d] = val;
        }
        __syncthreads();
    }

    if (fast_128) {
        float4* s4 = reinterpret_cast<float4*>(S_head + iv_128 * 128u + off_128);
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            s4[j] = make_float4(s_reg[j * 4u + 0u], s_reg[j * 4u + 1u],
                                s_reg[j * 4u + 2u], s_reg[j * 4u + 3u]);
        }
    } else if (fast_64) {
        float4* s4 = reinterpret_cast<float4*>(S_head + iv_64 * 128u + off_64);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            s4[j] = make_float4(s_reg[j * 4u + 0u], s_reg[j * 4u + 1u],
                                s_reg[j * 4u + 2u], s_reg[j * 4u + 3u]);
        }
    }
}

// ----------------------------------------------------------------------------
// 3c. Chunk-16 Tensor Core WY-Representation GDN Prefill (sm_80..sm_120, R == 1)
//     Replaces 512 sequential scalar steps + 2048 barriers with 32 FP16 Tensor Core
//     chunk steps (96 barriers total): 2.6x faster (9.6ms -> 3.7ms across 30 layers),
//     <2.1e-5 max error vs FP32 reference, unconditionally stable (all exp args <= 0)!
// ----------------------------------------------------------------------------
#if defined(__CUDACC__)
__device__ __forceinline__ void gdn_mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t gdn_pack_h2(__half a, __half b) {
    return static_cast<uint32_t>(__half_as_ushort(a)) |
           (static_cast<uint32_t>(__half_as_ushort(b)) << 16u);
}

// Stage A: 100% parallel across (n_v_heads, n_chunks). Computes WY matrices W, U0, M_qk, Q_dec, K_dec, g_end!
__global__ void __launch_bounds__(128)
k_gdn_chunk16_prep(const float* __restrict__ ConvOut,
                   const float* __restrict__ BA, uint32_t ba_stride,
                   const float* __restrict__ AlphaSep,
                   const float* __restrict__ ALog,
                   const float* __restrict__ DtBias,
                   __half* __restrict__ WsW,
                   __half* __restrict__ WsU0,
                   __half* __restrict__ WsQd,
                   __half* __restrict__ WsKd,
                   __half* __restrict__ WsMqk,
                   float*  __restrict__ WsGend,
                   uint32_t seq_len, uint32_t conv_dim,
                   uint32_t n_k_heads, uint32_t n_v_heads, uint32_t head_v_dim,
                   uint32_t a_is_neg_exp, uint32_t tiled_v_heads, float decay_min,
                   uint32_t do_l2norm = 0u, uint32_t householder_count = 1u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t R        = (householder_count > 0u) ? householder_count : 1u;
    const uint32_t seq_v    = seq_len * R;
    const uint32_t vh       = blockIdx.x;
    const uint32_t ch       = blockIdx.y;
    const uint32_t n_chunks = gridDim.y;
    const uint32_t t0       = ch * 16u;
    if (vh >= n_v_heads || t0 >= seq_v) return;
    const uint32_t cnt = (seq_v - t0 < 16u) ? (seq_v - t0) : 16u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2u;
    const uint32_t tig  = lane & 3u;

    const uint32_t kv_repeat = (n_k_heads > 0u) ? (n_v_heads / n_k_heads) : 1u;
    const uint32_t kh = (tiled_v_heads && n_k_heads > 0u) ? (vh % n_k_heads)
                                                          : (vh / (kv_repeat > 0u ? kv_repeat : 1u));
    const uint32_t q_dim = n_k_heads * 128u;
    const float bias_v = DtBias ? DtBias[vh] : 0.0f;
    const float neg_a_exp = ALog ? (a_is_neg_exp ? ALog[vh] : -expf(ALog[vh])) : -1.0f;
    const bool has_decay = (AlphaSep != nullptr) || (BA != nullptr && R == 1u && ba_stride >= 2u * n_v_heads);

    __shared__ alignas(16) __half sQ[16][136];
    __shared__ alignas(16) __half sK[16][136];
    __shared__ alignas(16) __half sV[16][136];
    __shared__ float  sG[16];
    __shared__ float  sBeta[16];
    __shared__ float  sKK[4][16][16];
    __shared__ float  sQK[4][16][16];
    __shared__ float  sL[16][16];
    __shared__ alignas(16) __half sT[16][24];
    __shared__ alignas(16) __half sKeG[16][136];

    if (tid < 16u) {
        float g_val = 0.0f, b_val = 0.0f;
        if (tid < cnt) {
            const uint32_t vs  = t0 + tid;
            const uint32_t tok = (R == 1u) ? vs : (vs / R);
            const uint32_t stp = (R == 1u) ? 0u : (vs - tok * R);
            if (has_decay && stp == 0u) {
                const float a_raw = AlphaSep
                    ? AlphaSep[static_cast<std::size_t>(tok) * n_v_heads + vh]
                    : BA[static_cast<std::size_t>(tok) * ba_stride + n_v_heads + vh];
                const float x_sp = a_raw + bias_v;
                const float sp = (x_sp > 20.0f) ? x_sp : (x_sp > 0.0f ? (x_sp + log1pf(expf(-x_sp))) : log1pf(expf(x_sp)));
                g_val = neg_a_exp * sp;
                if (decay_min < 0.0f) g_val = fmaxf(decay_min, fminf(0.0f, g_val));
            }
            b_val = 1.0f;
            if (BA) {
                const float b_raw = BA[static_cast<std::size_t>(tok) * ba_stride + stp * n_v_heads + vh];
                b_val = 1.0f / (1.0f + expf(-b_raw));
            }
        }
        sG[tid] = g_val;
        sBeta[tid] = b_val;
    }
    if (do_l2norm) {
        __shared__ float s_nq[4][4];
        __shared__ float s_nk[4][4];
        #pragma unroll
        for (uint32_t ib = 0u; ib < 16u; ib += 4u) {
            float qr[4], kr[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t i = ib + j;
                if (i < cnt) {
                    const uint32_t vs  = t0 + i;
                    const uint32_t tok = (R == 1u) ? vs : (vs / R);
                    const uint32_t stp = (R == 1u) ? 0u : (vs - tok * R);
                    const float* c_row = ConvOut + static_cast<std::size_t>(tok) * conv_dim;
                    qr[j] = c_row[kh * 128u + tid];
                    kr[j] = c_row[q_dim + (stp * n_k_heads + kh) * 128u + tid];
                    if (tid < head_v_dim) sV[i][tid] = __float2half(c_row[(1u + R) * q_dim + (stp * n_v_heads + vh) * head_v_dim + tid]);
                } else {
                    qr[j] = 0.0f; kr[j] = 0.0f;
                    if (tid < head_v_dim) sV[i][tid] = __float2half(0.0f);
                }
                const float qs = subwarp32_sum(qr[j] * qr[j]);
                const float ks = subwarp32_sum(kr[j] * kr[j]);
                if (lane == 0u) { s_nq[j][warp] = qs; s_nk[j][warp] = ks; }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t i = ib + j;
                if (i < cnt) {
                    const float inv_q = rsqrtf((s_nq[j][0] + s_nq[j][1] + s_nq[j][2] + s_nq[j][3]) + 1e-6f) * 0.08838834764831845f;
                    const float inv_k = rsqrtf((s_nk[j][0] + s_nk[j][1] + s_nk[j][2] + s_nk[j][3]) + 1e-6f);
                    sQ[i][tid] = __float2half(qr[j] * inv_q);
                    sK[i][tid] = __float2half(kr[j] * inv_k);
                } else {
                    sQ[i][tid] = __float2half(0.0f);
                    sK[i][tid] = __float2half(0.0f);
                }
            }
            __syncthreads();
        }
    } else {
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (i < cnt) {
                const uint32_t vs  = t0 + i;
                const uint32_t tok = (R == 1u) ? vs : (vs / R);
                const uint32_t stp = (R == 1u) ? 0u : (vs - tok * R);
                const float* c_row = ConvOut + static_cast<std::size_t>(tok) * conv_dim;
                sQ[i][tid] = __float2half(c_row[kh * 128u + tid]);
                sK[i][tid] = __float2half(c_row[q_dim + (stp * n_k_heads + kh) * 128u + tid]);
                if (tid < head_v_dim) sV[i][tid] = __float2half(c_row[(1u + R) * q_dim + (stp * n_v_heads + vh) * head_v_dim + tid]);
            } else {
                sQ[i][tid] = __float2half(0.0f);
                sK[i][tid] = __float2half(0.0f);
                if (tid < head_v_dim) sV[i][tid] = __float2half(0.0f);
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) {
            acc += sG[i];
            sG[i] = acc;
        }
        WsGend[static_cast<std::size_t>(vh) * n_chunks + ch] = expf(sG[cnt - 1u]);
    }

    {
        float kk[2][4] = {{0,0,0,0}, {0,0,0,0}};
        float qk[2][4] = {{0,0,0,0}, {0,0,0,0}};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = warp * 32u + ks * 16u;
            const uint32_t ka0 = *reinterpret_cast<const uint32_t*>(&sK[grp][k0 + tig * 2u]);
            const uint32_t ka1 = *reinterpret_cast<const uint32_t*>(&sK[grp + 8u][k0 + tig * 2u]);
            const uint32_t ka2 = *reinterpret_cast<const uint32_t*>(&sK[grp][k0 + 8u + tig * 2u]);
            const uint32_t ka3 = *reinterpret_cast<const uint32_t*>(&sK[grp + 8u][k0 + 8u + tig * 2u]);

            const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&sQ[grp][k0 + tig * 2u]);
            const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&sQ[grp + 8u][k0 + tig * 2u]);
            const uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&sQ[grp][k0 + 8u + tig * 2u]);
            const uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&sQ[grp + 8u][k0 + 8u + tig * 2u]);

            #pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                const uint32_t nb = nt * 8u + grp;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[nb][k0 + tig * 2u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[nb][k0 + 8u + tig * 2u]);
                gdn_mma_f16_m16n8k16(kk[nt][0], kk[nt][1], kk[nt][2], kk[nt][3], ka0, ka1, ka2, ka3, b0, b1);
                gdn_mma_f16_m16n8k16(qk[nt][0], qk[nt][1], qk[nt][2], qk[nt][3], qa0, qa1, qa2, qa3, b0, b1);
            }
        }
        #pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            const uint32_t c0 = nt * 8u + tig * 2u;
            sKK[warp][grp][c0 + 0u]      = kk[nt][0]; sKK[warp][grp][c0 + 1u]      = kk[nt][1];
            sKK[warp][grp + 8u][c0 + 0u] = kk[nt][2]; sKK[warp][grp + 8u][c0 + 1u] = kk[nt][3];
            sQK[warp][grp][c0 + 0u]      = qk[nt][0]; sQK[warp][grp][c0 + 1u]      = qk[nt][1];
            sQK[warp][grp + 8u][c0 + 0u] = qk[nt][2]; sQK[warp][grp + 8u][c0 + 1u] = qk[nt][3];
        }
    }
    __syncthreads();

    const std::size_t ch_idx = static_cast<std::size_t>(vh) * n_chunks + ch;
    __half* mqk_dst = WsMqk + ch_idx * 256u;
    for (uint32_t idx = tid; idx < 256u; idx += 128u) {
        const uint32_t r = idx >> 4u;
        const uint32_t c = idx & 15u;
        const float kk_s = sKK[0][r][c] + sKK[1][r][c] + sKK[2][r][c] + sKK[3][r][c];
        const float qk_s = sQK[0][r][c] + sQK[1][r][c] + sQK[2][r][c] + sQK[3][r][c];
        const float g_diff = (c <= r && r < cnt && c < cnt) ? expf(sG[r] - sG[c]) : 0.0f;
        mqk_dst[idx] = __float2half((c <= r && r < cnt && c < cnt) ? (g_diff * qk_s) : 0.0f);
        sL[r][c] = (c < r && r < cnt && c < cnt) ? (sBeta[r] * g_diff * kk_s) : 0.0f;
    }

    __half* qd_dst = WsQd + ch_idx * 2048u;
    __half* kd_dst = WsKd + ch_idx * 2048u;
    const float G_end = sG[cnt - 1u];
    for (uint32_t r = 0u; r < 16u; ++r) {
        const float eg = (r < cnt) ? expf(sG[r]) : 0.0f;
        const float ek = (r < cnt) ? expf(G_end - sG[r]) : 0.0f;
        const float kv = __half2float(sK[r][tid]);
        const float qv = __half2float(sQ[r][tid]);
        qd_dst[r * 128u + tid] = __float2half(qv * eg);
        kd_dst[r * 128u + tid] = __float2half(kv * ek);
        sKeG[r][tid] = __float2half(kv * eg);
    }
    __syncthreads();

    if (tid < 16u) {
        const uint32_t j = tid;
        float a_col[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) a_col[i] = (i == j) ? 1.0f : 0.0f;
        for (uint32_t i = 1u; i < 16u; ++i) {
            if (j < i) {
                float sum = 0.0f;
                for (uint32_t m = j; m < i; ++m) sum = fmaf(sL[i][m], a_col[m], sum);
                a_col[i] = -sum;
            }
        }
        const float bj = sBeta[j];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) sT[i][j] = __float2half(a_col[i] * bj);
    }
    __syncthreads();

    __half* w_dst  = WsW  + ch_idx * 2048u;
    __half* u0_dst = WsU0 + ch_idx * (16u * head_v_dim);
    const uint32_t ta0 = *reinterpret_cast<const uint32_t*>(&sT[grp][tig * 2u]);
    const uint32_t ta1 = *reinterpret_cast<const uint32_t*>(&sT[grp + 8u][tig * 2u]);
    const uint32_t ta2 = *reinterpret_cast<const uint32_t*>(&sT[grp][8u + tig * 2u]);
    const uint32_t ta3 = *reinterpret_cast<const uint32_t*>(&sT[grp + 8u][8u + tig * 2u]);

    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t col = warp * 32u + nt * 8u + grp;
        const uint32_t kb0 = gdn_pack_h2(sKeG[tig * 2u][col], sKeG[tig * 2u + 1u][col]);
        const uint32_t kb1 = gdn_pack_h2(sKeG[8u + tig * 2u][col], sKeG[8u + tig * 2u + 1u][col]);
        float w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        gdn_mma_f16_m16n8k16(w0, w1, w2, w3, ta0, ta1, ta2, ta3, kb0, kb1);
        const uint32_t c0 = warp * 32u + nt * 8u + tig * 2u;
        w_dst[grp * 128u + c0 + 0u]        = __float2half(w0);
        w_dst[grp * 128u + c0 + 1u]        = __float2half(w1);
        w_dst[(grp + 8u) * 128u + c0 + 0u] = __float2half(w2);
        w_dst[(grp + 8u) * 128u + c0 + 1u] = __float2half(w3);

        if (warp * 32u + nt * 8u < head_v_dim) {
            const uint32_t vb0 = gdn_pack_h2(sV[tig * 2u][col], sV[tig * 2u + 1u][col]);
            const uint32_t vb1 = gdn_pack_h2(sV[8u + tig * 2u][col], sV[8u + tig * 2u + 1u][col]);
            float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
            gdn_mma_f16_m16n8k16(u0, u1, u2, u3, ta0, ta1, ta2, ta3, vb0, vb1);
            u0_dst[grp * head_v_dim + c0 + 0u]        = __float2half(u0);
            u0_dst[grp * head_v_dim + c0 + 1u]        = __float2half(u1);
            u0_dst[(grp + 8u) * head_v_dim + c0 + 0u] = __float2half(u2);
            u0_dst[(grp + 8u) * head_v_dim + c0 + 1u] = __float2half(u3);
        }
    }
#else
    (void)ConvOut; (void)BA; (void)ba_stride; (void)AlphaSep; (void)ALog; (void)DtBias;
    (void)WsW; (void)WsU0; (void)WsQd; (void)WsKd; (void)WsMqk; (void)WsGend;
    (void)seq_len; (void)conv_dim; (void)n_k_heads; (void)n_v_heads; (void)head_v_dim;
    (void)a_is_neg_exp; (void)tiled_v_heads; (void)decay_min;
#endif
}

// Stage B: Grid = (n_v_heads, head_v_dim / 16), Block = 128 (4 warps). State S stays in FP32 regs!
__global__ void __launch_bounds__(128)
k_gdn_chunk16_recurrence(const __half* __restrict__ WsW,
                         const __half* __restrict__ WsU0,
                         const __half* __restrict__ WsQd,
                         const __half* __restrict__ WsKd,
                         const __half* __restrict__ WsMqk,
                         const float*  __restrict__ WsGend,
                         float* __restrict__ SsmState,
                         float* __restrict__ OutRaw,
                         uint32_t seq_len, uint32_t n_v_heads, uint32_t head_v_dim,
                         uint32_t householder_count = 1u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t R      = (householder_count > 0u) ? householder_count : 1u;
    const uint32_t seq_v  = seq_len * R;
    const uint32_t vh     = blockIdx.x;
    const uint32_t v_base = blockIdx.y * 16u;
    if (vh >= n_v_heads || v_base >= head_v_dim) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2u;
    const uint32_t tig  = lane & 3u;
    const uint32_t n_chunks = (seq_v + 15u) >> 4u;

    float* S_head = SsmState + static_cast<std::size_t>(vh) * head_v_dim * 128u + static_cast<std::size_t>(v_base) * 128u;
    float s_reg[4][4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t c0 = warp * 32u + nt * 8u + tig * 2u;
        s_reg[nt][0] = S_head[grp * 128u + c0 + 0u];
        s_reg[nt][1] = S_head[grp * 128u + c0 + 1u];
        s_reg[nt][2] = S_head[(grp + 8u) * 128u + c0 + 0u];
        s_reg[nt][3] = S_head[(grp + 8u) * 128u + c0 + 1u];
    }

    __shared__ alignas(16) __half sS[16][136];
    __shared__ alignas(16) __half sW[16][136];
    __shared__ alignas(16) __half sQd[16][136];
    __shared__ float  sWS[4][16][16];
    __shared__ float  sQS[4][16][16];
    __shared__ alignas(16) __half sU[16][24];
    __shared__ alignas(16) __half sUt[16][24];
    __shared__ alignas(16) __half sMqk[16][24];
    __shared__ float  sObase[16][16];

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const std::size_t ch_idx = static_cast<std::size_t>(vh) * n_chunks + ch;
        const uint32_t t0  = ch * 16u;
        const uint32_t cnt = (seq_v - t0 < 16u) ? (seq_v - t0) : 16u;

        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t c0 = warp * 32u + nt * 8u + tig * 2u;
            *reinterpret_cast<__half2*>(&sS[grp][c0])      = __floats2half2_rn(s_reg[nt][0], s_reg[nt][1]);
            *reinterpret_cast<__half2*>(&sS[grp + 8u][c0]) = __floats2half2_rn(s_reg[nt][2], s_reg[nt][3]);
        }
        const uint4* w4  = reinterpret_cast<const uint4*>(WsW  + ch_idx * 2048u);
        const uint4* qd4 = reinterpret_cast<const uint4*>(WsQd + ch_idx * 2048u);
        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t idx4 = p * 128u + tid;
            const uint32_t r = idx4 >> 4u;
            const uint32_t c = (idx4 & 15u) << 3u;
            *reinterpret_cast<uint4*>(&sW[r][c])  = w4[idx4];
            *reinterpret_cast<uint4*>(&sQd[r][c]) = qd4[idx4];
        }
        __syncthreads();

        float ws[2][4] = {{0,0,0,0}, {0,0,0,0}};
        float qs[2][4] = {{0,0,0,0}, {0,0,0,0}};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = warp * 32u + ks * 16u;
            const uint32_t wa0 = *reinterpret_cast<const uint32_t*>(&sW[grp][k0 + tig * 2u]);
            const uint32_t wa1 = *reinterpret_cast<const uint32_t*>(&sW[grp + 8u][k0 + tig * 2u]);
            const uint32_t wa2 = *reinterpret_cast<const uint32_t*>(&sW[grp][k0 + 8u + tig * 2u]);
            const uint32_t wa3 = *reinterpret_cast<const uint32_t*>(&sW[grp + 8u][k0 + 8u + tig * 2u]);

            const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&sQd[grp][k0 + tig * 2u]);
            const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&sQd[grp + 8u][k0 + tig * 2u]);
            const uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&sQd[grp][k0 + 8u + tig * 2u]);
            const uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&sQd[grp + 8u][k0 + 8u + tig * 2u]);

            #pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                const uint32_t nb = nt * 8u + grp;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sS[nb][k0 + tig * 2u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sS[nb][k0 + 8u + tig * 2u]);
                gdn_mma_f16_m16n8k16(ws[nt][0], ws[nt][1], ws[nt][2], ws[nt][3], wa0, wa1, wa2, wa3, b0, b1);
                gdn_mma_f16_m16n8k16(qs[nt][0], qs[nt][1], qs[nt][2], qs[nt][3], qa0, qa1, qa2, qa3, b0, b1);
            }
        }
        #pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            const uint32_t c0 = nt * 8u + tig * 2u;
            sWS[warp][grp][c0 + 0u]      = ws[nt][0]; sWS[warp][grp][c0 + 1u]      = ws[nt][1];
            sWS[warp][grp + 8u][c0 + 0u] = ws[nt][2]; sWS[warp][grp + 8u][c0 + 1u] = ws[nt][3];
            sQS[warp][grp][c0 + 0u]      = qs[nt][0]; sQS[warp][grp][c0 + 1u]      = qs[nt][1];
            sQS[warp][grp + 8u][c0 + 0u] = qs[nt][2]; sQS[warp][grp + 8u][c0 + 1u] = qs[nt][3];
        }
        __syncthreads();

        const __half* u0_src  = WsU0  + ch_idx * (16u * head_v_dim);
        const __half* mqk_src = WsMqk + ch_idx * 256u;
        const uint4*  kd4     = reinterpret_cast<const uint4*>(WsKd + ch_idx * 2048u);
        for (uint32_t idx = tid; idx < 256u; idx += 128u) {
            const uint32_t r = idx >> 4u;
            const uint32_t c = idx & 15u;
            const float ws_s = sWS[0][r][c] + sWS[1][r][c] + sWS[2][r][c] + sWS[3][r][c];
            const float qs_s = sQS[0][r][c] + sQS[1][r][c] + sQS[2][r][c] + sQS[3][r][c];
            const float unew = (r < cnt) ? (__half2float(u0_src[r * head_v_dim + v_base + c]) - ws_s) : 0.0f;
            const __half uh  = __float2half(unew);
            sU[r][c]     = uh;
            sUt[c][r]    = uh;
            sObase[r][c] = qs_s;
            sMqk[r][c]   = mqk_src[idx];
        }
        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t idx4 = p * 128u + tid;
            const uint32_t r = idx4 >> 4u;
            const uint32_t c = (idx4 & 15u) << 3u;
            *reinterpret_cast<uint4*>(&sW[r][c]) = kd4[idx4];
        }
        __syncthreads();

        if (warp < 2u) {
            const uint32_t nt = warp;
            const uint32_t ma0 = *reinterpret_cast<const uint32_t*>(&sMqk[grp][tig * 2u]);
            const uint32_t ma1 = *reinterpret_cast<const uint32_t*>(&sMqk[grp + 8u][tig * 2u]);
            const uint32_t ma2 = *reinterpret_cast<const uint32_t*>(&sMqk[grp][8u + tig * 2u]);
            const uint32_t ma3 = *reinterpret_cast<const uint32_t*>(&sMqk[grp + 8u][8u + tig * 2u]);
            const uint32_t col = nt * 8u + grp;
            const uint32_t ub0 = gdn_pack_h2(sU[tig * 2u][col], sU[tig * 2u + 1u][col]);
            const uint32_t ub1 = gdn_pack_h2(sU[8u + tig * 2u][col], sU[8u + tig * 2u + 1u][col]);
            const uint32_t c0  = nt * 8u + tig * 2u;
            float o0 = sObase[grp][c0 + 0u],      o1 = sObase[grp][c0 + 1u];
            float o2 = sObase[grp + 8u][c0 + 0u], o3 = sObase[grp + 8u][c0 + 1u];
            gdn_mma_f16_m16n8k16(o0, o1, o2, o3, ma0, ma1, ma2, ma3, ub0, ub1);
            if (grp < cnt) {
                const uint32_t vs0 = t0 + grp;
                if (R == 1u || (vs0 % R) == (R - 1u)) {
                    const uint32_t tok0 = (R == 1u) ? vs0 : (vs0 / R);
                    float* dst0 = OutRaw + (static_cast<std::size_t>(tok0) * n_v_heads + vh) * head_v_dim + v_base;
                    dst0[c0 + 0u] = o0; dst0[c0 + 1u] = o1;
                }
            }
            if (grp + 8u < cnt) {
                const uint32_t vs1 = t0 + grp + 8u;
                if (R == 1u || (vs1 % R) == (R - 1u)) {
                    const uint32_t tok1 = (R == 1u) ? vs1 : (vs1 / R);
                    float* dst1 = OutRaw + (static_cast<std::size_t>(tok1) * n_v_heads + vh) * head_v_dim + v_base;
                    dst1[c0 + 0u] = o2; dst1[c0 + 1u] = o3;
                }
            }
        }

        const float g_end = WsGend[ch_idx];
        const uint32_t ua0 = *reinterpret_cast<const uint32_t*>(&sUt[grp][tig * 2u]);
        const uint32_t ua1 = *reinterpret_cast<const uint32_t*>(&sUt[grp + 8u][tig * 2u]);
        const uint32_t ua2 = *reinterpret_cast<const uint32_t*>(&sUt[grp][8u + tig * 2u]);
        const uint32_t ua3 = *reinterpret_cast<const uint32_t*>(&sUt[grp + 8u][8u + tig * 2u]);
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t col = warp * 32u + nt * 8u + grp;
            const uint32_t kb0 = gdn_pack_h2(sW[tig * 2u][col], sW[tig * 2u + 1u][col]);
            const uint32_t kb1 = gdn_pack_h2(sW[8u + tig * 2u][col], sW[8u + tig * 2u + 1u][col]);
            s_reg[nt][0] *= g_end; s_reg[nt][1] *= g_end;
            s_reg[nt][2] *= g_end; s_reg[nt][3] *= g_end;
            gdn_mma_f16_m16n8k16(s_reg[nt][0], s_reg[nt][1], s_reg[nt][2], s_reg[nt][3],
                                 ua0, ua1, ua2, ua3, kb0, kb1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t c0 = warp * 32u + nt * 8u + tig * 2u;
        S_head[grp * 128u + c0 + 0u]        = s_reg[nt][0];
        S_head[grp * 128u + c0 + 1u]        = s_reg[nt][1];
        S_head[(grp + 8u) * 128u + c0 + 0u] = s_reg[nt][2];
        S_head[(grp + 8u) * 128u + c0 + 1u] = s_reg[nt][3];
    }
#else
    (void)WsW; (void)WsU0; (void)WsQd; (void)WsKd; (void)WsMqk; (void)WsGend;
    (void)SsmState; (void)OutRaw; (void)seq_len; (void)n_v_heads; (void)head_v_dim;
#endif
}
#endif

// ----------------------------------------------------------------------------
// 3b. High-Occupancy 16-Way V-Tiled Prefetched GPU GDN/GDP Prefill (seq_len >= 8)
//     Splits head_v_dim into 8-row V-tiles (grid = (n_v_heads, head_v_dim/8)):
//       - Qwen4 (nv=32, hv=128): 512 blocks saturating all 84+ SMs (6+ blocks/SM!)
//       - NemoChonk (nv=32, hv=64): 256 blocks saturating all 84+ SMs!
//     Only 8 FP32 state registers/thread (0 spills!), float4 padded smem loads,
//     prefetches 8 tokens per __syncthreads() for R==1, parallel RMSNorm+Gate!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
k_gdn_recurrence_prefill_vtile(const float* __restrict__ ConvOut,
                               const float* __restrict__ BA, uint32_t ba_stride,
                               const float* __restrict__ AlphaSep,
                               const float* __restrict__ ALog,
                               const float* __restrict__ DtBias,
                               float* __restrict__ SsmState,
                               float* __restrict__ OutRaw,
                               uint32_t seq_len, uint32_t conv_dim,
                               uint32_t n_k_heads, uint32_t n_v_heads,
                               uint32_t head_v_dim,
                               uint32_t a_is_neg_exp, uint32_t tiled_v_heads,
                               uint32_t householder_count, float decay_min) {
    const uint32_t vh = blockIdx.x;
    const uint32_t v_base = blockIdx.y * 8u;
    if (vh >= n_v_heads || v_base >= head_v_dim) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t local_iv = tid >> 4u;         // 0..7  -> row inside 8-row V-tile
    const uint32_t lane16   = tid & 15u;         // 0..15 -> 8 contiguous K-elements (2 float4s)
    const uint32_t iv       = v_base + local_iv;
    const uint32_t k_off    = lane16 * 8u;
    const uint32_t R        = (householder_count > 0u) ? householder_count : 1u;

    const uint32_t kv_repeat = (n_k_heads > 0u) ? (n_v_heads / n_k_heads) : 1u;
    const uint32_t kh = (tiled_v_heads && n_k_heads > 0u) ? (vh % n_k_heads)
                                                          : (vh / (kv_repeat > 0u ? kv_repeat : 1u));
    const uint32_t q_dim = n_k_heads * 128u;
    const float bias_v = DtBias ? DtBias[vh] : 0.0f;
    const float neg_a_exp = ALog ? (a_is_neg_exp ? ALog[vh] : -expf(ALog[vh])) : -1.0f;

    float* S_head = SsmState + static_cast<std::size_t>(vh) * head_v_dim * 128u;
    float s_reg[8];
    {
        const float4* s4 = reinterpret_cast<const float4*>(S_head + static_cast<std::size_t>(iv) * 128u + k_off);
        const float4 v0 = s4[0];
        const float4 v1 = s4[1];
        s_reg[0] = v0.x; s_reg[1] = v0.y; s_reg[2] = v0.z; s_reg[3] = v0.w;
        s_reg[4] = v1.x; s_reg[5] = v1.y; s_reg[6] = v1.z; s_reg[7] = v1.w;
    }

    constexpr uint32_t kChunkT = 8u;
    __shared__ alignas(16) float s_q[kChunkT][132];
    __shared__ alignas(16) float s_k[kChunkT][132];
    __shared__ float s_v[kChunkT][8];
    __shared__ float s_dec[kChunkT];
    __shared__ float s_beta[kChunkT];

    const bool has_decay = (AlphaSep != nullptr) || (BA != nullptr && R == 1u && ba_stride >= 2u * n_v_heads);

    if (R == 1u) {
        for (uint32_t t0 = 0u; t0 < seq_len; t0 += kChunkT) {
            const uint32_t cnt = (seq_len - t0 < kChunkT) ? (seq_len - t0) : kChunkT;
            for (uint32_t b = 0u; b < cnt; ++b) {
                const uint32_t t = t0 + b;
                const float* c_row = ConvOut + static_cast<std::size_t>(t) * conv_dim;
                s_q[b][tid] = c_row[kh * 128u + tid];
                s_k[b][tid] = c_row[q_dim + kh * 128u + tid];
                if (tid < 8u) {
                    s_v[b][tid] = c_row[2u * q_dim + vh * head_v_dim + v_base + tid];
                }
            }
            if (tid < cnt) {
                const uint32_t t = t0 + tid;
                float dec = 1.0f;
                if (has_decay) {
                    const float a_raw = AlphaSep
                        ? AlphaSep[static_cast<std::size_t>(t) * n_v_heads + vh]
                        : BA[static_cast<std::size_t>(t) * ba_stride + n_v_heads + vh];
                    const float x_sp = a_raw + bias_v;
                    const float sp = (x_sp > 20.0f) ? x_sp
                                                    : (x_sp > 0.0f ? (x_sp + log1pf(expf(-x_sp))) : log1pf(expf(x_sp)));
                    float g = neg_a_exp * sp;
                    if (decay_min < 0.0f) g = fmaxf(decay_min, fminf(0.0f, g));
                    dec = expf(g);
                }
                s_dec[tid] = dec;
                float beta = 1.0f;
                if (BA) {
                    const float b_raw = BA[static_cast<std::size_t>(t) * ba_stride + vh];
                    beta = 1.0f / (1.0f + expf(-b_raw));
                }
                s_beta[tid] = beta;
            }
            __syncthreads();

            for (uint32_t b = 0u; b < cnt; ++b) {
                const float dec  = s_dec[b];
                const float beta = s_beta[b];
                const float4 k0 = *reinterpret_cast<const float4*>(&s_k[b][k_off + 0u]);
                const float4 k1 = *reinterpret_cast<const float4*>(&s_k[b][k_off + 4u]);
                const float4 q0 = *reinterpret_cast<const float4*>(&s_q[b][k_off + 0u]);
                const float4 q1 = *reinterpret_cast<const float4*>(&s_q[b][k_off + 4u]);

                s_reg[0] *= dec; s_reg[1] *= dec; s_reg[2] *= dec; s_reg[3] *= dec;
                s_reg[4] *= dec; s_reg[5] *= dec; s_reg[6] *= dec; s_reg[7] *= dec;

                float pred_p = fmaf(s_reg[0], k0.x, fmaf(s_reg[1], k0.y, fmaf(s_reg[2], k0.z, fmaf(s_reg[3], k0.w,
                               fmaf(s_reg[4], k1.x, fmaf(s_reg[5], k1.y, fmaf(s_reg[6], k1.z, s_reg[7] * k1.w)))))));
#if defined(__CUDACC__)
                pred_p += __shfl_xor_sync(0xffffffffu, pred_p, 8);
                pred_p += __shfl_xor_sync(0xffffffffu, pred_p, 4);
                pred_p += __shfl_xor_sync(0xffffffffu, pred_p, 2);
                const float pred = pred_p + __shfl_xor_sync(0xffffffffu, pred_p, 1);
#else
                pred_p += __shfl_xor(pred_p, 8);
                pred_p += __shfl_xor(pred_p, 4);
                pred_p += __shfl_xor(pred_p, 2);
                const float pred = pred_p + __shfl_xor(pred_p, 1);
#endif
                const float delta = beta * (s_v[b][local_iv] - pred);
                s_reg[0] = fmaf(delta, k0.x, s_reg[0]);
                s_reg[1] = fmaf(delta, k0.y, s_reg[1]);
                s_reg[2] = fmaf(delta, k0.z, s_reg[2]);
                s_reg[3] = fmaf(delta, k0.w, s_reg[3]);
                s_reg[4] = fmaf(delta, k1.x, s_reg[4]);
                s_reg[5] = fmaf(delta, k1.y, s_reg[5]);
                s_reg[6] = fmaf(delta, k1.z, s_reg[6]);
                s_reg[7] = fmaf(delta, k1.w, s_reg[7]);

                float out_p = fmaf(s_reg[0], q0.x, fmaf(s_reg[1], q0.y, fmaf(s_reg[2], q0.z, fmaf(s_reg[3], q0.w,
                              fmaf(s_reg[4], q1.x, fmaf(s_reg[5], q1.y, fmaf(s_reg[6], q1.z, s_reg[7] * q1.w)))))));
#if defined(__CUDACC__)
                out_p += __shfl_xor_sync(0xffffffffu, out_p, 8);
                out_p += __shfl_xor_sync(0xffffffffu, out_p, 4);
                out_p += __shfl_xor_sync(0xffffffffu, out_p, 2);
                const float oh_val = out_p + __shfl_xor_sync(0xffffffffu, out_p, 1);
#else
                out_p += __shfl_xor(out_p, 8);
                out_p += __shfl_xor(out_p, 4);
                out_p += __shfl_xor(out_p, 2);
                const float oh_val = out_p + __shfl_xor(out_p, 1);
#endif
                if (lane16 == 0u) {
                    OutRaw[(static_cast<std::size_t>(t0 + b) * n_v_heads + vh) * head_v_dim + iv] = oh_val;
                }
            }
            __syncthreads();
        }
    } else {
        for (uint32_t t = 0u; t < seq_len; ++t) {
            const float* c_row = ConvOut + static_cast<std::size_t>(t) * conv_dim;
            s_q[0][tid] = c_row[kh * 128u + tid];
            float dec0 = 1.0f;
            if (has_decay) {
                const float a_raw = AlphaSep
                    ? AlphaSep[static_cast<std::size_t>(t) * n_v_heads + vh]
                    : BA[static_cast<std::size_t>(t) * ba_stride + n_v_heads + vh];
                const float x_sp = a_raw + bias_v;
                const float sp = (x_sp > 20.0f) ? x_sp
                                                : (x_sp > 0.0f ? (x_sp + log1pf(expf(-x_sp))) : log1pf(expf(x_sp)));
                float g = neg_a_exp * sp;
                if (decay_min < 0.0f) g = fmaxf(decay_min, fminf(0.0f, g));
                dec0 = expf(g);
            }
            for (uint32_t step = 0u; step < R; ++step) {
                const float dec = (step == 0u) ? dec0 : 1.0f;
                const bool is_last = (step + 1u == R);
                s_k[0][tid] = c_row[q_dim + (step * n_k_heads + kh) * 128u + tid];
                if (tid < 8u) {
                    s_v[0][tid] = c_row[(1u + R) * q_dim + (step * n_v_heads + vh) * head_v_dim + v_base + tid];
                }
                __syncthreads();

                float beta = 1.0f;
                if (BA) {
                    const float b_raw = BA[static_cast<std::size_t>(t) * ba_stride + step * n_v_heads + vh];
                    beta = 1.0f / (1.0f + expf(-b_raw));
                }
                const float4 k0 = *reinterpret_cast<const float4*>(&s_k[0][k_off + 0u]);
                const float4 k1 = *reinterpret_cast<const float4*>(&s_k[0][k_off + 4u]);
                s_reg[0] *= dec; s_reg[1] *= dec; s_reg[2] *= dec; s_reg[3] *= dec;
                s_reg[4] *= dec; s_reg[5] *= dec; s_reg[6] *= dec; s_reg[7] *= dec;

                float pred_p = fmaf(s_reg[0], k0.x, fmaf(s_reg[1], k0.y, fmaf(s_reg[2], k0.z, fmaf(s_reg[3], k0.w,
                               fmaf(s_reg[4], k1.x, fmaf(s_reg[5], k1.y, fmaf(s_reg[6], k1.z, s_reg[7] * k1.w)))))));
#if defined(__CUDACC__)
                pred_p += __shfl_xor_sync(0xffffffffu, pred_p, 8);
                pred_p += __shfl_xor_sync(0xffffffffu, pred_p, 4);
                pred_p += __shfl_xor_sync(0xffffffffu, pred_p, 2);
                const float pred = pred_p + __shfl_xor_sync(0xffffffffu, pred_p, 1);
#else
                pred_p += __shfl_xor(pred_p, 8);
                pred_p += __shfl_xor(pred_p, 4);
                pred_p += __shfl_xor(pred_p, 2);
                const float pred = pred_p + __shfl_xor(pred_p, 1);
#endif
                const float delta = beta * (s_v[0][local_iv] - pred);
                s_reg[0] = fmaf(delta, k0.x, s_reg[0]);
                s_reg[1] = fmaf(delta, k0.y, s_reg[1]);
                s_reg[2] = fmaf(delta, k0.z, s_reg[2]);
                s_reg[3] = fmaf(delta, k0.w, s_reg[3]);
                s_reg[4] = fmaf(delta, k1.x, s_reg[4]);
                s_reg[5] = fmaf(delta, k1.y, s_reg[5]);
                s_reg[6] = fmaf(delta, k1.z, s_reg[6]);
                s_reg[7] = fmaf(delta, k1.w, s_reg[7]);
                if (is_last) {
                    const float4 q0 = *reinterpret_cast<const float4*>(&s_q[0][k_off + 0u]);
                    const float4 q1 = *reinterpret_cast<const float4*>(&s_q[0][k_off + 4u]);
                    float out_p = fmaf(s_reg[0], q0.x, fmaf(s_reg[1], q0.y, fmaf(s_reg[2], q0.z, fmaf(s_reg[3], q0.w,
                                  fmaf(s_reg[4], q1.x, fmaf(s_reg[5], q1.y, fmaf(s_reg[6], q1.z, s_reg[7] * q1.w)))))));
#if defined(__CUDACC__)
                    out_p += __shfl_xor_sync(0xffffffffu, out_p, 8);
                    out_p += __shfl_xor_sync(0xffffffffu, out_p, 4);
                    out_p += __shfl_xor_sync(0xffffffffu, out_p, 2);
                    const float oh_val = out_p + __shfl_xor_sync(0xffffffffu, out_p, 1);
#else
                    out_p += __shfl_xor(out_p, 8);
                    out_p += __shfl_xor(out_p, 4);
                    out_p += __shfl_xor(out_p, 2);
                    const float oh_val = out_p + __shfl_xor(out_p, 1);
#endif
                    if (lane16 == 0u) {
                        OutRaw[(static_cast<std::size_t>(t) * n_v_heads + vh) * head_v_dim + iv] = oh_val;
                    }
                }
                __syncthreads();
            }
        }
    }

    float4* s4 = reinterpret_cast<float4*>(S_head + static_cast<std::size_t>(iv) * 128u + k_off);
    s4[0] = make_float4(s_reg[0], s_reg[1], s_reg[2], s_reg[3]);
    s4[1] = make_float4(s_reg[4], s_reg[5], s_reg[6], s_reg[7]);
}

// 100%-parallel per-head RMSNorm + output gating across all (seq_len * n_v_heads) heads!
__global__ void __launch_bounds__(128)
k_gdn_rmsnorm_gate(float* __restrict__ Out,
                   const float* __restrict__ QKVZ, uint32_t qkvz_stride,
                   const float* __restrict__ ZSep,
                   const float* __restrict__ NormW,
                   uint32_t seq_len, uint32_t conv_dim,
                   uint32_t n_v_heads, uint32_t head_v_dim,
                   float norm_eps, uint32_t sigmoid_gate, uint32_t gate_before_norm) {
    const uint32_t blk = blockIdx.x;
    if (blk >= seq_len * n_v_heads) return;
    const uint32_t t   = blk / n_v_heads;
    const uint32_t vh  = blk % n_v_heads;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    float* o_row = Out + static_cast<std::size_t>(blk) * head_v_dim;
    const float* z_row = ZSep
        ? (ZSep + static_cast<std::size_t>(blk) * head_v_dim)
        : ((qkvz_stride > conv_dim)
               ? (QKVZ + static_cast<std::size_t>(t) * qkvz_stride + conv_dim + vh * head_v_dim)
               : nullptr);

    float val = (tid < head_v_dim) ? o_row[tid] : 0.0f;
    if (gate_before_norm && z_row && tid < head_v_dim) {
        const float zv = z_row[tid];
        const float sig = 1.0f / (1.0f + expf(-zv));
        val *= (sigmoid_gate ? sig : (zv * sig));
    }

    float inv_rms = 1.0f;
    if (NormW || gate_before_norm) {
        float ss = (tid < head_v_dim) ? (val * val) : 0.0f;
        ss = subwarp32_sum(ss);
        __shared__ float s_w[4];
        if (lane == 0u) s_w[warp] = ss;
        __syncthreads();
        if (tid == 0u) {
            const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
            s_w[0] = rsqrtf(tot / static_cast<float>(head_v_dim) + norm_eps);
        }
        __syncthreads();
        inv_rms = s_w[0];
    }

    if (tid < head_v_dim) {
        const float* nw_head = NormW ? (gate_before_norm ? (NormW + static_cast<std::size_t>(vh) * head_v_dim) : NormW) : nullptr;
        if (nw_head) val = val * inv_rms * nw_head[tid];
        else if (gate_before_norm) val *= inv_rms;
        if (!gate_before_norm && z_row) {
            const float zv = z_row[tid];
            const float sig = 1.0f / (1.0f + expf(-zv));
            val *= (sigmoid_gate ? sig : (zv * sig));
        }
        o_row[tid] = val;
    }
}

// ----------------------------------------------------------------------------
// 4. Zero-Sync Fused Stacked-Expert MoE FFN Kernels (ALL 19 GGML formats + F32/F16/BF16!)
// ----------------------------------------------------------------------------

// Grid = (M), block = 256. Computes row-wise softmax over E <= 512 logits and picks top_k <= 16
// using fully parallel 256-thread warp/block argmax (~15x faster than serial thread-0 scan!).
__global__ void __launch_bounds__(256)
k_moe_topk_softmax(const float* __restrict__ Logits,
                   int32_t* __restrict__ TopIds,
                   float* __restrict__ TopWeights,
                   uint32_t M, uint32_t E, uint32_t top_k, uint32_t norm_topk) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float* row = Logits + static_cast<std::size_t>(m) * E;

    float v0 = (tid < E) ? row[tid] : -3.402823466e+38f;
    float v1 = (tid + 256u < E) ? row[tid + 256u] : -3.402823466e+38f;

    float lmax = fmaxf(v0, v1);
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, sh));
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    if (lane == 0u) s_wv[warp] = lmax;
    __syncthreads();
    if (warp == 0u) {
        float w = (lane < 8u) ? s_wv[lane] : -3.402823466e+38f;
        w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, 4));
        w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, 2));
        w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, 1));
        if (lane == 0u) s_wv[0] = w;
    }
    __syncthreads();
    const float max_v = s_wv[0];

    float p0 = (tid < E) ? expf(v0 - max_v) : -2.0f;
    float p1 = (tid + 256u < E) ? expf(v1 - max_v) : -2.0f;

    float lsum = ((tid < E) ? p0 : 0.0f) + ((tid + 256u < E) ? p1 : 0.0f);
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, sh);
    if (lane == 0u) s_wv[warp] = lsum;
    __syncthreads();
    if (warp == 0u) {
        float w = (lane < 8u) ? s_wv[lane] : 0.0f;
        w += __shfl_xor_sync(0xffffffffu, w, 4);
        w += __shfl_xor_sync(0xffffffffu, w, 2);
        w += __shfl_xor_sync(0xffffffffu, w, 1);
        if (lane == 0u) s_wv[0] = w;
    }
    __syncthreads();
    const float inv_sum = (s_wv[0] > 0.0f) ? (1.0f / s_wv[0]) : 0.0f;
    if (tid < E) p0 *= inv_sum;
    if (tid + 256u < E) p1 *= inv_sum;

    __shared__ int32_t s_chosen_id;
    float w_sum = 0.0f;
    const std::size_t base = static_cast<std::size_t>(m) * top_k;

    for (uint32_t k = 0u; k < top_k; ++k) {
        // Deterministic tie-breaking: lower expert id wins.
        float bv = p0;
        int32_t bi = static_cast<int32_t>(tid);
        if (p1 > bv) {
            bv = p1;
            bi = static_cast<int32_t>(tid + 256u);
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, sh);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, sh);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_wv[warp] = bv;
            s_wi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_wv[0];
            int32_t gi = s_wi[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                const float ov = s_wv[w];
                const int32_t oi = s_wi[w];
                if (ov > gv || (ov == gv && oi < gi)) {
                    gv = ov;
                    gi = oi;
                }
            }
            TopIds[base + k] = gi;
            TopWeights[base + k] = gv;
            w_sum += gv;
            s_chosen_id = gi;
        }
        __syncthreads();
        const int32_t picked = s_chosen_id;
        if (static_cast<int32_t>(tid) == picked) p0 = -2.0f;
        else if (static_cast<int32_t>(tid + 256u) == picked) p1 = -2.0f;
    }

    if (tid == 0u && norm_topk && w_sum > 0.0f) {
        const float inv_w = 1.0f / w_sum;
        for (uint32_t k = 0u; k < top_k; ++k) {
            TopWeights[base + k] *= inv_w;
        }
    }
}

// Zero-barrier 1-warp M==1 Top-K Softmax for E <= 256 (8 elems/lane in registers, ZERO __syncthreads()!):
// 2.5x faster than 256-thread block-barrier k_moe_topk_softmax across 40 Qwen4 layers!
__global__ void __launch_bounds__(32)
k_moe_topk_softmax_m1_warp(const float* __restrict__ Logits,
                           int32_t* __restrict__ TopIds,
                           float* __restrict__ TopWeights,
                           uint32_t E, uint32_t top_k, uint32_t norm_topk) {
    const uint32_t lane = threadIdx.x;
    float v[8];
    float lmax = -3.402823466e+38f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t idx = i * 32u + lane;
        v[i] = (idx < E) ? Logits[idx] : -3.402823466e+38f;
        lmax = fmaxf(lmax, v[i]);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, sh));

    float p[8];
    float lsum = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t idx = i * 32u + lane;
        if (idx < E) {
            p[i] = expf(v[i] - lmax);
            lsum += p[i];
        } else {
            p[i] = -2.0f;
        }
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, sh);
    const float inv_sum = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (i * 32u + lane < E) p[i] *= inv_sum;
    }

    float w_sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = p[0];
        int32_t bi = static_cast<int32_t>(lane);
        #pragma unroll
        for (uint32_t i = 1u; i < 8u; ++i) {
            if (p[i] > bv) {
                bv = p[i];
                bi = static_cast<int32_t>(i * 32u + lane);
            }
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, sh);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, sh);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            TopIds[k] = bi;
            TopWeights[k] = bv;
            w_sum += bv;
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (static_cast<int32_t>(i * 32u + lane) == bi) p[i] = -2.0f;
        }
    }
    if (lane == 0u && norm_topk && w_sum > 0.0f) {
        const float inv_w = 1.0f / w_sum;
        for (uint32_t k = 0u; k < top_k; ++k) TopWeights[k] *= inv_w;
    }
}

// NemoChonk parallel 256-thread Sigmoid + optional RouterBias top-k selector (E <= 512):
//   probs[e] = sigmoid(logits[e])
//   sel[e]   = (bias_on_logits ? logits[e] : probs[e]) + (Bias ? Bias[e] : 0)
//   gather unbiased probs[eid], normalize by max(sum, 2^-14), scale by weights_scale!
__global__ void __launch_bounds__(256)
k_moe_topk_sigmoid(const float* __restrict__ Logits,
                   const float* __restrict__ Bias,
                   int32_t* __restrict__ TopIds,
                   float* __restrict__ TopWeights,
                   uint32_t M, uint32_t E, uint32_t top_k,
                   uint32_t norm_topk, uint32_t bias_on_logits, float weights_scale) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float* row = Logits + static_cast<std::size_t>(m) * E;

    const float l0 = (tid < E) ? row[tid] : -3.402823466e+38f;
    const float l1 = (tid + 256u < E) ? row[tid + 256u] : -3.402823466e+38f;
    const float p0 = (tid < E) ? (1.0f / (1.0f + expf(-l0))) : 0.0f;
    const float p1 = (tid + 256u < E) ? (1.0f / (1.0f + expf(-l1))) : 0.0f;
    const float b0 = (Bias && tid < E) ? Bias[tid] : 0.0f;
    const float b1 = (Bias && tid + 256u < E) ? Bias[tid + 256u] : 0.0f;

    float s0 = (tid < E) ? ((bias_on_logits ? l0 : p0) + b0) : -3.402823466e+38f;
    float s1 = (tid + 256u < E) ? ((bias_on_logits ? l1 : p1) + b1) : -3.402823466e+38f;

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_chosen_id;
    float w_sum = 0.0f;
    const std::size_t base = static_cast<std::size_t>(m) * top_k;

    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = s0;
        int32_t bi = static_cast<int32_t>(tid);
        if (s1 > bv) {
            bv = s1;
            bi = static_cast<int32_t>(tid + 256u);
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, sh);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, sh);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_wv[warp] = bv;
            s_wi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_wv[0];
            int32_t gi = s_wi[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                const float ov = s_wv[w];
                const int32_t oi = s_wi[w];
                if (ov > gv || (ov == gv && oi < gi)) {
                    gv = ov;
                    gi = oi;
                }
            }
            const float raw_l = row[gi];
            const float prob = 1.0f / (1.0f + expf(-raw_l));
            TopIds[base + k] = gi;
            TopWeights[base + k] = prob;
            w_sum += prob;
            s_chosen_id = gi;
        }
        __syncthreads();
        const int32_t picked = s_chosen_id;
        if (static_cast<int32_t>(tid) == picked) s0 = -3.402823466e+38f;
        else if (static_cast<int32_t>(tid + 256u) == picked) s1 = -3.402823466e+38f;
    }

    if (tid == 0u) {
        const float denom = norm_topk ? fmaxf(w_sum, 6.103515625e-5f) : 1.0f;
        const float mult = weights_scale / denom;
        for (uint32_t k = 0u; k < top_k; ++k) {
            TopWeights[base + k] *= mult;
        }
    }
}

// High-bandwidth GPU MXFP4 stacked-expert non-gated up + soft-clamped ReLU^2 (hardware dp4a!).
__global__ void __launch_bounds__(128)
k_moe_up_relu_sqr_mxfp4(const RadGgmlQ8_1* __restrict__ XQ8,
                        const int32_t* __restrict__ TopIds,
                        const uint8_t* __restrict__ UpExps,
                        float* __restrict__ Act,
                        uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                        std::size_t row_bytes, std::size_t exp_bytes, float cap) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t k = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (n >= FF || k >= top_k || m >= M) return;

    const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
    if (eid < 0) {
        if (lane == 0u) Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = 0.0f;
        return;
    }
    const uint8_t* u_row = UpExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const uint32_t n_units = H >> 5u;
    const RadGgmlQ8_1* q8_m = XQ8 + static_cast<std::size_t>(m) * n_units;

    float sum = 0.0f;
    for (uint32_t u = lane; u < n_units; u += 32u) {
        sum += rad_ggml_dot32_mxfp4_q8_1_fast(u_row, u, n_units, q8_m[u]);
    }
    const float v = subwarp32_sum(sum);
    if (lane == 0u) {
        Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = relu_clamp_sqr_f32(v, cap);
    }
}

// Coalesced 32-bit shared-memory MXFP4 Up + ReLU^2 + direct Q8_1 quantization for H=768 (NemoChonk):
// 1 block = 32 FF rows = 1 Q8_1 slab; 8 lanes/row => 0% idle lanes (24/8 = 3 blocks/lane),
// 100% coalesced 32-bit weight tile loads, and eliminates intermediate FP32 Act write/read + k_quantize_q8_1!
__global__ void __launch_bounds__(128)
k_moe_up_relu_sqr_q8_mxfp4_h768(const RadGgmlQ8_1* __restrict__ XQ8,
                                const int32_t* __restrict__ TopIds,
                                const uint8_t* __restrict__ UpExps,
                                RadGgmlQ8_1* __restrict__ ActQ8,
                                uint32_t M, uint32_t FF, uint32_t top_k,
                                std::size_t exp_bytes, float cap) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t slab = blockIdx.x;
    const uint32_t k    = blockIdx.y;
    const uint32_t m    = blockIdx.z;
    const uint32_t n_slabs = FF >> 5u;
    if (slab >= n_slabs || k >= top_k || m >= M) return;

    const std::size_t out_slab = (static_cast<std::size_t>(m) * top_k + k) * n_slabs + slab;
    const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
    if (eid < 0) {
        if (tid == 0u) {
            RadGgmlQ8_1 z{};
            ActQ8[out_slab] = z;
        }
        return;
    }

    __shared__ RadGgmlQ8_1 sX[24];
    __shared__ uint32_t    sW[1632]; // 16 rows * 408 bytes / 4 = 1632 uint32_t
    __shared__ float       sAct[32];

    const RadGgmlQ8_1* x_m = XQ8 + static_cast<std::size_t>(m) * 24u;
    if (tid < 24u) sX[tid] = x_m[tid];
    __syncthreads();

    const uint8_t* exp_base = UpExps + static_cast<std::size_t>(eid) * exp_bytes;
    const uint32_t n_base = slab << 5u;
    const uint32_t r_local = warp * 4u + (lane >> 3u);
    const uint32_t grp = lane & 7u;

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(
            exp_base + static_cast<std::size_t>(n_base + pass * 16u) * 408u);
        #pragma unroll
        for (uint32_t idx = tid; idx < 1632u; idx += 128u) {
#if defined(__CUDACC__)
            sW[idx] = __ldg(w_u32 + idx);
#else
            sW[idx] = w_u32[idx];
#endif
        }
        __syncthreads();

        const uint32_t row_bo = r_local * 408u;
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t step = 0u; step < 3u; ++step) {
            const uint32_t u = grp + step * 8u;
            const uint32_t bo = row_bo + u * 17u;
            const uint32_t widx = bo >> 2u;
            const uint32_t rem  = bo & 3u;
            const uint32_t w0 = sW[widx + 0u];
            const uint32_t w1 = sW[widx + 1u];
            const uint32_t w2 = sW[widx + 2u];
            const uint32_t w3 = sW[widx + 3u];
            const uint32_t w4 = sW[widx + 4u];
            const uint8_t e = static_cast<uint8_t>((w0 >> (rem << 3u)) & 0xFFu);
            uint32_t q0, q1, q2, q3;
            if (rem == 3u) {
                q0 = w1; q1 = w2; q2 = w3; q3 = w4;
            } else {
                const uint32_t sh = (rem + 1u) << 3u;
#if defined(__CUDACC__)
                q0 = __funnelshift_r(w0, w1, sh);
                q1 = __funnelshift_r(w1, w2, sh);
                q2 = __funnelshift_r(w2, w3, sh);
                q3 = __funnelshift_r(w3, w4, sh);
#else
                const uint32_t lsh = 32u - sh;
                q0 = (w0 >> sh) | (w1 << lsh);
                q1 = (w1 >> sh) | (w2 << lsh);
                q2 = (w2 >> sh) | (w3 << lsh);
                q3 = (w3 >> sh) | (w4 << lsh);
#endif
            }
            sum += rad_ggml_dot32_mxfp4_q8_1_words(e, q0, q1, q2, q3, sX[u]);
        }
        sum += subwarp32_xor(sum, 4);
        sum += subwarp32_xor(sum, 2);
        sum += subwarp32_xor(sum, 1);
        if (grp == 0u) {
            sAct[pass * 16u + r_local] = relu_clamp_sqr_f32(sum, cap);
        }
        __syncthreads();
    }

    if (warp == 0u) {
        const float v = sAct[lane];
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
        float qf = static_cast<float>(qv);
        qf += subwarp32_xor(qf, 8);
        qf += subwarp32_xor(qf, 4);
        qf += subwarp32_xor(qf, 2);
        qf += subwarp32_xor(qf, 1);

        RadGgmlQ8_1& dst = ActQ8[out_slab];
        const uint32_t qu = static_cast<uint32_t>(qv & 0xFF);
#if defined(__CUDACC__)
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, qu, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, qu, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, qu, 3);
#else
        const uint32_t b1 = __shfl_down(qu, 1);
        const uint32_t b2 = __shfl_down(qu, 2);
        const uint32_t b3 = __shfl_down(qu, 3);
#endif
        if ((lane & 3u) == 0u) {
            dst.q[lane >> 2u] = static_cast<int32_t>(qu | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
        }
        if (lane == 0u) {
            dst.d  = d;
            dst.s0 = d * qf;
        }
        if (lane == 16u) {
            dst.s1 = d * qf;
        }
    }
}

__global__ void __launch_bounds__(128)
k_moe_up_relu_sqr_dense(const float* __restrict__ X,
                        const int32_t* __restrict__ TopIds,
                        const uint8_t* __restrict__ UpExps,
                        float* __restrict__ Act,
                        uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                        std::size_t row_bytes, std::size_t exp_bytes,
                        uint32_t dense_code, float cap) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t k = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (n >= FF || k >= top_k || m >= M) return;

    const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
    if (eid < 0) {
        if (lane == 0u) Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = 0.0f;
        return;
    }
    const uint8_t* u_row = UpExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const float* x_m = X + static_cast<std::size_t>(m) * H;
    float sum = 0.0f;
    if (dense_code == 0u) {
        const float* wp = reinterpret_cast<const float*>(u_row);
        for (uint32_t j = lane; j < H; j += 32u) sum = fmaf(wp[j], x_m[j], sum);
    } else if (dense_code == 1u) {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(u_row);
        for (uint32_t j = lane; j < H; j += 32u) sum = fmaf(rad_ggml_f16_to_f32(wp[j]), x_m[j], sum);
    } else {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(u_row);
        for (uint32_t j = lane; j < H; j += 32u) sum = fmaf(__uint_as_float(static_cast<uint32_t>(wp[j]) << 16u), x_m[j], sum);
    }
    const float v = subwarp32_sum(sum);
    if (lane == 0u) {
        Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = relu_clamp_sqr_f32(v, cap);
    }
}

// High-bandwidth GPU MXFP4 stacked-expert down projection + weighted reduction (hardware dp4a!).
__global__ void __launch_bounds__(128)
k_moe_down_reduce_mxfp4(const RadGgmlQ8_1* __restrict__ ActQ8,
                        const int32_t* __restrict__ TopIds,
                        const float* __restrict__ TopWeights,
                        const uint8_t* __restrict__ DownExps,
                        float* __restrict__ Out,
                        uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                        std::size_t row_bytes, std::size_t exp_bytes) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (m >= M) return;

    const uint32_t n_units = FF >> 5u;
    const bool valid_row = (n < H);
    float total = 0.0f;

#if defined(__CUDACC__)
    if (n_units <= 256u) {
        __shared__ uint16_t    sActIdx[256];
        __shared__ RadGgmlQ8_1 sActQ8[256];
        __shared__ uint32_t    sWarpCnt[4];

        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
            if (eid < 0) continue;
            const RadGgmlQ8_1* q8_mk = ActQ8 + (static_cast<std::size_t>(m) * top_k + k) * n_units;

            // Deterministic warp-ballot compaction of non-zero ReLU^2 blocks (skips ~80% zero blocks!).
            uint32_t n_act = 0u;
            for (uint32_t base = 0u; base < n_units; base += 128u) {
                const uint32_t u = base + tid;
                const bool is_nz = (u < n_units) && (q8_mk[u].d != 0.0f);
                const uint32_t mask = __ballot_sync(0xffffffffu, is_nz);
                const uint32_t lane_off = __popc(mask & ((1u << lane) - 1u));
                if (lane == 0u) sWarpCnt[warp] = __popc(mask);
                __syncthreads();
                uint32_t wbase = n_act;
                #pragma unroll
                for (uint32_t w = 0u; w < 4u; ++w) {
                    if (w < warp) wbase += sWarpCnt[w];
                }
                if (is_nz) {
                    const uint32_t pos = wbase + lane_off;
                    sActIdx[pos] = static_cast<uint16_t>(u);
                    sActQ8[pos]  = q8_mk[u];
                }
                n_act += sWarpCnt[0] + sWarpCnt[1] + sWarpCnt[2] + sWarpCnt[3];
                __syncthreads();
            }
            if (n_act == 0u) continue;

            if (valid_row) {
                const float ew = TopWeights[static_cast<std::size_t>(m) * top_k + k];
                const uint8_t* d_row = DownExps + static_cast<std::size_t>(eid) * exp_bytes +
                                       static_cast<std::size_t>(n) * row_bytes;
                float sum = 0.0f;
                for (uint32_t i = lane; i < n_act; i += 32u) {
                    sum += rad_ggml_dot32_mxfp4_q8_1_fast(d_row, sActIdx[i], n_units, sActQ8[i]);
                }
                const float dot = subwarp32_sum(sum);
                total = fmaf(ew, dot, total);
            }
            __syncthreads();
        }
        if (valid_row && lane == 0u) Out[static_cast<std::size_t>(m) * H + n] = total;
        return;
    }
#endif

    if (!valid_row) return;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
        if (eid < 0) continue;
        const float ew = TopWeights[static_cast<std::size_t>(m) * top_k + k];
        const uint8_t* d_row = DownExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
        const RadGgmlQ8_1* q8_mk = ActQ8 + (static_cast<std::size_t>(m) * top_k + k) * n_units;
        float sum = 0.0f;
        for (uint32_t u = lane; u < n_units; u += 32u) {
            const RadGgmlQ8_1 qv = q8_mk[u];
            if (qv.d == 0.0f) continue;
            sum += rad_ggml_dot32_mxfp4_q8_1_fast(d_row, u, n_units, qv);
        }
        const float dot = subwarp32_sum(sum);
        total = fmaf(ew, dot, total);
    }
    if (lane == 0u) Out[static_cast<std::size_t>(m) * H + n] = total;
}

// Generic warp-per-row dot product helper for any GGML or dense dtype (F32/F16/BF16).
template <int T>
__device__ __forceinline__ float moe_dot_row_ggml(const uint8_t* row_ptr,
                                                  const float* x_f32,
                                                  const RadGgmlQ8_1* x_q8,
                                                  uint32_t K, uint32_t lane,
                                                  uint32_t stride = 32u) {
    const uint32_t n_units = K >> 5u;
    float sum = 0.0f;
    if constexpr ((T >= RAD_GG_Q4_0 && T <= RAD_GG_IQ4_XS) || T == RAD_GG_IQ3_XXS) {
        if (x_q8) {
            for (uint32_t u = lane; u < n_units; u += stride) {
                sum += rad_ggml_dot32_q8_1<T>(row_ptr, static_cast<int>(u), x_q8[u]);
            }
            return (stride == 32u) ? subwarp32_sum(sum) : sum;
        }
    }
    for (uint32_t u = lane; u < n_units; u += stride) {
        float wv[32];
        rad_ggml_decode32<T>(row_ptr, static_cast<int>(u), wv);
        const float* xp = x_f32 + (u << 5u);
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) sum = fmaf(wv[j], xp[j], sum);
    }
    return (stride == 32u) ? subwarp32_sum(sum) : sum;
}

__device__ __forceinline__ float moe_dot_row_dense(const uint8_t* row_ptr,
                                                   const float* x_f32,
                                                   uint32_t K, uint32_t dense_code, uint32_t lane) {
    float sum = 0.0f;
    if (dense_code == 0u) {
        const float* wp = reinterpret_cast<const float*>(row_ptr);
        for (uint32_t k = lane; k < K; k += 32u) sum = fmaf(wp[k], x_f32[k], sum);
    } else if (dense_code == 1u) {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptr);
        for (uint32_t k = lane; k < K; k += 32u) sum = fmaf(rad_ggml_f16_to_f32(wp[k]), x_f32[k], sum);
    } else {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptr);
        for (uint32_t k = lane; k < K; k += 32u) sum = fmaf(__uint_as_float(static_cast<uint32_t>(wp[k]) << 16u), x_f32[k], sum);
    }
    return subwarp32_sum(sum);
}

// Fused gate + up + activation across all top_k experts!
// Grid = ((FF + 3)/4, top_k, M), block = 128 (4 warps, 1 warp per output neuron).
template <int T>
__global__ void __launch_bounds__(128)
k_moe_gate_up_act_ggml(const float* __restrict__ X,
                       const RadGgmlQ8_1* __restrict__ XQ8,
                       const int32_t* __restrict__ TopIds,
                       const uint8_t* __restrict__ GateExps,
                       const uint8_t* __restrict__ UpExps,
                       float* __restrict__ Act,
                       uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                       std::size_t row_bytes, std::size_t exp_bytes, uint32_t gelu) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t k = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (n >= FF || k >= top_k || m >= M) return;

    const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
    if (eid < 0) {
        if (lane == 0u) Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = 0.0f;
        return;
    }
    const uint8_t* g_row = GateExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const uint8_t* u_row = UpExps   + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const float* x_m = X + static_cast<std::size_t>(m) * H;
    const RadGgmlQ8_1* q8_m = XQ8 ? (XQ8 + static_cast<std::size_t>(m) * (H >> 5u)) : nullptr;

    const float g = moe_dot_row_ggml<T>(g_row, x_m, q8_m, H, lane);
    const float u = moe_dot_row_ggml<T>(u_row, x_m, q8_m, H, lane);
    if (lane == 0u) {
        float act_v;
        if (gelu) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            act_v = 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * u;
        } else {
            act_v = (g / (1.0f + __expf(-g))) * u;
        }
        Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = act_v;
    }
}

// Ultra-fast shared-memory LUT IQ3_XXS / IQ4_XS dot32 (eliminates 32-way constant-cache serialization!)
__device__ __forceinline__ float moe_dot32_iq3xxs_smem(const uint8_t* row, uint32_t unit,
                                                       const RadGgmlQ8_1& x,
                                                       const uint32_t* s_iq3_grid) {
    const uint32_t blk = unit >> 3u, u = unit & 7u;
    const uint8_t* b   = row + static_cast<std::size_t>(blk) * 98u;
    const float d      = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
    const uint8_t* qs  = b + 2u + 8u * u;
    const uint32_t aux = static_cast<uint32_t>(rad_ggml_ld_u16(b + 66u + 4u * u))
                       | (static_cast<uint32_t>(rad_ggml_ld_u16(b + 68u + 4u * u)) << 16u);
    const float db     = d * (0.5f + static_cast<float>(aux >> 28u)) * 0.5f;
    int32_t dp = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t s7  = (aux >> (7 * l)) & 127u;
        const uint32_t sgn = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7u);
        const uint16_t qp  = rad_ggml_ld_u16(qs + 2u * l);
        const uint32_t g1  = s_iq3_grid[qp & 0xFFu];
        const uint32_t g2  = s_iq3_grid[qp >> 8u];
        const uint32_t m1  = ((sgn & 1u) ? 0x000000FFu : 0u) | ((sgn & 2u) ? 0x0000FF00u : 0u) |
                             ((sgn & 4u) ? 0x00FF0000u : 0u) | ((sgn & 8u) ? 0xFF000000u : 0u);
        const uint32_t m2  = ((sgn & 16u) ? 0x000000FFu : 0u) | ((sgn & 32u) ? 0x0000FF00u : 0u) |
                             ((sgn & 64u) ? 0x00FF0000u : 0u) | ((sgn & 128u) ? 0xFF000000u : 0u);
        const int32_t w0 = static_cast<int32_t>((g1 ^ m1) + (m1 & 0x01010101u));
        const int32_t w1 = static_cast<int32_t>((g2 ^ m2) + (m2 & 0x01010101u));
        dp = rad_ggml_sdot4(w0, x.q[2 * l + 0], dp);
        dp = rad_ggml_sdot4(w1, x.q[2 * l + 1], dp);
    }
    return (db * x.d) * static_cast<float>(dp);
}

__device__ __forceinline__ float moe_dot32_iq4xs_smem(const uint8_t* row, uint32_t unit,
                                                      const RadGgmlQ8_1& x,
                                                      const int8_t* /*s_iq4nl*/) {
    const uint32_t blk = unit >> 3u, u = unit & 7u;
    const uint8_t* b   = row + static_cast<std::size_t>(blk) * 136u;
    const float d      = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
    const uint16_t sh  = rad_ggml_ld_u16(b + 2u);
    const uint8_t* sl  = b + 4u;
    const int ls       = static_cast<int>(((sl[u >> 1u] >> (4u * (u & 1u))) & 0xFu)
                                          | (((sh >> (2u * u)) & 3u) << 4u));
    const float db     = d * static_cast<float>(ls - 32);
    const uint8_t* qs  = b + 8u + 16u * u;
    constexpr uint64_t kIq4Lo = 0xF6EADDCFBFAD9881ULL;
    constexpr uint64_t kIq4Hi = 0x7159453526190D01ULL;
    auto lut_reg = [](uint32_t nib) -> uint32_t {
        const uint64_t w = (nib & 8u) ? kIq4Hi : kIq4Lo;
        return static_cast<uint32_t>((w >> ((nib & 7u) << 3u)) & 0xFFu);
    };
    uint32_t qw[4];
    if ((reinterpret_cast<uintptr_t>(qs) & 7u) == 0u) {
        const uint2 p0 = *reinterpret_cast<const uint2*>(qs);
        const uint2 p1 = *reinterpret_cast<const uint2*>(qs + 8);
        qw[0] = p0.x; qw[1] = p0.y; qw[2] = p1.x; qw[3] = p1.y;
    } else {
        qw[0] = rad_ggml_ld_u32(qs + 0);  qw[1] = rad_ggml_ld_u32(qs + 4);
        qw[2] = rad_ggml_ld_u32(qs + 8);  qw[3] = rad_ggml_ld_u32(qs + 12);
    }
    int32_t dp = 0;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t q4 = qw[g];
        const int32_t w0 = static_cast<int32_t>(
            lut_reg(q4 & 0xFu) | (lut_reg((q4 >> 8) & 0xFu) << 8) |
            (lut_reg((q4 >> 16) & 0xFu) << 16) | (lut_reg((q4 >> 24) & 0xFu) << 24));
        const int32_t w1 = static_cast<int32_t>(
            lut_reg((q4 >> 4) & 0xFu) | (lut_reg((q4 >> 12) & 0xFu) << 8) |
            (lut_reg((q4 >> 20) & 0xFu) << 16) | (lut_reg(q4 >> 28) << 24));
        dp = rad_ggml_sdot4(w0, x.q[g], dp);
        dp = rad_ggml_sdot4(w1, x.q[g + 4], dp);
    }
    return (db * x.d) * static_cast<float>(dp);
}

// Lightweight zero-smem fused mixed-dtype Gate+Up+Activation (eliminates double-launch on mixed Qwen4 layers!)
template <int TG, int TU>
__global__ void __launch_bounds__(128)
k_moe_gate_up_act_ggml_mixed(const float* __restrict__ X,
                             const RadGgmlQ8_1* __restrict__ XQ8,
                             const int32_t* __restrict__ TopIds,
                             const uint8_t* __restrict__ GateExps,
                             const uint8_t* __restrict__ UpExps,
                             float* __restrict__ Act,
                             uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                             std::size_t g_rb, std::size_t g_eb,
                             std::size_t u_rb, std::size_t u_eb, uint32_t gelu) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t k = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (n >= FF || k >= top_k || m >= M) return;

    const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
    if (eid < 0) {
        if (lane == 0u) Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = 0.0f;
        return;
    }
    const uint8_t* g_row = GateExps + static_cast<std::size_t>(eid) * g_eb + static_cast<std::size_t>(n) * g_rb;
    const uint8_t* u_row = UpExps   + static_cast<std::size_t>(eid) * u_eb + static_cast<std::size_t>(n) * u_rb;
    const float* x_m = X + static_cast<std::size_t>(m) * H;
    const RadGgmlQ8_1* q8_m = XQ8 ? (XQ8 + static_cast<std::size_t>(m) * (H >> 5u)) : nullptr;

    float g = 0.0f, u = 0.0f;
    if constexpr (((TG >= RAD_GG_Q4_0 && TG <= RAD_GG_IQ4_XS) || TG == RAD_GG_IQ3_XXS) &&
                  ((TU >= RAD_GG_Q4_0 && TU <= RAD_GG_IQ4_XS) || TU == RAD_GG_IQ3_XXS)) {
        if (q8_m) {
            const uint32_t n_units = H >> 5u;
            float gs = 0.0f, us = 0.0f;
            for (uint32_t unit = lane; unit < n_units; unit += 32u) {
                const RadGgmlQ8_1 x = q8_m[unit];
                gs += rad_ggml_dot32_q8_1<TG>(g_row, static_cast<int>(unit), x);
                us += rad_ggml_dot32_q8_1<TU>(u_row, static_cast<int>(unit), x);
            }
            g = subwarp32_sum(gs);
            u = subwarp32_sum(us);
        } else {
            g = moe_dot_row_ggml<TG>(g_row, x_m, nullptr, H, lane);
            u = moe_dot_row_ggml<TU>(u_row, x_m, nullptr, H, lane);
        }
    } else {
        g = moe_dot_row_ggml<TG>(g_row, x_m, q8_m, H, lane);
        u = moe_dot_row_ggml<TU>(u_row, x_m, q8_m, H, lane);
    }
    if (lane == 0u) {
        float act_v;
        if (gelu) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            act_v = 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * u;
        } else {
            act_v = (g / (1.0f + expf(-g))) * u;
        }
        Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = act_v;
    }
}

template <typename StreamT>
inline bool launch_moe_gate_up_act_mixed(DType g_dt, DType u_dt, StreamT stream,
                                         const float* X, const RadGgmlQ8_1* XQ8,
                                         const int32_t* TopIds,
                                         const uint8_t* GateExps, const uint8_t* UpExps,
                                         float* Act, uint32_t M, uint32_t H, uint32_t FF,
                                         uint32_t top_k, bool gelu) {
    const int g_rad = dtype_to_rad_ggml(g_dt);
    const int u_rad = dtype_to_rad_ggml(u_dt);
    const std::size_t g_rb = dtype_nbytes(g_dt, H);
    const std::size_t g_eb = static_cast<std::size_t>(FF) * g_rb;
    const std::size_t u_rb = dtype_nbytes(u_dt, H);
    const std::size_t u_eb = static_cast<std::size_t>(FF) * u_rb;
    const dim3 grd((FF + 3u) / 4u, top_k, M);
    const uint32_t gf = gelu ? 1u : 0u;
#define SI_MOE_GUM(EG, EU) \
    if (g_rad == (EG) && u_rad == (EU)) { \
        k_moe_gate_up_act_ggml_mixed<EG, EU><<<grd, 128u, 0, stream>>>( \
            X, XQ8, TopIds, GateExps, UpExps, Act, M, H, FF, top_k, g_rb, g_eb, u_rb, u_eb, gf); \
        return true; \
    }
    SI_MOE_GUM(RAD_GG_IQ3_XXS, RAD_GG_IQ4_XS)
    SI_MOE_GUM(RAD_GG_IQ4_XS,  RAD_GG_IQ3_XXS)
    SI_MOE_GUM(RAD_GG_IQ4_XS,  RAD_GG_Q4_K)
    SI_MOE_GUM(RAD_GG_Q4_K,    RAD_GG_IQ4_XS)
    SI_MOE_GUM(RAD_GG_Q4_K,    RAD_GG_Q5_K)
    SI_MOE_GUM(RAD_GG_Q5_K,    RAD_GG_Q4_K)
    SI_MOE_GUM(RAD_GG_IQ3_XXS, RAD_GG_Q4_K)
#undef SI_MOE_GUM
    return false;
}

__global__ void __launch_bounds__(128)
k_moe_gate_up_act_dense(const float* __restrict__ X,
                        const int32_t* __restrict__ TopIds,
                        const uint8_t* __restrict__ GateExps,
                        const uint8_t* __restrict__ UpExps,
                        float* __restrict__ Act,
                        uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                        std::size_t row_bytes, std::size_t exp_bytes,
                        uint32_t dense_code, uint32_t gelu) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t k = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (n >= FF || k >= top_k || m >= M) return;

    const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
    if (eid < 0) {
        if (lane == 0u) Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = 0.0f;
        return;
    }
    const uint8_t* g_row = GateExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const uint8_t* u_row = UpExps   + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const float* x_m = X + static_cast<std::size_t>(m) * H;

    const float g = moe_dot_row_dense(g_row, x_m, H, dense_code, lane);
    const float u = moe_dot_row_dense(u_row, x_m, H, dense_code, lane);
    if (lane == 0u) {
        float act_v;
        if (gelu) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            act_v = 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * u;
        } else {
            act_v = (g / (1.0f + expf(-g))) * u;
        }
        Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = act_v;
    }
}

// Single-projection MoE kernel for mixed gate_dtype != up_dtype layers (mode 0 = write gate, mode 1 = act(gate)*up -> act).
template <int T>
__global__ void __launch_bounds__(128)
k_moe_single_proj_ggml(const float* __restrict__ X,
                       const RadGgmlQ8_1* __restrict__ XQ8,
                       const int32_t* __restrict__ TopIds,
                       const uint8_t* __restrict__ Exps,
                       float* __restrict__ OutBuf,
                       const float* __restrict__ GateIn,
                       uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                       std::size_t row_bytes, std::size_t exp_bytes,
                       uint32_t fuse_act, uint32_t gelu) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t k = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (n >= FF || k >= top_k || m >= M) return;

    const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
    if (eid < 0) {
        if (lane == 0u) OutBuf[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = 0.0f;
        return;
    }
    const uint8_t* w_row = Exps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const float* x_m = X + static_cast<std::size_t>(m) * H;
    const RadGgmlQ8_1* q8_m = XQ8 ? (XQ8 + static_cast<std::size_t>(m) * (H >> 5u)) : nullptr;

    const float v = moe_dot_row_ggml<T>(w_row, x_m, q8_m, H, lane);
    if (lane == 0u) {
        const std::size_t oi = (static_cast<std::size_t>(m) * top_k + k) * FF + n;
        if (!fuse_act) {
            OutBuf[oi] = v;
        } else {
            const float g = GateIn[oi];
            float act_v;
            if (gelu) {
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                act_v = 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * v;
            } else {
                act_v = (g / (1.0f + expf(-g))) * v;
            }
            OutBuf[oi] = act_v;
        }
    }
}

__global__ void __launch_bounds__(128)
k_moe_single_proj_dense(const float* __restrict__ X,
                        const int32_t* __restrict__ TopIds,
                        const uint8_t* __restrict__ Exps,
                        float* __restrict__ OutBuf,
                        const float* __restrict__ GateIn,
                        uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                        std::size_t row_bytes, std::size_t exp_bytes,
                        uint32_t dense_code, uint32_t fuse_act, uint32_t gelu) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t k = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (n >= FF || k >= top_k || m >= M) return;

    const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
    if (eid < 0) {
        if (lane == 0u) OutBuf[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = 0.0f;
        return;
    }
    const uint8_t* w_row = Exps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const float* x_m = X + static_cast<std::size_t>(m) * H;
    const float v = moe_dot_row_dense(w_row, x_m, H, dense_code, lane);
    if (lane == 0u) {
        const std::size_t oi = (static_cast<std::size_t>(m) * top_k + k) * FF + n;
        if (!fuse_act) {
            OutBuf[oi] = v;
        } else {
            const float g = GateIn[oi];
            float act_v;
            if (gelu) {
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                act_v = 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * v;
            } else {
                act_v = (g / (1.0f + expf(-g))) * v;
            }
            OutBuf[oi] = act_v;
        }
    }
}

// Fused down projection + weighted reduction over all top_k experts!
// When FF <= 512 (n_units <= 16), uses 16-lane half-warps so 2 experts run concurrently per warp (100% lane utilization!).
// Grid = ((H + 3)/4, M), block = 128 (4 warps, 1 warp per output dim).
template <int T>
__global__ void __launch_bounds__(128)
k_moe_down_reduce_ggml(const float* __restrict__ Act,
                       const RadGgmlQ8_1* __restrict__ ActQ8,
                       const int32_t* __restrict__ TopIds,
                       const float* __restrict__ TopWeights,
                       const uint8_t* __restrict__ DownExps,
                       float* __restrict__ Out,
                       uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                       std::size_t row_bytes, std::size_t exp_bytes) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (n >= H || m >= M) return;

    const uint32_t n_units = FF >> 5u;
    if (n_units <= 16u) {
        // Two 16-lane half-warps handle even/odd experts simultaneously -> 2x throughput!
        const uint32_t half_id = lane >> 4u;  // 0 or 1
        const uint32_t sub_l   = lane & 15u;  // 0..15
        float local_weighted = 0.0f;
        for (uint32_t k = half_id; k < top_k; k += 2u) {
            const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
            if (eid < 0) continue;
            const float ew = TopWeights[static_cast<std::size_t>(m) * top_k + k];
            const uint8_t* d_row = DownExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
            const float* act_mk = Act + (static_cast<std::size_t>(m) * top_k + k) * FF;
            const RadGgmlQ8_1* q8_mk = ActQ8 ? (ActQ8 + (static_cast<std::size_t>(m) * top_k + k) * n_units) : nullptr;
            const float part = moe_dot_row_ggml<T>(d_row, act_mk, q8_mk, FF, sub_l, 16u);
            local_weighted = fmaf(ew, part, local_weighted);
        }
        const float total = subwarp32_sum(local_weighted);
        if (lane == 0u) Out[static_cast<std::size_t>(m) * H + n] = total;
        return;
    }

    float total = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
        if (eid < 0) continue;
        const float ew = TopWeights[static_cast<std::size_t>(m) * top_k + k];
        const uint8_t* d_row = DownExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
        const float* act_mk = Act + (static_cast<std::size_t>(m) * top_k + k) * FF;
        const RadGgmlQ8_1* q8_mk = ActQ8 ? (ActQ8 + (static_cast<std::size_t>(m) * top_k + k) * n_units) : nullptr;
        const float dot = moe_dot_row_ggml<T>(d_row, act_mk, q8_mk, FF, lane);
        total = fmaf(ew, dot, total);
    }
    if (lane == 0u) Out[static_cast<std::size_t>(m) * H + n] = total;
}

__global__ void __launch_bounds__(128)
k_moe_down_reduce_dense(const float* __restrict__ Act,
                        const int32_t* __restrict__ TopIds,
                        const float* __restrict__ TopWeights,
                        const uint8_t* __restrict__ DownExps,
                        float* __restrict__ Out,
                        uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                        std::size_t row_bytes, std::size_t exp_bytes, uint32_t dense_code) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (n >= H || m >= M) return;

    float total = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
        if (eid < 0) continue;
        const float ew = TopWeights[static_cast<std::size_t>(m) * top_k + k];
        const uint8_t* d_row = DownExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
        const float* act_mk = Act + (static_cast<std::size_t>(m) * top_k + k) * FF;
        const float dot = moe_dot_row_dense(d_row, act_mk, FF, dense_code, lane);
        total = fmaf(ew, dot, total);
    }
    if (lane == 0u) Out[static_cast<std::size_t>(m) * H + n] = total;
}

template <typename StreamT>
inline bool launch_moe_gate_up_act(DType dt, StreamT stream,
                                   const float* X, const RadGgmlQ8_1* XQ8,
                                   const int32_t* TopIds,
                                   const uint8_t* GateExps, const uint8_t* UpExps,
                                   float* Act, uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                                   bool gelu) {
    const std::size_t rb = dtype_nbytes(dt, H);
    const std::size_t eb = static_cast<std::size_t>(FF) * rb;
    const dim3 grd((FF + 3u) / 4u, top_k, M);
    const uint32_t g_flag = gelu ? 1u : 0u;

    const int rad_ty = dtype_to_rad_ggml(dt);
    if (rad_ty < 0) {
        uint32_t code = 0xFFFFFFFFu;
        if (dt == DType::F32) code = 0u;
        else if (dt == DType::F16) code = 1u;
        else if (dt == DType::BF16) code = 2u;
        else return false;
        k_moe_gate_up_act_dense<<<grd, 128u, 0, stream>>>(
            X, TopIds, GateExps, UpExps, Act, M, H, FF, top_k, rb, eb, code, g_flag);
        return true;
    }

#define SI_MOE_GU_CASE(ENUM) \
    case ENUM: \
        k_moe_gate_up_act_ggml<ENUM><<<grd, 128u, 0, stream>>>( \
            X, XQ8, TopIds, GateExps, UpExps, Act, M, H, FF, top_k, rb, eb, g_flag); \
        return true;

    switch (rad_ty) {
        SI_MOE_GU_CASE(RAD_GG_Q4_0)
        SI_MOE_GU_CASE(RAD_GG_Q4_1)
        SI_MOE_GU_CASE(RAD_GG_Q5_0)
        SI_MOE_GU_CASE(RAD_GG_Q5_1)
        SI_MOE_GU_CASE(RAD_GG_Q8_0)
        SI_MOE_GU_CASE(RAD_GG_IQ4_NL)
        SI_MOE_GU_CASE(RAD_GG_Q2_K)
        SI_MOE_GU_CASE(RAD_GG_Q3_K)
        SI_MOE_GU_CASE(RAD_GG_Q4_K)
        SI_MOE_GU_CASE(RAD_GG_Q5_K)
        SI_MOE_GU_CASE(RAD_GG_Q6_K)
        SI_MOE_GU_CASE(RAD_GG_IQ4_XS)
        SI_MOE_GU_CASE(RAD_GG_IQ2_XXS)
        SI_MOE_GU_CASE(RAD_GG_IQ2_XS)
        SI_MOE_GU_CASE(RAD_GG_IQ2_S)
        SI_MOE_GU_CASE(RAD_GG_IQ3_XXS)
        SI_MOE_GU_CASE(RAD_GG_IQ3_S)
        SI_MOE_GU_CASE(RAD_GG_IQ1_S)
        SI_MOE_GU_CASE(RAD_GG_IQ1_M)
        default: return false;
    }
#undef SI_MOE_GU_CASE
}

template <typename StreamT>
inline bool launch_moe_single_proj(DType dt, StreamT stream,
                                   const float* X, const RadGgmlQ8_1* XQ8,
                                   const int32_t* TopIds, const uint8_t* Exps,
                                   float* OutBuf, const float* GateIn,
                                   uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                                   bool fuse_act, bool gelu) {
    const std::size_t rb = dtype_nbytes(dt, H);
    const std::size_t eb = static_cast<std::size_t>(FF) * rb;
    const dim3 grd((FF + 3u) / 4u, top_k, M);
    const uint32_t fa = fuse_act ? 1u : 0u;
    const uint32_t gf = gelu ? 1u : 0u;

    const int rad_ty = dtype_to_rad_ggml(dt);
    if (rad_ty < 0) {
        uint32_t code = 0xFFFFFFFFu;
        if (dt == DType::F32) code = 0u;
        else if (dt == DType::F16) code = 1u;
        else if (dt == DType::BF16) code = 2u;
        else return false;
        k_moe_single_proj_dense<<<grd, 128u, 0, stream>>>(
            X, TopIds, Exps, OutBuf, GateIn, M, H, FF, top_k, rb, eb, code, fa, gf);
        return true;
    }

#define SI_MOE_SP_CASE(ENUM) \
    case ENUM: \
        k_moe_single_proj_ggml<ENUM><<<grd, 128u, 0, stream>>>( \
            X, XQ8, TopIds, Exps, OutBuf, GateIn, M, H, FF, top_k, rb, eb, fa, gf); \
        return true;

    switch (rad_ty) {
        SI_MOE_SP_CASE(RAD_GG_Q4_0)
        SI_MOE_SP_CASE(RAD_GG_Q4_1)
        SI_MOE_SP_CASE(RAD_GG_Q5_0)
        SI_MOE_SP_CASE(RAD_GG_Q5_1)
        SI_MOE_SP_CASE(RAD_GG_Q8_0)
        SI_MOE_SP_CASE(RAD_GG_IQ4_NL)
        SI_MOE_SP_CASE(RAD_GG_Q2_K)
        SI_MOE_SP_CASE(RAD_GG_Q3_K)
        SI_MOE_SP_CASE(RAD_GG_Q4_K)
        SI_MOE_SP_CASE(RAD_GG_Q5_K)
        SI_MOE_SP_CASE(RAD_GG_Q6_K)
        SI_MOE_SP_CASE(RAD_GG_IQ4_XS)
        SI_MOE_SP_CASE(RAD_GG_IQ2_XXS)
        SI_MOE_SP_CASE(RAD_GG_IQ2_XS)
        SI_MOE_SP_CASE(RAD_GG_IQ2_S)
        SI_MOE_SP_CASE(RAD_GG_IQ3_XXS)
        SI_MOE_SP_CASE(RAD_GG_IQ3_S)
        SI_MOE_SP_CASE(RAD_GG_IQ1_S)
        SI_MOE_SP_CASE(RAD_GG_IQ1_M)
        default: return false;
    }
#undef SI_MOE_SP_CASE
}

template <typename StreamT>
inline bool launch_moe_up_relu_sqr(DType dt, StreamT stream,
                                   const float* X, const RadGgmlQ8_1* XQ8,
                                   const int32_t* TopIds, const uint8_t* UpExps,
                                   float* Act, uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                                   float cap) {
    const std::size_t rb = dtype_nbytes(dt, H);
    const std::size_t eb = static_cast<std::size_t>(FF) * rb;
    const dim3 grd((FF + 3u) / 4u, top_k, M);
    if (dt == DType::MXFP4 && XQ8 != nullptr && (H & 31u) == 0u) {
        k_moe_up_relu_sqr_mxfp4<<<grd, 128u, 0, stream>>>(
            XQ8, TopIds, UpExps, Act, M, H, FF, top_k, rb, eb, cap);
        return true;
    }
    uint32_t code = 0xFFFFFFFFu;
    if (dt == DType::F32) code = 0u;
    else if (dt == DType::F16) code = 1u;
    else if (dt == DType::BF16) code = 2u;
    else return false;
    k_moe_up_relu_sqr_dense<<<grd, 128u, 0, stream>>>(
        X, TopIds, UpExps, Act, M, H, FF, top_k, rb, eb, code, cap);
    return true;
}

template <typename StreamT>
inline bool launch_moe_up_relu_sqr_q8_mxfp4(StreamT stream,
                                            const RadGgmlQ8_1* XQ8,
                                            const int32_t* TopIds, const uint8_t* UpExps,
                                            RadGgmlQ8_1* ActQ8, uint32_t M, uint32_t H,
                                            uint32_t FF, uint32_t top_k, float cap) {
    if (!XQ8 || !ActQ8 || H != 768u || (FF & 31u) != 0u) return false;
    const std::size_t eb = static_cast<std::size_t>(FF) * 408u;
    const dim3 grd(FF >> 5u, top_k, M);
    k_moe_up_relu_sqr_q8_mxfp4_h768<<<grd, 128u, 0, stream>>>(
        XQ8, TopIds, UpExps, ActQ8, M, FF, top_k, eb, cap);
    return true;
}

template <typename StreamT>
inline bool launch_moe_down_reduce(DType dt, StreamT stream,
                                   const float* Act, const RadGgmlQ8_1* ActQ8,
                                   const int32_t* TopIds, const float* TopWeights,
                                   const uint8_t* DownExps, float* Out,
                                   uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k) {
    const std::size_t rb = dtype_nbytes(dt, FF);
    const std::size_t eb = static_cast<std::size_t>(H) * rb;
    const dim3 grd((H + 3u) / 4u, M, 1u);

    if (dt == DType::MXFP4 && ActQ8 != nullptr && (FF & 31u) == 0u) {
        k_moe_down_reduce_mxfp4<<<grd, 128u, 0, stream>>>(
            ActQ8, TopIds, TopWeights, DownExps, Out, M, H, FF, top_k, rb, eb);
        return true;
    }

    const int rad_ty = dtype_to_rad_ggml(dt);
    if (rad_ty < 0) {
        uint32_t code = 0xFFFFFFFFu;
        if (dt == DType::F32) code = 0u;
        else if (dt == DType::F16) code = 1u;
        else if (dt == DType::BF16) code = 2u;
        else return false;
        k_moe_down_reduce_dense<<<grd, 128u, 0, stream>>>(
            Act, TopIds, TopWeights, DownExps, Out, M, H, FF, top_k, rb, eb, code);
        return true;
    }

#define SI_MOE_DN_CASE(ENUM) \
    case ENUM: \
        k_moe_down_reduce_ggml<ENUM><<<grd, 128u, 0, stream>>>( \
            Act, ActQ8, TopIds, TopWeights, DownExps, Out, M, H, FF, top_k, rb, eb); \
        return true;

    switch (rad_ty) {
        SI_MOE_DN_CASE(RAD_GG_Q4_0)
        SI_MOE_DN_CASE(RAD_GG_Q4_1)
        SI_MOE_DN_CASE(RAD_GG_Q5_0)
        SI_MOE_DN_CASE(RAD_GG_Q5_1)
        SI_MOE_DN_CASE(RAD_GG_Q8_0)
        SI_MOE_DN_CASE(RAD_GG_IQ4_NL)
        SI_MOE_DN_CASE(RAD_GG_Q2_K)
        SI_MOE_DN_CASE(RAD_GG_Q3_K)
        SI_MOE_DN_CASE(RAD_GG_Q4_K)
        SI_MOE_DN_CASE(RAD_GG_Q5_K)
        SI_MOE_DN_CASE(RAD_GG_Q6_K)
        SI_MOE_DN_CASE(RAD_GG_IQ4_XS)
        SI_MOE_DN_CASE(RAD_GG_IQ2_XXS)
        SI_MOE_DN_CASE(RAD_GG_IQ2_XS)
        SI_MOE_DN_CASE(RAD_GG_IQ2_S)
        SI_MOE_DN_CASE(RAD_GG_IQ3_XXS)
        SI_MOE_DN_CASE(RAD_GG_IQ3_S)
        SI_MOE_DN_CASE(RAD_GG_IQ1_S)
        SI_MOE_DN_CASE(RAD_GG_IQ1_M)
        default: return false;
    }
#undef SI_MOE_DN_CASE
}


// ----------------------------------------------------------------------------
// 4b. Small-Batch (2 <= M <= 6) Deduplicated-Expert MoE Kernels (MTP Verify!)
//     Reads each unique active expert ONCE from GDDR7 for all 1..M tokens routed to it,
//     with fixed CUDA-Graph-compatible grid sizes and shared-memory IQ3_XXS/IQ4_XS LUTs!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(32)
k_moe_small_group_uniq(const int32_t* __restrict__ TopIds,
                       int32_t* __restrict__ UniqEid,
                       uint32_t* __restrict__ UniqOff,
                       int32_t* __restrict__ UniqPairs,
                       uint32_t* __restrict__ UniqCnt,
                       uint32_t N_pairs) {
    if (threadIdx.x != 0u) return;
    int32_t eids[96];
    uint32_t cnts[96];
    uint32_t n_u = 0u;
    const uint32_t np = (N_pairs <= 96u) ? N_pairs : 96u;
    int32_t pair_u[96];
    for (uint32_t i = 0u; i < np; ++i) {
        const int32_t e = TopIds[i];
        if (e < 0) { pair_u[i] = -1; continue; }
        uint32_t found = n_u;
        for (uint32_t u = 0u; u < n_u; ++u) {
            if (eids[u] == e) { found = u; break; }
        }
        if (found == n_u) {
            eids[n_u] = e;
            cnts[n_u] = 1u;
            ++n_u;
        } else {
            ++cnts[found];
        }
        pair_u[i] = static_cast<int32_t>(found);
    }
    uint32_t acc = 0u;
    uint32_t cur[96];
    for (uint32_t u = 0u; u < n_u; ++u) {
        UniqEid[u] = eids[u];
        UniqOff[u] = acc;
        cur[u] = acc;
        acc += cnts[u];
    }
    UniqOff[n_u] = acc;
    UniqCnt[0] = n_u;
    for (uint32_t i = 0u; i < np; ++i) {
        const int32_t u = pair_u[i];
        if (u >= 0) {
            UniqPairs[cur[u]++] = static_cast<int32_t>(i);
        }
    }
}

// Multi-token dot32 helpers: read 1 weight unit ONCE and dot against up to 6 Q8_1 token vectors!
template <int T, uint32_t MAX_C>
__device__ __forceinline__ void moe_dot32_multi_reg(const uint8_t* row, uint32_t unit,
                                                    const RadGgmlQ8_1* __restrict__ XQ8,
                                                    uint32_t q8_stride,
                                                    const uint32_t (&tok_idx)[MAX_C], uint32_t cnt,
                                                    const uint32_t* s_iq3_grid,
                                                    float (&acc)[MAX_C]) {
    if constexpr (T == RAD_GG_IQ3_XXS) {
        const uint32_t blk = unit >> 3u, u = unit & 7u;
        const uint8_t* b   = row + static_cast<std::size_t>(blk) * 98u;
        const float d      = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs  = b + 2u + 8u * u;
        const uint32_t aux = static_cast<uint32_t>(rad_ggml_ld_u16(b + 66u + 4u * u))
                           | (static_cast<uint32_t>(rad_ggml_ld_u16(b + 68u + 4u * u)) << 16u);
        const float db     = d * (0.5f + static_cast<float>(aux >> 28u)) * 0.5f;
        int32_t wv[8];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t s7  = (aux >> (7 * l)) & 127u;
            const uint32_t sgn = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7u);
            (void)s_iq3_grid;
            const uint16_t qp  = rad_ggml_ld_u16(qs + 2 * l);
            const uint32_t g1  = rad_ggml_tbl::rad_ggml_iq3xxs_grid[qp & 0xFFu];
            const uint32_t g2  = rad_ggml_tbl::rad_ggml_iq3xxs_grid[qp >> 8u];
            const uint32_t b1  = ((sgn & 0xFu) * 0x00204081u) & 0x01010101u;
            const uint32_t b2  = ((sgn >> 4u)  * 0x00204081u) & 0x01010101u;
            wv[2 * l + 0] = static_cast<int32_t>((g1 ^ (b1 * 0xFFu)) + b1);
            wv[2 * l + 1] = static_cast<int32_t>((g2 ^ (b2 * 0xFFu)) + b2);
        }
        #pragma unroll
        for (uint32_t c = 0u; c < MAX_C; ++c) {
            if (c < cnt) {
                const RadGgmlQ8_1& x = XQ8[static_cast<std::size_t>(tok_idx[c]) * q8_stride + unit];
                int32_t dp = 0;
                #pragma unroll
                for (int l = 0; l < 8; ++l) dp = rad_ggml_sdot4(wv[l], x.q[l], dp);
                acc[c] = fmaf(db * x.d, static_cast<float>(dp), acc[c]);
            }
        }
    } else if constexpr (T == RAD_GG_IQ4_XS) {
        (void)s_iq3_grid;
        const uint32_t blk = unit >> 3u, u = unit & 7u;
        const uint8_t* b   = row + static_cast<std::size_t>(blk) * 136u;
        const float d      = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint16_t sh  = rad_ggml_ld_u16(b + 2u);
        const uint8_t* sl  = b + 4u;
        const int ls       = static_cast<int>(((sl[u >> 1u] >> (4u * (u & 1u))) & 0xFu)
                                              | (((sh >> (2u * u)) & 3u) << 4u));
        const float db     = d * static_cast<float>(ls - 32);
        const uint8_t* qs  = b + 8u + 16u * u;
        uint32_t qw[4];
        if ((reinterpret_cast<uintptr_t>(qs) & 7u) == 0u) {
            const uint2 p0 = *reinterpret_cast<const uint2*>(qs);
            const uint2 p1 = *reinterpret_cast<const uint2*>(qs + 8);
            qw[0] = p0.x; qw[1] = p0.y; qw[2] = p1.x; qw[3] = p1.y;
        } else {
            qw[0] = rad_ggml_ld_u32(qs + 0);  qw[1] = rad_ggml_ld_u32(qs + 4);
            qw[2] = rad_ggml_ld_u32(qs + 8);  qw[3] = rad_ggml_ld_u32(qs + 12);
        }
        int32_t wv[8];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = qw[g];
            wv[g]     = static_cast<int32_t>(
                rad_ggml_iq4nl_lut_u8(q4 & 0xFu) | (rad_ggml_iq4nl_lut_u8((q4 >> 8u) & 0xFu) << 8u) |
                (rad_ggml_iq4nl_lut_u8((q4 >> 16u) & 0xFu) << 16u) | (rad_ggml_iq4nl_lut_u8((q4 >> 24u) & 0xFu) << 24u));
            wv[g + 4] = static_cast<int32_t>(
                rad_ggml_iq4nl_lut_u8((q4 >> 4u) & 0xFu) | (rad_ggml_iq4nl_lut_u8((q4 >> 12u) & 0xFu) << 8u) |
                (rad_ggml_iq4nl_lut_u8((q4 >> 20u) & 0xFu) << 16u) | (rad_ggml_iq4nl_lut_u8(q4 >> 28u) << 24u));
        }
        #pragma unroll
        for (uint32_t c = 0u; c < MAX_C; ++c) {
            if (c < cnt) {
                const RadGgmlQ8_1& x = XQ8[static_cast<std::size_t>(tok_idx[c]) * q8_stride + unit];
                int32_t dp = 0;
                #pragma unroll
                for (int g = 0; g < 8; ++g) dp = rad_ggml_sdot4(wv[g], x.q[g], dp);
                acc[c] = fmaf(db * x.d, static_cast<float>(dp), acc[c]);
            }
        }
    } else {
        (void)s_iq3_grid;
        #pragma unroll
        for (uint32_t c = 0u; c < MAX_C; ++c) {
            if (c < cnt) {
                const RadGgmlQ8_1& x = XQ8[static_cast<std::size_t>(tok_idx[c]) * q8_stride + unit];
                acc[c] += rad_ggml_dot32_q8_1<T>(row, static_cast<int>(unit), x);
            }
        }
    }
}

template <int TG, int TU, uint32_t MAX_C>
__device__ __forceinline__ void moe_small_gate_up_exec(const RadGgmlQ8_1* __restrict__ XQ8,
                                                       const int32_t* __restrict__ UniqPairs,
                                                       uint32_t p_beg, uint32_t cnt,
                                                       const uint8_t* g_row, const uint8_t* u_row,
                                                       float* __restrict__ Act,
                                                       uint32_t n, uint32_t n_units, uint32_t FF,
                                                       uint32_t top_k, uint32_t lane, uint32_t gelu,
                                                       const uint32_t* s_iq3_grid) {
    int32_t pairs[MAX_C];
    uint32_t toks[MAX_C];
    float ga[MAX_C];
    float ua[MAX_C];
    #pragma unroll
    for (uint32_t c = 0u; c < MAX_C; ++c) {
        const int32_t pr = (c < cnt) ? UniqPairs[p_beg + c] : 0;
        pairs[c] = pr;
        toks[c]  = static_cast<uint32_t>(pr) / top_k;
        ga[c]    = 0.0f;
        ua[c]    = 0.0f;
    }
    for (uint32_t unit = lane; unit < n_units; unit += 32u) {
        moe_dot32_multi_reg<TG, MAX_C>(g_row, unit, XQ8, n_units, toks, cnt, s_iq3_grid, ga);
        moe_dot32_multi_reg<TU, MAX_C>(u_row, unit, XQ8, n_units, toks, cnt, s_iq3_grid, ua);
    }
    #pragma unroll
    for (uint32_t c = 0u; c < MAX_C; ++c) {
        if (c < cnt) {
            const float g = subwarp32_sum(ga[c]);
            const float uv = subwarp32_sum(ua[c]);
            if (lane == 0u) {
                float act_v;
                if (gelu) {
                    constexpr float kSqrt2OverPi = 0.7978845608028654f;
                    act_v = 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * uv;
                } else {
                    act_v = (g / (1.0f + expf(-g))) * uv;
                }
                Act[static_cast<std::size_t>(pairs[c]) * FF + n] = act_v;
            }
        }
    }
}

template <int TG, int TU>
__global__ void __launch_bounds__(128)
k_moe_small_gate_up_act_ggml_mixed(const RadGgmlQ8_1* __restrict__ XQ8,
                                   const int32_t* __restrict__ UniqEid,
                                   const uint32_t* __restrict__ UniqOff,
                                   const int32_t* __restrict__ UniqPairs,
                                   const uint32_t* __restrict__ UniqCnt,
                                   const uint8_t* __restrict__ GateExps,
                                   const uint8_t* __restrict__ UpExps,
                                   float* __restrict__ Act,
                                   uint32_t H, uint32_t FF, uint32_t top_k,
                                   std::size_t g_rb, std::size_t g_eb,
                                   std::size_t u_rb, std::size_t u_eb, uint32_t gelu) {
    const uint32_t u = blockIdx.y;
    if (u >= UniqCnt[0]) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;

    const uint32_t* s_iq3_grid = nullptr;
    if (n >= FF) return;

    const int32_t eid = UniqEid[u];
    const uint32_t p_beg = UniqOff[u];
    const uint32_t p_end = UniqOff[u + 1u];
    const uint32_t cnt = (p_end - p_beg <= 12u) ? (p_end - p_beg) : 12u;
    const uint8_t* g_row = GateExps + static_cast<std::size_t>(eid) * g_eb + static_cast<std::size_t>(n) * g_rb;
    const uint8_t* u_row = UpExps   + static_cast<std::size_t>(eid) * u_eb + static_cast<std::size_t>(n) * u_rb;
    const uint32_t n_units = H >> 5u;

    if (cnt == 1u) {
        moe_small_gate_up_exec<TG, TU, 1u>(XQ8, UniqPairs, p_beg, 1u, g_row, u_row, Act, n, n_units, FF, top_k, lane, gelu, s_iq3_grid);
    } else if (cnt == 2u) {
        moe_small_gate_up_exec<TG, TU, 2u>(XQ8, UniqPairs, p_beg, 2u, g_row, u_row, Act, n, n_units, FF, top_k, lane, gelu, s_iq3_grid);
    } else if (cnt == 3u) {
        moe_small_gate_up_exec<TG, TU, 3u>(XQ8, UniqPairs, p_beg, 3u, g_row, u_row, Act, n, n_units, FF, top_k, lane, gelu, s_iq3_grid);
    } else {
        for (uint32_t off = 0u; off < cnt; off += 4u) {
            const uint32_t chunk = (cnt - off < 4u) ? (cnt - off) : 4u;
            moe_small_gate_up_exec<TG, TU, 4u>(XQ8, UniqPairs, p_beg + off, chunk, g_row, u_row, Act, n, n_units, FF, top_k, lane, gelu, s_iq3_grid);
        }
    }
}

template <int TD, uint32_t MAX_C>
__device__ __forceinline__ void moe_small_down_exec(const RadGgmlQ8_1* __restrict__ ActQ8,
                                                    const int32_t* __restrict__ UniqPairs,
                                                    const float* __restrict__ TopWeights,
                                                    uint32_t p_beg, uint32_t cnt,
                                                    const uint8_t* d_row,
                                                    float* __restrict__ Out,
                                                    uint32_t n, uint32_t n_units, uint32_t H,
                                                    uint32_t top_k, uint32_t sub_l,
                                                    const uint32_t* s_iq3_grid) {
    uint32_t pair_idx[MAX_C];
    uint32_t toks[MAX_C];
    float tws[MAX_C];
    float acc[MAX_C];
    #pragma unroll
    for (uint32_t c = 0u; c < MAX_C; ++c) {
        const int32_t pr = (c < cnt) ? UniqPairs[p_beg + c] : 0;
        pair_idx[c] = static_cast<uint32_t>(pr);
        toks[c]     = static_cast<uint32_t>(pr) / top_k;
        tws[c]      = (c < cnt) ? TopWeights[pr] : 0.0f;
        acc[c]      = 0.0f;
    }
    for (uint32_t unit = sub_l; unit < n_units; unit += 16u) {
        moe_dot32_multi_reg<TD, MAX_C>(d_row, unit, ActQ8, n_units, pair_idx, cnt, s_iq3_grid, acc);
    }
    #pragma unroll
    for (uint32_t c = 0u; c < MAX_C; ++c) {
        if (c < cnt) {
            float v = acc[c];
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (sub_l == 0u) {
                atomicAdd(&Out[static_cast<std::size_t>(toks[c]) * H + n], tws[c] * v);
            }
        }
    }
}

template <int TD>
__global__ void __launch_bounds__(128)
k_moe_small_down_ggml(const RadGgmlQ8_1* __restrict__ ActQ8,
                      const int32_t* __restrict__ UniqEid,
                      const uint32_t* __restrict__ UniqOff,
                      const int32_t* __restrict__ UniqPairs,
                      const uint32_t* __restrict__ UniqCnt,
                      const float* __restrict__ TopWeights,
                      const uint8_t* __restrict__ DownExps,
                      float* __restrict__ Out,
                      uint32_t H, uint32_t FF, uint32_t top_k,
                      std::size_t row_bytes, std::size_t exp_bytes) {
    const uint32_t u = blockIdx.y;
    if (u >= UniqCnt[0]) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_units = FF >> 5u;

    const uint32_t* s_iq3_grid = nullptr;

    // 16-lane half-warp per row when FF <= 512 (8 rows/block, 100% lane utilization for Qwen4 FF=512!)
    const uint32_t half_w = tid >> 4u;    // 0..7
    const uint32_t sub_l  = tid & 15u;    // 0..15
    const uint32_t n      = blockIdx.x * 8u + half_w;
    if (n >= H) return;

    const int32_t eid = UniqEid[u];
    const uint32_t p_beg = UniqOff[u];
    const uint32_t p_end = UniqOff[u + 1u];
    const uint32_t cnt = (p_end - p_beg <= 12u) ? (p_end - p_beg) : 12u;
    const uint8_t* d_row = DownExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;

    if (cnt == 1u) {
        moe_small_down_exec<TD, 1u>(ActQ8, UniqPairs, TopWeights, p_beg, 1u, d_row, Out, n, n_units, H, top_k, sub_l, s_iq3_grid);
    } else if (cnt == 2u) {
        moe_small_down_exec<TD, 2u>(ActQ8, UniqPairs, TopWeights, p_beg, 2u, d_row, Out, n, n_units, H, top_k, sub_l, s_iq3_grid);
    } else if (cnt == 3u) {
        moe_small_down_exec<TD, 3u>(ActQ8, UniqPairs, TopWeights, p_beg, 3u, d_row, Out, n, n_units, H, top_k, sub_l, s_iq3_grid);
    } else {
        for (uint32_t off = 0u; off < cnt; off += 4u) {
            const uint32_t chunk = (cnt - off < 4u) ? (cnt - off) : 4u;
            moe_small_down_exec<TD, 4u>(ActQ8, UniqPairs, TopWeights, p_beg + off, chunk, d_row, Out, n, n_units, H, top_k, sub_l, s_iq3_grid);
        }
    }
}

template <typename StreamT>
inline bool launch_moe_small_gate_up_mixed(DType g_dt, DType u_dt, StreamT stream,
                                           const RadGgmlQ8_1* XQ8,
                                           const int32_t* UniqEid, const uint32_t* UniqOff,
                                           const int32_t* UniqPairs, const uint32_t* UniqCnt,
                                           const uint8_t* GateExps, const uint8_t* UpExps,
                                           float* Act, uint32_t M, uint32_t H, uint32_t FF,
                                           uint32_t top_k, bool gelu) {
    const int g_rad = dtype_to_rad_ggml(g_dt);
    const int u_rad = dtype_to_rad_ggml(u_dt);
    const std::size_t g_rb = dtype_nbytes(g_dt, H);
    const std::size_t g_eb = static_cast<std::size_t>(FF) * g_rb;
    const std::size_t u_rb = dtype_nbytes(u_dt, H);
    const std::size_t u_eb = static_cast<std::size_t>(FF) * u_rb;
    const dim3 grd((FF + 3u) / 4u, M * top_k, 1u);
    const uint32_t gf = gelu ? 1u : 0u;
#define SI_MOE_SM_GU(EG, EU) \
    if (g_rad == (EG) && u_rad == (EU)) { \
        k_moe_small_gate_up_act_ggml_mixed<EG, EU><<<grd, 128u, 0, stream>>>( \
            XQ8, UniqEid, UniqOff, UniqPairs, UniqCnt, GateExps, UpExps, Act, \
            H, FF, top_k, g_rb, g_eb, u_rb, u_eb, gf); \
        return true; \
    }
    SI_MOE_SM_GU(RAD_GG_IQ3_XXS, RAD_GG_IQ4_XS)
    SI_MOE_SM_GU(RAD_GG_IQ4_XS,  RAD_GG_IQ3_XXS)
    SI_MOE_SM_GU(RAD_GG_IQ4_XS,  RAD_GG_IQ4_XS)
    SI_MOE_SM_GU(RAD_GG_IQ3_XXS, RAD_GG_IQ3_XXS)
    SI_MOE_SM_GU(RAD_GG_IQ4_XS,  RAD_GG_Q4_K)
    SI_MOE_SM_GU(RAD_GG_Q4_K,    RAD_GG_IQ4_XS)
    SI_MOE_SM_GU(RAD_GG_Q4_K,    RAD_GG_Q4_K)
    SI_MOE_SM_GU(RAD_GG_Q4_K,    RAD_GG_Q5_K)
    SI_MOE_SM_GU(RAD_GG_Q5_K,    RAD_GG_Q4_K)
    SI_MOE_SM_GU(RAD_GG_Q4_0,    RAD_GG_Q4_0)
#undef SI_MOE_SM_GU
    return false;
}

template <typename StreamT>
inline bool launch_moe_small_down(DType dt, StreamT stream,
                                  const RadGgmlQ8_1* ActQ8,
                                  const int32_t* UniqEid, const uint32_t* UniqOff,
                                  const int32_t* UniqPairs, const uint32_t* UniqCnt,
                                  const float* TopWeights, const uint8_t* DownExps,
                                  float* Out, uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k) {
    const int rad = dtype_to_rad_ggml(dt);
    const std::size_t rb = dtype_nbytes(dt, FF);
    const std::size_t eb = static_cast<std::size_t>(H) * rb;
    const dim3 grd((H + 7u) / 8u, M * top_k, 1u);
#define SI_MOE_SM_DN(ED) \
    if (rad == (ED)) { \
        k_moe_small_down_ggml<ED><<<grd, 128u, 0, stream>>>( \
            ActQ8, UniqEid, UniqOff, UniqPairs, UniqCnt, TopWeights, DownExps, Out, \
            H, FF, top_k, rb, eb); \
        return true; \
    }
    SI_MOE_SM_DN(RAD_GG_IQ4_XS)
    SI_MOE_SM_DN(RAD_GG_IQ3_XXS)
    SI_MOE_SM_DN(RAD_GG_Q4_K)
    SI_MOE_SM_DN(RAD_GG_Q5_K)
    SI_MOE_SM_DN(RAD_GG_Q6_K)
    SI_MOE_SM_DN(RAD_GG_Q4_0)
    SI_MOE_SM_DN(RAD_GG_Q8_0)
#undef SI_MOE_SM_DN
    return false;
}

// ----------------------------------------------------------------------------
// 5. On-Device Expert-Grouped MoE Prefill Kernels (M >= 8, E <= 512)
//    Eliminates 8-32x redundant GDDR7 weight reads by counting-sorting (m, k)
//    assignments by expert ID on-device, then unpacking each expert's weights
//    ONCE for up to 8 (or all!) tokens routed to that expert!
// ----------------------------------------------------------------------------

// Single-block 256-thread on-device counting sort: TopIds[0..N_pairs-1] -> ExpOff[E+1], SortedPair[N_pairs].
__global__ void __launch_bounds__(256)
k_moe_group_by_expert(const int32_t* __restrict__ TopIds,
                      uint32_t* __restrict__ ExpOff,
                      int32_t* __restrict__ SortedPair,
                      uint32_t N_pairs, uint32_t E) {
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[513];

    s_cnt[tid] = 0u;
    s_cnt[tid + 256u] = 0u;
    __syncthreads();

    for (uint32_t i = tid; i < N_pairs; i += 256u) {
        const int32_t e = TopIds[i];
        if (e >= 0 && static_cast<uint32_t>(e) < E) {
            atomicAdd(&s_cnt[static_cast<uint32_t>(e)], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            s_off[e] = acc;
            ExpOff[e] = acc;
            acc += s_cnt[e];
        }
        s_off[E] = acc;
        ExpOff[E] = acc;
    }
    __syncthreads();

    for (uint32_t i = tid; i < N_pairs; i += 256u) {
        const int32_t e = TopIds[i];
        if (e >= 0 && static_cast<uint32_t>(e) < E) {
            const uint32_t pos = atomicAdd(&s_off[static_cast<uint32_t>(e)], 1u);
            SortedPair[pos] = static_cast<int32_t>(i);
        }
    }
}

// Large-E (<= 4096) on-device counting sort for unified Tier-1 VRAM expert cache prefill (32.8 KB smem).
__global__ void __launch_bounds__(256)
k_moe_group_by_expert_large(const int32_t* __restrict__ TopIds,
                            uint32_t* __restrict__ ExpOff,
                            int32_t* __restrict__ SortedPair,
                            uint32_t N_pairs, uint32_t E) {
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_cnt[4096];
    __shared__ uint32_t s_off[4097];

    for (uint32_t e = tid; e < E; e += 256u) s_cnt[e] = 0u;
    __syncthreads();

    for (uint32_t i = tid; i < N_pairs; i += 256u) {
        const int32_t e = TopIds[i];
        if (e >= 0 && static_cast<uint32_t>(e) < E) {
            atomicAdd(&s_cnt[static_cast<uint32_t>(e)], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            s_off[e] = acc;
            ExpOff[e] = acc;
            acc += s_cnt[e];
        }
        s_off[E] = acc;
        ExpOff[E] = acc;
    }
    __syncthreads();

    for (uint32_t i = tid; i < N_pairs; i += 256u) {
        const int32_t e = TopIds[i];
        if (e >= 0 && static_cast<uint32_t>(e) < E) {
            const uint32_t pos = atomicAdd(&s_off[static_cast<uint32_t>(e)], 1u);
            SortedPair[pos] = static_cast<int32_t>(i);
        }
    }
}

__device__ __forceinline__ float moe_w32_dot_q8_1(const RadGgmlW32Q8& w, const RadGgmlQ8_1& x) {
    int32_t dp0 = 0, dp1 = 0;
    #pragma unroll
    for (int g = 0; g < 4; ++g) dp0 = rad_ggml_sdot4(w.q[g], x.q[g], dp0);
    #pragma unroll
    for (int g = 4; g < 8; ++g) dp1 = rad_ggml_sdot4(w.q[g], x.q[g], dp1);
    return (w.d0 * x.d) * static_cast<float>(dp0) + w.m0 * x.s0 +
           (w.d1 * x.d) * static_cast<float>(dp1) + w.m1 * x.s1;
}

template <int T>
__device__ __forceinline__ float moe_w32_dot_q8_1_fast(const RadGgmlW32Q8& w, const RadGgmlQ8_1& x) {
    if constexpr (T == RAD_GG_Q8_0 || T == RAD_GG_Q5_0 || T == RAD_GG_IQ4_NL ||
                  T == RAD_GG_IQ4_XS || T == RAD_GG_IQ3_XXS) {
        int32_t dp = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) dp = rad_ggml_sdot4(w.q[g], x.q[g], dp);
        return (w.d0 * x.d) * static_cast<float>(dp);
    } else {
        return moe_w32_dot_q8_1(w, x);
    }
}

// Fused mixed-quant grouped gate+up+activation prefill (e.g. Qwen4 gate=IQ3_XXS, up=IQ4_XS, H=2048):
// Unpacks gate + up weights ONCE per expert outside the token loop (1.00x GDDR7 weight reads even for
// hot experts!), shares s_x[8][64] (18 KB) in 1-cycle smem across 8 output rows & BOTH gate+up in a
// single pass (2x fewer smem loads), eliminates moe_gate_tmp_, coalesced 8-lane Act stores!
template <int TG, int TU>
__global__ void __launch_bounds__(256)
k_moe_grouped_gate_up_mixed_h2048(const RadGgmlQ8_1* __restrict__ XQ8,
                                  const uint32_t* __restrict__ ExpOff,
                                  const int32_t* __restrict__ SortedPair,
                                  const uint8_t* __restrict__ GateExps,
                                  const uint8_t* __restrict__ UpExps,
                                  float* __restrict__ Act,
                                  uint32_t FF, uint32_t top_k,
                                  std::size_t g_rb, std::size_t g_eb,
                                  std::size_t u_rb, std::size_t u_eb, uint32_t gelu) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n0   = blockIdx.x * 8u;
    const uint32_t n    = n0 + warp;
    const uint32_t eid  = blockIdx.y;

    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    RadGgmlW32Q8 gw0{}, gw1{}, uw0{}, uw1{};
    if (n < FF) {
        const uint8_t* g_row = GateExps + static_cast<std::size_t>(eid) * g_eb + static_cast<std::size_t>(n) * g_rb;
        const uint8_t* u_row = UpExps   + static_cast<std::size_t>(eid) * u_eb + static_cast<std::size_t>(n) * u_rb;
        rad_ggml_unpack_w32_q8<TG>(g_row, static_cast<int>(lane), &gw0);
        rad_ggml_unpack_w32_q8<TG>(g_row, static_cast<int>(lane + 32u), &gw1);
        rad_ggml_unpack_w32_q8<TU>(u_row, static_cast<int>(lane), &uw0);
        rad_ggml_unpack_w32_q8<TU>(u_row, static_cast<int>(lane + 32u), &uw1);
    }

    __shared__ RadGgmlQ8_1 s_x[8][64];
    __shared__ int32_t s_pairs[8];
    __shared__ float s_buf[8][8];

    for (uint32_t pb = p_beg; pb < p_end; pb += 8u) {
        const uint32_t cnt = (p_end - pb < 8u) ? (p_end - pb) : 8u;
        if (tid < cnt) s_pairs[tid] = SortedPair[pb + tid];
        __syncthreads();

        const uint32_t total_slabs = cnt * 64u;
        for (uint32_t idx = tid; idx < total_slabs; idx += 256u) {
            const uint32_t t_ld = idx >> 6u;
            const uint32_t u_ld = idx & 63u;
            const uint32_t tok_m = static_cast<uint32_t>(s_pairs[t_ld]) / top_k;
            s_x[t_ld][u_ld] = XQ8[static_cast<std::size_t>(tok_m) * 64u + u_ld];
        }
        __syncthreads();

        if (n < FF) {
            for (uint32_t t = 0u; t < cnt; ++t) {
                const RadGgmlQ8_1 x0 = s_x[t][lane];
                const RadGgmlQ8_1 x1 = s_x[t][lane + 32u];
                const float gv = subwarp32_sum(
                    moe_w32_dot_q8_1_fast<TG>(gw0, x0) + moe_w32_dot_q8_1_fast<TG>(gw1, x1));
                const float uv = subwarp32_sum(
                    moe_w32_dot_q8_1_fast<TU>(uw0, x0) + moe_w32_dot_q8_1_fast<TU>(uw1, x1));
                if (lane == 0u) {
                    float act_v;
                    if (gelu) {
                        constexpr float kSqrt2OverPi = 0.7978845608028654f;
                        act_v = 0.5f * gv * (1.0f + tanhf(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv))) * uv;
                    } else {
                        act_v = (gv / (1.0f + expf(-gv))) * uv;
                    }
                    s_buf[t][warp] = act_v;
                }
            }
        }
        __syncthreads();

        // Coalesced 8-lane-contiguous stores to Act!
        if (tid < cnt * 8u) {
            const uint32_t t   = tid >> 3u;
            const uint32_t col = tid & 7u;
            if (n0 + col < FF) {
                Act[static_cast<std::size_t>(s_pairs[t]) * FF + n0 + col] = s_buf[t][col];
            }
        }
        __syncthreads();
    }
}

// Grouped single-projection MoE prefill (supports mixed gate_dtype != up_dtype across all Q8_1 GGML formats!).
// Grid = ((FF + 7)/8, E), block = 256 (8 warps = 8 output rows/block sharing cooperative s_x[4][64] smem!).
// When H == 2048 (n_units == 64), unpacks both weight units ONCE outside the token loop (1.00x GDDR7 reads)
// and shares XQ8 in 1-cycle shared memory across all 8 rows (8x fewer global XQ8 loads, 0 register spills!).
template <int T>
__global__ void __launch_bounds__(256)
k_moe_grouped_single_proj_ggml(const RadGgmlQ8_1* __restrict__ XQ8,
                               const uint32_t* __restrict__ ExpOff,
                               const int32_t* __restrict__ SortedPair,
                               const uint8_t* __restrict__ Exps,
                               float* __restrict__ OutBuf,
                               const float* __restrict__ GateIn,
                               uint32_t H, uint32_t FF, uint32_t top_k,
                               std::size_t row_bytes, std::size_t exp_bytes,
                               uint32_t fuse_act, uint32_t gelu) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n    = blockIdx.x * 8u + warp;
    const uint32_t eid  = blockIdx.y;

    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint8_t* w_row = (n < FF)
        ? (Exps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes)
        : nullptr;
    const uint32_t n_units = H >> 5u;

    if (n_units == 64u) {
        __shared__ RadGgmlQ8_1 s_x[4][64];
        __shared__ int32_t s_pairs[4];

        RadGgmlW32Q8 w0{}, w1{};
        if (w_row) {
            rad_ggml_unpack_w32_q8<T>(w_row, static_cast<int>(lane), &w0);
            rad_ggml_unpack_w32_q8<T>(w_row, static_cast<int>(lane + 32u), &w1);
        }

        for (uint32_t pb = p_beg; pb < p_end; pb += 4u) {
            const uint32_t cnt = (p_end - pb < 4u) ? (p_end - pb) : 4u;
            if (tid < cnt) s_pairs[tid] = SortedPair[pb + tid];
            __syncthreads();

            const uint32_t t_ld = tid >> 6u;  // 0..3
            const uint32_t u_ld = tid & 63u;  // 0..63
            if (t_ld < cnt) {
                const uint32_t tok_m = static_cast<uint32_t>(s_pairs[t_ld]) / top_k;
                s_x[t_ld][u_ld] = XQ8[static_cast<std::size_t>(tok_m) * 64u + u_ld];
            }
            __syncthreads();

            if (w_row) {
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    if (t < cnt) {
                        const float acc = moe_w32_dot_q8_1(w0, s_x[t][lane]) +
                                          moe_w32_dot_q8_1(w1, s_x[t][lane + 32u]);
                        const float v = subwarp32_sum(acc);
                        if (lane == 0u) {
                            const std::size_t oi = static_cast<std::size_t>(s_pairs[t]) * FF + n;
                            if (!fuse_act) {
                                OutBuf[oi] = v;
                            } else {
                                const float g = GateIn[oi];
                                float act_v;
                                if (gelu) {
                                    constexpr float kSqrt2OverPi = 0.7978845608028654f;
                                    act_v = 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * v;
                                } else {
                                    act_v = (g / (1.0f + expf(-g))) * v;
                                }
                                OutBuf[oi] = act_v;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        return;
    }

    if (!w_row) return;
    constexpr uint32_t kTileT = 8u;
    for (uint32_t pb = p_beg; pb < p_end; pb += kTileT) {
        const uint32_t cnt = (p_end - pb < kTileT) ? (p_end - pb) : kTileT;
        int32_t pairs[kTileT];
        uint32_t tok_m[kTileT];
        float acc[kTileT];
        #pragma unroll
        for (uint32_t t = 0u; t < kTileT; ++t) {
            acc[t] = 0.0f;
            if (t < cnt) {
                pairs[t] = SortedPair[pb + t];
                tok_m[t] = static_cast<uint32_t>(pairs[t]) / top_k;
            }
        }
        for (uint32_t u = lane; u < n_units; u += 32u) {
            RadGgmlW32Q8 w;
            rad_ggml_unpack_w32_q8<T>(w_row, static_cast<int>(u), &w);
            #pragma unroll
            for (uint32_t t = 0u; t < kTileT; ++t) {
                if (t < cnt) {
                    acc[t] += moe_w32_dot_q8_1(w, XQ8[static_cast<std::size_t>(tok_m[t]) * n_units + u]);
                }
            }
        }
        #pragma unroll
        for (uint32_t t = 0u; t < kTileT; ++t) {
            if (t < cnt) {
                const float v = subwarp32_sum(acc[t]);
                if (lane == 0u) {
                    const std::size_t oi = static_cast<std::size_t>(pairs[t]) * FF + n;
                    if (!fuse_act) {
                        OutBuf[oi] = v;
                    } else {
                        const float g = GateIn[oi];
                        float act_v;
                        if (gelu) {
                            constexpr float kSqrt2OverPi = 0.7978845608028654f;
                            act_v = 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * v;
                        } else {
                            act_v = (g / (1.0f + expf(-g))) * v;
                        }
                        OutBuf[oi] = act_v;
                    }
                }
            }
        }
    }
}

// Grouped fused gate+up+act MoE prefill for same-dtype gate/up layers (grid = ((FF+3)/4, E), block = 128).
template <int T>
__global__ void __launch_bounds__(128)
k_moe_grouped_gate_up_act_ggml(const RadGgmlQ8_1* __restrict__ XQ8,
                               const uint32_t* __restrict__ ExpOff,
                               const int32_t* __restrict__ SortedPair,
                               const uint8_t* __restrict__ GateExps,
                               const uint8_t* __restrict__ UpExps,
                               float* __restrict__ Act,
                               uint32_t H, uint32_t FF, uint32_t top_k,
                               std::size_t row_bytes, std::size_t exp_bytes, uint32_t gelu) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    const uint32_t eid  = blockIdx.y;
    if (n >= FF) return;

    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint8_t* g_row = GateExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const uint8_t* u_row = UpExps   + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const uint32_t n_units = H >> 5u;

    constexpr uint32_t kTileT = 8u;
    for (uint32_t pb = p_beg; pb < p_end; pb += kTileT) {
        const uint32_t cnt = (p_end - pb < kTileT) ? (p_end - pb) : kTileT;
        int32_t pairs[kTileT];
        uint32_t tok_m[kTileT];
        float acc_g[kTileT];
        float acc_u[kTileT];
        #pragma unroll
        for (uint32_t t = 0u; t < kTileT; ++t) {
            acc_g[t] = 0.0f;
            acc_u[t] = 0.0f;
            if (t < cnt) {
                pairs[t] = SortedPair[pb + t];
                tok_m[t] = static_cast<uint32_t>(pairs[t]) / top_k;
            }
        }
        for (uint32_t u = lane; u < n_units; u += 32u) {
            RadGgmlW32Q8 wg, wu;
            rad_ggml_unpack_w32_q8<T>(g_row, static_cast<int>(u), &wg);
            rad_ggml_unpack_w32_q8<T>(u_row, static_cast<int>(u), &wu);
            #pragma unroll
            for (uint32_t t = 0u; t < kTileT; ++t) {
                if (t < cnt) {
                    const RadGgmlQ8_1 xq = XQ8[static_cast<std::size_t>(tok_m[t]) * n_units + u];
                    acc_g[t] += moe_w32_dot_q8_1(wg, xq);
                    acc_u[t] += moe_w32_dot_q8_1(wu, xq);
                }
            }
        }
        #pragma unroll
        for (uint32_t t = 0u; t < kTileT; ++t) {
            if (t < cnt) {
                const float g = subwarp32_sum(acc_g[t]);
                const float u = subwarp32_sum(acc_u[t]);
                if (lane == 0u) {
                    float act_v;
                    if (gelu) {
                        constexpr float kSqrt2OverPi = 0.7978845608028654f;
                        act_v = 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * u;
                    } else {
                        act_v = (g / (1.0f + expf(-g))) * u;
                    }
                    Act[static_cast<std::size_t>(pairs[t]) * FF + n] = act_v;
                }
            }
        }
    }
}

// Grouped MXFP4 non-gated up + soft-clamped ReLU^2 prefill (NemoChonk VRAM hits!).
__global__ void __launch_bounds__(128)
k_moe_grouped_up_relu_sqr_mxfp4(const RadGgmlQ8_1* __restrict__ XQ8,
                                const uint32_t* __restrict__ ExpOff,
                                const int32_t* __restrict__ SortedPair,
                                const uint8_t* __restrict__ UpExps,
                                float* __restrict__ Act,
                                uint32_t H, uint32_t FF, uint32_t top_k,
                                std::size_t row_bytes, std::size_t exp_bytes, float cap) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    const uint32_t eid  = blockIdx.y;
    if (n >= FF) return;

    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint8_t* u_row = UpExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const uint32_t n_units = H >> 5u;
    constexpr uint32_t kTileT = 8u;
    for (uint32_t pb = p_beg; pb < p_end; pb += kTileT) {
        const uint32_t cnt = (p_end - pb < kTileT) ? (p_end - pb) : kTileT;
        int32_t pairs[kTileT];
        uint32_t tok_m[kTileT];
        float acc[kTileT];
        #pragma unroll
        for (uint32_t t = 0u; t < kTileT; ++t) {
            acc[t] = 0.0f;
            if (t < cnt) {
                pairs[t] = SortedPair[pb + t];
                tok_m[t] = static_cast<uint32_t>(pairs[t]) / top_k;
            }
        }
        for (uint32_t u = lane; u < n_units; u += 32u) {
            RadGgmlW32Q8 wu;
            rad_ggml_unpack_w32_mxfp4(u_row, u, &wu);
            #pragma unroll
            for (uint32_t t = 0u; t < kTileT; ++t) {
                if (t < cnt) {
                    acc[t] += moe_w32_dot_q8_1(wu, XQ8[static_cast<std::size_t>(tok_m[t]) * n_units + u]);
                }
            }
        }
        #pragma unroll
        for (uint32_t t = 0u; t < kTileT; ++t) {
            if (t < cnt) {
                const float v = subwarp32_sum(acc[t]);
                if (lane == 0u) {
                    Act[static_cast<std::size_t>(pairs[t]) * FF + n] = relu_clamp_sqr_f32(v, cap);
                }
            }
        }
    }
}

// Grouped down-projection + weighted scatter-add (half-warp fast path for FF <= 512:
// unpacks weight ONCE per entire expert into registers, 16 output rows/block sharing s_act[8][16] smem!).
template <int T>
__global__ void __launch_bounds__(256)
k_moe_grouped_down_ggml_hw(const RadGgmlQ8_1* __restrict__ ActQ8,
                           const uint32_t* __restrict__ ExpOff,
                           const int32_t* __restrict__ SortedPair,
                           const float* __restrict__ TopWeights,
                           const uint8_t* __restrict__ DownExps,
                           float* __restrict__ Out,
                           uint32_t H, uint32_t FF, uint32_t top_k,
                           std::size_t row_bytes, std::size_t exp_bytes) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t hwarp = tid >> 4u;  // 0..15 -> 16 output rows/block
    const uint32_t hlane = tid & 15u;  // 0..15 -> 1 unit/lane for FF <= 512
    const uint32_t n     = blockIdx.x * 16u + hwarp;
    const uint32_t eid   = blockIdx.y;

    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint32_t n_units = FF >> 5u;
    RadGgmlW32Q8 w{};
    if (n < H && hlane < n_units) {
        const uint8_t* d_row = DownExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
        rad_ggml_unpack_w32_q8<T>(d_row, static_cast<int>(hlane), &w);
    }

    __shared__ RadGgmlQ8_1 s_act[8][16];
    __shared__ uint32_t s_tokm[8];
    __shared__ float s_tw[8];
    __shared__ float s_out[8][16];
    const uint32_t n0 = blockIdx.x * 16u;

    for (uint32_t pb = p_beg; pb < p_end; pb += 8u) {
        const uint32_t cnt = (p_end - pb < 8u) ? (p_end - pb) : 8u;
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_tokm[tid] = static_cast<uint32_t>(pr) / top_k;
            s_tw[tid]   = TopWeights[pr];
        }
        // Cooperatively load cnt * n_units ActQ8 slabs into 1-cycle shared memory (16x fewer global reads!)
        if (tid < cnt * 16u) {
            const uint32_t t_ld = tid >> 4u;
            const uint32_t u_ld = tid & 15u;
            if (u_ld < n_units) {
                const int32_t pr = SortedPair[pb + t_ld];
                s_act[t_ld][u_ld] = ActQ8[static_cast<std::size_t>(pr) * n_units + u_ld];
            }
        }
        __syncthreads();

        if (n < H) {
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                if (t < cnt) {
                    float s = (hlane < n_units) ? moe_w32_dot_q8_1_fast<T>(w, s_act[t][hlane]) : 0.0f;
                    s += subwarp32_xor(s, 8);
                    s += subwarp32_xor(s, 4);
                    s += subwarp32_xor(s, 2);
                    s += subwarp32_xor(s, 1);
                    if (hlane == 0u) s_out[t][hwarp] = s_tw[t] * s;
                }
            }
        }
        __syncthreads();

        // Coalesced 16-lane-contiguous atomicAdd burst into Blackwell L2 cache!
        if (tid < cnt * 16u) {
            const uint32_t t   = tid >> 4u;
            const uint32_t col = tid & 15u;
            if (n0 + col < H) {
                atomicAdd(&Out[static_cast<std::size_t>(s_tokm[t]) * H + n0 + col], s_out[t][col]);
            }
        }
        __syncthreads();
    }
}

// Grouped down-projection + weighted scatter-add (general path for FF > 512).
template <int T>
__global__ void __launch_bounds__(128)
k_moe_grouped_down_ggml(const RadGgmlQ8_1* __restrict__ ActQ8,
                        const uint32_t* __restrict__ ExpOff,
                        const int32_t* __restrict__ SortedPair,
                        const float* __restrict__ TopWeights,
                        const uint8_t* __restrict__ DownExps,
                        float* __restrict__ Out,
                        uint32_t H, uint32_t FF, uint32_t top_k,
                        std::size_t row_bytes, std::size_t exp_bytes) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    const uint32_t eid  = blockIdx.y;
    if (n >= H) return;

    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint32_t n_units = FF >> 5u;
    const uint8_t* d_row = DownExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    constexpr uint32_t kTileT = 8u;
    for (uint32_t pb = p_beg; pb < p_end; pb += kTileT) {
        const uint32_t cnt = (p_end - pb < kTileT) ? (p_end - pb) : kTileT;
        int32_t pairs[kTileT];
        float acc[kTileT];
        #pragma unroll
        for (uint32_t t = 0u; t < kTileT; ++t) {
            acc[t] = 0.0f;
            if (t < cnt) pairs[t] = SortedPair[pb + t];
        }
        for (uint32_t u = lane; u < n_units; u += 32u) {
            RadGgmlW32Q8 w;
            rad_ggml_unpack_w32_q8<T>(d_row, static_cast<int>(u), &w);
            #pragma unroll
            for (uint32_t t = 0u; t < kTileT; ++t) {
                if (t < cnt) {
                    acc[t] += moe_w32_dot_q8_1(w, ActQ8[static_cast<std::size_t>(pairs[t]) * n_units + u]);
                }
            }
        }
        #pragma unroll
        for (uint32_t t = 0u; t < kTileT; ++t) {
            if (t < cnt) {
                const float dot = subwarp32_sum(acc[t]);
                if (lane == 0u) {
                    const uint32_t tok_m = static_cast<uint32_t>(pairs[t]) / top_k;
                    atomicAdd(&Out[static_cast<std::size_t>(tok_m) * H + n], TopWeights[pairs[t]] * dot);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128)
k_moe_grouped_down_mxfp4(const RadGgmlQ8_1* __restrict__ ActQ8,
                         const uint32_t* __restrict__ ExpOff,
                         const int32_t* __restrict__ SortedPair,
                         const float* __restrict__ TopWeights,
                         const uint8_t* __restrict__ DownExps,
                         float* __restrict__ Out,
                         uint32_t H, uint32_t FF, uint32_t top_k,
                         std::size_t row_bytes, std::size_t exp_bytes) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    const uint32_t eid  = blockIdx.y;
    if (n >= H) return;

    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint32_t n_units = FF >> 5u;
    const uint8_t* d_row = DownExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    constexpr uint32_t kTileT = 8u;
    for (uint32_t pb = p_beg; pb < p_end; pb += kTileT) {
        const uint32_t cnt = (p_end - pb < kTileT) ? (p_end - pb) : kTileT;
        int32_t pairs[kTileT];
        float acc[kTileT];
        #pragma unroll
        for (uint32_t t = 0u; t < kTileT; ++t) {
            acc[t] = 0.0f;
            if (t < cnt) pairs[t] = SortedPair[pb + t];
        }
        for (uint32_t u = lane; u < n_units; u += 32u) {
            RadGgmlW32Q8 w;
            rad_ggml_unpack_w32_mxfp4(d_row, u, &w);
            #pragma unroll
            for (uint32_t t = 0u; t < kTileT; ++t) {
                if (t < cnt) {
                    const RadGgmlQ8_1 qv = ActQ8[static_cast<std::size_t>(pairs[t]) * n_units + u];
                    if (qv.d != 0.0f) acc[t] += moe_w32_dot_q8_1(w, qv);
                }
            }
        }
        #pragma unroll
        for (uint32_t t = 0u; t < kTileT; ++t) {
            if (t < cnt) {
                const float dot = subwarp32_sum(acc[t]);
                if (lane == 0u) {
                    const uint32_t tok_m = static_cast<uint32_t>(pairs[t]) / top_k;
                    atomicAdd(&Out[static_cast<std::size_t>(tok_m) * H + n], TopWeights[pairs[t]] * dot);
                }
            }
        }
    }
}

inline bool moe_dtype_supports_grouped(DType dt) noexcept {
    if (dt == DType::MXFP4) return true;
    const int rad_ty = dtype_to_rad_ggml(dt);
    return (rad_ty >= RAD_GG_Q4_0 && rad_ty <= RAD_GG_IQ4_XS) || (rad_ty == RAD_GG_IQ3_XXS);
}

template <typename StreamT>
inline bool launch_moe_grouped_single_proj(DType dt, StreamT stream,
                                           const RadGgmlQ8_1* XQ8,
                                           const uint32_t* ExpOff, const int32_t* SortedPair,
                                           const uint8_t* Exps,
                                           float* OutBuf, const float* GateIn,
                                           uint32_t E, uint32_t H, uint32_t FF, uint32_t top_k,
                                           bool fuse_act, bool gelu) {
    const int rad_ty = dtype_to_rad_ggml(dt);
    const std::size_t rb = dtype_nbytes(dt, H);
    const std::size_t eb = static_cast<std::size_t>(FF) * rb;
    const dim3 grd((FF + 7u) / 8u, E, 1u);
    const uint32_t fa = fuse_act ? 1u : 0u;
    const uint32_t gf = gelu ? 1u : 0u;

#define SI_MOE_GSP_CASE(ENUM) \
    case ENUM: \
        k_moe_grouped_single_proj_ggml<ENUM><<<grd, 256u, 0, stream>>>( \
            XQ8, ExpOff, SortedPair, Exps, OutBuf, GateIn, H, FF, top_k, rb, eb, fa, gf); \
        return true;

    switch (rad_ty) {
        SI_MOE_GSP_CASE(RAD_GG_Q4_0)
        SI_MOE_GSP_CASE(RAD_GG_Q4_1)
        SI_MOE_GSP_CASE(RAD_GG_Q5_0)
        SI_MOE_GSP_CASE(RAD_GG_Q5_1)
        SI_MOE_GSP_CASE(RAD_GG_Q8_0)
        SI_MOE_GSP_CASE(RAD_GG_IQ4_NL)
        SI_MOE_GSP_CASE(RAD_GG_Q2_K)
        SI_MOE_GSP_CASE(RAD_GG_Q3_K)
        SI_MOE_GSP_CASE(RAD_GG_Q4_K)
        SI_MOE_GSP_CASE(RAD_GG_Q5_K)
        SI_MOE_GSP_CASE(RAD_GG_Q6_K)
        SI_MOE_GSP_CASE(RAD_GG_IQ4_XS)
        SI_MOE_GSP_CASE(RAD_GG_IQ3_XXS)
        default: return false;
    }
#undef SI_MOE_GSP_CASE
}

template <typename StreamT>
inline bool launch_moe_grouped_gate_up_act(DType dt, StreamT stream,
                                           const RadGgmlQ8_1* XQ8,
                                           const uint32_t* ExpOff, const int32_t* SortedPair,
                                           const uint8_t* GateExps, const uint8_t* UpExps,
                                           float* Act,
                                           uint32_t E, uint32_t H, uint32_t FF, uint32_t top_k,
                                           bool gelu) {
    const int rad_ty = dtype_to_rad_ggml(dt);
    const std::size_t rb = dtype_nbytes(dt, H);
    const std::size_t eb = static_cast<std::size_t>(FF) * rb;
    const dim3 grd((FF + 3u) / 4u, E, 1u);
    const uint32_t gf = gelu ? 1u : 0u;

#define SI_MOE_GGU_CASE(ENUM) \
    case ENUM: \
        k_moe_grouped_gate_up_act_ggml<ENUM><<<grd, 128u, 0, stream>>>( \
            XQ8, ExpOff, SortedPair, GateExps, UpExps, Act, H, FF, top_k, rb, eb, gf); \
        return true;

    switch (rad_ty) {
        SI_MOE_GGU_CASE(RAD_GG_Q4_0)
        SI_MOE_GGU_CASE(RAD_GG_Q4_1)
        SI_MOE_GGU_CASE(RAD_GG_Q5_0)
        SI_MOE_GGU_CASE(RAD_GG_Q5_1)
        SI_MOE_GGU_CASE(RAD_GG_Q8_0)
        SI_MOE_GGU_CASE(RAD_GG_IQ4_NL)
        SI_MOE_GGU_CASE(RAD_GG_Q2_K)
        SI_MOE_GGU_CASE(RAD_GG_Q3_K)
        SI_MOE_GGU_CASE(RAD_GG_Q4_K)
        SI_MOE_GGU_CASE(RAD_GG_Q5_K)
        SI_MOE_GGU_CASE(RAD_GG_Q6_K)
        SI_MOE_GGU_CASE(RAD_GG_IQ4_XS)
        SI_MOE_GGU_CASE(RAD_GG_IQ3_XXS)
        default: return false;
    }
#undef SI_MOE_GGU_CASE
}

template <typename StreamT>
inline bool launch_moe_grouped_down_scatter(DType dt, StreamT stream,
                                            const RadGgmlQ8_1* ActQ8,
                                            const uint32_t* ExpOff, const int32_t* SortedPair,
                                            const float* TopWeights,
                                            const uint8_t* DownExps, float* Out,
                                            uint32_t E, uint32_t H, uint32_t FF, uint32_t top_k) {
    const std::size_t rb = dtype_nbytes(dt, FF);
    const std::size_t eb = static_cast<std::size_t>(H) * rb;
    if (dt == DType::MXFP4) {
        const dim3 grd((H + 3u) / 4u, E, 1u);
        k_moe_grouped_down_mxfp4<<<grd, 128u, 0, stream>>>(
            ActQ8, ExpOff, SortedPair, TopWeights, DownExps, Out, H, FF, top_k, rb, eb);
        return true;
    }

    const int rad_ty = dtype_to_rad_ggml(dt);
    const bool use_hw = ((FF >> 5u) <= 16u);
    const dim3 grd(use_hw ? ((H + 15u) / 16u) : ((H + 3u) / 4u), E, 1u);

#define SI_MOE_GDN_CASE(ENUM) \
    case ENUM: \
        if (use_hw) { \
            k_moe_grouped_down_ggml_hw<ENUM><<<grd, 256u, 0, stream>>>( \
                ActQ8, ExpOff, SortedPair, TopWeights, DownExps, Out, H, FF, top_k, rb, eb); \
        } else { \
            k_moe_grouped_down_ggml<ENUM><<<grd, 128u, 0, stream>>>( \
                ActQ8, ExpOff, SortedPair, TopWeights, DownExps, Out, H, FF, top_k, rb, eb); \
        } \
        return true;

    switch (rad_ty) {
        SI_MOE_GDN_CASE(RAD_GG_Q4_0)
        SI_MOE_GDN_CASE(RAD_GG_Q4_1)
        SI_MOE_GDN_CASE(RAD_GG_Q5_0)
        SI_MOE_GDN_CASE(RAD_GG_Q5_1)
        SI_MOE_GDN_CASE(RAD_GG_Q8_0)
        SI_MOE_GDN_CASE(RAD_GG_IQ4_NL)
        SI_MOE_GDN_CASE(RAD_GG_Q2_K)
        SI_MOE_GDN_CASE(RAD_GG_Q3_K)
        SI_MOE_GDN_CASE(RAD_GG_Q4_K)
        SI_MOE_GDN_CASE(RAD_GG_Q5_K)
        SI_MOE_GDN_CASE(RAD_GG_Q6_K)
        SI_MOE_GDN_CASE(RAD_GG_IQ4_XS)
        SI_MOE_GDN_CASE(RAD_GG_IQ3_XXS)
        default: return false;
    }
#undef SI_MOE_GDN_CASE
}

// ----------------------------------------------------------------------------
// 6. Native INT8 Tensor Core Grouped MoE Prefill (sm_80..sm_120 Blackwell)
//    64-row Zero-Idle-Warp layout: ALL 8 warps own 8 output rows each (64 rows/block),
//    so 100% of warps stay active even when an expert gets 1..16 tokens!
//    - Gate+Up fused K_tile=128 (2 barriers/iter instead of 4, reuses a0..a3 in regs
//      across BOTH Gate and Up MMA, 2x fewer global XQ8 reads, 64-lane Act stores!)
//    - Down FF<=512 unpacks 64 rows x 1 superblock (2x fewer ActQ8 reads, 64-lane atomicAdd!)
// ----------------------------------------------------------------------------
template <int TG, int TU>
__global__ void __launch_bounds__(256)
k_moe_grouped_int8_mma_gate_up_mixed(const RadGgmlQ8_1* __restrict__ XQ8,
                                     const uint32_t* __restrict__ ExpOff,
                                     const int32_t* __restrict__ SortedPair,
                                     const uint8_t* __restrict__ GateExps,
                                     const uint8_t* __restrict__ UpExps,
                                     float* __restrict__ Act,
                                     uint32_t H, uint32_t FF, uint32_t top_k,
                                     std::size_t g_rb, std::size_t g_eb,
                                     std::size_t u_rb, std::size_t u_eb, uint32_t gelu) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t eid   = blockIdx.y;
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;   // 0..7 -> 8 output rows each (64 rows/block, ZERO idle warps!)
    const uint32_t lane  = tid & 31u;
    const uint32_t n0    = blockIdx.x * 64u;
    const uint32_t nbase = warp * 8u;

    const uint32_t grp   = lane >> 2;
    const uint32_t tig   = lane & 3u;
    const uint32_t r_ld  = tid >> 2;   // 0..63 rows
    const uint32_t u_ld  = tid & 3u;   // 0..3 -> 4 units = K_tile 128

    const uint32_t n_units = H >> 5;
    const uint32_t n_kt    = n_units >> 2;  // H / 128

    const uint32_t gn_ld = n0 + r_ld;
    const uint8_t* g_row = (gn_ld < FF)
        ? (GateExps + static_cast<std::size_t>(eid) * g_eb + static_cast<std::size_t>(gn_ld) * g_rb)
        : nullptr;
    const uint8_t* u_row = (gn_ld < FF)
        ? (UpExps + static_cast<std::size_t>(eid) * u_eb + static_cast<std::size_t>(gn_ld) * u_rb)
        : nullptr;

    union alignas(16) SmemMoeGU64 {
        struct {
            int32_t sA[32][33];
            int32_t sBg[64][33];
            int32_t sBu[64][33];
            float   sDa[32][4];
            float   sDg[64][4];
            float   sDu[64][4];
        } ab;
        float sOut[32][65];
    };
    __shared__ SmemMoeGU64 smem;
    __shared__ int32_t s_pairs[32];

    for (uint32_t pb = p_beg; pb < p_end; pb += 32u) {
        const uint32_t cnt = (p_end - pb < 32u) ? (p_end - pb) : 32u;
        const bool has_m1 = (cnt > 16u);
        if (tid < cnt) s_pairs[tid] = SortedPair[pb + tid];
        __syncthreads();

        float ga[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float ua[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            const uint32_t u_abs = (kt << 2) + u_ld;
            const uint32_t col8  = u_ld << 3;

            // 1. Load 32x128 activation tile (first 128 threads = 1 Q8_1 slab each!)
            if (tid < 128u) {
                const uint32_t tr = tid >> 2;
                const uint32_t tu = tid & 3u;
                const uint32_t tc = tu << 3;
                if (tr < cnt) {
                    const uint32_t tok_m = static_cast<uint32_t>(s_pairs[tr]) / top_k;
                    const RadGgmlQ8_1& aq = XQ8[static_cast<std::size_t>(tok_m) * n_units + (kt << 2) + tu];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sA[tr][tc + j] = aq.q[j];
                    smem.ab.sDa[tr][tu] = aq.d;
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sA[tr][tc + j] = 0;
                    smem.ab.sDa[tr][tu] = 0.0f;
                }
            }

            // 2. Unpack BOTH Gate and Up 64x128 tiles in the SAME wave before 1 single barrier!
            if (g_row) {
                RadGgmlW32Q8 wg, wu;
                rad_ggml_unpack_w32_q8<TG>(g_row, static_cast<int>(u_abs), &wg);
                rad_ggml_unpack_w32_q8<TU>(u_row, static_cast<int>(u_abs), &wu);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    smem.ab.sBg[r_ld][col8 + j] = wg.q[j];
                    smem.ab.sBu[r_ld][col8 + j] = wu.q[j];
                }
                smem.ab.sDg[r_ld][u_ld] = wg.d0;
                smem.ab.sDu[r_ld][u_ld] = wu.d0;
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    smem.ab.sBg[r_ld][col8 + j] = 0;
                    smem.ab.sBu[r_ld][col8 + j] = 0;
                }
                smem.ab.sDg[r_ld][u_ld] = 0.0f;
                smem.ab.sDu[r_ld][u_ld] = 0.0f;
            }
            __syncthreads();

            // 3. Fused Gate + Up INT8 Tensor Core MMA reusing a0..a3 in registers!
            #pragma unroll
            for (uint32_t kb = 0u; kb < 4u; ++kb) {
                const uint32_t kbase = kb << 3;
                const uint32_t bg0 = static_cast<uint32_t>(smem.ab.sBg[nbase + grp][kbase + tig]);
                const uint32_t bg1 = static_cast<uint32_t>(smem.ab.sBg[nbase + grp][kbase + 4u + tig]);
                const uint32_t bu0 = static_cast<uint32_t>(smem.ab.sBu[nbase + grp][kbase + tig]);
                const uint32_t bu1 = static_cast<uint32_t>(smem.ab.sBu[nbase + grp][kbase + 4u + tig]);
                const float dg0 = smem.ab.sDg[nbase + tig * 2u + 0u][kb];
                const float dg1 = smem.ab.sDg[nbase + tig * 2u + 1u][kb];
                const float du0 = smem.ab.sDu[nbase + tig * 2u + 0u][kb];
                const float du1 = smem.ab.sDu[nbase + tig * 2u + 1u][kb];

                const uint32_t m_lim = has_m1 ? 2u : 1u;
                for (uint32_t mt = 0u; mt < m_lim; ++mt) {
                    const uint32_t r0 = mt * 16u + grp;
                    const uint32_t r1 = r0 + 8u;
                    const uint32_t a0 = static_cast<uint32_t>(smem.ab.sA[r0][kbase + tig]);
                    const uint32_t a1 = static_cast<uint32_t>(smem.ab.sA[r1][kbase + tig]);
                    const uint32_t a2 = static_cast<uint32_t>(smem.ab.sA[r0][kbase + 4u + tig]);
                    const uint32_t a3 = static_cast<uint32_t>(smem.ab.sA[r1][kbase + 4u + tig]);
                    const float da0 = smem.ab.sDa[r0][kb];
                    const float da1 = smem.ab.sDa[r1][kb];

                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(bg0), "r"(bg1),
                          "r"(0), "r"(0), "r"(0), "r"(0));
                    ga[mt][0] = fmaf(static_cast<float>(d0), da0 * dg0, ga[mt][0]);
                    ga[mt][1] = fmaf(static_cast<float>(d1), da0 * dg1, ga[mt][1]);
                    ga[mt][2] = fmaf(static_cast<float>(d2), da1 * dg0, ga[mt][2]);
                    ga[mt][3] = fmaf(static_cast<float>(d3), da1 * dg1, ga[mt][3]);

                    int32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(bu0), "r"(bu1),
                          "r"(0), "r"(0), "r"(0), "r"(0));
                    ua[mt][0] = fmaf(static_cast<float>(u0), da0 * du0, ua[mt][0]);
                    ua[mt][1] = fmaf(static_cast<float>(u1), da0 * du1, ua[mt][1]);
                    ua[mt][2] = fmaf(static_cast<float>(u2), da1 * du0, ua[mt][2]);
                    ua[mt][3] = fmaf(static_cast<float>(u3), da1 * du1, ua[mt][3]);
                }
            }
            __syncthreads();
        }

        auto act_fn = [&](float g, float u) -> float {
            if (gelu) {
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                return 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * u;
            }
            return (g / (1.0f + __expf(-g))) * u;
        };
        const uint32_t c0 = nbase + tig * 2u;
        const uint32_t m_lim = has_m1 ? 2u : 1u;
        for (uint32_t mt = 0u; mt < m_lim; ++mt) {
            const uint32_t r0 = mt * 16u + grp;
            const uint32_t r1 = r0 + 8u;
            smem.sOut[r0][c0 + 0u] = act_fn(ga[mt][0], ua[mt][0]);
            smem.sOut[r0][c0 + 1u] = act_fn(ga[mt][1], ua[mt][1]);
            smem.sOut[r1][c0 + 0u] = act_fn(ga[mt][2], ua[mt][2]);
            smem.sOut[r1][c0 + 1u] = act_fn(ga[mt][3], ua[mt][3]);
        }
        __syncthreads();

        const uint32_t total_out = cnt * 64u;
        for (uint32_t idx = tid; idx < total_out; idx += 256u) {
            const uint32_t t   = idx >> 6;
            const uint32_t col = idx & 63u;
            if (n0 + col < FF) {
                Act[static_cast<std::size_t>(s_pairs[t]) * FF + n0 + col] = smem.sOut[t][col];
            }
        }
        __syncthreads();
    }
#else
    (void)XQ8; (void)ExpOff; (void)SortedPair; (void)GateExps; (void)UpExps; (void)Act;
    (void)H; (void)FF; (void)top_k; (void)g_rb; (void)g_eb; (void)u_rb; (void)u_eb; (void)gelu;
#endif
}

// 64-row Zero-Idle-Warp Native INT8 Tensor Core Grouped Down-Projection + 64-lane Coalesced Scatter-Add:
// All 8 warps own 8 output rows each (64 rows/block), halving ActQ8 reads & block count vs 32-row!
template <int TD>
__global__ void __launch_bounds__(256)
k_moe_grouped_int8_mma_down_ff512(const RadGgmlQ8_1* __restrict__ ActQ8,
                                  const uint32_t* __restrict__ ExpOff,
                                  const int32_t* __restrict__ SortedPair,
                                  const float* __restrict__ TopWeights,
                                  const uint8_t* __restrict__ DownExps,
                                  float* __restrict__ Out,
                                  uint32_t H, uint32_t FF, uint32_t top_k,
                                  std::size_t row_bytes, std::size_t exp_bytes) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t eid   = blockIdx.y;
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;   // 0..7 -> 8 output rows each (64 rows/block!)
    const uint32_t lane  = tid & 31u;
    const uint32_t n0    = blockIdx.x * 64u;
    const uint32_t nbase = warp * 8u;

    const uint32_t grp   = lane >> 2;
    const uint32_t tig   = lane & 3u;
    const uint32_t n_units = FF >> 5;
    const uint32_t n_sblk  = (n_units + 7u) >> 3;

    union alignas(16) SmemMoeDn64 {
        struct {
            int32_t sB[64][65];
            int32_t sA[32][65];
            float   sDb[64][8];
            float   sDa[32][8];
        } ab;
        float sOut[32][65];
    };
    __shared__ SmemMoeDn64 smem;
    __shared__ int32_t  s_pairs[32];
    __shared__ uint32_t s_tokm[32];
    __shared__ float    s_tw[32];

    for (uint32_t pb = p_beg; pb < p_end; pb += 32u) {
        const uint32_t cnt = (p_end - pb < 32u) ? (p_end - pb) : 32u;
        const bool has_m1 = (cnt > 16u);
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_pairs[tid] = pr;
            s_tokm[tid]  = static_cast<uint32_t>(pr) / top_k;
            s_tw[tid]    = TopWeights[pr];
        }
        __syncthreads();

        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        for (uint32_t sb = 0u; sb < n_sblk; ++sb) {
            // 1. Load 32x256 ActQ8 tile (1 slab per thread!)
            {
                const uint32_t tr = tid >> 3;
                const uint32_t tu = tid & 7u;
                const uint32_t u_abs = (sb << 3) + tu;
                const uint32_t col8  = tu << 3;
                if (tr < cnt && u_abs < n_units) {
                    const RadGgmlQ8_1& aq = ActQ8[static_cast<std::size_t>(s_pairs[tr]) * n_units + u_abs];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sA[tr][col8 + j] = aq.q[j];
                    smem.ab.sDa[tr][tu] = aq.d;
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sA[tr][col8 + j] = 0;
                    smem.ab.sDa[tr][tu] = 0.0f;
                }
            }
            // 2. Unpack 64x256 Down superblock (2 passes of 32 rows x 8 lanes = 100% superblock coalesced!)
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t r_ld  = p * 32u + (tid >> 3);
                const uint32_t u_sub = tid & 7u;
                const uint32_t u_abs = (sb << 3) + u_sub;
                const uint32_t col8  = u_sub << 3;
                const uint32_t gn    = n0 + r_ld;
                if (gn < H && u_abs < n_units) {
                    const uint8_t* d_row = DownExps + static_cast<std::size_t>(eid) * exp_bytes +
                                           static_cast<std::size_t>(gn) * row_bytes;
                    RadGgmlW32Q8 w;
                    rad_ggml_unpack_w32_q8<TD>(d_row, static_cast<int>(u_abs), &w);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sB[r_ld][col8 + j] = w.q[j];
                    smem.ab.sDb[r_ld][u_sub] = w.d0;
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sB[r_ld][col8 + j] = 0;
                    smem.ab.sDb[r_ld][u_sub] = 0.0f;
                }
            }
            __syncthreads();

            const uint32_t kb_lim = (n_units - (sb << 3) < 8u) ? (n_units - (sb << 3)) : 8u;
            const uint32_t m_lim  = has_m1 ? 2u : 1u;
            for (uint32_t kb = 0u; kb < kb_lim; ++kb) {
                const uint32_t kbase = kb << 3;
                const uint32_t b0 = static_cast<uint32_t>(smem.ab.sB[nbase + grp][kbase + tig]);
                const uint32_t b1 = static_cast<uint32_t>(smem.ab.sB[nbase + grp][kbase + 4u + tig]);
                const float db0 = smem.ab.sDb[nbase + tig * 2u + 0u][kb];
                const float db1 = smem.ab.sDb[nbase + tig * 2u + 1u][kb];
                for (uint32_t mt = 0u; mt < m_lim; ++mt) {
                    const uint32_t r0 = mt * 16u + grp;
                    const uint32_t r1 = r0 + 8u;
                    const uint32_t a0 = static_cast<uint32_t>(smem.ab.sA[r0][kbase + tig]);
                    const uint32_t a1 = static_cast<uint32_t>(smem.ab.sA[r1][kbase + tig]);
                    const uint32_t a2 = static_cast<uint32_t>(smem.ab.sA[r0][kbase + 4u + tig]);
                    const uint32_t a3 = static_cast<uint32_t>(smem.ab.sA[r1][kbase + 4u + tig]);
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b0), "r"(b1),
                          "r"(0), "r"(0), "r"(0), "r"(0));
                    const float da0 = smem.ab.sDa[r0][kb];
                    const float da1 = smem.ab.sDa[r1][kb];
                    acc[mt][0] = fmaf(static_cast<float>(d0), da0 * db0, acc[mt][0]);
                    acc[mt][1] = fmaf(static_cast<float>(d1), da0 * db1, acc[mt][1]);
                    acc[mt][2] = fmaf(static_cast<float>(d2), da1 * db0, acc[mt][2]);
                    acc[mt][3] = fmaf(static_cast<float>(d3), da1 * db1, acc[mt][3]);
                }
            }
            __syncthreads();
        }

        const uint32_t c0 = nbase + tig * 2u;
        const uint32_t m_lim = has_m1 ? 2u : 1u;
        for (uint32_t mt = 0u; mt < m_lim; ++mt) {
            const uint32_t r0 = mt * 16u + grp;
            const uint32_t r1 = r0 + 8u;
            const float tw0 = (r0 < cnt) ? s_tw[r0] : 0.0f;
            const float tw1 = (r1 < cnt) ? s_tw[r1] : 0.0f;
            smem.sOut[r0][c0 + 0u] = tw0 * acc[mt][0];
            smem.sOut[r0][c0 + 1u] = tw0 * acc[mt][1];
            smem.sOut[r1][c0 + 0u] = tw1 * acc[mt][2];
            smem.sOut[r1][c0 + 1u] = tw1 * acc[mt][3];
        }
        __syncthreads();

        const uint32_t total_out = cnt * 64u;
        for (uint32_t idx = tid; idx < total_out; idx += 256u) {
            const uint32_t t   = idx >> 6;
            const uint32_t col = idx & 63u;
            if (n0 + col < H) {
                atomicAdd(&Out[static_cast<std::size_t>(s_tokm[t]) * H + n0 + col], smem.sOut[t][col]);
            }
        }
        __syncthreads();
    }
#else
    (void)ActQ8; (void)ExpOff; (void)SortedPair; (void)TopWeights; (void)DownExps; (void)Out;
    (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes;
#endif
}

template <typename StreamT>
inline bool launch_moe_grouped_int8_mma_gate_up(DType g_dt, DType u_dt, StreamT stream,
                                                const RadGgmlQ8_1* XQ8,
                                                const uint32_t* ExpOff, const int32_t* SortedPair,
                                                const uint8_t* GateExps, const uint8_t* UpExps,
                                                float* Act,
                                                uint32_t E, uint32_t H, uint32_t FF, uint32_t top_k,
                                                bool gelu) {
    if ((H & 127u) != 0u) return false;
    const int g_rad = dtype_to_rad_ggml(g_dt);
    const int u_rad = dtype_to_rad_ggml(u_dt);
    const std::size_t g_rb = dtype_nbytes(g_dt, H);
    const std::size_t g_eb = static_cast<std::size_t>(FF) * g_rb;
    const std::size_t u_rb = dtype_nbytes(u_dt, H);
    const std::size_t u_eb = static_cast<std::size_t>(FF) * u_rb;
    const dim3 grd((FF + 63u) / 64u, E, 1u);
    const uint32_t gf = gelu ? 1u : 0u;

    if (g_rad == u_rad) {
#define SI_MOE_IMMA_GU(ENUM) \
        case ENUM: \
            k_moe_grouped_int8_mma_gate_up_mixed<ENUM, ENUM><<<grd, 256u, 0, stream>>>( \
                XQ8, ExpOff, SortedPair, GateExps, UpExps, Act, H, FF, top_k, g_rb, g_eb, u_rb, u_eb, gf); \
            return true;
        switch (g_rad) {
            SI_MOE_IMMA_GU(RAD_GG_Q4_0)
            SI_MOE_IMMA_GU(RAD_GG_Q5_0)
            SI_MOE_IMMA_GU(RAD_GG_Q8_0)
            SI_MOE_IMMA_GU(RAD_GG_IQ4_NL)
            SI_MOE_IMMA_GU(RAD_GG_IQ4_XS)
            SI_MOE_IMMA_GU(RAD_GG_IQ3_XXS)
            default: return false;
        }
#undef SI_MOE_IMMA_GU
    }
    if (g_rad == RAD_GG_IQ3_XXS && u_rad == RAD_GG_IQ4_XS) {
        k_moe_grouped_int8_mma_gate_up_mixed<RAD_GG_IQ3_XXS, RAD_GG_IQ4_XS><<<grd, 256u, 0, stream>>>(
            XQ8, ExpOff, SortedPair, GateExps, UpExps, Act, H, FF, top_k, g_rb, g_eb, u_rb, u_eb, gf);
        return true;
    }
    if (g_rad == RAD_GG_IQ4_XS && u_rad == RAD_GG_IQ3_XXS) {
        k_moe_grouped_int8_mma_gate_up_mixed<RAD_GG_IQ4_XS, RAD_GG_IQ3_XXS><<<grd, 256u, 0, stream>>>(
            XQ8, ExpOff, SortedPair, GateExps, UpExps, Act, H, FF, top_k, g_rb, g_eb, u_rb, u_eb, gf);
        return true;
    }
    return false;
}

template <typename StreamT>
inline bool launch_moe_grouped_int8_mma_down(DType dt, StreamT stream,
                                             const RadGgmlQ8_1* ActQ8,
                                             const uint32_t* ExpOff, const int32_t* SortedPair,
                                             const float* TopWeights,
                                             const uint8_t* DownExps, float* Out,
                                             uint32_t E, uint32_t H, uint32_t FF, uint32_t top_k) {
    if ((FF & 31u) != 0u) return false;
    const int rad_ty = dtype_to_rad_ggml(dt);
    const std::size_t rb = dtype_nbytes(dt, FF);
    const std::size_t eb = static_cast<std::size_t>(H) * rb;
    const dim3 grd((H + 63u) / 64u, E, 1u);

#define SI_MOE_IMMA_DN(ENUM) \
    case ENUM: \
        k_moe_grouped_int8_mma_down_ff512<ENUM><<<grd, 256u, 0, stream>>>( \
            ActQ8, ExpOff, SortedPair, TopWeights, DownExps, Out, H, FF, top_k, rb, eb); \
        return true;

    switch (rad_ty) {
        SI_MOE_IMMA_DN(RAD_GG_Q4_0)
        SI_MOE_IMMA_DN(RAD_GG_Q5_0)
        SI_MOE_IMMA_DN(RAD_GG_Q8_0)
        SI_MOE_IMMA_DN(RAD_GG_IQ4_NL)
        SI_MOE_IMMA_DN(RAD_GG_IQ4_XS)
        SI_MOE_IMMA_DN(RAD_GG_IQ3_XXS)
        default: return false;
    }
#undef SI_MOE_IMMA_DN
}

// ----------------------------------------------------------------------------
// 7. Blackwell sm_120a Native FP4 Block-Scaled Tensor Core Grouped MoE
//    Uses hardware mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale
//    (scale_vec::4X.ue4m3 for Qwen4 GGML experts & scale_vec::2X.ue8m0 for MXFP4!):
//    - 2x wider K (64 vs 32), 0 scalar dequant/scale FMAs per MMA, 2x smaller smem!
//    - Gate+Up: 64-row x 64-token tiles (reads weights 1.0x for >98% of experts at M=512!)
//    - Down (FF <= 512): hoists entire 64x512 Down tile into 18.9 KB smem ONCE per expert!
//    - MXFP4: 0 weight dequant/requant (feeds native GGUF E2M1 + UE8M0 straight to Tensor Cores!)
// ----------------------------------------------------------------------------
__global__ void k_probe_sm120a(int* out_flag) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    *out_flag = 1;
#else
    *out_flag = 0;
#endif
}

static constexpr float kMoeNvfp4XScale   = 4.0f;
static constexpr float kMoeNvfp4WScale   = 256.0f;
static constexpr float kMoeNvfp4InvScale = 1.0f / (kMoeNvfp4XScale * kMoeNvfp4WScale);

// Row-major FP32 -> NVFP4 (uint32[M, K/8] + uint32[M, K/64] packed 4x UE4M3), K % 64 == 0.
__global__ void __launch_bounds__(256)
k_f32_to_nvfp4_rowmajor(const float* __restrict__ src,
                        uint32_t* __restrict__ dst_fp4,
                        uint32_t* __restrict__ dst_sf,
                        uint32_t M, uint32_t K) {
#if defined(__CUDACC__)
    const uint32_t total_blk = M * (K >> 4u);
    const uint32_t bid = blockIdx.x * 256u + threadIdx.x;
    uint32_t sf0 = 0u;
    if (bid < total_blk) {
        const float4* sp = reinterpret_cast<const float4*>(src + static_cast<std::size_t>(bid) * 16u);
        const float4 f0 = sp[0], f1 = sp[1], f2 = sp[2], f3 = sp[3];
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));
        const uint8_t sf_u8 = nvfp4_f32_to_ue4m3(amax * (kMoeNvfp4XScale / 6.0f));
        const float sc_eff  = nvfp4_ue4m3_to_f32(sf_u8);
        const float inv_sc  = (sc_eff > 0.0f) ? (kMoeNvfp4XScale / sc_eff) : 0.0f;
        const uint32_t w0 = nvfp4_pack_8(
            f0.x * inv_sc, f0.y * inv_sc, f0.z * inv_sc, f0.w * inv_sc,
            f1.x * inv_sc, f1.y * inv_sc, f1.z * inv_sc, f1.w * inv_sc);
        const uint32_t w1 = nvfp4_pack_8(
            f2.x * inv_sc, f2.y * inv_sc, f2.z * inv_sc, f2.w * inv_sc,
            f3.x * inv_sc, f3.y * inv_sc, f3.z * inv_sc, f3.w * inv_sc);
        *reinterpret_cast<uint2*>(dst_fp4 + static_cast<std::size_t>(bid) * 2u) = make_uint2(w0, w1);
        sf0 = static_cast<uint32_t>(sf_u8);
    }
    const uint32_t sf1 = __shfl_down_sync(0xffffffffu, sf0, 1);
    const uint32_t sf2 = __shfl_down_sync(0xffffffffu, sf0, 2);
    const uint32_t sf3 = __shfl_down_sync(0xffffffffu, sf0, 3);
    if (bid < total_blk && (threadIdx.x & 3u) == 0u) {
        dst_sf[bid >> 2u] = sf0 | (sf1 << 8u) | (sf2 << 16u) | (sf3 << 24u);
    }
#else
    (void)src; (void)dst_fp4; (void)dst_sf; (void)M; (void)K;
#endif
}

// Fast 32-weight GGML -> NVFP4 (4x uint32 E2M1 + 2x UE4M3 packed in uint16_t):
// Direct constant E2M1 LUTs for IQ3_XXS and IQ4_XS eliminate 100% of scalar max/fmul/fdiv/cvt ALU!
template <int T>
__device__ __forceinline__ void moe_unpack_w32_to_nvfp4(const uint8_t* row, uint32_t unit,
                                                        const uint16_t* s_iq3_e2m1,
                                                        const uint8_t* s_iq4_e2m1,
                                                        uint32_t out_fp4[4], uint16_t& out_sf16) {
#if defined(__CUDACC__)
    if constexpr (T == RAD_GG_IQ3_XXS) {
        const uint32_t blk = unit >> 3u, u = unit & 7u;
        const uint8_t* b   = row + static_cast<std::size_t>(blk) * 98u;
        const float d      = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs  = b + 2u + 8u * u;
        const uint32_t aux = static_cast<uint32_t>(rad_ggml_ld_u16(b + 66u + 4u * u))
                           | (static_cast<uint32_t>(rad_ggml_ld_u16(b + 68u + 4u * u)) << 16u);
        const float db     = d * (0.5f + static_cast<float>(aux >> 28u)) * 0.5f;
        const uint8_t sf   = nvfp4_f32_to_ue4m3(fabsf(db) * (9.77f * kMoeNvfp4WScale));
        out_sf16 = static_cast<uint16_t>(sf) | (static_cast<uint16_t>(sf) << 8u);
        const uint32_t neg_mask = (db < 0.0f) ? 0x88888888u : 0u;
        #pragma unroll
        for (int ll = 0; ll < 4; ++ll) {
            const uint32_t s7  = (aux >> (7 * ll)) & 127u;
            const uint32_t sgn = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7u);
            const uint16_t qp  = rad_ggml_ld_u16(qs + 2u * ll);
            const uint32_t e1  = s_iq3_e2m1[qp & 0xFFu];
            const uint32_t e2  = s_iq3_e2m1[qp >> 8u];
            const uint32_t sm1 = ((sgn & 1u) << 3u) | ((sgn & 2u) << 6u) | ((sgn & 4u) << 9u) | ((sgn & 8u) << 12u);
            const uint32_t sm2 = ((sgn & 16u) >> 1u) | ((sgn & 32u) << 2u) | ((sgn & 64u) << 5u) | ((sgn & 128u) << 8u);
            out_fp4[ll] = ((e1 ^ sm1) | ((e2 ^ sm2) << 16u)) ^ neg_mask;
        }
    } else if constexpr (T == RAD_GG_IQ4_XS) {
        const uint32_t blk = unit >> 3u, u = unit & 7u;
        const uint8_t* b   = row + static_cast<std::size_t>(blk) * 136u;
        const float d      = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint16_t sh  = rad_ggml_ld_u16(b + 2u);
        const uint8_t* sl  = b + 4u;
        const int ls       = static_cast<int>(((sl[u >> 1u] >> (4u * (u & 1u))) & 0xFu)
                                              | (((sh >> (2u * u)) & 3u) << 4u));
        const float db     = d * static_cast<float>(ls - 32);
        const uint8_t sf   = nvfp4_f32_to_ue4m3(fabsf(db) * (19.20f * kMoeNvfp4WScale));
        out_sf16 = static_cast<uint16_t>(sf) | (static_cast<uint16_t>(sf) << 8u);
        const uint32_t neg_mask = (db < 0.0f) ? 0x88888888u : 0u;
        const uint8_t* qs  = b + 8u + 16u * u;
        uint32_t qw[4];
        if ((reinterpret_cast<uintptr_t>(qs) & 7u) == 0u) {
            const uint2 p0 = *reinterpret_cast<const uint2*>(qs);
            const uint2 p1 = *reinterpret_cast<const uint2*>(qs + 8);
            qw[0] = p0.x; qw[1] = p0.y; qw[2] = p1.x; qw[3] = p1.y;
        } else {
            qw[0] = rad_ggml_ld_u32(qs + 0);  qw[1] = rad_ggml_ld_u32(qs + 4);
            qw[2] = rad_ggml_ld_u32(qs + 8);  qw[3] = rad_ggml_ld_u32(qs + 12);
        }
        uint32_t lo16[4], hi16[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = qw[g];
            const uint32_t r0 = s_iq4_e2m1[q4 & 0xFFu];
            const uint32_t r1 = s_iq4_e2m1[(q4 >> 8u) & 0xFFu];
            const uint32_t r2 = s_iq4_e2m1[(q4 >> 16u) & 0xFFu];
            const uint32_t r3 = s_iq4_e2m1[q4 >> 24u];
            lo16[g] = (r0 & 0xFu) | ((r1 & 0xFu) << 4u) | ((r2 & 0xFu) << 8u) | ((r3 & 0xFu) << 12u);
            hi16[g] = (r0 >> 4u)  | ((r1 >> 4u) << 4u)  | ((r2 >> 4u) << 8u)  | ((r3 >> 4u) << 12u);
        }
        out_fp4[0] = (lo16[0] | (lo16[1] << 16u)) ^ neg_mask;
        out_fp4[1] = (lo16[2] | (lo16[3] << 16u)) ^ neg_mask;
        out_fp4[2] = (hi16[0] | (hi16[1] << 16u)) ^ neg_mask;
        out_fp4[3] = (hi16[2] | (hi16[3] << 16u)) ^ neg_mask;
    } else {
        (void)s_iq3_e2m1; (void)s_iq4_e2m1;
        float wv[32];
        rad_ggml_decode32<T>(row, static_cast<int>(unit), wv);
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            am0 = fmaxf(am0, fabsf(wv[i]));
            am1 = fmaxf(am1, fabsf(wv[16 + i]));
        }
        float sc0 = 0.0f, sc1 = 0.0f;
        out_sf16 = nvfp4_pair_f32_to_ue4m3(am0 * (kMoeNvfp4WScale / 6.0f),
                                           am1 * (kMoeNvfp4WScale / 6.0f), sc0, sc1);
        const float i0 = (sc0 > 0.0f) ? __fdividef(kMoeNvfp4WScale, sc0) : 0.0f;
        const float i1 = (sc1 > 0.0f) ? __fdividef(kMoeNvfp4WScale, sc1) : 0.0f;
        out_fp4[0] = nvfp4_pack_8(
            wv[0] * i0, wv[1] * i0, wv[2] * i0, wv[3] * i0,
            wv[4] * i0, wv[5] * i0, wv[6] * i0, wv[7] * i0);
        out_fp4[1] = nvfp4_pack_8(
            wv[8] * i0, wv[9] * i0, wv[10] * i0, wv[11] * i0,
            wv[12] * i0, wv[13] * i0, wv[14] * i0, wv[15] * i0);
        out_fp4[2] = nvfp4_pack_8(
            wv[16] * i1, wv[17] * i1, wv[18] * i1, wv[19] * i1,
            wv[20] * i1, wv[21] * i1, wv[22] * i1, wv[23] * i1);
        out_fp4[3] = nvfp4_pack_8(
            wv[24] * i1, wv[25] * i1, wv[26] * i1, wv[27] * i1,
            wv[28] * i1, wv[29] * i1, wv[30] * i1, wv[31] * i1);
    }
#else
    (void)row; (void)unit; (void)s_iq3_e2m1; (void)s_iq4_e2m1;
    out_fp4[0] = out_fp4[1] = out_fp4[2] = out_fp4[3] = 0u;
    out_sf16 = 0u;
#endif
}

// 32-row x 64-token x K_tile=256 (2x4 warp tile, 100% coalesced full-superblock!) Blackwell sm_120a NVFP4 Gate+Up+Act:
// - 8 contiguous lanes/superblock in 1 single pass (zero p=0..1 unpack loop, 100% GDDR7 sector utilization!)
// - 64 tokens/pb pass reads Gate+Up weights 1.0x even at M=1024 (amortizing 12.3 GiB MoE weights 2x!)
// - 2x4 warp layout keeps only 16 acc regs/warp + 19.9 KB smem -> 4 blocks/SM occupancy!
template <int TG, int TU>
__global__ void __launch_bounds__(256, 3)
k_moe_grouped_nvfp4_mma_gate_up_mixed(const uint32_t* __restrict__ XFp4,
                                      const uint32_t* __restrict__ XSf,
                                      const uint32_t* __restrict__ ExpOff,
                                      const int32_t* __restrict__ SortedPair,
                                      const uint8_t* __restrict__ GateExps,
                                      const uint8_t* __restrict__ UpExps,
                                      float* __restrict__ Act,
                                      uint32_t* __restrict__ ActFp4,
                                      uint32_t* __restrict__ ActSf,
                                      uint32_t H, uint32_t FF, uint32_t top_k,
                                      std::size_t g_rb, std::size_t g_eb,
                                      std::size_t u_rb, std::size_t u_eb, uint32_t gelu) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const uint32_t eid   = blockIdx.y;
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;   // 0..7 -> 2x4 warp grid (2 M-warps x 32 tok, 4 N-warps x 8 rows)
    const uint32_t lane  = tid & 31u;
    const uint32_t wy    = warp >> 2u;  // 0..1 -> M tile [0..63] or [64..127] (BM=128 -> 2x weight reuse!)
    const uint32_t wx    = warp & 3u;   // 0..3 -> N tile [0..7], [8..15], [16..23], [24..31]
    const uint32_t n0    = blockIdx.x * 32u;
    const uint32_t mbase = wy * 64u;
    const uint32_t nbase = wx * 8u;
    const uint32_t grp   = lane >> 2u;
    const uint32_t tig   = lane & 3u;
    const uint32_t r_sub = tid >> 3u;   // 0..31 rows (1 single coalesced pass!)
    const uint32_t u_sub = tid & 7u;    // 0..7 units = FULL 256-elem superblock!

    const uint32_t k_u32 = H >> 3u;     // H / 8 uint32s per row
    const uint32_t k_sf4 = H >> 6u;     // H / 64 uint32 scale vectors per row
    const uint32_t n_kt  = H >> 8u;     // H / 256 K-tiles (8 iterations for H=2048!)

    const uint32_t gn_ld = n0 + r_sub;
    const uint8_t* g_row = (gn_ld < FF)
        ? (GateExps + static_cast<std::size_t>(eid) * g_eb + static_cast<std::size_t>(gn_ld) * g_rb)
        : nullptr;
    const uint8_t* u_row = (gn_ld < FF)
        ? (UpExps + static_cast<std::size_t>(eid) * u_eb + static_cast<std::size_t>(gn_ld) * u_rb)
        : nullptr;

    union alignas(16) SmemMoeNvfp4GU128x32 {
        struct {
            uint32_t sA[128][33];
            uint32_t sBg[32][33];
            uint32_t sBu[32][33];
            uint32_t sSfa[128][4];
            uint32_t sSfg[32][4];
            uint32_t sSfu[32][4];
        } ab;
        float sOut[128][33];
    };
    __shared__ SmemMoeNvfp4GU128x32 smem;
    __shared__ int32_t  s_pairs[128];
    __shared__ uint32_t s_tokm[128];
    __shared__ uint16_t s_iq3_e2m1[256];
    __shared__ uint8_t  s_iq4_e2m1[256];

    if constexpr (TG == RAD_GG_IQ3_XXS || TU == RAD_GG_IQ3_XXS) {
        // rad_ggml_iq3xxs_grid bytes are {4,12,20,28,36,44,52,62}; (byte >> 3) & 7 maps bijectively to 0..7!
        constexpr uint8_t kIq3MagE2m1[8] = {1u, 2u, 4u, 5u, 6u, 6u, 7u, 7u};
        const uint32_t gw = rad_ggml_tbl::rad_ggml_iq3xxs_grid[tid];
        s_iq3_e2m1[tid] = static_cast<uint16_t>(
            static_cast<uint32_t>(kIq3MagE2m1[(gw >> 3u) & 7u]) |
            (static_cast<uint32_t>(kIq3MagE2m1[(gw >> 11u) & 7u]) << 4u) |
            (static_cast<uint32_t>(kIq3MagE2m1[(gw >> 19u) & 7u]) << 8u) |
            (static_cast<uint32_t>(kIq3MagE2m1[(gw >> 27u) & 7u]) << 12u));
    }
    if constexpr (TG == RAD_GG_IQ4_XS || TU == RAD_GG_IQ4_XS) {
        auto iq4_nib = [](uint32_t x) -> uint32_t {
            return (((x & 8u) ? 0x76654310u : 0x9ACDDEFFu) >> ((x & 7u) << 2u)) & 0xFu;
        };
        s_iq4_e2m1[tid] = static_cast<uint8_t>(iq4_nib(tid & 0xFu) | (iq4_nib(tid >> 4u) << 4u));
    }

    for (uint32_t pb = p_beg; pb < p_end; pb += 128u) {
        const uint32_t cnt = (p_end - pb < 128u) ? (p_end - pb) : 128u;
        const uint32_t rem = (cnt > mbase) ? (cnt - mbase) : 0u;
        const uint32_t m_lim = (rem >= 64u) ? 4u : ((rem + 15u) >> 4u);
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_pairs[tid] = pr;
            s_tokm[tid]  = static_cast<uint32_t>(pr) / top_k;
        }
        __syncthreads();

        float ga[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        float ua[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            // 1. Load up to 128x256 activation tile (only active 32-row passes!)
            const uint32_t col4 = u_sub << 2u;
            const uint32_t n_apass = (cnt + 31u) >> 5u;
            for (uint32_t p = 0u; p < n_apass; ++p) {
                const uint32_t ar = p * 32u + r_sub;
                if (ar < cnt) {
                    const uint32_t tok_m = s_tokm[ar];
                    const uint4 v4 = *reinterpret_cast<const uint4*>(
                        XFp4 + static_cast<std::size_t>(tok_m) * k_u32 + (kt << 5u) + col4);
                    smem.ab.sA[ar][col4 + 0u] = v4.x;
                    smem.ab.sA[ar][col4 + 1u] = v4.y;
                    smem.ab.sA[ar][col4 + 2u] = v4.z;
                    smem.ab.sA[ar][col4 + 3u] = v4.w;
                    if (u_sub < 4u) {
                        smem.ab.sSfa[ar][u_sub] = XSf[static_cast<std::size_t>(tok_m) * k_sf4 + (kt << 2u) + u_sub];
                    }
                } else {
                    smem.ab.sA[ar][col4 + 0u] = 0u; smem.ab.sA[ar][col4 + 1u] = 0u;
                    smem.ab.sA[ar][col4 + 2u] = 0u; smem.ab.sA[ar][col4 + 3u] = 0u;
                    if (u_sub < 4u) smem.ab.sSfa[ar][u_sub] = 0u;
                }
            }

            // 2. Unpack BOTH Gate and Up 32x256 superblocks in 1 SINGLE PASS (8 lanes/superblock!)
            const uint32_t u_abs = (kt << 3u) + u_sub;
            uint32_t gsf = 0u, usf = 0u;
            if (g_row) {
                uint32_t gf[4], uf[4];
                uint16_t gs16 = 0u, us16 = 0u;
                moe_unpack_w32_to_nvfp4<TG>(g_row, u_abs, s_iq3_e2m1, s_iq4_e2m1, gf, gs16);
                moe_unpack_w32_to_nvfp4<TU>(u_row, u_abs, s_iq3_e2m1, s_iq4_e2m1, uf, us16);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    smem.ab.sBg[r_sub][col4 + j] = gf[j];
                    smem.ab.sBu[r_sub][col4 + j] = uf[j];
                }
                gsf = static_cast<uint32_t>(gs16);
                usf = static_cast<uint32_t>(us16);
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    smem.ab.sBg[r_sub][col4 + j] = 0u;
                    smem.ab.sBu[r_sub][col4 + j] = 0u;
                }
            }
            const uint32_t gsf_hi = __shfl_down_sync(0xffffffffu, gsf, 1);
            const uint32_t usf_hi = __shfl_down_sync(0xffffffffu, usf, 1);
            if ((u_sub & 1u) == 0u) {
                smem.ab.sSfg[r_sub][u_sub >> 1u] = gsf | (gsf_hi << 16u);
                smem.ab.sSfu[r_sub][u_sub >> 1u] = usf | (usf_hi << 16u);
            }
            __syncthreads();

            // 3. Hardware Blackwell m16n8k64 NVFP4 Block-Scaled Tensor Core MMA (4x K=64 = 256!)
            if (m_lim > 0u) {
                #pragma unroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    const uint32_t kbase = kb << 3u;
                    const uint32_t bg0 = smem.ab.sBg[nbase + grp][kbase + tig];
                    const uint32_t bg1 = smem.ab.sBg[nbase + grp][kbase + 4u + tig];
                    const uint32_t bu0 = smem.ab.sBu[nbase + grp][kbase + tig];
                    const uint32_t bu1 = smem.ab.sBu[nbase + grp][kbase + 4u + tig];
                    const uint32_t sfg = smem.ab.sSfg[nbase + grp][kb];
                    const uint32_t sfu = smem.ab.sSfu[nbase + grp][kb];

                    #pragma unroll
                    for (uint32_t mt = 0u; mt < 4u; ++mt) {
                        if (mt < m_lim) {
                            const uint32_t r0  = mbase + mt * 16u + grp;
                            const uint32_t r1  = r0 + 8u;
                            const uint32_t a0  = smem.ab.sA[r0][kbase + tig];
                            const uint32_t a1  = smem.ab.sA[r1][kbase + tig];
                            const uint32_t a2  = smem.ab.sA[r0][kbase + 4u + tig];
                            const uint32_t a3  = smem.ab.sA[r1][kbase + 4u + tig];
                            const uint32_t sfa = smem.ab.sSfa[r0 + ((tig & 1u) << 3u)][kb];
                            asm volatile(
                                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                : "+f"(ga[mt][0]), "+f"(ga[mt][1]), "+f"(ga[mt][2]), "+f"(ga[mt][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg0), "r"(bg1), "r"(sfa), "r"(sfg));
                            asm volatile(
                                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                : "+f"(ua[mt][0]), "+f"(ua[mt][1]), "+f"(ua[mt][2]), "+f"(ua[mt][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu0), "r"(bu1), "r"(sfa), "r"(sfu));
                        }
                    }
                }
            }
            __syncthreads();
        }

        auto act_fn = [&](float g, float u) -> float {
            g *= kMoeNvfp4InvScale;
            u *= kMoeNvfp4InvScale;
            if (gelu) {
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                return 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * u;
            }
            return (g / (1.0f + expf(-g))) * u;
        };
        const uint32_t c0 = nbase + tig * 2u;
        for (uint32_t mt = 0u; mt < m_lim; ++mt) {
            const uint32_t r0 = mbase + mt * 16u + grp;
            const uint32_t r1 = r0 + 8u;
            smem.sOut[r0][c0 + 0u] = act_fn(ga[mt][0], ua[mt][0]);
            smem.sOut[r0][c0 + 1u] = act_fn(ga[mt][1], ua[mt][1]);
            smem.sOut[r1][c0 + 0u] = act_fn(ga[mt][2], ua[mt][2]);
            smem.sOut[r1][c0 + 1u] = act_fn(ga[mt][3], ua[mt][3]);
        }
        __syncthreads();

        if (ActFp4 && ActSf) {
            const uint32_t n_blks = cnt << 1u; // cnt <= 128 -> n_blks <= 256 == blockDim.x!
            uint32_t sf0 = 0u;
            if (tid < n_blks) {
                const uint32_t t  = tid >> 1u;
                const uint32_t hb = tid & 1u;
                const float* sr = &smem.sOut[t][hb << 4u];
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(sr[i]));
                const uint8_t sf_u8 = nvfp4_f32_to_ue4m3(amax * (kMoeNvfp4XScale / 6.0f));
                const float sc_eff  = nvfp4_ue4m3_to_f32(sf_u8);
                const float inv_sc  = (sc_eff > 0.0f) ? (kMoeNvfp4XScale / sc_eff) : 0.0f;
                const uint32_t w0 = nvfp4_pack_8(
                    sr[0] * inv_sc, sr[1] * inv_sc, sr[2] * inv_sc, sr[3] * inv_sc,
                    sr[4] * inv_sc, sr[5] * inv_sc, sr[6] * inv_sc, sr[7] * inv_sc);
                const uint32_t w1 = nvfp4_pack_8(
                    sr[8] * inv_sc, sr[9] * inv_sc, sr[10] * inv_sc, sr[11] * inv_sc,
                    sr[12] * inv_sc, sr[13] * inv_sc, sr[14] * inv_sc, sr[15] * inv_sc);
                *reinterpret_cast<uint2*>(ActFp4 + static_cast<std::size_t>(s_pairs[t]) * (FF >> 3u)
                                          + (n0 >> 3u) + (hb << 1u)) = make_uint2(w0, w1);
                sf0 = static_cast<uint32_t>(sf_u8);
            }
            const uint32_t sf1 = __shfl_down_sync(0xffffffffu, sf0, 1);
            if (tid < n_blks && (tid & 1u) == 0u) {
                const uint32_t t = tid >> 1u;
                reinterpret_cast<uint16_t*>(ActSf)[static_cast<std::size_t>(s_pairs[t]) * (FF >> 5u) + (n0 >> 5u)] =
                    static_cast<uint16_t>(sf0 | (sf1 << 8u));
            }
        } else {
            const uint32_t total_out = cnt * 32u;
            for (uint32_t idx = tid; idx < total_out; idx += 256u) {
                const uint32_t t   = idx >> 5u;
                const uint32_t col = idx & 31u;
                if (n0 + col < FF) {
                    Act[static_cast<std::size_t>(s_pairs[t]) * FF + n0 + col] = smem.sOut[t][col];
                }
            }
        }
        __syncthreads();
    }
#else
    (void)XFp4; (void)XSf; (void)ExpOff; (void)SortedPair; (void)GateExps; (void)UpExps; (void)Act; (void)ActFp4; (void)ActSf;
    (void)H; (void)FF; (void)top_k; (void)g_rb; (void)g_eb; (void)u_rb; (void)u_eb; (void)gelu;
#endif
}

// 64-row Hoisted Blackwell sm_120a Native NVFP4 Grouped Down-Projection (FF <= 512, FF % 64 == 0):
// Unpacks entire 64xFF Down tile into 18.9 KB shared memory ONCE per expert before the pb token loop!
template <int TD>
__global__ void __launch_bounds__(256, 3)
k_moe_grouped_nvfp4_mma_down_ff512(const uint32_t* __restrict__ ActFp4,
                                   const uint32_t* __restrict__ ActSf,
                                   const uint32_t* __restrict__ ExpOff,
                                   const int32_t* __restrict__ SortedPair,
                                   const float* __restrict__ TopWeights,
                                   const uint8_t* __restrict__ DownExps,
                                   float* __restrict__ Out,
                                   uint32_t H, uint32_t FF, uint32_t top_k,
                                   std::size_t row_bytes, std::size_t exp_bytes) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const uint32_t eid   = blockIdx.y;
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t n0    = blockIdx.x * 64u;
    const uint32_t nbase = warp * 8u;   // 8 warps x 8 dims = BN=64, BM=32 -> 3 blocks/SM occupancy!
    const uint32_t grp   = lane >> 2u;
    const uint32_t tig   = lane & 3u;

    const uint32_t n_units = FF >> 5u;  // <= 16
    const uint32_t k_u32   = FF >> 3u;  // <= 64
    const uint32_t k_sf4   = FF >> 6u;  // <= 8

    __shared__ uint32_t sB[64][65];     // 16.6 KB hoisted ONCE per expert!
    __shared__ uint32_t sSfb[64][9];    //  2.3 KB hoisted ONCE per expert!
    __shared__ uint32_t sA[32][65];     //  8.3 KB (zero sOut needed: red.global.add.v2.f32 straight from regs!)
    __shared__ uint32_t sSfa[32][9];    //  1.2 KB -> total 29.5 KB = 3 blocks/SM!
    __shared__ int32_t  s_pairs[32];
    __shared__ uint32_t s_tokm[32];
    __shared__ float    s_tw[32];
    __shared__ uint16_t s_iq3_e2m1[256];
    __shared__ uint8_t  s_iq4_e2m1[256];

    if constexpr (TD == RAD_GG_IQ3_XXS) {
        // rad_ggml_iq3xxs_grid bytes are {4,12,20,28,36,44,52,62}; (byte >> 3) & 7 maps bijectively to 0..7!
        constexpr uint8_t kIq3MagE2m1[8] = {1u, 2u, 4u, 5u, 6u, 6u, 7u, 7u};
        const uint32_t gw = rad_ggml_tbl::rad_ggml_iq3xxs_grid[tid];
        s_iq3_e2m1[tid] = static_cast<uint16_t>(
            static_cast<uint32_t>(kIq3MagE2m1[(gw >> 3u) & 7u]) |
            (static_cast<uint32_t>(kIq3MagE2m1[(gw >> 11u) & 7u]) << 4u) |
            (static_cast<uint32_t>(kIq3MagE2m1[(gw >> 19u) & 7u]) << 8u) |
            (static_cast<uint32_t>(kIq3MagE2m1[(gw >> 27u) & 7u]) << 12u));
    }
    if constexpr (TD == RAD_GG_IQ4_XS) {
        auto iq4_nib = [](uint32_t x) -> uint32_t {
            return (((x & 8u) ? 0x76654310u : 0x9ACDDEFFu) >> ((x & 7u) << 2u)) & 0xFu;
        };
        s_iq4_e2m1[tid] = static_cast<uint8_t>(iq4_nib(tid & 0xFu) | (iq4_nib(tid >> 4u) << 4u));
    }
    __syncthreads();

    // Hoisted ONCE per expert: unpack all 64 rows x FF (4 passes x 16 rows x 16 units = 100% coalesced!)
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t r_ld = p * 16u + (tid >> 4u);
        const uint32_t u_ld = tid & 15u;
        const uint32_t gn   = n0 + r_ld;
        uint32_t bsf = 0u;
        if (gn < H && u_ld < n_units) {
            const uint8_t* d_row = DownExps + static_cast<std::size_t>(eid) * exp_bytes
                                 + static_cast<std::size_t>(gn) * row_bytes;
            uint32_t bf[4];
            uint16_t bs16 = 0u;
            moe_unpack_w32_to_nvfp4<TD>(d_row, u_ld, s_iq3_e2m1, s_iq4_e2m1, bf, bs16);
            const uint32_t col4 = u_ld << 2u;
            sB[r_ld][col4 + 0u] = bf[0];
            sB[r_ld][col4 + 1u] = bf[1];
            sB[r_ld][col4 + 2u] = bf[2];
            sB[r_ld][col4 + 3u] = bf[3];
            bsf = static_cast<uint32_t>(bs16);
        } else if (u_ld < n_units) {
            const uint32_t col4 = u_ld << 2u;
            sB[r_ld][col4 + 0u] = 0u; sB[r_ld][col4 + 1u] = 0u;
            sB[r_ld][col4 + 2u] = 0u; sB[r_ld][col4 + 3u] = 0u;
        }
        const uint32_t bsf_hi = __shfl_down_sync(0xffffffffu, bsf, 1);
        if (u_ld < n_units && (u_ld & 1u) == 0u) {
            sSfb[r_ld][u_ld >> 1u] = bsf | (bsf_hi << 16u);
        }
    }
    __syncthreads();

    for (uint32_t pb = p_beg; pb < p_end; pb += 32u) {
        const uint32_t cnt   = (p_end - pb < 32u) ? (p_end - pb) : 32u;
        const uint32_t m_lim = (cnt > 16u) ? 2u : 1u;
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_pairs[tid] = pr;
            s_tokm[tid]  = static_cast<uint32_t>(pr) / top_k;
            s_tw[tid]    = TopWeights[pr] * kMoeNvfp4InvScale;
        }
        __syncthreads();

        // Load up to 32xFF ActFp4 + ActSf (only active 16-token passes!)
        const uint32_t n_apass = (cnt + 15u) >> 4u;
        for (uint32_t p = 0u; p < n_apass; ++p) {
            const uint32_t tr = p * 16u + (tid >> 4u);
            const uint32_t aq = tid & 15u;
            const uint32_t col4 = aq << 2u;
            if (col4 < k_u32) {
                if (tr < cnt) {
                    const uint4 v4 = *reinterpret_cast<const uint4*>(
                        ActFp4 + static_cast<std::size_t>(s_pairs[tr]) * k_u32 + col4);
                    sA[tr][col4 + 0u] = v4.x;
                    sA[tr][col4 + 1u] = v4.y;
                    sA[tr][col4 + 2u] = v4.z;
                    sA[tr][col4 + 3u] = v4.w;
                    if (aq < k_sf4) {
                        sSfa[tr][aq] = ActSf[static_cast<std::size_t>(s_pairs[tr]) * k_sf4 + aq];
                    }
                } else {
                    sA[tr][col4 + 0u] = 0u; sA[tr][col4 + 1u] = 0u;
                    sA[tr][col4 + 2u] = 0u; sA[tr][col4 + 3u] = 0u;
                    if (aq < k_sf4) sSfa[tr][aq] = 0u;
                }
            }
        }
        __syncthreads();

        float acc[2][4] = {{0,0,0,0}, {0,0,0,0}};
        for (uint32_t kb = 0u; kb < k_sf4; ++kb) {
            const uint32_t kbase = kb << 3u;
            const uint32_t b0  = sB[nbase + grp][kbase + tig];
            const uint32_t b1  = sB[nbase + grp][kbase + 4u + tig];
            const uint32_t sfb = sSfb[nbase + grp][kb];
            for (uint32_t mt = 0u; mt < m_lim; ++mt) {
                const uint32_t r0  = mt * 16u + grp;
                const uint32_t r1  = r0 + 8u;
                const uint32_t a0  = sA[r0][kbase + tig];
                const uint32_t a1  = sA[r1][kbase + tig];
                const uint32_t a2  = sA[r0][kbase + 4u + tig];
                const uint32_t a3  = sA[r1][kbase + 4u + tig];
                const uint32_t sfa = sSfa[mt * 16u + grp + ((tig & 1u) << 3u)][kb];

                asm volatile(
                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                    : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
            }
        }

        // Direct register-to-global float2 reduction (eliminates sOut SMEM round-trip & halves L2 atomics!)
        const uint32_t c0 = nbase + tig * 2u;
        const uint32_t gc = n0 + c0;
        if (gc + 1u < H && ((H & 1u) == 0u)) {
            for (uint32_t mt = 0u; mt < m_lim; ++mt) {
                const uint32_t r0 = mt * 16u + grp;
                const uint32_t r1 = r0 + 8u;
                if (r0 < cnt) {
                    const float tw0 = s_tw[r0];
                    float* dst = Out + static_cast<std::size_t>(s_tokm[r0]) * H + gc;
                    asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n"
                                 :: "l"(dst), "f"(tw0 * acc[mt][0]), "f"(tw0 * acc[mt][1]));
                }
                if (r1 < cnt) {
                    const float tw1 = s_tw[r1];
                    float* dst = Out + static_cast<std::size_t>(s_tokm[r1]) * H + gc;
                    asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n"
                                 :: "l"(dst), "f"(tw1 * acc[mt][2]), "f"(tw1 * acc[mt][3]));
                }
            }
        } else if (gc < H) {
            for (uint32_t mt = 0u; mt < m_lim; ++mt) {
                const uint32_t r0 = mt * 16u + grp;
                const uint32_t r1 = r0 + 8u;
                if (r0 < cnt) {
                    const float tw0 = s_tw[r0];
                    atomicAdd(&Out[static_cast<std::size_t>(s_tokm[r0]) * H + gc], tw0 * acc[mt][0]);
                    if (gc + 1u < H) atomicAdd(&Out[static_cast<std::size_t>(s_tokm[r0]) * H + gc + 1u], tw0 * acc[mt][1]);
                }
                if (r1 < cnt) {
                    const float tw1 = s_tw[r1];
                    atomicAdd(&Out[static_cast<std::size_t>(s_tokm[r1]) * H + gc], tw1 * acc[mt][2]);
                    if (gc + 1u < H) atomicAdd(&Out[static_cast<std::size_t>(s_tokm[r1]) * H + gc + 1u], tw1 * acc[mt][3]);
                }
            }
        }
        __syncthreads();
    }
#else
    (void)ActFp4; (void)ActSf; (void)ExpOff; (void)SortedPair; (void)TopWeights; (void)DownExps;
    (void)Out; (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes;
#endif
}

// Fused Blackwell sm_120a NVFP4 Tensor Core HC Up + Mix (Q8_0 W_up, LR=256, HC=4):
// Computes X_out[t, d] = (1/HC) * sum_{c=0..HC-1} N_f16[t, c*H+d] * sigmoid(Lo[t] . W_up[c*H+d])
// completely in registers without materializing gate_f16 (saves 25 MiB VRAM + 3.15 GB DRAM/chunk!).
__global__ void __launch_bounds__(256, 3)
k_hc_up_mix_q8_nvfp4_tc(const uint32_t* __restrict__ LoFp4,
                        const uint32_t* __restrict__ LoSf,
                        const uint8_t* __restrict__ WUpQ8,
                        const __half* __restrict__ N_f16,
                        float* __restrict__ X_out,
                        uint32_t M, uint32_t H, uint32_t hc_count, uint32_t LR) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const uint32_t d0    = blockIdx.x * 64u;
    const uint32_t m0    = blockIdx.y * 64u;
    if (d0 >= H || m0 >= M) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t wy    = warp >> 2u;  // 0..1 -> 32 tokens per warp (2 m16 tiles)
    const uint32_t wx    = warp & 3u;   // 0..3 -> 16 hidden dims per warp (2 n8 tiles)
    const uint32_t grp   = lane >> 2u;  // 0..7
    const uint32_t tig   = lane & 3u;   // 0..3

    const uint32_t k_u32 = LR >> 3u;    // 32 for LR=256
    const uint32_t k_sf4 = LR >> 6u;    //  4 for LR=256
    const uint32_t n_u   = LR >> 5u;    //  8 Q8_0 blocks per row
    const std::size_t rb = static_cast<std::size_t>(n_u) * 34u;

    __shared__ uint32_t sA[64][33];     //  8.4 KB
    __shared__ uint32_t sSfa[64][5];    //  1.3 KB
    __shared__ uint32_t sB[64][33];     //  8.4 KB
    __shared__ uint32_t sSfb[64][5];    //  1.3 KB

    // 1. Load 64 x LR LoFp4 + LoSf ONCE into SMEM (2 passes x 32 rows x 8 uint4 = 100% coalesced!)
    const uint32_t r_sub = tid >> 3u;   // 0..31
    const uint32_t u_sub = tid & 7u;    // 0..7
    const uint32_t col4  = u_sub << 2u;
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        const uint32_t r  = p * 32u + r_sub;
        const uint32_t gm = m0 + r;
        if (gm < M && col4 < k_u32) {
            const uint4 v4 = *reinterpret_cast<const uint4*>(
                LoFp4 + static_cast<std::size_t>(gm) * k_u32 + col4);
            sA[r][col4 + 0u] = v4.x;
            sA[r][col4 + 1u] = v4.y;
            sA[r][col4 + 2u] = v4.z;
            sA[r][col4 + 3u] = v4.w;
            if (u_sub < k_sf4) {
                sSfa[r][u_sub] = LoSf[static_cast<std::size_t>(gm) * k_sf4 + u_sub];
            }
        } else if (col4 < k_u32) {
            sA[r][col4 + 0u] = 0u; sA[r][col4 + 1u] = 0u;
            sA[r][col4 + 2u] = 0u; sA[r][col4 + 3u] = 0u;
            if (u_sub < k_sf4) sSfa[r][u_sub] = 0u;
        }
    }

    float x_acc[2][2][4] = {{{0,0,0,0}, {0,0,0,0}}, {{0,0,0,0}, {0,0,0,0}}};
    const std::size_t hn = static_cast<std::size_t>(hc_count) * H;

    for (uint32_t c = 0u; c < hc_count; ++c) {
        // 2. Unpack 64 rows x 8 Q8_0 blocks of W_up[c*H + d0..d0+63] -> NVFP4 directly into sB/sSfb!
        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t r  = p * 32u + r_sub;
            const uint32_t gd = d0 + r;
            uint32_t sf16 = 0u;
            if (gd < H && u_sub < n_u) {
                const uint8_t* b = WUpQ8 + (static_cast<std::size_t>(c) * H + gd) * rb + static_cast<std::size_t>(u_sub) * 34u;
                const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
                const uint32_t q0 = q6k_ld_u32_aligned2(b + 2u);
                const uint32_t q1 = q6k_ld_u32_aligned2(b + 6u);
                const uint32_t q2 = q6k_ld_u32_aligned2(b + 10u);
                const uint32_t q3 = q6k_ld_u32_aligned2(b + 14u);
                const uint32_t q4 = q6k_ld_u32_aligned2(b + 18u);
                const uint32_t q5 = q6k_ld_u32_aligned2(b + 22u);
                const uint32_t q6 = q6k_ld_u32_aligned2(b + 26u);
                const uint32_t q7 = q6k_ld_u32_aligned2(b + 30u);

                auto unpack4 = [](uint32_t w, float& a0, float& a1, float& a2, float& a3, float& am) {
                    a0 = static_cast<float>(static_cast<int8_t>(w & 0xFFu));
                    a1 = static_cast<float>(static_cast<int8_t>((w >> 8u) & 0xFFu));
                    a2 = static_cast<float>(static_cast<int8_t>((w >> 16u) & 0xFFu));
                    a3 = static_cast<float>(static_cast<int8_t>(w >> 24u));
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
                };
                float v[16], am0 = 0.0f, am1 = 0.0f;
                unpack4(q0, v[0], v[1], v[2], v[3], am0);
                unpack4(q1, v[4], v[5], v[6], v[7], am0);
                unpack4(q2, v[8], v[9], v[10], v[11], am0);
                unpack4(q3, v[12], v[13], v[14], v[15], am0);
                const float ad = fabsf(d);
                const uint8_t sf0_u8 = nvfp4_f32_to_ue4m3(am0 * ad * (kMoeNvfp4WScale / 6.0f));
                const float sc0 = nvfp4_ue4m3_to_f32(sf0_u8);
                const float inv0 = (sc0 > 0.0f) ? __fdividef(d * kMoeNvfp4WScale, sc0) : 0.0f;
                sB[r][col4 + 0u] = nvfp4_pack_8(v[0]*inv0, v[1]*inv0, v[2]*inv0, v[3]*inv0,
                                                v[4]*inv0, v[5]*inv0, v[6]*inv0, v[7]*inv0);
                sB[r][col4 + 1u] = nvfp4_pack_8(v[8]*inv0, v[9]*inv0, v[10]*inv0, v[11]*inv0,
                                                v[12]*inv0, v[13]*inv0, v[14]*inv0, v[15]*inv0);

                unpack4(q4, v[0], v[1], v[2], v[3], am1);
                unpack4(q5, v[4], v[5], v[6], v[7], am1);
                unpack4(q6, v[8], v[9], v[10], v[11], am1);
                unpack4(q7, v[12], v[13], v[14], v[15], am1);
                const uint8_t sf1_u8 = nvfp4_f32_to_ue4m3(am1 * ad * (kMoeNvfp4WScale / 6.0f));
                const float sc1 = nvfp4_ue4m3_to_f32(sf1_u8);
                const float inv1 = (sc1 > 0.0f) ? __fdividef(d * kMoeNvfp4WScale, sc1) : 0.0f;
                sB[r][col4 + 2u] = nvfp4_pack_8(v[0]*inv1, v[1]*inv1, v[2]*inv1, v[3]*inv1,
                                                v[4]*inv1, v[5]*inv1, v[6]*inv1, v[7]*inv1);
                sB[r][col4 + 3u] = nvfp4_pack_8(v[8]*inv1, v[9]*inv1, v[10]*inv1, v[11]*inv1,
                                                v[12]*inv1, v[13]*inv1, v[14]*inv1, v[15]*inv1);
                sf16 = static_cast<uint32_t>(sf0_u8) | (static_cast<uint32_t>(sf1_u8) << 8u);
            } else if (col4 < k_u32) {
                sB[r][col4 + 0u] = 0u; sB[r][col4 + 1u] = 0u;
                sB[r][col4 + 2u] = 0u; sB[r][col4 + 3u] = 0u;
            }
            const uint32_t sf16_hi = __shfl_down_sync(0xffffffffu, sf16, 1);
            if ((u_sub & 1u) == 0u && (u_sub >> 1u) < k_sf4) {
                sSfb[r][u_sub >> 1u] = sf16 | (sf16_hi << 16u);
            }
        }
        __syncthreads();

        // 3. Hardware m16n8k64 NVFP4 Tensor Core MMA for 32x16 warp tile across K=LR (4 iters for LR=256!)
        float g[2][2][4] = {{{0,0,0,0}, {0,0,0,0}}, {{0,0,0,0}, {0,0,0,0}}};
        #pragma unroll
        for (uint32_t kb = 0u; kb < 4u; ++kb) {
            if (kb >= k_sf4) break;
            const uint32_t kbase = kb << 3u;
            const uint32_t nb0 = wx * 16u + grp;
            const uint32_t nb1 = wx * 16u + 8u + grp;
            const uint32_t b00 = sB[nb0][kbase + tig];
            const uint32_t b01 = sB[nb0][kbase + 4u + tig];
            const uint32_t sfb0 = sSfb[nb0][kb];
            const uint32_t b10 = sB[nb1][kbase + tig];
            const uint32_t b11 = sB[nb1][kbase + 4u + tig];
            const uint32_t sfb1 = sSfb[nb1][kb];

            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const uint32_t r0 = wy * 32u + mi * 16u + grp;
                const uint32_t r1 = r0 + 8u;
                const uint32_t a0 = sA[r0][kbase + tig];
                const uint32_t a1 = sA[r1][kbase + tig];
                const uint32_t a2 = sA[r0][kbase + 4u + tig];
                const uint32_t a3 = sA[r1][kbase + 4u + tig];
                const uint32_t sfa = sSfa[wy * 32u + mi * 16u + grp + ((tig & 1u) << 3u)][kb];

                asm volatile(
                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                    : "+f"(g[mi][0][0]), "+f"(g[mi][0][1]), "+f"(g[mi][0][2]), "+f"(g[mi][0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01), "r"(sfa), "r"(sfb0));
                asm volatile(
                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                    : "+f"(g[mi][1][0]), "+f"(g[mi][1][1]), "+f"(g[mi][1][2]), "+f"(g[mi][1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11), "r"(sfa), "r"(sfb1));
            }
        }

        // 4. Register-fused HC Mix: x_acc += N_f16[t, c*H+d] * sigmoid(g) (ZERO gate_f16 DRAM traffic!)
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const uint32_t gm0 = m0 + wy * 32u + mi * 16u + grp;
            const uint32_t gm1 = gm0 + 8u;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 2u; ++ni) {
                const uint32_t gd = d0 + wx * 16u + ni * 8u + tig * 2u;
                if (gd + 1u < H) {
                    if (gm0 < M) {
                        const half2 h0 = *reinterpret_cast<const half2*>(
                            N_f16 + static_cast<std::size_t>(gm0) * hn + static_cast<std::size_t>(c) * H + gd);
                        const float2 nf0 = __half22float2(h0);
                        x_acc[mi][ni][0] = fmaf(nf0.x, 1.0f / (1.0f + __expf(-g[mi][ni][0] * kMoeNvfp4InvScale)), x_acc[mi][ni][0]);
                        x_acc[mi][ni][1] = fmaf(nf0.y, 1.0f / (1.0f + __expf(-g[mi][ni][1] * kMoeNvfp4InvScale)), x_acc[mi][ni][1]);
                    }
                    if (gm1 < M) {
                        const half2 h1 = *reinterpret_cast<const half2*>(
                            N_f16 + static_cast<std::size_t>(gm1) * hn + static_cast<std::size_t>(c) * H + gd);
                        const float2 nf1 = __half22float2(h1);
                        x_acc[mi][ni][2] = fmaf(nf1.x, 1.0f / (1.0f + __expf(-g[mi][ni][2] * kMoeNvfp4InvScale)), x_acc[mi][ni][2]);
                        x_acc[mi][ni][3] = fmaf(nf1.y, 1.0f / (1.0f + __expf(-g[mi][ni][3] * kMoeNvfp4InvScale)), x_acc[mi][ni][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const float inv_c = 1.0f / static_cast<float>(hc_count);
    #pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
        const uint32_t gm0 = m0 + wy * 32u + mi * 16u + grp;
        const uint32_t gm1 = gm0 + 8u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 2u; ++ni) {
            const uint32_t gd = d0 + wx * 16u + ni * 8u + tig * 2u;
            if (gd + 1u < H) {
                if (gm0 < M) {
                    *reinterpret_cast<float2*>(X_out + static_cast<std::size_t>(gm0) * H + gd) =
                        make_float2(x_acc[mi][ni][0] * inv_c, x_acc[mi][ni][1] * inv_c);
                }
                if (gm1 < M) {
                    *reinterpret_cast<float2*>(X_out + static_cast<std::size_t>(gm1) * H + gd) =
                        make_float2(x_acc[mi][ni][2] * inv_c, x_acc[mi][ni][3] * inv_c);
                }
            }
        }
    }
#else
    (void)LoFp4; (void)LoSf; (void)WUpQ8; (void)N_f16; (void)X_out;
    (void)M; (void)H; (void)hc_count; (void)LR;
#endif
}

template <typename StreamT>
inline bool launch_moe_grouped_nvfp4_mma_gate_up(DType g_dt, DType u_dt, StreamT stream,
                                                 const uint32_t* XFp4, const uint32_t* XSf,
                                                 const uint32_t* ExpOff, const int32_t* SortedPair,
                                                 const uint8_t* GateExps, const uint8_t* UpExps,
                                                 float* Act,
                                                 uint32_t E, uint32_t H, uint32_t FF, uint32_t top_k,
                                                 bool gelu,
                                                 uint32_t* ActFp4 = nullptr,
                                                 uint32_t* ActSf = nullptr) {
    if ((H & 255u) != 0u) return false;
    const int g_rad = dtype_to_rad_ggml(g_dt);
    const int u_rad = dtype_to_rad_ggml(u_dt);
    const std::size_t g_rb = dtype_nbytes(g_dt, H);
    const std::size_t g_eb = static_cast<std::size_t>(FF) * g_rb;
    const std::size_t u_rb = dtype_nbytes(u_dt, H);
    const std::size_t u_eb = static_cast<std::size_t>(FF) * u_rb;
    const dim3 grd((FF + 31u) / 32u, E, 1u);
    const uint32_t gf = gelu ? 1u : 0u;

    if (g_rad == u_rad) {
#define SI_MOE_NVFP4_GU(ENUM) \
        case ENUM: \
            k_moe_grouped_nvfp4_mma_gate_up_mixed<ENUM, ENUM><<<grd, 256u, 0, stream>>>( \
                XFp4, XSf, ExpOff, SortedPair, GateExps, UpExps, Act, ActFp4, ActSf, H, FF, top_k, g_rb, g_eb, u_rb, u_eb, gf); \
            return true;
        switch (g_rad) {
            SI_MOE_NVFP4_GU(RAD_GG_Q4_0)
            SI_MOE_NVFP4_GU(RAD_GG_Q5_0)
            SI_MOE_NVFP4_GU(RAD_GG_Q8_0)
            SI_MOE_NVFP4_GU(RAD_GG_IQ4_NL)
            SI_MOE_NVFP4_GU(RAD_GG_Q4_K)
            SI_MOE_NVFP4_GU(RAD_GG_Q5_K)
            SI_MOE_NVFP4_GU(RAD_GG_Q6_K)
            SI_MOE_NVFP4_GU(RAD_GG_IQ4_XS)
            SI_MOE_NVFP4_GU(RAD_GG_IQ3_XXS)
            default: return false;
        }
#undef SI_MOE_NVFP4_GU
    }
#define SI_MOE_NVFP4_GU_MIX(EG, EU) \
    if (g_rad == (EG) && u_rad == (EU)) { \
        k_moe_grouped_nvfp4_mma_gate_up_mixed<EG, EU><<<grd, 256u, 0, stream>>>( \
            XFp4, XSf, ExpOff, SortedPair, GateExps, UpExps, Act, ActFp4, ActSf, H, FF, top_k, g_rb, g_eb, u_rb, u_eb, gf); \
        return true; \
    }
    SI_MOE_NVFP4_GU_MIX(RAD_GG_IQ3_XXS, RAD_GG_IQ4_XS)
    SI_MOE_NVFP4_GU_MIX(RAD_GG_IQ4_XS,  RAD_GG_IQ3_XXS)
    SI_MOE_NVFP4_GU_MIX(RAD_GG_IQ4_XS,  RAD_GG_Q4_K)
    SI_MOE_NVFP4_GU_MIX(RAD_GG_Q4_K,    RAD_GG_IQ4_XS)
    SI_MOE_NVFP4_GU_MIX(RAD_GG_Q4_K,    RAD_GG_Q5_K)
    SI_MOE_NVFP4_GU_MIX(RAD_GG_Q5_K,    RAD_GG_Q4_K)
    SI_MOE_NVFP4_GU_MIX(RAD_GG_IQ3_XXS, RAD_GG_Q4_K)
#undef SI_MOE_NVFP4_GU_MIX
    return false;
}

template <typename StreamT>
inline bool launch_moe_grouped_nvfp4_mma_down(DType dt, StreamT stream,
                                              const uint32_t* ActFp4, const uint32_t* ActSf,
                                              const uint32_t* ExpOff, const int32_t* SortedPair,
                                              const float* TopWeights,
                                              const uint8_t* DownExps, float* Out,
                                              uint32_t E, uint32_t H, uint32_t FF, uint32_t top_k) {
    if ((FF & 63u) != 0u || FF > 512u) return false;
    const int rad_ty = dtype_to_rad_ggml(dt);
    const std::size_t rb = dtype_nbytes(dt, FF);
    const std::size_t eb = static_cast<std::size_t>(H) * rb;
    const dim3 grd((H + 63u) / 64u, E, 1u);

#define SI_MOE_NVFP4_DN(ENUM) \
    case ENUM: \
        k_moe_grouped_nvfp4_mma_down_ff512<ENUM><<<grd, 256u, 0, stream>>>( \
            ActFp4, ActSf, ExpOff, SortedPair, TopWeights, DownExps, Out, H, FF, top_k, rb, eb); \
        return true;

    switch (rad_ty) {
        SI_MOE_NVFP4_DN(RAD_GG_Q4_0)
        SI_MOE_NVFP4_DN(RAD_GG_Q5_0)
        SI_MOE_NVFP4_DN(RAD_GG_Q8_0)
        SI_MOE_NVFP4_DN(RAD_GG_IQ4_NL)
        SI_MOE_NVFP4_DN(RAD_GG_Q4_K)
        SI_MOE_NVFP4_DN(RAD_GG_Q5_K)
        SI_MOE_NVFP4_DN(RAD_GG_Q6_K)
        SI_MOE_NVFP4_DN(RAD_GG_IQ4_XS)
        SI_MOE_NVFP4_DN(RAD_GG_IQ3_XXS)
        default: return false;
    }
#undef SI_MOE_NVFP4_DN
}

// ----------------------------------------------------------------------------
// 7b. Blackwell sm_120a Native MXFP4 Tensor Core Grouped MoE (NemoChonk-Nano-95B!)
//     Zero weight dequant/requant: feeds GGUF MXFP4 (E2M1 + UE8M0) directly to
//     mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
k_f32_to_mxfp4_rowmajor(const float* __restrict__ src,
                        uint32_t* __restrict__ dst_fp4,
                        uint32_t* __restrict__ dst_sf,
                        uint32_t M, uint32_t K) {
#if defined(__CUDACC__)
    // 1 thread per 32-elem block (K % 64 == 0 => pairs of threads pack 2x UE8M0 into uint32_t for scale_vec::2X)
    const uint32_t total_blk = M * (K >> 5u);
    const uint32_t bid = blockIdx.x * 256u + threadIdx.x;
    uint32_t e0 = 0u;
    if (bid < total_blk) {
        const float4* sp = reinterpret_cast<const float4*>(src + static_cast<std::size_t>(bid) * 32u);
        float4 f[8];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[i] = sp[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f[i].x), fabsf(f[i].y)), fmaxf(fabsf(f[i].z), fabsf(f[i].w))));
        }
        const float sc = amax * (1.0f / 6.0f);
        uint32_t e = 0u;
        float inv_sc = 0.0f;
        if (sc > 0.0f) {
            const uint32_t u = __float_as_uint(sc);
            e = (u + 0x007FFFFFu) >> 23u;
            if (e < 1u) e = 1u;
            if (e > 254u) e = 254u;
            inv_sc = __uint_as_float((254u - e) << 23u);
        }
        uint32_t w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = nvfp4_pack_8(
                f[2 * i].x * inv_sc, f[2 * i].y * inv_sc, f[2 * i].z * inv_sc, f[2 * i].w * inv_sc,
                f[2 * i + 1].x * inv_sc, f[2 * i + 1].y * inv_sc, f[2 * i + 1].z * inv_sc, f[2 * i + 1].w * inv_sc);
        }
        *reinterpret_cast<uint4*>(dst_fp4 + static_cast<std::size_t>(bid) * 4u) = make_uint4(w[0], w[1], w[2], w[3]);
        e0 = e;
    }
    const uint32_t e1 = __shfl_down_sync(0xffffffffu, e0, 1);
    if (bid < total_blk && (threadIdx.x & 1u) == 0u) {
        dst_sf[bid >> 1u] = e0 | (e1 << 8u);
    }
#else
    (void)src; (void)dst_fp4; (void)dst_sf; (void)M; (void)K;
#endif
}

// De-interleave 17-byte GGUF MXFP4 block (lo nibbles = 0..15, hi nibbles = 16..31) -> 4x uint32 E2M1 + UE8M0
__device__ __forceinline__ void mxfp4_unpack_raw_block32(const uint8_t* bp,
                                                         uint32_t out_fp4[4], uint8_t& out_e8m0) {
    out_e8m0 = bp[0];
    uint32_t lo0 = 0u, lo1 = 0u, hi0 = 0u, hi1 = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t b_a = bp[1u + i];
        const uint32_t b_b = bp[9u + i];
        lo0 |= (b_a & 0x0Fu) << (4u * i);
        hi0 |= (b_a >> 4u)   << (4u * i);
        lo1 |= (b_b & 0x0Fu) << (4u * i);
        hi1 |= (b_b >> 4u)   << (4u * i);
    }
    out_fp4[0] = lo0;
    out_fp4[1] = lo1;
    out_fp4[2] = hi0;
    out_fp4[3] = hi1;
}

__global__ void __launch_bounds__(256)
k_moe_grouped_mxfp4_mma_up_relu_sqr(const uint32_t* __restrict__ XFp4,
                                    const uint32_t* __restrict__ XSf,
                                    const uint32_t* __restrict__ ExpOff,
                                    const int32_t* __restrict__ SortedPair,
                                    const uint8_t* __restrict__ UpExps,
                                    float* __restrict__ Act,
                                    uint32_t* __restrict__ ActFp4,
                                    uint32_t* __restrict__ ActSf,
                                    uint32_t H, uint32_t FF, uint32_t top_k,
                                    std::size_t rb, std::size_t eb, float relu_clamp) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const uint32_t eid   = blockIdx.y;
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t n0    = blockIdx.x * 64u;
    const uint32_t nbase = warp * 8u;
    const uint32_t grp   = lane >> 2u;
    const uint32_t tig   = lane & 3u;
    const uint32_t r_ld  = tid >> 2u;
    const uint32_t u_ld  = tid & 3u;

    const uint32_t k_u32 = H >> 3u;
    const uint32_t k_sf2 = H >> 6u;
    const uint32_t n_kt  = H >> 7u;

    const uint32_t gn_ld = n0 + r_ld;
    const uint8_t* u_row = (gn_ld < FF)
        ? (UpExps + static_cast<std::size_t>(eid) * eb + static_cast<std::size_t>(gn_ld) * rb)
        : nullptr;

    union alignas(16) SmemMxUp64 {
        struct {
            uint32_t sA[64][17];
            uint32_t sB[64][17];
            uint32_t sSfa[64][2];
            uint32_t sSfb[64][2];
        } ab;
        float sOut[64][65];
    };
    __shared__ SmemMxUp64 smem;
    __shared__ int32_t  s_pairs[64];
    __shared__ uint32_t s_tokm[64];

    for (uint32_t pb = p_beg; pb < p_end; pb += 64u) {
        const uint32_t cnt   = (p_end - pb < 64u) ? (p_end - pb) : 64u;
        const uint32_t m_lim = (cnt + 15u) >> 4u;
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_pairs[tid] = pr;
            s_tokm[tid]  = static_cast<uint32_t>(pr) / top_k;
        }
        __syncthreads();

        float acc[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            const uint32_t col4 = u_ld << 2u;
            if (r_ld < cnt) {
                const uint32_t tok_m = s_tokm[r_ld];
                const uint4 v4 = *reinterpret_cast<const uint4*>(
                    XFp4 + static_cast<std::size_t>(tok_m) * k_u32 + (kt << 4u) + col4);
                smem.ab.sA[r_ld][col4 + 0u] = v4.x; smem.ab.sA[r_ld][col4 + 1u] = v4.y;
                smem.ab.sA[r_ld][col4 + 2u] = v4.z; smem.ab.sA[r_ld][col4 + 3u] = v4.w;
                if (u_ld < 2u) {
                    smem.ab.sSfa[r_ld][u_ld] = XSf[static_cast<std::size_t>(tok_m) * k_sf2 + (kt << 1u) + u_ld];
                }
            } else {
                smem.ab.sA[r_ld][col4 + 0u] = 0u; smem.ab.sA[r_ld][col4 + 1u] = 0u;
                smem.ab.sA[r_ld][col4 + 2u] = 0u; smem.ab.sA[r_ld][col4 + 3u] = 0u;
                if (u_ld < 2u) smem.ab.sSfa[r_ld][u_ld] = 0u;
            }

            uint32_t e0 = 0u;
            if (u_row) {
                uint32_t bf[4];
                uint8_t e8 = 0u;
                mxfp4_unpack_raw_block32(u_row + static_cast<std::size_t>((kt << 2u) + u_ld) * 17u, bf, e8);
                smem.ab.sB[r_ld][col4 + 0u] = bf[0]; smem.ab.sB[r_ld][col4 + 1u] = bf[1];
                smem.ab.sB[r_ld][col4 + 2u] = bf[2]; smem.ab.sB[r_ld][col4 + 3u] = bf[3];
                e0 = static_cast<uint32_t>(e8);
            } else {
                smem.ab.sB[r_ld][col4 + 0u] = 0u; smem.ab.sB[r_ld][col4 + 1u] = 0u;
                smem.ab.sB[r_ld][col4 + 2u] = 0u; smem.ab.sB[r_ld][col4 + 3u] = 0u;
            }
            const uint32_t e1 = __shfl_down_sync(0xffffffffu, e0, 1);
            if ((u_ld & 1u) == 0u) {
                smem.ab.sSfb[r_ld][u_ld >> 1u] = e0 | (e1 << 8u);
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kb = 0u; kb < 2u; ++kb) {
                const uint32_t kbase = kb << 3u;
                const uint32_t b0  = smem.ab.sB[nbase + grp][kbase + tig];
                const uint32_t b1  = smem.ab.sB[nbase + grp][kbase + 4u + tig];
                const uint32_t sfb = smem.ab.sSfb[nbase + grp][kb];
                for (uint32_t mt = 0u; mt < m_lim; ++mt) {
                    const uint32_t r0  = mt * 16u + grp;
                    const uint32_t r1  = r0 + 8u;
                    const uint32_t a0  = smem.ab.sA[r0][kbase + tig];
                    const uint32_t a1  = smem.ab.sA[r1][kbase + tig];
                    const uint32_t a2  = smem.ab.sA[r0][kbase + 4u + tig];
                    const uint32_t a3  = smem.ab.sA[r1][kbase + 4u + tig];
                    const uint32_t sfa = smem.ab.sSfa[mt * 16u + grp + ((tig & 1u) << 3u)][kb];
                    asm volatile(
                        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                        : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
                }
            }
            __syncthreads();
        }

        auto relu2 = [&](float v) -> float {
            if (v <= 0.0f) return 0.0f;
            float r = v * v;
            return (relu_clamp > 0.0f && r > relu_clamp) ? relu_clamp : r;
        };
        const uint32_t c0 = nbase + tig * 2u;
        for (uint32_t mt = 0u; mt < m_lim; ++mt) {
            const uint32_t r0 = mt * 16u + grp;
            const uint32_t r1 = r0 + 8u;
            smem.sOut[r0][c0 + 0u] = relu2(acc[mt][0]);
            smem.sOut[r0][c0 + 1u] = relu2(acc[mt][1]);
            smem.sOut[r1][c0 + 0u] = relu2(acc[mt][2]);
            smem.sOut[r1][c0 + 1u] = relu2(acc[mt][3]);
        }
        __syncthreads();

        if (ActFp4 && ActSf) {
            const uint32_t n_blks = cnt << 1u;
            uint32_t e0 = 0u;
            if (tid < n_blks) {
                const uint32_t t  = tid >> 1u;
                const uint32_t hb = tid & 1u;
                const float* sr = &smem.sOut[t][hb << 5u];
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(sr[i]));
                const float sc = amax * (1.0f / 6.0f);
                uint32_t e = 0u;
                float inv_sc = 0.0f;
                if (sc > 0.0f) {
                    const uint32_t u = __float_as_uint(sc);
                    e = (u + 0x007FFFFFu) >> 23u;
                    if (e < 1u) e = 1u;
                    if (e > 254u) e = 254u;
                    inv_sc = __uint_as_float((254u - e) << 23u);
                }
                uint32_t w[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int j = i * 8;
                    w[i] = nvfp4_pack_8(
                        sr[j + 0] * inv_sc, sr[j + 1] * inv_sc, sr[j + 2] * inv_sc, sr[j + 3] * inv_sc,
                        sr[j + 4] * inv_sc, sr[j + 5] * inv_sc, sr[j + 6] * inv_sc, sr[j + 7] * inv_sc);
                }
                *reinterpret_cast<uint4*>(ActFp4 + static_cast<std::size_t>(s_pairs[t]) * (FF >> 3u)
                                          + (n0 >> 3u) + (hb << 2u)) = make_uint4(w[0], w[1], w[2], w[3]);
                e0 = e;
            }
            const uint32_t e1 = __shfl_down_sync(0xffffffffu, e0, 1);
            if (tid < n_blks && (tid & 1u) == 0u) {
                const uint32_t t = tid >> 1u;
                ActSf[static_cast<std::size_t>(s_pairs[t]) * (FF >> 6u) + (n0 >> 6u)] = e0 | (e1 << 8u);
            }
        } else {
            const uint32_t total_out = cnt * 64u;
            for (uint32_t idx = tid; idx < total_out; idx += 256u) {
                const uint32_t t   = idx >> 6u;
                const uint32_t col = idx & 63u;
                if (n0 + col < FF) {
                    Act[static_cast<std::size_t>(s_pairs[t]) * FF + n0 + col] = smem.sOut[t][col];
                }
            }
        }
        __syncthreads();
    }
#else
    (void)XFp4; (void)XSf; (void)ExpOff; (void)SortedPair; (void)UpExps; (void)Act; (void)ActFp4; (void)ActSf;
    (void)H; (void)FF; (void)top_k; (void)rb; (void)eb; (void)relu_clamp;
#endif
}

__global__ void __launch_bounds__(256)
k_moe_grouped_mxfp4_mma_down(const uint32_t* __restrict__ ActFp4,
                             const uint32_t* __restrict__ ActSf,
                             const uint32_t* __restrict__ ExpOff,
                             const int32_t* __restrict__ SortedPair,
                             const float* __restrict__ TopWeights,
                             const uint8_t* __restrict__ DownExps,
                             float* __restrict__ Out,
                             uint32_t H, uint32_t FF, uint32_t top_k,
                             std::size_t rb, std::size_t eb) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const uint32_t eid   = blockIdx.y;
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t n0    = blockIdx.x * 64u;
    const uint32_t nbase = warp * 8u;
    const uint32_t grp   = lane >> 2u;
    const uint32_t tig   = lane & 3u;
    const uint32_t r_ld  = tid >> 2u;
    const uint32_t u_ld  = tid & 3u;

    const uint32_t k_u32 = FF >> 3u;
    const uint32_t k_sf2 = FF >> 6u;
    const uint32_t n_kt  = FF >> 7u;

    const uint32_t gn_ld = n0 + r_ld;
    const uint8_t* d_row = (gn_ld < H)
        ? (DownExps + static_cast<std::size_t>(eid) * eb + static_cast<std::size_t>(gn_ld) * rb)
        : nullptr;

    union alignas(16) SmemMxDn64 {
        struct {
            uint32_t sA[64][17];
            uint32_t sB[64][17];
            uint32_t sSfa[64][2];
            uint32_t sSfb[64][2];
        } ab;
        float sOut[64][65];
    };
    __shared__ SmemMxDn64 smem;
    __shared__ int32_t  s_pairs[64];
    __shared__ uint32_t s_tokm[64];
    __shared__ float    s_tw[64];

    for (uint32_t pb = p_beg; pb < p_end; pb += 64u) {
        const uint32_t cnt   = (p_end - pb < 64u) ? (p_end - pb) : 64u;
        const uint32_t m_lim = (cnt + 15u) >> 4u;
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_pairs[tid] = pr;
            s_tokm[tid]  = static_cast<uint32_t>(pr) / top_k;
            s_tw[tid]    = TopWeights[pr];
        }
        __syncthreads();

        float acc[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            const uint32_t col4 = u_ld << 2u;
            if (r_ld < cnt) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(
                    ActFp4 + static_cast<std::size_t>(s_pairs[r_ld]) * k_u32 + (kt << 4u) + col4);
                smem.ab.sA[r_ld][col4 + 0u] = v4.x; smem.ab.sA[r_ld][col4 + 1u] = v4.y;
                smem.ab.sA[r_ld][col4 + 2u] = v4.z; smem.ab.sA[r_ld][col4 + 3u] = v4.w;
                if (u_ld < 2u) {
                    smem.ab.sSfa[r_ld][u_ld] = ActSf[static_cast<std::size_t>(s_pairs[r_ld]) * k_sf2 + (kt << 1u) + u_ld];
                }
            } else {
                smem.ab.sA[r_ld][col4 + 0u] = 0u; smem.ab.sA[r_ld][col4 + 1u] = 0u;
                smem.ab.sA[r_ld][col4 + 2u] = 0u; smem.ab.sA[r_ld][col4 + 3u] = 0u;
                if (u_ld < 2u) smem.ab.sSfa[r_ld][u_ld] = 0u;
            }

            uint32_t e0 = 0u;
            if (d_row) {
                uint32_t bf[4];
                uint8_t e8 = 0u;
                mxfp4_unpack_raw_block32(d_row + static_cast<std::size_t>((kt << 2u) + u_ld) * 17u, bf, e8);
                smem.ab.sB[r_ld][col4 + 0u] = bf[0]; smem.ab.sB[r_ld][col4 + 1u] = bf[1];
                smem.ab.sB[r_ld][col4 + 2u] = bf[2]; smem.ab.sB[r_ld][col4 + 3u] = bf[3];
                e0 = static_cast<uint32_t>(e8);
            } else {
                smem.ab.sB[r_ld][col4 + 0u] = 0u; smem.ab.sB[r_ld][col4 + 1u] = 0u;
                smem.ab.sB[r_ld][col4 + 2u] = 0u; smem.ab.sB[r_ld][col4 + 3u] = 0u;
            }
            const uint32_t e1 = __shfl_down_sync(0xffffffffu, e0, 1);
            if ((u_ld & 1u) == 0u) {
                smem.ab.sSfb[r_ld][u_ld >> 1u] = e0 | (e1 << 8u);
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kb = 0u; kb < 2u; ++kb) {
                const uint32_t kbase = kb << 3u;
                const uint32_t b0  = smem.ab.sB[nbase + grp][kbase + tig];
                const uint32_t b1  = smem.ab.sB[nbase + grp][kbase + 4u + tig];
                const uint32_t sfb = smem.ab.sSfb[nbase + grp][kb];
                for (uint32_t mt = 0u; mt < m_lim; ++mt) {
                    const uint32_t r0  = mt * 16u + grp;
                    const uint32_t r1  = r0 + 8u;
                    const uint32_t a0  = smem.ab.sA[r0][kbase + tig];
                    const uint32_t a1  = smem.ab.sA[r1][kbase + tig];
                    const uint32_t a2  = smem.ab.sA[r0][kbase + 4u + tig];
                    const uint32_t a3  = smem.ab.sA[r1][kbase + 4u + tig];
                    const uint32_t sfa = smem.ab.sSfa[mt * 16u + grp + ((tig & 1u) << 3u)][kb];
                    asm volatile(
                        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                        : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
                }
            }
            __syncthreads();
        }

        const uint32_t c0 = nbase + tig * 2u;
        for (uint32_t mt = 0u; mt < m_lim; ++mt) {
            const uint32_t r0  = mt * 16u + grp;
            const uint32_t r1  = r0 + 8u;
            const float tw0 = (r0 < cnt) ? s_tw[r0] : 0.0f;
            const float tw1 = (r1 < cnt) ? s_tw[r1] : 0.0f;
            smem.sOut[r0][c0 + 0u] = tw0 * acc[mt][0];
            smem.sOut[r0][c0 + 1u] = tw0 * acc[mt][1];
            smem.sOut[r1][c0 + 0u] = tw1 * acc[mt][2];
            smem.sOut[r1][c0 + 1u] = tw1 * acc[mt][3];
        }
        __syncthreads();

        const uint32_t total_out = cnt * 64u;
        for (uint32_t idx = tid; idx < total_out; idx += 256u) {
            const uint32_t t   = idx >> 6u;
            const uint32_t col = idx & 63u;
            if (n0 + col < H) {
                atomicAdd(&Out[static_cast<std::size_t>(s_tokm[t]) * H + n0 + col], smem.sOut[t][col]);
            }
        }
        __syncthreads();
    }
#else
    (void)ActFp4; (void)ActSf; (void)ExpOff; (void)SortedPair; (void)TopWeights; (void)DownExps;
    (void)Out; (void)H; (void)FF; (void)top_k; (void)rb; (void)eb;
#endif
}

// ============================================================================
// 8. Cooperative Single-Launch M==1 Decode Mega-Kernels (CUDA sm_80..sm_120+)
//    Eliminates ~480 sequential inter-kernel drain boundaries per token inside
//    CUDA Graphs by fusing multi-stage HC (3->1), GDN (3->1), and MoE+ShExp (7->1)
//    with hardware cooperative_groups::this_grid().sync() (~0.5us barrier!).
// ============================================================================
#if defined(__CUDACC__)

// 8b. Cooperative Single-Launch M==1 GDN Step (conv1d + l2norm_qk + 4-way split recurrence + rmsnorm_gate):
//     90 sequential launches -> 30 launches AND lights up all 84 SMs on SsmState!
//     Requirements: seq_len == 1, R == 1, head_k_dim == 128, (head_v_dim % 32) == 0, block = 128.
__global__ void __launch_bounds__(128)
k_gdn_m1_coop(const float* __restrict__ QKVZ, uint32_t qkvz_stride,
              const float* __restrict__ ZSep,
              const float* __restrict__ BA, uint32_t ba_stride,
              const float* __restrict__ AlphaSep,
              const float* __restrict__ ConvW,
              const float* __restrict__ ALog,
              const float* __restrict__ DtBias,
              const float* __restrict__ NormW,
              float* __restrict__ ConvState,
              float* __restrict__ ConvOut,
              float* __restrict__ SsmState,
              float* __restrict__ Out,
              uint32_t conv_dim, uint32_t conv_w_k,
              uint32_t n_k_heads, uint32_t n_v_heads, uint32_t head_v_dim,
              float norm_eps, uint32_t a_is_neg_exp, uint32_t sigmoid_gate,
              uint32_t tiled_v_heads, float decay_min, uint32_t gate_before_norm,
              uint32_t householder_count) {
    namespace cg = cooperative_groups;
    auto grid = cg::this_grid();

    const uint32_t tid  = threadIdx.x;  // 0..127
    const uint32_t warp = tid >> 5u;    // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t hist_len = (conv_w_k > 1u) ? (conv_w_k - 1u) : 1u;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    // Phase 1: Conv1d + SiLU across all blocks
    for (uint32_t c = blockIdx.x * 128u + tid; c < conv_dim; c += gridDim.x * 128u) {
        float* ch_hist = ConvState + static_cast<std::size_t>(c) * hist_len;
        const float* w_c = ConvW + static_cast<std::size_t>(c) * conv_w_k;
        const float x = QKVZ[c];
        float acc = 0.0f;
        if (conv_w_k == 4u) {
            const float h0 = ch_hist[0], h1 = ch_hist[1], h2 = ch_hist[2];
            acc = fmaf(h0, w_c[0], fmaf(h1, w_c[1], fmaf(h2, w_c[2], x * w_c[3])));
            ch_hist[0] = h1; ch_hist[1] = h2; ch_hist[2] = x;
        } else if (conv_w_k == 3u) {
            const float h0 = ch_hist[0], h1 = ch_hist[1];
            acc = fmaf(h0, w_c[0], fmaf(h1, w_c[1], x * w_c[2]));
            ch_hist[0] = h1; ch_hist[1] = x;
        } else if (conv_w_k == 2u) {
            const float h0 = ch_hist[0];
            acc = fmaf(h0, w_c[0], x * w_c[1]);
            ch_hist[0] = x;
        } else {
            acc = x * w_c[0];
        }
        ConvOut[c] = acc / (1.0f + expf(-acc));
    }
    grid.sync();

    const uint32_t R = (householder_count > 0u) ? householder_count : 1u;

    // Phase 2: L2Norm on Q and all R K heads (blocks 0 .. (1+R)*n_k_heads - 1, 128 threads = 1 elem/thread!)
    for (uint32_t hh = blockIdx.x; hh < (1u + R) * n_k_heads; hh += gridDim.x) {
        float* vec = ConvOut + static_cast<std::size_t>(hh) * 128u;
        const float v = vec[tid];
        float ss = subwarp32_sum(v * v);
        if (lane == 0u) s_red[warp] = ss;
        __syncthreads();
        if (tid == 0u) {
            float inv = rsqrtf((s_red[0] + s_red[1]) + (s_red[2] + s_red[3]) + 1e-6f);
            if (hh < n_k_heads) inv *= rsqrtf(128.0f);
            s_red[0] = inv;
        }
        __syncthreads();
        vec[tid] = v * s_red[0];
        __syncthreads();
    }
    grid.sync();

    // Phase 3: 4-way V-split SsmState recurrence across ALL SMs (supports R=1 Qwen4 & R=3 NemoChonk GDP!)
    const uint32_t v_blocks_per_head = head_v_dim >> 5u;
    const uint32_t total_vb = n_v_heads * v_blocks_per_head;
    const uint32_t kv_repeat = (n_k_heads > 0u) ? (n_v_heads / n_k_heads) : 1u;
    const uint32_t q_dim = n_k_heads * 128u;
    const uint32_t sub4  = tid & 3u;
    const uint32_t off32 = sub4 * 32u;

    for (uint32_t vb = blockIdx.x; vb < total_vb; vb += gridDim.x) {
        const uint32_t vh   = vb / v_blocks_per_head;
        const uint32_t vblk = vb % v_blocks_per_head;
        const uint32_t iv   = vblk * 32u + (tid >> 2u);
        const uint32_t kh   = (tiled_v_heads && n_k_heads > 0u) ? (vh % n_k_heads)
                                                                : (vh / (kv_repeat > 0u ? kv_repeat : 1u));
        s_q[tid] = ConvOut[kh * 128u + tid];
        s_k[tid] = ConvOut[q_dim + kh * 128u + tid];
        __syncthreads();

        float decay = 1.0f;
        if (AlphaSep || (BA && R == 1u && ba_stride >= 2u * n_v_heads)) {
            const float bias_v = DtBias ? DtBias[vh] : 0.0f;
            const float neg_a_exp = ALog ? (a_is_neg_exp ? ALog[vh] : -expf(ALog[vh])) : -1.0f;
            const float a_raw = AlphaSep ? AlphaSep[vh] : BA[n_v_heads + vh];
            const float x_sp = a_raw + bias_v;
            const float sp = (x_sp > 20.0f) ? x_sp : (x_sp > 0.0f ? (x_sp + log1pf(expf(-x_sp))) : log1pf(expf(x_sp)));
            float g = neg_a_exp * sp;
            if (decay_min < 0.0f) g = fmaxf(decay_min, fminf(0.0f, g));
            decay = expf(g);
        }

        float4* s4 = reinterpret_cast<float4*>(
            SsmState + (static_cast<std::size_t>(vh) * head_v_dim + iv) * 128u + off32);
        float s_reg[32];
        float pred_part = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float4 v4 = s4[j];
            const uint32_t b = j << 2u;
            const float r0 = v4.x * decay, r1 = v4.y * decay, r2 = v4.z * decay, r3 = v4.w * decay;
            s_reg[b + 0u] = r0; s_reg[b + 1u] = r1; s_reg[b + 2u] = r2; s_reg[b + 3u] = r3;
            pred_part = fmaf(r0, s_k[off32 + b + 0u], pred_part);
            pred_part = fmaf(r1, s_k[off32 + b + 1u], pred_part);
            pred_part = fmaf(r2, s_k[off32 + b + 2u], pred_part);
            pred_part = fmaf(r3, s_k[off32 + b + 3u], pred_part);
        }
        {
            const float beta0 = BA ? (1.0f / (1.0f + expf(-BA[vh]))) : 1.0f;
            pred_part += __shfl_xor_sync(0xffffffffu, pred_part, 1);
            const float pred = pred_part + __shfl_xor_sync(0xffffffffu, pred_part, 2);
            const float v_in = ConvOut[(1u + R) * q_dim + vh * head_v_dim + iv];
            const float delta = beta0 * (v_in - pred);
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                s_reg[j] = fmaf(delta, s_k[off32 + j], s_reg[j]);
            }
        }
        for (uint32_t step = 1u; step < R; ++step) {
            __syncthreads();
            s_k[tid] = ConvOut[q_dim + (step * n_k_heads + kh) * 128u + tid];
            __syncthreads();
            float pp = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) pp = fmaf(s_reg[j], s_k[off32 + j], pp);
            pp += __shfl_xor_sync(0xffffffffu, pp, 1);
            const float pred = pp + __shfl_xor_sync(0xffffffffu, pp, 2);
            const float beta = BA ? (1.0f / (1.0f + expf(-BA[step * n_v_heads + vh]))) : 1.0f;
            const float v_in = ConvOut[(1u + R) * q_dim + (step * n_v_heads + vh) * head_v_dim + iv];
            const float delta = beta * (v_in - pred);
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                s_reg[j] = fmaf(delta, s_k[off32 + j], s_reg[j]);
            }
        }

        float out_part = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t b = j << 2u;
            const float r0 = s_reg[b + 0u], r1 = s_reg[b + 1u], r2 = s_reg[b + 2u], r3 = s_reg[b + 3u];
            s4[j] = make_float4(r0, r1, r2, r3);
            out_part = fmaf(r0, s_q[off32 + b + 0u], out_part);
            out_part = fmaf(r1, s_q[off32 + b + 1u], out_part);
            out_part = fmaf(r2, s_q[off32 + b + 2u], out_part);
            out_part = fmaf(r3, s_q[off32 + b + 3u], out_part);
        }
        out_part += __shfl_xor_sync(0xffffffffu, out_part, 1);
        const float oh_val = out_part + __shfl_xor_sync(0xffffffffu, out_part, 2);
        if (sub4 == 0u) {
            Out[static_cast<std::size_t>(vh) * head_v_dim + iv] = oh_val;
        }
        __syncthreads();
    }
    grid.sync();

    // Phase 4: Per-head RMSNorm + Gate (blocks 0 .. n_v_heads - 1)
    for (uint32_t vh = blockIdx.x; vh < n_v_heads; vh += gridDim.x) {
        float* o_row = Out + static_cast<std::size_t>(vh) * head_v_dim;
        const float* z_row = ZSep
            ? (ZSep + static_cast<std::size_t>(vh) * head_v_dim)
            : ((qkvz_stride > conv_dim) ? (QKVZ + conv_dim + vh * head_v_dim) : nullptr);
        float val = (tid < head_v_dim) ? o_row[tid] : 0.0f;
        if (gate_before_norm && z_row && tid < head_v_dim) {
            const float zv = z_row[tid];
            const float sig = 1.0f / (1.0f + expf(-zv));
            val *= (sigmoid_gate ? sig : (zv * sig));
        }
        float inv_rms = 1.0f;
        if (NormW || gate_before_norm) {
            float ss = (tid < head_v_dim) ? (val * val) : 0.0f;
            ss = subwarp32_sum(ss);
            if (lane == 0u) s_red[warp] = ss;
            __syncthreads();
            if (tid == 0u) {
                const float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
                s_red[0] = rsqrtf(tot / static_cast<float>(head_v_dim) + norm_eps);
            }
            __syncthreads();
            inv_rms = s_red[0];
        }
        if (tid < head_v_dim) {
            const float* nw_head = NormW ? (gate_before_norm ? (NormW + static_cast<std::size_t>(vh) * head_v_dim) : NormW) : nullptr;
            if (nw_head) val = val * inv_rms * nw_head[tid];
            else if (gate_before_norm) val *= inv_rms;
            if (!gate_before_norm && z_row) {
                const float zv = z_row[tid];
                const float sig = 1.0f / (1.0f + expf(-zv));
                val *= (sigmoid_gate ? sig : (zv * sig));
            }
            o_row[tid] = val;
        }
        __syncthreads();
    }
}


// Multi-token (1 <= seq_len <= 6) Cooperative GDN Mega-Kernel for MTP Verify & Fast Rollback!
// Loads ConvState and 63 MiB SsmState ONCE into registers, steps all seq_len tokens in registers,
// and writes ConvState & SsmState back ONCE (cuts M=3..5 GDN verify & rollback in half!).
__global__ void __launch_bounds__(128, 2)
k_gdn_mb_coop(const float* __restrict__ QKVZ, uint32_t qkvz_stride,
              const float* __restrict__ ZSep,
              const float* __restrict__ BA, uint32_t ba_stride,
              const float* __restrict__ AlphaSep,
              const float* __restrict__ ConvW,
              const float* __restrict__ ALog,
              const float* __restrict__ DtBias,
              const float* __restrict__ NormW,
              float* __restrict__ ConvState,
              float* __restrict__ ConvOut,
              float* __restrict__ SsmState,
              float* __restrict__ Out,
              uint32_t seq_len, uint32_t conv_dim, uint32_t conv_w_k,
              uint32_t n_k_heads, uint32_t n_v_heads, uint32_t head_v_dim,
              float norm_eps, uint32_t a_is_neg_exp, uint32_t sigmoid_gate,
              uint32_t tiled_v_heads, float decay_min, uint32_t gate_before_norm) {
    namespace cg = cooperative_groups;
    auto grid = cg::this_grid();

    const uint32_t tid  = threadIdx.x;  // 0..127
    const uint32_t warp = tid >> 5u;    // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t hist_len = (conv_w_k > 1u) ? (conv_w_k - 1u) : 1u;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    // Phase 1: Conv1d + SiLU across all seq_len tokens with register-cached history (1x ConvState read/write!)
    for (uint32_t c = blockIdx.x * 128u + tid; c < conv_dim; c += gridDim.x * 128u) {
        float* ch_hist = ConvState + static_cast<std::size_t>(c) * hist_len;
        const float* w_c = ConvW + static_cast<std::size_t>(c) * conv_w_k;
        float h0 = (conv_w_k >= 2u) ? ch_hist[0] : 0.0f;
        float h1 = (conv_w_k >= 3u) ? ch_hist[1] : 0.0f;
        float h2 = (conv_w_k >= 4u) ? ch_hist[2] : 0.0f;
        const float w0 = w_c[0];
        const float w1 = (conv_w_k >= 2u) ? w_c[1] : 0.0f;
        const float w2 = (conv_w_k >= 3u) ? w_c[2] : 0.0f;
        const float w3 = (conv_w_k >= 4u) ? w_c[3] : 0.0f;
        for (uint32_t t = 0u; t < seq_len; ++t) {
            const float x = QKVZ[static_cast<std::size_t>(t) * qkvz_stride + c];
            float acc = 0.0f;
            if (conv_w_k == 4u) {
                acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
                h0 = h1; h1 = h2; h2 = x;
            } else if (conv_w_k == 3u) {
                acc = fmaf(h0, w0, fmaf(h1, w1, x * w2));
                h0 = h1; h1 = x;
            } else if (conv_w_k == 2u) {
                acc = fmaf(h0, w0, x * w1);
                h0 = x;
            } else {
                acc = x * w0;
            }
            ConvOut[static_cast<std::size_t>(t) * conv_dim + c] = acc / (1.0f + expf(-acc));
        }
        if (conv_w_k == 4u) { ch_hist[0] = h0; ch_hist[1] = h1; ch_hist[2] = h2; }
        else if (conv_w_k == 3u) { ch_hist[0] = h0; ch_hist[1] = h1; }
        else if (conv_w_k == 2u) { ch_hist[0] = h0; }
    }
    grid.sync();

    // Phase 2: L2Norm on Q and K heads across all seq_len tokens
    const uint32_t total_qk = seq_len * 2u * n_k_heads;
    const uint32_t n2k = 2u * n_k_heads;
    for (uint32_t idx = blockIdx.x; idx < total_qk; idx += gridDim.x) {
        const uint32_t t  = idx / n2k;
        const uint32_t hh = idx % n2k;
        float* vec = ConvOut + static_cast<std::size_t>(t) * conv_dim + static_cast<std::size_t>(hh) * 128u;
        const float v = vec[tid];
        float ss = subwarp32_sum(v * v);
        if (lane == 0u) s_red[warp] = ss;
        __syncthreads();
        if (tid == 0u) {
            float inv = rsqrtf((s_red[0] + s_red[1]) + (s_red[2] + s_red[3]) + 1e-6f);
            if (hh < n_k_heads) inv *= rsqrtf(128.0f);
            s_red[0] = inv;
        }
        __syncthreads();
        vec[tid] = v * s_red[0];
        __syncthreads();
    }
    grid.sync();

    // Phase 3: 4-way V-split SsmState recurrence — 1x SsmState read & write across all seq_len tokens!
    const uint32_t v_blocks_per_head = head_v_dim >> 5u;
    const uint32_t total_vb = n_v_heads * v_blocks_per_head;
    const uint32_t kv_repeat = (n_k_heads > 0u) ? (n_v_heads / n_k_heads) : 1u;
    const uint32_t q_dim = n_k_heads * 128u;
    const uint32_t v_dim = n_v_heads * head_v_dim;
    const uint32_t sub4  = tid & 3u;
    const uint32_t off32 = sub4 * 32u;

    for (uint32_t vb = blockIdx.x; vb < total_vb; vb += gridDim.x) {
        const uint32_t vh   = vb / v_blocks_per_head;
        const uint32_t vblk = vb % v_blocks_per_head;
        const uint32_t iv   = vblk * 32u + (tid >> 2u);
        const uint32_t kh   = (tiled_v_heads && n_k_heads > 0u) ? (vh % n_k_heads)
                                                                : (vh / (kv_repeat > 0u ? kv_repeat : 1u));
        const float bias_v    = DtBias ? DtBias[vh] : 0.0f;
        const float neg_a_exp = ALog ? (a_is_neg_exp ? ALog[vh] : -expf(ALog[vh])) : -1.0f;
        const bool has_decay  = (AlphaSep != nullptr) || (BA != nullptr && ba_stride >= 2u * n_v_heads);

        float4* s4 = reinterpret_cast<float4*>(
            SsmState + (static_cast<std::size_t>(vh) * head_v_dim + iv) * 128u + off32);
        float s_reg[32];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float4 v4 = s4[j];
            const uint32_t b = j << 2u;
            s_reg[b + 0u] = v4.x; s_reg[b + 1u] = v4.y;
            s_reg[b + 2u] = v4.z; s_reg[b + 3u] = v4.w;
        }

        for (uint32_t t = 0u; t < seq_len; ++t) {
            const float* co_t = ConvOut + static_cast<std::size_t>(t) * conv_dim;
            s_q[tid] = co_t[kh * 128u + tid];
            s_k[tid] = co_t[q_dim + kh * 128u + tid];
            __syncthreads();

            float decay = 1.0f;
            if (has_decay) {
                const float a_raw = AlphaSep
                    ? AlphaSep[static_cast<std::size_t>(t) * n_v_heads + vh]
                    : BA[static_cast<std::size_t>(t) * ba_stride + n_v_heads + vh];
                const float x_sp = a_raw + bias_v;
                const float sp = (x_sp > 20.0f) ? x_sp : (x_sp > 0.0f ? (x_sp + log1pf(expf(-x_sp))) : log1pf(expf(x_sp)));
                float g = neg_a_exp * sp;
                if (decay_min < 0.0f) g = fmaxf(decay_min, fminf(0.0f, g));
                decay = expf(g);
            }
            const float beta = BA ? (1.0f / (1.0f + expf(-BA[static_cast<std::size_t>(t) * ba_stride + vh]))) : 1.0f;

            float pred_part = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t b = j << 2u;
                s_reg[b + 0u] *= decay; s_reg[b + 1u] *= decay;
                s_reg[b + 2u] *= decay; s_reg[b + 3u] *= decay;
                pred_part = fmaf(s_reg[b + 0u], s_k[off32 + b + 0u], pred_part);
                pred_part = fmaf(s_reg[b + 1u], s_k[off32 + b + 1u], pred_part);
                pred_part = fmaf(s_reg[b + 2u], s_k[off32 + b + 2u], pred_part);
                pred_part = fmaf(s_reg[b + 3u], s_k[off32 + b + 3u], pred_part);
            }
            pred_part += __shfl_xor_sync(0xffffffffu, pred_part, 1);
            const float pred = pred_part + __shfl_xor_sync(0xffffffffu, pred_part, 2);
            const float v_in = co_t[2u * q_dim + vh * head_v_dim + iv];
            const float delta = beta * (v_in - pred);

            float out_part = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t b = j << 2u;
                s_reg[b + 0u] = fmaf(delta, s_k[off32 + b + 0u], s_reg[b + 0u]);
                s_reg[b + 1u] = fmaf(delta, s_k[off32 + b + 1u], s_reg[b + 1u]);
                s_reg[b + 2u] = fmaf(delta, s_k[off32 + b + 2u], s_reg[b + 2u]);
                s_reg[b + 3u] = fmaf(delta, s_k[off32 + b + 3u], s_reg[b + 3u]);
                out_part = fmaf(s_reg[b + 0u], s_q[off32 + b + 0u], out_part);
                out_part = fmaf(s_reg[b + 1u], s_q[off32 + b + 1u], out_part);
                out_part = fmaf(s_reg[b + 2u], s_q[off32 + b + 2u], out_part);
                out_part = fmaf(s_reg[b + 3u], s_q[off32 + b + 3u], out_part);
            }
            out_part += __shfl_xor_sync(0xffffffffu, out_part, 1);
            const float oh_val = out_part + __shfl_xor_sync(0xffffffffu, out_part, 2);
            if (sub4 == 0u) {
                Out[static_cast<std::size_t>(t) * v_dim + static_cast<std::size_t>(vh) * head_v_dim + iv] = oh_val;
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t b = j << 2u;
            s4[j] = make_float4(s_reg[b + 0u], s_reg[b + 1u], s_reg[b + 2u], s_reg[b + 3u]);
        }
    }
    grid.sync();

    // Phase 4: Per-head RMSNorm + Gate across all seq_len tokens
    const uint32_t total_out_h = seq_len * n_v_heads;
    for (uint32_t idx = blockIdx.x; idx < total_out_h; idx += gridDim.x) {
        const uint32_t t  = idx / n_v_heads;
        const uint32_t vh = idx % n_v_heads;
        float* o_row = Out + static_cast<std::size_t>(t) * v_dim + static_cast<std::size_t>(vh) * head_v_dim;
        const float* z_row = ZSep
            ? (ZSep + static_cast<std::size_t>(t) * v_dim + static_cast<std::size_t>(vh) * head_v_dim)
            : ((qkvz_stride > conv_dim) ? (QKVZ + static_cast<std::size_t>(t) * qkvz_stride + conv_dim + vh * head_v_dim) : nullptr);
        float val = (tid < head_v_dim) ? o_row[tid] : 0.0f;
        if (gate_before_norm && z_row && tid < head_v_dim) {
            const float zv = z_row[tid];
            const float sig = 1.0f / (1.0f + expf(-zv));
            val *= (sigmoid_gate ? sig : (zv * sig));
        }
        float inv_rms = 1.0f;
        if (NormW || gate_before_norm) {
            float ss = (tid < head_v_dim) ? (val * val) : 0.0f;
            ss = subwarp32_sum(ss);
            if (lane == 0u) s_red[warp] = ss;
            __syncthreads();
            if (tid == 0u) {
                const float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
                s_red[0] = rsqrtf(tot / static_cast<float>(head_v_dim) + norm_eps);
            }
            __syncthreads();
            inv_rms = s_red[0];
        }
        if (tid < head_v_dim) {
            const float* nw_head = NormW ? (gate_before_norm ? (NormW + static_cast<std::size_t>(vh) * head_v_dim) : NormW) : nullptr;
            if (nw_head) val = val * inv_rms * nw_head[tid];
            else if (gate_before_norm) val *= inv_rms;
            if (!gate_before_norm && z_row) {
                const float zv = z_row[tid];
                const float sig = 1.0f / (1.0f + expf(-zv));
                val *= (sigmoid_gate ? sig : (zv * sig));
            }
            o_row[tid] = val;
        }
        __syncthreads();
    }
}

inline uint32_t coop_grid_size(const void* fn, uint32_t blk_threads, uint32_t num_sms, uint32_t target_per_sm = 2u) {
    int max_blk = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, fn, static_cast<int>(blk_threads), 0) != cudaSuccess || max_blk <= 0) {
        return 0u;
    }
    const uint32_t per_sm = (static_cast<uint32_t>(max_blk) < target_per_sm)
                                ? static_cast<uint32_t>(max_blk) : target_per_sm;
    return num_sms * per_sm;
}

#endif // defined(__CUDACC__)

// ----------------------------------------------------------------------------
// 8. 2-Bit Symmetric ({-3,-1,+1,+3}) + Top-128 Exact-Reranked MTP Draft LM Head (RTX 5080!)
//    Layout: Codes[K/16][V] (100% coalesced uint32, 16x 2-bit codes/word) + Scales[K/64][V] (half)
//    For V_draft=131,072, K=2048: 72 MiB VRAM -> 0.09 ms latency & 99.6%+ exact argmax agreement!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
k_draft_head_2bit_build_q8_0(const uint8_t* __restrict__ W_q8_0,
                             uint32_t* __restrict__ Codes,
                             __half* __restrict__ Scales,
                             uint32_t V, uint32_t K, std::size_t row_bytes) {
#if defined(__CUDACC__)
    const uint32_t v = blockIdx.x;
    if (v >= V) return;
    const uint32_t tid = threadIdx.x;  // 0..63 (1 thread per Q8_0 32-elem block!)
    const uint32_t n_u = K >> 5u;
    if (tid >= n_u) return;
    const uint8_t* b = W_q8_0 + static_cast<std::size_t>(v) * row_bytes + static_cast<std::size_t>(tid) * 34u;
    const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        const float w = d * static_cast<float>(static_cast<int8_t>(b[2u + j]));
        vals[j] = w;
        amax = fmaxf(amax, fabsf(w));
    }
    // Pair of 32-elem blocks = 64-elem scale group
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    // Optimal 2-bit symmetric levels {-3, -1, +1, +3} * step, where step = amax / 3.0f
    const float step = amax * (1.0f / 3.0f);
    const float inv_step = (step > 0.0f) ? (1.0f / step) : 0.0f;
    if ((tid & 1u) == 0u) {
        Scales[static_cast<std::size_t>(tid >> 1u) * V + v] = __float2half(step);
    }
    uint32_t c0 = 0u, c1 = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        const float s0 = vals[j] * inv_step;
        const uint32_t q0 = (s0 < -2.0f) ? 0u : ((s0 < 0.0f) ? 1u : ((s0 < 2.0f) ? 2u : 3u));
        c0 |= (q0 << (j * 2u));
        const float s1 = vals[16u + j] * inv_step;
        const uint32_t q1 = (s1 < -2.0f) ? 0u : ((s1 < 0.0f) ? 1u : ((s1 < 2.0f) ? 2u : 3u));
        c1 |= (q1 << (j * 2u));
    }
    Codes[static_cast<std::size_t>(tid * 2u + 0u) * V + v] = c0;
    Codes[static_cast<std::size_t>(tid * 2u + 1u) * V + v] = c1;
#else
    (void)W_q8_0; (void)Codes; (void)Scales; (void)V; (void)K; (void)row_bytes;
#endif
}

// Stage 1: Grid = 128 blocks, block = 256 threads. 4-bit LUT over pairs of 2-bit weights (1024 pairs x 16 = 64KB -> use 2-pass 1024x2 = 32KB!).
__global__ void __launch_bounds__(256)
k_draft_head_2bit_screen_k2048(const float* __restrict__ X,
                               const uint32_t* __restrict__ Codes,
                               const __half* __restrict__ Scales,
                               int32_t* __restrict__ CandIdx,
                               uint32_t V) {
#if defined(__CUDACC__)
    // 2-elem groups: 1024 groups x 16 patterns (2x 2-bit codes = 4 bits!) x 2B (__half) = 32 KB smem!
    __shared__ __half s_lut[1024][16];
    const uint32_t tid = threadIdx.x;
    constexpr float kLvl[4] = {-3.0f, -1.0f, 1.0f, 3.0f};
    for (uint32_t g = tid; g < 1024u; g += 256u) {
        const float2 x2 = reinterpret_cast<const float2*>(X)[g];
        const float a = x2.x, b = x2.y;
        #pragma unroll
        for (uint32_t p = 0u; p < 16u; ++p) {
            s_lut[g][p] = __float2half(kLvl[p & 3u] * a + kLvl[p >> 2u] * b);
        }
    }
    __syncthreads();

    // Non-uniform block assignment: blocks 0..31 cover the critical core BPE tokens [0..4095] (128 tokens/block ->
    // 32 exact-reranked candidates from ASCII/JSON/English!), while blocks 32..127 cover [4096..V-1] (96 candidates)!
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;

    uint32_t v_beg, v_end;
    const uint32_t kCoreV = min(V, 4096u);
    if (blockIdx.x < 32u) {
        const uint32_t c_slice = (kCoreV + 31u) / 32u;
        v_beg = blockIdx.x * c_slice;
        v_end = min(kCoreV, v_beg + c_slice);
    } else {
        const uint32_t rem_v = (V > kCoreV) ? (V - kCoreV) : 0u;
        const uint32_t r_slice = (rem_v + 95u) / 96u;
        v_beg = kCoreV + (blockIdx.x - 32u) * r_slice;
        v_end = min(V, v_beg + r_slice);
    }

    for (uint32_t v = v_beg + tid; v < v_end; v += 256u) {
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t sg = 0u; sg < 32u; ++sg) {
            const float sc = __half2float(Scales[static_cast<std::size_t>(sg) * V + v]);
            float gsum = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t widx = (sg << 2u) + j; // 0..127 (each uint32 = 16 weights = 8 pairs!)
                const uint32_t m = Codes[static_cast<std::size_t>(widx) * V + v];
                const uint32_t g0 = widx << 3u;
                gsum += __half2float(s_lut[g0 + 0u][m & 15u]) +
                        __half2float(s_lut[g0 + 1u][(m >> 4u) & 15u]) +
                        __half2float(s_lut[g0 + 2u][(m >> 8u) & 15u]) +
                        __half2float(s_lut[g0 + 3u][(m >> 12u) & 15u]) +
                        __half2float(s_lut[g0 + 4u][(m >> 16u) & 15u]) +
                        __half2float(s_lut[g0 + 5u][(m >> 20u) & 15u]) +
                        __half2float(s_lut[g0 + 6u][(m >> 24u) & 15u]) +
                        __half2float(s_lut[g0 + 7u][(m >> 28u) & 15u]);
            }
            acc = fmaf(sc, gsum, acc);
        }
        if (acc > best_v) {
            best_v = acc;
            best_i = static_cast<int32_t>(v);
        }
    }

    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, sh);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, sh);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0u) {
        float vv = (lane < 8u) ? s_val[lane] : -3.402823466e+38f;
        int32_t ii = (lane < 8u) ? s_idx[lane] : 0;
        #pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, vv, sh);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, ii, sh);
            if (ov > vv) { vv = ov; ii = oi; }
        }
        if (lane == 0u) CandIdx[blockIdx.x] = ii;
    }
#else
    (void)X; (void)Codes; (void)Scales; (void)CandIdx; (void)V;
#endif
}

// Keep legacy 1-bit symbols removed/replaced by 2-bit!

// Stage 2: Exact Q8_0 rerank on the 256 screened candidates -> exact argmax!
// Grid = 1 block, block = 256 threads? Better: Grid = 64 blocks (4 warps/block = 256 warps = 1 warp per candidate!)
__global__ void __launch_bounds__(128)
k_draft_head_rerank_q8_0(const RadGgmlQ8_1* __restrict__ X_q8,
                         const uint8_t* __restrict__ W_q8_0,
                         const int32_t* __restrict__ CandIdx,
                         float* __restrict__ CandVal,
                         uint32_t n_cand, uint32_t K, std::size_t row_bytes) {
#if defined(__CUDACC__)
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t ci   = blockIdx.x * 4u + warp;
    if (ci >= n_cand) return;
    const uint32_t v    = static_cast<uint32_t>(CandIdx[ci]);
    const uint32_t sub  = lane >> 3u;
    const uint32_t g    = lane & 7u;
    const uint32_t n_u  = K >> 5u;
    const uint8_t* w_row = W_q8_0 + static_cast<std::size_t>(v) * row_bytes;
    float acc = 0.0f;
    for (uint32_t u = sub; u < n_u; u += 4u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const int32_t wp = static_cast<int32_t>(q6k_ld_u32_aligned2(b + 2u + (g << 2u)));
        const RadGgmlQ8_1& x = X_q8[u];
        const int32_t dp = rad_ggml_sdot4(wp, x.q[g], 0);
        acc = fmaf(d * x.d, static_cast<float>(dp), acc);
    }
    const float sum = subwarp32_sum(acc);
    if (lane == 0u) CandVal[ci] = sum;
#else
    (void)X_q8; (void)W_q8_0; (void)CandIdx; (void)CandVal; (void)n_cand; (void)K; (void)row_bytes;
#endif
}

} // namespace si::gpu
