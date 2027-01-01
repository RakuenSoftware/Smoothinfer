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

#include "ggml_gpu_device.h"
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
// Grid = (tokens), block = 256.
__global__ void __launch_bounds__(1024)
k_hc_static_read(const float* __restrict__ H,
                 const float* __restrict__ W_read,
                 const float* __restrict__ NormW,
                 float* __restrict__ X_out,
                 uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_thr   = blockDim.x;
    const uint32_t n_warps = n_thr >> 5u;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t hn      = hc_count * hidden_dim;
    const std::size_t t_base = static_cast<std::size_t>(t) * hn;
    float* out_t = X_out + static_cast<std::size_t>(t) * hidden_dim;

    __shared__ float s_w[32];
    float local_ss = 0.0f;

    if (hc_count == 3u && (hidden_dim & 3u) == 0u && (hidden_dim >> 2u) <= n_thr) {
        const uint32_t h4 = hidden_dim >> 2u;
        const float w0 = W_read[0], w1 = W_read[1], w2 = W_read[2];
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < h4) {
            const float4 h0 = reinterpret_cast<const float4*>(H + t_base)[tid];
            const float4 h1 = reinterpret_cast<const float4*>(H + t_base + hidden_dim)[tid];
            const float4 h2 = reinterpret_cast<const float4*>(H + t_base + 2u * hidden_dim)[tid];
            acc.x = fmaf(w2, h2.x, fmaf(w1, h1.x, w0 * h0.x));
            acc.y = fmaf(w2, h2.y, fmaf(w1, h1.y, w0 * h0.y));
            acc.z = fmaf(w2, h2.z, fmaf(w1, h1.z, w0 * h0.z));
            acc.w = fmaf(w2, h2.w, fmaf(w1, h1.w, w0 * h0.w));
            local_ss = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, acc.w * acc.w)));
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) local_ss += subwarp32_xor(local_ss, sh);
        if (lane == 0u) s_w[warp] = local_ss;
        __syncthreads();
        float tot = (lane < n_warps) ? s_w[lane] : 0.0f;
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) tot += subwarp32_xor(tot, sh);
        const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);
        if (tid < h4) {
            const float4 nw = reinterpret_cast<const float4*>(NormW)[tid];
            reinterpret_cast<float4*>(out_t)[tid] = make_float4(
                acc.x * inv_rms * nw.x, acc.y * inv_rms * nw.y,
                acc.z * inv_rms * nw.z, acc.w * inv_rms * nw.w);
        }
        return;
    }

    float w_loc[8];
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) w_loc[c] = (c < hc_count) ? W_read[c] : 0.0f;

    if ((hidden_dim & 3u) == 0u) {
        const uint32_t h4 = hidden_dim >> 2u;
        float4 reg[4];
        uint32_t ridx = 0u;
        for (uint32_t d4 = tid; d4 < h4; d4 += n_thr) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t c = 0u; c < hc_count && c < 8u; ++c) {
                const float4 hv = reinterpret_cast<const float4*>(H + t_base + static_cast<std::size_t>(c) * hidden_dim)[d4];
                const float wc = w_loc[c];
                acc.x = fmaf(wc, hv.x, acc.x);
                acc.y = fmaf(wc, hv.y, acc.y);
                acc.z = fmaf(wc, hv.z, acc.z);
                acc.w = fmaf(wc, hv.w, acc.w);
            }
            if (ridx < 4u) reg[ridx] = acc;
            else           reinterpret_cast<float4*>(out_t)[d4] = acc;
            ++ridx;
            local_ss = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, local_ss))));
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) local_ss += subwarp32_xor(local_ss, sh);
        if (lane == 0u) s_w[warp] = local_ss;
        __syncthreads();
        float tot = (lane < n_warps) ? s_w[lane] : 0.0f;
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) tot += subwarp32_xor(tot, sh);
        const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);
        const float4* nw4 = reinterpret_cast<const float4*>(NormW);
        float4* out4 = reinterpret_cast<float4*>(out_t);
        ridx = 0u;
        for (uint32_t d4 = tid; d4 < h4; d4 += n_thr) {
            const float4 acc = (ridx < 4u) ? reg[ridx] : out4[d4];
            ++ridx;
            const float4 nw = nw4[d4];
            out4[d4] = make_float4(acc.x * inv_rms * nw.x, acc.y * inv_rms * nw.y,
                                   acc.z * inv_rms * nw.z, acc.w * inv_rms * nw.w);
        }
        return;
    }

    for (uint32_t d = tid; d < hidden_dim; d += n_thr) {
        float acc = 0.0f;
        for (uint32_t c = 0u; c < hc_count && c < 8u; ++c) {
            acc = fmaf(w_loc[c], H[t_base + static_cast<std::size_t>(c) * hidden_dim + d], acc);
        }
        out_t[d] = acc;
        local_ss = fmaf(acc, acc, local_ss);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) local_ss += subwarp32_xor(local_ss, sh);
    if (lane == 0u) s_w[warp] = local_ss;
    __syncthreads();
    float tot = (lane < n_warps) ? s_w[lane] : 0.0f;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) tot += subwarp32_xor(tot, sh);
    const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);
    for (uint32_t d = tid; d < hidden_dim; d += n_thr) {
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


// Dedicated zero-spill HC=3 static read + RMSNorm + optional fused Q8_1 quantization!
// Grid = (tokens), block = 1024 (supports hidden_dim <= 4096, multiple of 32).
__global__ void __launch_bounds__(1024)
k_hc_static_read_hc3_q8(const float* __restrict__ H,
                        const float* __restrict__ W_read,
                        const float* __restrict__ NormW,
                        float* __restrict__ X_out,
                        RadGgmlQ8_1* __restrict__ Q8_out,
                        uint32_t tokens, uint32_t hidden_dim, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_thr   = blockDim.x;
    const uint32_t n_warps = n_thr >> 5u;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t h4      = hidden_dim >> 2u;
    const std::size_t t_base = static_cast<std::size_t>(t) * (3u * hidden_dim);
    float* out_t = X_out + static_cast<std::size_t>(t) * hidden_dim;

    __shared__ float s_w[32];
    const float w0 = W_read[0], w1 = W_read[1], w2 = W_read[2];
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float local_ss = 0.0f;
    if (tid < h4) {
        const float4 h0 = reinterpret_cast<const float4*>(H + t_base)[tid];
        const float4 h1 = reinterpret_cast<const float4*>(H + t_base + hidden_dim)[tid];
        const float4 h2 = reinterpret_cast<const float4*>(H + t_base + 2u * hidden_dim)[tid];
        acc.x = fmaf(w2, h2.x, fmaf(w1, h1.x, w0 * h0.x));
        acc.y = fmaf(w2, h2.y, fmaf(w1, h1.y, w0 * h0.y));
        acc.z = fmaf(w2, h2.z, fmaf(w1, h1.z, w0 * h0.z));
        acc.w = fmaf(w2, h2.w, fmaf(w1, h1.w, w0 * h0.w));
        local_ss = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, acc.w * acc.w)));
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) local_ss += subwarp32_xor(local_ss, sh);
    if (lane == 0u) s_w[warp] = local_ss;
    __syncthreads();
    float tot = (lane < n_warps) ? s_w[lane] : 0.0f;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) tot += subwarp32_xor(tot, sh);
    const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);
    if (tid < h4) {
        const float4 nw = reinterpret_cast<const float4*>(NormW)[tid];
        const float4 ov = make_float4(
            acc.x * inv_rms * nw.x, acc.y * inv_rms * nw.y,
            acc.z * inv_rms * nw.z, acc.w * inv_rms * nw.w);
        reinterpret_cast<float4*>(out_t)[tid] = ov;
        if (Q8_out) {
            const uint32_t n_blks = hidden_dim >> 5u;
            q8_1_emit_8lane_f4(ov, &Q8_out[static_cast<std::size_t>(t) * n_blks + (tid >> 3u)], tid & 7u);
        }
    }
}

// Soft-tanh clamped ReLU^2 activation (NemoChonk):
//   a = (cap > 0) ? cap * tanh(x / cap) : x; y = max(a, 0); out = y * y;
__device__ __forceinline__ float relu_clamp_sqr_f32(float x, float cap) {
    if (x <= 0.0f) return 0.0f;
    const float y = (cap > 0.0f) ? (cap * tanhf(x / cap)) : x;
    return y * y;
}

__global__ void __launch_bounds__(256)
k_relu_clamp_sqr(const float* __restrict__ X, float* __restrict__ Y, uint32_t count, float cap) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= count) return;
    Y[idx] = relu_clamp_sqr_f32(X[idx], cap);
}

// Fused soft-tanh clamped ReLU^2 + Q8_1 quantization (8 threads = 1 RadGgmlQ8_1 block of 32 floats)!
// Grid = ((count / 32 + 31) / 32), block = 256 (32 Q8_1 blocks per CTA, 0 LDS!).
__global__ void __launch_bounds__(256)
k_relu_clamp_sqr_q8(const float* __restrict__ X, float* __restrict__ Y,
                    RadGgmlQ8_1* __restrict__ Q8_out, uint32_t count, float cap) {
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t c4  = count >> 2u;
    if (tid >= c4) return;
    const float4 xv = reinterpret_cast<const float4*>(X)[tid];
    const float4 yv = make_float4(
        relu_clamp_sqr_f32(xv.x, cap), relu_clamp_sqr_f32(xv.y, cap),
        relu_clamp_sqr_f32(xv.z, cap), relu_clamp_sqr_f32(xv.w, cap));
    reinterpret_cast<float4*>(Y)[tid] = yv;
    q8_1_emit_8lane_f4(yv, &Q8_out[tid >> 3u], tid & 7u);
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
    for (int sh = 16; sh > 0; sh >>= 1) local_ss += subwarp32_xor( local_ss, sh);
    __shared__ float s_w[8];
    if (lane == 0u) s_w[warp] = local_ss;
    __syncthreads();
    float tot = (lane < 8u) ? s_w[lane] : 0.0f;
    tot += subwarp32_xor( tot, 4);
    tot += subwarp32_xor( tot, 2);
    tot += subwarp32_xor( tot, 1);
    tot = subwarp32_idx( tot, 0);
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
    for (int sh = 16; sh > 0; sh >>= 1) local_ss += subwarp32_xor(local_ss, sh);
    __shared__ float s_w[8];
    if (lane == 0u) s_w[warp] = local_ss;
    __syncthreads();
    float tot = (lane < 8u) ? s_w[lane] : 0.0f;
    tot += subwarp32_xor(tot, 4);
    tot += subwarp32_xor(tot, 2);
    tot += subwarp32_xor(tot, 1);
    tot = subwarp32_idx(tot, 0);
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
            q8_1_emit_warp32(nv, &N_q8[slab_base + s], lane);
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
    const float tot = subwarp32_allreduce_sum(s_w[lane]);
    const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);

    const std::size_t slab_base = static_cast<std::size_t>(tc) * n_slabs;
    auto emit_slab = [&](uint32_t s, uint32_t d, float hv) {
        const float wv = add_one ? (1.0f + W[w_off + d]) : W[w_off + d];
        const float nv = hv * inv_rms * wv;
        N_out[h_off + d] = nv;
        q8_1_emit_warp32<false>(nv, &N_q8[slab_base + s], lane);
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
    si_pdl_launch_dependents();
    si_pdl_wait();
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
    const float tot = subwarp32_allreduce_sum(s_w[lane]);
    const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);

    const uint32_t slab_base = c * n_slabs;
    auto emit_slab = [&](uint32_t s, uint32_t d, float hv) {
        const float wv = add_one ? (1.0f + W[off + d]) : W[off + d];
        const float nv = hv * inv_rms * wv;
        N_out[off + d] = nv;
        q8_1_emit_warp32<false>(nv, &N_q8[slab_base + s], lane);
    };
    if (warp < n_slabs) emit_slab(warp, d0, r0);
    if (s1 < n_slabs)   emit_slab(s1, d1, r1);
}

// Multi-token (2 <= MB <= 12) Fused HC down_inject + silu/2*sigmoid split (1x weight read for MTP verify!).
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

    const uint32_t half_w = lane >> 4u;
    const uint32_t sub    = (((lane & 15u) >> 1u) << 1u) | half_w;
    const uint32_t half   = lane & 1u;
    const uint32_t g0     = half << 2u;
    const uint32_t n_u    = hn >> 5u;
    const uint8_t* w_row  = W_down_inj + static_cast<std::size_t>(row) * row_bytes;

    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

    for (uint32_t u = (warp << 4u) + sub; u < n_u; u += 128u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const RadGgmlQ8_1& x = N_q8[static_cast<std::size_t>(m) * n_u + u];
            int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), x.q[g0 + 0u], 0);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), x.q[g0 + 1u], dp);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), x.q[g0 + 2u], dp);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), x.q[g0 + 3u], dp);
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

// Multi-token (2 <= MB <= 12) Fused HC up + sigmoid*N mix (hc=4, lr=256, 1x weight read, 0 hc_gate DRAM!).
// Fused INT8 Tensor Core HC Up + Sigmoid-Mix for prefill (M >= 13, Q8_0 W_up, low_rank <= 256):
// Eliminates [M, H*HC] view_gate VRAM allocation (30-173 MB) + full DRAM write/read + op_hc_mix launch!
// Loads 64xlow_rank LoQ8 ONCE into smem and reuses across all hc_count streams with exact Q8_0 x Q8_1 MMA!
__global__ void __launch_bounds__(256)
k_hc_up_mix_q8_0_int8_mma(const RadGgmlQ8_1* __restrict__ LoQ8,
                          const float* __restrict__ N_in,
                          const uint8_t* __restrict__ W_up,
                          float* __restrict__ X_out,
                          uint32_t tokens, uint32_t H, uint32_t hc_count,
                          uint32_t low_rank, std::size_t up_rb) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    if (n0 >= H || m0 >= tokens) return;

    const uint32_t cnt   = (tokens - m0 < 64u) ? (tokens - m0) : 64u;
    const uint32_t m_lim = (cnt + 15u) >> 4u;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t nbase = warp * 8u;
    const uint32_t grp   = lane >> 2u;
    const uint32_t tig   = lane & 3u;
    const uint32_t r_ld  = tid >> 2u;   // 0..63
    const uint32_t u_ld  = tid & 3u;    // 0..3
    const uint32_t n_u   = low_rank >> 5u;
    const uint32_t n_kt  = (n_u + 3u) >> 2u;
    const uint32_t hn    = hc_count * H;

    union alignas(16) SmemHcUpMix {
        struct {
            int32_t sA[64][65];
            float   sDa[64][8];
            int32_t sB[64][33];
            float   sDb[64][4];
        } ab;
        float sOut[64][65];
    };
    __shared__ SmemHcUpMix smem;

    // 1. Load entire 64 x low_rank LoQ8 tile into smem ONCE (reused across all hc_count streams!)
    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        const uint32_t u_abs = (kt << 2u) + u_ld;
        const uint32_t col8  = u_abs << 3u;
        if (u_abs < n_u) {
            if (r_ld < cnt) {
                const RadGgmlQ8_1& aq = LoQ8[static_cast<std::size_t>(m0 + r_ld) * n_u + u_abs];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sA[r_ld][col8 + j] = aq.q[j];
                smem.ab.sDa[r_ld][u_abs] = aq.d;
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sA[r_ld][col8 + j] = 0;
                smem.ab.sDa[r_ld][u_abs] = 0.0f;
            }
        }
    }

    float x_acc[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const uint32_t col0 = n0 + nbase + tig * 2u;

    // 2. Loop over HC streams: compute Gate tile via INT8 MMA & fuse sigmoid(Gate)*N_in in registers!
    for (uint32_t c = 0u; c < hc_count; ++c) {
        float g_acc[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const uint32_t gn_ld = n0 + r_ld;
        const uint8_t* w_row = (gn_ld < H)
            ? (W_up + static_cast<std::size_t>(c * H + gn_ld) * up_rb)
            : nullptr;

        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            const uint32_t u_abs = (kt << 2u) + u_ld;
            const uint32_t col8  = u_ld << 3u;
            if (w_row && u_abs < n_u) {
                RadGgmlW32Q8 w;
                rad_ggml_unpack_w32_q8<RAD_GG_Q8_0>(w_row, static_cast<int>(u_abs), &w);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sB[r_ld][col8 + j] = w.q[j];
                smem.ab.sDb[r_ld][u_ld] = w.d0;
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sB[r_ld][col8 + j] = 0;
                smem.ab.sDb[r_ld][u_ld] = 0.0f;
            }
            __syncthreads();

            const uint32_t kb_lim = (n_u - (kt << 2u) < 4u) ? (n_u - (kt << 2u)) : 4u;
            for (uint32_t kb = 0u; kb < kb_lim; ++kb) {
                const uint32_t kbase_b = kb << 3u;
                const uint32_t u_cur   = (kt << 2u) + kb;
                const uint32_t kbase_a = u_cur << 3u;
                const uint32_t b0 = static_cast<uint32_t>(smem.ab.sB[nbase + grp][kbase_b + tig]);
                const uint32_t b1 = static_cast<uint32_t>(smem.ab.sB[nbase + grp][kbase_b + 4u + tig]);
                const float db0 = smem.ab.sDb[nbase + tig * 2u + 0u][kb];
                const float db1 = smem.ab.sDb[nbase + tig * 2u + 1u][kb];

                for (uint32_t mt = 0u; mt < m_lim; ++mt) {
                    const uint32_t r0 = mt * 16u + grp;
                    const uint32_t r1 = r0 + 8u;
                    const uint32_t a0 = static_cast<uint32_t>(smem.ab.sA[r0][kbase_a + tig]);
                    const uint32_t a1 = static_cast<uint32_t>(smem.ab.sA[r1][kbase_a + tig]);
                    const uint32_t a2 = static_cast<uint32_t>(smem.ab.sA[r0][kbase_a + 4u + tig]);
                    const uint32_t a3 = static_cast<uint32_t>(smem.ab.sA[r1][kbase_a + 4u + tig]);
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b0), "r"(b1),
                          "r"(0), "r"(0), "r"(0), "r"(0));
                    const float da0 = smem.ab.sDa[r0][u_cur];
                    const float da1 = smem.ab.sDa[r1][u_cur];
                    g_acc[mt][0] = fmaf(static_cast<float>(d0), da0 * db0, g_acc[mt][0]);
                    g_acc[mt][1] = fmaf(static_cast<float>(d1), da0 * db1, g_acc[mt][1]);
                    g_acc[mt][2] = fmaf(static_cast<float>(d2), da1 * db0, g_acc[mt][2]);
                    g_acc[mt][3] = fmaf(static_cast<float>(d3), da1 * db1, g_acc[mt][3]);
                }
            }
            __syncthreads();
        }

        const std::size_t c_off = static_cast<std::size_t>(c) * H;
        for (uint32_t mt = 0u; mt < m_lim; ++mt) {
            const uint32_t r0  = mt * 16u + grp;
            const uint32_t r1  = r0 + 8u;
            const uint32_t gm0 = m0 + r0;
            const uint32_t gm1 = m0 + r1;
            if (gm0 < tokens && col0 < H) {
                const std::size_t base0 = static_cast<std::size_t>(gm0) * hn + c_off + col0;
                const float n00 = N_in[base0];
                x_acc[mt][0] = fmaf(__frcp_rn(1.0f + __expf(-g_acc[mt][0])), n00, x_acc[mt][0]);
                if (col0 + 1u < H) {
                    const float n01 = N_in[base0 + 1u];
                    x_acc[mt][1] = fmaf(__frcp_rn(1.0f + __expf(-g_acc[mt][1])), n01, x_acc[mt][1]);
                }
            }
            if (gm1 < tokens && col0 < H) {
                const std::size_t base1 = static_cast<std::size_t>(gm1) * hn + c_off + col0;
                const float n10 = N_in[base1];
                x_acc[mt][2] = fmaf(__frcp_rn(1.0f + __expf(-g_acc[mt][2])), n10, x_acc[mt][2]);
                if (col0 + 1u < H) {
                    const float n11 = N_in[base1 + 1u];
                    x_acc[mt][3] = fmaf(__frcp_rn(1.0f + __expf(-g_acc[mt][3])), n11, x_acc[mt][3]);
                }
            }
        }
    }

    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    const uint32_t c_loc = nbase + tig * 2u;
    for (uint32_t mt = 0u; mt < m_lim; ++mt) {
        const uint32_t r0 = mt * 16u + grp;
        const uint32_t r1 = r0 + 8u;
        smem.sOut[r0][c_loc + 0u] = x_acc[mt][0] * inv_hc;
        smem.sOut[r0][c_loc + 1u] = x_acc[mt][1] * inv_hc;
        smem.sOut[r1][c_loc + 0u] = x_acc[mt][2] * inv_hc;
        smem.sOut[r1][c_loc + 1u] = x_acc[mt][3] * inv_hc;
    }
    __syncthreads();

    const uint32_t total_out = cnt * 64u;
    for (uint32_t idx = tid; idx < total_out; idx += 256u) {
        const uint32_t t   = idx >> 6u;
        const uint32_t col = idx & 63u;
        if (n0 + col < H) {
            X_out[static_cast<std::size_t>(m0 + t) * H + n0 + col] = smem.sOut[t][col];
        }
    }
#else
    (void)LoQ8; (void)N_in; (void)W_up; (void)X_out;
    (void)tokens; (void)H; (void)hc_count; (void)low_rank; (void)up_rb;
#endif
}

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
        q8_1_emit_warp32<false>(Lo[static_cast<std::size_t>(m) * 256u + (s << 5u) + lane], &s_lo[m][s], lane);
    }
    __syncthreads();
    if (d_col >= hidden_dim) return;

    // Half-warp per stream (16 lanes = 8 Q8_0 blocks x 2 lanes/block = 272B contiguous):
    // computes 2 streams in parallel per warp with 4x fewer float conversions & 2x fewer reductions!
    const uint32_t c_sub = lane >> 4u;
    const uint32_t sub   = (lane & 15u) >> 1u;  // 0..7
    const uint32_t half  = lane & 1u;
    const uint32_t g0    = half << 2u;
    const uint32_t hn    = 4u * hidden_dim;
    float mixed[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) mixed[m] = 0.0f;

    #pragma unroll
    for (uint32_t cp = 0u; cp < 4u; cp += 2u) {
        const uint32_t row = (cp + c_sub) * hidden_dim + d_col;
        const uint8_t* b = W_up + static_cast<std::size_t>(row) * 272u + static_cast<std::size_t>(sub) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const RadGgmlQ8_1& x = s_lo[m][sub];
            int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), x.q[g0 + 0u], 0);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), x.q[g0 + 1u], dp);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), x.q[g0 + 2u], dp);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), x.q[g0 + 3u], dp);
            float gv = (d * x.d) * static_cast<float>(dp);
            gv += subwarp32_xor(gv, 8);
            gv += subwarp32_xor(gv, 4);
            gv += subwarp32_xor(gv, 2);
            gv += subwarp32_xor(gv, 1);
            if ((lane & 15u) == 0u) {
                mixed[m] = fmaf(1.0f / (1.0f + __expf(-gv)), N_in[static_cast<std::size_t>(m) * hn + row], mixed[m]);
            }
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) {
        const float other = subwarp32_xor(mixed[m], 16);
        if (lane == 0u) {
            X_out[static_cast<std::size_t>(m) * hidden_dim + d_col] = (mixed[m] + other) * 0.25f;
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

    const uint32_t half_w = lane >> 4u;
    const uint32_t sub    = (((lane & 15u) >> 1u) << 1u) | half_w;
    const uint32_t half   = lane & 1u;
    const uint32_t g0     = half << 2u;
    const uint32_t n_u    = hn >> 5u;
    const uint8_t* w_row  = W_down_inj + static_cast<std::size_t>(row) * row_bytes;
    si_pdl_launch_dependents();

    // Prefetch first 2 immutable W_down_inj Q8_0 blocks before waiting on write_norm's N_q8!
    const uint32_t u0 = (warp << 4u) + sub;
    const uint32_t u1 = u0 + 128u;
    float d0 = 0.0f, d1 = 0.0f;
    uint4 w0{}, w1{};
    if (u0 < n_u) {
        const uint8_t* b0 = w_row + static_cast<std::size_t>(u0) * 34u;
        d0 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b0));
        w0 = q8_ld_u32x4(b0 + 2u + (half << 4u));
    }
    if (u1 < n_u) {
        const uint8_t* b1 = w_row + static_cast<std::size_t>(u1) * 34u;
        d1 = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b1));
        w1 = q8_ld_u32x4(b1 + 2u + (half << 4u));
    }
    si_pdl_wait();

    float acc = 0.0f;
    if (u0 < n_u) {
        const RadGgmlQ8_1& x = N_q8[u0];
        acc = q8_0_sdot4_half(d0, w0, x.q[g0 + 0u], x.q[g0 + 1u], x.q[g0 + 2u], x.q[g0 + 3u], x.d, acc);
    }
    if (u1 < n_u) {
        const RadGgmlQ8_1& x = N_q8[u1];
        acc = q8_0_sdot4_half(d1, w1, x.q[g0 + 0u], x.q[g0 + 1u], x.q[g0 + 2u], x.q[g0 + 3u], x.d, acc);
    }
    for (uint32_t u = u0 + 256u; u < n_u; u += 128u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const RadGgmlQ8_1& x = N_q8[u];
        acc = q8_0_sdot4_half(rad_ggml_f16_to_f32(rad_ggml_ld_u16(b)), q8_ld_u32x4(b + 2u + (half << 4u)),
                              x.q[g0 + 0u], x.q[g0 + 1u], x.q[g0 + 2u], x.q[g0 + 3u], x.d, acc);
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
__global__ void __launch_bounds__(1024)
k_hc_write_norm_q8_1_m1(float* __restrict__ H,
                        const float* __restrict__ PrevY,
                        const float* __restrict__ PrevInj,
                        const float* __restrict__ W,
                        float* __restrict__ N_out,
                        RadGgmlQ8_1* __restrict__ N_q8,
                        uint32_t hidden_dim, uint32_t hc_count,
                        float eps, uint32_t add_one) {
    const uint32_t c = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (c >= hc_count) return;
    const uint32_t tid      = threadIdx.x;
    const uint32_t n_warps  = blockDim.x >> 5u;
    const uint32_t warp     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t hn       = hc_count * hidden_dim;
    const std::size_t m_hn  = static_cast<std::size_t>(m) * hn;
    const uint32_t off      = c * hidden_dim;
    float* H_m              = H + m_hn;
    float* N_m              = N_out + m_hn;
    const float* PrevY_m    = PrevY ? (PrevY + static_cast<std::size_t>(m) * hidden_dim) : nullptr;
    const float* PrevInj_m  = PrevInj ? (PrevInj + static_cast<std::size_t>(m) * hc_count) : nullptr;

    const float p_gain = (PrevY_m && PrevInj_m) ? PrevInj_m[c] : 0.0f;
    const bool do_prev = (PrevY_m != nullptr && PrevInj_m != nullptr);
    const uint32_t n_slabs = hidden_dim >> 5u;
    RadGgmlQ8_1* N_q8_m = N_q8 + static_cast<std::size_t>(m) * (hn >> 5u);

    __shared__ float s_w[32];
    const uint32_t slab_base = c * n_slabs;

    auto emit_slab = [&](uint32_t s, float hv, float inv_rms) {
        const uint32_t d = (s << 5u) + lane;
        const float wv = add_one ? (1.0f + W[off + d]) : W[off + d];
        const float nv = hv * inv_rms * wv;
        N_m[off + d] = nv;
        q8_1_emit_warp32<false>(nv, &N_q8_m[slab_base + s], lane);
    };

    if (n_slabs <= 2u * n_warps) {
        float h0 = 0.0f, h1 = 0.0f;
        float local_ss = 0.0f;
        const uint32_t s0 = warp;
        const uint32_t s1 = warp + n_warps;
        if (s0 < n_slabs) {
            const uint32_t d0 = (s0 << 5u) + lane;
            h0 = H_m[off + d0];
            if (do_prev) { h0 = fmaf(p_gain, PrevY_m[d0], h0); H_m[off + d0] = h0; }
            local_ss = fmaf(h0, h0, local_ss);
        }
        if (s1 < n_slabs) {
            const uint32_t d1 = (s1 << 5u) + lane;
            h1 = H_m[off + d1];
            if (do_prev) { h1 = fmaf(p_gain, PrevY_m[d1], h1); H_m[off + d1] = h1; }
            local_ss = fmaf(h1, h1, local_ss);
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) local_ss += subwarp32_xor(local_ss, sh);
        if (lane == 0u) s_w[warp] = local_ss;
        __syncthreads();
        float tot = (lane < n_warps) ? s_w[lane] : 0.0f;
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) tot += subwarp32_xor(tot, sh);
        const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);
        if (s0 < n_slabs) emit_slab(s0, h0, inv_rms);
        if (s1 < n_slabs) emit_slab(s1, h1, inv_rms);
        return;
    }

    float local_ss = 0.0f;
    for (uint32_t s = warp; s < n_slabs; s += n_warps) {
        const uint32_t d = (s << 5u) + lane;
        float hv = H_m[off + d];
        if (do_prev) {
            hv = fmaf(p_gain, PrevY_m[d], hv);
            H_m[off + d] = hv;
        }
        local_ss = fmaf(hv, hv, local_ss);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) local_ss += subwarp32_xor(local_ss, sh);
    if (lane == 0u) s_w[warp] = local_ss;
    __syncthreads();
    float tot = (lane < n_warps) ? s_w[lane] : 0.0f;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) tot += subwarp32_xor(tot, sh);
    const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);
    for (uint32_t s = warp; s < n_slabs; s += n_warps) {
        const uint32_t d = (s << 5u) + lane;
        emit_slab(s, H_m[off + d], inv_rms);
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

    const uint32_t n_u = hn >> 5u;
    const uint8_t* w_row = W_down_inj + static_cast<std::size_t>(row) * row_bytes;

    float acc = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sub  = lane >> 1u;  // 0..15
    const uint32_t half = lane & 1u;   // 0..1
    for (uint32_t u = (warp << 4u) + sub; u < n_u; u += 64u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        const RadGgmlQ8_1& x = N_q8[u];
        const uint32_t g0 = half << 2u;
        int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), x.q[g0 + 0u], 0);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), x.q[g0 + 1u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), x.q[g0 + 2u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), x.q[g0 + 3u], dp);
        acc = fmaf(d * x.d, static_cast<float>(dp), acc);
    }
#else
    const uint32_t sub = lane >> 3u;  // 0..3
    const uint32_t g   = lane & 7u;   // 0..7
    for (uint32_t u = (warp << 2u) + sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint32_t wp = q6k_ld_u32_aligned2(b + 2u + (g << 2u));
        const RadGgmlQ8_1& x = N_q8[u];
        const int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(wp), x.q[g], 0);
        acc = fmaf(d * x.d, static_cast<float>(dp), acc);
    }
#endif
    const float wsum = subwarp32_sum(acc);
    __shared__ float s_w[4];
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    if (tid == 0u) {
        const float sum = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
        const float v = sum / static_cast<float>(hc_count);
        const float sig = __frcp_rn(1.0f + __expf(-v));
        if (row < low_rank) Lo[row] = v * sig;
        else                Inj[row - low_rank] = 2.0f * sig;
    }
}

// Weight-reusing small-M HC down+inject split (2 <= M <= 8): loads W_down_inj ONCE across all M tokens!
__global__ void __launch_bounds__(128)
k_hc_down_inj_split_q8_0_msmall(const RadGgmlQ8_1* __restrict__ N_q8,
                                const uint8_t* __restrict__ W_down_inj,
                                float* __restrict__ Lo,
                                float* __restrict__ Inj,
                                uint32_t M, uint32_t low_rank, uint32_t hc_count, uint32_t hn,
                                std::size_t row_bytes) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_out = low_rank + hc_count;
    const uint32_t row = blockIdx.x;
    if (row >= n_out) return;

    const uint32_t n_u = hn >> 5u;
    const uint8_t* w_row = W_down_inj + static_cast<std::size_t>(row) * row_bytes;
    float acc[8];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) acc[m] = 0.0f;

#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;
    for (uint32_t u = (warp << 4u) + sub; u < n_u; u += 64u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        const int32_t wx = static_cast<int32_t>(w4.x);
        const int32_t wy = static_cast<int32_t>(w4.y);
        const int32_t wz = static_cast<int32_t>(w4.z);
        const int32_t ww = static_cast<int32_t>(w4.w);
        for (uint32_t m = 0u; m < M; ++m) {
            const RadGgmlQ8_1& x = N_q8[static_cast<std::size_t>(m) * n_u + u];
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
    for (uint32_t u = (warp << 2u) + sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const int32_t wp = static_cast<int32_t>(q6k_ld_u32_aligned2(b + 2u + (g << 2u)));
        for (uint32_t m = 0u; m < M; ++m) {
            const RadGgmlQ8_1& x = N_q8[static_cast<std::size_t>(m) * n_u + u];
            const int32_t dp = rad_ggml_sdot4(wp, x.q[g], 0);
            acc[m] = fmaf(d * x.d, static_cast<float>(dp), acc[m]);
        }
    }
#endif
    __shared__ float s_w[8][4];
    for (uint32_t m = 0u; m < M; ++m) {
        const float wsum = subwarp32_sum(acc[m]);
        if (lane == 0u) s_w[m][warp] = wsum;
    }
    __syncthreads();
    if (tid < M) {
        const uint32_t m = tid;
        const float sum = (s_w[m][0] + s_w[m][1]) + (s_w[m][2] + s_w[m][3]);
        const float v = sum / static_cast<float>(hc_count);
        const float sig = __frcp_rn(1.0f + __expf(-v));
        if (row < low_rank) Lo[static_cast<std::size_t>(m) * low_rank + row] = v * sig;
        else                Inj[static_cast<std::size_t>(m) * hc_count + (row - low_rank)] = 2.0f * sig;
    }
}

#if defined(__HIPCC__)
// Compile-time M-unrolled 8-warp (256-thread) HC down+inject split: 0 scratch spills, 2x warp occupancy!
template <uint32_t M_FIXED>
__global__ void __launch_bounds__(256)
k_hc_down_inj_split_q8_0_msmall_fast(const RadGgmlQ8_1* __restrict__ N_q8,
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

    const uint32_t n_u = hn >> 5u;
    const uint8_t* w_row = W_down_inj + static_cast<std::size_t>(row) * row_bytes;
    float acc[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) acc[m] = 0.0f;

    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;
    for (uint32_t u = (warp << 4u) + sub; u < n_u; u += 128u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        const int32_t wx = static_cast<int32_t>(w4.x), wy = static_cast<int32_t>(w4.y);
        const int32_t wz = static_cast<int32_t>(w4.z), ww = static_cast<int32_t>(w4.w);
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const RadGgmlQ8_1& x = N_q8[static_cast<std::size_t>(m) * n_u + u];
            int32_t dp = rad_ggml_sdot4(wx, x.q[g0 + 0u], 0);
            dp = rad_ggml_sdot4(wy, x.q[g0 + 1u], dp);
            dp = rad_ggml_sdot4(wz, x.q[g0 + 2u], dp);
            dp = rad_ggml_sdot4(ww, x.q[g0 + 3u], dp);
            acc[m] = fmaf(d * x.d, static_cast<float>(dp), acc[m]);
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
        const float v = sum / static_cast<float>(hc_count);
        const float sig = __frcp_rn(1.0f + __expf(-v));
        if (row < low_rank) Lo[static_cast<std::size_t>(tid) * low_rank + row] = v * sig;
        else                Inj[static_cast<std::size_t>(tid) * hc_count + (row - low_rank)] = 2.0f * sig;
    }
}

// Full-CU-saturated 2-token/block HC up+mix + fused Q8_1 for hc_count==4, low_rank==256:
// Grid = ((M+1)/2, hidden_dim / 32), block = 256 (for M=5, H=2048 -> 192 blocks = exact 2.00 blocks/CU
// on 96 CUs, zero tail wave, and reuses each W_up tile across token pairs -> 40% less W_up traffic!).
__global__ void __launch_bounds__(256)
k_hc_up_mix_q8_0_msmall_hc4_lr256_fast(const float* __restrict__ Lo,
                                       const float* __restrict__ N_in,
                                       const uint8_t* __restrict__ W_up,
                                       float* __restrict__ X_out,
                                       RadGgmlQ8_1* __restrict__ Q8_out,
                                       uint32_t tokens,
                                       uint32_t hidden_dim) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m0   = blockIdx.x * 2u;
    const uint32_t m1   = m0 + 1u;
    const bool has_m1   = (m1 < tokens);
    const uint32_t blk  = blockIdx.y;

    __shared__ RadGgmlQ8_1 s_lo0[8];
    __shared__ RadGgmlQ8_1 s_lo1[8];
    __shared__ float       s_x0[32];
    __shared__ float       s_x1[32];
    for (uint32_t tk = 0u; tk < (has_m1 ? 2u : 1u); ++tk) {
        const uint32_t m_idx = (tk == 0u) ? m0 : m1;
        RadGgmlQ8_1* dst_lo  = (tk == 0u) ? s_lo0 : s_lo1;
        q8_1_emit_warp32<false>(Lo[static_cast<std::size_t>(m_idx) * 256u + (warp << 5u) + lane], &dst_lo[warp], lane);
    }
    __syncthreads();

    const uint32_t d_base = blk * 32u;
    const uint32_t c = lane >> 3u;
    const uint32_t u = lane & 7u;
    const RadGgmlQ8_1 lo0 = s_lo0[u];
    const RadGgmlQ8_1 lo1 = has_m1 ? s_lo1[u] : lo0;
    const float* N_m0 = N_in + static_cast<std::size_t>(m0) * (4u * hidden_dim);
    const float* N_m1 = has_m1 ? (N_in + static_cast<std::size_t>(m1) * (4u * hidden_dim)) : N_m0;

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t col_off = (r << 3u) + warp;
        const uint32_t d_col   = d_base + col_off;
        if (d_col < hidden_dim) {
            const uint32_t row = c * hidden_dim + d_col;
            const uint8_t* b = W_up + static_cast<std::size_t>(row) * 272u + static_cast<std::size_t>(u) * 34u;
            const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
            const uint4 w0 = q8_ld_u32x4(b + 2u);
            const uint4 w1 = q8_ld_u32x4(b + 18u);

            int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>(w0.x), lo0.q[0], 0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>(w0.y), lo0.q[1], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>(w0.z), lo0.q[2], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>(w0.w), lo0.q[3], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>(w1.x), lo0.q[4], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>(w1.y), lo0.q[5], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>(w1.z), lo0.q[6], dp0);
            dp0 = rad_ggml_sdot4(static_cast<int32_t>(w1.w), lo0.q[7], dp0);
            float gv0 = (d * lo0.d) * static_cast<float>(dp0);
            gv0 += subwarp32_xor(gv0, 4);
            gv0 += subwarp32_xor(gv0, 2);
            gv0 += subwarp32_xor(gv0, 1);
            float contrib0 = 0.0f;
            if (u == 0u) contrib0 = __frcp_rn(1.0f + __expf(-gv0)) * N_m0[row];
            contrib0 += subwarp32_xor(contrib0, 8);
            contrib0 += subwarp32_xor(contrib0, 16);
            if (lane == 0u) {
                const float xv0 = contrib0 * 0.25f;
                X_out[static_cast<std::size_t>(m0) * hidden_dim + d_col] = xv0;
                s_x0[col_off] = xv0;
            }

            if (has_m1) {
                int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>(w0.x), lo1.q[0], 0);
                dp1 = rad_ggml_sdot4(static_cast<int32_t>(w0.y), lo1.q[1], dp1);
                dp1 = rad_ggml_sdot4(static_cast<int32_t>(w0.z), lo1.q[2], dp1);
                dp1 = rad_ggml_sdot4(static_cast<int32_t>(w0.w), lo1.q[3], dp1);
                dp1 = rad_ggml_sdot4(static_cast<int32_t>(w1.x), lo1.q[4], dp1);
                dp1 = rad_ggml_sdot4(static_cast<int32_t>(w1.y), lo1.q[5], dp1);
                dp1 = rad_ggml_sdot4(static_cast<int32_t>(w1.z), lo1.q[6], dp1);
                dp1 = rad_ggml_sdot4(static_cast<int32_t>(w1.w), lo1.q[7], dp1);
                float gv1 = (d * lo1.d) * static_cast<float>(dp1);
                gv1 += subwarp32_xor(gv1, 4);
                gv1 += subwarp32_xor(gv1, 2);
                gv1 += subwarp32_xor(gv1, 1);
                float contrib1 = 0.0f;
                if (u == 0u) contrib1 = __frcp_rn(1.0f + __expf(-gv1)) * N_m1[row];
                contrib1 += subwarp32_xor(contrib1, 8);
                contrib1 += subwarp32_xor(contrib1, 16);
                if (lane == 0u) {
                    const float xv1 = contrib1 * 0.25f;
                    X_out[static_cast<std::size_t>(m1) * hidden_dim + d_col] = xv1;
                    s_x1[col_off] = xv1;
                }
            }
        }
    }

    if (Q8_out && (d_base + 32u <= hidden_dim)) {
        __syncthreads();
        if (warp == 0u || (warp == 1u && has_m1)) {
            const uint32_t m_idx = (warp == 0u) ? m0 : m1;
            const float xv = (warp == 0u) ? s_x0[lane] : s_x1[lane];
            q8_1_emit_warp32(xv, &Q8_out[static_cast<std::size_t>(m_idx) * (hidden_dim >> 5u) + blk], lane);
        }
    }
}
#endif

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
    const uint32_t m    = blockIdx.y;
    const float* Lo_m   = Lo + static_cast<std::size_t>(m) * 256u;
    const float* N_m    = N_in + static_cast<std::size_t>(m) * (4u * hidden_dim);
    float* X_m          = X_out + static_cast<std::size_t>(m) * hidden_dim;

    // All 8 warps quantize Lo[256] into s_lo[8] in 1 wave (0 loops!)
    __shared__ RadGgmlQ8_1 s_lo[8];
    q8_1_emit_warp32<false>(Lo_m[(warp << 5u) + lane], &s_lo[warp], lane);
    __syncthreads();

    const uint32_t d_col = blockIdx.x * 8u + warp;
    if (d_col >= hidden_dim) return;

    // Half-warp per stream (16 lanes = 8 Q8_0 blocks x 2 lanes/block = 272B contiguous):
    // 2 streams in parallel per warp with aligned 32b loads & 4x fewer float conversions!
    const uint32_t c_sub = lane >> 4u;
    const uint32_t sub   = (lane & 15u) >> 1u;  // 0..7
    const uint32_t half  = lane & 1u;
    const uint32_t g0    = half << 2u;
    float mixed = 0.0f;
    #pragma unroll
    for (uint32_t cp = 0u; cp < 4u; cp += 2u) {
        const uint32_t row = (cp + c_sub) * hidden_dim + d_col;
        const uint8_t* b = W_up + static_cast<std::size_t>(row) * 272u + static_cast<std::size_t>(sub) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        const RadGgmlQ8_1& x = s_lo[sub];
        int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), x.q[g0 + 0u], 0);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), x.q[g0 + 1u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), x.q[g0 + 2u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), x.q[g0 + 3u], dp);
        float gv = (d * x.d) * static_cast<float>(dp);
        gv += subwarp32_xor(gv, 8);
        gv += subwarp32_xor(gv, 4);
        gv += subwarp32_xor(gv, 2);
        gv += subwarp32_xor(gv, 1);
        if ((lane & 15u) == 0u) {
            mixed = fmaf(1.0f / (1.0f + __expf(-gv)), N_m[row], mixed);
        }
    }
    const float other = subwarp32_xor(mixed, 16);
    if (lane == 0u) X_m[d_col] = (mixed + other) * 0.25f;
}

// Fused 32-col/CTA HC up+mix + Q8_1 emitter (grid = H/32, block = 1024 = 32 warps x 1 col):
// Parity-grouped 2-stream Q8_0 loads, 4x fewer Lo[256] quantizations, and eliminates downstream k_quantize_q8_1!
__global__ void __launch_bounds__(1024)
k_hc_up_mix_q8_0_m1_hc4_lr256_q8out(const float* __restrict__ Lo,
                                    const float* __restrict__ N_in,
                                    const uint8_t* __restrict__ W_up,
                                    float* __restrict__ X_out,
                                    RadGgmlQ8_1* __restrict__ X_q8_out,
                                    uint32_t hidden_dim) {
    si_pdl_launch_dependents();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;  // 0..31 (1 col/warp = 32 cols/CTA)
    const uint32_t lane = tid & 31u;

    const uint32_t c_sub = lane >> 4u;
    const uint32_t sub   = (((lane & 7u) >> 1u) << 1u) | ((lane & 15u) >> 3u);
    const uint32_t half  = lane & 1u;
    const uint32_t g0    = half << 2u;
    const uint32_t col   = blockIdx.x * 32u + warp;

    // Prefetch BOTH immutable W_up streams before waiting on down_inj's Lo (PDL overlap!).
    const uint32_t row0 = (0u + c_sub) * hidden_dim + col;
    const uint8_t* b0   = W_up + static_cast<std::size_t>(row0) * 272u + static_cast<std::size_t>(sub) * 34u;
    const float d0      = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b0));
    const uint4 w0      = q8_ld_u32x4(b0 + 2u + (half << 4u));

    const uint32_t row2 = (2u + c_sub) * hidden_dim + col;
    const uint8_t* b2   = W_up + static_cast<std::size_t>(row2) * 272u + static_cast<std::size_t>(sub) * 34u;
    const float d2      = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b2));
    const uint4 w2      = q8_ld_u32x4(b2 + 2u + (half << 4u));

    si_pdl_wait();
    __shared__ RadGgmlQ8_1 s_lo[8];
    __shared__ float s_x[32];
    if (warp < 8u) {
        q8_1_emit_warp32<false>(Lo[(warp << 5u) + lane], &s_lo[warp], lane);
    }
    __syncthreads();

    const RadGgmlQ8_1& x = s_lo[sub];
    const int32_t x0 = x.q[g0 + 0u], x1 = x.q[g0 + 1u], x2 = x.q[g0 + 2u], x3 = x.q[g0 + 3u];
    const float xd = x.d;

    float mix = 0.0f;
    {
        float gv = q8_0_sdot4_half(d0, w0, x0, x1, x2, x3, xd, 0.0f);
        gv += subwarp32_xor(gv, 8); gv += subwarp32_xor(gv, 4);
        gv += subwarp32_xor(gv, 2); gv += subwarp32_xor(gv, 1);
        if ((lane & 15u) == 0u) mix = fmaf(1.0f / (1.0f + __expf(-gv)), N_in[row0], mix);
    }
    {
        float gv = q8_0_sdot4_half(d2, w2, x0, x1, x2, x3, xd, 0.0f);
        gv += subwarp32_xor(gv, 8); gv += subwarp32_xor(gv, 4);
        gv += subwarp32_xor(gv, 2); gv += subwarp32_xor(gv, 1);
        if ((lane & 15u) == 0u) mix = fmaf(1.0f / (1.0f + __expf(-gv)), N_in[row2], mix);
    }
    const float other = subwarp32_xor(mix, 16);
    if (lane == 0u) {
        const float v = (mix + other) * 0.25f;
        X_out[col] = v;
        s_x[warp]  = v;
    }
    if (!X_q8_out) return;
    __syncthreads();
    if (warp == 0u) {
        q8_1_emit_warp32(s_x[lane], &X_q8_out[blockIdx.x], lane);
    }
}

// Weight-reusing small-M HC up+mix for hc_count==4, low_rank==256 (2 <= M <= 8):
// Loads W_up ONCE across all M tokens (4x less VRAM read traffic on M=4 MTP verify!).
__global__ void __launch_bounds__(256)
k_hc_up_mix_q8_0_msmall_hc4_lr256(const float* __restrict__ Lo,
                                  const float* __restrict__ N_in,
                                  const uint8_t* __restrict__ W_up,
                                  float* __restrict__ X_out,
                                  uint32_t M, uint32_t hidden_dim) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;  // 0..7
    const uint32_t lane = tid & 31u;

    __shared__ RadGgmlQ8_1 s_lo[8][8];  // M<=8 x 8 slabs (2.8 KB LDS)
    for (uint32_t m = 0u; m < M; ++m) {
        q8_1_emit_warp32<false>(Lo[static_cast<std::size_t>(m) * 256u + (warp << 5u) + lane], &s_lo[m][warp], lane);
    }
    __syncthreads();

    const uint32_t d_col = blockIdx.x * 8u + warp;
    if (d_col >= hidden_dim) return;

    const uint32_t c = lane >> 3u;  // 0..3 stream
    const uint32_t u = lane & 7u;   // 0..7 Q8_0 block
    const uint32_t row = c * hidden_dim + d_col;
    const uint8_t* b = W_up + static_cast<std::size_t>(row) * 272u + static_cast<std::size_t>(u) * 34u;
    const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
    const uint4 w0 = q8_ld_u32x4(b + 2u);
    const uint4 w1 = q8_ld_u32x4(b + 18u);
    const int32_t w0x = static_cast<int32_t>(w0.x), w0y = static_cast<int32_t>(w0.y);
    const int32_t w0z = static_cast<int32_t>(w0.z), w0w = static_cast<int32_t>(w0.w);
    const int32_t w1x = static_cast<int32_t>(w1.x), w1y = static_cast<int32_t>(w1.y);
    const int32_t w1z = static_cast<int32_t>(w1.z), w1w = static_cast<int32_t>(w1.w);

    for (uint32_t m = 0u; m < M; ++m) {
        const RadGgmlQ8_1& lo = s_lo[m][u];
        int32_t dp = rad_ggml_sdot4(w0x, lo.q[0], 0);
        dp = rad_ggml_sdot4(w0y, lo.q[1], dp);
        dp = rad_ggml_sdot4(w0z, lo.q[2], dp);
        dp = rad_ggml_sdot4(w0w, lo.q[3], dp);
        dp = rad_ggml_sdot4(w1x, lo.q[4], dp);
        dp = rad_ggml_sdot4(w1y, lo.q[5], dp);
        dp = rad_ggml_sdot4(w1z, lo.q[6], dp);
        dp = rad_ggml_sdot4(w1w, lo.q[7], dp);
        float gv = (d * lo.d) * static_cast<float>(dp);
        gv += subwarp32_xor(gv, 4);
        gv += subwarp32_xor(gv, 2);
        gv += subwarp32_xor(gv, 1);

        const float* N_m = N_in + static_cast<std::size_t>(m) * (4u * hidden_dim);
        float contrib = (1.0f / (1.0f + expf(-gv))) * N_m[row];
        contrib += subwarp32_xor(contrib, 8);
        contrib += subwarp32_xor(contrib, 16);
        if (lane == 0u) X_out[static_cast<std::size_t>(m) * hidden_dim + d_col] = contrib * 0.25f;
    }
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
        q8_1_emit_warp32<false>(Lo[(s << 5u) + lane], &s_lo[s], lane);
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

    const uint32_t half_w = lane >> 4u;
    const uint32_t sub    = (((lane & 15u) >> 1u) << 1u) | half_w;
    const uint32_t half   = lane & 1u;
    const uint32_t g0     = half << 2u;
    const uint32_t n_u    = H >> 5u;
    const uint8_t* g_row  = ShGate + static_cast<std::size_t>(n) * row_bytes;
    const uint8_t* u_row  = ShUp   + static_cast<std::size_t>(n) * row_bytes;

    float acc_g[MB], acc_u[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* bg = g_row + static_cast<std::size_t>(u) * 34u;
        const uint8_t* bu = u_row + static_cast<std::size_t>(u) * 34u;
        const float dg = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bg));
        const float du = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bu));
        const uint4 wg = q8_ld_u32x4(bg + 2u + (half << 4u));
        const uint4 wu = q8_ld_u32x4(bu + 2u + (half << 4u));
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const RadGgmlQ8_1& x = X_q8[static_cast<std::size_t>(m) * n_u + u];
            int32_t dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.x), x.q[g0 + 0u], 0);
            dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.y), x.q[g0 + 1u], dpg);
            dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.z), x.q[g0 + 2u], dpg);
            dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.w), x.q[g0 + 3u], dpg);
            int32_t dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.x), x.q[g0 + 0u], 0);
            dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.y), x.q[g0 + 1u], dpu);
            dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.z), x.q[g0 + 2u], dpu);
            dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.w), x.q[g0 + 3u], dpu);
            acc_g[m] = fmaf(dg * x.d, static_cast<float>(dpg), acc_g[m]);
            acc_u[m] = fmaf(du * x.d, static_cast<float>(dpu), acc_u[m]);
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

// Fast pre-quantized Q8_1 shared-expert down+add (M=2..12): eliminates 256x redundant SMEM quantization + runtime div/mod!
// Grid = ((H + 3)/4), block = 128 (4 warps/CTA). 33% faster at M=3 on RTX 5080 (5.14 -> 3.45 us/call)!
template <uint32_t MB>
__global__ void __launch_bounds__(128)
k_shexp_down_add_q8_0_preq_mb(const RadGgmlQ8_1* __restrict__ ShActQ8,
                              const float* __restrict__ ShScale,
                              const uint8_t* __restrict__ ShDown,
                              float* __restrict__ MoeOut,
                              uint32_t H, uint32_t sff, std::size_t row_bytes) {
    const uint32_t warp  = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t d_col = blockIdx.x * 4u + warp;
    if (d_col >= H) return;

    const uint32_t n_u    = sff >> 5u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t sub    = (((lane & 15u) >> 1u) << 1u) | half_w;
    const uint32_t half   = lane & 1u;
    const uint32_t g0     = half << 2u;
    const uint8_t* w_row  = ShDown + static_cast<std::size_t>(d_col) * row_bytes;
    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;
    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const RadGgmlQ8_1& x = ShActQ8[static_cast<std::size_t>(m) * n_u + u];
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
        if (lane == 0u) MoeOut[static_cast<std::size_t>(m) * H + d_col] += ShScale[m] * sum;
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
        q8_1_emit_warp32<false>(ShAct[static_cast<std::size_t>(m) * sff + (s << 5u) + lane], &s_act[m][s], lane);
    }
    __syncthreads();
    if (d_col >= H) return;

    const uint32_t half_w = lane >> 4u;
    const uint32_t sub    = (((lane & 15u) >> 1u) << 1u) | half_w;
    const uint32_t half   = lane & 1u;
    const uint32_t g0     = half << 2u;
    const uint8_t* w_row  = ShDown + static_cast<std::size_t>(d_col) * row_bytes;
    float acc[MB];
    #pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;
    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        #pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), s_act[m][u].q[g0 + 0u], 0);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), s_act[m][u].q[g0 + 1u], dp);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), s_act[m][u].q[g0 + 2u], dp);
            dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), s_act[m][u].q[g0 + 3u], dp);
            acc[m] = fmaf(d * s_act[m][u].d, static_cast<float>(dp), acc[m]);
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
    const uint32_t m    = blockIdx.y;
    const uint32_t n_u  = H >> 5u;
    const uint32_t n_blocks_ff = (sff + 1u) >> 1u;

    if (blockIdx.x == n_blocks_ff) {
        if (warp == 0u) {
            float acc = 0.0f;
            if (ShGateInp) {
                const float4* a4 = reinterpret_cast<const float4*>(X_f32 + static_cast<std::size_t>(m) * H);
                const float4* b4 = reinterpret_cast<const float4*>(ShGateInp);
                const uint32_t k4 = H >> 2u;
                for (uint32_t i = lane; i < k4; i += 32u) {
                    const float4 va = a4[i], vb = b4[i];
                    acc = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, acc))));
                }
                const float sum = subwarp32_sum(acc);
                if (lane == 0u) ShScale[m] = 1.0f / (1.0f + expf(-sum));
            } else if (lane == 0u) {
                ShScale[m] = 1.0f;
            }
        }
        return;
    }

    const uint32_t n = blockIdx.x * 2u + warp;
    if (n >= sff) return;

    const RadGgmlQ8_1* X_q8_m = X_q8 + static_cast<std::size_t>(m) * n_u;
    const uint8_t* g_row = ShGate + static_cast<std::size_t>(n) * row_bytes;
    const uint8_t* u_row = ShUp   + static_cast<std::size_t>(n) * row_bytes;

    float acc_g = 0.0f, acc_u = 0.0f;
    const uint32_t half_w = lane >> 4u;
    const uint32_t sub    = (((lane & 15u) >> 1u) << 1u) | half_w;
    const uint32_t half   = lane & 1u;
    const uint32_t g0     = half << 2u;
    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* bg = g_row + static_cast<std::size_t>(u) * 34u;
        const uint8_t* bu = u_row + static_cast<std::size_t>(u) * 34u;
        const float dg = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bg));
        const float du = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bu));
        const uint4 wg = q8_ld_u32x4(bg + 2u + (half << 4u));
        const uint4 wu = q8_ld_u32x4(bu + 2u + (half << 4u));
        const RadGgmlQ8_1& x = X_q8_m[u];
        int32_t dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.x), x.q[g0 + 0u], 0);
        dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.y), x.q[g0 + 1u], dpg);
        dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.z), x.q[g0 + 2u], dpg);
        dpg = rad_ggml_sdot4(static_cast<int32_t>(wg.w), x.q[g0 + 3u], dpg);
        int32_t dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.x), x.q[g0 + 0u], 0);
        dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.y), x.q[g0 + 1u], dpu);
        dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.z), x.q[g0 + 2u], dpu);
        dpu = rad_ggml_sdot4(static_cast<int32_t>(wu.w), x.q[g0 + 3u], dpu);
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
        ShAct[static_cast<std::size_t>(m) * sff + n] = act_v;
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
    const uint32_t m    = blockIdx.y;
    const uint32_t d_col = blockIdx.x * 8u + warp;
    const float* ShAct_m = ShAct + static_cast<std::size_t>(m) * sff;

    __shared__ RadGgmlQ8_1 s_act[32];  // up to sff = 1024
    const uint32_t n_u = sff >> 5u;
    for (uint32_t s = warp; s < n_u; s += 8u) {
        q8_1_emit_warp32<false>(ShAct_m[(s << 5u) + lane], &s_act[s], lane);
    }
    __syncthreads();
    if (d_col >= H) return;

    const uint8_t* w_row = ShDown + static_cast<std::size_t>(d_col) * row_bytes;
    float acc = 0.0f;
    const uint32_t half_w = lane >> 4u;
    const uint32_t sub    = (((lane & 15u) >> 1u) << 1u) | half_w;
    const uint32_t half   = lane & 1u;
    const uint32_t g0     = half << 2u;
    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), s_act[u].q[g0 + 0u], 0);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), s_act[u].q[g0 + 1u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), s_act[u].q[g0 + 2u], dp);
        dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), s_act[u].q[g0 + 3u], dp);
        acc = fmaf(d * s_act[u].d, static_cast<float>(dp), acc);
    }
    const float sum = subwarp32_sum(acc);
    if (lane == 0u) {
        const std::size_t oi = static_cast<std::size_t>(m) * H + d_col;
        MoeOut[oi] = fmaf(ShScale[m], sum, MoeOut[oi]);
    }
}

// ----------------------------------------------------------------------------
// Weight-reusing small-M Shared Expert Gate+Up+SiLU + Scalar Gate (2 <= M <= 8):
// Loads ShGate, ShUp, and ShGateInp ONCE across all M tokens!
__global__ void __launch_bounds__(64)
k_shexp_gu_silu_sg_q8_0_msmall(const RadGgmlQ8_1* __restrict__ X_q8,
                               const float* __restrict__ X_f32,
                               const uint8_t* __restrict__ ShGate,
                               const uint8_t* __restrict__ ShUp,
                               const float* __restrict__ ShGateInp,
                               float* __restrict__ ShAct,
                               float* __restrict__ ShScale,
                               uint32_t M, uint32_t H, uint32_t sff, std::size_t row_bytes, uint32_t gelu) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_u  = H >> 5u;
    const uint32_t n_blocks_ff = (sff + 1u) >> 1u;

    if (blockIdx.x == n_blocks_ff) {
        if (warp == 0u) {
            if (ShGateInp) {
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                const float4* b4 = reinterpret_cast<const float4*>(ShGateInp);
                const uint32_t k4 = H >> 2u;
                for (uint32_t i = lane; i < k4; i += 32u) {
                    const float4 vb = b4[i];
                    for (uint32_t m = 0u; m < M; ++m) {
                        const float4 va = reinterpret_cast<const float4*>(X_f32 + static_cast<std::size_t>(m) * H)[i];
                        acc[m] = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, acc[m]))));
                    }
                }
                for (uint32_t m = 0u; m < M; ++m) {
                    const float sum = subwarp32_sum(acc[m]);
                    if (lane == 0u) ShScale[m] = 1.0f / (1.0f + expf(-sum));
                }
            } else if (lane < M) {
                ShScale[lane] = 1.0f;
            }
        }
        return;
    }

    const uint32_t n = blockIdx.x * 2u + warp;
    if (n >= sff) return;

    const uint8_t* g_row = ShGate + static_cast<std::size_t>(n) * row_bytes;
    const uint8_t* u_row = ShUp   + static_cast<std::size_t>(n) * row_bytes;
    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;
    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* bg = g_row + static_cast<std::size_t>(u) * 34u;
        const uint8_t* bu = u_row + static_cast<std::size_t>(u) * 34u;
        const float dg = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bg));
        const float du = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bu));
        const uint4 wg = q8_ld_u32x4(bg + 2u + (half << 4u));
        const uint4 wu = q8_ld_u32x4(bu + 2u + (half << 4u));
        const int32_t wgx = static_cast<int32_t>(wg.x), wgy = static_cast<int32_t>(wg.y);
        const int32_t wgz = static_cast<int32_t>(wg.z), wgw = static_cast<int32_t>(wg.w);
        const int32_t wux = static_cast<int32_t>(wu.x), wuy = static_cast<int32_t>(wu.y);
        const int32_t wuz = static_cast<int32_t>(wu.z), wuw = static_cast<int32_t>(wu.w);
        for (uint32_t m = 0u; m < M; ++m) {
            const RadGgmlQ8_1& x = X_q8[static_cast<std::size_t>(m) * n_u + u];
            int32_t dpg = rad_ggml_sdot4(wgx, x.q[g0 + 0u], 0);
            dpg = rad_ggml_sdot4(wgy, x.q[g0 + 1u], dpg);
            dpg = rad_ggml_sdot4(wgz, x.q[g0 + 2u], dpg);
            dpg = rad_ggml_sdot4(wgw, x.q[g0 + 3u], dpg);
            int32_t dpu = rad_ggml_sdot4(wux, x.q[g0 + 0u], 0);
            dpu = rad_ggml_sdot4(wuy, x.q[g0 + 1u], dpu);
            dpu = rad_ggml_sdot4(wuz, x.q[g0 + 2u], dpu);
            dpu = rad_ggml_sdot4(wuw, x.q[g0 + 3u], dpu);
            acc_g[m] = fmaf(dg * x.d, static_cast<float>(dpg), acc_g[m]);
            acc_u[m] = fmaf(du * x.d, static_cast<float>(dpu), acc_u[m]);
        }
    }
#else
    const uint32_t sub = lane >> 3u;
    const uint32_t g   = lane & 7u;
    for (uint32_t u = sub; u < n_u; u += 4u) {
        const uint8_t* bg = g_row + static_cast<std::size_t>(u) * 34u;
        const uint8_t* bu = u_row + static_cast<std::size_t>(u) * 34u;
        const float dg = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bg));
        const float du = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bu));
        const int32_t wpg = static_cast<int32_t>(q6k_ld_u32_aligned2(bg + 2u + (g << 2u)));
        const int32_t wpu = static_cast<int32_t>(q6k_ld_u32_aligned2(bu + 2u + (g << 2u)));
        for (uint32_t m = 0u; m < M; ++m) {
            const RadGgmlQ8_1& x = X_q8[static_cast<std::size_t>(m) * n_u + u];
            acc_g[m] = fmaf(dg * x.d, static_cast<float>(rad_ggml_sdot4(wpg, x.q[g], 0)), acc_g[m]);
            acc_u[m] = fmaf(du * x.d, static_cast<float>(rad_ggml_sdot4(wpu, x.q[g], 0)), acc_u[m]);
        }
    }
#endif
    for (uint32_t m = 0u; m < M; ++m) {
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

// High-occupancy 4-warp-per-row (128 threads, Split-K across 4 warps) Shared Expert Gate+Up+SiLU + Scalar Gate:
// Launches sff+1 blocks (257 blocks x 4 warps = 1,028 warps on 96-CU RDNA3!) while reading ShGate/ShUp ONCE!
template <uint32_t M_FIXED>
__global__ void __launch_bounds__(128)
k_shexp_gu_silu_sg_q8_0_msmall_4w(const RadGgmlQ8_1* __restrict__ X_q8,
                                  const float* __restrict__ X_f32,
                                  const uint8_t* __restrict__ ShGate,
                                  const uint8_t* __restrict__ ShUp,
                                  const float* __restrict__ ShGateInp,
                                  float* __restrict__ ShAct,
                                  float* __restrict__ ShScale,
                                  uint32_t H, uint32_t sff, std::size_t row_bytes, uint32_t gelu) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n    = blockIdx.x;

    if (n == sff) {
        if (ShGateInp) {
            float acc[M_FIXED];
            #pragma unroll
            for (uint32_t m = 0u; m < M_FIXED; ++m) acc[m] = 0.0f;
            const float4* b4 = reinterpret_cast<const float4*>(ShGateInp);
            const uint32_t k4 = H >> 2u;
            for (uint32_t i = tid; i < k4; i += 128u) {
                const float4 vb = b4[i];
                #pragma unroll
                for (uint32_t m = 0u; m < M_FIXED; ++m) {
                    const float4 va = reinterpret_cast<const float4*>(X_f32 + static_cast<std::size_t>(m) * H)[i];
                    acc[m] = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, acc[m]))));
                }
            }
            __shared__ float s_sg[M_FIXED][4];
            #pragma unroll
            for (uint32_t m = 0u; m < M_FIXED; ++m) {
                const float ws = subwarp32_sum(acc[m]);
                if (lane == 0u) s_sg[m][warp] = ws;
            }
            __syncthreads();
            if (tid < M_FIXED) {
                const float sum = (s_sg[tid][0] + s_sg[tid][1]) + (s_sg[tid][2] + s_sg[tid][3]);
                ShScale[tid] = __frcp_rn(1.0f + __expf(-sum));
            }
        } else if (tid < M_FIXED) {
            ShScale[tid] = 1.0f;
        }
        return;
    }
    if (n >= sff) return;

    const uint32_t n_u   = H >> 5u;
    const uint8_t* g_row = ShGate + static_cast<std::size_t>(n) * row_bytes;
    const uint8_t* u_row = ShUp   + static_cast<std::size_t>(n) * row_bytes;
    float acc_g[M_FIXED], acc_u[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sub  = tid >> 1u;  // 0..63 across 128 threads -> 64 Q8_0 blocks = 2048 elems in 1 iter!
    const uint32_t half = tid & 1u;
    const uint32_t g0   = half << 2u;
    for (uint32_t u = sub; u < n_u; u += 64u) {
        const uint8_t* bg = g_row + static_cast<std::size_t>(u) * 34u;
        const uint8_t* bu = u_row + static_cast<std::size_t>(u) * 34u;
        const float dg = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bg));
        const float du = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bu));
        const uint4 wg = q8_ld_u32x4(bg + 2u + (half << 4u));
        const uint4 wu = q8_ld_u32x4(bu + 2u + (half << 4u));
        const int32_t wgx = static_cast<int32_t>(wg.x), wgy = static_cast<int32_t>(wg.y);
        const int32_t wgz = static_cast<int32_t>(wg.z), wgw = static_cast<int32_t>(wg.w);
        const int32_t wux = static_cast<int32_t>(wu.x), wuy = static_cast<int32_t>(wu.y);
        const int32_t wuz = static_cast<int32_t>(wu.z), wuw = static_cast<int32_t>(wu.w);
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const RadGgmlQ8_1& x = X_q8[static_cast<std::size_t>(m) * n_u + u];
            int32_t dpg = rad_ggml_sdot4(wgx, x.q[g0 + 0u], 0);
            dpg = rad_ggml_sdot4(wgy, x.q[g0 + 1u], dpg);
            dpg = rad_ggml_sdot4(wgz, x.q[g0 + 2u], dpg);
            dpg = rad_ggml_sdot4(wgw, x.q[g0 + 3u], dpg);
            int32_t dpu = rad_ggml_sdot4(wux, x.q[g0 + 0u], 0);
            dpu = rad_ggml_sdot4(wuy, x.q[g0 + 1u], dpu);
            dpu = rad_ggml_sdot4(wuz, x.q[g0 + 2u], dpu);
            dpu = rad_ggml_sdot4(wuw, x.q[g0 + 3u], dpu);
            acc_g[m] = fmaf(dg * x.d, static_cast<float>(dpg), acc_g[m]);
            acc_u[m] = fmaf(du * x.d, static_cast<float>(dpu), acc_u[m]);
        }
    }
#else
    const uint32_t sub = tid >> 3u;
    const uint32_t g   = tid & 7u;
    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* bg = g_row + static_cast<std::size_t>(u) * 34u;
        const uint8_t* bu = u_row + static_cast<std::size_t>(u) * 34u;
        const float dg = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bg));
        const float du = rad_ggml_f16_to_f32(rad_ggml_ld_u16(bu));
        const int32_t wpg = static_cast<int32_t>(q6k_ld_u32_aligned2(bg + 2u + (g << 2u)));
        const int32_t wpu = static_cast<int32_t>(q6k_ld_u32_aligned2(bu + 2u + (g << 2u)));
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const RadGgmlQ8_1& x = X_q8[static_cast<std::size_t>(m) * n_u + u];
            acc_g[m] = fmaf(dg * x.d, static_cast<float>(rad_ggml_sdot4(wpg, x.q[g], 0)), acc_g[m]);
            acc_u[m] = fmaf(du * x.d, static_cast<float>(rad_ggml_sdot4(wpu, x.q[g], 0)), acc_u[m]);
        }
    }
#endif
    __shared__ float s_g[M_FIXED][4];
    __shared__ float s_u[M_FIXED][4];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        const float wg = subwarp32_sum(acc_g[m]);
        const float wu = subwarp32_sum(acc_u[m]);
        if (lane == 0u) { s_g[m][warp] = wg; s_u[m][warp] = wu; }
    }
    __syncthreads();
    if (tid < M_FIXED) {
        const float gv = (s_g[tid][0] + s_g[tid][1]) + (s_g[tid][2] + s_g[tid][3]);
        const float uv = (s_u[tid][0] + s_u[tid][1]) + (s_u[tid][2] + s_u[tid][3]);
        float act_v;
        if (gelu) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            act_v = 0.5f * gv * (1.0f + tanhf(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv))) * uv;
        } else {
            act_v = (gv * __frcp_rn(1.0f + __expf(-gv))) * uv;
        }
        ShAct[static_cast<std::size_t>(tid) * sff + n] = act_v;
    }
}

// Specialized 100%-lane-utilized Shared Expert Down + Residual Add for sff == 256 (n_u == 8), 2 <= M <= 6:
// Grid = ((H + 15) / 16), block = 256 (8 warps = 16 output rows/block, 16 lanes/row = 8 Q8_0 blocks/row, 0 idle lanes!).
template <uint32_t M_FIXED>
__global__ void __launch_bounds__(256)
k_shexp_down_add_q8_0_msmall_sff256(const float* __restrict__ ShAct,
                                    const float* __restrict__ ShScale,
                                    const uint8_t* __restrict__ ShDown,
                                    float* __restrict__ MoeOut,
                                    uint32_t H, std::size_t row_bytes) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ RadGgmlQ8_1 s_act[M_FIXED][8];
    __shared__ float       s_scale[M_FIXED];
    if (tid < M_FIXED) s_scale[tid] = ShScale[tid];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        q8_1_emit_warp32<false>(ShAct[static_cast<std::size_t>(m) * 256u + (warp << 5u) + lane], &s_act[m][warp], lane);
    }
    __syncthreads();

    const uint32_t row_in_warp = lane >> 4u;      // 0 or 1
    const uint32_t sub         = (lane & 15u) >> 1u; // 0..7 -> exact 8 Q8_0 blocks!
    const uint32_t half        = lane & 1u;       // 0 or 1
    const uint32_t g0          = half << 2u;
    const uint32_t d_col       = blockIdx.x * 16u + warp * 2u + row_in_warp;
    if (d_col >= H) return;

    const uint8_t* b = ShDown + static_cast<std::size_t>(d_col) * row_bytes + static_cast<std::size_t>(sub) * 34u;
    const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
    const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
    const int32_t wx = static_cast<int32_t>(w4.x), wy = static_cast<int32_t>(w4.y);
    const int32_t wz = static_cast<int32_t>(w4.z), ww = static_cast<int32_t>(w4.w);

    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        const RadGgmlQ8_1& x = s_act[m][sub];
        int32_t dp = rad_ggml_sdot4(wx, x.q[g0 + 0u], 0);
        dp = rad_ggml_sdot4(wy, x.q[g0 + 1u], dp);
        dp = rad_ggml_sdot4(wz, x.q[g0 + 2u], dp);
        dp = rad_ggml_sdot4(ww, x.q[g0 + 3u], dp);
        float sum = (d * x.d) * static_cast<float>(dp);
        sum += subwarp32_xor(sum, 8);
        sum += subwarp32_xor(sum, 4);
        sum += subwarp32_xor(sum, 2);
        sum += subwarp32_xor(sum, 1);
        if ((lane & 15u) == 0u) {
            const std::size_t oi = static_cast<std::size_t>(m) * H + d_col;
            MoeOut[oi] = fmaf(s_scale[m], sum, MoeOut[oi]);
        }
    }
}

// Weight-reusing small-M Shared Expert Down + Residual Add (2 <= M <= 8, sff <= 512):
// Quantizes ShAct[0..M-1] into LDS (<=5.6 KB) and loads ShDown ONCE across all M tokens!
__global__ void __launch_bounds__(256)
k_shexp_down_add_q8_0_msmall(const float* __restrict__ ShAct,
                             const float* __restrict__ ShScale,
                             const uint8_t* __restrict__ ShDown,
                             float* __restrict__ MoeOut,
                             uint32_t M, uint32_t H, uint32_t sff, std::size_t row_bytes) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d_col = blockIdx.x * 8u + warp;

    __shared__ RadGgmlQ8_1 s_act[8][16];  // M<=8 x sff<=512 (n_u<=16)
    const uint32_t n_u = sff >> 5u;
    for (uint32_t m = 0u; m < M; ++m) {
        const float* ShAct_m = ShAct + static_cast<std::size_t>(m) * sff;
        for (uint32_t s = warp; s < n_u; s += 8u) {
            q8_1_emit_warp32<false>(ShAct_m[(s << 5u) + lane], &s_act[m][s], lane);
        }
    }
    __syncthreads();
    if (d_col >= H) return;

    const uint8_t* w_row = ShDown + static_cast<std::size_t>(d_col) * row_bytes;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sub  = lane >> 1u;
    const uint32_t half = lane & 1u;
    const uint32_t g0   = half << 2u;
    for (uint32_t u = sub; u < n_u; u += 16u) {
        const uint8_t* b = w_row + static_cast<std::size_t>(u) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
        const int32_t wx = static_cast<int32_t>(w4.x), wy = static_cast<int32_t>(w4.y);
        const int32_t wz = static_cast<int32_t>(w4.z), ww = static_cast<int32_t>(w4.w);
        for (uint32_t m = 0u; m < M; ++m) {
            int32_t dp = rad_ggml_sdot4(wx, s_act[m][u].q[g0 + 0u], 0);
            dp = rad_ggml_sdot4(wy, s_act[m][u].q[g0 + 1u], dp);
            dp = rad_ggml_sdot4(wz, s_act[m][u].q[g0 + 2u], dp);
            dp = rad_ggml_sdot4(ww, s_act[m][u].q[g0 + 3u], dp);
            acc[m] = fmaf(d * s_act[m][u].d, static_cast<float>(dp), acc[m]);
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
            acc[m] = fmaf(d * s_act[m][u].d, static_cast<float>(rad_ggml_sdot4(wp, s_act[m][u].q[g], 0)), acc[m]);
        }
    }
#endif
    for (uint32_t m = 0u; m < M; ++m) {
        const float sum = subwarp32_sum(acc[m]);
        if (lane == 0u) {
            const std::size_t oi = static_cast<std::size_t>(m) * H + d_col;
            MoeOut[oi] = fmaf(ShScale[m], sum, MoeOut[oi]);
        }
    }
}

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

    for (uint32_t t = 0u; t < seq_len; ++t) {
        float acc = 0.0f;
        for (uint32_t j = 0u; j < wid; ++j) {
            const int32_t src = static_cast<int32_t>(t) - static_cast<int32_t>(hlen) +
                                static_cast<int32_t>(j * dil);
            const float xv = (src >= 0) ? GVN[static_cast<std::size_t>(src) * hn + c]
                                        : cs[static_cast<uint32_t>(src + static_cast<int32_t>(hlen))];
            acc = fmaf(xv, wc[j], acc);
        }
        const float silu_v = acc / (1.0f + expf(-acc));
        const std::size_t idx = static_cast<std::size_t>(t) * hn + c;
        H_stream[idx] += GV[idx] + silu_v;
    }

    if (hlen > 0u && seq_len > 0u) {
        // Ascending i reads cs[i + seq_len] strictly ahead of cs[i], so in-place shift is race/alias-free.
        for (uint32_t i = 0u; i < hlen; ++i) {
            const int32_t src = static_cast<int32_t>(seq_len) - static_cast<int32_t>(hlen) +
                                static_cast<int32_t>(i);
            cs[i] = (src >= 0) ? GVN[static_cast<std::size_t>(src) * hn + c]
                               : cs[static_cast<uint32_t>(src + static_cast<int32_t>(hlen))];
        }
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
    si_pdl_launch_dependents();
    si_pdl_wait();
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

// Fused M==1 sigmoid_mul + warp-32 Q8_1 emitter: eliminates downstream k_quantize_q8_1 before attn_output!
__global__ void __launch_bounds__(128)
k_sigmoid_mul_q8out(const float* __restrict__ Gate, float* __restrict__ Y,
                    RadGgmlQ8_1* __restrict__ OutQ8,
                    uint32_t n_slabs, uint32_t scalar_gate) {
    const uint32_t slab = blockIdx.x * 4u + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    if (slab >= n_slabs) return;
    si_pdl_launch_dependents();
    si_pdl_wait();
    const uint32_t idx = (slab << 5u) + lane;
    const float gv = scalar_gate ? Gate[0] : Gate[idx];
    const float val = Y[idx] * (1.0f / (1.0f + expf(-gv)));
    Y[idx] = val;
    q8_1_emit_warp32(val, &OutQ8[slab], lane);
}

#if defined(__HIPCC__)
__global__ void k_sigmoid_mul_f16(const float* __restrict__ Gate, float* __restrict__ Y,
                                  __fp16* __restrict__ Y_f16, uint32_t total) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float v = Y[idx] / (1.0f + expf(-Gate[idx]));
    Y[idx] = v;
    Y_f16[idx] = static_cast<__fp16>(v);
}
#endif

// ----------------------------------------------------------------------------
// 3. On-Device Gated DeltaNet (GDN) Kernels (zero host syncs for decode & prefill!)
// ----------------------------------------------------------------------------

__global__ void k_gdn_conv1d(const float* __restrict__ QKVZ, uint32_t qkvz_stride,
                             const float* __restrict__ ConvW,
                             float* __restrict__ ConvState,
                             float* __restrict__ ConvOut,
                             uint32_t seq_len, uint32_t conv_dim, uint32_t W,
                             float* __restrict__ SnapConv = nullptr,
                             std::size_t snap_conv_stride = 0u) {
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
        if (SnapConv && t + 1u < seq_len) {
            float* sc = SnapConv + static_cast<std::size_t>(t) * snap_conv_stride + static_cast<std::size_t>(c) * hist_len;
            if (W > 1u) sc[0] = h0;
            if (W > 2u) sc[1] = h1;
            if (W > 3u) sc[2] = h2;
        }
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
                const float pred = pred_part + subwarp32_xor(pred_part, 1);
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
                    const float oh_val = out_part + subwarp32_xor(out_part, 1);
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
                pred_part += subwarp32_xor(pred_part, 1);
                const float pred = pred_part + subwarp32_xor(pred_part, 2);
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
                    out_part += subwarp32_xor(out_part, 1);
                    const float oh_val = out_part + subwarp32_xor(out_part, 2);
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
#if defined(__CUDACC__)
__device__ __forceinline__ void gdn_ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}
__device__ __forceinline__ void gdn_ldm_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = 0u;
#endif
}
__device__ __forceinline__ void gdn_ldm_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = 0u;
#endif
}
#endif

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
        __shared__ float s_nq[16][4];
        __shared__ float s_nk[16][4];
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
                if (lane == 0u) { s_nq[i][warp] = qs; s_nk[i][warp] = ks; }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t i = ib + j;
                if (i < cnt) {
                    const float inv_q = rsqrtf((s_nq[i][0] + s_nq[i][1] + s_nq[i][2] + s_nq[i][3]) + 1e-6f) * 0.08838834764831845f;
                    const float inv_k = rsqrtf((s_nk[i][0] + s_nk[i][1] + s_nk[i][2] + s_nk[i][3]) + 1e-6f);
                    sQ[i][tid] = __float2half(qr[j] * inv_q);
                    sK[i][tid] = __float2half(kr[j] * inv_k);
                } else {
                    sQ[i][tid] = __float2half(0.0f);
                    sK[i][tid] = __float2half(0.0f);
                }
            }
        }
        __syncthreads();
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
        const uint32_t ldm_r = lane & 15u;
        const uint32_t ldm_c = (lane >> 4u) << 3u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = warp * 32u + ks * 16u;
            uint32_t ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3;
            gdn_ldm_x4(ka0, ka1, ka2, ka3, &sK[ldm_r][k0 + ldm_c]);
            gdn_ldm_x4(qa0, qa1, qa2, qa3, &sQ[ldm_r][k0 + ldm_c]);
            gdn_mma_f16_m16n8k16(kk[0][0], kk[0][1], kk[0][2], kk[0][3], ka0, ka1, ka2, ka3, ka0, ka2);
            gdn_mma_f16_m16n8k16(qk[0][0], qk[0][1], qk[0][2], qk[0][3], qa0, qa1, qa2, qa3, ka0, ka2);
            gdn_mma_f16_m16n8k16(kk[1][0], kk[1][1], kk[1][2], kk[1][3], ka0, ka1, ka2, ka3, ka1, ka3);
            gdn_mma_f16_m16n8k16(qk[1][0], qk[1][1], qk[1][2], qk[1][3], qa0, qa1, qa2, qa3, ka1, ka3);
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

    __shared__ float sExpG[16];
    __shared__ float sExpK[16];
    const float G_end = sG[cnt - 1u];
    if (tid < 16u) {
        sExpG[tid] = (tid < cnt) ? __expf(sG[tid]) : 0.0f;
        sExpK[tid] = (tid < cnt) ? __expf(G_end - sG[tid]) : 0.0f;
    }

    const std::size_t ch_idx = static_cast<std::size_t>(vh) * n_chunks + ch;
    __half* mqk_dst = WsMqk + ch_idx * 256u;
    for (uint32_t idx = tid; idx < 256u; idx += 128u) {
        const uint32_t r = idx >> 4u;
        const uint32_t c = idx & 15u;
        const float kk_s = sKK[0][r][c] + sKK[1][r][c] + sKK[2][r][c] + sKK[3][r][c];
        const float qk_s = sQK[0][r][c] + sQK[1][r][c] + sQK[2][r][c] + sQK[3][r][c];
        const float g_diff = (c <= r && r < cnt && c < cnt) ? __expf(sG[r] - sG[c]) : 0.0f;
        mqk_dst[idx] = __float2half((c <= r && r < cnt && c < cnt) ? (g_diff * qk_s) : 0.0f);
        sL[r][c] = (c < r && r < cnt && c < cnt) ? (sBeta[r] * g_diff * kk_s) : 0.0f;
    }
    __syncthreads();

    // Reuse dead sKK[0] for bank-conflict-free 16x16 triangular inversion (0 local-memory spill!)
    // while threads 16..127 stay idle only for the tiny 15-step warp-0 solve, OR run in parallel with qd/kd!
    __half* qd_dst = WsQd + ch_idx * 2048u;
    __half* kd_dst = WsKd + ch_idx * 2048u;
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        const float eg = sExpG[r];
        const float ek = sExpK[r];
        const float kv = __half2float(sK[r][tid]);
        const float qv = __half2float(sQ[r][tid]);
        qd_dst[r * 128u + tid] = __float2half(qv * eg);
        kd_dst[r * 128u + tid] = __float2half(kv * ek);
        sKeG[r][tid] = __float2half(kv * eg);
    }
    if (tid < 16u) {
        const uint32_t j = tid;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) sKK[0][i][j] = (i == j) ? 1.0f : 0.0f;
        for (uint32_t i = 1u; i < 16u; ++i) {
            if (j < i) {
                float sum = 0.0f;
                for (uint32_t m = j; m < i; ++m) sum = fmaf(sL[i][m], sKK[0][m][j], sum);
                sKK[0][i][j] = -sum;
            }
        }
        const float bj = sBeta[j];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) sT[i][j] = __float2half(sKK[0][i][j] * bj);
    }
    __syncthreads();

    __half* w_dst  = WsW  + ch_idx * 2048u;
    __half* u0_dst = WsU0 + ch_idx * (16u * head_v_dim);
    const uint32_t ldm_r2 = lane & 15u;
    const uint32_t ldm_c2 = (lane >> 4u) << 3u;
    uint32_t ta0, ta1, ta2, ta3;
    gdn_ldm_x4(ta0, ta1, ta2, ta3, &sT[ldm_r2][ldm_c2]);

    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t col_base = warp * 32u + nt * 8u;
        uint32_t kb0, kb1;
        gdn_ldm_x2_trans(kb0, kb1, &sKeG[ldm_r2][col_base]);
        float w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        gdn_mma_f16_m16n8k16(w0, w1, w2, w3, ta0, ta1, ta2, ta3, kb0, kb1);
        const uint32_t c0 = col_base + tig * 2u;
        *reinterpret_cast<__half2*>(&w_dst[grp * 128u + c0])        = __floats2half2_rn(w0, w1);
        *reinterpret_cast<__half2*>(&w_dst[(grp + 8u) * 128u + c0]) = __floats2half2_rn(w2, w3);

        if (col_base < head_v_dim) {
            uint32_t vb0, vb1;
            gdn_ldm_x2_trans(vb0, vb1, &sV[ldm_r2][col_base]);
            float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
            gdn_mma_f16_m16n8k16(u0, u1, u2, u3, ta0, ta1, ta2, ta3, vb0, vb1);
            *reinterpret_cast<__half2*>(&u0_dst[grp * head_v_dim + c0])        = __floats2half2_rn(u0, u1);
            *reinterpret_cast<__half2*>(&u0_dst[(grp + 8u) * head_v_dim + c0]) = __floats2half2_rn(u2, u3);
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

// Stage B (2x V-tile): Grid = (n_v_heads, head_v_dim / 32), Block = 256 (2 V-subtiles x 4 K-warps).
// Shares sW, sQd, sKd, sMqk across BOTH 16-V subtiles -> halves global/L2 bandwidth + float2 I/O!
__global__ void __launch_bounds__(256, 2)
k_gdn_chunk16_recurrence_v32(const __half* __restrict__ WsW,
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
    const uint32_t R        = (householder_count > 0u) ? householder_count : 1u;
    const uint32_t seq_v    = seq_len * R;
    const uint32_t vh       = blockIdx.x;
    const uint32_t v_blk    = blockIdx.y * 32u;
    if (vh >= n_v_heads || v_blk >= head_v_dim) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t v_sub = warp >> 2u;   // 0..1 -> 16-V subtile
    const uint32_t kw    = warp & 3u;    // 0..3 -> 32-K slice
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2u;
    const uint32_t tig   = lane & 3u;
    const uint32_t n_chunks = (seq_v + 15u) >> 4u;
    const uint32_t v_base = v_blk + v_sub * 16u;

    float* S_head = SsmState + static_cast<std::size_t>(vh) * head_v_dim * 128u + static_cast<std::size_t>(v_base) * 128u;
    float s_reg[4][4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t c0 = kw * 32u + nt * 8u + tig * 2u;
        const float2 f0 = *reinterpret_cast<const float2*>(&S_head[grp * 128u + c0]);
        const float2 f1 = *reinterpret_cast<const float2*>(&S_head[(grp + 8u) * 128u + c0]);
        s_reg[nt][0] = f0.x; s_reg[nt][1] = f0.y;
        s_reg[nt][2] = f1.x; s_reg[nt][3] = f1.y;
    }

    __shared__ alignas(16) __half sS[2][16][136];
    __shared__ alignas(16) __half sW[16][136];
    __shared__ alignas(16) __half sQd[16][136];
    __shared__ float  sWS[2][4][16][16];
    __shared__ float  sQS[2][4][16][16];
    __shared__ alignas(16) __half sU[2][16][24];
    __shared__ alignas(16) __half sUt[2][16][24];
    __shared__ alignas(16) __half sMqk[16][24];
    __shared__ float  sObase[2][16][16];

    const uint32_t ld_r = tid >> 4u;
    const uint32_t ld_c = (tid & 15u) << 3u;
    const uint32_t ur   = tid >> 4u;
    const uint32_t uc   = tid & 15u;

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const std::size_t ch_idx = static_cast<std::size_t>(vh) * n_chunks + ch;
        const uint32_t t0  = ch * 16u;
        const uint32_t cnt = (seq_v - t0 < 16u) ? (seq_v - t0) : 16u;

        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t c0 = kw * 32u + nt * 8u + tig * 2u;
            *reinterpret_cast<__half2*>(&sS[v_sub][grp][c0])      = __floats2half2_rn(s_reg[nt][0], s_reg[nt][1]);
            *reinterpret_cast<__half2*>(&sS[v_sub][grp + 8u][c0]) = __floats2half2_rn(s_reg[nt][2], s_reg[nt][3]);
        }
        // Single uint4 load per thread shared across BOTH 16-V subtiles!
        *reinterpret_cast<uint4*>(&sW[ld_r][ld_c])  = reinterpret_cast<const uint4*>(WsW  + ch_idx * 2048u)[tid];
        *reinterpret_cast<uint4*>(&sQd[ld_r][ld_c]) = reinterpret_cast<const uint4*>(WsQd + ch_idx * 2048u)[tid];
        __syncthreads();

        float ws[2][4] = {{0,0,0,0}, {0,0,0,0}};
        float qs[2][4] = {{0,0,0,0}, {0,0,0,0}};
        const uint32_t ldm_r = lane & 15u;
        const uint32_t ldm_c = (lane >> 4u) << 3u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = kw * 32u + ks * 16u;
            uint32_t wa0, wa1, wa2, wa3, qa0, qa1, qa2, qa3, sb0, sb1, sb2, sb3;
            gdn_ldm_x4(wa0, wa1, wa2, wa3, &sW[ldm_r][k0 + ldm_c]);
            gdn_ldm_x4(qa0, qa1, qa2, qa3, &sQd[ldm_r][k0 + ldm_c]);
            gdn_ldm_x4(sb0, sb1, sb2, sb3, &sS[v_sub][ldm_r][k0 + ldm_c]);
            gdn_mma_f16_m16n8k16(ws[0][0], ws[0][1], ws[0][2], ws[0][3], wa0, wa1, wa2, wa3, sb0, sb2);
            gdn_mma_f16_m16n8k16(qs[0][0], qs[0][1], qs[0][2], qs[0][3], qa0, qa1, qa2, qa3, sb0, sb2);
            gdn_mma_f16_m16n8k16(ws[1][0], ws[1][1], ws[1][2], ws[1][3], wa0, wa1, wa2, wa3, sb1, sb3);
            gdn_mma_f16_m16n8k16(qs[1][0], qs[1][1], qs[1][2], qs[1][3], qa0, qa1, qa2, qa3, sb1, sb3);
        }
        #pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            const uint32_t c0 = nt * 8u + tig * 2u;
            sWS[v_sub][kw][grp][c0 + 0u]      = ws[nt][0]; sWS[v_sub][kw][grp][c0 + 1u]      = ws[nt][1];
            sWS[v_sub][kw][grp + 8u][c0 + 0u] = ws[nt][2]; sWS[v_sub][kw][grp + 8u][c0 + 1u] = ws[nt][3];
            sQS[v_sub][kw][grp][c0 + 0u]      = qs[nt][0]; sQS[v_sub][kw][grp][c0 + 1u]      = qs[nt][1];
            sQS[v_sub][kw][grp + 8u][c0 + 0u] = qs[nt][2]; sQS[v_sub][kw][grp + 8u][c0 + 1u] = qs[nt][3];
        }
        __syncthreads();

        const __half* u0_src  = WsU0  + ch_idx * (16u * head_v_dim);
        const __half* mqk_src = WsMqk + ch_idx * 256u;
        sMqk[ur][uc] = mqk_src[tid];
        #pragma unroll
        for (uint32_t vs = 0u; vs < 2u; ++vs) {
            const float ws_s = sWS[vs][0][ur][uc] + sWS[vs][1][ur][uc] + sWS[vs][2][ur][uc] + sWS[vs][3][ur][uc];
            const float qs_s = sQS[vs][0][ur][uc] + sQS[vs][1][ur][uc] + sQS[vs][2][ur][uc] + sQS[vs][3][ur][uc];
            const float unew = (ur < cnt) ? (__half2float(u0_src[ur * head_v_dim + v_blk + vs * 16u + uc]) - ws_s) : 0.0f;
            const __half uh  = __float2half(unew);
            sU[vs][ur][uc]     = uh;
            sUt[vs][uc][ur]    = uh;
            sObase[vs][ur][uc] = qs_s;
        }
        *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) = reinterpret_cast<const uint4*>(WsKd + ch_idx * 2048u)[tid];
        __syncthreads();

        if (kw < 2u) {
            const uint32_t nt = kw;
            uint32_t ma0, ma1, ma2, ma3, ub0, ub1;
            gdn_ldm_x4(ma0, ma1, ma2, ma3, &sMqk[ldm_r][ldm_c]);
            gdn_ldm_x2_trans(ub0, ub1, &sU[v_sub][ldm_r][nt * 8u]);
            const uint32_t c0  = nt * 8u + tig * 2u;
            float o0 = sObase[v_sub][grp][c0 + 0u],      o1 = sObase[v_sub][grp][c0 + 1u];
            float o2 = sObase[v_sub][grp + 8u][c0 + 0u], o3 = sObase[v_sub][grp + 8u][c0 + 1u];
            gdn_mma_f16_m16n8k16(o0, o1, o2, o3, ma0, ma1, ma2, ma3, ub0, ub1);
            if (grp < cnt) {
                const uint32_t vs0 = t0 + grp;
                if (R == 1u || (vs0 % R) == (R - 1u)) {
                    const uint32_t tok0 = (R == 1u) ? vs0 : (vs0 / R);
                    float* dst0 = OutRaw + (static_cast<std::size_t>(tok0) * n_v_heads + vh) * head_v_dim + v_base;
                    *reinterpret_cast<float2*>(&dst0[c0]) = make_float2(o0, o1);
                }
            }
            if (grp + 8u < cnt) {
                const uint32_t vs1 = t0 + grp + 8u;
                if (R == 1u || (vs1 % R) == (R - 1u)) {
                    const uint32_t tok1 = (R == 1u) ? vs1 : (vs1 / R);
                    float* dst1 = OutRaw + (static_cast<std::size_t>(tok1) * n_v_heads + vh) * head_v_dim + v_base;
                    *reinterpret_cast<float2*>(&dst1[c0]) = make_float2(o2, o3);
                }
            }
        }

        const float g_end = WsGend[ch_idx];
        uint32_t ua0, ua1, ua2, ua3;
        gdn_ldm_x4(ua0, ua1, ua2, ua3, &sUt[v_sub][ldm_r][ldm_c]);
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            uint32_t kb0, kb1;
            gdn_ldm_x2_trans(kb0, kb1, &sW[ldm_r][kw * 32u + nt * 8u]);
            s_reg[nt][0] *= g_end; s_reg[nt][1] *= g_end;
            s_reg[nt][2] *= g_end; s_reg[nt][3] *= g_end;
            gdn_mma_f16_m16n8k16(s_reg[nt][0], s_reg[nt][1], s_reg[nt][2], s_reg[nt][3],
                                 ua0, ua1, ua2, ua3, kb0, kb1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t c0 = kw * 32u + nt * 8u + tig * 2u;
        *reinterpret_cast<float2*>(&S_head[grp * 128u + c0])        = make_float2(s_reg[nt][0], s_reg[nt][1]);
        *reinterpret_cast<float2*>(&S_head[(grp + 8u) * 128u + c0]) = make_float2(s_reg[nt][2], s_reg[nt][3]);
    }
#else
    (void)WsW; (void)WsU0; (void)WsQd; (void)WsKd; (void)WsMqk; (void)WsGend;
    (void)SsmState; (void)OutRaw; (void)seq_len; (void)n_v_heads; (void)head_v_dim; (void)householder_count;
#endif
}
#endif

#if defined(__HIPCC__)
// ----------------------------------------------------------------------------
// 3c-HIP. RDNA3/RDNA4 Wave32 FP16 WMMA Chunk-16 WY-Representation GDN/GDP Prefill
//         Supports R == 1 (Qwen4-35B) and R == 2, 3 (NemoChonk Nano GDP).
//         Stage A (k_gdn_chunk16_prep_rdna3): 28.5 KB LDS -> 2 WGs/CU.
//         Stage B (k_gdn_chunk16_recurrence_v32_rdna3): 25.4 KB LDS -> 2 WGs/CU,
//         state S stays in 16 FP32 VGPRs/thread across all chunks.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
k_gdn_chunk16_prep_rdna3(const float* __restrict__ ConvOut,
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
#if SI_HIP_HAS_RDNA3_WMMA
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    const uint32_t R        = (householder_count > 0u) ? householder_count : 1u;
    const uint32_t seq_v    = seq_len * R;
    const uint32_t vh       = blockIdx.x;
    const uint32_t ch       = blockIdx.y;
    const uint32_t n_chunks = gridDim.y;
    const uint32_t t0       = ch * 16u;
    if (vh >= n_v_heads || t0 >= seq_v) return;
    const uint32_t cnt = (seq_v - t0 < 16u) ? (seq_v - t0) : 16u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t r16    = lane & 15u;
    const uint32_t half_w = lane >> 4u;

    const uint32_t kv_repeat = (n_k_heads > 0u) ? (n_v_heads / n_k_heads) : 1u;
    const uint32_t kh = (tiled_v_heads && n_k_heads > 0u) ? (vh % n_k_heads)
                                                          : (vh / (kv_repeat > 0u ? kv_repeat : 1u));
    const uint32_t q_dim  = n_k_heads * 128u;
    const float bias_v    = DtBias ? DtBias[vh] : 0.0f;
    const float neg_a_exp = ALog ? (a_is_neg_exp ? ALog[vh] : -expf(ALog[vh])) : -1.0f;
    const bool has_decay  = (AlphaSep != nullptr) || (BA != nullptr && R == 1u && ba_stride >= 2u * n_v_heads);

    __shared__ alignas(16) __fp16 sQ[16][136];
    __shared__ alignas(16) __fp16 sK[16][136];
    __shared__ alignas(16) __fp16 sV_T[128][20];
    __shared__ alignas(16) __fp16 sKeG_T[128][20];
    __shared__ float  sG[16];
    __shared__ float  sBeta[16];
    __shared__ float  sKK[4][16][16];
    __shared__ float  sQK[4][16][16];
    __shared__ float  sL[16][16];
    __shared__ alignas(16) __fp16 sT[16][20];
    __shared__ float  sExpG[16];
    __shared__ float  sExpK[16];

    auto ld_frag = [](const __fp16* p) -> v16hf {
        union { uint2 v[4]; v16hf f; } u;
        const auto* p2 = reinterpret_cast<const uint2*>(p);
        u.v[0] = p2[0]; u.v[1] = p2[1]; u.v[2] = p2[2]; u.v[3] = p2[3];
        return u.f;
    };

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
        __shared__ float s_nq[16][4];
        __shared__ float s_nk[16][4];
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
                    sV_T[tid][i] = (tid < head_v_dim)
                        ? static_cast<__fp16>(c_row[(1u + R) * q_dim + (stp * n_v_heads + vh) * head_v_dim + tid])
                        : static_cast<__fp16>(0.0f);
                } else {
                    qr[j] = 0.0f; kr[j] = 0.0f;
                    sV_T[tid][i] = static_cast<__fp16>(0.0f);
                }
                const float qs = subwarp32_sum(qr[j] * qr[j]);
                const float ks = subwarp32_sum(kr[j] * kr[j]);
                if (lane == 0u) { s_nq[i][warp] = qs; s_nk[i][warp] = ks; }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t i = ib + j;
                if (i < cnt) {
                    const float inv_q = rsqrtf((s_nq[i][0] + s_nq[i][1] + s_nq[i][2] + s_nq[i][3]) + 1e-6f) * 0.08838834764831845f;
                    const float inv_k = rsqrtf((s_nk[i][0] + s_nk[i][1] + s_nk[i][2] + s_nk[i][3]) + 1e-6f);
                    sQ[i][tid] = static_cast<__fp16>(qr[j] * inv_q);
                    sK[i][tid] = static_cast<__fp16>(kr[j] * inv_k);
                } else {
                    sQ[i][tid] = static_cast<__fp16>(0.0f);
                    sK[i][tid] = static_cast<__fp16>(0.0f);
                }
            }
        }
        __syncthreads();
    } else {
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (i < cnt) {
                const uint32_t vs  = t0 + i;
                const uint32_t tok = (R == 1u) ? vs : (vs / R);
                const uint32_t stp = (R == 1u) ? 0u : (vs - tok * R);
                const float* c_row = ConvOut + static_cast<std::size_t>(tok) * conv_dim;
                sQ[i][tid] = static_cast<__fp16>(c_row[kh * 128u + tid]);
                sK[i][tid] = static_cast<__fp16>(c_row[q_dim + (stp * n_k_heads + kh) * 128u + tid]);
                sV_T[tid][i] = (tid < head_v_dim)
                    ? static_cast<__fp16>(c_row[(1u + R) * q_dim + (stp * n_v_heads + vh) * head_v_dim + tid])
                    : static_cast<__fp16>(0.0f);
            } else {
                sQ[i][tid] = static_cast<__fp16>(0.0f);
                sK[i][tid] = static_cast<__fp16>(0.0f);
                sV_T[tid][i] = static_cast<__fp16>(0.0f);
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
        v8f kk = {0,0,0,0,0,0,0,0};
        v8f qk = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = warp * 32u + ks * 16u;
            const v16hf ka = ld_frag(&sK[r16][k0]);
            const v16hf qa = ld_frag(&sQ[r16][k0]);
            kk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka, ka, kk);
            qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, ka, qk);
        }
        #pragma unroll
        for (uint32_t ei = 0u; ei < 8u; ++ei) {
            const uint32_t row = (ei << 1u) + half_w;
            sKK[warp][row][r16] = kk[ei];
            sQK[warp][row][r16] = qk[ei];
        }
    }
    __syncthreads();

    const float G_end = sG[cnt - 1u];
    if (tid < 16u) {
        sExpG[tid] = (tid < cnt) ? __expf(sG[tid]) : 0.0f;
        sExpK[tid] = (tid < cnt) ? __expf(G_end - sG[tid]) : 0.0f;
    }

    const std::size_t ch_idx = static_cast<std::size_t>(vh) * n_chunks + ch;
    __fp16* mqk_dst = reinterpret_cast<__fp16*>(WsMqk) + ch_idx * 256u;
    for (uint32_t idx = tid; idx < 256u; idx += 128u) {
        const uint32_t r = idx >> 4u;
        const uint32_t c = idx & 15u;
        const float kk_s = sKK[0][r][c] + sKK[1][r][c] + sKK[2][r][c] + sKK[3][r][c];
        const float qk_s = sQK[0][r][c] + sQK[1][r][c] + sQK[2][r][c] + sQK[3][r][c];
        const float g_diff = (c <= r && r < cnt && c < cnt) ? __expf(sG[r] - sG[c]) : 0.0f;
        mqk_dst[idx] = static_cast<__fp16>((c <= r && r < cnt && c < cnt) ? (g_diff * qk_s) : 0.0f);
        sL[r][c] = (c < r && r < cnt && c < cnt) ? (sBeta[r] * g_diff * kk_s) : 0.0f;
    }
    __syncthreads();

    __fp16* qd_dst = reinterpret_cast<__fp16*>(WsQd) + ch_idx * 2048u;
    __fp16* kd_dst = reinterpret_cast<__fp16*>(WsKd) + ch_idx * 2048u;
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        const float eg = sExpG[r];
        const float ek = sExpK[r];
        const float kv = static_cast<float>(sK[r][tid]);
        const float qv = static_cast<float>(sQ[r][tid]);
        qd_dst[r * 128u + tid] = static_cast<__fp16>(qv * eg);
        kd_dst[r * 128u + tid] = static_cast<__fp16>(kv * ek);
        sKeG_T[tid][r] = static_cast<__fp16>(kv * eg);
    }
    if (tid < 16u) {
        const uint32_t j = tid;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) sKK[0][i][j] = (i == j) ? 1.0f : 0.0f;
        for (uint32_t i = 1u; i < 16u; ++i) {
            if (j < i) {
                float sum = 0.0f;
                for (uint32_t m = j; m < i; ++m) sum = fmaf(sL[i][m], sKK[0][m][j], sum);
                sKK[0][i][j] = -sum;
            }
        }
        const float bj = sBeta[j];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) sT[i][j] = static_cast<__fp16>(sKK[0][i][j] * bj);
    }
    __syncthreads();

    __fp16* w_dst  = reinterpret_cast<__fp16*>(WsW)  + ch_idx * 2048u;
    __fp16* u0_dst = reinterpret_cast<__fp16*>(WsU0) + ch_idx * (16u * head_v_dim);
    const v16hf ta = ld_frag(&sT[r16][0]);
    #pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
        const uint32_t col_base = warp * 32u + nt * 16u;
        const uint32_t col = col_base + r16;
        const v16hf kb = ld_frag(&sKeG_T[col][0]);
        v8f w_acc = {0,0,0,0,0,0,0,0};
        w_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ta, kb, w_acc);
        #pragma unroll
        for (uint32_t ei = 0u; ei < 8u; ++ei) {
            w_dst[((ei << 1u) + half_w) * 128u + col] = static_cast<__fp16>(w_acc[ei]);
        }
        if (col_base < head_v_dim) {
            const v16hf vb = ld_frag(&sV_T[col][0]);
            v8f u_acc = {0,0,0,0,0,0,0,0};
            u_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ta, vb, u_acc);
            #pragma unroll
            for (uint32_t ei = 0u; ei < 8u; ++ei) {
                u0_dst[((ei << 1u) + half_w) * head_v_dim + col] = static_cast<__fp16>(u_acc[ei]);
            }
        }
    }
#else
    (void)ConvOut; (void)BA; (void)ba_stride; (void)AlphaSep; (void)ALog; (void)DtBias;
    (void)WsW; (void)WsU0; (void)WsQd; (void)WsKd; (void)WsMqk; (void)WsGend;
    (void)seq_len; (void)conv_dim; (void)n_k_heads; (void)n_v_heads; (void)head_v_dim;
    (void)a_is_neg_exp; (void)tiled_v_heads; (void)decay_min; (void)do_l2norm; (void)householder_count;
#endif
}

__global__ void __launch_bounds__(256, 2)
k_gdn_chunk16_recurrence_v32_rdna3(const __half* __restrict__ WsW,
                                   const __half* __restrict__ WsU0,
                                   const __half* __restrict__ WsQd,
                                   const __half* __restrict__ WsKd,
                                   const __half* __restrict__ WsMqk,
                                   const float*  __restrict__ WsGend,
                                   float* __restrict__ SsmState,
                                   float* __restrict__ OutRaw,
                                   uint32_t seq_len, uint32_t n_v_heads, uint32_t head_v_dim,
                                   uint32_t householder_count = 1u) {
#if SI_HIP_HAS_RDNA3_WMMA
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    const uint32_t R        = (householder_count > 0u) ? householder_count : 1u;
    const uint32_t seq_v    = seq_len * R;
    const uint32_t vh       = blockIdx.x;
    const uint32_t v_blk    = blockIdx.y * 32u;
    if (vh >= n_v_heads || v_blk >= head_v_dim) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;
    const uint32_t v_sub    = warp >> 2u;   // 0..1 -> 16-V subtile
    const uint32_t kw       = warp & 3u;    // 0..3 -> 32-K slice
    const uint32_t lane     = tid & 31u;
    const uint32_t r16      = lane & 15u;
    const uint32_t half_w   = lane >> 4u;
    const uint32_t n_chunks = (seq_v + 15u) >> 4u;
    const uint32_t v_base   = v_blk + v_sub * 16u;

    float* S_head = SsmState + static_cast<std::size_t>(vh) * head_v_dim * 128u + static_cast<std::size_t>(v_base) * 128u;
    v8f s_reg[2];
    #pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
        const uint32_t col = kw * 32u + nt * 16u + r16;
        #pragma unroll
        for (uint32_t ei = 0u; ei < 8u; ++ei) {
            s_reg[nt][ei] = S_head[((ei << 1u) + half_w) * 128u + col];
        }
    }

    // 25.4 KB total LDS (< 32 KB -> 2 WGs/CU = 16 waves/CU on RDNA3!)
    __shared__ alignas(16) __fp16 sW[16][136];
    __shared__ float sWS[2][4][16][16];
    __shared__ union {
        struct {
            alignas(16) __fp16 sS[2][16][136];
            alignas(16) __fp16 sQd[16][136];
        } a;
        struct {
            float sQS[2][4][16][16];
            alignas(16) __fp16 sU_T[2][16][20];
            alignas(16) __fp16 sMqk[16][20];
            float sObase[2][16][16];
        } b;
    } sm;

    auto ld_frag = [](const __fp16* p) -> v16hf {
        union { uint2 v[4]; v16hf f; } u;
        const auto* p2 = reinterpret_cast<const uint2*>(p);
        u.v[0] = p2[0]; u.v[1] = p2[1]; u.v[2] = p2[2]; u.v[3] = p2[3];
        return u.f;
    };

    const uint32_t ld_r = tid >> 4u;
    const uint32_t ld_c = (tid & 15u) << 3u;
    const uint32_t ur   = tid >> 4u;
    const uint32_t uc   = tid & 15u;

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const std::size_t ch_idx = static_cast<std::size_t>(vh) * n_chunks + ch;
        const uint32_t t0  = ch * 16u;
        const uint32_t cnt = (seq_v - t0 < 16u) ? (seq_v - t0) : 16u;

        #pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            const uint32_t col = kw * 32u + nt * 16u + r16;
            #pragma unroll
            for (uint32_t ei = 0u; ei < 8u; ++ei) {
                sm.a.sS[v_sub][(ei << 1u) + half_w][col] = static_cast<__fp16>(s_reg[nt][ei]);
            }
        }
        *reinterpret_cast<uint4*>(&sW[ld_r][ld_c])       = reinterpret_cast<const uint4*>(WsW  + ch_idx * 2048u)[tid];
        *reinterpret_cast<uint4*>(&sm.a.sQd[ld_r][ld_c]) = reinterpret_cast<const uint4*>(WsQd + ch_idx * 2048u)[tid];
        __syncthreads();

        v8f ws = {0,0,0,0,0,0,0,0};
        v8f qs = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k0 = kw * 32u + ks * 16u;
            const v16hf wa = ld_frag(&sW[r16][k0]);
            const v16hf qa = ld_frag(&sm.a.sQd[r16][k0]);
            const v16hf sb = ld_frag(&sm.a.sS[v_sub][r16][k0]);
            ws = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(wa, sb, ws);
            qs = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, sb, qs);
        }
        __syncthreads(); // Ensure all warps finish reading sm.a before writing sm.b.sQS!

        #pragma unroll
        for (uint32_t ei = 0u; ei < 8u; ++ei) {
            const uint32_t row = (ei << 1u) + half_w;
            sWS[v_sub][kw][row][r16]     = ws[ei];
            sm.b.sQS[v_sub][kw][row][r16] = qs[ei];
        }
        __syncthreads();

        const __fp16* u0_src  = reinterpret_cast<const __fp16*>(WsU0)  + ch_idx * (16u * head_v_dim);
        const __fp16* mqk_src = reinterpret_cast<const __fp16*>(WsMqk) + ch_idx * 256u;
        sm.b.sMqk[ur][uc] = mqk_src[tid];
        #pragma unroll
        for (uint32_t vs = 0u; vs < 2u; ++vs) {
            const float ws_s = sWS[vs][0][ur][uc] + sWS[vs][1][ur][uc] + sWS[vs][2][ur][uc] + sWS[vs][3][ur][uc];
            const float qs_s = sm.b.sQS[vs][0][ur][uc] + sm.b.sQS[vs][1][ur][uc] + sm.b.sQS[vs][2][ur][uc] + sm.b.sQS[vs][3][ur][uc];
            const float unew = (ur < cnt) ? (static_cast<float>(u0_src[ur * head_v_dim + v_blk + vs * 16u + uc]) - ws_s) : 0.0f;
            sm.b.sU_T[vs][uc][ur]   = static_cast<__fp16>(unew);
            sm.b.sObase[vs][ur][uc] = qs_s;
        }
        *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) = reinterpret_cast<const uint4*>(WsKd + ch_idx * 2048u)[tid];
        __syncthreads();

        if (kw == 0u) {
            const v16hf ma = ld_frag(&sm.b.sMqk[r16][0]);
            const v16hf ub = ld_frag(&sm.b.sU_T[v_sub][r16][0]);
            v8f o_acc;
            #pragma unroll
            for (uint32_t ei = 0u; ei < 8u; ++ei) {
                o_acc[ei] = sm.b.sObase[v_sub][(ei << 1u) + half_w][r16];
            }
            o_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ma, ub, o_acc);
            #pragma unroll
            for (uint32_t ei = 0u; ei < 8u; ++ei) {
                const uint32_t row = (ei << 1u) + half_w;
                if (row < cnt) {
                    const uint32_t vs = t0 + row;
                    if (R == 1u || (vs % R) == (R - 1u)) {
                        const uint32_t tok = (R == 1u) ? vs : (vs / R);
                        OutRaw[(static_cast<std::size_t>(tok) * n_v_heads + vh) * head_v_dim + v_base + r16] = o_acc[ei];
                    }
                }
            }
        }

        const float g_end = WsGend[ch_idx];
        const v16hf ua = ld_frag(&sm.b.sU_T[v_sub][r16][0]);
        #pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            const uint32_t col = kw * 32u + nt * 16u + r16;
            v16hf kb;
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; ++k) {
                kb[k] = sW[k][col];
            }
            #pragma unroll
            for (uint32_t ei = 0u; ei < 8u; ++ei) s_reg[nt][ei] *= g_end;
            s_reg[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ua, kb, s_reg[nt]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
        const uint32_t col = kw * 32u + nt * 16u + r16;
        #pragma unroll
        for (uint32_t ei = 0u; ei < 8u; ++ei) {
            S_head[((ei << 1u) + half_w) * 128u + col] = s_reg[nt][ei];
        }
    }
#else
    (void)WsW; (void)WsU0; (void)WsQd; (void)WsKd; (void)WsMqk; (void)WsGend;
    (void)SsmState; (void)OutRaw; (void)seq_len; (void)n_v_heads; (void)head_v_dim; (void)householder_count;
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
                               uint32_t householder_count, float decay_min,
                               float* __restrict__ SnapSsm = nullptr,
                               std::size_t snap_ssm_stride = 0u,
                               uint32_t fuse_l2norm = 0u) {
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
    __shared__ float s_nq[kChunkT][4];
    __shared__ float s_nk[kChunkT][4];

    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const bool has_decay = (AlphaSep != nullptr) || (BA != nullptr && R == 1u && ba_stride >= 2u * n_v_heads);

    if (R == 1u) {
        for (uint32_t t0 = 0u; t0 < seq_len; t0 += kChunkT) {
            const uint32_t cnt = (seq_len - t0 < kChunkT) ? (seq_len - t0) : kChunkT;
            for (uint32_t b = 0u; b < cnt; ++b) {
                const uint32_t t = t0 + b;
                const float* c_row = ConvOut + static_cast<std::size_t>(t) * conv_dim;
                const float qv = c_row[kh * 128u + tid];
                const float kv = c_row[q_dim + kh * 128u + tid];
                s_q[b][tid] = qv;
                s_k[b][tid] = kv;
                if (fuse_l2norm) {
                    const float qs = subwarp32_sum(qv * qv);
                    const float ks = subwarp32_sum(kv * kv);
                    if (lane == 0u) {
                        s_nq[b][warp] = qs;
                        s_nk[b][warp] = ks;
                    }
                }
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
                    dec = __expf(g);
                }
                s_dec[tid] = dec;
                float beta = 1.0f;
                if (BA) {
                    const float b_raw = BA[static_cast<std::size_t>(t) * ba_stride + vh];
                    beta = __frcp_rn(1.0f + __expf(-b_raw));
                }
                s_beta[tid] = beta;
            }
            __syncthreads();

            for (uint32_t b = 0u; b < cnt; ++b) {
                const float dec  = s_dec[b];
                const float beta = s_beta[b];
                float4 k0 = *reinterpret_cast<const float4*>(&s_k[b][k_off + 0u]);
                float4 k1 = *reinterpret_cast<const float4*>(&s_k[b][k_off + 4u]);
                float4 q0 = *reinterpret_cast<const float4*>(&s_q[b][k_off + 0u]);
                float4 q1 = *reinterpret_cast<const float4*>(&s_q[b][k_off + 4u]);
                if (fuse_l2norm) {
                    const float inv_k = rsqrtf((s_nk[b][0] + s_nk[b][1] + s_nk[b][2] + s_nk[b][3]) + 1e-6f);
                    const float inv_q = rsqrtf((s_nq[b][0] + s_nq[b][1] + s_nq[b][2] + s_nq[b][3]) + 1e-6f) * 0.08838834764831845f;
                    k0.x *= inv_k; k0.y *= inv_k; k0.z *= inv_k; k0.w *= inv_k;
                    k1.x *= inv_k; k1.y *= inv_k; k1.z *= inv_k; k1.w *= inv_k;
                    q0.x *= inv_q; q0.y *= inv_q; q0.z *= inv_q; q0.w *= inv_q;
                    q1.x *= inv_q; q1.y *= inv_q; q1.z *= inv_q; q1.w *= inv_q;
                }

                s_reg[0] *= dec; s_reg[1] *= dec; s_reg[2] *= dec; s_reg[3] *= dec;
                s_reg[4] *= dec; s_reg[5] *= dec; s_reg[6] *= dec; s_reg[7] *= dec;

                float pred_p = fmaf(s_reg[0], k0.x, fmaf(s_reg[1], k0.y, fmaf(s_reg[2], k0.z, fmaf(s_reg[3], k0.w,
                               fmaf(s_reg[4], k1.x, fmaf(s_reg[5], k1.y, fmaf(s_reg[6], k1.z, s_reg[7] * k1.w)))))));
#if defined(__CUDACC__)
                pred_p += subwarp32_xor(pred_p, 8);
                pred_p += subwarp32_xor(pred_p, 4);
                pred_p += subwarp32_xor(pred_p, 2);
                const float pred = pred_p + subwarp32_xor(pred_p, 1);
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
                out_p += subwarp32_xor(out_p, 8);
                out_p += subwarp32_xor(out_p, 4);
                out_p += subwarp32_xor(out_p, 2);
                const float oh_val = out_p + subwarp32_xor(out_p, 1);
#else
                out_p += __shfl_xor(out_p, 8);
                out_p += __shfl_xor(out_p, 4);
                out_p += __shfl_xor(out_p, 2);
                const float oh_val = out_p + __shfl_xor(out_p, 1);
#endif
                if (lane16 == 0u) {
                    OutRaw[(static_cast<std::size_t>(t0 + b) * n_v_heads + vh) * head_v_dim + iv] = oh_val;
                }
                if (SnapSsm && (t0 + b + 1u) < seq_len) {
                    float4* dst4 = reinterpret_cast<float4*>(
                        SnapSsm + static_cast<std::size_t>(t0 + b) * snap_ssm_stride +
                        static_cast<std::size_t>(vh) * head_v_dim * 128u +
                        static_cast<std::size_t>(iv) * 128u + k_off);
#if defined(__HIP_DEVICE_COMPILE__)
                    using si_v4f = float __attribute__((ext_vector_type(4)));
                    __builtin_nontemporal_store((si_v4f){s_reg[0], s_reg[1], s_reg[2], s_reg[3]}, reinterpret_cast<si_v4f*>(dst4 + 0));
                    __builtin_nontemporal_store((si_v4f){s_reg[4], s_reg[5], s_reg[6], s_reg[7]}, reinterpret_cast<si_v4f*>(dst4 + 1));
#else
                    dst4[0] = make_float4(s_reg[0], s_reg[1], s_reg[2], s_reg[3]);
                    dst4[1] = make_float4(s_reg[4], s_reg[5], s_reg[6], s_reg[7]);
#endif
                }
            }
            __syncthreads();
        }
    } else {
        for (uint32_t t = 0u; t < seq_len; ++t) {
            const float* c_row = ConvOut + static_cast<std::size_t>(t) * conv_dim;
            const float qv = c_row[kh * 128u + tid];
            s_q[0][tid] = qv;
            if (fuse_l2norm) {
                const float qs = subwarp32_sum(qv * qv);
                if (lane == 0u) s_nq[0][warp] = qs;
            }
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
                const float kv = c_row[q_dim + (step * n_k_heads + kh) * 128u + tid];
                s_k[0][tid] = kv;
                if (fuse_l2norm) {
                    const float ks = subwarp32_sum(kv * kv);
                    if (lane == 0u) s_nk[0][warp] = ks;
                }
                if (tid < 8u) {
                    s_v[0][tid] = c_row[(1u + R) * q_dim + (step * n_v_heads + vh) * head_v_dim + v_base + tid];
                }
                __syncthreads();

                float beta = 1.0f;
                if (BA) {
                    const float b_raw = BA[static_cast<std::size_t>(t) * ba_stride + step * n_v_heads + vh];
                    beta = 1.0f / (1.0f + expf(-b_raw));
                }
                float4 k0 = *reinterpret_cast<const float4*>(&s_k[0][k_off + 0u]);
                float4 k1 = *reinterpret_cast<const float4*>(&s_k[0][k_off + 4u]);
                if (fuse_l2norm) {
                    const float inv_k = rsqrtf((s_nk[0][0] + s_nk[0][1] + s_nk[0][2] + s_nk[0][3]) + 1e-6f);
                    k0.x *= inv_k; k0.y *= inv_k; k0.z *= inv_k; k0.w *= inv_k;
                    k1.x *= inv_k; k1.y *= inv_k; k1.z *= inv_k; k1.w *= inv_k;
                }
                s_reg[0] *= dec; s_reg[1] *= dec; s_reg[2] *= dec; s_reg[3] *= dec;
                s_reg[4] *= dec; s_reg[5] *= dec; s_reg[6] *= dec; s_reg[7] *= dec;

                float pred_p = fmaf(s_reg[0], k0.x, fmaf(s_reg[1], k0.y, fmaf(s_reg[2], k0.z, fmaf(s_reg[3], k0.w,
                               fmaf(s_reg[4], k1.x, fmaf(s_reg[5], k1.y, fmaf(s_reg[6], k1.z, s_reg[7] * k1.w)))))));
#if defined(__CUDACC__)
                pred_p += subwarp32_xor(pred_p, 8);
                pred_p += subwarp32_xor(pred_p, 4);
                pred_p += subwarp32_xor(pred_p, 2);
                const float pred = pred_p + subwarp32_xor(pred_p, 1);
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
                    float4 q0 = *reinterpret_cast<const float4*>(&s_q[0][k_off + 0u]);
                    float4 q1 = *reinterpret_cast<const float4*>(&s_q[0][k_off + 4u]);
                    if (fuse_l2norm) {
                        const float inv_q = rsqrtf((s_nq[0][0] + s_nq[0][1] + s_nq[0][2] + s_nq[0][3]) + 1e-6f) * 0.08838834764831845f;
                        q0.x *= inv_q; q0.y *= inv_q; q0.z *= inv_q; q0.w *= inv_q;
                        q1.x *= inv_q; q1.y *= inv_q; q1.z *= inv_q; q1.w *= inv_q;
                    }
                    float out_p = fmaf(s_reg[0], q0.x, fmaf(s_reg[1], q0.y, fmaf(s_reg[2], q0.z, fmaf(s_reg[3], q0.w,
                                  fmaf(s_reg[4], q1.x, fmaf(s_reg[5], q1.y, fmaf(s_reg[6], q1.z, s_reg[7] * q1.w)))))));
#if defined(__CUDACC__)
                    out_p += subwarp32_xor(out_p, 8);
                    out_p += subwarp32_xor(out_p, 4);
                    out_p += subwarp32_xor(out_p, 2);
                    const float oh_val = out_p + subwarp32_xor(out_p, 1);
#else
                    out_p += __shfl_xor(out_p, 8);
                    out_p += __shfl_xor(out_p, 4);
                    out_p += __shfl_xor(out_p, 2);
                    const float oh_val = out_p + __shfl_xor(out_p, 1);
#endif
                    if (lane16 == 0u) {
                        OutRaw[(static_cast<std::size_t>(t) * n_v_heads + vh) * head_v_dim + iv] = oh_val;
                    }
                    if (SnapSsm && (t + 1u) < seq_len) {
                        float4* dst4 = reinterpret_cast<float4*>(
                            SnapSsm + static_cast<std::size_t>(t) * snap_ssm_stride +
                            static_cast<std::size_t>(vh) * head_v_dim * 128u +
                            static_cast<std::size_t>(iv) * 128u + k_off);
                        dst4[0] = make_float4(s_reg[0], s_reg[1], s_reg[2], s_reg[3]);
                        dst4[1] = make_float4(s_reg[4], s_reg[5], s_reg[6], s_reg[7]);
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

// Dedicated Gated DeltaProduct (R == 2 or R == 3, e.g. NemoChonk-Nano-95B R=3) V-tiled recurrent kernel:
// - 4 V-rows/block x 32 lanes/row (block=128) -> 2x more blocks/CU (192 blocks = 2.00/CU = 8 waves/CU!)
// - Half the s_reg VGPRs (4 floats vs 8), zero VGPR pollution to R==1 kernel
// - Batched kChunkT=4 chunk prefetch + fused L2-norm + 1 barrier/chunk (vs 16-24 barriers!) + NT SnapSsm stores!
template <uint32_t R_FIXED, bool HAS_SNAP = true, bool FUSE_L2 = true>
__global__ void __launch_bounds__(128)
k_gdn_recurrence_prefill_vtile_r(const float* __restrict__ ConvOut,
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
                                 float decay_min,
                                 float* __restrict__ SnapSsm = nullptr,
                                 std::size_t snap_ssm_stride = 0u,
                                 uint32_t fuse_l2norm = 1u) {
    (void)fuse_l2norm;
    static_assert(R_FIXED >= 2u && R_FIXED <= 3u, "R_FIXED must be 2 or 3");
    const uint32_t vh     = blockIdx.x;
    const uint32_t v_base = blockIdx.y * 4u;
    if (vh >= n_v_heads || v_base >= head_v_dim) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5u;   // 0..3 -> local_iv (1 wave32 per V-row)
    const uint32_t lane     = tid & 31u;   // 0..31 -> 4 contiguous K-elements (1 float4)
    const uint32_t iv       = v_base + warp;
    const uint32_t k_off    = lane << 2u;

    const uint32_t kv_repeat = (n_k_heads > 0u) ? (n_v_heads / n_k_heads) : 1u;
    const uint32_t kh = (tiled_v_heads && n_k_heads > 0u) ? (vh % n_k_heads)
                                                          : (vh / (kv_repeat > 0u ? kv_repeat : 1u));
    const uint32_t q_dim = n_k_heads * 128u;
    const float bias_v = DtBias ? DtBias[vh] : 0.0f;
    const float neg_a_exp = ALog ? (a_is_neg_exp ? ALog[vh] : -expf(ALog[vh])) : -1.0f;

    float* S_head = SsmState + static_cast<std::size_t>(vh) * head_v_dim * 128u;
    float s0, s1, s2, s3;
    {
        const float4 sv = *reinterpret_cast<const float4*>(S_head + static_cast<std::size_t>(iv) * 128u + k_off);
        s0 = sv.x; s1 = sv.y; s2 = sv.z; s3 = sv.w;
    }

    constexpr uint32_t kChunkT = 8u;
    __shared__ alignas(16) float s_q[kChunkT][128];
    __shared__ alignas(16) float s_k[R_FIXED][kChunkT][128];
    __shared__ float s_v[R_FIXED][kChunkT][4];
    __shared__ float s_dec[kChunkT];
    __shared__ float s_beta[R_FIXED][kChunkT];

    const bool has_decay = (AlphaSep != nullptr);

    for (uint32_t t0 = 0u; t0 < seq_len; t0 += kChunkT) {
        const uint32_t cnt = (seq_len - t0 < kChunkT) ? (seq_len - t0) : kChunkT;
        // Warp-parallel cooperative float4 load + single-pass L2-norm into SMEM (zero redundant rsqrtf/scales in recurrence!).
        for (uint32_t b = warp; b < cnt; b += 4u) {
            const uint32_t t = t0 + b;
            const float* c_row = ConvOut + static_cast<std::size_t>(t) * conv_dim;
            float4 qv = *reinterpret_cast<const float4*>(c_row + kh * 128u + k_off);
            if constexpr (FUSE_L2) {
                const float qss = subwarp32_allreduce_sum(
                    fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w))));
                const float inv_q = rsqrtf(qss + 1e-6f) * 0.08838834764831845f;
                qv.x *= inv_q; qv.y *= inv_q; qv.z *= inv_q; qv.w *= inv_q;
            }
            *reinterpret_cast<float4*>(&s_q[b][k_off]) = qv;
            #pragma unroll
            for (uint32_t r = 0u; r < R_FIXED; ++r) {
                float4 kv = *reinterpret_cast<const float4*>(c_row + (1u + r) * q_dim + kh * 128u + k_off);
                if constexpr (FUSE_L2) {
                    const float kss = subwarp32_allreduce_sum(
                        fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w))));
                    const float inv_k = rsqrtf(kss + 1e-6f);
                    kv.x *= inv_k; kv.y *= inv_k; kv.z *= inv_k; kv.w *= inv_k;
                }
                *reinterpret_cast<float4*>(&s_k[r][b][k_off]) = kv;
                if (lane < 4u) {
                    s_v[r][b][lane] = c_row[(1u + R_FIXED) * q_dim + (r * n_v_heads + vh) * head_v_dim + v_base + lane];
                }
            }
        }
        if (tid < cnt) {
            const uint32_t t = t0 + tid;
            float dec = 1.0f;
            if (has_decay) {
                const float a_raw = AlphaSep[static_cast<std::size_t>(t) * n_v_heads + vh];
                const float x_sp = a_raw + bias_v;
                const float sp = (x_sp > 20.0f) ? x_sp
                                                : (x_sp > 0.0f ? (x_sp + log1pf(expf(-x_sp))) : log1pf(expf(x_sp)));
                float g = neg_a_exp * sp;
                if (decay_min < 0.0f) g = fmaxf(decay_min, fminf(0.0f, g));
                dec = __expf(g);
            }
            s_dec[tid] = dec;
            #pragma unroll
            for (uint32_t r = 0u; r < R_FIXED; ++r) {
                float bv = 1.0f;
                if (BA) {
                    bv = __frcp_rn(1.0f + __expf(-BA[static_cast<std::size_t>(t) * ba_stride + r * n_v_heads + vh]));
                }
                s_beta[r][tid] = bv;
            }
        }
        __syncthreads();

        for (uint32_t b = 0u; b < cnt; ++b) {
            const float dec = s_dec[b];
            s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
            #pragma unroll
            for (uint32_t r = 0u; r < R_FIXED; ++r) {
                const float beta = s_beta[r][b];
                const float4 kv = *reinterpret_cast<const float4*>(&s_k[r][b][k_off]);
                const float pred = subwarp32_allreduce_sum(fmaf(s0, kv.x, fmaf(s1, kv.y, fmaf(s2, kv.z, s3 * kv.w))));
                const float delta = beta * (s_v[r][b][warp] - pred);
                s0 = fmaf(delta, kv.x, s0);
                s1 = fmaf(delta, kv.y, s1);
                s2 = fmaf(delta, kv.z, s2);
                s3 = fmaf(delta, kv.w, s3);
            }

            const float4 q0 = *reinterpret_cast<const float4*>(&s_q[b][k_off]);
            const float oh_val = subwarp32_sum(fmaf(s0, q0.x, fmaf(s1, q0.y, fmaf(s2, q0.z, s3 * q0.w))));
            if (lane == 0u) {
                OutRaw[(static_cast<std::size_t>(t0 + b) * n_v_heads + vh) * head_v_dim + iv] = oh_val;
            }
            if constexpr (HAS_SNAP) if (SnapSsm && (t0 + b + 1u) < seq_len) {
                float4* dst4 = reinterpret_cast<float4*>(
                    SnapSsm + static_cast<std::size_t>(t0 + b) * snap_ssm_stride +
                    static_cast<std::size_t>(vh) * head_v_dim * 128u +
                    static_cast<std::size_t>(iv) * 128u + k_off);
#if defined(__HIP_DEVICE_COMPILE__)
                using si_v4f = float __attribute__((ext_vector_type(4)));
                __builtin_nontemporal_store((si_v4f){s0, s1, s2, s3}, reinterpret_cast<si_v4f*>(dst4));
#else
                *dst4 = make_float4(s0, s1, s2, s3);
#endif
            }
        }
        if (t0 + kChunkT < seq_len) __syncthreads();
    }

    *reinterpret_cast<float4*>(S_head + static_cast<std::size_t>(iv) * 128u + k_off) = make_float4(s0, s1, s2, s3);
}

// 100%-parallel per-head RMSNorm + output gating across all (seq_len * n_v_heads) heads!
// Dedicated RDNA3 pure-R==1 GDN recurrence (head_k_dim==128, head_v_dim==64/128):
// - Zero R>1 dead branch + compile-time <HAS_SNAP, FUSE_L2> -> ~40 VGPRs (2x wave occupancy!).
// - ds_swizzle_b32 via subwarp32_xor for all 16-lane pred/out reductions (0 ds_bpermute stalls!).
// - When FUSE_L2==true (M<8), normalizes s_q/s_k ONCE during cooperative load instead of 8x/token.
// - When FUSE_L2==false (M>=8 after k_gdn_l2norm_qk), skips all L2 norm math & LDS norm buffers!
template <bool HAS_SNAP, bool FUSE_L2>
__global__ void __launch_bounds__(128)
k_gdn_recurrence_r1_rdna3(const float* __restrict__ ConvOut,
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
                          float decay_min,
                          float* __restrict__ SnapSsm = nullptr,
                          std::size_t snap_ssm_stride = 0u) {
    const uint32_t vh     = blockIdx.x;
    const uint32_t v_base = blockIdx.y * 8u;
    if (vh >= n_v_heads || v_base >= head_v_dim) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t local_iv = tid >> 4u;    // 0..7
    const uint32_t lane16   = tid & 15u;    // 0..15 -> 8 K-elems (2 float4s)
    const uint32_t iv       = v_base + local_iv;
    const uint32_t k_off    = lane16 << 3u;
    const uint32_t warp     = tid >> 5u;    // 0..3
    const uint32_t lane     = tid & 31u;    // 0..31

    const uint32_t kv_repeat = (n_k_heads > 0u) ? (n_v_heads / n_k_heads) : 1u;
    const uint32_t kh = (tiled_v_heads && n_k_heads > 0u) ? (vh % n_k_heads)
                                                          : (vh / (kv_repeat > 0u ? kv_repeat : 1u));
    const uint32_t q_dim  = n_k_heads * 128u;
    const float bias_v    = DtBias ? DtBias[vh] : 0.0f;
    const float neg_a_exp = ALog ? (a_is_neg_exp ? ALog[vh] : -expf(ALog[vh])) : -1.0f;

    float* S_head = SsmState + static_cast<std::size_t>(vh) * head_v_dim * 128u;
    float s0, s1, s2, s3, s4, s5, s6, s7;
    {
        const float4* sp = reinterpret_cast<const float4*>(S_head + static_cast<std::size_t>(iv) * 128u + k_off);
        const float4 va = sp[0];
        const float4 vb = sp[1];
        s0 = va.x; s1 = va.y; s2 = va.z; s3 = va.w;
        s4 = vb.x; s5 = vb.y; s6 = vb.z; s7 = vb.w;
    }

    constexpr uint32_t kChunkT = 8u;
    __shared__ alignas(16) float s_q[kChunkT][128];
    __shared__ alignas(16) float s_k[kChunkT][128];
    __shared__ float s_v[kChunkT][8];
    __shared__ float s_dec[kChunkT];
    __shared__ float s_beta[kChunkT];
    __shared__ float s_nq[4];
    __shared__ float s_nk[4];

    const bool has_decay = (AlphaSep != nullptr) || (BA != nullptr && ba_stride >= 2u * n_v_heads);

    for (uint32_t t0 = 0u; t0 < seq_len; t0 += kChunkT) {
        const uint32_t cnt = (seq_len - t0 < kChunkT) ? (seq_len - t0) : kChunkT;
        if constexpr (FUSE_L2) {
            for (uint32_t b = 0u; b < cnt; ++b) {
                const uint32_t t = t0 + b;
                const float* c_row = ConvOut + static_cast<std::size_t>(t) * conv_dim;
                const float qv = c_row[kh * 128u + tid];
                const float kv = c_row[q_dim + kh * 128u + tid];
                const float qs = subwarp32_sum(qv * qv);
                const float ks = subwarp32_sum(kv * kv);
                if (lane == 0u) { s_nq[warp] = qs; s_nk[warp] = ks; }
                if (tid < 8u) s_v[b][tid] = c_row[2u * q_dim + vh * head_v_dim + v_base + tid];
                __syncthreads();
                const float inv_q = rsqrtf((s_nq[0] + s_nq[1] + s_nq[2] + s_nq[3]) + 1e-6f) * 0.08838834764831845f;
                const float inv_k = rsqrtf((s_nk[0] + s_nk[1] + s_nk[2] + s_nk[3]) + 1e-6f);
                s_q[b][tid] = qv * inv_q;
                s_k[b][tid] = kv * inv_k;
                __syncthreads();
            }
        } else {
            // 128 threads x float4 -> load 4 tokens of q or k per step (full 128-bit coalesced loads!)
            const uint32_t f4_tok = tid >> 5u;  // 0..3
            const uint32_t f4_col = (tid & 31u) << 2u;
            for (uint32_t b0 = 0u; b0 < cnt; b0 += 4u) {
                const uint32_t b = b0 + f4_tok;
                if (b < cnt) {
                    const float* c_row = ConvOut + static_cast<std::size_t>(t0 + b) * conv_dim;
                    *reinterpret_cast<float4*>(&s_q[b][f4_col]) =
                        *reinterpret_cast<const float4*>(c_row + kh * 128u + f4_col);
                    *reinterpret_cast<float4*>(&s_k[b][f4_col]) =
                        *reinterpret_cast<const float4*>(c_row + q_dim + kh * 128u + f4_col);
                }
            }
            if (tid < cnt * 8u) {
                const uint32_t b = tid >> 3u;
                const uint32_t vi = tid & 7u;
                const float* c_row = ConvOut + static_cast<std::size_t>(t0 + b) * conv_dim;
                s_v[b][vi] = c_row[2u * q_dim + vh * head_v_dim + v_base + vi];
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
                dec = __expf(g);
            }
            s_dec[tid] = dec;
            float beta = 1.0f;
            if (BA) {
                beta = __frcp_rn(1.0f + __expf(-BA[static_cast<std::size_t>(t) * ba_stride + vh]));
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

            s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
            s4 *= dec; s5 *= dec; s6 *= dec; s7 *= dec;

            float pred_p = fmaf(s0, k0.x, fmaf(s1, k0.y, fmaf(s2, k0.z, fmaf(s3, k0.w,
                           fmaf(s4, k1.x, fmaf(s5, k1.y, fmaf(s6, k1.z, s7 * k1.w)))))));
            pred_p += subwarp32_xor(pred_p, 8);
            pred_p += subwarp32_xor(pred_p, 4);
            pred_p += subwarp32_xor(pred_p, 2);
            const float pred = pred_p + subwarp32_xor(pred_p, 1);

            const float delta = beta * (s_v[b][local_iv] - pred);
            s0 = fmaf(delta, k0.x, s0); s1 = fmaf(delta, k0.y, s1);
            s2 = fmaf(delta, k0.z, s2); s3 = fmaf(delta, k0.w, s3);
            s4 = fmaf(delta, k1.x, s4); s5 = fmaf(delta, k1.y, s5);
            s6 = fmaf(delta, k1.z, s6); s7 = fmaf(delta, k1.w, s7);

            float out_p = fmaf(s0, q0.x, fmaf(s1, q0.y, fmaf(s2, q0.z, fmaf(s3, q0.w,
                          fmaf(s4, q1.x, fmaf(s5, q1.y, fmaf(s6, q1.z, s7 * q1.w)))))));
            out_p += subwarp32_xor(out_p, 8);
            out_p += subwarp32_xor(out_p, 4);
            out_p += subwarp32_xor(out_p, 2);
            const float oh_val = out_p + subwarp32_xor(out_p, 1);
            if (lane16 == 0u) {
                OutRaw[(static_cast<std::size_t>(t0 + b) * n_v_heads + vh) * head_v_dim + iv] = oh_val;
            }
            if constexpr (HAS_SNAP) {
                if ((t0 + b + 1u) < seq_len) {
                    float4* dst4 = reinterpret_cast<float4*>(
                        SnapSsm + static_cast<std::size_t>(t0 + b) * snap_ssm_stride +
                        static_cast<std::size_t>(vh) * head_v_dim * 128u +
                        static_cast<std::size_t>(iv) * 128u + k_off);
#if defined(__HIP_DEVICE_COMPILE__)
                    using si_v4f = float __attribute__((ext_vector_type(4)));
                    __builtin_nontemporal_store((si_v4f){s0, s1, s2, s3}, reinterpret_cast<si_v4f*>(dst4 + 0));
                    __builtin_nontemporal_store((si_v4f){s4, s5, s6, s7}, reinterpret_cast<si_v4f*>(dst4 + 1));
#else
                    dst4[0] = make_float4(s0, s1, s2, s3);
                    dst4[1] = make_float4(s4, s5, s6, s7);
#endif
                }
            }
        }
        __syncthreads();
    }

    float4* dst = reinterpret_cast<float4*>(S_head + static_cast<std::size_t>(iv) * 128u + k_off);
    dst[0] = make_float4(s0, s1, s2, s3);
    dst[1] = make_float4(s4, s5, s6, s7);
}

__global__ void __launch_bounds__(128)
k_gdn_rmsnorm_gate(float* __restrict__ Out,
                   const float* __restrict__ QKVZ, uint32_t qkvz_stride,
                   const float* __restrict__ ZSep,
                   const float* __restrict__ NormW,
                   uint32_t seq_len, uint32_t conv_dim,
                   uint32_t n_v_heads, uint32_t head_v_dim,
                   float norm_eps, uint32_t sigmoid_gate, uint32_t gate_before_norm,
                   RadGgmlQ8_1* __restrict__ Q8_out = nullptr,
                   uint32_t* __restrict__ F16_out = nullptr) {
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
        const float sig = __frcp_rn(1.0f + __expf(-zv));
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
            const float sig = __frcp_rn(1.0f + __expf(-zv));
            val *= (sigmoid_gate ? sig : (zv * sig));
        }
        o_row[tid] = val;
        if (F16_out && (head_v_dim & 1u) == 0u) {
            const float val_odd = subwarp32_xor(val, 1);
            if ((tid & 1u) == 0u) {
                uint32_t* f16_row = F16_out + (static_cast<std::size_t>(blk) * head_v_dim >> 1u);
#if defined(__HIPCC__)
                using v2hf = __fp16 __attribute__((ext_vector_type(2)));
                union { v2hf h; uint32_t u; } pk;
                pk.h = __builtin_amdgcn_cvt_pkrtz(val, val_odd);
                f16_row[tid >> 1u] = pk.u;
#else
                const __half2 h2 = __floats2half2_rn(val, val_odd);
                f16_row[tid >> 1u] = *reinterpret_cast<const uint32_t*>(&h2);
#endif
            }
        }
        if (Q8_out && (head_v_dim & 31u) == 0u) {
            q8_1_emit_warp32(val, &Q8_out[static_cast<std::size_t>(blk) * (head_v_dim >> 5u) + warp], lane);
        }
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
                   uint32_t M, uint32_t E, uint32_t top_k, uint32_t norm_topk,
                   const float* __restrict__ PostScale = nullptr,
                   uint32_t ep_start = 0u, uint32_t ep_count = 0u) {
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
    for (int sh = 16; sh > 0; sh >>= 1) lmax = fmaxf(lmax, subwarp32_xor(lmax, sh));
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    if (lane == 0u) s_wv[warp] = lmax;
    __syncthreads();
    if (warp == 0u) {
        float w = (lane < 8u) ? s_wv[lane] : -3.402823466e+38f;
        w = fmaxf(w, subwarp32_xor(w, 4));
        w = fmaxf(w, subwarp32_xor(w, 2));
        w = fmaxf(w, subwarp32_xor(w, 1));
        if (lane == 0u) s_wv[0] = w;
    }
    __syncthreads();
    const float max_v = s_wv[0];

    float p0 = (tid < E) ? expf(v0 - max_v) : -2.0f;
    float p1 = (tid + 256u < E) ? expf(v1 - max_v) : -2.0f;

    float lsum = ((tid < E) ? p0 : 0.0f) + ((tid + 256u < E) ? p1 : 0.0f);
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) lsum += subwarp32_xor(lsum, sh);
    if (lane == 0u) s_wv[warp] = lsum;
    __syncthreads();
    if (warp == 0u) {
        float w = (lane < 8u) ? s_wv[lane] : 0.0f;
        w += subwarp32_xor(w, 4);
        w += subwarp32_xor(w, 2);
        w += subwarp32_xor(w, 1);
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
            const float ov = subwarp32_xor(bv, sh);
            const int32_t oi = subwarp32_xor(bi, sh);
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

    if (tid == 0u) {
        const float inv_w = (norm_topk && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t gid = TopIds[base + k];
            float w = TopWeights[base + k] * inv_w;
            if (PostScale) w *= PostScale[gid];
            TopWeights[base + k] = w;
            if (ep_count > 0u) {
                const uint32_t rel = static_cast<uint32_t>(gid) - ep_start;
                TopIds[base + k] = (rel < ep_count) ? static_cast<int32_t>(rel) : -1;
            }
        }
    }
}

// Single-Wave32 zero-barrier Top-K Softmax for E <= 256 (templated MAX_SLOTS=4 for E<=128, 8 for E<=256; 0 scratch spills!).
template <uint32_t MAX_SLOTS = 8u>
__global__ void __launch_bounds__(32)
k_moe_topk_softmax_w32(const float* __restrict__ Logits,
                       int32_t* __restrict__ TopIds,
                       float* __restrict__ TopWeights,
                       uint32_t M, uint32_t E, uint32_t top_k, uint32_t norm_topk,
                       const float* __restrict__ PostScale = nullptr,
                       uint32_t ep_start = 0u, uint32_t ep_count = 0u) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t lane = threadIdx.x & 31u;
    const float* row = Logits + static_cast<std::size_t>(m) * E;

    float v[MAX_SLOTS];
    float lmax = -3.402823466e+38f;
    #pragma unroll
    for (uint32_t i = 0u; i < MAX_SLOTS; ++i) {
        const uint32_t idx = lane + (i << 5u);
        v[i] = (idx < E) ? row[idx] : -3.402823466e+38f;
        lmax = fmaxf(lmax, v[i]);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) lmax = fmaxf(lmax, subwarp32_xor(lmax, sh));

    float p[MAX_SLOTS];
    float lsum = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < MAX_SLOTS; ++i) {
        const uint32_t idx = lane + (i << 5u);
        if (idx < E) {
            p[i] = __expf(v[i] - lmax);
            lsum += p[i];
        } else {
            p[i] = -2.0f;
        }
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) lsum += subwarp32_xor(lsum, sh);
    const float inv_sum = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < MAX_SLOTS; ++i) {
        if (lane + (i << 5u) < E) p[i] *= inv_sum;
    }

    const std::size_t base = static_cast<std::size_t>(m) * top_k;
    int32_t my_id = 0;
    float my_w = 0.0f;
    float w_sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = p[0];
        int32_t bi = static_cast<int32_t>(lane);
        #pragma unroll
        for (uint32_t i = 1u; i < MAX_SLOTS; ++i) {
            if (p[i] > bv) {
                bv = p[i];
                bi = static_cast<int32_t>(lane + (i << 5u));
            }
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            const float ov = subwarp32_xor(bv, sh);
            const int32_t oi = subwarp32_xor(bi, sh);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == k) {
            my_id = bi;
            my_w = bv;
        }
        w_sum += bv;
        #pragma unroll
        for (uint32_t i = 0u; i < MAX_SLOTS; ++i) {
            if (static_cast<int32_t>(lane + (i << 5u)) == bi) p[i] = -2.0f;
        }
    }
    if (lane < top_k) {
        const float inv_w = (norm_topk && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        float w = my_w * inv_w;
        if (PostScale) w *= PostScale[my_id];
        TopWeights[base + lane] = w;
        int32_t out_id = my_id;
        if (ep_count > 0u) {
            const uint32_t rel = static_cast<uint32_t>(my_id) - ep_start;
            out_id = (rel < ep_count) ? static_cast<int32_t>(rel) : -1;
        }
        TopIds[base + lane] = out_id;
    }
}

// Fused Single-Launch Atomic-Tail Router GEMV + Softmax + Top-K + Renorm + PostScale/EP filter!
// Grid = ((E+3)/4, M), Block = 128 (4 experts/block -> 32 blocks for E=128, 4x less atomic contention,
// agent-scope L0->L2 fence with ZERO L2->HBM flush!).
// DT_KIND: 0 = BF16, 1 = Q8_0 (via q8_a), 2 = F32.
template <int DT_KIND, uint32_t MAX_E = 128u, uint32_t BLOCK_EXPS = 2u>
__global__ void __launch_bounds__((BLOCK_EXPS == 1u) ? 256 : 64)
k_moe_router_topk_softmax(const float* __restrict__ X_f32,
                          const RadGgmlQ8_1* __restrict__ X_q8,
                          const uint8_t* __restrict__ RouterW,
                          float* __restrict__ Logits,
                          uint32_t* __restrict__ Done,
                          int32_t* __restrict__ TopIds,
                          float* __restrict__ TopWeights,
                          const float* __restrict__ PostScale,
                          uint32_t M, uint32_t H, uint32_t E, uint32_t top_k,
                          std::size_t row_bytes, float router_scale,
                          uint32_t norm_topk, uint32_t ep_start, uint32_t ep_count,
                          float weights_scale = 1.0f) {
    static_assert(MAX_E == 128u || MAX_E == 256u, "MAX_E must be 128 or 256");
    static_assert(BLOCK_EXPS == 1u || BLOCK_EXPS == 2u, "BLOCK_EXPS must be 1 or 2");
    constexpr uint32_t kRegs = MAX_E >> 5u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t e    = (BLOCK_EXPS == 1u) ? blockIdx.x : (blockIdx.x * 2u + warp);
    const uint32_t m    = blockIdx.y;
    if (m >= M) return;
    si_pdl_wait();
    si_pdl_launch_dependents();

    auto store_logit = [&](uint32_t ei, float val) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        __hip_atomic_store(reinterpret_cast<uint32_t*>(&Logits[static_cast<std::size_t>(m) * E + ei]), __float_as_uint(val), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#elif defined(__HIPCC__)
        __hip_atomic_store(reinterpret_cast<uint32_t*>(&Logits[static_cast<std::size_t>(m) * E + ei]), __float_as_uint(val), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
        Logits[static_cast<std::size_t>(m) * E + ei] = val;
#endif
    };

    __shared__ float s_wred[(BLOCK_EXPS == 1u) ? 8u : 1u];
    if (e < E) {
        float acc = 0.0f;
        const uint32_t w_off    = (BLOCK_EXPS == 1u) ? tid  : lane;
        const uint32_t w_stride = (BLOCK_EXPS == 1u) ? 256u : 32u;
        if constexpr (DT_KIND == 0) {
            const uint4* w_row = reinterpret_cast<const uint4*>(RouterW + static_cast<std::size_t>(e) * row_bytes);
            const float4* x_row = reinterpret_cast<const float4*>(X_f32 + static_cast<std::size_t>(m) * H);
            const uint32_t n8 = H >> 3u;
            auto bf2f = [](uint32_t u) -> float { return __uint_as_float(u << 16u); };
            for (uint32_t u = w_off; u < n8; u += w_stride) {
#if defined(__CUDA_ARCH__)
                const uint4 w = __ldg(w_row + u);
#else
                const uint4 w = w_row[u];
#endif
                const float4 x0 = x_row[(u << 1u) + 0u];
                const float4 x1 = x_row[(u << 1u) + 1u];
                acc = fmaf(bf2f(w.x & 0xFFFFu), x0.x, fmaf(bf2f(w.x >> 16u), x0.y,
                      fmaf(bf2f(w.y & 0xFFFFu), x0.z, fmaf(bf2f(w.y >> 16u), x0.w,
                      fmaf(bf2f(w.z & 0xFFFFu), x1.x, fmaf(bf2f(w.z >> 16u), x1.y,
                      fmaf(bf2f(w.w & 0xFFFFu), x1.z, fmaf(bf2f(w.w >> 16u), x1.w, acc))))))));
            }
        } else if constexpr (DT_KIND == 1) {
            const uint8_t* w_row = RouterW + static_cast<std::size_t>(e) * row_bytes;
            const uint32_t n_u  = H >> 5u;
            const RadGgmlQ8_1* x_row = X_q8 + static_cast<std::size_t>(m) * n_u;
            const uint32_t half_w = lane >> 4u;
            const uint32_t sub_l  = (((lane & 15u) >> 1u) << 1u) | half_w;
            const uint32_t sub    = (BLOCK_EXPS == 1u) ? ((warp << 4u) + sub_l) : sub_l;
            const uint32_t s_st   = (BLOCK_EXPS == 1u) ? 128u : 16u;
            const uint32_t half   = lane & 1u;
            const uint32_t g0     = half << 2u;
            for (uint32_t u = sub; u < n_u; u += s_st) {
                const uint8_t* b0 = w_row + static_cast<std::size_t>(u) * 34u;
                const RadGgmlQ8_1& x = x_row[u];
                acc = q8_0_sdot4_half(rad_ggml_f16_to_f32(rad_ggml_ld_u16(b0)),
                                      q8_ld_u32x4(b0 + 2u + (half << 4u)),
                                      x.q[g0 + 0u], x.q[g0 + 1u], x.q[g0 + 2u], x.q[g0 + 3u], x.d, acc);
            }
        } else {
            const float4* w_row = reinterpret_cast<const float4*>(RouterW + static_cast<std::size_t>(e) * row_bytes);
            const float4* x_row = reinterpret_cast<const float4*>(X_f32 + static_cast<std::size_t>(m) * H);
            const uint32_t n4 = H >> 2u;
            for (uint32_t u = w_off; u < n4; u += w_stride) {
#if defined(__CUDA_ARCH__)
                const float4 w = __ldg(w_row + u);
#else
                const float4 w = w_row[u];
#endif
                const float4 x = x_row[u];
                acc = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc))));
            }
        }
        const float wsum = subwarp32_sum(acc);
        if constexpr (BLOCK_EXPS == 1u) {
            if (lane == 0u) s_wred[warp] = wsum;
            __syncthreads();
            if (tid == 0u) {
                const float tot = ((s_wred[0] + s_wred[1]) + (s_wred[2] + s_wred[3])) +
                                  ((s_wred[4] + s_wred[5]) + (s_wred[6] + s_wred[7]));
                store_logit(e, tot * router_scale);
            }
        } else {
            if (lane == 0u) store_logit(e, wsum * router_scale);
        }
    }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    // Ensure EVERY warp in the block has flushed its global Logits store to agent L2 before tid==0 increments Done[m]!
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
    __threadfence();
#endif

    __shared__ uint32_t s_is_last;
    __syncthreads();
    if (tid == 0u) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        const uint32_t finished = __hip_atomic_fetch_add(&Done[m], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        s_is_last = (finished == gridDim.x) ? 1u : 0u;
        if (s_is_last) __hip_atomic_store(&Done[m], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
        const uint32_t finished = atomicAdd(&Done[m], 1u) + 1u;
        s_is_last = (finished == gridDim.x) ? 1u : 0u;
        if (s_is_last) Done[m] = 0u;
#endif
    }
    __syncthreads();
    if (!s_is_last || warp != 0u) return;

    // Single-wave Softmax + Top-K + Renorm + PostScale + EP filter (E <= MAX_E)
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
    float* row = Logits + static_cast<std::size_t>(m) * E;
    float v[kRegs];
    float lmax = -3.402823466e+38f;
    #pragma unroll
    for (uint32_t i = 0u; i < kRegs; ++i) {
        const uint32_t idx = lane + (i << 5u);
#if defined(__HIPCC__)
        v[i] = (idx < E) ? __uint_as_float(__hip_atomic_load(reinterpret_cast<uint32_t*>(&row[idx]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) : -3.402823466e+38f;
#else
        v[i] = (idx < E) ? static_cast<const volatile float*>(row)[idx] : -3.402823466e+38f;
#endif
        lmax = fmaxf(lmax, v[i]);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) lmax = fmaxf(lmax, subwarp32_xor(lmax, sh));

    float p[kRegs];
    float lsum = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < kRegs; ++i) {
        const uint32_t idx = lane + (i << 5u);
        if (idx < E) { p[i] = __expf(v[i] - lmax); lsum += p[i]; }
        else p[i] = -2.0f;
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) lsum += subwarp32_xor(lsum, sh);
    const float inv_sum = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < kRegs; ++i) {
        if (lane + (i << 5u) < E) p[i] *= inv_sum;
    }

    const std::size_t base = static_cast<std::size_t>(m) * top_k;
    int32_t my_id = 0;
    float my_w = 0.0f;
    float w_sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = p[0];
        int32_t bi = static_cast<int32_t>(lane);
        #pragma unroll
        for (uint32_t i = 1u; i < kRegs; ++i) {
            if (p[i] > bv) { bv = p[i]; bi = static_cast<int32_t>(lane + (i << 5u)); }
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            const float ov = subwarp32_xor(bv, sh);
            const int32_t oi = subwarp32_xor(bi, sh);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == k) { my_id = bi; my_w = bv; }
        w_sum += bv;
        #pragma unroll
        for (uint32_t i = 0u; i < kRegs; ++i) {
            if (static_cast<int32_t>(lane + (i << 5u)) == bi) p[i] = -2.0f;
        }
    }
    if (lane < top_k) {
        const float inv_w = (norm_topk && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        float w = my_w * inv_w * weights_scale;
        if (PostScale) w *= PostScale[my_id];
        TopWeights[base + lane] = w;
        int32_t out_id = my_id;
        if (ep_count > 0u) {
            const uint32_t rel = static_cast<uint32_t>(my_id) - ep_start;
            out_id = (rel < ep_count) ? static_cast<int32_t>(rel) : -1;
        }
        TopIds[base + lane] = out_id;
    }
}

// Single-Wave32 zero-barrier Top-K Sigmoid for E <= 512 (16 regs/lane, 0 __syncthreads()!).
__global__ void __launch_bounds__(32)
k_moe_topk_sigmoid_w32(const float* __restrict__ Logits,
                       const float* __restrict__ RouterBias,
                       int32_t* __restrict__ TopIds,
                       float* __restrict__ TopWeights,
                       uint32_t M, uint32_t E, uint32_t top_k,
                       uint32_t norm_topk, uint32_t bias_on_logits, float weights_scale,
                       uint32_t ep_start = 0u, uint32_t ep_count = 0u) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t lane = threadIdx.x & 31u;
    const float* row = Logits + static_cast<std::size_t>(m) * E;

    float s[16];
    float p[16];
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t idx = lane + (i << 5u);
        if (idx < E) {
            const float lg = row[idx];
            const float b  = RouterBias ? RouterBias[idx] : 0.0f;
            const float pv = 1.0f / (1.0f + expf(-lg));
            p[i] = pv;
            s[i] = (bias_on_logits ? lg : pv) + b;
        } else {
            p[i] = 0.0f;
            s[i] = -3.402823466e+38f;
        }
    }

    const std::size_t base = static_cast<std::size_t>(m) * top_k;
    int32_t my_id = 0;
    float my_w = 0.0f;
    float w_sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float bs = s[0];
        float bp = p[0];
        int32_t bi = static_cast<int32_t>(lane);
        #pragma unroll
        for (uint32_t i = 1u; i < 16u; ++i) {
            if (s[i] > bs) {
                bs = s[i];
                bp = p[i];
                bi = static_cast<int32_t>(lane + (i << 5u));
            }
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            const float os = subwarp32_xor(bs, sh);
            const float op = subwarp32_xor(bp, sh);
            const int32_t oi = subwarp32_xor(bi, sh);
            if (os > bs || (os == bs && oi < bi)) {
                bs = os;
                bp = op;
                bi = oi;
            }
        }
        if (lane == k) {
            my_id = bi;
            my_w = bp;
        }
        w_sum += bp;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (static_cast<int32_t>(lane + (i << 5u)) == bi) s[i] = -3.402823466e+38f;
        }
    }
    if (lane < top_k) {
        const float scale = norm_topk ? (weights_scale / fmaxf(w_sum, 6.103515625e-5f)) : weights_scale;
        int32_t out_id = my_id;
        if (ep_count > 0u) {
            const uint32_t rel = static_cast<uint32_t>(my_id) - ep_start;
            out_id = (rel < ep_count) ? static_cast<int32_t>(rel) : -1;
        }
        TopIds[base + lane] = out_id;
        TopWeights[base + lane] = my_w * scale;
    }
}

// Zero-barrier 1-warp M==1 Top-K Softmax for E <= 256 (8 elems/lane in registers, ZERO __syncthreads()!):
// 2.5x faster than 256-thread block-barrier k_moe_topk_softmax across 40 Qwen4 layers!
__global__ void __launch_bounds__(32)
k_moe_topk_softmax_m1_warp(const float* __restrict__ Logits,
                           int32_t* __restrict__ TopIds,
                           float* __restrict__ TopWeights,
                           uint32_t E, uint32_t top_k, uint32_t norm_topk,
                           const float* __restrict__ PostScale = nullptr,
                           uint32_t ep_start = 0u, uint32_t ep_count = 0u) {
    si_pdl_launch_dependents();
    si_pdl_wait();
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
    for (int sh = 16; sh > 0; sh >>= 1) lmax = fmaxf(lmax, subwarp32_xor(lmax, sh));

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
    for (int sh = 16; sh > 0; sh >>= 1) lsum += subwarp32_xor(lsum, sh);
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
            const float ov = subwarp32_xor(bv, sh);
            const int32_t oi = subwarp32_xor(bi, sh);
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
    if (lane == 0u) {
        const float inv_w = (norm_topk && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t gid = TopIds[k];
            const float ps = PostScale ? PostScale[gid] : 1.0f;
            TopWeights[k] *= (inv_w * ps);
            if (ep_count > 0u) {
                const uint32_t rel = static_cast<uint32_t>(gid) - ep_start;
                TopIds[k] = (rel < ep_count) ? static_cast<int32_t>(rel) : -1;
            }
        }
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
                   uint32_t norm_topk, uint32_t bias_on_logits, float weights_scale,
                   uint32_t ep_start = 0u, uint32_t ep_count = 0u) {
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
            const float ov = subwarp32_xor(bv, sh);
            const int32_t oi = subwarp32_xor(bi, sh);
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
            if (ep_count > 0u) {
                const int32_t gid = TopIds[base + k];
                const uint32_t rel = static_cast<uint32_t>(gid) - ep_start;
                TopIds[base + k] = (rel < ep_count) ? static_cast<int32_t>(rel) : -1;
            }
        }
    }
}

// RDNA3 Ultra-Fast MXFP4 Up + ReLU^2 using LDS-staged FP16x2 + Caldera 1-perm E2M1->FP16x2 + v_dot2_f32_f16!
__global__ void __launch_bounds__(128)
k_moe_up_relu_sqr_mxfp4_rdna3(const float* __restrict__ X,
                              const int32_t* __restrict__ TopIds,
                              const uint8_t* __restrict__ UpExps,
                              float* __restrict__ Act,
                              uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                              std::size_t row_bytes, std::size_t exp_bytes, float cap,
                              const int32_t* __restrict__ SlotMap = nullptr,
                              const uint8_t* __restrict__ HostUpExps = nullptr) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t k = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (k >= top_k || m >= M) return;

    __shared__ uint32_t s_x[2048];
    const uint32_t h_pairs = H >> 1u;
    const float* x_m = X + static_cast<std::size_t>(m) * H;
    for (uint32_t p = tid; p < h_pairs; p += 128u) {
        const half2 hv = __floats2half2_rn(x_m[p << 1u], x_m[(p << 1u) + 1u]);
        s_x[p] = *reinterpret_cast<const uint32_t*>(&hv);
    }
    __syncthreads();
    if (n >= FF) return;

    const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
    if (eid < 0) {
        if (lane == 0u) Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = 0.0f;
        return;
    }
    const int32_t raw_slot = SlotMap ? SlotMap[eid] : eid;
    if (raw_slot < 0 && !HostUpExps) {
        if (lane == 0u) Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = 0.0f;
        return;
    }
    const uint8_t* exp_base = (raw_slot >= 0)
        ? (UpExps + static_cast<std::size_t>(raw_slot) * exp_bytes)
        : (HostUpExps + static_cast<std::size_t>(~raw_slot) * exp_bytes);
    const uint8_t* u_row = exp_base + static_cast<std::size_t>(n) * row_bytes;
    const uint32_t n_units = H >> 5u;
    float sum = 0.0f;
    for (uint32_t u = lane; u < n_units; u += 32u) {
        sum += rdna3_dot32_mxfp4_f16x2(u_row, u, s_x + (u << 4u));
    }
    const float v = subwarp32_sum(sum);
    if (lane == 0u) {
        Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = relu_clamp_sqr_f32(v, cap);
    }
#else
    (void)X; (void)TopIds; (void)UpExps; (void)Act; (void)M; (void)H; (void)FF; (void)top_k;
    (void)row_bytes; (void)exp_bytes; (void)cap;
#endif
}

// RDNA3 Ultra-Fast MXFP4 Down + Weighted Reduce using LDS-staged FP16x2 + Caldera 1-perm E2M1->FP16x2 + v_dot2_f32_f16!
__global__ void __launch_bounds__(128)
k_moe_down_reduce_mxfp4_rdna3(const float* __restrict__ Act,
                              const int32_t* __restrict__ TopIds,
                              const float* __restrict__ TopWeights,
                              const uint8_t* __restrict__ DownExps,
                              float* __restrict__ Out,
                              uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                              std::size_t row_bytes, std::size_t exp_bytes,
                              const int32_t* __restrict__ SlotMap = nullptr,
                              const uint8_t* __restrict__ HostDownExps = nullptr) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (m >= M) return;

    __shared__ uint32_t s_a[2048];
    const uint32_t ff_pairs = FF >> 1u;
    const uint32_t n_units  = FF >> 5u;
    float total = 0.0f;

    for (uint32_t k = 0u; k < top_k; ++k) {
        const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
        if (eid < 0) continue;
        const float* act_mk = Act + (static_cast<std::size_t>(m) * top_k + k) * FF;
        for (uint32_t p = tid; p < ff_pairs; p += 128u) {
            const half2 hv = __floats2half2_rn(act_mk[p << 1u], act_mk[(p << 1u) + 1u]);
            s_a[p] = *reinterpret_cast<const uint32_t*>(&hv);
        }
        __syncthreads();
        if (n < H) {
            const int32_t raw_slot = SlotMap ? SlotMap[eid] : eid;
            if (raw_slot >= 0 || HostDownExps) {
                const float ew = TopWeights[static_cast<std::size_t>(m) * top_k + k];
                const uint8_t* exp_base = (raw_slot >= 0)
                    ? (DownExps + static_cast<std::size_t>(raw_slot) * exp_bytes)
                    : (HostDownExps + static_cast<std::size_t>(~raw_slot) * exp_bytes);
                const uint8_t* d_row = exp_base + static_cast<std::size_t>(n) * row_bytes;
                float sum = 0.0f;
                for (uint32_t u = lane; u < n_units; u += 32u) {
                    sum += rdna3_dot32_mxfp4_f16x2(d_row, u, s_a + (u << 4u));
                }
                const float dot = subwarp32_sum(sum);
                total = fmaf(ew, dot, total);
            }
        }
        __syncthreads();
    }
    if (n < H && lane == 0u) Out[static_cast<std::size_t>(m) * H + n] = total;
#else
    (void)Act; (void)TopIds; (void)TopWeights; (void)DownExps; (void)Out;
    (void)M; (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes;
#endif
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
// Ultra-fast shared-memory LUT IQ3_XXS / IQ4_XS dot32 (eliminates 32-way constant-cache serialization!)
__device__ __forceinline__ uint32_t iq3_ld_u32_a2(const uint8_t* p) {
#if defined(__CUDA_ARCH__)
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return __ldg(reinterpret_cast<const uint32_t*>(p));
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(p - 2u);
    return __funnelshift_r(__ldg(p4), __ldg(p4 + 1u), 16u);
#else
    return rad_ggml_ld_u32(p);
#endif
}

__device__ __forceinline__ uint2 iq3_ld_u32x2_a2(const uint8_t* p) {
#if defined(__CUDA_ARCH__)
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        const uint32_t* p4 = reinterpret_cast<const uint32_t*>(p);
        return make_uint2(__ldg(p4), __ldg(p4 + 1u));
    }
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(p - 2u);
    const uint32_t v0 = __ldg(p4), v1 = __ldg(p4 + 1u), v2 = __ldg(p4 + 2u);
    return make_uint2(__funnelshift_r(v0, v1, 16u), __funnelshift_r(v1, v2, 16u));
#else
    return make_uint2(rad_ggml_ld_u32(p), rad_ggml_ld_u32(p + 4u));
#endif
}

__device__ __forceinline__ float moe_dot32_iq3xxs_smem(const uint8_t* row, uint32_t unit,
                                                       const RadGgmlQ8_1& x,
                                                       const uint32_t* s_iq3_grid) {
    const uint32_t blk = unit >> 3u, u = unit & 7u;
    const uint8_t* b   = row + static_cast<std::size_t>(blk) * 98u;
    const float d      = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
    const uint2 qpair  = iq3_ld_u32x2_a2(b + 2u + 8u * u);
    const uint32_t aux = iq3_ld_u32_a2(b + 66u + 4u * u);
    const float db     = d * (0.5f + static_cast<float>(aux >> 28u)) * 0.5f;
    const uint32_t qword0 = qpair.x;
    const uint32_t qword1 = qpair.y;
    int32_t dp = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t s7  = (aux >> (7 * l)) & 127u;
        const uint32_t sgn = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7u);
        const uint32_t qp  = ((l < 2) ? qword0 : qword1) >> ((l & 1) << 4u);
        const uint32_t g1  = s_iq3_grid[qp & 0xFFu];
        const uint32_t g2  = s_iq3_grid[(qp >> 8u) & 0xFFu];
        const uint32_t p1  = ((sgn & 0xFu) * 0x00204081u) & 0x01010101u;
        const uint32_t p2  = ((sgn >> 4u)  * 0x00204081u) & 0x01010101u;
        const int32_t w0 = static_cast<int32_t>((g1 ^ (p1 * 0xFFu)) + p1);
        const int32_t w1 = static_cast<int32_t>((g2 ^ (p2 * 0xFFu)) + p2);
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
#if defined(__CUDA_ARCH__)
    constexpr uint32_t kL0 = 0xBFAD9881u, kL1 = 0xF6EADDCFu;
    constexpr uint32_t kL2 = 0x26190D01u, kL3 = 0x71594535u;
    auto lut4 = [&](uint32_t nibs) -> int32_t {
        const uint32_t q7  = nibs & 0x07070707u;
        const uint32_t t   = (q7 | (q7 >> 4u)) & 0x00FF00FFu;
        const uint32_t sel = t | (t >> 8u);
        const uint32_t lo  = __byte_perm(kL0, kL1, sel);
        const uint32_t hi  = __byte_perm(kL2, kL3, sel);
        const uint32_t m   = ((nibs & 0x08080808u) >> 3u) * 0xFFu;
        return static_cast<int32_t>((lo & ~m) | (hi & m));
    };
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t q4 = qw[g];
        dp = rad_ggml_sdot4(lut4(q4),       x.q[g],     dp);
        dp = rad_ggml_sdot4(lut4(q4 >> 4u), x.q[g + 4], dp);
    }
#else
    constexpr uint64_t kIq4Lo = 0xF6EADDCFBFAD9881ULL;
    constexpr uint64_t kIq4Hi = 0x7159453526190D01ULL;
    auto lut_reg = [](uint32_t nib) -> uint32_t {
        const uint64_t w = (nib & 8u) ? kIq4Hi : kIq4Lo;
        return static_cast<uint32_t>((w >> ((nib & 7u) << 3u)) & 0xFFu);
    };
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
#endif
    return (db * x.d) * static_cast<float>(dp);
}

template <int T>
__device__ __forceinline__ float moe_dot32_fast(const uint8_t* row, uint32_t unit,
                                                const RadGgmlQ8_1& x,
                                                const uint32_t* s_iq3_grid) {
    if constexpr (T == RAD_GG_IQ3_XXS) {
        return s_iq3_grid ? moe_dot32_iq3xxs_smem(row, unit, x, s_iq3_grid)
                          : rad_ggml_dot32_q8_1<T>(row, static_cast<int>(unit), x);
    } else if constexpr (T == RAD_GG_IQ4_XS) {
        return moe_dot32_iq4xs_smem(row, unit, x, nullptr);
    } else {
        return rad_ggml_dot32_q8_1<T>(row, static_cast<int>(unit), x);
    }
}

template <int T>
__device__ __forceinline__ float moe_dot_row_ggml(const uint8_t* row_ptr,
                                                  const float* x_f32,
                                                  const RadGgmlQ8_1* x_q8,
                                                  uint32_t K, uint32_t lane,
                                                  uint32_t stride = 32u,
                                                  const uint32_t* s_iq3_grid = nullptr) {
    const uint32_t n_units = K >> 5u;
    float sum = 0.0f;
    if constexpr (T == RAD_GG_Q8_0) {
        if (x_q8) {
#if defined(__HIP_DEVICE_COMPILE__)
            if (stride == 32u) {
                const uint32_t sub  = lane >> 1u;
                const uint32_t half = lane & 1u;
                for (uint32_t u = sub; u < n_units; u += 16u) {
                    const uint8_t* b = row_ptr + static_cast<std::size_t>(u) * 34u;
                    const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
                    const uint4 w4 = q8_ld_u32x4(b + 2u + (half << 4u));
                    const RadGgmlQ8_1& x = x_q8[u];
                    const uint32_t g0 = half << 2u;
                    int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w4.x), x.q[g0 + 0u], 0);
                    dp = rad_ggml_sdot4(static_cast<int32_t>(w4.y), x.q[g0 + 1u], dp);
                    dp = rad_ggml_sdot4(static_cast<int32_t>(w4.z), x.q[g0 + 2u], dp);
                    dp = rad_ggml_sdot4(static_cast<int32_t>(w4.w), x.q[g0 + 3u], dp);
                    sum = fmaf(d * x.d, static_cast<float>(dp), sum);
                }
                return subwarp32_sum(sum);
            } else {
                for (uint32_t u = lane; u < n_units; u += stride) {
                    const uint8_t* b = row_ptr + static_cast<std::size_t>(u) * 34u;
                    const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
                    const uint4 w0 = q8_ld_u32x4(b + 2u);
                    const uint4 w1 = q8_ld_u32x4(b + 18u);
                    const RadGgmlQ8_1& x = x_q8[u];
                    int32_t dp = rad_ggml_sdot4(static_cast<int32_t>(w0.x), x.q[0], 0);
                    dp = rad_ggml_sdot4(static_cast<int32_t>(w0.y), x.q[1], dp);
                    dp = rad_ggml_sdot4(static_cast<int32_t>(w0.z), x.q[2], dp);
                    dp = rad_ggml_sdot4(static_cast<int32_t>(w0.w), x.q[3], dp);
                    dp = rad_ggml_sdot4(static_cast<int32_t>(w1.x), x.q[4], dp);
                    dp = rad_ggml_sdot4(static_cast<int32_t>(w1.y), x.q[5], dp);
                    dp = rad_ggml_sdot4(static_cast<int32_t>(w1.z), x.q[6], dp);
                    dp = rad_ggml_sdot4(static_cast<int32_t>(w1.w), x.q[7], dp);
                    sum = fmaf(d * x.d, static_cast<float>(dp), sum);
                }
                return sum;
            }
#endif
        }
    }
    if constexpr (T == RAD_GG_Q6_K) {
        if (x_q8 && stride == 32u && (K & 255u) == 0u) {
            // Warp-coalesced 32 lanes per 210B Q6_K superblock + direct sdot4!
            const uint32_t n     = lane >> 4u;
            const uint32_t is_hi = (lane >> 3u) & 1u;
            const uint32_t g     = lane & 7u;
            const uint32_t t0    = is_hi;
            const uint32_t t1    = is_hi + 2u;
            const uint32_t n_blks = K >> 8u;
            for (uint32_t blk = 0u; blk < n_blks; ++blk) {
                const uint8_t* b = row_ptr + static_cast<std::size_t>(blk) * 210u;
                const uint32_t ql_w = q6k_ld_u32_aligned2(b + (lane << 2u));
                const uint32_t qh_w = q6k_ld_u32_aligned2(b + 128u + (n << 5u) + (g << 2u));
                const int8_t* sc    = reinterpret_cast<const int8_t*>(b + 192u);
                const float d       = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b + 208u));

                const uint32_t q6_0 = (ql_w & 0x0F0F0F0Fu) | (((qh_w >> (2u * t0)) & 0x03030303u) << 4u);
                const uint32_t q6_1 = ((ql_w >> 4u) & 0x0F0F0F0Fu) | (((qh_w >> (2u * t1)) & 0x03030303u) << 4u);

                const RadGgmlQ8_1& x0 = x_q8[blk * 8u + 4u * n + t0];
                const RadGgmlQ8_1& x1 = x_q8[blk * 8u + 4u * n + t1];
                const int32_t dp0 = rad_ggml_sdot4(static_cast<int32_t>(q6_0), x0.q[g], 0);
                const int32_t dp1 = rad_ggml_sdot4(static_cast<int32_t>(q6_1), x1.q[g], 0);

                const int s0 = static_cast<int>(sc[8u * n + 2u * t0 + (g >> 2u)]);
                const int s1 = static_cast<int>(sc[8u * n + 2u * t1 + (g >> 2u)]);
                sum = fmaf(d * x0.d, static_cast<float>(s0 * dp0), sum);
                sum = fmaf(d * x1.d, static_cast<float>(s1 * dp1), sum);
                if ((g & 3u) == 0u) {
                    const float xs0 = (g == 0u) ? x0.s0 : x0.s1;
                    const float xs1 = (g == 0u) ? x1.s0 : x1.s1;
                    sum = fmaf(-32.0f * d * static_cast<float>(s0), xs0, sum);
                    sum = fmaf(-32.0f * d * static_cast<float>(s1), xs1, sum);
                }
            }
            return subwarp32_sum(sum);
        }
    }
    if constexpr ((T >= RAD_GG_Q4_0 && T <= RAD_GG_IQ4_XS) ||
                  (T >= RAD_GG_IQ2_XXS && T <= RAD_GG_IQ3_XXS)) {
        if (x_q8) {
            for (uint32_t u = lane; u < n_units; u += stride) {
                sum += moe_dot32_fast<T>(row_ptr, u, x_q8[u], s_iq3_grid);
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
__device__ __noinline__ float moe_dot_row_ggml_f32_cold(const uint8_t* row_ptr,
                                                        const float* x_f32,
                                                        uint32_t K, uint32_t lane) {
    const uint32_t n_units = K >> 5u;
    float sum = 0.0f;
    for (uint32_t u = lane; u < n_units; u += 32u) {
        float wv[32];
        rad_ggml_decode32<T>(row_ptr, static_cast<int>(u), wv);
        const float* xp = x_f32 + (u << 5u);
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) sum = fmaf(wv[j], xp[j], sum);
    }
    return subwarp32_sum(sum);
}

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
    __shared__ uint32_t s_iq3_grid[(T == RAD_GG_IQ3_XXS) ? 256u : 1u];
    if constexpr (T == RAD_GG_IQ3_XXS) {
        s_iq3_grid[threadIdx.x]        = rad_ggml_tbl::rad_ggml_iq3xxs_grid[threadIdx.x];
        s_iq3_grid[threadIdx.x + 128u] = rad_ggml_tbl::rad_ggml_iq3xxs_grid[threadIdx.x + 128u];
        __syncthreads();
    }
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

    float g = 0.0f, u = 0.0f;
    if constexpr ((T >= RAD_GG_Q4_0 && T <= RAD_GG_IQ4_XS) ||
                  (T >= RAD_GG_IQ2_XXS && T <= RAD_GG_IQ3_XXS)) {
        if (q8_m) {
            const uint32_t n_units = H >> 5u;
            // Parity-group 8-unit IQ3_XXS blocks (lanes 0..15 even blks 4B-aligned, 16..31 odd blks) -> 0 divergence!
            const uint32_t u_init = (T == RAD_GG_IQ3_XXS)
                ? (((((lane & 15u) >> 3u) << 1u) | (lane >> 4u)) << 3u) | (lane & 7u)
                : lane;
            float gs = 0.0f, us = 0.0f;
            for (uint32_t unit = u_init; unit < n_units; unit += 32u) {
                const RadGgmlQ8_1 x = q8_m[unit];
                gs += moe_dot32_fast<T>(g_row, unit, x, s_iq3_grid);
                us += moe_dot32_fast<T>(u_row, unit, x, s_iq3_grid);
            }
            g = subwarp32_sum(gs);
            u = subwarp32_sum(us);
        } else {
            g = moe_dot_row_ggml_f32_cold<T>(g_row, x_m, H, lane);
            u = moe_dot_row_ggml_f32_cold<T>(u_row, x_m, H, lane);
        }
    } else {
        g = moe_dot_row_ggml<T>(g_row, x_m, q8_m, H, lane);
        u = moe_dot_row_ggml<T>(u_row, x_m, q8_m, H, lane);
    }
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
    constexpr bool kNeedIq3 = (TG == RAD_GG_IQ3_XXS || TU == RAD_GG_IQ3_XXS);
    __shared__ uint32_t s_iq3_grid[kNeedIq3 ? 256u : 1u];
    if constexpr (kNeedIq3) {
        s_iq3_grid[threadIdx.x]        = rad_ggml_tbl::rad_ggml_iq3xxs_grid[threadIdx.x];
        s_iq3_grid[threadIdx.x + 128u] = rad_ggml_tbl::rad_ggml_iq3xxs_grid[threadIdx.x + 128u];
        __syncthreads();
    }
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
    if constexpr (((TG >= RAD_GG_Q4_0 && TG <= RAD_GG_IQ4_XS) || (TG >= RAD_GG_IQ2_XXS && TG <= RAD_GG_IQ3_XXS)) &&
                  ((TU >= RAD_GG_Q4_0 && TU <= RAD_GG_IQ4_XS) || (TU >= RAD_GG_IQ2_XXS && TU <= RAD_GG_IQ3_XXS))) {
        if (q8_m) {
            const uint32_t n_units = H >> 5u;
            const uint32_t u_init = (TG == RAD_GG_IQ3_XXS || TU == RAD_GG_IQ3_XXS)
                ? (((((lane & 15u) >> 3u) << 1u) | (lane >> 4u)) << 3u) | (lane & 7u)
                : lane;
            float gs = 0.0f, us = 0.0f;
            for (uint32_t unit = u_init; unit < n_units; unit += 32u) {
                const RadGgmlQ8_1 x = q8_m[unit];
                gs += moe_dot32_fast<TG>(g_row, unit, x, s_iq3_grid);
                us += moe_dot32_fast<TU>(u_row, unit, x, s_iq3_grid);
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

// ============================================================================
// High-Occupancy 1-Row/Warp Fused M==1 MoE + Shared Expert:
//   1. k_moe_gate_up_f32_shexp_m1 (256t = 8 warps x 1 row, 40 regs, 576 CTAs, skips LUT on ShExp)
//   2. k_quantize_q8_1 (18 KB in L2, ~1us)
//   3. k_moe_down_reduce_shexp_m1 (128t = 4 warps x 1 row, 39 regs, 512 CTAs, parity-grouped ShDown)
// ============================================================================
template <int TG, int TU>
__global__ void __launch_bounds__(256)
k_moe_gate_up_f32_shexp_m1(const float* __restrict__ X_f32,
                           const RadGgmlQ8_1* __restrict__ XQ8,
                           const int32_t* __restrict__ TopIds,
                           const uint8_t* __restrict__ GateExps,
                           const uint8_t* __restrict__ UpExps,
                           const uint8_t* __restrict__ ShGate,
                           const uint8_t* __restrict__ ShUp,
                           const float* __restrict__ ShGateInp,
                           float* __restrict__ ActF32,
                           float* __restrict__ ShScale,
                           uint32_t H, uint32_t FF, uint32_t top_k,
                           std::size_t g_rb, std::size_t g_eb,
                           std::size_t u_rb, std::size_t u_eb,
                           std::size_t sh_rb, uint32_t gelu) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;  // 0..7 (8 rows/CTA)
    const uint32_t lane = tid & 31u;
    const uint32_t col  = (blockIdx.x << 3u) + warp;
    const bool is_sh    = (ShGate != nullptr) && (blockIdx.y == 0u);
    const uint32_t k    = (ShGate != nullptr) ? (blockIdx.y - 1u) : blockIdx.y;
    const uint32_t n_u  = H >> 5u;
    si_pdl_launch_dependents();

    if (is_sh) {
        const uint32_t half_w = lane >> 4u;
        const uint32_t sub    = (((lane & 15u) >> 1u) << 1u) | half_w;
        const uint32_t half   = lane & 1u;
        const uint32_t g0     = half << 2u;
        const uint8_t* rg = (col < FF) ? (ShGate + static_cast<std::size_t>(col) * sh_rb) : nullptr;
        const uint8_t* ru = (col < FF) ? (ShUp   + static_cast<std::size_t>(col) * sh_rb) : nullptr;
        // Early-trigger PDL: prefetch first immutable ShGate/ShUp Q8_0 block while upstream router finishes.
        uint16_t pg_d = 0u, pu_d = 0u;
        uint4 pg_q = make_uint4(0u, 0u, 0u, 0u), pu_q = make_uint4(0u, 0u, 0u, 0u);
        if (col < FF && sub < n_u) {
            const std::size_t uoff = static_cast<std::size_t>(sub) * 34u;
            const uint8_t* bg = rg + uoff;
            const uint8_t* bu = ru + uoff;
            pg_d = rad_ggml_ld_u16(bg);
            pg_q = q8_ld_u32x4(bg + 2u + (half << 4u));
            pu_d = rad_ggml_ld_u16(bu);
            pu_q = q8_ld_u32x4(bu + 2u + (half << 4u));
        }
        si_pdl_wait();
        if (col < FF) {
            float ag = 0.0f, au = 0.0f;
            if (sub < n_u) {
                const RadGgmlQ8_1& x = XQ8[sub];
                const int32_t x0 = x.q[g0 + 0u], x1 = x.q[g0 + 1u], x2 = x.q[g0 + 2u], x3 = x.q[g0 + 3u];
                const float xd = x.d;
                ag = q8_0_sdot4_half(rad_ggml_f16_to_f32(pg_d), pg_q, x0, x1, x2, x3, xd, ag);
                au = q8_0_sdot4_half(rad_ggml_f16_to_f32(pu_d), pu_q, x0, x1, x2, x3, xd, au);
            }
            for (uint32_t u = sub + 16u; u < n_u; u += 16u) {
                const RadGgmlQ8_1& x = XQ8[u];
                const int32_t x0 = x.q[g0 + 0u], x1 = x.q[g0 + 1u], x2 = x.q[g0 + 2u], x3 = x.q[g0 + 3u];
                const float xd = x.d;
                const std::size_t uoff = static_cast<std::size_t>(u) * 34u;
                const uint8_t* bg = rg + uoff;
                const uint8_t* bu = ru + uoff;
                ag = q8_0_sdot4_half(rad_ggml_f16_to_f32(rad_ggml_ld_u16(bg)), q8_ld_u32x4(bg + 2u + (half << 4u)), x0, x1, x2, x3, xd, ag);
                au = q8_0_sdot4_half(rad_ggml_f16_to_f32(rad_ggml_ld_u16(bu)), q8_ld_u32x4(bu + 2u + (half << 4u)), x0, x1, x2, x3, xd, au);
            }
            const float gv = subwarp32_sum(ag), uv = subwarp32_sum(au);
            if (lane == 0u) {
                ActF32[static_cast<std::size_t>(top_k) * FF + col] = si_act_gate_mul(gv, uv, gelu);
            }
        }
        if (blockIdx.x == 0u && warp == 0u && ShScale) {
            if (ShGateInp) {
                const float4* a4 = reinterpret_cast<const float4*>(X_f32);
                const float4* b4 = reinterpret_cast<const float4*>(ShGateInp);
                const uint32_t k4 = H >> 2u;
                float sc_acc = 0.0f;
                for (uint32_t i = lane; i < k4; i += 32u) {
                    const float4 va = a4[i], vb = b4[i];
                    sc_acc = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, sc_acc))));
                }
                const float sum = subwarp32_sum(sc_acc);
                if (lane == 0u) ShScale[0] = 1.0f / (1.0f + __expf(-sum));
            } else if (lane == 0u) {
                ShScale[0] = 1.0f;
            }
        }
        return;
    }

    constexpr bool kNeedIq3 = (TG == RAD_GG_IQ3_XXS || TU == RAD_GG_IQ3_XXS);
    __shared__ uint32_t s_iq3_grid[kNeedIq3 ? 256u : 1u];
    if constexpr (kNeedIq3) {
        s_iq3_grid[tid] = rad_ggml_tbl::rad_ggml_iq3xxs_grid[tid];
        __syncthreads();
    }
    if (col >= FF) return;
    si_pdl_wait();

    const int32_t eid = TopIds[k];
    if (eid < 0) {
        if (lane == 0u) ActF32[static_cast<std::size_t>(k) * FF + col] = 0.0f;
        return;
    }
    const uint8_t* gr = GateExps + static_cast<std::size_t>(eid) * g_eb + static_cast<std::size_t>(col) * g_rb;
    const uint8_t* ur = UpExps   + static_cast<std::size_t>(eid) * u_eb + static_cast<std::size_t>(col) * u_rb;
    const uint32_t u_init = kNeedIq3
        ? (((((lane & 15u) >> 3u) << 1u) | (lane >> 4u)) << 3u) | (lane & 7u)
        : lane;
    float gs = 0.0f, us = 0.0f;
    for (uint32_t unit = u_init; unit < n_u; unit += 32u) {
        const RadGgmlQ8_1 x = XQ8[unit];
        gs += moe_dot32_fast<TG>(gr, unit, x, s_iq3_grid);
        us += moe_dot32_fast<TU>(ur, unit, x, s_iq3_grid);
    }
    const float gv = subwarp32_sum(gs), uv = subwarp32_sum(us);
    if (lane == 0u) {
        ActF32[static_cast<std::size_t>(k) * FF + col] = si_act_gate_mul(gv, uv, gelu);
    }
}

template <int TD>
__global__ void __launch_bounds__(128)
k_moe_down_reduce_shexp_m1(const RadGgmlQ8_1* __restrict__ ActQ8,
                           const int32_t* __restrict__ TopIds,
                           const float* __restrict__ TopWeights,
                           const uint8_t* __restrict__ DownExps,
                           const uint8_t* __restrict__ ShDown,
                           const float* __restrict__ ShScale,
                           float* __restrict__ Out,
                           uint32_t H, uint32_t FF, uint32_t top_k,
                           std::size_t d_rb, std::size_t d_eb,
                           std::size_t sh_rb, uint32_t accum_out) {
    si_pdl_launch_dependents();
    __shared__ uint32_t s_iq3_grid[(TD == RAD_GG_IQ3_XXS) ? 256u : 1u];
    if constexpr (TD == RAD_GG_IQ3_XXS) {
        s_iq3_grid[threadIdx.x]        = rad_ggml_tbl::rad_ggml_iq3xxs_grid[threadIdx.x];
        s_iq3_grid[threadIdx.x + 128u] = rad_ggml_tbl::rad_ggml_iq3xxs_grid[threadIdx.x + 128u];
        __syncthreads();
    }
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = blockIdx.x * 4u + warp;
    if (n0 >= H) return;
    const uint32_t n_units = FF >> 5u;
    // Early-trigger PDL: prefetch immutable ShDown Q8_0 block (100% of FF<=512) while k_quantize_q8_1 finishes.
    const uint32_t sh_sub  = (((lane & 15u) >> 1u) << 1u) | (lane >> 4u);
    const uint32_t sh_half = lane & 1u;
    const uint8_t* sr0     = ShDown ? (ShDown + static_cast<std::size_t>(n0) * sh_rb) : nullptr;
    uint16_t sh_d0 = 0u;
    uint4 sh_q0 = make_uint4(0u, 0u, 0u, 0u);
    if (sr0 && sh_sub < n_units) {
        const uint8_t* b = sr0 + static_cast<std::size_t>(sh_sub) * 34u;
        sh_d0 = rad_ggml_ld_u16(b);
        sh_q0 = q8_ld_u32x4(b + 2u + (sh_half << 4u));
    }
    si_pdl_wait();

    // Consume prefetched ShDown immediately into 1 scalar (zero extra live regs in routed-expert loop, bit-exact).
    float sh_sum = 0.0f;
    if (sr0) {
        const RadGgmlQ8_1* sh_act = ActQ8 + static_cast<std::size_t>(top_k) * n_units;
        const uint32_t g0 = sh_half << 2u;
        float sh = 0.0f;
        if (sh_sub < n_units) {
            const RadGgmlQ8_1& x = sh_act[sh_sub];
            sh = q8_0_sdot4_half(rad_ggml_f16_to_f32(sh_d0), sh_q0,
                                 x.q[g0 + 0u], x.q[g0 + 1u], x.q[g0 + 2u], x.q[g0 + 3u], x.d, sh);
        }
        for (uint32_t u = sh_sub + 16u; u < n_units; u += 16u) {
            const RadGgmlQ8_1& x = sh_act[u];
            const uint8_t* b = sr0 + static_cast<std::size_t>(u) * 34u;
            sh = q8_0_sdot4_half(rad_ggml_f16_to_f32(rad_ggml_ld_u16(b)), q8_ld_u32x4(b + 2u + (sh_half << 4u)),
                                 x.q[g0 + 0u], x.q[g0 + 1u], x.q[g0 + 2u], x.q[g0 + 3u], x.d, sh);
        }
        sh_sum = subwarp32_sum(sh);
    }

    float lw = 0.0f;
    if (n_units <= 8u) {
        const uint32_t q_id  = lane >> 3u;
        const uint32_t sub_l = lane & 7u;
        for (uint32_t k = q_id; k < top_k; k += 4u) {
            const int32_t eid = TopIds[k];
            if (eid < 0) continue;
            const float ew = TopWeights[k];
            const uint8_t* r0 = DownExps + static_cast<std::size_t>(eid) * d_eb + static_cast<std::size_t>(n0) * d_rb;
            if (sub_l < n_units) {
                const RadGgmlQ8_1 x = ActQ8[static_cast<std::size_t>(k) * n_units + sub_l];
                lw = fmaf(ew, moe_dot32_fast<TD>(r0, sub_l, x, s_iq3_grid), lw);
            }
        }
    } else if (n_units <= 16u) {
        const uint32_t half_id = lane >> 4u;
        const uint32_t sub_l   = lane & 15u;
        for (uint32_t k = half_id; k < top_k; k += 2u) {
            const int32_t eid = TopIds[k];
            if (eid < 0) continue;
            const float ew = TopWeights[k];
            const uint8_t* r0 = DownExps + static_cast<std::size_t>(eid) * d_eb + static_cast<std::size_t>(n0) * d_rb;
            if (sub_l < n_units) {
                const RadGgmlQ8_1 x = ActQ8[static_cast<std::size_t>(k) * n_units + sub_l];
                lw = fmaf(ew, moe_dot32_fast<TD>(r0, sub_l, x, s_iq3_grid), lw);
            }
        }
    } else {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = TopIds[k];
            if (eid < 0) continue;
            const float ew = TopWeights[k];
            const uint8_t* r0 = DownExps + static_cast<std::size_t>(eid) * d_eb + static_cast<std::size_t>(n0) * d_rb;
            const RadGgmlQ8_1* ak = ActQ8 + static_cast<std::size_t>(k) * n_units;
            float s0 = 0.0f;
            for (uint32_t u = lane; u < n_units; u += 32u) {
                s0 += moe_dot32_fast<TD>(r0, u, ak[u], s_iq3_grid);
            }
            lw = fmaf(ew, s0, lw);
        }
    }
    float tot = subwarp32_sum(lw);

    if (sr0) {
        const float sc = ShScale ? ShScale[0] : 1.0f;
        tot = fmaf(sc, sh_sum, tot);
    }

    if (lane == 0u) {
        Out[n0] = accum_out ? (Out[n0] + tot) : tot;
    }
}

template <typename StreamT>
inline bool launch_moe_gate_up_f32_shexp_m1(DType g_dt, DType u_dt, StreamT stream,
                                            const float* X_f32, const RadGgmlQ8_1* XQ8,
                                            const int32_t* TopIds,
                                            const uint8_t* GateExps, const uint8_t* UpExps,
                                            const uint8_t* ShGate, const uint8_t* ShUp,
                                            const float* ShGateInp,
                                            float* ActF32, float* ShScale,
                                            uint32_t H, uint32_t FF, uint32_t top_k, bool gelu,
                                            bool use_pdl = false) {
    if ((FF & 31u) != 0u || (H & 31u) != 0u || !XQ8 || !ActF32) return false;
    const int g_rad = dtype_to_rad_ggml(g_dt);
    const int u_rad = dtype_to_rad_ggml(u_dt);
    const std::size_t g_rb = dtype_nbytes(g_dt, H), g_eb = static_cast<std::size_t>(FF) * g_rb;
    const std::size_t u_rb = dtype_nbytes(u_dt, H), u_eb = static_cast<std::size_t>(FF) * u_rb;
    const std::size_t sh_rb = dtype_nbytes(DType::Q8_0, H);
    const dim3 grd((FF + 7u) >> 3u, top_k + (ShGate ? 1u : 0u), 1u);
    const uint32_t gf = gelu ? 1u : 0u;
#define SI_MOE_F32M1(EG, EU) if (g_rad == (EG) && u_rad == (EU)) { si_launch_pdl(use_pdl, grd, dim3(256u), stream, k_moe_gate_up_f32_shexp_m1<EG, EU>, X_f32, XQ8, TopIds, GateExps, UpExps, ShGate, ShUp, ShGateInp, ActF32, ShScale, H, FF, top_k, g_rb, g_eb, u_rb, u_eb, sh_rb, gf); return true; }
    SI_MOE_F32M1(RAD_GG_IQ3_XXS, RAD_GG_IQ4_XS)
    SI_MOE_F32M1(RAD_GG_IQ4_XS,  RAD_GG_IQ3_XXS)
    SI_MOE_F32M1(RAD_GG_IQ3_XXS, RAD_GG_IQ3_XXS)
    SI_MOE_F32M1(RAD_GG_IQ4_XS,  RAD_GG_IQ4_XS)
    SI_MOE_F32M1(RAD_GG_Q4_K,    RAD_GG_Q4_K)
    SI_MOE_F32M1(RAD_GG_Q5_K,    RAD_GG_Q5_K)
    SI_MOE_F32M1(RAD_GG_Q6_K,    RAD_GG_Q6_K)
    SI_MOE_F32M1(RAD_GG_Q8_0,    RAD_GG_Q8_0)
    SI_MOE_F32M1(RAD_GG_IQ4_XS,  RAD_GG_Q4_K)
    SI_MOE_F32M1(RAD_GG_Q4_K,    RAD_GG_IQ4_XS)
    SI_MOE_F32M1(RAD_GG_Q4_K,    RAD_GG_Q5_K)
    SI_MOE_F32M1(RAD_GG_Q5_K,    RAD_GG_Q4_K)
    SI_MOE_F32M1(RAD_GG_IQ3_XXS, RAD_GG_Q4_K)
#undef SI_MOE_F32M1
    return false;
}

inline bool moe_supports_q8_down_m1(DType d_dt) {
    const int r = dtype_to_rad_ggml(d_dt);
    return r == RAD_GG_IQ4_XS || r == RAD_GG_IQ3_XXS || r == RAD_GG_Q4_K ||
           r == RAD_GG_Q5_K   || r == RAD_GG_Q6_K    || r == RAD_GG_Q8_0;
}

template <typename StreamT>
inline bool launch_moe_down_reduce_shexp_m1(DType d_dt, StreamT stream,
                                            const RadGgmlQ8_1* ActQ8,
                                            const int32_t* TopIds, const float* TopWeights,
                                            const uint8_t* DownExps,
                                            const uint8_t* ShDown, const float* ShScale,
                                            float* Out, uint32_t H, uint32_t FF, uint32_t top_k,
                                            bool accum_out, bool use_pdl = false) {
    if ((FF & 31u) != 0u || !ActQ8) return false;
    const int d_rad = dtype_to_rad_ggml(d_dt);
    const std::size_t d_rb = dtype_nbytes(d_dt, FF), d_eb = static_cast<std::size_t>(H) * d_rb;
    const std::size_t sh_rb = dtype_nbytes(DType::Q8_0, FF);
    const uint32_t grd = (H + 3u) >> 2u;
    const uint32_t af = accum_out ? 1u : 0u;
#define SI_MOE_DNM1(ED) if (d_rad == (ED)) { si_launch_pdl(use_pdl, dim3(grd), dim3(128u), stream, k_moe_down_reduce_shexp_m1<ED>, ActQ8, TopIds, TopWeights, DownExps, ShDown, ShScale, Out, H, FF, top_k, d_rb, d_eb, sh_rb, af); return true; }
    SI_MOE_DNM1(RAD_GG_IQ4_XS)
    SI_MOE_DNM1(RAD_GG_IQ3_XXS)
    SI_MOE_DNM1(RAD_GG_Q4_K)
    SI_MOE_DNM1(RAD_GG_Q5_K)
    SI_MOE_DNM1(RAD_GG_Q6_K)
    SI_MOE_DNM1(RAD_GG_Q8_0)
#undef SI_MOE_DNM1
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

// Unified single-projection MoE kernel for mixed gate_dtype != up_dtype layers (GGML or Dense).
template <int T, bool IS_DENSE = false>
__global__ void __launch_bounds__(128)
k_moe_single_proj(const float* __restrict__ X,
                  const RadGgmlQ8_1* __restrict__ XQ8,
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

    float v;
    if constexpr (IS_DENSE) {
        v = moe_dot_row_dense(w_row, x_m, H, dense_code, lane);
    } else {
        const RadGgmlQ8_1* q8_m = XQ8 ? (XQ8 + static_cast<std::size_t>(m) * (H >> 5u)) : nullptr;
        v = moe_dot_row_ggml<T>(w_row, x_m, q8_m, H, lane);
    }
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
    __shared__ uint32_t s_iq3_grid[(T == RAD_GG_IQ3_XXS) ? 256u : 1u];
    if constexpr (T == RAD_GG_IQ3_XXS) {
        s_iq3_grid[threadIdx.x]        = rad_ggml_tbl::rad_ggml_iq3xxs_grid[threadIdx.x];
        s_iq3_grid[threadIdx.x + 128u] = rad_ggml_tbl::rad_ggml_iq3xxs_grid[threadIdx.x + 128u];
        __syncthreads();
    }
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (n >= H || m >= M) return;

    const uint32_t n_units = FF >> 5u;
    if (n_units <= 8u) {
        // Four 8-lane quarter-warps handle 4 experts simultaneously -> 4x lane utilization on TP=2 (FF=256)!
        const uint32_t q_id  = lane >> 3u;  // 0..3
        const uint32_t sub_l = lane & 7u;   // 0..7
        float local_weighted = 0.0f;
        for (uint32_t k = q_id; k < top_k; k += 4u) {
            const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
            if (eid < 0) continue;
            const float ew = TopWeights[static_cast<std::size_t>(m) * top_k + k];
            const uint8_t* d_row = DownExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
            const float* act_mk = Act + (static_cast<std::size_t>(m) * top_k + k) * FF;
            const RadGgmlQ8_1* q8_mk = ActQ8 ? (ActQ8 + (static_cast<std::size_t>(m) * top_k + k) * n_units) : nullptr;
            const float part = moe_dot_row_ggml<T>(d_row, act_mk, q8_mk, FF, sub_l, 8u, s_iq3_grid);
            local_weighted = fmaf(ew, part, local_weighted);
        }
        const float total = subwarp32_sum(local_weighted);
        if (lane == 0u) Out[static_cast<std::size_t>(m) * H + n] = total;
        return;
    }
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
            const float part = moe_dot_row_ggml<T>(d_row, act_mk, q8_mk, FF, sub_l, 16u, s_iq3_grid);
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
        const float dot = moe_dot_row_ggml<T>(d_row, act_mk, q8_mk, FF, lane, 32u, s_iq3_grid);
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


// =========================================================================
// Native DType::NVFP4 (BlockNVFP4: 40B/64 elems) MoE Fused FFN Kernels
// Uses RDNA3 v_perm_b32 exact FP16 E2M1 unpack + 64-bit uint2 loads +
// wave-shuffle header broadcast + zero-copy SlotMap/Host*Exps fallback!
// =========================================================================
__device__ __forceinline__ float moe_nvfp4_dot_row_f4(const uint8_t* __restrict__ b_row,
                                                       const float* __restrict__ x_row,
                                                       uint32_t K, uint32_t lane) {
    const uint32_t nb64 = K >> 6u;
    const auto* B2 = reinterpret_cast<const uint2*>(b_row);
    const auto* X4 = reinterpret_cast<const float4*>(x_row);
    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    float acc = 0.0f;
    for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
        const uint32_t b = blk * 5u;
        const uint2 h = (sb == 0u) ? B2[b] : make_uint2(0u, 0u);
        const uint2 w = B2[b + 1u + sb];
        const uint32_t ab = (blk << 4u) + (sb << 2u);
        const float4 x0 = X4[ab + 0u], x1 = X4[ab + 1u], x2 = X4[ab + 2u], x3 = X4[ab + 3u];
        const float d = __uint_as_float(si_shfl32_u32(h.x, static_cast<int>(grp0)));
        const uint32_t sp = si_shfl32_u32(h.y, static_cast<int>(grp0));
        const float sc = d * si_nvfp4_e4m3_pos_f32((sp >> (sb * 8u)) & 0xFFu);
        acc = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, w.x) + si_nvfp4_dot8_f4_fast(x2, x3, w.y), sc, acc);
    }
    return subwarp32_sum(acc);
}

__global__ void __launch_bounds__(128)
k_moe_gate_up_act_nvfp4(const float* __restrict__ X,
                        const int32_t* __restrict__ TopIds,
                        const uint8_t* __restrict__ GateExps,
                        const uint8_t* __restrict__ UpExps,
                        float* __restrict__ Act,
                        uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                        std::size_t row_bytes, std::size_t exp_bytes, uint32_t gelu,
                        const int32_t* __restrict__ SlotMap = nullptr,
                        const uint8_t* __restrict__ HostGateExps = nullptr,
                        const uint8_t* __restrict__ HostUpExps = nullptr) {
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
    const uint8_t* g_base = GateExps;
    const uint8_t* u_base = UpExps;
    int32_t slot = eid;
    if (SlotMap != nullptr) {
        slot = SlotMap[eid];
        if (slot < 0) {
            if (!HostGateExps || !HostUpExps) {
                if (lane == 0u) Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = 0.0f;
                return;
            }
            g_base = HostGateExps;
            u_base = HostUpExps;
            slot = eid;
        }
    }
    const uint8_t* g_row = g_base + static_cast<std::size_t>(slot) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const uint8_t* u_row = u_base + static_cast<std::size_t>(slot) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const float* x_row   = X + static_cast<std::size_t>(m) * H;

    const uint32_t nb64 = H >> 6u;
    const auto* Bg2 = reinterpret_cast<const uint2*>(g_row);
    const auto* Bu2 = reinterpret_cast<const uint2*>(u_row);
    const auto* X4  = reinterpret_cast<const float4*>(x_row);
    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    float ag = 0.0f, au = 0.0f;
    for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
        const uint32_t b = blk * 5u;
        const uint2 hg = (sb == 0u) ? Bg2[b] : make_uint2(0u, 0u);
        const uint2 hu = (sb == 0u) ? Bu2[b] : make_uint2(0u, 0u);
        const uint2 wg = Bg2[b + 1u + sb];
        const uint2 wu = Bu2[b + 1u + sb];
        const uint32_t ab = (blk << 4u) + (sb << 2u);
        const float4 x0 = X4[ab + 0u], x1 = X4[ab + 1u], x2 = X4[ab + 2u], x3 = X4[ab + 3u];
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
        Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = act_g * u;
    }
}

__global__ void __launch_bounds__(128)
k_moe_single_proj_nvfp4(const float* __restrict__ X,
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

    const std::size_t out_idx = (static_cast<std::size_t>(m) * top_k + k) * FF + n;
    const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
    if (eid < 0) {
        if (lane == 0u) OutBuf[out_idx] = 0.0f;
        return;
    }
    const uint8_t* row = Exps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const float v = moe_nvfp4_dot_row_f4(row, X + static_cast<std::size_t>(m) * H, H, lane);
    if (lane == 0u) {
        if (fuse_act) {
            const float g = GateIn[out_idx];
            const float act_g = gelu
                ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                : (g / (1.0f + expf(-g)));
            OutBuf[out_idx] = act_g * v;
        } else {
            OutBuf[out_idx] = v;
        }
    }
}

__global__ void __launch_bounds__(128)
k_moe_up_relu_sqr_nvfp4(const float* __restrict__ X,
                        const int32_t* __restrict__ TopIds,
                        const uint8_t* __restrict__ UpExps,
                        float* __restrict__ Act,
                        uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                        std::size_t row_bytes, std::size_t exp_bytes, float cap,
                        const int32_t* __restrict__ SlotMap = nullptr,
                        const uint8_t* __restrict__ HostUpExps = nullptr) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t k = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (n >= FF || k >= top_k || m >= M) return;

    const std::size_t out_idx = (static_cast<std::size_t>(m) * top_k + k) * FF + n;
    const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
    if (eid < 0) {
        if (lane == 0u) Act[out_idx] = 0.0f;
        return;
    }
    const uint8_t* base = UpExps;
    int32_t slot = eid;
    if (SlotMap != nullptr) {
        slot = SlotMap[eid];
        if (slot < 0) {
            if (!HostUpExps) { if (lane == 0u) Act[out_idx] = 0.0f; return; }
            base = HostUpExps;
            slot = eid;
        }
    }
    const uint8_t* row = base + static_cast<std::size_t>(slot) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const float v = moe_nvfp4_dot_row_f4(row, X + static_cast<std::size_t>(m) * H, H, lane);
    if (lane == 0u) {
        Act[out_idx] = relu_clamp_sqr_f32(v, cap);
    }
}

__global__ void __launch_bounds__(128)
k_moe_down_reduce_nvfp4(const float* __restrict__ Act,
                        const int32_t* __restrict__ TopIds,
                        const float* __restrict__ TopWeights,
                        const uint8_t* __restrict__ DownExps,
                        float* __restrict__ Out,
                        uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                        std::size_t row_bytes, std::size_t exp_bytes,
                        const int32_t* __restrict__ SlotMap = nullptr,
                        const uint8_t* __restrict__ HostDownExps = nullptr) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (n >= H || m >= M) return;

    float total = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
        if (eid < 0) continue;
        const uint8_t* base = DownExps;
        int32_t slot = eid;
        if (SlotMap != nullptr) {
            slot = SlotMap[eid];
            if (slot < 0) {
                if (!HostDownExps) continue;
                base = HostDownExps;
                slot = eid;
            }
        }
        const float ew = TopWeights[static_cast<std::size_t>(m) * top_k + k];
        const uint8_t* d_row = base + static_cast<std::size_t>(slot) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
        const float* act_mk = Act + (static_cast<std::size_t>(m) * top_k + k) * FF;
        const float dot = moe_nvfp4_dot_row_f4(d_row, act_mk, FF, lane);
        total = fmaf(ew, dot, total);
    }
    if (lane == 0u) Out[static_cast<std::size_t>(m) * H + n] = total;
}

// =========================================================================
// Blackwell / Ampere+ FP16 Tensor Core Grouped BlockNVFP4 MoE Kernels
// (m16n8k16.f32.f16.f16.f32 + hardware cvt.rn.f16x2.e2m1x2 unpack!)
// - Lossless FP16 activations (<5e-4 rel_l2), works for ANY H%64==0 & FF%64==0
//   (including Gemma 4 26B-A4B H=2816, FF=704, E=128, top_k=8, GeLU & SiLU!).
// - BM=64, BN=32, BK=64, 256 threads (8 warps = 4 N-slices x 2 interleaved M-slices).
// =========================================================================
#if defined(__CUDACC__)
__device__ __forceinline__ void moe_nvfp4_unpack8_to_h2x4(
    uint32_t pk, __half2 hsc, __half2& o0, __half2& o1, __half2& o2, __half2& o3) {
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    uint32_t h0, h1, h2, h3;
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.u8.u32 b0, %4; cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "bfe.u32 %1, %4, 8, 8; cvt.u8.u32 b1, %1; cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "bfe.u32 %2, %4, 16, 8; cvt.u8.u32 b2, %2; cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "bfe.u32 %3, %4, 24, 8; cvt.u8.u32 b3, %3; cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=&r"(h0), "=&r"(h1), "=&r"(h2), "=r"(h3) : "r"(pk));
    o0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), hsc);
    o1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), hsc);
    o2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), hsc);
    o3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), hsc);
#else
    const float sc = __half2float(__low2half(hsc));
    o0 = __floats2half2_rn(si_nvfp4_e2m1_f32(pk & 15u) * sc, si_nvfp4_e2m1_f32((pk >> 4u) & 15u) * sc);
    o1 = __floats2half2_rn(si_nvfp4_e2m1_f32((pk >> 8u) & 15u) * sc, si_nvfp4_e2m1_f32((pk >> 12u) & 15u) * sc);
    o2 = __floats2half2_rn(si_nvfp4_e2m1_f32((pk >> 16u) & 15u) * sc, si_nvfp4_e2m1_f32((pk >> 20u) & 15u) * sc);
    o3 = __floats2half2_rn(si_nvfp4_e2m1_f32((pk >> 24u) & 15u) * sc, si_nvfp4_e2m1_f32((pk >> 28u) & 15u) * sc);
#endif
}

__global__ void __launch_bounds__(256)
k_moe_grouped_nvfp4_f16_tc_gate_up(const float* __restrict__ X,
                                   const uint32_t* __restrict__ ExpOff,
                                   const int32_t* __restrict__ SortedPair,
                                   const uint8_t* __restrict__ GateExps,
                                   const uint8_t* __restrict__ UpExps,
                                   float* __restrict__ Act,
                                   uint32_t H, uint32_t FF, uint32_t top_k,
                                   std::size_t row_bytes, std::size_t exp_bytes, uint32_t gelu) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t eid   = blockIdx.y;
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg >= p_end) return;

    const uint32_t n0 = blockIdx.x * 64u;
    if (n0 >= FF) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t wx    = warp & 3u;   // 0..3 -> 16 cols each = 64 cols
    const uint32_t wy    = warp >> 2u;  // 0..1 -> interleaved M-tiles (mt*2 + wy)
    const uint32_t nbase = wx * 16u;
    const uint32_t mbase = wy * 16u;
    const uint32_t grp   = lane >> 2u;
    const uint32_t tig   = lane & 3u;

    const uint32_t r_sub = tid >> 3u;   // 0..31 rows
    const uint32_t u_sub = tid & 7u;    // 0..7 words (8 nibbles/thread = full 64-elem BlockNVFP4)
    const uint32_t sb    = u_sub >> 1u; // 0..3 subblock
    const uint32_t g0_l  = lane & ~7u;  // lane 0, 8, 16, 24 within warp
    const uint32_t nb64  = H >> 6u;

    const std::size_t e_off = static_cast<std::size_t>(eid) * exp_bytes;
    const uint32_t gn_ld0 = n0 + r_sub;
    const uint32_t gn_ld1 = n0 + 32u + r_sub;
    const uint8_t* g_row0 = (gn_ld0 < FF) ? (GateExps + e_off + static_cast<std::size_t>(gn_ld0) * row_bytes) : nullptr;
    const uint8_t* u_row0 = (gn_ld0 < FF) ? (UpExps   + e_off + static_cast<std::size_t>(gn_ld0) * row_bytes) : nullptr;
    const uint8_t* g_row1 = (gn_ld1 < FF) ? (GateExps + e_off + static_cast<std::size_t>(gn_ld1) * row_bytes) : nullptr;
    const uint8_t* u_row1 = (gn_ld1 < FF) ? (UpExps   + e_off + static_cast<std::size_t>(gn_ld1) * row_bytes) : nullptr;

    // ldmatrix.x4 lane pointers (constant across K)
    const uint32_t ldm_a_row = lane & 15u;
    const uint32_t ldm_a_col = (lane >> 4u) << 3u;
    const uint32_t ldm_b_row = ((lane >> 4u) << 3u) + (lane & 7u);
    const uint32_t ldm_b_col = ((lane >> 3u) & 1u) << 3u;

    union alignas(16) SmemNvfp4TcGU {
        struct {
            __half sA[64][72];
            __half sBg[64][72];
            __half sBu[64][72];
        } ab;
        float sOut[64][65];
    };
    __shared__ SmemNvfp4TcGU smem;
    __shared__ int32_t  s_pairs[64];
    __shared__ uint32_t s_tokm[64];

    for (uint32_t pb = p_beg; pb < p_end; pb += 64u) {
        const uint32_t cnt = (p_end - pb < 64u) ? (p_end - pb) : 64u;
        const uint32_t m_lim = (cnt > mbase) ? ((cnt - mbase + 31u) >> 5u) : 0u;
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_pairs[tid] = pr;
            s_tokm[tid]  = static_cast<uint32_t>(pr) / top_k;
        }
        __syncthreads();

        float ga[2][2][4] = {{{0.f}}};
        float ua[2][2][4] = {{{0.f}}};

        for (uint32_t blk = 0u; blk < nb64; ++blk) {
            const uint32_t k_off = blk << 6u;
            const uint32_t n_apass = (cnt + 31u) >> 5u;
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                if (p < n_apass) {
                    const uint32_t ar = p * 32u + r_sub;
                    __half2* dst_h2 = reinterpret_cast<__half2*>(&smem.ab.sA[ar][u_sub << 3u]);
                    if (ar < cnt) {
                        const float4* xp = reinterpret_cast<const float4*>(
                            X + static_cast<std::size_t>(s_tokm[ar]) * H + k_off + (u_sub << 3u));
                        const float4 v0 = xp[0], v1 = xp[1];
                        dst_h2[0] = __floats2half2_rn(v0.x, v0.y);
                        dst_h2[1] = __floats2half2_rn(v0.z, v0.w);
                        dst_h2[2] = __floats2half2_rn(v1.x, v1.y);
                        dst_h2[3] = __floats2half2_rn(v1.z, v1.w);
                    } else {
                        const __half2 z = __floats2half2_rn(0.f, 0.f);
                        dst_h2[0] = z; dst_h2[1] = z; dst_h2[2] = z; dst_h2[3] = z;
                    }
                }
            }

            // Unpack 64x64 BlockNVFP4 Gate & Up weights (2 passes of 32 rows)
            auto load_gu_pass = [&](uint32_t r_base, const uint8_t* gr, const uint8_t* ur) {
                uint32_t dg_u = 0u, spg_u = 0u, du_u = 0u, spu_u = 0u;
                uint32_t pkg = 0u, pku = 0u;
                if (gr) {
                    const uint32_t* g32 = reinterpret_cast<const uint32_t*>(gr + static_cast<std::size_t>(blk) * 40u);
                    const uint32_t* u32 = reinterpret_cast<const uint32_t*>(ur + static_cast<std::size_t>(blk) * 40u);
                    if (u_sub == 0u) { dg_u = g32[0]; spg_u = g32[1]; du_u = u32[0]; spu_u = u32[1]; }
                    pkg = g32[2u + u_sub];
                    pku = u32[2u + u_sub];
                }
                const float dg = __uint_as_float(__shfl_sync(0xFFFFFFFFu, dg_u, static_cast<int>(g0_l)));
                const uint32_t spg = __shfl_sync(0xFFFFFFFFu, spg_u, static_cast<int>(g0_l));
                const float du = __uint_as_float(__shfl_sync(0xFFFFFFFFu, du_u, static_cast<int>(g0_l)));
                const uint32_t spu = __shfl_sync(0xFFFFFFFFu, spu_u, static_cast<int>(g0_l));
                const __half2 hscg = __float2half2_rn(gr ? (dg * si_nvfp4_e4m3_pos_f32((spg >> (sb * 8u)) & 0xFFu)) : 0.f);
                const __half2 hscu = __float2half2_rn(ur ? (du * si_nvfp4_e4m3_pos_f32((spu >> (sb * 8u)) & 0xFFu)) : 0.f);
                __half2 g0, g1, g2, g3, u0, u1, u2, u3;
                moe_nvfp4_unpack8_to_h2x4(pkg, hscg, g0, g1, g2, g3);
                moe_nvfp4_unpack8_to_h2x4(pku, hscu, u0, u1, u2, u3);
                __half2* bg_d = reinterpret_cast<__half2*>(&smem.ab.sBg[r_base + r_sub][u_sub << 3u]);
                __half2* bu_d = reinterpret_cast<__half2*>(&smem.ab.sBu[r_base + r_sub][u_sub << 3u]);
                bg_d[0] = g0; bg_d[1] = g1; bg_d[2] = g2; bg_d[3] = g3;
                bu_d[0] = u0; bu_d[1] = u1; bu_d[2] = u2; bu_d[3] = u3;
            };
            load_gu_pass(0u,  g_row0, u_row0);
            load_gu_pass(32u, g_row1, u_row1);
            __syncthreads();

            if (m_lim > 0u) {
                #pragma unroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    const uint32_t k0 = kb << 4u;
                    uint32_t bg00, bg01, bg10, bg11;
                    uint32_t bu00, bu01, bu10, bu11;
                    gdn_ldm_x4(bg00, bg01, bg10, bg11, &smem.ab.sBg[nbase + ldm_b_row][k0 + ldm_b_col]);
                    gdn_ldm_x4(bu00, bu01, bu10, bu11, &smem.ab.sBu[nbase + ldm_b_row][k0 + ldm_b_col]);
                    #pragma unroll
                    for (uint32_t mt = 0u; mt < 2u; ++mt) {
                        if (mt < m_lim) {
                            uint32_t a0, a1, a2, a3;
                            gdn_ldm_x4(a0, a1, a2, a3, &smem.ab.sA[mbase + mt * 32u + ldm_a_row][k0 + ldm_a_col]);
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                : "+f"(ga[mt][0][0]), "+f"(ga[mt][0][1]), "+f"(ga[mt][0][2]), "+f"(ga[mt][0][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg00), "r"(bg01));
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                : "+f"(ga[mt][1][0]), "+f"(ga[mt][1][1]), "+f"(ga[mt][1][2]), "+f"(ga[mt][1][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg10), "r"(bg11));
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                : "+f"(ua[mt][0][0]), "+f"(ua[mt][0][1]), "+f"(ua[mt][0][2]), "+f"(ua[mt][0][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu00), "r"(bu01));
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                : "+f"(ua[mt][1][0]), "+f"(ua[mt][1][1]), "+f"(ua[mt][1][2]), "+f"(ua[mt][1][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu10), "r"(bu11));
                        }
                    }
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
        for (uint32_t mt = 0u; mt < m_lim; ++mt) {
            const uint32_t r0 = mbase + mt * 32u + grp;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                const uint32_t c0 = nbase + nt * 8u + tig * 2u;
                smem.sOut[r0][c0 + 0u] = act_fn(ga[mt][nt][0], ua[mt][nt][0]);
                smem.sOut[r0][c0 + 1u] = act_fn(ga[mt][nt][1], ua[mt][nt][1]);
                smem.sOut[r1][c0 + 0u] = act_fn(ga[mt][nt][2], ua[mt][nt][2]);
                smem.sOut[r1][c0 + 1u] = act_fn(ga[mt][nt][3], ua[mt][nt][3]);
            }
        }
        __syncthreads();

        const uint32_t total_out = cnt * 64u;
        for (uint32_t idx = tid; idx < total_out; idx += 256u) {
            const uint32_t t   = idx >> 6u;
            const uint32_t col = idx & 63u;
            if (n0 + col < FF) {
                Act[static_cast<std::size_t>(s_pairs[t]) * FF + n0 + col] = smem.sOut[t][col];
            }
        }
        __syncthreads();
    }
#else
    (void)X; (void)ExpOff; (void)SortedPair; (void)GateExps; (void)UpExps; (void)Act;
    (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes; (void)gelu;
#endif
}

__global__ void __launch_bounds__(256)
k_moe_grouped_nvfp4_f16_tc_down(const float* __restrict__ Act,
                                const uint32_t* __restrict__ ExpOff,
                                const int32_t* __restrict__ SortedPair,
                                const float* __restrict__ TopWeights,
                                const uint8_t* __restrict__ DownExps,
                                float* __restrict__ Out,
                                uint32_t H, uint32_t FF, uint32_t top_k,
                                std::size_t row_bytes, std::size_t exp_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t eid   = blockIdx.y;
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg >= p_end) return;

    const uint32_t n0 = blockIdx.x * 64u;
    if (n0 >= H) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t wx    = warp & 3u;
    const uint32_t wy    = warp >> 2u;
    const uint32_t nbase = wx * 16u;
    const uint32_t mbase = wy * 16u;
    const uint32_t grp   = lane >> 2u;
    const uint32_t tig   = lane & 3u;

    const uint32_t r_sub = tid >> 3u;
    const uint32_t u_sub = tid & 7u;
    const uint32_t sb    = u_sub >> 1u;
    const uint32_t g0_l  = lane & ~7u;
    const uint32_t nb64  = FF >> 6u;

    const std::size_t e_off = static_cast<std::size_t>(eid) * exp_bytes;
    const uint32_t gn_ld0 = n0 + r_sub;
    const uint32_t gn_ld1 = n0 + 32u + r_sub;
    const uint8_t* d_row0 = (gn_ld0 < H) ? (DownExps + e_off + static_cast<std::size_t>(gn_ld0) * row_bytes) : nullptr;
    const uint8_t* d_row1 = (gn_ld1 < H) ? (DownExps + e_off + static_cast<std::size_t>(gn_ld1) * row_bytes) : nullptr;

    const uint32_t ldm_a_row = lane & 15u;
    const uint32_t ldm_a_col = (lane >> 4u) << 3u;
    const uint32_t ldm_b_row = ((lane >> 4u) << 3u) + (lane & 7u);
    const uint32_t ldm_b_col = ((lane >> 3u) & 1u) << 3u;

    union alignas(16) SmemNvfp4TcDn {
        struct {
            __half sA[64][72];
            __half sB[64][72];
        } ab;
        float sOut[64][65];
    };
    __shared__ SmemNvfp4TcDn smem;
    __shared__ int32_t  s_pairs[64];
    __shared__ uint32_t s_tokm[64];
    __shared__ float    s_tw[64];

    for (uint32_t pb = p_beg; pb < p_end; pb += 64u) {
        const uint32_t cnt = (p_end - pb < 64u) ? (p_end - pb) : 64u;
        const uint32_t m_lim = (cnt > mbase) ? ((cnt - mbase + 31u) >> 5u) : 0u;
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_pairs[tid] = pr;
            s_tokm[tid]  = static_cast<uint32_t>(pr) / top_k;
            s_tw[tid]    = TopWeights[pr];
        }
        __syncthreads();

        float acc[2][2][4] = {{{0.f}}};

        for (uint32_t blk = 0u; blk < nb64; ++blk) {
            const uint32_t k_off = blk << 6u;
            const uint32_t n_apass = (cnt + 31u) >> 5u;
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                if (p < n_apass) {
                    const uint32_t ar = p * 32u + r_sub;
                    __half2* dst_h2 = reinterpret_cast<__half2*>(&smem.ab.sA[ar][u_sub << 3u]);
                    if (ar < cnt) {
                        const float4* ap = reinterpret_cast<const float4*>(
                            Act + static_cast<std::size_t>(s_pairs[ar]) * FF + k_off + (u_sub << 3u));
                        const float4 v0 = ap[0], v1 = ap[1];
                        dst_h2[0] = __floats2half2_rn(v0.x, v0.y);
                        dst_h2[1] = __floats2half2_rn(v0.z, v0.w);
                        dst_h2[2] = __floats2half2_rn(v1.x, v1.y);
                        dst_h2[3] = __floats2half2_rn(v1.z, v1.w);
                    } else {
                        const __half2 z = __floats2half2_rn(0.f, 0.f);
                        dst_h2[0] = z; dst_h2[1] = z; dst_h2[2] = z; dst_h2[3] = z;
                    }
                }
            }

            auto load_dn_pass = [&](uint32_t r_base, const uint8_t* dr) {
                uint32_t dd_u = 0u, spd_u = 0u, pkd = 0u;
                if (dr) {
                    const uint32_t* d32 = reinterpret_cast<const uint32_t*>(dr + static_cast<std::size_t>(blk) * 40u);
                    if (u_sub == 0u) { dd_u = d32[0]; spd_u = d32[1]; }
                    pkd = d32[2u + u_sub];
                }
                const float dd = __uint_as_float(__shfl_sync(0xFFFFFFFFu, dd_u, static_cast<int>(g0_l)));
                const uint32_t spd = __shfl_sync(0xFFFFFFFFu, spd_u, static_cast<int>(g0_l));
                const __half2 hscd = __float2half2_rn(dr ? (dd * si_nvfp4_e4m3_pos_f32((spd >> (sb * 8u)) & 0xFFu)) : 0.f);
                __half2 b0, b1, b2, b3;
                moe_nvfp4_unpack8_to_h2x4(pkd, hscd, b0, b1, b2, b3);
                __half2* bd = reinterpret_cast<__half2*>(&smem.ab.sB[r_base + r_sub][u_sub << 3u]);
                bd[0] = b0; bd[1] = b1; bd[2] = b2; bd[3] = b3;
            };
            load_dn_pass(0u,  d_row0);
            load_dn_pass(32u, d_row1);
            __syncthreads();

            if (m_lim > 0u) {
                #pragma unroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    const uint32_t k0 = kb << 4u;
                    uint32_t b00, b01, b10, b11;
                    gdn_ldm_x4(b00, b01, b10, b11, &smem.ab.sB[nbase + ldm_b_row][k0 + ldm_b_col]);
                    #pragma unroll
                    for (uint32_t mt = 0u; mt < 2u; ++mt) {
                        if (mt < m_lim) {
                            uint32_t a0, a1, a2, a3;
                            gdn_ldm_x4(a0, a1, a2, a3, &smem.ab.sA[mbase + mt * 32u + ldm_a_row][k0 + ldm_a_col]);
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                : "+f"(acc[mt][0][0]), "+f"(acc[mt][0][1]), "+f"(acc[mt][0][2]), "+f"(acc[mt][0][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                : "+f"(acc[mt][1][0]), "+f"(acc[mt][1][1]), "+f"(acc[mt][1][2]), "+f"(acc[mt][1][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
                        }
                    }
                }
            }
            __syncthreads();
        }

        for (uint32_t mt = 0u; mt < m_lim; ++mt) {
            const uint32_t r0 = mbase + mt * 32u + grp;
            const uint32_t r1 = r0 + 8u;
            const float w0 = (r0 < cnt) ? s_tw[r0] : 0.f;
            const float w1 = (r1 < cnt) ? s_tw[r1] : 0.f;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                const uint32_t c0 = nbase + nt * 8u + tig * 2u;
                smem.sOut[r0][c0 + 0u] = acc[mt][nt][0] * w0;
                smem.sOut[r0][c0 + 1u] = acc[mt][nt][1] * w0;
                smem.sOut[r1][c0 + 0u] = acc[mt][nt][2] * w1;
                smem.sOut[r1][c0 + 1u] = acc[mt][nt][3] * w1;
            }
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
    (void)Act; (void)ExpOff; (void)SortedPair; (void)TopWeights; (void)DownExps; (void)Out;
    (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes;
#endif
}
#endif // defined(__CUDACC__)

__global__ void __launch_bounds__(128)
k_moe_grouped_gate_up_act_nvfp4(const float* __restrict__ X,
                                const uint32_t* __restrict__ ExpOff,
                                const int32_t* __restrict__ SortedPair,
                                const uint8_t* __restrict__ GateExps,
                                const uint8_t* __restrict__ UpExps,
                                float* __restrict__ Act,
                                uint32_t H, uint32_t FF, uint32_t top_k,
                                std::size_t row_bytes, std::size_t exp_bytes, uint32_t gelu,
                                const int32_t* __restrict__ SlotMap = nullptr,
                                const int32_t* __restrict__ ActiveExps = nullptr,
                                const uint8_t* __restrict__ HostGateExps = nullptr,
                                const uint8_t* __restrict__ HostUpExps = nullptr) {
    const int32_t raw_e = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_e < 0) return;
    const uint32_t e = static_cast<uint32_t>(raw_e);
    const uint32_t beg = ExpOff[e];
    const uint32_t end = ExpOff[e + 1u];
    if (beg >= end) return;

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    if (n >= FF) return;

    const uint8_t* g_base = GateExps;
    const uint8_t* u_base = UpExps;
    int32_t slot = static_cast<int32_t>(e);
    if (SlotMap != nullptr) {
        slot = SlotMap[e];
        if (slot < 0) {
            if (!HostGateExps || !HostUpExps) return;
            g_base = HostGateExps;
            u_base = HostUpExps;
            slot = static_cast<int32_t>(e);
        }
    }
    const auto* Bg2 = reinterpret_cast<const uint2*>(g_base + static_cast<std::size_t>(slot) * exp_bytes + static_cast<std::size_t>(n) * row_bytes);
    const auto* Bu2 = reinterpret_cast<const uint2*>(u_base + static_cast<std::size_t>(slot) * exp_bytes + static_cast<std::size_t>(n) * row_bytes);
    const uint32_t nb64 = H >> 6u;
    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;

    // Process 4 tokens per pass -> 4x weight reuse per expert!
    for (uint32_t p = beg; p < end; p += 4u) {
        const uint32_t cnt = (end - p < 4u) ? (end - p) : 4u;
        int32_t pairs[4];
        const float4* Xp[4];
        for (uint32_t i = 0u; i < cnt; ++i) {
            pairs[i] = SortedPair[p + i];
            const uint32_t tok = static_cast<uint32_t>(pairs[i]) / top_k;
            Xp[i] = reinterpret_cast<const float4*>(X + static_cast<std::size_t>(tok) * H);
        }
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
            const uint32_t b = blk * 5u;
            const uint2 hg = (sb == 0u) ? Bg2[b] : make_uint2(0u, 0u);
            const uint2 hu = (sb == 0u) ? Bu2[b] : make_uint2(0u, 0u);
            const uint2 wg = Bg2[b + 1u + sb];
            const uint2 wu = Bu2[b + 1u + sb];
            const float dg = __uint_as_float(si_shfl32_u32(hg.x, static_cast<int>(grp0)));
            const uint32_t spg = si_shfl32_u32(hg.y, static_cast<int>(grp0));
            const float scg = dg * si_nvfp4_e4m3_pos_f32((spg >> (sb * 8u)) & 0xFFu);
            const float du = __uint_as_float(si_shfl32_u32(hu.x, static_cast<int>(grp0)));
            const uint32_t spu = si_shfl32_u32(hu.y, static_cast<int>(grp0));
            const float scu = du * si_nvfp4_e4m3_pos_f32((spu >> (sb * 8u)) & 0xFFu);
            const uint32_t ab = (blk << 4u) + (sb << 2u);
            {
                const float4 x0 = Xp[0][ab], x1 = Xp[0][ab+1u], x2 = Xp[0][ab+2u], x3 = Xp[0][ab+3u];
                ag0 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wg.x) + si_nvfp4_dot8_f4_fast(x2, x3, wg.y), scg, ag0);
                au0 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wu.x) + si_nvfp4_dot8_f4_fast(x2, x3, wu.y), scu, au0);
            }
            if (cnt > 1u) {
                const float4 x0 = Xp[1][ab], x1 = Xp[1][ab+1u], x2 = Xp[1][ab+2u], x3 = Xp[1][ab+3u];
                ag1 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wg.x) + si_nvfp4_dot8_f4_fast(x2, x3, wg.y), scg, ag1);
                au1 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wu.x) + si_nvfp4_dot8_f4_fast(x2, x3, wu.y), scu, au1);
            }
            if (cnt > 2u) {
                const float4 x0 = Xp[2][ab], x1 = Xp[2][ab+1u], x2 = Xp[2][ab+2u], x3 = Xp[2][ab+3u];
                ag2 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wg.x) + si_nvfp4_dot8_f4_fast(x2, x3, wg.y), scg, ag2);
                au2 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wu.x) + si_nvfp4_dot8_f4_fast(x2, x3, wu.y), scu, au2);
            }
            if (cnt > 3u) {
                const float4 x0 = Xp[3][ab], x1 = Xp[3][ab+1u], x2 = Xp[3][ab+2u], x3 = Xp[3][ab+3u];
                ag3 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wg.x) + si_nvfp4_dot8_f4_fast(x2, x3, wg.y), scg, ag3);
                au3 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wu.x) + si_nvfp4_dot8_f4_fast(x2, x3, wu.y), scu, au3);
            }
        }
        const float gs[4] = { subwarp32_sum(ag0), cnt > 1u ? subwarp32_sum(ag1) : 0.0f,
                              cnt > 2u ? subwarp32_sum(ag2) : 0.0f, cnt > 3u ? subwarp32_sum(ag3) : 0.0f };
        const float us[4] = { subwarp32_sum(au0), cnt > 1u ? subwarp32_sum(au1) : 0.0f,
                              cnt > 2u ? subwarp32_sum(au2) : 0.0f, cnt > 3u ? subwarp32_sum(au3) : 0.0f };
        if (lane == 0u) {
            for (uint32_t i = 0u; i < cnt; ++i) {
                const float g = gs[i];
                const float act_g = gelu
                    ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                    : (g / (1.0f + expf(-g)));
                Act[static_cast<std::size_t>(pairs[i]) * FF + n] = act_g * us[i];
            }
        }
    }
}

__global__ void __launch_bounds__(128)
k_moe_grouped_down_scatter_nvfp4(const float* __restrict__ Act,
                                 const uint32_t* __restrict__ ExpOff,
                                 const int32_t* __restrict__ SortedPair,
                                 const float* __restrict__ TopWeights,
                                 const uint8_t* __restrict__ DownExps,
                                 float* __restrict__ Out,
                                 uint32_t H, uint32_t FF, uint32_t top_k,
                                 std::size_t row_bytes, std::size_t exp_bytes,
                                 const int32_t* __restrict__ SlotMap = nullptr,
                                 const int32_t* __restrict__ ActiveExps = nullptr,
                                 const uint8_t* __restrict__ HostDownExps = nullptr) {
    const int32_t raw_e = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_e < 0) return;
    const uint32_t e = static_cast<uint32_t>(raw_e);
    const uint32_t beg = ExpOff[e];
    const uint32_t end = ExpOff[e + 1u];
    if (beg >= end) return;

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    if (n >= H) return;

    const uint8_t* d_base = DownExps;
    int32_t slot = static_cast<int32_t>(e);
    if (SlotMap != nullptr) {
        slot = SlotMap[e];
        if (slot < 0) {
            if (!HostDownExps) return;
            d_base = HostDownExps;
            slot = static_cast<int32_t>(e);
        }
    }
    const auto* Bd2 = reinterpret_cast<const uint2*>(d_base + static_cast<std::size_t>(slot) * exp_bytes + static_cast<std::size_t>(n) * row_bytes);
    const uint32_t nb64 = FF >> 6u;
    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;

    for (uint32_t p = beg; p < end; p += 4u) {
        const uint32_t cnt = (end - p < 4u) ? (end - p) : 4u;
        int32_t pairs[4];
        const float4* Ap[4];
        for (uint32_t i = 0u; i < cnt; ++i) {
            pairs[i] = SortedPair[p + i];
            Ap[i] = reinterpret_cast<const float4*>(Act + static_cast<std::size_t>(pairs[i]) * FF);
        }
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
            const uint32_t b = blk * 5u;
            const uint2 hd = (sb == 0u) ? Bd2[b] : make_uint2(0u, 0u);
            const uint2 wd = Bd2[b + 1u + sb];
            const float dd = __uint_as_float(si_shfl32_u32(hd.x, static_cast<int>(grp0)));
            const uint32_t spd = si_shfl32_u32(hd.y, static_cast<int>(grp0));
            const float scd = dd * si_nvfp4_e4m3_pos_f32((spd >> (sb * 8u)) & 0xFFu);
            const uint32_t ab = (blk << 4u) + (sb << 2u);
            {
                const float4 x0 = Ap[0][ab], x1 = Ap[0][ab+1u], x2 = Ap[0][ab+2u], x3 = Ap[0][ab+3u];
                a0 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wd.x) + si_nvfp4_dot8_f4_fast(x2, x3, wd.y), scd, a0);
            }
            if (cnt > 1u) {
                const float4 x0 = Ap[1][ab], x1 = Ap[1][ab+1u], x2 = Ap[1][ab+2u], x3 = Ap[1][ab+3u];
                a1 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wd.x) + si_nvfp4_dot8_f4_fast(x2, x3, wd.y), scd, a1);
            }
            if (cnt > 2u) {
                const float4 x0 = Ap[2][ab], x1 = Ap[2][ab+1u], x2 = Ap[2][ab+2u], x3 = Ap[2][ab+3u];
                a2 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wd.x) + si_nvfp4_dot8_f4_fast(x2, x3, wd.y), scd, a2);
            }
            if (cnt > 3u) {
                const float4 x0 = Ap[3][ab], x1 = Ap[3][ab+1u], x2 = Ap[3][ab+2u], x3 = Ap[3][ab+3u];
                a3 = fmaf(si_nvfp4_dot8_f4_fast(x0, x1, wd.x) + si_nvfp4_dot8_f4_fast(x2, x3, wd.y), scd, a3);
            }
        }
        const float ds[4] = { subwarp32_sum(a0), cnt > 1u ? subwarp32_sum(a1) : 0.0f,
                              cnt > 2u ? subwarp32_sum(a2) : 0.0f, cnt > 3u ? subwarp32_sum(a3) : 0.0f };
        if (lane == 0u) {
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t tok = static_cast<uint32_t>(pairs[i]) / top_k;
                const float ew = TopWeights[pairs[i]];
                atomicAdd(&Out[static_cast<std::size_t>(tok) * H + n], ew * ds[i]);
            }
        }
    }
}


#if defined(__HIPCC__)
// =========================================================================
// RDNA3 High-Speed NVFP4 MoE Kernels (Decode 2-row fdot2 + Grouped 8-tok fdot2 + Grouped WMMA!)
// - Decode (M=1..3): 2 rows/warp + v_perm_b32 + v_dot2_f32_f16 + FP16 ActHalf (2x ILP, 2x less Act BW!)
// - Medium Prefill (M=4..31): 8-token/pass unpack-once v_dot2_f32_f16 + FP16 X/ActHalf (8x fewer unpacks!)
// - Large Prefill (M>=32): Hardware WMMA 16x16x16 dynamic BM=32(2x16) x BN=64 x BK=64 (1.0x weight reads!)
// =========================================================================
__global__ void __launch_bounds__(128)
k_moe_gate_up_act_nvfp4_rdna3_2r(const float* __restrict__ X,
                                 const int32_t* __restrict__ TopIds,
                                 const uint8_t* __restrict__ GateExps,
                                 const uint8_t* __restrict__ UpExps,
                                 __fp16* __restrict__ ActHalf,
                                 uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                                 std::size_t row_bytes, std::size_t exp_bytes, uint32_t gelu,
                                 const int32_t* __restrict__ SlotMap = nullptr,
                                 const uint8_t* __restrict__ HostGateExps = nullptr,
                                 const uint8_t* __restrict__ HostUpExps = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0 = (blockIdx.x * 4u + warp) * 2u;
    const uint32_t k  = blockIdx.y;
    const uint32_t m  = blockIdx.z;
    if (n0 >= FF || k >= top_k || m >= M) return;
    const bool has1 = (n0 + 1u < FF);

    const std::size_t out_row = (static_cast<std::size_t>(m) * top_k + k) * FF;
    const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
    if (eid < 0) {
        if (lane == 0u) {
            ActHalf[out_row + n0] = static_cast<__fp16>(0.0f);
            if (has1) ActHalf[out_row + n0 + 1u] = static_cast<__fp16>(0.0f);
        }
        return;
    }
    const uint8_t* g_base = GateExps;
    const uint8_t* u_base = UpExps;
    int32_t slot = eid;
    if (SlotMap != nullptr) {
        slot = SlotMap[eid];
        if (slot < 0) {
            if (!HostGateExps || !HostUpExps) {
                if (lane == 0u) {
                    ActHalf[out_row + n0] = static_cast<__fp16>(0.0f);
                    if (has1) ActHalf[out_row + n0 + 1u] = static_cast<__fp16>(0.0f);
                }
                return;
            }
            g_base = HostGateExps;
            u_base = HostUpExps;
            slot = eid;
        }
    }

    const std::size_t eo = static_cast<std::size_t>(slot) * exp_bytes;
    const auto* Bg0 = reinterpret_cast<const uint2*>(g_base + eo + static_cast<std::size_t>(n0) * row_bytes);
    const auto* Bu0 = reinterpret_cast<const uint2*>(u_base + eo + static_cast<std::size_t>(n0) * row_bytes);
    const auto* Bg1 = has1 ? reinterpret_cast<const uint2*>(g_base + eo + static_cast<std::size_t>(n0 + 1u) * row_bytes) : Bg0;
    const auto* Bu1 = has1 ? reinterpret_cast<const uint2*>(u_base + eo + static_cast<std::size_t>(n0 + 1u) * row_bytes) : Bu0;
    const auto* X4  = reinterpret_cast<const float4*>(X + static_cast<std::size_t>(m) * H);

    const uint32_t nb64 = H >> 6u;
    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    auto u2h = [](uint32_t u) -> v2hf { union { uint32_t i; v2hf h; } c; c.i = u; return c.h; };
    auto fdot8 = [&](uint2 w, v2hf hx0, v2hf hx1, v2hf hx2, v2hf hx3,
                     v2hf hx4, v2hf hx5, v2hf hx6, v2hf hx7) -> float {
        uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
        si_nvfp4_w8_to_h2u32x4(w.x, p0, p1, p2, p3);
        si_nvfp4_w8_to_h2u32x4(w.y, p4, p5, p6, p7);
        float s = __builtin_amdgcn_fdot2(hx0, u2h(p0), 0.0f, false);
        s = __builtin_amdgcn_fdot2(hx1, u2h(p1), s, false);
        s = __builtin_amdgcn_fdot2(hx2, u2h(p2), s, false);
        s = __builtin_amdgcn_fdot2(hx3, u2h(p3), s, false);
        s = __builtin_amdgcn_fdot2(hx4, u2h(p4), s, false);
        s = __builtin_amdgcn_fdot2(hx5, u2h(p5), s, false);
        s = __builtin_amdgcn_fdot2(hx6, u2h(p6), s, false);
        return __builtin_amdgcn_fdot2(hx7, u2h(p7), s, false);
    };

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
        const uint32_t b = blk * 5u;
        const uint2 hg0 = (sb == 0u) ? Bg0[b] : make_uint2(0u, 0u);
        const uint2 hu0 = (sb == 0u) ? Bu0[b] : make_uint2(0u, 0u);
        const uint2 wg0 = Bg0[b + 1u + sb];
        const uint2 wu0 = Bu0[b + 1u + sb];
        const uint2 hg1 = (has1 && sb == 0u) ? Bg1[b] : make_uint2(0u, 0u);
        const uint2 hu1 = (has1 && sb == 0u) ? Bu1[b] : make_uint2(0u, 0u);
        const uint2 wg1 = has1 ? Bg1[b + 1u + sb] : make_uint2(0u, 0u);
        const uint2 wu1 = has1 ? Bu1[b + 1u + sb] : make_uint2(0u, 0u);

        const uint32_t ab = (blk << 4u) + (sb << 2u);
        const float4 x0 = X4[ab + 0u], x1 = X4[ab + 1u], x2 = X4[ab + 2u], x3 = X4[ab + 3u];
        const v2hf hx0 = {static_cast<__fp16>(x0.x), static_cast<__fp16>(x0.y)};
        const v2hf hx1 = {static_cast<__fp16>(x0.z), static_cast<__fp16>(x0.w)};
        const v2hf hx2 = {static_cast<__fp16>(x1.x), static_cast<__fp16>(x1.y)};
        const v2hf hx3 = {static_cast<__fp16>(x1.z), static_cast<__fp16>(x1.w)};
        const v2hf hx4 = {static_cast<__fp16>(x2.x), static_cast<__fp16>(x2.y)};
        const v2hf hx5 = {static_cast<__fp16>(x2.z), static_cast<__fp16>(x2.w)};
        const v2hf hx6 = {static_cast<__fp16>(x3.x), static_cast<__fp16>(x3.y)};
        const v2hf hx7 = {static_cast<__fp16>(x3.z), static_cast<__fp16>(x3.w)};

        const float scg0 = __uint_as_float(si_shfl32_u32(hg0.x, static_cast<int>(grp0)))
                         * si_nvfp4_e4m3_pos_f32((si_shfl32_u32(hg0.y, static_cast<int>(grp0)) >> (sb * 8u)) & 0xFFu);
        const float scu0 = __uint_as_float(si_shfl32_u32(hu0.x, static_cast<int>(grp0)))
                         * si_nvfp4_e4m3_pos_f32((si_shfl32_u32(hu0.y, static_cast<int>(grp0)) >> (sb * 8u)) & 0xFFu);
        ag0 = fmaf(fdot8(wg0, hx0, hx1, hx2, hx3, hx4, hx5, hx6, hx7), scg0, ag0);
        au0 = fmaf(fdot8(wu0, hx0, hx1, hx2, hx3, hx4, hx5, hx6, hx7), scu0, au0);

        if (has1) {
            const float scg1 = __uint_as_float(si_shfl32_u32(hg1.x, static_cast<int>(grp0)))
                             * si_nvfp4_e4m3_pos_f32((si_shfl32_u32(hg1.y, static_cast<int>(grp0)) >> (sb * 8u)) & 0xFFu);
            const float scu1 = __uint_as_float(si_shfl32_u32(hu1.x, static_cast<int>(grp0)))
                             * si_nvfp4_e4m3_pos_f32((si_shfl32_u32(hu1.y, static_cast<int>(grp0)) >> (sb * 8u)) & 0xFFu);
            ag1 = fmaf(fdot8(wg1, hx0, hx1, hx2, hx3, hx4, hx5, hx6, hx7), scg1, ag1);
            au1 = fmaf(fdot8(wu1, hx0, hx1, hx2, hx3, hx4, hx5, hx6, hx7), scu1, au1);
        }
    }
    const float g0 = subwarp32_sum(ag0), u0 = subwarp32_sum(au0);
    const float g1 = has1 ? subwarp32_sum(ag1) : 0.0f;
    const float u1 = has1 ? subwarp32_sum(au1) : 0.0f;
    if (lane == 0u) {
        auto act_fn = [&](float g, float u) -> __fp16 {
            const float ag = gelu
                ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                : (g / (1.0f + expf(-g)));
            return static_cast<__fp16>(fminf(fmaxf(ag * u, -65504.0f), 65504.0f));
        };
        ActHalf[out_row + n0] = act_fn(g0, u0);
        if (has1) ActHalf[out_row + n0 + 1u] = act_fn(g1, u1);
    }
#else
    (void)X; (void)TopIds; (void)GateExps; (void)UpExps; (void)ActHalf;
    (void)M; (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes;
    (void)gelu; (void)SlotMap; (void)HostGateExps; (void)HostUpExps;
#endif
}

__global__ void __launch_bounds__(128)
k_moe_down_reduce_nvfp4_rdna3_2r(const __fp16* __restrict__ ActHalf,
                                 const int32_t* __restrict__ TopIds,
                                 const float* __restrict__ TopWeights,
                                 const uint8_t* __restrict__ DownExps,
                                 float* __restrict__ Out,
                                 uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                                 std::size_t row_bytes, std::size_t exp_bytes,
                                 const int32_t* __restrict__ SlotMap = nullptr,
                                 const uint8_t* __restrict__ HostDownExps = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0 = (blockIdx.x * 4u + warp) * 2u;
    const uint32_t m  = blockIdx.y;
    if (n0 >= H || m >= M) return;
    const bool has1 = (n0 + 1u < H);

    const uint32_t nb64 = FF >> 6u;
    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    auto u2h = [](uint32_t u) -> v2hf { union { uint32_t i; v2hf h; } c; c.i = u; return c.h; };

    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
        if (eid < 0) continue;
        const uint8_t* base = DownExps;
        int32_t slot = eid;
        if (SlotMap != nullptr) {
            slot = SlotMap[eid];
            if (slot < 0) {
                if (!HostDownExps) continue;
                base = HostDownExps;
                slot = eid;
            }
        }
        const float ew = TopWeights[static_cast<std::size_t>(m) * top_k + k];
        const std::size_t eo = static_cast<std::size_t>(slot) * exp_bytes;
        const auto* B0 = reinterpret_cast<const uint2*>(base + eo + static_cast<std::size_t>(n0) * row_bytes);
        const auto* B1 = has1 ? reinterpret_cast<const uint2*>(base + eo + static_cast<std::size_t>(n0 + 1u) * row_bytes) : B0;
        const auto* A8 = reinterpret_cast<const uint4*>(ActHalf + (static_cast<std::size_t>(m) * top_k + k) * FF);

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
            const uint32_t b = blk * 5u;
            const uint2 h0 = (sb == 0u) ? B0[b] : make_uint2(0u, 0u);
            const uint2 w0 = B0[b + 1u + sb];
            const uint2 h1 = (has1 && sb == 0u) ? B1[b] : make_uint2(0u, 0u);
            const uint2 w1 = has1 ? B1[b + 1u + sb] : make_uint2(0u, 0u);
            const uint32_t ab = (blk << 3u) + (sb << 1u);
            const uint4 xv0 = A8[ab + 0u];
            const uint4 xv1 = A8[ab + 1u];
            const v2hf hx0 = u2h(xv0.x), hx1 = u2h(xv0.y), hx2 = u2h(xv0.z), hx3 = u2h(xv0.w);
            const v2hf hx4 = u2h(xv1.x), hx5 = u2h(xv1.y), hx6 = u2h(xv1.z), hx7 = u2h(xv1.w);

            uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
            si_nvfp4_w8_to_h2u32x4(w0.x, p0, p1, p2, p3);
            si_nvfp4_w8_to_h2u32x4(w0.y, p4, p5, p6, p7);
            float s0 = __builtin_amdgcn_fdot2(hx0, u2h(p0), 0.0f, false);
            s0 = __builtin_amdgcn_fdot2(hx1, u2h(p1), s0, false);
            s0 = __builtin_amdgcn_fdot2(hx2, u2h(p2), s0, false);
            s0 = __builtin_amdgcn_fdot2(hx3, u2h(p3), s0, false);
            s0 = __builtin_amdgcn_fdot2(hx4, u2h(p4), s0, false);
            s0 = __builtin_amdgcn_fdot2(hx5, u2h(p5), s0, false);
            s0 = __builtin_amdgcn_fdot2(hx6, u2h(p6), s0, false);
            s0 = __builtin_amdgcn_fdot2(hx7, u2h(p7), s0, false);
            const float sc0 = __uint_as_float(si_shfl32_u32(h0.x, static_cast<int>(grp0)))
                            * si_nvfp4_e4m3_pos_f32((si_shfl32_u32(h0.y, static_cast<int>(grp0)) >> (sb * 8u)) & 0xFFu);
            acc0 = fmaf(s0, sc0, acc0);

            if (has1) {
                si_nvfp4_w8_to_h2u32x4(w1.x, p0, p1, p2, p3);
                si_nvfp4_w8_to_h2u32x4(w1.y, p4, p5, p6, p7);
                float s1 = __builtin_amdgcn_fdot2(hx0, u2h(p0), 0.0f, false);
                s1 = __builtin_amdgcn_fdot2(hx1, u2h(p1), s1, false);
                s1 = __builtin_amdgcn_fdot2(hx2, u2h(p2), s1, false);
                s1 = __builtin_amdgcn_fdot2(hx3, u2h(p3), s1, false);
                s1 = __builtin_amdgcn_fdot2(hx4, u2h(p4), s1, false);
                s1 = __builtin_amdgcn_fdot2(hx5, u2h(p5), s1, false);
                s1 = __builtin_amdgcn_fdot2(hx6, u2h(p6), s1, false);
                s1 = __builtin_amdgcn_fdot2(hx7, u2h(p7), s1, false);
                const float sc1 = __uint_as_float(si_shfl32_u32(h1.x, static_cast<int>(grp0)))
                                * si_nvfp4_e4m3_pos_f32((si_shfl32_u32(h1.y, static_cast<int>(grp0)) >> (sb * 8u)) & 0xFFu);
                acc1 = fmaf(s1, sc1, acc1);
            }
        }
        tot0 = fmaf(ew, subwarp32_sum(acc0), tot0);
        if (has1) tot1 = fmaf(ew, subwarp32_sum(acc1), tot1);
    }
    if (lane == 0u) {
        Out[static_cast<std::size_t>(m) * H + n0] = tot0;
        if (has1) Out[static_cast<std::size_t>(m) * H + n0 + 1u] = tot1;
    }
#else
    (void)ActHalf; (void)TopIds; (void)TopWeights; (void)DownExps; (void)Out;
    (void)M; (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes;
    (void)SlotMap; (void)HostDownExps;
#endif
}

// =========================================================================
// RDNA3 Coalesced 128-bit DType::NVFP4_SPLIT Stacked MoE Kernels (1-GPU & TP=2 FF-split!)
// Per-expert layout (any 32-aligned K, including TP=2 FF=352!):
//   [nibbles: rows*(K/2) B (16B aligned/row)] [scales: rows*(K/16) B (2B/32 elems)] [pad to 16B] [float d (16B)]
// Saves 10% VRAM & bandwidth vs BlockNVFP4, achieves 100% coalesced uint4 loads, and enables 50/50 TP=2 FF-split!
// =========================================================================
__device__ __host__ __forceinline__ std::size_t nvfp4_split_moe_d_off(uint32_t rows, uint32_t cols) {
    const std::size_t nib_b = static_cast<std::size_t>(rows) * (static_cast<std::size_t>(cols) >> 1u);
    const std::size_t sc_b  = static_cast<std::size_t>(rows) * (static_cast<std::size_t>(cols) >> 4u);
    return (nib_b + sc_b + 15u) & ~static_cast<std::size_t>(15u);
}
__device__ __host__ __forceinline__ std::size_t nvfp4_split_moe_exp_bytes(uint32_t rows, uint32_t cols) {
    return nvfp4_split_moe_d_off(rows, cols) + 16u;
}

__global__ void __launch_bounds__(128)
k_moe_gate_up_act_nvfp4_split_rdna3(const uint4* __restrict__ X_f16,
                                    const int32_t* __restrict__ TopIds,
                                    const uint8_t* __restrict__ GateExps,
                                    const uint8_t* __restrict__ UpExps,
                                    __fp16* __restrict__ ActHalf,
                                    uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                                    uint32_t gelu) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t k = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (n >= FF || k >= top_k || m >= M) return;

    const std::size_t out_row = (static_cast<std::size_t>(m) * top_k + k) * FF;
    const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
    if (eid < 0) {
        if (lane == 0u) ActHalf[out_row + n] = static_cast<__fp16>(0.0f);
        return;
    }

    const std::size_t nib_eb = static_cast<std::size_t>(FF) * (H >> 1u);
    const std::size_t d_off  = nvfp4_split_moe_d_off(FF, H);
    const std::size_t eb     = d_off + 16u;
    const uint8_t* ge = GateExps + static_cast<std::size_t>(eid) * eb;
    const uint8_t* ue = UpExps   + static_cast<std::size_t>(eid) * eb;
    const float dg = *reinterpret_cast<const float*>(ge + d_off);
    const float du = *reinterpret_cast<const float*>(ue + d_off);

    const uint32_t n_u32 = H >> 5u;
    const auto* Bg_nib = reinterpret_cast<const uint4*>(ge + static_cast<std::size_t>(n) * (H >> 1u));
    const auto* Bu_nib = reinterpret_cast<const uint4*>(ue + static_cast<std::size_t>(n) * (H >> 1u));
    const auto* Bg_sc  = reinterpret_cast<const uint16_t*>(ge + nib_eb + static_cast<std::size_t>(n) * (H >> 4u));
    const auto* Bu_sc  = reinterpret_cast<const uint16_t*>(ue + nib_eb + static_cast<std::size_t>(n) * (H >> 4u));
    const uint4* Xm    = X_f16 + static_cast<std::size_t>(m) * (H >> 3u);

    auto u2h = [](uint32_t u) -> v2hf { union { uint32_t i; v2hf h; } c; c.i = u; return c.h; };
    auto fdot16 = [&](uint32_t wx, uint32_t wy, uint4 xv0, uint4 xv1) -> float {
        uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
        si_nvfp4_w8_to_h2u32x4(wx, p0, p1, p2, p3);
        si_nvfp4_w8_to_h2u32x4(wy, p4, p5, p6, p7);
        float s = __builtin_amdgcn_fdot2(u2h(xv0.x), u2h(p0), 0.0f, false);
        s = __builtin_amdgcn_fdot2(u2h(xv0.y), u2h(p1), s, false);
        s = __builtin_amdgcn_fdot2(u2h(xv0.z), u2h(p2), s, false);
        s = __builtin_amdgcn_fdot2(u2h(xv0.w), u2h(p3), s, false);
        s = __builtin_amdgcn_fdot2(u2h(xv1.x), u2h(p4), s, false);
        s = __builtin_amdgcn_fdot2(u2h(xv1.y), u2h(p5), s, false);
        s = __builtin_amdgcn_fdot2(u2h(xv1.z), u2h(p6), s, false);
        return __builtin_amdgcn_fdot2(u2h(xv1.w), u2h(p7), s, false);
    };

    float ag = 0.0f, au = 0.0f;
    for (uint32_t u = lane; u < n_u32; u += 32u) {
        const uint4 wg = Bg_nib[u];
        const uint4 wu = Bu_nib[u];
        const uint16_t sg = Bg_sc[u];
        const uint16_t su = Bu_sc[u];
        const uint4 x0 = Xm[(u << 2u) + 0u];
        const uint4 x1 = Xm[(u << 2u) + 1u];
        const uint4 x2 = Xm[(u << 2u) + 2u];
        const uint4 x3 = Xm[(u << 2u) + 3u];
        ag = fmaf(fdot16(wg.x, wg.y, x0, x1), si_nvfp4_e4m3_pos_f32(sg & 0xFFu), ag);
        ag = fmaf(fdot16(wg.z, wg.w, x2, x3), si_nvfp4_e4m3_pos_f32(sg >> 8u),   ag);
        au = fmaf(fdot16(wu.x, wu.y, x0, x1), si_nvfp4_e4m3_pos_f32(su & 0xFFu), au);
        au = fmaf(fdot16(wu.z, wu.w, x2, x3), si_nvfp4_e4m3_pos_f32(su >> 8u),   au);
    }
    const float g = subwarp32_sum(ag) * dg;
    const float u = subwarp32_sum(au) * du;
    if (lane == 0u) {
        const float act_g = gelu
            ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
            : (g / (1.0f + expf(-g)));
        ActHalf[out_row + n] = static_cast<__fp16>(fminf(fmaxf(act_g * u, -65504.0f), 65504.0f));
    }
#else
    (void)X_f16; (void)TopIds; (void)GateExps; (void)UpExps; (void)ActHalf;
    (void)M; (void)H; (void)FF; (void)top_k; (void)gelu;
#endif
}

__global__ void __launch_bounds__(128)
k_moe_down_reduce_nvfp4_split_rdna3(const __fp16* __restrict__ ActHalf,
                                    const int32_t* __restrict__ TopIds,
                                    const float* __restrict__ TopWeights,
                                    const uint8_t* __restrict__ DownExps,
                                    float* __restrict__ Out,
                                    uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (n >= H || m >= M) return;

    const std::size_t nib_eb = static_cast<std::size_t>(H) * (FF >> 1u);
    const std::size_t d_off  = nvfp4_split_moe_d_off(H, FF);
    const std::size_t eb     = d_off + 16u;
    const uint32_t n_u32     = FF >> 5u;
    auto u2h = [](uint32_t u) -> v2hf { union { uint32_t i; v2hf h; } c; c.i = u; return c.h; };
    auto fdot16 = [&](uint32_t wx, uint32_t wy, uint4 xv0, uint4 xv1) -> float {
        uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
        si_nvfp4_w8_to_h2u32x4(wx, p0, p1, p2, p3);
        si_nvfp4_w8_to_h2u32x4(wy, p4, p5, p6, p7);
        float s = __builtin_amdgcn_fdot2(u2h(xv0.x), u2h(p0), 0.0f, false);
        s = __builtin_amdgcn_fdot2(u2h(xv0.y), u2h(p1), s, false);
        s = __builtin_amdgcn_fdot2(u2h(xv0.z), u2h(p2), s, false);
        s = __builtin_amdgcn_fdot2(u2h(xv0.w), u2h(p3), s, false);
        s = __builtin_amdgcn_fdot2(u2h(xv1.x), u2h(p4), s, false);
        s = __builtin_amdgcn_fdot2(u2h(xv1.y), u2h(p5), s, false);
        s = __builtin_amdgcn_fdot2(u2h(xv1.z), u2h(p6), s, false);
        return __builtin_amdgcn_fdot2(u2h(xv1.w), u2h(p7), s, false);
    };

    float local_tot = 0.0f;
    if (n_u32 <= 16u) {
        // Two 16-lane half-warps process 2 experts simultaneously (2x throughput on TP=2 FF=352)!
        const uint32_t half_id = lane >> 4u;
        const uint32_t sub_l   = lane & 15u;
        for (uint32_t k = half_id; k < top_k; k += 2u) {
            const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
            if (eid < 0) continue;
            const float ew = TopWeights[static_cast<std::size_t>(m) * top_k + k];
            const uint8_t* de = DownExps + static_cast<std::size_t>(eid) * eb;
            const float dd = *reinterpret_cast<const float*>(de + d_off);
            if (sub_l < n_u32) {
                const auto* B_nib = reinterpret_cast<const uint4*>(de + static_cast<std::size_t>(n) * (FF >> 1u));
                const auto* B_sc  = reinterpret_cast<const uint16_t*>(de + nib_eb + static_cast<std::size_t>(n) * (FF >> 4u));
                const auto* A8    = reinterpret_cast<const uint4*>(ActHalf + (static_cast<std::size_t>(m) * top_k + k) * FF);
                const uint4 w = B_nib[sub_l];
                const uint16_t sc = B_sc[sub_l];
                const uint4 x0 = A8[(sub_l << 2u) + 0u];
                const uint4 x1 = A8[(sub_l << 2u) + 1u];
                const uint4 x2 = A8[(sub_l << 2u) + 2u];
                const uint4 x3 = A8[(sub_l << 2u) + 3u];
                float part = fdot16(w.x, w.y, x0, x1) * si_nvfp4_e4m3_pos_f32(sc & 0xFFu);
                part = fmaf(fdot16(w.z, w.w, x2, x3), si_nvfp4_e4m3_pos_f32(sc >> 8u), part);
                local_tot = fmaf(ew * dd, part, local_tot);
            }
        }
    } else {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = TopIds[static_cast<std::size_t>(m) * top_k + k];
            if (eid < 0) continue;
            const float ew = TopWeights[static_cast<std::size_t>(m) * top_k + k];
            const uint8_t* de = DownExps + static_cast<std::size_t>(eid) * eb;
            const float dd = *reinterpret_cast<const float*>(de + d_off);
            const auto* B_nib = reinterpret_cast<const uint4*>(de + static_cast<std::size_t>(n) * (FF >> 1u));
            const auto* B_sc  = reinterpret_cast<const uint16_t*>(de + nib_eb + static_cast<std::size_t>(n) * (FF >> 4u));
            const auto* A8    = reinterpret_cast<const uint4*>(ActHalf + (static_cast<std::size_t>(m) * top_k + k) * FF);
            float part = 0.0f;
            for (uint32_t u = lane; u < n_u32; u += 32u) {
                const uint4 w = B_nib[u];
                const uint16_t sc = B_sc[u];
                const uint4 x0 = A8[(u << 2u) + 0u];
                const uint4 x1 = A8[(u << 2u) + 1u];
                const uint4 x2 = A8[(u << 2u) + 2u];
                const uint4 x3 = A8[(u << 2u) + 3u];
                part = fmaf(fdot16(w.x, w.y, x0, x1), si_nvfp4_e4m3_pos_f32(sc & 0xFFu), part);
                part = fmaf(fdot16(w.z, w.w, x2, x3), si_nvfp4_e4m3_pos_f32(sc >> 8u),   part);
            }
            local_tot = fmaf(ew * dd, part, local_tot);
        }
    }
    const float sum = subwarp32_sum(local_tot);
    if (lane == 0u) Out[static_cast<std::size_t>(m) * H + n] = sum;
#else
    (void)ActHalf; (void)TopIds; (void)TopWeights; (void)DownExps; (void)Out;
    (void)M; (void)H; (void)FF; (void)top_k;
#endif
}

__global__ void __launch_bounds__(128)
k_moe_grouped_gate_up_act_nvfp4_split_fdot2_rdna3(const uint4* __restrict__ X_f16,
                                                  const uint32_t* __restrict__ ExpOff,
                                                  const int32_t* __restrict__ SortedPair,
                                                  const uint8_t* __restrict__ GateExps,
                                                  const uint8_t* __restrict__ UpExps,
                                                  __fp16* __restrict__ ActHalf,
                                                  uint32_t H, uint32_t FF, uint32_t top_k,
                                                  uint32_t gelu,
                                                  const int32_t* __restrict__ ActiveExps = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    const int32_t raw_e = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_e < 0) return;
    const uint32_t e = static_cast<uint32_t>(raw_e);
    const uint32_t beg = ExpOff[e];
    const uint32_t end = ExpOff[e + 1u];
    if (beg >= end) return;

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    if (n >= FF) return;

    const std::size_t nib_eb = static_cast<std::size_t>(FF) * (H >> 1u);
    const std::size_t d_off  = nvfp4_split_moe_d_off(FF, H);
    const std::size_t eb     = d_off + 16u;
    const uint8_t* ge = GateExps + static_cast<std::size_t>(e) * eb;
    const uint8_t* ue = UpExps   + static_cast<std::size_t>(e) * eb;
    const float dg = *reinterpret_cast<const float*>(ge + d_off);
    const float du = *reinterpret_cast<const float*>(ue + d_off);

    const uint32_t n_u32 = H >> 5u;
    const uint32_t h8    = H >> 3u;
    const auto* Bg_nib = reinterpret_cast<const uint4*>(ge + static_cast<std::size_t>(n) * (H >> 1u));
    const auto* Bu_nib = reinterpret_cast<const uint4*>(ue + static_cast<std::size_t>(n) * (H >> 1u));
    const auto* Bg_sc  = reinterpret_cast<const uint16_t*>(ge + nib_eb + static_cast<std::size_t>(n) * (H >> 4u));
    const auto* Bu_sc  = reinterpret_cast<const uint16_t*>(ue + nib_eb + static_cast<std::size_t>(n) * (H >> 4u));
    auto u2h = [](uint32_t u) -> v2hf { union { uint32_t i; v2hf h; } c; c.i = u; return c.h; };

    for (uint32_t p = beg; p < end; p += 8u) {
        const uint32_t cnt = (end - p < 8u) ? (end - p) : 8u;
        int32_t pairs[8];
        const uint4* Xp[8];
        for (uint32_t i = 0u; i < cnt; ++i) {
            pairs[i] = SortedPair[p + i];
            const uint32_t tok = static_cast<uint32_t>(pairs[i]) / top_k;
            Xp[i] = X_f16 + static_cast<std::size_t>(tok) * h8;
        }
        float ag[8] = {0,0,0,0,0,0,0,0};
        float au[8] = {0,0,0,0,0,0,0,0};
        for (uint32_t u = lane; u < n_u32; u += 32u) {
            const uint4 wg = Bg_nib[u];
            const uint4 wu = Bu_nib[u];
            const uint16_t sg = Bg_sc[u];
            const uint16_t su = Bu_sc[u];
            const float sg0 = si_nvfp4_e4m3_pos_f32(sg & 0xFFu), sg1 = si_nvfp4_e4m3_pos_f32(sg >> 8u);
            const float su0 = si_nvfp4_e4m3_pos_f32(su & 0xFFu), su1 = si_nvfp4_e4m3_pos_f32(su >> 8u);
            uint32_t q0, q1, q2, q3, q4, q5, q6, q7;
            si_nvfp4_w8_to_h2u32x4(wg.x, q0, q1, q2, q3); si_nvfp4_w8_to_h2u32x4(wg.y, q4, q5, q6, q7);
            const v2hf ga0=u2h(q0), ga1=u2h(q1), ga2=u2h(q2), ga3=u2h(q3), ga4=u2h(q4), ga5=u2h(q5), ga6=u2h(q6), ga7=u2h(q7);
            si_nvfp4_w8_to_h2u32x4(wg.z, q0, q1, q2, q3); si_nvfp4_w8_to_h2u32x4(wg.w, q4, q5, q6, q7);
            const v2hf gb0=u2h(q0), gb1=u2h(q1), gb2=u2h(q2), gb3=u2h(q3), gb4=u2h(q4), gb5=u2h(q5), gb6=u2h(q6), gb7=u2h(q7);
            si_nvfp4_w8_to_h2u32x4(wu.x, q0, q1, q2, q3); si_nvfp4_w8_to_h2u32x4(wu.y, q4, q5, q6, q7);
            const v2hf ua0=u2h(q0), ua1=u2h(q1), ua2=u2h(q2), ua3=u2h(q3), ua4=u2h(q4), ua5=u2h(q5), ua6=u2h(q6), ua7=u2h(q7);
            si_nvfp4_w8_to_h2u32x4(wu.z, q0, q1, q2, q3); si_nvfp4_w8_to_h2u32x4(wu.w, q4, q5, q6, q7);
            const v2hf ub0=u2h(q0), ub1=u2h(q1), ub2=u2h(q2), ub3=u2h(q3), ub4=u2h(q4), ub5=u2h(q5), ub6=u2h(q6), ub7=u2h(q7);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint4 x0 = Xp[i][(u << 2u) + 0u], x1 = Xp[i][(u << 2u) + 1u];
                const uint4 x2 = Xp[i][(u << 2u) + 2u], x3 = Xp[i][(u << 2u) + 3u];
                float sa = __builtin_amdgcn_fdot2(u2h(x0.x), ga0, 0.0f, false);
                sa = __builtin_amdgcn_fdot2(u2h(x0.y), ga1, sa, false);
                sa = __builtin_amdgcn_fdot2(u2h(x0.z), ga2, sa, false);
                sa = __builtin_amdgcn_fdot2(u2h(x0.w), ga3, sa, false);
                sa = __builtin_amdgcn_fdot2(u2h(x1.x), ga4, sa, false);
                sa = __builtin_amdgcn_fdot2(u2h(x1.y), ga5, sa, false);
                sa = __builtin_amdgcn_fdot2(u2h(x1.z), ga6, sa, false);
                sa = __builtin_amdgcn_fdot2(u2h(x1.w), ga7, sa, false);
                float sb = __builtin_amdgcn_fdot2(u2h(x2.x), gb0, 0.0f, false);
                sb = __builtin_amdgcn_fdot2(u2h(x2.y), gb1, sb, false);
                sb = __builtin_amdgcn_fdot2(u2h(x2.z), gb2, sb, false);
                sb = __builtin_amdgcn_fdot2(u2h(x2.w), gb3, sb, false);
                sb = __builtin_amdgcn_fdot2(u2h(x3.x), gb4, sb, false);
                sb = __builtin_amdgcn_fdot2(u2h(x3.y), gb5, sb, false);
                sb = __builtin_amdgcn_fdot2(u2h(x3.z), gb6, sb, false);
                sb = __builtin_amdgcn_fdot2(u2h(x3.w), gb7, sb, false);
                ag[i] = fmaf(sa, sg0, fmaf(sb, sg1, ag[i]));

                float va = __builtin_amdgcn_fdot2(u2h(x0.x), ua0, 0.0f, false);
                va = __builtin_amdgcn_fdot2(u2h(x0.y), ua1, va, false);
                va = __builtin_amdgcn_fdot2(u2h(x0.z), ua2, va, false);
                va = __builtin_amdgcn_fdot2(u2h(x0.w), ua3, va, false);
                va = __builtin_amdgcn_fdot2(u2h(x1.x), ua4, va, false);
                va = __builtin_amdgcn_fdot2(u2h(x1.y), ua5, va, false);
                va = __builtin_amdgcn_fdot2(u2h(x1.z), ua6, va, false);
                va = __builtin_amdgcn_fdot2(u2h(x1.w), ua7, va, false);
                float vb = __builtin_amdgcn_fdot2(u2h(x2.x), ub0, 0.0f, false);
                vb = __builtin_amdgcn_fdot2(u2h(x2.y), ub1, vb, false);
                vb = __builtin_amdgcn_fdot2(u2h(x2.z), ub2, vb, false);
                vb = __builtin_amdgcn_fdot2(u2h(x2.w), ub3, vb, false);
                vb = __builtin_amdgcn_fdot2(u2h(x3.x), ub4, vb, false);
                vb = __builtin_amdgcn_fdot2(u2h(x3.y), ub5, vb, false);
                vb = __builtin_amdgcn_fdot2(u2h(x3.z), ub6, vb, false);
                vb = __builtin_amdgcn_fdot2(u2h(x3.w), ub7, vb, false);
                au[i] = fmaf(va, su0, fmaf(vb, su1, au[i]));
            }
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            const float g = subwarp32_sum(ag[i]) * dg;
            const float u = subwarp32_sum(au[i]) * du;
            if (lane == 0u) {
                const float act_g = gelu
                    ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                    : (g / (1.0f + expf(-g)));
                ActHalf[static_cast<std::size_t>(pairs[i]) * FF + n] =
                    static_cast<__fp16>(fminf(fmaxf(act_g * u, -65504.0f), 65504.0f));
            }
        }
    }
#else
    (void)X_f16; (void)ExpOff; (void)SortedPair; (void)GateExps; (void)UpExps; (void)ActHalf;
    (void)H; (void)FF; (void)top_k; (void)gelu; (void)ActiveExps;
#endif
}

__global__ void __launch_bounds__(128)
k_moe_grouped_down_scatter_nvfp4_split_fdot2_rdna3(const uint4* __restrict__ ActHalf,
                                                   const uint32_t* __restrict__ ExpOff,
                                                   const int32_t* __restrict__ SortedPair,
                                                   const float* __restrict__ TopWeights,
                                                   const uint8_t* __restrict__ DownExps,
                                                   float* __restrict__ Out,
                                                   uint32_t H, uint32_t FF, uint32_t top_k,
                                                   const int32_t* __restrict__ ActiveExps = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    const int32_t raw_e = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_e < 0) return;
    const uint32_t e = static_cast<uint32_t>(raw_e);
    const uint32_t beg = ExpOff[e];
    const uint32_t end = ExpOff[e + 1u];
    if (beg >= end) return;

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    if (n >= H) return;

    const std::size_t nib_eb = static_cast<std::size_t>(H) * (FF >> 1u);
    const std::size_t d_off  = nvfp4_split_moe_d_off(H, FF);
    const std::size_t eb     = d_off + 16u;
    const uint8_t* de = DownExps + static_cast<std::size_t>(e) * eb;
    const float dd = *reinterpret_cast<const float*>(de + d_off);
    const uint32_t n_u32 = FF >> 5u;
    const uint32_t ff8   = FF >> 3u;
    const auto* B_nib = reinterpret_cast<const uint4*>(de + static_cast<std::size_t>(n) * (FF >> 1u));
    const auto* B_sc  = reinterpret_cast<const uint16_t*>(de + nib_eb + static_cast<std::size_t>(n) * (FF >> 4u));
    auto u2h = [](uint32_t u) -> v2hf { union { uint32_t i; v2hf h; } c; c.i = u; return c.h; };

    for (uint32_t p = beg; p < end; p += 8u) {
        const uint32_t cnt = (end - p < 8u) ? (end - p) : 8u;
        int32_t pairs[8];
        const uint4* Ap[8];
        for (uint32_t i = 0u; i < cnt; ++i) {
            pairs[i] = SortedPair[p + i];
            Ap[i] = ActHalf + static_cast<std::size_t>(pairs[i]) * ff8;
        }
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint32_t u = lane; u < n_u32; u += 32u) {
            const uint4 w = B_nib[u];
            const uint16_t sc = B_sc[u];
            const float sc0 = si_nvfp4_e4m3_pos_f32(sc & 0xFFu), sc1 = si_nvfp4_e4m3_pos_f32(sc >> 8u);
            uint32_t q0, q1, q2, q3, q4, q5, q6, q7;
            si_nvfp4_w8_to_h2u32x4(w.x, q0, q1, q2, q3); si_nvfp4_w8_to_h2u32x4(w.y, q4, q5, q6, q7);
            const v2hf da0=u2h(q0), da1=u2h(q1), da2=u2h(q2), da3=u2h(q3), da4=u2h(q4), da5=u2h(q5), da6=u2h(q6), da7=u2h(q7);
            si_nvfp4_w8_to_h2u32x4(w.z, q0, q1, q2, q3); si_nvfp4_w8_to_h2u32x4(w.w, q4, q5, q6, q7);
            const v2hf db0=u2h(q0), db1=u2h(q1), db2=u2h(q2), db3=u2h(q3), db4=u2h(q4), db5=u2h(q5), db6=u2h(q6), db7=u2h(q7);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint4 x0 = Ap[i][(u << 2u) + 0u], x1 = Ap[i][(u << 2u) + 1u];
                const uint4 x2 = Ap[i][(u << 2u) + 2u], x3 = Ap[i][(u << 2u) + 3u];
                float sa = __builtin_amdgcn_fdot2(u2h(x0.x), da0, 0.0f, false);
                sa = __builtin_amdgcn_fdot2(u2h(x0.y), da1, sa, false);
                sa = __builtin_amdgcn_fdot2(u2h(x0.z), da2, sa, false);
                sa = __builtin_amdgcn_fdot2(u2h(x0.w), da3, sa, false);
                sa = __builtin_amdgcn_fdot2(u2h(x1.x), da4, sa, false);
                sa = __builtin_amdgcn_fdot2(u2h(x1.y), da5, sa, false);
                sa = __builtin_amdgcn_fdot2(u2h(x1.z), da6, sa, false);
                sa = __builtin_amdgcn_fdot2(u2h(x1.w), da7, sa, false);
                float sb = __builtin_amdgcn_fdot2(u2h(x2.x), db0, 0.0f, false);
                sb = __builtin_amdgcn_fdot2(u2h(x2.y), db1, sb, false);
                sb = __builtin_amdgcn_fdot2(u2h(x2.z), db2, sb, false);
                sb = __builtin_amdgcn_fdot2(u2h(x2.w), db3, sb, false);
                sb = __builtin_amdgcn_fdot2(u2h(x3.x), db4, sb, false);
                sb = __builtin_amdgcn_fdot2(u2h(x3.y), db5, sb, false);
                sb = __builtin_amdgcn_fdot2(u2h(x3.z), db6, sb, false);
                sb = __builtin_amdgcn_fdot2(u2h(x3.w), db7, sb, false);
                acc[i] = fmaf(sa, sc0, fmaf(sb, sc1, acc[i]));
            }
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            const float sum = subwarp32_sum(acc[i]) * dd;
            if (lane == 0u) {
                const uint32_t pair = static_cast<uint32_t>(pairs[i]);
                const uint32_t tok = pair / top_k;
                atomicAdd(&Out[static_cast<std::size_t>(tok) * H + n], TopWeights[pair] * sum);
            }
        }
    }
#else
    (void)ActHalf; (void)ExpOff; (void)SortedPair; (void)TopWeights; (void)DownExps; (void)Out;
    (void)H; (void)FF; (void)top_k; (void)ActiveExps;
#endif
}

// Medium-batch RDNA3 Grouped NVFP4 Gate+Up+Act (8 tokens/pass, unpack ONCE into v2hf, v_dot2_f32_f16 -> ActHalf!)
__global__ void __launch_bounds__(128)
k_moe_grouped_gate_up_act_nvfp4_fdot2_rdna3(const uint4* __restrict__ X_f16,
                                            const uint32_t* __restrict__ ExpOff,
                                            const int32_t* __restrict__ SortedPair,
                                            const uint8_t* __restrict__ GateExps,
                                            const uint8_t* __restrict__ UpExps,
                                            __fp16* __restrict__ ActHalf,
                                            uint32_t H, uint32_t FF, uint32_t top_k,
                                            std::size_t row_bytes, std::size_t exp_bytes, uint32_t gelu,
                                            const int32_t* __restrict__ SlotMap = nullptr,
                                            const int32_t* __restrict__ ActiveExps = nullptr,
                                            const uint8_t* __restrict__ HostGateExps = nullptr,
                                            const uint8_t* __restrict__ HostUpExps = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    const int32_t raw_e = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_e < 0) return;
    const uint32_t e = static_cast<uint32_t>(raw_e);
    const uint32_t beg = ExpOff[e];
    const uint32_t end = ExpOff[e + 1u];
    if (beg >= end) return;

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    if (n >= FF) return;

    const uint8_t* g_base = GateExps;
    const uint8_t* u_base = UpExps;
    int32_t slot = static_cast<int32_t>(e);
    if (SlotMap != nullptr) {
        slot = SlotMap[e];
        if (slot < 0) {
            if (!HostGateExps || !HostUpExps) return;
            g_base = HostGateExps;
            u_base = HostUpExps;
            slot = static_cast<int32_t>(e);
        }
    }
    const auto* Bg2 = reinterpret_cast<const uint2*>(g_base + static_cast<std::size_t>(slot) * exp_bytes + static_cast<std::size_t>(n) * row_bytes);
    const auto* Bu2 = reinterpret_cast<const uint2*>(u_base + static_cast<std::size_t>(slot) * exp_bytes + static_cast<std::size_t>(n) * row_bytes);
    const uint32_t nb64 = H >> 6u;
    const uint32_t h8   = H >> 3u;
    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    auto u2h = [](uint32_t u) -> v2hf { union { uint32_t i; v2hf h; } c; c.i = u; return c.h; };

    for (uint32_t p = beg; p < end; p += 8u) {
        const uint32_t cnt = (end - p < 8u) ? (end - p) : 8u;
        int32_t pairs[8];
        const uint4* Xp[8];
        for (uint32_t i = 0u; i < cnt; ++i) {
            pairs[i] = SortedPair[p + i];
            const uint32_t tok = static_cast<uint32_t>(pairs[i]) / top_k;
            Xp[i] = X_f16 + static_cast<std::size_t>(tok) * h8;
        }
        float ag[8] = {0,0,0,0,0,0,0,0};
        float au[8] = {0,0,0,0,0,0,0,0};
        for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
            const uint32_t b = blk * 5u;
            const uint2 hg = (sb == 0u) ? Bg2[b] : make_uint2(0u, 0u);
            const uint2 hu = (sb == 0u) ? Bu2[b] : make_uint2(0u, 0u);
            const uint2 wg = Bg2[b + 1u + sb];
            const uint2 wu = Bu2[b + 1u + sb];
            const float scg = __uint_as_float(si_shfl32_u32(hg.x, static_cast<int>(grp0)))
                            * si_nvfp4_e4m3_pos_f32((si_shfl32_u32(hg.y, static_cast<int>(grp0)) >> (sb * 8u)) & 0xFFu);
            const float scu = __uint_as_float(si_shfl32_u32(hu.x, static_cast<int>(grp0)))
                            * si_nvfp4_e4m3_pos_f32((si_shfl32_u32(hu.y, static_cast<int>(grp0)) >> (sb * 8u)) & 0xFFu);

            uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
            si_nvfp4_w8_to_h2u32x4(wg.x, p0, p1, p2, p3);
            si_nvfp4_w8_to_h2u32x4(wg.y, p4, p5, p6, p7);
            const v2hf g0 = u2h(p0), g1 = u2h(p1), g2 = u2h(p2), g3 = u2h(p3);
            const v2hf g4 = u2h(p4), g5 = u2h(p5), g6 = u2h(p6), g7 = u2h(p7);

            si_nvfp4_w8_to_h2u32x4(wu.x, p0, p1, p2, p3);
            si_nvfp4_w8_to_h2u32x4(wu.y, p4, p5, p6, p7);
            const v2hf u0 = u2h(p0), u1 = u2h(p1), u2 = u2h(p2), u3 = u2h(p3);
            const v2hf u4 = u2h(p4), u5 = u2h(p5), u6 = u2h(p6), u7 = u2h(p7);

            const uint32_t ab = (blk << 3u) + (sb << 1u);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint4 xv0 = Xp[i][ab + 0u];
                const uint4 xv1 = Xp[i][ab + 1u];
                const v2hf x0 = u2h(xv0.x), x1 = u2h(xv0.y), x2 = u2h(xv0.z), x3 = u2h(xv0.w);
                const v2hf x4 = u2h(xv1.x), x5 = u2h(xv1.y), x6 = u2h(xv1.z), x7 = u2h(xv1.w);
                float sg = __builtin_amdgcn_fdot2(x0, g0, 0.0f, false);
                sg = __builtin_amdgcn_fdot2(x1, g1, sg, false);
                sg = __builtin_amdgcn_fdot2(x2, g2, sg, false);
                sg = __builtin_amdgcn_fdot2(x3, g3, sg, false);
                sg = __builtin_amdgcn_fdot2(x4, g4, sg, false);
                sg = __builtin_amdgcn_fdot2(x5, g5, sg, false);
                sg = __builtin_amdgcn_fdot2(x6, g6, sg, false);
                sg = __builtin_amdgcn_fdot2(x7, g7, sg, false);
                ag[i] = fmaf(sg, scg, ag[i]);

                float su = __builtin_amdgcn_fdot2(x0, u0, 0.0f, false);
                su = __builtin_amdgcn_fdot2(x1, u1, su, false);
                su = __builtin_amdgcn_fdot2(x2, u2, su, false);
                su = __builtin_amdgcn_fdot2(x3, u3, su, false);
                su = __builtin_amdgcn_fdot2(x4, u4, su, false);
                su = __builtin_amdgcn_fdot2(x5, u5, su, false);
                su = __builtin_amdgcn_fdot2(x6, u6, su, false);
                su = __builtin_amdgcn_fdot2(x7, u7, su, false);
                au[i] = fmaf(su, scu, au[i]);
            }
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            const float g = subwarp32_sum(ag[i]);
            const float u = subwarp32_sum(au[i]);
            if (lane == 0u) {
                const float act_g = gelu
                    ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                    : (g / (1.0f + expf(-g)));
                ActHalf[static_cast<std::size_t>(pairs[i]) * FF + n] =
                    static_cast<__fp16>(fminf(fmaxf(act_g * u, -65504.0f), 65504.0f));
            }
        }
    }
#else
    (void)X_f16; (void)ExpOff; (void)SortedPair; (void)GateExps; (void)UpExps; (void)ActHalf;
    (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes; (void)gelu;
    (void)SlotMap; (void)ActiveExps; (void)HostGateExps; (void)HostUpExps;
#endif
}

__global__ void __launch_bounds__(128)
k_moe_grouped_down_scatter_nvfp4_fdot2_rdna3(const uint4* __restrict__ ActHalf,
                                             const uint32_t* __restrict__ ExpOff,
                                             const int32_t* __restrict__ SortedPair,
                                             const float* __restrict__ TopWeights,
                                             const uint8_t* __restrict__ DownExps,
                                             float* __restrict__ Out,
                                             uint32_t H, uint32_t FF, uint32_t top_k,
                                             std::size_t row_bytes, std::size_t exp_bytes,
                                             const int32_t* __restrict__ SlotMap = nullptr,
                                             const int32_t* __restrict__ ActiveExps = nullptr,
                                             const uint8_t* __restrict__ HostDownExps = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    const int32_t raw_e = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_e < 0) return;
    const uint32_t e = static_cast<uint32_t>(raw_e);
    const uint32_t beg = ExpOff[e];
    const uint32_t end = ExpOff[e + 1u];
    if (beg >= end) return;

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    if (n >= H) return;

    const uint8_t* d_base = DownExps;
    int32_t slot = static_cast<int32_t>(e);
    if (SlotMap != nullptr) {
        slot = SlotMap[e];
        if (slot < 0) {
            if (!HostDownExps) return;
            d_base = HostDownExps;
            slot = static_cast<int32_t>(e);
        }
    }
    const auto* Bd2 = reinterpret_cast<const uint2*>(d_base + static_cast<std::size_t>(slot) * exp_bytes + static_cast<std::size_t>(n) * row_bytes);
    const uint32_t nb64 = FF >> 6u;
    const uint32_t ff8  = FF >> 3u;
    const uint32_t sb   = lane & 3u;
    const uint32_t grp0 = lane & ~3u;
    auto u2h = [](uint32_t u) -> v2hf { union { uint32_t i; v2hf h; } c; c.i = u; return c.h; };

    for (uint32_t p = beg; p < end; p += 8u) {
        const uint32_t cnt = (end - p < 8u) ? (end - p) : 8u;
        int32_t pairs[8];
        const uint4* Ap[8];
        for (uint32_t i = 0u; i < cnt; ++i) {
            pairs[i] = SortedPair[p + i];
            Ap[i] = ActHalf + static_cast<std::size_t>(pairs[i]) * ff8;
        }
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint32_t blk = lane >> 2u; blk < nb64; blk += 8u) {
            const uint32_t b = blk * 5u;
            const uint2 hd = (sb == 0u) ? Bd2[b] : make_uint2(0u, 0u);
            const uint2 wd = Bd2[b + 1u + sb];
            const float scd = __uint_as_float(si_shfl32_u32(hd.x, static_cast<int>(grp0)))
                            * si_nvfp4_e4m3_pos_f32((si_shfl32_u32(hd.y, static_cast<int>(grp0)) >> (sb * 8u)) & 0xFFu);
            uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
            si_nvfp4_w8_to_h2u32x4(wd.x, p0, p1, p2, p3);
            si_nvfp4_w8_to_h2u32x4(wd.y, p4, p5, p6, p7);
            const v2hf d0 = u2h(p0), d1 = u2h(p1), d2 = u2h(p2), d3 = u2h(p3);
            const v2hf d4 = u2h(p4), d5 = u2h(p5), d6 = u2h(p6), d7 = u2h(p7);

            const uint32_t ab = (blk << 3u) + (sb << 1u);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint4 xv0 = Ap[i][ab + 0u];
                const uint4 xv1 = Ap[i][ab + 1u];
                float sd = __builtin_amdgcn_fdot2(u2h(xv0.x), d0, 0.0f, false);
                sd = __builtin_amdgcn_fdot2(u2h(xv0.y), d1, sd, false);
                sd = __builtin_amdgcn_fdot2(u2h(xv0.z), d2, sd, false);
                sd = __builtin_amdgcn_fdot2(u2h(xv0.w), d3, sd, false);
                sd = __builtin_amdgcn_fdot2(u2h(xv1.x), d4, sd, false);
                sd = __builtin_amdgcn_fdot2(u2h(xv1.y), d5, sd, false);
                sd = __builtin_amdgcn_fdot2(u2h(xv1.z), d6, sd, false);
                sd = __builtin_amdgcn_fdot2(u2h(xv1.w), d7, sd, false);
                acc[i] = fmaf(sd, scd, acc[i]);
            }
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            const float dot = subwarp32_sum(acc[i]);
            if (lane == 0u) {
                const uint32_t tok = static_cast<uint32_t>(pairs[i]) / top_k;
                atomicAdd(&Out[static_cast<std::size_t>(tok) * H + n], TopWeights[pairs[i]] * dot);
            }
        }
    }
#else
    (void)ActHalf; (void)ExpOff; (void)SortedPair; (void)TopWeights; (void)DownExps; (void)Out;
    (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes;
    (void)SlotMap; (void)ActiveExps; (void)HostDownExps;
#endif
}

// Large-batch RDNA3 + RDNA4 Hardware WMMA Grouped NVFP4 Gate+Up+Act:
// - Dynamic BM=32 (2x16 tokens) x BN=64 (4 Wave32 warps x 16 rows) x BK=64 (1 BlockNVFP4)!
// - XOR-swizzled uint4 LDS (128-bit ds_load_b128 / ds_store_b128, 20.7 KB total -> 3 WGs/CU!).
// - Software-pipelined A + Gate + Up register prefetch overlapped with WMMA!
// - Supports BOTH RDNA3 (gfx11xx, v16hf) and RDNA4 (gfx12xx, v8hf)!
__global__ void __launch_bounds__(128, 2)
k_moe_grouped_gate_up_act_nvfp4_wmma_rdna3(const uint4* __restrict__ X_f16,
                                           const uint32_t* __restrict__ ExpOff,
                                           const int32_t* __restrict__ SortedPair,
                                           const uint8_t* __restrict__ GateExps,
                                           const uint8_t* __restrict__ UpExps,
                                           __fp16* __restrict__ ActHalf,
                                           uint32_t H, uint32_t FF, uint32_t top_k,
                                           std::size_t row_bytes, std::size_t exp_bytes, uint32_t gelu,
                                           const int32_t* __restrict__ SlotMap = nullptr,
                                           const int32_t* __restrict__ ActiveExps = nullptr,
                                           const uint8_t* __restrict__ HostGateExps = nullptr,
                                           const uint8_t* __restrict__ HostUpExps = nullptr) {
#if SI_HIP_HAS_RDNA3_WMMA || SI_HIP_HAS_RDNA4_WMMA
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    using v8f  = float  __attribute__((ext_vector_type(8)));

    const int32_t raw_e = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_e < 0) return;
    const uint32_t e = static_cast<uint32_t>(raw_e);
    const uint32_t beg = ExpOff[e];
    const uint32_t end = ExpOff[e + 1u];
    if (beg >= end) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t r16    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t n0     = blockIdx.x * 64u;
    if (n0 >= FF) return;

    const uint8_t* g_base = GateExps;
    const uint8_t* u_base = UpExps;
    int32_t slot = static_cast<int32_t>(e);
    if (SlotMap != nullptr) {
        slot = SlotMap[e];
        if (slot < 0) {
            if (!HostGateExps || !HostUpExps) return;
            g_base = HostGateExps;
            u_base = HostUpExps;
            slot = static_cast<int32_t>(e);
        }
    }
    const uint8_t* g_exp = g_base + static_cast<std::size_t>(slot) * exp_bytes;
    const uint8_t* u_exp = u_base + static_cast<std::size_t>(slot) * exp_bytes;
    const uint32_t nb64  = H >> 6u;
    const uint32_t h8    = H >> 3u;

    __shared__ alignas(16) uint4 s_A[32][8];   //  4,096 B
    __shared__ alignas(16) uint4 s_Bg[64][8];  //  8,192 B
    __shared__ alignas(16) uint4 s_Bu[64][8];  //  8,192 B -> Total 20,480 B
    __shared__ int32_t  s_pair[32];
    __shared__ uint32_t s_tok[32];

    const uint32_t sb    = lane & 3u;
    const uint32_t grp0  = lane & ~3u;
    const uint32_t row_g = tid >> 2u;    // 0..31
    const uint32_t a_tok0 = tid >> 3u;   // 0..15
    const uint32_t a_u4   = tid & 7u;    // 0..7
    const uint32_t sw_a0  = a_tok0 & 7u;
    const uint32_t sw_b   = row_g & 7u;
    const uint32_t sw_r   = r16 & 7u;

#if SI_HIP_HAS_RDNA4_WMMA
    using vFrag = __fp16 __attribute__((ext_vector_type(8)));
    auto ld_f = [&](const uint4 sm[][8], uint32_t row, uint32_t kk2) -> vFrag {
        union { uint4 v; vFrag f; } u;
        u.v = sm[row][(kk2 + half_w) ^ sw_r];
        return u.f;
    };
    auto mma16 = [](vFrag a, vFrag b, v8f c) -> v8f {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    };
#else
    using vFrag = __fp16 __attribute__((ext_vector_type(16)));
    auto ld_f = [&](const uint4 sm[][8], uint32_t row, uint32_t kk2) -> vFrag {
        union { uint4 v[2]; vFrag f; } u;
        u.v[0] = sm[row][(kk2 + 0u) ^ sw_r];
        u.v[1] = sm[row][(kk2 + 1u) ^ sw_r];
        return u.f;
    };
    auto mma16 = [](vFrag a, vFrag b, v8f c) -> v8f {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    };
#endif

    const uint32_t gn_r0 = n0 + row_g;
    const uint32_t gn_r1 = n0 + row_g + 32u;
    const bool ok_r0 = (gn_r0 < FF);
    const bool ok_r1 = (gn_r1 < FF);
    const uint2* Bg0 = ok_r0 ? reinterpret_cast<const uint2*>(g_exp + static_cast<std::size_t>(gn_r0) * row_bytes) : nullptr;
    const uint2* Bu0 = ok_r0 ? reinterpret_cast<const uint2*>(u_exp + static_cast<std::size_t>(gn_r0) * row_bytes) : nullptr;
    const uint2* Bg1 = ok_r1 ? reinterpret_cast<const uint2*>(g_exp + static_cast<std::size_t>(gn_r1) * row_bytes) : nullptr;
    const uint2* Bu1 = ok_r1 ? reinterpret_cast<const uint2*>(u_exp + static_cast<std::size_t>(gn_r1) * row_bytes) : nullptr;

    auto deq_gu = [&](uint32_t rr, uint2 hg, uint2 wg, uint2 hu, uint2 wu, bool ok) {
        const uint32_t c0 = (sb * 2u + 0u) ^ sw_b;
        const uint32_t c1 = (sb * 2u + 1u) ^ sw_b;
        if (!ok) {
            s_Bg[rr][c0] = make_uint4(0u, 0u, 0u, 0u); s_Bg[rr][c1] = make_uint4(0u, 0u, 0u, 0u);
            s_Bu[rr][c0] = make_uint4(0u, 0u, 0u, 0u); s_Bu[rr][c1] = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const __fp16 esg = static_cast<__fp16>(
            __uint_as_float(si_shfl32_u32(hg.x, static_cast<int>(grp0))) *
            si_nvfp4_e4m3_pos_f32((si_shfl32_u32(hg.y, static_cast<int>(grp0)) >> (sb * 8u)) & 0x7Fu));
        const __fp16 esu = static_cast<__fp16>(
            __uint_as_float(si_shfl32_u32(hu.x, static_cast<int>(grp0))) *
            si_nvfp4_e4m3_pos_f32((si_shfl32_u32(hu.y, static_cast<int>(grp0)) >> (sb * 8u)) & 0x7Fu));
        const v2hf hsg = {esg, esg}, hsu = {esu, esu};
        auto mul_u = [](uint32_t u, v2hf hsc) -> uint32_t {
            union { uint32_t i; v2hf f; } c; c.i = u; c.f = c.f * hsc; return c.i;
        };
        uint32_t q0, q1, q2, q3;
        si_nvfp4_w8_to_h2u32x4(wg.x, q0, q1, q2, q3);
        s_Bg[rr][c0] = make_uint4(mul_u(q0, hsg), mul_u(q1, hsg), mul_u(q2, hsg), mul_u(q3, hsg));
        si_nvfp4_w8_to_h2u32x4(wg.y, q0, q1, q2, q3);
        s_Bg[rr][c1] = make_uint4(mul_u(q0, hsg), mul_u(q1, hsg), mul_u(q2, hsg), mul_u(q3, hsg));
        si_nvfp4_w8_to_h2u32x4(wu.x, q0, q1, q2, q3);
        s_Bu[rr][c0] = make_uint4(mul_u(q0, hsu), mul_u(q1, hsu), mul_u(q2, hsu), mul_u(q3, hsu));
        si_nvfp4_w8_to_h2u32x4(wu.y, q0, q1, q2, q3);
        s_Bu[rr][c1] = make_uint4(mul_u(q0, hsu), mul_u(q1, hsu), mul_u(q2, hsu), mul_u(q3, hsu));
    };

    const uint32_t n_warp = warp * 16u + r16;
    const uint32_t gn_out = n0 + n_warp;

    for (uint32_t pb = beg; pb < end; pb += 32u) {
        const uint32_t cnt = (end - pb < 32u) ? (end - pb) : 32u;
        const bool has_m1 = (cnt > 16u);
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_pair[tid] = pr;
            s_tok[tid]  = static_cast<uint32_t>(pr) / top_k;
        }
        __syncthreads();

        v8f g0 = {0,0,0,0,0,0,0,0}, g1 = {0,0,0,0,0,0,0,0};
        v8f u0 = {0,0,0,0,0,0,0,0}, u1 = {0,0,0,0,0,0,0,0};
        const bool a0_ok = (a_tok0 < cnt);
        const bool a1_ok = (has_m1 && (a_tok0 + 16u < cnt));
        const std::size_t a0_base = a0_ok ? (static_cast<std::size_t>(s_tok[a_tok0]) * h8 + a_u4) : 0u;
        const std::size_t a1_base = a1_ok ? (static_cast<std::size_t>(s_tok[a_tok0 + 16u]) * h8 + a_u4) : 0u;

        // Prologue: blk = 0
        {
            uint4 xa0 = a0_ok ? X_f16[a0_base] : make_uint4(0u, 0u, 0u, 0u);
            uint4 xa1 = a1_ok ? X_f16[a1_base] : make_uint4(0u, 0u, 0u, 0u);
            uint2 hg0 = (ok_r0 && sb == 0u) ? Bg0[0] : make_uint2(0u, 0u);
            uint2 hu0 = (ok_r0 && sb == 0u) ? Bu0[0] : make_uint2(0u, 0u);
            uint2 wg0 = ok_r0 ? Bg0[1u + sb] : make_uint2(0u, 0u);
            uint2 wu0 = ok_r0 ? Bu0[1u + sb] : make_uint2(0u, 0u);
            uint2 hg1 = (ok_r1 && sb == 0u) ? Bg1[0] : make_uint2(0u, 0u);
            uint2 hu1 = (ok_r1 && sb == 0u) ? Bu1[0] : make_uint2(0u, 0u);
            uint2 wg1 = ok_r1 ? Bg1[1u + sb] : make_uint2(0u, 0u);
            uint2 wu1 = ok_r1 ? Bu1[1u + sb] : make_uint2(0u, 0u);
            s_A[a_tok0][a_u4 ^ sw_a0] = xa0;
            if (has_m1) s_A[a_tok0 + 16u][a_u4 ^ sw_a0] = xa1;
            deq_gu(row_g, hg0, wg0, hu0, wu0, ok_r0);
            deq_gu(row_g + 32u, hg1, wg1, hu1, wu1, ok_r1);
        }
        __syncthreads();

        for (uint32_t blk = 1u; blk < nb64; ++blk) {
            const uint32_t b = blk * 5u;
            uint4 xa0 = a0_ok ? X_f16[a0_base + (blk << 3u)] : make_uint4(0u, 0u, 0u, 0u);
            uint4 xa1 = a1_ok ? X_f16[a1_base + (blk << 3u)] : make_uint4(0u, 0u, 0u, 0u);
            uint2 hg0 = (ok_r0 && sb == 0u) ? Bg0[b] : make_uint2(0u, 0u);
            uint2 hu0 = (ok_r0 && sb == 0u) ? Bu0[b] : make_uint2(0u, 0u);
            uint2 wg0 = ok_r0 ? Bg0[b + 1u + sb] : make_uint2(0u, 0u);
            uint2 wu0 = ok_r0 ? Bu0[b + 1u + sb] : make_uint2(0u, 0u);
            uint2 hg1 = (ok_r1 && sb == 0u) ? Bg1[b] : make_uint2(0u, 0u);
            uint2 hu1 = (ok_r1 && sb == 0u) ? Bu1[b] : make_uint2(0u, 0u);
            uint2 wg1 = ok_r1 ? Bg1[b + 1u + sb] : make_uint2(0u, 0u);
            uint2 wu1 = ok_r1 ? Bu1[b + 1u + sb] : make_uint2(0u, 0u);

            #pragma unroll 1
            for (uint32_t kk2 = 0u; kk2 < 8u; kk2 += 2u) {
                const vFrag a0 = ld_f(s_A, r16, kk2);
                const vFrag bg = ld_f(s_Bg, n_warp, kk2);
                const vFrag bu = ld_f(s_Bu, n_warp, kk2);
                g0 = mma16(a0, bg, g0);
                u0 = mma16(a0, bu, u0);
                if (has_m1) {
                    const vFrag a1 = ld_f(s_A, 16u + r16, kk2);
                    g1 = mma16(a1, bg, g1);
                    u1 = mma16(a1, bu, u1);
                }
            }
            __syncthreads();
            s_A[a_tok0][a_u4 ^ sw_a0] = xa0;
            if (has_m1) s_A[a_tok0 + 16u][a_u4 ^ sw_a0] = xa1;
            deq_gu(row_g, hg0, wg0, hu0, wu0, ok_r0);
            deq_gu(row_g + 32u, hg1, wg1, hu1, wu1, ok_r1);
            __syncthreads();
        }

        // Epilogue WMMA
        #pragma unroll 1
        for (uint32_t kk2 = 0u; kk2 < 8u; kk2 += 2u) {
            const vFrag a0 = ld_f(s_A, r16, kk2);
            const vFrag bg = ld_f(s_Bg, n_warp, kk2);
            const vFrag bu = ld_f(s_Bu, n_warp, kk2);
            g0 = mma16(a0, bg, g0);
            u0 = mma16(a0, bu, u0);
            if (has_m1) {
                const vFrag a1 = ld_f(s_A, 16u + r16, kk2);
                g1 = mma16(a1, bg, g1);
                u1 = mma16(a1, bu, u1);
            }
        }

        if (gn_out < FF) {
            auto emit = [&](uint32_t m_idx, float gv, float uv) {
                const float ag = gelu
                    ? (0.5f * gv * (1.0f + tanhf(0.7978845608f * (gv + 0.044715f * gv * gv * gv))))
                    : (gv / (1.0f + expf(-gv)));
                ActHalf[static_cast<std::size_t>(s_pair[m_idx]) * FF + gn_out] =
                    static_cast<__fp16>(fminf(fmaxf(ag * uv, -65504.0f), 65504.0f));
            };
            #pragma unroll
            for (uint32_t ei = 0u; ei < 8u; ++ei) {
#if SI_HIP_HAS_RDNA4_WMMA
                const uint32_t m0 = half_w * 8u + ei;
#else
                const uint32_t m0 = 2u * ei + half_w;
#endif
                if (m0 < cnt) emit(m0, g0[ei], u0[ei]);
            }
            if (has_m1) {
                #pragma unroll
                for (uint32_t ei = 0u; ei < 8u; ++ei) {
#if SI_HIP_HAS_RDNA4_WMMA
                    const uint32_t m1 = 16u + half_w * 8u + ei;
#else
                    const uint32_t m1 = 16u + 2u * ei + half_w;
#endif
                    if (m1 < cnt) emit(m1, g1[ei], u1[ei]);
                }
            }
        }
        __syncthreads();
    }
#else
    (void)X_f16; (void)ExpOff; (void)SortedPair; (void)GateExps; (void)UpExps; (void)ActHalf;
    (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes; (void)gelu;
    (void)SlotMap; (void)ActiveExps; (void)HostGateExps; (void)HostUpExps;
#endif
}

__global__ void __launch_bounds__(128, 4)
k_moe_grouped_down_scatter_nvfp4_wmma_rdna3(const uint4* __restrict__ ActHalf,
                                            const uint32_t* __restrict__ ExpOff,
                                            const int32_t* __restrict__ SortedPair,
                                            const float* __restrict__ TopWeights,
                                            const uint8_t* __restrict__ DownExps,
                                            float* __restrict__ Out,
                                            uint32_t H, uint32_t FF, uint32_t top_k,
                                            std::size_t row_bytes, std::size_t exp_bytes,
                                            const int32_t* __restrict__ SlotMap = nullptr,
                                            const int32_t* __restrict__ ActiveExps = nullptr,
                                            const uint8_t* __restrict__ HostDownExps = nullptr) {
#if SI_HIP_HAS_RDNA3_WMMA || SI_HIP_HAS_RDNA4_WMMA
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    using v8f  = float  __attribute__((ext_vector_type(8)));

    const int32_t raw_e = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_e < 0) return;
    const uint32_t e = static_cast<uint32_t>(raw_e);
    const uint32_t beg = ExpOff[e];
    const uint32_t end = ExpOff[e + 1u];
    if (beg >= end) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t r16    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t n0     = blockIdx.x * 64u;
    if (n0 >= H) return;

    const uint8_t* d_base = DownExps;
    int32_t slot = static_cast<int32_t>(e);
    if (SlotMap != nullptr) {
        slot = SlotMap[e];
        if (slot < 0) {
            if (!HostDownExps) return;
            d_base = HostDownExps;
            slot = static_cast<int32_t>(e);
        }
    }
    const uint8_t* d_exp = d_base + static_cast<std::size_t>(slot) * exp_bytes;
    const uint32_t nb64  = FF >> 6u;
    const uint32_t ff8   = FF >> 3u;

    __shared__ alignas(16) uint4 s_A[32][8];   // 4,096 B
    __shared__ alignas(16) uint4 s_B[64][8];   // 8,192 B -> Total 12,288 B (4 WGs/CU!)
    __shared__ int32_t  s_pair[32];
    __shared__ uint32_t s_tok[32];
    __shared__ float    s_w[32];

    const uint32_t sb     = lane & 3u;
    const uint32_t grp0   = lane & ~3u;
    const uint32_t row_g  = tid >> 2u;
    const uint32_t a_tok0 = tid >> 3u;
    const uint32_t a_u4   = tid & 7u;
    const uint32_t sw_a0  = a_tok0 & 7u;
    const uint32_t sw_b   = row_g & 7u;
    const uint32_t sw_r   = r16 & 7u;

#if SI_HIP_HAS_RDNA4_WMMA
    using vFrag = __fp16 __attribute__((ext_vector_type(8)));
    auto ld_f = [&](const uint4 sm[][8], uint32_t row, uint32_t kk2) -> vFrag {
        union { uint4 v; vFrag f; } u;
        u.v = sm[row][(kk2 + half_w) ^ sw_r];
        return u.f;
    };
    auto mma16 = [](vFrag a, vFrag b, v8f c) -> v8f {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    };
#else
    using vFrag = __fp16 __attribute__((ext_vector_type(16)));
    auto ld_f = [&](const uint4 sm[][8], uint32_t row, uint32_t kk2) -> vFrag {
        union { uint4 v[2]; vFrag f; } u;
        u.v[0] = sm[row][(kk2 + 0u) ^ sw_r];
        u.v[1] = sm[row][(kk2 + 1u) ^ sw_r];
        return u.f;
    };
    auto mma16 = [](vFrag a, vFrag b, v8f c) -> v8f {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    };
#endif

    const uint32_t gn_r0 = n0 + row_g;
    const uint32_t gn_r1 = n0 + row_g + 32u;
    const bool ok_r0 = (gn_r0 < H);
    const bool ok_r1 = (gn_r1 < H);
    const uint2* Bd0 = ok_r0 ? reinterpret_cast<const uint2*>(d_exp + static_cast<std::size_t>(gn_r0) * row_bytes) : nullptr;
    const uint2* Bd1 = ok_r1 ? reinterpret_cast<const uint2*>(d_exp + static_cast<std::size_t>(gn_r1) * row_bytes) : nullptr;

    auto deq_d = [&](uint32_t rr, uint2 hd, uint2 wd, bool ok) {
        const uint32_t c0 = (sb * 2u + 0u) ^ sw_b;
        const uint32_t c1 = (sb * 2u + 1u) ^ sw_b;
        if (!ok) {
            s_B[rr][c0] = make_uint4(0u, 0u, 0u, 0u); s_B[rr][c1] = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const __fp16 es = static_cast<__fp16>(
            __uint_as_float(si_shfl32_u32(hd.x, static_cast<int>(grp0))) *
            si_nvfp4_e4m3_pos_f32((si_shfl32_u32(hd.y, static_cast<int>(grp0)) >> (sb * 8u)) & 0x7Fu));
        const v2hf hsc = {es, es};
        auto mul_u = [&](uint32_t u) -> uint32_t {
            union { uint32_t i; v2hf f; } c; c.i = u; c.f = c.f * hsc; return c.i;
        };
        uint32_t q0, q1, q2, q3;
        si_nvfp4_w8_to_h2u32x4(wd.x, q0, q1, q2, q3);
        s_B[rr][c0] = make_uint4(mul_u(q0), mul_u(q1), mul_u(q2), mul_u(q3));
        si_nvfp4_w8_to_h2u32x4(wd.y, q0, q1, q2, q3);
        s_B[rr][c1] = make_uint4(mul_u(q0), mul_u(q1), mul_u(q2), mul_u(q3));
    };

    const uint32_t n_warp = warp * 16u + r16;
    const uint32_t gn_out = n0 + n_warp;

    for (uint32_t pb = beg; pb < end; pb += 32u) {
        const uint32_t cnt = (end - pb < 32u) ? (end - pb) : 32u;
        const bool has_m1 = (cnt > 16u);
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_pair[tid] = pr;
            s_tok[tid]  = static_cast<uint32_t>(pr) / top_k;
            s_w[tid]    = TopWeights[pr];
        }
        __syncthreads();

        v8f d0 = {0,0,0,0,0,0,0,0}, d1 = {0,0,0,0,0,0,0,0};
        const bool a0_ok = (a_tok0 < cnt);
        const bool a1_ok = (has_m1 && (a_tok0 + 16u < cnt));
        const std::size_t a0_base = a0_ok ? (static_cast<std::size_t>(s_pair[a_tok0]) * ff8 + a_u4) : 0u;
        const std::size_t a1_base = a1_ok ? (static_cast<std::size_t>(s_pair[a_tok0 + 16u]) * ff8 + a_u4) : 0u;

        // Prologue: blk = 0
        {
            uint4 xa0 = a0_ok ? ActHalf[a0_base] : make_uint4(0u, 0u, 0u, 0u);
            uint4 xa1 = a1_ok ? ActHalf[a1_base] : make_uint4(0u, 0u, 0u, 0u);
            uint2 h0 = (ok_r0 && sb == 0u) ? Bd0[0] : make_uint2(0u, 0u);
            uint2 w0 = ok_r0 ? Bd0[1u + sb] : make_uint2(0u, 0u);
            uint2 h1 = (ok_r1 && sb == 0u) ? Bd1[0] : make_uint2(0u, 0u);
            uint2 w1 = ok_r1 ? Bd1[1u + sb] : make_uint2(0u, 0u);
            s_A[a_tok0][a_u4 ^ sw_a0] = xa0;
            if (has_m1) s_A[a_tok0 + 16u][a_u4 ^ sw_a0] = xa1;
            deq_d(row_g, h0, w0, ok_r0);
            deq_d(row_g + 32u, h1, w1, ok_r1);
        }
        __syncthreads();

        for (uint32_t blk = 1u; blk < nb64; ++blk) {
            const uint32_t b = blk * 5u;
            uint4 xa0 = a0_ok ? ActHalf[a0_base + (blk << 3u)] : make_uint4(0u, 0u, 0u, 0u);
            uint4 xa1 = a1_ok ? ActHalf[a1_base + (blk << 3u)] : make_uint4(0u, 0u, 0u, 0u);
            uint2 h0 = (ok_r0 && sb == 0u) ? Bd0[b] : make_uint2(0u, 0u);
            uint2 w0 = ok_r0 ? Bd0[b + 1u + sb] : make_uint2(0u, 0u);
            uint2 h1 = (ok_r1 && sb == 0u) ? Bd1[b] : make_uint2(0u, 0u);
            uint2 w1 = ok_r1 ? Bd1[b + 1u + sb] : make_uint2(0u, 0u);

            #pragma unroll 1
            for (uint32_t kk2 = 0u; kk2 < 8u; kk2 += 2u) {
                const vFrag bd = ld_f(s_B, n_warp, kk2);
                d0 = mma16(ld_f(s_A, r16, kk2), bd, d0);
                if (has_m1) {
                    d1 = mma16(ld_f(s_A, 16u + r16, kk2), bd, d1);
                }
            }
            __syncthreads();
            s_A[a_tok0][a_u4 ^ sw_a0] = xa0;
            if (has_m1) s_A[a_tok0 + 16u][a_u4 ^ sw_a0] = xa1;
            deq_d(row_g, h0, w0, ok_r0);
            deq_d(row_g + 32u, h1, w1, ok_r1);
            __syncthreads();
        }

        // Epilogue WMMA
        #pragma unroll 1
        for (uint32_t kk2 = 0u; kk2 < 8u; kk2 += 2u) {
            const vFrag bd = ld_f(s_B, n_warp, kk2);
            d0 = mma16(ld_f(s_A, r16, kk2), bd, d0);
            if (has_m1) {
                d1 = mma16(ld_f(s_A, 16u + r16, kk2), bd, d1);
            }
        }

        if (gn_out < H) {
            #pragma unroll
            for (uint32_t ei = 0u; ei < 8u; ++ei) {
#if SI_HIP_HAS_RDNA4_WMMA
                const uint32_t m0 = half_w * 8u + ei;
#else
                const uint32_t m0 = 2u * ei + half_w;
#endif
                if (m0 < cnt) {
                    atomicAdd(&Out[static_cast<std::size_t>(s_tok[m0]) * H + gn_out], s_w[m0] * d0[ei]);
                }
            }
            if (has_m1) {
                #pragma unroll
                for (uint32_t ei = 0u; ei < 8u; ++ei) {
#if SI_HIP_HAS_RDNA4_WMMA
                    const uint32_t m1 = 16u + half_w * 8u + ei;
#else
                    const uint32_t m1 = 16u + 2u * ei + half_w;
#endif
                    if (m1 < cnt) {
                        atomicAdd(&Out[static_cast<std::size_t>(s_tok[m1]) * H + gn_out], s_w[m1] * d1[ei]);
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    (void)ActHalf; (void)ExpOff; (void)SortedPair; (void)TopWeights; (void)DownExps; (void)Out;
    (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes;
    (void)SlotMap; (void)ActiveExps; (void)HostDownExps;
#endif
}
#endif // __HIPCC__

template <typename StreamT>
inline bool launch_moe_gate_up_act(DType dt, StreamT stream,
                                   const float* X, const RadGgmlQ8_1* XQ8,
                                   const int32_t* TopIds,
                                   const uint8_t* GateExps, const uint8_t* UpExps,
                                   float* Act, uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                                   bool gelu,
                                   const int32_t* SlotMap = nullptr,
                                   const uint8_t* HostGateExps = nullptr,
                                   const uint8_t* HostUpExps = nullptr) {
    const std::size_t rb = dtype_nbytes(dt, H);
    const std::size_t eb = static_cast<std::size_t>(FF) * rb;
    const dim3 grd((FF + 3u) / 4u, top_k, M);
    const uint32_t g_flag = gelu ? 1u : 0u;

    if (dt == DType::NVFP4 && (H & 63u) == 0u) {
        k_moe_gate_up_act_nvfp4<<<grd, 128u, 0, stream>>>(
            X, TopIds, GateExps, UpExps, Act, M, H, FF, top_k, rb, eb, g_flag, SlotMap, HostGateExps, HostUpExps);
        return true;
    }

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

    if (dt == DType::NVFP4 && (H & 63u) == 0u) {
        k_moe_single_proj_nvfp4<<<grd, 128u, 0, stream>>>(
            X, TopIds, Exps, OutBuf, GateIn, M, H, FF, top_k, rb, eb, fa, gf);
        return true;
    }

    const int rad_ty = dtype_to_rad_ggml(dt);
    if (rad_ty < 0) {
        uint32_t code = 0xFFFFFFFFu;
        if (dt == DType::F32) code = 0u;
        else if (dt == DType::F16) code = 1u;
        else if (dt == DType::BF16) code = 2u;
        else return false;
        k_moe_single_proj<RAD_GG_Q8_0, true><<<grd, 128u, 0, stream>>>(X, nullptr, TopIds, Exps, OutBuf, GateIn, M, H, FF, top_k, rb, eb, code, fa, gf);
        return true;
    }

#define SI_MOE_SP_CASE(ENUM) \
    case ENUM: \
        k_moe_single_proj<ENUM, false><<<grd, 128u, 0, stream>>>(\
            X, XQ8, TopIds, Exps, OutBuf, GateIn, M, H, FF, top_k, rb, eb, 0u, fa, gf); \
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
                                   float cap,
                                   const int32_t* SlotMap = nullptr,
                                   const uint8_t* HostUpExps = nullptr) {
    const std::size_t rb = dtype_nbytes(dt, H);
    const std::size_t eb = static_cast<std::size_t>(FF) * rb;
    const dim3 grd((FF + 3u) / 4u, top_k, M);
    if (dt == DType::NVFP4 && (H & 63u) == 0u) {
        k_moe_up_relu_sqr_nvfp4<<<grd, 128u, 0, stream>>>(
            X, TopIds, UpExps, Act, M, H, FF, top_k, rb, eb, cap, SlotMap, HostUpExps);
        return true;
    }
    if (dt == DType::MXFP4 && (H & 31u) == 0u) {
#if defined(__HIPCC__)
        if (H <= 4096u) {
            k_moe_up_relu_sqr_mxfp4_rdna3<<<grd, 128u, 0, stream>>>(
                X, TopIds, UpExps, Act, M, H, FF, top_k, rb, eb, cap, SlotMap, HostUpExps);
            return true;
        }
#endif
        if (XQ8 != nullptr) {
            k_moe_up_relu_sqr_mxfp4<<<grd, 128u, 0, stream>>>(
                XQ8, TopIds, UpExps, Act, M, H, FF, top_k, rb, eb, cap);
            return true;
        }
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
                                   uint32_t M, uint32_t H, uint32_t FF, uint32_t top_k,
                                   const int32_t* SlotMap = nullptr,
                                   const uint8_t* HostDownExps = nullptr) {
    const std::size_t rb = dtype_nbytes(dt, FF);
    const std::size_t eb = static_cast<std::size_t>(H) * rb;
    const dim3 grd((H + 3u) / 4u, M, 1u);

    if (dt == DType::NVFP4 && (FF & 63u) == 0u) {
        k_moe_down_reduce_nvfp4<<<grd, 128u, 0, stream>>>(
            Act, TopIds, TopWeights, DownExps, Out, M, H, FF, top_k, rb, eb, SlotMap, HostDownExps);
        return true;
    }

    if (dt == DType::MXFP4 && (FF & 31u) == 0u) {
#if defined(__HIPCC__)
        if (FF <= 4096u) {
            k_moe_down_reduce_mxfp4_rdna3<<<grd, 128u, 0, stream>>>(
                Act, TopIds, TopWeights, DownExps, Out, M, H, FF, top_k, rb, eb, SlotMap, HostDownExps);
            return true;
        }
#endif
        if (ActQ8 != nullptr) {
            k_moe_down_reduce_mxfp4<<<grd, 128u, 0, stream>>>(
                ActQ8, TopIds, TopWeights, DownExps, Out, M, H, FF, top_k, rb, eb);
            return true;
        }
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
// 4a-bis. RDNA3 Native FP16 WMMA Grouped MoE for GGML Quants (IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS)
// - Dynamic BM=32 (2x16 tokens) x BN=64 (4 Wave32s x 16 rows), low VGPR (<96) for high CU occupancy
// - Gate+Up: BK=32 (1 GGML unit), threads 0..63 unpack 64 Gate rows & 64..127 unpack 64 Up rows
//   in parallel using bit-exact 0x64006400 FP16 unpack (0 v_cvt!), LDS=13 KB -> 4 WGs/CU!
// - Down:    BK=64 (2 GGML units), threads 0..63 unpack unit 2*blk & 64..127 unpack unit 2*blk+1,
//   reads __fp16 ActHalf directly (0 k_quantize_q8_1(Act)!), LDS=14 KB -> 4 WGs/CU!
// ----------------------------------------------------------------------------
#if defined(__HIP_DEVICE_COMPILE__) &&     (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
template <int T>
__device__ __forceinline__ void si_ggml_w32_to_lds_fp16(const uint8_t* row_ptr, int unit, __fp16* dst32) {
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    RadGgmlW32Q8 w{};
    rad_ggml_unpack_w32_q8<T>(row_ptr, unit, &w);
    const __fp16 d0_h = static_cast<__fp16>(w.d0);
    const __fp16 d1_h = static_cast<__fp16>(w.d1);
    const v2hf hd0 = {d0_h, d0_h};
    const v2hf hd1 = {d1_h, d1_h};
    constexpr bool kHasMin = (T == RAD_GG_Q4_0 || T == RAD_GG_Q4_1 || T == RAD_GG_Q5_0 || T == RAD_GG_Q5_1 ||
                              T == RAD_GG_Q2_K || T == RAD_GG_Q3_K || T == RAD_GG_Q4_K || T == RAD_GG_Q5_K);
    const __fp16 m0_h = static_cast<__fp16>(w.m0);
    const __fp16 m1_h = static_cast<__fp16>(w.m1);
    const v2hf hm0 = {m0_h, m0_h};
    const v2hf hm1 = {m1_h, m1_h};
    const v2hf k1152 = {static_cast<__fp16>(1152.0f), static_cast<__fp16>(1152.0f)};
    auto* dst_u2 = reinterpret_cast<uint2*>(dst32);
    auto cvt_u32 = [](v2hf h) -> uint32_t {
        union { v2hf f; uint32_t u; } c; c.f = h; return c.u;
    };
    auto cvt_h2 = [](uint32_t u) -> v2hf {
        union { v2hf f; uint32_t u; } c; c.u = u; return c.f;
    };
    #pragma unroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t u = static_cast<uint32_t>(w.q[g]) ^ 0x80808080u;
        const uint32_t p01 = ((u & 0x000000FFu) | ((u & 0x0000FF00u) << 8u)) | 0x64006400u;
        const uint32_t p23 = (((u >> 16u) & 0x000000FFu) | ((u >> 8u) & 0x00FF0000u)) | 0x64006400u;
        const v2hf hd = (g < 4u) ? hd0 : hd1;
        if constexpr (kHasMin) {
            const v2hf hm = (g < 4u) ? hm0 : hm1;
            dst_u2[g] = make_uint2(cvt_u32((cvt_h2(p01) - k1152) * hd + hm),
                                   cvt_u32((cvt_h2(p23) - k1152) * hd + hm));
        } else {
            dst_u2[g] = make_uint2(cvt_u32((cvt_h2(p01) - k1152) * hd),
                                   cvt_u32((cvt_h2(p23) - k1152) * hd));
        }
    }
}
#endif

#if defined(__HIPCC__)
// Unaligned 32/64-bit global loads (RDNA3 supports hardware unaligned flat/global loads at full speed,
// avoiding 4x/8x global_load_ubyte expansion on 2-byte-aligned 74B IQ2_XS / 82B IQ2_S superblocks).
static __device__ __forceinline__ uint64_t si_ld_u64_unaligned(const uint8_t* p) {
    struct __attribute__((packed, aligned(1))) P64 { uint64_t v; };
    return reinterpret_cast<const P64*>(p)->v;
}
static __device__ __forceinline__ uint32_t si_ld_u32_unaligned(const uint8_t* p) {
    struct __attribute__((packed, aligned(1))) P32 { uint32_t v; };
    return reinterpret_cast<const P32*>(p)->v;
}

#if defined(__HIP_DEVICE_COMPILE__) &&     (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
static __device__ __forceinline__ void si_emit8_iq2_fp16(
    uint2* dst_u2, uint32_t l, uint64_t g, uint32_t sgn,
    __fp16 __attribute__((ext_vector_type(2))) hd) {
    using v2hf = __fp16 __attribute__((ext_vector_type(2)));
    auto cvt_u32 = [](v2hf h) -> uint32_t { union { v2hf f; uint32_t u; } c; c.f = h; return c.u; };
    auto cvt_h2  = [](uint32_t u) -> v2hf { union { v2hf f; uint32_t u; } c; c.u = u; return c.f; };
    const v2hf k1024 = {static_cast<__fp16>(1024.0f), static_cast<__fp16>(1024.0f)};
    const uint32_t g1 = static_cast<uint32_t>(g);
    const uint32_t g2 = static_cast<uint32_t>(g >> 32u);
    const uint32_t p01 = ((g1 & 0x000000FFu) | ((g1 & 0x0000FF00u) << 8u)) | 0x64006400u;
    const uint32_t p23 = (((g1 >> 16u) & 0x000000FFu) | ((g1 >> 8u) & 0x00FF0000u)) | 0x64006400u;
    const uint32_t p45 = ((g2 & 0x000000FFu) | ((g2 & 0x0000FF00u) << 8u)) | 0x64006400u;
    const uint32_t p67 = (((g2 >> 16u) & 0x000000FFu) | ((g2 >> 8u) & 0x00FF0000u)) | 0x64006400u;
    const uint32_t sm01 = ((sgn & 1u) << 15u) | ((sgn & 2u) << 30u);
    const uint32_t sm23 = ((sgn & 4u) << 13u) | ((sgn & 8u) << 28u);
    const uint32_t sgn_hi = sgn >> 4u;
    const uint32_t sm45 = ((sgn_hi & 1u) << 15u) | ((sgn_hi & 2u) << 30u);
    const uint32_t sm67 = ((sgn_hi & 4u) << 13u) | ((sgn_hi & 8u) << 28u);
    dst_u2[2u * l + 0u] = make_uint2(cvt_u32((cvt_h2(p01) - k1024) * hd) ^ sm01,
                                     cvt_u32((cvt_h2(p23) - k1024) * hd) ^ sm23);
    dst_u2[2u * l + 1u] = make_uint2(cvt_u32((cvt_h2(p45) - k1024) * hd) ^ sm45,
                                     cvt_u32((cvt_h2(p67) - k1024) * hd) ^ sm67);
}
#endif

// 256-thread (8 Wave32) BN=128 BK=32 RDNA3 WMMA Gate+Up+Act with LDS codebook s_grid (27.4-31.5 KB <= 32 KB -> 2 WGs/CU = 16 waves/CU)
// + unaligned 64-bit loads + 1-step software prefetch overlapping weight/X loads with WMMA!
template <int TG, int TU>
__global__ void __launch_bounds__(256, 2)
k_moe_grouped_gate_up_act_ggml_wmma_rdna3(const uint4* __restrict__ X_f16,
                                          const uint32_t* __restrict__ ExpOff,
                                          const int32_t* __restrict__ SortedPair,
                                          const uint8_t* __restrict__ GateExps,
                                          const uint8_t* __restrict__ UpExps,
                                          __fp16* __restrict__ ActHalf,
                                          uint32_t H, uint32_t FF, uint32_t top_k,
                                          std::size_t g_rb, std::size_t g_eb,
                                          std::size_t u_rb, std::size_t u_eb, uint32_t gelu,
                                          const int32_t* __restrict__ ActiveExps = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) &&     (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));
    using v2hf  = __fp16 __attribute__((ext_vector_type(2)));

    const int32_t raw_e = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_e < 0) return;
    const uint32_t e   = static_cast<uint32_t>(raw_e);
    const uint32_t beg = ExpOff[e];
    const uint32_t end = ExpOff[e + 1u];
    if (beg >= end) return;

    const uint32_t n0 = blockIdx.x * 128u;
    if (n0 >= FF) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;   // 0..7 (8 warps x 16 rows = 128 rows)
    const uint32_t lane   = tid & 31u;
    const uint32_t r16    = lane & 15u;
    const uint32_t half_w = lane >> 4u;

    const uint8_t* g_exp = GateExps + static_cast<std::size_t>(e) * g_eb;
    const uint8_t* u_exp = UpExps   + static_cast<std::size_t>(e) * u_eb;
    const uint32_t n_u   = H >> 5u;
    const uint32_t h8    = H >> 3u;

    constexpr uint32_t kStr = 40u;
    __shared__ alignas(16) __fp16 s_A[32][kStr];
    __shared__ alignas(16) __fp16 s_Bg[128][kStr];
    __shared__ alignas(16) __fp16 s_Bu[128][kStr];
    __shared__ int32_t  s_pair[32];
    __shared__ uint32_t s_tok[32];
    constexpr bool kFastIQ2XS = (TG == RAD_GG_IQ2_XS && TU == RAD_GG_IQ2_XS);
    constexpr bool kFastIQ2S  = (TG == RAD_GG_IQ2_S  && TU == RAD_GG_IQ2_S);
    constexpr uint32_t kGridN = kFastIQ2XS ? 512u : (kFastIQ2S ? 1024u : 1u);
    __shared__ uint64_t s_grid[kGridN];
    if constexpr (kFastIQ2XS) {
        s_grid[tid]        = rad_ggml_tbl::rad_ggml_iq2xs_grid[tid];
        s_grid[tid + 256u] = rad_ggml_tbl::rad_ggml_iq2xs_grid[tid + 256u];
    } else if constexpr (kFastIQ2S) {
        #pragma unroll
        for (uint32_t gi = tid; gi < 1024u; gi += 256u) s_grid[gi] = rad_ggml_tbl::rad_ggml_iq2s_grid[gi];
    }

    const uint32_t a_tok = tid >> 2u;   // valid for tid < 128: 0..31
    const uint32_t a_u4  = tid & 3u;    // 0..3
    const uint32_t b_row = tid & 127u;  // 0..127
    const uint32_t is_up = tid >> 7u;   // 0=Gate, 1=Up
    const uint32_t gn_ld = n0 + b_row;
    const uint8_t* w_ld_ptr = (gn_ld < FF)
        ? (is_up ? (u_exp + static_cast<std::size_t>(gn_ld) * u_rb)
                 : (g_exp + static_cast<std::size_t>(gn_ld) * g_rb))
        : nullptr;

    auto ld_frag_u2 = [](const __fp16* p) -> v16hf {
        union { uint2 v[4]; v16hf f; } u;
        const auto* p2 = reinterpret_cast<const uint2*>(p);
        u.v[0] = p2[0]; u.v[1] = p2[1]; u.v[2] = p2[2]; u.v[3] = p2[3];
        return u.f;
    };

    const uint32_t n_warp = warp * 16u + r16;
    const uint32_t gn_out = n0 + n_warp;

    for (uint32_t pb = beg; pb < end; pb += 32u) {
        const uint32_t cnt = (end - pb < 32u) ? (end - pb) : 32u;
        const bool has_m1 = (cnt > 16u);
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_pair[tid] = pr;
            s_tok[tid]  = static_cast<uint32_t>(pr) / top_k;
        }
        __syncthreads();

        v8f g0 = {0,0,0,0,0,0,0,0}, g1 = {0,0,0,0,0,0,0,0};
        v8f u0 = {0,0,0,0,0,0,0,0}, u1 = {0,0,0,0,0,0,0,0};

        const uint32_t a_row_tok = (tid < 128u && a_tok < cnt) ? s_tok[a_tok] : 0u;
        uint4 a_cur = make_uint4(0u, 0u, 0u, 0u);
        float d_cache = 0.0f;
        uint64_t sc_cache = 0u, qh_cache = 0u, q64_cur = 0u;
        uint32_t qlo_cur = 0u, qsgn_cur = 0u;

        if constexpr (kFastIQ2XS || kFastIQ2S) {
            if (tid < 128u && a_tok < cnt) {
                a_cur = X_f16[static_cast<std::size_t>(a_row_tok) * h8 + a_u4];
            }
            if (w_ld_ptr) {
                d_cache = rad_ggml_f16_to_f32(*reinterpret_cast<const uint16_t*>(w_ld_ptr)) * 0.25f;
                if constexpr (kFastIQ2XS) {
                    sc_cache = si_ld_u64_unaligned(w_ld_ptr + 66u);
                    q64_cur  = si_ld_u64_unaligned(w_ld_ptr + 2u);
                } else {
                    qh_cache = si_ld_u64_unaligned(w_ld_ptr + 66u);
                    sc_cache = si_ld_u64_unaligned(w_ld_ptr + 74u);
                    qlo_cur  = si_ld_u32_unaligned(w_ld_ptr + 2u);
                    qsgn_cur = si_ld_u32_unaligned(w_ld_ptr + 34u);
                }
            }
        }

        for (uint32_t u = 0u; u < n_u; ++u) {
            if constexpr (kFastIQ2XS || kFastIQ2S) {
                if (tid < 128u) {
                    if (a_tok < cnt) {
                        *reinterpret_cast<uint4*>(&s_A[a_tok][a_u4 << 3u]) = a_cur;
                    } else if (a_tok < 16u || has_m1) {
                        *reinterpret_cast<uint4*>(&s_A[a_tok][a_u4 << 3u]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (w_ld_ptr) {
                    const uint32_t uu = u & 7u;
                    const uint32_t sc = static_cast<uint32_t>((sc_cache >> (8u * uu)) & 0xFFu);
                    const __fp16 h0 = static_cast<__fp16>(d_cache * (0.5f + static_cast<float>(sc & 0xFu)));
                    const __fp16 h1 = static_cast<__fp16>(d_cache * (0.5f + static_cast<float>(sc >> 4u)));
                    const v2hf hd0 = {h0, h0}, hd1 = {h1, h1};
                    auto* dst_u2 = reinterpret_cast<uint2*>(is_up ? &s_Bu[b_row][0] : &s_Bg[b_row][0]);
                    if constexpr (kFastIQ2XS) {
                        const uint32_t q01 = static_cast<uint32_t>(q64_cur);
                        const uint32_t q23 = static_cast<uint32_t>(q64_cur >> 32u);
                        const uint32_t qa[4] = {q01 & 0xFFFFu, q01 >> 16u, q23 & 0xFFFFu, q23 >> 16u};
                        #pragma unroll
                        for (uint32_t l = 0u; l < 4u; ++l) {
                            const uint32_t q = qa[l];
                            const uint32_t s7 = q >> 9u;
                            const uint32_t sgn = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7u);
                            si_emit8_iq2_fp16(dst_u2, l, s_grid[q & 511u], sgn, (l < 2u) ? hd0 : hd1);
                        }
                    } else {
                        const uint32_t qh = static_cast<uint32_t>((qh_cache >> (8u * uu)) & 0xFFu);
                        #pragma unroll
                        for (uint32_t l = 0u; l < 4u; ++l) {
                            const uint32_t idx = ((qlo_cur >> (8u * l)) & 0xFFu) | ((qh << (8u - 2u * l)) & 0x300u);
                            const uint32_t sgn = (qsgn_cur >> (8u * l)) & 0xFFu;
                            si_emit8_iq2_fp16(dst_u2, l, s_grid[idx], sgn, (l < 2u) ? hd0 : hd1);
                        }
                    }
                } else {
                    auto* dst4 = reinterpret_cast<uint4*>(is_up ? &s_Bu[b_row][0] : &s_Bg[b_row][0]);
                    dst4[0] = make_uint4(0u, 0u, 0u, 0u); dst4[1] = make_uint4(0u, 0u, 0u, 0u);
                    dst4[2] = make_uint4(0u, 0u, 0u, 0u); dst4[3] = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                if (tid < 128u) {
                    if (a_tok < cnt) {
                        *reinterpret_cast<uint4*>(&s_A[a_tok][a_u4 << 3u]) =
                            X_f16[static_cast<std::size_t>(a_row_tok) * h8 + (u << 2u) + a_u4];
                    } else if (a_tok < 16u || has_m1) {
                        *reinterpret_cast<uint4*>(&s_A[a_tok][a_u4 << 3u]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (w_ld_ptr) {
                    if (is_up) si_ggml_w32_to_lds_fp16<TU>(w_ld_ptr, static_cast<int>(u), &s_Bu[b_row][0]);
                    else       si_ggml_w32_to_lds_fp16<TG>(w_ld_ptr, static_cast<int>(u), &s_Bg[b_row][0]);
                } else {
                    auto* dst4 = reinterpret_cast<uint4*>(is_up ? &s_Bu[b_row][0] : &s_Bg[b_row][0]);
                    dst4[0] = make_uint4(0u, 0u, 0u, 0u); dst4[1] = make_uint4(0u, 0u, 0u, 0u);
                    dst4[2] = make_uint4(0u, 0u, 0u, 0u); dst4[3] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            if constexpr (kFastIQ2XS || kFastIQ2S) {
                const uint32_t un = u + 1u;
                if (un < n_u) {
                    if (tid < 128u && a_tok < cnt) {
                        a_cur = X_f16[static_cast<std::size_t>(a_row_tok) * h8 + (un << 2u) + a_u4];
                    }
                    if (w_ld_ptr) {
                        const uint32_t blkn = un >> 3u;
                        const uint32_t uun  = un & 7u;
                        if constexpr (kFastIQ2XS) {
                            const uint8_t* bn = w_ld_ptr + static_cast<std::size_t>(blkn) * 74u;
                            if (uun == 0u) {
                                d_cache  = rad_ggml_f16_to_f32(*reinterpret_cast<const uint16_t*>(bn)) * 0.25f;
                                sc_cache = si_ld_u64_unaligned(bn + 66u);
                            }
                            q64_cur = si_ld_u64_unaligned(bn + 2u + 8u * uun);
                        } else {
                            const uint8_t* bn = w_ld_ptr + static_cast<std::size_t>(blkn) * 82u;
                            if (uun == 0u) {
                                d_cache  = rad_ggml_f16_to_f32(*reinterpret_cast<const uint16_t*>(bn)) * 0.25f;
                                qh_cache = si_ld_u64_unaligned(bn + 66u);
                                sc_cache = si_ld_u64_unaligned(bn + 74u);
                            }
                            qlo_cur  = si_ld_u32_unaligned(bn + 2u + 4u * uun);
                            qsgn_cur = si_ld_u32_unaligned(bn + 34u + 4u * uun);
                        }
                    }
                }
            }

            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                const v16hf bg = ld_frag_u2(&s_Bg[n_warp][ks]);
                const v16hf bu = ld_frag_u2(&s_Bu[n_warp][ks]);
                {
                    const v16hf a0 = ld_frag_u2(&s_A[r16][ks]);
                    g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, g0);
                    u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, u0);
                }
                if (has_m1) {
                    const v16hf a1 = ld_frag_u2(&s_A[16u + r16][ks]);
                    g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg, g1);
                    u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu, u1);
                }
            }
            __syncthreads();
        }

        if (gn_out < FF) {
            if (!gelu) {
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t m0 = i * 2u + half_w;
                    if (m0 < cnt) {
                        const float gv = g0[i];
                        ActHalf[static_cast<std::size_t>(s_pair[m0]) * FF + gn_out] =
                            static_cast<__fp16>((gv * __frcp_rn(1.0f + __expf(-gv))) * u0[i]);
                    }
                }
                if (has_m1) {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const uint32_t m1 = 16u + i * 2u + half_w;
                        if (m1 < cnt) {
                            const float gv = g1[i];
                            ActHalf[static_cast<std::size_t>(s_pair[m1]) * FF + gn_out] =
                                static_cast<__fp16>((gv * __frcp_rn(1.0f + __expf(-gv))) * u1[i]);
                        }
                    }
                }
            } else {
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t m0 = i * 2u + half_w;
                    if (m0 < cnt) {
                        const float gv = g0[i];
                        const float x2 = 2.0f * kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv);
                        const float th = 1.0f - 2.0f * __frcp_rn(1.0f + __expf(x2));
                        ActHalf[static_cast<std::size_t>(s_pair[m0]) * FF + gn_out] =
                            static_cast<__fp16>(0.5f * gv * (1.0f + th) * u0[i]);
                    }
                    if (has_m1) {
                        const uint32_t m1 = 16u + m0;
                        if (m1 < cnt) {
                            const float gv = g1[i];
                            const float x2 = 2.0f * kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv);
                            const float th = 1.0f - 2.0f * __frcp_rn(1.0f + __expf(x2));
                            ActHalf[static_cast<std::size_t>(s_pair[m1]) * FF + gn_out] =
                                static_cast<__fp16>(0.5f * gv * (1.0f + th) * u1[i]);
                        }
                    }
                }
            }
        }
    }
#else
    (void)X_f16; (void)ExpOff; (void)SortedPair; (void)GateExps; (void)UpExps; (void)ActHalf;
    (void)H; (void)FF; (void)top_k; (void)g_rb; (void)g_eb; (void)u_rb; (void)u_eb; (void)gelu; (void)ActiveExps;
#endif
}

// 256-thread (8 Wave32) BN=128 BK=64 RDNA3 WMMA Down+Scatter with LDS codebook s_grid (31.6 KB <= 32 KB -> 2 WGs/CU)
// + grid-stride N-tile loop (amortizing s_grid 4x) + unaligned 32/64-bit loads + 1-step software prefetch!
template <int TD>
__global__ void __launch_bounds__(256, 2)
k_moe_grouped_down_scatter_ggml_wmma_rdna3(const uint4* __restrict__ ActHalf,
                                           const uint32_t* __restrict__ ExpOff,
                                           const int32_t* __restrict__ SortedPair,
                                           const float* __restrict__ TopWeights,
                                           const uint8_t* __restrict__ DownExps,
                                           float* __restrict__ Out,
                                           uint32_t H, uint32_t FF, uint32_t top_k,
                                           std::size_t row_bytes, std::size_t exp_bytes,
                                           const int32_t* __restrict__ ActiveExps = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) &&     (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));
    using v2hf  = __fp16 __attribute__((ext_vector_type(2)));

    const int32_t raw_e = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_e < 0) return;
    const uint32_t e   = static_cast<uint32_t>(raw_e);
    const uint32_t beg = ExpOff[e];
    const uint32_t end = ExpOff[e + 1u];
    if (beg >= end) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t r16    = lane & 15u;
    const uint32_t half_w = lane >> 4u;

    const uint8_t* d_exp = DownExps + static_cast<std::size_t>(e) * exp_bytes;
    const uint32_t nb64  = FF >> 6u;
    const uint32_t ff8   = FF >> 3u;

    constexpr uint32_t kStr = 72u;
    __shared__ alignas(16) __fp16 s_A[32][kStr];
    __shared__ alignas(16) __fp16 s_B[128][kStr];
    __shared__ int32_t  s_pair[32];
    __shared__ uint32_t s_tok[32];
    __shared__ float    s_w[32];
    constexpr bool kFastIQ2XS = (TD == RAD_GG_IQ2_XS);
    constexpr bool kFastIQ2S  = (TD == RAD_GG_IQ2_S);
    constexpr uint32_t kGridN = kFastIQ2XS ? 512u : (kFastIQ2S ? 1024u : 1u);
    __shared__ uint64_t s_grid[kGridN];
    if constexpr (kFastIQ2XS) {
        s_grid[tid]        = rad_ggml_tbl::rad_ggml_iq2xs_grid[tid];
        s_grid[tid + 256u] = rad_ggml_tbl::rad_ggml_iq2xs_grid[tid + 256u];
    } else if constexpr (kFastIQ2S) {
        #pragma unroll
        for (uint32_t gi = tid; gi < 1024u; gi += 256u) s_grid[gi] = rad_ggml_tbl::rad_ggml_iq2s_grid[gi];
    }

    const uint32_t a_tok  = tid >> 3u;  // 0..31 (all 32 tokens loaded in 1 uint4/thread!)
    const uint32_t a_u4   = tid & 7u;   // 0..7  (8 x 8 fp16 = 64 fp16)
    const uint32_t b_row  = tid & 127u; // 0..127
    const uint32_t b_half = tid >> 7u;  // 0 or 1 (2 units of 32 elems in parallel!)

    auto ld_frag_u2 = [](const __fp16* p) -> v16hf {
        union { uint2 v[4]; v16hf f; } u;
        const auto* p2 = reinterpret_cast<const uint2*>(p);
        u.v[0] = p2[0]; u.v[1] = p2[1]; u.v[2] = p2[2]; u.v[3] = p2[3];
        return u.f;
    };

    const uint32_t n_warp = warp * 16u + r16;

    for (uint32_t pb = beg; pb < end; pb += 32u) {
        const uint32_t cnt = (end - pb < 32u) ? (end - pb) : 32u;
        const bool has_m1 = (cnt > 16u);
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_pair[tid] = pr;
            s_tok[tid]  = static_cast<uint32_t>(pr) / top_k;
            s_w[tid]    = TopWeights[pr];
        }
        __syncthreads();
        const int32_t a_pr = (a_tok < cnt) ? s_pair[a_tok] : 0;

        for (uint32_t n0 = blockIdx.x * 128u; n0 < H; n0 += gridDim.x * 128u) {
            const uint32_t gn_ld  = n0 + b_row;
            const uint8_t* w_ld_ptr = (gn_ld < H) ? (d_exp + static_cast<std::size_t>(gn_ld) * row_bytes) : nullptr;
            const uint32_t gn_out = n0 + n_warp;

            v8f d0 = {0,0,0,0,0,0,0,0}, d1 = {0,0,0,0,0,0,0,0};
            uint4 a_cur = make_uint4(0u, 0u, 0u, 0u);
            float d_cache = 0.0f;
            uint64_t sc_cache = 0u, qh_cache = 0u, q64_cur = 0u;
            uint32_t qlo_cur = 0u, qsgn_cur = 0u;

            if constexpr (kFastIQ2XS || kFastIQ2S) {
                if (a_tok < cnt) a_cur = ActHalf[static_cast<std::size_t>(a_pr) * ff8 + a_u4];
                if (w_ld_ptr) {
                    d_cache = rad_ggml_f16_to_f32(*reinterpret_cast<const uint16_t*>(w_ld_ptr)) * 0.25f;
                    if constexpr (kFastIQ2XS) {
                        sc_cache = si_ld_u64_unaligned(w_ld_ptr + 66u);
                        q64_cur  = si_ld_u64_unaligned(w_ld_ptr + 2u + 8u * b_half);
                    } else {
                        qh_cache = si_ld_u64_unaligned(w_ld_ptr + 66u);
                        sc_cache = si_ld_u64_unaligned(w_ld_ptr + 74u);
                        qlo_cur  = si_ld_u32_unaligned(w_ld_ptr + 2u + 4u * b_half);
                        qsgn_cur = si_ld_u32_unaligned(w_ld_ptr + 34u + 4u * b_half);
                    }
                }
            }

            for (uint32_t blk = 0u; blk < nb64; ++blk) {
                if constexpr (kFastIQ2XS || kFastIQ2S) {
                    if (a_tok < cnt) {
                        *reinterpret_cast<uint4*>(&s_A[a_tok][a_u4 << 3u]) = a_cur;
                    } else if (a_tok < 16u || has_m1) {
                        *reinterpret_cast<uint4*>(&s_A[a_tok][a_u4 << 3u]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    if (w_ld_ptr) {
                        const uint32_t uu = ((blk << 1u) + b_half) & 7u;
                        const uint32_t sc = static_cast<uint32_t>((sc_cache >> (8u * uu)) & 0xFFu);
                        const __fp16 h0 = static_cast<__fp16>(d_cache * (0.5f + static_cast<float>(sc & 0xFu)));
                        const __fp16 h1 = static_cast<__fp16>(d_cache * (0.5f + static_cast<float>(sc >> 4u)));
                        const v2hf hd0 = {h0, h0}, hd1 = {h1, h1};
                        auto* dst_u2 = reinterpret_cast<uint2*>(&s_B[b_row][b_half << 5u]);
                        if constexpr (kFastIQ2XS) {
                            const uint32_t q01 = static_cast<uint32_t>(q64_cur);
                            const uint32_t q23 = static_cast<uint32_t>(q64_cur >> 32u);
                            const uint32_t qa[4] = {q01 & 0xFFFFu, q01 >> 16u, q23 & 0xFFFFu, q23 >> 16u};
                            #pragma unroll
                            for (uint32_t l = 0u; l < 4u; ++l) {
                                const uint32_t q = qa[l];
                                const uint32_t s7 = q >> 9u;
                                const uint32_t sgn = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7u);
                                si_emit8_iq2_fp16(dst_u2, l, s_grid[q & 511u], sgn, (l < 2u) ? hd0 : hd1);
                            }
                        } else {
                            const uint32_t qh = static_cast<uint32_t>((qh_cache >> (8u * uu)) & 0xFFu);
                            #pragma unroll
                            for (uint32_t l = 0u; l < 4u; ++l) {
                                const uint32_t idx = ((qlo_cur >> (8u * l)) & 0xFFu) | ((qh << (8u - 2u * l)) & 0x300u);
                                const uint32_t sgn = (qsgn_cur >> (8u * l)) & 0xFFu;
                                si_emit8_iq2_fp16(dst_u2, l, s_grid[idx], sgn, (l < 2u) ? hd0 : hd1);
                            }
                        }
                    } else {
                        auto* dst4 = reinterpret_cast<uint4*>(&s_B[b_row][b_half << 5u]);
                        dst4[0] = make_uint4(0u, 0u, 0u, 0u); dst4[1] = make_uint4(0u, 0u, 0u, 0u);
                        dst4[2] = make_uint4(0u, 0u, 0u, 0u); dst4[3] = make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    if (a_tok < cnt) {
                        *reinterpret_cast<uint4*>(&s_A[a_tok][a_u4 << 3u]) =
                            ActHalf[static_cast<std::size_t>(a_pr) * ff8 + (blk << 3u) + a_u4];
                    } else if (a_tok < 16u || has_m1) {
                        *reinterpret_cast<uint4*>(&s_A[a_tok][a_u4 << 3u]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    if (w_ld_ptr) {
                        si_ggml_w32_to_lds_fp16<TD>(w_ld_ptr, static_cast<int>((blk << 1u) + b_half), &s_B[b_row][b_half << 5u]);
                    } else {
                        auto* dst4 = reinterpret_cast<uint4*>(&s_B[b_row][b_half << 5u]);
                        dst4[0] = make_uint4(0u, 0u, 0u, 0u); dst4[1] = make_uint4(0u, 0u, 0u, 0u);
                        dst4[2] = make_uint4(0u, 0u, 0u, 0u); dst4[3] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();

                if constexpr (kFastIQ2XS || kFastIQ2S) {
                    const uint32_t bn = blk + 1u;
                    if (bn < nb64) {
                        if (a_tok < cnt) a_cur = ActHalf[static_cast<std::size_t>(a_pr) * ff8 + (bn << 3u) + a_u4];
                        if (w_ld_ptr) {
                            const uint32_t un = (bn << 1u) + b_half;
                            const uint32_t uun = un & 7u;
                            if constexpr (kFastIQ2XS) {
                                const uint8_t* bp = w_ld_ptr + static_cast<std::size_t>(un >> 3u) * 74u;
                                if (uun <= 1u) {
                                    d_cache  = rad_ggml_f16_to_f32(*reinterpret_cast<const uint16_t*>(bp)) * 0.25f;
                                    sc_cache = si_ld_u64_unaligned(bp + 66u);
                                }
                                q64_cur = si_ld_u64_unaligned(bp + 2u + 8u * uun);
                            } else {
                                const uint8_t* bp = w_ld_ptr + static_cast<std::size_t>(un >> 3u) * 82u;
                                if (uun <= 1u) {
                                    d_cache  = rad_ggml_f16_to_f32(*reinterpret_cast<const uint16_t*>(bp)) * 0.25f;
                                    qh_cache = si_ld_u64_unaligned(bp + 66u);
                                    sc_cache = si_ld_u64_unaligned(bp + 74u);
                                }
                                qlo_cur  = si_ld_u32_unaligned(bp + 2u + 4u * uun);
                                qsgn_cur = si_ld_u32_unaligned(bp + 34u + 4u * uun);
                            }
                        }
                    }
                }

                #pragma unroll
                for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
                    const v16hf b = ld_frag_u2(&s_B[n_warp][ks]);
                    const v16hf a0 = ld_frag_u2(&s_A[r16][ks]);
                    d0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, d0);
                    if (has_m1) {
                        const v16hf a1 = ld_frag_u2(&s_A[16u + r16][ks]);
                        d1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, d1);
                    }
                }
                __syncthreads();
            }

            if (gn_out < H) {
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t m0 = i * 2u + half_w;
                    if (m0 < cnt) {
                        atomicAdd(&Out[static_cast<std::size_t>(s_tok[m0]) * H + gn_out], d0[i] * s_w[m0]);
                    }
                    if (has_m1) {
                        const uint32_t m1 = 16u + m0;
                        if (m1 < cnt) {
                            atomicAdd(&Out[static_cast<std::size_t>(s_tok[m1]) * H + gn_out], d1[i] * s_w[m1]);
                        }
                    }
                }
            }
        }
    }
#else
    (void)ActHalf; (void)ExpOff; (void)SortedPair; (void)TopWeights; (void)DownExps; (void)Out;
    (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes; (void)ActiveExps;
#endif
}
#endif // defined(__HIPCC__)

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
    // Keep scratch in __shared__ (1.5 KB total, 0 B per-thread local memory!) so CUDA never
    // allocates a ~200 MiB driver local-memory backing store across all SMs when VRAM is tight.
    __shared__ int32_t  eids[96];
    __shared__ uint32_t cnts[96];
    __shared__ int32_t  pair_u[96];
    __shared__ uint32_t cur[96];
    if (threadIdx.x != 0u) return;
    uint32_t n_u = 0u;
    const uint32_t np = (N_pairs <= 96u) ? N_pairs : 96u;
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
    uint32_t toks[MAX_C];
    float ga[MAX_C];
    float ua[MAX_C];
    #pragma unroll
    for (uint32_t c = 0u; c < MAX_C; ++c) {
        const int32_t pr = (c < cnt) ? UniqPairs[p_beg + c] : 0;
        toks[c] = static_cast<uint32_t>(pr) / top_k;
        ga[c]   = 0.0f;
        ua[c]   = 0.0f;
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
                const int32_t pr = UniqPairs[p_beg + c];
                Act[static_cast<std::size_t>(pr) * FF + n] = act_v;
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
    float acc[MAX_C];
    #pragma unroll
    for (uint32_t c = 0u; c < MAX_C; ++c) {
        const int32_t pr = (c < cnt) ? UniqPairs[p_beg + c] : 0;
        pair_idx[c] = static_cast<uint32_t>(pr);
        acc[c]      = 0.0f;
    }
    for (uint32_t unit = sub_l; unit < n_units; unit += 16u) {
        moe_dot32_multi_reg<TD, MAX_C>(d_row, unit, ActQ8, n_units, pair_idx, cnt, s_iq3_grid, acc);
    }
    #pragma unroll
    for (uint32_t c = 0u; c < MAX_C; ++c) {
        if (c < cnt) {
            float v = acc[c];
            v += subwarp32_xor(v, 8);
            v += subwarp32_xor(v, 4);
            v += subwarp32_xor(v, 2);
            v += subwarp32_xor(v, 1);
            if (sub_l == 0u) {
                const uint32_t pr = pair_idx[c];
                atomicAdd(&Out[static_cast<std::size_t>(pr / top_k) * H + n], TopWeights[pr] * v);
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

__device__ __forceinline__ uint32_t warp32_scan_inc(uint32_t v, uint32_t lane) {
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t n = subwarp32_up(v, off);
        if (lane >= off) v += n;
    }
    return v;
}

// Parallel 256-thread exclusive prefix sum over s_cnt[0..E-1] (E <= 512), writing ExpOff[0..E] and ActiveExps.
__device__ __forceinline__ void moe_parallel_prefix_compact(
    const uint32_t* s_cnt, uint32_t* s_off, uint32_t* ExpOff,
    int32_t* ActiveExps, uint32_t E, uint32_t max_active,
    uint32_t* s_wcnt, uint32_t* s_wact, uint32_t* s_nact) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const uint32_t e0 = tid * 2u;
    const uint32_t e1 = e0 + 1u;
    const uint32_t c0 = (e0 < E) ? s_cnt[e0] : 0u;
    const uint32_t c1 = (e1 < E) ? s_cnt[e1] : 0u;
    const uint32_t a0 = (c0 > 0u) ? 1u : 0u;
    const uint32_t a1 = (c1 > 0u) ? 1u : 0u;

    const uint32_t c_inc = warp32_scan_inc(c0 + c1, lane);
    const uint32_t a_inc = warp32_scan_inc(a0 + a1, lane);
    if (lane == 31u) {
        s_wcnt[warp] = c_inc;
        s_wact[warp] = a_inc;
    }
    __syncthreads();

    if (warp == 0u) {
        const uint32_t wc = (lane < 8u) ? s_wcnt[lane] : 0u;
        const uint32_t wa = (lane < 8u) ? s_wact[lane] : 0u;
        const uint32_t wc_inc = warp32_scan_inc(wc, lane);
        const uint32_t wa_inc = warp32_scan_inc(wa, lane);
        if (lane < 8u) {
            s_wcnt[lane] = wc_inc - wc;
            s_wact[lane] = wa_inc - wa;
        }
        if (lane == 7u) {
            ExpOff[E] = wc_inc;
            s_off[E]  = wc_inc;
            *s_nact   = wa_inc;
        }
    }
    __syncthreads();

    const uint32_t base_c = s_wcnt[warp] + (c_inc - (c0 + c1));
    const uint32_t base_a = s_wact[warp] + (a_inc - (a0 + a1));
    if (e0 < E) {
        s_off[e0]  = base_c;
        ExpOff[e0] = base_c;
        if (ActiveExps && a0 && base_a < max_active) ActiveExps[base_a] = static_cast<int32_t>(e0);
    }
    if (e1 < E) {
        s_off[e1]  = base_c + c0;
        ExpOff[e1] = base_c + c0;
        if (ActiveExps && a1 && (base_a + a0) < max_active) ActiveExps[base_a + a0] = static_cast<int32_t>(e1);
    }
    __syncthreads();
    if (ActiveExps) {
        const uint32_t na = *s_nact;
        for (uint32_t k = na + tid; k < max_active; k += 256u) {
            ActiveExps[k] = -1;
        }
    }
}

// Single-block 256-thread on-device parallel counting sort: TopIds[0..N_pairs-1] -> ExpOff[E+1], SortedPair[N_pairs].
__global__ void __launch_bounds__(256)
k_moe_group_by_expert(const int32_t* __restrict__ TopIds,
                      uint32_t* __restrict__ ExpOff,
                      int32_t* __restrict__ SortedPair,
                      uint32_t N_pairs, uint32_t E,
                      int32_t* __restrict__ ActiveExps = nullptr,
                      uint32_t max_active = 0u) {
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[513];
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_wact[8];
    __shared__ uint32_t s_nact;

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

    moe_parallel_prefix_compact(s_cnt, s_off, ExpOff, ActiveExps, E, max_active, s_wcnt, s_wact, &s_nact);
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

// Fused Single-Block Top-K (Softmax or Sigmoid) + Parallel Prefix-Sum Expert Grouping for M <= 8, E <= 512, top_k <= 16.
// Eliminates separate topk launch + serial 256-iter global write loop (~30us -> ~3.5us per layer on RDNA3!).
__global__ void __launch_bounds__(256)
k_moe_topk_group_msmall(const float* __restrict__ Logits,
                        const float* __restrict__ RouterBias,
                        int32_t* __restrict__ TopIds,
                        float* __restrict__ TopWeights,
                        uint32_t* __restrict__ ExpOff,
                        int32_t* __restrict__ SortedPair,
                        int32_t* __restrict__ ActiveExps,
                        uint32_t M, uint32_t E, uint32_t top_k, uint32_t max_active,
                        uint32_t sigmoid_gating, uint32_t norm_topk,
                        uint32_t bias_on_logits, float weights_scale,
                        float* __restrict__ OutZero = nullptr, uint32_t out_zero_n = 0u,
                        uint32_t post_scale = 0u,
                        uint32_t ep_start = 0u, uint32_t ep_count = 0u) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const bool overlap_zero = (OutZero != nullptr && M < 8u);
    if (OutZero && !overlap_zero) {
        const uint32_t n4 = out_zero_n >> 2u;
        float4* oz4 = reinterpret_cast<float4*>(OutZero);
        for (uint32_t i = tid; i < n4; i += 256u) oz4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t i = (n4 << 2u) + tid; i < out_zero_n; i += 256u) OutZero[i] = 0.0f;
    }

    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[513];
    __shared__ int32_t  s_ids[128];  // M<=8 * top_k<=16
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_wact[8];
    __shared__ uint32_t s_nact;

    s_cnt[tid] = 0u;
    s_cnt[tid + 256u] = 0u;

    if (warp < M) {
        const float* row = Logits + static_cast<std::size_t>(warp) * E;
        const uint32_t base = warp * top_k;
        if (!sigmoid_gating) {
            if (E <= 256u) {
                float p[8];
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t idx = lane + (i << 5u);
                    p[i] = (idx < E) ? row[idx] : -3.402823466e+38f;
                }
                if (norm_topk) {
                    // exp() is strictly monotonic and the global softmax denominator Z cancels under top-k renorm!
                    float my_lg = -3.402823466e+38f;
                    float max_lg = -3.402823466e+38f;
                    for (uint32_t k = 0u; k < top_k; ++k) {
                        float bv = p[0];
                        int32_t bi = static_cast<int32_t>(lane);
                        #pragma unroll
                        for (uint32_t i = 1u; i < 8u; ++i) {
                            if (p[i] > bv) { bv = p[i]; bi = static_cast<int32_t>(lane + (i << 5u)); }
                        }
                        #pragma unroll
                        for (int sh = 16; sh > 0; sh >>= 1) {
                            const float ov = subwarp32_xor(bv, sh);
                            const int32_t oi = subwarp32_xor(bi, sh);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (k == 0u) max_lg = bv;
                        if (lane == k) {
                            s_ids[base + k] = bi;
                            TopIds[base + k] = bi;
                            my_lg = bv;
                        }
                        const uint32_t wi = static_cast<uint32_t>(bi) >> 5u;
                        if ((static_cast<uint32_t>(bi) & 31u) == lane) {
                            #pragma unroll
                            for (uint32_t i = 0u; i < 8u; ++i) { if (i == wi) p[i] = -3.402823466e+38f; }
                        }
                    }
                    const float ev = (lane < top_k) ? __expf(my_lg - max_lg) : 0.0f;
                    float w_sum = ev;
                    #pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) w_sum += subwarp32_xor(w_sum, sh);
                    if (lane < top_k) {
                        const float inv_w = (w_sum > 0.0f) ? __frcp_rn(w_sum) : 0.0f;
                        float w = ev * inv_w;
                        if (post_scale && RouterBias) w *= RouterBias[TopIds[base + lane]];
                        TopWeights[base + lane] = w;
                    }
                } else {
                    float lmax = p[0];
                    #pragma unroll
                    for (uint32_t i = 1u; i < 8u; ++i) lmax = fmaxf(lmax, p[i]);
                    #pragma unroll
                    for (int sh = 16; sh > 0; sh >>= 1) lmax = fmaxf(lmax, subwarp32_xor(lmax, sh));
                    float lsum = 0.0f;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const uint32_t idx = lane + (i << 5u);
                        if (idx < E) { p[i] = __expf(p[i] - lmax); lsum += p[i]; }
                        else p[i] = -2.0f;
                    }
                    #pragma unroll
                    for (int sh = 16; sh > 0; sh >>= 1) lsum += subwarp32_xor(lsum, sh);
                    const float inv_sum = (lsum > 0.0f) ? __frcp_rn(lsum) : 0.0f;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        if (lane + (i << 5u) < E) p[i] *= inv_sum;
                    }
                    for (uint32_t k = 0u; k < top_k; ++k) {
                        float bv = p[0];
                        int32_t bi = static_cast<int32_t>(lane);
                        #pragma unroll
                        for (uint32_t i = 1u; i < 8u; ++i) {
                            if (p[i] > bv) { bv = p[i]; bi = static_cast<int32_t>(lane + (i << 5u)); }
                        }
                        #pragma unroll
                        for (int sh = 16; sh > 0; sh >>= 1) {
                            const float ov = subwarp32_xor(bv, sh);
                            const int32_t oi = subwarp32_xor(bi, sh);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) {
                            s_ids[base + k] = bi;
                            TopIds[base + k] = bi;
                            TopWeights[base + k] = (post_scale && RouterBias) ? (bv * RouterBias[bi]) : bv;
                        }
                        const uint32_t wi = static_cast<uint32_t>(bi) >> 5u;
                        if ((static_cast<uint32_t>(bi) & 31u) == lane) {
                            #pragma unroll
                            for (uint32_t i = 0u; i < 8u; ++i) { if (i == wi) p[i] = -2.0f; }
                        }
                    }
                }
            } else {
                float p[16];
                float lmax = -3.402823466e+38f;
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint32_t idx = lane + (i << 5u);
                    p[i] = (idx < E) ? row[idx] : -3.402823466e+38f;
                    lmax = fmaxf(lmax, p[i]);
                }
                #pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) lmax = fmaxf(lmax, subwarp32_xor(lmax, sh));
                float lsum = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint32_t idx = lane + (i << 5u);
                    if (idx < E) { p[i] = __expf(p[i] - lmax); lsum += p[i]; }
                    else p[i] = -2.0f;
                }
                #pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) lsum += subwarp32_xor(lsum, sh);
                const float inv_sum = (lsum > 0.0f) ? __frcp_rn(lsum) : 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    if (lane + (i << 5u) < E) p[i] *= inv_sum;
                }
                float w_sum = 0.0f;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    float bv = p[0];
                    int32_t bi = static_cast<int32_t>(lane);
                    #pragma unroll
                    for (uint32_t i = 1u; i < 16u; ++i) {
                        if (p[i] > bv) { bv = p[i]; bi = static_cast<int32_t>(lane + (i << 5u)); }
                    }
                    #pragma unroll
                    for (int sh = 16; sh > 0; sh >>= 1) {
                        const float ov = subwarp32_xor(bv, sh);
                        const int32_t oi = subwarp32_xor(bi, sh);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0u) {
                        s_ids[base + k] = bi;
                        TopIds[base + k] = bi;
                        TopWeights[base + k] = bv;
                        w_sum += bv;
                    }
                    const uint32_t wi = static_cast<uint32_t>(bi) >> 5u;
                    if ((static_cast<uint32_t>(bi) & 31u) == lane) {
                        #pragma unroll
                        for (uint32_t i = 0u; i < 16u; ++i) { if (i == wi) p[i] = -2.0f; }
                    }
                }
                if (lane == 0u) {
                    const float inv_w = (norm_topk && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
                    for (uint32_t k = 0u; k < top_k; ++k) {
                        float w = TopWeights[base + k] * inv_w;
                        if (post_scale && RouterBias) w *= RouterBias[TopIds[base + k]];
                        TopWeights[base + k] = w;
                    }
                }
            }
        } else {
            float s[16];
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t idx = lane + (i << 5u);
                if (idx < E) {
                    const float lg = row[idx];
                    const float b  = RouterBias ? RouterBias[idx] : 0.0f;
                    s[i] = (bias_on_logits ? lg : __frcp_rn(1.0f + __expf(-lg))) + b;
                } else {
                    s[i] = -3.402823466e+38f;
                }
            }
            int32_t my_bi = 0;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float bs = s[0];
                int32_t bi = static_cast<int32_t>(lane);
                #pragma unroll
                for (uint32_t i = 1u; i < 16u; ++i) {
                    if (s[i] > bs) { bs = s[i]; bi = static_cast<int32_t>(lane + (i << 5u)); }
                }
                #pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) {
                    const float os = subwarp32_xor(bs, sh);
                    const int32_t oi = subwarp32_xor(bi, sh);
                    if (os > bs || (os == bs && oi < bi)) { bs = os; bi = oi; }
                }
                if (lane == k) {
                    s_ids[base + k] = bi;
                    TopIds[base + k] = bi;
                    my_bi = bi;
                }
                const uint32_t wi = static_cast<uint32_t>(bi) >> 5u;
                if ((static_cast<uint32_t>(bi) & 31u) == lane) {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 16u; ++i) { if (i == wi) s[i] = -3.402823466e+38f; }
                }
            }
            const float bp = (lane < top_k) ? __frcp_rn(1.0f + __expf(-row[my_bi])) : 0.0f;
            float w_sum = bp;
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) w_sum += subwarp32_xor(w_sum, sh);
            if (lane < top_k) {
                const float scale = norm_topk ? (weights_scale / fmaxf(w_sum, 6.103515625e-5f)) : weights_scale;
                TopWeights[base + lane] = bp * scale;
            }
        }
    } else if (overlap_zero) {
        const uint32_t zero_threads = (8u - M) << 5u;
        const uint32_t ztid = tid - (M << 5u);
        const uint32_t n4 = out_zero_n >> 2u;
        float4* oz4 = reinterpret_cast<float4*>(OutZero);
        for (uint32_t i = ztid; i < n4; i += zero_threads) oz4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t i = (n4 << 2u) + ztid; i < out_zero_n; i += zero_threads) OutZero[i] = 0.0f;
    }
    __syncthreads();

    const uint32_t n_pairs = M * top_k;
    const uint32_t eff_E = (ep_count > 0u) ? ep_count : E;
    if (tid < n_pairs) {
        int32_t e = s_ids[tid];
        if (ep_count > 0u && e >= 0) {
            const uint32_t rel = static_cast<uint32_t>(e) - ep_start;
            e = (rel < ep_count) ? static_cast<int32_t>(rel) : -1;
            s_ids[tid] = e;
            TopIds[tid] = e;
        }
        if (e >= 0 && static_cast<uint32_t>(e) < eff_E) {
            atomicAdd(&s_cnt[static_cast<uint32_t>(e)], 1u);
        }
    }
    __syncthreads();

    moe_parallel_prefix_compact(s_cnt, s_off, ExpOff, ActiveExps, eff_E, max_active, s_wcnt, s_wact, &s_nact);
    __syncthreads();

    if (tid < n_pairs) {
        const int32_t e = s_ids[tid];
        if (e >= 0 && static_cast<uint32_t>(e) < eff_E) {
            const uint32_t pos = atomicAdd(&s_off[static_cast<uint32_t>(e)], 1u);
            SortedPair[pos] = static_cast<int32_t>(tid);
        }
    }
}

#if defined(__HIPCC__)
// Zero-Sync GPU-Driven CPU Tail Routing + Grouping + Doorbell Release (inside M<=8 HIP Graph!):
// - Splits top-k experts into VRAM hits (SlotMap[e] >= 0 -> GPU grouped MXFP4) and misses (SlotMap[e] < 0 -> CPU tail!)
// - On GPU0 (Slot != nullptr): writes miss list + copies X -> Slot->lat_in (only if n_miss > 0), updates DSeq & releases req_seq!
// - Also zeroes Out (M * H floats) and increments DevHitCounts[e] for live LFU promotion!
__global__ void __launch_bounds__(256)
k_moe_topk_group_cputail_msmall(const float* __restrict__ Logits,
                                const float* __restrict__ RouterBias,
                                const float* __restrict__ X,
                                const int32_t* __restrict__ SlotMap,
                                int32_t* __restrict__ TopIds,
                                float* __restrict__ TopWeights,
                                uint32_t* __restrict__ ExpOff,
                                int32_t* __restrict__ SortedPair,
                                int32_t* __restrict__ ActiveExps,
                                float* __restrict__ OutZero,
                                si::CpuTailLayerSlot* Slot,
                                uint32_t* DSeq,
                                uint32_t* DevHitCounts,
                                uint32_t M, uint32_t H, uint32_t E, uint32_t top_k, uint32_t max_active,
                                uint32_t sigmoid_gating, uint32_t norm_topk,
                                uint32_t bias_on_logits, float weights_scale,
                                uint64_t* __restrict__ ActMaskZero = nullptr,
                                uint32_t* __restrict__ XF16Out = nullptr) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[513];
    __shared__ int32_t  s_ids[128];
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_wact[8];
    __shared__ uint32_t s_nact;
    __shared__ uint32_t s_nmiss;
    __shared__ uint32_t s_miss_tok_mask;

    s_cnt[tid] = 0u;
    s_cnt[tid + 256u] = 0u;
    if (tid == 0u) {
        s_nmiss = 0u;
        s_miss_tok_mask = 0u;
    }

    const uint32_t n_pairs = M * top_k;
    const bool overlap_zero = (M < 8u);

    // Zero-barrier 1-warp-per-token Top-K (warps 0..M-1) overlapped with OutZero + ActMaskZero on warps M..7!
    if (warp < M) {
        const float* row = Logits + static_cast<std::size_t>(warp) * E;
        const uint32_t base = warp * top_k;
        if (!sigmoid_gating) {
            float p[16];
            float lmax = -3.402823466e+38f;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t idx = lane + (i << 5u);
                p[i] = (idx < E) ? row[idx] : -3.402823466e+38f;
                lmax = fmaxf(lmax, p[i]);
            }
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) lmax = fmaxf(lmax, subwarp32_xor(lmax, sh));
            float lsum = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t idx = lane + (i << 5u);
                if (idx < E) { p[i] = __expf(p[i] - lmax); lsum += p[i]; }
                else p[i] = -2.0f;
            }
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) lsum += subwarp32_xor(lsum, sh);
            const float inv_sum = (lsum > 0.0f) ? __frcp_rn(lsum) : 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                if (lane + (i << 5u) < E) p[i] *= inv_sum;
            }
            float my_v = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float bv = p[0];
                int32_t bi = static_cast<int32_t>(lane);
                #pragma unroll
                for (uint32_t i = 1u; i < 16u; ++i) {
                    if (p[i] > bv) { bv = p[i]; bi = static_cast<int32_t>(lane + (i << 5u)); }
                }
                #pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) {
                    const float ov = subwarp32_xor(bv, sh);
                    const int32_t oi = subwarp32_xor(bi, sh);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == k) {
                    s_ids[base + k] = bi;
                    TopIds[base + k] = bi;
                    my_v = bv;
                }
                const uint32_t wi = static_cast<uint32_t>(bi) >> 5u;
                if ((static_cast<uint32_t>(bi) & 31u) == lane) {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 16u; ++i) { if (i == wi) p[i] = -2.0f; }
                }
            }
            float w_sum = (lane < top_k) ? my_v : 0.0f;
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) w_sum += subwarp32_xor(w_sum, sh);
            if (lane < top_k) {
                const float scale = norm_topk ? (weights_scale / fmaxf(w_sum, 1e-6f)) : weights_scale;
                TopWeights[base + lane] = my_v * scale;
            }
        } else {
            float s[16];
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t idx = lane + (i << 5u);
                if (idx < E) {
                    const float lg = row[idx];
                    const float b  = RouterBias ? RouterBias[idx] : 0.0f;
                    s[i] = (bias_on_logits ? lg : __frcp_rn(1.0f + __expf(-lg))) + b;
                } else {
                    s[i] = -3.402823466e+38f;
                }
            }
            int32_t my_bi = 0;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float bs = s[0];
                int32_t bi = static_cast<int32_t>(lane);
                #pragma unroll
                for (uint32_t i = 1u; i < 16u; ++i) {
                    if (s[i] > bs) { bs = s[i]; bi = static_cast<int32_t>(lane + (i << 5u)); }
                }
                #pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) {
                    const float os = subwarp32_xor(bs, sh);
                    const int32_t oi = subwarp32_xor(bi, sh);
                    if (os > bs || (os == bs && oi < bi)) { bs = os; bi = oi; }
                }
                if (lane == k) {
                    s_ids[base + k] = bi;
                    TopIds[base + k] = bi;
                    my_bi = bi;
                }
                const uint32_t wi = static_cast<uint32_t>(bi) >> 5u;
                if ((static_cast<uint32_t>(bi) & 31u) == lane) {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 16u; ++i) { if (i == wi) s[i] = -3.402823466e+38f; }
                }
            }
            const float bp = (lane < top_k) ? __frcp_rn(1.0f + __expf(-row[my_bi])) : 0.0f;
            float w_sum = bp;
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) w_sum += subwarp32_xor(w_sum, sh);
            if (lane < top_k) {
                const float scale = norm_topk ? (weights_scale / fmaxf(w_sum, 6.103515625e-5f)) : weights_scale;
                TopWeights[base + lane] = bp * scale;
            }
        }
    } else if (overlap_zero) {
        const uint32_t zero_threads = (8u - M) << 5u;
        const uint32_t ztid = tid - (M << 5u);
        if (OutZero) {
            const uint32_t out_n = M * H;
            const uint32_t n4 = out_n >> 2u;
            float4* oz4 = reinterpret_cast<float4*>(OutZero);
            for (uint32_t i = ztid; i < n4; i += zero_threads) oz4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t i = (n4 << 2u) + ztid; i < out_n; i += zero_threads) OutZero[i] = 0.0f;
        }
        if (ActMaskZero && ztid < n_pairs) {
            ActMaskZero[ztid] = 0ULL;
        }
        if (XF16Out) {
            const uint32_t x_pairs = (M * H) >> 1u;
            const float2* x2 = reinterpret_cast<const float2*>(X);
            for (uint32_t i = ztid; i < x_pairs; i += zero_threads) {
                const float2 fv = x2[i];
                const half2 hv = __floats2half2_rn(fv.x, fv.y);
                XF16Out[i] = *reinterpret_cast<const uint32_t*>(&hv);
            }
        }
    }
    __syncthreads();

    if (tid < n_pairs) {
        const int32_t e = s_ids[tid];
        if (e >= 0 && static_cast<uint32_t>(e) < E) {
            const int32_t vslot = SlotMap[static_cast<uint32_t>(e)];
            if (vslot >= 0) {
                atomicAdd(&s_cnt[static_cast<uint32_t>(e)], 1u);
            } else {
                s_ids[tid] = -1;
                if (Slot) {
                    const uint32_t tok = tid / top_k;
                    atomicOr(&s_miss_tok_mask, 1u << tok);
                    const uint32_t mi = atomicAdd(&s_nmiss, 1u);
                    if (mi < 64u) {
                        Slot->miss_tok[mi] = tok;
                        Slot->miss_eid[mi] = static_cast<uint32_t>(e);
                        Slot->miss_w[mi]   = TopWeights[tid];
                    }
                }
            }
        }
    }
    __syncthreads();

    // GPU0: Copy ONLY missed tokens' lat_in over PCIe and wake CPU-tail IMMEDIATELY before prefix-compact!
    if (Slot && DSeq) {
        const uint32_t nm = s_nmiss;
        const uint32_t tmask = s_miss_tok_mask;
        if (nm > 0u) {
            const uint32_t h4 = H >> 2u;
            for (uint32_t t = 0u; t < M; ++t) {
                if (((tmask >> t) & 1u) == 0u) continue;
                const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<std::size_t>(t) * H);
                float4* d4 = reinterpret_cast<float4*>(Slot->lat_in + static_cast<std::size_t>(t) * H);
                for (uint32_t i = tid; i < h4; i += 256u) d4[i] = x4[i];
            }
            __syncthreads();
        }
        if (tid == 0u) {
            const uint32_t next_seq = DSeq[0] + 1u;
            DSeq[0] = next_seq;
            DSeq[1] = nm;
            if (nm > 0u) {
                Slot->seq_q         = M;
                Slot->n_miss        = nm;
                Slot->miss_tok_mask = tmask;
                __threadfence_system();
                __hip_atomic_store(&Slot->req_seq, (next_seq << 1u) | 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            } else {
                // Zero misses: bit 0 == 0 tells CPU worker to skip reading any other Slot fields -> zero L2 flush!
                __hip_atomic_store(&Slot->req_seq, (next_seq << 1u), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }

    if (!overlap_zero) {
        if (OutZero) {
            const uint32_t out_n = M * H;
            const uint32_t n4 = out_n >> 2u;
            float4* oz4 = reinterpret_cast<float4*>(OutZero);
            for (uint32_t i = tid; i < n4; i += 256u) oz4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t i = (n4 << 2u) + tid; i < out_n; i += 256u) OutZero[i] = 0.0f;
        }
        if (ActMaskZero && tid < n_pairs) {
            ActMaskZero[tid] = 0ULL;
        }
        if (XF16Out) {
            const uint32_t x_pairs = (M * H) >> 1u;
            const float2* x2 = reinterpret_cast<const float2*>(X);
            for (uint32_t i = tid; i < x_pairs; i += 256u) {
                const float2 fv = x2[i];
                const half2 hv = __floats2half2_rn(fv.x, fv.y);
                XF16Out[i] = *reinterpret_cast<const uint32_t*>(&hv);
            }
        }
    }

    moe_parallel_prefix_compact(s_cnt, s_off, ExpOff, ActiveExps, E, max_active, s_wcnt, s_wact, &s_nact);
    __syncthreads();

    if (tid < n_pairs) {
        const int32_t e = s_ids[tid];
        if (e >= 0 && static_cast<uint32_t>(e) < E) {
            const uint32_t pos = atomicAdd(&s_off[static_cast<uint32_t>(e)], 1u);
            SortedPair[pos] = static_cast<int32_t>(tid);
        }
    }
    if (DevHitCounts) {
        // Non-atomic VRAM-hit tally AFTER CPU-tail doorbell release (misses are tallied CPU-side).
        const uint32_t e0 = tid;
        const uint32_t e1 = tid + 256u;
        if (e0 < E && s_cnt[e0] > 0u) DevHitCounts[e0] += s_cnt[e0];
        if (e1 < E && s_cnt[e1] > 0u) DevHitCounts[e1] += s_cnt[e1];
    }
}

// Zero-Sync GPU0 Merge Kernel: waits on CPU tail done_seq ONLY if DSeq[1] (n_miss) > 0, then adds ONLY
// missed tokens from Slot->lat_out into Out (up to 4x less PCIe traffic)!
__global__ void __launch_bounds__(256)
k_cputail_merge_add(const si::CpuTailLayerSlot* Slot, const uint32_t* __restrict__ DSeq,
                    float* __restrict__ Out, uint32_t count) {
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_nm;
    __shared__ uint32_t s_seq_q;
    __shared__ uint32_t s_tmask;
    if (tid == 0u) {
        const uint32_t nm = DSeq[1];
        s_nm = nm;
        if (nm > 0u) {
            const uint32_t want = DSeq[0];
            const unsigned long long t0 = wall_clock64();
            while (static_cast<int32_t>(__hip_atomic_load(&Slot->done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - want) < 0) {
                if (wall_clock64() - t0 > 500000000ull) break; // ~5s safety watchdog
                __builtin_amdgcn_s_sleep(1);
            }
            s_seq_q = Slot->seq_q;
            s_tmask = Slot->miss_tok_mask;
        }
    }
    __syncthreads();
    if (s_nm == 0u) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    const uint32_t sq = s_seq_q;
    const uint32_t tmask = s_tmask;
    const volatile float* src = reinterpret_cast<const volatile float*>(Slot->lat_out);
    if (sq > 0u && (count % sq) == 0u && (((count / sq) & 3u) == 0u) && tmask != 0u) {
        const uint32_t H = count / sq;
        const uint32_t h4 = H >> 2u;
        for (uint32_t t = 0u; t < sq; ++t) {
            if (((tmask >> t) & 1u) == 0u) continue;
            const uint32_t base_t = t * H;
            float4* o4 = reinterpret_cast<float4*>(Out + base_t);
            for (uint32_t i = tid; i < h4; i += 256u) {
                const uint32_t base = base_t + (i << 2u);
                float4 ov = o4[i];
                ov.x += src[base + 0u]; ov.y += src[base + 1u];
                ov.z += src[base + 2u]; ov.w += src[base + 3u];
                o4[i] = ov;
            }
        }
        return;
    }
    for (uint32_t i = tid; i < count; i += 256u) {
        Out[i] += src[i];
    }
}
#endif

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
                  T == RAD_GG_IQ4_XS || T == RAD_GG_IQ2_XXS || T == RAD_GG_IQ3_XXS) {
        int32_t dp = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) dp = rad_ggml_sdot4(w.q[g], x.q[g], dp);
        return (w.d0 * x.d) * static_cast<float>(dp);
    } else if constexpr (T == RAD_GG_IQ2_XS || T == RAD_GG_IQ2_S ||
                         T == RAD_GG_Q6_K || T == RAD_GG_Q3_K) {
        int32_t dp0 = 0, dp1 = 0;
        #pragma unroll
        for (int g = 0; g < 4; ++g) dp0 = rad_ggml_sdot4(w.q[g], x.q[g], dp0);
        #pragma unroll
        for (int g = 4; g < 8; ++g) dp1 = rad_ggml_sdot4(w.q[g], x.q[g], dp1);
        return x.d * (w.d0 * static_cast<float>(dp0) + w.d1 * static_cast<float>(dp1));
    } else {
        return moe_w32_dot_q8_1(w, x);
    }
}

// Single-pass prefill fused HC write + RMSNorm + packed F16 output (eliminates 2 full H_wide DRAM passes
// + 2 kernel launches on every HC sublayer during prefill; feeds RDNA3 WMMA a16 cache directly!).
__global__ void __launch_bounds__(256)
k_hc_write_norm_f16(float* __restrict__ H_buf,
                    const float* __restrict__ Prev_y,
                    const float* __restrict__ Prev_inj,
                    const float* __restrict__ W_norm,
                    float* __restrict__ N_out,
                    uint32_t* __restrict__ N_f16_u32,
                    uint32_t hidden_dim, uint32_t hc_count,
                    float eps, uint32_t add_one) {
    const uint32_t c   = blockIdx.x;
    const uint32_t t   = blockIdx.y;
    if (c >= hc_count) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t hn  = hc_count * hidden_dim;
    const std::size_t off = static_cast<std::size_t>(t) * hn + static_cast<std::size_t>(c) * hidden_dim;
    float* h_row = H_buf + off;
    float* n_row = N_out ? (N_out + off) : nullptr;
    const float* w_row = W_norm + static_cast<std::size_t>(c) * hidden_dim;

    const uint32_t d2_end = hidden_dim >> 1u;
    float ss = 0.0f;
    if (Prev_y && Prev_inj) {
        const float inj = Prev_inj[static_cast<std::size_t>(t) * hc_count + c];
        const float* py = Prev_y + static_cast<std::size_t>(t) * hidden_dim;
        for (uint32_t d2 = tid; d2 < d2_end; d2 += 256u) {
            const uint32_t d = d2 << 1u;
            const float hv0 = fmaf(inj, py[d + 0u], h_row[d + 0u]);
            const float hv1 = fmaf(inj, py[d + 1u], h_row[d + 1u]);
            h_row[d + 0u] = hv0;
            h_row[d + 1u] = hv1;
            ss = fmaf(hv0, hv0, ss);
            ss = fmaf(hv1, hv1, ss);
        }
    } else {
        for (uint32_t d2 = tid; d2 < d2_end; d2 += 256u) {
            const uint32_t d = d2 << 1u;
            const float hv0 = h_row[d + 0u];
            const float hv1 = h_row[d + 1u];
            ss = fmaf(hv0, hv0, ss);
            ss = fmaf(hv1, hv1, ss);
        }
    }
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) ss += subwarp32_xor(ss, sh);
    __shared__ float s_sum[8];
    if (lane == 0u) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) v += subwarp32_xor(v, sh);
        if (lane == 0u) s_sum[0] = 1.0f / sqrtf(v / static_cast<float>(hidden_dim) + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    const float wadd = add_one ? 1.0f : 0.0f;
    uint32_t* f16_row = N_f16_u32 ? (N_f16_u32 + (off >> 1u)) : nullptr;
    for (uint32_t d2 = tid; d2 < d2_end; d2 += 256u) {
        const uint32_t d = d2 << 1u;
        const float v0 = h_row[d + 0u] * inv * (w_row[d + 0u] + wadd);
        const float v1 = h_row[d + 1u] * inv * (w_row[d + 1u] + wadd);
        if (n_row) {
            n_row[d + 0u] = v0;
            n_row[d + 1u] = v1;
        }
        if (f16_row) {
#if defined(__HIPCC__)
            using v2hf = __fp16 __attribute__((ext_vector_type(2)));
            union { v2hf h; uint32_t u; } pk;
            pk.h = __builtin_amdgcn_cvt_pkrtz(v0, v1);
            f16_row[d2] = pk.u;
#else
            const __half2 h2 = __floats2half2_rn(v0, v1);
            f16_row[d2] = *reinterpret_cast<const uint32_t*>(&h2);
#endif
        }
    }
}

#if defined(__HIPCC__)
// Fused RDNA3/RDNA4 WMMA Prefill HC up + sigmoid*N mix + optional pre-cached X_f16 output
// for hc_count == 4, low_rank == 256, hidden_dim % 32 == 0, M > 8.
// Eliminates FP32 hc_n_ write/read, FP32 hc_gate_ write/read, and hc_lo_ F16 prequant (-5.76 GB DRAM/prefill!).
// Grid: (hidden_dim >> 5, (M + 63) >> 6), Block: 128 threads (4 Wave32 warps; 1 thread per (stream, col) row).
template <int RAD_TY>
__global__ void __launch_bounds__(128)
k_hc_up_mix_prefill_rdna3(const float* __restrict__ Lo,
                          const uint32_t* __restrict__ B,
                          const __fp16* __restrict__ N_f16,
                          float* __restrict__ X_out,
                          __fp16* __restrict__ X_f16,
                          uint32_t M, uint32_t hidden_dim) {
#if SI_HIP_HAS_RDNA3_WMMA
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v2hf  = __fp16 __attribute__((ext_vector_type(2)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    const uint32_t j0 = blockIdx.x << 5u;
    const uint32_t m0 = blockIdx.y << 6u;
    if (j0 >= hidden_dim || m0 >= M) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;     // 0..3 -> 16-token subtile
    const uint32_t lane   = tid & 31u;
    const uint32_t r16    = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t hn     = 4u * hidden_dim;

    // 1 thread per (stream 0..3, col 0..31) weight row!
    const uint32_t s_t = tid >> 5u;
    const uint32_t j_t = tid & 31u;
    const uint32_t n_g = s_t * hidden_dim + j0 + j_t;

    const std::size_t b_row_bytes =
        (RAD_TY == RAD_GG_Q4_K) ? (static_cast<std::size_t>(n_g) * 144u) :
        (RAD_TY == RAD_GG_Q5_K) ? (static_cast<std::size_t>(n_g) * 176u) :
        (RAD_TY == RAD_GG_Q6_K) ? (static_cast<std::size_t>(n_g) * 210u) :
                                  (static_cast<std::size_t>(n_g) * 272u);
    const uint32_t* B_row = B + (b_row_bytes >> 2u);
    const bool b_row_unal = (b_row_bytes & 2u) != 0u;

    // 13.8 KB LDS total -> up to 4 WGs/CU on RDNA3!
    constexpr uint32_t kStr = 36u; // 32 + 4 fp16 (72 B = 18 dwords -> 2-way bank-conflict free)
    __shared__ alignas(16) __fp16 sA[64][kStr];
    __shared__ alignas(16) __fp16 sB[4][32][kStr];

    auto ld_frag = [](const __fp16* p) -> v16hf {
        union { uint2 v[4]; v16hf f; } u;
        const auto* p2 = reinterpret_cast<const uint2*>(p);
        u.v[0] = p2[0]; u.v[1] = p2[1]; u.v[2] = p2[2]; u.v[3] = p2[3];
        return u.f;
    };

    uint32_t q4_h0 = 0u, q4_h1 = 0u, q4_h2 = 0u, q4_h3 = 0u;
    uint32_t q4_q0 = 0u, q4_q1 = 0u, q4_q2 = 0u, q4_q3 = 0u;
    uint32_t q4_q4 = 0u, q4_q5 = 0u, q4_q6 = 0u, q4_q7 = 0u;
    float q6_d = 0.0f;

    v8f g[4][2];
    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        g[s][0] = {0,0,0,0,0,0,0,0};
        g[s][1] = {0,0,0,0,0,0,0,0};
    }

    const uint32_t a_row0 = tid >> 1u;          // 0..63
    const uint32_t a_col0 = (tid & 1u) << 4u;   // 0 or 16

    for (uint32_t u = 0u; u < 8u; ++u) {
        const uint32_t k0 = u << 5u;

        // 1) Load 64 x 32 tile of Lo[m0..m0+63, k0..k0+31] -> sA (2 threads/row, 16 elems/thread via float4)
        const uint32_t gm = m0 + a_row0;
        if (gm < M) {
            const float4* lp = reinterpret_cast<const float4*>(Lo + static_cast<std::size_t>(gm) * 256u + k0 + a_col0);
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&sA[a_row0][a_col0]);
            #pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) {
                const float4 fv = lp[v];
                union { v2hf h; uint32_t u; } p0, p1;
                p0.h = __builtin_amdgcn_cvt_pkrtz(fv.x, fv.y);
                p1.h = __builtin_amdgcn_cvt_pkrtz(fv.z, fv.w);
                dst_u32[v * 2u + 0u] = p0.u;
                dst_u32[v * 2u + 1u] = p1.u;
            }
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(&sA[a_row0][a_col0]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        }

        // 2) Dequantize 32 elements of thread's weight row into sB[s_t][j_t][0..31]
        uint32_t* sb_u32 = reinterpret_cast<uint32_t*>(&sB[s_t][j_t][0]);
        if constexpr (RAD_TY == RAD_GG_Q6_K) {
            const uint32_t boff = b_row_unal ? 2u : 0u;
            const bool unal = b_row_unal;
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
            auto emit_q6 = [&](uint32_t gi, uint32_t ql4, uint32_t qh4, v2hf hds) {
                const uint32_t q6  = ((ql4 >> lo_sh) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh) & 0x03030303u) << 4u);
                const uint32_t p01 = ((q6 & 0x0000003Fu) | ((q6 & 0x00003F00u) << 8u)) | 0x64006400u;
                const uint32_t p23 = (((q6 >> 16u) & 0x0000003Fu) | ((q6 >> 8u) & 0x003F0000u)) | 0x64006400u;
                sb_u32[(gi << 1u) + 0u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p01) - k1056) * hds);
                sb_u32[(gi << 1u) + 1u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p23) - k1056) * hds);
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
        } else if constexpr (RAD_TY == RAD_GG_Q5_K) {
            if (u == 0u) {
                const uint4 hdr = *reinterpret_cast<const uint4*>(B_row);
                q4_h0 = hdr.x; q4_h1 = hdr.y; q4_h2 = hdr.z; q4_h3 = hdr.w;
            }
            if ((u & 1u) == 0u) {
                const uint32_t qw = 12u + (u >> 1u) * 8u;
                const uint4 qa = *reinterpret_cast<const uint4*>(B_row + qw);
                const uint4 qb = *reinterpret_cast<const uint4*>(B_row + qw + 4u);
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
            auto emit_q5 = [&](uint32_t gi, uint32_t qw, uint32_t qh_w) {
                const uint32_t qhb_u = (qh_w >> u) & 0x01010101u;
                const uint32_t q5    = ((qw >> sh) & 0x0F0F0F0Fu) | (qhb_u << 4u);
                const uint32_t p01   = ((q5 & 0x0000001Fu) | ((q5 & 0x00001F00u) << 8u)) | 0x64006400u;
                const uint32_t p23   = (((q5 >> 16u) & 0x0000001Fu) | ((q5 >> 8u) & 0x001F0000u)) | 0x64006400u;
                sb_u32[(gi << 1u) + 0u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p01) - k1024) * hds + hdm);
                sb_u32[(gi << 1u) + 1u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p23) - k1024) * hds + hdm);
            };
            const uint4 qha = *reinterpret_cast<const uint4*>(B_row + 4u);
            emit_q5(0u, q4_q0, qha.x); emit_q5(1u, q4_q1, qha.y);
            emit_q5(2u, q4_q2, qha.z); emit_q5(3u, q4_q3, qha.w);
            const uint4 qhb = *reinterpret_cast<const uint4*>(B_row + 8u);
            emit_q5(4u, q4_q4, qhb.x); emit_q5(5u, q4_q5, qhb.y);
            emit_q5(6u, q4_q6, qhb.z); emit_q5(7u, q4_q7, qhb.w);
        } else if constexpr (RAD_TY == RAD_GG_Q4_K) {
            if (u == 0u) {
                const uint4 hdr = *reinterpret_cast<const uint4*>(B_row);
                q4_h0 = hdr.x; q4_h1 = hdr.y; q4_h2 = hdr.z; q4_h3 = hdr.w;
            }
            if ((u & 1u) == 0u) {
                const uint32_t qw = 4u + (u >> 1u) * 8u;
                const uint4 qa = *reinterpret_cast<const uint4*>(B_row + qw);
                const uint4 qb = *reinterpret_cast<const uint4*>(B_row + qw + 4u);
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
            for (uint32_t gi = 0u; gi < 8u; ++gi) {
                const uint32_t pk  = qw_arr[gi] >> sh;
                const uint32_t p01 = ((pk & 0x0Fu) | ((pk & 0x0F00u) << 8u)) | 0x64006400u;
                const uint32_t p23 = (((pk >> 16u) & 0x0Fu) | ((pk >> 8u) & 0x000F0000u)) | 0x64006400u;
                sb_u32[(gi << 1u) + 0u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p01) - k1024) * hds + hdm);
                sb_u32[(gi << 1u) + 1u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p23) - k1024) * hds + hdm);
            }
        } else if constexpr (RAD_TY == RAD_GG_Q8_0) {
            const std::size_t boff = (static_cast<std::size_t>(n_g) * 8u + u) * 34u;
            const bool unal = (boff & 2u) != 0u;
            const std::size_t wi = boff >> 2u;
            uint32_t prev = B[wi];
            const __fp16 hd_s = static_cast<__fp16>(rad_ggml_f16_to_f32(
                static_cast<uint16_t>(unal ? (prev >> 16u) : (prev & 0xFFFFu))));
            const v2hf hd    = {hd_s, hd_s};
            const v2hf k1152 = {static_cast<__fp16>(1152.0f), static_cast<__fp16>(1152.0f)};
            #pragma unroll
            for (uint32_t gi = 0u; gi < 8u; ++gi) {
                const uint32_t next = B[wi + 1u + gi];
                const uint32_t uw = (unal ? next : ((prev >> 16u) | (next << 16u))) ^ 0x80808080u;
                prev = next;
                const uint32_t p01 = ((uw & 0x000000FFu) | ((uw & 0x0000FF00u) << 8u)) | 0x64006400u;
                const uint32_t p23 = (((uw >> 16u) & 0x000000FFu) | ((uw >> 8u) & 0x00FF0000u)) | 0x64006400u;
                sb_u32[(gi << 1u) + 0u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p01) - k1152) * hd);
                sb_u32[(gi << 1u) + 1u] = rdna3_h2_to_u32((rdna3_u32_to_h2(p23) - k1152) * hd);
            }
        }
        __syncthreads();

        // 3) 8x A-fragment reuse across 4 HC streams x 2 col-tiles (16x16x16 WMMA)!
        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
            const v16hf a = ld_frag(&sA[warp * 16u + r16][ks]);
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                g[s][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, ld_frag(&sB[s][0u  + r16][ks]), g[s][0]);
                g[s][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, ld_frag(&sB[s][16u + r16][ks]), g[s][1]);
            }
        }
        __syncthreads();
    }

    // 4) Fused sigmoid(gate) * N_f16 stream-mean directly in registers + optional X_f16 cache store!
    #pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
        const uint32_t col = j0 + nt * 16u + r16;
        #pragma unroll
        for (uint32_t ei = 0u; ei < 8u; ++ei) {
            const uint32_t m = m0 + warp * 16u + (ei << 1u) + half_w;
            if (m < M) {
                const std::size_t n_base = static_cast<std::size_t>(m) * hn + col;
                float acc = 0.0f;
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const float nv = static_cast<float>(N_f16[n_base + static_cast<std::size_t>(s) * hidden_dim]);
                    const float gv = 1.0f / (1.0f + __expf(-g[s][nt][ei]));
                    acc = fmaf(gv, nv, acc);
                }
                const float xv = acc * 0.25f;
                const std::size_t out_idx = static_cast<std::size_t>(m) * hidden_dim + col;
                X_out[out_idx] = xv;
                if (X_f16) X_f16[out_idx] = static_cast<__fp16>(xv);
            }
        }
    }
#else
    (void)Lo; (void)B; (void)N_f16; (void)X_out; (void)X_f16; (void)M; (void)hidden_dim;
#endif
}
#endif

// Vectorized 128-bit Q6_K Fused HC up + sigmoid*N mix + fused XQ8 output for M == 1, hc_count == 4, lr == 256.
// Replaces byte-by-byte rad_ggml_unpack_w32_q8<Q6_K> with coalesced q8_ld_u32x4 loads (8 lanes/superblock x 4 HC streams = 32 lanes/warp!).
__global__ void __launch_bounds__(256)
k_hc_up_mix_q6_k_m1_hc4_lr256(const float* __restrict__ Lo,
                              const float* __restrict__ N_in,
                              const uint8_t* __restrict__ W_up,
                              float* __restrict__ X_out,
                              RadGgmlQ8_1* __restrict__ X_q8_out,
                              uint32_t hidden_dim, std::size_t row_bytes) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;   // 0..7
    const uint32_t lane  = tid & 31u;   // 0..31
    const uint32_t blk_d = blockIdx.x;
    const uint32_t d_base = blk_d << 5u;
    if (d_base >= hidden_dim) return;

    __shared__ RadGgmlQ8_1 s_lo[8];
    __shared__ float s_x[32];

    // Quantize Lo[0..255] -> s_lo[0..7] (all 8 warps in parallel!)
    {
        const float v = Lo[(warp << 5u) + lane];
        float am = fabsf(v);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, subwarp32_xor(am, sh));
        const float d_sc  = am * (1.0f / 127.0f);
        const float inv_d = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
        int32_t q = (d_sc > 0.0f) ? static_cast<int32_t>(rintf(v * inv_d)) : 0;
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        float qf = static_cast<float>(q);
        qf += subwarp32_xor(qf, 8);
        qf += subwarp32_xor(qf, 4);
        qf += subwarp32_xor(qf, 2);
        qf += subwarp32_xor(qf, 1);
        const uint32_t qu = static_cast<uint32_t>(q & 0xFF);
        const uint32_t b1 = subwarp32_down(qu, 1);
        const uint32_t b2 = subwarp32_down(qu, 2);
        const uint32_t b3 = subwarp32_down(qu, 3);
        if ((lane & 3u) == 0u) {
            s_lo[warp].q[lane >> 2u] = static_cast<int32_t>(qu | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
        }
        if (lane == 0u) {
            s_lo[warp].d  = d_sc;
            s_lo[warp].s0 = d_sc * qf;
        } else if (lane == 16u) {
            s_lo[warp].s1 = d_sc * qf;
        }
    }
    __syncthreads();

    const uint32_t c     = lane >> 3u;           // 0..3 (HC stream)
    const uint32_t sub   = lane & 7u;            // 0..7 (8 lanes cover entire 256-elem Q6_K superblock!)
    const uint32_t n     = sub >> 2u;            // 0..1
    const uint32_t is_hi = (sub >> 1u) & 1u;     // 0..1
    const uint32_t half  = sub & 1u;             // 0..1
    const uint32_t t0    = is_hi;
    const uint32_t t1    = is_hi + 2u;
    const uint32_t g0    = half << 2u;
    const uint32_t sh0   = t0 << 1u;
    const uint32_t sh1   = t1 << 1u;

    const RadGgmlQ8_1& x0 = s_lo[4u * n + t0];
    const RadGgmlQ8_1& x1 = s_lo[4u * n + t1];
    const int32_t x0q0 = x0.q[g0 + 0u], x0q1 = x0.q[g0 + 1u], x0q2 = x0.q[g0 + 2u], x0q3 = x0.q[g0 + 3u];
    const int32_t x1q0 = x1.q[g0 + 0u], x1q1 = x1.q[g0 + 1u], x1q2 = x1.q[g0 + 2u], x1q3 = x1.q[g0 + 3u];
    const float x0d = x0.d, x1d = x1.d;
    const float x0s = half ? x0.s1 : x0.s0;
    const float x1s = half ? x1.s1 : x1.s0;

    #pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t col   = warp + (it << 3u);
        const uint32_t d_col = d_base + col;
        const uint32_t row   = c * hidden_dim + d_col;
        const uint8_t* b     = W_up + static_cast<std::size_t>(row) * row_bytes;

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

        float gv = fmaf(ds0 * x0d, static_cast<float>(dp0),
                   fmaf(ds1 * x1d, static_cast<float>(dp1),
                   fmaf(-32.0f * ds0, x0s, -32.0f * ds1 * x1s)));
        gv += subwarp32_xor(gv, 4);
        gv += subwarp32_xor(gv, 2);
        gv += subwarp32_xor(gv, 1);
        float term = (sub == 0u) ? (__frcp_rn(1.0f + __expf(-gv)) * N_in[row]) : 0.0f;
        term += subwarp32_xor(term, 16);
        term += subwarp32_xor(term, 8);
        if (lane == 0u) {
            const float xv = term * 0.25f;
            X_out[d_col] = xv;
            if (X_q8_out) s_x[col] = xv;
        }
    }

    if (X_q8_out) {
        __syncthreads();
        if (warp == 0u) {
            const float v = s_x[lane];
            float am = fabsf(v);
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, subwarp32_xor(am, sh));
            const float d_sc  = am * (1.0f / 127.0f);
            const float inv_d = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
            int32_t q = (d_sc > 0.0f) ? static_cast<int32_t>(rintf(v * inv_d)) : 0;
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            float qf = static_cast<float>(q);
            qf += subwarp32_xor(qf, 8);
            qf += subwarp32_xor(qf, 4);
            qf += subwarp32_xor(qf, 2);
            qf += subwarp32_xor(qf, 1);
            const uint32_t qu = static_cast<uint32_t>(q & 0xFF);
            const uint32_t b1 = subwarp32_down(qu, 1);
            const uint32_t b2 = subwarp32_down(qu, 2);
            const uint32_t b3 = subwarp32_down(qu, 3);
            RadGgmlQ8_1& dst = X_q8_out[blk_d];
            if ((lane & 3u) == 0u) {
                dst.q[lane >> 2u] = static_cast<int32_t>(qu | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
            }
            if (lane == 0u) {
                dst.d  = d_sc;
                dst.s0 = d_sc * qf;
            } else if (lane == 16u) {
                dst.s1 = d_sc * qf;
            }
        }
    }
}

// Generic GGML (Q6_K / Q5_K / Q4_K / Q8_0) Fused HC up + sigmoid*N mix + optional fused XQ8 output
// for hc_count == 4, low_rank == 256, 1 <= M <= 8, hidden_dim % 32 == 0.
// Grid: (hidden_dim >> 5, 1, 1), Block: 256 threads (8 warps).
// Each block owns 32 consecutive output columns (1 exact Q8_1 block). Within each warp,
// all 4 HC streams (c = lane >> 3) x 8 units of lr=256 (u = lane & 7) run in parallel!
template <int T>
__global__ void __launch_bounds__(256)
k_hc_up_mix_ggml_hc4_lr256(const float* __restrict__ Lo,
                           const float* __restrict__ N_in,
                           const uint8_t* __restrict__ W_up,
                           float* __restrict__ X_out,
                           RadGgmlQ8_1* __restrict__ X_q8_out,
                           uint32_t M, uint32_t hidden_dim, std::size_t row_bytes) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;   // 0..7
    const uint32_t lane  = tid & 31u;   // 0..31
    const uint32_t blk_d = blockIdx.x;
    const uint32_t d_base = blk_d << 5u;
    if (d_base >= hidden_dim) return;

    __shared__ RadGgmlQ8_1 s_lo[8][8];
    __shared__ float s_x[8][32];

    // Step 1: Quantize Lo[0..M-1][0..255] -> s_lo[m][0..7] in LDS (8 warps cover all M*8 slabs).
    const uint32_t total_slabs = M << 3u;
    for (uint32_t ms = warp; ms < total_slabs; ms += 8u) {
        const uint32_t m = ms >> 3u;
        const uint32_t s = ms & 7u;
        const float v = Lo[static_cast<std::size_t>(m) * 256u + (s << 5u) + lane];
        float am = fabsf(v);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, subwarp32_xor(am, sh));
        const float d_sc  = am * (1.0f / 127.0f);
        const float inv_d = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
        int32_t q = (d_sc > 0.0f) ? static_cast<int32_t>(rintf(v * inv_d)) : 0;
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        float qf = static_cast<float>(q);
        qf += subwarp32_xor(qf, 8);
        qf += subwarp32_xor(qf, 4);
        qf += subwarp32_xor(qf, 2);
        qf += subwarp32_xor(qf, 1);
        const uint32_t qu = static_cast<uint32_t>(q & 0xFF);
        const uint32_t b1 = subwarp32_down(qu, 1);
        const uint32_t b2 = subwarp32_down(qu, 2);
        const uint32_t b3 = subwarp32_down(qu, 3);
        if ((lane & 3u) == 0u) {
            s_lo[m][s].q[lane >> 2u] = static_cast<int32_t>(qu | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
        }
        if (lane == 0u) {
            s_lo[m][s].d  = d_sc;
            s_lo[m][s].s0 = d_sc * qf;
        } else if (lane == 16u) {
            s_lo[m][s].s1 = d_sc * qf;
        }
    }
    __syncthreads();

    // Step 2: Each warp handles 4 columns (col = warp + it*8), reading each W_up row ONCE across all M tokens!
    const uint32_t c  = lane >> 3u;     // 0..3 (HC stream)
    const uint32_t u  = lane & 7u;      // 0..7 (32-elem unit of lr=256)
    const uint32_t hn = 4u * hidden_dim;
    #pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t col   = warp + (it << 3u);
        const uint32_t d_col = d_base + col;
        const uint32_t row   = c * hidden_dim + d_col;
        const uint8_t* w_row = W_up + static_cast<std::size_t>(row) * row_bytes;
        RadGgmlW32Q8 w{};
        rad_ggml_unpack_w32_q8<T>(w_row, static_cast<int>(u), &w);
        for (uint32_t m = 0u; m < M; ++m) {
            float gv = moe_w32_dot_q8_1_fast<T>(w, s_lo[m][u]);
            gv += subwarp32_xor(gv, 4);
            gv += subwarp32_xor(gv, 2);
            gv += subwarp32_xor(gv, 1);
            float term = (u == 0u)
                ? (__frcp_rn(1.0f + __expf(-gv)) * N_in[static_cast<std::size_t>(m) * hn + row])
                : 0.0f;
            term += subwarp32_xor(term, 16);
            term += subwarp32_xor(term, 8);
            if (lane == 0u) {
                const float xv = term * 0.25f;
                X_out[static_cast<std::size_t>(m) * hidden_dim + d_col] = xv;
                if (X_q8_out) s_x[m][col] = xv;
            }
        }
    }

    // Step 3: Optionally fuse X_out -> X_q8_out (eliminates k_quantize_q8_1 before next GEMM/MoE!).
    if (X_q8_out) {
        __syncthreads();
        if (warp < M) {
            const float v = s_x[warp][lane];
            float am = fabsf(v);
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, subwarp32_xor(am, sh));
            const float d_sc  = am * (1.0f / 127.0f);
            const float inv_d = (d_sc > 0.0f) ? (1.0f / d_sc) : 0.0f;
            int32_t q = (d_sc > 0.0f) ? static_cast<int32_t>(rintf(v * inv_d)) : 0;
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            float qf = static_cast<float>(q);
            qf += subwarp32_xor(qf, 8);
            qf += subwarp32_xor(qf, 4);
            qf += subwarp32_xor(qf, 2);
            qf += subwarp32_xor(qf, 1);
            const uint32_t qu = static_cast<uint32_t>(q & 0xFF);
            const uint32_t b1 = subwarp32_down(qu, 1);
            const uint32_t b2 = subwarp32_down(qu, 2);
            const uint32_t b3 = subwarp32_down(qu, 3);
            RadGgmlQ8_1& dst = X_q8_out[static_cast<std::size_t>(warp) * (hidden_dim >> 5u) + blk_d];
            if ((lane & 3u) == 0u) {
                dst.q[lane >> 2u] = static_cast<int32_t>(qu | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
            }
            if (lane == 0u) {
                dst.d  = d_sc;
                dst.s0 = d_sc * qf;
            } else if (lane == 16u) {
                dst.s1 = d_sc * qf;
            }
        }
    }
}

// Zero-LDS Zero-Barrier L0-Cached Grouped Gate+Up+Act for M <= 8, H == 2048:
// Processes gate then up sequentially per warp (halves live VGPRs vs holding 4 W32 structs at once!),
// 0 bytes LDS -> max wave occupancy on RDNA3, reads 9.2 KB XQ8 straight from 32 KB L0 cache!
template <int TG, int TU>
__global__ void __launch_bounds__(128)
k_moe_grouped_gate_up_h2048_msmall(const RadGgmlQ8_1* __restrict__ XQ8,
                                   const uint32_t* __restrict__ ExpOff,
                                   const int32_t* __restrict__ SortedPair,
                                   const uint8_t* __restrict__ GateExps,
                                   const uint8_t* __restrict__ UpExps,
                                   float* __restrict__ Act,
                                   uint32_t FF, uint32_t top_k,
                                   std::size_t g_rb, std::size_t g_eb,
                                   std::size_t u_rb, std::size_t u_eb, uint32_t gelu,
                                   const int32_t* __restrict__ ActiveExps = nullptr) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    const int32_t raw_eid = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (n >= FF || raw_eid < 0) return;
    const uint32_t eid  = static_cast<uint32_t>(raw_eid);

    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    if (p_end - p_beg == 1u) {
        const uint32_t pr = static_cast<uint32_t>(SortedPair[p_beg]);
        const RadGgmlQ8_1* xm = XQ8 + static_cast<std::size_t>(pr / top_k) * 64u;
        const RadGgmlQ8_1 x0 = xm[lane];
        const RadGgmlQ8_1 x1 = xm[lane + 32u];
        const uint8_t* g_row = GateExps + static_cast<std::size_t>(eid) * g_eb + static_cast<std::size_t>(n) * g_rb;
        const uint8_t* u_row = UpExps   + static_cast<std::size_t>(eid) * u_eb + static_cast<std::size_t>(n) * u_rb;
        float gv, uv;
        {
            RadGgmlW32Q8 w0{}, w1{};
            rad_ggml_unpack_w32_q8<TG>(g_row, static_cast<int>(lane), &w0);
            rad_ggml_unpack_w32_q8<TG>(g_row, static_cast<int>(lane + 32u), &w1);
            gv = subwarp32_sum(moe_w32_dot_q8_1_fast<TG>(w0, x0) + moe_w32_dot_q8_1_fast<TG>(w1, x1));
        }
        {
            RadGgmlW32Q8 w0{}, w1{};
            rad_ggml_unpack_w32_q8<TU>(u_row, static_cast<int>(lane), &w0);
            rad_ggml_unpack_w32_q8<TU>(u_row, static_cast<int>(lane + 32u), &w1);
            uv = subwarp32_sum(moe_w32_dot_q8_1_fast<TU>(w0, x0) + moe_w32_dot_q8_1_fast<TU>(w1, x1));
        }
        if (lane == 0u) {
            float act_v;
            if (gelu) {
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                act_v = 0.5f * gv * (1.0f + tanhf(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv))) * uv;
            } else {
                act_v = (gv * __frcp_rn(1.0f + __expf(-gv))) * uv;
            }
            Act[static_cast<std::size_t>(pr) * FF + n] = act_v;
        }
        return;
    }

    const uint32_t cnt = (p_end - p_beg < 8u) ? (p_end - p_beg) : 8u;
    uint32_t pt[8];
    float gv_arr[8];
    for (uint32_t t = 0u; t < cnt; ++t) {
        const uint32_t pr = static_cast<uint32_t>(SortedPair[p_beg + t]);
        pt[t] = ((pr / top_k) << 16u) | (pr & 0xFFFFu);
    }

    // Pass 1: Gate projection (packed pt[8] saves 8 VGPRs -> <=64 VGPRs max occupancy on RDNA3!)
    {
        RadGgmlW32Q8 gw0{}, gw1{};
        const uint8_t* g_row = GateExps + static_cast<std::size_t>(eid) * g_eb + static_cast<std::size_t>(n) * g_rb;
        rad_ggml_unpack_w32_q8<TG>(g_row, static_cast<int>(lane), &gw0);
        rad_ggml_unpack_w32_q8<TG>(g_row, static_cast<int>(lane + 32u), &gw1);
        for (uint32_t t = 0u; t < cnt; ++t) {
            const RadGgmlQ8_1* xm = XQ8 + static_cast<std::size_t>(pt[t] >> 16u) * 64u;
            gv_arr[t] = subwarp32_sum(
                moe_w32_dot_q8_1_fast<TG>(gw0, xm[lane]) +
                moe_w32_dot_q8_1_fast<TG>(gw1, xm[lane + 32u]));
        }
    }

    // Pass 2: Up projection + fused activation + store (reuses VGPRs!)
    {
        RadGgmlW32Q8 uw0{}, uw1{};
        const uint8_t* u_row = UpExps + static_cast<std::size_t>(eid) * u_eb + static_cast<std::size_t>(n) * u_rb;
        rad_ggml_unpack_w32_q8<TU>(u_row, static_cast<int>(lane), &uw0);
        rad_ggml_unpack_w32_q8<TU>(u_row, static_cast<int>(lane + 32u), &uw1);
        for (uint32_t t = 0u; t < cnt; ++t) {
            const RadGgmlQ8_1* xm = XQ8 + static_cast<std::size_t>(pt[t] >> 16u) * 64u;
            const float uv = subwarp32_sum(
                moe_w32_dot_q8_1_fast<TU>(uw0, xm[lane]) +
                moe_w32_dot_q8_1_fast<TU>(uw1, xm[lane + 32u]));
            if (lane == 0u) {
                const float gv = gv_arr[t];
                float act_v;
                if (gelu) {
                    constexpr float kSqrt2OverPi = 0.7978845608028654f;
                    act_v = 0.5f * gv * (1.0f + tanhf(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv))) * uv;
                } else {
                    act_v = (gv * __frcp_rn(1.0f + __expf(-gv))) * uv;
                }
                Act[static_cast<std::size_t>(pt[t] & 0xFFFFu) * FF + n] = act_v;
            }
        }
    }
}

// Wave H4: Grouped Gate+Up+Act with Fused Direct RadGgmlQ8_1 Output (M <= 8, H == 2048, (FF & 31) == 0).
// 256 threads = 8 warps x 4 rows/warp = 32 rows/CTA = 1 exact RadGgmlQ8_1 block!
// Reuses XQ8 4x per warp (8x in registers for cnt == 1), stages 1 KB s_act[8][32] in LDS,
// quantizes directly to ActQ8 -> eliminates 40 k_quantize_q8_1 launches/step + F32 Act DRAM traffic!
template <int TG, int TU>
__global__ void __launch_bounds__(1024)
k_moe_grouped_gate_up_h2048_msmall_q8out(const RadGgmlQ8_1* __restrict__ XQ8,
                                         const uint32_t* __restrict__ ExpOff,
                                         const int32_t* __restrict__ SortedPair,
                                         const uint8_t* __restrict__ GateExps,
                                         const uint8_t* __restrict__ UpExps,
                                         RadGgmlQ8_1* __restrict__ ActQ8,
                                         uint32_t FF, uint32_t top_k,
                                         std::size_t g_rb, std::size_t g_eb,
                                         std::size_t u_rb, std::size_t u_eb, uint32_t gelu,
                                         const int32_t* __restrict__ ActiveExps = nullptr) {
    const uint32_t warp   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t blk_n  = blockIdx.x;
    const uint32_t n_base = blk_n << 5u;
    const int32_t raw_eid = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (n_base >= FF || raw_eid < 0) return;
    const uint32_t eid   = static_cast<uint32_t>(raw_eid);
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    __shared__ float s_act[8][32];
    const uint32_t cnt = (p_end - p_beg < 8u) ? (p_end - p_beg) : 8u;
    const uint32_t n = n_base + warp;
    const uint8_t* g_row = GateExps + static_cast<std::size_t>(eid) * g_eb + static_cast<std::size_t>(n) * g_rb;
    const uint8_t* u_row = UpExps   + static_cast<std::size_t>(eid) * u_eb + static_cast<std::size_t>(n) * u_rb;

    uint32_t pt[8];
    if (cnt == 1u) {
        const uint32_t pr = static_cast<uint32_t>(SortedPair[p_beg]);
        pt[0] = pr;
        const RadGgmlQ8_1* xm = XQ8 + static_cast<std::size_t>(pr / top_k) * 64u;
        const RadGgmlQ8_1 x0 = xm[lane];
        const RadGgmlQ8_1 x1 = xm[lane + 32u];
        float gv, uv;
        {
            RadGgmlW32Q8 w0{}, w1{};
            rad_ggml_unpack_w32_q8<TG>(g_row, static_cast<int>(lane), &w0);
            rad_ggml_unpack_w32_q8<TG>(g_row, static_cast<int>(lane + 32u), &w1);
            gv = subwarp32_sum(moe_w32_dot_q8_1_fast<TG>(w0, x0) + moe_w32_dot_q8_1_fast<TG>(w1, x1));
        }
        {
            RadGgmlW32Q8 w0{}, w1{};
            rad_ggml_unpack_w32_q8<TU>(u_row, static_cast<int>(lane), &w0);
            rad_ggml_unpack_w32_q8<TU>(u_row, static_cast<int>(lane + 32u), &w1);
            uv = subwarp32_sum(moe_w32_dot_q8_1_fast<TU>(w0, x0) + moe_w32_dot_q8_1_fast<TU>(w1, x1));
        }
        if (lane == 0u) {
            float act_v;
            if (gelu) {
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                act_v = 0.5f * gv * (1.0f + tanhf(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv))) * uv;
            } else {
                act_v = (gv * __frcp_rn(1.0f + __expf(-gv))) * uv;
            }
            s_act[0][warp] = act_v;
        }
    } else {
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint32_t pr = static_cast<uint32_t>(SortedPair[p_beg + t]);
            pt[t] = ((pr / top_k) << 16u) | (pr & 0xFFFFu);
        }
        float gv_arr[8];
        {
            RadGgmlW32Q8 gw0{}, gw1{};
            rad_ggml_unpack_w32_q8<TG>(g_row, static_cast<int>(lane), &gw0);
            rad_ggml_unpack_w32_q8<TG>(g_row, static_cast<int>(lane + 32u), &gw1);
            for (uint32_t t = 0u; t < cnt; ++t) {
                const RadGgmlQ8_1* xm = XQ8 + static_cast<std::size_t>(pt[t] >> 16u) * 64u;
                gv_arr[t] = subwarp32_sum(
                    moe_w32_dot_q8_1_fast<TG>(gw0, xm[lane]) +
                    moe_w32_dot_q8_1_fast<TG>(gw1, xm[lane + 32u]));
            }
        }
        {
            RadGgmlW32Q8 uw0{}, uw1{};
            rad_ggml_unpack_w32_q8<TU>(u_row, static_cast<int>(lane), &uw0);
            rad_ggml_unpack_w32_q8<TU>(u_row, static_cast<int>(lane + 32u), &uw1);
            for (uint32_t t = 0u; t < cnt; ++t) {
                const RadGgmlQ8_1* xm = XQ8 + static_cast<std::size_t>(pt[t] >> 16u) * 64u;
                const float uv = subwarp32_sum(
                    moe_w32_dot_q8_1_fast<TU>(uw0, xm[lane]) +
                    moe_w32_dot_q8_1_fast<TU>(uw1, xm[lane + 32u]));
                if (lane == 0u) {
                    const float gv = gv_arr[t];
                    float act_v;
                    if (gelu) {
                        constexpr float kSqrt2OverPi = 0.7978845608028654f;
                        act_v = 0.5f * gv * (1.0f + tanhf(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv))) * uv;
                    } else {
                        act_v = (gv * __frcp_rn(1.0f + __expf(-gv))) * uv;
                    }
                    s_act[t][warp] = act_v;
                }
            }
        }
    }
    __syncthreads();

    if (warp < cnt) {
        const uint32_t pr = pt[warp] & 0xFFFFu;
        const float v = s_act[warp][lane];
        float am = fabsf(v);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, subwarp32_xor(am, sh));
        const float d   = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int qv = (am > 0.0f) ? static_cast<int>(rintf(v * inv)) : 0;
        if (qv > 127) qv = 127;
        if (qv < -127) qv = -127;

        float qf = static_cast<float>(qv);
        qf += subwarp32_xor(qf, 8);
        qf += subwarp32_xor(qf, 4);
        qf += subwarp32_xor(qf, 2);
        qf += subwarp32_xor(qf, 1);

        const uint32_t qu = static_cast<uint32_t>(qv & 0xFF);
        const uint32_t b1 = subwarp32_down(qu, 1);
        const uint32_t b2 = subwarp32_down(qu, 2);
        const uint32_t b3 = subwarp32_down(qu, 3);
        RadGgmlQ8_1& dst = ActQ8[static_cast<std::size_t>(pr) * (FF >> 5u) + blk_n];
        if ((lane & 3u) == 0u) {
            dst.q[lane >> 2u] = static_cast<int32_t>(qu | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
        }
        if (lane == 0u) {
            dst.d  = d;
            dst.s0 = d * qf;
        } else if (lane == 16u) {
            dst.s1 = d * qf;
        }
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
                                  std::size_t u_rb, std::size_t u_eb, uint32_t gelu,
                                  const int32_t* __restrict__ ActiveExps = nullptr) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n0   = blockIdx.x * 8u;
    const uint32_t n    = n0 + warp;
    const int32_t raw_eid = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_eid < 0) return;
    const uint32_t eid  = static_cast<uint32_t>(raw_eid);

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
// Supports optional SlotMap[eid] -> physical VRAM cache slot AND hoists weight unpack outside the token loop when H <= 1024!
__global__ void __launch_bounds__(128)
k_moe_grouped_up_relu_sqr_mxfp4(const RadGgmlQ8_1* __restrict__ XQ8,
                                const uint32_t* __restrict__ ExpOff,
                                const int32_t* __restrict__ SortedPair,
                                const uint8_t* __restrict__ UpExps,
                                float* __restrict__ Act,
                                uint32_t H, uint32_t FF, uint32_t top_k,
                                std::size_t row_bytes, std::size_t exp_bytes, float cap,
                                const int32_t* __restrict__ SlotMap = nullptr) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    const uint32_t eid  = blockIdx.y;
    if (n >= FF) return;

    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint32_t w_eid = SlotMap ? static_cast<uint32_t>(SlotMap[eid]) : eid;
    const uint8_t* u_row = UpExps + static_cast<std::size_t>(w_eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
    const uint32_t n_units = H >> 5u;

    if (n_units <= 32u) {
        RadGgmlW32Q8 wu{};
        if (lane < n_units) rad_ggml_unpack_w32_mxfp4(u_row, lane, &wu);
        for (uint32_t p = p_beg; p < p_end; ++p) {
            const int32_t pr = SortedPair[p];
            const uint32_t tok_m = static_cast<uint32_t>(pr) / top_k;
            float acc = 0.0f;
            if (lane < n_units) {
                const RadGgmlQ8_1& xq = XQ8[static_cast<std::size_t>(tok_m) * n_units + lane];
                int32_t dp = 0;
                #pragma unroll
                for (int g = 0; g < 8; ++g) dp = rad_ggml_sdot4(wu.q[g], xq.q[g], dp);
                acc = (wu.d0 * xq.d) * static_cast<float>(dp);
            }
            const float v = subwarp32_sum(acc);
            if (lane == 0u) {
                Act[static_cast<std::size_t>(pr) * FF + n] = relu_clamp_sqr_f32(v, cap);
            }
        }
        return;
    }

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

// Grouped down-projection + weighted scatter-add (quarter-warp fast path for FF <= 256, e.g. Qwen4 TP=2:
// 32 output rows/block, 8 lanes/row, 100% lane utilization, 32x shared-mem ActQ8 reuse!).
template <int T>
__global__ void __launch_bounds__(256)
k_moe_grouped_down_ggml_qw(const RadGgmlQ8_1* __restrict__ ActQ8,
                           const uint32_t* __restrict__ ExpOff,
                           const int32_t* __restrict__ SortedPair,
                           const float* __restrict__ TopWeights,
                           const uint8_t* __restrict__ DownExps,
                           float* __restrict__ Out,
                           uint32_t H, uint32_t FF, uint32_t top_k,
                           std::size_t row_bytes, std::size_t exp_bytes,
                           const int32_t* __restrict__ ActiveExps = nullptr) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t qwarp = tid >> 3u;  // 0..31 -> 32 output rows/block
    const uint32_t qlane = tid & 7u;   // 0..7  -> 1 unit/lane for FF <= 256
    const uint32_t n0    = blockIdx.x * 32u;
    const uint32_t n     = n0 + qwarp;
    const int32_t raw_eid = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_eid < 0) return;
    const uint32_t eid   = static_cast<uint32_t>(raw_eid);

    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint32_t n_units = FF >> 5u;
    RadGgmlW32Q8 w{};
    if (n < H && qlane < n_units) {
        const uint8_t* d_row = DownExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
        rad_ggml_unpack_w32_q8<T>(d_row, static_cast<int>(qlane), &w);
    }

    // Zero-barrier fast path for 1-token experts (~75% of active experts at M=4!):
    if (p_end == p_beg + 1u) {
        if (n < H) {
            const int32_t pr = SortedPair[p_beg];
            float s = (qlane < n_units) ? moe_w32_dot_q8_1_fast<T>(w, ActQ8[static_cast<std::size_t>(pr) * n_units + qlane]) : 0.0f;
            s += subwarp32_xor(s, 4);
            s += subwarp32_xor(s, 2);
            s += subwarp32_xor(s, 1);
            if (qlane == 0u) {
                const uint32_t tokm = static_cast<uint32_t>(pr) / top_k;
                atomicAdd(&Out[static_cast<std::size_t>(tokm) * H + n], TopWeights[pr] * s);
            }
        }
        return;
    }

    __shared__ RadGgmlQ8_1 s_act[8][8];
    __shared__ uint32_t s_tokm[8];
    __shared__ float s_tw[8];
    __shared__ float s_out[8][32];

    for (uint32_t pb = p_beg; pb < p_end; pb += 8u) {
        const uint32_t cnt = (p_end - pb < 8u) ? (p_end - pb) : 8u;
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_tokm[tid] = static_cast<uint32_t>(pr) / top_k;
            s_tw[tid]   = TopWeights[pr];
        }
        if (tid < cnt * 8u) {
            const uint32_t t_ld = tid >> 3u;
            const uint32_t u_ld = tid & 7u;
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
                    float s = (qlane < n_units) ? moe_w32_dot_q8_1_fast<T>(w, s_act[t][qlane]) : 0.0f;
                    s += subwarp32_xor(s, 4);
                    s += subwarp32_xor(s, 2);
                    s += subwarp32_xor(s, 1);
                    if (qlane == 0u) s_out[t][qwarp] = s_tw[t] * s;
                }
            }
        }
        __syncthreads();

        if (tid < cnt * 32u) {
            const uint32_t t   = tid >> 5u;
            const uint32_t col = tid & 31u;
            if (n0 + col < H) {
                atomicAdd(&Out[static_cast<std::size_t>(s_tokm[t]) * H + n0 + col], s_out[t][col]);
            }
        }
        __syncthreads();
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
                           std::size_t row_bytes, std::size_t exp_bytes,
                           const int32_t* __restrict__ ActiveExps = nullptr) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t hwarp = tid >> 4u;  // 0..15 -> 16 output rows/block
    const uint32_t hlane = tid & 15u;  // 0..15 -> 1 unit/lane for FF <= 512
    const uint32_t n     = blockIdx.x * 16u + hwarp;
    const int32_t raw_eid = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_eid < 0) return;
    const uint32_t eid   = static_cast<uint32_t>(raw_eid);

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
                        std::size_t row_bytes, std::size_t exp_bytes,
                        const int32_t* __restrict__ ActiveExps = nullptr) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    const int32_t raw_eid = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (n >= H || raw_eid < 0) return;
    const uint32_t eid  = static_cast<uint32_t>(raw_eid);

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
                         std::size_t row_bytes, std::size_t exp_bytes,
                         const int32_t* __restrict__ SlotMap = nullptr) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    const uint32_t eid  = blockIdx.y;
    if (n >= H) return;

    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const uint32_t w_eid = SlotMap ? static_cast<uint32_t>(SlotMap[eid]) : eid;
    const uint32_t n_units = FF >> 5u;
    const uint8_t* d_row = DownExps + static_cast<std::size_t>(w_eid) * exp_bytes + static_cast<std::size_t>(n) * row_bytes;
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

// RDNA3 1-perm E2M1->FP16x2 + v_dot2_f32_f16 Grouped MXFP4 Up + ReLU^2 (FP32 input, 0 Q8_1 quantize!).
__global__ void __launch_bounds__(128)
k_moe_grouped_up_relu_sqr_mxfp4_rdna3(const float* __restrict__ X,
                                      const uint32_t* __restrict__ ExpOff,
                                      const int32_t* __restrict__ SortedPair,
                                      const uint8_t* __restrict__ UpExps,
                                      float* __restrict__ Act,
                                      uint32_t H, uint32_t FF, uint32_t top_k,
                                      std::size_t row_bytes, std::size_t exp_bytes, float cap,
                                      const int32_t* __restrict__ SlotMap = nullptr,
                                      const int32_t* __restrict__ ActiveExps = nullptr,
                                      const uint8_t* __restrict__ HostUpExps = nullptr) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    const int32_t raw_eid = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (n >= FF || raw_eid < 0) return;
    const uint32_t eid  = static_cast<uint32_t>(raw_eid);

    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const int32_t raw_slot = SlotMap ? SlotMap[eid] : static_cast<int32_t>(eid);
    if (raw_slot < 0 && !HostUpExps) return;
    const uint8_t* exp_base = (raw_slot >= 0)
        ? (UpExps + static_cast<std::size_t>(raw_slot) * exp_bytes)
        : (HostUpExps + static_cast<std::size_t>(~raw_slot) * exp_bytes);
    const uint8_t* u_row = exp_base + static_cast<std::size_t>(n) * row_bytes;
    const uint32_t n_units = H >> 5u;

    if (n_units <= 32u) {
        // Coalesced aligned 32-bit nontemporal row load into tiny 2.2 KB LDS -> eliminates 17-byte unaligned loads!
        __shared__ uint32_t s_row[4][138]; // 32*17=544B = 136 dwords per warp
        const uint32_t row_dw = static_cast<uint32_t>((row_bytes + 3u) >> 2u);
        const uint32_t* u_dw = reinterpret_cast<const uint32_t*>(u_row);
        for (uint32_t i = lane; i < row_dw; i += 32u) {
            s_row[warp][i] = __builtin_nontemporal_load(u_dw + i);
        }
        __atomic_signal_fence(__ATOMIC_ACQ_REL);
        float w_scale = 0.0f;
        uint32_t w_lo[8], w_hi[8];
        if (lane < n_units) {
            const uint32_t boff = lane * 17u;
            const uint32_t dw_i = boff >> 2u;
            const uint32_t sh   = (boff & 3u) << 3u;
            const uint32_t d0 = s_row[warp][dw_i + 0u];
            const uint32_t d1 = s_row[warp][dw_i + 1u];
            const uint32_t d2 = s_row[warp][dw_i + 2u];
            const uint32_t d3 = s_row[warp][dw_i + 3u];
            const uint32_t d4 = s_row[warp][dw_i + 4u];
            const uint8_t sc_b = static_cast<uint8_t>((d0 >> sh) & 0xFFu);
            w_scale = e8m0_to_f32_full_gpu(sc_b);
            const uint32_t boff1 = boff + 1u;
            const uint32_t dw1   = boff1 >> 2u;
            const uint32_t sh1   = (boff1 & 3u) << 3u;
            uint32_t w4_arr[4];
            if (sh1 == 0u) {
                w4_arr[0] = s_row[warp][dw1 + 0u]; w4_arr[1] = s_row[warp][dw1 + 1u];
                w4_arr[2] = s_row[warp][dw1 + 2u]; w4_arr[3] = s_row[warp][dw1 + 3u];
            } else {
                const uint32_t p0 = (dw1 == dw_i) ? d0 : d1;
                const uint32_t p1 = (dw1 == dw_i) ? d1 : d2;
                const uint32_t p2 = (dw1 == dw_i) ? d2 : d3;
                const uint32_t p3 = (dw1 == dw_i) ? d3 : d4;
                const uint32_t p4 = (dw1 == dw_i) ? d4 : s_row[warp][dw1 + 4u];
                w4_arr[0] = __builtin_amdgcn_alignbit(p1, p0, sh1);
                w4_arr[1] = __builtin_amdgcn_alignbit(p2, p1, sh1);
                w4_arr[2] = __builtin_amdgcn_alignbit(p3, p2, sh1);
                w4_arr[3] = __builtin_amdgcn_alignbit(p4, p3, sh1);
            }
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t w4 = w4_arr[g];
                const uint32_t n0 =  w4        & 15u, n1 = (w4 >>  8u) & 15u;
                const uint32_t n2 = (w4 >> 16u) & 15u, n3 = (w4 >> 24u) & 15u;
                const uint32_t h0 = (w4 >>  4u) & 15u, h1 = (w4 >> 12u) & 15u;
                const uint32_t h2 = (w4 >> 20u) & 15u, h3 = (w4 >> 28u) & 15u;
                w_lo[g * 2u + 0u] = rdna3_e2m1_pair_to_f16x2(n0, n1);
                w_lo[g * 2u + 1u] = rdna3_e2m1_pair_to_f16x2(n2, n3);
                w_hi[g * 2u + 0u] = rdna3_e2m1_pair_to_f16x2(h0, h1);
                w_hi[g * 2u + 1u] = rdna3_e2m1_pair_to_f16x2(h2, h3);
            }
        }
        for (uint32_t p = p_beg; p < p_end; ++p) {
            const int32_t pr = SortedPair[p];
            const uint32_t tok_m = static_cast<uint32_t>(pr) / top_k;
            float acc = 0.0f;
            if (lane < n_units) {
                const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<std::size_t>(tok_m) * H + (lane << 5u));
                float d0 = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const float4 xv = x4[i];
                    const half2 h0 = __floats2half2_rn(xv.x, xv.y);
                    const half2 h1 = __floats2half2_rn(xv.z, xv.w);
                    d0 = rdna3_fdot2_u32(w_lo[i * 2u + 0u], *reinterpret_cast<const uint32_t*>(&h0), d0);
                    d0 = rdna3_fdot2_u32(w_lo[i * 2u + 1u], *reinterpret_cast<const uint32_t*>(&h1), d0);
                }
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const float4 xv = x4[4u + i];
                    const half2 h0 = __floats2half2_rn(xv.x, xv.y);
                    const half2 h1 = __floats2half2_rn(xv.z, xv.w);
                    d0 = rdna3_fdot2_u32(w_hi[i * 2u + 0u], *reinterpret_cast<const uint32_t*>(&h0), d0);
                    d0 = rdna3_fdot2_u32(w_hi[i * 2u + 1u], *reinterpret_cast<const uint32_t*>(&h1), d0);
                }
                acc = w_scale * d0;
            }
            const float v = subwarp32_sum(acc);
            if (lane == 0u) {
                Act[static_cast<std::size_t>(pr) * FF + n] = relu_clamp_sqr_f32(v, cap);
            }
        }
        return;
    }
    for (uint32_t p = p_beg; p < p_end; ++p) {
        const int32_t pr = SortedPair[p];
        const uint32_t tok_m = static_cast<uint32_t>(pr) / top_k;
        const float* x_m = X + static_cast<std::size_t>(tok_m) * H;
        float acc = 0.0f;
        for (uint32_t u = lane; u < n_units; u += 32u) {
            uint32_t x16[16];
            const float* xp = x_m + (u << 5u);
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const half2 hv = __floats2half2_rn(xp[i * 2u], xp[i * 2u + 1u]);
                x16[i] = *reinterpret_cast<const uint32_t*>(&hv);
            }
            acc += rdna3_dot32_mxfp4_f16x2(u_row, u, x16);
        }
        const float v = subwarp32_sum(acc);
        if (lane == 0u) Act[static_cast<std::size_t>(pr) * FF + n] = relu_clamp_sqr_f32(v, cap);
    }
#else
    (void)X; (void)ExpOff; (void)SortedPair; (void)UpExps; (void)Act;
    (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes; (void)cap; (void)SlotMap; (void)ActiveExps;
#endif
}

// RDNA3 1-perm E2M1->FP16x2 + v_dot2_f32_f16 Grouped MXFP4 Down + Weighted Scatter-Add!
__global__ void __launch_bounds__(128)
k_moe_grouped_down_mxfp4_rdna3(const float* __restrict__ Act,
                               const uint32_t* __restrict__ ExpOff,
                               const int32_t* __restrict__ SortedPair,
                               const float* __restrict__ TopWeights,
                               const uint8_t* __restrict__ DownExps,
                               float* __restrict__ Out,
                               uint32_t H, uint32_t FF, uint32_t top_k,
                               std::size_t row_bytes, std::size_t exp_bytes,
                               const int32_t* __restrict__ SlotMap = nullptr,
                               const int32_t* __restrict__ ActiveExps = nullptr,
                               const uint8_t* __restrict__ HostDownExps = nullptr) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    const int32_t raw_eid = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (n >= H || raw_eid < 0) return;
    const uint32_t eid  = static_cast<uint32_t>(raw_eid);

    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const int32_t raw_slot = SlotMap ? SlotMap[eid] : static_cast<int32_t>(eid);
    if (raw_slot < 0 && !HostDownExps) return;
    const uint32_t n_units = FF >> 5u;
    const uint8_t* exp_base = (raw_slot >= 0)
        ? (DownExps + static_cast<std::size_t>(raw_slot) * exp_bytes)
        : (HostDownExps + static_cast<std::size_t>(~raw_slot) * exp_bytes);
    const uint8_t* d_row = exp_base + static_cast<std::size_t>(n) * row_bytes;
    __shared__ uint32_t s_row[4][138]; // 32*17=544B = 136 dwords per warp (wave32 lockstep -> 0 barriers!)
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
        for (uint32_t u0 = 0u; u0 < n_units; u0 += 32u) {
            const uint32_t u = u0 + lane;
            uint32_t nz_mask = 0u;
            if (u < n_units) {
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const float4* a4 = reinterpret_cast<const float4*>(Act + static_cast<std::size_t>(pairs[t]) * FF + (u << 5u));
                    float s_or = 0.0f;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const float4 av = a4[i];
                        s_or += (av.x + av.y) + (av.z + av.w);
                    }
                    if (s_or != 0.0f) nz_mask |= (1u << t);
                }
            }
            if (__ballot(nz_mask != 0u) == 0u) continue;

            // Coalesced aligned 32-bit nontemporal load of 32-unit chunk (544B = 136 dwords) into warp-private LDS!
            const uint32_t chunk_u = min(32u, n_units - u0);
            const uint32_t chunk_dw = (chunk_u * 17u + 3u) >> 2u;
            const uint32_t* c_dw = reinterpret_cast<const uint32_t*>(d_row + static_cast<std::size_t>(u0) * 17u);
            for (uint32_t i = lane; i < chunk_dw; i += 32u) {
                s_row[warp][i] = __builtin_nontemporal_load(c_dw + i);
            }
            __atomic_signal_fence(__ATOMIC_ACQ_REL);
            if (nz_mask == 0u) continue;

            const uint32_t boff = lane * 17u;
            const uint32_t dw_i = boff >> 2u;
            const uint32_t sh   = (boff & 3u) << 3u;
            const uint32_t d0 = s_row[warp][dw_i + 0u];
            const uint32_t d1 = s_row[warp][dw_i + 1u];
            const uint32_t d2 = s_row[warp][dw_i + 2u];
            const uint32_t d3 = s_row[warp][dw_i + 3u];
            const uint32_t d4 = s_row[warp][dw_i + 4u];
            const float w_scale = e8m0_to_f32_full_gpu(static_cast<uint8_t>((d0 >> sh) & 0xFFu));
            const uint32_t boff1 = boff + 1u;
            const uint32_t dw1   = boff1 >> 2u;
            const uint32_t sh1   = (boff1 & 3u) << 3u;
            uint32_t w4_arr[4];
            if (sh1 == 0u) {
                w4_arr[0] = s_row[warp][dw1 + 0u]; w4_arr[1] = s_row[warp][dw1 + 1u];
                w4_arr[2] = s_row[warp][dw1 + 2u]; w4_arr[3] = s_row[warp][dw1 + 3u];
            } else {
                const uint32_t p0 = (dw1 == dw_i) ? d0 : d1;
                const uint32_t p1 = (dw1 == dw_i) ? d1 : d2;
                const uint32_t p2 = (dw1 == dw_i) ? d2 : d3;
                const uint32_t p3 = (dw1 == dw_i) ? d3 : d4;
                const uint32_t p4 = (dw1 == dw_i) ? d4 : s_row[warp][dw1 + 4u];
                w4_arr[0] = __builtin_amdgcn_alignbit(p1, p0, sh1);
                w4_arr[1] = __builtin_amdgcn_alignbit(p2, p1, sh1);
                w4_arr[2] = __builtin_amdgcn_alignbit(p3, p2, sh1);
                w4_arr[3] = __builtin_amdgcn_alignbit(p4, p3, sh1);
            }
            uint32_t w_lo[8], w_hi[8];
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t w4 = w4_arr[g];
                const uint32_t n0 =  w4        & 15u, n1 = (w4 >>  8u) & 15u;
                const uint32_t n2 = (w4 >> 16u) & 15u, n3 = (w4 >> 24u) & 15u;
                const uint32_t h0 = (w4 >>  4u) & 15u, h1 = (w4 >> 12u) & 15u;
                const uint32_t h2 = (w4 >> 20u) & 15u, h3 = (w4 >> 28u) & 15u;
                w_lo[g * 2u + 0u] = rdna3_e2m1_pair_to_f16x2(n0, n1);
                w_lo[g * 2u + 1u] = rdna3_e2m1_pair_to_f16x2(n2, n3);
                w_hi[g * 2u + 0u] = rdna3_e2m1_pair_to_f16x2(h0, h1);
                w_hi[g * 2u + 1u] = rdna3_e2m1_pair_to_f16x2(h2, h3);
            }
            #pragma unroll
            for (uint32_t t = 0u; t < kTileT; ++t) {
                if ((nz_mask & (1u << t)) != 0u) {
                    const float4* a4 = reinterpret_cast<const float4*>(Act + static_cast<std::size_t>(pairs[t]) * FF + (u << 5u));
                    float d0 = 0.0f;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const float4 av = a4[i];
                        const half2 h0 = __floats2half2_rn(av.x, av.y);
                        const half2 h1 = __floats2half2_rn(av.z, av.w);
                        d0 = rdna3_fdot2_u32(w_lo[i * 2u + 0u], *reinterpret_cast<const uint32_t*>(&h0), d0);
                        d0 = rdna3_fdot2_u32(w_lo[i * 2u + 1u], *reinterpret_cast<const uint32_t*>(&h1), d0);
                    }
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const float4 av = a4[4u + i];
                        const half2 h0 = __floats2half2_rn(av.x, av.y);
                        const half2 h1 = __floats2half2_rn(av.z, av.w);
                        d0 = rdna3_fdot2_u32(w_hi[i * 2u + 0u], *reinterpret_cast<const uint32_t*>(&h0), d0);
                        d0 = rdna3_fdot2_u32(w_hi[i * 2u + 1u], *reinterpret_cast<const uint32_t*>(&h1), d0);
                    }
                    acc[t] = fmaf(w_scale, d0, acc[t]);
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
#else
    (void)Act; (void)ExpOff; (void)SortedPair; (void)TopWeights; (void)DownExps; (void)Out;
    (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes; (void)SlotMap; (void)ActiveExps;
#endif
}

// ============================================================================
// RDNA3 Split-Plane MXFP4 Grouped MoE Kernels (Zero LDS Weight Staging, 100% uint4 Coalesced!)
// Weight layout per expert [N, K]:
//   Plane 0 [0 .. N*(K/2)):                 16B-aligned E2M1 nibbles (uint4 per 32 weights)
//   Plane 1 [N*(K/2) .. N*(K/2)+N*(K/32)):  E8M0 scale bytes (1B per 32 weights)
// Up writes ActHalf [M*top_k, FF] in FP16 (2x smaller!) + ActMask [M*top_k] uint64_t active 32-block mask!
// Down skips zero 32-blocks in 1 cycle BEFORE touching HBM weights or ActHalf!
// ============================================================================

// Fast 1-row/warp Zero-LDS Split-Plane MXFP4 Up + ReLU^2 + FP16 Act + 64-bit ActMask!
// Grid = ((FF + 7) / 8, gy_exps), Block = 256 (8 warps = 8 rows/block -> 4x higher CU saturation!).
// Reads pre-converted X_f16x2 (8 KB) straight from RDNA3 32 KB L0 cache with ZERO LDS and ZERO loop barriers!
__global__ void __launch_bounds__(256)
k_moe_grouped_up_relu_sqr_mxfp4_split_rdna3(const uint32_t* __restrict__ X_f16x2,
                                            const uint32_t* __restrict__ ExpOff,
                                            const int32_t* __restrict__ SortedPair,
                                            const uint8_t* __restrict__ UpExps,
                                            uint16_t* __restrict__ ActHalf,
                                            uint64_t* __restrict__ ActMask,
                                            uint32_t H, uint32_t FF, uint32_t top_k,
                                            std::size_t exp_bytes, float cap,
                                            const int32_t* __restrict__ SlotMap,
                                            const int32_t* __restrict__ ActiveExps) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n    = blockIdx.x * 8u + warp;
    const int32_t raw_eid = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (n >= FF || raw_eid < 0) return;
    const uint32_t eid = static_cast<uint32_t>(raw_eid);
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const int32_t raw_slot = SlotMap ? SlotMap[eid] : static_cast<int32_t>(eid);
    if (raw_slot < 0) return;

    const uint32_t n_units = H >> 5u; // 24 for H=768, 32 for H=1024
    const uint32_t h_pairs = H >> 1u;
    const uint8_t* exp_base = UpExps + static_cast<std::size_t>(raw_slot) * exp_bytes;
    const uint4*   nib_row  = reinterpret_cast<const uint4*>(exp_base) + static_cast<std::size_t>(n) * n_units;
    const uint8_t* sc_row   = exp_base + static_cast<std::size_t>(FF) * (H >> 1u) + static_cast<std::size_t>(n) * n_units;
    const uint32_t blk_ff   = n >> 5u;

    // Fast path for single-token expert (80%+ of M=4 MoE dispatches!): minimal VGPRs, zero LDS, zero barriers!
    if (p_end - p_beg == 1u) {
        const int32_t pr = SortedPair[p_beg];
        const uint32_t tok_m = static_cast<uint32_t>(pr) / top_k;
        float acc = 0.0f;
        if (lane < n_units) {
            const uint4 w4 = rdna3_ld_u4_nt(nib_row + lane);
            const float w_scale = e8m0_to_f32_full_gpu(__builtin_nontemporal_load(sc_row + lane));
            const uint4* x4 = reinterpret_cast<const uint4*>(X_f16x2 + static_cast<std::size_t>(tok_m) * h_pairs + (lane << 4u));
            acc = w_scale * rdna3_mxfp4_dot32_f16x2_s14_regs(w4, x4[0], x4[1], x4[2], x4[3]);
        }
        const float v = subwarp32_sum(acc) * 16384.0f;
        if (lane == 0u) {
            const float out_v = relu_clamp_sqr_f32(v, cap);
            const __half hv = __float2half(out_v);
            ActHalf[static_cast<std::size_t>(pr) * FF + n] = *reinterpret_cast<const uint16_t*>(&hv);
            if (out_v > 0.0f && blk_ff < 64u) {
                atomicOr(reinterpret_cast<unsigned long long*>(&ActMask[pr]), 1ULL << blk_ff);
            }
        }
        return;
    }

    // Multi-token expert: unpack weights once into registers and reuse across all tokens p in [p_beg, p_end)!
    float w_scale = 0.0f;
    uint32_t w_lo[8], w_hi[8];
    if (lane < n_units) {
        const uint4 w4 = rdna3_ld_u4_nt(nib_row + lane);
        w_scale = e8m0_to_f32_full_gpu(__builtin_nontemporal_load(sc_row + lane));
        const uint32_t w_arr[4] = {w4.x, w4.y, w4.z, w4.w};
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t wv = w_arr[g];
            w_lo[g * 2u + 0u] = rdna3_e2m1_pair_to_f16x2( wv        & 15u, (wv >>  8u) & 15u);
            w_lo[g * 2u + 1u] = rdna3_e2m1_pair_to_f16x2((wv >> 16u) & 15u, (wv >> 24u) & 15u);
            w_hi[g * 2u + 0u] = rdna3_e2m1_pair_to_f16x2((wv >>  4u) & 15u, (wv >> 12u) & 15u);
            w_hi[g * 2u + 1u] = rdna3_e2m1_pair_to_f16x2((wv >> 20u) & 15u, (wv >> 28u) & 15u);
        }
    }
    for (uint32_t p = p_beg; p < p_end; ++p) {
        const int32_t pr = SortedPair[p];
        const uint32_t tok_m = static_cast<uint32_t>(pr) / top_k;
        float acc = 0.0f;
        if (lane < n_units) {
            const uint4* x4 = reinterpret_cast<const uint4*>(X_f16x2 + static_cast<std::size_t>(tok_m) * h_pairs + (lane << 4u));
            const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
            float d0 = 0.0f;
            d0 = rdna3_fdot2_u32(w_lo[0], x0.x, d0); d0 = rdna3_fdot2_u32(w_lo[1], x0.y, d0);
            d0 = rdna3_fdot2_u32(w_lo[2], x0.z, d0); d0 = rdna3_fdot2_u32(w_lo[3], x0.w, d0);
            d0 = rdna3_fdot2_u32(w_lo[4], x1.x, d0); d0 = rdna3_fdot2_u32(w_lo[5], x1.y, d0);
            d0 = rdna3_fdot2_u32(w_lo[6], x1.z, d0); d0 = rdna3_fdot2_u32(w_lo[7], x1.w, d0);
            d0 = rdna3_fdot2_u32(w_hi[0], x2.x, d0); d0 = rdna3_fdot2_u32(w_hi[1], x2.y, d0);
            d0 = rdna3_fdot2_u32(w_hi[2], x2.z, d0); d0 = rdna3_fdot2_u32(w_hi[3], x2.w, d0);
            d0 = rdna3_fdot2_u32(w_hi[4], x3.x, d0); d0 = rdna3_fdot2_u32(w_hi[5], x3.y, d0);
            d0 = rdna3_fdot2_u32(w_hi[6], x3.z, d0); d0 = rdna3_fdot2_u32(w_hi[7], x3.w, d0);
            acc = w_scale * d0;
        }
        const float v = subwarp32_sum(acc);
        if (lane == 0u) {
            const float out_v = relu_clamp_sqr_f32(v, cap);
            const __half hv = __float2half(out_v);
            ActHalf[static_cast<std::size_t>(pr) * FF + n] = *reinterpret_cast<const uint16_t*>(&hv);
            if (out_v > 0.0f && blk_ff < 64u) {
                atomicOr(reinterpret_cast<unsigned long long*>(&ActMask[pr]), 1ULL << blk_ff);
            }
        }
    }
#else
    (void)X_f16x2; (void)ExpOff; (void)SortedPair; (void)UpExps; (void)ActHalf; (void)ActMask;
    (void)H; (void)FF; (void)top_k; (void)exp_bytes; (void)cap; (void)SlotMap; (void)ActiveExps;
#endif
}

#if SI_HIP_HAS_RDNA3_FDOT2
// Returns dot(e2m1 * 2^-14, a_f16x2); caller folds 16384.0f into final output scale!
__device__ __forceinline__ float rdna3_mxfp4_u4_dot_f16x2_4(uint4 w4, const uint4* a4) {
    return rdna3_mxfp4_dot32_f16x2_s14_regs(w4, a4[0], a4[1], a4[2], a4[3]);
}
#endif

// Ultra-fast 8-lane sub-warp MXFP4 Split Up+ReLU^2 kernel for H == 768 (n_units == 24):
// - 4 rows per wave32, 32 rows per block (= 1 complete blk_ff bit of ActMask!)
// - 100% lane utilization (0 idle lanes vs 25% idle in 1-warp-per-row!)
// - 3-way load ILP (3 uint4 weights in flight per lane), coalesced 64B ActHalf stores, 32x fewer atomicOrs!
__global__ void
#if defined(__GFX11__)
__launch_bounds__(256, 8)
#else
__launch_bounds__(256, 2)
#endif
k_moe_grouped_up_relu_sqr_mxfp4_split_h768_rdna3(const uint32_t* __restrict__ X_f16x2,
                                                 const uint32_t* __restrict__ ExpOff,
                                                 const int32_t* __restrict__ SortedPair,
                                                 const uint8_t* __restrict__ UpExps,
                                                 uint16_t* __restrict__ ActHalf,
                                                 uint64_t* __restrict__ ActMask,
                                                 uint32_t FF, uint32_t top_k,
                                                 std::size_t exp_bytes, float cap,
                                                 const int32_t* __restrict__ SlotMap,
                                                 const int32_t* __restrict__ ActiveExps) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t sub  = lane >> 3u;           // 0..3 (4 rows/wave)
    const uint32_t sl   = lane & 7u;            // 0..7 (3 units/lane: sl, sl+8, sl+16)
    const uint32_t row_in_blk = warp * 4u + sub; // 0..31
    const uint32_t blk_ff     = blockIdx.x;
    const uint32_t n0         = blk_ff * 32u;
    const uint32_t n          = n0 + row_in_blk;
    const int32_t raw_eid = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (raw_eid < 0 || n0 >= FF) return;
    const uint32_t eid = static_cast<uint32_t>(raw_eid);
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const int32_t raw_slot = SlotMap ? SlotMap[eid] : static_cast<int32_t>(eid);
    if (raw_slot < 0) return;

    constexpr uint32_t kUnits = 24u;
    constexpr uint32_t kHPairs = 384u;
    const uint8_t* exp_base = UpExps + static_cast<std::size_t>(raw_slot) * exp_bytes;
    const uint4*   nib_row  = reinterpret_cast<const uint4*>(exp_base) + static_cast<std::size_t>(n) * kUnits;
    const uint8_t* sc_row   = exp_base + static_cast<std::size_t>(FF) * 384u + static_cast<std::size_t>(n) * kUnits;

    // Issue all 3 weight + scale loads up front for 3-way memory ILP (reused across all tokens in [p_beg, p_end)!)
    const uint4 w4_0 = rdna3_ld_u4_nt(nib_row + sl);
    const uint4 w4_1 = rdna3_ld_u4_nt(nib_row + sl + 8u);
    const uint4 w4_2 = rdna3_ld_u4_nt(nib_row + sl + 16u);
    const float sc0 = e8m0_to_f32_full_gpu(__builtin_nontemporal_load(sc_row + sl));
    const float sc1 = e8m0_to_f32_full_gpu(__builtin_nontemporal_load(sc_row + sl + 8u));
    const float sc2 = e8m0_to_f32_full_gpu(__builtin_nontemporal_load(sc_row + sl + 16u));

    __shared__ uint16_t s_out[32];

    for (uint32_t p = p_beg; p < p_end; ++p) {
        const int32_t pr = SortedPair[p];
        const uint32_t tok_m = static_cast<uint32_t>(pr) / top_k;
        const uint32_t* x_tok = X_f16x2 + static_cast<std::size_t>(tok_m) * kHPairs;
        float acc = sc0 * rdna3_mxfp4_u4_dot_f16x2_4(w4_0, reinterpret_cast<const uint4*>(x_tok + (sl << 4u)));
        acc = fmaf(sc1, rdna3_mxfp4_u4_dot_f16x2_4(w4_1, reinterpret_cast<const uint4*>(x_tok + ((sl + 8u) << 4u))), acc);
        acc = fmaf(sc2, rdna3_mxfp4_u4_dot_f16x2_4(w4_2, reinterpret_cast<const uint4*>(x_tok + ((sl + 16u) << 4u))), acc);
        acc += subwarp32_xor(acc, 4);
        acc += subwarp32_xor(acc, 2);
        acc += subwarp32_xor(acc, 1);

        if (sl == 0u) {
            const float out_v = relu_clamp_sqr_f32(acc * 16384.0f, cap);
            const __half hv = __float2half(out_v);
            s_out[row_in_blk] = *reinterpret_cast<const uint16_t*>(&hv);
        }
        __syncthreads();
        if (tid < 16u) {
            reinterpret_cast<uint32_t*>(ActHalf + static_cast<std::size_t>(pr) * FF + n0)[tid] =
                reinterpret_cast<const uint32_t*>(s_out)[tid];
        }
        if (warp == 0u) {
            const bool nz = ((s_out[lane] & 0x7FFFu) != 0u);
            const unsigned long long bmask = __ballot(nz);
            if (lane == 0u && bmask != 0ULL && blk_ff < 64u) {
                atomicOr(reinterpret_cast<unsigned long long*>(&ActMask[pr]), 1ULL << blk_ff);
            }
        }
        if (p + 1u < p_end) __syncthreads();
    }
#else
    (void)X_f16x2; (void)ExpOff; (void)SortedPair; (void)UpExps; (void)ActHalf; (void)ActMask;
    (void)FF; (void)top_k; (void)exp_bytes; (void)cap; (void)SlotMap; (void)ActiveExps;
#endif
}

__global__ void
#if defined(__GFX11__)
__launch_bounds__(128, 16)
#else
__launch_bounds__(128, 4)
#endif
k_moe_grouped_down_mxfp4_split_rdna3(const uint16_t* __restrict__ ActHalf,
                                     const uint64_t* __restrict__ ActMask,
                                     const uint32_t* __restrict__ ExpOff,
                                     const int32_t* __restrict__ SortedPair,
                                     const float* __restrict__ TopWeights,
                                     const uint8_t* __restrict__ DownExps,
                                     float* __restrict__ Out,
                                     uint32_t H, uint32_t FF, uint32_t top_k,
                                     std::size_t exp_bytes,
                                     const int32_t* __restrict__ SlotMap,
                                     const int32_t* __restrict__ ActiveExps) {
#if SI_HIP_HAS_RDNA3_FDOT2
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    const int32_t raw_eid = ActiveExps ? ActiveExps[blockIdx.y] : static_cast<int32_t>(blockIdx.y);
    if (n >= H || raw_eid < 0) return;
    const uint32_t eid = static_cast<uint32_t>(raw_eid);
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg == p_end) return;

    const int32_t raw_slot = SlotMap ? SlotMap[eid] : static_cast<int32_t>(eid);
    if (raw_slot < 0) return;

    const uint32_t n_units = FF >> 5u; // 64 for FF=2048
    const uint8_t* exp_base = DownExps + static_cast<std::size_t>(raw_slot) * exp_bytes;
    const uint4*   nib_row  = reinterpret_cast<const uint4*>(exp_base) + static_cast<std::size_t>(n) * n_units;
    const uint8_t* sc_row   = exp_base + static_cast<std::size_t>(H) * (FF >> 1u) + static_cast<std::size_t>(n) * n_units;

    // Zero-LDS lean single-token fast path with 2-way load ILP for FF == 2048 (n_units == 64)!
    if (p_end - p_beg == 1u) {
        const int32_t pr = SortedPair[p_beg];
        const uint64_t mask = ActMask[pr];
        if (mask == 0ULL && n_units <= 64u) return;
        const uint16_t* act_row = ActHalf + static_cast<std::size_t>(pr) * FF;
        float acc = 0.0f;
        if (n_units == 64u) {
            const bool a0 = ((mask >> lane) & 1ULL) != 0ULL;
            const bool a1 = ((mask >> (lane + 32u)) & 1ULL) != 0ULL;
            uint4 w4_0{}, w4_1{};
            float sc0 = 0.0f, sc1 = 0.0f;
            if (a0) {
                w4_0 = rdna3_ld_u4_nt(nib_row + lane);
                sc0  = e8m0_to_f32_full_gpu(__builtin_nontemporal_load(sc_row + lane));
            }
            if (a1) {
                w4_1 = rdna3_ld_u4_nt(nib_row + lane + 32u);
                sc1  = e8m0_to_f32_full_gpu(__builtin_nontemporal_load(sc_row + lane + 32u));
            }
            if (a0) acc = fmaf(sc0, rdna3_mxfp4_u4_dot_f16x2_4(w4_0, reinterpret_cast<const uint4*>(act_row + (lane << 5u))), acc);
            if (a1) acc = fmaf(sc1, rdna3_mxfp4_u4_dot_f16x2_4(w4_1, reinterpret_cast<const uint4*>(act_row + ((lane + 32u) << 5u))), acc);
        } else {
            for (uint32_t u0 = 0u; u0 < n_units; u0 += 32u) {
                const uint32_t u = u0 + lane;
                if (u >= n_units || (u < 64u && ((mask >> u) & 1ULL) == 0ULL)) continue;
                const uint4 w4 = rdna3_ld_u4_nt(nib_row + u);
                const float w_scale = e8m0_to_f32_full_gpu(__builtin_nontemporal_load(sc_row + u));
                acc = fmaf(w_scale, rdna3_mxfp4_u4_dot_f16x2_4(w4, reinterpret_cast<const uint4*>(act_row + (u << 5u))), acc);
            }
        }
        const float dot = subwarp32_sum(acc);
        if (lane == 0u) {
            const uint32_t tok_m = static_cast<uint32_t>(pr) / top_k;
            atomicAdd(&Out[static_cast<std::size_t>(tok_m) * H + n], (TopWeights[pr] * 16384.0f) * dot);
        }
        return;
    }

    for (uint32_t pb = p_beg; pb < p_end; pb += 4u) {
        const uint32_t cnt = min(4u, p_end - pb);
        int32_t  pairs[4];
        uint64_t masks[4];
        float    acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint64_t union_mask = 0ULL;
        for (uint32_t t = 0u; t < cnt; ++t) {
            pairs[t] = SortedPair[pb + t];
            masks[t] = ActMask[pairs[t]];
            union_mask |= masks[t];
        }
        if (union_mask == 0ULL && n_units <= 64u) continue;

        if (n_units == 64u) {
            const bool a0 = ((union_mask >> lane) & 1ULL) != 0ULL;
            const bool a1 = ((union_mask >> (lane + 32u)) & 1ULL) != 0ULL;
            uint4 w4_0{}, w4_1{};
            float sc0 = 0.0f, sc1 = 0.0f;
            if (a0) {
                w4_0 = rdna3_ld_u4_nt(nib_row + lane);
                sc0  = e8m0_to_f32_full_gpu(__builtin_nontemporal_load(sc_row + lane));
            }
            if (a1) {
                w4_1 = rdna3_ld_u4_nt(nib_row + lane + 32u);
                sc1  = e8m0_to_f32_full_gpu(__builtin_nontemporal_load(sc_row + lane + 32u));
            }
            for (uint32_t t = 0u; t < cnt; ++t) {
                const uint16_t* arow = ActHalf + static_cast<std::size_t>(pairs[t]) * FF;
                if (a0 && (((masks[t] >> lane) & 1ULL) != 0ULL)) {
                    acc[t] = fmaf(sc0, rdna3_mxfp4_u4_dot_f16x2_4(w4_0, reinterpret_cast<const uint4*>(arow + (lane << 5u))), acc[t]);
                }
                if (a1 && (((masks[t] >> (lane + 32u)) & 1ULL) != 0ULL)) {
                    acc[t] = fmaf(sc1, rdna3_mxfp4_u4_dot_f16x2_4(w4_1, reinterpret_cast<const uint4*>(arow + ((lane + 32u) << 5u))), acc[t]);
                }
            }
        } else {
            for (uint32_t u0 = 0u; u0 < n_units; u0 += 32u) {
                const uint32_t u = u0 + lane;
                const bool active_u = (u < n_units) && ((u >= 64u) || ((union_mask >> u) & 1ULL) != 0ULL);
                if (!active_u) continue;
                const uint4 w4 = rdna3_ld_u4_nt(nib_row + u);
                const float w_scale = e8m0_to_f32_full_gpu(__builtin_nontemporal_load(sc_row + u));
                for (uint32_t t = 0u; t < cnt; ++t) {
                    if (u < 64u && ((masks[t] >> u) & 1ULL) == 0ULL) continue;
                    const float d0 = rdna3_mxfp4_u4_dot_f16x2_4(
                        w4, reinterpret_cast<const uint4*>(ActHalf + static_cast<std::size_t>(pairs[t]) * FF + (u << 5u)));
                    acc[t] = fmaf(w_scale, d0, acc[t]);
                }
            }
        }
        for (uint32_t t = 0u; t < cnt; ++t) {
            const float dot = subwarp32_sum(acc[t]);
            if (lane == 0u) {
                const uint32_t tok_m = static_cast<uint32_t>(pairs[t]) / top_k;
                atomicAdd(&Out[static_cast<std::size_t>(tok_m) * H + n], (TopWeights[pairs[t]] * 16384.0f) * dot);
            }
        }
    }
#else
    (void)ActHalf; (void)ActMask; (void)ExpOff; (void)SortedPair; (void)TopWeights; (void)DownExps; (void)Out;
    (void)H; (void)FF; (void)top_k; (void)exp_bytes; (void)SlotMap; (void)ActiveExps;
#endif
}

inline bool moe_dtype_supports_grouped(DType dt) noexcept {
    if (dt == DType::MXFP4 || dt == DType::NVFP4) return true;
    const int rad_ty = dtype_to_rad_ggml(dt);
    return (rad_ty >= RAD_GG_Q4_0 && rad_ty <= RAD_GG_IQ4_XS) ||
           (rad_ty >= RAD_GG_IQ2_XXS && rad_ty <= RAD_GG_IQ3_XXS);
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
        SI_MOE_GSP_CASE(RAD_GG_IQ2_XXS)
        SI_MOE_GSP_CASE(RAD_GG_IQ2_XS)
        SI_MOE_GSP_CASE(RAD_GG_IQ2_S)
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
        SI_MOE_GGU_CASE(RAD_GG_IQ2_XXS)
        SI_MOE_GGU_CASE(RAD_GG_IQ2_XS)
        SI_MOE_GGU_CASE(RAD_GG_IQ2_S)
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
                                            uint32_t E, uint32_t H, uint32_t FF, uint32_t top_k,
                                            const int32_t* SlotMap = nullptr,
                                            const int32_t* ActiveExps = nullptr,
                                            uint32_t grid_y_exps = 0u) {
    const std::size_t rb = dtype_nbytes(dt, FF);
    const std::size_t eb = static_cast<std::size_t>(H) * rb;
    const uint32_t gy = (ActiveExps && grid_y_exps > 0u) ? grid_y_exps : E;
    if (dt == DType::MXFP4) {
        const dim3 grd((H + 3u) / 4u, E, 1u);
        k_moe_grouped_down_mxfp4<<<grd, 128u, 0, stream>>>(
            ActQ8, ExpOff, SortedPair, TopWeights, DownExps, Out, H, FF, top_k, rb, eb, SlotMap);
        return true;
    }

    const int rad_ty = dtype_to_rad_ggml(dt);
    const bool use_qw = ((FF >> 5u) <= 8u);
    const bool use_hw = !use_qw && ((FF >> 5u) <= 16u);
    const dim3 grd(use_qw ? ((H + 31u) / 32u) : (use_hw ? ((H + 15u) / 16u) : ((H + 3u) / 4u)), gy, 1u);

#define SI_MOE_GDN_CASE(ENUM) \
    case ENUM: \
        if (use_qw) { \
            k_moe_grouped_down_ggml_qw<ENUM><<<grd, 256u, 0, stream>>>( \
                ActQ8, ExpOff, SortedPair, TopWeights, DownExps, Out, H, FF, top_k, rb, eb, ActiveExps); \
        } else if (use_hw) { \
            k_moe_grouped_down_ggml_hw<ENUM><<<grd, 256u, 0, stream>>>( \
                ActQ8, ExpOff, SortedPair, TopWeights, DownExps, Out, H, FF, top_k, rb, eb, ActiveExps); \
        } else { \
            k_moe_grouped_down_ggml<ENUM><<<grd, 128u, 0, stream>>>( \
                ActQ8, ExpOff, SortedPair, TopWeights, DownExps, Out, H, FF, top_k, rb, eb, ActiveExps); \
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
        SI_MOE_GDN_CASE(RAD_GG_IQ2_XXS)
        SI_MOE_GDN_CASE(RAD_GG_IQ2_XS)
        SI_MOE_GDN_CASE(RAD_GG_IQ2_S)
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

    // BM=64 x BN=64 x BK=128 fused Gate+Up INT8 Tensor Core tile (28.0 KB smem -> 3 CTAs/SM):
    // halves Gate+Up weight DRAM reads & IQ3_XXS/IQ4_XS unpacks whenever expert receives >32 tokens!
    union alignas(16) SmemMoeGU64 {
        struct {
            int32_t sA[64][33];
            int32_t sBg[64][33];
            int32_t sBu[64][33];
            float   sDa[64][4];
            float   sDg[64][4];
            float   sDu[64][4];
        } ab;
        float sOut[64][65];
    };
    __shared__ SmemMoeGU64 smem;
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

        float ga[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                          {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float ua[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                          {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            const uint32_t u_abs = (kt << 2) + u_ld;
            const uint32_t col8  = u_ld << 3;

            // 1. Load 64x128 activation tile (all 256 threads = 1 Q8_1 slab each, 0 idle threads!)
            if (r_ld < cnt) {
                const RadGgmlQ8_1& aq = XQ8[static_cast<std::size_t>(s_tokm[r_ld]) * n_units + u_abs];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sA[r_ld][col8 + j] = aq.q[j];
                smem.ab.sDa[r_ld][u_ld] = aq.d;
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sA[r_ld][col8 + j] = 0;
                smem.ab.sDa[r_ld][u_ld] = 0.0f;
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

            // 3. Fused Gate + Up INT8 Tensor Core MMA reusing a0..a3 and bg/bu across up to 4 M-tiles!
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

    // BM=64 x BN=64 x BK=128 Down INT8 Tensor Core tile (19.25 KB smem -> up to 5 CTAs/SM):
    // halves Down weight DRAM reads & unpacks for cnt > 32 AND cuts smem -31% vs BM=32/BK=256!
    const uint32_t grp     = lane >> 2;
    const uint32_t tig     = lane & 3u;
    const uint32_t r_ld    = tid >> 2;  // 0..63
    const uint32_t u_ld    = tid & 3u;  // 0..3 -> BK=128
    const uint32_t n_units = FF >> 5;
    const uint32_t n_kt    = (n_units + 3u) >> 2;

    const uint32_t gn_ld = n0 + r_ld;
    const uint8_t* d_row = (gn_ld < H)
        ? (DownExps + static_cast<std::size_t>(eid) * exp_bytes + static_cast<std::size_t>(gn_ld) * row_bytes)
        : nullptr;

    union alignas(16) SmemMoeDn64 {
        struct {
            int32_t sB[64][33];
            int32_t sA[64][33];
            float   sDb[64][4];
            float   sDa[64][4];
        } ab;
        float sOut[64][65];
    };
    __shared__ SmemMoeDn64 smem;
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

        float acc[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                           {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            const uint32_t u_abs = (kt << 2) + u_ld;
            const uint32_t col8  = u_ld << 3;
            // 1. Load 64x128 ActQ8 tile (all 256 threads = 1 slab each)
            if (r_ld < cnt && u_abs < n_units) {
                const RadGgmlQ8_1& aq = ActQ8[static_cast<std::size_t>(s_pairs[r_ld]) * n_units + u_abs];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sA[r_ld][col8 + j] = aq.q[j];
                smem.ab.sDa[r_ld][u_ld] = aq.d;
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sA[r_ld][col8 + j] = 0;
                smem.ab.sDa[r_ld][u_ld] = 0.0f;
            }
            // 2. Unpack 64x128 Down tile in 1 single pass (all 256 threads!)
            if (d_row && u_abs < n_units) {
                RadGgmlW32Q8 w;
                rad_ggml_unpack_w32_q8<TD>(d_row, static_cast<int>(u_abs), &w);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sB[r_ld][col8 + j] = w.q[j];
                smem.ab.sDb[r_ld][u_ld] = w.d0;
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) smem.ab.sB[r_ld][col8 + j] = 0;
                smem.ab.sDb[r_ld][u_ld] = 0.0f;
            }
            __syncthreads();

            const uint32_t kb_lim = (n_units - (kt << 2) < 4u) ? (n_units - (kt << 2)) : 4u;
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
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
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
    const uint32_t sf1 = subwarp32_down(sf0, 1);
    const uint32_t sf2 = subwarp32_down(sf0, 2);
    const uint32_t sf3 = subwarp32_down(sf0, 3);
    if (bid < total_blk && (threadIdx.x & 3u) == 0u) {
        dst_sf[bid >> 2u] = sf0 | (sf1 << 8u) | (sf2 << 16u) | (sf3 << 24u);
    }
#else
    (void)src; (void)dst_fp4; (void)dst_sf; (void)M; (void)K;
#endif
}

// Fused HC split-gate + row-major NVFP4 quantization (skips view_lo F32 buffer and k_copy_unpad_f32):
// Reads LoInj[tokens, in_stride] (in_stride % 16 == 0, e.g. N_pad), applies /hc_count + SiLU in registers,
// quantizes low_rank (multiple of 64) straight into dst_fp4/dst_sf, and writes 2*sigmoid(inj) to Inj.
__global__ void __launch_bounds__(256)
k_hc_split_gate_nvfp4(const float* __restrict__ LoInj,
                      uint32_t* __restrict__ dst_fp4,
                      uint32_t* __restrict__ dst_sf,
                      float* __restrict__ Inj,
                      uint32_t tokens, uint32_t low_rank,
                      uint32_t hc_count, uint32_t in_stride) {
#if defined(__CUDACC__)
    const uint32_t lr_blks   = low_rank >> 4u;
    const uint32_t total_blk = tokens * lr_blks;
    const uint32_t bid       = blockIdx.x * 256u + threadIdx.x;
    const float inv_hc       = 1.0f / static_cast<float>(hc_count);
    uint32_t sf0             = 0u;
    if (bid < total_blk) {
        const uint32_t t   = bid / lr_blks;
        const uint32_t blk = bid - t * lr_blks;
        const float* row_p = LoInj + static_cast<std::size_t>(t) * in_stride;
        const float4* sp   = reinterpret_cast<const float4*>(row_p + (blk << 4u));
        auto silu_hc = [inv_hc](float x) -> float {
            const float v = x * inv_hc;
            return v / (1.0f + expf(-v));
        };
        float y[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = sp[i];
            const float y0 = silu_hc(f.x);
            const float y1 = silu_hc(f.y);
            const float y2 = silu_hc(f.z);
            const float y3 = silu_hc(f.w);
            y[4 * i + 0] = y0; y[4 * i + 1] = y1; y[4 * i + 2] = y2; y[4 * i + 3] = y3;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        }
        const uint8_t sf_u8 = nvfp4_f32_to_ue4m3(amax * (kMoeNvfp4XScale / 6.0f));
        const float sc_eff  = nvfp4_ue4m3_to_f32(sf_u8);
        const float inv_sc  = (sc_eff > 0.0f) ? (kMoeNvfp4XScale / sc_eff) : 0.0f;
        const uint32_t w0 = nvfp4_pack_8(
            y[0] * inv_sc, y[1] * inv_sc, y[2] * inv_sc, y[3] * inv_sc,
            y[4] * inv_sc, y[5] * inv_sc, y[6] * inv_sc, y[7] * inv_sc);
        const uint32_t w1 = nvfp4_pack_8(
            y[8] * inv_sc, y[9] * inv_sc, y[10] * inv_sc, y[11] * inv_sc,
            y[12] * inv_sc, y[13] * inv_sc, y[14] * inv_sc, y[15] * inv_sc);
        *reinterpret_cast<uint2*>(dst_fp4 + static_cast<std::size_t>(bid) * 2u) = make_uint2(w0, w1);
        sf0 = static_cast<uint32_t>(sf_u8);

        if (blk == 0u && Inj) {
            const float* inj_src = row_p + low_rank;
            float* inj_dst = Inj + static_cast<std::size_t>(t) * hc_count;
            for (uint32_t c = 0u; c < hc_count; ++c) {
                const float v = inj_src[c] * inv_hc;
                inj_dst[c] = 2.0f / (1.0f + expf(-v));
            }
        }
    }
    const uint32_t sf1 = subwarp32_down(sf0, 1);
    const uint32_t sf2 = subwarp32_down(sf0, 2);
    const uint32_t sf3 = subwarp32_down(sf0, 3);
    if (bid < total_blk && (threadIdx.x & 3u) == 0u) {
        dst_sf[bid >> 2u] = sf0 | (sf1 << 8u) | (sf2 << 16u) | (sf3 << 24u);
    }
#else
    (void)LoInj; (void)dst_fp4; (void)dst_sf; (void)Inj;
    (void)tokens; (void)low_rank; (void)hc_count; (void)in_stride;
#endif
}

// Pure-register SWAR LOP3 decoder: maps 8x 4-bit IQ4_XS nibbles -> 8x 4-bit E2M1 nibbles (0 SMEM, 0 bank conflicts!)
#if defined(__CUDACC__)
__device__ __forceinline__ uint32_t si_iq4_xs_8nib_to_e2m1(uint32_t v) {
    const uint32_t b3 = (v >> 3u) & 0x11111111u;
    const uint32_t b2 = (v >> 2u) & 0x11111111u;
    const uint32_t b1 = (v >> 1u) & 0x11111111u;
    const uint32_t b0 =  v        & 0x11111111u;
    uint32_t t0, t1, y0, y1, y2;
    asm("lop3.b32 %0, %1, %2, %3, 0x9b;" : "=r"(t0) : "r"(b2), "r"(b1), "r"(b0));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(t1) : "r"(b2), "r"(b1), "r"(b0));
    asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(y0) : "r"(b3), "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, %2, %3, 0x47;" : "=r"(t0) : "r"(b2), "r"(b1), "r"(b0));
    asm("lop3.b32 %0, %1, %2, %3, 0xe4;" : "=r"(t1) : "r"(b2), "r"(b1), "r"(b0));
    asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(y1) : "r"(b3), "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, %2, %3, 0x3f;" : "=r"(t0) : "r"(b2), "r"(b1), "r"(b0));
    asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(t1) : "r"(b2), "r"(b1), "r"(b0));
    asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(y2) : "r"(b3), "r"(t1), "r"(t0));
    const uint32_t y3 = (~b3) & 0x11111111u;
    return (y3 << 3u) | ((y2 & 0x11111111u) << 2u) | ((y1 & 0x11111111u) << 1u) | (y0 & 0x11111111u);
}

__device__ __forceinline__ uint32_t si_pack_8_lo_nibbles(uint32_t q0, uint32_t q1) {
    uint32_t a = q0 & 0x0F0F0F0Fu;
    a = (a | (a >> 4u)) & 0x00FF00FFu;
    const uint32_t lo0 = (a | (a >> 8u)) & 0xFFFFu;
    uint32_t b = q1 & 0x0F0F0F0Fu;
    b = (b | (b >> 4u)) & 0x00FF00FFu;
    const uint32_t lo1 = (b | (b >> 8u)) & 0xFFFFu;
    return lo0 | (lo1 << 16u);
}

// Bit-packed IQ3_XXS magnitude -> E2M1 nibble table: {1, 2, 4, 5, 6, 6, 7, 7} (zero local memory).
__device__ __forceinline__ uint16_t si_iq3_grid_word_to_e2m1(uint32_t gw) {
    constexpr uint32_t kIq3MagPack = 0x77665421u;
    const uint32_t n0 = (kIq3MagPack >> (((gw >> 3u) & 7u) << 2u)) & 0xFu;
    const uint32_t n1 = (kIq3MagPack >> (((gw >> 11u) & 7u) << 2u)) & 0xFu;
    const uint32_t n2 = (kIq3MagPack >> (((gw >> 19u) & 7u) << 2u)) & 0xFu;
    const uint32_t n3 = (kIq3MagPack >> (((gw >> 27u) & 7u) << 2u)) & 0xFu;
    return static_cast<uint16_t>(n0 | (n1 << 4u) | (n2 << 8u) | (n3 << 12u));
}
#endif

// Fast 32-weight GGML -> NVFP4 (4x uint32 E2M1 + 2x UE4M3 packed in uint16_t):
// Direct constant E2M1 LUT for IQ3_XXS and bank-conflict-free LOP3 SWAR for IQ4_XS!
template <int T>
__device__ __forceinline__ void moe_unpack_w32_to_nvfp4(const uint8_t* row, uint32_t unit,
                                                        const uint16_t* s_iq3_e2m1,
                                                        uint32_t out_fp4[4], uint16_t& out_sf16) {
#if defined(__CUDACC__)
    if constexpr (T == RAD_GG_IQ3_XXS) {
        const uint32_t blk = unit >> 3u, u = unit & 7u;
        const uint8_t* b   = row + static_cast<std::size_t>(blk) * 98u;
        const float d      = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint8_t* qs  = b + 2u + 8u * u;
        const uintptr_t qa = reinterpret_cast<uintptr_t>(qs);
        uint32_t q0, q1, aux;
        if ((qa & 3u) == 0u) {
            q0  = *reinterpret_cast<const uint32_t*>(qs);
            q1  = *reinterpret_cast<const uint32_t*>(qs + 4u);
            aux = *reinterpret_cast<const uint32_t*>(b + 66u + 4u * u);
        } else if ((qa & 1u) == 0u) {
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(qs - 2u);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(qs + 2u);
            const uint32_t w2 = *reinterpret_cast<const uint32_t*>(qs + 6u);
            q0 = __funnelshift_r(w0, w1, 16u);
            q1 = __funnelshift_r(w1, w2, 16u);
            if (u < 7u) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(b + 64u + 4u * u);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(b + 68u + 4u * u);
                aux = __funnelshift_r(a0, a1, 16u);
            } else {
                aux = static_cast<uint32_t>(rad_ggml_ld_u16(b + 94u))
                    | (static_cast<uint32_t>(rad_ggml_ld_u16(b + 96u)) << 16u);
            }
        } else {
            q0  = static_cast<uint32_t>(rad_ggml_ld_u16(qs)) | (static_cast<uint32_t>(rad_ggml_ld_u16(qs + 2u)) << 16u);
            q1  = static_cast<uint32_t>(rad_ggml_ld_u16(qs + 4u)) | (static_cast<uint32_t>(rad_ggml_ld_u16(qs + 6u)) << 16u);
            aux = static_cast<uint32_t>(rad_ggml_ld_u16(b + 66u + 4u * u))
                | (static_cast<uint32_t>(rad_ggml_ld_u16(b + 68u + 4u * u)) << 16u);
        }
        const float db     = d * (0.5f + static_cast<float>(aux >> 28u)) * 0.5f;
        const uint8_t sf   = nvfp4_f32_to_ue4m3(fabsf(db) * (9.77f * kMoeNvfp4WScale));
        out_sf16 = static_cast<uint16_t>(sf) | (static_cast<uint16_t>(sf) << 8u);
        const uint32_t neg_mask = (db < 0.0f) ? 0x88888888u : 0u;
        #pragma unroll
        for (int ll = 0; ll < 4; ++ll) {
            const uint32_t s7  = (aux >> (7 * ll)) & 127u;
            const uint32_t sgn = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7u);
            const uint32_t qp  = (ll < 2) ? ((q0 >> (16 * ll)) & 0xFFFFu) : ((q1 >> (16 * (ll - 2))) & 0xFFFFu);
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
        out_fp4[0] = si_iq4_xs_8nib_to_e2m1(si_pack_8_lo_nibbles(qw[0], qw[1])) ^ neg_mask;
        out_fp4[1] = si_iq4_xs_8nib_to_e2m1(si_pack_8_lo_nibbles(qw[2], qw[3])) ^ neg_mask;
        out_fp4[2] = si_iq4_xs_8nib_to_e2m1(si_pack_8_lo_nibbles(qw[0] >> 4u, qw[1] >> 4u)) ^ neg_mask;
        out_fp4[3] = si_iq4_xs_8nib_to_e2m1(si_pack_8_lo_nibbles(qw[2] >> 4u, qw[3] >> 4u)) ^ neg_mask;
    } else {
        (void)s_iq3_e2m1;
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
    (void)row; (void)unit; (void)s_iq3_e2m1;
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
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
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
    const uint32_t mbase = wy * 16u;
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

    if constexpr (TG == RAD_GG_IQ3_XXS || TU == RAD_GG_IQ3_XXS) {
        s_iq3_e2m1[tid] = si_iq3_grid_word_to_e2m1(rad_ggml_tbl::rad_ggml_iq3xxs_grid[tid]);
    }


    for (uint32_t pb = p_beg; pb < p_end; pb += 128u) {
        const uint32_t cnt = (p_end - pb < 128u) ? (p_end - pb) : 128u;
        const uint32_t m_lim = (cnt > mbase) ? ((cnt - mbase + 31u) >> 5u) : 0u;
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
                uint32_t wf[4];
                uint16_t ws16 = 0u;
                moe_unpack_w32_to_nvfp4<TG>(g_row, u_abs, s_iq3_e2m1, wf, ws16);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) smem.ab.sBg[r_sub][col4 + j] = wf[j];
                gsf = static_cast<uint32_t>(ws16);

                moe_unpack_w32_to_nvfp4<TU>(u_row, u_abs, s_iq3_e2m1, wf, ws16);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) smem.ab.sBu[r_sub][col4 + j] = wf[j];
                usf = static_cast<uint32_t>(ws16);
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    smem.ab.sBg[r_sub][col4 + j] = 0u;
                    smem.ab.sBu[r_sub][col4 + j] = 0u;
                }
            }
            const uint32_t gsf_hi = subwarp32_down(gsf, 1);
            const uint32_t usf_hi = subwarp32_down(usf, 1);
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
                            const uint32_t r0  = mbase + mt * 32u + grp;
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
        #pragma unroll
        for (uint32_t mt = 0u; mt < 4u; ++mt) {
            if (mt < m_lim) {
                const uint32_t r0 = mbase + mt * 32u + grp;
                const uint32_t r1 = r0 + 8u;
                smem.sOut[r0][c0 + 0u] = act_fn(ga[mt][0], ua[mt][0]);
                smem.sOut[r0][c0 + 1u] = act_fn(ga[mt][1], ua[mt][1]);
                smem.sOut[r1][c0 + 0u] = act_fn(ga[mt][2], ua[mt][2]);
                smem.sOut[r1][c0 + 1u] = act_fn(ga[mt][3], ua[mt][3]);
            }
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
            const uint32_t sf1 = subwarp32_down( sf0, 1);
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
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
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

    if constexpr (TD == RAD_GG_IQ3_XXS) {
        s_iq3_e2m1[tid] = si_iq3_grid_word_to_e2m1(rad_ggml_tbl::rad_ggml_iq3xxs_grid[tid]);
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
            moe_unpack_w32_to_nvfp4<TD>(d_row, u_ld, s_iq3_e2m1, bf, bs16);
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
        const uint32_t bsf_hi = subwarp32_down(bsf, 1);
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
            #pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                if (mt < m_lim) {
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
        }

        // Direct register-to-global float2 reduction (eliminates sOut SMEM round-trip & halves L2 atomics!)
        const uint32_t c0 = nbase + tig * 2u;
        const uint32_t gc = n0 + c0;
        if (gc + 1u < H && ((H & 1u) == 0u)) {
            #pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                if (mt < m_lim) {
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
            }
        } else if (gc < H) {
            #pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                if (mt < m_lim) {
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
__global__ void __launch_bounds__(256, 4)
k_hc_up_mix_q8_nvfp4_tc(const uint32_t* __restrict__ LoFp4,
                        const uint32_t* __restrict__ LoSf,
                        const uint8_t* __restrict__ WUpQ8,
                        const __half* __restrict__ N_f16,
                        float* __restrict__ X_out,
                        uint32_t M, uint32_t H, uint32_t hc_count, uint32_t LR) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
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
    __shared__ uint32_t sSfb[64][5];    //  1.3 KB -> total 19.4 KB (4 blocks/SM!)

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

    auto max4_i8 = [](uint32_t w, int32_t m) -> int32_t {
        int32_t a0 = static_cast<int8_t>(w & 0xFFu);        a0 = a0 < 0 ? -a0 : a0;
        int32_t a1 = static_cast<int8_t>((w >> 8u) & 0xFFu); a1 = a1 < 0 ? -a1 : a1;
        int32_t a2 = static_cast<int8_t>((w >> 16u) & 0xFFu); a2 = a2 < 0 ? -a2 : a2;
        int32_t a3 = static_cast<int8_t>(w >> 24u);          a3 = a3 < 0 ? -a3 : a3;
        return max(m, max(max(a0, a1), max(a2, a3)));
    };
    auto pack8_i8 = [](uint32_t wa, uint32_t wb, float inv) -> uint32_t {
        return nvfp4_pack_8(
            static_cast<float>(static_cast<int8_t>(wa & 0xFFu)) * inv,
            static_cast<float>(static_cast<int8_t>((wa >> 8u) & 0xFFu)) * inv,
            static_cast<float>(static_cast<int8_t>((wa >> 16u) & 0xFFu)) * inv,
            static_cast<float>(static_cast<int8_t>(wa >> 24u)) * inv,
            static_cast<float>(static_cast<int8_t>(wb & 0xFFu)) * inv,
            static_cast<float>(static_cast<int8_t>((wb >> 8u) & 0xFFu)) * inv,
            static_cast<float>(static_cast<int8_t>((wb >> 16u) & 0xFFu)) * inv,
            static_cast<float>(static_cast<int8_t>(wb >> 24u)) * inv);
    };

    for (uint32_t c = 0u; c < hc_count; ++c) {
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

                const int32_t im0 = max4_i8(q3, max4_i8(q2, max4_i8(q1, max4_i8(q0, 0))));
                const int32_t im1 = max4_i8(q7, max4_i8(q6, max4_i8(q5, max4_i8(q4, 0))));
                const float ad_k = fabsf(d) * (kMoeNvfp4WScale / 6.0f);
                float sc0 = 0.0f, sc1 = 0.0f;
                sf16 = nvfp4_pair_f32_to_ue4m3(static_cast<float>(im0) * ad_k,
                                               static_cast<float>(im1) * ad_k, sc0, sc1);
                const float inv0 = (sc0 > 0.0f) ? __fdividef(d * kMoeNvfp4WScale, sc0) : 0.0f;
                const float inv1 = (sc1 > 0.0f) ? __fdividef(d * kMoeNvfp4WScale, sc1) : 0.0f;
                sB[r][col4 + 0u] = pack8_i8(q0, q1, inv0);
                sB[r][col4 + 1u] = pack8_i8(q2, q3, inv0);
                sB[r][col4 + 2u] = pack8_i8(q4, q5, inv1);
                sB[r][col4 + 3u] = pack8_i8(q6, q7, inv1);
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

// 1-pass Q8_0 [N, K] -> Row-Major NVFP4 (uint32 E2M1 + uint32 4xUE4M3) for pre-converted HC W_up:
// Converts 2.23 MB WUpQ8 ONCE per op_hc_read_fused instead of 23x redundantly across M-tiles!
__global__ void __launch_bounds__(256)
k_q8_to_nvfp4_rowmajor(const uint8_t* __restrict__ src_q8,
                       uint32_t* __restrict__ dst_fp4,
                       uint32_t* __restrict__ dst_sf,
                       uint32_t N, uint32_t K) {
#if defined(__CUDACC__)
    const uint32_t n_u = K >> 5u; // K % 64 == 0 => n_u is even
    const uint32_t total_u = N * n_u;
    const uint32_t bid = blockIdx.x * 256u + threadIdx.x;
    uint32_t sf16 = 0u;
    if (bid < total_u) {
        const uint8_t* b = src_q8 + static_cast<std::size_t>(bid) * 34u;
        const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
        const uint32_t q0 = q6k_ld_u32_aligned2(b + 2u);
        const uint32_t q1 = q6k_ld_u32_aligned2(b + 6u);
        const uint32_t q2 = q6k_ld_u32_aligned2(b + 10u);
        const uint32_t q3 = q6k_ld_u32_aligned2(b + 14u);
        const uint32_t q4 = q6k_ld_u32_aligned2(b + 18u);
        const uint32_t q5 = q6k_ld_u32_aligned2(b + 22u);
        const uint32_t q6 = q6k_ld_u32_aligned2(b + 26u);
        const uint32_t q7 = q6k_ld_u32_aligned2(b + 30u);

        auto max4_i8 = [](uint32_t w, int32_t m) -> int32_t {
            int32_t a0 = static_cast<int8_t>(w & 0xFFu);        a0 = a0 < 0 ? -a0 : a0;
            int32_t a1 = static_cast<int8_t>((w >> 8u) & 0xFFu); a1 = a1 < 0 ? -a1 : a1;
            int32_t a2 = static_cast<int8_t>((w >> 16u) & 0xFFu); a2 = a2 < 0 ? -a2 : a2;
            int32_t a3 = static_cast<int8_t>(w >> 24u);          a3 = a3 < 0 ? -a3 : a3;
            return max(m, max(max(a0, a1), max(a2, a3)));
        };
        auto pack8_i8 = [](uint32_t wa, uint32_t wb, float inv) -> uint32_t {
            return nvfp4_pack_8(
                static_cast<float>(static_cast<int8_t>(wa & 0xFFu)) * inv,
                static_cast<float>(static_cast<int8_t>((wa >> 8u) & 0xFFu)) * inv,
                static_cast<float>(static_cast<int8_t>((wa >> 16u) & 0xFFu)) * inv,
                static_cast<float>(static_cast<int8_t>(wa >> 24u)) * inv,
                static_cast<float>(static_cast<int8_t>(wb & 0xFFu)) * inv,
                static_cast<float>(static_cast<int8_t>((wb >> 8u) & 0xFFu)) * inv,
                static_cast<float>(static_cast<int8_t>((wb >> 16u) & 0xFFu)) * inv,
                static_cast<float>(static_cast<int8_t>(wb >> 24u)) * inv);
        };
        const int32_t im0 = max4_i8(q3, max4_i8(q2, max4_i8(q1, max4_i8(q0, 0))));
        const int32_t im1 = max4_i8(q7, max4_i8(q6, max4_i8(q5, max4_i8(q4, 0))));
        const float ad_k = fabsf(d) * (kMoeNvfp4WScale / 6.0f);
        float sc0 = 0.0f, sc1 = 0.0f;
        sf16 = nvfp4_pair_f32_to_ue4m3(static_cast<float>(im0) * ad_k,
                                       static_cast<float>(im1) * ad_k, sc0, sc1);
        const float inv0 = (sc0 > 0.0f) ? __fdividef(d * kMoeNvfp4WScale, sc0) : 0.0f;
        const float inv1 = (sc1 > 0.0f) ? __fdividef(d * kMoeNvfp4WScale, sc1) : 0.0f;
        *reinterpret_cast<uint4*>(dst_fp4 + static_cast<std::size_t>(bid) * 4u) = make_uint4(
            pack8_i8(q0, q1, inv0), pack8_i8(q2, q3, inv0),
            pack8_i8(q4, q5, inv1), pack8_i8(q6, q7, inv1));
    }
    const uint32_t sf16_hi = subwarp32_down(sf16, 1);
    if (bid < total_u && (threadIdx.x & 1u) == 0u) {
        dst_sf[bid >> 1u] = sf16 | (sf16_hi << 16u);
    }
#else
    (void)src_q8; (void)dst_fp4; (void)dst_sf; (void)N; (void)K;
#endif
}

// Fused Blackwell sm_120a NVFP4 Tensor Core HC Up + Mix from pre-converted L2-hot NVFP4 W_up:
// Zero Q8_0 decode inside M-tiles (pure coalesced uint4 L2 loads + m16n8k64.block_scale + fused mix)!
__global__ void __launch_bounds__(256, 4)
k_hc_up_mix_nvfp4_tc(const uint32_t* __restrict__ LoFp4,
                     const uint32_t* __restrict__ LoSf,
                     const uint32_t* __restrict__ WUpFp4,
                     const uint32_t* __restrict__ WUpSf,
                     const __half* __restrict__ N_f16,
                     float* __restrict__ X_out,
                     uint32_t M, uint32_t H, uint32_t hc_count, uint32_t LR) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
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

    __shared__ uint32_t sA[64][33];     //  8.4 KB
    __shared__ uint32_t sSfa[64][5];    //  1.3 KB
    __shared__ uint32_t sB[64][33];     //  8.4 KB
    __shared__ uint32_t sSfb[64][5];    //  1.3 KB -> 19.4 KB (4 blocks/SM!)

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
            sA[r][col4 + 0u] = v4.x; sA[r][col4 + 1u] = v4.y;
            sA[r][col4 + 2u] = v4.z; sA[r][col4 + 3u] = v4.w;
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
        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t r  = p * 32u + r_sub;
            const uint32_t gd = d0 + r;
            if (gd < H && col4 < k_u32) {
                const std::size_t wrow = static_cast<std::size_t>(c) * H + gd;
                const uint4 v4 = *reinterpret_cast<const uint4*>(
                    WUpFp4 + wrow * k_u32 + col4);
                sB[r][col4 + 0u] = v4.x; sB[r][col4 + 1u] = v4.y;
                sB[r][col4 + 2u] = v4.z; sB[r][col4 + 3u] = v4.w;
                if (u_sub < k_sf4) {
                    sSfb[r][u_sub] = WUpSf[wrow * k_sf4 + u_sub];
                }
            } else if (col4 < k_u32) {
                sB[r][col4 + 0u] = 0u; sB[r][col4 + 1u] = 0u;
                sB[r][col4 + 2u] = 0u; sB[r][col4 + 3u] = 0u;
                if (u_sub < k_sf4) sSfb[r][u_sub] = 0u;
            }
        }
        __syncthreads();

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
                const uint32_t sfa = sSfa[r0 + ((tig & 1u) << 3u)][kb];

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

        // Coalesced 128B-per-row uint4 load of N_f16[m0..m0+63, c*H+d0..d0+63] into dead sB (0 extra SMEM!)
        __syncthreads();
        if (d0 + 64u <= H) {
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t r  = p * 32u + r_sub;
                const uint32_t gm = m0 + r;
                if (gm < M) {
                    const uint4 v4 = *reinterpret_cast<const uint4*>(
                        N_f16 + static_cast<std::size_t>(gm) * hn + static_cast<std::size_t>(c) * H + d0 + (u_sub << 3u));
                    sB[r][col4 + 0u] = v4.x; sB[r][col4 + 1u] = v4.y;
                    sB[r][col4 + 2u] = v4.z; sB[r][col4 + 3u] = v4.w;
                }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const uint32_t r0  = wy * 32u + mi * 16u + grp;
                const uint32_t r1  = r0 + 8u;
                const uint32_t gm0 = m0 + r0;
                const uint32_t gm1 = m0 + r1;
                #pragma unroll
                for (uint32_t ni = 0u; ni < 2u; ++ni) {
                    const uint32_t c_h2 = wx * 8u + ni * 4u + tig;
                    if (gm0 < M) {
                        const uint32_t w0 = sB[r0][c_h2];
                        const float2 nf0 = __half22float2(*reinterpret_cast<const __half2*>(&w0));
                        x_acc[mi][ni][0] = fmaf(nf0.x, 1.0f / (1.0f + __expf(-g[mi][ni][0] * kMoeNvfp4InvScale)), x_acc[mi][ni][0]);
                        x_acc[mi][ni][1] = fmaf(nf0.y, 1.0f / (1.0f + __expf(-g[mi][ni][1] * kMoeNvfp4InvScale)), x_acc[mi][ni][1]);
                    }
                    if (gm1 < M) {
                        const uint32_t w1 = sB[r1][c_h2];
                        const float2 nf1 = __half22float2(*reinterpret_cast<const __half2*>(&w1));
                        x_acc[mi][ni][2] = fmaf(nf1.x, 1.0f / (1.0f + __expf(-g[mi][ni][2] * kMoeNvfp4InvScale)), x_acc[mi][ni][2]);
                        x_acc[mi][ni][3] = fmaf(nf1.y, 1.0f / (1.0f + __expf(-g[mi][ni][3] * kMoeNvfp4InvScale)), x_acc[mi][ni][3]);
                    }
                }
            }
        } else {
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
    (void)LoFp4; (void)LoSf; (void)WUpFp4; (void)WUpSf; (void)N_f16; (void)X_out;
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
    const uint32_t e1 = subwarp32_down(e0, 1);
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
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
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
            const uint32_t e1 = subwarp32_down(e0, 1);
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
            const uint32_t r0 = mt * 16u + grp;
            const uint32_t r1 = r0 + 8u;
            smem.sOut[r0][c0 + 0u] = relu_clamp_sqr_f32(acc[mt][0], relu_clamp);
            smem.sOut[r0][c0 + 1u] = relu_clamp_sqr_f32(acc[mt][1], relu_clamp);
            smem.sOut[r1][c0 + 0u] = relu_clamp_sqr_f32(acc[mt][2], relu_clamp);
            smem.sOut[r1][c0 + 1u] = relu_clamp_sqr_f32(acc[mt][3], relu_clamp);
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
            const uint32_t e1 = subwarp32_down( e0, 1);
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
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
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
            const uint32_t e1 = subwarp32_down(e0, 1);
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

// 8b. Cooperative Single-Launch M==1 GDN Step (conv1d + l2norm_qk + 8-lane 128B-coalesced recurrence + rmsnorm_gate):
//     90 sequential launches -> 30 launches; 8 lanes/row (s_reg[4]) cuts registers ~96->~48 (0 spill),
//     doubles active blocks (128->256 = 3.05 waves on 84 SMs), and achieves full 128B cache-line coalescing!
//     Requirements: seq_len == 1, head_k_dim == 128, (head_v_dim % 32) == 0, block = 128.
template <bool HasMultiR = true>
__global__ void __launch_bounds__(128, 4)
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
              uint32_t householder_count, RadGgmlQ8_1* __restrict__ OutQ8) {
    namespace cg = cooperative_groups;
    auto grid = cg::this_grid();

    const uint32_t tid  = threadIdx.x;  // 0..127
    const uint32_t warp = tid >> 5u;    // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t hist_len = (conv_w_k > 1u) ? (conv_w_k - 1u) : 1u;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    // Phase 1: Conv1d + SiLU across all blocks (wait for upstream QKVZ/BA GEMVs under PDL)
    si_pdl_wait();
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

    const uint32_t R = HasMultiR ? ((householder_count > 0u) ? householder_count : 1u) : 1u;
    __shared__ float s_red2[4];

    // Phase 2+3 Fused: inline L2Norm on Q/K (eliminates 1 full grid.sync() barrier & ConvOut global R/W!)
    // + 8-lane striped 128B-coalesced SsmState recurrence (16 rows/block, s4[j*8 + sub8] = full 128B cache lines!).
    const uint32_t v_blocks_per_head = head_v_dim >> 4u;
    const uint32_t total_vb = n_v_heads * v_blocks_per_head;
    const uint32_t kv_repeat = (n_k_heads > 0u) ? (n_v_heads / n_k_heads) : 1u;
    const uint32_t q_dim = n_k_heads * 128u;
    const uint32_t sub8  = tid & 7u;

    for (uint32_t vb = blockIdx.x; vb < total_vb; vb += gridDim.x) {
        const uint32_t vh   = vb / v_blocks_per_head;
        const uint32_t vblk = vb % v_blocks_per_head;
        const uint32_t iv   = vblk * 16u + (tid >> 3u);
        const uint32_t kh   = (tiled_v_heads && n_k_heads > 0u) ? (vh % n_k_heads)
                                                                : (vh / (kv_repeat > 0u ? kv_repeat : 1u));
        const float qv = ConvOut[kh * 128u + tid];
        const float kv = ConvOut[q_dim + kh * 128u + tid];
        const float qs = subwarp32_sum(qv * qv);
        const float ks = subwarp32_sum(kv * kv);
        if (lane == 0u) { s_red[warp] = qs; s_red2[warp] = ks; }
        __syncthreads();
        const float inv_q = rsqrtf((s_red[0] + s_red[1]) + (s_red[2] + s_red[3]) + 1e-6f) * 0.08838834764831845f;
        const float inv_k = rsqrtf((s_red2[0] + s_red2[1]) + (s_red2[2] + s_red2[3]) + 1e-6f);
        s_q[tid] = qv * inv_q;
        s_k[tid] = kv * inv_k;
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
            SsmState + (static_cast<std::size_t>(vh) * head_v_dim + iv) * 128u);
        const float4* sk4 = reinterpret_cast<const float4*>(s_k);
        const float4* sq4 = reinterpret_cast<const float4*>(s_q);
        float4 s_reg[4];
        float pred_part = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t idx = (j << 3u) + sub8;
            const float4 v4 = s4[idx];
            const float4 k4 = sk4[idx];
            const float4 sr = make_float4(v4.x * decay, v4.y * decay, v4.z * decay, v4.w * decay);
            s_reg[j] = sr;
            pred_part = fmaf(sr.x, k4.x, fmaf(sr.y, k4.y, fmaf(sr.z, k4.z, fmaf(sr.w, k4.w, pred_part))));
        }
        {
            const float beta0 = BA ? (1.0f / (1.0f + expf(-BA[vh]))) : 1.0f;
            pred_part += subwarp32_xor(pred_part, 1);
            pred_part += subwarp32_xor(pred_part, 2);
            const float pred = pred_part + subwarp32_xor(pred_part, 4);
            const float v_in = ConvOut[(1u + R) * q_dim + vh * head_v_dim + iv];
            const float delta = beta0 * (v_in - pred);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float4 k4 = sk4[(j << 3u) + sub8];
                s_reg[j].x = fmaf(delta, k4.x, s_reg[j].x);
                s_reg[j].y = fmaf(delta, k4.y, s_reg[j].y);
                s_reg[j].z = fmaf(delta, k4.z, s_reg[j].z);
                s_reg[j].w = fmaf(delta, k4.w, s_reg[j].w);
            }
        }
        if constexpr (HasMultiR) {
            for (uint32_t step = 1u; step < R; ++step) {
                __syncthreads();
                const float ksv = ConvOut[q_dim + (step * n_k_heads + kh) * 128u + tid];
                const float kss = subwarp32_sum(ksv * ksv);
                if (lane == 0u) s_red2[warp] = kss;
                __syncthreads();
                const float inv_ks = rsqrtf((s_red2[0] + s_red2[1]) + (s_red2[2] + s_red2[3]) + 1e-6f);
                s_k[tid] = ksv * inv_ks;
                __syncthreads();
                float pp = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float4 k4 = sk4[(j << 3u) + sub8];
                    pp = fmaf(s_reg[j].x, k4.x, fmaf(s_reg[j].y, k4.y, fmaf(s_reg[j].z, k4.z, fmaf(s_reg[j].w, k4.w, pp))));
                }
                pp += subwarp32_xor(pp, 1);
                pp += subwarp32_xor(pp, 2);
                const float pred = pp + subwarp32_xor(pp, 4);
                const float beta = BA ? (1.0f / (1.0f + expf(-BA[step * n_v_heads + vh]))) : 1.0f;
                const float v_in = ConvOut[(1u + R) * q_dim + (step * n_v_heads + vh) * head_v_dim + iv];
                const float delta = beta * (v_in - pred);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float4 k4 = sk4[(j << 3u) + sub8];
                    s_reg[j].x = fmaf(delta, k4.x, s_reg[j].x);
                    s_reg[j].y = fmaf(delta, k4.y, s_reg[j].y);
                    s_reg[j].z = fmaf(delta, k4.z, s_reg[j].z);
                    s_reg[j].w = fmaf(delta, k4.w, s_reg[j].w);
                }
            }
        }

        float out_part = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t idx = (j << 3u) + sub8;
            const float4 sr = s_reg[j];
            s4[idx] = sr;
            const float4 q4 = sq4[idx];
            out_part = fmaf(sr.x, q4.x, fmaf(sr.y, q4.y, fmaf(sr.z, q4.z, fmaf(sr.w, q4.w, out_part))));
        }
        out_part += subwarp32_xor(out_part, 1);
        out_part += subwarp32_xor(out_part, 2);
        const float oh_val = out_part + subwarp32_xor(out_part, 4);
        if (sub8 == 0u) {
            Out[static_cast<std::size_t>(vh) * head_v_dim + iv] = oh_val;
        }
        __syncthreads();
    }
    grid.sync();
    // Launch dependent gdn_out GEMV on idle SMs while Phase 4 normalizes & emits OutQ8.
    si_pdl_launch_dependents();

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
            if (OutQ8) {
                q8_1_emit_warp32(val, &OutQ8[static_cast<std::size_t>(vh) * (head_v_dim >> 5u) + warp], lane);
            }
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

    __shared__ float s_red2[4];

    // Phase 2+3 Fused: inline L2Norm on Q/K (eliminates 1 full grid.sync() barrier & ConvOut global R/W!)
    // + 4-lane striped 64B-coalesced SsmState recurrence — 1x read & write across all seq_len tokens!
    const uint32_t v_blocks_per_head = head_v_dim >> 5u;
    const uint32_t total_vb = n_v_heads * v_blocks_per_head;
    const uint32_t kv_repeat = (n_k_heads > 0u) ? (n_v_heads / n_k_heads) : 1u;
    const uint32_t q_dim = n_k_heads * 128u;
    const uint32_t v_dim = n_v_heads * head_v_dim;
    const uint32_t sub4  = tid & 3u;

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
            SsmState + (static_cast<std::size_t>(vh) * head_v_dim + iv) * 128u);
        const float4* sk4 = reinterpret_cast<const float4*>(s_k);
        const float4* sq4 = reinterpret_cast<const float4*>(s_q);
        float4 s_reg[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s_reg[j] = s4[(j << 2u) + sub4];

        for (uint32_t t = 0u; t < seq_len; ++t) {
            const float* co_t = ConvOut + static_cast<std::size_t>(t) * conv_dim;
            const float qv = co_t[kh * 128u + tid];
            const float kv = co_t[q_dim + kh * 128u + tid];
            const float qs = subwarp32_sum(qv * qv);
            const float ks = subwarp32_sum(kv * kv);
            if (lane == 0u) { s_red[warp] = qs; s_red2[warp] = ks; }
            __syncthreads();
            const float inv_q = rsqrtf((s_red[0] + s_red[1]) + (s_red[2] + s_red[3]) + 1e-6f) * 0.08838834764831845f;
            const float inv_k = rsqrtf((s_red2[0] + s_red2[1]) + (s_red2[2] + s_red2[3]) + 1e-6f);
            s_q[tid] = qv * inv_q;
            s_k[tid] = kv * inv_k;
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
                const float4 k4 = sk4[(j << 2u) + sub4];
                s_reg[j].x *= decay; s_reg[j].y *= decay; s_reg[j].z *= decay; s_reg[j].w *= decay;
                pred_part = fmaf(s_reg[j].x, k4.x, fmaf(s_reg[j].y, k4.y, fmaf(s_reg[j].z, k4.z, fmaf(s_reg[j].w, k4.w, pred_part))));
            }
            pred_part += subwarp32_xor(pred_part, 1);
            const float pred = pred_part + subwarp32_xor(pred_part, 2);
            const float v_in = co_t[2u * q_dim + vh * head_v_dim + iv];
            const float delta = beta * (v_in - pred);

            float out_part = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t idx = (j << 2u) + sub4;
                const float4 k4 = sk4[idx];
                const float4 q4 = sq4[idx];
                s_reg[j].x = fmaf(delta, k4.x, s_reg[j].x);
                s_reg[j].y = fmaf(delta, k4.y, s_reg[j].y);
                s_reg[j].z = fmaf(delta, k4.z, s_reg[j].z);
                s_reg[j].w = fmaf(delta, k4.w, s_reg[j].w);
                out_part = fmaf(s_reg[j].x, q4.x, fmaf(s_reg[j].y, q4.y, fmaf(s_reg[j].z, q4.z, fmaf(s_reg[j].w, q4.w, out_part))));
            }
            out_part += subwarp32_xor(out_part, 1);
            const float oh_val = out_part + subwarp32_xor(out_part, 2);
            if (sub4 == 0u) {
                Out[static_cast<std::size_t>(t) * v_dim + static_cast<std::size_t>(vh) * head_v_dim + iv] = oh_val;
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s4[(j << 2u) + sub4] = s_reg[j];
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

// Stage 1: Grid = 128 blocks, block = 256 threads. 4-bit LUT over pairs of 2-bit weights (1024 pairs x 16 = 64KB -> use 2-pass 1024x2 = 32KB!).
template <int T>
__global__ void __launch_bounds__(64)
k_draft_head_2bit_build_ggml(const uint8_t* __restrict__ W_ggml,
                             uint32_t* __restrict__ Codes,
                             __half* __restrict__ Scales,
                             uint32_t V, uint32_t K, std::size_t row_bytes) {
#if defined(__CUDACC__) || defined(__HIPCC__)
    const uint32_t v = blockIdx.x;
    if (v >= V) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_u = K >> 5u;
    if (tid >= n_u) return;
    const uint8_t* row = W_ggml + static_cast<std::size_t>(v) * row_bytes;
    float vals[32];
    rad_ggml_decode32<T>(row, static_cast<int>(tid), vals);
    float amax = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        amax = fmaxf(amax, fabsf(vals[j]));
    }
    amax = fmaxf(amax, subwarp32_xor(amax, 1));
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
    (void)W_ggml; (void)Codes; (void)Scales; (void)V; (void)K; (void)row_bytes;
#endif
}

template <int T>
__global__ void __launch_bounds__(128)
k_draft_head_rerank_ggml(const RadGgmlQ8_1* __restrict__ X_q8,
                         const uint8_t* __restrict__ W_ggml,
                         const int32_t* __restrict__ CandIdx,
                         float* __restrict__ CandVal,
                         uint32_t n_cand, uint32_t K, std::size_t row_bytes) {
#if defined(__CUDACC__) || defined(__HIPCC__)
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t ci   = blockIdx.x * 4u + warp;
    if (ci >= n_cand) return;
    const uint32_t v    = static_cast<uint32_t>(CandIdx[ci]);
    const uint32_t n_u  = K >> 5u;
    const uint8_t* w_row = W_ggml + static_cast<std::size_t>(v) * row_bytes;
    float acc = 0.0f;
    for (uint32_t u = lane; u < n_u; u += 32u) {
        acc += rad_ggml_dot32_q8_1<T>(w_row, static_cast<int>(u), X_q8[u]);
    }
    acc = subwarp32_sum(acc);
    if (lane == 0u) CandVal[ci] = acc;
#else
    (void)X_q8; (void)W_ggml; (void)CandIdx; (void)CandVal; (void)n_cand; (void)K; (void)row_bytes;
#endif
}

__global__ void __launch_bounds__(256)
k_draft_head_2bit_screen_k2048(const float* __restrict__ X,
                               const uint32_t* __restrict__ Codes,
                               const __half* __restrict__ Scales,
                               int32_t* __restrict__ CandIdx,
                               uint32_t V) {
#if defined(__CUDACC__) || defined(__HIPCC__)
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
        #pragma unroll 1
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
        const float ov = subwarp32_down( best_v, sh);
        const int32_t oi = subwarp32_down( best_i, sh);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0u) {
        float vv = (lane < 8u) ? s_val[lane] : -3.402823466e+38f;
        int32_t ii = (lane < 8u) ? s_idx[lane] : 0;
        #pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) {
            const float ov = subwarp32_down( vv, sh);
            const int32_t oi = subwarp32_down( ii, sh);
            if (ov > vv) { vv = ov; ii = oi; }
        }
        if (lane == 0u) CandIdx[blockIdx.x] = ii;
    }
#else
    (void)X; (void)Codes; (void)Scales; (void)CandIdx; (void)V;
#endif
}

// Keep legacy 1-bit symbols removed/replaced by 2-bit!


// ============================================================================
// Blackwell sm_120a Native OMMA.SF.16864 Grouped MoE for Pure DType::NVFP4 (BlockNVFP4)
//   - ZERO FP16 weight unpacking, ZERO HMMA.16816.F32!
//   - Feeds raw BlockNVFP4::qs[32] & BlockNVFP4::sc[4] DIRECTLY into OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X!
//   - Uses Triple-FP4 W4A12_FP4 residual activation decomposition:
//       2*A = A_0 + 0.125*A_1 + 0.015625*A_2 (micro-block-exact UE4M3 scales, Horner evaluation)
//     for FP16-equivalent parity (~0.13% rel L2 across Gate+Up+SiLU/GeLU+Down) at ~1.7-1.9x HMMA speed!
//   - BK=128 single-pass cooperative loads (20.5 KB smem -> 4 CTAs/SM occupancy, direct red.global.add.v2.f32!)
// ============================================================================
static constexpr float kMoeBlockTriXScale    = 2.0f;  // covers |x| <= 896.0f with peak-4.0 E2M1!
static constexpr float kMoeBlockTriInvXScale = 0.5f;

__device__ __forceinline__ void moe_nvfp4_unpack8_e2m1(uint32_t pk, float out[8]) {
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
    out[0] = v0.x; out[1] = v0.y; out[2] = v1.x; out[3] = v1.y;
    out[4] = v2.x; out[5] = v2.y; out[6] = v3.x; out[7] = v3.y;
#else
    (void)pk;
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = 0.0f;
#endif
}

// Single residual-quantization step with 8-candidate UE4M3 scale search:
//   - Intermediate passes (USE_L2=false): minimax L_inf objective minimizes the NEXT pass's scale factor!
//   - Final pass (USE_L2=true): L2 MSE objective minimizes final dot-product error!
template <bool USE_L2>
__device__ __forceinline__ void moe_quant16_step_nvfp4(
    const float rem[16], float mul_factor,
    uint32_t& best_w0, uint32_t& best_w1, uint32_t& best_sf, float err_out[16]) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(rem[i]));
    if (amax <= 0.0f) {
        best_w0 = 0u; best_w1 = 0u; best_sf = 0u;
        if constexpr (!USE_L2) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) err_out[i] = 0.0f;
        }
        return;
    }
    const int base_idx = static_cast<int>(nvfp4_f32_to_ue4m3(amax * (mul_factor * 0.25f)));
    const float inv_mul = 1.0f / mul_factor;
    float best_obj = 3.402823466e+38f;
    best_w0 = 0u; best_w1 = 0u; best_sf = 0u;
    float best_sc = 0.0f;
    #pragma unroll
    for (int d = -6; d <= 1; ++d) {
        const int ci = max(1, min(0x7E, base_idx + d));
        const float sc = nvfp4_ue4m3_to_f32(static_cast<uint8_t>(ci));
        const float inv = mul_factor / sc;
        const uint32_t cw0 = nvfp4_pack_8(
            rem[0]*inv, rem[1]*inv, rem[2]*inv, rem[3]*inv,
            rem[4]*inv, rem[5]*inv, rem[6]*inv, rem[7]*inv);
        const uint32_t cw1 = nvfp4_pack_8(
            rem[8]*inv, rem[9]*inv, rem[10]*inv, rem[11]*inv,
            rem[12]*inv, rem[13]*inv, rem[14]*inv, rem[15]*inv);
        float dq0[8], dq1[8];
        moe_nvfp4_unpack8_e2m1(cw0, dq0);
        moe_nvfp4_unpack8_e2m1(cw1, dq1);
        const float sc_orig = sc * inv_mul;
        float obj = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float e0 = rem[i]     - dq0[i] * sc_orig;
            const float e1 = rem[i + 8] - dq1[i] * sc_orig;
            if constexpr (USE_L2) obj = fmaf(e0, e0, fmaf(e1, e1, obj));
            else                  obj = fmaxf(obj, fmaxf(fabsf(e0), fabsf(e1)));
        }
        if (obj < best_obj) {
            best_obj = obj;
            best_w0  = cw0;
            best_w1  = cw1;
            best_sf  = static_cast<uint32_t>(ci);
            best_sc  = sc_orig;
        }
    }
    if constexpr (!USE_L2) {
        float dq0[8], dq1[8];
        moe_nvfp4_unpack8_e2m1(best_w0, dq0);
        moe_nvfp4_unpack8_e2m1(best_w1, dq1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            err_out[i]     = rem[i]     - dq0[i] * best_sc;
            err_out[i + 8] = rem[i + 8] - dq1[i] * best_sc;
        }
    }
}

__device__ __forceinline__ void moe_quant16_triple_nvfp4(
    const float f[16],
    uint32_t& w0_0, uint32_t& w1_0, uint32_t& sf0_u32,
    uint32_t& w0_1, uint32_t& w1_1, uint32_t& sf1_u32,
    uint32_t& w0_2, uint32_t& w1_2, uint32_t& sf2_u32) {
    float e1[16], e2[16], dummy[1];
    moe_quant16_step_nvfp4<false>(f,  kMoeBlockTriXScale,          w0_0, w1_0, sf0_u32, e1);
    moe_quant16_step_nvfp4<false>(e1, kMoeBlockTriXScale * 8.0f,   w0_1, w1_1, sf1_u32, e2);
    moe_quant16_step_nvfp4<true> (e2, kMoeBlockTriXScale * 64.0f,  w0_2, w1_2, sf2_u32, dummy);
}

// Row-major FP32 -> Triple-FP4 (A0 + 0.125*A1 + 0.015625*A2), K % 64 == 0.
__global__ void __launch_bounds__(256)
k_f32_to_nvfp4_triple_rowmajor(const float* __restrict__ src,
                               uint32_t* __restrict__ dst_fp4_0, uint32_t* __restrict__ dst_sf_0,
                               uint32_t* __restrict__ dst_fp4_1, uint32_t* __restrict__ dst_sf_1,
                               uint32_t* __restrict__ dst_fp4_2, uint32_t* __restrict__ dst_sf_2,
                               uint32_t M, uint32_t K) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    const uint32_t total_blk = M * (K >> 4u);
    const uint32_t bid = blockIdx.x * 256u + threadIdx.x;
    uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
    if (bid < total_blk) {
        const float4* sp = reinterpret_cast<const float4*>(src + static_cast<std::size_t>(bid) * 16u);
        const float4 a = sp[0], b = sp[1], c = sp[2], d = sp[3];
        const float f[16] = {a.x,a.y,a.z,a.w, b.x,b.y,b.z,b.w, c.x,c.y,c.z,c.w, d.x,d.y,d.z,d.w};
        uint32_t w00, w10, w01, w11, w02, w12;
        moe_quant16_triple_nvfp4(f, w00, w10, s0, w01, w11, s1, w02, w12, s2);
        const std::size_t off = static_cast<std::size_t>(bid) * 2u;
        *reinterpret_cast<uint2*>(dst_fp4_0 + off) = make_uint2(w00, w10);
        *reinterpret_cast<uint2*>(dst_fp4_1 + off) = make_uint2(w01, w11);
        *reinterpret_cast<uint2*>(dst_fp4_2 + off) = make_uint2(w02, w12);
    }
    const uint32_t s0_1 = subwarp32_down(s0, 1), s0_2 = subwarp32_down(s0, 2), s0_3 = subwarp32_down(s0, 3);
    const uint32_t s1_1 = subwarp32_down(s1, 1), s1_2 = subwarp32_down(s1, 2), s1_3 = subwarp32_down(s1, 3);
    const uint32_t s2_1 = subwarp32_down(s2, 1), s2_2 = subwarp32_down(s2, 2), s2_3 = subwarp32_down(s2, 3);
    if (bid < total_blk && (threadIdx.x & 3u) == 0u) {
        dst_sf_0[bid >> 2u] = s0 | (s0_1 << 8u) | (s0_2 << 16u) | (s0_3 << 24u);
        dst_sf_1[bid >> 2u] = s1 | (s1_1 << 8u) | (s1_2 << 16u) | (s1_3 << 24u);
        dst_sf_2[bid >> 2u] = s2 | (s2_1 << 8u) | (s2_2 << 16u) | (s2_3 << 24u);
    }
#else
    (void)src; (void)dst_fp4_0; (void)dst_sf_0; (void)dst_fp4_1; (void)dst_sf_1;
    (void)dst_fp4_2; (void)dst_sf_2; (void)M; (void)K;
#endif
}

// Pure DType::NVFP4 (BlockNVFP4) Native Blackwell OMMA.SF.16864 Grouped Gate+Up+Act -> Fused Triple-FP4 Act!
// Works for ANY H % 64 == 0, FF % 64 == 0 (BM=64, BN=32, BK=128, ~20.5 KB smem -> 4 CTAs/SM!).
__global__ void __launch_bounds__(256, 3)
k_moe_grouped_nvfp4_block_mma_gate_up(const uint32_t* __restrict__ XFp4_0, const uint32_t* __restrict__ XSf_0,
                                      const uint32_t* __restrict__ XFp4_1, const uint32_t* __restrict__ XSf_1,
                                      const uint32_t* __restrict__ XFp4_2, const uint32_t* __restrict__ XSf_2,
                                      const uint32_t* __restrict__ ExpOff,
                                      const int32_t* __restrict__ SortedPair,
                                      const uint8_t* __restrict__ GateExps,
                                      const uint8_t* __restrict__ UpExps,
                                      uint32_t* __restrict__ ActFp4_0, uint32_t* __restrict__ ActSf_0,
                                      uint32_t* __restrict__ ActFp4_1, uint32_t* __restrict__ ActSf_1,
                                      uint32_t* __restrict__ ActFp4_2, uint32_t* __restrict__ ActSf_2,
                                      uint32_t H, uint32_t FF, uint32_t top_k,
                                      std::size_t row_bytes, std::size_t exp_bytes, uint32_t gelu) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    const uint32_t eid   = blockIdx.y;
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg >= p_end) return;

    const uint32_t n0 = blockIdx.x * 32u;
    if (n0 >= FF) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t wy    = warp >> 2u;  // 0..1 -> M tiles (0,2) or (1,3) x 16 = 64 tokens
    const uint32_t wx    = warp & 3u;   // 0..3 -> 8 cols each = 32 cols
    const uint32_t mbase = wy * 16u;
    const uint32_t nbase = wx * 8u;
    const uint32_t grp   = lane >> 2u;
    const uint32_t tig   = lane & 3u;

    // Single-pass BK=128 cooperative loader (64 rows x 4 half-blocks = 256 threads!)
    const uint32_t ar    = tid >> 2u;          // 0..63 token row
    const uint32_t u_sub = tid & 3u;           // 0..3 half-blocks (2 blocks x 2 halves of 4 u32s)
    const uint32_t blk_i = u_sub >> 1u;        // 0..1
    const uint32_t hq    = u_sub & 1u;         // 0..1
    const uint32_t col4  = u_sub << 2u;        // 0, 4, 8, 12
    const uint32_t is_up = tid >> 7u;          // 0 -> Gate (32 rows), 1 -> Up (32 rows)
    const uint32_t wr    = (tid & 127u) >> 2u; // 0..31 weight row

    const uint32_t k_u32 = H >> 3u;
    const uint32_t k_sf4 = H >> 6u;
    const uint32_t nb64  = H >> 6u;

    const std::size_t e_off = static_cast<std::size_t>(eid) * exp_bytes;
    const uint32_t gn_ld = n0 + wr;
    const BlockNVFP4* w_row = (gn_ld < FF)
        ? reinterpret_cast<const BlockNVFP4*>((is_up ? UpExps : GateExps) + e_off + static_cast<std::size_t>(gn_ld) * row_bytes)
        : nullptr;

    union alignas(16) SmemBlkGU {
        struct {
            uint32_t sA_0[64][17];
            uint32_t sA_1[64][17];
            uint32_t sA_2[64][17];
            uint32_t sBg[32][17];
            uint32_t sBu[32][17];
            uint32_t sSfa_0[64][2];
            uint32_t sSfa_1[64][2];
            uint32_t sSfa_2[64][2];
            uint32_t sSfg[32][2];
            uint32_t sSfu[32][2];
            float    sDg[32][2];
            float    sDu[32][2];
        } ab;
        float sOut[64][33];
    };
    __shared__ SmemBlkGU smem;
    __shared__ int32_t  s_pairs[64];
    __shared__ uint32_t s_tokm[64];

    for (uint32_t pb = p_beg; pb < p_end; pb += 64u) {
        const uint32_t cnt   = (p_end - pb < 64u) ? (p_end - pb) : 64u;
        const uint32_t m_lim = (cnt > mbase) ? ((cnt - mbase + 31u) >> 5u) : 0u;
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_pairs[tid] = pr;
            s_tokm[tid]  = static_cast<uint32_t>(pr) / top_k;
        }
        __syncthreads();

        float ga[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
        float ua[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};

        for (uint32_t b0 = 0u; b0 < nb64; b0 += 2u) {
            const uint32_t n_cur = min(2u, nb64 - b0);
            const bool u_valid   = (blk_i < n_cur);

            // 1. Single-pass cooperative load of Triple-FP4 activations (all 64 rows at once!)
            if (ar < cnt && u_valid) {
                const uint32_t tok_m = s_tokm[ar];
                const std::size_t a_off = static_cast<std::size_t>(tok_m) * k_u32 + (b0 << 3u) + col4;
                const uint4 v0 = *reinterpret_cast<const uint4*>(XFp4_0 + a_off);
                const uint4 v1 = *reinterpret_cast<const uint4*>(XFp4_1 + a_off);
                const uint4 v2 = *reinterpret_cast<const uint4*>(XFp4_2 + a_off);
                smem.ab.sA_0[ar][col4 + 0u] = v0.x; smem.ab.sA_0[ar][col4 + 1u] = v0.y;
                smem.ab.sA_0[ar][col4 + 2u] = v0.z; smem.ab.sA_0[ar][col4 + 3u] = v0.w;
                smem.ab.sA_1[ar][col4 + 0u] = v1.x; smem.ab.sA_1[ar][col4 + 1u] = v1.y;
                smem.ab.sA_1[ar][col4 + 2u] = v1.z; smem.ab.sA_1[ar][col4 + 3u] = v1.w;
                smem.ab.sA_2[ar][col4 + 0u] = v2.x; smem.ab.sA_2[ar][col4 + 1u] = v2.y;
                smem.ab.sA_2[ar][col4 + 2u] = v2.z; smem.ab.sA_2[ar][col4 + 3u] = v2.w;
                if (hq == 0u) {
                    const std::size_t s_off = static_cast<std::size_t>(tok_m) * k_sf4 + b0 + blk_i;
                    smem.ab.sSfa_0[ar][blk_i] = XSf_0[s_off];
                    smem.ab.sSfa_1[ar][blk_i] = XSf_1[s_off];
                    smem.ab.sSfa_2[ar][blk_i] = XSf_2[s_off];
                }
            } else {
                smem.ab.sA_0[ar][col4 + 0u] = 0u; smem.ab.sA_0[ar][col4 + 1u] = 0u;
                smem.ab.sA_0[ar][col4 + 2u] = 0u; smem.ab.sA_0[ar][col4 + 3u] = 0u;
                smem.ab.sA_1[ar][col4 + 0u] = 0u; smem.ab.sA_1[ar][col4 + 1u] = 0u;
                smem.ab.sA_1[ar][col4 + 2u] = 0u; smem.ab.sA_1[ar][col4 + 3u] = 0u;
                smem.ab.sA_2[ar][col4 + 0u] = 0u; smem.ab.sA_2[ar][col4 + 1u] = 0u;
                smem.ab.sA_2[ar][col4 + 2u] = 0u; smem.ab.sA_2[ar][col4 + 3u] = 0u;
                if (hq == 0u) {
                    smem.ab.sSfa_0[ar][blk_i] = 0u;
                    smem.ab.sSfa_1[ar][blk_i] = 0u;
                    smem.ab.sSfa_2[ar][blk_i] = 0u;
                }
            }

            // 2. Single-pass direct zero-unpack load of Gate (tid<128) & Up (tid>=128) raw BlockNVFP4!
            uint32_t (*sB_dst)[17] = is_up ? smem.ab.sBu  : smem.ab.sBg;
            uint32_t (*sS_dst)[2]  = is_up ? smem.ab.sSfu : smem.ab.sSfg;
            float    (*sD_dst)[2]  = is_up ? smem.ab.sDu  : smem.ab.sDg;
            if (w_row && u_valid) {
                const uint32_t* wq = reinterpret_cast<const uint32_t*>(w_row[b0 + blk_i].qs) + (hq << 2u);
                sB_dst[wr][col4 + 0u] = wq[0]; sB_dst[wr][col4 + 1u] = wq[1];
                sB_dst[wr][col4 + 2u] = wq[2]; sB_dst[wr][col4 + 3u] = wq[3];
                if (hq == 0u) {
                    sS_dst[wr][blk_i] = *reinterpret_cast<const uint32_t*>(w_row[b0 + blk_i].sc);
                    sD_dst[wr][blk_i] = w_row[b0 + blk_i].d;
                }
            } else {
                sB_dst[wr][col4 + 0u] = 0u; sB_dst[wr][col4 + 1u] = 0u;
                sB_dst[wr][col4 + 2u] = 0u; sB_dst[wr][col4 + 3u] = 0u;
                if (hq == 0u) { sS_dst[wr][blk_i] = 0u; sD_dst[wr][blk_i] = 0.0f; }
            }
            __syncthreads();

            // 3. Hardware Blackwell OMMA.SF.16864 (Horner Triple-FP4 A x Raw BlockNVFP4 W)
            if (m_lim > 0u) {
                const uint32_t c0 = nbase + tig * 2u;
                #pragma unroll
                for (uint32_t kb = 0u; kb < 2u; ++kb) {
                    if (kb >= n_cur) break;
                    const uint32_t kbase = kb << 3u;
                    const uint32_t bg0 = smem.ab.sBg[nbase + grp][kbase + tig];
                    const uint32_t bg1 = smem.ab.sBg[nbase + grp][kbase + 4u + tig];
                    const uint32_t bu0 = smem.ab.sBu[nbase + grp][kbase + tig];
                    const uint32_t bu1 = smem.ab.sBu[nbase + grp][kbase + 4u + tig];
                    const uint32_t sfg = smem.ab.sSfg[nbase + grp][kb];
                    const uint32_t sfu = smem.ab.sSfu[nbase + grp][kb];
                    const float dg0 = smem.ab.sDg[c0 + 0u][kb], dg1 = smem.ab.sDg[c0 + 1u][kb];
                    const float du0 = smem.ab.sDu[c0 + 0u][kb], du1 = smem.ab.sDu[c0 + 1u][kb];

                    #pragma unroll
                    for (uint32_t mt = 0u; mt < 2u; ++mt) {
                        if (mt < m_lim) {
                            const uint32_t r0 = mbase + mt * 32u + grp;
                            const uint32_t r1 = r0 + 8u;
                            const uint32_t sf_row = r0 + ((tig & 1u) << 3u);

                            float tg0 = 0.f, tg1 = 0.f, tg2 = 0.f, tg3 = 0.f;
                            float tu0 = 0.f, tu1 = 0.f, tu2 = 0.f, tu3 = 0.f;
                            // Pass 2 (lowest residual)
                            {
                                const uint32_t a0 = smem.ab.sA_2[r0][kbase + tig];
                                const uint32_t a1 = smem.ab.sA_2[r1][kbase + tig];
                                const uint32_t a2 = smem.ab.sA_2[r0][kbase + 4u + tig];
                                const uint32_t a3 = smem.ab.sA_2[r1][kbase + 4u + tig];
                                const uint32_t sfa = smem.ab.sSfa_2[sf_row][kb];
                                asm volatile(
                                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                    : "+f"(tg0), "+f"(tg1), "+f"(tg2), "+f"(tg3)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg0), "r"(bg1), "r"(sfa), "r"(sfg));
                                asm volatile(
                                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                    : "+f"(tu0), "+f"(tu1), "+f"(tu2), "+f"(tu3)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu0), "r"(bu1), "r"(sfa), "r"(sfu));
                            }
                            tg0 *= 0.125f; tg1 *= 0.125f; tg2 *= 0.125f; tg3 *= 0.125f;
                            tu0 *= 0.125f; tu1 *= 0.125f; tu2 *= 0.125f; tu3 *= 0.125f;
                            // Pass 1 (mid residual)
                            {
                                const uint32_t a0 = smem.ab.sA_1[r0][kbase + tig];
                                const uint32_t a1 = smem.ab.sA_1[r1][kbase + tig];
                                const uint32_t a2 = smem.ab.sA_1[r0][kbase + 4u + tig];
                                const uint32_t a3 = smem.ab.sA_1[r1][kbase + 4u + tig];
                                const uint32_t sfa = smem.ab.sSfa_1[sf_row][kb];
                                asm volatile(
                                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                    : "+f"(tg0), "+f"(tg1), "+f"(tg2), "+f"(tg3)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg0), "r"(bg1), "r"(sfa), "r"(sfg));
                                asm volatile(
                                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                    : "+f"(tu0), "+f"(tu1), "+f"(tu2), "+f"(tu3)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu0), "r"(bu1), "r"(sfa), "r"(sfu));
                            }
                            tg0 *= 0.125f; tg1 *= 0.125f; tg2 *= 0.125f; tg3 *= 0.125f;
                            tu0 *= 0.125f; tu1 *= 0.125f; tu2 *= 0.125f; tu3 *= 0.125f;
                            // Pass 0 (primary)
                            {
                                const uint32_t a0 = smem.ab.sA_0[r0][kbase + tig];
                                const uint32_t a1 = smem.ab.sA_0[r1][kbase + tig];
                                const uint32_t a2 = smem.ab.sA_0[r0][kbase + 4u + tig];
                                const uint32_t a3 = smem.ab.sA_0[r1][kbase + 4u + tig];
                                const uint32_t sfa = smem.ab.sSfa_0[sf_row][kb];
                                asm volatile(
                                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                    : "+f"(tg0), "+f"(tg1), "+f"(tg2), "+f"(tg3)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg0), "r"(bg1), "r"(sfa), "r"(sfg));
                                asm volatile(
                                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                    : "+f"(tu0), "+f"(tu1), "+f"(tu2), "+f"(tu3)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu0), "r"(bu1), "r"(sfa), "r"(sfu));
                            }
                            ga[mt][0] = fmaf(tg0, dg0, ga[mt][0]); ga[mt][1] = fmaf(tg1, dg1, ga[mt][1]);
                            ga[mt][2] = fmaf(tg2, dg0, ga[mt][2]); ga[mt][3] = fmaf(tg3, dg1, ga[mt][3]);
                            ua[mt][0] = fmaf(tu0, du0, ua[mt][0]); ua[mt][1] = fmaf(tu1, du1, ua[mt][1]);
                            ua[mt][2] = fmaf(tu2, du0, ua[mt][2]); ua[mt][3] = fmaf(tu3, du1, ua[mt][3]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        auto act_fn = [&](float g, float u) -> float {
            g *= kMoeBlockTriInvXScale;
            u *= kMoeBlockTriInvXScale;
            if (gelu) {
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                return 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * u;
            }
            return (g / (1.0f + expf(-g))) * u;
        };
        const uint32_t c0 = nbase + tig * 2u;
        #pragma unroll
        for (uint32_t mt = 0u; mt < 2u; ++mt) {
            if (mt < m_lim) {
                const uint32_t r0 = mbase + mt * 32u + grp;
                const uint32_t r1 = r0 + 8u;
                smem.sOut[r0][c0 + 0u] = act_fn(ga[mt][0], ua[mt][0]);
                smem.sOut[r0][c0 + 1u] = act_fn(ga[mt][1], ua[mt][1]);
                smem.sOut[r1][c0 + 0u] = act_fn(ga[mt][2], ua[mt][2]);
                smem.sOut[r1][c0 + 1u] = act_fn(ga[mt][3], ua[mt][3]);
            }
        }
        __syncthreads();

        // Fused Triple-FP4 Act quantization straight out of smem.sOut (cnt <= 64 -> n_blks <= 128 <= 256!)
        const uint32_t n_blks = cnt << 1u;
        uint32_t sf0_0 = 0u, sf1_0 = 0u, sf2_0 = 0u;
        if (tid < n_blks) {
            const uint32_t t  = tid >> 1u;
            const uint32_t hb = tid & 1u;
            const float* sr = &smem.sOut[t][hb << 4u];
            float f[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) f[i] = sr[i];
            uint32_t w00, w10, w01, w11, w02, w12;
            moe_quant16_triple_nvfp4(f, w00, w10, sf0_0, w01, w11, sf1_0, w02, w12, sf2_0);
            const std::size_t dst_off = static_cast<std::size_t>(s_pairs[t]) * (FF >> 3u) + (n0 >> 3u) + (hb << 1u);
            *reinterpret_cast<uint2*>(ActFp4_0 + dst_off) = make_uint2(w00, w10);
            *reinterpret_cast<uint2*>(ActFp4_1 + dst_off) = make_uint2(w01, w11);
            *reinterpret_cast<uint2*>(ActFp4_2 + dst_off) = make_uint2(w02, w12);
        }
        const uint32_t sf0_1 = subwarp32_down(sf0_0, 1);
        const uint32_t sf1_1 = subwarp32_down(sf1_0, 1);
        const uint32_t sf2_1 = subwarp32_down(sf2_0, 1);
        if (tid < n_blks && (tid & 1u) == 0u) {
            const uint32_t t = tid >> 1u;
            const std::size_t s_off = static_cast<std::size_t>(s_pairs[t]) * (FF >> 5u) + (n0 >> 5u);
            reinterpret_cast<uint16_t*>(ActSf_0)[s_off] = static_cast<uint16_t>(sf0_0 | (sf0_1 << 8u));
            reinterpret_cast<uint16_t*>(ActSf_1)[s_off] = static_cast<uint16_t>(sf1_0 | (sf1_1 << 8u));
            reinterpret_cast<uint16_t*>(ActSf_2)[s_off] = static_cast<uint16_t>(sf2_0 | (sf2_1 << 8u));
        }
        __syncthreads();
    }
#else
    (void)XFp4_0; (void)XSf_0; (void)XFp4_1; (void)XSf_1; (void)XFp4_2; (void)XSf_2;
    (void)ExpOff; (void)SortedPair; (void)GateExps; (void)UpExps;
    (void)ActFp4_0; (void)ActSf_0; (void)ActFp4_1; (void)ActSf_1; (void)ActFp4_2; (void)ActSf_2;
    (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes; (void)gelu;
#endif
}

// Pure DType::NVFP4 (BlockNVFP4) Native Blackwell OMMA.SF.16864 Grouped Down+Scatter!
// Works for ANY FF % 64 == 0 and ANY H (BM=64, BN=64, BK=128, ~20.5 KB smem -> 4 CTAs/SM, direct red.global.add.v2.f32!).
__global__ void __launch_bounds__(256, 3)
k_moe_grouped_nvfp4_block_mma_down(const uint32_t* __restrict__ ActFp4_0, const uint32_t* __restrict__ ActSf_0,
                                   const uint32_t* __restrict__ ActFp4_1, const uint32_t* __restrict__ ActSf_1,
                                   const uint32_t* __restrict__ ActFp4_2, const uint32_t* __restrict__ ActSf_2,
                                   const uint32_t* __restrict__ ExpOff,
                                   const int32_t* __restrict__ SortedPair,
                                   const float* __restrict__ TopWeights,
                                   const uint8_t* __restrict__ DownExps,
                                   float* __restrict__ Out,
                                   uint32_t H, uint32_t FF, uint32_t top_k,
                                   std::size_t row_bytes, std::size_t exp_bytes) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    const uint32_t eid   = blockIdx.y;
    const uint32_t p_beg = ExpOff[eid];
    const uint32_t p_end = ExpOff[eid + 1u];
    if (p_beg >= p_end) return;

    const uint32_t n0 = blockIdx.x * 64u;
    if (n0 >= H) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t wy    = warp >> 2u;  // 0..1 -> M tiles (0,2) or (1,3) x 16 = 64 tokens
    const uint32_t wx    = warp & 3u;   // 0..3 -> 2 N-tiles x 8 = 16 cols each -> 64 cols
    const uint32_t mbase = wy * 16u;
    const uint32_t nbase = wx * 16u;
    const uint32_t grp   = lane >> 2u;
    const uint32_t tig   = lane & 3u;

    // Single-pass BK=128 cooperative loader (64 rows x 4 half-blocks = 256 threads!)
    const uint32_t rr    = tid >> 2u;   // 0..63 row
    const uint32_t u_sub = tid & 3u;    // 0..3 half-blocks
    const uint32_t blk_i = u_sub >> 1u; // 0..1
    const uint32_t hq    = u_sub & 1u;  // 0..1
    const uint32_t col4  = u_sub << 2u; // 0, 4, 8, 12

    const uint32_t k_u32 = FF >> 3u;
    const uint32_t k_sf4 = FF >> 6u;
    const uint32_t nb64  = FF >> 6u;

    const std::size_t e_off = static_cast<std::size_t>(eid) * exp_bytes;
    const uint32_t gn = n0 + rr;
    const BlockNVFP4* d_row = (gn < H)
        ? reinterpret_cast<const BlockNVFP4*>(DownExps + e_off + static_cast<std::size_t>(gn) * row_bytes)
        : nullptr;

    __shared__ uint32_t sA_0[64][17];
    __shared__ uint32_t sA_1[64][17];
    __shared__ uint32_t sA_2[64][17];
    __shared__ uint32_t sB[64][17];
    __shared__ uint32_t sSfa_0[64][2];
    __shared__ uint32_t sSfa_1[64][2];
    __shared__ uint32_t sSfa_2[64][2];
    __shared__ uint32_t sSfb[64][2];
    __shared__ float    sDb[64][2];
    __shared__ int32_t  s_pairs[64];
    __shared__ uint32_t s_tokm[64];
    __shared__ float    s_tw[64];

    for (uint32_t pb = p_beg; pb < p_end; pb += 64u) {
        const uint32_t cnt   = (p_end - pb < 64u) ? (p_end - pb) : 64u;
        const uint32_t m_lim = (cnt > mbase) ? ((cnt - mbase + 31u) >> 5u) : 0u;
        if (tid < cnt) {
            const int32_t pr = SortedPair[pb + tid];
            s_pairs[tid] = pr;
            s_tokm[tid]  = static_cast<uint32_t>(pr) / top_k;
            s_tw[tid]    = TopWeights[pr] * kMoeBlockTriInvXScale;
        }
        __syncthreads();

        float acc[2][2][4] = {{{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}},
                              {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}}};

        for (uint32_t b0 = 0u; b0 < nb64; b0 += 2u) {
            const uint32_t n_cur = min(2u, nb64 - b0);
            const bool u_valid   = (blk_i < n_cur);

            // 1. Single-pass cooperative load of Triple-FP4 Act (64 rows x BK=128)
            if (rr < cnt && u_valid) {
                const uint32_t pr = static_cast<uint32_t>(s_pairs[rr]);
                const std::size_t a_off = static_cast<std::size_t>(pr) * k_u32 + (b0 << 3u) + col4;
                const uint4 v0 = *reinterpret_cast<const uint4*>(ActFp4_0 + a_off);
                const uint4 v1 = *reinterpret_cast<const uint4*>(ActFp4_1 + a_off);
                const uint4 v2 = *reinterpret_cast<const uint4*>(ActFp4_2 + a_off);
                sA_0[rr][col4 + 0u] = v0.x; sA_0[rr][col4 + 1u] = v0.y;
                sA_0[rr][col4 + 2u] = v0.z; sA_0[rr][col4 + 3u] = v0.w;
                sA_1[rr][col4 + 0u] = v1.x; sA_1[rr][col4 + 1u] = v1.y;
                sA_1[rr][col4 + 2u] = v1.z; sA_1[rr][col4 + 3u] = v1.w;
                sA_2[rr][col4 + 0u] = v2.x; sA_2[rr][col4 + 1u] = v2.y;
                sA_2[rr][col4 + 2u] = v2.z; sA_2[rr][col4 + 3u] = v2.w;
                if (hq == 0u) {
                    const std::size_t s_off = static_cast<std::size_t>(pr) * k_sf4 + b0 + blk_i;
                    sSfa_0[rr][blk_i] = ActSf_0[s_off];
                    sSfa_1[rr][blk_i] = ActSf_1[s_off];
                    sSfa_2[rr][blk_i] = ActSf_2[s_off];
                }
            } else {
                sA_0[rr][col4 + 0u] = 0u; sA_0[rr][col4 + 1u] = 0u;
                sA_0[rr][col4 + 2u] = 0u; sA_0[rr][col4 + 3u] = 0u;
                sA_1[rr][col4 + 0u] = 0u; sA_1[rr][col4 + 1u] = 0u;
                sA_1[rr][col4 + 2u] = 0u; sA_1[rr][col4 + 3u] = 0u;
                sA_2[rr][col4 + 0u] = 0u; sA_2[rr][col4 + 1u] = 0u;
                sA_2[rr][col4 + 2u] = 0u; sA_2[rr][col4 + 3u] = 0u;
                if (hq == 0u) { sSfa_0[rr][blk_i] = 0u; sSfa_1[rr][blk_i] = 0u; sSfa_2[rr][blk_i] = 0u; }
            }

            // 2. Single-pass direct load of 64 rows of raw BlockNVFP4 Down weights!
            if (d_row && u_valid) {
                const uint32_t* dq = reinterpret_cast<const uint32_t*>(d_row[b0 + blk_i].qs) + (hq << 2u);
                sB[rr][col4 + 0u] = dq[0]; sB[rr][col4 + 1u] = dq[1];
                sB[rr][col4 + 2u] = dq[2]; sB[rr][col4 + 3u] = dq[3];
                if (hq == 0u) {
                    sSfb[rr][blk_i] = *reinterpret_cast<const uint32_t*>(d_row[b0 + blk_i].sc);
                    sDb[rr][blk_i]  = d_row[b0 + blk_i].d;
                }
            } else {
                sB[rr][col4 + 0u] = 0u; sB[rr][col4 + 1u] = 0u;
                sB[rr][col4 + 2u] = 0u; sB[rr][col4 + 3u] = 0u;
                if (hq == 0u) { sSfb[rr][blk_i] = 0u; sDb[rr][blk_i] = 0.0f; }
            }
            __syncthreads();

            if (m_lim > 0u) {
                const uint32_t c0 = nbase + tig * 2u;
                #pragma unroll
                for (uint32_t kb = 0u; kb < 2u; ++kb) {
                    if (kb >= n_cur) break;
                    const uint32_t kbase = kb << 3u;
                    const uint32_t b00 = sB[nbase + grp][kbase + tig];
                    const uint32_t b01 = sB[nbase + grp][kbase + 4u + tig];
                    const uint32_t b10 = sB[nbase + 8u + grp][kbase + tig];
                    const uint32_t b11 = sB[nbase + 8u + grp][kbase + 4u + tig];
                    const uint32_t sf0 = sSfb[nbase + grp][kb];
                    const uint32_t sf1 = sSfb[nbase + 8u + grp][kb];
                    const float db00 = sDb[c0 + 0u][kb], db01 = sDb[c0 + 1u][kb];
                    const float db10 = sDb[c0 + 8u][kb], db11 = sDb[c0 + 9u][kb];

                    #pragma unroll
                    for (uint32_t mt = 0u; mt < 2u; ++mt) {
                        if (mt < m_lim) {
                            const uint32_t r0 = mbase + mt * 32u + grp;
                            const uint32_t r1 = r0 + 8u;
                            const uint32_t sf_row = r0 + ((tig & 1u) << 3u);

                            float t00 = 0.f, t01 = 0.f, t02 = 0.f, t03 = 0.f;
                            float t10 = 0.f, t11 = 0.f, t12 = 0.f, t13 = 0.f;
                            // Pass 2
                            {
                                const uint32_t a0 = sA_2[r0][kbase + tig];
                                const uint32_t a1 = sA_2[r1][kbase + tig];
                                const uint32_t a2 = sA_2[r0][kbase + 4u + tig];
                                const uint32_t a3 = sA_2[r1][kbase + 4u + tig];
                                const uint32_t sfa = sSfa_2[sf_row][kb];
                                asm volatile(
                                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                    : "+f"(t00), "+f"(t01), "+f"(t02), "+f"(t03)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01), "r"(sfa), "r"(sf0));
                                asm volatile(
                                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                    : "+f"(t10), "+f"(t11), "+f"(t12), "+f"(t13)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11), "r"(sfa), "r"(sf1));
                            }
                            t00 *= 0.125f; t01 *= 0.125f; t02 *= 0.125f; t03 *= 0.125f;
                            t10 *= 0.125f; t11 *= 0.125f; t12 *= 0.125f; t13 *= 0.125f;
                            // Pass 1
                            {
                                const uint32_t a0 = sA_1[r0][kbase + tig];
                                const uint32_t a1 = sA_1[r1][kbase + tig];
                                const uint32_t a2 = sA_1[r0][kbase + 4u + tig];
                                const uint32_t a3 = sA_1[r1][kbase + 4u + tig];
                                const uint32_t sfa = sSfa_1[sf_row][kb];
                                asm volatile(
                                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                    : "+f"(t00), "+f"(t01), "+f"(t02), "+f"(t03)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01), "r"(sfa), "r"(sf0));
                                asm volatile(
                                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                    : "+f"(t10), "+f"(t11), "+f"(t12), "+f"(t13)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11), "r"(sfa), "r"(sf1));
                            }
                            t00 *= 0.125f; t01 *= 0.125f; t02 *= 0.125f; t03 *= 0.125f;
                            t10 *= 0.125f; t11 *= 0.125f; t12 *= 0.125f; t13 *= 0.125f;
                            // Pass 0
                            {
                                const uint32_t a0 = sA_0[r0][kbase + tig];
                                const uint32_t a1 = sA_0[r1][kbase + tig];
                                const uint32_t a2 = sA_0[r0][kbase + 4u + tig];
                                const uint32_t a3 = sA_0[r1][kbase + 4u + tig];
                                const uint32_t sfa = sSfa_0[sf_row][kb];
                                asm volatile(
                                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                    : "+f"(t00), "+f"(t01), "+f"(t02), "+f"(t03)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01), "r"(sfa), "r"(sf0));
                                asm volatile(
                                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                                    : "+f"(t10), "+f"(t11), "+f"(t12), "+f"(t13)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11), "r"(sfa), "r"(sf1));
                            }
                            acc[mt][0][0] = fmaf(t00, db00, acc[mt][0][0]); acc[mt][0][1] = fmaf(t01, db01, acc[mt][0][1]);
                            acc[mt][0][2] = fmaf(t02, db00, acc[mt][0][2]); acc[mt][0][3] = fmaf(t03, db01, acc[mt][0][3]);
                            acc[mt][1][0] = fmaf(t10, db10, acc[mt][1][0]); acc[mt][1][1] = fmaf(t11, db11, acc[mt][1][1]);
                            acc[mt][1][2] = fmaf(t12, db10, acc[mt][1][2]); acc[mt][1][3] = fmaf(t13, db11, acc[mt][1][3]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Direct register-to-global weighted atomic scatter (ZERO sOut smem!)
        #pragma unroll
        for (uint32_t mt = 0u; mt < 2u; ++mt) {
            if (mt < m_lim) {
                const uint32_t r0 = mbase + mt * 32u + grp;
                const uint32_t r1 = r0 + 8u;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 2u; ++nt) {
                    const uint32_t gc = n0 + nbase + nt * 8u + tig * 2u;
                    if (gc + 1u < H) {
                        if (r0 < cnt) {
                            const float tw0 = s_tw[r0];
                            float* dst = Out + static_cast<std::size_t>(s_tokm[r0]) * H + gc;
                            asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n"
                                         :: "l"(dst), "f"(tw0 * acc[mt][nt][0]), "f"(tw0 * acc[mt][nt][1]));
                        }
                        if (r1 < cnt) {
                            const float tw1 = s_tw[r1];
                            float* dst = Out + static_cast<std::size_t>(s_tokm[r1]) * H + gc;
                            asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n"
                                         :: "l"(dst), "f"(tw1 * acc[mt][nt][2]), "f"(tw1 * acc[mt][nt][3]));
                        }
                    } else if (gc < H) {
                        if (r0 < cnt) atomicAdd(Out + static_cast<std::size_t>(s_tokm[r0]) * H + gc, s_tw[r0] * acc[mt][nt][0]);
                        if (r1 < cnt) atomicAdd(Out + static_cast<std::size_t>(s_tokm[r1]) * H + gc, s_tw[r1] * acc[mt][nt][2]);
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    (void)ActFp4_0; (void)ActSf_0; (void)ActFp4_1; (void)ActSf_1; (void)ActFp4_2; (void)ActSf_2;
    (void)ExpOff; (void)SortedPair; (void)TopWeights; (void)DownExps; (void)Out;
    (void)H; (void)FF; (void)top_k; (void)row_bytes; (void)exp_bytes;
#endif
}

// Stage 2: Exact Q8_0 rerank on the 256 screened candidates -> exact argmax!
// Grid = 1 block, block = 256 threads? Better: Grid = 64 blocks (4 warps/block = 256 warps = 1 warp per candidate!)

} // namespace si::gpu
