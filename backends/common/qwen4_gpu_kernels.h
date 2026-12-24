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
// Grid = (tokens), block = 256.
__global__ void __launch_bounds__(256)
k_hc_static_read(const float* __restrict__ H,
                 const float* __restrict__ W_read,
                 const float* __restrict__ NormW,
                 float* __restrict__ X_out,
                 uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t hn = hc_count * hidden_dim;
    const std::size_t t_base = static_cast<std::size_t>(t) * hn;
    float* out_t = X_out + static_cast<std::size_t>(t) * hidden_dim;

    float w_loc[8];
    for (uint32_t c = 0u; c < hc_count && c < 8u; ++c) w_loc[c] = W_read[c];

    __shared__ float s_sum[256];
    float local_ss = 0.0f;
    for (uint32_t d = tid; d < hidden_dim; d += 256u) {
        float acc = 0.0f;
        for (uint32_t c = 0u; c < hc_count && c < 8u; ++c) {
            acc = fmaf(w_loc[c], H[t_base + static_cast<std::size_t>(c) * hidden_dim + d], acc);
        }
        out_t[d] = acc;
        local_ss = fmaf(acc, acc, local_ss);
    }
    s_sum[tid] = local_ss;
    __syncthreads();
    for (uint32_t st = 128u; st > 0u; st >>= 1u) {
        if (tid < st) s_sum[tid] += s_sum[tid + st];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(hidden_dim) + eps);
    for (uint32_t d = tid; d < hidden_dim; d += 256u) {
        out_t[d] = out_t[d] * inv_rms * NormW[d];
    }
}

// NemoChonk static multi-stream HC in-place write + stream mix:
//   S_new[t, co, d] = sum_{ci=0..hc-1} Mix[co*hc + ci] * S[t, ci, d] + W_write[co] * Y[t, d]
// Grid = ((tokens * hidden_dim + 255) / 256), block = 256.
__global__ void __launch_bounds__(256)
k_hc_static_write(float* __restrict__ H,
                  const float* __restrict__ Mix,
                  const float* __restrict__ W_write,
                  const float* __restrict__ Y,
                  uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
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

    const uint32_t c = lane >> 3u;  // 0..3 stream
    const uint32_t u = lane & 7u;   // 0..7 Q8_0 block (256 / 32 = 8)
    const uint32_t row = c * hidden_dim + d_col;
    const uint8_t* b = W_up + static_cast<std::size_t>(row) * 272u + static_cast<std::size_t>(u) * 34u;
    const float d = rad_ggml_f16_to_f32(rad_ggml_ld_u16(b));
    const RadGgmlQ8_1& lo = s_lo[u];
    int32_t dp = 0;
    #pragma unroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t wp = q6k_ld_u32_aligned2(b + 2u + (g << 2u));
        dp = rad_ggml_sdot4(static_cast<int32_t>(wp), lo.q[g], dp);
    }
    float gv = (d * lo.d) * static_cast<float>(dp);
    // 8-lane intra-stream reduction
    gv += __shfl_xor_sync(0xffffffffu, gv, 4);
    gv += __shfl_xor_sync(0xffffffffu, gv, 2);
    gv += __shfl_xor_sync(0xffffffffu, gv, 1);

    // Lanes 0, 8, 16, 24 now hold gv for streams 0, 1, 2, 3!
    float contrib = (1.0f / (1.0f + expf(-gv))) * N_in[row];
    // 4-way cross-stream reduction across lanes 0, 8, 16, 24
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
    contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
    if (lane == 0u) X_out[d_col] = contrib * 0.25f;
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
// Grid = (seq_len, (1 + R) * n_k_heads), block = 64.
__global__ void k_gdn_l2norm_qk(float* __restrict__ ConvOut,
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

    __shared__ float s_sum[64];
    float local = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_k_dim; d += 64u) {
        const float v = vec[d];
        local = fmaf(v, v, local);
    }
    s_sum[threadIdx.x] = local;
    __syncthreads();
    for (uint32_t st = 32u; st > 0u; st >>= 1u) {
        if (threadIdx.x < st) s_sum[threadIdx.x] += s_sum[threadIdx.x + st];
        __syncthreads();
    }
    float inv = rsqrtf(s_sum[0] + 1e-6f);
    if (is_q) inv *= rsqrtf(static_cast<float>(head_k_dim));
    for (uint32_t d = threadIdx.x; d < head_k_dim; d += 64u) {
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
        sum += rad_ggml_dot32_mxfp4_q8_1(u_row, u, q8_m[u]);
    }
    const float v = subwarp32_sum(sum);
    if (lane == 0u) {
        Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = relu_clamp_sqr_f32(v, cap);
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
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (n >= H || m >= M) return;

    const uint32_t n_units = FF >> 5u;
    float total = 0.0f;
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
            sum += rad_ggml_dot32_mxfp4_q8_1(d_row, u, qv);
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
            act_v = (g / (1.0f + expf(-g))) * u;
        }
        Act[(static_cast<std::size_t>(m) * top_k + k) * FF + n] = act_v;
    }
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

} // namespace si::gpu
