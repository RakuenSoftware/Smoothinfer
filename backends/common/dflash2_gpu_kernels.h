// Portable CUDA + HIP kernels for DFlash2 block-diffusion speculative decoding:
//   - Trunk residual tap copy (concatenating selected trunk layers into [T, n_taps * H])
//   - Grouped dynamic depthwise convolution (prepare & finish) + fused finish+add+RMSNorm
//   - Ring-buffered F16 KV cache store & non-causal windowed GQA attention
//   - Exact two-stage register-resident per-row Top-K (ties broken by lower token id)
#pragma once

#include <cmath>
#include <cstdint>

namespace si::gpu {

__device__ __forceinline__ float dflash_warp_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    for (int off = warpSize >> 1; off > 0; off >>= 1) v += __shfl_xor(v, off);
#else
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
#endif
    return v;
}

__device__ __forceinline__ void dflash_warp_argmax(float& v, int32_t& idx) {
#if defined(__HIP_PLATFORM_AMD__)
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        const float ov = __shfl_xor(v, off);
        const int32_t oi = __shfl_xor(idx, off);
        if (ov > v || (ov == v && oi >= 0 && (idx < 0 || oi < idx))) {
            v = ov;
            idx = oi;
        }
    }
#else
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > v || (ov == v && oi >= 0 && (idx < 0 || oi < idx))) {
            v = ov;
            idx = oi;
        }
    }
#endif
}

// 1. Copy rows [src_row_start .. src_row_start + rows) of residual [*, hidden] F32
//    into tap_src[0..rows-1, tap_idx * hidden .. (tap_idx + 1) * hidden].
__global__ void k_dflash_tap_copy(const float* __restrict__ residual,
                                  float* __restrict__ tap_src,
                                  uint32_t src_row_start,
                                  uint32_t rows,
                                  uint32_t hidden,
                                  uint32_t tap_idx,
                                  uint32_t n_taps) {
    const uint32_t row = blockIdx.y;
    if (row >= rows) return;
    const std::size_t src_base = static_cast<std::size_t>(src_row_start + row) * hidden;
    const std::size_t dst_base = static_cast<std::size_t>(row) * (static_cast<std::size_t>(n_taps) * hidden)
                               + static_cast<std::size_t>(tap_idx) * hidden;
    if ((hidden & 3u) == 0u) {
        const uint32_t c4 = hidden >> 2u;
        const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < c4) {
            reinterpret_cast<float4*>(tap_src + dst_base)[idx] =
                reinterpret_cast<const float4*>(residual + src_base)[idx];
        }
        return;
    }
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < hidden) tap_src[dst_base + c] = residual[src_base + c];
}

// 2. DFlash2 grouped dynamic depthwise convolution (F32 activations).
//    x:           [rows, hidden]
//    coef:        [rows, coef_pitch] (reads columns coef_col_off + tap * NG + g)
//    base_kernel: [2 * taps, hidden] (reads rows base_row_off + tap)
//    out:         [rows, hidden]
__global__ void k_dflash_conv(const float* __restrict__ x,
                              const float* __restrict__ coef,
                              const float* __restrict__ base_kernel,
                              float* __restrict__ out,
                              uint32_t rows,
                              uint32_t hidden,
                              uint32_t coef_pitch,
                              uint32_t coef_col_off,
                              uint32_t base_row_off,
                              uint32_t taps,
                              uint32_t group_size,
                              uint32_t block_size) {
    const uint32_t t = blockIdx.y;
    if (t >= rows) return;
    const uint32_t blockmask = block_size - 1u;
    const uint32_t ng = hidden / group_size;
    const float* drow = coef + static_cast<std::size_t>(t) * coef_pitch + coef_col_off;

    if ((hidden & 3u) == 0u && (group_size & 3u) == 0u) {
        const uint32_t c4 = hidden >> 2u;
        const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= c4) return;
        const uint32_t c = i4 << 2u;
        const uint32_t g = c / group_size;

        const float4 x0 = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(t) * hidden)[i4];
        const float4 b0 = reinterpret_cast<const float4*>(base_kernel + static_cast<std::size_t>(base_row_off) * hidden)[i4];
        const float d0 = drow[g];
        float a0 = (b0.x + d0) * x0.x;
        float a1 = (b0.y + d0) * x0.y;
        float a2 = (b0.z + d0) * x0.z;
        float a3 = (b0.w + d0) * x0.w;

        const uint32_t blk_pos = t & blockmask;
        for (uint32_t tap = 1u; tap < taps; ++tap) {
            if (blk_pos >= tap) {
                const float4 xs = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(t - tap) * hidden)[i4];
                const float4 bt = reinterpret_cast<const float4*>(base_kernel + static_cast<std::size_t>(base_row_off + tap) * hidden)[i4];
                const float dt = drow[tap * ng + g];
                a0 = fmaf(bt.x + dt, xs.x, a0);
                a1 = fmaf(bt.y + dt, xs.y, a1);
                a2 = fmaf(bt.z + dt, xs.z, a2);
                a3 = fmaf(bt.w + dt, xs.w, a3);
            }
        }
        reinterpret_cast<float4*>(out + static_cast<std::size_t>(t) * hidden)[i4] = make_float4(a0, a1, a2, a3);
        return;
    }

    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hidden) return;
    const uint32_t g = c / group_size;
    float acc = (base_kernel[static_cast<std::size_t>(base_row_off) * hidden + c] + drow[g])
              * x[static_cast<std::size_t>(t) * hidden + c];
    const uint32_t blk_pos = t & blockmask;
    for (uint32_t tap = 1u; tap < taps; ++tap) {
        if (blk_pos >= tap) {
            acc = fmaf(base_kernel[static_cast<std::size_t>(base_row_off + tap) * hidden + c] + drow[tap * ng + g],
                       x[static_cast<std::size_t>(t - tap) * hidden + c], acc);
        }
    }
    out[static_cast<std::size_t>(t) * hidden + c] = acc;
}

// 3. Fused DFlash2 finish conv + residual add (x_res += conv(h)) + plain RMSNorm -> y_norm.
//    Grid: (rows), Block: (256).
__global__ void k_dflash_conv_add_rmsnorm(const float* __restrict__ h,
                                          const float* __restrict__ coef,
                                          const float* __restrict__ base_kernel,
                                          float* __restrict__ x_res,
                                          const float* __restrict__ norm_w,
                                          float* __restrict__ y_norm,
                                          uint32_t rows,
                                          uint32_t hidden,
                                          uint32_t coef_pitch,
                                          uint32_t coef_col_off,
                                          uint32_t base_row_off,
                                          uint32_t taps,
                                          uint32_t group_size,
                                          uint32_t block_size,
                                          float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t blockmask = block_size - 1u;
    const uint32_t blk_pos = t & blockmask;
    const uint32_t ng = hidden / group_size;
    const float* drow = coef + static_cast<std::size_t>(t) * coef_pitch + coef_col_off;

    __shared__ float s_warp[16];
    float partial = 0.0f;

    if ((hidden & 3u) == 0u && (group_size & 3u) == 0u) {
        const uint32_t c4 = hidden >> 2u;
        const float4* h0 = reinterpret_cast<const float4*>(h + static_cast<std::size_t>(t) * hidden);
        const float4* b0 = reinterpret_cast<const float4*>(base_kernel + static_cast<std::size_t>(base_row_off) * hidden);
        float4* x4 = reinterpret_cast<float4*>(x_res + static_cast<std::size_t>(t) * hidden);
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        float4* y4 = reinterpret_cast<float4*>(y_norm + static_cast<std::size_t>(t) * hidden);

        for (uint32_t i4 = tid; i4 < c4; i4 += blockDim.x) {
            const uint32_t g = (i4 << 2u) / group_size;
            const float4 hv0 = h0[i4];
            const float4 bv0 = b0[i4];
            const float d0 = drow[g];
            float a0 = (bv0.x + d0) * hv0.x;
            float a1 = (bv0.y + d0) * hv0.y;
            float a2 = (bv0.z + d0) * hv0.z;
            float a3 = (bv0.w + d0) * hv0.w;
            for (uint32_t tap = 1u; tap < taps; ++tap) {
                if (blk_pos >= tap) {
                    const float4 hs = reinterpret_cast<const float4*>(h + static_cast<std::size_t>(t - tap) * hidden)[i4];
                    const float4 bt = reinterpret_cast<const float4*>(base_kernel + static_cast<std::size_t>(base_row_off + tap) * hidden)[i4];
                    const float dt = drow[tap * ng + g];
                    a0 = fmaf(bt.x + dt, hs.x, a0);
                    a1 = fmaf(bt.y + dt, hs.y, a1);
                    a2 = fmaf(bt.z + dt, hs.z, a2);
                    a3 = fmaf(bt.w + dt, hs.w, a3);
                }
            }
            const float4 xv = x4[i4];
            const float4 nv = make_float4(xv.x + a0, xv.y + a1, xv.z + a2, xv.w + a3);
            x4[i4] = nv;
            partial = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, partial))));
        }

        const float ws = dflash_warp_sum(partial);
        const uint32_t wid = tid / static_cast<uint32_t>(warpSize);
        const uint32_t lane = tid % static_cast<uint32_t>(warpSize);
        if (lane == 0u) s_warp[wid] = ws;
        __syncthreads();
        float total = 0.0f;
        const uint32_t nwarps = blockDim.x / static_cast<uint32_t>(warpSize);
        if (tid < nwarps) total = s_warp[tid];
        total = dflash_warp_sum(total);
        if (tid == 0u) s_warp[0] = rsqrtf(total / static_cast<float>(hidden) + eps);
        __syncthreads();
        const float inv_rms = s_warp[0];

        for (uint32_t i4 = tid; i4 < c4; i4 += blockDim.x) {
            const float4 xv = x4[i4];
            const float4 ww = nw4[i4];
            y4[i4] = make_float4(xv.x * inv_rms * ww.x, xv.y * inv_rms * ww.y,
                                 xv.z * inv_rms * ww.z, xv.w * inv_rms * ww.w);
        }
        return;
    }

    const std::size_t base = static_cast<std::size_t>(t) * hidden;
    for (uint32_t c = tid; c < hidden; c += blockDim.x) {
        const uint32_t g = c / group_size;
        float acc = (base_kernel[static_cast<std::size_t>(base_row_off) * hidden + c] + drow[g])
                  * h[base + c];
        for (uint32_t tap = 1u; tap < taps; ++tap) {
            if (blk_pos >= tap) {
                acc = fmaf(base_kernel[static_cast<std::size_t>(base_row_off + tap) * hidden + c] + drow[tap * ng + g],
                           h[static_cast<std::size_t>(t - tap) * hidden + c], acc);
            }
        }
        const float nv = x_res[base + c] + acc;
        x_res[base + c] = nv;
        partial = fmaf(nv, nv, partial);
    }
    const float ws = dflash_warp_sum(partial);
    const uint32_t wid = tid / static_cast<uint32_t>(warpSize);
    const uint32_t lane = tid % static_cast<uint32_t>(warpSize);
    if (lane == 0u) s_warp[wid] = ws;
    __syncthreads();
    float total = 0.0f;
    const uint32_t nwarps = blockDim.x / static_cast<uint32_t>(warpSize);
    if (tid < nwarps) total = s_warp[tid];
    total = dflash_warp_sum(total);
    if (tid == 0u) s_warp[0] = rsqrtf(total / static_cast<float>(hidden) + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];
    for (uint32_t c = tid; c < hidden; c += blockDim.x) {
        y_norm[base + c] = x_res[base + c] * inv_rms * norm_w[c];
    }
}

// 4. Ring-buffered F16 KV store for DFlash2 context pass.
__global__ void k_dflash_kv_store_f16(const float* __restrict__ k_f32,
                                      const float* __restrict__ v_f32,
                                      half* __restrict__ ctx_k_f16,
                                      half* __restrict__ ctx_v_f16,
                                      uint32_t rows,
                                      uint32_t kv_dim,
                                      uint32_t pos_start,
                                      uint32_t window) {
    const uint32_t t = blockIdx.y;
    if (t >= rows) return;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kv_dim) return;
    const uint32_t slot = (pos_start + t) % window;
    const std::size_t src = static_cast<std::size_t>(t) * kv_dim + c;
    const std::size_t dst = static_cast<std::size_t>(slot) * kv_dim + c;
    ctx_k_f16[dst] = __float2half(k_f32[src]);
    ctx_v_f16[dst] = __float2half(v_f32[src]);
}

// 5. Non-causal sliding-window GQA attention for DFlash2 query block.
//    Grid: (n_heads, rows), Block: (128) = 4 warps (CUDA) / 2 warps (HIP wave64).
//    Specialized fast path for HD=128 (4 elems/lane across 32 lanes) + generic fallback.
template <uint32_t HD>
__global__ void k_dflash_attn_f16(const float* __restrict__ q_f32,
                                  const half* __restrict__ ctx_k_f16,
                                  const half* __restrict__ ctx_v_f16,
                                  const float* __restrict__ blk_k_f32,
                                  const float* __restrict__ blk_v_f32,
                                  float* __restrict__ out_f32,
                                  uint32_t rows,
                                  uint32_t ctx_start_pos,
                                  uint32_t ctx_end_pos,
                                  uint32_t q_pos_start,
                                  uint32_t window,
                                  uint32_t n_heads,
                                  uint32_t n_kv_heads,
                                  float scale) {
    const uint32_t h = blockIdx.x;
    const uint32_t qi = blockIdx.y;
    if (h >= n_heads || qi >= rows) return;

    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kvh = h / gqa;
    const uint32_t kv_dim = n_kv_heads * HD;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    constexpr uint32_t kEpl = HD >> 5u; // 4 for HD=128

    const float* q_ptr = q_f32 + (static_cast<std::size_t>(qi) * n_heads + h) * HD;
    float q_reg[kEpl];
    float o_reg[kEpl];
#pragma unroll
    for (uint32_t e = 0u; e < kEpl; ++e) {
        q_reg[e] = q_ptr[lane + e * 32u] * scale;
        o_reg[e] = 0.0f;
    }

    float m_val = -3.402823466e+38f;
    float l_val = 0.0f;

    // Context window bounds: [p_lo, ctx_end_pos)
    const uint32_t q_pos = q_pos_start + qi;
    const uint32_t win_lo = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    const uint32_t p_lo = (win_lo > ctx_start_pos) ? win_lo : ctx_start_pos;
    const uint32_t n_ctx = (ctx_end_pos > p_lo) ? (ctx_end_pos - p_lo) : 0u;

    // 4 warps partition the context keys strided by 4
    for (uint32_t idx = warp; idx < n_ctx; idx += 4u) {
        const uint32_t p = p_lo + idx;
        const uint32_t slot = (window > 0u) ? (p % window) : p;
        const std::size_t kv_off = static_cast<std::size_t>(slot) * kv_dim + static_cast<std::size_t>(kvh) * HD;
        const half* kp = ctx_k_f16 + kv_off;
        const half* vp = ctx_v_f16 + kv_off;

        float dot = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
            dot = fmaf(q_reg[e], __half2float(kp[lane + e * 32u]), dot);
        }
        dot = dflash_warp_sum(dot);

        const float m_new = fmaxf(m_val, dot);
        const float alpha = __expf(m_val - m_new);
        const float p_w   = __expf(dot - m_new);
        l_val = l_val * alpha + p_w;
#pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
            o_reg[e] = fmaf(o_reg[e], alpha, p_w * __half2float(vp[lane + e * 32u]));
        }
        m_val = m_new;
    }

    // Current query block keys [0..rows-1] (non-causal: every query sees the whole block!)
    for (uint32_t j = warp; j < rows; j += 4u) {
        const std::size_t kv_off = static_cast<std::size_t>(j) * kv_dim + static_cast<std::size_t>(kvh) * HD;
        const float* kp = blk_k_f32 + kv_off;
        const float* vp = blk_v_f32 + kv_off;

        float dot = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
            dot = fmaf(q_reg[e], kp[lane + e * 32u], dot);
        }
        dot = dflash_warp_sum(dot);

        const float m_new = fmaxf(m_val, dot);
        const float alpha = __expf(m_val - m_new);
        const float p_w   = __expf(dot - m_new);
        l_val = l_val * alpha + p_w;
#pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
            o_reg[e] = fmaf(o_reg[e], alpha, p_w * vp[lane + e * 32u]);
        }
        m_val = m_new;
    }

    // Merge the 4 warps in shared memory
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][HD];
    if (lane == 0u) {
        s_m[warp] = m_val;
        s_l[warp] = l_val;
    }
#pragma unroll
    for (uint32_t e = 0u; e < kEpl; ++e) {
        s_o[warp][lane + e * 32u] = o_reg[e];
    }
    __syncthreads();

    {
        const float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        const float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - m_all) : 0.0f;
        const float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - m_all) : 0.0f;
        const float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - m_all) : 0.0f;
        const float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - m_all) : 0.0f;
        const float l_all = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        for (uint32_t d = tid; d < HD; d += 128u) {
            const float acc = s_o[0][d] * w0 + s_o[1][d] * w1 + s_o[2][d] * w2 + s_o[3][d] * w3;
            out_f32[(static_cast<std::size_t>(qi) * n_heads + h) * HD + d] = acc * inv_l;
        }
    }
}

// 6. Exact two-stage register-resident per-row Top-K (k <= 32, ties broken by lower index).
//    Stage 1: Grid = (blocks, rows), Block = 256. Each block covers 2048 columns (8 elems/thread).
__global__ void k_row_topk_stage1(const float* __restrict__ logits,
                                  int32_t* __restrict__ part_ids,
                                  float* __restrict__ part_vals,
                                  uint32_t rows,
                                  uint32_t cols,
                                  uint32_t k,
                                  uint32_t blocks_per_row) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (blk >= blocks_per_row || row >= rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col_base = blk * 2048u;
    const float* rptr = logits + static_cast<std::size_t>(row) * cols;

    float lv[8];
    int32_t li[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t c = col_base + tid + j * 256u;
        if (c < cols) {
            const float v = rptr[c];
            lv[j] = (v == v) ? v : -3.402823466e+38f;
            li[j] = static_cast<int32_t>(c);
        } else {
            lv[j] = -3.402823466e+38f;
            li[j] = -1;
        }
    }

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_win_id;

    const std::size_t out_off = (static_cast<std::size_t>(row) * blocks_per_row + blk) * k;

    for (uint32_t r = 0u; r < k; ++r) {
        float bv = -3.402823466e+38f;
        int32_t bi = -1;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (li[j] >= 0 && (lv[j] > bv || (lv[j] == bv && (bi < 0 || li[j] < bi)))) {
                bv = lv[j];
                bi = li[j];
            }
        }
        dflash_warp_argmax(bv, bi);
        if (lane == 0u) {
            s_wv[warp] = bv;
            s_wi[warp] = bi;
        }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < 8u) ? s_wv[lane] : -3.402823466e+38f;
            int32_t wi = (lane < 8u) ? s_wi[lane] : -1;
            dflash_warp_argmax(wv, wi);
            if (lane == 0u) {
                s_win_id = wi;
                part_ids[out_off + r] = wi;
                part_vals[out_off + r] = wv;
            }
        }
        __syncthreads();
        const int32_t win = s_win_id;
        if (win >= 0) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (li[j] == win) {
                    lv[j] = -3.402823466e+38f;
                    li[j] = -1;
                }
            }
        }
    }
}

//    Stage 2: Grid = (1, rows), Block = 256. Merges up to 4096 partial candidates (16 elems/thread).
__global__ void k_row_topk_stage2(const int32_t* __restrict__ part_ids,
                                  const float* __restrict__ part_vals,
                                  int32_t* __restrict__ out_ids,
                                  float* __restrict__ out_vals,
                                  uint32_t rows,
                                  uint32_t n_cand,
                                  uint32_t k) {
    const uint32_t row = blockIdx.y;
    if (row >= rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const std::size_t in_off = static_cast<std::size_t>(row) * n_cand;
    const std::size_t out_off = static_cast<std::size_t>(row) * k;

    float lv[16];
    int32_t li[16];
#pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        const uint32_t idx = tid + j * 256u;
        if (idx < n_cand) {
            lv[j] = part_vals[in_off + idx];
            li[j] = part_ids[in_off + idx];
        } else {
            lv[j] = -3.402823466e+38f;
            li[j] = -1;
        }
    }

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_win_id;

    for (uint32_t r = 0u; r < k; ++r) {
        float bv = -3.402823466e+38f;
        int32_t bi = -1;
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            if (li[j] >= 0 && (lv[j] > bv || (lv[j] == bv && (bi < 0 || li[j] < bi)))) {
                bv = lv[j];
                bi = li[j];
            }
        }
        dflash_warp_argmax(bv, bi);
        if (lane == 0u) {
            s_wv[warp] = bv;
            s_wi[warp] = bi;
        }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < 8u) ? s_wv[lane] : -3.402823466e+38f;
            int32_t wi = (lane < 8u) ? s_wi[lane] : -1;
            dflash_warp_argmax(wv, wi);
            if (lane == 0u) {
                s_win_id = wi;
                out_ids[out_off + r] = wi;
                out_vals[out_off + r] = wv;
            }
        }
        __syncthreads();
        const int32_t win = s_win_id;
        if (win >= 0) {
#pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                if (li[j] == win) {
                    lv[j] = -3.402823466e+38f;
                    li[j] = -1;
                }
            }
        }
    }
}


// 7. Optimal 2.50-bpw Gaussian Lloyd-Max Group-32 (NF2_G32) W2A32 / W2A16 TC GEMM for DFlash2.
//    Coalesced 8-row-tiled layout:
//      Qs: [N_tiles8, K/32, 8] uint2  (64 bytes per tile*group = 1 coalesced cache line per warp!)
//      Sc: [N_tiles8, K/32, 8] half   (16 bytes per tile*group = 1 coalesced sector per warp!)
template <uint32_t MB>
__global__ void k_gemm_nf2g32_mb(const float* __restrict__ A,
                                 const uint2* __restrict__ Qs,
                                 const half* __restrict__ Sc,
                                 float* __restrict__ C,
                                 uint32_t N,
                                 uint32_t K,
                                 float alpha) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    if (row >= N) return;

    const uint32_t ng32 = K >> 5u;
    const uint32_t tile = row >> 3u;
    const uint32_t r_loc = row & 7u;
    const std::size_t tile_base = static_cast<std::size_t>(tile) * ng32;
    const uint32_t k4 = K >> 2u;
    const float4* A4 = reinterpret_cast<const float4*>(A);

    float acc[MB];
#pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) acc[m] = 0.0f;

    auto decode4 = [](uint32_t byte_val, float sc) -> float4 {
        const float c0 = ((byte_val & 1u) ? 1.5104176f : 0.45278004f) * ((byte_val & 2u) ? -sc : sc);
        const float c1 = ((byte_val & 4u) ? 1.5104176f : 0.45278004f) * ((byte_val & 8u) ? -sc : sc);
        const float c2 = ((byte_val & 16u) ? 1.5104176f : 0.45278004f) * ((byte_val & 32u) ? -sc : sc);
        const float c3 = ((byte_val & 64u) ? 1.5104176f : 0.45278004f) * ((byte_val & 128u) ? -sc : sc);
        return make_float4(c0, c1, c2, c3);
    };
    auto dot4 = [](float4 a, float4 b, float c) -> float {
        return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, c))));
    };

    for (uint32_t g = lane; g < ng32; g += 32u) {
        const std::size_t idx = (tile_base + g) * 8u + r_loc;
        const uint2 qw = Qs[idx];
        const float sc = __half2float(Sc[idx]);
        const float4 w0 = decode4(qw.x & 0xFFu, sc);
        const float4 w1 = decode4((qw.x >> 8u) & 0xFFu, sc);
        const float4 w2 = decode4((qw.x >> 16u) & 0xFFu, sc);
        const float4 w3 = decode4((qw.x >> 24u) & 0xFFu, sc);
        const float4 w4 = decode4(qw.y & 0xFFu, sc);
        const float4 w5 = decode4((qw.y >> 8u) & 0xFFu, sc);
        const float4 w6 = decode4((qw.y >> 16u) & 0xFFu, sc);
        const float4 w7 = decode4((qw.y >> 24u) & 0xFFu, sc);

        const uint32_t a_off = g << 3u;
#pragma unroll
        for (uint32_t m = 0u; m < MB; ++m) {
            const float4* am = A4 + static_cast<std::size_t>(m) * k4 + a_off;
            float s = acc[m];
            s = dot4(am[0], w0, s); s = dot4(am[1], w1, s);
            s = dot4(am[2], w2, s); s = dot4(am[3], w3, s);
            s = dot4(am[4], w4, s); s = dot4(am[5], w5, s);
            s = dot4(am[6], w6, s); s = dot4(am[7], w7, s);
            acc[m] = s;
        }
    }

#pragma unroll
    for (uint32_t m = 0u; m < MB; ++m) {
        const float sum = dflash_warp_sum(acc[m]);
        if (lane == 0u) C[static_cast<std::size_t>(m) * N + row] = sum * alpha;
    }
}

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
// Zero-memory register-only half2 decoder for 2 consecutive 2-bit NF2_G32 codes:
//   bit0: 0 -> 0.45278004 (half 0x373F), 1 -> 1.5104176 (half 0x3E0B)
//   bit1: 0 -> +, 1 -> - (xor 0x8000)
__device__ __forceinline__ uint32_t nf2_decode_pair_h2(uint32_t nib, __half2 sc_h2) {
    const uint32_t h0 = ((nib & 1u) ? 0x3E0Bu : 0x373Fu) | ((nib & 2u) ? 0x8000u : 0u);
    const uint32_t h1 = ((nib & 4u) ? 0x3E0Bu : 0x373Fu) | ((nib & 8u) ? 0x8000u : 0u);
    const uint32_t raw = h0 | (h1 << 16u);
    __half2 base_h2;
    memcpy(&base_h2, &raw, sizeof(base_h2));
    const __half2 res = __hmul2(base_h2, sc_h2);
    uint32_t bits;
    memcpy(&bits, &res, sizeof(bits));
    return bits;
}
#endif

// 7b. Coalesced 32-row/block (128-thread, 4 warps/block) Tensor Core (mma.m16n8k16) W2A16 GEMM
//     with 4-group asynchronous weight prefetching issued BEFORE __syncthreads() to overlap GDDR7
//     latency with s_A loading (4x memory-level parallelism, 208-624 blocks saturating all 84 SMs!).
__global__ void __launch_bounds__(128, 4)
k_gemm_nf2g32_tc_m16(const float* __restrict__ A,
                     const uint2* __restrict__ Qs,
                     const half* __restrict__ Sc,
                     float* __restrict__ C,
                     uint32_t M,
                     uint32_t N,
                     uint32_t K,
                     float alpha) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;    // 0..3
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2u;   // 0..7
    const uint32_t t_in  = lane & 3u;    // 0..3
    const uint32_t sh    = t_in << 2u;   // 0, 4, 8, 12

    const uint32_t tile  = blockIdx.x * 4u + warp;
    const uint32_t n0    = tile * 8u;
    const uint32_t n_tiles_tot = (N + 7u) >> 3u;
    const bool t_ok      = (tile < n_tiles_tot);
    const uint32_t ng32  = K >> 5u;
    const std::size_t tb = static_cast<std::size_t>(t_ok ? tile : 0u) * ng32;

    __shared__ half s_A[16][136];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const uint32_t m_ld = tid >> 3u;        // 0..15
    const uint32_t c_ld = (tid & 7u) * 16u; // 0, 16, ..., 112

    for (uint32_t k_tile = 0u; k_tile < K; k_tile += 128u) {
        const uint32_t k_rem = K - k_tile;
        const uint32_t ng_tile = (k_rem >= 128u) ? 4u : (k_rem >> 5u);
        const uint32_t g0 = k_tile >> 5u;

        // Issue ALL 4 coalesced 64-byte weight + scale loads BEFORE s_A & __syncthreads() for 4x MLP!
        uint2 qw[4];
        half  sc[4];
#pragma unroll
        for (uint32_t gt = 0u; gt < 4u; ++gt) {
            if (t_ok && gt < ng_tile) {
                const std::size_t idx = (tb + g0 + gt) * 8u + grp;
                qw[gt] = __ldg(Qs + idx);
                sc[gt] = __ldg(Sc + idx);
            } else {
                qw[gt] = make_uint2(0u, 0u);
                sc[gt] = __float2half(0.0f);
            }
        }

        // Load A[0..M-1, k_tile..k_tile+127] into s_A while weight loads fly in from GDDR7!
        if (m_ld < M && c_ld < k_rem) {
            const float* ap = A + static_cast<std::size_t>(m_ld) * K + k_tile + c_ld;
            const uint32_t avail = (k_rem - c_ld >= 16u) ? 16u : (k_rem - c_ld);
            if (avail == 16u) {
                const float4* a4 = reinterpret_cast<const float4*>(ap);
                __half2* dst_h2 = reinterpret_cast<__half2*>(&s_A[m_ld][c_ld]);
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const float4 v = a4[i];
                    dst_h2[i * 2u + 0u] = __floats2half2_rn(v.x, v.y);
                    dst_h2[i * 2u + 1u] = __floats2half2_rn(v.z, v.w);
                }
            } else {
                for (uint32_t i = 0u; i < 16u; ++i) {
                    s_A[m_ld][c_ld + i] = (i < avail) ? __float2half(ap[i]) : __float2half(0.0f);
                }
            }
        } else {
            const __half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            __half2* dst_h2 = reinterpret_cast<__half2*>(&s_A[m_ld][c_ld]);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) dst_h2[i] = z2;
        }
        __syncthreads();

#pragma unroll
        for (uint32_t gt = 0u; gt < 4u; ++gt) {
            if (gt >= ng_tile) break;
            const __half2 sc_h2 = __half2half2(sc[gt]);
            {
                const uint32_t k0 = gt * 32u + t_in * 2u;
                uint32_t a0, a1, a2, a3;
                memcpy(&a0, &s_A[grp][k0], 4u);
                memcpy(&a1, &s_A[grp + 8u][k0], 4u);
                memcpy(&a2, &s_A[grp][k0 + 8u], 4u);
                memcpy(&a3, &s_A[grp + 8u][k0 + 8u], 4u);
                const uint32_t b0 = nf2_decode_pair_h2(qw[gt].x >> sh, sc_h2);
                const uint32_t b1 = nf2_decode_pair_h2(qw[gt].x >> (sh + 16u), sc_h2);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            {
                const uint32_t k0 = gt * 32u + 16u + t_in * 2u;
                uint32_t a0, a1, a2, a3;
                memcpy(&a0, &s_A[grp][k0], 4u);
                memcpy(&a1, &s_A[grp + 8u][k0], 4u);
                memcpy(&a2, &s_A[grp][k0 + 8u], 4u);
                memcpy(&a3, &s_A[grp + 8u][k0 + 8u], 4u);
                const uint32_t b0 = nf2_decode_pair_h2(qw[gt].y >> sh, sc_h2);
                const uint32_t b1 = nf2_decode_pair_h2(qw[gt].y >> (sh + 16u), sc_h2);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = n0 + t_in * 2u;
    const uint32_t c1 = c0 + 1u;
    if (grp < M) {
        if (c0 < N) C[static_cast<std::size_t>(grp) * N + c0] = d0 * alpha;
        if (c1 < N) C[static_cast<std::size_t>(grp) * N + c1] = d1 * alpha;
    }
    if (grp + 8u < M) {
        if (c0 < N) C[static_cast<std::size_t>(grp + 8u) * N + c0] = d2 * alpha;
        if (c1 < N) C[static_cast<std::size_t>(grp + 8u) * N + c1] = d3 * alpha;
    }
#endif
}


// 7c. Fused Gate+Up+SiLU Tensor Core (mma.m16n8k16) W2A16 GEMM for DFlash2 NF2_G32 MLP!
//     Loads s_A[16][136] ONCE per 32 output rows, computes both gate and up in registers,
//     applies silu(gate) * up in registers, and writes ffn directly (0 gate/up DRAM traffic!).
__global__ void __launch_bounds__(128, 4)
k_fused_gate_up_silu_nf2g32_tc_m16(const float* __restrict__ A,
                                   const uint2* __restrict__ Qs_g,
                                   const half* __restrict__ Sc_g,
                                   const uint2* __restrict__ Qs_u,
                                   const half* __restrict__ Sc_u,
                                   float* __restrict__ C_act,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2u;
    const uint32_t t_in  = lane & 3u;
    const uint32_t sh    = t_in << 2u;

    const uint32_t tile  = blockIdx.x * 4u + warp;
    const uint32_t n0    = tile * 8u;
    const uint32_t n_tiles_tot = (N + 7u) >> 3u;
    const bool t_ok      = (tile < n_tiles_tot);
    const uint32_t ng32  = K >> 5u;
    const std::size_t tb = static_cast<std::size_t>(t_ok ? tile : 0u) * ng32;

    __shared__ half s_A[16][136];

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    const uint32_t m_ld = tid >> 3u;
    const uint32_t c_ld = (tid & 7u) * 16u;

    for (uint32_t k_tile = 0u; k_tile < K; k_tile += 128u) {
        const uint32_t k_rem = K - k_tile;
        const uint32_t ng_tile = (k_rem >= 128u) ? 4u : (k_rem >> 5u);
        const uint32_t grp0 = k_tile >> 5u;

        // Issue ALL 8 weight loads (4 gate + 4 up) BEFORE s_A & __syncthreads() for 8x MLP!
        uint2 qg[4], qu[4];
        half  sg[4], su[4];
#pragma unroll
        for (uint32_t gt = 0u; gt < 4u; ++gt) {
            if (t_ok && gt < ng_tile) {
                const std::size_t idx = (tb + grp0 + gt) * 8u + grp;
                qg[gt] = __ldg(Qs_g + idx);
                sg[gt] = __ldg(Sc_g + idx);
                qu[gt] = __ldg(Qs_u + idx);
                su[gt] = __ldg(Sc_u + idx);
            } else {
                qg[gt] = make_uint2(0u, 0u);
                qu[gt] = make_uint2(0u, 0u);
                sg[gt] = __float2half(0.0f);
                su[gt] = __float2half(0.0f);
            }
        }

        if (m_ld < M && c_ld < k_rem) {
            const float* ap = A + static_cast<std::size_t>(m_ld) * K + k_tile + c_ld;
            const uint32_t avail = (k_rem - c_ld >= 16u) ? 16u : (k_rem - c_ld);
            if (avail == 16u) {
                const float4* a4 = reinterpret_cast<const float4*>(ap);
                __half2* dst_h2 = reinterpret_cast<__half2*>(&s_A[m_ld][c_ld]);
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const float4 v = a4[i];
                    dst_h2[i * 2u + 0u] = __floats2half2_rn(v.x, v.y);
                    dst_h2[i * 2u + 1u] = __floats2half2_rn(v.z, v.w);
                }
            } else {
                for (uint32_t i = 0u; i < 16u; ++i) {
                    s_A[m_ld][c_ld + i] = (i < avail) ? __float2half(ap[i]) : __float2half(0.0f);
                }
            }
        } else {
            const __half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            __half2* dst_h2 = reinterpret_cast<__half2*>(&s_A[m_ld][c_ld]);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) dst_h2[i] = z2;
        }
        __syncthreads();

#pragma unroll
        for (uint32_t gt = 0u; gt < 4u; ++gt) {
            if (gt >= ng_tile) break;
            const __half2 sgh2 = __half2half2(sg[gt]);
            const __half2 suh2 = __half2half2(su[gt]);
            {
                const uint32_t k0 = gt * 32u + t_in * 2u;
                uint32_t a0, a1, a2, a3;
                memcpy(&a0, &s_A[grp][k0], 4u);
                memcpy(&a1, &s_A[grp + 8u][k0], 4u);
                memcpy(&a2, &s_A[grp][k0 + 8u], 4u);
                memcpy(&a3, &s_A[grp + 8u][k0 + 8u], 4u);
                const uint32_t bg0 = nf2_decode_pair_h2(qg[gt].x >> sh, sgh2);
                const uint32_t bg1 = nf2_decode_pair_h2(qg[gt].x >> (sh + 16u), sgh2);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g0), "+f"(g1), "+f"(g2), "+f"(g3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg0), "r"(bg1));
                const uint32_t bu0 = nf2_decode_pair_h2(qu[gt].x >> sh, suh2);
                const uint32_t bu1 = nf2_decode_pair_h2(qu[gt].x >> (sh + 16u), suh2);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(u0), "+f"(u1), "+f"(u2), "+f"(u3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu0), "r"(bu1));
            }
            {
                const uint32_t k0 = gt * 32u + 16u + t_in * 2u;
                uint32_t a0, a1, a2, a3;
                memcpy(&a0, &s_A[grp][k0], 4u);
                memcpy(&a1, &s_A[grp + 8u][k0], 4u);
                memcpy(&a2, &s_A[grp][k0 + 8u], 4u);
                memcpy(&a3, &s_A[grp + 8u][k0 + 8u], 4u);
                const uint32_t bg0 = nf2_decode_pair_h2(qg[gt].y >> sh, sgh2);
                const uint32_t bg1 = nf2_decode_pair_h2(qg[gt].y >> (sh + 16u), sgh2);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g0), "+f"(g1), "+f"(g2), "+f"(g3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg0), "r"(bg1));
                const uint32_t bu0 = nf2_decode_pair_h2(qu[gt].y >> sh, suh2);
                const uint32_t bu1 = nf2_decode_pair_h2(qu[gt].y >> (sh + 16u), suh2);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(u0), "+f"(u1), "+f"(u2), "+f"(u3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu0), "r"(bu1));
            }
        }
        __syncthreads();
    }

    auto silu_m = [](float g, float u) -> float {
        return (g / (1.0f + __expf(-g))) * u;
    };
    const uint32_t c0 = n0 + t_in * 2u;
    const uint32_t c1 = c0 + 1u;
    if (grp < M) {
        if (c0 < N) C_act[static_cast<std::size_t>(grp) * N + c0] = silu_m(g0, u0);
        if (c1 < N) C_act[static_cast<std::size_t>(grp) * N + c1] = silu_m(g1, u1);
    }
    if (grp + 8u < M) {
        if (c0 < N) C_act[static_cast<std::size_t>(grp + 8u) * N + c0] = silu_m(g2, u2);
        if (c1 < N) C_act[static_cast<std::size_t>(grp + 8u) * N + c1] = silu_m(g3, u3);
    }
#endif
}

} // namespace si::gpu
