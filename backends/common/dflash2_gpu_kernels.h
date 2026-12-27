// Portable CUDA + HIP kernels for DFlash2 block-diffusion speculative decoding:
//   - Trunk residual tap copy (concatenating selected trunk layers into [T, n_taps * H])
//   - Grouped dynamic depthwise convolution (prepare & finish) + fused finish+add+RMSNorm
//   - Ring-buffered F16 KV cache store & non-causal windowed GQA attention
//   - Exact two-stage register-resident per-row Top-K (ties broken by lower token id)
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define SI_DF_RDNA3 1
#else
#define SI_DF_RDNA3 0
#endif

namespace si::gpu {

#if SI_DF_RDNA3
__device__ __forceinline__ float dflash_swizzle_xor_f32(float v, int mask) {
    uint32_t u = __float_as_uint(v);
    switch (mask) {
        case 16: u = __builtin_amdgcn_ds_swizzle(u, 0x401Fu); break;
        case 8:  u = __builtin_amdgcn_ds_swizzle(u, 0x201Fu); break;
        case 4:  u = __builtin_amdgcn_ds_swizzle(u, 0x101Fu); break;
        case 2:  u = __builtin_amdgcn_ds_swizzle(u, 0x081Fu); break;
        case 1:  u = __builtin_amdgcn_ds_swizzle(u, 0x041Fu); break;
        default: return __shfl_xor(v, mask, 32);
    }
    return __uint_as_float(u);
}
__device__ __forceinline__ int32_t dflash_swizzle_xor_i32(int32_t v, int mask) {
    uint32_t u = static_cast<uint32_t>(v);
    switch (mask) {
        case 16: u = __builtin_amdgcn_ds_swizzle(u, 0x401Fu); break;
        case 8:  u = __builtin_amdgcn_ds_swizzle(u, 0x201Fu); break;
        case 4:  u = __builtin_amdgcn_ds_swizzle(u, 0x101Fu); break;
        case 2:  u = __builtin_amdgcn_ds_swizzle(u, 0x081Fu); break;
        case 1:  u = __builtin_amdgcn_ds_swizzle(u, 0x041Fu); break;
        default: return __shfl_xor(v, mask, 32);
    }
    return static_cast<int32_t>(u);
}
#endif

__device__ __forceinline__ float dflash_warp_sum(float v) {
#if SI_DF_RDNA3
    v += dflash_swizzle_xor_f32(v, 16);
    v += dflash_swizzle_xor_f32(v, 8);
    v += dflash_swizzle_xor_f32(v, 4);
    v += dflash_swizzle_xor_f32(v, 2);
    v += dflash_swizzle_xor_f32(v, 1);
#elif defined(__HIP_PLATFORM_AMD__)
    for (int off = warpSize >> 1; off > 0; off >>= 1) v += __shfl_xor(v, off);
#else
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
#endif
    return v;
}

__device__ __forceinline__ void dflash_warp_argmax(float& v, int32_t& idx) {
#if SI_DF_RDNA3
    auto step = [&](int m) {
        const float ov = dflash_swizzle_xor_f32(v, m);
        const int32_t oi = dflash_swizzle_xor_i32(idx, m);
        if (ov > v || (ov == v && oi >= 0 && (idx < 0 || oi < idx))) {
            v = ov;
            idx = oi;
        }
    };
    step(16); step(8); step(4); step(2); step(1);
#elif defined(__HIP_PLATFORM_AMD__)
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

// 5a. Coalesced GQA + Multi-Q FP16 Tensor Core (mma.m16n8k16) FlashDecoding for DFlash2 attention!
//     Each block owns 1 KV head across all gqa<=4 heads & rows<=16 query tokens (64x less KV traffic!),
//     with Split-K across KV tiles to saturate all SMs at win=2048!
#if !defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void df_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)ptr;
#endif
}
__device__ __forceinline__ void df_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)r0; (void)r1; (void)ptr;
#endif
}
__device__ __forceinline__ void df_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)r0; (void)r1; (void)ptr;
#endif
}
__device__ __forceinline__ void df_mma_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                                uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <uint32_t HD, bool SPLIT_K = false>
__global__ void __launch_bounds__(128, 3)
k_dflash_attn_f16_tc(const float* __restrict__ q_f32,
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
                     float scale,
                     uint32_t num_splits = 1u,
                     float* __restrict__ PartialO = nullptr,
                     float* __restrict__ PartialML = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr uint32_t kLdm    = HD + 8u;
    constexpr uint32_t kNTiles = HD >> 3u;
    static_assert(HD == 128u, "k_dflash_attn_f16_tc specialized for HD=128");

    const uint32_t kvh = blockIdx.x;
    if (kvh >= n_kv_heads) return;
    const uint32_t gqa    = n_heads / n_kv_heads;
    const uint32_t kv_dim = n_kv_heads * HD;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u; // 0..3 -> owns GQA head `warp` across all rows [0..15]
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2u;
    const uint32_t tig  = lane & 3u;

    const bool w_act = (warp < gqa);
    const uint32_t h = kvh * gqa + warp;
    const uint32_t r0 = grp;
    const uint32_t r1 = grp + 8u;

    const uint32_t blk_win_lo = (window > 0u && q_pos_start + 1u > window) ? (q_pos_start + 1u - window) : 0u;
    const uint32_t blk_p_lo   = (blk_win_lo > ctx_start_pos) ? blk_win_lo : ctx_start_pos;
    const uint32_t n_ctx_blk  = (ctx_end_pos > blk_p_lo) ? (ctx_end_pos - blk_p_lo) : 0u;
    const uint32_t total_kv   = n_ctx_blk + rows;

    uint32_t k_lo = 0u;
    uint32_t k_hi = total_kv;
    if constexpr (SPLIT_K) {
        const uint32_t sp = blockIdx.y;
        const uint32_t n_tiles_kv = (total_kv + 31u) >> 5u;
        const uint32_t tiles_per_sp = (n_tiles_kv + num_splits - 1u) / num_splits;
        k_lo = sp * tiles_per_sp * 32u;
        k_hi = min(total_kv, k_lo + tiles_per_sp * 32u);
        if (k_lo >= k_hi) {
            if (w_act && tig == 0u) {
                if (r0 < rows) {
                    const std::size_t slot0 = (static_cast<std::size_t>(r0) * n_heads + h) * num_splits + sp;
                    reinterpret_cast<float2*>(PartialML)[slot0] = make_float2(-3.402823466e+38f, 0.0f);
                }
                if (r1 < rows) {
                    const std::size_t slot1 = (static_cast<std::size_t>(r1) * n_heads + h) * num_splits + sp;
                    reinterpret_cast<float2*>(PartialML)[slot1] = make_float2(-3.402823466e+38f, 0.0f);
                }
            }
            return;
        }
    }

    __shared__ __align__(16) half s_Q[64 * kLdm];
    __shared__ __align__(16) half s_KV[32 * kLdm];

    // 1. Load Q[gqa][16][128] -> s_Q (each warp loads its own GQA head across 16 query rows, coalesced float4!)
    const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
    for (uint32_t qi = 0u; qi < 16u; ++qi) {
        half* dst_q = s_Q + (warp * 16u + qi) * kLdm + (lane << 2u);
        if (w_act && qi < rows) {
            const float* qp = q_f32 + (static_cast<std::size_t>(qi) * n_heads + h) * HD;
            const float4 f4 = reinterpret_cast<const float4*>(qp)[lane];
            *reinterpret_cast<half2*>(dst_q + 0u) = __floats2half2_rn(f4.x, f4.y);
            *reinterpret_cast<half2*>(dst_q + 2u) = __floats2half2_rn(f4.z, f4.w);
        } else {
            *reinterpret_cast<half2*>(dst_q + 0u) = z2;
            *reinterpret_cast<half2*>(dst_q + 2u) = z2;
        }
    }
    __syncthreads();

    auto load_kv_tile = [&](const half* ctx_ptr, const float* blk_ptr, uint32_t t0, uint32_t tile_n) {
        for (uint32_t kt = warp; kt < 32u; kt += 4u) {
            half* dst_r = s_KV + kt * kLdm + (lane << 2u);
            if (kt < tile_n) {
                const uint32_t tk = t0 + kt;
                if (tk < n_ctx_blk) {
                    const uint32_t p = blk_p_lo + tk;
                    const uint32_t slot = (window > 0u) ? (p % window) : p;
                    const half* src = ctx_ptr + static_cast<std::size_t>(slot) * kv_dim + static_cast<std::size_t>(kvh) * HD;
                    *reinterpret_cast<uint2*>(dst_r) = reinterpret_cast<const uint2*>(src)[lane];
                } else {
                    const uint32_t j = tk - n_ctx_blk;
                    const float* src = blk_ptr + static_cast<std::size_t>(j) * kv_dim + static_cast<std::size_t>(kvh) * HD;
                    const float4 f4 = reinterpret_cast<const float4*>(src)[lane];
                    *reinterpret_cast<half2*>(dst_r + 0u) = __floats2half2_rn(f4.x, f4.y);
                    *reinterpret_cast<half2*>(dst_r + 2u) = __floats2half2_rn(f4.z, f4.w);
                }
            } else {
                *reinterpret_cast<half2*>(dst_r + 0u) = z2;
                *reinterpret_cast<half2*>(dst_r + 2u) = z2;
            }
        }
    };

    float o_acc[kNTiles][4];
#pragma unroll
    for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    float m0 = -3.402823466e+38f, l0 = 0.0f;
    float m1 = -3.402823466e+38f, l1 = 0.0f;

    const uint32_t win_lo0 = (window > 0u && q_pos_start + r0 + 1u > window) ? (q_pos_start + r0 + 1u - window) : 0u;
    const uint32_t win_lo1 = (window > 0u && q_pos_start + r1 + 1u > window) ? (q_pos_start + r1 + 1u - window) : 0u;
    const uint32_t m_base_w     = warp * 16u;
    const uint32_t a_ld_row     = m_base_w + (lane & 15u);
    const uint32_t a_ld_col_off = (lane >> 4u) << 3u;
    const uint32_t k_ld_off     = (lane & 7u);
    const uint32_t k_ld_col_off = ((lane >> 3u) & 1u) << 3u;

    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_l2 = scale * kLog2E;

    for (uint32_t t0 = k_lo; t0 < k_hi; t0 += 32u) {
        const uint32_t tile_n = min(32u, k_hi - t0);
        load_kv_tile(ctx_k_f16, blk_k_f32, t0, tile_n);
        __syncthreads();

        float s[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
#pragma unroll
        for (uint32_t kk = 0u; kk < HD; kk += 16u) {
            uint32_t a0, a1, a2, a3;
            df_ldmatrix_x4(a0, a1, a2, a3, s_Q + a_ld_row * kLdm + kk + a_ld_col_off);
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t b0, b1;
                df_ldmatrix_x2(b0, b1, s_KV + (nt * 8u + k_ld_off) * kLdm + kk + k_ld_col_off);
                df_mma_m16n8k16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
        load_kv_tile(ctx_v_f16, blk_v_f32, t0, tile_n);

        const bool tile_unmasked = (tile_n == 32u) && (rows == 16u) && (t0 >= 16u || window == 0u || (blk_p_lo + t0 >= win_lo1));
        float rmax0 = -3.402823466e+38f;
        float rmax1 = -3.402823466e+38f;
        if (tile_unmasked) {
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                s[nt][0] *= scale_l2; s[nt][1] *= scale_l2;
                s[nt][2] *= scale_l2; s[nt][3] *= scale_l2;
                rmax0 = fmaxf(rmax0, fmaxf(s[nt][0], s[nt][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
#pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t c0 = nt * 8u + (tig << 1u);
                const uint32_t c1 = c0 + 1u;
                const uint32_t tk0 = t0 + c0;
                const uint32_t tk1 = t0 + c1;
                const bool act00 = (r0 < rows) && (c0 < tile_n) && (tk0 >= n_ctx_blk || (blk_p_lo + tk0) >= win_lo0);
                const bool act01 = (r0 < rows) && (c1 < tile_n) && (tk1 >= n_ctx_blk || (blk_p_lo + tk1) >= win_lo0);
                const bool act10 = (r1 < rows) && (c0 < tile_n) && (tk0 >= n_ctx_blk || (blk_p_lo + tk0) >= win_lo1);
                const bool act11 = (r1 < rows) && (c1 < tile_n) && (tk1 >= n_ctx_blk || (blk_p_lo + tk1) >= win_lo1);
                s[nt][0] = act00 ? (s[nt][0] * scale_l2) : -3.402823466e+38f;
                s[nt][1] = act01 ? (s[nt][1] * scale_l2) : -3.402823466e+38f;
                s[nt][2] = act10 ? (s[nt][2] * scale_l2) : -3.402823466e+38f;
                s[nt][3] = act11 ? (s[nt][3] * scale_l2) : -3.402823466e+38f;
                rmax0 = fmaxf(rmax0, fmaxf(s[nt][0], s[nt][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s[nt][2], s[nt][3]));
            }
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float a0_scale = 1.0f, a1_scale = 1.0f;
        uint32_t p_reg[2][4];
        {
            float rsum = 0.0f;
            const bool valid0 = (rmax0 > -1.0e30f);
            if (valid0) {
                const float m_new = fmaxf(m0, rmax0);
                a0_scale = (m0 > -1.0e30f) ? exp2f(m0 - m_new) : 0.0f;
#pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const float p0 = (s[nt][0] > -1.0e30f) ? exp2f(s[nt][0] - m_new) : 0.0f;
                    const float p1 = (s[nt][1] > -1.0e30f) ? exp2f(s[nt][1] - m_new) : 0.0f;
                    rsum += p0 + p1;
                    const half2 h2 = __floats2half2_rn(p0, p1);
                    uint32_t pk;
                    memcpy(&pk, &h2, sizeof(pk));
                    p_reg[nt >> 1u][(nt & 1u) ? 2u : 0u] = pk;
                }
                m0 = m_new;
            } else {
                p_reg[0][0] = 0u; p_reg[0][2] = 0u; p_reg[1][0] = 0u; p_reg[1][2] = 0u;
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
                a1_scale = (m1 > -1.0e30f) ? exp2f(m1 - m_new) : 0.0f;
#pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const float p0 = (s[nt][2] > -1.0e30f) ? exp2f(s[nt][2] - m_new) : 0.0f;
                    const float p1 = (s[nt][3] > -1.0e30f) ? exp2f(s[nt][3] - m_new) : 0.0f;
                    rsum += p0 + p1;
                    const half2 h2 = __floats2half2_rn(p0, p1);
                    uint32_t pk;
                    memcpy(&pk, &h2, sizeof(pk));
                    p_reg[nt >> 1u][(nt & 1u) ? 3u : 1u] = pk;
                }
                m1 = m_new;
            } else {
                p_reg[0][1] = 0u; p_reg[0][3] = 0u; p_reg[1][1] = 0u; p_reg[1][3] = 0u;
            }
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            if (valid1) l1 = l1 * a1_scale + rsum;
        }

        if (a0_scale != 1.0f) {
#pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) { o_acc[nt][0] *= a0_scale; o_acc[nt][1] *= a0_scale; }
        }
        if (a1_scale != 1.0f) {
#pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) { o_acc[nt][2] *= a1_scale; o_acc[nt][3] *= a1_scale; }
        }
        __syncthreads();

#pragma unroll
        for (uint32_t kk = 0u; kk < 2u; ++kk) {
            const uint32_t v_ld_row = (kk << 4u) + (lane & 15u);
            const uint32_t a0 = p_reg[kk][0], a1 = p_reg[kk][1], a2 = p_reg[kk][2], a3 = p_reg[kk][3];
#pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                uint32_t b0, b1;
                df_ldmatrix_x2_trans(b0, b1, s_KV + v_ld_row * kLdm + nt * 8u);
                df_mma_m16n8k16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    if (!w_act) return;
    if constexpr (SPLIT_K) {
        const uint32_t sp = blockIdx.y;
        constexpr float kLn2 = 0.6931471805599453f;
        if (r0 < rows) {
            const std::size_t slot0 = (static_cast<std::size_t>(r0) * n_heads + h) * num_splits + sp;
            if (tig == 0u) {
                reinterpret_cast<float2*>(PartialML)[slot0] = make_float2(
                    (l0 > 0.0f) ? (m0 * kLn2) : -3.402823466e+38f, l0);
            }
            if (l0 > 0.0f) {
                float* po0 = PartialO + slot0 * HD;
#pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    const uint32_t dc = nt * 8u + (tig << 1u);
                    *reinterpret_cast<float2*>(po0 + dc) = make_float2(o_acc[nt][0], o_acc[nt][1]);
                }
            }
        }
        if (r1 < rows) {
            const std::size_t slot1 = (static_cast<std::size_t>(r1) * n_heads + h) * num_splits + sp;
            if (tig == 0u) {
                reinterpret_cast<float2*>(PartialML)[slot1] = make_float2(
                    (l1 > 0.0f) ? (m1 * kLn2) : -3.402823466e+38f, l1);
            }
            if (l1 > 0.0f) {
                float* po1 = PartialO + slot1 * HD;
#pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    const uint32_t dc = nt * 8u + (tig << 1u);
                    *reinterpret_cast<float2*>(po1 + dc) = make_float2(o_acc[nt][2], o_acc[nt][3]);
                }
            }
        }
        return;
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (r0 < rows) {
        float* o0 = out_f32 + (static_cast<std::size_t>(r0) * n_heads + h) * HD;
#pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = nt * 8u + (tig << 1u);
            *reinterpret_cast<float2*>(o0 + dc) = make_float2(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        }
    }
    if (r1 < rows) {
        float* o1 = out_f32 + (static_cast<std::size_t>(r1) * n_heads + h) * HD;
#pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = nt * 8u + (tig << 1u);
            *reinterpret_cast<float2*>(o1 + dc) = make_float2(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
        }
    }
#else
    (void)q_f32; (void)ctx_k_f16; (void)ctx_v_f16; (void)blk_k_f32; (void)blk_v_f32; (void)out_f32;
    (void)rows; (void)ctx_start_pos; (void)ctx_end_pos; (void)q_pos_start; (void)window;
    (void)n_heads; (void)n_kv_heads; (void)scale; (void)num_splits; (void)PartialO; (void)PartialML;
#endif
}
#endif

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

    float my_bv = -3.402823466e+38f;
    int32_t my_bi = -1;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (li[j] >= 0 && (lv[j] > my_bv || (lv[j] == my_bv && (my_bi < 0 || li[j] < my_bi)))) {
            my_bv = lv[j];
            my_bi = li[j];
        }
    }
    for (uint32_t r = 0u; r < k; ++r) {
        float bv = my_bv;
        int32_t bi = my_bi;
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
        if (win >= 0 && my_bi == win) {
            my_bv = -3.402823466e+38f;
            my_bi = -1;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (li[j] == win) {
                    lv[j] = -3.402823466e+38f;
                    li[j] = -1;
                } else if (li[j] >= 0 && (lv[j] > my_bv || (lv[j] == my_bv && (my_bi < 0 || li[j] < my_bi)))) {
                    my_bv = lv[j];
                    my_bi = li[j];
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
template <bool SPLIT_K = false>
__global__ void __launch_bounds__(256, 3)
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
    const uint32_t warp  = tid >> 5u;    // 0..7 -> 64 output rows per block (2x less L2 A traffic!)
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2u;   // 0..7
    const uint32_t t_in  = lane & 3u;    // 0..3
    const uint32_t sh    = t_in << 2u;   // 0, 4, 8, 12

    const uint32_t tile  = blockIdx.x * 8u + warp;
    const uint32_t n0    = tile * 8u;
    const uint32_t n_tiles_tot = (N + 7u) >> 3u;
    const bool t_ok      = (tile < n_tiles_tot);
    const uint32_t ng32  = K >> 5u;
    const std::size_t tb = static_cast<std::size_t>(t_ok ? tile : 0u) * ng32;

    const uint32_t n_ktiles = (K + 127u) >> 7u;
    const uint32_t k_begin = SPLIT_K ? (((blockIdx.y * n_ktiles) / gridDim.y) << 7u) : 0u;
    const uint32_t k_end_raw = SPLIT_K ? ((((blockIdx.y + 1u) * n_ktiles) / gridDim.y) << 7u) : K;
    const uint32_t k_end = (k_end_raw < K) ? k_end_raw : K;
    if (k_begin >= k_end) return;

    __shared__ __align__(16) half s_A[2][16][136];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    // 256 threads load 16x128 FP32 -> FP16 in 2 float4s/thread (2x faster s_A load!)
    const uint32_t m_ld = tid >> 4u;        // 0..15
    const uint32_t c_ld = (tid & 15u) * 8u; // 0, 8, ..., 120
    const uint32_t a_ld_row = lane & 15u;
    const uint32_t a_ld_col = (lane >> 4u) << 3u;

    auto load_a_tile = [&](uint32_t buf, uint32_t k_t) {
        const uint32_t k_rem = k_end - k_t;
        if (m_ld < M && c_ld < k_rem) {
            const float* ap = A + static_cast<std::size_t>(m_ld) * K + k_t + c_ld;
            const uint32_t avail = (k_rem - c_ld >= 8u) ? 8u : (k_rem - c_ld);
            if (avail == 8u) {
                const float4* a4 = reinterpret_cast<const float4*>(ap);
                __half2* dst_h2 = reinterpret_cast<__half2*>(&s_A[buf][m_ld][c_ld]);
                const float4 v0 = a4[0];
                const float4 v1 = a4[1];
                dst_h2[0] = __floats2half2_rn(v0.x, v0.y);
                dst_h2[1] = __floats2half2_rn(v0.z, v0.w);
                dst_h2[2] = __floats2half2_rn(v1.x, v1.y);
                dst_h2[3] = __floats2half2_rn(v1.z, v1.w);
            } else {
                for (uint32_t i = 0u; i < 8u; ++i) {
                    s_A[buf][m_ld][c_ld + i] = (i < avail) ? __float2half(ap[i]) : __float2half(0.0f);
                }
            }
        } else {
            const __half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            __half2* dst_h2 = reinterpret_cast<__half2*>(&s_A[buf][m_ld][c_ld]);
            dst_h2[0] = z2; dst_h2[1] = z2; dst_h2[2] = z2; dst_h2[3] = z2;
        }
    };

    load_a_tile(0u, k_begin);
    __syncthreads();
    uint32_t buf = 0u;

    for (uint32_t k_tile = k_begin; k_tile < k_end; k_tile += 128u) {
        const uint32_t k_rem = k_end - k_tile;
        const uint32_t ng_tile = (k_rem >= 128u) ? 4u : (k_rem >> 5u);
        const uint32_t g0 = k_tile >> 5u;

        // Issue ALL 4 coalesced 64-byte weight + scale loads BEFORE prefetching next s_A!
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

        if (k_tile + 128u < k_end) load_a_tile(buf ^ 1u, k_tile + 128u);

#pragma unroll
        for (uint32_t gt = 0u; gt < 4u; ++gt) {
            if (gt >= ng_tile) break;
            const __half2 sc_h2 = __half2half2(sc[gt]);
            {
                uint32_t a0, a1, a2, a3;
                df_ldmatrix_x4(a0, a1, a2, a3, &s_A[buf][a_ld_row][gt * 32u + a_ld_col]);
                const uint32_t b0 = nf2_decode_pair_h2(qw[gt].x >> sh, sc_h2);
                const uint32_t b1 = nf2_decode_pair_h2(qw[gt].x >> (sh + 16u), sc_h2);
                df_mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            {
                uint32_t a0, a1, a2, a3;
                df_ldmatrix_x4(a0, a1, a2, a3, &s_A[buf][a_ld_row][gt * 32u + 16u + a_ld_col]);
                const uint32_t b0 = nf2_decode_pair_h2(qw[gt].y >> sh, sc_h2);
                const uint32_t b1 = nf2_decode_pair_h2(qw[gt].y >> (sh + 16u), sc_h2);
                df_mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
        buf ^= 1u;
        __syncthreads();
    }

    const uint32_t c0 = n0 + t_in * 2u;
    const uint32_t c1 = c0 + 1u;
    if constexpr (SPLIT_K) {
        if (grp < M) {
            if (c0 < N) atomicAdd(&C[static_cast<std::size_t>(grp) * N + c0], d0 * alpha);
            if (c1 < N) atomicAdd(&C[static_cast<std::size_t>(grp) * N + c1], d1 * alpha);
        }
        if (grp + 8u < M) {
            if (c0 < N) atomicAdd(&C[static_cast<std::size_t>(grp + 8u) * N + c0], d2 * alpha);
            if (c1 < N) atomicAdd(&C[static_cast<std::size_t>(grp + 8u) * N + c1], d3 * alpha);
        }
    } else {
        if (grp < M) {
            if (c0 < N) C[static_cast<std::size_t>(grp) * N + c0] = d0 * alpha;
            if (c1 < N) C[static_cast<std::size_t>(grp) * N + c1] = d1 * alpha;
        }
        if (grp + 8u < M) {
            if (c0 < N) C[static_cast<std::size_t>(grp + 8u) * N + c0] = d2 * alpha;
            if (c1 < N) C[static_cast<std::size_t>(grp + 8u) * N + c1] = d3 * alpha;
        }
    }
#endif
}


// 7b2. Multi-token BM=64, BN=64, BK=128 Tensor Core (mma.m16n8k16) W2A16 GEMM for DFlash2 Context Prefill (M > 16).
//      Grid = ((N + 63)/64, (M + 63)/64), Block = 256 (8 warps x 8 output rows = 64 rows/block).
//      Reuses each decoded NF2_G32 weight tile across 4 M=16 tiles (4x less GDDR7 weight bandwidth & 0 serial loop!).
__global__ void __launch_bounds__(256, 2)
k_gemm_nf2g32_tc_m64(const float* __restrict__ A,
                     const uint2* __restrict__ Qs,
                     const half* __restrict__ Sc,
                     float* __restrict__ C,
                     uint32_t M,
                     uint32_t N,
                     uint32_t K,
                     float alpha) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;    // 0..7 -> 64 output rows per block
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2u;   // 0..7
    const uint32_t t_in  = lane & 3u;    // 0..3
    const uint32_t sh    = t_in << 2u;   // 0, 4, 8, 12

    const uint32_t tile  = blockIdx.x * 8u + warp;
    const uint32_t n0    = tile * 8u;
    const uint32_t m0    = blockIdx.y * 64u;
    const uint32_t m_rem = (m0 < M) ? min(64u, M - m0) : 0u;
    if (m_rem == 0u) return;

    const uint32_t n_tiles_tot = (N + 7u) >> 3u;
    const bool t_ok      = (tile < n_tiles_tot);
    const uint32_t ng32  = K >> 5u;
    const std::size_t tb = static_cast<std::size_t>(t_ok ? tile : 0u) * ng32;

    __shared__ __align__(16) half s_A[2][64][136];

    float d[4][4];
#pragma unroll
    for (uint32_t mt = 0u; mt < 4u; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint32_t m_ld_base = tid >> 4u;   // 0..15
    const uint32_t c_ld      = (tid & 15u) * 8u; // 0, 8, ..., 120
    const uint32_t a_ld_row  = lane & 15u;
    const uint32_t a_ld_col  = (lane >> 4u) << 3u;

    auto load_a_tile = [&](uint32_t buf, uint32_t k_t) {
        const uint32_t k_rem = K - k_t;
        const uint32_t avail = (c_ld < k_rem) ? min(8u, k_rem - c_ld) : 0u;
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t mr = m_ld_base + r * 16u;
            __half2* dst_h2 = reinterpret_cast<__half2*>(&s_A[buf][mr][c_ld]);
            if (mr < m_rem && avail == 8u) {
                const float* ap = A + static_cast<std::size_t>(m0 + mr) * K + k_t + c_ld;
                const float4 v0 = *reinterpret_cast<const float4*>(ap);
                const float4 v1 = *reinterpret_cast<const float4*>(ap + 4u);
                dst_h2[0] = __floats2half2_rn(v0.x, v0.y);
                dst_h2[1] = __floats2half2_rn(v0.z, v0.w);
                dst_h2[2] = __floats2half2_rn(v1.x, v1.y);
                dst_h2[3] = __floats2half2_rn(v1.z, v1.w);
            } else if (mr < m_rem && avail > 0u) {
                const float* ap = A + static_cast<std::size_t>(m0 + mr) * K + k_t + c_ld;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    s_A[buf][mr][c_ld + i] = (i < avail) ? __float2half(ap[i]) : __float2half(0.0f);
                }
            } else {
                const __half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                dst_h2[0] = z2; dst_h2[1] = z2; dst_h2[2] = z2; dst_h2[3] = z2;
            }
        }
    };

    load_a_tile(0u, 0u);
    __syncthreads();
    uint32_t buf = 0u;

    for (uint32_t k_tile = 0u; k_tile < K; k_tile += 128u) {
        const uint32_t k_rem = K - k_tile;
        const uint32_t ng_tile = (k_rem >= 128u) ? 4u : (k_rem >> 5u);
        const uint32_t g0 = k_tile >> 5u;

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

        if (k_tile + 128u < K) load_a_tile(buf ^ 1u, k_tile + 128u);

#pragma unroll
        for (uint32_t gt = 0u; gt < 4u; ++gt) {
            if (gt >= ng_tile) break;
            const __half2 sc_h2 = __half2half2(sc[gt]);
            {
                const uint32_t b0 = nf2_decode_pair_h2(qw[gt].x >> sh, sc_h2);
                const uint32_t b1 = nf2_decode_pair_h2(qw[gt].x >> (sh + 16u), sc_h2);
#pragma unroll
                for (uint32_t mt = 0u; mt < 4u; ++mt) {
                    uint32_t a0, a1, a2, a3;
                    df_ldmatrix_x4(a0, a1, a2, a3, &s_A[buf][mt * 16u + a_ld_row][gt * 32u + a_ld_col]);
                    df_mma_m16n8k16(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            {
                const uint32_t b0 = nf2_decode_pair_h2(qw[gt].y >> sh, sc_h2);
                const uint32_t b1 = nf2_decode_pair_h2(qw[gt].y >> (sh + 16u), sc_h2);
#pragma unroll
                for (uint32_t mt = 0u; mt < 4u; ++mt) {
                    uint32_t a0, a1, a2, a3;
                    df_ldmatrix_x4(a0, a1, a2, a3, &s_A[buf][mt * 16u + a_ld_row][gt * 32u + 16u + a_ld_col]);
                    df_mma_m16n8k16(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        buf ^= 1u;
        __syncthreads();
    }

    const uint32_t c0 = n0 + t_in * 2u;
    const uint32_t c1 = c0 + 1u;
#pragma unroll
    for (uint32_t mt = 0u; mt < 4u; ++mt) {
        const uint32_t r0 = mt * 16u + grp;
        const uint32_t r1 = r0 + 8u;
        if (r0 < m_rem) {
            if (c0 < N) C[static_cast<std::size_t>(m0 + r0) * N + c0] = d[mt][0] * alpha;
            if (c1 < N) C[static_cast<std::size_t>(m0 + r0) * N + c1] = d[mt][1] * alpha;
        }
        if (r1 < m_rem) {
            if (c0 < N) C[static_cast<std::size_t>(m0 + r1) * N + c0] = d[mt][2] * alpha;
            if (c1 < N) C[static_cast<std::size_t>(m0 + r1) * N + c1] = d[mt][3] * alpha;
        }
    }
#endif
}

// 7c. Fused Gate+Up+SiLU Tensor Core (mma.m16n8k16) W2A16 GEMM for DFlash2 NF2_G32 MLP!
//     Loads s_A[16][136] ONCE per 32 output rows, computes both gate and up in registers,
//     applies silu(gate) * up in registers, and writes ffn directly (0 gate/up DRAM traffic!).
__global__ void __launch_bounds__(256, 3)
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
    const uint32_t warp  = tid >> 5u;    // 0..7 -> 64 output rows per block (2x less L2 A traffic!)
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2u;
    const uint32_t t_in  = lane & 3u;
    const uint32_t sh    = t_in << 2u;

    const uint32_t tile  = blockIdx.x * 8u + warp;
    const uint32_t n0    = tile * 8u;
    const uint32_t n_tiles_tot = (N + 7u) >> 3u;
    const bool t_ok      = (tile < n_tiles_tot);
    const uint32_t ng32  = K >> 5u;
    const std::size_t tb = static_cast<std::size_t>(t_ok ? tile : 0u) * ng32;

    __shared__ __align__(16) half s_A[2][16][136];

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    const uint32_t m_ld = tid >> 4u;        // 0..15 (16 threads per row)
    const uint32_t c_ld = (tid & 15u) * 8u; // 0, 8, ..., 120 (2 float4s per thread!)
    const uint32_t a_ld_row = lane & 15u;
    const uint32_t a_ld_col = (lane >> 4u) << 3u;

    auto load_a_tile = [&](uint32_t buf, uint32_t k_t) {
        const uint32_t k_rem = K - k_t;
        if (m_ld < M && c_ld < k_rem) {
            const float* ap = A + static_cast<std::size_t>(m_ld) * K + k_t + c_ld;
            const uint32_t avail = (k_rem - c_ld >= 8u) ? 8u : (k_rem - c_ld);
            if (avail == 8u) {
                const float4* a4 = reinterpret_cast<const float4*>(ap);
                __half2* dst_h2 = reinterpret_cast<__half2*>(&s_A[buf][m_ld][c_ld]);
                const float4 v0 = a4[0];
                const float4 v1 = a4[1];
                dst_h2[0] = __floats2half2_rn(v0.x, v0.y);
                dst_h2[1] = __floats2half2_rn(v0.z, v0.w);
                dst_h2[2] = __floats2half2_rn(v1.x, v1.y);
                dst_h2[3] = __floats2half2_rn(v1.z, v1.w);
            } else {
                for (uint32_t i = 0u; i < 8u; ++i) {
                    s_A[buf][m_ld][c_ld + i] = (i < avail) ? __float2half(ap[i]) : __float2half(0.0f);
                }
            }
        } else {
            const __half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            __half2* dst_h2 = reinterpret_cast<__half2*>(&s_A[buf][m_ld][c_ld]);
            dst_h2[0] = z2; dst_h2[1] = z2; dst_h2[2] = z2; dst_h2[3] = z2;
        }
    };

    if (K > 0u) load_a_tile(0u, 0u);
    __syncthreads();
    uint32_t buf = 0u;

    for (uint32_t k_tile = 0u; k_tile < K; k_tile += 128u) {
        const uint32_t k_rem = K - k_tile;
        const uint32_t ng_tile = (k_rem >= 128u) ? 4u : (k_rem >> 5u);
        const uint32_t grp0 = k_tile >> 5u;

        // Issue ALL 8 weight loads (4 gate + 4 up) BEFORE prefetching next s_A!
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

        if (k_tile + 128u < K) load_a_tile(buf ^ 1u, k_tile + 128u);

#pragma unroll
        for (uint32_t gt = 0u; gt < 4u; ++gt) {
            if (gt >= ng_tile) break;
            const __half2 sgh2 = __half2half2(sg[gt]);
            const __half2 suh2 = __half2half2(su[gt]);
            {
                uint32_t a0, a1, a2, a3;
                df_ldmatrix_x4(a0, a1, a2, a3, &s_A[buf][a_ld_row][gt * 32u + a_ld_col]);
                const uint32_t bg0 = nf2_decode_pair_h2(qg[gt].x >> sh, sgh2);
                const uint32_t bg1 = nf2_decode_pair_h2(qg[gt].x >> (sh + 16u), sgh2);
                df_mma_m16n8k16(g0, g1, g2, g3, a0, a1, a2, a3, bg0, bg1);
                const uint32_t bu0 = nf2_decode_pair_h2(qu[gt].x >> sh, suh2);
                const uint32_t bu1 = nf2_decode_pair_h2(qu[gt].x >> (sh + 16u), suh2);
                df_mma_m16n8k16(u0, u1, u2, u3, a0, a1, a2, a3, bu0, bu1);
            }
            {
                uint32_t a0, a1, a2, a3;
                df_ldmatrix_x4(a0, a1, a2, a3, &s_A[buf][a_ld_row][gt * 32u + 16u + a_ld_col]);
                const uint32_t bg0 = nf2_decode_pair_h2(qg[gt].y >> sh, sgh2);
                const uint32_t bg1 = nf2_decode_pair_h2(qg[gt].y >> (sh + 16u), sgh2);
                df_mma_m16n8k16(g0, g1, g2, g3, a0, a1, a2, a3, bg0, bg1);
                const uint32_t bu0 = nf2_decode_pair_h2(qu[gt].y >> sh, suh2);
                const uint32_t bu1 = nf2_decode_pair_h2(qu[gt].y >> (sh + 16u), suh2);
                df_mma_m16n8k16(u0, u1, u2, u3, a0, a1, a2, a3, bu0, bu1);
            }
        }
        buf ^= 1u;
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


// 5c. Portable Split-K Wave32 DFlash2 F16 Attention for long contexts (RDNA3 / HIP / CUDA fallback).
//     Grid: (n_heads, rows * num_splits), Block: 128 (4 warps).
//     Writes unnormalized partial O and (m, l) compatible with k_attention_reduce(..., kv_dtype=0).
template <uint32_t HD>
__global__ void k_dflash_attn_f16_splitk(const float* __restrict__ q_f32,
                                         const half* __restrict__ ctx_k_f16,
                                         const half* __restrict__ ctx_v_f16,
                                         const float* __restrict__ blk_k_f32,
                                         const float* __restrict__ blk_v_f32,
                                         float* __restrict__ partial_o,
                                         float* __restrict__ partial_ml,
                                         uint32_t rows,
                                         uint32_t ctx_start_pos,
                                         uint32_t ctx_end_pos,
                                         uint32_t q_pos_start,
                                         uint32_t window,
                                         uint32_t n_heads,
                                         uint32_t n_kv_heads,
                                         float scale,
                                         uint32_t num_splits) {
    const uint32_t h  = blockIdx.x;
    const uint32_t qi = blockIdx.y / num_splits;
    const uint32_t sp = blockIdx.y - qi * num_splits;
    if (h >= n_heads || qi >= rows || sp >= num_splits) return;

    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t kvh = h / gqa;
    const uint32_t kv_dim = n_kv_heads * HD;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    constexpr uint32_t kEpl = HD >> 5u;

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

    const uint32_t q_pos  = q_pos_start + qi;
    const uint32_t win_lo = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    const uint32_t p_lo   = (win_lo > ctx_start_pos) ? win_lo : ctx_start_pos;
    const uint32_t n_ctx  = (ctx_end_pos > p_lo) ? (ctx_end_pos - p_lo) : 0u;

    const uint32_t total_kv = n_ctx + rows;
    const uint32_t chunk    = (total_kv + num_splits - 1u) / num_splits;
    const uint32_t kv_beg   = sp * chunk;
    const uint32_t kv_end   = (kv_beg + chunk < total_kv) ? (kv_beg + chunk) : total_kv;

    for (uint32_t idx = kv_beg + warp; idx < kv_end; idx += 4u) {
        float dot = 0.0f;
        if (idx < n_ctx) {
            const uint32_t p = p_lo + idx;
            const uint32_t slot = (window > 0u) ? (p % window) : p;
            const std::size_t kv_off = static_cast<std::size_t>(slot) * kv_dim + static_cast<std::size_t>(kvh) * HD;
            const half* kp = ctx_k_f16 + kv_off;
            const half* vp = ctx_v_f16 + kv_off;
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
        } else {
            const uint32_t j = idx - n_ctx;
            const std::size_t kv_off = static_cast<std::size_t>(j) * kv_dim + static_cast<std::size_t>(kvh) * HD;
            const float* kp = blk_k_f32 + kv_off;
            const float* vp = blk_v_f32 + kv_off;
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
    }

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

    const uint32_t slot = (qi * n_heads + h) * num_splits + sp;
    const float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    const float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - m_all) : 0.0f;
    const float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - m_all) : 0.0f;
    const float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - m_all) : 0.0f;
    const float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - m_all) : 0.0f;
    const float l_all = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    if (tid == 0u) {
        partial_ml[slot * 2u + 0u] = (l_all > 0.0f) ? m_all : -3.402823466e+38f;
        partial_ml[slot * 2u + 1u] = l_all;
    }
    float* po = partial_o + static_cast<std::size_t>(slot) * HD;
    for (uint32_t d = tid; d < HD; d += 128u) {
        po[d] = s_o[0][d] * w0 + s_o[1][d] * w1 + s_o[2][d] * w2 + s_o[3][d] * w3;
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// 7d. RDNA3/RDNA4 Packed FP16x2 (v_dot2_f32_f16 & v_wmma_f32_16x16x16_f16) W2A16 Kernels for Muse Glimmer 1.5 NF2_G32!
using df_v2hf = __fp16 __attribute__((ext_vector_type(2)));

// 16-entry packed FP16x2 LUT for 2-weight NF2_G32 nibbles (00:+0.4528 0x373F, 01:+1.5107 0x3E0B, 10:-0.4528 0xB73F, 11:-1.5107 0xBE0B)
// Zero quarter-rate integer multiplies: 1 full-rate ds_read_b32 from 64B LDS LUT per 2 weights!
__device__ __forceinline__ uint32_t df_nf2_lut_val(uint32_t nib) {
    const uint32_t h0 = ((nib & 1u) ? 0x3E0Bu : 0x373Fu) | ((nib & 2u) ? 0x8000u : 0u);
    const uint32_t h1 = ((nib & 4u) ? 0x3E0Bu : 0x373Fu) | ((nib & 8u) ? 0x8000u : 0u);
    return h0 | (h1 << 16u);
}

__device__ __forceinline__ df_v2hf df_u32_to_v2hf(uint32_t u) {
    union { uint32_t i; df_v2hf f; } pk{u};
    return pk.f;
}

__device__ __forceinline__ uint32_t df_v2hf_to_u32(df_v2hf f) {
    union { uint32_t i; df_v2hf v; } pk;
    pk.v = f;
    return pk.i;
}

// 8-row-per-warp (1 full NF2 tile/warp) 100%-coalesced M == 1 RDNA3 NF2_G32 GEMV!
// Lanes 0..7, 8..15, 16..23, 24..31 each read one complete 64-byte Qs cache line (8 rows) & 16-byte Sc sector
// across 4 consecutive K-groups while broadcasting A via L0 cache (8x A reuse, 100% cache-line efficiency!).
__global__ void __launch_bounds__(128)
k_gemm_nf2g32_rdna3_m1_t8(const float* __restrict__ A,
                          const uint2* __restrict__ Qs,
                          const half* __restrict__ Sc,
                          float* __restrict__ C,
                          uint32_t N,
                          uint32_t K,
                          float alpha) {
#if SI_DF_RDNA3
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;       // 0..3 -> 4 tiles (32 rows) per block
    const uint32_t lane  = tid & 31u;
    const uint32_t g_sub = lane >> 3u;      // 0..3 -> 4 groups/iter
    const uint32_t rloc  = lane & 7u;       // 0..7 -> 8 consecutive rows in tile!
    const uint32_t tile  = blockIdx.x * 4u + warp;
    const uint32_t row   = tile * 8u + rloc;
    const bool r_ok      = (row < N);

    __shared__ uint32_t s_lut[16];
    if (tid < 16u) s_lut[tid] = df_nf2_lut_val(tid);
    __syncthreads();

    const uint32_t ng32 = K >> 5u;
    const std::size_t tile_base = static_cast<std::size_t>(tile) * ng32;
    const float4* A4 = reinterpret_cast<const float4*>(A);

    float acc = 0.0f;
    if (r_ok) {
        for (uint32_t g = g_sub; g < ng32; g += 4u) {
            const float4* ag = A4 + (g << 3u);
            const std::size_t idx = (tile_base + g) * 8u + rloc;
            const uint2 qw = Qs[idx];
            const float sc = __half2float(Sc[idx]);
            float d = 0.0f;
            uint32_t lo = qw.x;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float4 v = ag[i];
                d = __builtin_amdgcn_fdot2(df_u32_to_v2hf(s_lut[lo & 0xFu]), __builtin_amdgcn_cvt_pkrtz(v.x, v.y), d, false);
                lo >>= 4u;
                d = __builtin_amdgcn_fdot2(df_u32_to_v2hf(s_lut[lo & 0xFu]), __builtin_amdgcn_cvt_pkrtz(v.z, v.w), d, false);
                lo >>= 4u;
            }
            uint32_t hi = qw.y;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float4 v = ag[4u + i];
                d = __builtin_amdgcn_fdot2(df_u32_to_v2hf(s_lut[hi & 0xFu]), __builtin_amdgcn_cvt_pkrtz(v.x, v.y), d, false);
                hi >>= 4u;
                d = __builtin_amdgcn_fdot2(df_u32_to_v2hf(s_lut[hi & 0xFu]), __builtin_amdgcn_cvt_pkrtz(v.z, v.w), d, false);
                hi >>= 4u;
            }
            acc = fmaf(sc, d, acc);
        }
    }

    // Reduce across the 4 g_sub lanes (stride 16 and 8) preserving rloc 0..7!
    acc += __shfl_xor(acc, 16, 32);
    acc += __shfl_xor(acc, 8, 32);
    if (g_sub == 0u && r_ok) {
        C[row] = acc * alpha;
    }
#else
    (void)A; (void)Qs; (void)Sc; (void)C; (void)N; (void)K; (void)alpha;
#endif
}

// 128-row/block (2 N-tiles/warp), K=64 (2 groups/step -> half barriers!), multi-blockIdx.y M-tiled RDNA3 WMMA GEMM!
__global__ void __launch_bounds__(128, 4)
k_gemm_nf2g32_rdna3_wmma_m16(const float* __restrict__ A,
                             const uint2* __restrict__ Qs,
                             const half* __restrict__ Sc,
                             float* __restrict__ C,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K,
                             float alpha) {
#if SI_DF_RDNA3
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;    // 0..3
    const uint32_t lane   = tid & 31u;
    const uint32_t r16    = lane & 15u;
    const uint32_t half_w = lane >> 4u;

    const uint32_t m_base = blockIdx.y * 16u;
    if (m_base >= M) return;
    const uint32_t m_cnt  = (M - m_base < 16u) ? (M - m_base) : 16u;

    const uint32_t n0    = blockIdx.x * 128u + warp * 32u;
    const uint32_t row0  = n0 + r16;
    const uint32_t row1  = n0 + 16u + r16;
    const bool r0_ok     = (row0 < N);
    const bool r1_ok     = (row1 < N);
    const uint32_t ng32  = K >> 5u;
    const std::size_t tb0 = static_cast<std::size_t>(r0_ok ? (row0 >> 3u) : 0u) * ng32;
    const std::size_t tb1 = static_cast<std::size_t>(r1_ok ? (row1 >> 3u) : 0u) * ng32;
    const uint32_t rl0   = row0 & 7u;
    const uint32_t rl1   = row1 & 7u;

    __shared__ alignas(16) __fp16 s_A[16][68];
    __shared__ uint32_t s_lut[16];
    if (tid < 16u) s_lut[tid] = df_nf2_lut_val(tid);
    v8f acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t m_ld = tid >> 3u;         // 0..15
    const uint32_t c_ld = (tid & 7u) * 8u;   // 0, 8, ..., 56

    auto decode_w16 = [&](uint32_t w32, df_v2hf sc2) -> v16hf {
        union { uint32_t u[8]; v16hf f; } dst;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            dst.u[i] = df_v2hf_to_u32(df_u32_to_v2hf(s_lut[w32 & 0xFu]) * sc2);
            w32 >>= 4u;
        }
        return dst.f;
    };
    auto ld_a16 = [](const __fp16* p) -> v16hf {
        union { uint2 v[4]; v16hf f; } u;
        const auto* p2 = reinterpret_cast<const uint2*>(p);
        u.v[0] = p2[0]; u.v[1] = p2[1]; u.v[2] = p2[2]; u.v[3] = p2[3];
        return u.f;
    };

    for (uint32_t g0 = 0u; g0 < ng32; g0 += 2u) {
        const uint32_t k0 = g0 << 5u;
        const bool has_g1 = (g0 + 1u < ng32);
        if (m_ld < m_cnt && (c_ld < 32u || has_g1)) {
            const float4* ap = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m_base + m_ld) * K + k0 + c_ld);
            const float4 v0 = ap[0], v1 = ap[1];
            uint32_t* dst = reinterpret_cast<uint32_t*>(&s_A[m_ld][c_ld]);
            union { df_v2hf h; uint32_t u; } p0, p1, p2, p3;
            p0.h = __builtin_amdgcn_cvt_pkrtz(v0.x, v0.y);
            p1.h = __builtin_amdgcn_cvt_pkrtz(v0.z, v0.w);
            p2.h = __builtin_amdgcn_cvt_pkrtz(v1.x, v1.y);
            p3.h = __builtin_amdgcn_cvt_pkrtz(v1.z, v1.w);
            dst[0] = p0.u; dst[1] = p1.u; dst[2] = p2.u; dst[3] = p3.u;
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&s_A[m_ld][c_ld]);
            dst[0] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t gi = 0u; gi < 2u; ++gi) {
            const uint32_t g = g0 + gi;
            if (g >= ng32) break;
            const uint32_t soff = gi << 5u;
            const v16hf a_lo = ld_a16(&s_A[r16][soff + 0u]);
            const v16hf a_hi = ld_a16(&s_A[r16][soff + 16u]);
            if (r0_ok) {
                const std::size_t idx0 = (tb0 + g) * 8u + rl0;
                const uint2 qw0 = Qs[idx0];
                const __fp16 s0 = static_cast<__fp16>(__half2float(Sc[idx0]));
                const df_v2hf sc0 = {s0, s0};
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, decode_w16(qw0.x, sc0), acc0);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, decode_w16(qw0.y, sc0), acc0);
            }
            if (r1_ok) {
                const std::size_t idx1 = (tb1 + g) * 8u + rl1;
                const uint2 qw1 = Qs[idx1];
                const __fp16 s1 = static_cast<__fp16>(__half2float(Sc[idx1]));
                const df_v2hf sc1 = {s1, s1};
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, decode_w16(qw1.x, sc1), acc1);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, decode_w16(qw1.y, sc1), acc1);
            }
        }
        __syncthreads();
    }

    if (r0_ok) {
        #pragma unroll
        for (uint32_t ei = 0u; ei < 8u; ++ei) {
            const uint32_t m = 2u * ei + half_w;
            if (m < m_cnt) C[static_cast<std::size_t>(m_base + m) * N + row0] = acc0[ei] * alpha;
        }
    }
    if (r1_ok) {
        #pragma unroll
        for (uint32_t ei = 0u; ei < 8u; ++ei) {
            const uint32_t m = 2u * ei + half_w;
            if (m < m_cnt) C[static_cast<std::size_t>(m_base + m) * N + row1] = acc1[ei] * alpha;
        }
    }
#else
    (void)A; (void)Qs; (void)Sc; (void)C; (void)M; (void)N; (void)K; (void)alpha;
#endif
}

// 128-row/block (2 N-tiles/warp -> 4x A reuse across gate0/up0/gate1/up1!), K=64 (half barriers!) Fused Gate+Up+SiLU!
__global__ void __launch_bounds__(128, 4)
k_fused_gate_up_silu_nf2g32_rdna3_wmma_m16(const float* __restrict__ A,
                                           const uint2* __restrict__ Qs_g,
                                           const half* __restrict__ Sc_g,
                                           const uint2* __restrict__ Qs_u,
                                           const half* __restrict__ Sc_u,
                                           float* __restrict__ C_act,
                                           uint32_t M,
                                           uint32_t N,
                                           uint32_t K) {
#if SI_DF_RDNA3
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t r16    = lane & 15u;
    const uint32_t half_w = lane >> 4u;

    const uint32_t n0    = blockIdx.x * 128u + warp * 32u;
    const uint32_t row0  = n0 + r16;
    const uint32_t row1  = n0 + 16u + r16;
    const bool r0_ok     = (row0 < N);
    const bool r1_ok     = (row1 < N);
    const uint32_t ng32  = K >> 5u;
    const std::size_t tb0 = static_cast<std::size_t>(r0_ok ? (row0 >> 3u) : 0u) * ng32;
    const std::size_t tb1 = static_cast<std::size_t>(r1_ok ? (row1 >> 3u) : 0u) * ng32;
    const uint32_t rl0   = row0 & 7u;
    const uint32_t rl1   = row1 & 7u;

    __shared__ alignas(16) __fp16 s_A[16][68];
    __shared__ uint32_t s_lut[16];
    if (tid < 16u) s_lut[tid] = df_nf2_lut_val(tid);
    v8f g0_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f u0_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f g1_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f u1_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t m_ld = tid >> 3u;
    const uint32_t c_ld = (tid & 7u) * 8u;

    auto decode_w16 = [&](uint32_t w32, df_v2hf sc2) -> v16hf {
        union { uint32_t u[8]; v16hf f; } dst;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            dst.u[i] = df_v2hf_to_u32(df_u32_to_v2hf(s_lut[w32 & 0xFu]) * sc2);
            w32 >>= 4u;
        }
        return dst.f;
    };
    auto ld_a16 = [](const __fp16* p) -> v16hf {
        union { uint2 v[4]; v16hf f; } u;
        const auto* p2 = reinterpret_cast<const uint2*>(p);
        u.v[0] = p2[0]; u.v[1] = p2[1]; u.v[2] = p2[2]; u.v[3] = p2[3];
        return u.f;
    };

    for (uint32_t g0 = 0u; g0 < ng32; g0 += 2u) {
        const uint32_t k0 = g0 << 5u;
        const bool has_g1 = (g0 + 1u < ng32);
        if (m_ld < M && (c_ld < 32u || has_g1)) {
            const float4* ap = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m_ld) * K + k0 + c_ld);
            const float4 v0 = ap[0], v1 = ap[1];
            uint32_t* dst = reinterpret_cast<uint32_t*>(&s_A[m_ld][c_ld]);
            union { df_v2hf h; uint32_t u; } p0, p1, p2, p3;
            p0.h = __builtin_amdgcn_cvt_pkrtz(v0.x, v0.y);
            p1.h = __builtin_amdgcn_cvt_pkrtz(v0.z, v0.w);
            p2.h = __builtin_amdgcn_cvt_pkrtz(v1.x, v1.y);
            p3.h = __builtin_amdgcn_cvt_pkrtz(v1.z, v1.w);
            dst[0] = p0.u; dst[1] = p1.u; dst[2] = p2.u; dst[3] = p3.u;
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&s_A[m_ld][c_ld]);
            dst[0] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t gi = 0u; gi < 2u; ++gi) {
            const uint32_t g = g0 + gi;
            if (g >= ng32) break;
            const uint32_t soff = gi << 5u;
            const v16hf a_lo = ld_a16(&s_A[r16][soff + 0u]);
            const v16hf a_hi = ld_a16(&s_A[r16][soff + 16u]);
            if (r0_ok) {
                const std::size_t idx0 = (tb0 + g) * 8u + rl0;
                const uint2 qg0 = Qs_g[idx0], qu0 = Qs_u[idx0];
                const __fp16 sg0 = static_cast<__fp16>(__half2float(Sc_g[idx0]));
                const __fp16 su0 = static_cast<__fp16>(__half2float(Sc_u[idx0]));
                const df_v2hf scg0 = {sg0, sg0}, scu0 = {su0, su0};
                g0_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, decode_w16(qg0.x, scg0), g0_acc);
                u0_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, decode_w16(qu0.x, scu0), u0_acc);
                g0_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, decode_w16(qg0.y, scg0), g0_acc);
                u0_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, decode_w16(qu0.y, scu0), u0_acc);
            }
            if (r1_ok) {
                const std::size_t idx1 = (tb1 + g) * 8u + rl1;
                const uint2 qg1 = Qs_g[idx1], qu1 = Qs_u[idx1];
                const __fp16 sg1 = static_cast<__fp16>(__half2float(Sc_g[idx1]));
                const __fp16 su1 = static_cast<__fp16>(__half2float(Sc_u[idx1]));
                const df_v2hf scg1 = {sg1, sg1}, scu1 = {su1, su1};
                g1_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, decode_w16(qg1.x, scg1), g1_acc);
                u1_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, decode_w16(qu1.x, scu1), u1_acc);
                g1_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, decode_w16(qg1.y, scg1), g1_acc);
                u1_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, decode_w16(qu1.y, scu1), u1_acc);
            }
        }
        __syncthreads();
    }

    if (r0_ok) {
        #pragma unroll
        for (uint32_t ei = 0u; ei < 8u; ++ei) {
            const uint32_t m = 2u * ei + half_w;
            if (m < M) {
                const float gv = g0_acc[ei];
                C_act[static_cast<std::size_t>(m) * N + row0] = (gv / (1.0f + __expf(-gv))) * u0_acc[ei];
            }
        }
    }
    if (r1_ok) {
        #pragma unroll
        for (uint32_t ei = 0u; ei < 8u; ++ei) {
            const uint32_t m = 2u * ei + half_w;
            if (m < M) {
                const float gv = g1_acc[ei];
                C_act[static_cast<std::size_t>(m) * N + row1] = (gv / (1.0f + __expf(-gv))) * u1_acc[ei];
            }
        }
    }
#else
    (void)A; (void)Qs_g; (void)Sc_g; (void)Qs_u; (void)Sc_u; (void)C_act; (void)M; (void)N; (void)K;
#endif
}
#endif

} // namespace si::gpu
