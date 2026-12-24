// Portable CUDA + HIP Attention (F32/F16/I8/I4R FWHT-rotated KV cache),
// Split-K FlashDecoding (long-context decode scaling across all SMs/CUs),
// and Fused QK-Norm + RoPE (adapted from Smooth-Radiance r3d_kv_i4r.h & r3d_qk_norm_rope.hip).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "smoothinfer/tensor.h"

namespace si::gpu {

__device__ __forceinline__ bool kv_i4r_sign_bit(uint32_t d) {
    static constexpr uint32_t kSigns[16] = {
        0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
        0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu,
        0x9d1c3a5bu, 0x2f48e163u, 0xc7a904d2u, 0x518b6e0fu,
        0xe432d987u, 0x7b6510acu, 0x0c9fa374u, 0xd8534be1u,
    };
    return ((kSigns[(d >> 5u) & 15u] >> (d & 31u)) & 1u) != 0u;
}

__device__ __forceinline__ bool kv_is_pow2(uint32_t n) {
    return n >= 2u && (n & (n - 1u)) == 0u;
}

__device__ __forceinline__ void kv_fwht_shared(float* s_vec, uint32_t tid, uint32_t n) {
    for (uint32_t stride = 1u; stride < n; stride <<= 1u) {
        __syncthreads();
        const uint32_t pairs = n >> 1u;
        for (uint32_t p = tid; p < pairs; p += 64u) {
            const uint32_t block = p / stride;
            const uint32_t j = p % stride;
            const uint32_t i0 = block * (stride << 1u) + j;
            const uint32_t i1 = i0 + stride;
            const float a = s_vec[i0];
            const float b = s_vec[i1];
            s_vec[i0] = a + b;
            s_vec[i1] = a - b;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ float kv_f16_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0x1Fu) {
        bits = s | 0x7F800000u | (m << 13);
    } else if (e != 0u) {
        bits = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0u) {
        bits = s;
    } else {
        e = 113u;
        while (!(m & 0x400u)) { m <<= 1; --e; }
        bits = s | (e << 23) | ((m & 0x3FFu) << 13);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t kv_head_words_dev(uint32_t dt, uint32_t hd) {
    if (dt == 0u) return hd;
    if (dt == 1u) return hd >> 1u;
    if (dt == 2u) return 1u + ((hd + 3u) >> 2u);
    return 1u + ((((hd + 1u) >> 1u) + 3u) >> 2u);
}

__device__ __forceinline__ float kv_load_elem(const uint32_t* buf, uint32_t base_w, uint32_t d,
                                              uint32_t kv_dtype, float sc) {
    if (kv_dtype == 0u) return __uint_as_float(buf[base_w + d]);
    if (kv_dtype == 1u) {
        const uint32_t pk = buf[base_w + (d >> 1u)];
        const uint16_t h = static_cast<uint16_t>(((d & 1u) == 0u) ? (pk & 0xFFFFu) : (pk >> 16u));
        return kv_f16_to_f32(h);
    }
    if (kv_dtype == 2u) {
        const uint32_t w = buf[base_w + 1u + (d >> 2u)];
        const int8_t q = static_cast<int8_t>((w >> ((d & 3u) * 8u)) & 0xFFu);
        return static_cast<float>(q) * sc;
    }
    const uint32_t w = buf[base_w + 1u + (d >> 3u)];
    const uint32_t nib = (w >> ((d & 7u) * 4u)) & 0x0Fu;
    return (static_cast<float>(nib) - 7.5f) * sc;
}

// 1. Standard / Quantized-KV Attention (F32/F16/I8/I4R)
__global__ void k_attention_quant(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                                  const uint32_t* __restrict__ V, float* __restrict__ O,
                                  uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                                  uint32_t n_kv_heads, uint32_t head_dim, uint32_t pos_offset,
                                  float scale, uint32_t causal, uint32_t sliding_window,
                                  float logit_softcap, uint32_t kv_dtype) {
    const uint32_t work = blockIdx.x;
    if (work >= seq_q * n_heads) return;

    __shared__ float s_dot[64];
    __shared__ float s_vec[512];

    const uint32_t tid = threadIdx.x;
    const uint32_t tq = work / n_heads;
    const uint32_t h = work % n_heads;
    const uint32_t kv_h = h / (n_heads / n_kv_heads);
    const uint32_t q_base = (tq * n_heads + h) * head_dim;
    const uint32_t max_kv = causal ? min(seq_kv, pos_offset + tq + 1u) : seq_kv;
    const uint32_t min_kv = (sliding_window > 0u && max_kv > sliding_window) ? (max_kv - sliding_window) : 0u;

    float q_reg[8];
    float o_acc[8];
    if (kv_dtype == 3u && kv_is_pow2(head_dim)) {
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) {
                const float qv = Q[q_base + d];
                s_vec[d] = kv_i4r_sign_bit(d) ? -qv : qv;
            }
        }
        kv_fwht_shared(s_vec, tid, head_dim);
        const float inv_sq = rsqrtf(static_cast<float>(head_dim));
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            q_reg[s] = (d < head_dim) ? (s_vec[d] * inv_sq) : 0.0f;
            o_acc[s] = 0.0f;
        }
    } else {
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            q_reg[s] = (d < head_dim) ? Q[q_base + d] : 0.0f;
            o_acc[s] = 0.0f;
        }
    }

    const uint32_t h_words = kv_head_words_dev(kv_dtype, head_dim);
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;

    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        const uint32_t kv_base_w = (tk * n_kv_heads + kv_h) * h_words;
        const float k_sc = (kv_dtype >= 2u) ? __uint_as_float(K[kv_base_w]) : 1.0f;
        float partial = 0.0f;
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) partial = fmaf(q_reg[s], kv_load_elem(K, kv_base_w, d, kv_dtype, k_sc), partial);
        }
        s_dot[tid] = partial;
        __syncthreads();
        for (uint32_t st = 32u; st > 0; st >>= 1) {
            if (tid < st) s_dot[tid] += s_dot[tid + st];
            __syncthreads();
        }
        float score = s_dot[0] * scale;
        if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
        const float m_new = fmaxf(m_run, score);
        const float alpha = expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        const float v_sc = (kv_dtype >= 2u) ? __uint_as_float(V[kv_base_w]) : 1.0f;
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) o_acc[s] = fmaf(o_acc[s], alpha, p * kv_load_elem(V, kv_base_w, d, kv_dtype, v_sc));
        }
        m_run = m_new;
        __syncthreads();
    }

    const float inv_l = l_run > 0.0f ? (1.0f / l_run) : 0.0f;
    if (kv_dtype == 3u && kv_is_pow2(head_dim)) {
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) s_vec[d] = o_acc[s] * inv_l;
        }
        kv_fwht_shared(s_vec, tid, head_dim);
        const float inv_sq = rsqrtf(static_cast<float>(head_dim));
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) {
                const float ov = s_vec[d] * inv_sq;
                O[q_base + d] = kv_i4r_sign_bit(d) ? -ov : ov;
            }
        }
    } else {
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) O[q_base + d] = o_acc[s] * inv_l;
        }
    }
}

// 2. Split-K FlashDecoding Stage 1 (seq_q == 1): grid = (n_heads, num_splits)
__global__ void k_attention_splitk(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                                   const uint32_t* __restrict__ V, float* __restrict__ PartialO,
                                   float* __restrict__ PartialML,
                                   uint32_t min_kv, uint32_t max_kv, uint32_t n_heads,
                                   uint32_t n_kv_heads, uint32_t head_dim, uint32_t num_splits,
                                   float scale, float logit_softcap, uint32_t kv_dtype) {
    const uint32_t h  = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    if (h >= n_heads || sp >= num_splits) return;

    __shared__ float s_dot[64];
    __shared__ float s_vec[512];

    const uint32_t tid = threadIdx.x;
    const uint32_t kv_h = h / (n_heads / n_kv_heads);
    const uint32_t q_base = h * head_dim;

    const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
    const uint32_t chunk = (span + num_splits - 1u) / num_splits;
    const uint32_t k_start = min_kv + sp * chunk;
    const uint32_t k_end = min(max_kv, k_start + chunk);

    float q_reg[8];
    float o_acc[8];
    if (kv_dtype == 3u && kv_is_pow2(head_dim)) {
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) {
                const float qv = Q[q_base + d];
                s_vec[d] = kv_i4r_sign_bit(d) ? -qv : qv;
            }
        }
        kv_fwht_shared(s_vec, tid, head_dim);
        const float inv_sq = rsqrtf(static_cast<float>(head_dim));
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            q_reg[s] = (d < head_dim) ? (s_vec[d] * inv_sq) : 0.0f;
            o_acc[s] = 0.0f;
        }
    } else {
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            q_reg[s] = (d < head_dim) ? Q[q_base + d] : 0.0f;
            o_acc[s] = 0.0f;
        }
    }

    const uint32_t h_words = kv_head_words_dev(kv_dtype, head_dim);
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;

    for (uint32_t tk = k_start; tk < k_end; ++tk) {
        const uint32_t kv_base_w = (tk * n_kv_heads + kv_h) * h_words;
        const float k_sc = (kv_dtype >= 2u) ? __uint_as_float(K[kv_base_w]) : 1.0f;
        float partial = 0.0f;
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) partial = fmaf(q_reg[s], kv_load_elem(K, kv_base_w, d, kv_dtype, k_sc), partial);
        }
        s_dot[tid] = partial;
        __syncthreads();
        for (uint32_t st = 32u; st > 0; st >>= 1) {
            if (tid < st) s_dot[tid] += s_dot[tid + st];
            __syncthreads();
        }
        float score = s_dot[0] * scale;
        if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
        const float m_new = fmaxf(m_run, score);
        const float alpha = expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        const float v_sc = (kv_dtype >= 2u) ? __uint_as_float(V[kv_base_w]) : 1.0f;
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) o_acc[s] = fmaf(o_acc[s], alpha, p * kv_load_elem(V, kv_base_w, d, kv_dtype, v_sc));
        }
        m_run = m_new;
        __syncthreads();
    }

    const uint32_t slot = h * num_splits + sp;
    if (tid == 0) {
        PartialML[slot * 2u + 0u] = m_run;
        PartialML[slot * 2u + 1u] = l_run;
    }
    const uint32_t po_base = slot * head_dim;
    #pragma unroll
    for (uint32_t s = 0; s < 8u; ++s) {
        const uint32_t d = tid + s * 64u;
        if (d < head_dim) PartialO[po_base + d] = o_acc[s];
    }
}

// 3. Split-K FlashDecoding Stage 2: grid = (n_heads)
__global__ void k_attention_reduce(const float* __restrict__ PartialO,
                                   const float* __restrict__ PartialML,
                                   float* __restrict__ O,
                                   uint32_t n_heads, uint32_t head_dim,
                                   uint32_t num_splits, uint32_t kv_dtype) {
    const uint32_t h = blockIdx.x;
    if (h >= n_heads) return;
    __shared__ float s_vec[512];
    const uint32_t tid = threadIdx.x;

    float m_global = -3.402823466e+38f;
    for (uint32_t sp = 0; sp < num_splits; ++sp) {
        const uint32_t slot = h * num_splits + sp;
        if (PartialML[slot * 2u + 1u] > 0.0f) {
            m_global = fmaxf(m_global, PartialML[slot * 2u + 0u]);
        }
    }

    float l_global = 0.0f;
    float o_acc[8];
    #pragma unroll
    for (uint32_t s = 0; s < 8u; ++s) o_acc[s] = 0.0f;

    for (uint32_t sp = 0; sp < num_splits; ++sp) {
        const uint32_t slot = h * num_splits + sp;
        const float ms = PartialML[slot * 2u + 0u];
        const float ls = PartialML[slot * 2u + 1u];
        if (ls > 0.0f) {
            const float scale_s = expf(ms - m_global);
            l_global += ls * scale_s;
            const uint32_t po_base = slot * head_dim;
            #pragma unroll
            for (uint32_t s = 0; s < 8u; ++s) {
                const uint32_t d = tid + s * 64u;
                if (d < head_dim) o_acc[s] = fmaf(PartialO[po_base + d], scale_s, o_acc[s]);
            }
        }
    }

    const float inv_l = l_global > 0.0f ? (1.0f / l_global) : 0.0f;
    const uint32_t o_base = h * head_dim;
    if (kv_dtype == 3u && kv_is_pow2(head_dim)) {
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) s_vec[d] = o_acc[s] * inv_l;
        }
        kv_fwht_shared(s_vec, tid, head_dim);
        const float inv_sq = rsqrtf(static_cast<float>(head_dim));
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) {
                const float ov = s_vec[d] * inv_sq;
                O[o_base + d] = kv_i4r_sign_bit(d) ? -ov : ov;
            }
        }
    } else {
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) O[o_base + d] = o_acc[s] * inv_l;
        }
    }
}

// 4. Fused in-place optional Q/K RMSNorm + RoPE: grid = (tokens, n_q_heads + n_kv_heads)
__global__ void k_qk_norm_rope(float* __restrict__ Q, float* __restrict__ K,
                               const float* __restrict__ QW, const float* __restrict__ KW,
                               uint32_t tokens, uint32_t n_q_heads, uint32_t n_kv_heads,
                               uint32_t head_dim, uint32_t pos_offset,
                               float theta, float eps, uint32_t flags) {
    const uint32_t tok = blockIdx.x;
    const uint32_t hh  = blockIdx.y;
    if (tok >= tokens || hh >= (n_q_heads + n_kv_heads)) return;

    __shared__ float s_head[512];
    __shared__ float s_sum[64];

    const uint32_t tid = threadIdx.x;
    const bool is_q = (hh < n_q_heads);
    float* ptr = is_q
        ? (Q + (tok * n_q_heads + hh) * head_dim)
        : (K + (tok * n_kv_heads + (hh - n_q_heads)) * head_dim);

    const bool do_norm = is_q ? ((flags & 4u) != 0u && QW != nullptr)
                              : ((flags & 8u) != 0u && KW != nullptr);
    const bool add_one = (flags & 2u) != 0u;
    const bool neox    = (flags & 1u) != 0u;

    float partial = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += 64u) {
        const float v = ptr[d];
        s_head[d] = v;
        partial = fmaf(v, v, partial);
    }

    if (do_norm) {
        s_sum[tid] = partial;
        __syncthreads();
        for (uint32_t st = 32u; st > 0; st >>= 1) {
            if (tid < st) s_sum[tid] += s_sum[tid + st];
            __syncthreads();
        }
        const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(head_dim) + eps);
        const float* nw = is_q ? QW : KW;
        for (uint32_t d = tid; d < head_dim; d += 64u) {
            const float w = add_one ? (1.0f + nw[d]) : nw[d];
            s_head[d] = s_head[d] * inv_rms * w;
        }
    }
    __syncthreads();

    const uint32_t half_d = head_dim >> 1u;
    const float pos = static_cast<float>(pos_offset + tok);
    for (uint32_t i = tid; i < half_d; i += 64u) {
        const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        float sn, cs;
        sincosf(pos * freq, &sn, &cs);
        if (neox) {
            const float x0 = s_head[i];
            const float x1 = s_head[i + half_d];
            ptr[i]          = x0 * cs - x1 * sn;
            ptr[i + half_d] = x0 * sn + x1 * cs;
        } else {
            const float x0 = s_head[2u * i];
            const float x1 = s_head[2u * i + 1u];
            ptr[2u * i]      = x0 * cs - x1 * sn;
            ptr[2u * i + 1u] = x0 * sn + x1 * cs;
        }
    }
}

} // namespace si::gpu
