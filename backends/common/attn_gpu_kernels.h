// Portable CUDA + HIP Attention (F32/F16/I8/I4R FWHT-rotated KV cache),
// Split-K FlashDecoding (long-context decode scaling across all SMs/CUs),
// and Fused QK-Norm + RoPE (adapted from Smooth-Radiance r3d_kv_i4r.h & r3d_qk_norm_rope.hip).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "smoothinfer/tensor.h"
#include "gpu_primitives.h"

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
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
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
#endif
}

__device__ __forceinline__ uint16_t kv_f32_to_f16(float f) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half_as_ushort(__float2half(f));
#else
    const uint32_t x = __float_as_uint(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t lsb = (mant >> shift) & 1u;
        const uint32_t round_bias = (1u << (shift - 1u)) - 1u + lsb;
        return static_cast<uint16_t>(sign | ((mant + round_bias) >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rounded = (static_cast<uint32_t>(exp) << 10) + ((mant + 0x0FFFu + lsb) >> 13);
    return static_cast<uint16_t>(sign | (rounded > 0x7BFFu ? 0x7BFFu : rounded));
#endif
}

// Fast 1-barrier 64-thread reduction (replaces 8 __syncthreads() per KV token!).
__device__ __forceinline__ float attn_reduce64_sum(float v, float s_w[2][2], uint32_t tid, uint32_t parity) {
#if defined(__CUDACC__)
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
#elif defined(__HIPCC__)
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
#endif
    if ((tid & 31u) == 0u) s_w[parity][tid >> 5] = v;
    __syncthreads();
    return s_w[parity][0] + s_w[parity][1];
}

__device__ __forceinline__ uint32_t kv_f32_to_fp8_e4m3_pos(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    if (x < 0.015625f) {
        const float sc = x * 512.0f;
        const int fl = static_cast<int>(sc);
        const float fr = sc - static_cast<float>(fl);
        int q = fl + ((fr > 0.5f || (fr == 0.5f && (fl & 1) != 0)) ? 1 : 0);
        if (q < 0) q = 0;
        if (q > 8) q = 8;
        return static_cast<uint32_t>(q);
    }
    const uint32_t bits = __float_as_uint(x);
    const uint32_t rbits = bits + 0x0007FFFFu + ((bits >> 20u) & 1u);
    const uint32_t exp = ((rbits >> 23u) & 0xFFu) - 120u;
    const uint32_t man = (rbits >> 20u) & 7u;
    const uint32_t code = (exp << 3u) | man;
    return code > 0x7Eu ? 0x7Eu : code;
}

__device__ __forceinline__ float kv_fp8_e4m3_pos_to_f32(uint32_t u) {
    const uint32_t v = u & 0x7Fu;
    const uint32_t e = (v >> 3u) & 0xFu;
    const uint32_t m = v & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23u) | (m << 20u));
}

__device__ __forceinline__ uint32_t kv_f32_to_fp4_e2m1(float x) {
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    uint32_t mag;
    if      (a <= 0.25f) mag = 0u;
    else if (a <  0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a <  1.75f) mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a <  3.50f) mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return sign | mag;
}

// Pack 2 floats -> 1 byte of 2x FP4 E2M1 (uses native Blackwell sm_100a/sm_120a PTX when available!).
__device__ __forceinline__ uint32_t kv_f32x2_to_fp4_e2m1x2(float a, float b) {
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    uint32_t out = 0u;
    asm("{\n\t"
        ".reg .b8 byte0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n\t"
        "cvt.u32.u8 %0, byte0;\n\t"
        "}"
        : "=r"(out)
        : "f"(a), "f"(b));
    return out & 0xFFu;
#else
    return kv_f32_to_fp4_e2m1(a) | (kv_f32_to_fp4_e2m1(b) << 4u);
#endif
}

__device__ __forceinline__ float kv_fp4_e2m1_to_f32(uint32_t nib) {
    const uint32_t mag  = nib & 7u;
    const uint32_t sign = (nib & 8u) << 28u;
    // Branchless E2M1 -> IEEE FP32: mag=0->0, mag=1->0.5f, mag>=2->((mag+252)<<22) exact!
    const uint32_t bits = (mag <= 1u) ? (mag ? 0x3F000000u : 0u) : ((mag + 252u) << 22u);
    return __uint_as_float(sign | bits);
}

__device__ __forceinline__ uint32_t kv_head_words_dev(uint32_t dt, uint32_t hd) {
    if (dt == 0u) return hd;
    if (dt == 1u) return hd >> 1u;
    if (dt == 2u) return 1u + ((hd + 3u) >> 2u);
    const uint32_t lo_w = (((hd + 1u) >> 1u) + 3u) >> 2u;
    if (dt == 3u) return 1u + lo_w;
    if (dt == 5u) {
        const uint32_t sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        return 1u + sc_w + lo_w;
    }
    const uint32_t hi_w = (((hd + 3u) >> 2u) + 3u) >> 2u;
    return 1u + lo_w + hi_w;
}

__device__ __forceinline__ float kv_load_elem(const uint32_t* buf, uint32_t base_w, uint32_t d,
                                              uint32_t head_dim, uint32_t kv_dtype, float sc) {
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
    if (kv_dtype == 5u) {
        const uint32_t blk  = d >> 4u;
        const uint32_t sc_w = (((head_dim + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t fp8  = (buf[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const float eff_s   = sc * kv_fp8_e4m3_pos_to_f32(fp8);
        const uint32_t nib  = (buf[base_w + 1u + sc_w + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
        return kv_fp4_e2m1_to_f32(nib) * eff_s;
    }
    const uint32_t w = buf[base_w + 1u + (d >> 3u)];
    const uint32_t nib = (w >> ((d & 7u) * 4u)) & 0x0Fu;
    if (kv_dtype == 3u) return (static_cast<float>(nib) - 7.5f) * sc;
    const uint32_t lo_w = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
    const uint32_t hw = buf[base_w + 1u + lo_w + (d >> 4u)];
    const uint32_t hi2 = (hw >> ((d & 15u) * 2u)) & 0x03u;
    return (static_cast<float>(nib | (hi2 << 4u)) - 31.5f) * sc;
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

    __shared__ float s_w[2][2];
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
    if ((kv_dtype == 3u || kv_dtype == 4u) && kv_is_pow2(head_dim)) {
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
            if (d < head_dim) partial = fmaf(q_reg[s], kv_load_elem(K, kv_base_w, d, head_dim, kv_dtype, k_sc), partial);
        }
        const float dot = attn_reduce64_sum(partial, s_w, tid, tk & 1u);
        float score = dot * scale;
        if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
        const float m_new = fmaxf(m_run, score);
        const float alpha = expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        const float v_sc = (kv_dtype >= 2u) ? __uint_as_float(V[kv_base_w]) : 1.0f;
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) o_acc[s] = fmaf(o_acc[s], alpha, p * kv_load_elem(V, kv_base_w, d, head_dim, kv_dtype, v_sc));
        }
        m_run = m_new;
    }

    const float inv_l = l_run > 0.0f ? (1.0f / l_run) : 0.0f;
    if ((kv_dtype == 3u || kv_dtype == 4u) && kv_is_pow2(head_dim)) {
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

// 2a. Specialized Single-Wave32 F16 Split-K FlashDecoding (head_dim == 128 or 256):
// Zero LDS, zero __syncthreads(), 100% coalesced uint4/uint2 loads (16B/8B per lane),
// and V-fetch overlapped behind warp-shuffle dot-product + expf softmax!
__device__ __forceinline__ float attn_warp32_sum(float v) {
#if defined(__HIPCC__)
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) v += __shfl_xor(v, sh, 32);
#else
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) v += __shfl_xor_sync(0xffffffffu, v, sh, 32);
#endif
    return v;
}

template <uint32_t HEAD_DIM>
__global__ void __launch_bounds__(32)
k_attention_splitk_f16(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                       const uint32_t* __restrict__ V, float* __restrict__ PartialO,
                       float* __restrict__ PartialML,
                       uint32_t min_kv, uint32_t max_kv, uint32_t n_heads,
                       uint32_t n_kv_heads, uint32_t num_splits,
                       float scale, float logit_softcap,
                       uint32_t sliding_window = 0u,
                       const uint32_t* __restrict__ d_pos = nullptr,
                       uint32_t seq_kv_cap = 0u,
                       uint32_t causal_flag = 1u,
                       float* __restrict__ DirectOut = nullptr) {
    const uint32_t h  = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t t  = blockIdx.z;
    if (h >= n_heads || sp >= num_splits) return;

    if (d_pos != nullptr) {
        max_kv = (*d_pos) + 1u + t;
        min_kv = (sliding_window > 0u && max_kv > sliding_window) ? (max_kv - sliding_window) : 0u;
    } else if (t > 0u && causal_flag != 0u) {
        max_kv += t;
        if (seq_kv_cap > 0u && max_kv > seq_kv_cap) max_kv = seq_kv_cap;
        min_kv = (sliding_window > 0u && max_kv > sliding_window) ? (max_kv - sliding_window) : 0u;
    }

    const uint32_t tid = threadIdx.x; // 0..31 (single wave32)
    const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
    const uint32_t eff_splits = (span <= 16u) ? 1u : min(num_splits, (span + 15u) >> 4u);
    const uint32_t slot = (t * n_heads + h) * num_splits + sp;
    if (sp >= eff_splits) {
        if (tid == 0u) {
            PartialML[slot * 2u + 0u] = -3.402823466e+38f;
            PartialML[slot * 2u + 1u] = 0.0f;
        }
        return;
    }

    const uint32_t kv_h = h / (n_heads / n_kv_heads);
    const uint32_t chunk = (span + eff_splits - 1u) / eff_splits;
    const uint32_t k_start = min_kv + sp * chunk;
    const uint32_t k_end = min(max_kv, k_start + chunk);

    const __half* Kh = reinterpret_cast<const __half*>(K);
    const __half* Vh = reinterpret_cast<const __half*>(V);
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;

    if constexpr (HEAD_DIM == 256u) {
        const float* q_ptr = Q + static_cast<std::size_t>(t * n_heads + h) * 256u + (tid << 3u);
        const float4 qa = reinterpret_cast<const float4*>(q_ptr)[0];
        const float4 qb = reinterpret_cast<const float4*>(q_ptr)[1];
        float4 oa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 ob = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (uint32_t tk = k_start; tk < k_end; ++tk) {
            const std::size_t kv_off = static_cast<std::size_t>(tk * n_kv_heads + kv_h) * 256u + (tid << 3u);
            const uint4 kw = *reinterpret_cast<const uint4*>(Kh + kv_off);
            const uint4 vw = *reinterpret_cast<const uint4*>(Vh + kv_off);
            const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kw.x));
            const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kw.y));
            const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kw.z));
            const float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kw.w));
            float dot = fmaf(qa.x, k0.x, fmaf(qa.y, k0.y, fmaf(qa.z, k1.x, qa.w * k1.y)));
            dot = fmaf(qb.x, k2.x, fmaf(qb.y, k2.y, fmaf(qb.z, k3.x, fmaf(qb.w, k3.y, dot))));
            dot = attn_warp32_sum(dot);
            float score = dot * scale;
            if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
            l_run = fmaf(l_run, alpha, p);
            const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vw.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vw.y));
            const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vw.z));
            const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vw.w));
            oa.x = fmaf(oa.x, alpha, p * v0.x); oa.y = fmaf(oa.y, alpha, p * v0.y);
            oa.z = fmaf(oa.z, alpha, p * v1.x); oa.w = fmaf(oa.w, alpha, p * v1.y);
            ob.x = fmaf(ob.x, alpha, p * v2.x); ob.y = fmaf(ob.y, alpha, p * v2.y);
            ob.z = fmaf(ob.z, alpha, p * v3.x); ob.w = fmaf(ob.w, alpha, p * v3.y);
            m_run = m_new;
        }

        if (eff_splits == 1u && DirectOut != nullptr) {
            const float inv_l = (l_run > 0.0f) ? __frcp_rn(l_run) : 0.0f;
            float* o_ptr = DirectOut + static_cast<std::size_t>(t * n_heads + h) * 256u + (tid << 3u);
            reinterpret_cast<float4*>(o_ptr)[0] = make_float4(oa.x * inv_l, oa.y * inv_l, oa.z * inv_l, oa.w * inv_l);
            reinterpret_cast<float4*>(o_ptr)[1] = make_float4(ob.x * inv_l, ob.y * inv_l, ob.z * inv_l, ob.w * inv_l);
            if (tid == 0u) {
                PartialML[slot * 2u + 0u] = m_run;
                PartialML[slot * 2u + 1u] = -1.0f;
            }
            return;
        }
        if (tid == 0u) {
            PartialML[slot * 2u + 0u] = m_run;
            PartialML[slot * 2u + 1u] = l_run;
        }
        float* po_ptr = PartialO + static_cast<std::size_t>(slot) * 256u + (tid << 3u);
        reinterpret_cast<float4*>(po_ptr)[0] = oa;
        reinterpret_cast<float4*>(po_ptr)[1] = ob;
    } else {
        // HEAD_DIM == 128u (4 halfs = uint2 = 8 bytes per lane)
        const float* q_ptr = Q + static_cast<std::size_t>(t * n_heads + h) * 128u + (tid << 2u);
        const float4 qa = *reinterpret_cast<const float4*>(q_ptr);
        float4 oa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (uint32_t tk = k_start; tk < k_end; ++tk) {
            const std::size_t kv_off = static_cast<std::size_t>(tk * n_kv_heads + kv_h) * 128u + (tid << 2u);
            const uint2 kw = *reinterpret_cast<const uint2*>(Kh + kv_off);
            const uint2 vw = *reinterpret_cast<const uint2*>(Vh + kv_off);
            const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kw.x));
            const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kw.y));
            float dot = fmaf(qa.x, k0.x, fmaf(qa.y, k0.y, fmaf(qa.z, k1.x, qa.w * k1.y)));
            dot = attn_warp32_sum(dot);
            float score = dot * scale;
            if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
            l_run = fmaf(l_run, alpha, p);
            const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vw.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vw.y));
            oa.x = fmaf(oa.x, alpha, p * v0.x); oa.y = fmaf(oa.y, alpha, p * v0.y);
            oa.z = fmaf(oa.z, alpha, p * v1.x); oa.w = fmaf(oa.w, alpha, p * v1.y);
            m_run = m_new;
        }

        if (eff_splits == 1u && DirectOut != nullptr) {
            const float inv_l = (l_run > 0.0f) ? __frcp_rn(l_run) : 0.0f;
            float* o_ptr = DirectOut + static_cast<std::size_t>(t * n_heads + h) * 128u + (tid << 2u);
            *reinterpret_cast<float4*>(o_ptr) = make_float4(oa.x * inv_l, oa.y * inv_l, oa.z * inv_l, oa.w * inv_l);
            if (tid == 0u) {
                PartialML[slot * 2u + 0u] = m_run;
                PartialML[slot * 2u + 1u] = -1.0f;
            }
            return;
        }
        if (tid == 0u) {
            PartialML[slot * 2u + 0u] = m_run;
            PartialML[slot * 2u + 1u] = l_run;
        }
        float* po_ptr = PartialO + static_cast<std::size_t>(slot) * 128u + (tid << 2u);
        *reinterpret_cast<float4*>(po_ptr) = oa;
    }
}

// 2. Split-K FlashDecoding Stage 1 (seq_q == 1): grid = (n_heads, num_splits)
__global__ void k_attention_splitk(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                                   const uint32_t* __restrict__ V, float* __restrict__ PartialO,
                                   float* __restrict__ PartialML,
                                   uint32_t min_kv, uint32_t max_kv, uint32_t n_heads,
                                   uint32_t n_kv_heads, uint32_t head_dim, uint32_t num_splits,
                                   float scale, float logit_softcap, uint32_t kv_dtype,
                                   uint32_t sliding_window = 0u,
                                   const uint32_t* __restrict__ d_pos = nullptr,
                                   uint32_t seq_kv_cap = 0u,
                                   uint32_t causal_flag = 1u,
                                   float* __restrict__ DirectOut = nullptr) {
    const uint32_t h  = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t t  = blockIdx.z;
    if (h >= n_heads || sp >= num_splits) return;

    if (d_pos != nullptr) {
        max_kv = (*d_pos) + 1u + t;
        min_kv = (sliding_window > 0u && max_kv > sliding_window) ? (max_kv - sliding_window) : 0u;
    } else if (t > 0u && causal_flag != 0u) {
        max_kv += t;
        if (seq_kv_cap > 0u && max_kv > seq_kv_cap) max_kv = seq_kv_cap;
        min_kv = (sliding_window > 0u && max_kv > sliding_window) ? (max_kv - sliding_window) : 0u;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
    const uint32_t eff_splits = (span <= 32u) ? 1u : min(num_splits, (span + 31u) >> 5u);
    const uint32_t slot = (t * n_heads + h) * num_splits + sp;
    if (sp >= eff_splits) {
        if (tid == 0u) {
            PartialML[slot * 2u + 0u] = -3.402823466e+38f;
            PartialML[slot * 2u + 1u] = 0.0f;
        }
        return;
    }

    __shared__ float s_w[2][2];
    __shared__ float s_vec[512];

    const uint32_t kv_h = h / (n_heads / n_kv_heads);
    const uint32_t q_base = (t * n_heads + h) * head_dim;

    const uint32_t chunk = (span + eff_splits - 1u) / eff_splits;
    const uint32_t k_start = min_kv + sp * chunk;
    const uint32_t k_end = min(max_kv, k_start + chunk);

    float q_reg[8];
    float o_acc[8];
    if ((kv_dtype == 3u || kv_dtype == 4u) && kv_is_pow2(head_dim)) {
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

    if (kv_dtype == 5u) {
        // Fast specialized NVFP4 inner loop: unrolled register indexing (0 local spills) + branchless E2M1!
        const uint32_t sc_w = (((head_dim + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t sc_sh = (tid >> 4u) * 8u;
        const uint32_t d_w_off = tid >> 3u;
        const uint32_t d_sh = (tid & 7u) * 4u;
        for (uint32_t tk = k_start; tk < k_end; ++tk) {
            const uint32_t kv_base_w = (tk * n_kv_heads + kv_h) * h_words;
            const float k_sc = __uint_as_float(K[kv_base_w]);
            float partial = 0.0f;
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t d = tid + (s << 6u);
                if (d < head_dim) {
                    const uint32_t fp8 = (K[kv_base_w + 1u + s] >> sc_sh) & 0xFFu;
                    const uint32_t nib = (K[kv_base_w + 1u + sc_w + (s << 3u) + d_w_off] >> d_sh) & 0x0Fu;
                    partial = fmaf(q_reg[s], kv_fp4_e2m1_to_f32(nib) * (k_sc * kv_fp8_e4m3_pos_to_f32(fp8)), partial);
                }
            }
            const float dot = attn_reduce64_sum(partial, s_w, tid, tk & 1u);
            float score = dot * scale;
            if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
            l_run = l_run * alpha + p;
            const float v_sc = __uint_as_float(V[kv_base_w]);
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t d = tid + (s << 6u);
                if (d < head_dim) {
                    const uint32_t fp8 = (V[kv_base_w + 1u + s] >> sc_sh) & 0xFFu;
                    const uint32_t nib = (V[kv_base_w + 1u + sc_w + (s << 3u) + d_w_off] >> d_sh) & 0x0Fu;
                    o_acc[s] = fmaf(o_acc[s], alpha, p * kv_fp4_e2m1_to_f32(nib) * (v_sc * kv_fp8_e4m3_pos_to_f32(fp8)));
                }
            }
            m_run = m_new;
        }
    } else if (kv_dtype == 1u && (head_dim == 128u || head_dim == 256u)) {
        const __half* Kh = reinterpret_cast<const __half*>(K);
        const __half* Vh = reinterpret_cast<const __half*>(V);
        const uint32_t S = head_dim >> 6u;
        for (uint32_t tk = k_start; tk < k_end; ++tk) {
            const uint32_t kv_base = (tk * n_kv_heads + kv_h) * head_dim;
            float partial = 0.0f;
            if (S == 2u) {
                partial = fmaf(q_reg[0], __half2float(Kh[kv_base + tid]),
                               q_reg[1] * __half2float(Kh[kv_base + tid + 64u]));
            } else {
                partial = fmaf(q_reg[0], __half2float(Kh[kv_base + tid]),
                          fmaf(q_reg[1], __half2float(Kh[kv_base + tid + 64u]),
                          fmaf(q_reg[2], __half2float(Kh[kv_base + tid + 128u]),
                               q_reg[3] * __half2float(Kh[kv_base + tid + 192u]))));
            }
            const float dot = attn_reduce64_sum(partial, s_w, tid, tk & 1u);
            float score = dot * scale;
            if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
            l_run = l_run * alpha + p;
            if (S == 2u) {
                o_acc[0] = fmaf(o_acc[0], alpha, p * __half2float(Vh[kv_base + tid]));
                o_acc[1] = fmaf(o_acc[1], alpha, p * __half2float(Vh[kv_base + tid + 64u]));
            } else {
                o_acc[0] = fmaf(o_acc[0], alpha, p * __half2float(Vh[kv_base + tid]));
                o_acc[1] = fmaf(o_acc[1], alpha, p * __half2float(Vh[kv_base + tid + 64u]));
                o_acc[2] = fmaf(o_acc[2], alpha, p * __half2float(Vh[kv_base + tid + 128u]));
                o_acc[3] = fmaf(o_acc[3], alpha, p * __half2float(Vh[kv_base + tid + 192u]));
            }
            m_run = m_new;
        }
    } else if (kv_dtype == 0u && (head_dim == 128u || head_dim == 256u)) {
        const float* Kf = reinterpret_cast<const float*>(K);
        const float* Vf = reinterpret_cast<const float*>(V);
        const uint32_t S = head_dim >> 6u;
        for (uint32_t tk = k_start; tk < k_end; ++tk) {
            const uint32_t kv_base = (tk * n_kv_heads + kv_h) * head_dim;
            float partial = 0.0f;
            if (S == 2u) {
                partial = fmaf(q_reg[0], Kf[kv_base + tid], q_reg[1] * Kf[kv_base + tid + 64u]);
            } else {
                partial = fmaf(q_reg[0], Kf[kv_base + tid],
                          fmaf(q_reg[1], Kf[kv_base + tid + 64u],
                          fmaf(q_reg[2], Kf[kv_base + tid + 128u],
                               q_reg[3] * Kf[kv_base + tid + 192u])));
            }
            const float dot = attn_reduce64_sum(partial, s_w, tid, tk & 1u);
            float score = dot * scale;
            if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
            l_run = l_run * alpha + p;
            if (S == 2u) {
                o_acc[0] = fmaf(o_acc[0], alpha, p * Vf[kv_base + tid]);
                o_acc[1] = fmaf(o_acc[1], alpha, p * Vf[kv_base + tid + 64u]);
            } else {
                o_acc[0] = fmaf(o_acc[0], alpha, p * Vf[kv_base + tid]);
                o_acc[1] = fmaf(o_acc[1], alpha, p * Vf[kv_base + tid + 64u]);
                o_acc[2] = fmaf(o_acc[2], alpha, p * Vf[kv_base + tid + 128u]);
                o_acc[3] = fmaf(o_acc[3], alpha, p * Vf[kv_base + tid + 192u]);
            }
            m_run = m_new;
        }
    } else {
        for (uint32_t tk = k_start; tk < k_end; ++tk) {
            const uint32_t kv_base_w = (tk * n_kv_heads + kv_h) * h_words;
            const float k_sc = (kv_dtype >= 2u) ? __uint_as_float(K[kv_base_w]) : 1.0f;
            float partial = 0.0f;
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t d = tid + (s << 6u);
                if (d < head_dim) partial = fmaf(q_reg[s], kv_load_elem(K, kv_base_w, d, head_dim, kv_dtype, k_sc), partial);
            }
            const float dot = attn_reduce64_sum(partial, s_w, tid, tk & 1u);
            float score = dot * scale;
            if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
            l_run = l_run * alpha + p;
            const float v_sc = (kv_dtype >= 2u) ? __uint_as_float(V[kv_base_w]) : 1.0f;
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t d = tid + (s << 6u);
                if (d < head_dim) o_acc[s] = fmaf(o_acc[s], alpha, p * kv_load_elem(V, kv_base_w, d, head_dim, kv_dtype, v_sc));
            }
            m_run = m_new;
        }
    }

    if (eff_splits == 1u && DirectOut != nullptr && kv_dtype != 3u && kv_dtype != 4u) {
        const float inv_l = (l_run > 0.0f) ? __frcp_rn(l_run) : 0.0f;
        const uint32_t o_base = (t * n_heads + h) * head_dim;
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) DirectOut[o_base + d] = o_acc[s] * inv_l;
        }
        if (tid == 0u) {
            PartialML[slot * 2u + 0u] = m_run;
            PartialML[slot * 2u + 1u] = -1.0f;
        }
        return;
    }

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

// 2b. GQA-Grouped, Warp-Vectorized Split-K FlashDecoding Stage 1 (seq_q == 1):
//     Grid = (n_kv_heads, num_splits), block = 256 (8 warps).
//     Reads each K/V vector ONCE from DRAM and shares it across all GQA query heads (8x-16x less KV traffic!),
//     uses 100% coalesced vectorized loads, TILE_K=8 shared-memory tiling, and warp-shuffle reductions (0 inner barriers!).
#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ float attn_gqa_shfl_xor32(float v, int lane_mask) {
#if defined(__HIPCC__)
    return __shfl_xor(v, lane_mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, lane_mask);
#endif
}

__device__ __forceinline__ uint32_t attn_gqa_shfl_xor32_u32(uint32_t v, int lane_mask) {
#if defined(__HIPCC__)
    return __shfl_xor(v, lane_mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, lane_mask);
#endif
}
__device__ __forceinline__ void kv_nvfp4_8_to_f32(uint32_t pk, float* dst, const float* s_fp4) {
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    (void)s_fp4;
    uint32_t h0, h1, h2, h3;
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.u8.u32 b0, %4; cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "bfe.u32 %1, %4, 8, 8; cvt.u8.u32 b1, %1; cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "bfe.u32 %2, %4, 16, 8; cvt.u8.u32 b2, %2; cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "bfe.u32 %3, %4, 24, 8; cvt.u8.u32 b3, %3; cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=&r"(h0), "=&r"(h1), "=&r"(h2), "=r"(h3) : "r"(pk));
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&h3));
    dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
    dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
#else
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) dst[e] = s_fp4[(pk >> (e * 4u)) & 0x0Fu];
#endif
}

__device__ __forceinline__ void kv_nvfp4_4_to_f32(uint32_t pk16, float* dst, const float* s_fp4) {
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    (void)s_fp4;
    uint32_t h0, h1;
    asm("{\n\t.reg .b8 b0, b1;\n\t"
        "cvt.u8.u32 b0, %2; cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "bfe.u32 %1, %2, 8, 8; cvt.u8.u32 b1, %1; cvt.rn.f16x2.e2m1x2 %1, b1;\n\t}"
        : "=&r"(h0), "=r"(h1) : "r"(pk16));
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h1));
    dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
#else
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) dst[e] = s_fp4[(pk16 >> (e * 4u)) & 0x0Fu];
#endif
}

__device__ __forceinline__ void kv_nvfp4_2_to_f32(uint32_t pk8, float* dst, const float* s_fp4) {
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    (void)s_fp4;
    uint32_t h0;
    asm("{\n\t.reg .b8 b0;\n\t"
        "cvt.u8.u32 b0, %1; cvt.rn.f16x2.e2m1x2 %0, b0;\n\t}"
        : "=r"(h0) : "r"(pk8));
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h0));
    dst[0] = f0.x; dst[1] = f0.y;
#else
    dst[0] = s_fp4[pk8 & 0x0Fu];
    dst[1] = s_fp4[(pk8 >> 4u) & 0x0Fu];
#endif
}

template <uint32_t HD, uint32_t KV_DT, bool EMIT_Q8 = false, bool GQA_GT8 = true>
__global__ void __launch_bounds__(256)
k_attention_splitk_gqa(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                       const uint32_t* __restrict__ V, float* __restrict__ PartialO,
                       float* __restrict__ PartialML,
                       uint32_t min_kv, uint32_t max_kv, uint32_t n_heads,
                       uint32_t n_kv_heads, uint32_t num_splits,
                       float scale, float logit_softcap, uint32_t sliding_window,
                       const uint32_t* __restrict__ d_pos,
                       float* __restrict__ DirectOut = nullptr,
                       uint32_t* __restrict__ SplitDone = nullptr,
                       const float* __restrict__ OutGate = nullptr,
                       uint16_t* __restrict__ OutF16 = nullptr,
                       RadGgmlQ8_1* __restrict__ OutQ8 = nullptr) {
    constexpr uint32_t kEpl = HD >> 5u;   // 2 (HD=64), 4 (HD=128), 8 (HD=256)
    constexpr uint32_t kTileK = 8u;
    constexpr uint32_t kWordsK = (KV_DT == 0u) ? HD
                               : (KV_DT == 1u) ? (HD >> 1u)
                               : (KV_DT == 2u) ? (HD >> 2u)
                               : (HD >> 3u);
    constexpr uint32_t kScW = (KV_DT == 5u) ? ((((HD + 15u) >> 4u) + 3u) >> 2u) : 1u;

    const uint32_t kv_h = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t qi   = blockIdx.z;
    if (kv_h >= n_kv_heads || sp >= num_splits) return;
    si_pdl_launch_dependents();
    si_pdl_wait();

    if (d_pos != nullptr) {
        max_kv = (*d_pos) + 1u + qi;
        min_kv = (sliding_window > 0u && max_kv > sliding_window) ? (max_kv - sliding_window) : 0u;
    } else if (qi > 0u) {
        max_kv = max_kv + qi;
        min_kv = (sliding_window > 0u && max_kv > sliding_window) ? (max_kv - sliding_window) : 0u;
    }
    const std::size_t q_off = static_cast<std::size_t>(qi) * n_heads * HD;
    const std::size_t slot_off = static_cast<std::size_t>(qi) * n_heads * num_splits;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gqa  = n_heads / n_kv_heads;

    const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
    const bool fused_direct = (DirectOut != nullptr && SplitDone != nullptr);
    const bool single_pass  = fused_direct && (num_splits == 1u || span <= 16u);
    if (single_pass && sp > 0u) return;

    const uint32_t chunk   = single_pass ? span : ((span + num_splits - 1u) / num_splits);
    const uint32_t k_start = single_pass ? min_kv : (min_kv + sp * chunk);
    const uint32_t k_end   = single_pass ? max_kv : min(max_kv, k_start + chunk);

    if (!fused_direct && k_start >= k_end) {
        if (lane == 0u) {
            for (uint32_t gh = warp; gh < gqa; gh += 8u) {
                const uint32_t h = kv_h * gqa + gh;
                const std::size_t slot = slot_off + static_cast<std::size_t>(h) * num_splits + sp;
                PartialML[slot * 2u + 0u] = -3.402823466e+38f;
                PartialML[slot * 2u + 1u] = 0.0f;
            }
        }
        return;
    }

    constexpr uint32_t kBlks = (KV_DT == 5u) ? ((HD + 15u) >> 4u) : 1u;
    __shared__ uint32_t s_K[kTileK][kWordsK];
    __shared__ uint32_t s_V[kTileK][kWordsK];
    __shared__ float    s_ksc[kTileK];
    __shared__ float    s_vsc[kTileK];
    __shared__ float    s_keff[kTileK][kBlks];
    __shared__ float    s_veff[kTileK][kBlks];
    __shared__ float    s_fp4[16];

#if !defined(__CUDA_ARCH_FEAT_SM100_ALL) && !defined(__CUDA_ARCH_FEAT_SM103_ALL) && !defined(__CUDA_ARCH_FEAT_SM120_ALL) && !defined(__CUDA_ARCH_FEAT_SM121_ALL)
    if constexpr (KV_DT == 5u) {
        if (tid < 16u) s_fp4[tid] = kv_fp4_e2m1_to_f32(tid);
    }
#endif

    const bool has_h0 = (warp < gqa);
    const bool has_h1 = GQA_GT8 && (warp + 8u < gqa);
    const uint32_t h0 = kv_h * gqa + warp;
    const uint32_t h1 = h0 + 8u;
    const uint32_t d0 = lane * kEpl;

    constexpr uint32_t kEpl1 = GQA_GT8 ? kEpl : 1u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    constexpr bool kUseF16Dot = false;
    using attn_v2hf = __fp16 __attribute__((ext_vector_type(2)));
    auto attn_u2h = [](uint32_t u) -> attn_v2hf { union { uint32_t i; attn_v2hf h; } c; c.i = u; return c.h; };
    constexpr uint32_t kQ0F32 = kUseF16Dot ? 1u : kEpl;
    constexpr uint32_t kQ0H2  = kUseF16Dot ? (kEpl >> 1u) : 1u;
    float q0[kQ0F32];
    attn_v2hf q0_h[kQ0H2];
#else
    float q0[kEpl];
#endif
    float q1[kEpl1];
    float o0[kEpl], o1[kEpl1];
    #pragma unroll
    for (uint32_t e = 0u; e < kEpl; ++e) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        if constexpr (!kUseF16Dot) {
            q0[e] = has_h0 ? Q[q_off + static_cast<std::size_t>(h0) * HD + d0 + e] : 0.0f;
        }
#else
        q0[e] = has_h0 ? Q[q_off + static_cast<std::size_t>(h0) * HD + d0 + e] : 0.0f;
#endif
        if constexpr (GQA_GT8) {
            q1[e] = has_h1 ? Q[q_off + static_cast<std::size_t>(h1) * HD + d0 + e] : 0.0f;
            o1[e] = 0.0f;
        }
        o0[e] = 0.0f;
    }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if constexpr (kUseF16Dot) {
        #pragma unroll
        for (uint32_t p = 0u; p < (kEpl >> 1u); ++p) {
            const float a0 = has_h0 ? Q[q_off + static_cast<std::size_t>(h0) * HD + d0 + p * 2u + 0u] : 0.0f;
            const float a1 = has_h0 ? Q[q_off + static_cast<std::size_t>(h0) * HD + d0 + p * 2u + 1u] : 0.0f;
            q0_h[p] = attn_v2hf{static_cast<__fp16>(a0), static_cast<__fp16>(a1)};
        }
    }
#endif

    float m0 = -3.402823466e+38f, l0 = 0.0f;
    float m1 = -3.402823466e+38f, l1 = 0.0f;
    const uint32_t h_words = kv_head_words_dev(KV_DT, HD);
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_l2 = (logit_softcap > 0.0f) ? scale : (scale * kLog2E);
    const bool use_softcap = (logit_softcap > 0.0f);

#if !defined(__CUDA_ARCH_FEAT_SM100_ALL) && !defined(__CUDA_ARCH_FEAT_SM103_ALL) && !defined(__CUDA_ARCH_FEAT_SM120_ALL) && !defined(__CUDA_ARCH_FEAT_SM121_ALL)
    if constexpr (KV_DT == 5u) {
        __syncthreads();
    }
#endif

    for (uint32_t t0 = k_start; t0 < k_end; t0 += kTileK) {
        const uint32_t tile_n = min(kTileK, k_end - t0);
        // Each warp `warp < tile_n` cooperatively loads 1 K vector and 1 V vector!
        if (warp < tile_n) {
            const uint32_t kv_base_w = ((t0 + warp) * n_kv_heads + kv_h) * h_words;
            if constexpr (KV_DT == 2u) {
                if (lane == 0u) {
                    s_ksc[warp] = __uint_as_float(K[kv_base_w]);
                    s_vsc[warp] = __uint_as_float(V[kv_base_w]);
                }
                const uint32_t* kp = K + kv_base_w + 1u;
                const uint32_t* vp = V + kv_base_w + 1u;
                for (uint32_t w = lane; w < kWordsK; w += 32u) {
                    s_K[warp][w] = kp[w];
                    s_V[warp][w] = vp[w];
                }
            } else if constexpr (KV_DT == 5u) {
                float k_sc = 0.0f, v_sc = 0.0f;
                if (lane == 0u) {
                    k_sc = __uint_as_float(K[kv_base_w]);
                    v_sc = __uint_as_float(V[kv_base_w]);
                }
#if defined(__HIPCC__)
                k_sc = __shfl(k_sc, 0, 32);
                v_sc = __shfl(v_sc, 0, 32);
#else
                k_sc = __shfl_sync(0xFFFFFFFFu, k_sc, 0);
                v_sc = __shfl_sync(0xFFFFFFFFu, v_sc, 0);
#endif
                if (lane < kBlks) {
                    const uint32_t k_fp8 = (K[kv_base_w + 1u + (lane >> 2u)] >> ((lane & 3u) * 8u)) & 0xFFu;
                    const uint32_t v_fp8 = (V[kv_base_w + 1u + (lane >> 2u)] >> ((lane & 3u) * 8u)) & 0xFFu;
                    s_keff[warp][lane] = k_sc * kv_fp8_e4m3_pos_to_f32(k_fp8);
                    s_veff[warp][lane] = v_sc * kv_fp8_e4m3_pos_to_f32(v_fp8);
                }
                const uint32_t* kp = K + kv_base_w + 1u + kScW;
                const uint32_t* vp = V + kv_base_w + 1u + kScW;
                for (uint32_t w = lane; w < kWordsK; w += 32u) {
                    s_K[warp][w] = kp[w];
                    s_V[warp][w] = vp[w];
                }
            } else {
                const uint32_t* kp = K + kv_base_w;
                const uint32_t* vp = V + kv_base_w;
                for (uint32_t w = lane; w < kWordsK; w += 32u) {
                    s_K[warp][w] = kp[w];
                    s_V[warp][w] = vp[w];
                }
            }
        }
        __syncthreads();

        if (has_h0) {
            for (uint32_t kt = 0u; kt < tile_n; ++kt) {
                float kv_reg[kEpl];
                if constexpr (KV_DT == 2u) {
                    const float k_sc = s_ksc[kt];
                    if constexpr (kEpl == 16u) {
                        #pragma unroll
                        for (uint32_t g = 0u; g < 4u; ++g) {
                            const uint32_t w = s_K[kt][lane * 4u + g];
                            kv_reg[g * 4u + 0u] = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * k_sc;
                            kv_reg[g * 4u + 1u] = static_cast<float>(static_cast<int8_t>((w >> 8u) & 0xFFu)) * k_sc;
                            kv_reg[g * 4u + 2u] = static_cast<float>(static_cast<int8_t>((w >> 16u) & 0xFFu)) * k_sc;
                            kv_reg[g * 4u + 3u] = static_cast<float>(static_cast<int8_t>((w >> 24u) & 0xFFu)) * k_sc;
                        }
                    } else if constexpr (kEpl == 8u) {
                        const uint32_t w0 = s_K[kt][lane * 2u + 0u];
                        const uint32_t w1 = s_K[kt][lane * 2u + 1u];
                        kv_reg[0] = static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)) * k_sc;
                        kv_reg[1] = static_cast<float>(static_cast<int8_t>((w0 >> 8u) & 0xFFu)) * k_sc;
                        kv_reg[2] = static_cast<float>(static_cast<int8_t>((w0 >> 16u) & 0xFFu)) * k_sc;
                        kv_reg[3] = static_cast<float>(static_cast<int8_t>(w0 >> 24u)) * k_sc;
                        kv_reg[4] = static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)) * k_sc;
                        kv_reg[5] = static_cast<float>(static_cast<int8_t>((w1 >> 8u) & 0xFFu)) * k_sc;
                        kv_reg[6] = static_cast<float>(static_cast<int8_t>((w1 >> 16u) & 0xFFu)) * k_sc;
                        kv_reg[7] = static_cast<float>(static_cast<int8_t>(w1 >> 24u)) * k_sc;
                    } else if constexpr (kEpl == 4u) {
                        const uint32_t w0 = s_K[kt][lane];
                        kv_reg[0] = static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)) * k_sc;
                        kv_reg[1] = static_cast<float>(static_cast<int8_t>((w0 >> 8u) & 0xFFu)) * k_sc;
                        kv_reg[2] = static_cast<float>(static_cast<int8_t>((w0 >> 16u) & 0xFFu)) * k_sc;
                        kv_reg[3] = static_cast<float>(static_cast<int8_t>(w0 >> 24u)) * k_sc;
                    } else {
                        const uint32_t w0 = s_K[kt][lane >> 1u];
                        const uint32_t sh = (lane & 1u) * 16u;
                        kv_reg[0] = static_cast<float>(static_cast<int8_t>((w0 >> sh) & 0xFFu)) * k_sc;
                        kv_reg[1] = static_cast<float>(static_cast<int8_t>((w0 >> (sh + 8u)) & 0xFFu)) * k_sc;
                    }
                } else if constexpr (KV_DT == 5u) {
                    if constexpr (kEpl == 16u) {
                        kv_nvfp4_8_to_f32(s_K[kt][lane * 2u + 0u], kv_reg,      s_fp4);
                        kv_nvfp4_8_to_f32(s_K[kt][lane * 2u + 1u], kv_reg + 8u, s_fp4);
                    } else if constexpr (kEpl == 8u) {
                        kv_nvfp4_8_to_f32(s_K[kt][lane], kv_reg, s_fp4);
                    } else if constexpr (kEpl == 4u) {
                        const uint32_t pk = s_K[kt][lane >> 1u] >> ((lane & 1u) * 16u);
                        kv_nvfp4_4_to_f32(pk, kv_reg, s_fp4);
                    } else {
                        const uint32_t pk = s_K[kt][lane >> 2u] >> ((lane & 3u) * 8u);
                        kv_nvfp4_2_to_f32(pk, kv_reg, s_fp4);
                    }
                } else if constexpr (KV_DT == 1u) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
                    if constexpr (!kUseF16Dot || GQA_GT8)
#endif
                    {
                        #pragma unroll
                        for (uint32_t p = 0u; p < (kEpl >> 1u); ++p) {
                            const uint32_t pk = s_K[kt][lane * (kEpl >> 1u) + p];
#if defined(__HIPCC__)
                            const float2 f2 = make_float2(kv_f16_to_f32(pk & 0xFFFFu), kv_f16_to_f32(pk >> 16u));
#else
                            const half2 h2 = *reinterpret_cast<const half2*>(&pk);
                            const float2 f2 = __half22float2(h2);
#endif
                            kv_reg[p * 2u + 0u] = f2.x;
                            kv_reg[p * 2u + 1u] = f2.y;
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint32_t e = 0u; e < kEpl; ++e) {
                        kv_reg[e] = __uint_as_float(s_K[kt][d0 + e]);
                    }
                }

                float d0_acc = 0.0f;
                float d1_acc = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
                if constexpr (kUseF16Dot) {
                    #pragma unroll
                    for (uint32_t p = 0u; p < (kEpl >> 1u); ++p) {
                        const uint32_t pk = s_K[kt][lane * (kEpl >> 1u) + p];
                        d0_acc = __builtin_amdgcn_fdot2(q0_h[p], attn_u2h(pk), d0_acc, false);
                    }
                    if constexpr (GQA_GT8) {
                        if (has_h1) {
                            #pragma unroll
                            for (uint32_t e = 0u; e < kEpl; ++e) d1_acc = fmaf(q1[e], kv_reg[e], d1_acc);
                        }
                    }
                } else
#endif
                {
                    #pragma unroll
                    for (uint32_t e = 0u; e < kEpl; ++e) {
                        d0_acc = fmaf(q0[e], kv_reg[e], d0_acc);
                        if constexpr (GQA_GT8) {
                            if (has_h1) d1_acc = fmaf(q1[e], kv_reg[e], d1_acc);
                        }
                    }
                }
                if constexpr (KV_DT == 5u) {
                    const float eff_s = s_keff[kt][d0 >> 4u];
                    d0_acc *= eff_s;
                    if (has_h1) d1_acc *= eff_s;
                }
                d0_acc += attn_gqa_shfl_xor32(d0_acc, 16);
                d0_acc += attn_gqa_shfl_xor32(d0_acc, 8);
                d0_acc += attn_gqa_shfl_xor32(d0_acc, 4);
                d0_acc += attn_gqa_shfl_xor32(d0_acc, 2);
                d0_acc += attn_gqa_shfl_xor32(d0_acc, 1);

                float p0_w, a0_w;
                if (use_softcap) {
                    float sc0 = logit_softcap * tanhf((d0_acc * scale_l2) / logit_softcap);
                    const float mn = fmaxf(m0, sc0);
                    a0_w = expf(m0 - mn);
                    p0_w = expf(sc0 - mn);
                    l0 = l0 * a0_w + p0_w;
                    m0 = mn;
                } else {
                    const float sc0 = d0_acc * scale_l2;
                    const float mn = fmaxf(m0, sc0);
                    a0_w = exp2f(m0 - mn);
                    p0_w = exp2f(sc0 - mn);
                    l0 = l0 * a0_w + p0_w;
                    m0 = mn;
                }

                float p1_w = 0.0f, a1_w = 1.0f;
                if (has_h1) {
                    d1_acc += attn_gqa_shfl_xor32(d1_acc, 16);
                    d1_acc += attn_gqa_shfl_xor32(d1_acc, 8);
                    d1_acc += attn_gqa_shfl_xor32(d1_acc, 4);
                    d1_acc += attn_gqa_shfl_xor32(d1_acc, 2);
                    d1_acc += attn_gqa_shfl_xor32(d1_acc, 1);
                    if (use_softcap) {
                        float sc1 = logit_softcap * tanhf((d1_acc * scale_l2) / logit_softcap);
                        const float mn = fmaxf(m1, sc1);
                        a1_w = expf(m1 - mn);
                        p1_w = expf(sc1 - mn);
                        l1 = l1 * a1_w + p1_w;
                        m1 = mn;
                    } else {
                        const float sc1 = d1_acc * scale_l2;
                        const float mn = fmaxf(m1, sc1);
                        a1_w = exp2f(m1 - mn);
                        p1_w = exp2f(sc1 - mn);
                        l1 = l1 * a1_w + p1_w;
                        m1 = mn;
                    }
                }

                // Load V from shared memory ONCE for both h0 and h1!
                if constexpr (KV_DT == 2u) {
                    const float v_sc = s_vsc[kt];
                    if constexpr (kEpl == 16u) {
                        #pragma unroll
                        for (uint32_t g = 0u; g < 4u; ++g) {
                            const uint32_t w = s_V[kt][lane * 4u + g];
                            kv_reg[g * 4u + 0u] = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * v_sc;
                            kv_reg[g * 4u + 1u] = static_cast<float>(static_cast<int8_t>((w >> 8u) & 0xFFu)) * v_sc;
                            kv_reg[g * 4u + 2u] = static_cast<float>(static_cast<int8_t>((w >> 16u) & 0xFFu)) * v_sc;
                            kv_reg[g * 4u + 3u] = static_cast<float>(static_cast<int8_t>((w >> 24u) & 0xFFu)) * v_sc;
                        }
                    } else if constexpr (kEpl == 8u) {
                        const uint32_t w0 = s_V[kt][lane * 2u + 0u];
                        const uint32_t w1 = s_V[kt][lane * 2u + 1u];
                        kv_reg[0] = static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)) * v_sc;
                        kv_reg[1] = static_cast<float>(static_cast<int8_t>((w0 >> 8u) & 0xFFu)) * v_sc;
                        kv_reg[2] = static_cast<float>(static_cast<int8_t>((w0 >> 16u) & 0xFFu)) * v_sc;
                        kv_reg[3] = static_cast<float>(static_cast<int8_t>(w0 >> 24u)) * v_sc;
                        kv_reg[4] = static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)) * v_sc;
                        kv_reg[5] = static_cast<float>(static_cast<int8_t>((w1 >> 8u) & 0xFFu)) * v_sc;
                        kv_reg[6] = static_cast<float>(static_cast<int8_t>((w1 >> 16u) & 0xFFu)) * v_sc;
                        kv_reg[7] = static_cast<float>(static_cast<int8_t>(w1 >> 24u)) * v_sc;
                    } else if constexpr (kEpl == 4u) {
                        const uint32_t w0 = s_V[kt][lane];
                        kv_reg[0] = static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)) * v_sc;
                        kv_reg[1] = static_cast<float>(static_cast<int8_t>((w0 >> 8u) & 0xFFu)) * v_sc;
                        kv_reg[2] = static_cast<float>(static_cast<int8_t>((w0 >> 16u) & 0xFFu)) * v_sc;
                        kv_reg[3] = static_cast<float>(static_cast<int8_t>(w0 >> 24u)) * v_sc;
                    } else {
                        const uint32_t w0 = s_V[kt][lane >> 1u];
                        const uint32_t sh = (lane & 1u) * 16u;
                        kv_reg[0] = static_cast<float>(static_cast<int8_t>((w0 >> sh) & 0xFFu)) * v_sc;
                        kv_reg[1] = static_cast<float>(static_cast<int8_t>((w0 >> (sh + 8u)) & 0xFFu)) * v_sc;
                    }
                } else if constexpr (KV_DT == 5u) {
                    if constexpr (kEpl == 16u) {
                        kv_nvfp4_8_to_f32(s_V[kt][lane * 2u + 0u], kv_reg,      s_fp4);
                        kv_nvfp4_8_to_f32(s_V[kt][lane * 2u + 1u], kv_reg + 8u, s_fp4);
                    } else if constexpr (kEpl == 8u) {
                        kv_nvfp4_8_to_f32(s_V[kt][lane], kv_reg, s_fp4);
                    } else if constexpr (kEpl == 4u) {
                        const uint32_t pk = s_V[kt][lane >> 1u] >> ((lane & 1u) * 16u);
                        kv_nvfp4_4_to_f32(pk, kv_reg, s_fp4);
                    } else {
                        const uint32_t pk = s_V[kt][lane >> 2u] >> ((lane & 3u) * 8u);
                        kv_nvfp4_2_to_f32(pk, kv_reg, s_fp4);
                    }
                } else if constexpr (KV_DT == 1u) {
                    #pragma unroll
                    for (uint32_t p = 0u; p < (kEpl >> 1u); ++p) {
                        const uint32_t pk = s_V[kt][lane * (kEpl >> 1u) + p];
#if defined(__HIPCC__)
                        const float2 f2 = make_float2(kv_f16_to_f32(pk & 0xFFFFu), kv_f16_to_f32(pk >> 16u));
#else
                        const half2 h2 = *reinterpret_cast<const half2*>(&pk);
                        const float2 f2 = __half22float2(h2);
#endif
                        kv_reg[p * 2u + 0u] = f2.x;
                        kv_reg[p * 2u + 1u] = f2.y;
                    }
                } else {
                    #pragma unroll
                    for (uint32_t e = 0u; e < kEpl; ++e) {
                        kv_reg[e] = __uint_as_float(s_V[kt][d0 + e]);
                    }
                }

                const float p0_v = (KV_DT == 5u) ? (p0_w * s_veff[kt][d0 >> 4u]) : p0_w;
                const float p1_v = (KV_DT == 5u) ? (p1_w * s_veff[kt][d0 >> 4u]) : p1_w;
                #pragma unroll
                for (uint32_t e = 0u; e < kEpl; ++e) {
                    o0[e] = fmaf(o0[e], a0_w, p0_v * kv_reg[e]);
                    if constexpr (GQA_GT8) { if (has_h1) o1[e] = fmaf(o1[e], a1_w, p1_v * kv_reg[e]); }
                }
            }
        }
        __syncthreads();
    }

    auto store_head = [&](uint32_t h, const float* o_arr, float inv_l) {
        const std::size_t base = q_off + static_cast<std::size_t>(h) * HD + d0;
        float* dst = DirectOut + base;
        const float* gp = OutGate ? (OutGate + base) : nullptr;
        uint16_t* dst16 = OutF16 ? (OutF16 + base) : nullptr;
        float vals[kEpl];
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
            float v = o_arr[e] * inv_l;
            if (gp) {
                const float g = gp[e];
                v *= (1.0f / (1.0f + __expf(-g)));
            }
            dst[e] = v;
            vals[e] = v;
            if (dst16) {
#if defined(__HIPCC__)
                const __fp16 hv = static_cast<__fp16>(v);
                dst16[e] = *reinterpret_cast<const uint16_t*>(&hv);
#else
                const __half hv = __float2half_rn(v);
                dst16[e] = *reinterpret_cast<const uint16_t*>(&hv);
#endif
            }
        }
        if constexpr (EMIT_Q8) {
        if (OutQ8) {
            const std::size_t blk_base = (q_off + static_cast<std::size_t>(h) * HD) >> 5u;
            if constexpr (kEpl == 16u) {
                const uint32_t sl = lane & 1u;
                const uint32_t b_idx = lane >> 1u;
                float am = 0.0f;
                #pragma unroll
                for (uint32_t e = 0u; e < 16u; ++e) am = fmaxf(am, fabsf(vals[e]));
                am = fmaxf(am, attn_gqa_shfl_xor32(am, 1));
                const float d_sc = am * (1.0f / 127.0f);
                const float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
                int qv_arr[16];
                float qsum = 0.0f;
                #pragma unroll
                for (uint32_t e = 0u; e < 16u; ++e) {
                    int qv = (am > 0.0f) ? static_cast<int>(rintf(vals[e] * inv_d)) : 0;
                    if (qv > 127) qv = 127;
                    if (qv < -127) qv = -127;
                    qv_arr[e] = qv;
                    qsum += static_cast<float>(qv);
                }
                RadGgmlQ8_1* dst_blk = OutQ8 + blk_base + b_idx;
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint32_t pk = (static_cast<uint32_t>(qv_arr[g * 4u + 0u]) & 0xFFu)
                                      | ((static_cast<uint32_t>(qv_arr[g * 4u + 1u]) & 0xFFu) << 8u)
                                      | ((static_cast<uint32_t>(qv_arr[g * 4u + 2u]) & 0xFFu) << 16u)
                                      | ((static_cast<uint32_t>(qv_arr[g * 4u + 3u]) & 0xFFu) << 24u);
                    dst_blk->q[sl * 4u + g] = static_cast<int32_t>(pk);
                }
                const float qsum_hi = attn_gqa_shfl_xor32(qsum, 1);
                if (sl == 0u) {
                    dst_blk->d  = d_sc;
                    dst_blk->s0 = d_sc * qsum;
                    dst_blk->s1 = d_sc * qsum_hi;
                }
            } else if constexpr (kEpl == 8u) {
                const uint32_t sl = lane & 3u;
                const uint32_t b_idx = lane >> 2u;
                float am = 0.0f;
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) am = fmaxf(am, fabsf(vals[e]));
                am = fmaxf(am, attn_gqa_shfl_xor32(am, 2));
                am = fmaxf(am, attn_gqa_shfl_xor32(am, 1));
                const float d_sc = am * (1.0f / 127.0f);
                const float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
                int qv_arr[8];
                float qsum = 0.0f;
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    int qv = (am > 0.0f) ? static_cast<int>(rintf(vals[e] * inv_d)) : 0;
                    if (qv > 127) qv = 127;
                    if (qv < -127) qv = -127;
                    qv_arr[e] = qv;
                    qsum += static_cast<float>(qv);
                }
                RadGgmlQ8_1* dst_blk = OutQ8 + blk_base + b_idx;
                const uint32_t p0 = (static_cast<uint32_t>(qv_arr[0]) & 0xFFu)
                                  | ((static_cast<uint32_t>(qv_arr[1]) & 0xFFu) << 8u)
                                  | ((static_cast<uint32_t>(qv_arr[2]) & 0xFFu) << 16u)
                                  | ((static_cast<uint32_t>(qv_arr[3]) & 0xFFu) << 24u);
                const uint32_t p1 = (static_cast<uint32_t>(qv_arr[4]) & 0xFFu)
                                  | ((static_cast<uint32_t>(qv_arr[5]) & 0xFFu) << 8u)
                                  | ((static_cast<uint32_t>(qv_arr[6]) & 0xFFu) << 16u)
                                  | ((static_cast<uint32_t>(qv_arr[7]) & 0xFFu) << 24u);
                dst_blk->q[sl * 2u + 0u] = static_cast<int32_t>(p0);
                dst_blk->q[sl * 2u + 1u] = static_cast<int32_t>(p1);
                qsum += attn_gqa_shfl_xor32(qsum, 1);
                const float qsum_hi = attn_gqa_shfl_xor32(qsum, 2);
                if (sl == 0u) {
                    dst_blk->d  = d_sc;
                    dst_blk->s0 = d_sc * qsum;
                    dst_blk->s1 = d_sc * qsum_hi;
                }
            } else if constexpr (kEpl == 4u) {
                const uint32_t sl = lane & 7u;
                const uint32_t b_idx = lane >> 3u;
                float am = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
                am = fmaxf(am, attn_gqa_shfl_xor32(am, 4));
                am = fmaxf(am, attn_gqa_shfl_xor32(am, 2));
                am = fmaxf(am, attn_gqa_shfl_xor32(am, 1));
                const float d_sc = am * (1.0f / 127.0f);
                const float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
                int qv_arr[4];
                float qsum = 0.0f;
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    int qv = (am > 0.0f) ? static_cast<int>(rintf(vals[e] * inv_d)) : 0;
                    if (qv > 127) qv = 127;
                    if (qv < -127) qv = -127;
                    qv_arr[e] = qv;
                    qsum += static_cast<float>(qv);
                }
                RadGgmlQ8_1* dst_blk = OutQ8 + blk_base + b_idx;
                const uint32_t p0 = (static_cast<uint32_t>(qv_arr[0]) & 0xFFu)
                                  | ((static_cast<uint32_t>(qv_arr[1]) & 0xFFu) << 8u)
                                  | ((static_cast<uint32_t>(qv_arr[2]) & 0xFFu) << 16u)
                                  | ((static_cast<uint32_t>(qv_arr[3]) & 0xFFu) << 24u);
                dst_blk->q[sl] = static_cast<int32_t>(p0);
                qsum += attn_gqa_shfl_xor32(qsum, 2);
                qsum += attn_gqa_shfl_xor32(qsum, 1);
                const float qsum_hi = attn_gqa_shfl_xor32(qsum, 4);
                if (sl == 0u) {
                    dst_blk->d  = d_sc;
                    dst_blk->s0 = d_sc * qsum;
                    dst_blk->s1 = d_sc * qsum_hi;
                }
            } else if constexpr (kEpl == 2u) {
                const uint32_t sl = lane & 15u;
                const uint32_t b_idx = lane >> 4u;
                float am = fmaxf(fabsf(vals[0]), fabsf(vals[1]));
                am = fmaxf(am, attn_gqa_shfl_xor32(am, 8));
                am = fmaxf(am, attn_gqa_shfl_xor32(am, 4));
                am = fmaxf(am, attn_gqa_shfl_xor32(am, 2));
                am = fmaxf(am, attn_gqa_shfl_xor32(am, 1));
                const float d_sc = am * (1.0f / 127.0f);
                const float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
                int qv0 = (am > 0.0f) ? static_cast<int>(rintf(vals[0] * inv_d)) : 0;
                int qv1 = (am > 0.0f) ? static_cast<int>(rintf(vals[1] * inv_d)) : 0;
                if (qv0 > 127) qv0 = 127; else if (qv0 < -127) qv0 = -127;
                if (qv1 > 127) qv1 = 127; else if (qv1 < -127) qv1 = -127;
                const uint32_t p16 = (static_cast<uint32_t>(qv0) & 0xFFu)
                                   | ((static_cast<uint32_t>(qv1) & 0xFFu) << 8u);
                const uint32_t p16_hi = attn_gqa_shfl_xor32_u32(p16, 1);
                RadGgmlQ8_1* dst_blk = OutQ8 + blk_base + b_idx;
                if ((sl & 1u) == 0u) {
                    dst_blk->q[sl >> 1u] = static_cast<int32_t>(p16 | (p16_hi << 16u));
                }
                float qsum = static_cast<float>(qv0 + qv1);
                qsum += attn_gqa_shfl_xor32(qsum, 4);
                qsum += attn_gqa_shfl_xor32(qsum, 2);
                qsum += attn_gqa_shfl_xor32(qsum, 1);
                const float qsum_hi = attn_gqa_shfl_xor32(qsum, 8);
                if (sl == 0u) {
                    dst_blk->d  = d_sc;
                    dst_blk->s0 = d_sc * qsum;
                    dst_blk->s1 = d_sc * qsum_hi;
                }
            }
        }
        }
    };

    if (single_pass) {
        if (has_h0) store_head(h0, o0, (l0 > 0.0f) ? (1.0f / l0) : 0.0f);
        if constexpr (GQA_GT8) { if (has_h1) store_head(h1, o1, (l1 > 0.0f) ? (1.0f / l1) : 0.0f); }
        return;
    }

    constexpr float kLn2 = 0.6931471805599453f;
    if (has_h0) {
        const std::size_t slot0 = slot_off + static_cast<std::size_t>(h0) * num_splits + sp;
        if (lane == 0u) {
            PartialML[slot0 * 2u + 0u] = (l0 > 0.0f) ? (use_softcap ? m0 : (m0 * kLn2)) : -3.402823466e+38f;
            PartialML[slot0 * 2u + 1u] = l0;
        }
        if (l0 > 0.0f) {
            float* po0 = PartialO + slot0 * HD + d0;
            if constexpr (kEpl == 4u) {
                *reinterpret_cast<float4*>(po0) = make_float4(o0[0], o0[1], o0[2], o0[3]);
            } else if constexpr (kEpl == 8u) {
                float4* po4 = reinterpret_cast<float4*>(po0);
                po4[0] = make_float4(o0[0], o0[1], o0[2], o0[3]);
                po4[1] = make_float4(o0[4], o0[5], o0[6], o0[7]);
            } else if constexpr (kEpl == 16u) {
                float4* po4 = reinterpret_cast<float4*>(po0);
                po4[0] = make_float4(o0[0],  o0[1],  o0[2],  o0[3]);
                po4[1] = make_float4(o0[4],  o0[5],  o0[6],  o0[7]);
                po4[2] = make_float4(o0[8],  o0[9],  o0[10], o0[11]);
                po4[3] = make_float4(o0[12], o0[13], o0[14], o0[15]);
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < kEpl; ++e) po0[e] = o0[e];
            }
        }
    }
    if constexpr (GQA_GT8) if (has_h1) {
        const std::size_t slot1 = slot_off + static_cast<std::size_t>(h1) * num_splits + sp;
        if (lane == 0u) {
            PartialML[slot1 * 2u + 0u] = (l1 > 0.0f) ? (use_softcap ? m1 : (m1 * kLn2)) : -3.402823466e+38f;
            PartialML[slot1 * 2u + 1u] = l1;
        }
        if (l1 > 0.0f) {
            float* po1 = PartialO + slot1 * HD + d0;
            if constexpr (kEpl == 4u) {
                *reinterpret_cast<float4*>(po1) = make_float4(o1[0], o1[1], o1[2], o1[3]);
            } else if constexpr (kEpl == 8u) {
                float4* po4 = reinterpret_cast<float4*>(po1);
                po4[0] = make_float4(o1[0], o1[1], o1[2], o1[3]);
                po4[1] = make_float4(o1[4], o1[5], o1[6], o1[7]);
            } else if constexpr (kEpl == 16u) {
                float4* po4 = reinterpret_cast<float4*>(po1);
                po4[0] = make_float4(o1[0],  o1[1],  o1[2],  o1[3]);
                po4[1] = make_float4(o1[4],  o1[5],  o1[6],  o1[7]);
                po4[2] = make_float4(o1[8],  o1[9],  o1[10], o1[11]);
                po4[3] = make_float4(o1[12], o1[13], o1[14], o1[15]);
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < kEpl; ++e) po1[e] = o1[e];
            }
        }
    }

    if (!fused_direct) return;

    // Coherent atomic-finish Split-K reduction: last finishing split reduces & resets counter (0 extra launch!)
    __shared__ uint32_t s_is_last;
    __syncthreads();
#if defined(__HIPCC__)
    __threadfence();
    const uint32_t done_idx = qi * n_kv_heads + kv_h;
    if (tid == 0u) {
        const uint32_t old = __hip_atomic_fetch_add(&SplitDone[done_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_is_last = (old == num_splits - 1u) ? 1u : 0u;
        if (s_is_last) __hip_atomic_store(&SplitDone[done_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
#else
    __threadfence();
    const uint32_t done_idx = qi * n_kv_heads + kv_h;
    if (tid == 0u) {
        const uint32_t old = atomicAdd(&SplitDone[done_idx], 1u);
        s_is_last = (old == num_splits - 1u) ? 1u : 0u;
        if (s_is_last) SplitDone[done_idx] = 0u;
    }
#endif
    __syncthreads();
    if (!s_is_last) return;
#if defined(__HIPCC__)
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#endif
    auto reduce_head = [&](uint32_t h) {
        const std::size_t base_slot = slot_off + static_cast<std::size_t>(h) * num_splits;
        float ms[16], ls[16];
        float mg = -3.402823466e+38f;
        const float2* ml2 = reinterpret_cast<const float2*>(PartialML) + base_slot;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            const float2 ml = ml2[s];
            ms[s] = ml.x;
            ls[s] = ml.y;
            if (ml.y > 0.0f) mg = fmaxf(mg, ml.x);
        }
        float lg = 0.0f;
        float sc[16];
        for (uint32_t s = 0u; s < num_splits; ++s) {
            if (ls[s] > 0.0f) {
                sc[s] = __expf(ms[s] - mg);
                lg += ls[s] * sc[s];
            } else {
                sc[s] = 0.0f;
            }
        }
        float acc[kEpl];
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) acc[e] = 0.0f;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            if (sc[s] > 0.0f) {
                const float* ps = PartialO + (base_slot + s) * HD + d0;
                const float w = sc[s];
                if constexpr (kEpl == 4u) {
                    const float4 v = *reinterpret_cast<const float4*>(ps);
                    acc[0] = fmaf(v.x, w, acc[0]); acc[1] = fmaf(v.y, w, acc[1]);
                    acc[2] = fmaf(v.z, w, acc[2]); acc[3] = fmaf(v.w, w, acc[3]);
                } else if constexpr (kEpl == 8u) {
                    const float4 v0 = reinterpret_cast<const float4*>(ps)[0];
                    const float4 v1 = reinterpret_cast<const float4*>(ps)[1];
                    acc[0] = fmaf(v0.x, w, acc[0]); acc[1] = fmaf(v0.y, w, acc[1]);
                    acc[2] = fmaf(v0.z, w, acc[2]); acc[3] = fmaf(v0.w, w, acc[3]);
                    acc[4] = fmaf(v1.x, w, acc[4]); acc[5] = fmaf(v1.y, w, acc[5]);
                    acc[6] = fmaf(v1.z, w, acc[6]); acc[7] = fmaf(v1.w, w, acc[7]);
                } else if constexpr (kEpl == 16u) {
                    const float4* pv = reinterpret_cast<const float4*>(ps);
                    #pragma unroll
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        const float4 v = pv[g];
                        acc[g * 4u + 0u] = fmaf(v.x, w, acc[g * 4u + 0u]);
                        acc[g * 4u + 1u] = fmaf(v.y, w, acc[g * 4u + 1u]);
                        acc[g * 4u + 2u] = fmaf(v.z, w, acc[g * 4u + 2u]);
                        acc[g * 4u + 3u] = fmaf(v.w, w, acc[g * 4u + 3u]);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t e = 0u; e < kEpl; ++e) acc[e] = fmaf(ps[e], w, acc[e]);
                }
            }
        }
        store_head(h, acc, (lg > 0.0f) ? (1.0f / lg) : 0.0f);
    };
    if (has_h0) reduce_head(h0);
    if (has_h1) reduce_head(h1);
}
#endif

// 3. Split-K FlashDecoding Stage 2: grid = (n_heads)
__global__ void k_attention_reduce(const float* __restrict__ PartialO,
                                   const float* __restrict__ PartialML,
                                   float* __restrict__ O,
                                   uint32_t n_heads, uint32_t head_dim,
                                   uint32_t num_splits, uint32_t kv_dtype) {
    const uint32_t h  = blockIdx.x;
    const uint32_t qi = blockIdx.y;
    if (h >= n_heads) return;
    si_pdl_launch_dependents();
    si_pdl_wait();
    __shared__ float s_vec[512];
    __shared__ float s_m[64];
    __shared__ float s_l[64];
    __shared__ float s_scale[64];
    __shared__ float s_inv_l;
    __shared__ uint32_t s_direct_skip;
    const uint32_t tid = threadIdx.x;
    const uint32_t bdim = blockDim.x;
    const uint32_t row_h = qi * n_heads + h;
    const uint32_t base_slot = row_h * num_splits;
    const uint32_t eff_splits = (num_splits <= 64u) ? num_splits : 64u;

    // Coalesced load of PartialML[0..eff_splits-1] into LDS (supports up to 64 Split-K partitions!).
    for (uint32_t sp = tid; sp < eff_splits; sp += bdim) {
        const float2 ml = reinterpret_cast<const float2*>(PartialML)[base_slot + sp];
        s_m[sp] = ml.x;
        s_l[sp] = ml.y;
        if (sp == 0u) s_direct_skip = (ml.y < 0.0f) ? 1u : 0u;
    }
    __syncthreads();
    if (s_direct_skip) return;

    if (tid == 0u) {
        float mg = -3.402823466e+38f;
        for (uint32_t sp = 0u; sp < eff_splits; ++sp) {
            if (s_l[sp] > 0.0f) mg = fmaxf(mg, s_m[sp]);
        }
        float lg = 0.0f;
        for (uint32_t sp = 0u; sp < eff_splits; ++sp) {
            const float ls = s_l[sp];
            if (ls > 0.0f) {
                const float sc = __expf(s_m[sp] - mg);
                s_scale[sp] = sc;
                lg += ls * sc;
            } else {
                s_scale[sp] = 0.0f;
            }
        }
        s_inv_l = (lg > 0.0f) ? __frcp_rn(lg) : 0.0f;
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    const uint32_t o_base = row_h * head_dim;

    // Fast vectorized float4 path for standard KV formats (f32, f16, q8_0, nvfp4) with head_dim % 4 == 0:
    // For head_dim == 256, 64 threads cover the entire head in ONE float4 load per active split!
    if (kv_dtype != 3u && kv_dtype != 4u && (head_dim & 3u) == 0u && head_dim <= 512u) {
        const uint32_t hd4 = head_dim >> 2u;
        const float4* po4 = reinterpret_cast<const float4*>(PartialO);
        float4* o4 = reinterpret_cast<float4*>(O + o_base);
        if (tid < hd4) {
            float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const bool has1 = (tid + bdim) < hd4;
            for (uint32_t sp = 0u; sp < num_splits; ++sp) {
                const float sc = s_scale[sp];
                if (sc > 0.0f) {
                    const uint32_t p4_base = (base_slot + sp) * hd4;
                    const float4 v0 = po4[p4_base + tid];
                    acc0.x = fmaf(v0.x, sc, acc0.x);
                    acc0.y = fmaf(v0.y, sc, acc0.y);
                    acc0.z = fmaf(v0.z, sc, acc0.z);
                    acc0.w = fmaf(v0.w, sc, acc0.w);
                    if (has1) {
                        const float4 v1 = po4[p4_base + tid + bdim];
                        acc1.x = fmaf(v1.x, sc, acc1.x);
                        acc1.y = fmaf(v1.y, sc, acc1.y);
                        acc1.z = fmaf(v1.z, sc, acc1.z);
                        acc1.w = fmaf(v1.w, sc, acc1.w);
                    }
                }
            }
            o4[tid] = make_float4(acc0.x * inv_l, acc0.y * inv_l, acc0.z * inv_l, acc0.w * inv_l);
            if (has1) {
                o4[tid + bdim] = make_float4(acc1.x * inv_l, acc1.y * inv_l, acc1.z * inv_l, acc1.w * inv_l);
            }
        }
        return;
    }

    float o_acc[8];
    #pragma unroll
    for (uint32_t s = 0; s < 8u; ++s) o_acc[s] = 0.0f;

    for (uint32_t sp = 0; sp < num_splits; ++sp) {
        const float scale_s = s_scale[sp];
        if (scale_s > 0.0f) {
            const uint32_t po_base = (base_slot + sp) * head_dim;
            #pragma unroll
            for (uint32_t s = 0; s < 8u; ++s) {
                const uint32_t d = tid + s * bdim;
                if (d < head_dim) o_acc[s] = fmaf(PartialO[po_base + d], scale_s, o_acc[s]);
            }
        }
    }


    if ((kv_dtype == 3u || kv_dtype == 4u) && kv_is_pow2(head_dim)) {
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * bdim;
            if (d < head_dim) s_vec[d] = o_acc[s] * inv_l;
        }
        kv_fwht_shared(s_vec, tid, head_dim);
        const float inv_sq = rsqrtf(static_cast<float>(head_dim));
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * bdim;
            if (d < head_dim) {
                const float ov = s_vec[d] * inv_sq;
                O[o_base + d] = kv_i4r_sign_bit(d) ? -ov : ov;
            }
        }
    } else {
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * bdim;
            if (d < head_dim) O[o_base + d] = o_acc[s] * inv_l;
        }
    }
}

// 4. Fused in-place optional Q/K RMSNorm + RoPE: grid = (tokens, n_q_heads + n_kv_heads)
__global__ void k_qk_norm_rope(float* __restrict__ Q, float* __restrict__ K,
                               const float* __restrict__ QW, const float* __restrict__ KW,
                               uint32_t tokens, uint32_t n_q_heads, uint32_t n_kv_heads,
                               uint32_t head_dim, uint32_t pos_offset,
                               float theta, float eps, uint32_t flags, uint32_t rope_dim = 0u,
                               const uint32_t* __restrict__ d_pos = nullptr) {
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

    const bool weightless = (flags & 16u) != 0u;
    const bool skip_rope  = (flags & 32u) != 0u;
    const float* nw = is_q ? QW : KW;
    const bool do_norm = weightless || (is_q ? ((flags & 4u) != 0u && QW != nullptr)
                                             : ((flags & 8u) != 0u && KW != nullptr));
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
        for (uint32_t d = tid; d < head_dim; d += 64u) {
            const float w = nw ? (add_one ? (1.0f + nw[d]) : nw[d]) : 1.0f;
            s_head[d] = s_head[d] * inv_rms * w;
        }
    }
    if (skip_rope) {
        if (do_norm) {
            for (uint32_t d = tid; d < head_dim; d += 64u) ptr[d] = s_head[d];
        }
        return;
    }
    __syncthreads();

    if (theta <= 0.0f) {
        if (do_norm) {
            for (uint32_t d = tid; d < head_dim; d += 64u) ptr[d] = s_head[d];
        }
        return;
    }
    const uint32_t rot = (rope_dim > 0u && rope_dim <= head_dim) ? rope_dim : head_dim;
    const uint32_t half_d = rot >> 1u;
    const bool prop = ((flags & 128u) != 0u) && (rot < head_dim);
    const uint32_t freq_denom = prop ? head_dim : rot;
    const uint32_t pair_stride = (prop && neox) ? (head_dim >> 1u) : half_d;
    const uint32_t base_pos = d_pos ? *d_pos : pos_offset;
    const float pos = static_cast<float>(base_pos + tok);
    for (uint32_t i = tid; i < half_d; i += 64u) {
        const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(freq_denom));
        float sn, cs;
        sincosf(pos * freq, &sn, &cs);
        if (neox) {
            const float x0 = s_head[i];
            const float x1 = s_head[i + pair_stride];
            ptr[i]               = x0 * cs - x1 * sn;
            ptr[i + pair_stride] = x0 * sn + x1 * cs;
        } else {
            const float x0 = s_head[2u * i];
            const float x1 = s_head[2u * i + 1u];
            ptr[2u * i]      = x0 * cs - x1 * sn;
            ptr[2u * i + 1u] = x0 * sn + x1 * cs;
        }
    }
    if (prop && neox) {
        for (uint32_t i = half_d + tid; i < pair_stride; i += 64u) {
            ptr[i]               = s_head[i];
            ptr[i + pair_stride] = s_head[i + pair_stride];
        }
    } else if (rot < head_dim) {
        for (uint32_t d = rot + tid; d < head_dim; d += 64u) {
            ptr[d] = s_head[d];
        }
    }
}


// 4b. Fused Q/K RMSNorm + RoPE + Direct KV-Cache Quantize/Store (F32/F16/I8/NVFP4, Graph-Capturable!):
//     Grid = (tokens, n_q_heads + 2 * n_kv_heads), block = 64 threads.
//     Eliminates 1 kernel launch, 1 barrier, and the full K global DRAM write/read round-trip per layer!
__global__ void __launch_bounds__(64)
k_qk_norm_rope_kv_store(float* __restrict__ Q,
                        const float* __restrict__ K_src,
                        const float* __restrict__ V_src,
                        const float* __restrict__ QW,
                        const float* __restrict__ KW,
                        uint32_t* __restrict__ K_dst,
                        uint32_t* __restrict__ V_dst,
                        uint32_t tokens, uint32_t n_q_heads, uint32_t n_kv_heads,
                        uint32_t head_dim, uint32_t pos_offset,
                        float theta, float eps, uint32_t flags, uint32_t rope_dim,
                        uint32_t kv_dtype, const uint32_t* __restrict__ d_pos = nullptr) {
    const uint32_t tok = blockIdx.x;
    const uint32_t hh  = blockIdx.y;
    const uint32_t total_h = n_q_heads + 2u * n_kv_heads;
    if (tok >= tokens || hh >= total_h) return;
    si_pdl_launch_dependents();
    si_pdl_wait();

    __shared__ float s_head[512];
    __shared__ float s_red[64];
    __shared__ uint8_t s_fp8[32];

    const uint32_t tid = threadIdx.x;
    const uint32_t base_pos = d_pos ? *d_pos : pos_offset;
    const uint32_t dst_pos  = base_pos + tok;

    const bool weightless = (flags & 16u) != 0u;
    const bool skip_rope  = (flags & 32u) != 0u;
    const bool do_v_norm  = (flags & 64u) != 0u;

    if (hh < n_q_heads) {
        // Q head: optional RMSNorm + RoPE in-place
        float* ptr = Q + (static_cast<std::size_t>(tok) * n_q_heads + hh) * head_dim;
        const bool do_norm = weightless || ((flags & 4u) != 0u && QW != nullptr);
        const bool add_one = (flags & 2u) != 0u;
        const bool neox    = (flags & 1u) != 0u;

        float partial = 0.0f;
        for (uint32_t d = tid; d < head_dim; d += 64u) {
            const float v = ptr[d];
            s_head[d] = v;
            partial = fmaf(v, v, partial);
        }
        if (do_norm) {
            s_red[tid] = partial;
            __syncthreads();
            for (uint32_t st = 32u; st > 0; st >>= 1) {
                if (tid < st) s_red[tid] += s_red[tid + st];
                __syncthreads();
            }
            const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(head_dim) + eps);
            for (uint32_t d = tid; d < head_dim; d += 64u) {
                const float w = weightless ? 1.0f : (add_one ? (1.0f + QW[d]) : QW[d]);
                s_head[d] = s_head[d] * inv_rms * w;
            }
        }
        __syncthreads();

        if (theta <= 0.0f || skip_rope) {
            if (do_norm) {
                for (uint32_t d = tid; d < head_dim; d += 64u) ptr[d] = s_head[d];
            }
            return;
        }
        const uint32_t rot = (rope_dim > 0u && rope_dim <= head_dim) ? rope_dim : head_dim;
        const uint32_t half_d = rot >> 1u;
        const bool prop = ((flags & 128u) != 0u) && (rot < head_dim);
        const uint32_t freq_denom = prop ? head_dim : rot;
        const uint32_t pair_stride = (prop && neox) ? (head_dim >> 1u) : half_d;
        const float pos = static_cast<float>(dst_pos);
        for (uint32_t i = tid; i < half_d; i += 64u) {
            const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(freq_denom));
            float sn, cs;
            sincosf(pos * freq, &sn, &cs);
            if (neox) {
                const float x0 = s_head[i], x1 = s_head[i + pair_stride];
                ptr[i]               = x0 * cs - x1 * sn;
                ptr[i + pair_stride] = x0 * sn + x1 * cs;
            } else {
                const float x0 = s_head[2u * i], x1 = s_head[2u * i + 1u];
                ptr[2u * i]      = x0 * cs - x1 * sn;
                ptr[2u * i + 1u] = x0 * sn + x1 * cs;
            }
        }
        if (prop && neox) {
            for (uint32_t i = half_d + tid; i < pair_stride; i += 64u) {
                ptr[i]               = s_head[i];
                ptr[i + pair_stride] = s_head[i + pair_stride];
            }
        } else if (rot < head_dim) {
            for (uint32_t d = rot + tid; d < head_dim; d += 64u) ptr[d] = s_head[d];
        }
        return;
    }

    const bool is_v = (hh >= n_q_heads + n_kv_heads);
    const uint32_t kvh = is_v ? (hh - n_q_heads - n_kv_heads) : (hh - n_q_heads);
    const float* src = (is_v ? V_src : K_src) + (static_cast<std::size_t>(tok) * n_kv_heads + kvh) * head_dim;
    const uint32_t h_words = kv_head_words_dev(kv_dtype, head_dim);
    uint32_t* dst = (is_v ? V_dst : K_dst) + (static_cast<std::size_t>(dst_pos) * n_kv_heads + kvh) * h_words;

    if (!is_v) {
        // K head: optional RMSNorm + RoPE into s_head (zero write-back to K_src!)
        const bool do_norm = weightless || ((flags & 8u) != 0u && KW != nullptr);
        const bool add_one = (flags & 2u) != 0u;
        const bool neox    = (flags & 1u) != 0u;

        float partial = 0.0f;
        for (uint32_t d = tid; d < head_dim; d += 64u) {
            const float v = src[d];
            s_head[d] = v;
            partial = fmaf(v, v, partial);
        }
        if (do_norm) {
            s_red[tid] = partial;
            __syncthreads();
            for (uint32_t st = 32u; st > 0; st >>= 1) {
                if (tid < st) s_red[tid] += s_red[tid + st];
                __syncthreads();
            }
            const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(head_dim) + eps);
            for (uint32_t d = tid; d < head_dim; d += 64u) {
                const float w = weightless ? 1.0f : (add_one ? (1.0f + KW[d]) : KW[d]);
                s_head[d] = s_head[d] * inv_rms * w;
            }
        }
        __syncthreads();

        if (theta > 0.0f && !skip_rope) {
            const uint32_t rot = (rope_dim > 0u && rope_dim <= head_dim) ? rope_dim : head_dim;
            const uint32_t half_d = rot >> 1u;
            const bool prop = ((flags & 128u) != 0u) && (rot < head_dim);
            const uint32_t freq_denom = prop ? head_dim : rot;
            const uint32_t pair_stride = (prop && neox) ? (head_dim >> 1u) : half_d;
            const float pos = static_cast<float>(dst_pos);
            // Apply RoPE in-place in s_head (disjoint pairs, safe after __syncthreads!)
            for (uint32_t i = tid; i < half_d; i += 64u) {
                const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(freq_denom));
                float sn, cs;
                sincosf(pos * freq, &sn, &cs);
                if (neox) {
                    const float x0 = s_head[i], x1 = s_head[i + pair_stride];
                    s_head[i]               = x0 * cs - x1 * sn;
                    s_head[i + pair_stride] = x0 * sn + x1 * cs;
                } else {
                    const float x0 = s_head[2u * i], x1 = s_head[2u * i + 1u];
                    s_head[2u * i]      = x0 * cs - x1 * sn;
                    s_head[2u * i + 1u] = x0 * sn + x1 * cs;
                }
            }
            __syncthreads();
        }
    } else {
        float partial = 0.0f;
        for (uint32_t d = tid; d < head_dim; d += 64u) {
            const float v = src[d];
            s_head[d] = v;
            partial = fmaf(v, v, partial);
        }
        if (do_v_norm) {
            s_red[tid] = partial;
            __syncthreads();
            for (uint32_t st = 32u; st > 0; st >>= 1) {
                if (tid < st) s_red[tid] += s_red[tid + st];
                __syncthreads();
            }
            const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(head_dim) + eps);
            for (uint32_t d = tid; d < head_dim; d += 64u) s_head[d] *= inv_rms;
        }
        __syncthreads();
    }

    // Store s_head directly into KV cache (F32 / F16 / I8 / NVFP4)
    if (kv_dtype == 0u) {
        for (uint32_t d = tid; d < head_dim; d += 64u) dst[d] = __float_as_uint(s_head[d]);
        return;
    }
    if (kv_dtype == 1u) {
        const uint32_t half_hd = head_dim >> 1u;
        for (uint32_t i = tid; i < half_hd; i += 64u) {
            const uint32_t lo = kv_f32_to_f16(s_head[2u * i]);
            const uint32_t hi = kv_f32_to_f16(s_head[2u * i + 1u]);
            dst[i] = lo | (hi << 16u);
        }
        return;
    }

    // Compute per-head amax for I8 / NVFP4
    float am = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += 64u) am = fmaxf(am, fabsf(s_head[d]));
    s_red[tid] = am;
    __syncthreads();
    for (uint32_t st = 32u; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] = fmaxf(s_red[tid], s_red[tid + st]);
        __syncthreads();
    }
    const float amax = s_red[0];

    if (kv_dtype == 2u) {
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (tid == 0u) dst[0] = __float_as_uint(sc);
        const uint32_t n_words = (head_dim + 3u) >> 2u;
        for (uint32_t w = tid; w < n_words; w += 64u) {
            uint32_t pk = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t d = (w << 2u) + k;
                if (d < head_dim) {
                    const int q = min(127, max(-127, __float2int_rn(s_head[d] * inv)));
                    pk |= (static_cast<uint32_t>(q) & 0xFFu) << (k * 8u);
                }
            }
            dst[1u + w] = pk;
        }
        return;
    }

    if (kv_dtype == 5u) {
        const float head_scale = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 0.0f;
        if (tid == 0u) dst[0] = __float_as_uint(head_scale);
        const uint32_t n_blks = (head_dim + 15u) >> 4u;
        const uint32_t sc_w   = (n_blks + 3u) >> 2u;
        const uint32_t dat_w  = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
        const float inv_head_6 = (head_scale > 0.0f) ? (1.0f / (6.0f * head_scale)) : 0.0f;
        if (tid < n_blks) {
            const uint32_t d0 = tid << 4u;
            const uint32_t d1 = min(d0 + 16u, head_dim);
            float bam = 0.0f;
            for (uint32_t d = d0; d < d1; ++d) bam = fmaxf(bam, fabsf(s_head[d]));
            s_fp8[tid] = static_cast<uint8_t>(head_scale > 0.0f ? kv_f32_to_fp8_e4m3_pos(bam * inv_head_6) : 0u);
        }
        __syncthreads();
        for (uint32_t w = tid; w < sc_w; w += 64u) {
            uint32_t pk = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t b = (w << 2u) + k;
                if (b < n_blks) pk |= static_cast<uint32_t>(s_fp8[b]) << (k * 8u);
            }
            dst[1u + w] = pk;
        }
        for (uint32_t w = tid; w < dat_w; w += 64u) {
            const uint32_t d_base = w << 3u;
            const uint32_t b = d_base >> 4u;
            const float eff_s = (b < n_blks) ? (head_scale * kv_fp8_e4m3_pos_to_f32(s_fp8[b])) : 0.0f;
            const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;
            uint32_t pk = 0u;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t d0 = d_base + (p << 1u);
                const float v0 = (d0 < head_dim) ? (s_head[d0] * inv_s) : 0.0f;
                const float v1 = (d0 + 1u < head_dim) ? (s_head[d0 + 1u] * inv_s) : 0.0f;
                pk |= kv_f32x2_to_fp4_e2m1x2(v0, v1) << (p * 8u);
            }
            dst[1u + sc_w + w] = pk;
        }
    }
}

// 5. On-device GPU KV quantize/rotate/store (F32/F16/I8/I4R/I6R) — zero host round-trips!
//    Grid = (seq_q * n_kv_heads, 2), block = 64 threads.
__global__ void k_kv_store(const float* __restrict__ KSrc, const float* __restrict__ VSrc,
                           uint32_t* __restrict__ KDst, uint32_t* __restrict__ VDst,
                           uint32_t seq_q, uint32_t n_kv_heads, uint32_t head_dim,
                           uint32_t dst_pos_offset, uint32_t kv_dtype,
                           const uint32_t* __restrict__ d_pos = nullptr) {
    const uint32_t head_lin = blockIdx.x;
    const uint32_t is_v = blockIdx.y;
    if (head_lin >= seq_q * n_kv_heads || is_v > 1u) return;

    __shared__ float s_vec[512];
    __shared__ float s_red[64];

    const uint32_t tid = threadIdx.x;
    const float* src = (is_v == 0u ? KSrc : VSrc) + static_cast<std::size_t>(head_lin) * head_dim;
    const uint32_t t = head_lin / n_kv_heads;
    const uint32_t h = head_lin % n_kv_heads;
    const uint32_t h_words = kv_head_words_dev(kv_dtype, head_dim);
    const uint32_t base_pos = d_pos ? *d_pos : dst_pos_offset;
    uint32_t* dst = (is_v == 0u ? KDst : VDst) + static_cast<std::size_t>((base_pos + t) * n_kv_heads + h) * h_words;

    if (kv_dtype == 0u) {
        for (uint32_t d = tid; d < head_dim; d += 64u) dst[d] = __float_as_uint(src[d]);
        return;
    }
    if (kv_dtype == 1u) {
        const uint32_t half_d = head_dim >> 1u;
        for (uint32_t w = tid; w < half_d; w += 64u) {
            const uint32_t h0 = kv_f32_to_f16(src[w << 1u]);
            const uint32_t h1 = kv_f32_to_f16(src[(w << 1u) + 1u]);
            dst[w] = h0 | (h1 << 16u);
        }
        return;
    }

    const bool is_rot = (kv_dtype == 3u || kv_dtype == 4u);
    for (uint32_t d = tid; d < head_dim; d += 64u) {
        float v = src[d];
        if (is_rot && kv_is_pow2(head_dim) && kv_i4r_sign_bit(d)) v = -v;
        s_vec[d] = v;
    }
    if (is_rot && kv_is_pow2(head_dim)) {
        kv_fwht_shared(s_vec, tid, head_dim);
        const float inv_sq = rsqrtf(static_cast<float>(head_dim));
        for (uint32_t d = tid; d < head_dim; d += 64u) s_vec[d] *= inv_sq;
    }
    __syncthreads();

    float am = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += 64u) am = fmaxf(am, fabsf(s_vec[d]));
    s_red[tid] = am;
    __syncthreads();
    for (uint32_t st = 32u; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] = fmaxf(s_red[tid], s_red[tid + st]);
        __syncthreads();
    }
    const float amax = s_red[0];

    if (kv_dtype == 2u) {
        const float scale = amax / 127.0f;
        const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        if (tid == 0) dst[0] = __float_as_uint(scale);
        const uint32_t n_words = (head_dim + 3u) >> 2u;
        for (uint32_t w = tid; w < n_words; w += 64u) {
            uint32_t pk = 0u;
            for (uint32_t b = 0; b < 4u; ++b) {
                const uint32_t d = (w << 2u) + b;
                int q = 0;
                if (d < head_dim) {
                    const float fv = s_vec[d] * inv;
                    q = static_cast<int>(rintf(fv));
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                }
                pk |= (static_cast<uint32_t>(q) & 0xFFu) << (b * 8u);
            }
            dst[1u + w] = pk;
        }
        return;
    }

    if (kv_dtype == 5u) {
        // NVFP4: per-head FP32 scale + per-16-elem FP8 E4M3 micro-scales + FP4 E2M1 nibbles!
        const float head_scale = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 0.0f;
        if (tid == 0) dst[0] = __float_as_uint(head_scale);
        const uint32_t n_blks = (head_dim + 15u) >> 4u;
        const uint32_t sc_w   = (n_blks + 3u) >> 2u;
        const uint32_t dat_w  = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
        const float inv_head_6 = (head_scale > 0.0f) ? (1.0f / (6.0f * head_scale)) : 0.0f;

        __shared__ uint8_t s_fp8[32];  // up to head_dim = 512 (32 blocks of 16)
        if (tid < n_blks) {
            const uint32_t d0 = tid << 4u;
            const uint32_t d1 = min(d0 + 16u, head_dim);
            float bam = 0.0f;
            for (uint32_t d = d0; d < d1; ++d) bam = fmaxf(bam, fabsf(s_vec[d]));
            s_fp8[tid] = static_cast<uint8_t>(head_scale > 0.0f ? kv_f32_to_fp8_e4m3_pos(bam * inv_head_6) : 0u);
        }
        __syncthreads();

        for (uint32_t w = tid; w < sc_w; w += 64u) {
            uint32_t pk = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t b = (w << 2u) + k;
                if (b < n_blks) pk |= static_cast<uint32_t>(s_fp8[b]) << (k * 8u);
            }
            dst[1u + w] = pk;
        }
        for (uint32_t w = tid; w < dat_w; w += 64u) {
            const uint32_t d_base = w << 3u;
            const uint32_t b = d_base >> 4u;
            const float eff_s = (b < n_blks) ? (head_scale * kv_fp8_e4m3_pos_to_f32(s_fp8[b])) : 0.0f;
            const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;
            uint32_t pk = 0u;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t d0 = d_base + (p << 1u);
                const float v0 = (d0 < head_dim) ? (s_vec[d0] * inv_s) : 0.0f;
                const float v1 = (d0 + 1u < head_dim) ? (s_vec[d0 + 1u] * inv_s) : 0.0f;
                pk |= kv_f32x2_to_fp4_e2m1x2(v0, v1) << (p * 8u);
            }
            dst[1u + sc_w + w] = pk;
        }
        return;
    }

    const bool is_6bit = (kv_dtype == 4u);
    const float q_min = is_6bit ? -32.0f : -8.0f;
    const float q_max = is_6bit ?  31.0f :  7.0f;
    const float s_max = is_6bit ? 2048.0f : 8192.0f;
    float best_s = 0.0f;
    float best_err = 3.402823466e+38f;
    for (uint32_t c = 0; c < 16u; ++c) {
        const float mult = is_6bit ? (static_cast<float>(128u - c) / 4032.0f)
                                   : (static_cast<float>(32u - c) / 240.0f);
        const float s = fminf(amax * mult, s_max);
        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        float err = 0.0f;
        for (uint32_t d = tid; d < head_dim; d += 64u) {
            float diff = -s_vec[d];
            if (s > 0.0f) {
                const float q = fminf(fmaxf(floorf(s_vec[d] * inv), q_min), q_max);
                diff = fmaf(q + 0.5f, s, -s_vec[d]);
            }
            err = fmaf(diff, diff, err);
        }
        s_red[tid] = err;
        __syncthreads();
        for (uint32_t st = 32u; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] += s_red[tid + st];
            __syncthreads();
        }
        if (c == 0u || s_red[0] < best_err) {
            best_err = s_red[0];
            best_s = s;
        }
    }

    if (tid == 0) dst[0] = __float_as_uint(best_s);
    const float inv = (best_s > 0.0f) ? (1.0f / best_s) : 0.0f;
    const int bias = is_6bit ? 32 : 8;
    const uint32_t lo_w = (((head_dim + 1u) >> 1u) + 3u) >> 2u;

    for (uint32_t w = tid; w < lo_w; w += 64u) {
        uint32_t pk = 0u;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t d = (w << 3u) + j;
            uint32_t u = 0u;
            if (d < head_dim) {
                const int q = (best_s > 0.0f)
                    ? static_cast<int>(fminf(fmaxf(floorf(s_vec[d] * inv), q_min), q_max)) : 0;
                u = static_cast<uint32_t>(q + bias);
            }
            pk |= (u & 0x0Fu) << (j * 4u);
        }
        dst[1u + w] = pk;
    }
    if (is_6bit) {
        const uint32_t hi_w = (((head_dim + 3u) >> 2u) + 3u) >> 2u;
        for (uint32_t w = tid; w < hi_w; w += 64u) {
            uint32_t pk = 0u;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint32_t d = (w << 4u) + j;
                uint32_t u = 0u;
                if (d < head_dim) {
                    const int q = (best_s > 0.0f)
                        ? static_cast<int>(fminf(fmaxf(floorf(s_vec[d] * inv), q_min), q_max)) : 0;
                    u = static_cast<uint32_t>(q + bias);
                }
                pk |= ((u >> 4u) & 0x03u) << (j * 2u);
            }
            dst[1u + lo_w + w] = pk;
        }
    }
}

// 6. FlashAttention-2 Tiled Prefill (Br=4 query rows x Bc=8 shared KV tiles, 4x less KV DRAM traffic!)
//    Grid = ((seq_q + 3)/4, n_heads), block = (32, 4).
__global__ void k_attention_prefill(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                                    const uint32_t* __restrict__ V, float* __restrict__ O,
                                    uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                                    uint32_t n_kv_heads, uint32_t head_dim, uint32_t pos_offset,
                                    float scale, uint32_t causal, uint32_t sliding_window,
                                    float logit_softcap, uint32_t kv_dtype,
                                    const uint32_t* __restrict__ d_pos = nullptr) {
    const uint32_t lane = threadIdx.x;
    const uint32_t ly   = threadIdx.y;
    const uint32_t tid  = ly * 32u + lane;
    const uint32_t q0   = blockIdx.x * 4u;
    const uint32_t h    = blockIdx.y;
    if (q0 >= seq_q || h >= n_heads) return;
    if (d_pos != nullptr) {
        pos_offset = *d_pos;
        seq_kv = pos_offset + seq_q;
    }

    __shared__ float s_K[8][256];
    __shared__ float s_V[8][256];
    __shared__ float s_qrot[4][256];

    const uint32_t tq = q0 + ly;
    const bool q_valid = (tq < seq_q);
    const uint32_t kv_h = h / (n_heads / n_kv_heads);
    const uint32_t q_base = (tq * n_heads + h) * head_dim;
    const bool is_rot = (kv_dtype == 3u || kv_dtype == 4u) && kv_is_pow2(head_dim);

    float q_reg[8];
    float o_acc[8];
    #pragma unroll
    for (uint32_t s = 0; s < 8u; ++s) o_acc[s] = 0.0f;

    if (is_rot) {
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = lane + s * 32u;
            if (d < head_dim) {
                const float qv = q_valid ? Q[q_base + d] : 0.0f;
                s_qrot[ly][d] = kv_i4r_sign_bit(d) ? -qv : qv;
            }
        }
        for (uint32_t stride = 1u; stride < head_dim; stride <<= 1u) {
            __syncthreads();
            const uint32_t pairs = head_dim >> 1u;
            for (uint32_t p = lane; p < pairs; p += 32u) {
                const uint32_t i0 = (p / stride) * (stride << 1u) + (p % stride);
                const uint32_t i1 = i0 + stride;
                const float a = s_qrot[ly][i0], b = s_qrot[ly][i1];
                s_qrot[ly][i0] = a + b;
                s_qrot[ly][i1] = a - b;
            }
        }
        __syncthreads();
        const float inv_sq = rsqrtf(static_cast<float>(head_dim));
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = lane + s * 32u;
            q_reg[s] = (q_valid && d < head_dim) ? (s_qrot[ly][d] * inv_sq) : 0.0f;
        }
    } else {
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = lane + s * 32u;
            q_reg[s] = (q_valid && d < head_dim) ? Q[q_base + d] : 0.0f;
        }
    }

    const uint32_t q_last = min(seq_q - 1u, q0 + 3u);
    const uint32_t wg_max_kv = causal ? min(seq_kv, pos_offset + q_last + 1u) : seq_kv;
    const uint32_t my_max_kv = causal ? min(seq_kv, pos_offset + tq + 1u) : seq_kv;
    const uint32_t my_min_kv = (sliding_window > 0u && my_max_kv > sliding_window) ? (my_max_kv - sliding_window) : 0u;
    const uint32_t q0_max = causal ? min(seq_kv, pos_offset + q0 + 1u) : seq_kv;
    const uint32_t wg_min_kv = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

    const uint32_t h_words = kv_head_words_dev(kv_dtype, head_dim);
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;

    for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 8u) {
        const uint32_t tile_n = min(8u, wg_max_kv - t0);
        const uint32_t total_elems = tile_n * head_dim;
        for (uint32_t idx = tid; idx < total_elems; idx += 128u) {
            const uint32_t kt = idx / head_dim;
            const uint32_t d  = idx % head_dim;
            const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
            const float k_sc = (kv_dtype >= 2u) ? __uint_as_float(K[kv_base_w]) : 1.0f;
            const float v_sc = (kv_dtype >= 2u) ? __uint_as_float(V[kv_base_w]) : 1.0f;
            s_K[kt][d] = kv_load_elem(K, kv_base_w, d, head_dim, kv_dtype, k_sc);
            s_V[kt][d] = kv_load_elem(V, kv_base_w, d, head_dim, kv_dtype, v_sc);
        }
        __syncthreads();

        for (uint32_t kt = 0; kt < tile_n; ++kt) {
            const uint32_t tk = t0 + kt;
            const bool active = q_valid && (tk >= my_min_kv) && (tk < my_max_kv);
            float partial = 0.0f;
            if (active) {
                #pragma unroll
                for (uint32_t s = 0; s < 8u; ++s) {
                    const uint32_t d = lane + s * 32u;
                    if (d < head_dim) partial = fmaf(q_reg[s], s_K[kt][d], partial);
                }
            }
#if defined(__CUDACC__)
            partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 16);
            partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 8);
            partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 4);
            partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 2);
            partial += __shfl_xor_sync(0xFFFFFFFFu, partial, 1);
#elif defined(__HIPCC__)
            partial += __shfl_xor(partial, 16, 32);
            partial += __shfl_xor(partial, 8, 32);
            partial += __shfl_xor(partial, 4, 32);
            partial += __shfl_xor(partial, 2, 32);
            partial += __shfl_xor(partial, 1, 32);
#endif
            if (active) {
                float score = partial * scale;
                if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
                const float m_new = fmaxf(m_run, score);
                const float alpha = expf(m_run - m_new);
                const float p = expf(score - m_new);
                l_run = l_run * alpha + p;
                #pragma unroll
                for (uint32_t s = 0; s < 8u; ++s) {
                    const uint32_t d = lane + s * 32u;
                    if (d < head_dim) o_acc[s] = fmaf(o_acc[s], alpha, p * s_V[kt][d]);
                }
                m_run = m_new;
            }
        }
        __syncthreads();
    }

    const float inv_l = l_run > 0.0f ? (1.0f / l_run) : 0.0f;
    if (is_rot) {
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = lane + s * 32u;
            if (d < head_dim) s_qrot[ly][d] = q_valid ? (o_acc[s] * inv_l) : 0.0f;
        }
        for (uint32_t stride = 1u; stride < head_dim; stride <<= 1u) {
            __syncthreads();
            const uint32_t pairs = head_dim >> 1u;
            for (uint32_t p = lane; p < pairs; p += 32u) {
                const uint32_t i0 = (p / stride) * (stride << 1u) + (p % stride);
                const uint32_t i1 = i0 + stride;
                const float a = s_qrot[ly][i0], b = s_qrot[ly][i1];
                s_qrot[ly][i0] = a + b;
                s_qrot[ly][i1] = a - b;
            }
        }
        __syncthreads();
        const float inv_sq = rsqrtf(static_cast<float>(head_dim));
        if (q_valid) {
            for (uint32_t s = 0; s < 8u; ++s) {
                const uint32_t d = lane + s * 32u;
                if (d < head_dim) {
                    const float ov = s_qrot[ly][d] * inv_sq;
                    O[q_base + d] = kv_i4r_sign_bit(d) ? -ov : ov;
                }
            }
        }
    } else if (q_valid) {
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = lane + s * 32u;
            if (d < head_dim) O[q_base + d] = o_acc[s] * inv_l;
        }
    }
}

// 7. Tensor Core FlashAttention-2 Prefill (sm_80..sm_120 Blackwell):
//    Br=32 query rows x Bc=32 KV tile using inline PTX mma.sync.aligned.m16n8k16.f32.f16.f16.f32!
//    - 8x fewer KV DRAM loads than Br=4 scalar prefill
//    - Exact known register ownership -> O rescaling stays 100% in registers (zero s_O smem!)
//    - Supports F32, F16, I8, and NVFP4 KV caches, GQA, causal, sliding window, and logit softcap!
#if defined(__CUDACC__)
__device__ __forceinline__ uint32_t fa2_pack_h2(half a, half b) {
    uint32_t r;
    const half2 h2 = __halves2half2(a, b);
    memcpy(&r, &h2, sizeof(r));
    return r;
}

__device__ __forceinline__ void fa2_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void fa2_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
#else
    (void)r0; (void)r1; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void fa2_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
#else
    (void)r0; (void)r1; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void fa2_mma_m16n8k32_s8(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                                    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void fa2_mma_m16n8k32_u8s8(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                                      uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                      uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void fa2_mma_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}
#endif

template <uint32_t HD, uint32_t KV_DT_SPEC = 255u>
#if defined(__HIPCC__)
__global__ void __launch_bounds__(128, 2)
#else
__global__ void __launch_bounds__(256)
#endif
k_attention_prefill_wmma(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                         const uint32_t* __restrict__ V, float* __restrict__ O,
                         uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                         uint32_t n_kv_heads, uint32_t pos_offset,
                         float scale, uint32_t causal, uint32_t sliding_window,
                         float logit_softcap, uint32_t kv_dtype) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint32_t kLdm      = HD + 8u;
    constexpr uint32_t kQuarterD = HD >> 2u;       // 16 / 32 / 64 cols per wx warp
    constexpr uint32_t kNTiles   = kQuarterD >> 3u; // 2 / 4 / 8 m16n8 tiles per warp (half the regs!)

    const uint32_t tid     = threadIdx.x;       // 0..255 (8 warps!)
    const uint32_t warp    = tid >> 5u;         // 0..7
    const uint32_t lane    = tid & 31u;         // 0..31
    const uint32_t groupID = lane >> 2u;        // 0..7
    const uint32_t tid4    = lane & 3u;         // 0..3
    const uint32_t wy      = warp >> 2u;        // 0..1 -> 16 Q rows
    const uint32_t wx      = warp & 3u;         // 0..3 -> 8 K cols / HD/4 V cols

    const uint32_t q0 = blockIdx.x * 32u;
    const uint32_t h  = blockIdx.y;
    if (q0 >= seq_q || h >= n_heads) return;

    const uint32_t kv_h    = h / (n_heads / n_kv_heads);
    const uint32_t h_words = kv_head_words_dev(kv_dtype, HD);

    __shared__ alignas(16) half  s_Q[32][kLdm];
    __shared__ alignas(16) half  s_KV[32][kLdm];
    __shared__ alignas(16) float s_S[32][36];
    __shared__ alignas(16) half  s_P[32][40];
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_alpha[32];
    __shared__ float s_fp4[16];

    if (tid < 16u) {
        s_fp4[tid] = kv_fp4_e2m1_to_f32(tid);
    }

    // 1. Load Q[q0..q0+31, 0..HD-1] -> s_Q[32][kLdm] using 256 threads + vectorized half2 stores!
    {
        constexpr uint32_t kPairs = 32u * (HD >> 1u);
        for (uint32_t idx = tid; idx < kPairs; idx += 256u) {
            const uint32_t r = idx / (HD >> 1u);
            const uint32_t d = (idx % (HD >> 1u)) << 1u;
            const uint32_t tq = q0 + r;
            half2 hv = __floats2half2_rn(0.0f, 0.0f);
            if (tq < seq_q) {
                const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD + d;
                hv = __floats2half2_rn(qp[0], qp[1]);
            }
            *reinterpret_cast<half2*>(&s_Q[r][d]) = hv;
        }
    }
    if (tid < 32u) {
        s_m[tid] = -3.402823466e+38f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[kNTiles][4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    const uint32_t q_last    = min(seq_q - 1u, q0 + 31u);
    const uint32_t wg_max_kv = causal ? min(seq_kv, pos_offset + q_last + 1u) : seq_kv;
    const uint32_t q0_max    = causal ? min(seq_kv, pos_offset + q0 + 1u) : seq_kv;
    const uint32_t wg_min_kv = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

    auto load_kv_tile = [&](const uint32_t* Src, uint32_t t0, uint32_t tile_n) {
        // 8 warps cooperatively load 32 rows (4 rows per warp), warp-broadcasting per-row scale ONCE!
        if (kv_dtype == 2u) {
            constexpr uint32_t kWordsPerRow = HD >> 2u;  // 16, 32, or 64
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                float sc = 0.0f;
                if (lane == 0u) sc = __uint_as_float(Src[kv_base_w]);
                sc = __shfl_sync(0xFFFFFFFFu, sc, 0);
                const uint32_t* rp = Src + kv_base_w + 1u;
                #pragma unroll
                for (uint32_t w = lane; w < kWordsPerRow; w += 32u) {
                    const uint32_t pk = rp[w];
                    const float v0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * sc;
                    const float v1 = static_cast<float>(static_cast<int8_t>((pk >> 8u) & 0xFFu)) * sc;
                    const float v2 = static_cast<float>(static_cast<int8_t>((pk >> 16u) & 0xFFu)) * sc;
                    const float v3 = static_cast<float>(static_cast<int8_t>(pk >> 24u)) * sc;
                    *reinterpret_cast<half2*>(&s_KV[kt][(w << 2u) + 0u]) = __floats2half2_rn(v0, v1);
                    *reinterpret_cast<half2*>(&s_KV[kt][(w << 2u) + 2u]) = __floats2half2_rn(v2, v3);
                }
            }
        } else if (kv_dtype == 0u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const float2* rp = reinterpret_cast<const float2*>(Src + kv_base_w);
                #pragma unroll
                for (uint32_t p = lane; p < kPairsPerRow; p += 32u) {
                    const float2 f2 = rp[p];
                    *reinterpret_cast<half2*>(&s_KV[kt][p << 1u]) = __floats2half2_rn(f2.x, f2.y);
                }
            }
        } else if (kv_dtype == 1u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const uint32_t* rp = Src + kv_base_w;
                #pragma unroll
                for (uint32_t p = lane; p < kPairsPerRow; p += 32u) {
                    *reinterpret_cast<uint32_t*>(&s_KV[kt][p << 1u]) = rp[p];
                }
            }
        } else if (kv_dtype == 5u) {
            constexpr uint32_t kWordsPerRow = HD >> 3u;
            constexpr uint32_t kScW = (((HD + 15u) >> 4u) + 3u) >> 2u;
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                float sc = 0.0f;
                if (lane == 0u) sc = __uint_as_float(Src[kv_base_w]);
                sc = __shfl_sync(0xFFFFFFFFu, sc, 0);
                const uint32_t* scp = Src + kv_base_w + 1u;
                const uint32_t* rp  = Src + kv_base_w + 1u + kScW;
                #pragma unroll
                for (uint32_t w = lane; w < kWordsPerRow; w += 32u) {
                    const uint32_t blk = w >> 1u;
                    const uint32_t fp8 = (scp[blk >> 2u] >> ((blk & 3u) * 8u)) & 0xFFu;
                    const float eff_s  = sc * kv_fp8_e4m3_pos_to_f32(fp8);
                    const uint32_t pk  = rp[w];
                    const uint32_t d0  = w << 3u;
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
                    uint32_t h0, h1, h2, h3;
                    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
                        "cvt.u8.u32 b0, %4; cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
                        "bfe.u32 %1, %4, 8, 8; cvt.u8.u32 b1, %1; cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
                        "bfe.u32 %2, %4, 16, 8; cvt.u8.u32 b2, %2; cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
                        "bfe.u32 %3, %4, 24, 8; cvt.u8.u32 b3, %3; cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
                        : "=&r"(h0), "=&r"(h1), "=&r"(h2), "=r"(h3) : "r"(pk));
                    const half2 hs = __float2half2_rn(eff_s);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 0u]) = __hmul2(*reinterpret_cast<const half2*>(&h0), hs);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 2u]) = __hmul2(*reinterpret_cast<const half2*>(&h1), hs);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 4u]) = __hmul2(*reinterpret_cast<const half2*>(&h2), hs);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 6u]) = __hmul2(*reinterpret_cast<const half2*>(&h3), hs);
#else
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 0u]) = __floats2half2_rn(
                        s_fp4[pk & 0x0Fu] * eff_s, s_fp4[(pk >> 4u) & 0x0Fu] * eff_s);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 2u]) = __floats2half2_rn(
                        s_fp4[(pk >> 8u) & 0x0Fu] * eff_s, s_fp4[(pk >> 12u) & 0x0Fu] * eff_s);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 4u]) = __floats2half2_rn(
                        s_fp4[(pk >> 16u) & 0x0Fu] * eff_s, s_fp4[(pk >> 20u) & 0x0Fu] * eff_s);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 6u]) = __floats2half2_rn(
                        s_fp4[(pk >> 24u) & 0x0Fu] * eff_s, s_fp4[(pk >> 28u) & 0x0Fu] * eff_s);
#endif
                }
            }
        } else {
            const uint32_t total_e = tile_n * HD;
            for (uint32_t idx = tid; idx < total_e; idx += 256u) {
                const uint32_t kt = idx / HD;
                const uint32_t d  = idx % HD;
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const float sc = __uint_as_float(Src[kv_base_w]);
                s_KV[kt][d] = __float2half(kv_load_elem(Src, kv_base_w, d, HD, kv_dtype, sc));
            }
        }
        if (tile_n < 32u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            for (uint32_t kt = tile_n + warp; kt < 32u; kt += 8u) {
                for (uint32_t p = lane; p < kPairsPerRow; p += 32u) {
                    *reinterpret_cast<half2*>(&s_KV[kt][p << 1u]) = z2;
                }
            }
        }
    };

    const uint32_t m_base_w = wy * 16u;
    const uint32_t r0_w = m_base_w + groupID;
    const uint32_t r1_w = r0_w + 8u;
    const uint32_t a_ld_row = m_base_w + (lane & 15u);
    const uint32_t a_ld_col_off = (lane >> 4u) << 3u;
    const uint32_t k_ld_row = wx * 8u + (lane & 7u);
    const uint32_t k_ld_col_off = ((lane >> 3u) & 1u) << 3u;

    constexpr float kLog2E = 1.4426950408889634f;
    const bool use_softcap = (logit_softcap > 0.0f);
    const float scale_l2 = use_softcap ? scale : (scale * kLog2E);

    for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 32u) {
        const uint32_t tile_n = min(32u, wg_max_kv - t0);

        // 2. Load K tile into s_KV[32][kLdm]
        load_kv_tile(K, t0, tile_n);
        __syncthreads();

        // 3. Tensor Core S[32][32] = Q[32][HD] @ K[32][HD]^T using ldmatrix.x4 + ldmatrix.x2!
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        #pragma unroll
        for (uint32_t kk = 0u; kk < HD; kk += 16u) {
            uint32_t a0, a1, a2, a3, b0, b1;
            fa2_ldmatrix_x4(a0, a1, a2, a3, &s_Q[a_ld_row][kk + a_ld_col_off]);
            fa2_ldmatrix_x2(b0, b1, &s_KV[k_ld_row][kk + k_ld_col_off]);
            fa2_mma_m16n8k16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1);
        }

        const uint32_t sc0 = wx * 8u + (tid4 << 1u);
        s_S[r0_w][sc0 + 0u] = s00;
        s_S[r0_w][sc0 + 1u] = s01;
        s_S[r1_w][sc0 + 0u] = s02;
        s_S[r1_w][sc0 + 1u] = s03;
        __syncthreads();

        // 4. Online Softmax over s_S[32][32]: fast unmasked interior tile path + exp2f!
        const bool tile_fully_unmasked =
            (tile_n == 32u) && (q0 + 32u <= seq_q) && !use_softcap &&
            (!causal || (t0 + 32u <= pos_offset + q0 + 1u)) &&
            (sliding_window == 0u || (pos_offset + q_last + 1u <= sliding_window) ||
             (t0 >= pos_offset + q_last + 1u - sliding_window));

        if (tile_fully_unmasked) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t r = warp * 4u + i;
                const float score = s_S[r][lane] * scale_l2;
                float rmax = score;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 16));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
                const float m_old = s_m[r];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old > -1.0e30f) ? exp2f(m_old - m_new) : 0.0f;
                const float p = exp2f(score - m_new);
                float rsum = p;
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 16);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 8);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                s_P[r][lane] = __float2half(p);
                if (lane == 0u) {
                    s_m[r]     = m_new;
                    s_l[r]     = s_l[r] * alpha + rsum;
                    s_alpha[r] = alpha;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t r  = warp * 4u + i;
                const uint32_t tq = q0 + r;
                const uint32_t tk = t0 + lane;
                const uint32_t my_max = causal ? min(seq_kv, pos_offset + tq + 1u) : seq_kv;
                const uint32_t my_min = (sliding_window > 0u && my_max > sliding_window) ? (my_max - sliding_window) : 0u;
                const bool active = (tq < seq_q) && (lane < tile_n) && (tk >= my_min) && (tk < my_max);

                float score = -3.402823466e+38f;
                if (active) {
                    score = s_S[r][lane] * scale_l2;
                    if (use_softcap) score = logit_softcap * tanhf(score / logit_softcap);
                }

                float rmax = score;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 16));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));

                if (rmax > -1.0e30f) {
                    const float m_old = s_m[r];
                    const float m_new = fmaxf(m_old, rmax);
                    const float alpha = (m_old > -1.0e30f)
                        ? (use_softcap ? expf(m_old - m_new) : exp2f(m_old - m_new)) : 0.0f;
                    const float p = active
                        ? (use_softcap ? expf(score - m_new) : exp2f(score - m_new)) : 0.0f;
                    float rsum = p;
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 16);
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 8);
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                    s_P[r][lane] = __float2half(p);
                    if (lane == 0u) {
                        s_m[r]     = m_new;
                        s_l[r]     = s_l[r] * alpha + rsum;
                        s_alpha[r] = alpha;
                    }
                } else {
                    s_P[r][lane] = __float2half(0.0f);
                    if (lane == 0u) s_alpha[r] = 1.0f;
                }
            }
        }
        __syncthreads();

        // 5. Rescale O_acc in registers + load V tile into s_KV[32][kLdm]
        {
            const float a0 = s_alpha[r0_w];
            const float a1 = s_alpha[r1_w];
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                o_acc[nt][0] *= a0;
                o_acc[nt][1] *= a0;
                o_acc[nt][2] *= a1;
                o_acc[nt][3] *= a1;
            }
        }
        load_kv_tile(V, t0, tile_n);
        __syncthreads();

        // 6. Tensor Core O[32][HD] += P[32][32] @ V[32][HD] using ldmatrix.x4 + ldmatrix.x2.trans!
        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            uint32_t a0, a1, a2, a3;
            fa2_ldmatrix_x4(a0, a1, a2, a3, &s_P[a_ld_row][kk + a_ld_col_off]);
            const uint32_t v_ld_row = kk + (lane & 15u);
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                const uint32_t d_base = wx * kQuarterD + nt * 8u;
                uint32_t b0, b1;
                fa2_ldmatrix_x2_trans(b0, b1, &s_KV[v_ld_row][d_base]);
                fa2_mma_m16n8k16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                 a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // 7. Normalize O_acc by s_l[r] and write directly to global O (vectorized float2)!
    const uint32_t tq0 = q0 + r0_w;
    const uint32_t tq1 = q0 + r1_w;
    const float inv_l0 = (s_l[r0_w] > 0.0f) ? (1.0f / s_l[r0_w]) : 0.0f;
    const float inv_l1 = (s_l[r1_w] > 0.0f) ? (1.0f / s_l[r1_w]) : 0.0f;

    if (tq0 < seq_q) {
        float* o_dst0 = O + (static_cast<std::size_t>(tq0) * n_heads + h) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = wx * kQuarterD + nt * 8u + (tid4 << 1u);
            *reinterpret_cast<float2*>(o_dst0 + dc) = make_float2(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        }
    }
    if (tq1 < seq_q) {
        float* o_dst1 = O + (static_cast<std::size_t>(tq1) * n_heads + h) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = wx * kQuarterD + nt * 8u + (tid4 << 1u);
            *reinterpret_cast<float2*>(o_dst1 + dc) = make_float2(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
        }
    }
#elif defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
    // High-Occupancy RDNA3 Wave32 Hardware WMMA FlashAttention-2:
    // - For HD=64/128: Br=64 (4 Wave32 warps x 16 Q rows) x Bc=32 KV tokens (2x higher K/V reuse!),
    //   s_Q in LDS (zero q_frag VGPR spill -> ~110 VGPRs, 0 B spill, 32,000 B LDS -> 2 WGs/CU!),
    //   union{k, S, vt} eliminates separate s_S LDS, direct uint16_t F16 V transpose (0 sw F16 cvt!).
    // - For HD=256: Br=32 (2x2 warps) x Bc=32 to fit <= 32 KB LDS.
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;   // 0..3
    const uint32_t lane   = tid & 31u;   // 0..31
    const uint32_t r16    = lane & 15u;
    const uint32_t half_w = lane >> 4u;

    auto pack_f16_pair = [](float a, float b) -> uint32_t {
        using v2hf = __fp16 __attribute__((ext_vector_type(2)));
        union { v2hf h; uint32_t u; } q;
        q.h = {static_cast<__fp16>(a), static_cast<__fp16>(b)};
        return q.u;
    };
    auto ld_frag_u2 = [](const __fp16* p) -> v16hf {
        union { uint2 v[4]; v16hf f; } u;
        const auto* p2 = reinterpret_cast<const uint2*>(p);
        u.v[0] = p2[0]; u.v[1] = p2[1]; u.v[2] = p2[2]; u.v[3] = p2[3];
        return u.f;
    };

    if constexpr (HD <= 128u) {
        constexpr uint32_t kBr     = 64u;
        constexpr uint32_t kLdm    = HD + 8u;     // 72 or 136 fp16 (multiple of 8 -> 16B aligned!)
        constexpr uint32_t kVtStr  = 36u;         // 36 fp16 = 72 B (4B/8B aligned, 0 bank conflicts!)
        constexpr uint32_t kQTiles = HD >> 4u;    // 4 or 8

        const uint32_t q0 = blockIdx.x * kBr;
        const uint32_t h  = blockIdx.y;
        if (q0 >= seq_q || h >= n_heads) return;

        const uint32_t kv_h    = h / (n_heads / n_kv_heads);
        const uint32_t eff_kv_dt = (KV_DT_SPEC == 255u) ? kv_dtype : KV_DT_SPEC;
        const uint32_t h_words = kv_head_words_dev(eff_kv_dt, HD);

        // Total LDS for HD=128: 17,408 + 9,216 + 4,608 + 768 = 32,000 B (< 32 KB -> 2 WGs/CU!)
        __shared__ alignas(16) __fp16 s_Q[kBr][kLdm];
        __shared__ alignas(16) union {
            __fp16 k[32][kLdm];
            float  S[kBr][36];
            __fp16 vt[HD][kVtStr];
        } s_kv;
        __shared__ alignas(16) __fp16 s_P[kBr][kVtStr];
        __shared__ float s_m[kBr];
        __shared__ float s_l[kBr];
        __shared__ float s_alpha[kBr];

        // 1. Load Q[64][HD] -> s_Q[64][kLdm] using vectorized float4 loads!
        {
            constexpr uint32_t kQuadsPerRow = HD >> 2u;
            const uint32_t total_q = kBr * kQuadsPerRow;
            for (uint32_t idx = tid; idx < total_q; idx += 128u) {
                const uint32_t qr = idx / kQuadsPerRow;
                const uint32_t q  = idx % kQuadsPerRow;
                const uint32_t tq = q0 + qr;
                uint2 pk2 = make_uint2(0u, 0u);
                if (tq < seq_q) {
                    const float4 fv = *reinterpret_cast<const float4*>(
                        Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD + (q << 2u));
                    pk2.x = pack_f16_pair(fv.x, fv.y);
                    pk2.y = pack_f16_pair(fv.z, fv.w);
                }
                *reinterpret_cast<uint2*>(&s_Q[qr][q << 2u]) = pk2;
            }
        }
        if (tid < kBr) {
            s_m[tid] = -3.402823466e+38f;
            s_l[tid] = 0.0f;
        }
        __syncthreads();

        v8f o_acc[kQTiles];
        #pragma unroll
        for (uint32_t nt = 0u; nt < kQTiles; ++nt) {
            o_acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        const uint32_t q_last    = min(seq_q - 1u, q0 + kBr - 1u);
        const uint32_t wg_max_kv = causal ? min(seq_kv, pos_offset + q_last + 1u) : seq_kv;
        const uint32_t q0_max    = causal ? min(seq_kv, pos_offset + q0 + 1u) : seq_kv;
        const uint32_t wg_min_kv = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

        constexpr float kLog2E = 1.4426950408889634f;
        const bool use_softcap = (logit_softcap > 0.0f);
        const float scale_l2 = use_softcap ? scale : (scale * kLog2E);

        auto load_k_tile = [&](uint32_t t0, uint32_t tile_n) {
            if ((KV_DT_SPEC == 1u) || (KV_DT_SPEC == 255u && kv_dtype == 1u)) {
                constexpr uint32_t kU2PerRow = HD >> 2u;  // 4 fp16 = 8 B = uint2
                const uint32_t total_u2 = tile_n * kU2PerRow;
                for (uint32_t idx = tid; idx < total_u2; idx += 128u) {
                    const uint32_t kt = idx / kU2PerRow;
                    const uint32_t q  = idx % kU2PerRow;
                    const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                    *reinterpret_cast<uint2*>(&s_kv.k[kt][q << 2u]) =
                        *reinterpret_cast<const uint2*>(K + kv_base_w + (q << 1u));
                }
            } else if constexpr (KV_DT_SPEC == 255u) { if (kv_dtype == 0u) {
                constexpr uint32_t kQuadsPerRow = HD >> 2u;
                const uint32_t total_q = tile_n * kQuadsPerRow;
                for (uint32_t idx = tid; idx < total_q; idx += 128u) {
                    const uint32_t kt = idx / kQuadsPerRow;
                    const uint32_t q  = idx % kQuadsPerRow;
                    const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                    const float4 fv = *reinterpret_cast<const float4*>(K + kv_base_w + (q << 2u));
                    uint2 pk2;
                    pk2.x = pack_f16_pair(fv.x, fv.y);
                    pk2.y = pack_f16_pair(fv.z, fv.w);
                    *reinterpret_cast<uint2*>(&s_kv.k[kt][q << 2u]) = pk2;
                }
            } else if (kv_dtype == 2u) {
                constexpr uint32_t kWordsPerRow = HD >> 2u;
                const uint32_t total_w = tile_n * kWordsPerRow;
                for (uint32_t idx = tid; idx < total_w; idx += 128u) {
                    const uint32_t kt = idx / kWordsPerRow;
                    const uint32_t w  = idx % kWordsPerRow;
                    const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                    const float sc = __uint_as_float(K[kv_base_w]);
                    const uint32_t pk = K[kv_base_w + 1u + w];
                    *reinterpret_cast<uint32_t*>(&s_kv.k[kt][(w << 2u) + 0u]) = pack_f16_pair(
                        static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * sc,
                        static_cast<float>(static_cast<int8_t>((pk >> 8u) & 0xFFu)) * sc);
                    *reinterpret_cast<uint32_t*>(&s_kv.k[kt][(w << 2u) + 2u]) = pack_f16_pair(
                        static_cast<float>(static_cast<int8_t>((pk >> 16u) & 0xFFu)) * sc,
                        static_cast<float>(static_cast<int8_t>((pk >> 24u) & 0xFFu)) * sc);
                }
            } }
            if ((KV_DT_SPEC == 5u) || (KV_DT_SPEC == 255u && kv_dtype == 5u)) {
                using v2hf = __fp16 __attribute__((ext_vector_type(2)));
                constexpr uint32_t kWordsPerRow = HD >> 3u;
                constexpr uint32_t kScW = (((HD + 15u) >> 4u) + 3u) >> 2u;
                constexpr uint32_t kRowsPerStep = 128u / kWordsPerRow; // 8 for HD=128, 16 for HD=64
                const uint32_t w   = tid & (kWordsPerRow - 1u);
                const uint32_t r0  = tid / kWordsPerRow;
                const int grp0     = static_cast<int>(lane & ~(kWordsPerRow - 1u));
                const uint32_t blk = w >> 1u;
                for (uint32_t kt = r0; kt < tile_n; kt += kRowsPerStep) {
                    const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                    const uint32_t hdr_w = (w <= kScW) ? K[kv_base_w + w] : 0u;
                    const uint32_t pk    = K[kv_base_w + 1u + kScW + w];
                    const float head_sc  = __uint_as_float(static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), grp0, 32)));
                    const uint32_t sc_w  = static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), grp0 + 1 + static_cast<int>(blk >> 2u), 32));
                    const uint32_t fp8   = (sc_w >> ((blk & 3u) * 8u)) & 0xFFu;
                    const __fp16 es = static_cast<__fp16>(head_sc * kv_fp8_e4m3_pos_to_f32(fp8));
                    const v2hf hsc = {es, es};
                    const uint32_t h_even = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, pk & 0x07070707u)
                                          | ((pk & 0x08080808u) << 4u);
                    const uint32_t h_odd  = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, (pk >> 4u) & 0x07070707u)
                                          | (pk & 0x80808080u);
                    auto mul_u = [&](uint32_t sel) -> uint32_t {
                        union { uint32_t u; v2hf h; } c;
                        c.u = __builtin_amdgcn_perm(h_odd, h_even, sel);
                        c.h = c.h * hsc;
                        return c.u;
                    };
                    const uint32_t d0 = w << 3u;
                    *reinterpret_cast<uint4*>(&s_kv.k[kt][d0]) = make_uint4(
                        mul_u(0x040C000Cu), mul_u(0x050C010Cu), mul_u(0x060C020Cu), mul_u(0x070C030Cu));
                }
            }
            if (tile_n < 32u) {
                constexpr uint32_t kU2PerRow = HD >> 2u;
                const uint32_t pad_u2 = (32u - tile_n) * kU2PerRow;
                for (uint32_t idx = tid; idx < pad_u2; idx += 128u) {
                    const uint32_t kt = tile_n + (idx / kU2PerRow);
                    const uint32_t q  = idx % kU2PerRow;
                    *reinterpret_cast<uint2*>(&s_kv.k[kt][q << 2u]) = make_uint2(0u, 0u);
                }
            }
        };

        auto load_v_transposed = [&](uint32_t t0, uint32_t tile_n) {
            if ((KV_DT_SPEC == 1u) || (KV_DT_SPEC == 255u && kv_dtype == 1u)) {
                // Direct 64-bit VMEM load + zero-conversion __fp16 bit-copy into transposed s_kv.vt!
                constexpr uint32_t kU2PerRow = HD >> 2u;
                const uint32_t total_u2 = tile_n * kU2PerRow;
                for (uint32_t idx = tid; idx < total_u2; idx += 128u) {
                    const uint32_t kt = idx / kU2PerRow;
                    const uint32_t q  = idx % kU2PerRow;
                    const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                    union { uint2 u2; __fp16 h[4]; } v4;
                    v4.u2 = *reinterpret_cast<const uint2*>(V + kv_base_w + (q << 1u));
                    const uint32_t d0 = q << 2u;
                    s_kv.vt[d0 + 0u][kt] = v4.h[0];
                    s_kv.vt[d0 + 1u][kt] = v4.h[1];
                    s_kv.vt[d0 + 2u][kt] = v4.h[2];
                    s_kv.vt[d0 + 3u][kt] = v4.h[3];
                }
            } else if constexpr (KV_DT_SPEC == 255u) { if (kv_dtype == 0u) {
                constexpr uint32_t kQuadsPerRow = HD >> 2u;
                const uint32_t total_q = tile_n * kQuadsPerRow;
                for (uint32_t idx = tid; idx < total_q; idx += 128u) {
                    const uint32_t kt = idx / kQuadsPerRow;
                    const uint32_t q  = idx % kQuadsPerRow;
                    const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                    const float4 fv = *reinterpret_cast<const float4*>(V + kv_base_w + (q << 2u));
                    const uint32_t d0 = q << 2u;
                    s_kv.vt[d0 + 0u][kt] = static_cast<__fp16>(fv.x);
                    s_kv.vt[d0 + 1u][kt] = static_cast<__fp16>(fv.y);
                    s_kv.vt[d0 + 2u][kt] = static_cast<__fp16>(fv.z);
                    s_kv.vt[d0 + 3u][kt] = static_cast<__fp16>(fv.w);
                }
            } else if (kv_dtype == 2u) {
                constexpr uint32_t kWordsPerRow = HD >> 2u;
                const uint32_t total_w = tile_n * kWordsPerRow;
                for (uint32_t idx = tid; idx < total_w; idx += 128u) {
                    const uint32_t kt = idx / kWordsPerRow;
                    const uint32_t w  = idx % kWordsPerRow;
                    const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                    const float sc = __uint_as_float(V[kv_base_w]);
                    const uint32_t pk = V[kv_base_w + 1u + w];
                    const uint32_t d0 = w << 2u;
                    s_kv.vt[d0 + 0u][kt] = static_cast<__fp16>(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * sc);
                    s_kv.vt[d0 + 1u][kt] = static_cast<__fp16>(static_cast<float>(static_cast<int8_t>((pk >> 8u) & 0xFFu)) * sc);
                    s_kv.vt[d0 + 2u][kt] = static_cast<__fp16>(static_cast<float>(static_cast<int8_t>((pk >> 16u) & 0xFFu)) * sc);
                    s_kv.vt[d0 + 3u][kt] = static_cast<__fp16>(static_cast<float>(static_cast<int8_t>((pk >> 24u) & 0xFFu)) * sc);
                }
            } }
            if ((KV_DT_SPEC == 5u) || (KV_DT_SPEC == 255u && kv_dtype == 5u)) {
                using v2hf = __fp16 __attribute__((ext_vector_type(2)));
                constexpr uint32_t kWordsPerRow = HD >> 3u;
                constexpr uint32_t kScW = (((HD + 15u) >> 4u) + 3u) >> 2u;
                constexpr uint32_t kRowsPerStep = 128u / kWordsPerRow;
                const uint32_t w   = tid & (kWordsPerRow - 1u);
                const uint32_t r0  = tid / kWordsPerRow;
                const int grp0     = static_cast<int>(lane & ~(kWordsPerRow - 1u));
                const uint32_t blk = w >> 1u;
                for (uint32_t kt = r0; kt < tile_n; kt += kRowsPerStep) {
                    const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                    const uint32_t hdr_w = (w <= kScW) ? V[kv_base_w + w] : 0u;
                    const uint32_t pk    = V[kv_base_w + 1u + kScW + w];
                    const float head_sc  = __uint_as_float(static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), grp0, 32)));
                    const uint32_t sc_w  = static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), grp0 + 1 + static_cast<int>(blk >> 2u), 32));
                    const uint32_t fp8   = (sc_w >> ((blk & 3u) * 8u)) & 0xFFu;
                    const __fp16 es = static_cast<__fp16>(head_sc * kv_fp8_e4m3_pos_to_f32(fp8));
                    const v2hf hsc = {es, es};
                    const uint32_t h_even = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, pk & 0x07070707u)
                                          | ((pk & 0x08080808u) << 4u);
                    const uint32_t h_odd  = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, (pk >> 4u) & 0x07070707u)
                                          | (pk & 0x80808080u);
                    const uint32_t d0 = w << 3u;
                    auto store_p = [&](uint32_t off, uint32_t sel) {
                        union { uint32_t u; v2hf h; } c;
                        c.u = __builtin_amdgcn_perm(h_odd, h_even, sel);
                        c.h = c.h * hsc;
                        s_kv.vt[d0 + off + 0u][kt] = c.h[0];
                        s_kv.vt[d0 + off + 1u][kt] = c.h[1];
                    };
                    store_p(0u, 0x040C000Cu);
                    store_p(2u, 0x050C010Cu);
                    store_p(4u, 0x060C020Cu);
                    store_p(6u, 0x070C030Cu);
                }
            }
            if (tile_n < 32u) {
                const uint32_t pad_e = (32u - tile_n) * HD;
                for (uint32_t idx = tid; idx < pad_e; idx += 128u) {
                    const uint32_t d  = idx / (32u - tile_n);
                    const uint32_t kt = tile_n + (idx % (32u - tile_n));
                    s_kv.vt[d][kt] = static_cast<__fp16>(0.0f);
                }
            }
        };

        const uint32_t q_warp_base = warp * 16u;
        const uint32_t q_row = q_warp_base + r16;

        for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 32u) {
            const uint32_t tile_n = min(32u, wg_max_kv - t0);

            load_k_tile(t0, tile_n);
            __syncthreads();

            // Each warp computes BOTH 16x16 K tiles for its 16 Q rows -> S[16][32]!
            v8f s0 = {0,0,0,0,0,0,0,0};
            v8f s1 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (uint32_t qt = 0u; qt < kQTiles; ++qt) {
                const v16hf mq = ld_frag_u2(&s_Q[q_row][qt << 4u]);
                const v16hf mk0 = ld_frag_u2(&s_kv.k[r16][qt << 4u]);
                const v16hf mk1 = ld_frag_u2(&s_kv.k[16u + r16][qt << 4u]);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mq, mk0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(mq, mk1, s1);
            }
            // Wait for all warps to finish reading s_kv.k before aliasing s_kv.S!
            __syncthreads();
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t sr = q_warp_base + 2u * e + half_w;
                s_kv.S[sr][r16]       = s0[e];
                s_kv.S[sr][16u + r16] = s1[e];
            }
            // Only intra-warp visibility needed for softmax (each warp reads ONLY its own 16 rows in s_kv.S)!
            __threadfence_block();

            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t r  = q_warp_base + i;
                const uint32_t tq = q0 + r;
                const uint32_t tk = t0 + lane;
                const uint32_t my_max = causal ? min(seq_kv, pos_offset + tq + 1u) : seq_kv;
                const uint32_t my_min = (sliding_window > 0u && my_max > sliding_window) ? (my_max - sliding_window) : 0u;
                const bool active = (tq < seq_q) && (lane < tile_n) && (tk >= my_min) && (tk < my_max);

                float score = -3.402823466e+38f;
                if (active) {
                    score = s_kv.S[r][lane] * scale_l2;
                    if (use_softcap) score = logit_softcap * tanhf(score / logit_softcap) * kLog2E;
                }
                float rmax = score;
                rmax = fmaxf(rmax, __shfl_xor(rmax, 16, 32));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));

                if (rmax > -1.0e30f) {
                    const float m_old = s_m[r];
                    const float m_new = fmaxf(m_old, rmax);
                    const float alpha = (m_old > -1.0e30f) ? exp2f(m_old - m_new) : 0.0f;
                    const float p = active ? exp2f(score - m_new) : 0.0f;
                    float rsum = p;
                    rsum += __shfl_xor(rsum, 16, 32);
                    rsum += __shfl_xor(rsum, 8, 32);
                    rsum += __shfl_xor(rsum, 4, 32);
                    rsum += __shfl_xor(rsum, 2, 32);
                    rsum += __shfl_xor(rsum, 1, 32);
                    s_P[r][lane] = static_cast<__fp16>(p);
                    if (lane == 0u) {
                        s_m[r]     = m_new;
                        s_l[r]     = s_l[r] * alpha + rsum;
                        s_alpha[r] = alpha;
                    }
                } else {
                    s_P[r][lane] = static_cast<__fp16>(0.0f);
                    if (lane == 0u) s_alpha[r] = 1.0f;
                }
            }
            // Wait for all warps to finish reading s_kv.S before overwriting s_kv.vt!
            __syncthreads();
            load_v_transposed(t0, tile_n);
            __syncthreads();

            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float a_sc = s_alpha[q_warp_base + 2u * e + half_w];
                #pragma unroll
                for (uint32_t nt = 0u; nt < kQTiles; ++nt) {
                    o_acc[nt][e] *= a_sc;
                }
            }
            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
                const v16hf ap = ld_frag_u2(&s_P[q_row][kk]);
                #pragma unroll
                for (uint32_t nt = 0u; nt < kQTiles; ++nt) {
                    const v16hf bv = ld_frag_u2(&s_kv.vt[nt * 16u + r16][kk]);
                    o_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv, o_acc[nt]);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r  = q_warp_base + 2u * e + half_w;
            const uint32_t tq = q0 + r;
            if (tq < seq_q) {
                const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                float* o_ptr = O + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
                #pragma unroll
                for (uint32_t nt = 0u; nt < kQTiles; ++nt) {
                    o_ptr[nt * 16u + r16] = o_acc[nt][e] * inv_l;
                }
            }
        }
        return;
    }

    // HD == 256 fast path: Br=32 x Bc=32, 2x2 warps (wy=0..1 x 16 Q rows, wx=0..1 x 128 dims!)
    // - Each warp holds ONLY its own 128-dim Q slice (64 VGPRs) + 128-dim O acc (64 VGPRs) -> ZERO VGPR spill!
    // - Total LDS: 18,432 (s_kv) + 9,216 (s_S[2]) + 2,304 (s_P) + 384 = 30,336 B (< 32 KB -> 2 WGs/CU!)
    // - Vectorized Wave32 v_perm_b32 NVFP4 + uint2 F16 + float4 F32 K/V loaders!
    if constexpr (HD == 256u) {
        constexpr uint32_t kLdm    = HD + 8u;     // 264 fp16
        constexpr uint32_t kVtStr  = 36u;         // 36 fp16 (72 B, 0 bank conflicts)
        constexpr uint32_t kHalfD  = 128u;
        constexpr uint32_t kNTiles = 8u;          // 128 / 16
        const uint32_t wy = warp >> 1u;           // 0..1 -> 16 Q rows
        const uint32_t wx = warp & 1u;            // 0..1 -> 128 dims
        const uint32_t q0 = blockIdx.x * 32u;
        const uint32_t h  = blockIdx.y;
        if (q0 >= seq_q || h >= n_heads) return;

        const uint32_t kv_h      = h / (n_heads / n_kv_heads);
        const uint32_t eff_kv_dt = (KV_DT_SPEC == 255u) ? kv_dtype : KV_DT_SPEC;
        const uint32_t h_words   = kv_head_words_dev(eff_kv_dt, HD);

        __shared__ alignas(16) union {
            __fp16 k[32][kLdm];
            __fp16 vt[HD][kVtStr];
        } s_kv;
        __shared__ alignas(16) float  s_S[2][32][36];
        __shared__ alignas(16) __fp16 s_P[32][kVtStr];
        __shared__ float s_m[32];
        __shared__ float s_l[32];
        __shared__ float s_alpha[32];

        // 1. Vectorized float4 load Q[32][256] -> s_kv.k -> warp-local 128-dim q_frag[8]
        {
            constexpr uint32_t kQuadsPerRow = HD >> 2u; // 64
            for (uint32_t idx = tid; idx < 32u * kQuadsPerRow; idx += 128u) {
                const uint32_t qr = idx / kQuadsPerRow;
                const uint32_t q  = idx % kQuadsPerRow;
                const uint32_t tq = q0 + qr;
                uint2 pk2 = make_uint2(0u, 0u);
                if (tq < seq_q) {
                    const float4 fv = *reinterpret_cast<const float4*>(
                        Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD + (q << 2u));
                    pk2.x = pack_f16_pair(fv.x, fv.y);
                    pk2.y = pack_f16_pair(fv.z, fv.w);
                }
                *reinterpret_cast<uint2*>(&s_kv.k[qr][q << 2u]) = pk2;
            }
        }
        if (tid < 32u) { s_m[tid] = -3.402823466e+38f; s_l[tid] = 0.0f; }
        __syncthreads();

        const uint32_t q_row = wy * 16u + r16;
        const uint32_t d_off = wx * kHalfD;
        v16hf q_frag[kNTiles];
        #pragma unroll
        for (uint32_t qt = 0u; qt < kNTiles; ++qt) {
            q_frag[qt] = ld_frag_u2(&s_kv.k[q_row][d_off + (qt << 4u)]);
        }
        __syncthreads();

        v8f o_acc[kNTiles];
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) o_acc[nt] = {0,0,0,0,0,0,0,0};

        const uint32_t q_last    = min(seq_q - 1u, q0 + 31u);
        const uint32_t wg_max_kv = causal ? min(seq_kv, pos_offset + q_last + 1u) : seq_kv;
        const uint32_t q0_max    = causal ? min(seq_kv, pos_offset + q0 + 1u) : seq_kv;
        const uint32_t wg_min_kv = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

        constexpr float kLog2E = 1.4426950408889634f;
        const bool use_softcap = (logit_softcap > 0.0f);
        const float scale_l2 = use_softcap ? scale : (scale * kLog2E);

        auto load_k_tile_256 = [&](uint32_t t0, uint32_t tile_n) {
            if ((KV_DT_SPEC == 5u) || (KV_DT_SPEC == 255u && kv_dtype == 5u)) {
                using v2hf = __fp16 __attribute__((ext_vector_type(2)));
                // 32 uint32 words/row -> 1 Wave32 loads 1 complete 256-dim token in 1 coalesced burst!
                constexpr uint32_t kScW = 4u;
                const uint32_t blk = lane >> 1u; // 0..15
                const uint32_t sc_lane = 1u + (blk >> 2u);
                const uint32_t sc_sh = (blk & 3u) * 8u;
                for (uint32_t kt = warp; kt < tile_n; kt += 4u) {
                    const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                    const uint32_t hdr_w = (lane <= kScW) ? K[kv_base_w + lane] : 0u;
                    const uint32_t pk    = K[kv_base_w + 1u + kScW + lane];
                    const float head_sc  = __uint_as_float(static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), 0, 32)));
                    const uint32_t sc_w  = static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), static_cast<int>(sc_lane), 32));
                    const __fp16 es = static_cast<__fp16>(head_sc * kv_fp8_e4m3_pos_to_f32((sc_w >> sc_sh) & 0xFFu));
                    const v2hf hsc = {es, es};
                    const uint32_t h_even = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, pk & 0x07070707u)
                                          | ((pk & 0x08080808u) << 4u);
                    const uint32_t h_odd  = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, (pk >> 4u) & 0x07070707u)
                                          | (pk & 0x80808080u);
                    auto mul_u = [&](uint32_t sel) -> uint32_t {
                        union { uint32_t u; v2hf h; } c;
                        c.u = __builtin_amdgcn_perm(h_odd, h_even, sel);
                        c.h = c.h * hsc;
                        return c.u;
                    };
                    *reinterpret_cast<uint4*>(&s_kv.k[kt][lane << 3u]) = make_uint4(
                        mul_u(0x040C000Cu), mul_u(0x050C010Cu), mul_u(0x060C020Cu), mul_u(0x070C030Cu));
                }
            } else if ((KV_DT_SPEC == 1u) || (KV_DT_SPEC == 255u && kv_dtype == 1u)) {
                constexpr uint32_t kU2PerRow = HD >> 2u; // 64
                for (uint32_t idx = tid; idx < tile_n * kU2PerRow; idx += 128u) {
                    const uint32_t kt = idx / kU2PerRow;
                    const uint32_t q  = idx % kU2PerRow;
                    const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                    *reinterpret_cast<uint2*>(&s_kv.k[kt][q << 2u]) =
                        *reinterpret_cast<const uint2*>(K + kv_base_w + (q << 1u));
                }
            } else if constexpr (KV_DT_SPEC == 255u) {
                if (kv_dtype == 0u) {
                    constexpr uint32_t kQuadsPerRow = HD >> 2u;
                    for (uint32_t idx = tid; idx < tile_n * kQuadsPerRow; idx += 128u) {
                        const uint32_t kt = idx / kQuadsPerRow;
                        const uint32_t q  = idx % kQuadsPerRow;
                        const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                        const float4 fv = *reinterpret_cast<const float4*>(K + kv_base_w + (q << 2u));
                        uint2 pk2;
                        pk2.x = pack_f16_pair(fv.x, fv.y);
                        pk2.y = pack_f16_pair(fv.z, fv.w);
                        *reinterpret_cast<uint2*>(&s_kv.k[kt][q << 2u]) = pk2;
                    }
                } else {
                    constexpr uint32_t kWordsPerRow = HD >> 2u;
                    for (uint32_t idx = tid; idx < tile_n * kWordsPerRow; idx += 128u) {
                        const uint32_t kt = idx / kWordsPerRow;
                        const uint32_t w  = idx % kWordsPerRow;
                        const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                        const float sc = __uint_as_float(K[kv_base_w]);
                        const uint32_t pk = K[kv_base_w + 1u + w];
                        *reinterpret_cast<uint32_t*>(&s_kv.k[kt][(w << 2u) + 0u]) = pack_f16_pair(
                            static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * sc,
                            static_cast<float>(static_cast<int8_t>((pk >> 8u) & 0xFFu)) * sc);
                        *reinterpret_cast<uint32_t*>(&s_kv.k[kt][(w << 2u) + 2u]) = pack_f16_pair(
                            static_cast<float>(static_cast<int8_t>((pk >> 16u) & 0xFFu)) * sc,
                            static_cast<float>(static_cast<int8_t>((pk >> 24u) & 0xFFu)) * sc);
                    }
                }
            }
            if (tile_n < 32u) {
                constexpr uint32_t kU2PerRow = HD >> 2u;
                for (uint32_t idx = tid; idx < (32u - tile_n) * kU2PerRow; idx += 128u) {
                    const uint32_t kt = tile_n + (idx / kU2PerRow);
                    const uint32_t q  = idx % kU2PerRow;
                    *reinterpret_cast<uint2*>(&s_kv.k[kt][q << 2u]) = make_uint2(0u, 0u);
                }
            }
        };

        auto load_v_transposed_256 = [&](uint32_t t0, uint32_t tile_n) {
            if ((KV_DT_SPEC == 5u) || (KV_DT_SPEC == 255u && kv_dtype == 5u)) {
                using v2hf = __fp16 __attribute__((ext_vector_type(2)));
                constexpr uint32_t kScW = 4u;
                const uint32_t blk = lane >> 1u;
                const uint32_t sc_lane = 1u + (blk >> 2u);
                const uint32_t sc_sh = (blk & 3u) * 8u;
                const uint32_t d0 = lane << 3u;
                for (uint32_t kt = warp; kt < tile_n; kt += 4u) {
                    const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                    const uint32_t hdr_w = (lane <= kScW) ? V[kv_base_w + lane] : 0u;
                    const uint32_t pk    = V[kv_base_w + 1u + kScW + lane];
                    const float head_sc  = __uint_as_float(static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), 0, 32)));
                    const uint32_t sc_w  = static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), static_cast<int>(sc_lane), 32));
                    const __fp16 es = static_cast<__fp16>(head_sc * kv_fp8_e4m3_pos_to_f32((sc_w >> sc_sh) & 0xFFu));
                    const v2hf hsc = {es, es};
                    const uint32_t h_even = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, pk & 0x07070707u)
                                          | ((pk & 0x08080808u) << 4u);
                    const uint32_t h_odd  = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, (pk >> 4u) & 0x07070707u)
                                          | (pk & 0x80808080u);
                    auto store_p = [&](uint32_t off, uint32_t sel) {
                        union { uint32_t u; v2hf h; } c;
                        c.u = __builtin_amdgcn_perm(h_odd, h_even, sel);
                        c.h = c.h * hsc;
                        s_kv.vt[d0 + off + 0u][kt] = c.h[0];
                        s_kv.vt[d0 + off + 1u][kt] = c.h[1];
                    };
                    store_p(0u, 0x040C000Cu);
                    store_p(2u, 0x050C010Cu);
                    store_p(4u, 0x060C020Cu);
                    store_p(6u, 0x070C030Cu);
                }
            } else if ((KV_DT_SPEC == 1u) || (KV_DT_SPEC == 255u && kv_dtype == 1u)) {
                constexpr uint32_t kU2PerRow = HD >> 2u;
                for (uint32_t idx = tid; idx < tile_n * kU2PerRow; idx += 128u) {
                    const uint32_t kt = idx / kU2PerRow;
                    const uint32_t q  = idx % kU2PerRow;
                    const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                    union { uint2 u2; __fp16 h[4]; } v4;
                    v4.u2 = *reinterpret_cast<const uint2*>(V + kv_base_w + (q << 1u));
                    const uint32_t d0 = q << 2u;
                    s_kv.vt[d0 + 0u][kt] = v4.h[0];
                    s_kv.vt[d0 + 1u][kt] = v4.h[1];
                    s_kv.vt[d0 + 2u][kt] = v4.h[2];
                    s_kv.vt[d0 + 3u][kt] = v4.h[3];
                }
            } else if constexpr (KV_DT_SPEC == 255u) {
                if (kv_dtype == 0u) {
                    constexpr uint32_t kQuadsPerRow = HD >> 2u;
                    for (uint32_t idx = tid; idx < tile_n * kQuadsPerRow; idx += 128u) {
                        const uint32_t kt = idx / kQuadsPerRow;
                        const uint32_t q  = idx % kQuadsPerRow;
                        const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                        const float4 fv = *reinterpret_cast<const float4*>(V + kv_base_w + (q << 2u));
                        const uint32_t d0 = q << 2u;
                        s_kv.vt[d0 + 0u][kt] = static_cast<__fp16>(fv.x);
                        s_kv.vt[d0 + 1u][kt] = static_cast<__fp16>(fv.y);
                        s_kv.vt[d0 + 2u][kt] = static_cast<__fp16>(fv.z);
                        s_kv.vt[d0 + 3u][kt] = static_cast<__fp16>(fv.w);
                    }
                } else {
                    constexpr uint32_t kWordsPerRow = HD >> 2u;
                    for (uint32_t idx = tid; idx < tile_n * kWordsPerRow; idx += 128u) {
                        const uint32_t kt = idx / kWordsPerRow;
                        const uint32_t w  = idx % kWordsPerRow;
                        const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                        const float sc = __uint_as_float(V[kv_base_w]);
                        const uint32_t pk = V[kv_base_w + 1u + w];
                        const uint32_t d0 = w << 2u;
                        s_kv.vt[d0 + 0u][kt] = static_cast<__fp16>(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * sc);
                        s_kv.vt[d0 + 1u][kt] = static_cast<__fp16>(static_cast<float>(static_cast<int8_t>((pk >> 8u) & 0xFFu)) * sc);
                        s_kv.vt[d0 + 2u][kt] = static_cast<__fp16>(static_cast<float>(static_cast<int8_t>((pk >> 16u) & 0xFFu)) * sc);
                        s_kv.vt[d0 + 3u][kt] = static_cast<__fp16>(static_cast<float>(static_cast<int8_t>((pk >> 24u) & 0xFFu)) * sc);
                    }
                }
            }
            if (tile_n < 32u) {
                for (uint32_t idx = tid; idx < (32u - tile_n) * HD; idx += 128u) {
                    s_kv.vt[idx / (32u - tile_n)][tile_n + (idx % (32u - tile_n))] = static_cast<__fp16>(0.0f);
                }
            }
        };

        for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 32u) {
            const uint32_t tile_n = min(32u, wg_max_kv - t0);
            load_k_tile_256(t0, tile_n);
            __syncthreads();

            v8f s0 = {0,0,0,0,0,0,0,0};
            v8f s1 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (uint32_t qt = 0u; qt < kNTiles; ++qt) {
                const uint32_t col = d_off + (qt << 4u);
                const v16hf mk0 = ld_frag_u2(&s_kv.k[r16][col]);
                const v16hf mk1 = ld_frag_u2(&s_kv.k[16u + r16][col]);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_frag[qt], mk0, s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_frag[qt], mk1, s1);
            }
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t sr = wy * 16u + 2u * e + half_w;
                s_S[wx][sr][r16]       = s0[e];
                s_S[wx][sr][16u + r16] = s1[e];
            }
            __syncthreads();

            // Softmax (reads s_S, writes s_P/s_alpha) — s_kv.k reads already finished!
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t r  = warp * 8u + i;
                const uint32_t tq = q0 + r;
                const uint32_t tk = t0 + lane;
                const uint32_t my_max = causal ? min(seq_kv, pos_offset + tq + 1u) : seq_kv;
                const uint32_t my_min = (sliding_window > 0u && my_max > sliding_window) ? (my_max - sliding_window) : 0u;
                const bool active = (tq < seq_q) && (lane < tile_n) && (tk >= my_min) && (tk < my_max);
                float score = -3.402823466e+38f;
                if (active) {
                    score = (s_S[0][r][lane] + s_S[1][r][lane]) * scale_l2;
                    if (use_softcap) score = logit_softcap * tanhf(score / logit_softcap) * kLog2E;
                }
                float rmax = score;
                for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor(rmax, off, 32));
                if (rmax > -1.0e30f) {
                    const float m_old = s_m[r], m_new = fmaxf(m_old, rmax);
                    const float alpha = (m_old > -1.0e30f) ? exp2f(m_old - m_new) : 0.0f;
                    const float p = active ? exp2f(score - m_new) : 0.0f;
                    float rsum = p;
                    for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor(rsum, off, 32);
                    s_P[r][lane] = static_cast<__fp16>(p);
                    if (lane == 0u) { s_m[r] = m_new; s_l[r] = s_l[r] * alpha + rsum; s_alpha[r] = alpha; }
                } else {
                    s_P[r][lane] = static_cast<__fp16>(0.0f);
                    if (lane == 0u) s_alpha[r] = 1.0f;
                }
            }

            load_v_transposed_256(t0, tile_n);
            __syncthreads();

            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float a_sc = s_alpha[wy * 16u + 2u * e + half_w];
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) o_acc[nt][e] *= a_sc;
            }
            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
                const v16hf ap = ld_frag_u2(&s_P[q_row][kk]);
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    o_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        ap, ld_frag_u2(&s_kv.vt[d_off + nt * 16u + r16][kk]), o_acc[nt]);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = wy * 16u + 2u * e + half_w;
            const uint32_t tq = q0 + r;
            if (tq < seq_q) {
                const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                float* o_ptr = O + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    o_ptr[d_off + nt * 16u + r16] = o_acc[nt][e] * inv_l;
                }
            }
        }
        return;
    }

    // HD == 512 fast path (Gemma 4 Global Attention): Br=16 x Bc=32 (staged 16 KV tokens at a time),
    // 4 Wave32 warps split HD=512 into 4x128 dims (wx=0..3):
    // - Each warp holds ONLY 64 VGPRs (q_frag[8]) + 64 VGPRs (o_acc[8]) -> ZERO VGPR spill!
    // - Total LDS: 20,480 (s_kv) + 9,216 (s_S[4][16][36]) + 1,152 (s_P) + 192 = 31,040 B (< 32 KB -> 2 WGs/CU!)
    if constexpr (HD == 512u) {
        constexpr uint32_t kLdm    = HD + 8u;     // 520 fp16 (16*520*2 = 16,640 B)
        constexpr uint32_t kVtStr  = 20u;         // 20 fp16 (512*20*2 = 20,480 B, 8B aligned!)
        constexpr uint32_t kSliceD = 128u;
        constexpr uint32_t kNTiles = 8u;
        const uint32_t wx = warp;                 // 0..3 -> 128 dims each
        const uint32_t d_off = wx * kSliceD;
        const uint32_t q0 = blockIdx.x * 16u;
        const uint32_t h  = blockIdx.y;
        if (q0 >= seq_q || h >= n_heads) return;

        const uint32_t kv_h      = h / (n_heads / n_kv_heads);
        const uint32_t eff_kv_dt = (KV_DT_SPEC == 255u) ? kv_dtype : KV_DT_SPEC;
        const uint32_t h_words   = kv_head_words_dev(eff_kv_dt, HD);

        __shared__ alignas(16) union {
            __fp16 k[16][kLdm];
            __fp16 vt[HD][kVtStr];
        } s_kv;
        __shared__ alignas(16) float  s_S[4][16][36];
        __shared__ alignas(16) __fp16 s_P[16][36];
        __shared__ float s_m[16];
        __shared__ float s_l[16];
        __shared__ float s_alpha[16];

        // 1. Load Q[16][512] -> s_kv.k -> warp-local 128-dim q_frag[8]
        {
            constexpr uint32_t kQuadsPerRow = HD >> 2u; // 128
            for (uint32_t idx = tid; idx < 16u * kQuadsPerRow; idx += 128u) {
                const uint32_t qr = idx / kQuadsPerRow;
                const uint32_t q  = idx % kQuadsPerRow;
                const uint32_t tq = q0 + qr;
                uint2 pk2 = make_uint2(0u, 0u);
                if (tq < seq_q) {
                    const float4 fv = *reinterpret_cast<const float4*>(
                        Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD + (q << 2u));
                    pk2.x = pack_f16_pair(fv.x, fv.y);
                    pk2.y = pack_f16_pair(fv.z, fv.w);
                }
                *reinterpret_cast<uint2*>(&s_kv.k[qr][q << 2u]) = pk2;
            }
        }
        if (tid < 16u) { s_m[tid] = -3.402823466e+38f; s_l[tid] = 0.0f; }
        __syncthreads();

        v16hf q_frag[kNTiles];
        #pragma unroll
        for (uint32_t qt = 0u; qt < kNTiles; ++qt) {
            q_frag[qt] = ld_frag_u2(&s_kv.k[r16][d_off + (qt << 4u)]);
        }
        __syncthreads();

        v8f o_acc[kNTiles];
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) o_acc[nt] = {0,0,0,0,0,0,0,0};

        const uint32_t q_last    = min(seq_q - 1u, q0 + 15u);
        const uint32_t wg_max_kv = causal ? min(seq_kv, pos_offset + q_last + 1u) : seq_kv;
        const uint32_t q0_max    = causal ? min(seq_kv, pos_offset + q0 + 1u) : seq_kv;
        const uint32_t wg_min_kv = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

        constexpr float kLog2E = 1.4426950408889634f;
        const bool use_softcap = (logit_softcap > 0.0f);
        const float scale_l2 = use_softcap ? scale : (scale * kLog2E);

        auto load_k_half_512 = [&](uint32_t base_t, uint32_t cnt) {
            if ((KV_DT_SPEC == 5u) || (KV_DT_SPEC == 255u && kv_dtype == 5u)) {
                using v2hf = __fp16 __attribute__((ext_vector_type(2)));
                constexpr uint32_t kScW = 8u; // 32 FP8 scales = 8 uint32 words
                const uint32_t blk0 = lane >> 1u;          // 0..15
                const uint32_t blk1 = (lane + 32u) >> 1u;  // 16..31
                const uint32_t sc_l0 = 1u + (blk0 >> 2u);
                const uint32_t sc_l1 = 1u + (blk1 >> 2u);
                const uint32_t sc_sh = (blk0 & 3u) * 8u;
                for (uint32_t kt = warp; kt < cnt; kt += 4u) {
                    const uint32_t kv_base_w = ((base_t + kt) * n_kv_heads + kv_h) * h_words;
                    const uint32_t hdr_w = (lane <= kScW) ? K[kv_base_w + lane] : 0u;
                    const uint32_t pk0   = K[kv_base_w + 1u + kScW + lane];
                    const uint32_t pk1   = K[kv_base_w + 1u + kScW + lane + 32u];
                    const float head_sc  = __uint_as_float(static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), 0, 32)));
                    const uint32_t sw0   = static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), static_cast<int>(sc_l0), 32));
                    const uint32_t sw1   = static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), static_cast<int>(sc_l1), 32));
                    auto unpack_store = [&](uint32_t pk, uint32_t sw, uint32_t d_base) {
                        const __fp16 es = static_cast<__fp16>(head_sc * kv_fp8_e4m3_pos_to_f32((sw >> sc_sh) & 0xFFu));
                        const v2hf hsc = {es, es};
                        const uint32_t h_even = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, pk & 0x07070707u)
                                              | ((pk & 0x08080808u) << 4u);
                        const uint32_t h_odd  = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, (pk >> 4u) & 0x07070707u)
                                              | (pk & 0x80808080u);
                        auto mul_u = [&](uint32_t sel) -> uint32_t {
                            union { uint32_t u; v2hf h; } c;
                            c.u = __builtin_amdgcn_perm(h_odd, h_even, sel);
                            c.h = c.h * hsc;
                            return c.u;
                        };
                        *reinterpret_cast<uint4*>(&s_kv.k[kt][d_base]) = make_uint4(
                            mul_u(0x040C000Cu), mul_u(0x050C010Cu), mul_u(0x060C020Cu), mul_u(0x070C030Cu));
                    };
                    unpack_store(pk0, sw0, lane << 3u);
                    unpack_store(pk1, sw1, (lane + 32u) << 3u);
                }
            } else if ((KV_DT_SPEC == 1u) || (KV_DT_SPEC == 255u && kv_dtype == 1u)) {
                constexpr uint32_t kU2PerRow = HD >> 2u; // 128
                for (uint32_t idx = tid; idx < cnt * kU2PerRow; idx += 128u) {
                    const uint32_t kt = idx / kU2PerRow;
                    const uint32_t q  = idx % kU2PerRow;
                    const uint32_t kv_base_w = ((base_t + kt) * n_kv_heads + kv_h) * h_words;
                    *reinterpret_cast<uint2*>(&s_kv.k[kt][q << 2u]) =
                        *reinterpret_cast<const uint2*>(K + kv_base_w + (q << 1u));
                }
            } else if constexpr (KV_DT_SPEC == 255u) {
                if (kv_dtype == 0u) {
                    constexpr uint32_t kQuadsPerRow = HD >> 2u;
                    for (uint32_t idx = tid; idx < cnt * kQuadsPerRow; idx += 128u) {
                        const uint32_t kt = idx / kQuadsPerRow;
                        const uint32_t q  = idx % kQuadsPerRow;
                        const uint32_t kv_base_w = ((base_t + kt) * n_kv_heads + kv_h) * h_words;
                        const float4 fv = *reinterpret_cast<const float4*>(K + kv_base_w + (q << 2u));
                        uint2 pk2;
                        pk2.x = pack_f16_pair(fv.x, fv.y);
                        pk2.y = pack_f16_pair(fv.z, fv.w);
                        *reinterpret_cast<uint2*>(&s_kv.k[kt][q << 2u]) = pk2;
                    }
                } else {
                    constexpr uint32_t kWordsPerRow = HD >> 2u;
                    for (uint32_t idx = tid; idx < cnt * kWordsPerRow; idx += 128u) {
                        const uint32_t kt = idx / kWordsPerRow;
                        const uint32_t w  = idx % kWordsPerRow;
                        const uint32_t kv_base_w = ((base_t + kt) * n_kv_heads + kv_h) * h_words;
                        const float sc = __uint_as_float(K[kv_base_w]);
                        const uint32_t pk = K[kv_base_w + 1u + w];
                        *reinterpret_cast<uint32_t*>(&s_kv.k[kt][(w << 2u) + 0u]) = pack_f16_pair(
                            static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * sc,
                            static_cast<float>(static_cast<int8_t>((pk >> 8u) & 0xFFu)) * sc);
                        *reinterpret_cast<uint32_t*>(&s_kv.k[kt][(w << 2u) + 2u]) = pack_f16_pair(
                            static_cast<float>(static_cast<int8_t>((pk >> 16u) & 0xFFu)) * sc,
                            static_cast<float>(static_cast<int8_t>((pk >> 24u) & 0xFFu)) * sc);
                    }
                }
            }
            if (cnt < 16u) {
                constexpr uint32_t kU2PerRow = HD >> 2u;
                for (uint32_t idx = tid; idx < (16u - cnt) * kU2PerRow; idx += 128u) {
                    const uint32_t kt = cnt + (idx / kU2PerRow);
                    const uint32_t q  = idx % kU2PerRow;
                    *reinterpret_cast<uint2*>(&s_kv.k[kt][q << 2u]) = make_uint2(0u, 0u);
                }
            }
        };

        auto load_v_half_512 = [&](uint32_t base_t, uint32_t cnt) {
            if ((KV_DT_SPEC == 5u) || (KV_DT_SPEC == 255u && kv_dtype == 5u)) {
                using v2hf = __fp16 __attribute__((ext_vector_type(2)));
                constexpr uint32_t kScW = 8u;
                const uint32_t blk0 = lane >> 1u;
                const uint32_t blk1 = (lane + 32u) >> 1u;
                const uint32_t sc_l0 = 1u + (blk0 >> 2u);
                const uint32_t sc_l1 = 1u + (blk1 >> 2u);
                const uint32_t sc_sh = (blk0 & 3u) * 8u;
                for (uint32_t kt = warp; kt < cnt; kt += 4u) {
                    const uint32_t kv_base_w = ((base_t + kt) * n_kv_heads + kv_h) * h_words;
                    const uint32_t hdr_w = (lane <= kScW) ? V[kv_base_w + lane] : 0u;
                    const uint32_t pk0   = V[kv_base_w + 1u + kScW + lane];
                    const uint32_t pk1   = V[kv_base_w + 1u + kScW + lane + 32u];
                    const float head_sc  = __uint_as_float(static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), 0, 32)));
                    const uint32_t sw0   = static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), static_cast<int>(sc_l0), 32));
                    const uint32_t sw1   = static_cast<uint32_t>(__shfl(static_cast<int>(hdr_w), static_cast<int>(sc_l1), 32));
                    auto unpack_store_vt = [&](uint32_t pk, uint32_t sw, uint32_t d_base) {
                        const __fp16 es = static_cast<__fp16>(head_sc * kv_fp8_e4m3_pos_to_f32((sw >> sc_sh) & 0xFFu));
                        const v2hf hsc = {es, es};
                        const uint32_t h_even = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, pk & 0x07070707u)
                                              | ((pk & 0x08080808u) << 4u);
                        const uint32_t h_odd  = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, (pk >> 4u) & 0x07070707u)
                                              | (pk & 0x80808080u);
                        auto store_p = [&](uint32_t off, uint32_t sel) {
                            union { uint32_t u; v2hf h; } c;
                            c.u = __builtin_amdgcn_perm(h_odd, h_even, sel);
                            c.h = c.h * hsc;
                            s_kv.vt[d_base + off + 0u][kt] = c.h[0];
                            s_kv.vt[d_base + off + 1u][kt] = c.h[1];
                        };
                        store_p(0u, 0x040C000Cu);
                        store_p(2u, 0x050C010Cu);
                        store_p(4u, 0x060C020Cu);
                        store_p(6u, 0x070C030Cu);
                    };
                    unpack_store_vt(pk0, sw0, lane << 3u);
                    unpack_store_vt(pk1, sw1, (lane + 32u) << 3u);
                }
            } else if ((KV_DT_SPEC == 1u) || (KV_DT_SPEC == 255u && kv_dtype == 1u)) {
                constexpr uint32_t kU2PerRow = HD >> 2u;
                for (uint32_t idx = tid; idx < cnt * kU2PerRow; idx += 128u) {
                    const uint32_t kt = idx / kU2PerRow;
                    const uint32_t q  = idx % kU2PerRow;
                    const uint32_t kv_base_w = ((base_t + kt) * n_kv_heads + kv_h) * h_words;
                    union { uint2 u2; __fp16 h[4]; } v4;
                    v4.u2 = *reinterpret_cast<const uint2*>(V + kv_base_w + (q << 1u));
                    const uint32_t d0 = q << 2u;
                    s_kv.vt[d0 + 0u][kt] = v4.h[0];
                    s_kv.vt[d0 + 1u][kt] = v4.h[1];
                    s_kv.vt[d0 + 2u][kt] = v4.h[2];
                    s_kv.vt[d0 + 3u][kt] = v4.h[3];
                }
            } else if constexpr (KV_DT_SPEC == 255u) {
                if (kv_dtype == 0u) {
                    constexpr uint32_t kQuadsPerRow = HD >> 2u;
                    for (uint32_t idx = tid; idx < cnt * kQuadsPerRow; idx += 128u) {
                        const uint32_t kt = idx / kQuadsPerRow;
                        const uint32_t q  = idx % kQuadsPerRow;
                        const uint32_t kv_base_w = ((base_t + kt) * n_kv_heads + kv_h) * h_words;
                        const float4 fv = *reinterpret_cast<const float4*>(V + kv_base_w + (q << 2u));
                        const uint32_t d0 = q << 2u;
                        s_kv.vt[d0 + 0u][kt] = static_cast<__fp16>(fv.x);
                        s_kv.vt[d0 + 1u][kt] = static_cast<__fp16>(fv.y);
                        s_kv.vt[d0 + 2u][kt] = static_cast<__fp16>(fv.z);
                        s_kv.vt[d0 + 3u][kt] = static_cast<__fp16>(fv.w);
                    }
                } else {
                    constexpr uint32_t kWordsPerRow = HD >> 2u;
                    for (uint32_t idx = tid; idx < cnt * kWordsPerRow; idx += 128u) {
                        const uint32_t kt = idx / kWordsPerRow;
                        const uint32_t w  = idx % kWordsPerRow;
                        const uint32_t kv_base_w = ((base_t + kt) * n_kv_heads + kv_h) * h_words;
                        const float sc = __uint_as_float(V[kv_base_w]);
                        const uint32_t pk = V[kv_base_w + 1u + w];
                        const uint32_t d0 = w << 2u;
                        s_kv.vt[d0 + 0u][kt] = static_cast<__fp16>(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * sc);
                        s_kv.vt[d0 + 1u][kt] = static_cast<__fp16>(static_cast<float>(static_cast<int8_t>((pk >> 8u) & 0xFFu)) * sc);
                        s_kv.vt[d0 + 2u][kt] = static_cast<__fp16>(static_cast<float>(static_cast<int8_t>((pk >> 16u) & 0xFFu)) * sc);
                        s_kv.vt[d0 + 3u][kt] = static_cast<__fp16>(static_cast<float>(static_cast<int8_t>((pk >> 24u) & 0xFFu)) * sc);
                    }
                }
            }
            if (cnt < 16u) {
                for (uint32_t idx = tid; idx < (16u - cnt) * HD; idx += 128u) {
                    s_kv.vt[idx / (16u - cnt)][cnt + (idx % (16u - cnt))] = static_cast<__fp16>(0.0f);
                }
            }
        };

        for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 32u) {
            const uint32_t tile_n = min(32u, wg_max_kv - t0);
            const uint32_t n0 = min(16u, tile_n);

            load_k_half_512(t0, n0);
            __syncthreads();
            v8f s0 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (uint32_t qt = 0u; qt < kNTiles; ++qt) {
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    q_frag[qt], ld_frag_u2(&s_kv.k[r16][d_off + (qt << 4u)]), s0);
            }

            v8f s1 = {0,0,0,0,0,0,0,0};
            if (tile_n > 16u) {
                __syncthreads();
                load_k_half_512(t0 + 16u, tile_n - 16u);
                __syncthreads();
                #pragma unroll
                for (uint32_t qt = 0u; qt < kNTiles; ++qt) {
                    s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        q_frag[qt], ld_frag_u2(&s_kv.k[r16][d_off + (qt << 4u)]), s1);
                }
            }

            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t sr = 2u * e + half_w;
                s_S[wx][sr][r16]       = s0[e];
                s_S[wx][sr][16u + r16] = s1[e];
            }
            __syncthreads();

            // 4 warps x 4 rows each = 16 rows softmax over 32 K cols!
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t r  = warp * 4u + i;
                const uint32_t tq = q0 + r;
                const uint32_t tk = t0 + lane;
                const uint32_t my_max = causal ? min(seq_kv, pos_offset + tq + 1u) : seq_kv;
                const uint32_t my_min = (sliding_window > 0u && my_max > sliding_window) ? (my_max - sliding_window) : 0u;
                const bool active = (tq < seq_q) && (lane < tile_n) && (tk >= my_min) && (tk < my_max);
                float score = -3.402823466e+38f;
                if (active) {
                    score = (s_S[0][r][lane] + s_S[1][r][lane] + s_S[2][r][lane] + s_S[3][r][lane]) * scale_l2;
                    if (use_softcap) score = logit_softcap * tanhf(score / logit_softcap) * kLog2E;
                }
                float rmax = score;
                for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor(rmax, off, 32));
                if (rmax > -1.0e30f) {
                    const float m_old = s_m[r], m_new = fmaxf(m_old, rmax);
                    const float alpha = (m_old > -1.0e30f) ? exp2f(m_old - m_new) : 0.0f;
                    const float p = active ? exp2f(score - m_new) : 0.0f;
                    float rsum = p;
                    for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor(rsum, off, 32);
                    s_P[r][lane] = static_cast<__fp16>(p);
                    if (lane == 0u) { s_m[r] = m_new; s_l[r] = s_l[r] * alpha + rsum; s_alpha[r] = alpha; }
                } else {
                    s_P[r][lane] = static_cast<__fp16>(0.0f);
                    if (lane == 0u) s_alpha[r] = 1.0f;
                }
            }

            load_v_half_512(t0, n0);
            __syncthreads();

            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float a_sc = s_alpha[2u * e + half_w];
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) o_acc[nt][e] *= a_sc;
            }
            {
                const v16hf ap0 = ld_frag_u2(&s_P[r16][0u]);
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    o_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        ap0, ld_frag_u2(&s_kv.vt[d_off + nt * 16u + r16][0u]), o_acc[nt]);
                }
            }
            if (tile_n > 16u) {
                __syncthreads();
                load_v_half_512(t0 + 16u, tile_n - 16u);
                __syncthreads();
                const v16hf ap1 = ld_frag_u2(&s_P[r16][16u]);
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    o_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        ap1, ld_frag_u2(&s_kv.vt[d_off + nt * 16u + r16][0u]), o_acc[nt]);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = 2u * e + half_w;
            const uint32_t tq = q0 + r;
            if (tq < seq_q) {
                const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                float* o_ptr = O + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    o_ptr[d_off + nt * 16u + r16] = o_acc[nt][e] * inv_l;
                }
            }
        }
        return;
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)seq_q; (void)seq_kv; (void)n_heads;
    (void)n_kv_heads; (void)pos_offset; (void)scale; (void)causal; (void)sliding_window;
    (void)logit_softcap; (void)kv_dtype;
#endif
}

// 8. GQA-Grouped Tensor Core FlashAttention-2 Prefill (sm_80..sm_120 Blackwell):
//    Packs G_PACK query heads sharing the SAME KV head x (32 / G_PACK) tokens into each Br=32 tile!
//    - 4x to 8x FEWER KV DRAM reads and I8/NVFP4 -> FP16 dequantizations (huge win for Qwen4 GQA 8:1 & NemoChonk 16:1!)
//    - Tighter causal window (only 4 or 8 tokens wide per block -> ~8x less masked diagonal waste!)
//    - Uses ldmatrix.x4 / ldmatrix.x2 / ldmatrix.x2.trans + exp2f fast online softmax!
//    Grid = ((seq_q + Q_PER_BLK - 1) / Q_PER_BLK, n_kv_heads * (gqa / G_PACK)), block = 256.
template <uint32_t HD, uint32_t G_PACK>
__global__ void __launch_bounds__(256)
k_attention_prefill_wmma_gqa(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                             const uint32_t* __restrict__ V, float* __restrict__ O,
                             uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                             uint32_t n_kv_heads, uint32_t pos_offset,
                             float scale, uint32_t causal, uint32_t sliding_window,
                             float logit_softcap, uint32_t kv_dtype) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint32_t kQPerBlk  = 32u / G_PACK;    // 4 (G_PACK=8), 8 (G_PACK=4), or 32 (G_PACK=1)
    constexpr uint32_t kGShift   = (G_PACK == 8u) ? 3u : ((G_PACK == 4u) ? 2u : 0u);
    constexpr uint32_t kGMask    = G_PACK - 1u;
    constexpr uint32_t kLdm      = HD + 8u;
    constexpr uint32_t kQuarterD = HD >> 2u;
    constexpr uint32_t kNTiles   = kQuarterD >> 3u;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t groupID = lane >> 2u;
    const uint32_t tid4    = lane & 3u;
    const uint32_t wy      = warp >> 2u;
    const uint32_t wx      = warp & 3u;

    const uint32_t q0      = blockIdx.x * kQPerBlk;
    const uint32_t gqa     = n_heads / n_kv_heads;
    const uint32_t g_grps  = (G_PACK == 1u) ? gqa : (gqa >> kGShift);
    const uint32_t kv_h    = (G_PACK == 1u) ? (blockIdx.y / gqa) : (blockIdx.y / g_grps);
    const uint32_t hg      = (G_PACK == 1u) ? (blockIdx.y % gqa) : (blockIdx.y % g_grps);
    const uint32_t h_base  = kv_h * gqa + ((G_PACK == 1u) ? hg : (hg << kGShift));
    if (q0 >= seq_q || kv_h >= n_kv_heads) return;

    const uint32_t h_words = kv_head_words_dev(kv_dtype, HD);

    extern __shared__ __align__(16) uint8_t dyn_smem_gqa[];
    half (*s_Q)[kLdm]  = reinterpret_cast<half (*)[kLdm]>(dyn_smem_gqa);
    half (*s_KV)[kLdm] = reinterpret_cast<half (*)[kLdm]>(dyn_smem_gqa + 32u * kLdm * sizeof(half));
    __shared__ alignas(16) float s_S[32][36];
    __shared__ alignas(16) half  s_P[32][40];
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_alpha[32];
    __shared__ float s_fp4[16];

    if (tid < 16u) s_fp4[tid] = kv_fp4_e2m1_to_f32(tid);

    // 1. Load Q[q0 + (r/G_PACK), h_base + (r%G_PACK), 0..HD-1] -> s_Q[32][kLdm]
    {
        constexpr uint32_t kPairs = 32u * (HD >> 1u);
        for (uint32_t idx = tid; idx < kPairs; idx += 256u) {
            const uint32_t r  = idx / (HD >> 1u);
            const uint32_t d  = (idx % (HD >> 1u)) << 1u;
            const uint32_t tq = q0 + (r >> kGShift);
            const uint32_t h  = h_base + (r & kGMask);
            half2 hv = __floats2half2_rn(0.0f, 0.0f);
            if (tq < seq_q) {
                const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD + d;
                hv = __floats2half2_rn(qp[0], qp[1]);
            }
            *reinterpret_cast<half2*>(&s_Q[r][d]) = hv;
        }
    }
    if (tid < 32u) {
        s_m[tid] = -3.402823466e+38f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[kNTiles][4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    const uint32_t q_last    = min(seq_q - 1u, q0 + kQPerBlk - 1u);
    const uint32_t wg_max_kv = causal ? min(seq_kv, pos_offset + q_last + 1u) : seq_kv;
    const uint32_t q0_max    = causal ? min(seq_kv, pos_offset + q0 + 1u) : seq_kv;
    const uint32_t wg_min_kv = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

    auto load_kv_tile = [&](const uint32_t* Src, uint32_t t0, uint32_t tile_n) {
        if (kv_dtype == 2u) {
            constexpr uint32_t kWordsPerRow = HD >> 2u;
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                float sc = 0.0f;
                if (lane == 0u) sc = __uint_as_float(Src[kv_base_w]);
                sc = __shfl_sync(0xFFFFFFFFu, sc, 0);
                const uint32_t* rp = Src + kv_base_w + 1u;
                #pragma unroll
                for (uint32_t w = lane; w < kWordsPerRow; w += 32u) {
                    const uint32_t pk = rp[w];
                    const float v0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * sc;
                    const float v1 = static_cast<float>(static_cast<int8_t>((pk >> 8u) & 0xFFu)) * sc;
                    const float v2 = static_cast<float>(static_cast<int8_t>((pk >> 16u) & 0xFFu)) * sc;
                    const float v3 = static_cast<float>(static_cast<int8_t>(pk >> 24u)) * sc;
                    *reinterpret_cast<half2*>(&s_KV[kt][(w << 2u) + 0u]) = __floats2half2_rn(v0, v1);
                    *reinterpret_cast<half2*>(&s_KV[kt][(w << 2u) + 2u]) = __floats2half2_rn(v2, v3);
                }
            }
        } else if (kv_dtype == 1u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const uint32_t* rp = Src + kv_base_w;
                #pragma unroll
                for (uint32_t p = lane; p < kPairsPerRow; p += 32u) {
                    *reinterpret_cast<uint32_t*>(&s_KV[kt][p << 1u]) = rp[p];
                }
            }
        } else if (kv_dtype == 0u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const float2* rp = reinterpret_cast<const float2*>(Src + kv_base_w);
                #pragma unroll
                for (uint32_t p = lane; p < kPairsPerRow; p += 32u) {
                    const float2 f2 = rp[p];
                    *reinterpret_cast<half2*>(&s_KV[kt][p << 1u]) = __floats2half2_rn(f2.x, f2.y);
                }
            }
        } else if (kv_dtype == 5u) {
            constexpr uint32_t kWordsPerRow = HD >> 3u;
            constexpr uint32_t kScW = (((HD + 15u) >> 4u) + 3u) >> 2u;
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                float sc = 0.0f;
                if (lane == 0u) sc = __uint_as_float(Src[kv_base_w]);
                sc = __shfl_sync(0xFFFFFFFFu, sc, 0);
                const uint32_t* scp = Src + kv_base_w + 1u;
                const uint32_t* rp  = Src + kv_base_w + 1u + kScW;
                #pragma unroll
                for (uint32_t w = lane; w < kWordsPerRow; w += 32u) {
                    const uint32_t blk = w >> 1u;
                    const uint32_t fp8 = (scp[blk >> 2u] >> ((blk & 3u) * 8u)) & 0xFFu;
                    const float eff_s  = sc * kv_fp8_e4m3_pos_to_f32(fp8);
                    const uint32_t pk  = rp[w];
                    const uint32_t d0  = w << 3u;
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
                    uint32_t h0, h1, h2, h3;
                    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
                        "cvt.u8.u32 b0, %4; cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
                        "bfe.u32 %1, %4, 8, 8; cvt.u8.u32 b1, %1; cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
                        "bfe.u32 %2, %4, 16, 8; cvt.u8.u32 b2, %2; cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
                        "bfe.u32 %3, %4, 24, 8; cvt.u8.u32 b3, %3; cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
                        : "=&r"(h0), "=&r"(h1), "=&r"(h2), "=r"(h3) : "r"(pk));
                    const half2 hs = __float2half2_rn(eff_s);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 0u]) = __hmul2(*reinterpret_cast<const half2*>(&h0), hs);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 2u]) = __hmul2(*reinterpret_cast<const half2*>(&h1), hs);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 4u]) = __hmul2(*reinterpret_cast<const half2*>(&h2), hs);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 6u]) = __hmul2(*reinterpret_cast<const half2*>(&h3), hs);
#else
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 0u]) = __floats2half2_rn(
                        s_fp4[pk & 0x0Fu] * eff_s, s_fp4[(pk >> 4u) & 0x0Fu] * eff_s);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 2u]) = __floats2half2_rn(
                        s_fp4[(pk >> 8u) & 0x0Fu] * eff_s, s_fp4[(pk >> 12u) & 0x0Fu] * eff_s);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 4u]) = __floats2half2_rn(
                        s_fp4[(pk >> 16u) & 0x0Fu] * eff_s, s_fp4[(pk >> 20u) & 0x0Fu] * eff_s);
                    *reinterpret_cast<half2*>(&s_KV[kt][d0 + 6u]) = __floats2half2_rn(
                        s_fp4[(pk >> 24u) & 0x0Fu] * eff_s, s_fp4[(pk >> 28u) & 0x0Fu] * eff_s);
#endif
                }
            }
        }
        if (tile_n < 32u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            for (uint32_t kt = tile_n + warp; kt < 32u; kt += 8u) {
                for (uint32_t p = lane; p < kPairsPerRow; p += 32u) {
                    *reinterpret_cast<half2*>(&s_KV[kt][p << 1u]) = z2;
                }
            }
        }
    };

    const uint32_t m_base_w     = wy * 16u;
    const uint32_t r0_w         = m_base_w + groupID;
    const uint32_t r1_w         = r0_w + 8u;
    const uint32_t a_ld_row     = m_base_w + (lane & 15u);
    const uint32_t a_ld_col_off = (lane >> 4u) << 3u;
    const uint32_t k_ld_row     = wx * 8u + (lane & 7u);
    const uint32_t k_ld_col_off = ((lane >> 3u) & 1u) << 3u;

    constexpr float kLog2E = 1.4426950408889634f;
    const bool use_softcap = (logit_softcap > 0.0f);
    const float scale_l2 = use_softcap ? scale : (scale * kLog2E);

    for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 32u) {
        const uint32_t tile_n = min(32u, wg_max_kv - t0);
        load_kv_tile(K, t0, tile_n);
        __syncthreads();

        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        #pragma unroll
        for (uint32_t kk = 0u; kk < HD; kk += 16u) {
            uint32_t a0, a1, a2, a3, b0, b1;
            fa2_ldmatrix_x4(a0, a1, a2, a3, &s_Q[a_ld_row][kk + a_ld_col_off]);
            fa2_ldmatrix_x2(b0, b1, &s_KV[k_ld_row][kk + k_ld_col_off]);
            fa2_mma_m16n8k16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1);
        }

        const uint32_t sc0 = wx * 8u + (tid4 << 1u);
        s_S[r0_w][sc0 + 0u] = s00;
        s_S[r0_w][sc0 + 1u] = s01;
        s_S[r1_w][sc0 + 0u] = s02;
        s_S[r1_w][sc0 + 1u] = s03;
        __syncthreads();

        const bool tile_fully_unmasked =
            (tile_n == 32u) && (q0 + kQPerBlk <= seq_q) && !use_softcap &&
            (!causal || (t0 + 32u <= pos_offset + q0 + 1u)) &&
            (sliding_window == 0u || (pos_offset + q_last + 1u <= sliding_window) ||
             (t0 >= pos_offset + q_last + 1u - sliding_window));

        if (tile_fully_unmasked) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t r = warp * 4u + i;
                const float score = s_S[r][lane] * scale_l2;
                float rmax = score;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 16));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
                const float m_old = s_m[r];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old > -1.0e30f) ? exp2f(m_old - m_new) : 0.0f;
                const float p = exp2f(score - m_new);
                float rsum = p;
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 16);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 8);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                s_P[r][lane] = __float2half(p);
                if (lane == 0u) {
                    s_m[r]     = m_new;
                    s_l[r]     = s_l[r] * alpha + rsum;
                    s_alpha[r] = alpha;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t r  = warp * 4u + i;
                const uint32_t tq = q0 + (r >> kGShift);
                const uint32_t tk = t0 + lane;
                const uint32_t my_max = causal ? min(seq_kv, pos_offset + tq + 1u) : seq_kv;
                const uint32_t my_min = (sliding_window > 0u && my_max > sliding_window) ? (my_max - sliding_window) : 0u;
                const bool active = (tq < seq_q) && (lane < tile_n) && (tk >= my_min) && (tk < my_max);

                float score = -3.402823466e+38f;
                if (active) {
                    score = s_S[r][lane] * scale_l2;
                    if (use_softcap) score = logit_softcap * tanhf(score / logit_softcap);
                }

                float rmax = score;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 16));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));

                if (rmax > -1.0e30f) {
                    const float m_old = s_m[r];
                    const float m_new = fmaxf(m_old, rmax);
                    const float alpha = (m_old > -1.0e30f)
                        ? (use_softcap ? expf(m_old - m_new) : exp2f(m_old - m_new)) : 0.0f;
                    const float p = active
                        ? (use_softcap ? expf(score - m_new) : exp2f(score - m_new)) : 0.0f;
                    float rsum = p;
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 16);
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 8);
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                    s_P[r][lane] = __float2half(p);
                    if (lane == 0u) {
                        s_m[r]     = m_new;
                        s_l[r]     = s_l[r] * alpha + rsum;
                        s_alpha[r] = alpha;
                    }
                } else {
                    s_P[r][lane] = __float2half(0.0f);
                    if (lane == 0u) s_alpha[r] = 1.0f;
                }
            }
        }
        __syncthreads();

        {
            const float a0 = s_alpha[r0_w];
            const float a1 = s_alpha[r1_w];
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                o_acc[nt][0] *= a0; o_acc[nt][1] *= a0;
                o_acc[nt][2] *= a1; o_acc[nt][3] *= a1;
            }
        }
        load_kv_tile(V, t0, tile_n);
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            uint32_t a0, a1, a2, a3;
            fa2_ldmatrix_x4(a0, a1, a2, a3, &s_P[a_ld_row][kk + a_ld_col_off]);
            const uint32_t v_ld_row = kk + (lane & 15u);
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                const uint32_t d_base = wx * kQuarterD + nt * 8u;
                uint32_t b0, b1;
                fa2_ldmatrix_x2_trans(b0, b1, &s_KV[v_ld_row][d_base]);
                fa2_mma_m16n8k16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                 a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const uint32_t tq0 = q0 + (r0_w >> kGShift);
    const uint32_t h0  = h_base + (r0_w & kGMask);
    const uint32_t tq1 = q0 + (r1_w >> kGShift);
    const uint32_t h1  = h_base + (r1_w & kGMask);
    const float inv_l0 = (s_l[r0_w] > 0.0f) ? (1.0f / s_l[r0_w]) : 0.0f;
    const float inv_l1 = (s_l[r1_w] > 0.0f) ? (1.0f / s_l[r1_w]) : 0.0f;

    if (tq0 < seq_q) {
        float* o_dst0 = O + (static_cast<std::size_t>(tq0) * n_heads + h0) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = wx * kQuarterD + nt * 8u + (tid4 << 1u);
            *reinterpret_cast<float2*>(o_dst0 + dc) = make_float2(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        }
    }
    if (tq1 < seq_q) {
        float* o_dst1 = O + (static_cast<std::size_t>(tq1) * n_heads + h1) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = wx * kQuarterD + nt * 8u + (tid4 << 1u);
            *reinterpret_cast<float2*>(o_dst1 + dc) = make_float2(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)seq_q; (void)seq_kv; (void)n_heads;
    (void)n_kv_heads; (void)pos_offset; (void)scale; (void)causal; (void)sliding_window;
    (void)logit_softcap; (void)kv_dtype;
#endif
}

// 9. Ultra-Fast Br=128, Bc=32 Register-Softmax FlashAttention-2 Prefill (sm_80..sm_120 Blackwell):
//    - 8 M-warps x 1 N-warp = 128 Q rows per CTA (4x fewer KV DRAM loads & I8/NVFP4 dequants than Br=32!)
//    - Packs G_PACK GQA query heads x (128 / G_PACK) tokens per CTA for tight causal window & L2 reuse
//    - 100% register-resident online softmax (ZERO s_S, ZERO s_P, ZERO softmax __syncthreads!)
//    - Zero-shuffle Q@K^T -> P@V fragment handoff + ldmatrix.x4 / x2 / x2.trans!
//    - Uses dynamic shared memory (~84.5 KB for HD=256, fits sm_80/86/89/90/120 with MaxDynamicSharedMemorySize).
template <uint32_t HD, uint32_t G_PACK>
__global__ void __launch_bounds__(256, 1)
k_attention_prefill_fa2_br128(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                              const uint32_t* __restrict__ V, float* __restrict__ O,
                              uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                              uint32_t n_kv_heads, uint32_t pos_offset,
                              float scale, uint32_t causal, uint32_t sliding_window,
                              float logit_softcap, uint32_t kv_dtype) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint32_t kBr       = 128u;
    constexpr uint32_t kQPerBlk  = kBr / G_PACK;   // 16 (G_PACK=8), 32 (G_PACK=4), 128 (G_PACK=1)
    constexpr uint32_t kGShift   = (G_PACK == 16u) ? 4u : ((G_PACK == 8u) ? 3u : ((G_PACK == 4u) ? 2u : 0u));
    constexpr uint32_t kGMask    = G_PACK - 1u;
    constexpr uint32_t kLdm      = HD + 8u;
    constexpr uint32_t kNTiles   = HD >> 3u;       // 8 (HD=64), 16 (HD=128), 32 (HD=256)

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;            // 0..7 -> owns 16 rows: [warp*16 .. warp*16+15]
    const uint32_t lane    = tid & 31u;
    const uint32_t grp     = lane >> 2u;           // 0..7
    const uint32_t tig     = lane & 3u;            // 0..3

    const uint32_t q0      = blockIdx.x * kQPerBlk;
    const uint32_t gqa     = n_heads / n_kv_heads;
    const uint32_t g_grps  = (G_PACK == 1u) ? gqa : (gqa >> kGShift);
    const uint32_t kv_h    = (G_PACK == 1u) ? (blockIdx.y / gqa) : (blockIdx.y / g_grps);
    const uint32_t hg      = (G_PACK == 1u) ? (blockIdx.y % gqa) : (blockIdx.y % g_grps);
    const uint32_t h_base  = kv_h * gqa + ((G_PACK == 1u) ? hg : (hg << kGShift));
    if (q0 >= seq_q || kv_h >= n_kv_heads) return;

    const uint32_t h_words = kv_head_words_dev(kv_dtype, HD);

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    half* s_Q  = reinterpret_cast<half*>(dyn_smem);                              // [128][kLdm]
    half* s_KV = s_Q + static_cast<std::size_t>(kBr) * kLdm;                     // [32][kLdm]
    __shared__ float s_fp4[16];
    if (tid < 16u) s_fp4[tid] = kv_fp4_e2m1_to_f32(tid);

    // 1. Load Q[128][HD] -> s_Q[128][kLdm] (vectorized float2 -> half2)
    {
        constexpr uint32_t kPairsPerRow = HD >> 1u;
        for (uint32_t r = warp; r < kBr; r += 8u) {
            const uint32_t tq = q0 + (r >> kGShift);
            const uint32_t h  = h_base + (r & kGMask);
            half* dst_r = s_Q + r * kLdm;
            if (tq < seq_q) {
                const float2* qp = reinterpret_cast<const float2*>(
                    Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD);
                #pragma unroll
                for (uint32_t p = lane; p < kPairsPerRow; p += 32u) {
                    const float2 f2 = qp[p];
                    *reinterpret_cast<half2*>(dst_r + (p << 1u)) = __floats2half2_rn(f2.x, f2.y);
                }
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (uint32_t p = lane; p < kPairsPerRow; p += 32u) {
                    *reinterpret_cast<half2*>(dst_r + (p << 1u)) = z2;
                }
            }
        }
    }
    __syncthreads();

    float o_acc[kNTiles][4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    float m0 = -3.402823466e+38f, l0 = 0.0f;
    float m1 = -3.402823466e+38f, l1 = 0.0f;

    const uint32_t q_last    = min(seq_q - 1u, q0 + kQPerBlk - 1u);
    const uint32_t wg_max_kv = causal ? min(seq_kv, pos_offset + q_last + 1u) : seq_kv;
    const uint32_t q0_max    = causal ? min(seq_kv, pos_offset + q0 + 1u) : seq_kv;
    const uint32_t wg_min_kv = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

    auto load_kv_tile = [&](const uint32_t* Src, uint32_t t0, uint32_t tile_n) {
        if (kv_dtype == 2u) {
            constexpr uint32_t kWordsPerRow = HD >> 2u;
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                float sc = 0.0f;
                if (lane == 0u) sc = __uint_as_float(Src[kv_base_w]);
                sc = __shfl_sync(0xFFFFFFFFu, sc, 0);
                const uint32_t* rp = Src + kv_base_w + 1u;
                half* dst_r = s_KV + kt * kLdm;
                #pragma unroll
                for (uint32_t w = lane; w < kWordsPerRow; w += 32u) {
                    const uint32_t pk = rp[w];
                    const float v0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * sc;
                    const float v1 = static_cast<float>(static_cast<int8_t>((pk >> 8u) & 0xFFu)) * sc;
                    const float v2 = static_cast<float>(static_cast<int8_t>((pk >> 16u) & 0xFFu)) * sc;
                    const float v3 = static_cast<float>(static_cast<int8_t>(pk >> 24u)) * sc;
                    *reinterpret_cast<half2*>(dst_r + (w << 2u) + 0u) = __floats2half2_rn(v0, v1);
                    *reinterpret_cast<half2*>(dst_r + (w << 2u) + 2u) = __floats2half2_rn(v2, v3);
                }
            }
        } else if (kv_dtype == 1u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const uint32_t* rp = Src + kv_base_w;
                half* dst_r = s_KV + kt * kLdm;
                #pragma unroll
                for (uint32_t p = lane; p < kPairsPerRow; p += 32u) {
                    *reinterpret_cast<uint32_t*>(dst_r + (p << 1u)) = rp[p];
                }
            }
        } else if (kv_dtype == 0u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const float2* rp = reinterpret_cast<const float2*>(Src + kv_base_w);
                half* dst_r = s_KV + kt * kLdm;
                #pragma unroll
                for (uint32_t p = lane; p < kPairsPerRow; p += 32u) {
                    const float2 f2 = rp[p];
                    *reinterpret_cast<half2*>(dst_r + (p << 1u)) = __floats2half2_rn(f2.x, f2.y);
                }
            }
        } else if (kv_dtype == 5u) {
            constexpr uint32_t kWordsPerRow = HD >> 3u;
            constexpr uint32_t kScW = (((HD + 15u) >> 4u) + 3u) >> 2u;
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                float sc = 0.0f;
                if (lane == 0u) sc = __uint_as_float(Src[kv_base_w]);
                sc = __shfl_sync(0xFFFFFFFFu, sc, 0);
                const uint32_t* scp = Src + kv_base_w + 1u;
                const uint32_t* rp  = Src + kv_base_w + 1u + kScW;
                half* dst_r = s_KV + kt * kLdm;
                #pragma unroll
                for (uint32_t w = lane; w < kWordsPerRow; w += 32u) {
                    const uint32_t blk = w >> 1u;
                    const uint32_t fp8 = (scp[blk >> 2u] >> ((blk & 3u) * 8u)) & 0xFFu;
                    const float eff_s  = sc * kv_fp8_e4m3_pos_to_f32(fp8);
                    const uint32_t pk  = rp[w];
                    const uint32_t d0  = w << 3u;
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
                    uint32_t h0, h1, h2, h3;
                    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
                        "cvt.u8.u32 b0, %4; cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
                        "bfe.u32 %1, %4, 8, 8; cvt.u8.u32 b1, %1; cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
                        "bfe.u32 %2, %4, 16, 8; cvt.u8.u32 b2, %2; cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
                        "bfe.u32 %3, %4, 24, 8; cvt.u8.u32 b3, %3; cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
                        : "=&r"(h0), "=&r"(h1), "=&r"(h2), "=r"(h3) : "r"(pk));
                    const half2 hs = __float2half2_rn(eff_s);
                    *reinterpret_cast<half2*>(dst_r + d0 + 0u) = __hmul2(*reinterpret_cast<const half2*>(&h0), hs);
                    *reinterpret_cast<half2*>(dst_r + d0 + 2u) = __hmul2(*reinterpret_cast<const half2*>(&h1), hs);
                    *reinterpret_cast<half2*>(dst_r + d0 + 4u) = __hmul2(*reinterpret_cast<const half2*>(&h2), hs);
                    *reinterpret_cast<half2*>(dst_r + d0 + 6u) = __hmul2(*reinterpret_cast<const half2*>(&h3), hs);
#else
                    *reinterpret_cast<half2*>(dst_r + d0 + 0u) = __floats2half2_rn(
                        s_fp4[pk & 0x0Fu] * eff_s, s_fp4[(pk >> 4u) & 0x0Fu] * eff_s);
                    *reinterpret_cast<half2*>(dst_r + d0 + 2u) = __floats2half2_rn(
                        s_fp4[(pk >> 8u) & 0x0Fu] * eff_s, s_fp4[(pk >> 12u) & 0x0Fu] * eff_s);
                    *reinterpret_cast<half2*>(dst_r + d0 + 4u) = __floats2half2_rn(
                        s_fp4[(pk >> 16u) & 0x0Fu] * eff_s, s_fp4[(pk >> 20u) & 0x0Fu] * eff_s);
                    *reinterpret_cast<half2*>(dst_r + d0 + 6u) = __floats2half2_rn(
                        s_fp4[(pk >> 24u) & 0x0Fu] * eff_s, s_fp4[(pk >> 28u) & 0x0Fu] * eff_s);
#endif
                }
            }
        }
        if (tile_n < 32u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            for (uint32_t kt = tile_n + warp; kt < 32u; kt += 8u) {
                half* dst_r = s_KV + kt * kLdm;
                for (uint32_t p = lane; p < kPairsPerRow; p += 32u) {
                    *reinterpret_cast<half2*>(dst_r + (p << 1u)) = z2;
                }
            }
        }
    };

    const uint32_t m_base_w     = warp * 16u;
    const uint32_t r0_w         = m_base_w + grp;
    const uint32_t r1_w         = r0_w + 8u;
    const uint32_t tq0          = q0 + (r0_w >> kGShift);
    const uint32_t tq1          = q0 + (r1_w >> kGShift);
    const uint32_t max_kv0      = causal ? min(seq_kv, pos_offset + tq0 + 1u) : seq_kv;
    const uint32_t max_kv1      = causal ? min(seq_kv, pos_offset + tq1 + 1u) : seq_kv;
    const uint32_t min_kv0      = (sliding_window > 0u && max_kv0 > sliding_window) ? (max_kv0 - sliding_window) : 0u;
    const uint32_t min_kv1      = (sliding_window > 0u && max_kv1 > sliding_window) ? (max_kv1 - sliding_window) : 0u;

    const uint32_t a_ld_row     = m_base_w + (lane & 15u);
    const uint32_t a_ld_col_off = (lane >> 4u) << 3u;
    const uint32_t k_ld_off     = (lane & 7u);
    const uint32_t k_ld_col_off = ((lane >> 3u) & 1u) << 3u;

    constexpr float kLog2E = 1.4426950408889634f;
    const bool use_softcap = (logit_softcap > 0.0f);
    const float scale_l2 = use_softcap ? scale : (scale * kLog2E);

    for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 32u) {
        const uint32_t tile_n = min(32u, wg_max_kv - t0);
        load_kv_tile(K, t0, tile_n);
        __syncthreads();

        // 2. Tensor Core S[16][32] = Q_warp[16][HD] @ K[32][HD]^T (4 m16n8 tiles per warp!)
        float s[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        #pragma unroll
        for (uint32_t kk = 0u; kk < HD; kk += 16u) {
            uint32_t a0, a1, a2, a3;
            fa2_ldmatrix_x4(a0, a1, a2, a3, s_Q + a_ld_row * kLdm + kk + a_ld_col_off);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t b0, b1;
                fa2_ldmatrix_x2(b0, b1, s_KV + (nt * 8u + k_ld_off) * kLdm + kk + k_ld_col_off);
                fa2_mma_m16n8k16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        // Done reading K from s_KV! Start loading V right after barrier while doing register softmax?
        // Wait: load_kv_tile needs s_KV free from all warps, so sync -> load V -> sync!
        __syncthreads();
        load_kv_tile(V, t0, tile_n);

        // 3. 100% Register-Resident Online Softmax (overlapped with V loads in L2/DRAM!)
        const bool tile_unmasked =
            (tile_n == 32u) && (q0 + kQPerBlk <= seq_q) && !use_softcap &&
            (!causal || (t0 + 32u <= pos_offset + q0 + 1u)) &&
            (sliding_window == 0u || (pos_offset + q_last + 1u <= sliding_window) ||
             (t0 >= pos_offset + q_last + 1u - sliding_window));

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
                const bool act00 = (tq0 < seq_q) && (c0 < tile_n) && (tk0 >= min_kv0) && (tk0 < max_kv0);
                const bool act01 = (tq0 < seq_q) && (c1 < tile_n) && (tk1 >= min_kv0) && (tk1 < max_kv0);
                const bool act10 = (tq1 < seq_q) && (c0 < tile_n) && (tk0 >= min_kv1) && (tk0 < max_kv1);
                const bool act11 = (tq1 < seq_q) && (c1 < tile_n) && (tk1 >= min_kv1) && (tk1 < max_kv1);
                s[nt][0] = act00 ? (use_softcap ? logit_softcap * tanhf((s[nt][0] * scale_l2) / logit_softcap) : s[nt][0] * scale_l2) : -3.402823466e+38f;
                s[nt][1] = act01 ? (use_softcap ? logit_softcap * tanhf((s[nt][1] * scale_l2) / logit_softcap) : s[nt][1] * scale_l2) : -3.402823466e+38f;
                s[nt][2] = act10 ? (use_softcap ? logit_softcap * tanhf((s[nt][2] * scale_l2) / logit_softcap) : s[nt][2] * scale_l2) : -3.402823466e+38f;
                s[nt][3] = act11 ? (use_softcap ? logit_softcap * tanhf((s[nt][3] * scale_l2) / logit_softcap) : s[nt][3] * scale_l2) : -3.402823466e+38f;
                rmax0 = fmaxf(rmax0, fmaxf(s[nt][0], s[nt][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s[nt][2], s[nt][3]));
            }
        }
        // Reduce max across the 4 threads (tig=0..3) owning the 32 columns of each row!
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float a0_scale = 1.0f, a1_scale = 1.0f;
        uint32_t p_reg[2][4]; // [kk_idx][a0..a3] directly in mma.m16n8k16 A-fragment layout!

        float rsum0 = 0.0f;
        const bool valid0 = (rmax0 > -1.0e30f);
        if (valid0) {
            const float m_new = fmaxf(m0, rmax0);
            a0_scale = (m0 > -1.0e30f) ? (use_softcap ? expf(m0 - m_new) : exp2f(m0 - m_new)) : 0.0f;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const float p0 = (s[nt][0] > -1.0e30f) ? (use_softcap ? expf(s[nt][0] - m_new) : exp2f(s[nt][0] - m_new)) : 0.0f;
                const float p1 = (s[nt][1] > -1.0e30f) ? (use_softcap ? expf(s[nt][1] - m_new) : exp2f(s[nt][1] - m_new)) : 0.0f;
                rsum0 += p0 + p1;
                const half2 h2 = __floats2half2_rn(p0, p1);
                uint32_t pk;
                memcpy(&pk, &h2, sizeof(pk));
                p_reg[nt >> 1u][(nt & 1u) ? 2u : 0u] = pk;
            }
            m0 = m_new;
        } else {
            p_reg[0][0] = 0u; p_reg[0][2] = 0u; p_reg[1][0] = 0u; p_reg[1][2] = 0u;
        }
        // Warp-convergent shuffle (prevents Blackwell sm_120a deadlock when rows in a warp diverge!)
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
        if (valid0) l0 = l0 * a0_scale + rsum0;

        float rsum1 = 0.0f;
        const bool valid1 = (rmax1 > -1.0e30f);
        if (valid1) {
            const float m_new = fmaxf(m1, rmax1);
            a1_scale = (m1 > -1.0e30f) ? (use_softcap ? expf(m1 - m_new) : exp2f(m1 - m_new)) : 0.0f;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const float p0 = (s[nt][2] > -1.0e30f) ? (use_softcap ? expf(s[nt][2] - m_new) : exp2f(s[nt][2] - m_new)) : 0.0f;
                const float p1 = (s[nt][3] > -1.0e30f) ? (use_softcap ? expf(s[nt][3] - m_new) : exp2f(s[nt][3] - m_new)) : 0.0f;
                rsum1 += p0 + p1;
                const half2 h2 = __floats2half2_rn(p0, p1);
                uint32_t pk;
                memcpy(&pk, &h2, sizeof(pk));
                p_reg[nt >> 1u][(nt & 1u) ? 3u : 1u] = pk;
            }
            m1 = m_new;
        } else {
            p_reg[0][1] = 0u; p_reg[0][3] = 0u; p_reg[1][1] = 0u; p_reg[1][3] = 0u;
        }
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
        if (valid1) l1 = l1 * a1_scale + rsum1;

        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            o_acc[nt][0] *= a0_scale; o_acc[nt][1] *= a0_scale;
            o_acc[nt][2] *= a1_scale; o_acc[nt][3] *= a1_scale;
        }
        __syncthreads();

        // 4. Tensor Core O[16][HD] += P[16][32] @ V[32][HD] (ZERO P smem loads, ldmatrix.x2.trans for V!)
        #pragma unroll
        for (uint32_t kk = 0u; kk < 2u; ++kk) {
            const uint32_t v_ld_row = (kk << 4u) + (lane & 15u);
            const uint32_t a0 = p_reg[kk][0];
            const uint32_t a1 = p_reg[kk][1];
            const uint32_t a2 = p_reg[kk][2];
            const uint32_t a3 = p_reg[kk][3];
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                uint32_t b0, b1;
                fa2_ldmatrix_x2_trans(b0, b1, s_KV + v_ld_row * kLdm + nt * 8u);
                fa2_mma_m16n8k16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                 a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const uint32_t h0 = h_base + (r0_w & kGMask);
    const uint32_t h1 = h_base + (r1_w & kGMask);
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if (tq0 < seq_q) {
        float* o_dst0 = O + (static_cast<std::size_t>(tq0) * n_heads + h0) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = nt * 8u + (tig << 1u);
            *reinterpret_cast<float2*>(o_dst0 + dc) = make_float2(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        }
    }
    if (tq1 < seq_q) {
        float* o_dst1 = O + (static_cast<std::size_t>(tq1) * n_heads + h1) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = nt * 8u + (tig << 1u);
            *reinterpret_cast<float2*>(o_dst1 + dc) = make_float2(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)seq_q; (void)seq_kv; (void)n_heads;
    (void)n_kv_heads; (void)pos_offset; (void)scale; (void)causal; (void)sliding_window;
    (void)logit_softcap; (void)kv_dtype;
#endif
}

// 10. Blackwell/Ampere Native INT8 Tensor Core FlashAttention-2 (kv_dtype == 2 I8):
//     - Br=64, Bc=32, 4 M-warps (128 threads), 35.8 KB smem -> 2 blocks/SM occupancy!
//     - ZERO K or V dequantization: feeds raw I8 KV cache directly into mma.m16n8k32.s8 / u8.s8 (4x peak TC rate!)
//     - Quantizes Q rows once to INT8 on load; folds per-token V scale into P_u8 before u8*s8 Tensor Core MMA!
//     - 100% register-resident online softmax (zero s_S, zero s_P, only 2 barriers per 32 KV tokens!).
__device__ __forceinline__ uint32_t kv_nvfp4_4_to_i8x4(uint32_t nib16, float sc_q) {
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    const half2 sc_h2 = __float2half2_rn(sc_q);
    const uint32_t sc_u = *reinterpret_cast<const uint32_t*>(&sc_h2);
    uint32_t out;
    asm("{\n\t.reg .b8 b0, b1;\n\t"
        ".reg .b16 f0, f1, f2, f3;\n\t"
        ".reg .b32 h0, h1, hi;\n\t"
        ".reg .s32 q0, q1, q2, q3;\n\t"
        "cvt.u8.u32 b0, %1; cvt.rn.f16x2.e2m1x2 h0, b0;\n\t"
        "bfe.u32 h1, %1, 8, 8; cvt.u8.u32 b1, h1; cvt.rn.f16x2.e2m1x2 h1, b1;\n\t"
        "mul.rn.f16x2 h0, h0, %2;\n\t"
        "mul.rn.f16x2 h1, h1, %2;\n\t"
        "mov.b32 {f0, f1}, h0;\n\t"
        "mov.b32 {f2, f3}, h1;\n\t"
        "cvt.rni.s32.f16 q0, f0; cvt.rni.s32.f16 q1, f1;\n\t"
        "cvt.rni.s32.f16 q2, f2; cvt.rni.s32.f16 q3, f3;\n\t"
        "cvt.pack.sat.s8.s32.b32 hi, q3, q2, 0;\n\t"
        "cvt.pack.sat.s8.s32.b32 %0, q1, q0, hi;\n\t}"
        : "=r"(out) : "r"(nib16), "r"(sc_u));
    return out;
#else
    const int q0 = max(-127, min(127, __float2int_rn(kv_fp4_e2m1_to_f32( nib16         & 0x0Fu) * sc_q)));
    const int q1 = max(-127, min(127, __float2int_rn(kv_fp4_e2m1_to_f32((nib16 >>  4u) & 0x0Fu) * sc_q)));
    const int q2 = max(-127, min(127, __float2int_rn(kv_fp4_e2m1_to_f32((nib16 >>  8u) & 0x0Fu) * sc_q)));
    const int q3 = max(-127, min(127, __float2int_rn(kv_fp4_e2m1_to_f32((nib16 >> 12u) & 0x0Fu) * sc_q)));
    return (static_cast<uint32_t>(q0) & 0xFFu) |
           ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
           ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
           ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
#endif
}

__device__ __forceinline__ uint32_t kv_fp8x2_e4m3_to_f16x2_scaled(uint32_t fp8x2_u32, uint32_t inv_h2_u) {
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    uint32_t out;
    asm("{\n\t.reg .b16 p16;\n\t"
        "cvt.u16.u32 p16, %1;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, p16;\n\t"
        "mul.rn.f16x2 %0, %0, %2;\n\t}"
        : "=r"(out) : "r"(fp8x2_u32), "r"(inv_h2_u));
    return out;
#else
    (void)fp8x2_u32; (void)inv_h2_u;
    return 0u;
#endif
}

__device__ __forceinline__ void kv_nvfp4_8_to_i8x8(uint32_t pk, uint32_t sc_u, float sc_q,
                                                   uint32_t& out_lo, uint32_t& out_hi) {
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    (void)sc_q;
    // IEEE FP16 magic-bias 1536.0 (0x6600): for x in [-127, 127], fma.rn.f16x2(e2m1, sc, 1536.0)
    // computes round_nearest_even(e2m1 * sc) + 1536 whose low byte is EXACT two's-complement int8!
    const uint32_t kBias = 0x66006600u;
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b32 h0, h1, h2, h3;\n\t"
        "cvt.u8.u32 b0, %2; cvt.rn.f16x2.e2m1x2 h0, b0;\n\t"
        "bfe.u32 h1, %2, 8, 8; cvt.u8.u32 b1, h1; cvt.rn.f16x2.e2m1x2 h1, b1;\n\t"
        "bfe.u32 h2, %2, 16, 8; cvt.u8.u32 b2, h2; cvt.rn.f16x2.e2m1x2 h2, b2;\n\t"
        "bfe.u32 h3, %2, 24, 8; cvt.u8.u32 b3, h3; cvt.rn.f16x2.e2m1x2 h3, b3;\n\t"
        "fma.rn.f16x2 h0, h0, %3, %4; fma.rn.f16x2 h1, h1, %3, %4;\n\t"
        "fma.rn.f16x2 h2, h2, %3, %4; fma.rn.f16x2 h3, h3, %3, %4;\n\t"
        "prmt.b32 %0, h0, h1, 0x6420;\n\t"
        "prmt.b32 %1, h2, h3, 0x6420;\n\t}"
        : "=&r"(out_lo), "=r"(out_hi) : "r"(pk), "r"(sc_u), "r"(kBias));
#else
    (void)sc_u;
    out_lo = kv_nvfp4_4_to_i8x4(pk & 0xFFFFu, sc_q);
    out_hi = kv_nvfp4_4_to_i8x4(pk >> 16u, sc_q);
#endif
}

template <uint32_t HD, uint32_t G_PACK, uint32_t KV_DT = 2u, bool SPLIT_K = false>
__global__ void __launch_bounds__(256, 1)
k_attention_prefill_fa2_i8_tc(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                              const uint32_t* __restrict__ V, float* __restrict__ O,
                              uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                              uint32_t n_kv_heads, uint32_t pos_offset,
                              float scale, uint32_t causal, uint32_t sliding_window,
                              float logit_softcap,
                              uint32_t num_splits = 1u,
                              float* __restrict__ PartialO = nullptr,
                              float* __restrict__ PartialML = nullptr,
                              const uint32_t* __restrict__ pos_ptr = nullptr) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint32_t kBr       = 128u;           // 8 warps x 16 rows -> 2x K/V reuse & 0 tw loop!
    constexpr uint32_t kQPerBlk  = kBr / G_PACK;   // 16 (G_PACK=8), 32 (G_PACK=4), 128 (G_PACK=1)
    constexpr uint32_t kGShift   = (G_PACK == 16u) ? 4u : ((G_PACK == 8u) ? 3u : ((G_PACK == 4u) ? 2u : 0u));
    constexpr uint32_t kGMask    = G_PACK - 1u;
    constexpr uint32_t kLdmB     = HD + 16u;       // 16-byte aligned, padded for bank conflicts
    constexpr uint32_t kWords    = HD >> 2u;       // 16 / 32 / 64 uint32s per row
    constexpr uint32_t kNTiles   = HD >> 3u;       // 8 / 16 / 32 m16n8 tiles

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;              // 0..7 -> owns 16 rows [warp*16 .. warp*16+15]
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2u;             // 0..7
    const uint32_t tig   = lane & 3u;              // 0..3

    const uint32_t q0     = blockIdx.x * kQPerBlk;
    const uint32_t gqa    = n_heads / n_kv_heads;
    const uint32_t g_grps = (G_PACK == 1u) ? gqa : (gqa >> kGShift);
    const uint32_t kv_h   = (G_PACK == 1u) ? (blockIdx.y / gqa) : (blockIdx.y / g_grps);
    const uint32_t hg     = (G_PACK == 1u) ? (blockIdx.y % gqa) : (blockIdx.y % g_grps);
    const uint32_t h_base = kv_h * gqa + ((G_PACK == 1u) ? hg : (hg << kGShift));
    if (q0 >= seq_q || kv_h >= n_kv_heads) return;

    const uint32_t m_base_w     = warp * 16u;
    const uint32_t r0_w         = m_base_w + grp;
    const uint32_t r1_w         = r0_w + 8u;
    const uint32_t tq0          = q0 + (r0_w >> kGShift);
    const uint32_t tq1          = q0 + (r1_w >> kGShift);
    const uint32_t h0           = h_base + (r0_w & kGMask);
    const uint32_t h1           = h_base + (r1_w & kGMask);
    const uint32_t eff_pos      = pos_ptr ? *pos_ptr : pos_offset;
    const uint32_t eff_seq_kv   = pos_ptr ? (eff_pos + seq_q) : seq_kv;
    const uint32_t q_last       = min(seq_q - 1u, q0 + kQPerBlk - 1u);
    const uint32_t wg_max_kv    = causal ? min(eff_seq_kv, eff_pos + q_last + 1u) : eff_seq_kv;
    const uint32_t q0_max       = causal ? min(eff_seq_kv, eff_pos + q0 + 1u) : eff_seq_kv;
    const uint32_t wg_min_kv    = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

    uint32_t loop_min = wg_min_kv;
    uint32_t loop_max = wg_max_kv;
    if constexpr (SPLIT_K) {
        const uint32_t sp = blockIdx.z;
        const uint32_t span = (wg_max_kv > wg_min_kv) ? (wg_max_kv - wg_min_kv) : 0u;
        const uint32_t n_tiles_kv = (span + 31u) >> 5u;
        const uint32_t tiles_per_sp = (n_tiles_kv + num_splits - 1u) / num_splits;
        loop_min = wg_min_kv + (sp * tiles_per_sp) * 32u;
        loop_max = min(wg_max_kv, loop_min + tiles_per_sp * 32u);
        if (loop_min >= loop_max) {
            if (tig == 0u) {
                if (tq0 < seq_q) {
                    const std::size_t slot0 = (static_cast<std::size_t>(tq0) * n_heads + h0) * num_splits + sp;
                    reinterpret_cast<float2*>(PartialML)[slot0] = make_float2(-3.402823466e+38f, 0.0f);
                }
                if (tq1 < seq_q) {
                    const std::size_t slot1 = (static_cast<std::size_t>(tq1) * n_heads + h1) * num_splits + sp;
                    reinterpret_cast<float2*>(PartialML)[slot1] = make_float2(-3.402823466e+38f, 0.0f);
                }
            }
            return;
        }
    }

    constexpr uint32_t kScW = (KV_DT == 5u) ? ((((HD + 15u) >> 4u) + 3u) >> 2u) : 0u;
    const uint32_t h_words  = (KV_DT == 5u) ? (1u + kScW + (HD >> 3u)) : (1u + kWords);

    // Dynamic shared memory (53.5 KB at HD=256) so Br=128 (8 warps) fits cleanly with 2x K/V reuse!
    extern __shared__ __align__(16) uint8_t fa2_smem[];
    int8_t   (*s_Q)[kLdmB] = reinterpret_cast<int8_t (*)[kLdmB]>(fa2_smem);
    int8_t   (*s_K)[kLdmB] = reinterpret_cast<int8_t (*)[kLdmB]>(fa2_smem + kBr * kLdmB);
    uint32_t (*s_VT)[9]    = reinterpret_cast<uint32_t (*)[9]>(fa2_smem + (kBr + 32u) * kLdmB);
    __shared__ float s_qsc[kBr];
    __shared__ float s_ksc[32];
    __shared__ float s_vsc[32];

    // 1. Load & per-row quantize Q[128][HD] -> s_Q[128][kLdmB] (int8) + s_qsc[128]!
    for (uint32_t r = warp; r < kBr; r += 8u) {
        const uint32_t tq = q0 + (r >> kGShift);
        const uint32_t h  = h_base + (r & kGMask);
        if (tq < seq_q) {
            const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
            float amax = 0.0f;
            if constexpr (kWords >= 32u) {
                float q_tmp[HD >> 5u];
                #pragma unroll
                for (uint32_t s = 0u; s < (HD >> 5u); ++s) {
                    const uint32_t d = (lane << 2u) + (s >> 2u) * 128u + (s & 3u);
                    const float v = qp[d];
                    q_tmp[s] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                const float q_sc = amax * (1.0f / 127.0f);
                const float inv  = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
                if (lane == 0u) s_qsc[r] = q_sc;
                #pragma unroll
                for (uint32_t b = 0u; b < (kWords >> 5u); ++b) {
                    const uint32_t w = b * 32u + lane;
                    uint32_t pk = 0u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        int qi = __float2int_rn(q_tmp[b * 4u + j] * inv);
                        qi = max(-127, min(127, qi));
                        pk |= (static_cast<uint32_t>(qi) & 0xFFu) << (j * 8u);
                    }
                    *reinterpret_cast<uint32_t*>(&s_Q[r][w << 2u]) = pk;
                }
            } else {
                float4 f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (lane < kWords) {
                    f4 = *reinterpret_cast<const float4*>(qp + (lane << 2u));
                    amax = fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f4.z), fabsf(f4.w)));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                const float q_sc = amax * (1.0f / 127.0f);
                const float inv  = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
                if (lane == 0u) s_qsc[r] = q_sc;
                if (lane < kWords) {
                    int q0i = max(-127, min(127, __float2int_rn(f4.x * inv)));
                    int q1i = max(-127, min(127, __float2int_rn(f4.y * inv)));
                    int q2i = max(-127, min(127, __float2int_rn(f4.z * inv)));
                    int q3i = max(-127, min(127, __float2int_rn(f4.w * inv)));
                    *reinterpret_cast<uint32_t*>(&s_Q[r][lane << 2u]) =
                        (static_cast<uint32_t>(q0i) & 0xFFu) |
                        ((static_cast<uint32_t>(q1i) & 0xFFu) << 8u) |
                        ((static_cast<uint32_t>(q2i) & 0xFFu) << 16u) |
                        ((static_cast<uint32_t>(q3i) & 0xFFu) << 24u);
                }
            }
        } else {
            if (lane == 0u) s_qsc[r] = 0.0f;
            for (uint32_t w = lane; w < kWords; w += 32u) {
                *reinterpret_cast<uint32_t*>(&s_Q[r][w << 2u]) = 0u;
            }
        }
    }
    __syncthreads();

    float o_acc[kNTiles][4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    float m0 = -3.402823466e+38f, l0 = 0.0f;
    float m1 = -3.402823466e+38f, l1 = 0.0f;

    const uint32_t max_kv0      = causal ? min(eff_seq_kv, eff_pos + tq0 + 1u) : eff_seq_kv;
    const uint32_t max_kv1      = causal ? min(eff_seq_kv, eff_pos + tq1 + 1u) : eff_seq_kv;
    const uint32_t min_kv0      = (sliding_window > 0u && max_kv0 > sliding_window) ? (max_kv0 - sliding_window) : 0u;
    const uint32_t min_kv1      = (sliding_window > 0u && max_kv1 > sliding_window) ? (max_kv1 - sliding_window) : 0u;

    constexpr float kLog2E = 1.4426950408889634f;
    const bool use_softcap = (logit_softcap > 0.0f);
    const float qsc0_s = s_qsc[r0_w] * (use_softcap ? scale : (scale * kLog2E));
    const float qsc1_s = s_qsc[r1_w] * (use_softcap ? scale : (scale * kLog2E));

    const uint32_t a_ld_row     = m_base_w + (lane & 15u);
    const uint32_t a_ld_col_off = (lane >> 4u) << 4u;        // 0 or 16 bytes
    const uint32_t k_ld_off     = (lane & 7u);
    const uint32_t k_ld_col_off = ((lane >> 3u) & 1u) << 4u; // 0 or 16 bytes
    const uint32_t shfl_lo      = grp * 4u + ((tig & 1u) << 1u);
    const uint32_t shfl_hi      = shfl_lo + 1u;

    for (uint32_t t0 = loop_min; t0 < loop_max; t0 += 32u) {
        const uint32_t tile_n = min(32u, loop_max - t0);

        // 2. Load raw INT8 K + 4x4-transposed raw INT8 V in ONE warp pass (8 warps = 1 tw each, 0 loop!)
        {
            const uint32_t tw  = warp;
            const uint32_t kt0 = tw << 2u;
            const bool v0 = (kt0 + 0u < tile_n);
            const bool v1 = (kt0 + 1u < tile_n);
            const bool v2 = (kt0 + 2u < tile_n);
            const bool v3 = (kt0 + 3u < tile_n);
            const uint32_t b0 = ((t0 + kt0 + 0u) * n_kv_heads + kv_h) * h_words;
            const uint32_t b1 = ((t0 + kt0 + 1u) * n_kv_heads + kv_h) * h_words;
            const uint32_t b2 = ((t0 + kt0 + 2u) * n_kv_heads + kv_h) * h_words;
            const uint32_t b3 = ((t0 + kt0 + 3u) * n_kv_heads + kv_h) * h_words;
            constexpr float kScMul = (KV_DT == 5u) ? (2688.0f / 127.0f) : 1.0f;
            if (lane == 0u) {
                s_ksc[kt0 + 0u] = v0 ? (__uint_as_float(__ldg(K + b0)) * kScMul) : 0.0f;
                s_ksc[kt0 + 1u] = v1 ? (__uint_as_float(__ldg(K + b1)) * kScMul) : 0.0f;
                s_ksc[kt0 + 2u] = v2 ? (__uint_as_float(__ldg(K + b2)) * kScMul) : 0.0f;
                s_ksc[kt0 + 3u] = v3 ? (__uint_as_float(__ldg(K + b3)) * kScMul) : 0.0f;
                s_vsc[kt0 + 0u] = v0 ? (__uint_as_float(__ldg(V + b0)) * kScMul) : 0.0f;
                s_vsc[kt0 + 1u] = v1 ? (__uint_as_float(__ldg(V + b1)) * kScMul) : 0.0f;
                s_vsc[kt0 + 2u] = v2 ? (__uint_as_float(__ldg(V + b2)) * kScMul) : 0.0f;
                s_vsc[kt0 + 3u] = v3 ? (__uint_as_float(__ldg(V + b3)) * kScMul) : 0.0f;
            }
            if constexpr (KV_DT == 5u) {
                constexpr float kInv2688 = 127.0f / 2688.0f;
                constexpr uint32_t kDatW = HD >> 3u;  // 8 (HD=64), 16 (HD=128), 32 (HD=256)
                constexpr uint32_t kBlks = HD >> 4u;  // 4 (HD=64),  8 (HD=128), 16 (HD=256)
                auto store_vt4 = [&](uint32_t d_base, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
                    const uint32_t t01_lo = __byte_perm(w0, w1, 0x5140u);
                    const uint32_t t23_lo = __byte_perm(w2, w3, 0x5140u);
                    const uint32_t t01_hi = __byte_perm(w0, w1, 0x7362u);
                    const uint32_t t23_hi = __byte_perm(w2, w3, 0x7362u);
                    s_VT[d_base + 0u][tw] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                    s_VT[d_base + 1u][tw] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                    s_VT[d_base + 2u][tw] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                    s_VT[d_base + 3u][tw] = __byte_perm(t01_hi, t23_hi, 0x7632u);
                };
#if (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
                const half2 kInvH2 = __float2half2_rn(kInv2688);
                const uint32_t kInvH2U = *reinterpret_cast<const uint32_t*>(&kInvH2);
                if constexpr (HD == 256u) {
                    // Batched 4-token Blackwell FP8x2->FP16x2 scale decode (32 lanes = 4 tokens x 8 pairs = 100% full!)
                    // + 4x overlapping __ldg nibble loads + FP16 magic-bias FMA -> INT8x8!
                    const uint32_t tok_i  = lane >> 3u;
                    const uint32_t pair_i = lane & 7u;
                    const uint32_t b_t    = (tok_i == 0u) ? b0 : ((tok_i == 1u) ? b1 : ((tok_i == 2u) ? b2 : b3));
                    const bool     v_t    = (tok_i == 0u) ? v0 : ((tok_i == 1u) ? v1 : ((tok_i == 2u) ? v2 : v3));
                    const uint32_t sc_sel = (lane & 2u) ? 0x3232u : 0x1010u;
                    const uint32_t sh_b   = lane >> 2u;

                    uint32_t k_pair = 0u;
                    if (v_t) {
                        const uint32_t sw = __ldg(K + b_t + 1u + (pair_i >> 1u));
                        k_pair = kv_fp8x2_e4m3_to_f16x2_scaled((sw >> ((pair_i & 1u) << 4u)) & 0xFFFFu, kInvH2U);
                    }
                    const uint32_t kp0 = v0 ? __ldg(K + b0 + 1u + kScW + lane) : 0u;
                    const uint32_t kp1 = v1 ? __ldg(K + b1 + 1u + kScW + lane) : 0u;
                    const uint32_t kp2 = v2 ? __ldg(K + b2 + 1u + kScW + lane) : 0u;
                    const uint32_t kp3 = v3 ? __ldg(K + b3 + 1u + kScW + lane) : 0u;
                    {
                        uint32_t lo, hi, sp, su;
                        sp = __shfl_sync(0xFFFFFFFFu, k_pair, 0u  + sh_b); su = __byte_perm(sp, sp, sc_sel);
                        kv_nvfp4_8_to_i8x8(kp0, su, 0.0f, lo, hi);
                        *reinterpret_cast<uint2*>(&s_K[kt0 + 0u][lane << 3u]) = make_uint2(lo, hi);
                        sp = __shfl_sync(0xFFFFFFFFu, k_pair, 8u  + sh_b); su = __byte_perm(sp, sp, sc_sel);
                        kv_nvfp4_8_to_i8x8(kp1, su, 0.0f, lo, hi);
                        *reinterpret_cast<uint2*>(&s_K[kt0 + 1u][lane << 3u]) = make_uint2(lo, hi);
                        sp = __shfl_sync(0xFFFFFFFFu, k_pair, 16u + sh_b); su = __byte_perm(sp, sp, sc_sel);
                        kv_nvfp4_8_to_i8x8(kp2, su, 0.0f, lo, hi);
                        *reinterpret_cast<uint2*>(&s_K[kt0 + 2u][lane << 3u]) = make_uint2(lo, hi);
                        sp = __shfl_sync(0xFFFFFFFFu, k_pair, 24u + sh_b); su = __byte_perm(sp, sp, sc_sel);
                        kv_nvfp4_8_to_i8x8(kp3, su, 0.0f, lo, hi);
                        *reinterpret_cast<uint2*>(&s_K[kt0 + 3u][lane << 3u]) = make_uint2(lo, hi);
                    }

                    uint32_t v_pair = 0u;
                    if (v_t) {
                        const uint32_t sw = __ldg(V + b_t + 1u + (pair_i >> 1u));
                        v_pair = kv_fp8x2_e4m3_to_f16x2_scaled((sw >> ((pair_i & 1u) << 4u)) & 0xFFFFu, kInvH2U);
                    }
                    const uint32_t vp0 = v0 ? __ldg(V + b0 + 1u + kScW + lane) : 0u;
                    const uint32_t vp1 = v1 ? __ldg(V + b1 + 1u + kScW + lane) : 0u;
                    const uint32_t vp2 = v2 ? __ldg(V + b2 + 1u + kScW + lane) : 0u;
                    const uint32_t vp3 = v3 ? __ldg(V + b3 + 1u + kScW + lane) : 0u;
                    uint32_t v0l, v0h, v1l, v1h, v2l, v2h, v3l, v3h;
                    {
                        uint32_t sp, su;
                        sp = __shfl_sync(0xFFFFFFFFu, v_pair, 0u  + sh_b); su = __byte_perm(sp, sp, sc_sel);
                        kv_nvfp4_8_to_i8x8(vp0, su, 0.0f, v0l, v0h);
                        sp = __shfl_sync(0xFFFFFFFFu, v_pair, 8u  + sh_b); su = __byte_perm(sp, sp, sc_sel);
                        kv_nvfp4_8_to_i8x8(vp1, su, 0.0f, v1l, v1h);
                        sp = __shfl_sync(0xFFFFFFFFu, v_pair, 16u + sh_b); su = __byte_perm(sp, sp, sc_sel);
                        kv_nvfp4_8_to_i8x8(vp2, su, 0.0f, v2l, v2h);
                        sp = __shfl_sync(0xFFFFFFFFu, v_pair, 24u + sh_b); su = __byte_perm(sp, sp, sc_sel);
                        kv_nvfp4_8_to_i8x8(vp3, su, 0.0f, v3l, v3h);
                    }
                    store_vt4((lane << 3u) + 0u, v0l, v1l, v2l, v3l);
                    store_vt4((lane << 3u) + 4u, v0h, v1h, v2h, v3h);
                } else if constexpr (HD == 128u) {
                    // Half-warp overlap + batched 4-token Blackwell FP8x2->FP16x2 scale decode (all 32 lanes = 4 K + 4 V!)
                    const bool is_v = (lane >= 16u);
                    const uint32_t l = lane & 15u;
                    const uint32_t* Src = is_v ? V : K;
                    const uint32_t tok_i  = l >> 2u;
                    const uint32_t pair_i = l & 3u;
                    const uint32_t b_t    = (tok_i == 0u) ? b0 : ((tok_i == 1u) ? b1 : ((tok_i == 2u) ? b2 : b3));
                    const bool     v_t    = (tok_i == 0u) ? v0 : ((tok_i == 1u) ? v1 : ((tok_i == 2u) ? v2 : v3));
                    uint32_t kv_pair = 0u;
                    if (v_t) {
                        const uint32_t sw = __ldg(Src + b_t + 1u + (pair_i >> 1u));
                        kv_pair = kv_fp8x2_e4m3_to_f16x2_scaled((sw >> ((pair_i & 1u) << 4u)) & 0xFFFFu, kInvH2U);
                    }
                    const uint32_t p0 = v0 ? __ldg(Src + b0 + 1u + kScW + l) : 0u;
                    const uint32_t p1 = v1 ? __ldg(Src + b1 + 1u + kScW + l) : 0u;
                    const uint32_t p2 = v2 ? __ldg(Src + b2 + 1u + kScW + l) : 0u;
                    const uint32_t p3 = v3 ? __ldg(Src + b3 + 1u + kScW + l) : 0u;
                    const uint32_t sc_sel = (l & 2u) ? 0x3232u : 0x1010u;
                    const uint32_t sh_b   = (is_v ? 16u : 0u) + (l >> 2u);
                    uint32_t l0, h0, l1, h1, l2, h2, l3, h3, sp, su;
                    sp = __shfl_sync(0xFFFFFFFFu, kv_pair, sh_b + 0u);  su = __byte_perm(sp, sp, sc_sel);
                    kv_nvfp4_8_to_i8x8(p0, su, 0.0f, l0, h0);
                    sp = __shfl_sync(0xFFFFFFFFu, kv_pair, sh_b + 4u);  su = __byte_perm(sp, sp, sc_sel);
                    kv_nvfp4_8_to_i8x8(p1, su, 0.0f, l1, h1);
                    sp = __shfl_sync(0xFFFFFFFFu, kv_pair, sh_b + 8u);  su = __byte_perm(sp, sp, sc_sel);
                    kv_nvfp4_8_to_i8x8(p2, su, 0.0f, l2, h2);
                    sp = __shfl_sync(0xFFFFFFFFu, kv_pair, sh_b + 12u); su = __byte_perm(sp, sp, sc_sel);
                    kv_nvfp4_8_to_i8x8(p3, su, 0.0f, l3, h3);
                    if (!is_v) {
                        *reinterpret_cast<uint2*>(&s_K[kt0 + 0u][l << 3u]) = make_uint2(l0, h0);
                        *reinterpret_cast<uint2*>(&s_K[kt0 + 1u][l << 3u]) = make_uint2(l1, h1);
                        *reinterpret_cast<uint2*>(&s_K[kt0 + 2u][l << 3u]) = make_uint2(l2, h2);
                        *reinterpret_cast<uint2*>(&s_K[kt0 + 3u][l << 3u]) = make_uint2(l3, h3);
                    } else {
                        store_vt4((l << 3u) + 0u, l0, l1, l2, l3);
                        store_vt4((l << 3u) + 4u, h0, h1, h2, h3);
                    }
                } else {
                    const uint32_t src_lane = (lane < kDatW) ? (lane >> 1u) : 0u;
                    auto dec8_tok = [&](const uint32_t* Src, uint32_t base, bool ok, uint32_t& lo, uint32_t& hi) {
                        if (!ok) { lo = 0u; hi = 0u; return; }
                        uint32_t sc_u_l = 0u;
                        if (lane < kBlks) {
                            const uint32_t fp8 = (__ldg(Src + base + 1u + (lane >> 2u)) >> ((lane & 3u) * 8u)) & 0xFFu;
                            const half2 h2 = __float2half2_rn(kv_fp8_e4m3_pos_to_f32(fp8) * kInv2688);
                            sc_u_l = *reinterpret_cast<const uint32_t*>(&h2);
                        }
                        const uint32_t sc_u = __shfl_sync(0xFFFFFFFFu, sc_u_l, src_lane);
                        if (lane < kDatW) {
                            const uint32_t pk = __ldg(Src + base + 1u + kScW + lane);
                            kv_nvfp4_8_to_i8x8(pk, sc_u, 0.0f, lo, hi);
                        } else {
                            lo = 0u; hi = 0u;
                        }
                    };
                    uint32_t lo, hi;
                    dec8_tok(K, b0, v0, lo, hi);
                    if (lane < kDatW) *reinterpret_cast<uint2*>(&s_K[kt0 + 0u][lane << 3u]) = make_uint2(lo, hi);
                    dec8_tok(K, b1, v1, lo, hi);
                    if (lane < kDatW) *reinterpret_cast<uint2*>(&s_K[kt0 + 1u][lane << 3u]) = make_uint2(lo, hi);
                    dec8_tok(K, b2, v2, lo, hi);
                    if (lane < kDatW) *reinterpret_cast<uint2*>(&s_K[kt0 + 2u][lane << 3u]) = make_uint2(lo, hi);
                    dec8_tok(K, b3, v3, lo, hi);
                    if (lane < kDatW) *reinterpret_cast<uint2*>(&s_K[kt0 + 3u][lane << 3u]) = make_uint2(lo, hi);

                    uint32_t v0l, v0h, v1l, v1h, v2l, v2h, v3l, v3h;
                    dec8_tok(V, b0, v0, v0l, v0h);
                    dec8_tok(V, b1, v1, v1l, v1h);
                    dec8_tok(V, b2, v2, v2l, v2h);
                    dec8_tok(V, b3, v3, v3l, v3h);
                    if (lane < kDatW) {
                        store_vt4((lane << 3u) + 0u, v0l, v1l, v2l, v3l);
                        store_vt4((lane << 3u) + 4u, v0h, v1h, v2h, v3h);
                    }
                }
#else
                const uint32_t src_lane = (lane < kDatW) ? (lane >> 1u) : 0u;
                auto dec8_tok = [&](const uint32_t* Src, uint32_t base, bool ok, uint32_t& lo, uint32_t& hi) {
                    if (!ok) { lo = 0u; hi = 0u; return; }
                    float sc_q_l = 0.0f;
                    if (lane < kBlks) {
                        const uint32_t fp8 = (__ldg(Src + base + 1u + (lane >> 2u)) >> ((lane & 3u) * 8u)) & 0xFFu;
                        sc_q_l = kv_fp8_e4m3_pos_to_f32(fp8) * kInv2688;
                    }
                    const float sc_q = __shfl_sync(0xFFFFFFFFu, sc_q_l, src_lane);
                    if (lane < kDatW) {
                        const uint32_t pk = __ldg(Src + base + 1u + kScW + lane);
                        kv_nvfp4_8_to_i8x8(pk, 0u, sc_q, lo, hi);
                    } else {
                        lo = 0u; hi = 0u;
                    }
                };
                uint32_t lo, hi;
                dec8_tok(K, b0, v0, lo, hi);
                if (lane < kDatW) *reinterpret_cast<uint2*>(&s_K[kt0 + 0u][lane << 3u]) = make_uint2(lo, hi);
                dec8_tok(K, b1, v1, lo, hi);
                if (lane < kDatW) *reinterpret_cast<uint2*>(&s_K[kt0 + 1u][lane << 3u]) = make_uint2(lo, hi);
                dec8_tok(K, b2, v2, lo, hi);
                if (lane < kDatW) *reinterpret_cast<uint2*>(&s_K[kt0 + 2u][lane << 3u]) = make_uint2(lo, hi);
                dec8_tok(K, b3, v3, lo, hi);
                if (lane < kDatW) *reinterpret_cast<uint2*>(&s_K[kt0 + 3u][lane << 3u]) = make_uint2(lo, hi);

                uint32_t v0l, v0h, v1l, v1h, v2l, v2h, v3l, v3h;
                dec8_tok(V, b0, v0, v0l, v0h);
                dec8_tok(V, b1, v1, v1l, v1h);
                dec8_tok(V, b2, v2, v2l, v2h);
                dec8_tok(V, b3, v3, v3l, v3h);
                if (lane < kDatW) {
                    store_vt4((lane << 3u) + 0u, v0l, v1l, v2l, v3l);
                    store_vt4((lane << 3u) + 4u, v0h, v1h, v2h, v3h);
                }
#endif
            } else {
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    const uint32_t kw0 = v0 ? __ldg(K + b0 + 1u + w) : 0u;
                    const uint32_t kw1 = v1 ? __ldg(K + b1 + 1u + w) : 0u;
                    const uint32_t kw2 = v2 ? __ldg(K + b2 + 1u + w) : 0u;
                    const uint32_t kw3 = v3 ? __ldg(K + b3 + 1u + w) : 0u;
                    const uint32_t vw0 = v0 ? __ldg(V + b0 + 1u + w) : 0u;
                    const uint32_t vw1 = v1 ? __ldg(V + b1 + 1u + w) : 0u;
                    const uint32_t vw2 = v2 ? __ldg(V + b2 + 1u + w) : 0u;
                    const uint32_t vw3 = v3 ? __ldg(V + b3 + 1u + w) : 0u;
                    *reinterpret_cast<uint32_t*>(&s_K[kt0 + 0u][w << 2u]) = kw0;
                    *reinterpret_cast<uint32_t*>(&s_K[kt0 + 1u][w << 2u]) = kw1;
                    *reinterpret_cast<uint32_t*>(&s_K[kt0 + 2u][w << 2u]) = kw2;
                    *reinterpret_cast<uint32_t*>(&s_K[kt0 + 3u][w << 2u]) = kw3;
                    const uint32_t t01_lo = __byte_perm(vw0, vw1, 0x5140u);
                    const uint32_t t23_lo = __byte_perm(vw2, vw3, 0x5140u);
                    const uint32_t t01_hi = __byte_perm(vw0, vw1, 0x7362u);
                    const uint32_t t23_hi = __byte_perm(vw2, vw3, 0x7362u);
                    const uint32_t d_base = w << 2u;
                    s_VT[d_base + 0u][tw] = __byte_perm(t01_lo, t23_lo, 0x5410u);
                    s_VT[d_base + 1u][tw] = __byte_perm(t01_lo, t23_lo, 0x7632u);
                    s_VT[d_base + 2u][tw] = __byte_perm(t01_hi, t23_hi, 0x5410u);
                    s_VT[d_base + 3u][tw] = __byte_perm(t01_hi, t23_hi, 0x7632u);
                }
            }
        }
        __syncthreads();

        // 3. INT8 Tensor Core S[16][32] = Q_i8 @ K_i8^T (k=32 per MMA -> ONLY HD/32 iterations!)
        int32_t si[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        #pragma unroll
        for (uint32_t kk = 0u; kk < HD; kk += 32u) {
            uint32_t a0, a1, a2, a3;
            fa2_ldmatrix_x4(a0, a1, a2, a3, &s_Q[a_ld_row][kk + a_ld_col_off]);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t b0, b1;
                fa2_ldmatrix_x2(b0, b1, &s_K[nt * 8u + k_ld_off][kk + k_ld_col_off]);
                fa2_mma_m16n8k32_s8(si[nt][0], si[nt][1], si[nt][2], si[nt][3],
                                    a0, a1, a2, a3, b0, b1);
            }
        }

        // 4. Register-Resident Online Softmax + V-scale folding -> P_u8[16][32]!
        const bool tile_unmasked =
            (tile_n == 32u) && (q0 + kQPerBlk <= seq_q) && !use_softcap &&
            (!causal || (t0 + 32u <= eff_pos + q0 + 1u)) &&
            (sliding_window == 0u || (eff_pos + q_last + 1u <= sliding_window) ||
             (t0 >= eff_pos + q_last + 1u - sliding_window));

        float sf[4][4];
        float rmax0 = -3.402823466e+38f;
        float rmax1 = -3.402823466e+38f;
        if (tile_unmasked) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t c0 = nt * 8u + (tig << 1u);
                const float ks0 = s_ksc[c0];
                const float ks1 = s_ksc[c0 + 1u];
                sf[nt][0] = static_cast<float>(si[nt][0]) * (qsc0_s * ks0);
                sf[nt][1] = static_cast<float>(si[nt][1]) * (qsc0_s * ks1);
                sf[nt][2] = static_cast<float>(si[nt][2]) * (qsc1_s * ks0);
                sf[nt][3] = static_cast<float>(si[nt][3]) * (qsc1_s * ks1);
                rmax0 = fmaxf(rmax0, fmaxf(sf[nt][0], sf[nt][1]));
                rmax1 = fmaxf(rmax1, fmaxf(sf[nt][2], sf[nt][3]));
            }
        } else {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t c0 = nt * 8u + (tig << 1u);
                const uint32_t c1 = c0 + 1u;
                const uint32_t tk0 = t0 + c0;
                const uint32_t tk1 = t0 + c1;
                const float ks0 = s_ksc[c0];
                const float ks1 = s_ksc[c1];
                const bool act00 = (tq0 < seq_q) && (c0 < tile_n) && (tk0 >= min_kv0) && (tk0 < max_kv0);
                const bool act01 = (tq0 < seq_q) && (c1 < tile_n) && (tk1 >= min_kv0) && (tk1 < max_kv0);
                const bool act10 = (tq1 < seq_q) && (c0 < tile_n) && (tk0 >= min_kv1) && (tk0 < max_kv1);
                const bool act11 = (tq1 < seq_q) && (c1 < tile_n) && (tk1 >= min_kv1) && (tk1 < max_kv1);
                float v00 = static_cast<float>(si[nt][0]) * (qsc0_s * ks0);
                float v01 = static_cast<float>(si[nt][1]) * (qsc0_s * ks1);
                float v10 = static_cast<float>(si[nt][2]) * (qsc1_s * ks0);
                float v11 = static_cast<float>(si[nt][3]) * (qsc1_s * ks1);
                if (use_softcap) {
                    v00 = logit_softcap * tanhf(v00 / logit_softcap);
                    v01 = logit_softcap * tanhf(v01 / logit_softcap);
                    v10 = logit_softcap * tanhf(v10 / logit_softcap);
                    v11 = logit_softcap * tanhf(v11 / logit_softcap);
                }
                sf[nt][0] = act00 ? v00 : -3.402823466e+38f;
                sf[nt][1] = act01 ? v01 : -3.402823466e+38f;
                sf[nt][2] = act10 ? v10 : -3.402823466e+38f;
                sf[nt][3] = act11 ? v11 : -3.402823466e+38f;
                rmax0 = fmaxf(rmax0, fmaxf(sf[nt][0], sf[nt][1]));
                rmax1 = fmaxf(rmax1, fmaxf(sf[nt][2], sf[nt][3]));
            }
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float a0_scale = 1.0f, a1_scale = 1.0f;
        float pv_sc0 = 0.0f, pv_sc1 = 0.0f;
        uint32_t p0_16[4] = {0u, 0u, 0u, 0u};
        uint32_t p1_16[4] = {0u, 0u, 0u, 0u};

        {
            float rsum = 0.0f;
            float pv_max = 0.0f;
            float pv[4][2];
            const bool valid0 = (rmax0 > -1.0e30f);
            if (valid0) {
                const float m_new = fmaxf(m0, rmax0);
                a0_scale = (m0 > -1.0e30f) ? (use_softcap ? expf(m0 - m_new) : exp2f(m0 - m_new)) : 0.0f;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const uint32_t c0 = nt * 8u + (tig << 1u);
                    const float p0 = (sf[nt][0] > -1.0e30f) ? (use_softcap ? expf(sf[nt][0] - m_new) : exp2f(sf[nt][0] - m_new)) : 0.0f;
                    const float p1 = (sf[nt][1] > -1.0e30f) ? (use_softcap ? expf(sf[nt][1] - m_new) : exp2f(sf[nt][1] - m_new)) : 0.0f;
                    rsum += p0 + p1;
                    pv[nt][0] = p0 * s_vsc[c0];
                    pv[nt][1] = p1 * s_vsc[c0 + 1u];
                    pv_max = fmaxf(pv_max, fmaxf(pv[nt][0], pv[nt][1]));
                }
                m0 = m_new;
            }
            // Warp-convergent shuffles (prevents Blackwell sm_120a deadlock when rows in a warp diverge!)
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            pv_max = fmaxf(pv_max, __shfl_xor_sync(0xFFFFFFFFu, pv_max, 1));
            pv_max = fmaxf(pv_max, __shfl_xor_sync(0xFFFFFFFFu, pv_max, 2));
            if (valid0) {
                l0 = l0 * a0_scale + rsum;
                pv_sc0 = pv_max * (1.0f / 255.0f);
                const float inv_pv = (pv_max > 0.0f) ? (255.0f / pv_max) : 0.0f;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const uint32_t q0u = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pv[nt][0] * inv_pv))));
                    const uint32_t q1u = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pv[nt][1] * inv_pv))));
                    p0_16[nt] = q0u | (q1u << 8u);
                }
            }
        }

        {
            float rsum = 0.0f;
            float pv_max = 0.0f;
            float pv[4][2];
            const bool valid1 = (rmax1 > -1.0e30f);
            if (valid1) {
                const float m_new = fmaxf(m1, rmax1);
                a1_scale = (m1 > -1.0e30f) ? (use_softcap ? expf(m1 - m_new) : exp2f(m1 - m_new)) : 0.0f;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const uint32_t c0 = nt * 8u + (tig << 1u);
                    const float p0 = (sf[nt][2] > -1.0e30f) ? (use_softcap ? expf(sf[nt][2] - m_new) : exp2f(sf[nt][2] - m_new)) : 0.0f;
                    const float p1 = (sf[nt][3] > -1.0e30f) ? (use_softcap ? expf(sf[nt][3] - m_new) : exp2f(sf[nt][3] - m_new)) : 0.0f;
                    rsum += p0 + p1;
                    pv[nt][0] = p0 * s_vsc[c0];
                    pv[nt][1] = p1 * s_vsc[c0 + 1u];
                    pv_max = fmaxf(pv_max, fmaxf(pv[nt][0], pv[nt][1]));
                }
                m1 = m_new;
            }
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            pv_max = fmaxf(pv_max, __shfl_xor_sync(0xFFFFFFFFu, pv_max, 1));
            pv_max = fmaxf(pv_max, __shfl_xor_sync(0xFFFFFFFFu, pv_max, 2));
            if (valid1) {
                l1 = l1 * a1_scale + rsum;
                pv_sc1 = pv_max * (1.0f / 255.0f);
                const float inv_pv = (pv_max > 0.0f) ? (255.0f / pv_max) : 0.0f;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const uint32_t q0u = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pv[nt][0] * inv_pv))));
                    const uint32_t q1u = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pv[nt][1] * inv_pv))));
                    p1_16[nt] = q0u | (q1u << 8u);
                }
            }
        }

        const uint32_t p0_lo0 = __shfl_sync(0xFFFFFFFFu, p0_16[0], shfl_lo);
        const uint32_t p0_hi0 = __shfl_sync(0xFFFFFFFFu, p0_16[0], shfl_hi);
        const uint32_t p0_lo1 = __shfl_sync(0xFFFFFFFFu, p0_16[1], shfl_lo);
        const uint32_t p0_hi1 = __shfl_sync(0xFFFFFFFFu, p0_16[1], shfl_hi);
        const uint32_t p0_lo2 = __shfl_sync(0xFFFFFFFFu, p0_16[2], shfl_lo);
        const uint32_t p0_hi2 = __shfl_sync(0xFFFFFFFFu, p0_16[2], shfl_hi);
        const uint32_t p0_lo3 = __shfl_sync(0xFFFFFFFFu, p0_16[3], shfl_lo);
        const uint32_t p0_hi3 = __shfl_sync(0xFFFFFFFFu, p0_16[3], shfl_hi);

        const uint32_t p1_lo0 = __shfl_sync(0xFFFFFFFFu, p1_16[0], shfl_lo);
        const uint32_t p1_hi0 = __shfl_sync(0xFFFFFFFFu, p1_16[0], shfl_hi);
        const uint32_t p1_lo1 = __shfl_sync(0xFFFFFFFFu, p1_16[1], shfl_lo);
        const uint32_t p1_hi1 = __shfl_sync(0xFFFFFFFFu, p1_16[1], shfl_hi);
        const uint32_t p1_lo2 = __shfl_sync(0xFFFFFFFFu, p1_16[2], shfl_lo);
        const uint32_t p1_hi2 = __shfl_sync(0xFFFFFFFFu, p1_16[2], shfl_hi);
        const uint32_t p1_lo3 = __shfl_sync(0xFFFFFFFFu, p1_16[3], shfl_lo);
        const uint32_t p1_hi3 = __shfl_sync(0xFFFFFFFFu, p1_16[3], shfl_hi);

        const uint32_t pa0 = (tig < 2u) ? (p0_lo0 | (p0_hi0 << 16u)) : (p0_lo1 | (p0_hi1 << 16u));
        const uint32_t pa1 = (tig < 2u) ? (p1_lo0 | (p1_hi0 << 16u)) : (p1_lo1 | (p1_hi1 << 16u));
        const uint32_t pa2 = (tig < 2u) ? (p0_lo2 | (p0_hi2 << 16u)) : (p0_lo3 | (p0_hi3 << 16u));
        const uint32_t pa3 = (tig < 2u) ? (p1_lo2 | (p1_hi2 << 16u)) : (p1_lo3 | (p1_hi3 << 16u));

        // Hoist o_acc rescaling out of MMA loop (skipped on ~95% of tiles at 16K where m is unchanged!)
        if (a0_scale != 1.0f) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                o_acc[nt][0] *= a0_scale;
                o_acc[nt][1] *= a0_scale;
            }
        }
        if (a1_scale != 1.0f) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                o_acc[nt][2] *= a1_scale;
                o_acc[nt][3] *= a1_scale;
            }
        }
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t d_col = nt * 8u + grp;
            const uint32_t b0 = s_VT[d_col][tig];
            const uint32_t b1 = s_VT[d_col][4u + tig];
            int32_t oi0 = 0, oi1 = 0, oi2 = 0, oi3 = 0;
            fa2_mma_m16n8k32_u8s8(oi0, oi1, oi2, oi3, pa0, pa1, pa2, pa3, b0, b1);
            o_acc[nt][0] = fmaf(static_cast<float>(oi0), pv_sc0, o_acc[nt][0]);
            o_acc[nt][1] = fmaf(static_cast<float>(oi1), pv_sc0, o_acc[nt][1]);
            o_acc[nt][2] = fmaf(static_cast<float>(oi2), pv_sc1, o_acc[nt][2]);
            o_acc[nt][3] = fmaf(static_cast<float>(oi3), pv_sc1, o_acc[nt][3]);
        }
        __syncthreads();
    }

    if constexpr (SPLIT_K) {
        const uint32_t sp = blockIdx.z;
        constexpr float kLn2 = 0.6931471805599453f;
        if (tq0 < seq_q) {
            const std::size_t slot0 = (static_cast<std::size_t>(tq0) * n_heads + h0) * num_splits + sp;
            if (tig == 0u) {
                const float m0_ln = (l0 > 0.0f) ? (use_softcap ? m0 : (m0 * kLn2)) : -3.402823466e+38f;
                reinterpret_cast<float2*>(PartialML)[slot0] = make_float2(m0_ln, l0);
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
        if (tq1 < seq_q) {
            const std::size_t slot1 = (static_cast<std::size_t>(tq1) * n_heads + h1) * num_splits + sp;
            if (tig == 0u) {
                const float m1_ln = (l1 > 0.0f) ? (use_softcap ? m1 : (m1 * kLn2)) : -3.402823466e+38f;
                reinterpret_cast<float2*>(PartialML)[slot1] = make_float2(m1_ln, l1);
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

    if (tq0 < seq_q) {
        float* o_dst0 = O + (static_cast<std::size_t>(tq0) * n_heads + h0) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = nt * 8u + (tig << 1u);
            *reinterpret_cast<float2*>(o_dst0 + dc) = make_float2(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        }
    }
    if (tq1 < seq_q) {
        float* o_dst1 = O + (static_cast<std::size_t>(tq1) * n_heads + h1) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = nt * 8u + (tig << 1u);
            *reinterpret_cast<float2*>(o_dst1 + dc) = make_float2(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)seq_q; (void)seq_kv; (void)n_heads;
    (void)n_kv_heads; (void)pos_offset; (void)scale; (void)causal; (void)sliding_window; (void)pos_ptr;
    (void)logit_softcap; (void)num_splits; (void)PartialO; (void)PartialML;
#endif
}

} // namespace si::gpu
