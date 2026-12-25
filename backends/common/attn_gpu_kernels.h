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
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | ((mant + (1u << (shift - 1u))) >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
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
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL)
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

// 3. Split-K FlashDecoding Stage 2: grid = (n_heads)
__global__ void k_attention_reduce(const float* __restrict__ PartialO,
                                   const float* __restrict__ PartialML,
                                   float* __restrict__ O,
                                   uint32_t n_heads, uint32_t head_dim,
                                   uint32_t num_splits, uint32_t kv_dtype) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= n_heads) return;
    __shared__ float s_vec[512];
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_scale[32];
    __shared__ float s_inv_l;
    __shared__ uint32_t s_direct_skip;
    const uint32_t tid = threadIdx.x;
    const uint32_t row_h = t * n_heads + h;
    const uint32_t base_slot = row_h * num_splits;

    // Single coalesced load of PartialML[0..num_splits-1] into LDS (vs 32 serial global loads/thread!).
    if (tid < num_splits && tid < 32u) {
        const float2 ml = reinterpret_cast<const float2*>(PartialML)[base_slot + tid];
        s_m[tid] = ml.x;
        s_l[tid] = ml.y;
        if (tid == 0u) s_direct_skip = (ml.y < 0.0f) ? 1u : 0u;
    }
    __syncthreads();
    if (s_direct_skip) return;

    if (tid == 0u) {
        float mg = -3.402823466e+38f;
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
            if (s_l[sp] > 0.0f) mg = fmaxf(mg, s_m[sp]);
        }
        float lg = 0.0f;
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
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
            const bool has1 = (tid + 64u) < hd4;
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
                        const float4 v1 = po4[p4_base + tid + 64u];
                        acc1.x = fmaf(v1.x, sc, acc1.x);
                        acc1.y = fmaf(v1.y, sc, acc1.y);
                        acc1.z = fmaf(v1.z, sc, acc1.z);
                        acc1.w = fmaf(v1.w, sc, acc1.w);
                    }
                }
            }
            o4[tid] = make_float4(acc0.x * inv_l, acc0.y * inv_l, acc0.z * inv_l, acc0.w * inv_l);
            if (has1) {
                o4[tid + 64u] = make_float4(acc1.x * inv_l, acc1.y * inv_l, acc1.z * inv_l, acc1.w * inv_l);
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
                const uint32_t d = tid + s * 64u;
                if (d < head_dim) o_acc[s] = fmaf(PartialO[po_base + d], scale_s, o_acc[s]);
            }
        }
    }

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

    const uint32_t rot = (rope_dim > 0u && rope_dim <= head_dim) ? rope_dim : head_dim;
    const uint32_t half_d = rot >> 1u;
    const uint32_t base_pos = d_pos ? *d_pos : pos_offset;
    const float pos = static_cast<float>(base_pos + tok);
    for (uint32_t i = tid; i < half_d; i += 64u) {
        const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rot));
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
    if (rot < head_dim) {
        for (uint32_t d = rot + tid; d < head_dim; d += 64u) {
            ptr[d] = s_head[d];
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
                                    float logit_softcap, uint32_t kv_dtype) {
    const uint32_t lane = threadIdx.x;
    const uint32_t ly   = threadIdx.y;
    const uint32_t tid  = ly * 32u + lane;
    const uint32_t q0   = blockIdx.x * 4u;
    const uint32_t h    = blockIdx.y;
    if (q0 >= seq_q || h >= n_heads) return;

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

template <uint32_t HD>
__global__ void __launch_bounds__(256)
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
        if (kv_dtype == 2u) {
            constexpr uint32_t kWordsPerRow = HD >> 2u;
            const uint32_t total_w = tile_n * kWordsPerRow;
            for (uint32_t idx = tid; idx < total_w; idx += 256u) {
                const uint32_t kt = idx / kWordsPerRow;
                const uint32_t w  = idx % kWordsPerRow;
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const float sc = __uint_as_float(Src[kv_base_w]);
                const uint32_t pk = Src[kv_base_w + 1u + w];
                const float v0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * sc;
                const float v1 = static_cast<float>(static_cast<int8_t>((pk >> 8u) & 0xFFu)) * sc;
                const float v2 = static_cast<float>(static_cast<int8_t>((pk >> 16u) & 0xFFu)) * sc;
                const float v3 = static_cast<float>(static_cast<int8_t>(pk >> 24u)) * sc;
                *reinterpret_cast<half2*>(&s_KV[kt][(w << 2u) + 0u]) = __floats2half2_rn(v0, v1);
                *reinterpret_cast<half2*>(&s_KV[kt][(w << 2u) + 2u]) = __floats2half2_rn(v2, v3);
            }
        } else if (kv_dtype == 0u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            const uint32_t total_p = tile_n * kPairsPerRow;
            for (uint32_t idx = tid; idx < total_p; idx += 256u) {
                const uint32_t kt = idx / kPairsPerRow;
                const uint32_t p  = idx % kPairsPerRow;
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const float v0 = __uint_as_float(Src[kv_base_w + (p << 1u)]);
                const float v1 = __uint_as_float(Src[kv_base_w + (p << 1u) + 1u]);
                *reinterpret_cast<half2*>(&s_KV[kt][p << 1u]) = __floats2half2_rn(v0, v1);
            }
        } else if (kv_dtype == 1u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            const uint32_t total_p = tile_n * kPairsPerRow;
            for (uint32_t idx = tid; idx < total_p; idx += 256u) {
                const uint32_t kt = idx / kPairsPerRow;
                const uint32_t p  = idx % kPairsPerRow;
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                *reinterpret_cast<uint32_t*>(&s_KV[kt][p << 1u]) = Src[kv_base_w + p];
            }
        } else if (kv_dtype == 5u) {
            // Fast 256-thread NVFP4 KV load using 1-cycle s_fp4[16] smem LUT!
            constexpr uint32_t kWordsPerRow = HD >> 3u;
            constexpr uint32_t kScW = (((HD + 15u) >> 4u) + 3u) >> 2u;
            const uint32_t total_w = tile_n * kWordsPerRow;
            for (uint32_t idx = tid; idx < total_w; idx += 256u) {
                const uint32_t kt = idx / kWordsPerRow;
                const uint32_t w  = idx % kWordsPerRow;
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const float sc = __uint_as_float(Src[kv_base_w]);
                const uint32_t blk = w >> 1u;
                const uint32_t fp8 = (Src[kv_base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
                const float eff_s  = sc * kv_fp8_e4m3_pos_to_f32(fp8);
                const uint32_t pk  = Src[kv_base_w + 1u + kScW + w];
                const uint32_t d0  = w << 3u;
                *reinterpret_cast<half2*>(&s_KV[kt][d0 + 0u]) = __floats2half2_rn(
                    s_fp4[pk & 0x0Fu] * eff_s, s_fp4[(pk >> 4u) & 0x0Fu] * eff_s);
                *reinterpret_cast<half2*>(&s_KV[kt][d0 + 2u]) = __floats2half2_rn(
                    s_fp4[(pk >> 8u) & 0x0Fu] * eff_s, s_fp4[(pk >> 12u) & 0x0Fu] * eff_s);
                *reinterpret_cast<half2*>(&s_KV[kt][d0 + 4u]) = __floats2half2_rn(
                    s_fp4[(pk >> 16u) & 0x0Fu] * eff_s, s_fp4[(pk >> 20u) & 0x0Fu] * eff_s);
                *reinterpret_cast<half2*>(&s_KV[kt][d0 + 6u]) = __floats2half2_rn(
                    s_fp4[(pk >> 24u) & 0x0Fu] * eff_s, s_fp4[(pk >> 28u) & 0x0Fu] * eff_s);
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
            const uint32_t pad_p = (32u - tile_n) * kPairsPerRow;
            const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            for (uint32_t idx = tid; idx < pad_p; idx += 256u) {
                const uint32_t kt = tile_n + (idx / kPairsPerRow);
                const uint32_t p  = idx % kPairsPerRow;
                *reinterpret_cast<half2*>(&s_KV[kt][p << 1u]) = z2;
            }
        }
    };

    const uint32_t m_base_w = wy * 16u;
    const uint32_t r0_w = m_base_w + groupID;
    const uint32_t r1_w = r0_w + 8u;

    for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 32u) {
        const uint32_t tile_n = min(32u, wg_max_kv - t0);

        // 2. Load K tile into s_KV[32][kLdm]
        load_kv_tile(K, t0, tile_n);
        __syncthreads();

        // 3. Tensor Core S[32][32] = Q[32][HD] @ K[32][HD]^T (8 warps = 1 m16n8 tile per warp!)
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        const uint32_t k_col = wx * 8u + groupID;

        #pragma unroll
        for (uint32_t kk = 0u; kk < HD; kk += 16u) {
            const uint32_t c_lo = kk + (tid4 << 1u);
            const uint32_t c_hi = c_lo + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[r0_w][c_lo]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[r1_w][c_lo]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[r0_w][c_hi]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[r1_w][c_hi]);

            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_KV[k_col][c_lo]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_KV[k_col][c_hi]);
            fa2_mma_m16n8k16(s00, s01, s02, s03, a0, a1, a2, a3, b00, b01);
        }

        const uint32_t sc0 = wx * 8u + (tid4 << 1u);
        s_S[r0_w][sc0 + 0u] = s00;
        s_S[r0_w][sc0 + 1u] = s01;
        s_S[r1_w][sc0 + 0u] = s02;
        s_S[r1_w][sc0 + 1u] = s03;
        __syncthreads();

        // 4. Online Softmax over s_S[32][32]: 8 warps x 4 rows/warp!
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
                score = s_S[r][lane] * scale;
                if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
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
                const float alpha = (m_old > -1.0e30f) ? expf(m_old - m_new) : 0.0f;
                const float p = active ? expf(score - m_new) : 0.0f;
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

        // 6. Tensor Core O[32][HD] += P[32][32] @ V[32][HD]
        //    Warp (wy, wx) owns 16 Q rows (wy*16) and HD/4 D cols (wx*kQuarterD = kNTiles m16n8 tiles)!
        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            const uint32_t p_lo = kk + (tid4 << 1u);
            const uint32_t p_hi = p_lo + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_P[r0_w][p_lo]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_P[r1_w][p_lo]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_P[r0_w][p_hi]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_P[r1_w][p_hi]);

            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                const uint32_t d_col = wx * kQuarterD + nt * 8u + groupID;
                const uint32_t b0 = fa2_pack_h2(s_KV[p_lo][d_col], s_KV[p_lo + 1u][d_col]);
                const uint32_t b1 = fa2_pack_h2(s_KV[p_hi][d_col], s_KV[p_hi + 1u][d_col]);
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
     defined(__gfx1150__) || defined(__gfx1151__))
    // RDNA3 Wave32 Hardware WMMA FlashAttention-2 (Br=32 x Bc=32, 128 threads = 4 Wave32s).
    // Exact gfx1100 WMMA layout:
    //   A: lane l holds row (l & 15), k = 0..15 (lanes 16..31 replicate)
    //   B: lane l holds col (l & 15), k = 0..15 (lanes 16..31 replicate)
    //   D: lane l, elem e (0..7) -> D[2*e + (l >> 4)][l & 15]
    using v16hf = __fp16 __attribute__((ext_vector_type(16)));
    using v8f   = float  __attribute__((ext_vector_type(8)));

    constexpr uint32_t kLdm    = HD + 8u;
    constexpr uint32_t kHalfD  = HD >> 1u;
    constexpr uint32_t kNTiles = kHalfD >> 4u;  // 16-col tiles per warp for O (2/4/8 for HD=64/128/256)

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;            // 0..3
    const uint32_t lane = tid & 31u;            // 0..31
    const uint32_t r16  = lane & 15u;           // 0..15
    const uint32_t half_w = lane >> 4u;         // 0..1
    const uint32_t wy   = warp >> 1u;           // 0..1 -> 16 Q rows
    const uint32_t wx   = warp & 1u;            // 0..1 -> 16 K cols / HD/2 V cols

    const uint32_t q0 = blockIdx.x * 32u;
    const uint32_t h  = blockIdx.y;
    if (q0 >= seq_q || h >= n_heads) return;

    const uint32_t kv_h    = h / (n_heads / n_kv_heads);
    const uint32_t h_words = kv_head_words_dev(kv_dtype, HD);

    __shared__ alignas(16) __fp16 s_Q[32][kLdm];
    __shared__ alignas(16) __fp16 s_KV[32][kLdm];
    __shared__ alignas(16) float  s_S[32][36];
    __shared__ alignas(16) __fp16 s_P[32][40];
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_alpha[32];

    auto pack_f16_pair = [](float a, float b) -> uint32_t {
        using v2hf = __fp16 __attribute__((ext_vector_type(2)));
        union { v2hf h; uint32_t u; } q;
        q.h = __builtin_amdgcn_cvt_pkrtz(a, b);
        return q.u;
    };

    // 1. Load Q[q0..q0+31, 0..HD-1] -> s_Q[32][kLdm]
    {
        constexpr uint32_t kPairs = 32u * (HD >> 1u);
        for (uint32_t idx = tid; idx < kPairs; idx += 128u) {
            const uint32_t r = idx / (HD >> 1u);
            const uint32_t d = (idx % (HD >> 1u)) << 1u;
            const uint32_t tq = q0 + r;
            uint32_t pk = 0u;
            if (tq < seq_q) {
                const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD + d;
                pk = pack_f16_pair(qp[0], qp[1]);
            }
            *reinterpret_cast<uint32_t*>(&s_Q[r][d]) = pk;
        }
    }
    if (tid < 32u) {
        s_m[tid] = -3.402823466e+38f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    v8f o_acc[kNTiles];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
        o_acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint32_t q_last    = min(seq_q - 1u, q0 + 31u);
    const uint32_t wg_max_kv = causal ? min(seq_kv, pos_offset + q_last + 1u) : seq_kv;
    const uint32_t q0_max    = causal ? min(seq_kv, pos_offset + q0 + 1u) : seq_kv;
    const uint32_t wg_min_kv = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

    auto load_kv_tile = [&](const uint32_t* Src, uint32_t t0, uint32_t tile_n) {
        if (kv_dtype == 2u) {
            constexpr uint32_t kWordsPerRow = HD >> 2u;
            const uint32_t total_w = tile_n * kWordsPerRow;
            for (uint32_t idx = tid; idx < total_w; idx += 128u) {
                const uint32_t kt = idx / kWordsPerRow;
                const uint32_t w  = idx % kWordsPerRow;
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const float sc = __uint_as_float(Src[kv_base_w]);
                const uint32_t pk = Src[kv_base_w + 1u + w];
                const float v0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * sc;
                const float v1 = static_cast<float>(static_cast<int8_t>((pk >> 8u) & 0xFFu)) * sc;
                const float v2 = static_cast<float>(static_cast<int8_t>((pk >> 16u) & 0xFFu)) * sc;
                const float v3 = static_cast<float>(static_cast<int8_t>(pk >> 24u)) * sc;
                *reinterpret_cast<uint32_t*>(&s_KV[kt][(w << 2u) + 0u]) = pack_f16_pair(v0, v1);
                *reinterpret_cast<uint32_t*>(&s_KV[kt][(w << 2u) + 2u]) = pack_f16_pair(v2, v3);
            }
        } else if (kv_dtype == 0u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            const uint32_t total_p = tile_n * kPairsPerRow;
            for (uint32_t idx = tid; idx < total_p; idx += 128u) {
                const uint32_t kt = idx / kPairsPerRow;
                const uint32_t p  = idx % kPairsPerRow;
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const float v0 = __uint_as_float(Src[kv_base_w + (p << 1u)]);
                const float v1 = __uint_as_float(Src[kv_base_w + (p << 1u) + 1u]);
                *reinterpret_cast<uint32_t*>(&s_KV[kt][p << 1u]) = pack_f16_pair(v0, v1);
            }
        } else if (kv_dtype == 1u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            const uint32_t total_p = tile_n * kPairsPerRow;
            for (uint32_t idx = tid; idx < total_p; idx += 128u) {
                const uint32_t kt = idx / kPairsPerRow;
                const uint32_t p  = idx % kPairsPerRow;
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                *reinterpret_cast<uint32_t*>(&s_KV[kt][p << 1u]) = Src[kv_base_w + p];
            }
        } else {
            const uint32_t total_e = tile_n * HD;
            for (uint32_t idx = tid; idx < total_e; idx += 128u) {
                const uint32_t kt = idx / HD;
                const uint32_t d  = idx % HD;
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const float sc = __uint_as_float(Src[kv_base_w]);
                s_KV[kt][d] = static_cast<__fp16>(kv_load_elem(Src, kv_base_w, d, HD, kv_dtype, sc));
            }
        }
        if (tile_n < 32u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            const uint32_t pad_p = (32u - tile_n) * kPairsPerRow;
            for (uint32_t idx = tid; idx < pad_p; idx += 128u) {
                const uint32_t kt = tile_n + (idx / kPairsPerRow);
                const uint32_t p  = idx % kPairsPerRow;
                *reinterpret_cast<uint32_t*>(&s_KV[kt][p << 1u]) = 0u;
            }
        }
    };

    const uint32_t q_row = wy * 16u + r16;
    const uint32_t k_row = wx * 16u + r16;

    for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 32u) {
        const uint32_t tile_n = min(32u, wg_max_kv - t0);

        // 2. Load K tile into s_KV[32][kLdm]
        load_kv_tile(K, t0, tile_n);
        __syncthreads();

        // 3. RDNA3 WMMA S[32][32] = Q[32][HD] @ K[32][HD]^T (1 single 16x16x16 WMMA per kk step!)
        v8f s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t kk = 0u; kk < HD; kk += 16u) {
            union { uint4 v[2]; v16hf f; } aq, bk;
            const uint4* qp = reinterpret_cast<const uint4*>(&s_Q[q_row][kk]);
            const uint4* kp = reinterpret_cast<const uint4*>(&s_KV[k_row][kk]);
            aq.v[0] = qp[0]; aq.v[1] = qp[1];
            bk.v[0] = kp[0]; bk.v[1] = kp[1];
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq.f, bk.f, s_acc);
        }
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            s_S[wy * 16u + 2u * e + half_w][wx * 16u + r16] = s_acc[e];
        }
        __syncthreads();

        // 4. Online Softmax over s_S[32][32]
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
                score = s_S[r][lane] * scale;
                if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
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
                const float alpha = (m_old > -1.0e30f) ? expf(m_old - m_new) : 0.0f;
                const float p = active ? expf(score - m_new) : 0.0f;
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
        __syncthreads();

        // 5. Rescale O_acc in registers + load V tile into s_KV[32][kLdm]
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const float a_sc = s_alpha[wy * 16u + 2u * e + half_w];
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                o_acc[nt][e] *= a_sc;
            }
        }
        load_kv_tile(V, t0, tile_n);
        __syncthreads();

        // 6. RDNA3 WMMA O[32][HD] += P[32][32] @ V[32][HD]
        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            union { uint4 v[2]; v16hf f; } ap;
            const uint4* pp = reinterpret_cast<const uint4*>(&s_P[q_row][kk]);
            ap.v[0] = pp[0]; ap.v[1] = pp[1];

            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                const uint32_t d_col = wx * kHalfD + nt * 16u + r16;
                v16hf bv;
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    bv[j] = s_KV[kk + j][d_col];
                }
                o_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap.f, bv, o_acc[nt]);
            }
        }
        __syncthreads();
    }

    // 7. Normalize O_acc by s_l[r] and write directly to global O!
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t r  = wy * 16u + 2u * e + half_w;
        const uint32_t tq = q0 + r;
        if (tq < seq_q) {
            const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
            float* o_dst = O + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                const uint32_t d_col = wx * kHalfD + nt * 16u + r16;
                o_dst[d_col] = o_acc[nt][e] * inv_l;
            }
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)seq_q; (void)seq_kv; (void)n_heads;
    (void)n_kv_heads; (void)pos_offset; (void)scale; (void)causal; (void)sliding_window;
    (void)logit_softcap; (void)kv_dtype;
#endif
}

} // namespace si::gpu
