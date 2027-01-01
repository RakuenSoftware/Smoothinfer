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

__host__ __device__ __forceinline__ constexpr uint32_t kv_k_rht_block_dev(uint32_t kv_dt) {
    return (kv_dt == 15u || kv_dt == 17u || kv_dt == 18u || kv_dt == 19u) ? 32u : 0u;
}

__host__ __device__ __forceinline__ constexpr uint32_t kv_v_rht_block_dev(uint32_t kv_dt) {
    return (kv_dt == 15u || kv_dt == 16u || kv_dt == 17u || kv_dt == 18u) ? 16u
         : ((kv_dt == 19u || kv_dt == 20u || kv_dt == 21u || kv_dt == 22u || kv_dt == 23u) ? 32u : 0u);
}

// Branchless SWAR 4-element unpack for INT5 (signed [-16, 15]) and INT6 (signed [-32, 31]) -> int8x4
template <bool IS_INT5>
__device__ __forceinline__ uint32_t kv_int56_unpack4_swar(uint32_t lo16, uint32_t hi_bits) {
    const uint32_t t = (lo16 & 0x00FFu) | ((lo16 & 0xFF00u) << 8u);
    const uint32_t lo_b = (t & 0x000F000Fu) | ((t & 0x00F000F0u) << 4u);
    if constexpr (IS_INT5) {
        const uint32_t hi_b = ((hi_bits & 0x0Fu) * 0x00204081u) & 0x01010101u;
        return lo_b | ((hi_b ^ 0x01010101u) * 0xF0u);
    } else {
        const uint32_t th = (hi_bits & 0x0Fu) | ((hi_bits & 0xF0u) << 12u);
        const uint32_t hi_b = (th & 0x00030003u) | ((th & 0x000C000Cu) << 6u);
        const uint32_t b4 = (hi_b & 0x01010101u) << 4u;
        const uint32_t neg = ((hi_b & 0x02020202u) ^ 0x02020202u) * 0x70u;
        return lo_b | b4 | neg;
    }
}

template <bool IS_INT5>
__device__ __forceinline__ uint32_t kv_int56_unpack4_u8_swar(uint32_t lo16, uint32_t hi_bits) {
    const uint32_t t = (lo16 & 0x00FFu) | ((lo16 & 0xFF00u) << 8u);
    const uint32_t lo_b = (t & 0x000F000Fu) | ((t & 0x00F000F0u) << 4u);
    if constexpr (IS_INT5) {
        const uint32_t hi_b = ((hi_bits & 0x0Fu) * 0x00204081u) & 0x01010101u;
        return lo_b | (hi_b << 4u);
    } else {
        const uint32_t th = (hi_bits & 0x0Fu) | ((hi_bits & 0xF0u) << 12u);
        const uint32_t hi_b = (th & 0x00030003u) | ((th & 0x000C000Cu) << 6u);
        return lo_b | (hi_b << 4u);
    }
}

__device__ __forceinline__ float kv_rht_shfl_xor32(float v, int mask) {
#if defined(__HIPCC__)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
#endif
}

__device__ __forceinline__ uint32_t kv_shfl_xor32_u32(uint32_t v, int mask) {
#if defined(__HIPCC__)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
#endif
}

__device__ __forceinline__ float kv_shfl32_f32(float v, int src_lane) {
#if defined(__HIPCC__)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane);
#endif
}

// Register-only per-block RHT-32 forward transform across 32/EPL consecutive lanes (EPL in {2,4,8,16}).
template <uint32_t EPL>
__device__ __forceinline__ void kv_rht32_reg_fwd(float q[EPL], uint32_t d0) {
    #pragma unroll
    for (uint32_t e = 0u; e < EPL; ++e) {
        if (kv_i4r_sign_bit(d0 + e)) q[e] = -q[e];
    }
    #pragma unroll
    for (uint32_t st = 1u; st < EPL; st <<= 1u) {
        #pragma unroll
        for (uint32_t i = 0u; i < EPL; i += (st << 1u)) {
            #pragma unroll
            for (uint32_t j = 0u; j < st; ++j) {
                const float u = q[i + j];
                const float w = q[i + j + st];
                q[i + j]      = u + w;
                q[i + j + st] = u - w;
            }
        }
    }
    #pragma unroll
    for (uint32_t st = EPL; st < 32u; st <<= 1u) {
        const int xm = static_cast<int>(st / EPL);
        const bool hi = ((d0 & st) != 0u);
        #pragma unroll
        for (uint32_t e = 0u; e < EPL; ++e) {
            const float o = kv_rht_shfl_xor32(q[e], xm);
            q[e] = hi ? (o - q[e]) : (q[e] + o);
        }
    }
    constexpr float kInvSq32 = 0.17677669529663688f;
    #pragma unroll
    for (uint32_t e = 0u; e < EPL; ++e) q[e] *= kInvSq32;
}

// Register-only per-block RHT-16/32 inverse transform across BLK/EPL consecutive lanes (EPL in {2,4,8,16}).
template <uint32_t EPL, uint32_t BLK>
__device__ __forceinline__ void kv_rht_reg_inv(float v[EPL], uint32_t d0) {
    #pragma unroll
    for (uint32_t st = 1u; st < EPL && st < BLK; st <<= 1u) {
        #pragma unroll
        for (uint32_t i = 0u; i < EPL; i += (st << 1u)) {
            #pragma unroll
            for (uint32_t j = 0u; j < st; ++j) {
                const float u = v[i + j];
                const float w = v[i + j + st];
                v[i + j]      = u + w;
                v[i + j + st] = u - w;
            }
        }
    }
    if constexpr (EPL < BLK) {
        #pragma unroll
        for (uint32_t st = EPL; st < BLK; st <<= 1u) {
            const int xm = static_cast<int>(st / EPL);
            const bool hi = ((d0 & st) != 0u);
            #pragma unroll
            for (uint32_t e = 0u; e < EPL; ++e) {
                const float o = kv_rht_shfl_xor32(v[e], xm);
                v[e] = hi ? (o - v[e]) : (v[e] + o);
            }
        }
    }
    constexpr float kInvSq = (BLK == 16u) ? 0.25f : 0.17677669529663688f;
    #pragma unroll
    for (uint32_t e = 0u; e < EPL; ++e) {
        const float x = v[e] * kInvSq;
        v[e] = kv_i4r_sign_bit(d0 + e) ? -x : x;
    }
}

// Register-only RHT-16/32 inverse transform on MMA m16n8 epilogue accumulators (o_acc[NTILES][4]).
// Each 4-lane group (tig=0..3) holds dc = (d_tile_base + nt)*8 + 2*tig (+0,+1).
template <uint32_t NTILES, uint32_t BLK>
__device__ __forceinline__ void kv_rht_mma_epilogue_inv(float o_acc[NTILES][4],
                                                        uint32_t d_tile_base, uint32_t tig) {
    const bool hi1 = (tig & 1u) != 0u;
    const bool hi2 = (tig & 2u) != 0u;
    auto wht16_pair = [&](uint32_t nt0, uint32_t nt1, uint32_t r_off) {
        float a0 = o_acc[nt0][r_off + 0u], a1 = o_acc[nt0][r_off + 1u];
        float b0 = o_acc[nt1][r_off + 0u], b1 = o_acc[nt1][r_off + 1u];
        float t0 = a0 + a1, t1 = a0 - a1; a0 = t0; a1 = t1;
        float t2 = b0 + b1, t3 = b0 - b1; b0 = t2; b1 = t3;
        float oa0 = kv_rht_shfl_xor32(a0, 1), oa1 = kv_rht_shfl_xor32(a1, 1);
        float ob0 = kv_rht_shfl_xor32(b0, 1), ob1 = kv_rht_shfl_xor32(b1, 1);
        a0 = hi1 ? (oa0 - a0) : (a0 + oa0); a1 = hi1 ? (oa1 - a1) : (a1 + oa1);
        b0 = hi1 ? (ob0 - b0) : (b0 + ob0); b1 = hi1 ? (ob1 - b1) : (b1 + ob1);
        oa0 = kv_rht_shfl_xor32(a0, 2); oa1 = kv_rht_shfl_xor32(a1, 2);
        ob0 = kv_rht_shfl_xor32(b0, 2); ob1 = kv_rht_shfl_xor32(b1, 2);
        a0 = hi2 ? (oa0 - a0) : (a0 + oa0); a1 = hi2 ? (oa1 - a1) : (a1 + oa1);
        b0 = hi2 ? (ob0 - b0) : (b0 + ob0); b1 = hi2 ? (ob1 - b1) : (b1 + ob1);
        o_acc[nt0][r_off + 0u] = a0 + b0; o_acc[nt1][r_off + 0u] = a0 - b0;
        o_acc[nt0][r_off + 1u] = a1 + b1; o_acc[nt1][r_off + 1u] = a1 - b1;
    };
    #pragma unroll
    for (uint32_t nt = 0u; nt < NTILES; nt += 2u) {
        wht16_pair(nt, nt + 1u, 0u);
        wht16_pair(nt, nt + 1u, 2u);
    }
    if constexpr (BLK == 32u) {
        #pragma unroll
        for (uint32_t nt = 0u; nt < NTILES; nt += 4u) {
            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float u = o_acc[nt + sub][j];
                    const float w = o_acc[nt + 2u + sub][j];
                    o_acc[nt + sub][j]      = u + w;
                    o_acc[nt + 2u + sub][j] = u - w;
                }
            }
        }
    }
    constexpr float kInvSq = (BLK == 16u) ? 0.25f : 0.17677669529663688f;
    #pragma unroll
    for (uint32_t nt = 0u; nt < NTILES; ++nt) {
        const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
        const float s0 = kv_i4r_sign_bit(dc)      ? -kInvSq : kInvSq;
        const float s1 = kv_i4r_sign_bit(dc + 1u) ? -kInvSq : kInvSq;
        o_acc[nt][0] *= s0; o_acc[nt][1] *= s1;
        o_acc[nt][2] *= s0; o_acc[nt][3] *= s1;
    }
}

__device__ __forceinline__ void kv_rht_block_shared_inv_bdim(float* s_vec, uint32_t tid, uint32_t bdim,
                                                             uint32_t n, uint32_t blk) {
    const uint32_t half_blk = blk >> 1u;
    const uint32_t pairs = n >> 1u;
    for (uint32_t stride = 1u; stride < blk; stride <<= 1u) {
        __syncthreads();
        for (uint32_t p = tid; p < pairs; p += bdim) {
            const uint32_t b_id = p / half_blk;
            const uint32_t lp   = p % half_blk;
            const uint32_t g    = lp / stride;
            const uint32_t j    = lp % stride;
            const uint32_t i0   = b_id * blk + g * (stride << 1u) + j;
            const uint32_t i1   = i0 + stride;
            const float a = s_vec[i0];
            const float b = s_vec[i1];
            s_vec[i0] = a + b;
            s_vec[i1] = a - b;
        }
    }
    __syncthreads();
    const float inv_sq = (blk == 16u) ? 0.25f : 0.17677669529663688f;
    for (uint32_t d = tid; d < n; d += bdim) {
        const float v = s_vec[d] * inv_sq;
        s_vec[d] = kv_i4r_sign_bit(d) ? -v : v;
    }
    __syncthreads();
}

__device__ __forceinline__ void kv_rht_block_shared(float* s_vec, uint32_t tid, uint32_t n, uint32_t blk) {
    if ((blk == 16u || blk == 32u) && (n & 31u) == 0u) {
        const float inv_sq = (blk == 16u) ? 0.25f : 0.17677669529663688f;
        const uint32_t lane = tid & 31u;
        for (uint32_t d = tid; d < n; d += 64u) {
            float x = s_vec[d];
            if (kv_i4r_sign_bit(d)) x = -x;
            #pragma unroll
            for (int mask = 1; mask < 16; mask <<= 1) {
                const float peer = kv_rht_shfl_xor32(x, mask);
                x = (lane & static_cast<uint32_t>(mask)) ? (peer - x) : (x + peer);
            }
            if (blk == 32u) {
                const float peer = kv_rht_shfl_xor32(x, 16);
                x = (lane & 16u) ? (peer - x) : (x + peer);
            }
            s_vec[d] = x * inv_sq;
        }
        __syncthreads();
        return;
    }
    for (uint32_t d = tid; d < n; d += 64u) {
        if (kv_i4r_sign_bit(d)) s_vec[d] = -s_vec[d];
    }
    const uint32_t half_blk = blk >> 1u;
    const uint32_t pairs = n >> 1u;
    for (uint32_t stride = 1u; stride < blk; stride <<= 1u) {
        __syncthreads();
        for (uint32_t p = tid; p < pairs; p += 64u) {
            const uint32_t b_id = p / half_blk;
            const uint32_t lp   = p % half_blk;
            const uint32_t g    = lp / stride;
            const uint32_t j    = lp % stride;
            const uint32_t i0   = b_id * blk + g * (stride << 1u) + j;
            const uint32_t i1   = i0 + stride;
            const float a = s_vec[i0];
            const float b = s_vec[i1];
            s_vec[i0] = a + b;
            s_vec[i1] = a - b;
        }
    }
    __syncthreads();
    const float inv_sq = (blk == 16u) ? 0.25f : 0.17677669529663688f;
    for (uint32_t d = tid; d < n; d += 64u) s_vec[d] *= inv_sq;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2 = 0u;
    const uint16_t b2 = static_cast<uint16_t>(u & 0x7Fu);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b2));
    return __half2float(__ushort_as_half(static_cast<uint16_t>(h2 & 0xFFFFu)));
#else
    const uint32_t v = u & 0x7Fu;
    const uint32_t e = (v >> 3u) & 0xFu;
    const uint32_t m = v & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23u) | (m << 20u));
#endif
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

__device__ __forceinline__ uint32_t kv_f32_to_fp8_e4m3_signed(float x) {
    const uint32_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    return sign | kv_f32_to_fp8_e4m3_pos(fabsf(x));
}

__device__ __forceinline__ float kv_fp8_e4m3_signed_to_f32(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2 = 0u;
    const uint16_t b2 = static_cast<uint16_t>(u & 0xFFu);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b2));
    return __half2float(__ushort_as_half(static_cast<uint16_t>(h2 & 0xFFFFu)));
#else
    const float mag = kv_fp8_e4m3_pos_to_f32(u & 0x7Fu);
    return (u & 0x80u) ? -mag : mag;
#endif
}

__device__ __forceinline__ uint32_t kv_ue8m0_from_amax(float amax, float fmt_max) {
    if (amax <= 0.0f) return 0u;
    const float ratio = amax / fmt_max;
    const uint32_t bits = __float_as_uint(ratio);
    uint32_t e = (bits >> 23u) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u) ++e;
    if (e < 1u) e = 1u;
    if (e > 253u) e = 253u;
    return e;
}

__device__ __forceinline__ float kv_ue8m0_to_f32(uint32_t e) {
    return (e == 0u) ? 0.0f : __uint_as_float(e << 23u);
}

__device__ __forceinline__ float kv_ue8m0_inv_f32(uint32_t e) {
    return (e == 0u) ? 0.0f : __uint_as_float((254u - e) << 23u);
}

__device__ __forceinline__ uint32_t kv_ldg_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

// Portable native 4-way 8-bit integer dot products (sudot4 on RDNA3/4, sdot4 on CDNA, dp4a on CUDA)
__device__ __forceinline__ int32_t kv_dot4_ss(uint32_t a, uint32_t b, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1202__) || defined(__gfx1250__))
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a), true, static_cast<int32_t>(b), acc, false);
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__))
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), acc, false);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(static_cast<int>(a), static_cast<int>(b), acc);
#else
    acc += static_cast<int32_t>(static_cast<int8_t>(a & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>(b & 0xFFu));
    acc += static_cast<int32_t>(static_cast<int8_t>((a >> 8u) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 8u) & 0xFFu));
    acc += static_cast<int32_t>(static_cast<int8_t>((a >> 16u) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 16u) & 0xFFu));
    acc += static_cast<int32_t>(static_cast<int8_t>((a >> 24u) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 24u) & 0xFFu));
    return acc;
#endif
}

__device__ __forceinline__ int32_t kv_dot4_us(uint32_t a_u8, uint32_t b_s8, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1202__) || defined(__gfx1250__))
    return __builtin_amdgcn_sudot4(false, static_cast<int32_t>(a_u8), true, static_cast<int32_t>(b_s8), acc, false);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(acc) : "r"(a_u8), "r"(b_s8), "r"(acc));
    return acc;
#else
    acc += static_cast<int32_t>(a_u8 & 0xFFu) * static_cast<int32_t>(static_cast<int8_t>(b_s8 & 0xFFu));
    acc += static_cast<int32_t>((a_u8 >> 8u) & 0xFFu) * static_cast<int32_t>(static_cast<int8_t>((b_s8 >> 8u) & 0xFFu));
    acc += static_cast<int32_t>((a_u8 >> 16u) & 0xFFu) * static_cast<int32_t>(static_cast<int8_t>((b_s8 >> 16u) & 0xFFu));
    acc += static_cast<int32_t>((a_u8 >> 24u) & 0xFFu) * static_cast<int32_t>(static_cast<int8_t>((b_s8 >> 24u) & 0xFFu));
    return acc;
#endif
}

// Pure-integer byte permutation helper (v_perm_b32 on HIP, __byte_perm on CUDA)
__device__ __forceinline__ uint32_t kv_perm_bytes(uint32_t lo_src, uint32_t hi_src, uint32_t sel_cuda) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel_amd = (sel_cuda & 0xFu)
                           | ((sel_cuda & 0xF0u) << 4u)
                           | ((sel_cuda & 0xF00u) << 8u)
                           | ((sel_cuda & 0xF000u) << 12u);
    return __builtin_amdgcn_perm(hi_src, lo_src, sel_amd);
#elif defined(__CUDA_ARCH__)
    return __byte_perm(lo_src, hi_src, sel_cuda);
#else
    uint32_t out = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t idx = (sel_cuda >> (i * 4u)) & 7u;
        const uint32_t src = (idx < 4u) ? lo_src : hi_src;
        out |= ((src >> ((idx & 3u) * 8u)) & 0xFFu) << (i * 8u);
    }
    return out;
#endif
}

// Direct E2M1x8 -> exact 2x-scaled signed int8x8 in [-12, 12] (ZERO FP16/FP32, ZERO LDS!)
__device__ __forceinline__ uint32_t kv_e2m1x4_nibs_to_i8x4(uint32_t nibs4) {
    const uint32_t mag4  = nibs4 & 0x07070707u;
    const uint32_t smask = ((nibs4 & 0x08080808u) >> 3u) * 0xFFu;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag4);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag4);
    return (pos & ~smask) | (neg & smask);
#elif defined(__CUDA_ARCH__)
    const uint32_t sel = (mag4 & 0x7u) | ((mag4 >> 4u) & 0x70u)
                       | ((mag4 >> 8u) & 0x700u) | ((mag4 >> 12u) & 0x7000u);
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    return (pos & ~smask) | (neg & smask);
#else
    static constexpr int8_t kLut[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};
    return (static_cast<uint32_t>(static_cast<uint8_t>(kLut[nibs4 & 0xFu])))
         | (static_cast<uint32_t>(static_cast<uint8_t>(kLut[(nibs4 >> 8u) & 0xFu])) << 8u)
         | (static_cast<uint32_t>(static_cast<uint8_t>(kLut[(nibs4 >> 16u) & 0xFu])) << 16u)
         | (static_cast<uint32_t>(static_cast<uint8_t>(kLut[(nibs4 >> 24u) & 0xFu])) << 24u);
#endif
}

__device__ __forceinline__ void kv_e2m1x8_to_i8x8(uint32_t pk, uint32_t& lo4, uint32_t& hi4) {
    const uint32_t e_i8 = kv_e2m1x4_nibs_to_i8x4(pk & 0x0F0F0F0Fu);
    const uint32_t o_i8 = kv_e2m1x4_nibs_to_i8x4((pk >> 4u) & 0x0F0F0F0Fu);
    lo4 = kv_perm_bytes(e_i8, o_i8, 0x5140u);
    hi4 = kv_perm_bytes(e_i8, o_i8, 0x7362u);
}

// Canonical cross-backend signed-magnitude INT4 nibble ({-7..+7}, -0->0) helpers (zero FP16/FP32!)
__device__ __forceinline__ int32_t kv_int4_sm_to_i32(uint32_t nib) {
    const int32_t m = static_cast<int32_t>(nib & 7u);
    return (nib & 8u) ? -m : m;
}

__device__ __forceinline__ uint32_t kv_int4_smx4_nibs_to_i8x4(uint32_t nibs4) {
    const uint32_t mag4  = nibs4 & 0x07070707u;
    const uint32_t smask = ((nibs4 & 0x08080808u) >> 3u) * 0xFFu;
    const uint32_t neg4  = (0x80808080u - mag4) ^ 0x80808080u;
    return (mag4 & ~smask) | (neg4 & smask);
}

__device__ __forceinline__ void kv_int4_smx8_to_i8x8(uint32_t pk, uint32_t& lo4, uint32_t& hi4) {
    const uint32_t e_i8 = kv_int4_smx4_nibs_to_i8x4(pk & 0x0F0F0F0Fu);
    const uint32_t o_i8 = kv_int4_smx4_nibs_to_i8x4((pk >> 4u) & 0x0F0F0F0Fu);
    lo4 = kv_perm_bytes(e_i8, o_i8, 0x5140u);
    hi4 = kv_perm_bytes(e_i8, o_i8, 0x7362u);
}

__device__ __forceinline__ uint32_t kv_int4_sm4_to_i8x4(uint32_t nib16) {
    uint32_t out = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const int32_t q = kv_int4_sm_to_i32(nib16 >> (j * 4u));
        out |= (static_cast<uint32_t>(q) & 0xFFu) << (j * 8u);
    }
    return out;
}

// Lossless Shared-2P (R=15) combination: 15*q0 + q1 in [-112, +112] fits exactly in signed int8!
__device__ __forceinline__ uint32_t kv_int4_2p_comb4_to_i8x4(uint32_t nib16_p0, uint32_t nib16_p1) {
    uint32_t out = 0u;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const int32_t q0 = kv_int4_sm_to_i32(nib16_p0 >> (j * 4u));
        const int32_t q1 = kv_int4_sm_to_i32(nib16_p1 >> (j * 4u));
        out |= (static_cast<uint32_t>(q0 * 15 + q1) & 0xFFu) << (j * 8u);
    }
    return out;
}

__device__ __forceinline__ void kv_int4_2px8_comb_to_i8x8(uint32_t pk0, uint32_t pk1, uint32_t& lo4, uint32_t& hi4) {
    lo4 = kv_int4_2p_comb4_to_i8x4(pk0, pk1);
    hi4 = kv_int4_2p_comb4_to_i8x4(pk0 >> 16u, pk1 >> 16u);
}

// Native instruction-local E2M1 decode (zero expanded INT8 operand tile in SMEM!):
// Blackwell sm_100a/sm_120a uses hardware cvt.rn.f16x2.e2m1x2; non-FP4 GPUs use register-local 16-entry LUT.
__device__ __forceinline__ float2 kv_e2m1x2_to_f32x2(uint32_t byte_u) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    uint32_t h2_raw = 0u;
    asm("{\n\t.reg .b8 b0;\n\t"
        "cvt.u8.u32 b0, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t}"
        : "=r"(h2_raw) : "r"(byte_u));
    return __half22float2(*reinterpret_cast<const half2*>(&h2_raw));
#else
    static constexpr float kE2M1Lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return make_float2(kE2M1Lut[byte_u & 0xFu], kE2M1Lut[(byte_u >> 4u) & 0xFu]);
#endif
}

__device__ __forceinline__ void kv_e2m1x4_fma(uint32_t pk16, float c,
                                              float& o0, float& o1, float& o2, float& o3) {
    const float2 f0 = kv_e2m1x2_to_f32x2(pk16);
    const float2 f1 = kv_e2m1x2_to_f32x2(pk16 >> 8u);
    o0 = fmaf(c, f0.x, o0); o1 = fmaf(c, f0.y, o1);
    o2 = fmaf(c, f1.x, o2); o3 = fmaf(c, f1.y, o3);
}

__device__ __forceinline__ void kv_i8x4_fma(uint32_t pk, float c,
                                            float& o0, float& o1, float& o2, float& o3) {
    o0 = fmaf(c, static_cast<float>(static_cast<int8_t>(pk & 0xFFu)), o0);
    o1 = fmaf(c, static_cast<float>(static_cast<int8_t>((pk >> 8u) & 0xFFu)), o1);
    o2 = fmaf(c, static_cast<float>(static_cast<int8_t>((pk >> 16u) & 0xFFu)), o2);
    o3 = fmaf(c, static_cast<float>(static_cast<int8_t>((pk >> 24u) & 0xFFu)), o3);
}

// Direct bit-exact E2M1x8 -> signed FP8 E4M3x8 (for native FP8 WMMA/MFMA/TC, ZERO FP16/FP32!)
__device__ __forceinline__ uint32_t kv_e2m1x4_nibs_to_fp8x4(uint32_t nibs4) {
    const uint32_t mag4 = nibs4 & 0x07070707u;
    const uint32_t sgn4 = (nibs4 & 0x08080808u) << 4u;
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, mag4) | sgn4;
#elif defined(__CUDA_ARCH__)
    const uint32_t sel = (mag4 & 0x7u) | ((mag4 >> 4u) & 0x70u)
                       | ((mag4 >> 8u) & 0x700u) | ((mag4 >> 12u) & 0x7000u);
    return __byte_perm(0x3C383000u, 0x4C484440u, sel) | sgn4;
#else
    static constexpr uint8_t kLut[8] = {0x00u, 0x30u, 0x38u, 0x3Cu, 0x40u, 0x44u, 0x48u, 0x4Cu};
    return (static_cast<uint32_t>(kLut[mag4 & 7u]))
         | (static_cast<uint32_t>(kLut[(mag4 >> 8u) & 7u]) << 8u)
         | (static_cast<uint32_t>(kLut[(mag4 >> 16u) & 7u]) << 16u)
         | (static_cast<uint32_t>(kLut[(mag4 >> 24u) & 7u]) << 24u) | sgn4;
#endif
}

__device__ __forceinline__ void kv_e2m1x8_to_fp8x8(uint32_t pk, uint32_t& lo4, uint32_t& hi4) {
    const uint32_t e_f8 = kv_e2m1x4_nibs_to_fp8x4(pk & 0x0F0F0F0Fu);
    const uint32_t o_f8 = kv_e2m1x4_nibs_to_fp8x4((pk >> 4u) & 0x0F0F0F0Fu);
    lo4 = kv_perm_bytes(e_f8, o_f8, 0x5140u);
    hi4 = kv_perm_bytes(e_f8, o_f8, 0x7362u);
}

// Pure-integer FP8 E4M3 -> signed int8 in [-120, 120] with block scale 2^(e_eff - 13) (ZERO FP16/FP32!)
__device__ __forceinline__ uint32_t kv_fp8x4_max_exp(uint32_t pk) {
    const uint32_t e0 = (pk >> 3u) & 0xFu;
    const uint32_t e1 = (pk >> 11u) & 0xFu;
    const uint32_t e2 = (pk >> 19u) & 0xFu;
    const uint32_t e3 = (pk >> 27u) & 0xFu;
    return max(max(e0, e1), max(e2, e3));
}

__device__ __forceinline__ uint32_t kv_fp8_byte_to_i8(uint32_t b, uint32_t e_eff) {
    const uint32_t e = (b >> 3u) & 0xFu;
    const uint32_t m = b & 7u;
    const uint32_t e_nz = (e > 0u) ? e : 1u;
    const uint32_t sig  = (e > 0u) ? (8u | m) : m;
    const uint32_t sh   = e_eff - e_nz;
    // Branchless exact rounding for all sh in [0..14]: for sh==0, (1<<0)>>1==0; for sh>=8, (120+2^(sh-1))>>sh==0.
    const uint32_t mag  = ((sig << 3u) + ((1u << sh) >> 1u)) >> sh;
    const int32_t sv = (b & 0x80u) ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
    return static_cast<uint32_t>(sv) & 0xFFu;
}

__device__ __forceinline__ uint32_t kv_fp8x4_to_i8x4(uint32_t pk, uint32_t e_eff) {
    return kv_fp8_byte_to_i8(pk & 0xFFu, e_eff)
         | (kv_fp8_byte_to_i8((pk >> 8u) & 0xFFu, e_eff) << 8u)
         | (kv_fp8_byte_to_i8((pk >> 16u) & 0xFFu, e_eff) << 16u)
         | (kv_fp8_byte_to_i8((pk >> 24u) & 0xFFu, e_eff) << 24u);
}

__device__ __forceinline__ float kv_exp_eff_to_scale(uint32_t e_eff) {
    return __uint_as_float((e_eff + 114u) << 23u);
}

// 4x4 byte matrix transpose (4 uint32_t rows -> 4 uint32_t cols)
__device__ __forceinline__ void kv_transpose_4x4_u8(uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
                                                    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3) {
    const uint32_t t01_lo = kv_perm_bytes(r0, r1, 0x5140u);
    const uint32_t t23_lo = kv_perm_bytes(r2, r3, 0x5140u);
    const uint32_t t01_hi = kv_perm_bytes(r0, r1, 0x7362u);
    const uint32_t t23_hi = kv_perm_bytes(r2, r3, 0x7362u);
    c0 = kv_perm_bytes(t01_lo, t23_lo, 0x5410u);
    c1 = kv_perm_bytes(t01_lo, t23_lo, 0x7632u);
    c2 = kv_perm_bytes(t01_hi, t23_hi, 0x5410u);
    c3 = kv_perm_bytes(t01_hi, t23_hi, 0x7632u);
}

__device__ __forceinline__ uint32_t kv_k_dt_dev(uint32_t dt) {
    if (dt == 10u || dt == 12u || dt == 14u || dt == 16u || dt == 20u) return 1u;
    if (dt == 11u || dt == 13u || dt == 15u || dt == 17u || dt == 18u || dt == 19u) return 9u;
    return dt;
}

__device__ __forceinline__ uint32_t kv_v_dt_dev(uint32_t dt) {
    if (dt == 9u || dt == 10u) return 5u;
    if (dt == 11u || dt == 12u) return 11u;
    if (dt == 13u || dt == 14u) return 13u;
    if (dt == 15u || dt == 16u) return 15u;
    if (dt == 17u) return 17u;
    if (dt == 18u) return 18u;
    if (dt == 19u || dt == 20u) return 9u;
    return dt;
}

__device__ __forceinline__ uint32_t kv_head_words_dev(uint32_t dt, uint32_t hd) {
    if (dt == 0u) return hd;
    if (dt == 1u || dt == 10u) return hd >> 1u;
    if (dt == 2u || dt == 6u) return 1u + ((hd + 3u) >> 2u);
    const uint32_t lo_w = (((hd + 1u) >> 1u) + 3u) >> 2u;
    if (dt == 3u) return 1u + lo_w;
    if (dt == 5u) {
        const uint32_t sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        return 1u + sc_w + lo_w;
    }
    if (dt == 7u) {
        const uint32_t sc_w = (((hd + 31u) >> 5u) + 3u) >> 2u;
        return sc_w + ((hd + 3u) >> 2u);
    }
    if (dt == 8u) {
        const uint32_t sc_w = (((hd + 31u) >> 5u) + 3u) >> 2u;
        return sc_w + lo_w;
    }
    if (dt == 9u) {
        const uint32_t sc_w = ((((hd + 31u) >> 5u) * 2u) + 3u) >> 2u;
        return sc_w + ((hd + 3u) >> 2u);
    }
    if (dt == 11u || dt == 12u) {
        const uint32_t sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        return 1u + sc_w + 2u * lo_w;
    }
    if (dt == 13u || dt == 14u) {
        const uint32_t sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        return 1u + 2u * sc_w + 2u * lo_w;
    }
    if (dt == 15u || dt == 16u) {
        const uint32_t sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
        return 1u + 2u * sc_w + lo_w;
    }
    if (dt == 17u) {
        const uint32_t sc_w  = (((hd + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t hi1_w = (((hd + 7u) >> 3u) + 3u) >> 2u;
        return 1u + 2u * sc_w + lo_w + hi1_w;
    }
    if (dt == 18u) {
        const uint32_t sc_w  = (((hd + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t hi2_w = (((hd + 3u) >> 2u) + 3u) >> 2u;
        return 1u + 2u * sc_w + lo_w + hi2_w;
    }
    if (dt == 19u) {
        const uint32_t sc_w = ((((hd + 31u) >> 5u) * 2u) + 3u) >> 2u;
        return sc_w + ((hd + 3u) >> 2u);
    }
    if (dt == 20u) return hd >> 1u;
    if (dt == 21u || dt == 22u || dt == 23u) {
        const uint32_t sc_w = ((((hd + 31u) >> 5u) * 2u) + 3u) >> 2u;
        if (dt == 21u) return sc_w + lo_w;
        if (dt == 22u) {
            const uint32_t hi1_w = (((hd + 7u) >> 3u) + 3u) >> 2u;
            return sc_w + lo_w + hi1_w;
        }
        const uint32_t hi2_w = (((hd + 3u) >> 2u) + 3u) >> 2u;
        return sc_w + lo_w + hi2_w;
    }
    const uint32_t hi_w = (((hd + 3u) >> 2u) + 3u) >> 2u;
    return 1u + lo_w + hi_w;
}

__device__ __forceinline__ float kv_load_elem(const uint32_t* buf, uint32_t base_w, uint32_t d,
                                              uint32_t head_dim, uint32_t kv_dtype, float sc) {
    if (kv_dtype == 0u) return __uint_as_float(buf[base_w + d]);
    if (kv_dtype == 1u || kv_dtype == 10u) {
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
    if (kv_dtype == 6u) {
        const uint32_t w = buf[base_w + 1u + (d >> 2u)];
        const uint32_t b = (w >> ((d & 3u) * 8u)) & 0xFFu;
        return kv_fp8_e4m3_signed_to_f32(b) * sc;
    }
    if (kv_dtype == 7u) {
        const uint32_t blk  = d >> 5u;
        const uint32_t sc_w = (((head_dim + 31u) >> 5u) + 3u) >> 2u;
        const uint32_t ue   = (buf[base_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t b    = (buf[base_w + sc_w + (d >> 2u)] >> ((d & 3u) * 8u)) & 0xFFu;
        return kv_fp8_e4m3_signed_to_f32(b) * kv_ue8m0_to_f32(ue);
    }
    if (kv_dtype == 8u) {
        const uint32_t blk  = d >> 5u;
        const uint32_t sc_w = (((head_dim + 31u) >> 5u) + 3u) >> 2u;
        const uint32_t ue   = (buf[base_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t nib  = (buf[base_w + sc_w + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
        return kv_fp4_e2m1_to_f32(nib) * kv_ue8m0_to_f32(ue);
    }
    if (kv_dtype == 9u) {
        const uint32_t blk  = d >> 5u;
        const uint32_t sc_w = ((((head_dim + 31u) >> 5u) * 2u) + 3u) >> 2u;
        const uint32_t sw   = buf[base_w + (blk >> 1u)];
        const uint16_t f16  = static_cast<uint16_t>(((blk & 1u) == 0u) ? (sw & 0xFFFFu) : (sw >> 16u));
        const uint32_t qw   = buf[base_w + sc_w + (d >> 2u)];
        const int8_t q      = static_cast<int8_t>((qw >> ((d & 3u) * 8u)) & 0xFFu);
        return static_cast<float>(q) * kv_f16_to_f32(f16);
    }
    if (kv_dtype == 11u || kv_dtype == 12u) {
        const uint32_t blk  = d >> 4u;
        const uint32_t sc_w = (((head_dim + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t lo_w = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
        const uint32_t fp8  = (buf[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t sh   = (d & 7u) * 4u;
        const uint32_t n0   = (buf[base_w + 1u + sc_w + (d >> 3u)] >> sh) & 0x0Fu;
        const uint32_t n1   = (buf[base_w + 1u + sc_w + lo_w + (d >> 3u)] >> sh) & 0x0Fu;
        const int32_t q0    = (n0 & 8u) ? -static_cast<int32_t>(n0 & 7u) : static_cast<int32_t>(n0 & 7u);
        const int32_t q1    = (n1 & 8u) ? -static_cast<int32_t>(n1 & 7u) : static_cast<int32_t>(n1 & 7u);
        return static_cast<float>(q0 * 15 + q1) * (sc * kv_fp8_e4m3_pos_to_f32(fp8) * (1.0f / 15.0f));
    }
    if (kv_dtype == 13u || kv_dtype == 14u) {
        const uint32_t blk  = d >> 4u;
        const uint32_t sc_w = (((head_dim + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t lo_w = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
        const uint32_t f0   = (buf[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t f1   = (buf[base_w + 1u + sc_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t sh   = (d & 7u) * 4u;
        const uint32_t n0   = (buf[base_w + 1u + 2u * sc_w + (d >> 3u)] >> sh) & 0x0Fu;
        const uint32_t n1   = (buf[base_w + 1u + 2u * sc_w + lo_w + (d >> 3u)] >> sh) & 0x0Fu;
        const int32_t q0    = (n0 & 8u) ? -static_cast<int32_t>(n0 & 7u) : static_cast<int32_t>(n0 & 7u);
        const int32_t q1    = (n1 & 8u) ? -static_cast<int32_t>(n1 & 7u) : static_cast<int32_t>(n1 & 7u);
        return sc * (kv_fp8_e4m3_pos_to_f32(f0) * static_cast<float>(q0) +
                     0.0625f * kv_fp8_e4m3_pos_to_f32(f1) * static_cast<float>(q1));
    }
    if (kv_dtype == 15u || kv_dtype == 16u) {
        const uint32_t blk  = d >> 4u;
        const uint32_t sc_w = (((head_dim + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t f0   = (buf[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t fz   = (buf[base_w + 1u + sc_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const uint32_t sh   = (d & 7u) * 4u;
        const uint32_t n0   = (buf[base_w + 1u + 2u * sc_w + (d >> 3u)] >> sh) & 0x0Fu;
        const int32_t q0    = (n0 & 8u) ? -static_cast<int32_t>(n0 & 7u) : static_cast<int32_t>(n0 & 7u);
        return sc * (kv_fp8_e4m3_pos_to_f32(f0) * static_cast<float>(q0) + 7.0f * kv_fp8_e4m3_signed_to_f32(fz));
    }
    if (kv_dtype == 17u || kv_dtype == 18u) {
        const uint32_t blk  = d >> 4u;
        const uint32_t sc_w = (((head_dim + 15u) >> 4u) + 3u) >> 2u;
        const uint32_t lo_w = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
        const uint32_t hdr  = buf[base_w];
        const float inv_lvl = (kv_dtype == 17u) ? (1.0f / 32.0f) : (1.0f / 64.0f);
        const float gs_step = kv_f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (inv_lvl * (1.0f / 255.0f));
        const float gz_step = kv_f16_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
        const uint32_t su   = (buf[base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
        const int8_t   zi   = static_cast<int8_t>((buf[base_w + 1u + sc_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu);
        const float sc_b    = gs_step * static_cast<float>(su);
        const float z_eff   = gz_step * static_cast<float>(zi) + 0.5f * sc_b;
        const uint32_t lo4  = (buf[base_w + 1u + 2u * sc_w + (d >> 3u)] >> ((d & 7u) * 4u)) & 0x0Fu;
        const uint32_t hi   = (kv_dtype == 17u)
            ? ((buf[base_w + 1u + 2u * sc_w + lo_w + (d >> 5u)] >> (d & 31u)) & 0x01u)
            : ((buf[base_w + 1u + 2u * sc_w + lo_w + (d >> 4u)] >> ((d & 15u) * 2u)) & 0x03u);
        const int32_t half  = (kv_dtype == 17u) ? 16 : 32;
        const int32_t qi    = static_cast<int32_t>(lo4 | (hi << 4u)) - half;
        return z_eff + static_cast<float>(qi) * sc_b;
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

    const uint32_t k_dtype = kv_k_dt_dev(kv_dtype);
    const uint32_t v_dtype = kv_v_dt_dev(kv_dtype);
    const uint32_t h_words_k = kv_head_words_dev(k_dtype, head_dim);
    const uint32_t h_words_v = kv_head_words_dev(v_dtype, head_dim);
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;

    for (uint32_t tk = min_kv; tk < max_kv; ++tk) {
        const uint32_t kv_base_k = (tk * n_kv_heads + kv_h) * h_words_k;
        const uint32_t kv_base_v = (tk * n_kv_heads + kv_h) * h_words_v;
        const float k_sc = (k_dtype >= 2u && k_dtype != 9u) ? __uint_as_float(K[kv_base_k]) : 1.0f;
        float partial = 0.0f;
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) partial = fmaf(q_reg[s], kv_load_elem(K, kv_base_k, d, head_dim, k_dtype, k_sc), partial);
        }
        const float dot = attn_reduce64_sum(partial, s_w, tid, tk & 1u);
        float score = dot * scale;
        if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
        const float m_new = fmaxf(m_run, score);
        const float alpha = expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        const float v_sc = (v_dtype >= 2u) ? __uint_as_float(V[kv_base_v]) : 1.0f;
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t d = tid + s * 64u;
            if (d < head_dim) o_acc[s] = fmaf(o_acc[s], alpha, p * kv_load_elem(V, kv_base_v, d, head_dim, v_dtype, v_sc));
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

    const uint32_t k_dtype = kv_k_dt_dev(kv_dtype);
    const uint32_t v_dtype = kv_v_dt_dev(kv_dtype);
    const uint32_t h_words = kv_head_words_dev(k_dtype, head_dim);
    const uint32_t h_words_v = kv_head_words_dev(v_dtype, head_dim);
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
            const uint32_t kv_base_k = (tk * n_kv_heads + kv_h) * h_words;
            const uint32_t kv_base_v = (tk * n_kv_heads + kv_h) * h_words_v;
            const float k_sc = (k_dtype >= 2u && k_dtype != 9u) ? __uint_as_float(K[kv_base_k]) : 1.0f;
            float partial = 0.0f;
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t d = tid + (s << 6u);
                if (d < head_dim) partial = fmaf(q_reg[s], kv_load_elem(K, kv_base_k, d, head_dim, k_dtype, k_sc), partial);
            }
            const float dot = attn_reduce64_sum(partial, s_w, tid, tk & 1u);
            float score = dot * scale;
            if (logit_softcap > 0.0f) score = logit_softcap * tanhf(score / logit_softcap);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
            l_run = l_run * alpha + p;
            const float v_sc = (v_dtype >= 2u) ? __uint_as_float(V[kv_base_v]) : 1.0f;
            #pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const uint32_t d = tid + (s << 6u);
                if (d < head_dim) o_acc[s] = fmaf(o_acc[s], alpha, p * kv_load_elem(V, kv_base_v, d, head_dim, v_dtype, v_sc));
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

// Register-only per-block RHT (B=16 or 32) on [total_heads, head_dim] F32 tensor.
// Supports out-of-place (Q -> Q_rot, fwd=1) and in-place (O -> O, fwd=0).
__global__ void __launch_bounds__(256)
k_rht_heads(const float* __restrict__ src, float* __restrict__ dst,
            uint32_t total_heads, uint32_t head_dim, uint32_t blk, uint32_t fwd) {
    const uint32_t n_blk32 = head_dim >> 5u;
    const uint32_t total_blk32 = total_heads * n_blk32;
    const uint32_t bid32 = blockIdx.x * 8u + (threadIdx.x >> 5u);
    if (bid32 >= total_blk32) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h    = bid32 / n_blk32;
    const uint32_t d    = (bid32 - h * n_blk32) * 32u + lane;
    const std::size_t idx = static_cast<std::size_t>(h) * head_dim + d;
    float v = src[idx];
    const bool flip = kv_i4r_sign_bit(d);
    if (fwd && flip) v = -v;
    #pragma unroll
    for (uint32_t st = 1u; st < 16u; st <<= 1u) {
        const float o = attn_gqa_shfl_xor32(v, static_cast<int>(st));
        v = ((lane & st) != 0u) ? (o - v) : (v + o);
    }
    if (blk == 32u) {
        const float o = attn_gqa_shfl_xor32(v, 16);
        v = ((lane & 16u) != 0u) ? (o - v) : (v + o);
    }
    v *= (blk == 16u) ? 0.25f : 0.17677669529663688f;
    if (!fwd && flip) v = -v;
    dst[idx] = v;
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

// Zero-SMEM, Zero-Barrier Register-Direct Split-K Decode Kernel for HD=64 (Q8_NVFP4=9 & NVFP4=5):
//   - 128 threads/CTA = 8 independent half-warps (16 lanes each, 4 channels/lane = 64 dims).
//   - Holds ALL GQA_N (1/2/4/8) query heads in 15-bit (qh, ql) registers + o[GQA_N][4] in registers!
//   - ZERO shared memory and ZERO __syncthreads() during the entire KV loop (2x software-pipelined loads).
//   - Hardware Blackwell cvt.rn.f16x2.e2m1x2 decodes V directly in registers (no s_V smem or int8 unpack).
//   - Single 2.1 KB smem cross-half-warp merge runs ONCE per CTA at the end of the Split-K chunk.
template <uint32_t KV_DT, uint32_t GQA_N, bool HI_PREC_Q = false>
__global__ void __launch_bounds__(128)
k_attention_splitk_hd64_direct(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                               const uint32_t* __restrict__ V, float* __restrict__ PartialO,
                               float* __restrict__ PartialML,
                               uint32_t min_kv, uint32_t max_kv, uint32_t n_heads,
                               uint32_t n_kv_heads, uint32_t num_splits,
                               float scale, float logit_softcap, uint32_t sliding_window,
                               const uint32_t* __restrict__ d_pos) {
    static_assert(KV_DT == 9u || KV_DT == 5u || KV_DT == 10u, "k_attention_splitk_hd64_direct supports KV_DT=10, 9, and 5");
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
    const std::size_t q_off    = static_cast<std::size_t>(qi) * n_heads * 64u;
    const std::size_t slot_off = static_cast<std::size_t>(qi) * n_heads * num_splits;

    const uint32_t tid       = threadIdx.x;
    const uint32_t hw        = tid >> 4u;    // 0..7 independent half-warps
    const uint32_t hl        = tid & 15u;    // 0..15 lane within half-warp (owns 4 channels: hl*4..hl*4+3)
    const uint32_t half_base = tid & 16u;    // 0 or 16 inside 32-lane warp
    const uint32_t half_mask = half_base ? 0xFFFF0000u : 0x0000FFFFu;
    auto shfl_xor_h = [&](auto v, int d) {
#if defined(__HIPCC__)
        return __shfl_xor(v, d, 32);
#else
        return __shfl_xor_sync(half_mask, v, d);
#endif
    };
    auto shfl_h = [&](uint32_t v, uint32_t src_hl) -> uint32_t {
#if defined(__HIPCC__)
        return static_cast<uint32_t>(__shfl(static_cast<int>(v), static_cast<int>(half_base + src_hl), 32));
#else
        return __shfl_sync(half_mask, v, static_cast<int>(half_base + src_hl));
#endif
    };
    const uint32_t b32       = hl >> 3u;     // 0..1 (32-dim K block)
    const uint32_t b16       = hl >> 2u;     // 0..3 (16-dim V/K micro-block)
    const uint32_t v_src     = 2u + (hl >> 1u); // 2..9 lane holding packed E2M1 word
    const uint32_t v_hi      = hl & 1u;      // 0 -> low 16 bits, 1 -> high 16 bits

    const uint32_t span    = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
    const uint32_t chunk   = (span + num_splits - 1u) / num_splits;
    const uint32_t k_start = min_kv + sp * chunk;
    const uint32_t k_end   = min(max_kv, k_start + chunk);

    if (k_start >= k_end) {
        if (tid < GQA_N) {
            const uint32_t h = kv_h * GQA_N + tid;
            const std::size_t slot = slot_off + static_cast<std::size_t>(h) * num_splits + sp;
            PartialML[slot * 2u + 0u] = -3.402823466e+38f;
            PartialML[slot * 2u + 1u] = 0.0f;
        }
        return;
    }

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const bool use_sc      = (logit_softcap > 0.0f);
    const float sc_base    = use_sc ? scale : (scale * kLog2E);

    // 1. Load & quantize ALL GQA_N query heads directly into registers
    float4 qf_reg[(KV_DT == 10u) ? GQA_N : 1u];
    uint32_t qh[(KV_DT == 10u) ? 1u : GQA_N];
    uint32_t ql[(KV_DT != 10u && HI_PREC_Q) ? GQA_N : 1u];
    float qsc_s[(KV_DT == 10u) ? 1u : GQA_N];
    float o0[GQA_N], o1[GQA_N], o2[GQA_N], o3[GQA_N];
    float m_run[GQA_N], l_run[GQA_N];

    #pragma unroll
    for (uint32_t gh = 0u; gh < GQA_N; ++gh) {
        const uint32_t h = kv_h * GQA_N + gh;
        const float4 qv = *reinterpret_cast<const float4*>(Q + q_off + static_cast<std::size_t>(h) * 64u + (hl << 2u));
        if constexpr (KV_DT == 10u) {
            qf_reg[gh] = make_float4(qv.x * sc_base, qv.y * sc_base, qv.z * sc_base, qv.w * sc_base);
        } else {
            float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
            if constexpr (HI_PREC_Q) {
                am = fmaxf(am, shfl_xor_h(am, 8));
                am = fmaxf(am, shfl_xor_h(am, 4));
                am = fmaxf(am, shfl_xor_h(am, 2));
                am = fmaxf(am, shfl_xor_h(am, 1));
            } else if constexpr (KV_DT == 9u) {
                am = fmaxf(am, shfl_xor_h(am, 4));
                am = fmaxf(am, shfl_xor_h(am, 2));
                am = fmaxf(am, shfl_xor_h(am, 1));
            } else {
                am = fmaxf(am, shfl_xor_h(am, 2));
                am = fmaxf(am, shfl_xor_h(am, 1));
            }
            const float qsc = am * (1.0f / 127.0f);
            const float inv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
            qsc_s[gh] = qsc * ((KV_DT == 5u) ? (0.5f * sc_base) : sc_base);
            const float s0 = qv.x * inv, s1 = qv.y * inv, s2 = qv.z * inv, s3 = qv.w * inv;
            const int h0 = max(-127, min(127, __float2int_rn(s0)));
            const int h1 = max(-127, min(127, __float2int_rn(s1)));
            const int h2 = max(-127, min(127, __float2int_rn(s2)));
            const int h3 = max(-127, min(127, __float2int_rn(s3)));
            qh[gh] = (static_cast<uint32_t>(h0) & 0xFFu) | ((static_cast<uint32_t>(h1) & 0xFFu) << 8u)
                   | ((static_cast<uint32_t>(h2) & 0xFFu) << 16u) | ((static_cast<uint32_t>(h3) & 0xFFu) << 24u);
            if constexpr (HI_PREC_Q) {
                const int l0 = max(-127, min(127, __float2int_rn((s0 - static_cast<float>(h0)) * 128.0f)));
                const int l1 = max(-127, min(127, __float2int_rn((s1 - static_cast<float>(h1)) * 128.0f)));
                const int l2 = max(-127, min(127, __float2int_rn((s2 - static_cast<float>(h2)) * 128.0f)));
                const int l3 = max(-127, min(127, __float2int_rn((s3 - static_cast<float>(h3)) * 128.0f)));
                ql[gh] = (static_cast<uint32_t>(l0) & 0xFFu) | ((static_cast<uint32_t>(l1) & 0xFFu) << 8u)
                       | ((static_cast<uint32_t>(l2) & 0xFFu) << 16u) | ((static_cast<uint32_t>(l3) & 0xFFu) << 24u);
            }
        }
        o0[gh] = 0.0f; o1[gh] = 0.0f; o2[gh] = 0.0f; o3[gh] = 0.0f;
        m_run[gh] = -3.402823466e+38f;
        l_run[gh] = 0.0f;
    }

    // 2. Single-transaction coalesced load (1 load for entire 40B V, 1-2 loads for K!)
    struct TokRegs {
        uint32_t k_h;
        uint32_t k_d;
        uint32_t v_raw;
    };
    auto load_tok = [&](uint32_t t) -> TokRegs {
        TokRegs r;
        const std::size_t idx = static_cast<std::size_t>(t) * n_kv_heads + kv_h;
        if constexpr (KV_DT == 10u) {
            const std::size_t bk = idx * 32u;
            const std::size_t bv = idx * 10u;
            const uint2 k2 = *reinterpret_cast<const uint2*>(K + bk + (hl << 1u));
            r.k_h   = k2.x;
            r.k_d   = k2.y;
            r.v_raw = (hl < 10u) ? kv_ldg_u32(V + bv + hl) : 0u;
        } else if constexpr (KV_DT == 9u) {
            const std::size_t bk = idx * 17u;
            const std::size_t bv = idx * 10u;
            r.k_h   = (hl == 0u) ? kv_ldg_u32(K + bk) : 0u;
            r.k_d   = kv_ldg_u32(K + bk + 1u + hl);
            r.v_raw = (hl < 10u) ? kv_ldg_u32(V + bv + hl) : 0u;
        } else {
            const std::size_t b = idx * 10u;
            r.k_h   = 0u;
            r.k_d   = (hl < 10u) ? kv_ldg_u32(K + b + hl) : 0u;
            r.v_raw = (hl < 10u) ? kv_ldg_u32(V + b + hl) : 0u;
        }
        return r;
    };

    auto decode_v = [&](const TokRegs& r, float& vf0, float& vf1, float& vf2, float& vf3) {
        const float v_hsc   = __uint_as_float(shfl_h(r.v_raw, 0u));
        const uint32_t v_s4 = shfl_h(r.v_raw, 1u);
        const uint32_t v_pk = shfl_h(r.v_raw, v_src);
        const float v_eff   = v_hsc * kv_fp8_e4m3_pos_to_f32((v_s4 >> (b16 * 8u)) & 0xFFu);
        const uint32_t nib16 = v_hi ? (v_pk >> 16u) : v_pk;
        const float2 f0 = kv_e2m1x2_to_f32x2(nib16);
        const float2 f1 = kv_e2m1x2_to_f32x2(nib16 >> 8u);
        vf0 = f0.x * v_eff; vf1 = f0.y * v_eff;
        vf2 = f1.x * v_eff; vf3 = f1.y * v_eff;
    };

    auto decode_k = [&](const TokRegs& r, uint32_t& kw, float& k_blk_sc) {
        if constexpr (KV_DT == 10u) {
            kw = r.k_h;
            k_blk_sc = __uint_as_float(r.k_d);
        } else if constexpr (KV_DT == 9u) {
            const uint32_t ksc_w = shfl_h(r.k_h, 0u);
            k_blk_sc = kv_f16_to_f32(static_cast<uint16_t>(b32 ? (ksc_w >> 16u) : (ksc_w & 0xFFFFu)));
            kw = r.k_d;
        } else {
            const float k_hsc   = __uint_as_float(shfl_h(r.k_d, 0u));
            const uint32_t k_s4 = shfl_h(r.k_d, 1u);
            const uint32_t k_pk = shfl_h(r.k_d, v_src);
            k_blk_sc = k_hsc * kv_fp8_e4m3_pos_to_f32((k_s4 >> (b16 * 8u)) & 0xFFu);
            uint32_t ka, kb;
            kv_e2m1x8_to_i8x8(k_pk, ka, kb);
            kw = v_hi ? kb : ka;
        }
    };

    auto score_head = [&](uint32_t gh, uint32_t kw, float k_blk_sc) -> float {
        float s;
        if constexpr (KV_DT == 10u) {
            const uint32_t kw1 = __float_as_uint(k_blk_sc);
#if defined(__HIPCC__)
            const float2 kf0 = make_float2(kv_f16_to_f32(kw & 0xFFFFu), kv_f16_to_f32(kw >> 16u));
            const float2 kf1 = make_float2(kv_f16_to_f32(kw1 & 0xFFFFu), kv_f16_to_f32(kw1 >> 16u));
#else
            const float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&kw));
            const float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&kw1));
#endif
            const float4 qv = qf_reg[gh];
            float d = fmaf(qv.x, kf0.x, fmaf(qv.y, kf0.y, fmaf(qv.z, kf1.x, qv.w * kf1.y)));
            d += shfl_xor_h(d, 1);
            d += shfl_xor_h(d, 2);
            d += shfl_xor_h(d, 4);
            s = d + shfl_xor_h(d, 8);
        } else {
            int32_t di = kv_dot4_ss(qh[gh], kw, 0);
            if constexpr (KV_DT == 9u) {
                di += shfl_xor_h(di, 4);
                di += shfl_xor_h(di, 2);
                di += shfl_xor_h(di, 1);
                float d;
                if constexpr (HI_PREC_Q) {
                    int32_t dl = kv_dot4_ss(ql[gh], kw, 0);
                    dl += shfl_xor_h(dl, 4);
                    dl += shfl_xor_h(dl, 2);
                    dl += shfl_xor_h(dl, 1);
                    d = fmaf(static_cast<float>(dl), (1.0f / 128.0f), static_cast<float>(di)) * (k_blk_sc * qsc_s[gh]);
                } else {
                    d = static_cast<float>(di) * (k_blk_sc * qsc_s[gh]);
                }
                s = d + shfl_xor_h(d, 8);
            } else {
                di += shfl_xor_h(di, 2);
                di += shfl_xor_h(di, 1);
                float d;
                if constexpr (HI_PREC_Q) {
                    int32_t dl = kv_dot4_ss(ql[gh], kw, 0);
                    dl += shfl_xor_h(dl, 2);
                    dl += shfl_xor_h(dl, 1);
                    d = fmaf(static_cast<float>(dl), (1.0f / 128.0f), static_cast<float>(di)) * (k_blk_sc * qsc_s[gh]);
                } else {
                    d = static_cast<float>(di) * (k_blk_sc * qsc_s[gh]);
                }
                d += shfl_xor_h(d, 4);
                s = d + shfl_xor_h(d, 8);
            }
        }
        if (use_sc) s = logit_softcap * tanhf(s / logit_softcap) * kLog2E;
        return s;
    };

    auto process_pair = [&](const TokRegs& r0, const TokRegs& r1) {
        uint32_t kw0, kw1;
        float ksc0, ksc1;
        decode_k(r0, kw0, ksc0);
        decode_k(r1, kw1, ksc1);
        float vf0, vf1, vf2, vf3, wf0, wf1, wf2, wf3;
        decode_v(r0, vf0, vf1, vf2, vf3);
        decode_v(r1, wf0, wf1, wf2, wf3);
        #pragma unroll
        for (uint32_t gh = 0u; gh < GQA_N; ++gh) {
            const float s0    = score_head(gh, kw0, ksc0);
            const float s1    = score_head(gh, kw1, ksc1);
            const float nm    = fmaxf(m_run[gh], fmaxf(s0, s1));
            const float alpha = exp2f(m_run[gh] - nm);
            const float p0    = exp2f(s0 - nm);
            const float p1    = exp2f(s1 - nm);
            l_run[gh] = fmaf(l_run[gh], alpha, p0 + p1);
            m_run[gh] = nm;
            o0[gh] = fmaf(p1, wf0, fmaf(p0, vf0, o0[gh] * alpha));
            o1[gh] = fmaf(p1, wf1, fmaf(p0, vf1, o1[gh] * alpha));
            o2[gh] = fmaf(p1, wf2, fmaf(p0, vf2, o2[gh] * alpha));
            o3[gh] = fmaf(p1, wf3, fmaf(p0, vf3, o3[gh] * alpha));
        }
    };

    auto process_one = [&](const TokRegs& r0) {
        uint32_t kw0;
        float ksc0;
        decode_k(r0, kw0, ksc0);
        float vf0, vf1, vf2, vf3;
        decode_v(r0, vf0, vf1, vf2, vf3);
        #pragma unroll
        for (uint32_t gh = 0u; gh < GQA_N; ++gh) {
            const float s0    = score_head(gh, kw0, ksc0);
            const float nm    = fmaxf(m_run[gh], s0);
            const float alpha = exp2f(m_run[gh] - nm);
            const float p0    = exp2f(s0 - nm);
            l_run[gh] = fmaf(l_run[gh], alpha, p0);
            m_run[gh] = nm;
            o0[gh] = fmaf(p0, vf0, o0[gh] * alpha);
            o1[gh] = fmaf(p0, vf1, o1[gh] * alpha);
            o2[gh] = fmaf(p0, vf2, o2[gh] * alpha);
            o3[gh] = fmaf(p0, vf3, o3[gh] * alpha);
        }
    };

    uint32_t t = k_start + hw;
    if (t + 8u < k_end) {
        TokRegs cur0 = load_tok(t);
        TokRegs cur1 = load_tok(t + 8u);
        for (; t + 24u < k_end; t += 16u) {
            TokRegs nxt0 = load_tok(t + 16u);
            TokRegs nxt1 = load_tok(t + 24u);
            process_pair(cur0, cur1);
            cur0 = nxt0;
            cur1 = nxt1;
        }
        process_pair(cur0, cur1);
        t += 16u;
    }
    if (t + 8u < k_end) {
        TokRegs r0 = load_tok(t);
        TokRegs r1 = load_tok(t + 8u);
        process_pair(r0, r1);
        t += 16u;
    }
    if (t < k_end) {
        process_one(load_tok(t));
    }

    // 3. Single final cross-half-warp reduction in 2.1 KB smem -> PartialO / PartialML
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][64];

    #pragma unroll
    for (uint32_t gh = 0u; gh < GQA_N; ++gh) {
        if (hl == 0u) {
            s_m[hw] = m_run[gh];
            s_l[hw] = l_run[gh];
        }
        *reinterpret_cast<float4*>(&s_o[hw][hl << 2u]) = make_float4(o0[gh], o1[gh], o2[gh], o3[gh]);
        __syncthreads();
        if (hw == 0u) {
            float gm = -3.402823466e+38f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
            }
            float gl = 0.0f;
            float4 go = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float lw = s_l[w];
                if (lw > 0.0f) {
                    const float sc = exp2f(s_m[w] - gm);
                    gl = fmaf(lw, sc, gl);
                    const float4 ow = *reinterpret_cast<const float4*>(&s_o[w][hl << 2u]);
                    go.x = fmaf(ow.x, sc, go.x);
                    go.y = fmaf(ow.y, sc, go.y);
                    go.z = fmaf(ow.z, sc, go.z);
                    go.w = fmaf(ow.w, sc, go.w);
                }
            }
            const uint32_t h = kv_h * GQA_N + gh;
            const std::size_t slot = slot_off + static_cast<std::size_t>(h) * num_splits + sp;
            *reinterpret_cast<float4*>(PartialO + slot * 64u + (hl << 2u)) = go;
            if (hl == 0u) {
                PartialML[slot * 2u + 0u] = (gl > 0.0f) ? (gm * kLn2) : -3.402823466e+38f;
                PartialML[slot * 2u + 1u] = gl;
            }
        }
        if (gh + 1u < GQA_N) __syncthreads();
    }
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
    constexpr uint32_t kEpl = HD >> 5u;   // 2 (HD=64), 4 (HD=128), 8 (HD=256), 16 (HD=512)
    constexpr uint32_t kTileK = ((KV_DT == 9u || KV_DT == 5u) && HD == 64u && !GQA_GT8) ? 64u
                              : (((KV_DT == 0u && HD >= 256u) || ((KV_DT == 1u || KV_DT == 10u || KV_DT == 12u || KV_DT == 14u || KV_DT == 16u || KV_DT == 20u) && HD >= 512u)) ? 8u : 16u);
    constexpr uint32_t kWordsK = (KV_DT == 0u) ? HD
                               : (KV_DT == 1u) ? (HD >> 1u)
                               : (KV_DT == 2u || KV_DT == 6u || KV_DT == 7u) ? (HD >> 2u)
                               : (HD >> 3u);
    constexpr uint32_t kScW = (KV_DT == 5u) ? ((((HD + 15u) >> 4u) + 3u) >> 2u)
                            : (KV_DT == 7u || KV_DT == 8u) ? ((((HD + 31u) >> 5u) + 3u) >> 2u)
                            : 1u;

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

    constexpr bool kIsFpMicro  = (KV_DT >= 5u);
    constexpr bool kIsF16K     = (KV_DT == 10u || KV_DT == 12u || KV_DT == 14u || KV_DT == 16u || KV_DT == 20u);
    constexpr bool kIsQ8K      = (KV_DT == 9u  || KV_DT == 11u || KV_DT == 13u || KV_DT == 15u ||
                                  KV_DT == 17u || KV_DT == 18u || KV_DT == 19u);
    constexpr bool kIsInt4_1P  = (KV_DT == 15u || KV_DT == 16u);
    constexpr bool kIsInt4_2P  = (KV_DT == 11u || KV_DT == 12u);
    constexpr bool kIsInt4_J2P = (KV_DT == 13u || KV_DT == 14u);
    constexpr bool kIsInt4V    = (kIsInt4_1P || kIsInt4_2P || kIsInt4_J2P);
    constexpr bool kIsInt5     = (KV_DT == 17u);
    constexpr bool kIsInt6     = (KV_DT == 18u);
    constexpr bool kIsInt56    = (kIsInt5 || kIsInt6);
    constexpr bool kIsQ8Blk32V = (KV_DT == 19u || KV_DT == 20u);
    constexpr uint32_t kKDt = kIsF16K ? 1u : (kIsQ8K ? 9u : KV_DT);
    constexpr uint32_t kVDt = (KV_DT == 9u || KV_DT == 10u) ? 5u
                            : (kIsInt4_1P ? 15u : (kIsInt4_2P ? 11u : (kIsInt4_J2P ? 13u
                            : (kIsInt5 ? 17u : (kIsInt6 ? 18u : (kIsQ8Blk32V ? 9u : KV_DT))))));
    constexpr uint32_t kBlks = (KV_DT == 5u || KV_DT == 9u || KV_DT == 10u || kIsInt4V || kIsInt56) ? ((HD + 15u) >> 4u)
                             : (KV_DT == 7u || KV_DT == 8u || kIsQ8Blk32V) ? ((HD + 31u) >> 5u)
                             : 1u;
    constexpr bool kVPacked4 = (KV_DT == 5u || KV_DT == 8u || KV_DT == 9u || KV_DT == 10u);
    constexpr uint32_t kQWordsS = (kEpl + 3u) >> 2u;
    constexpr uint32_t kWordsS  = kIsFpMicro ? (32u * kQWordsS) : kWordsK;
    constexpr uint32_t kWordsSK = kIsF16K ? (HD >> 1u) : kWordsS;
    constexpr uint32_t kWordsSV = (kVPacked4 || kIsInt4_1P) ? (HD >> 3u) : (kIsInt4V ? (HD >> 2u) : kWordsS);
    constexpr uint32_t kEffCols = (KV_DT == 6u || KV_DT == 7u) ? 32u : kBlks;
    constexpr uint32_t kKRht = kv_k_rht_block_dev(KV_DT);
    constexpr uint32_t kVRht = kv_v_rht_block_dev(KV_DT);
    constexpr bool kHasHwFast = (KV_DT == 9u || KV_DT == 5u || KV_DT == 10u || kIsInt4_1P || kIsInt56 || kIsQ8Blk32V) &&
                                ((HD == 64u && !GQA_GT8) || HD == 128u || HD == 256u);
    union SmemKV {
        struct {
            uint32_t K[kTileK][kWordsSK];
            uint32_t V[kTileK][kWordsSV];
        } kv;
        float merge_o[4][HD];
    };
    __shared__ SmemKV   smem_kv;
    auto& s_K = smem_kv.kv.K;
    auto& s_V = smem_kv.kv.V;
    auto& s_merge_o = smem_kv.merge_o;
    __shared__ float    s_ksc[kTileK];
    __shared__ float    s_vsc[kTileK];
    __shared__ float    s_keff[kTileK][kEffCols];
    __shared__ float    s_veff[kTileK][kEffCols];
    __shared__ float    s_veff1[kTileK][(kIsInt4_J2P || kIsInt4_1P || kIsInt56) ? kBlks : 1u];
    __shared__ float    s_merge_m[4];
    __shared__ float    s_merge_l[4];

    const bool split2 = (kTileK >= 16u) && (!GQA_GT8) && (gqa <= 4u);
    const uint32_t gh_idx = split2 ? (warp & 3u) : warp;
    const uint32_t w_half = split2 ? (warp >> 2u) : 0u;
    const bool has_h0 = (gh_idx < gqa);
    const bool has_h1 = GQA_GT8 && (warp + 8u < gqa);
    const uint32_t h0 = kv_h * gqa + gh_idx;
    const uint32_t h1 = h0 + 8u;
    const uint32_t d0 = lane * kEpl;
    const uint32_t blk16 = d0 >> 4u;
    const uint32_t blk32 = d0 >> 5u;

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
    if constexpr (kKRht == 32u) {
        if (has_h0) kv_rht32_reg_fwd<kEpl>(q0, d0);
        if constexpr (GQA_GT8) {
            if (has_h1) kv_rht32_reg_fwd<kEpl>(q1, d0);
        }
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
    const uint32_t h_words_k = kv_head_words_dev(kKDt, HD);
    const uint32_t h_words_v = kv_head_words_dev(kVDt, HD);
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_l2 = (logit_softcap > 0.0f) ? scale : (scale * kLog2E);
    const bool use_softcap = (logit_softcap > 0.0f);

    // Pre-quantize Q per lane for zero-FP16/FP32 sudot4/dp4a KV_DT >= 5!
    // Standard scaled attention (scale <= 0.25f) uses single 8-bit per-lane q_hi (4-8 dims/lane -> <0.2% error);
    // unscaled attention (scale > 0.25f, e.g. Gemma 4) activates 15-bit split (q_hi, q_lo).
    constexpr uint32_t kQWords = (kEpl + 3u) >> 2u;
    uint32_t q0_hi[kQWords], q0_lo[kQWords];
    uint32_t q1_hi[kQWords], q1_lo[kQWords];
    float q0_sc = 0.0f, q1_sc = 0.0f;
    if constexpr (kIsFpMicro && !kIsF16K) {
        auto quant_q_lane = [&](const float* q_arr, uint32_t* q_hi, uint32_t* q_lo, float& q_sc) {
            float am = 0.0f;
            #pragma unroll
            for (uint32_t e = 0u; e < kEpl; ++e) am = fmaxf(am, fabsf(q_arr[e]));
            q_sc = am * (1.0f / 127.0f);
            const float inv = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
            const float inv_lo = inv * 128.0f;
            #pragma unroll
            for (uint32_t g = 0u; g < kQWords; ++g) {
                uint32_t ph = 0u, pl = 0u;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t e = g * 4u + j;
                    if (e < kEpl) {
                        const float v = q_arr[e];
                        const int hi = min(127, max(-127, __float2int_rn(v * inv)));
                        const int lo = min(127, max(-127, __float2int_rn((v - static_cast<float>(hi) * q_sc) * inv_lo)));
                        ph |= (static_cast<uint32_t>(hi) & 0xFFu) << (j * 8u);
                        pl |= (static_cast<uint32_t>(lo) & 0xFFu) << (j * 8u);
                    }
                }
                q_hi[g] = ph;
                q_lo[g] = pl;
            }
        };
        if (has_h0) quant_q_lane(q0, q0_hi, q0_lo, q0_sc);
        if constexpr (GQA_GT8) {
            if (has_h1) quant_q_lane(q1, q1_hi, q1_lo, q1_sc);
        }
    }

    uint32_t t0_cur = k_start;
    // Half-warp dual-token software-pipelined fast path for Q8_NVFP4 (KV_DT==9) & NVFP4 (KV_DT==5)
    // at HD=64 and HD=128 with standard scaled attention (!hi_prec, !use_softcap):
    // - Lanes 0..15 process EVEN tokens while lanes 16..31 process ODD tokens in lockstep!
    // - Cuts warp shuffles by 2.5x (4 shfl for 2 tokens = 2.0/tok vs 5.0/tok), cuts exp2f by 2x (8 tokens/step),
    //   uses 1x dp4a per 4 dims (per-8-dim Q scale < 0.002 err), and keeps smem at 4 KB (~42 regs, 5-6 CTAs/SM)!
    if constexpr (kHasHwFast) {
        if (!use_softcap && (k_end - k_start) >= kTileK) {
            constexpr uint32_t kHwEpl    = HD >> 4u;        // 4 (HD=64), 8 (HD=128), 16 (HD=256)
            constexpr uint32_t kHwWords  = kHwEpl >> 2u;    // 1 (HD=64), 2 (HD=128), 4 (HD=256)
            const uint32_t half_id = lane >> 4u;            // 0 (even tokens) or 1 (odd tokens)
            const uint32_t h_lane  = lane & 15u;            // 0..15
            const uint32_t half_base = half_id << 4u;       // 0 or 16
            const uint32_t hw_d0   = h_lane * kHwEpl;       // 0..60 / 0..120 / 0..240
            const uint32_t hw_b16  = hw_d0 >> 4u;           // 0..3 / 0..7 / 0..15
            const uint32_t hw_b32  = hw_d0 >> 5u;           // 0..1 / 0..3 / 0..7

            // 15-bit Q (q_hi + q_lo/128) for half-warp lane's kHwEpl dims (accurate even for scale=1.0!)
            constexpr uint32_t kHwEpl1   = GQA_GT8 ? kHwEpl   : 1u;
            constexpr uint32_t kHwWords1 = GQA_GT8 ? kHwWords : 1u;
            constexpr uint32_t kHwQfSz  = kIsF16K ? kHwEpl  : 1u;
            constexpr uint32_t kHwQf1Sz = (kIsF16K && GQA_GT8) ? kHwEpl : 1u;
            float hw_qf[kHwQfSz], hw_qf1[kHwQf1Sz];
            uint32_t hw_qh[kHwWords], hw_ql[kHwWords];
            uint32_t hw_qh1[kHwWords1], hw_ql1[kHwWords1];
            float hw_qsc = 0.0f, hw_qsc1 = 0.0f;
            if constexpr (kIsF16K) {
                const float* qp0 = Q + q_off + static_cast<std::size_t>(h0) * HD + hw_d0;
                #pragma unroll
                for (uint32_t e = 0u; e < kHwEpl; ++e) hw_qf[e] = has_h0 ? (qp0[e] * scale_l2) : 0.0f;
                if constexpr (GQA_GT8) {
                    const float* qp1 = Q + q_off + static_cast<std::size_t>(h1) * HD + hw_d0;
                    #pragma unroll
                    for (uint32_t e = 0u; e < kHwEpl; ++e) hw_qf1[e] = has_h1 ? (qp1[e] * scale_l2) : 0.0f;
                }
            } else {
                auto quant_hw_q = [&](uint32_t h_idx, uint32_t* qh_out, uint32_t* ql_out, float& qsc_out) {
                    float q_loc[kHwEpl];
                    float am = 0.0f;
                    const float* qp = Q + q_off + static_cast<std::size_t>(h_idx) * HD + hw_d0;
                    #pragma unroll
                    for (uint32_t e = 0u; e < kHwEpl; ++e) q_loc[e] = qp[e];
                    if constexpr (kKRht == 32u) kv_rht32_reg_fwd<kHwEpl>(q_loc, hw_d0);
                    #pragma unroll
                    for (uint32_t e = 0u; e < kHwEpl; ++e) am = fmaxf(am, fabsf(q_loc[e]));
                    qsc_out = am * (1.0f / 127.0f);
                    const float inv = (qsc_out > 0.0f) ? (1.0f / qsc_out) : 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0u; w < kHwWords; ++w) {
                        uint32_t pk = 0u, pkl = 0u;
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const float qs = q_loc[w * 4u + j] * inv;
                            const int qi = min(127, max(-127, __float2int_rn(qs)));
                            const int ql = min(127, max(-127, __float2int_rn((qs - static_cast<float>(qi)) * 128.0f)));
                            pk  |= (static_cast<uint32_t>(qi) & 0xFFu) << (j * 8u);
                            pkl |= (static_cast<uint32_t>(ql) & 0xFFu) << (j * 8u);
                        }
                        qh_out[w] = pk;
                        ql_out[w] = pkl;
                    }
                };
                if (has_h0) quant_hw_q(h0, hw_qh, hw_ql, hw_qsc);
                else {
                    #pragma unroll
                    for (uint32_t w = 0u; w < kHwWords; ++w) { hw_qh[w] = 0u; hw_ql[w] = 0u; }
                }
                if constexpr (GQA_GT8) {
                    if (has_h1) quant_hw_q(h1, hw_qh1, hw_ql1, hw_qsc1);
                    else {
                        #pragma unroll
                        for (uint32_t w = 0u; w < kHwWords; ++w) { hw_qh1[w] = 0u; hw_ql1[w] = 0u; }
                    }
                }
            }

            float hw_o[kHwEpl], hw_o1[kHwEpl1];
            #pragma unroll
            for (uint32_t e = 0u; e < kHwEpl; ++e) hw_o[e] = 0.0f;
            #pragma unroll
            for (uint32_t e = 0u; e < kHwEpl1; ++e) hw_o1[e] = 0.0f;
            float hw_m = -3.402823466e+38f, hw_l = 0.0f, hw_z = 0.0f;
            float hw_m1 = -3.402823466e+38f, hw_l1 = 0.0f, hw_z1 = 0.0f;

            const uint32_t t_fast_end = k_start + ((k_end - k_start) & ~(kTileK - 1u));
            const uint32_t ti0 = warp;
            const uint32_t ti1 = warp + 8u;
            const uint32_t kt_b = split2 ? (w_half * (kTileK >> 1u)) : 0u;
            const uint32_t kt_e = split2 ? (kt_b + (kTileK >> 1u)) : kTileK;

            // Software-pipelined load staging registers (4 pairs for HD=64 kTileK=64; 2 toks for HD=128/256 kTileK=16)
            uint32_t k0_sc = 0u, k0_d = 0u, k0_d1 = 0u, k0_d2 = 0u, k0_d3 = 0u, v0_hdr = 0u, v0_raw = 0u, v0_raw1 = 0u;
            uint32_t k1_sc = 0u, k1_d = 0u, k1_d1 = 0u, k1_d2 = 0u, k1_d3 = 0u, v1_hdr = 0u, v1_raw = 0u, v1_raw1 = 0u;
            uint32_t k64_sc[4] = {0u, 0u, 0u, 0u}, k64_d[4] = {0u, 0u, 0u, 0u}, v64_raw[4] = {0u, 0u, 0u, 0u};

            auto issue_loads = [&](uint32_t tb) {
                if constexpr (HD == 256u) {
                    const std::size_t idx0 = static_cast<std::size_t>(tb + ti0) * n_kv_heads + kv_h;
                    const std::size_t idx1 = static_cast<std::size_t>(tb + ti1) * n_kv_heads + kv_h;
                    if constexpr (kIsInt4_1P || kIsInt56 || kIsQ8Blk32V) {
                        if constexpr (kIsQ8K) {
                            const std::size_t bk0 = idx0 * 68u, bk1 = idx1 * 68u;
                            if (lane < 4u) k0_sc = kv_ldg_u32(K + bk0 + lane);
                            k0_d  = kv_ldg_u32(K + bk0 + 4u + lane);
                            k0_d1 = kv_ldg_u32(K + bk0 + 36u + lane);
                            if (lane < 4u) k1_sc = kv_ldg_u32(K + bk1 + lane);
                            k1_d  = kv_ldg_u32(K + bk1 + 4u + lane);
                            k1_d1 = kv_ldg_u32(K + bk1 + 36u + lane);
                        } else {
                            const std::size_t bk0 = idx0 * 128u, bk1 = idx1 * 128u;
                            k0_d  = kv_ldg_u32(K + bk0 + lane);
                            k0_d1 = kv_ldg_u32(K + bk0 + 32u + lane);
                            k0_d2 = kv_ldg_u32(K + bk0 + 64u + lane);
                            k0_d3 = kv_ldg_u32(K + bk0 + 96u + lane);
                            k1_d  = kv_ldg_u32(K + bk1 + lane);
                            k1_d1 = kv_ldg_u32(K + bk1 + 32u + lane);
                            k1_d2 = kv_ldg_u32(K + bk1 + 64u + lane);
                            k1_d3 = kv_ldg_u32(K + bk1 + 96u + lane);
                        }
                        if constexpr (kIsQ8Blk32V) {
                            const std::size_t bv0 = idx0 * 68u, bv1 = idx1 * 68u;
                            if (lane < 4u) v0_hdr = kv_ldg_u32(V + bv0 + lane);
                            v0_raw  = kv_ldg_u32(V + bv0 + 4u + lane);
                            v0_raw1 = kv_ldg_u32(V + bv0 + 36u + lane);
                            if (lane < 4u) v1_hdr = kv_ldg_u32(V + bv1 + lane);
                            v1_raw  = kv_ldg_u32(V + bv1 + 4u + lane);
                            v1_raw1 = kv_ldg_u32(V + bv1 + 36u + lane);
                        } else if constexpr (kIsInt4_1P) {
                            const std::size_t bv0 = idx0 * 41u, bv1 = idx1 * 41u;
                            if (lane < 9u) v0_hdr = kv_ldg_u32(V + bv0 + lane);
                            v0_raw = kv_ldg_u32(V + bv0 + 9u + lane);
                            if (lane < 9u) v1_hdr = kv_ldg_u32(V + bv1 + lane);
                            v1_raw = kv_ldg_u32(V + bv1 + 9u + lane);
                        } else {
                            constexpr uint32_t kVW  = kIsInt5 ? 49u : 57u;
                            constexpr uint32_t kHiW = kIsInt5 ? 8u  : 16u;
                            const std::size_t bv0 = idx0 * kVW, bv1 = idx1 * kVW;
                            if (lane < 9u) v0_hdr = kv_ldg_u32(V + bv0 + lane);
                            v0_raw = kv_ldg_u32(V + bv0 + 9u + lane);
                            if (lane < kHiW) v0_raw1 = kv_ldg_u32(V + bv0 + 41u + lane);
                            if (lane < 9u) v1_hdr = kv_ldg_u32(V + bv1 + lane);
                            v1_raw = kv_ldg_u32(V + bv1 + 9u + lane);
                            if (lane < kHiW) v1_raw1 = kv_ldg_u32(V + bv1 + 41u + lane);
                        }
                    } else if constexpr (KV_DT == 9u) {
                        const std::size_t bk0 = idx0 * 68u, bv0 = idx0 * 37u;
                        const std::size_t bk1 = idx1 * 68u, bv1 = idx1 * 37u;
                        if (lane < 4u) k0_sc = kv_ldg_u32(K + bk0 + lane);
                        k0_d  = kv_ldg_u32(K + bk0 + 4u + lane);
                        k0_d1 = kv_ldg_u32(K + bk0 + 36u + lane);
                        if (lane < 5u) v0_hdr = kv_ldg_u32(V + bv0 + lane);
                        v0_raw = kv_ldg_u32(V + bv0 + 5u + lane);
                        if (lane < 4u) k1_sc = kv_ldg_u32(K + bk1 + lane);
                        k1_d  = kv_ldg_u32(K + bk1 + 4u + lane);
                        k1_d1 = kv_ldg_u32(K + bk1 + 36u + lane);
                        if (lane < 5u) v1_hdr = kv_ldg_u32(V + bv1 + lane);
                        v1_raw = kv_ldg_u32(V + bv1 + 5u + lane);
                    } else if constexpr (KV_DT == 10u) {
                        const std::size_t bk0 = idx0 * 128u, bv0 = idx0 * 37u;
                        const std::size_t bk1 = idx1 * 128u, bv1 = idx1 * 37u;
                        k0_d  = kv_ldg_u32(K + bk0 + lane);
                        k0_d1 = kv_ldg_u32(K + bk0 + 32u + lane);
                        k0_d2 = kv_ldg_u32(K + bk0 + 64u + lane);
                        k0_d3 = kv_ldg_u32(K + bk0 + 96u + lane);
                        if (lane < 5u) v0_hdr = kv_ldg_u32(V + bv0 + lane);
                        v0_raw = kv_ldg_u32(V + bv0 + 5u + lane);
                        k1_d  = kv_ldg_u32(K + bk1 + lane);
                        k1_d1 = kv_ldg_u32(K + bk1 + 32u + lane);
                        k1_d2 = kv_ldg_u32(K + bk1 + 64u + lane);
                        k1_d3 = kv_ldg_u32(K + bk1 + 96u + lane);
                        if (lane < 5u) v1_hdr = kv_ldg_u32(V + bv1 + lane);
                        v1_raw = kv_ldg_u32(V + bv1 + 5u + lane);
                    } else {
                        const std::size_t b0 = idx0 * 37u, b1 = idx1 * 37u;
                        if (lane < 5u) {
                            k0_sc  = kv_ldg_u32(K + b0 + lane);
                            v0_hdr = kv_ldg_u32(V + b0 + lane);
                            k1_sc  = kv_ldg_u32(K + b1 + lane);
                            v1_hdr = kv_ldg_u32(V + b1 + lane);
                        }
                        k0_d   = kv_ldg_u32(K + b0 + 5u + lane);
                        v0_raw = kv_ldg_u32(V + b0 + 5u + lane);
                        k1_d   = kv_ldg_u32(K + b1 + 5u + lane);
                        v1_raw = kv_ldg_u32(V + b1 + 5u + lane);
                    }
                } else if constexpr (HD == 128u) {
                    const std::size_t idx0 = static_cast<std::size_t>(tb + ti0) * n_kv_heads + kv_h;
                    const std::size_t idx1 = static_cast<std::size_t>(tb + ti1) * n_kv_heads + kv_h;
                    if constexpr (kIsInt4_1P || kIsInt56 || kIsQ8Blk32V) {
                        if constexpr (kIsQ8K) {
                            const std::size_t bk0 = idx0 * 34u, bk1 = idx1 * 34u;
                            if (lane < 2u) k0_sc = kv_ldg_u32(K + bk0 + lane);
                            k0_d = kv_ldg_u32(K + bk0 + 2u + lane);
                            if (lane < 2u) k1_sc = kv_ldg_u32(K + bk1 + lane);
                            k1_d = kv_ldg_u32(K + bk1 + 2u + lane);
                        } else {
                            const std::size_t bk0 = idx0 * 64u, bk1 = idx1 * 64u;
                            k0_d  = kv_ldg_u32(K + bk0 + lane);
                            k0_d1 = kv_ldg_u32(K + bk0 + 32u + lane);
                            k1_d  = kv_ldg_u32(K + bk1 + lane);
                            k1_d1 = kv_ldg_u32(K + bk1 + 32u + lane);
                        }
                        if constexpr (kIsQ8Blk32V) {
                            const std::size_t bv0 = idx0 * 34u, bv1 = idx1 * 34u;
                            if (lane < 2u) v0_hdr = kv_ldg_u32(V + bv0 + lane);
                            v0_raw = kv_ldg_u32(V + bv0 + 2u + lane);
                            if (lane < 2u) v1_hdr = kv_ldg_u32(V + bv1 + lane);
                            v1_raw = kv_ldg_u32(V + bv1 + 2u + lane);
                        } else {
                            constexpr uint32_t kVW = kIsInt4_1P ? 21u : (kIsInt5 ? 25u : 29u);
                            const std::size_t bv0 = idx0 * kVW, bv1 = idx1 * kVW;
                            if (lane < kVW) v0_raw = kv_ldg_u32(V + bv0 + lane);
                            if (lane < kVW) v1_raw = kv_ldg_u32(V + bv1 + lane);
                        }
                    } else if constexpr (KV_DT == 9u) {
                        const std::size_t bk0 = idx0 * 34u, bv0 = idx0 * 19u;
                        const std::size_t bk1 = idx1 * 34u, bv1 = idx1 * 19u;
                        if (lane < 2u) k0_sc = kv_ldg_u32(K + bk0 + lane);
                        k0_d = kv_ldg_u32(K + bk0 + 2u + lane);
                        if (lane < 19u) v0_raw = kv_ldg_u32(V + bv0 + lane);
                        if (lane < 2u) k1_sc = kv_ldg_u32(K + bk1 + lane);
                        k1_d = kv_ldg_u32(K + bk1 + 2u + lane);
                        if (lane < 19u) v1_raw = kv_ldg_u32(V + bv1 + lane);
                    } else if constexpr (KV_DT == 10u) {
                        const std::size_t bk0 = idx0 * 64u, bv0 = idx0 * 19u;
                        const std::size_t bk1 = idx1 * 64u, bv1 = idx1 * 19u;
                        k0_d  = kv_ldg_u32(K + bk0 + lane);
                        k0_d1 = kv_ldg_u32(K + bk0 + 32u + lane);
                        if (lane < 19u) v0_raw = kv_ldg_u32(V + bv0 + lane);
                        k1_d  = kv_ldg_u32(K + bk1 + lane);
                        k1_d1 = kv_ldg_u32(K + bk1 + 32u + lane);
                        if (lane < 19u) v1_raw = kv_ldg_u32(V + bv1 + lane);
                    } else {
                        if (lane < 19u) {
                            const std::size_t b0 = idx0 * 19u, b1 = idx1 * 19u;
                            k0_d = kv_ldg_u32(K + b0 + lane); v0_raw = kv_ldg_u32(V + b0 + lane);
                            k1_d = kv_ldg_u32(K + b1 + lane); v1_raw = kv_ldg_u32(V + b1 + lane);
                        }
                    }
                } else if constexpr (KV_DT == 10u || kIsInt4_1P || kIsInt56 || kIsQ8Blk32V) { // HD == 64u, kTileK == 16u: 2 tokens/warp
                    const std::size_t idx0 = static_cast<std::size_t>(tb + ti0) * n_kv_heads + kv_h;
                    const std::size_t idx1 = static_cast<std::size_t>(tb + ti1) * n_kv_heads + kv_h;
                    if constexpr (kIsF16K) {
                        k0_d = kv_ldg_u32(K + idx0 * 32u + lane);
                        k1_d = kv_ldg_u32(K + idx1 * 32u + lane);
                    } else {
                        const std::size_t bk0 = idx0 * 17u, bk1 = idx1 * 17u;
                        if (lane == 0u) k0_sc = kv_ldg_u32(K + bk0);
                        if (lane < 16u) k0_d  = kv_ldg_u32(K + bk0 + 1u + lane);
                        if (lane == 0u) k1_sc = kv_ldg_u32(K + bk1);
                        if (lane < 16u) k1_d  = kv_ldg_u32(K + bk1 + 1u + lane);
                    }
                    if constexpr (kIsQ8Blk32V) {
                        const std::size_t bv0 = idx0 * 17u, bv1 = idx1 * 17u;
                        if (lane == 0u) v0_hdr = kv_ldg_u32(V + bv0);
                        if (lane < 16u) v0_raw = kv_ldg_u32(V + bv0 + 1u + lane);
                        if (lane == 0u) v1_hdr = kv_ldg_u32(V + bv1);
                        if (lane < 16u) v1_raw = kv_ldg_u32(V + bv1 + 1u + lane);
                    } else if constexpr (kIsInt4_1P || kIsInt56) {
                        constexpr uint32_t kVW = kIsInt4_1P ? 11u : (kIsInt5 ? 13u : 15u);
                        if (lane < kVW) v0_raw = kv_ldg_u32(V + idx0 * kVW + lane);
                        if (lane < kVW) v1_raw = kv_ldg_u32(V + idx1 * kVW + lane);
                    } else {
                        if (lane < 10u) v0_raw = kv_ldg_u32(V + idx0 * 10u + lane);
                        if (lane < 10u) v1_raw = kv_ldg_u32(V + idx1 * 10u + lane);
                    }
                } else { // HD == 64u, kTileK == 64u: 2 tokens in parallel per warp x 4 passes = 64 tokens/tile!
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const uint32_t ti = p * 16u + warp * 2u + half_id;
                        const std::size_t idx = static_cast<std::size_t>(tb + ti) * n_kv_heads + kv_h;
                        if constexpr (KV_DT == 9u) {
                            const std::size_t bk = idx * 17u, bv = idx * 10u;
                            if (h_lane == 0u) k64_sc[p] = kv_ldg_u32(K + bk);
                            k64_d[p] = kv_ldg_u32(K + bk + 1u + h_lane);
                            if (h_lane < 10u) v64_raw[p] = kv_ldg_u32(V + bv + h_lane);
                        } else {
                            if (h_lane < 10u) {
                                const std::size_t b = idx * 10u;
                                k64_d[p]   = kv_ldg_u32(K + b + h_lane);
                                v64_raw[p] = kv_ldg_u32(V + b + h_lane);
                            }
                        }
                    }
                }
            };

            auto unpack_to_smem = [&]() {
#if defined(__HIPCC__)
                auto shfl_u32 = [](uint32_t val, uint32_t src_lane) -> uint32_t {
                    return static_cast<uint32_t>(__shfl(static_cast<int>(val), static_cast<int>(src_lane), 32));
                };
#else
                auto shfl_u32 = [](uint32_t val, uint32_t src_lane) -> uint32_t {
                    return __shfl_sync(0xFFFFFFFFu, val, static_cast<int>(src_lane));
                };
#endif
                if constexpr (HD == 256u) {
                    if constexpr (kIsInt4_1P || kIsInt56 || kIsQ8Blk32V) {
                        auto u_qs_256 = [&](uint32_t ti, uint32_t ksc_u, uint32_t kd0, uint32_t kd1, uint32_t kd2, uint32_t kd3,
                                            uint32_t vhdr, uint32_t vraw, uint32_t vraw1) {
                            if constexpr (kIsQ8K) {
                                if (lane < 4u) {
                                    s_keff[ti][lane * 2u + 0u] = kv_f16_to_f32(static_cast<uint16_t>(ksc_u & 0xFFFFu)) * scale_l2;
                                    s_keff[ti][lane * 2u + 1u] = kv_f16_to_f32(static_cast<uint16_t>(ksc_u >> 16u)) * scale_l2;
                                }
                                s_K[ti][lane]       = kd0;
                                s_K[ti][32u + lane] = kd1;
                            } else {
                                s_K[ti][lane]       = kd0;
                                s_K[ti][32u + lane] = kd1;
                                s_K[ti][64u + lane] = kd2;
                                s_K[ti][96u + lane] = kd3;
                            }
                            if constexpr (kIsQ8Blk32V) {
                                if (lane < 4u) {
                                    s_veff[ti][lane * 2u + 0u] = kv_f16_to_f32(static_cast<uint16_t>(vhdr & 0xFFFFu));
                                    s_veff[ti][lane * 2u + 1u] = kv_f16_to_f32(static_cast<uint16_t>(vhdr >> 16u));
                                }
                                s_V[ti][lane]       = vraw;
                                s_V[ti][32u + lane] = vraw1;
                            } else if constexpr (kIsInt4_1P) {
                                const float g = __uint_as_float(shfl_u32(vhdr, 0u));
                                const uint32_t su_w = shfl_u32(vhdr, 1u + ((lane >> 2u) & 3u));
                                const uint32_t zi_w = shfl_u32(vhdr, 5u + ((lane >> 2u) & 3u));
                                if (lane < 16u) {
                                    s_veff[ti][lane]  = g * kv_fp8_e4m3_pos_to_f32((su_w >> ((lane & 3u) * 8u)) & 0xFFu);
                                    s_veff1[ti][lane] = g * 7.0f * kv_fp8_e4m3_signed_to_f32((zi_w >> ((lane & 3u) * 8u)) & 0xFFu);
                                }
                                s_V[ti][lane] = vraw;
                            } else {
                                constexpr float kInvLvl = kIsInt5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
                                const uint32_t hdr  = shfl_u32(vhdr, 0u);
                                const uint32_t su_w = shfl_u32(vhdr, 1u + ((lane >> 2u) & 3u));
                                const uint32_t zi_w = shfl_u32(vhdr, 5u + ((lane >> 2u) & 3u));
                                if (lane < 16u) {
                                    const float gs_step = kv_f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (kInvLvl * (1.0f / 255.0f));
                                    const float gz_step = kv_f16_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
                                    const uint32_t su = (su_w >> ((lane & 3u) * 8u)) & 0xFFu;
                                    const int8_t   zi = static_cast<int8_t>((zi_w >> ((lane & 3u) * 8u)) & 0xFFu);
                                    const float sc_b  = gs_step * static_cast<float>(su);
                                    s_veff[ti][lane]  = sc_b;
                                    s_veff1[ti][lane] = gz_step * static_cast<float>(zi) + 0.5f * sc_b;
                                }
                                const uint32_t hi_w = kIsInt5
                                    ? (shfl_u32(vraw1, lane >> 2u) >> ((lane & 3u) * 8u))
                                    : (shfl_u32(vraw1, lane >> 1u) >> ((lane & 1u) * 16u));
                                s_V[ti][lane * 2u + 0u] = kv_int56_unpack4_swar<kIsInt5>(vraw, hi_w);
                                s_V[ti][lane * 2u + 1u] = kv_int56_unpack4_swar<kIsInt5>(vraw >> 16u, kIsInt5 ? (hi_w >> 4u) : (hi_w >> 8u));
                            }
                        };
                        u_qs_256(ti0, k0_sc, k0_d, k0_d1, k0_d2, k0_d3, v0_hdr, v0_raw, v0_raw1);
                        u_qs_256(ti1, k1_sc, k1_d, k1_d1, k1_d2, k1_d3, v1_hdr, v1_raw, v1_raw1);
                    } else if constexpr (KV_DT == 9u) {
                        auto u9_256 = [&](uint32_t ti, uint32_t ksc_u, uint32_t kd0, uint32_t kd1, uint32_t vhdr, uint32_t vd) {
                            if (lane < 4u) {
                                s_keff[ti][lane * 2u + 0u] = kv_f16_to_f32(static_cast<uint16_t>(ksc_u & 0xFFFFu)) * scale_l2;
                                s_keff[ti][lane * 2u + 1u] = kv_f16_to_f32(static_cast<uint16_t>(ksc_u >> 16u)) * scale_l2;
                            }
                            s_K[ti][lane]       = kd0;
                            s_K[ti][32u + lane] = kd1;
#if defined(__HIPCC__)
                            const float v_sc = __uint_as_float(__shfl(vhdr, 0, 32));
                            const uint32_t vs_w = __shfl(vhdr, 1u + (lane >> 2u), 32);
#else
                            const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, vhdr, 0));
                            const uint32_t vs_w = __shfl_sync(0xFFFFFFFFu, vhdr, 1u + (lane >> 2u));
#endif
                            if (lane < 16u) {
                                s_veff[ti][lane] = v_sc * kv_fp8_e4m3_pos_to_f32((vs_w >> ((lane & 3u) * 8u)) & 0xFFu);
                            }
                            s_V[ti][lane] = vd;
                        };
                        u9_256(ti0, k0_sc, k0_d, k0_d1, v0_hdr, v0_raw);
                        u9_256(ti1, k1_sc, k1_d, k1_d1, v1_hdr, v1_raw);
                    } else if constexpr (KV_DT == 10u) {
                        auto u10_256 = [&](uint32_t ti, uint32_t kd0, uint32_t kd1, uint32_t kd2, uint32_t kd3, uint32_t vhdr, uint32_t vd) {
                            s_K[ti][lane]       = kd0;
                            s_K[ti][32u + lane] = kd1;
                            s_K[ti][64u + lane] = kd2;
                            s_K[ti][96u + lane] = kd3;
#if defined(__HIPCC__)
                            const float v_sc = __uint_as_float(__shfl(vhdr, 0, 32));
                            const uint32_t vs_w = __shfl(vhdr, 1u + (lane >> 2u), 32);
#else
                            const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, vhdr, 0));
                            const uint32_t vs_w = __shfl_sync(0xFFFFFFFFu, vhdr, 1u + (lane >> 2u));
#endif
                            if (lane < 16u) {
                                s_veff[ti][lane] = v_sc * kv_fp8_e4m3_pos_to_f32((vs_w >> ((lane & 3u) * 8u)) & 0xFFu);
                            }
                            s_V[ti][lane] = vd;
                        };
                        u10_256(ti0, k0_d, k0_d1, k0_d2, k0_d3, v0_hdr, v0_raw);
                        u10_256(ti1, k1_d, k1_d1, k1_d2, k1_d3, v1_hdr, v1_raw);
                    } else {
                        auto u5_256 = [&](uint32_t ti, uint32_t khdr, uint32_t kd, uint32_t vhdr, uint32_t vd) {
#if defined(__HIPCC__)
                            const float k_sc = __uint_as_float(__shfl(khdr, 0, 32)) * 0.5f * scale_l2;
                            const uint32_t ks_w = __shfl(khdr, 1u + (lane >> 2u), 32);
                            const float v_sc = __uint_as_float(__shfl(vhdr, 0, 32));
                            const uint32_t vs_w = __shfl(vhdr, 1u + (lane >> 2u), 32);
#else
                            const float k_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, khdr, 0)) * 0.5f * scale_l2;
                            const uint32_t ks_w = __shfl_sync(0xFFFFFFFFu, khdr, 1u + (lane >> 2u));
                            const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, vhdr, 0));
                            const uint32_t vs_w = __shfl_sync(0xFFFFFFFFu, vhdr, 1u + (lane >> 2u));
#endif
                            if (lane < 16u) {
                                s_keff[ti][lane] = k_sc * kv_fp8_e4m3_pos_to_f32((ks_w >> ((lane & 3u) * 8u)) & 0xFFu);
                                s_veff[ti][lane] = v_sc * kv_fp8_e4m3_pos_to_f32((vs_w >> ((lane & 3u) * 8u)) & 0xFFu);
                            }
                            uint32_t ka, kb;
                            kv_e2m1x8_to_i8x8(kd, ka, kb);
                            s_K[ti][lane * 2u + 0u] = ka; s_K[ti][lane * 2u + 1u] = kb;
                            s_V[ti][lane] = vd;
                        };
                        u5_256(ti0, k0_sc, k0_d, v0_hdr, v0_raw);
                        u5_256(ti1, k1_sc, k1_d, v1_hdr, v1_raw);
                    }
                } else if constexpr (HD == 128u) {
                    if constexpr (kIsInt4_1P || kIsInt56 || kIsQ8Blk32V) {
                        auto u_qs_128 = [&](uint32_t ti, uint32_t ksc_u, uint32_t kd0, uint32_t kd1,
                                            uint32_t vhdr, uint32_t vraw) {
                            if constexpr (kIsQ8K) {
                                if (lane < 2u) {
                                    s_keff[ti][lane * 2u + 0u] = kv_f16_to_f32(static_cast<uint16_t>(ksc_u & 0xFFFFu)) * scale_l2;
                                    s_keff[ti][lane * 2u + 1u] = kv_f16_to_f32(static_cast<uint16_t>(ksc_u >> 16u)) * scale_l2;
                                }
                                s_K[ti][lane] = kd0;
                            } else {
                                s_K[ti][lane]       = kd0;
                                s_K[ti][32u + lane] = kd1;
                            }
                            if constexpr (kIsQ8Blk32V) {
                                if (lane < 2u) {
                                    s_veff[ti][lane * 2u + 0u] = kv_f16_to_f32(static_cast<uint16_t>(vhdr & 0xFFFFu));
                                    s_veff[ti][lane * 2u + 1u] = kv_f16_to_f32(static_cast<uint16_t>(vhdr >> 16u));
                                }
                                s_V[ti][lane] = vraw;
                            } else if constexpr (kIsInt4_1P) {
                                const float g = __uint_as_float(shfl_u32(vraw, 0u));
                                const uint32_t su_w = shfl_u32(vraw, 1u + ((lane >> 2u) & 1u));
                                const uint32_t zi_w = shfl_u32(vraw, 3u + ((lane >> 2u) & 1u));
                                if (lane < 8u) {
                                    s_veff[ti][lane]  = g * kv_fp8_e4m3_pos_to_f32((su_w >> ((lane & 3u) * 8u)) & 0xFFu);
                                    s_veff1[ti][lane] = g * 7.0f * kv_fp8_e4m3_signed_to_f32((zi_w >> ((lane & 3u) * 8u)) & 0xFFu);
                                }
                                if (lane >= 5u && lane < 21u) s_V[ti][lane - 5u] = vraw;
                            } else {
                                constexpr float kInvLvl = kIsInt5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
                                const uint32_t hdr  = shfl_u32(vraw, 0u);
                                const uint32_t su_w = shfl_u32(vraw, 1u + ((lane >> 2u) & 1u));
                                const uint32_t zi_w = shfl_u32(vraw, 3u + ((lane >> 2u) & 1u));
                                const uint32_t lo_w = shfl_u32(vraw, 5u + (lane >> 1u)) >> ((lane & 1u) * 16u);
                                const uint32_t hi_w = kIsInt5
                                    ? (shfl_u32(vraw, 21u + (lane >> 3u)) >> ((lane & 7u) * 4u))
                                    : (shfl_u32(vraw, 21u + (lane >> 2u)) >> ((lane & 3u) * 8u));
                                if (lane < 8u) {
                                    const float gs_step = kv_f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (kInvLvl * (1.0f / 255.0f));
                                    const float gz_step = kv_f16_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
                                    const uint32_t su   = (su_w >> ((lane & 3u) * 8u)) & 0xFFu;
                                    const int8_t   zi   = static_cast<int8_t>((zi_w >> ((lane & 3u) * 8u)) & 0xFFu);
                                    const float sc_b    = gs_step * static_cast<float>(su);
                                    s_veff[ti][lane]    = sc_b;
                                    s_veff1[ti][lane]   = gz_step * static_cast<float>(zi) + 0.5f * sc_b;
                                }
                                s_V[ti][lane] = kv_int56_unpack4_swar<kIsInt5>(lo_w, hi_w);
                            }
                        };
                        u_qs_128(ti0, k0_sc, k0_d, k0_d1, v0_hdr, v0_raw);
                        u_qs_128(ti1, k1_sc, k1_d, k1_d1, v1_hdr, v1_raw);
                    } else if constexpr (KV_DT == 9u) {
                        auto u9 = [&](uint32_t ti, uint32_t ksc_u, uint32_t kd_w, uint32_t vraw) {
                            if (lane < 2u) {
                                s_keff[ti][lane * 2u + 0u] = kv_f16_to_f32(static_cast<uint16_t>(ksc_u & 0xFFFFu)) * scale_l2;
                                s_keff[ti][lane * 2u + 1u] = kv_f16_to_f32(static_cast<uint16_t>(ksc_u >> 16u)) * scale_l2;
                            }
                            s_K[ti][lane] = kd_w;
#if defined(__HIPCC__)
                            const float v_sc = __uint_as_float(__shfl(vraw, 0, 32));
                            const uint32_t sc_w0 = __shfl(vraw, 1, 32);
                            const uint32_t sc_w1 = __shfl(vraw, 2, 32);
#else
                            const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, vraw, 0));
                            const uint32_t sc_w0 = __shfl_sync(0xFFFFFFFFu, vraw, 1);
                            const uint32_t sc_w1 = __shfl_sync(0xFFFFFFFFu, vraw, 2);
#endif
                            if (lane < 8u) {
                                const uint32_t sw = (lane < 4u) ? sc_w0 : sc_w1;
                                s_veff[ti][lane] = v_sc * kv_fp8_e4m3_pos_to_f32((sw >> ((lane & 3u) * 8u)) & 0xFFu);
                            }
                            if (lane >= 3u && lane < 19u) {
                                s_V[ti][lane - 3u] = vraw;
                            }
                        };
                        u9(ti0, k0_sc, k0_d, v0_raw);
                        u9(ti1, k1_sc, k1_d, v1_raw);
                    } else if constexpr (KV_DT == 10u) {
                        auto u10 = [&](uint32_t ti, uint32_t kd0, uint32_t kd1, uint32_t vraw) {
                            s_K[ti][lane]       = kd0;
                            s_K[ti][32u + lane] = kd1;
#if defined(__HIPCC__)
                            const float v_sc = __uint_as_float(__shfl(vraw, 0, 32));
                            const uint32_t sc_w0 = __shfl(vraw, 1, 32);
                            const uint32_t sc_w1 = __shfl(vraw, 2, 32);
#else
                            const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, vraw, 0));
                            const uint32_t sc_w0 = __shfl_sync(0xFFFFFFFFu, vraw, 1);
                            const uint32_t sc_w1 = __shfl_sync(0xFFFFFFFFu, vraw, 2);
#endif
                            if (lane < 8u) {
                                const uint32_t sw = (lane < 4u) ? sc_w0 : sc_w1;
                                s_veff[ti][lane] = v_sc * kv_fp8_e4m3_pos_to_f32((sw >> ((lane & 3u) * 8u)) & 0xFFu);
                            }
                            if (lane >= 3u && lane < 19u) {
                                s_V[ti][lane - 3u] = vraw;
                            }
                        };
                        u10(ti0, k0_d, k0_d1, v0_raw);
                        u10(ti1, k1_d, k1_d1, v1_raw);
                    } else {
                        auto u5 = [&](uint32_t ti, uint32_t kraw, uint32_t vraw) {
#if defined(__HIPCC__)
                            const float k_sc = __uint_as_float(__shfl(kraw, 0, 32)) * 0.5f * scale_l2;
                            const uint32_t ks0 = __shfl(kraw, 1, 32), ks1 = __shfl(kraw, 2, 32);
                            const float v_sc = __uint_as_float(__shfl(vraw, 0, 32));
                            const uint32_t vs0 = __shfl(vraw, 1, 32), vs1 = __shfl(vraw, 2, 32);
#else
                            const float k_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, kraw, 0)) * 0.5f * scale_l2;
                            const uint32_t ks0 = __shfl_sync(0xFFFFFFFFu, kraw, 1), ks1 = __shfl_sync(0xFFFFFFFFu, kraw, 2);
                            const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, vraw, 0));
                            const uint32_t vs0 = __shfl_sync(0xFFFFFFFFu, vraw, 1), vs1 = __shfl_sync(0xFFFFFFFFu, vraw, 2);
#endif
                            if (lane < 8u) {
                                const uint32_t ksw = (lane < 4u) ? ks0 : ks1;
                                const uint32_t vsw = (lane < 4u) ? vs0 : vs1;
                                s_keff[ti][lane] = k_sc * kv_fp8_e4m3_pos_to_f32((ksw >> ((lane & 3u) * 8u)) & 0xFFu);
                                s_veff[ti][lane] = v_sc * kv_fp8_e4m3_pos_to_f32((vsw >> ((lane & 3u) * 8u)) & 0xFFu);
                            }
                            if (lane >= 3u && lane < 19u) {
                                uint32_t ka, kb;
                                kv_e2m1x8_to_i8x8(kraw, ka, kb);
                                const uint32_t wi = lane - 3u;
                                s_K[ti][wi * 2u + 0u] = ka; s_K[ti][wi * 2u + 1u] = kb;
                                s_V[ti][wi] = vraw;
                            }
                        };
                        u5(ti0, k0_d, v0_raw);
                        u5(ti1, k1_d, v1_raw);
                    }
                } else if constexpr (kIsInt4_1P || kIsInt56 || kIsQ8Blk32V) {
                    auto u_qs_64 = [&](uint32_t ti, uint32_t ksc_u, uint32_t kd0, uint32_t vhdr, uint32_t vraw) {
                        if constexpr (kIsQ8K) {
                            if (lane == 0u) {
                                s_keff[ti][0u] = kv_f16_to_f32(static_cast<uint16_t>(ksc_u & 0xFFFFu)) * scale_l2;
                                s_keff[ti][1u] = kv_f16_to_f32(static_cast<uint16_t>(ksc_u >> 16u)) * scale_l2;
                            }
                            if (lane < 16u) s_K[ti][lane] = kd0;
                        } else {
                            s_K[ti][lane] = kd0;
                        }
                        if constexpr (kIsQ8Blk32V) {
                            if (lane == 0u) {
                                s_veff[ti][0u] = kv_f16_to_f32(static_cast<uint16_t>(vhdr & 0xFFFFu));
                                s_veff[ti][1u] = kv_f16_to_f32(static_cast<uint16_t>(vhdr >> 16u));
                            }
                            if (lane < 16u) s_V[ti][lane] = vraw;
                        } else if constexpr (kIsInt4_1P) {
                            const float g = __uint_as_float(shfl_u32(vraw, 0u));
                            const uint32_t su_w = shfl_u32(vraw, 1u);
                            const uint32_t zi_w = shfl_u32(vraw, 2u);
                            if (lane < 4u) {
                                s_veff[ti][lane]  = g * kv_fp8_e4m3_pos_to_f32((su_w >> (lane * 8u)) & 0xFFu);
                                s_veff1[ti][lane] = g * 7.0f * kv_fp8_e4m3_signed_to_f32((zi_w >> (lane * 8u)) & 0xFFu);
                            }
                            if (lane >= 3u && lane < 11u) s_V[ti][lane - 3u] = vraw;
                        } else {
                            constexpr float kInvLvl = kIsInt5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
                            const uint32_t hdr  = shfl_u32(vraw, 0u);
                            const uint32_t su_w = shfl_u32(vraw, 1u);
                            const uint32_t zi_w = shfl_u32(vraw, 2u);
                            const uint32_t lo_w = shfl_u32(vraw, 3u + ((lane >> 1u) & 7u)) >> ((lane & 1u) * 16u);
                            const uint32_t hi_w = kIsInt5
                                ? (shfl_u32(vraw, 11u + ((lane >> 3u) & 1u)) >> ((lane & 7u) * 4u))
                                : (shfl_u32(vraw, 11u + ((lane >> 2u) & 3u)) >> ((lane & 3u) * 8u));
                            if (lane < 4u) {
                                const float gs_step = kv_f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (kInvLvl * (1.0f / 255.0f));
                                const float gz_step = kv_f16_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
                                const uint32_t su   = (su_w >> (lane * 8u)) & 0xFFu;
                                const int8_t   zi   = static_cast<int8_t>((zi_w >> (lane * 8u)) & 0xFFu);
                                const float sc_b    = gs_step * static_cast<float>(su);
                                s_veff[ti][lane]    = sc_b;
                                s_veff1[ti][lane]   = gz_step * static_cast<float>(zi) + 0.5f * sc_b;
                            }
                            if (lane < 16u) {
                                s_V[ti][lane] = kv_int56_unpack4_swar<kIsInt5>(lo_w, hi_w);
                            }
                        }
                    };
                    u_qs_64(ti0, k0_sc, k0_d, v0_hdr, v0_raw);
                    u_qs_64(ti1, k1_sc, k1_d, v1_hdr, v1_raw);
                } else if constexpr (KV_DT == 10u) {
                    auto u10_64 = [&](uint32_t ti, uint32_t kd0, uint32_t vraw) {
                        s_K[ti][lane] = kd0;
#if defined(__HIPCC__)
                        const float v_sc = __uint_as_float(__shfl(vraw, 0, 32));
                        const uint32_t sc_w0 = __shfl(vraw, 1, 32);
#else
                        const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, vraw, 0));
                        const uint32_t sc_w0 = __shfl_sync(0xFFFFFFFFu, vraw, 1);
#endif
                        if (lane < 4u) s_veff[ti][lane] = v_sc * kv_fp8_e4m3_pos_to_f32((sc_w0 >> (lane * 8u)) & 0xFFu);
                        if (lane >= 2u && lane < 10u) {
                            s_V[ti][lane - 2u] = vraw;
                        }
                    };
                    u10_64(ti0, k0_d, v0_raw);
                    u10_64(ti1, k1_d, v1_raw);
                } else { // HD == 64u, kTileK == 64u: 2 parallel half-warp tokens per pass!
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const uint32_t ti = p * 16u + warp * 2u + half_id;
                        if constexpr (KV_DT == 9u) {
                            if (h_lane == 0u) {
                                s_keff[ti][0u] = kv_f16_to_f32(static_cast<uint16_t>(k64_sc[p] & 0xFFFFu)) * scale_l2;
                                s_keff[ti][1u] = kv_f16_to_f32(static_cast<uint16_t>(k64_sc[p] >> 16u)) * scale_l2;
                            }
                            s_K[ti][h_lane] = k64_d[p];
#if defined(__HIPCC__)
                            const float v_sc = __uint_as_float(__shfl(v64_raw[p], half_base, 32));
                            const uint32_t sc_w0 = __shfl(v64_raw[p], half_base + 1u, 32);
#else
                            const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, v64_raw[p], half_base));
                            const uint32_t sc_w0 = __shfl_sync(0xFFFFFFFFu, v64_raw[p], half_base + 1u);
#endif
                            if (h_lane < 4u) s_veff[ti][h_lane] = v_sc * kv_fp8_e4m3_pos_to_f32((sc_w0 >> (h_lane * 8u)) & 0xFFu);
                            if (h_lane >= 2u && h_lane < 10u) {
                                s_V[ti][h_lane - 2u] = v64_raw[p];
                            }
                        } else {
#if defined(__HIPCC__)
                            const float k_sc = __uint_as_float(__shfl(k64_d[p], half_base, 32)) * 0.5f * scale_l2;
                            const uint32_t ks0 = __shfl(k64_d[p], half_base + 1u, 32);
                            const float v_sc = __uint_as_float(__shfl(v64_raw[p], half_base, 32));
                            const uint32_t vs0 = __shfl(v64_raw[p], half_base + 1u, 32);
#else
                            const float k_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, k64_d[p], half_base)) * 0.5f * scale_l2;
                            const uint32_t ks0 = __shfl_sync(0xFFFFFFFFu, k64_d[p], half_base + 1u);
                            const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, v64_raw[p], half_base));
                            const uint32_t vs0 = __shfl_sync(0xFFFFFFFFu, v64_raw[p], half_base + 1u);
#endif
                            if (h_lane < 4u) {
                                s_keff[ti][h_lane] = k_sc * kv_fp8_e4m3_pos_to_f32((ks0 >> (h_lane * 8u)) & 0xFFu);
                                s_veff[ti][h_lane] = v_sc * kv_fp8_e4m3_pos_to_f32((vs0 >> (h_lane * 8u)) & 0xFFu);
                            }
                            if (h_lane >= 2u && h_lane < 10u) {
                                uint32_t ka, kb;
                                kv_e2m1x8_to_i8x8(k64_d[p], ka, kb);
                                const uint32_t wi = h_lane - 2u;
                                s_K[ti][wi * 2u + 0u] = ka; s_K[ti][wi * 2u + 1u] = kb;
                                s_V[ti][wi] = v64_raw[p];
                            }
                        }
                    }
                }
            };

            issue_loads(k_start);
            unpack_to_smem();
            __syncthreads();

            for (uint32_t tb = k_start; tb < t_fast_end; tb += kTileK) {
                const bool has_next = (tb + kTileK < t_fast_end);
                if (has_next) issue_loads(tb + kTileK);

                auto run_hw_head = [&](const float* qf_p, const uint32_t* qh_p, const uint32_t* ql_p, float qsc_v,
                                       float* o_p, float& m_v, float& l_v, float& z_v) {
                    for (uint32_t kt0 = kt_b; kt0 < kt_e; kt0 += 8u) {
                        auto sc_hw = [&](uint32_t kt) -> float {
                            if constexpr (kIsF16K) {
                                float d = 0.0f;
                                constexpr uint32_t kPairs = kHwEpl >> 1u;
                                auto dot_f16w = [&](uint32_t pk, uint32_t p_idx) {
#if defined(__HIPCC__)
                                    const float2 f2 = make_float2(kv_f16_to_f32(pk & 0xFFFFu), kv_f16_to_f32(pk >> 16u));
#else
                                    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&pk));
#endif
                                    d = fmaf(qf_p[p_idx * 2u + 0u], f2.x, fmaf(qf_p[p_idx * 2u + 1u], f2.y, d));
                                };
                                if constexpr (kPairs == 4u) {
                                    const uint4 k4 = *reinterpret_cast<const uint4*>(&s_K[kt][h_lane * 4u]);
                                    dot_f16w(k4.x, 0u); dot_f16w(k4.y, 1u); dot_f16w(k4.z, 2u); dot_f16w(k4.w, 3u);
                                } else if constexpr (kPairs == 8u) {
                                    const uint4 k4a = *reinterpret_cast<const uint4*>(&s_K[kt][h_lane * 8u]);
                                    const uint4 k4b = *reinterpret_cast<const uint4*>(&s_K[kt][h_lane * 8u + 4u]);
                                    dot_f16w(k4a.x, 0u); dot_f16w(k4a.y, 1u); dot_f16w(k4a.z, 2u); dot_f16w(k4a.w, 3u);
                                    dot_f16w(k4b.x, 4u); dot_f16w(k4b.y, 5u); dot_f16w(k4b.z, 6u); dot_f16w(k4b.w, 7u);
                                } else {
                                    const uint2 k2 = *reinterpret_cast<const uint2*>(&s_K[kt][h_lane * 2u]);
                                    dot_f16w(k2.x, 0u); dot_f16w(k2.y, 1u);
                                }
                                d += attn_gqa_shfl_xor32(d, 1);
                                d += attn_gqa_shfl_xor32(d, 2);
                                d += attn_gqa_shfl_xor32(d, 4);
                                d += attn_gqa_shfl_xor32(d, 8);
                                return d;
                            } else {
                                int32_t di = 0, dl = 0;
                                if constexpr (kHwWords == 2u) {
                                    const uint2 k2 = *reinterpret_cast<const uint2*>(&s_K[kt][h_lane * 2u]);
                                    di = kv_dot4_ss(qh_p[0], k2.x, di); dl = kv_dot4_ss(ql_p[0], k2.x, dl);
                                    di = kv_dot4_ss(qh_p[1], k2.y, di); dl = kv_dot4_ss(ql_p[1], k2.y, dl);
                                } else if constexpr (kHwWords == 4u) {
                                    const uint4 k4 = *reinterpret_cast<const uint4*>(&s_K[kt][h_lane * 4u]);
                                    di = kv_dot4_ss(qh_p[0], k4.x, di); dl = kv_dot4_ss(ql_p[0], k4.x, dl);
                                    di = kv_dot4_ss(qh_p[1], k4.y, di); dl = kv_dot4_ss(ql_p[1], k4.y, dl);
                                    di = kv_dot4_ss(qh_p[2], k4.z, di); dl = kv_dot4_ss(ql_p[2], k4.z, dl);
                                    di = kv_dot4_ss(qh_p[3], k4.w, di); dl = kv_dot4_ss(ql_p[3], k4.w, dl);
                                } else {
                                    const uint32_t kw = s_K[kt][h_lane];
                                    di = kv_dot4_ss(qh_p[0], kw, di); dl = kv_dot4_ss(ql_p[0], kw, dl);
                                }
                                float d = fmaf(static_cast<float>(dl), (1.0f / 128.0f), static_cast<float>(di)) * qsc_v;
                                if constexpr (HD == 256u) {
                                    if constexpr (KV_DT == 5u) d *= s_keff[kt][hw_b16];
                                    d += attn_gqa_shfl_xor32(d, 1);
                                    if constexpr (kIsQ8K) d *= s_keff[kt][hw_b32];
                                    d += attn_gqa_shfl_xor32(d, 2);
                                    d += attn_gqa_shfl_xor32(d, 4);
                                    d += attn_gqa_shfl_xor32(d, 8);
                                } else if constexpr (HD == 128u) {
                                    if constexpr (KV_DT == 5u) d *= s_keff[kt][hw_b16];
                                    d += attn_gqa_shfl_xor32(d, 1);
                                    d += attn_gqa_shfl_xor32(d, 2);
                                    if constexpr (kIsQ8K) d *= s_keff[kt][hw_b32];
                                    d += attn_gqa_shfl_xor32(d, 4);
                                    d += attn_gqa_shfl_xor32(d, 8);
                                } else {
                                    d += attn_gqa_shfl_xor32(d, 1);
                                    d += attn_gqa_shfl_xor32(d, 2);
                                    if constexpr (KV_DT == 5u) d *= s_keff[kt][hw_b16];
                                    d += attn_gqa_shfl_xor32(d, 4);
                                    if constexpr (kIsQ8K) d *= s_keff[kt][hw_b32];
                                    d += attn_gqa_shfl_xor32(d, 8);
                                }
                                return d;
                            }
                        };
                        const uint32_t k0 = kt0 + half_id;
                        const float s0 = sc_hw(k0 + 0u);
                        const float s1 = sc_hw(k0 + 2u);
                        const float s2 = sc_hw(k0 + 4u);
                        const float s3 = sc_hw(k0 + 6u);

                        const float rmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                        const float mn   = fmaxf(m_v, rmax);
                        if (mn > m_v) {
                            const float a0 = exp2f(m_v - mn);
                            l_v *= a0;
                            if constexpr (kIsInt4_1P || kIsInt56) z_v *= a0;
                            #pragma unroll
                            for (uint32_t e = 0u; e < kHwEpl; ++e) o_p[e] *= a0;
                            m_v = mn;
                        }
                        const float p0 = exp2f(s0 - m_v);
                        const float p1 = exp2f(s1 - m_v);
                        const float p2 = exp2f(s2 - m_v);
                        const float p3 = exp2f(s3 - m_v);
                        l_v += (p0 + p1 + p2 + p3);

                        auto v_hw = [&](uint32_t kt, float pw) {
                            if constexpr (kIsInt56 || kIsQ8Blk32V) {
                                const float c0 = pw * s_veff[kt][kIsQ8Blk32V ? hw_b32 : hw_b16];
                                if constexpr (kIsInt56) z_v = fmaf(pw, s_veff1[kt][hw_b16], z_v);
                                if constexpr (kHwEpl == 4u) {
                                    kv_i8x4_fma(s_V[kt][h_lane], c0, o_p[0], o_p[1], o_p[2], o_p[3]);
                                } else if constexpr (kHwEpl == 8u) {
                                    const uint2 v2 = *reinterpret_cast<const uint2*>(&s_V[kt][h_lane * 2u]);
                                    kv_i8x4_fma(v2.x, c0, o_p[0], o_p[1], o_p[2], o_p[3]);
                                    kv_i8x4_fma(v2.y, c0, o_p[4], o_p[5], o_p[6], o_p[7]);
                                } else {
                                    const uint4 v4 = *reinterpret_cast<const uint4*>(&s_V[kt][h_lane * 4u]);
                                    kv_i8x4_fma(v4.x, c0, o_p[0],  o_p[1],  o_p[2],  o_p[3]);
                                    kv_i8x4_fma(v4.y, c0, o_p[4],  o_p[5],  o_p[6],  o_p[7]);
                                    kv_i8x4_fma(v4.z, c0, o_p[8],  o_p[9],  o_p[10], o_p[11]);
                                    kv_i8x4_fma(v4.w, c0, o_p[12], o_p[13], o_p[14], o_p[15]);
                                }
                            } else if constexpr (kIsInt4_1P) {
                                const float c0 = pw * s_veff[kt][hw_b16];
                                z_v = fmaf(pw, s_veff1[kt][hw_b16], z_v);
                                if constexpr (kHwEpl == 4u) {
                                    const uint32_t vw = s_V[kt][h_lane >> 1u];
                                    kv_i8x4_fma(kv_int4_sm4_to_i8x4((h_lane & 1u) ? (vw >> 16u) : vw), c0, o_p[0], o_p[1], o_p[2], o_p[3]);
                                } else if constexpr (kHwEpl == 8u) {
                                    const uint32_t vw = s_V[kt][h_lane];
                                    kv_i8x4_fma(kv_int4_sm4_to_i8x4(vw), c0, o_p[0], o_p[1], o_p[2], o_p[3]);
                                    kv_i8x4_fma(kv_int4_sm4_to_i8x4(vw >> 16u), c0, o_p[4], o_p[5], o_p[6], o_p[7]);
                                } else {
                                    const uint2 v2 = *reinterpret_cast<const uint2*>(&s_V[kt][h_lane * 2u]);
                                    kv_i8x4_fma(kv_int4_sm4_to_i8x4(v2.x), c0, o_p[0], o_p[1], o_p[2], o_p[3]);
                                    kv_i8x4_fma(kv_int4_sm4_to_i8x4(v2.x >> 16u), c0, o_p[4], o_p[5], o_p[6], o_p[7]);
                                    kv_i8x4_fma(kv_int4_sm4_to_i8x4(v2.y), c0, o_p[8], o_p[9], o_p[10], o_p[11]);
                                    kv_i8x4_fma(kv_int4_sm4_to_i8x4(v2.y >> 16u), c0, o_p[12], o_p[13], o_p[14], o_p[15]);
                                }
                            } else {
                                const float c0 = pw * s_veff[kt][hw_b16];
                                if constexpr (kHwEpl == 4u) {
                                    const uint32_t vw = s_V[kt][h_lane >> 1u];
                                    kv_e2m1x4_fma((h_lane & 1u) ? (vw >> 16u) : vw, c0, o_p[0], o_p[1], o_p[2], o_p[3]);
                                } else if constexpr (kHwEpl == 8u) {
                                    const uint32_t vw = s_V[kt][h_lane];
                                    kv_e2m1x4_fma(vw, c0, o_p[0], o_p[1], o_p[2], o_p[3]);
                                    kv_e2m1x4_fma(vw >> 16u, c0, o_p[4], o_p[5], o_p[6], o_p[7]);
                                } else {
                                    const uint2 v2 = *reinterpret_cast<const uint2*>(&s_V[kt][h_lane * 2u]);
                                    kv_e2m1x4_fma(v2.x, c0, o_p[0], o_p[1], o_p[2], o_p[3]);
                                    kv_e2m1x4_fma(v2.x >> 16u, c0, o_p[4], o_p[5], o_p[6], o_p[7]);
                                    kv_e2m1x4_fma(v2.y, c0, o_p[8], o_p[9], o_p[10], o_p[11]);
                                    kv_e2m1x4_fma(v2.y >> 16u, c0, o_p[12], o_p[13], o_p[14], o_p[15]);
                                }
                            }
                        };
                        v_hw(k0 + 0u, p0);
                        v_hw(k0 + 2u, p1);
                        v_hw(k0 + 4u, p2);
                        v_hw(k0 + 6u, p3);
                    }
                };
                if (has_h0) run_hw_head(hw_qf, hw_qh, hw_ql, hw_qsc, hw_o, hw_m, hw_l, hw_z);
                if constexpr (GQA_GT8) {
                    if (has_h1) run_hw_head(hw_qf1, hw_qh1, hw_ql1, hw_qsc1, hw_o1, hw_m1, hw_l1, hw_z1);
                }
                __syncthreads();
                if (has_next) {
                    unpack_to_smem();
                    __syncthreads();
                }
            }

            if constexpr (kIsInt4_1P || kIsInt56) {
                if (has_h0) {
                    #pragma unroll
                    for (uint32_t e = 0u; e < kHwEpl; ++e) hw_o[e] += hw_z;
                }
                if constexpr (GQA_GT8) {
                    if (has_h1) {
                        #pragma unroll
                        for (uint32_t e = 0u; e < kHwEpl; ++e) hw_o1[e] += hw_z1;
                    }
                }
            }

            // Merge even half-warp (lanes 0..15) and odd half-warp (lanes 16..31) via 1 warp shuffle!
            auto merge_hw_head = [&](float* ho, float hm, float hl, float* dst_o, float& dst_m, float& dst_l) {
                const float m_oth = attn_gqa_shfl_xor32(hm, 16);
                const float l_oth = attn_gqa_shfl_xor32(hl, 16);
                const float m_c   = fmaxf(hm, m_oth);
                const float w_s   = (hl > 0.0f) ? exp2f(hm - m_c) : 0.0f;
                const float w_o   = (l_oth > 0.0f) ? exp2f(m_oth - m_c) : 0.0f;
                dst_m = m_c;
                dst_l = hl * w_s + l_oth * w_o;
                #pragma unroll
                for (uint32_t e = 0u; e < kHwEpl; ++e) {
                    const float oe = attn_gqa_shfl_xor32(ho[e], 16);
                    ho[e] = ho[e] * w_s + oe * w_o;
                }
                const uint32_t src_l = lane >> 1u;
                const bool hi_part = (lane & 1u) != 0u;
                #pragma unroll
                for (uint32_t e = 0u; e < kEpl; ++e) {
#if defined(__HIPCC__)
                    const float v_lo = __shfl(ho[e], src_l, 32);
                    const float v_hi = __shfl(ho[e + kEpl], src_l, 32);
#else
                    const float v_lo = __shfl_sync(0xFFFFFFFFu, ho[e], src_l);
                    const float v_hi = __shfl_sync(0xFFFFFFFFu, ho[e + kEpl], src_l);
#endif
                    dst_o[e] = hi_part ? v_hi : v_lo;
                }
            };
            if (has_h0) merge_hw_head(hw_o, hw_m, hw_l, o0, m0, l0);
            if constexpr (GQA_GT8) {
                if (has_h1) merge_hw_head(hw_o1, hw_m1, hw_l1, o1, m1, l1);
            }
            t0_cur = t_fast_end;
        }
    }

    for (uint32_t t0 = t0_cur; t0 < k_end; t0 += kTileK) {
        const uint32_t tile_n = min(kTileK, k_end - t0);
        // Zero-stall single-transaction coalesced fast paths for Q8_NVFP4 (KV_DT==9) and NVFP4 (KV_DT==5) at HD=128:
        // Issue ALL global loads for BOTH tokens (ti0=warp, ti1=warp+8) back-to-back BEFORE any __shfl_sync or unpack!
        if constexpr ((KV_DT == 9u || KV_DT == 5u) && HD == 128u && kTileK == 16u) {
            const uint32_t ti0 = warp;
            const uint32_t ti1 = warp + 8u;
            const bool v0_ok = (ti0 < tile_n);
            const bool v1_ok = (ti1 < tile_n);
            const std::size_t idx0 = static_cast<std::size_t>(t0 + ti0) * n_kv_heads + kv_h;
            const std::size_t idx1 = static_cast<std::size_t>(t0 + ti1) * n_kv_heads + kv_h;
            if constexpr (KV_DT == 9u) {
                // K = 34 words (136 B, FP16/32), V = 19 words (76 B): single coalesced load per vector, 2 tokens in flight!
                uint32_t k0_sc = 0u, k0_d = 0u, v0_raw = 0u;
                uint32_t k1_sc = 0u, k1_d = 0u, v1_raw = 0u;
                if (v0_ok) {
                    const std::size_t bk0 = idx0 * 34u;
                    const std::size_t bv0 = idx0 * 19u;
                    if (lane < 2u) k0_sc = K[bk0 + lane];
                    k0_d = K[bk0 + 2u + lane];
                    if (lane < 19u) v0_raw = V[bv0 + lane];
                }
                if (v1_ok) {
                    const std::size_t bk1 = idx1 * 34u;
                    const std::size_t bv1 = idx1 * 19u;
                    if (lane < 2u) k1_sc = K[bk1 + lane];
                    k1_d = K[bk1 + 2u + lane];
                    if (lane < 19u) v1_raw = V[bv1 + lane];
                }
                auto finish_q8nv4 = [&](uint32_t ti, uint32_t ksc_u, uint32_t kd_w, uint32_t vraw) {
                    if (lane < 2u) {
                        s_keff[ti][lane * 2u + 0u] = kv_f16_to_f32(static_cast<uint16_t>(ksc_u & 0xFFFFu));
                        s_keff[ti][lane * 2u + 1u] = kv_f16_to_f32(static_cast<uint16_t>(ksc_u >> 16u));
                    }
                    s_K[ti][lane] = kd_w;
#if defined(__HIPCC__)
                    const float v_sc = __uint_as_float(__shfl(vraw, 0, 32));
                    const uint32_t sc_w0 = __shfl(vraw, 1, 32);
                    const uint32_t sc_w1 = __shfl(vraw, 2, 32);
#else
                    const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, vraw, 0));
                    const uint32_t sc_w0 = __shfl_sync(0xFFFFFFFFu, vraw, 1);
                    const uint32_t sc_w1 = __shfl_sync(0xFFFFFFFFu, vraw, 2);
#endif
                    if (lane < 8u) {
                        const uint32_t sw = (lane < 4u) ? sc_w0 : sc_w1;
                        const uint32_t fp8 = (sw >> ((lane & 3u) * 8u)) & 0xFFu;
                        s_veff[ti][lane] = v_sc * kv_fp8_e4m3_pos_to_f32(fp8);
                    }
                    if (lane >= 3u && lane < 19u) {
                        s_V[ti][lane - 3u] = vraw;
                    }
                };
                if (v0_ok) finish_q8nv4(ti0, k0_sc, k0_d, v0_raw);
                if (v1_ok) finish_q8nv4(ti1, k1_sc, k1_d, v1_raw);
            } else {
                // NVFP4 (KV_DT == 5u): K = 19 words (76 B), V = 19 words (76 B): 4 coalesced loads in flight!
                uint32_t k0_raw = 0u, v0_raw = 0u, k1_raw = 0u, v1_raw = 0u;
                if (v0_ok && lane < 19u) {
                    const std::size_t b0 = idx0 * 19u;
                    k0_raw = K[b0 + lane];
                    v0_raw = V[b0 + lane];
                }
                if (v1_ok && lane < 19u) {
                    const std::size_t b1 = idx1 * 19u;
                    k1_raw = K[b1 + lane];
                    v1_raw = V[b1 + lane];
                }
                auto finish_nv4 = [&](uint32_t ti, uint32_t kraw, uint32_t vraw) {
#if defined(__HIPCC__)
                    const float k_sc = __uint_as_float(__shfl(kraw, 0, 32)) * 0.5f;
                    const uint32_t ks0 = __shfl(kraw, 1, 32), ks1 = __shfl(kraw, 2, 32);
                    const float v_sc = __uint_as_float(__shfl(vraw, 0, 32));
                    const uint32_t vs0 = __shfl(vraw, 1, 32), vs1 = __shfl(vraw, 2, 32);
#else
                    const float k_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, kraw, 0)) * 0.5f;
                    const uint32_t ks0 = __shfl_sync(0xFFFFFFFFu, kraw, 1), ks1 = __shfl_sync(0xFFFFFFFFu, kraw, 2);
                    const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, vraw, 0));
                    const uint32_t vs0 = __shfl_sync(0xFFFFFFFFu, vraw, 1), vs1 = __shfl_sync(0xFFFFFFFFu, vraw, 2);
#endif
                    if (lane < 8u) {
                        const uint32_t ksw = (lane < 4u) ? ks0 : ks1;
                        const uint32_t vsw = (lane < 4u) ? vs0 : vs1;
                        s_keff[ti][lane] = k_sc * kv_fp8_e4m3_pos_to_f32((ksw >> ((lane & 3u) * 8u)) & 0xFFu);
                        s_veff[ti][lane] = v_sc * kv_fp8_e4m3_pos_to_f32((vsw >> ((lane & 3u) * 8u)) & 0xFFu);
                    }
                    if (lane >= 3u && lane < 19u) {
                        uint32_t ka, kb;
                        kv_e2m1x8_to_i8x8(kraw, ka, kb);
                        const uint32_t wi = lane - 3u;
                        s_K[ti][wi * 2u + 0u] = ka; s_K[ti][wi * 2u + 1u] = kb;
                        s_V[ti][wi] = vraw;
                    }
                };
                if (v0_ok) finish_nv4(ti0, k0_raw, v0_raw);
                if (v1_ok) finish_nv4(ti1, k1_raw, v1_raw);
            }
        } else for (uint32_t ti = warp; ti < tile_n; ti += 8u) {
            const std::size_t kv_idx = static_cast<std::size_t>(t0 + ti) * n_kv_heads + kv_h;
            const std::size_t kv_base_k = kv_idx * h_words_k;
            const std::size_t kv_base_v = kv_idx * h_words_v;
            const std::size_t kv_base_w = kv_base_k;
            if constexpr (KV_DT == 9u || KV_DT == 10u || kIsInt4V || kIsInt56 || kIsQ8Blk32V) {
                if constexpr (kIsQ8K) {
                    constexpr uint32_t kNBlk32 = (HD + 31u) >> 5u;
                    constexpr uint32_t kKScW   = ((kNBlk32 * 2u) + 3u) >> 2u;
                    if (lane < kKScW) {
                        const uint32_t kw_sc = K[kv_base_k + lane];
                        const uint32_t b0 = lane << 1u;
                        if (b0 < kNBlk32) s_keff[ti][b0] = kv_f16_to_f32(static_cast<uint16_t>(kw_sc & 0xFFFFu));
                        if (b0 + 1u < kNBlk32) s_keff[ti][b0 + 1u] = kv_f16_to_f32(static_cast<uint16_t>(kw_sc >> 16u));
                    }
                    const uint32_t* kp = K + kv_base_k + kKScW;
                    if constexpr (kEpl >= 4u) {
                        #pragma unroll
                        for (uint32_t g = 0u; g < kQWords; ++g) s_K[ti][lane * kQWords + g] = kp[lane * kQWords + g];
                    } else {
                        s_K[ti][lane] = (kp[lane >> 1u] >> ((lane & 1u) * 16u)) & 0x0000FFFFu;
                    }
                } else {
                    const uint32_t* kp = K + kv_base_k;
                    #pragma unroll
                    for (uint32_t w = lane; w < (HD >> 1u); w += 32u) {
                        s_K[ti][w] = kp[w];
                    }
                }
                // Issue V scale & payload loads BEFORE __shfl_sync to hide memory latency!
                constexpr uint32_t kScW16 = (((HD + 15u) >> 4u) + 3u) >> 2u;
                if constexpr (kIsQ8Blk32V) {
                    constexpr uint32_t kNBlk32 = (HD + 31u) >> 5u;
                    constexpr uint32_t kVScW   = ((kNBlk32 * 2u) + 3u) >> 2u;
                    if (lane < kVScW) {
                        const uint32_t vw_sc = V[kv_base_v + lane];
                        const uint32_t b0 = lane << 1u;
                        if (b0 < kNBlk32) s_veff[ti][b0] = kv_f16_to_f32(static_cast<uint16_t>(vw_sc & 0xFFFFu));
                        if (b0 + 1u < kNBlk32) s_veff[ti][b0 + 1u] = kv_f16_to_f32(static_cast<uint16_t>(vw_sc >> 16u));
                    }
                    const uint32_t* vp = V + kv_base_v + kVScW;
                    if constexpr (kEpl >= 4u) {
                        #pragma unroll
                        for (uint32_t g = 0u; g < kQWords; ++g) s_V[ti][lane * kQWords + g] = vp[lane * kQWords + g];
                    } else {
                        s_V[ti][lane] = (vp[lane >> 1u] >> ((lane & 1u) * 16u)) & 0x0000FFFFu;
                    }
                } else if constexpr (kIsInt56) {
                    constexpr uint32_t kLoW = HD >> 3u;
                    constexpr int32_t kHalf = kIsInt5 ? 16 : 32;
                    constexpr float kInvLvl = kIsInt5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
                    const uint32_t v_hdr_u = (lane == 0u) ? V[kv_base_v] : 0u;
                    const uint32_t v_su_w  = (lane < kBlks) ? V[kv_base_v + 1u + (lane >> 2u)] : 0u;
                    const uint32_t v_zi_w  = (lane < kBlks) ? V[kv_base_v + 1u + kScW16 + (lane >> 2u)] : 0u;
                    const uint32_t* vlo_p  = V + kv_base_v + 1u + 2u * kScW16;
                    const uint32_t* vhi_p  = vlo_p + kLoW;
                    constexpr uint32_t kCols = (kEpl == 2u) ? 2u : 4u;
                    #pragma unroll
                    for (uint32_t g = 0u; g < kQWords; ++g) {
                        const uint32_t d0 = lane * kEpl + g * 4u;
                        const uint32_t lo_w = vlo_p[d0 >> 3u] >> ((d0 & 7u) * 4u);
                        const uint32_t hi_w = kIsInt5
                            ? (vhi_p[d0 >> 5u] >> (d0 & 31u))
                            : (vhi_p[d0 >> 4u] >> ((d0 & 15u) * 2u));
                        uint32_t pk = 0u;
                        #pragma unroll
                        for (uint32_t c = 0u; c < kCols; ++c) {
                            const uint32_t lo4 = (lo_w >> (c * 4u)) & 0x0Fu;
                            const uint32_t hi  = kIsInt5 ? ((hi_w >> c) & 0x01u) : ((hi_w >> (c * 2u)) & 0x03u);
                            const int32_t qi   = static_cast<int32_t>(lo4 | (hi << 4u)) - kHalf;
                            pk |= (static_cast<uint32_t>(qi) & 0xFFu) << (c * 8u);
                        }
                        s_V[ti][lane * kQWords + g] = pk;
                    }
#if defined(__HIPCC__)
                    const uint32_t hdr = static_cast<uint32_t>(__shfl(static_cast<int>(v_hdr_u), 0, 32));
#else
                    const uint32_t hdr = __shfl_sync(0xFFFFFFFFu, v_hdr_u, 0);
#endif
                    if (lane < kBlks) {
                        const float gs_step = kv_f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (kInvLvl * (1.0f / 255.0f));
                        const float gz_step = kv_f16_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
                        const uint32_t su   = (v_su_w >> ((lane & 3u) * 8u)) & 0xFFu;
                        const int8_t   zi   = static_cast<int8_t>((v_zi_w >> ((lane & 3u) * 8u)) & 0xFFu);
                        const float sc_b    = gs_step * static_cast<float>(su);
                        s_veff[ti][lane]    = sc_b;
                        s_veff1[ti][lane]   = gz_step * static_cast<float>(zi) + 0.5f * sc_b;
                    }
                } else {
                const uint32_t v_hdr_u = (lane == 0u) ? V[kv_base_v] : 0u;
                const uint32_t v_fp8_w = (lane < kBlks) ? V[kv_base_v + 1u + (lane >> 2u)] : 0u;
                if constexpr (kIsInt4V) {
                    const uint32_t v_s1_w = ((kIsInt4_J2P || kIsInt4_1P) && lane < kBlks)
                        ? V[kv_base_v + 1u + kScW16 + (lane >> 2u)] : 0u;
                    constexpr uint32_t kDatW = HD >> 3u;
                    const uint32_t* vp0 = V + kv_base_v + 1u + ((kIsInt4_J2P || kIsInt4_1P) ? (2u * kScW16) : kScW16);
                    const uint32_t* vp1 = vp0 + kDatW;
                    #pragma unroll
                    for (uint32_t w = lane; w < kDatW; w += 32u) {
                        s_V[ti][w] = vp0[w];
                        if constexpr (!kIsInt4_1P) s_V[ti][kDatW + w] = vp1[w];
                    }
#if defined(__HIPCC__)
                    const float v_sc = __uint_as_float(__shfl(v_hdr_u, 0, 32));
#else
                    const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, v_hdr_u, 0));
#endif
                    if (lane < kBlks) {
                        const uint32_t s0_b = (v_fp8_w >> ((lane & 3u) * 8u)) & 0xFFu;
                        if constexpr (kIsInt4_1P) {
                            const uint32_t z_b = (v_s1_w >> ((lane & 3u) * 8u)) & 0xFFu;
                            s_veff[ti][lane]  = v_sc * kv_fp8_e4m3_pos_to_f32(s0_b);
                            s_veff1[ti][lane] = v_sc * 7.0f * kv_fp8_e4m3_signed_to_f32(z_b);
                        } else if constexpr (kIsInt4_2P) {
                            s_veff[ti][lane] = v_sc * kv_fp8_e4m3_pos_to_f32(s0_b) * (1.0f / 15.0f);
                        } else {
                            const uint32_t s1_b = (v_s1_w >> ((lane & 3u) * 8u)) & 0xFFu;
                            s_veff[ti][lane]  = v_sc * kv_fp8_e4m3_pos_to_f32(s0_b);
                            s_veff1[ti][lane] = v_sc * kv_fp8_e4m3_pos_to_f32(s1_b) * 0.0625f;
                        }
                    }
                } else {
                    const uint32_t* vp = V + kv_base_v + 1u + kScW16;
                    if constexpr (kEpl == 16u) {
                        s_V[ti][lane * 2u + 0u] = vp[lane * 2u + 0u];
                        s_V[ti][lane * 2u + 1u] = vp[lane * 2u + 1u];
                    } else if constexpr (kEpl == 8u) {
                        s_V[ti][lane] = vp[lane];
                    } else if constexpr (kEpl == 4u) {
                        if (lane < 16u) s_V[ti][lane] = vp[lane];
                    } else {
                        if (lane < 8u) s_V[ti][lane] = vp[lane];
                    }
#if defined(__HIPCC__)
                    const float v_sc = __uint_as_float(__shfl(v_hdr_u, 0, 32));
#else
                    const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, v_hdr_u, 0));
#endif
                    if (lane < kBlks) {
                        const uint32_t v_fp8 = (v_fp8_w >> ((lane & 3u) * 8u)) & 0xFFu;
                        s_veff[ti][lane] = v_sc * kv_fp8_e4m3_pos_to_f32(v_fp8);
                    }
                }
                }
            } else if constexpr (KV_DT == 2u) {
                if (lane == 0u) {
                    s_ksc[ti] = __uint_as_float(K[kv_base_w]);
                    s_vsc[ti] = __uint_as_float(V[kv_base_w]);
                }
                const uint32_t* kp = K + kv_base_w + 1u;
                const uint32_t* vp = V + kv_base_w + 1u;
                for (uint32_t w = lane; w < kWordsK; w += 32u) {
                    s_K[ti][w] = kp[w];
                    s_V[ti][w] = vp[w];
                }
            } else if constexpr (KV_DT == 5u || KV_DT == 8u) {
                const uint32_t dat_off = (KV_DT == 5u) ? (1u + kScW) : kScW;
                const uint32_t* kp = K + kv_base_w + dat_off;
                const uint32_t* vp = V + kv_base_w + dat_off;
                uint32_t k_hdr_u = 0u, v_hdr_u = 0u, k_sc_w = 0u, v_sc_w = 0u;
                if constexpr (KV_DT == 5u) {
                    if (lane == 0u) { k_hdr_u = K[kv_base_w]; v_hdr_u = V[kv_base_w]; }
                    if (lane < kBlks) { k_sc_w = K[kv_base_w + 1u + (lane >> 2u)]; v_sc_w = V[kv_base_w + 1u + (lane >> 2u)]; }
                } else {
                    if (lane < kBlks) { k_sc_w = K[kv_base_w + (lane >> 2u)]; v_sc_w = V[kv_base_w + (lane >> 2u)]; }
                }
                auto unpack_fp4_store = [&](const uint32_t* src, uint32_t* dst) {
                    if constexpr (kEpl == 16u) {
                        uint32_t a, b, c, d;
                        kv_e2m1x8_to_i8x8(src[lane * 2u + 0u], a, b);
                        kv_e2m1x8_to_i8x8(src[lane * 2u + 1u], c, d);
                        dst[lane * 4u + 0u] = a; dst[lane * 4u + 1u] = b;
                        dst[lane * 4u + 2u] = c; dst[lane * 4u + 3u] = d;
                    } else if constexpr (kEpl == 8u) {
                        uint32_t a, b;
                        kv_e2m1x8_to_i8x8(src[lane], a, b);
                        dst[lane * 2u + 0u] = a; dst[lane * 2u + 1u] = b;
                    } else if constexpr (kEpl == 4u) {
                        if (lane < 16u) {
                            uint32_t a, b;
                            kv_e2m1x8_to_i8x8(src[lane], a, b);
                            dst[lane * 2u + 0u] = a;
                            dst[lane * 2u + 1u] = b;
                        }
                    } else {
                        if (lane < 8u) {
                            uint32_t a, b;
                            kv_e2m1x8_to_i8x8(src[lane], a, b);
                            dst[lane * 4u + 0u] = a & 0x0000FFFFu;
                            dst[lane * 4u + 1u] = (a >> 16u) & 0x0000FFFFu;
                            dst[lane * 4u + 2u] = b & 0x0000FFFFu;
                            dst[lane * 4u + 3u] = (b >> 16u) & 0x0000FFFFu;
                        }
                    }
                };
                unpack_fp4_store(kp, s_K[ti]);
                if constexpr (kEpl == 16u) {
                    s_V[ti][lane * 2u + 0u] = vp[lane * 2u + 0u];
                    s_V[ti][lane * 2u + 1u] = vp[lane * 2u + 1u];
                } else if constexpr (kEpl == 8u) {
                    s_V[ti][lane] = vp[lane];
                } else if constexpr (kEpl == 4u) {
                    if (lane < 16u) s_V[ti][lane] = vp[lane];
                } else {
                    if (lane < 8u) s_V[ti][lane] = vp[lane];
                }
                if constexpr (KV_DT == 5u) {
#if defined(__HIPCC__)
                    const float k_sc = __uint_as_float(__shfl(k_hdr_u, 0, 32)) * 0.5f;
                    const float v_sc = __uint_as_float(__shfl(v_hdr_u, 0, 32));
#else
                    const float k_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, k_hdr_u, 0)) * 0.5f;
                    const float v_sc = __uint_as_float(__shfl_sync(0xFFFFFFFFu, v_hdr_u, 0));
#endif
                    if (lane < kBlks) {
                        s_keff[ti][lane] = k_sc * kv_fp8_e4m3_pos_to_f32((k_sc_w >> ((lane & 3u) * 8u)) & 0xFFu);
                        s_veff[ti][lane] = v_sc * kv_fp8_e4m3_pos_to_f32((v_sc_w >> ((lane & 3u) * 8u)) & 0xFFu);
                    }
                } else {
                    if (lane < kBlks) {
                        s_keff[ti][lane] = kv_ue8m0_to_f32((k_sc_w >> ((lane & 3u) * 8u)) & 0xFFu) * 0.5f;
                        s_veff[ti][lane] = kv_ue8m0_to_f32((v_sc_w >> ((lane & 3u) * 8u)) & 0xFFu);
                    }
                }
            } else if constexpr (KV_DT == 6u || KV_DT == 7u) {
                float k_base = 1.0f, v_base = 1.0f;
                if constexpr (KV_DT == 6u) {
                    if (lane == 0u) {
                        k_base = __uint_as_float(K[kv_base_w]);
                        v_base = __uint_as_float(V[kv_base_w]);
                    }
#if defined(__HIPCC__)
                    k_base = __shfl(k_base, 0, 32);
                    v_base = __shfl(v_base, 0, 32);
#else
                    k_base = __shfl_sync(0xFFFFFFFFu, k_base, 0);
                    v_base = __shfl_sync(0xFFFFFFFFu, v_base, 0);
#endif
                } else {
                    const uint32_t k_ue = (K[kv_base_w + (blk32 >> 2u)] >> ((blk32 & 3u) * 8u)) & 0xFFu;
                    const uint32_t v_ue = (V[kv_base_w + (blk32 >> 2u)] >> ((blk32 & 3u) * 8u)) & 0xFFu;
                    k_base = kv_ue8m0_to_f32(k_ue);
                    v_base = kv_ue8m0_to_f32(v_ue);
                }
                const uint32_t dat_off = (KV_DT == 6u) ? 1u : kScW;
                const uint32_t* kp = K + kv_base_w + dat_off;
                const uint32_t* vp = V + kv_base_w + dat_off;
                auto unpack_fp8_store = [&](const uint32_t* src, uint32_t* dst, float bsc, float* eff_dst) {
                    uint32_t emax = 1u;
                    if constexpr (kEpl >= 4u) {
                        uint32_t raw[kQWords];
                        #pragma unroll
                        for (uint32_t g = 0u; g < kQWords; ++g) {
                            raw[g] = src[lane * kQWords + g];
                            emax = max(emax, kv_fp8x4_max_exp(raw[g]));
                        }
                        #pragma unroll
                        for (uint32_t g = 0u; g < kQWords; ++g) {
                            dst[lane * kQWords + g] = kv_fp8x4_to_i8x4(raw[g], emax);
                        }
                    } else {
                        const uint32_t pk = (src[lane >> 1u] >> ((lane & 1u) * 16u)) & 0x0000FFFFu;
                        emax = max(1u, kv_fp8x4_max_exp(pk));
                        dst[lane] = kv_fp8x4_to_i8x4(pk, emax) & 0x0000FFFFu;
                    }
                    eff_dst[lane] = bsc * kv_exp_eff_to_scale(emax);
                };
                unpack_fp8_store(kp, s_K[ti], k_base, s_keff[ti]);
                unpack_fp8_store(vp, s_V[ti], v_base, s_veff[ti]);
            } else {
                const uint32_t* kp = K + kv_base_w;
                const uint32_t* vp = V + kv_base_w;
                for (uint32_t w = lane; w < kWordsK; w += 32u) {
                    s_K[ti][w] = kp[w];
                    s_V[ti][w] = vp[w];
                }
            }
        }
        __syncthreads();

        const uint32_t kt_beg = split2 ? (w_half * (kTileK >> 1u)) : 0u;
        const uint32_t kt_end = split2 ? min(tile_n, kt_beg + (kTileK >> 1u)) : tile_n;
        if (has_h0 && kt_beg < kt_end) {
          if constexpr (kIsFpMicro) {
            // Zero-spill register-only direct packed attention (PR #147 Section 5 + ScaleShift X01):
            // - Phase 1: direct dp4a/sudot4 Q@K with deferred per-head K scale (X01)
            // - Phase 2: exact integer n=2*E2M1 (or signed int8) x scaled prob coefficient (P_t * g_t * s_{t,b}/2)
            //            with ZERO expanded float K/V vectors, ZERO pack_w4/transpose overhead, ZERO prob quant error,
            //            and 4-token unrolled scalar registers (cuts register pressure from 120 -> ~50, 3x occupancy!)
            for (uint32_t kt0 = kt_beg; kt0 < kt_end; kt0 += 4u) {
                const uint32_t gn = min(4u, kt_end - kt0);
                float sc0_0 = -3.402823466e+38f, sc0_1 = -3.402823466e+38f, sc0_2 = -3.402823466e+38f, sc0_3 = -3.402823466e+38f;
                float sc1_0 = -3.402823466e+38f, sc1_1 = -3.402823466e+38f, sc1_2 = -3.402823466e+38f, sc1_3 = -3.402823466e+38f;

                auto score_one = [&](uint32_t kt, float& out0, float& out1) {
                    float d0_acc = 0.0f;
                    float d1_acc = 0.0f;
                    if constexpr (kIsF16K) {
                        auto dot_s10 = [&](uint32_t pk, uint32_t p_idx) {
#if defined(__HIPCC__)
                            const float2 f2 = make_float2(kv_f16_to_f32(pk & 0xFFFFu), kv_f16_to_f32(pk >> 16u));
#else
                            const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&pk));
#endif
                            d0_acc = fmaf(q0[p_idx * 2u + 0u], f2.x, fmaf(q0[p_idx * 2u + 1u], f2.y, d0_acc));
                            if constexpr (GQA_GT8) {
                                if (has_h1) d1_acc = fmaf(q1[p_idx * 2u + 0u], f2.x, fmaf(q1[p_idx * 2u + 1u], f2.y, d1_acc));
                            }
                        };
                        if constexpr (kEpl == 16u) {
                            const uint4 k4a = *reinterpret_cast<const uint4*>(&s_K[kt][lane * 8u]);
                            const uint4 k4b = *reinterpret_cast<const uint4*>(&s_K[kt][lane * 8u + 4u]);
                            dot_s10(k4a.x, 0u); dot_s10(k4a.y, 1u); dot_s10(k4a.z, 2u); dot_s10(k4a.w, 3u);
                            dot_s10(k4b.x, 4u); dot_s10(k4b.y, 5u); dot_s10(k4b.z, 6u); dot_s10(k4b.w, 7u);
                        } else if constexpr (kEpl == 8u) {
                            const uint4 k4 = *reinterpret_cast<const uint4*>(&s_K[kt][lane * 4u]);
                            dot_s10(k4.x, 0u); dot_s10(k4.y, 1u); dot_s10(k4.z, 2u); dot_s10(k4.w, 3u);
                        } else if constexpr (kEpl == 4u) {
                            const uint2 k2 = *reinterpret_cast<const uint2*>(&s_K[kt][lane * 2u]);
                            dot_s10(k2.x, 0u); dot_s10(k2.y, 1u);
                        } else {
                            dot_s10(s_K[kt][lane], 0u);
                        }
                    } else {
                        int32_t dh0 = 0, dl0 = 0, dh1 = 0, dl1 = 0;
                        #pragma unroll
                        for (uint32_t g = 0u; g < kQWords; ++g) {
                            const uint32_t kw = s_K[kt][lane * kQWords + g];
                            dh0 = kv_dot4_ss(q0_hi[g], kw, dh0);
                            dl0 = kv_dot4_ss(q0_lo[g], kw, dl0);
                            if constexpr (GQA_GT8) {
                                if (has_h1) {
                                    dh1 = kv_dot4_ss(q1_hi[g], kw, dh1);
                                    dl1 = kv_dot4_ss(q1_lo[g], kw, dl1);
                                }
                            }
                        }
                        d0_acc = (static_cast<float>(dh0) + static_cast<float>(dl0) * (1.0f / 128.0f)) * q0_sc;
                        if constexpr (KV_DT == 5u)                    d0_acc *= s_keff[kt][blk16];
                        else if constexpr (KV_DT == 8u || kIsQ8K)     d0_acc *= s_keff[kt][blk32];
                        else                                          d0_acc *= s_keff[kt][lane];
                        if constexpr (GQA_GT8) {
                            if (has_h1) {
                                d1_acc = (static_cast<float>(dh1) + static_cast<float>(dl1) * (1.0f / 128.0f)) * q1_sc;
                                if constexpr (KV_DT == 5u)                    d1_acc *= s_keff[kt][blk16];
                                else if constexpr (KV_DT == 8u || kIsQ8K)     d1_acc *= s_keff[kt][blk32];
                                else                                          d1_acc *= s_keff[kt][lane];
                            }
                        }
                    }
                    d0_acc += attn_gqa_shfl_xor32(d0_acc, 16);
                    d0_acc += attn_gqa_shfl_xor32(d0_acc, 8);
                    d0_acc += attn_gqa_shfl_xor32(d0_acc, 4);
                    d0_acc += attn_gqa_shfl_xor32(d0_acc, 2);
                    d0_acc += attn_gqa_shfl_xor32(d0_acc, 1);
                    const float k_head_scale_l2 = scale_l2;
                    float s0 = d0_acc * k_head_scale_l2;
                    if (use_softcap) s0 = logit_softcap * tanhf(s0 / logit_softcap);
                    out0 = s0;
                    if constexpr (GQA_GT8) {
                        if (has_h1) {
                            d1_acc += attn_gqa_shfl_xor32(d1_acc, 16);
                            d1_acc += attn_gqa_shfl_xor32(d1_acc, 8);
                            d1_acc += attn_gqa_shfl_xor32(d1_acc, 4);
                            d1_acc += attn_gqa_shfl_xor32(d1_acc, 2);
                            d1_acc += attn_gqa_shfl_xor32(d1_acc, 1);
                            float s1 = d1_acc * k_head_scale_l2;
                            if (use_softcap) s1 = logit_softcap * tanhf(s1 / logit_softcap);
                            out1 = s1;
                        }
                    }
                };
                if (gn > 0u) score_one(kt0 + 0u, sc0_0, sc1_0);
                if (gn > 1u) score_one(kt0 + 1u, sc0_1, sc1_1);
                if (gn > 2u) score_one(kt0 + 2u, sc0_2, sc1_2);
                if (gn > 3u) score_one(kt0 + 3u, sc0_3, sc1_3);

                // Online softmax ONCE per 4 tokens (pure scalar registers, zero spills!)
                const float rmax0 = fmaxf(fmaxf(sc0_0, sc0_1), fmaxf(sc0_2, sc0_3));
                const float mn0   = fmaxf(m0, rmax0);
                const float a0    = use_softcap ? expf(m0 - mn0) : exp2f(m0 - mn0);
                const float p0_0  = (gn > 0u) ? (use_softcap ? expf(sc0_0 - mn0) : exp2f(sc0_0 - mn0)) : 0.0f;
                const float p0_1  = (gn > 1u) ? (use_softcap ? expf(sc0_1 - mn0) : exp2f(sc0_1 - mn0)) : 0.0f;
                const float p0_2  = (gn > 2u) ? (use_softcap ? expf(sc0_2 - mn0) : exp2f(sc0_2 - mn0)) : 0.0f;
                const float p0_3  = (gn > 3u) ? (use_softcap ? expf(sc0_3 - mn0) : exp2f(sc0_3 - mn0)) : 0.0f;
                l0 = l0 * a0 + (p0_0 + p0_1 + p0_2 + p0_3);
                m0 = mn0;
                #pragma unroll
                for (uint32_t e = 0u; e < kEpl; ++e) o0[e] *= a0;

                float p1_0 = 0.0f, p1_1 = 0.0f, p1_2 = 0.0f, p1_3 = 0.0f;
                if constexpr (GQA_GT8) {
                    if (has_h1) {
                        const float rmax1 = fmaxf(fmaxf(sc1_0, sc1_1), fmaxf(sc1_2, sc1_3));
                        const float mn1   = fmaxf(m1, rmax1);
                        const float a1    = use_softcap ? expf(m1 - mn1) : exp2f(m1 - mn1);
                        p1_0 = (gn > 0u) ? (use_softcap ? expf(sc1_0 - mn1) : exp2f(sc1_0 - mn1)) : 0.0f;
                        p1_1 = (gn > 1u) ? (use_softcap ? expf(sc1_1 - mn1) : exp2f(sc1_1 - mn1)) : 0.0f;
                        p1_2 = (gn > 2u) ? (use_softcap ? expf(sc1_2 - mn1) : exp2f(sc1_2 - mn1)) : 0.0f;
                        p1_3 = (gn > 3u) ? (use_softcap ? expf(sc1_3 - mn1) : exp2f(sc1_3 - mn1)) : 0.0f;
                        l1 = l1 * a1 + (p1_0 + p1_1 + p1_2 + p1_3);
                        m1 = mn1;
                        #pragma unroll
                        for (uint32_t e = 0u; e < kEpl; ++e) o1[e] *= a1;
                    }
                }

                // Direct native packed 4-bit V accumulation (zero SMEM expansion!) for E2M1 (5,8,9,10) & INT4 2P/J2P (11..14)
                auto accum_v_one = [&](uint32_t kt, float pw0, float pw1) {
                    float v_ef = 0.0f;
                    if constexpr (KV_DT == 5u || KV_DT == 9u || KV_DT == 10u || kIsInt4V || kIsInt56) v_ef = s_veff[kt][blk16];
                    else if constexpr (KV_DT == 8u || kIsQ8Blk32V) v_ef = s_veff[kt][blk32];
                    else                                      v_ef = s_veff[kt][lane];
                    const float c0 = pw0 * v_ef;
                    const float c1 = pw1 * v_ef;
                    if constexpr (kIsInt4_1P) {
                        const float z0 = pw0 * s_veff1[kt][blk16];
                        const float z1 = pw1 * s_veff1[kt][blk16];
                        auto fma_pair_i4_1p = [&](uint32_t b0, uint32_t e0) {
                            const float f0a = static_cast<float>(kv_int4_sm_to_i32(b0));
                            const float f0b = static_cast<float>(kv_int4_sm_to_i32(b0 >> 4u));
                            o0[e0 + 0u] = fmaf(c0, f0a, o0[e0 + 0u] + z0);
                            o0[e0 + 1u] = fmaf(c0, f0b, o0[e0 + 1u] + z0);
                            if constexpr (GQA_GT8) {
                                if (has_h1) {
                                    o1[e0 + 0u] = fmaf(c1, f0a, o1[e0 + 0u] + z1);
                                    o1[e0 + 1u] = fmaf(c1, f0b, o1[e0 + 1u] + z1);
                                }
                            }
                        };
                        if constexpr (kEpl == 2u) {
                            const uint32_t vw = s_V[kt][lane >> 2u] >> ((lane & 3u) * 8u);
                            fma_pair_i4_1p(vw, 0u);
                        } else if constexpr (kEpl == 4u) {
                            const uint32_t vw = s_V[kt][lane >> 1u] >> ((lane & 1u) * 16u);
                            fma_pair_i4_1p(vw, 0u); fma_pair_i4_1p(vw >> 8u, 2u);
                        } else if constexpr (kEpl == 8u) {
                            const uint32_t vw = s_V[kt][lane];
                            fma_pair_i4_1p(vw, 0u); fma_pair_i4_1p(vw >> 8u, 2u);
                            fma_pair_i4_1p(vw >> 16u, 4u); fma_pair_i4_1p(vw >> 24u, 6u);
                        } else {
                            const uint2 v2 = *reinterpret_cast<const uint2*>(&s_V[kt][lane * 2u]);
                            fma_pair_i4_1p(v2.x, 0u); fma_pair_i4_1p(v2.x >> 8u, 2u);
                            fma_pair_i4_1p(v2.x >> 16u, 4u); fma_pair_i4_1p(v2.x >> 24u, 6u);
                            fma_pair_i4_1p(v2.y, 8u); fma_pair_i4_1p(v2.y >> 8u, 10u);
                            fma_pair_i4_1p(v2.y >> 16u, 12u); fma_pair_i4_1p(v2.y >> 24u, 14u);
                        }
                    } else if constexpr (kIsInt4V) {
                        constexpr uint32_t kDatW = HD >> 3u;
                        const float c0_1 = kIsInt4_J2P ? (pw0 * s_veff1[kt][blk16]) : 0.0f;
                        const float c1_1 = kIsInt4_J2P ? (pw1 * s_veff1[kt][blk16]) : 0.0f;
                        auto fma_pair_i4 = [&](uint32_t b0, uint32_t b1, uint32_t e0) {
                            const int32_t q0a = kv_int4_sm_to_i32(b0);
                            const int32_t q0b = kv_int4_sm_to_i32(b0 >> 4u);
                            const int32_t q1a = kv_int4_sm_to_i32(b1);
                            const int32_t q1b = kv_int4_sm_to_i32(b1 >> 4u);
                            if constexpr (kIsInt4_2P) {
                                const float va = static_cast<float>(q0a * 15 + q1a);
                                const float vb = static_cast<float>(q0b * 15 + q1b);
                                o0[e0 + 0u] = fmaf(c0, va, o0[e0 + 0u]);
                                o0[e0 + 1u] = fmaf(c0, vb, o0[e0 + 1u]);
                                if constexpr (GQA_GT8) {
                                    if (has_h1) {
                                        o1[e0 + 0u] = fmaf(c1, va, o1[e0 + 0u]);
                                        o1[e0 + 1u] = fmaf(c1, vb, o1[e0 + 1u]);
                                    }
                                }
                            } else {
                                const float f0a = static_cast<float>(q0a), f0b = static_cast<float>(q0b);
                                const float f1a = static_cast<float>(q1a), f1b = static_cast<float>(q1b);
                                o0[e0 + 0u] = fmaf(c0, f0a, fmaf(c0_1, f1a, o0[e0 + 0u]));
                                o0[e0 + 1u] = fmaf(c0, f0b, fmaf(c0_1, f1b, o0[e0 + 1u]));
                                if constexpr (GQA_GT8) {
                                    if (has_h1) {
                                        o1[e0 + 0u] = fmaf(c1, f0a, fmaf(c1_1, f1a, o1[e0 + 0u]));
                                        o1[e0 + 1u] = fmaf(c1, f0b, fmaf(c1_1, f1b, o1[e0 + 1u]));
                                    }
                                }
                            }
                        };
                        if constexpr (kEpl == 2u) {
                            const uint32_t sh = (lane & 3u) * 8u;
                            fma_pair_i4(s_V[kt][lane >> 2u] >> sh, s_V[kt][kDatW + (lane >> 2u)] >> sh, 0u);
                        } else if constexpr (kEpl == 4u) {
                            const uint32_t sh = (lane & 1u) * 16u;
                            const uint32_t w0 = s_V[kt][lane >> 1u] >> sh;
                            const uint32_t w1 = s_V[kt][kDatW + (lane >> 1u)] >> sh;
                            fma_pair_i4(w0, w1, 0u); fma_pair_i4(w0 >> 8u, w1 >> 8u, 2u);
                        } else if constexpr (kEpl == 8u) {
                            const uint32_t w0 = s_V[kt][lane];
                            const uint32_t w1 = s_V[kt][kDatW + lane];
                            fma_pair_i4(w0, w1, 0u); fma_pair_i4(w0 >> 8u, w1 >> 8u, 2u);
                            fma_pair_i4(w0 >> 16u, w1 >> 16u, 4u); fma_pair_i4(w0 >> 24u, w1 >> 24u, 6u);
                        } else {
                            const uint2 v0_2 = *reinterpret_cast<const uint2*>(&s_V[kt][lane * 2u]);
                            const uint2 v1_2 = *reinterpret_cast<const uint2*>(&s_V[kt][kDatW + lane * 2u]);
                            fma_pair_i4(v0_2.x, v1_2.x, 0u); fma_pair_i4(v0_2.x >> 8u, v1_2.x >> 8u, 2u);
                            fma_pair_i4(v0_2.x >> 16u, v1_2.x >> 16u, 4u); fma_pair_i4(v0_2.x >> 24u, v1_2.x >> 24u, 6u);
                            fma_pair_i4(v0_2.y, v1_2.y, 8u); fma_pair_i4(v0_2.y >> 8u, v1_2.y >> 8u, 10u);
                            fma_pair_i4(v0_2.y >> 16u, v1_2.y >> 16u, 12u); fma_pair_i4(v0_2.y >> 24u, v1_2.y >> 24u, 14u);
                        }
                    } else if constexpr (kVPacked4) {
                        auto fma_pair = [&](uint32_t byte_u, uint32_t e0) {
                            const float2 vf = kv_e2m1x2_to_f32x2(byte_u);
                            o0[e0 + 0u] = fmaf(c0, vf.x, o0[e0 + 0u]);
                            o0[e0 + 1u] = fmaf(c0, vf.y, o0[e0 + 1u]);
                            if constexpr (GQA_GT8) {
                                if (has_h1) {
                                    o1[e0 + 0u] = fmaf(c1, vf.x, o1[e0 + 0u]);
                                    o1[e0 + 1u] = fmaf(c1, vf.y, o1[e0 + 1u]);
                                }
                            }
                        };
                        if constexpr (kEpl == 2u) {
                            const uint32_t vw = s_V[kt][lane >> 2u] >> ((lane & 3u) * 8u);
                            fma_pair(vw, 0u);
                        } else if constexpr (kEpl == 4u) {
                            const uint32_t vw = s_V[kt][lane >> 1u] >> ((lane & 1u) * 16u);
                            fma_pair(vw, 0u); fma_pair(vw >> 8u, 2u);
                        } else if constexpr (kEpl == 8u) {
                            const uint32_t vw = s_V[kt][lane];
                            fma_pair(vw, 0u); fma_pair(vw >> 8u, 2u);
                            fma_pair(vw >> 16u, 4u); fma_pair(vw >> 24u, 6u);
                        } else {
                            const uint2 v2 = *reinterpret_cast<const uint2*>(&s_V[kt][lane * 2u]);
                            fma_pair(v2.x, 0u); fma_pair(v2.x >> 8u, 2u);
                            fma_pair(v2.x >> 16u, 4u); fma_pair(v2.x >> 24u, 6u);
                            fma_pair(v2.y, 8u); fma_pair(v2.y >> 8u, 10u);
                            fma_pair(v2.y >> 16u, 12u); fma_pair(v2.y >> 24u, 14u);
                        }
                    } else {
                        const float z0 = kIsInt56 ? (pw0 * s_veff1[kt][blk16]) : 0.0f;
                        const float z1 = kIsInt56 ? (pw1 * s_veff1[kt][blk16]) : 0.0f;
                        #pragma unroll
                        for (uint32_t g = 0u; g < kQWords; ++g) {
                            const uint32_t vw = s_V[kt][lane * kQWords + g];
                            constexpr uint32_t kCols = (kEpl == 2u) ? 2u : 4u;
                            #pragma unroll
                            for (uint32_t c = 0u; c < kCols; ++c) {
                                const int32_t nv = static_cast<int32_t>(static_cast<int8_t>((vw >> (c * 8u)) & 0xFFu));
                                if constexpr (kIsInt56) {
                                    o0[g * 4u + c] = fmaf(c0, static_cast<float>(nv), o0[g * 4u + c] + z0);
                                    if constexpr (GQA_GT8) {
                                        if (has_h1) o1[g * 4u + c] = fmaf(c1, static_cast<float>(nv), o1[g * 4u + c] + z1);
                                    }
                                } else {
                                    o0[g * 4u + c] = fmaf(c0, static_cast<float>(nv), o0[g * 4u + c]);
                                    if constexpr (GQA_GT8) {
                                        if (has_h1) o1[g * 4u + c] = fmaf(c1, static_cast<float>(nv), o1[g * 4u + c]);
                                    }
                                }
                            }
                        }
                    }
                };
                if (gn > 0u) accum_v_one(kt0 + 0u, p0_0, p1_0);
                if (gn > 1u) accum_v_one(kt0 + 1u, p0_1, p1_1);
                if (gn > 2u) accum_v_one(kt0 + 2u, p0_2, p1_2);
                if (gn > 3u) accum_v_one(kt0 + 3u, p0_3, p1_3);
            }
          } else {
            for (uint32_t kt = kt_beg; kt < kt_end; ++kt) {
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
        for (uint32_t e = 0u; e < kEpl; ++e) vals[e] = o_arr[e] * inv_l;
        if constexpr (kVRht > 0u) {
            kv_rht_reg_inv<kEpl, kVRht>(vals, d0);
        }
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) {
            float v = vals[e];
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

    // Exact online-softmax merge of the 2 cooperating warps per head when split2 is active (once per CTA!)
    if (split2) {
        if (has_h0 && w_half == 1u) {
            if (lane == 0u) {
                s_merge_m[gh_idx] = m0;
                s_merge_l[gh_idx] = l0;
            }
            #pragma unroll
            for (uint32_t e = 0u; e < kEpl; ++e) s_merge_o[gh_idx][d0 + e] = o0[e];
        }
        __syncthreads();
        if (has_h0 && w_half == 0u) {
            const float mb = s_merge_m[gh_idx];
            const float lb = s_merge_l[gh_idx];
            if (lb > 0.0f) {
                if (l0 > 0.0f) {
                    const float mn = fmaxf(m0, mb);
                    const float a0 = use_softcap ? expf(m0 - mn) : exp2f(m0 - mn);
                    const float a1 = use_softcap ? expf(mb - mn) : exp2f(mb - mn);
                    l0 = l0 * a0 + lb * a1;
                    m0 = mn;
                    #pragma unroll
                    for (uint32_t e = 0u; e < kEpl; ++e) o0[e] = o0[e] * a0 + s_merge_o[gh_idx][d0 + e] * a1;
                } else {
                    m0 = mb;
                    l0 = lb;
                    #pragma unroll
                    for (uint32_t e = 0u; e < kEpl; ++e) o0[e] = s_merge_o[gh_idx][d0 + e];
                }
            }
        }
    }
    const bool has_h0_out = has_h0 && (!split2 || w_half == 0u);

    if (single_pass) {
        if (has_h0_out) store_head(h0, o0, (l0 > 0.0f) ? (1.0f / l0) : 0.0f);
        if constexpr (GQA_GT8) { if (has_h1) store_head(h1, o1, (l1 > 0.0f) ? (1.0f / l1) : 0.0f); }
        return;
    }

    constexpr float kLn2 = 0.6931471805599453f;
    if (has_h0_out) {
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
        float mg = -3.402823466e+38f;
        const float2* ml2 = reinterpret_cast<const float2*>(PartialML) + base_slot;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            const float2 ml = ml2[s];
            if (ml.y > 0.0f) mg = fmaxf(mg, ml.x);
        }
        float lg = 0.0f;
        float acc[kEpl];
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) acc[e] = 0.0f;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            const float2 ml = ml2[s];
            if (ml.y > 0.0f) {
                const float w = __expf(ml.x - mg);
                lg += ml.y * w;
                const float* ps = PartialO + (base_slot + s) * HD + d0;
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
    if (has_h0_out) reduce_head(h0);
    if (has_h1) reduce_head(h1);
}
#endif

// 3. Split-K FlashDecoding Stage 2: grid = (n_heads)
__global__ void k_attention_reduce(const float* __restrict__ PartialO,
                                   const float* __restrict__ PartialML,
                                   float* __restrict__ O,
                                   uint32_t n_heads, uint32_t head_dim,
                                   uint32_t num_splits, uint32_t kv_dtype,
                                   RadGgmlQ8_1* __restrict__ OutQ8 = nullptr) {
    const uint32_t h  = blockIdx.x;
    const uint32_t qi = blockIdx.y;
    if (h >= n_heads) return;
    si_pdl_launch_dependents();
    si_pdl_wait();
    __shared__ float s_vec[512];
    __shared__ float s_m[128];
    __shared__ float s_l[128];
    __shared__ float s_scale[128];
    __shared__ float s_warp_m[8];
    __shared__ float s_warp_l[8];
    __shared__ float4 s_red4[8][64];
    __shared__ float s_inv_l;
    __shared__ uint32_t s_direct_skip;
    const uint32_t tid = threadIdx.x;
    const uint32_t bdim = blockDim.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_warps = bdim >> 5u;
    const uint32_t row_h = qi * n_heads + h;
    const uint32_t base_slot = row_h * num_splits;
    const uint32_t eff_splits = (num_splits <= 128u) ? num_splits : 128u;

    // Coalesced load of PartialML[0..eff_splits-1] into LDS (supports up to 128 Split-K partitions!).
    float my_m = -3.402823466e+38f;
    for (uint32_t sp = tid; sp < eff_splits; sp += bdim) {
        const float2 ml = reinterpret_cast<const float2*>(PartialML)[base_slot + sp];
        s_m[sp] = ml.x;
        s_l[sp] = ml.y;
        if (ml.y > 0.0f) my_m = fmaxf(my_m, ml.x);
        if (sp == 0u) s_direct_skip = (ml.y < 0.0f) ? 1u : 0u;
    }
    __syncthreads();
    if (s_direct_skip) {
        if (OutQ8 && (head_dim & 31u) == 0u && (bdim & 31u) == 0u) {
            const uint32_t o_base_ds = row_h * head_dim;
            const uint32_t n_b32   = head_dim >> 5u;
            const uint32_t warp_id = tid >> 5u;
            const uint32_t lane_id = tid & 31u;
            const uint32_t n_warps = bdim >> 5u;
            const std::size_t blk_base = static_cast<std::size_t>(row_h) * n_b32;
            for (uint32_t b32 = warp_id; b32 < n_b32; b32 += n_warps) {
                const float v = O[o_base_ds + (b32 << 5u) + lane_id];
                float am = fabsf(v);
                am = fmaxf(am, kv_rht_shfl_xor32(am, 16));
                am = fmaxf(am, kv_rht_shfl_xor32(am, 8));
                am = fmaxf(am, kv_rht_shfl_xor32(am, 4));
                am = fmaxf(am, kv_rht_shfl_xor32(am, 2));
                am = fmaxf(am, kv_rht_shfl_xor32(am, 1));
                const float d_sc  = am * (1.0f / 127.0f);
                const float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
                int qv = (am > 0.0f) ? static_cast<int>(rintf(v * inv_d)) : 0;
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                const uint32_t b0  = static_cast<uint32_t>(qv) & 0xFFu;
                const uint32_t b1  = kv_shfl_xor32_u32(b0, 1);
                const uint32_t b01 = b0 | (b1 << 8u);
                const uint32_t b23 = kv_shfl_xor32_u32(b01, 2);
                const uint32_t pk  = b01 | (b23 << 16u);
                RadGgmlQ8_1* dst_blk = OutQ8 + blk_base + b32;
                if ((lane_id & 3u) == 0u) {
                    dst_blk->q[lane_id >> 2u] = static_cast<int32_t>(pk);
                }
                float qs = static_cast<float>(qv);
                qs += kv_rht_shfl_xor32(qs, 8);
                qs += kv_rht_shfl_xor32(qs, 4);
                qs += kv_rht_shfl_xor32(qs, 2);
                qs += kv_rht_shfl_xor32(qs, 1);
                const float qs_hi = kv_rht_shfl_xor32(qs, 16);
                if (lane_id == 0u) {
                    dst_blk->d  = d_sc;
                    dst_blk->s0 = d_sc * qs;
                    dst_blk->s1 = d_sc * qs_hi;
                }
            }
        }
        return;
    }

    // Parallel warp-tree reduction for mg, expf(m - mg), and lg across all bdim threads (4x faster at high num_splits!)
    if ((bdim & 31u) == 0u && n_warps <= 8u) {
        float wm = my_m;
        wm = fmaxf(wm, kv_rht_shfl_xor32(wm, 16));
        wm = fmaxf(wm, kv_rht_shfl_xor32(wm, 8));
        wm = fmaxf(wm, kv_rht_shfl_xor32(wm, 4));
        wm = fmaxf(wm, kv_rht_shfl_xor32(wm, 2));
        wm = fmaxf(wm, kv_rht_shfl_xor32(wm, 1));
        if (lane == 0u) s_warp_m[warp] = wm;
        __syncthreads();
        float mg = (lane < n_warps) ? s_warp_m[lane] : -3.402823466e+38f;
        mg = fmaxf(mg, kv_rht_shfl_xor32(mg, 16));
        mg = fmaxf(mg, kv_rht_shfl_xor32(mg, 8));
        mg = fmaxf(mg, kv_rht_shfl_xor32(mg, 4));
        mg = fmaxf(mg, kv_rht_shfl_xor32(mg, 2));
        mg = fmaxf(mg, kv_rht_shfl_xor32(mg, 1));
        float wl = 0.0f;
        for (uint32_t sp = tid; sp < eff_splits; sp += bdim) {
            const float ls = s_l[sp];
            const float sc = (ls > 0.0f) ? __expf(s_m[sp] - mg) : 0.0f;
            s_scale[sp] = sc;
            wl += ls * sc;
        }
        wl += kv_rht_shfl_xor32(wl, 16);
        wl += kv_rht_shfl_xor32(wl, 8);
        wl += kv_rht_shfl_xor32(wl, 4);
        wl += kv_rht_shfl_xor32(wl, 2);
        wl += kv_rht_shfl_xor32(wl, 1);
        if (lane == 0u) s_warp_l[warp] = wl;
        __syncthreads();
        if (tid == 0u) {
            float lg = 0.0f;
            for (uint32_t w = 0u; w < n_warps; ++w) lg += s_warp_l[w];
            s_inv_l = (lg > 0.0f) ? __frcp_rn(lg) : 0.0f;
        }
    } else if (tid == 0u) {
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

    const uint32_t base_dt = kv_dtype & 0xFFu;
    const uint32_t v_rht = ((kv_dtype & 0x10000u) != 0u) ? kv_v_rht_block_dev(base_dt) : 0u;
    const bool do_v_rht = (v_rht > 0u && head_dim >= v_rht && (head_dim % v_rht) == 0u);

    // Fast vectorized float4 path for standard KV formats (f32, f16, q8_0, nvfp4, qs4..qs16, sk4..sk6):
    // When bdim is an integer multiple of hd4 (2..8 groups), parallelize across splits for 4-8x throughput!
    if (base_dt != 3u && base_dt != 4u && (head_dim & 3u) == 0u && head_dim <= 512u) {
        const uint32_t hd4 = head_dim >> 2u;
        const float4* po4 = reinterpret_cast<const float4*>(PartialO);
        float4* o4 = reinterpret_cast<float4*>(O + o_base);
        float4* s4 = reinterpret_cast<float4*>(s_vec);
        const uint32_t groups = (hd4 > 0u && hd4 <= 64u && bdim > hd4 && (bdim % hd4) == 0u) ? (bdim / hd4) : 1u;
        if (groups >= 2u && groups <= 8u && eff_splits >= 4u) {
            const uint32_t g = tid / hd4;
            const uint32_t c = tid - g * hd4;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t sp = g; sp < eff_splits; sp += groups) {
                const float sc = s_scale[sp];
                if (sc > 0.0f) {
                    const float4 v0 = po4[(base_slot + sp) * hd4 + c];
                    acc.x = fmaf(v0.x, sc, acc.x);
                    acc.y = fmaf(v0.y, sc, acc.y);
                    acc.z = fmaf(v0.z, sc, acc.z);
                    acc.w = fmaf(v0.w, sc, acc.w);
                }
            }
            s_red4[g][c] = acc;
            __syncthreads();
            if (tid < hd4) {
                float4 tot = s_red4[0][tid];
                #pragma unroll
                for (uint32_t gi = 1u; gi < 8u; ++gi) {
                    if (gi < groups) {
                        const float4 vg = s_red4[gi][tid];
                        tot.x += vg.x; tot.y += vg.y; tot.z += vg.z; tot.w += vg.w;
                    }
                }
                const float4 out0 = make_float4(tot.x * inv_l, tot.y * inv_l, tot.z * inv_l, tot.w * inv_l);
                if (do_v_rht) {
                    s4[tid] = out0;
                } else {
                    o4[tid] = out0;
                    if (OutQ8) s4[tid] = out0;
                }
            }
        } else if (tid < hd4) {
            float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const bool has1 = (tid + bdim) < hd4;
            for (uint32_t sp = 0u; sp < eff_splits; ++sp) {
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
            const float4 out0 = make_float4(acc0.x * inv_l, acc0.y * inv_l, acc0.z * inv_l, acc0.w * inv_l);
            const float4 out1 = make_float4(acc1.x * inv_l, acc1.y * inv_l, acc1.z * inv_l, acc1.w * inv_l);
            if (do_v_rht) {
                s4[tid] = out0;
                if (has1) s4[tid + bdim] = out1;
            } else {
                o4[tid] = out0;
                if (has1) o4[tid + bdim] = out1;
                if (OutQ8) {
                    s4[tid] = out0;
                    if (has1) s4[tid + bdim] = out1;
                }
            }
        }
        if (do_v_rht) {
            kv_rht_block_shared_inv_bdim(s_vec, tid, bdim, head_dim, v_rht);
            if (tid < hd4) {
                o4[tid] = s4[tid];
                if ((tid + bdim) < hd4) o4[tid + bdim] = s4[tid + bdim];
            }
        } else if (OutQ8) {
            __syncthreads();
        }
        // Fused Q8_1 pre-quantization of O for the following Wo GEMM (eliminates 32 k_quantize_q8_1 launches/tok!)
        if (OutQ8 && (head_dim & 31u) == 0u && (bdim & 31u) == 0u) {
            const uint32_t n_b32   = head_dim >> 5u;
            const uint32_t warp_id = tid >> 5u;
            const uint32_t lane_id = tid & 31u;
            const uint32_t n_warps = bdim >> 5u;
            const std::size_t blk_base = static_cast<std::size_t>(row_h) * n_b32;
            for (uint32_t b32 = warp_id; b32 < n_b32; b32 += n_warps) {
                const float v = s_vec[(b32 << 5u) + lane_id];
                float am = fabsf(v);
                am = fmaxf(am, kv_rht_shfl_xor32(am, 16));
                am = fmaxf(am, kv_rht_shfl_xor32(am, 8));
                am = fmaxf(am, kv_rht_shfl_xor32(am, 4));
                am = fmaxf(am, kv_rht_shfl_xor32(am, 2));
                am = fmaxf(am, kv_rht_shfl_xor32(am, 1));
                const float d_sc  = am * (1.0f / 127.0f);
                const float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
                int qv = (am > 0.0f) ? static_cast<int>(rintf(v * inv_d)) : 0;
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                const uint32_t b0  = static_cast<uint32_t>(qv) & 0xFFu;
                const uint32_t b1  = kv_shfl_xor32_u32(b0, 1);
                const uint32_t b01 = b0 | (b1 << 8u);
                const uint32_t b23 = kv_shfl_xor32_u32(b01, 2);
                const uint32_t pk  = b01 | (b23 << 16u);
                RadGgmlQ8_1* dst_blk = OutQ8 + blk_base + b32;
                if ((lane_id & 3u) == 0u) {
                    dst_blk->q[lane_id >> 2u] = static_cast<int32_t>(pk);
                }
                float qs = static_cast<float>(qv);
                qs += kv_rht_shfl_xor32(qs, 8);
                qs += kv_rht_shfl_xor32(qs, 4);
                qs += kv_rht_shfl_xor32(qs, 2);
                qs += kv_rht_shfl_xor32(qs, 1);
                const float qs_hi = kv_rht_shfl_xor32(qs, 16);
                if (lane_id == 0u) {
                    dst_blk->d  = d_sc;
                    dst_blk->s0 = d_sc * qs;
                    dst_blk->s1 = d_sc * qs_hi;
                }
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

// 64-thread CTA-cooperative SOAR-LS v2 NVFP4 encoder (10 blocks x 6 candidates = 60 threads/wave):
// Eliminates the 8-thread serial 96-iter decode bottleneck (~6x parallel + hardware e2m1x2 PTX on sm_120a)
// while remaining bit-exact with CPU kv_encode_nvfp4_heads_x05.
__device__ __forceinline__ void kv_nvfp4_soar_ls_cta_dev(
    const float* s_buf, uint32_t head_dim, float head_amax, uint32_t tid,
    uint32_t* dst, uint32_t sc_w, uint32_t dat_w,
    uint8_t* s_fp8, float* s_red) {
    const uint32_t n_blks = (head_dim + 15u) >> 4u;
    if (!(head_amax > 0.0f)) {
        if (tid == 0u) dst[0] = 0u;
        if (tid < n_blks) {
            s_fp8[tid] = 0u;
            if (tid * 2u + 0u < dat_w) dst[1u + sc_w + tid * 2u + 0u] = 0u;
            if (tid * 2u + 1u < dat_w) dst[1u + sc_w + tid * 2u + 1u] = 0u;
        }
        __syncthreads();
        return;
    }

    __shared__ float    s_bam[32];
    __shared__ uint8_t  s_cands[32 * 6];
    __shared__ float    s_wloss[60];
    __shared__ uint8_t  s_wsc[60];
    __shared__ uint32_t s_ww0[60];
    __shared__ uint32_t s_ww1[60];
    __shared__ float    s_wnum[60];
    __shared__ float    s_wden[60];
    __shared__ uint8_t  s_fp8_1[32];
    __shared__ uint32_t s_w0_1[32];
    __shared__ uint32_t s_w1_1[32];
    __shared__ float    s_score0;
    __shared__ uint32_t s_pick1;

    if (tid < n_blks) {
        const uint32_t d0 = tid << 4u;
        const uint32_t d1 = min(d0 + 16u, head_dim);
        float bam = 0.0f;
        for (uint32_t d = d0; d < d1; ++d) bam = fmaxf(bam, fabsf(s_buf[d]));
        s_bam[tid] = bam;
    }
    __syncthreads();

    // SOAR-LS v3: joint outer-scale selection between amax/2688 (pass 0) and amax/1792 (pass 1)
    const float outer_hs[2] = { head_amax / (6.0f * 448.0f), head_amax / (4.0f * 448.0f) };
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const float head_scale = outer_hs[pass];
        if (tid < n_blks) {
            const float bam = s_bam[tid];
            if (bam > 0.0f) {
                const uint32_t sc6  = kv_f32_to_fp8_e4m3_pos(bam / (6.0f * head_scale));
                const uint32_t sc4  = kv_f32_to_fp8_e4m3_pos(bam / (4.0f * head_scale));
                const uint32_t sc6c = (sc6 < 0x7Eu && head_scale * kv_fp8_e4m3_pos_to_f32(sc6) * 6.0f < bam) ? (sc6 + 1u) : sc6;
                const uint32_t sc4c = (sc4 < 0x7Eu && head_scale * kv_fp8_e4m3_pos_to_f32(sc4) * 4.0f < bam) ? (sc4 + 1u) : sc4;
                const uint32_t sc6m = (sc6 > 1u) ? (sc6 - 1u) : sc6;
                const uint32_t sc4m = (sc4 > 1u) ? (sc4 - 1u) : sc4;
                const uint32_t cs[6] = {sc6, sc6c, sc4, sc4c, sc6m, sc4m};
                #pragma unroll
                for (int ci = 0; ci < 6; ++ci) {
                    uint32_t c = cs[ci];
                    for (int pj = 0; pj < ci; ++pj) {
                        if (cs[pj] == c) { c = 0u; break; }
                    }
                    s_cands[tid * 6u + static_cast<uint32_t>(ci)] = static_cast<uint8_t>(c);
                }
            } else {
                #pragma unroll
                for (int ci = 0; ci < 6; ++ci) s_cands[tid * 6u + static_cast<uint32_t>(ci)] = 0u;
            }
            s_red[tid] = 0.0f;
            s_red[32u + tid] = 0.0f;
        }
        __syncthreads();

        const float inv_hs = 1.0f / head_scale;
        for (uint32_t b_base = 0u; b_base < n_blks; b_base += 10u) {
            const uint32_t n_w = min(10u, n_blks - b_base);
            const uint32_t n_pairs = n_w * 6u;
            if (tid < n_pairs) {
                const uint32_t lb = tid / 6u;
                const uint32_t ci = tid - lb * 6u;
                const uint32_t b  = b_base + lb;
                const uint32_t c  = s_cands[b * 6u + ci];
                if (c == 0u) {
                    s_wloss[tid] = 3.402823466e+38f;
                    s_wsc[tid]   = 0u;
                    s_ww0[tid]   = 0u;
                    s_ww1[tid]   = 0u;
                    s_wnum[tid]  = 0.0f;
                    s_wden[tid]  = 0.0f;
                } else {
                    const uint32_t d0 = b << 4u;
                    const uint32_t d1 = min(d0 + 16u, head_dim);
                    const uint32_t blen = d1 - d0;
                    const float ec = head_scale * kv_fp8_e4m3_pos_to_f32(c);
                    const float ic = (ec > 0.0f) ? (1.0f / ec) : 0.0f;
                    uint32_t cur_w0 = 0u, cur_w1 = 0u;
                    float loss = 0.0f, num = 0.0f, den = 0.0f;
                    #pragma unroll
                    for (uint32_t p = 0u; p < 8u; ++p) {
                        const uint32_t i0 = p << 1u;
                        const uint32_t i1 = i0 + 1u;
                        if (i0 < blen) {
                            const float x0 = s_buf[d0 + i0];
                            const float x1 = (i1 < blen) ? s_buf[d0 + i1] : 0.0f;
                            const uint32_t pk2 = kv_f32x2_to_fp4_e2m1x2(x0 * ic, x1 * ic);
                            const uint32_t n0 = pk2 & 0xFu;
                            const uint32_t n1 = (pk2 >> 4u) & 0xFu;
                            if (p < 4u) {
                                cur_w0 |= n0 << (p * 8u);
                                if (i1 < blen) cur_w0 |= n1 << (p * 8u + 4u);
                            } else {
                                cur_w1 |= n0 << ((p - 4u) * 8u);
                                if (i1 < blen) cur_w1 |= n1 << ((p - 4u) * 8u + 4u);
                            }
                            const float cv0 = kv_fp4_e2m1_to_f32(n0);
                            const float r0 = cv0 * ec - x0;
                            loss = fmaf(r0, r0, loss);
                            num  = fmaf(x0, cv0, num);
                            den  = fmaf(cv0, cv0, den);
                            if (i1 < blen) {
                                const float cv1 = kv_fp4_e2m1_to_f32(n1);
                                const float r1 = cv1 * ec - x1;
                                loss = fmaf(r1, r1, loss);
                                num  = fmaf(x1, cv1, num);
                                den  = fmaf(cv1, cv1, den);
                            }
                        }
                    }
                    uint32_t best_c = c;
                    float best_l = loss;
                    if (den > 0.0f && num > 0.0f) {
                        const uint32_t ls_c = kv_f32_to_fp8_e4m3_pos((num / den) * inv_hs);
                        if (ls_c > 0u && ls_c != c) {
                            const float els = head_scale * kv_fp8_e4m3_pos_to_f32(ls_c);
                            const float de = els - ec;
                            const float loss_ls = fmaf(de, fmaf(de, den, 2.0f * fmaf(ec, den, -num)), loss);
                            if (loss_ls < best_l * 0.9999f || (loss_ls <= best_l * 1.0001f && ls_c < best_c)) {
                                best_l = loss_ls;
                                best_c = ls_c;
                            }
                        }
                    }
                    s_wloss[tid] = best_l;
                    s_wsc[tid]   = static_cast<uint8_t>(best_c);
                    s_ww0[tid]   = cur_w0;
                    s_ww1[tid]   = cur_w1;
                    s_wnum[tid]  = num;
                    s_wden[tid]  = den;
                }
            }
            __syncthreads();
            if (tid < n_w) {
                const uint32_t b = b_base + tid;
                const uint32_t base = tid * 6u;
                uint32_t best_sc = 0u, best_w0 = 0u, best_w1 = 0u;
                float best_loss = 3.402823466e+38f, best_num = 0.0f, best_den = 0.0f;
                if (s_bam[b] > 0.0f) {
                    best_sc = s_cands[b * 6u];
                    #pragma unroll
                    for (uint32_t ci = 0u; ci < 6u; ++ci) {
                        const uint32_t sc = s_wsc[base + ci];
                        if (sc == 0u) continue;
                        const float l = s_wloss[base + ci];
                        if (l < best_loss * 0.9999f || (l <= best_loss * 1.0001f && sc < best_sc)) {
                            best_loss = l;
                            best_sc   = sc;
                            best_w0   = s_ww0[base + ci];
                            best_w1   = s_ww1[base + ci];
                            best_num  = s_wnum[base + ci];
                            best_den  = s_wden[base + ci];
                        }
                    }
                }
                const float sb = kv_fp8_e4m3_pos_to_f32(best_sc);
                s_red[b]       = sb * best_num;
                s_red[32u + b] = (sb * sb) * best_den;
                if (pass == 0u) {
                    s_fp8[b] = static_cast<uint8_t>(best_sc);
                    if (b * 2u + 0u < dat_w) dst[1u + sc_w + b * 2u + 0u] = best_w0;
                    if (b * 2u + 1u < dat_w) dst[1u + sc_w + b * 2u + 1u] = best_w1;
                } else {
                    s_fp8_1[b] = static_cast<uint8_t>(best_sc);
                    s_w0_1[b]  = best_w0;
                    s_w1_1[b]  = best_w1;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            float tot_num = 0.0f, tot_den = 0.0f;
            for (uint32_t b = 0u; b < n_blks; ++b) { tot_num += s_red[b]; tot_den += s_red[32u + b]; }
            const float score = (tot_den > 0.0f && tot_num > 0.0f) ? ((tot_num * tot_num) / tot_den) : 0.0f;
            const float ref_hs = (tot_den > 0.0f && tot_num > 0.0f) ? (tot_num / tot_den) : head_scale;
            if (pass == 0u) {
                s_score0 = score;
                dst[0] = __float_as_uint(ref_hs);
            } else {
                const uint32_t pick = (score > s_score0 * 1.00001f) ? 1u : 0u;
                s_pick1 = pick;
                if (pick != 0u) dst[0] = __float_as_uint(ref_hs);
            }
        }
        __syncthreads();
    }
    if (s_pick1 != 0u && tid < n_blks) {
        s_fp8[tid] = s_fp8_1[tid];
        if (tid * 2u + 0u < dat_w) dst[1u + sc_w + tid * 2u + 0u] = s_w0_1[tid];
        if (tid * 2u + 1u < dat_w) dst[1u + sc_w + tid * 2u + 1u] = s_w1_1[tid];
    }
    __syncthreads();
}


__device__ __forceinline__ int32_t kv_f32_to_e0m3_s32(float x) {
    float r = rintf(x);
    if (r > 7.0f) r = 7.0f;
    if (r < -7.0f) r = -7.0f;
    return static_cast<int32_t>(r);
}

__device__ __forceinline__ uint32_t kv_s32_to_e0m3_nib(int32_t q) {
    return (q < 0) ? (8u | static_cast<uint32_t>(-q)) : (static_cast<uint32_t>(q) & 7u);
}

// Bit-identical to CPU Canonical Single-Plane Affine Signed-Magnitude INT4 V (84 B @ d=128):
//   V[d] = g * (ue4m3(s[b]) * q[d] + 7.0f * se4m3(z[b])), q[d] in {-7..+7}
__device__ __forceinline__ void kv_int4_1p_cta_dev(
    const float* __restrict__ s_head, uint32_t* __restrict__ dst,
    uint32_t head_dim, uint32_t tid, float* __restrict__ s_red)
{
    const uint32_t n_blks = (head_dim + 15u) >> 4u;
    const uint32_t sc_w   = (n_blks + 3u) >> 2u;
    const uint32_t dat_w  = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
    const uint32_t tot_w  = 1u + 2u * sc_w + dat_w;

    float am = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += 64u) am = fmaxf(am, fabsf(s_head[d]));
    am = fmaxf(am, kv_rht_shfl_xor32(am, 16));
    am = fmaxf(am, kv_rht_shfl_xor32(am, 8));
    am = fmaxf(am, kv_rht_shfl_xor32(am, 4));
    am = fmaxf(am, kv_rht_shfl_xor32(am, 2));
    am = fmaxf(am, kv_rht_shfl_xor32(am, 1));
    if ((tid & 31u) == 0u) s_red[tid >> 5u] = am;
    __syncthreads();
    const float head_amax = fmaxf(s_red[0], s_red[1]);
    if (!(head_amax > 0.0f)) {
        for (uint32_t w = tid; w < tot_w; w += 64u) dst[w] = 0u;
        return;
    }
    const float g = head_amax / (448.0f * 7.0f);
    const float inv_g = 1.0f / g;
    const float inv_7g = inv_g * (1.0f / 7.0f);
    __shared__ uint8_t s_sc[64];
    __shared__ uint8_t s_zc[64];
    if (tid == 0u) dst[0] = __float_as_uint(g);

    // Parallelize the 12 (zi x dd) SOAR-LS candidates across all 64 CTA threads:
    // tpb = 8 (HD<=128, max 2 cands/thr), 4 (HD=256, 3 cands/thr), 2 (HD=512, 6 cands/thr).
    const uint32_t tpb = (n_blks <= 8u) ? 8u : ((n_blks <= 16u) ? 4u : ((n_blks <= 32u) ? 2u : 1u));
    const uint32_t b   = tid / tpb;
    const uint32_t sub = tid - b * tpb;

    float    best_err  = 3.402823466e+38f;
    uint32_t best_cand = 999u;
    uint32_t best_sc   = 1u, best_zc = 0u;
    uint32_t bp_lo     = 0u, bp_hi   = 0u;
    bool     const_blk = false;

    if (b < n_blks) {
        const uint32_t d0 = b << 4u;
        const uint32_t d1 = min(d0 + 16u, head_dim);
        const uint32_t blen = d1 - d0;
        const float f_blen = static_cast<float>(blen);
        const float inv_blen = 1.0f / f_blen;
        float bx[16];
        float vmin = s_head[d0], vmax = s_head[d0], x_sum = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float v = (i < blen) ? s_head[d0 + i] : 0.0f;
            bx[i] = v;
            if (i < blen) {
                vmin = fminf(vmin, v);
                vmax = fmaxf(vmax, v);
                x_sum += v;
            }
        }
        const float x_mean = x_sum * inv_blen;
        const float mid = 0.5f * (vmin + vmax);
        if (!(vmax > vmin)) {
            const_blk = true;
            if (sub == 0u) {
                best_err  = 0.0f;
                best_cand = 0u;
                best_sc   = 0u;
                best_zc   = kv_f32_to_fp8_e4m3_signed(mid * inv_7g);
            }
        } else {
            const float z_inits[3] = { 0.0f, mid, x_mean };
            #pragma unroll 1
            for (uint32_t cand = sub; cand < 12u; cand += tpb) {
                const uint32_t zi = cand >> 2u;
                const int      dd = static_cast<int>(cand & 3u) - 1;
                const uint32_t zc0 = (zi == 0u) ? 0u : kv_f32_to_fp8_e4m3_signed(z_inits[zi] * inv_7g);
                const float zf0 = (zi == 0u) ? 0.0f : (g * 7.0f * kv_fp8_e4m3_signed_to_f32(zc0));
                float bmax = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    if (i < blen) bmax = fmaxf(bmax, fabsf(bx[i] - zf0));
                }
                if (!(bmax > 0.0f)) continue;
                const int base = static_cast<int>(kv_f32_to_fp8_e4m3_pos((bmax * inv_g) / 7.0f));
                const uint32_t ci = static_cast<uint32_t>(min(0x7E, max(1, base + dd)));
                const float sc = g * kv_fp8_e4m3_pos_to_f32(ci);
                const float inv = 1.0f / sc;
                uint32_t p_lo = 0u, p_hi = 0u;
                float q_sum = 0.0f, qq_sum = 0.0f, xq_sum = 0.0f;
                float loss = 0.0f, e_sum = 0.0f, eq_sum = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    if (i < blen) {
                        const float x = bx[i];
                        const int32_t q = kv_f32_to_e0m3_s32((x - zf0) * inv);
                        const uint32_t nb = kv_s32_to_e0m3_nib(q);
                        if (i < 8u) p_lo |= (nb << (i * 4u));
                        else        p_hi |= (nb << ((i - 8u) * 4u));
                        const float fq = static_cast<float>(q);
                        q_sum  += fq;
                        qq_sum  = fmaf(fq, fq, qq_sum);
                        xq_sum  = fmaf(x, fq, xq_sum);
                        const float e = x - fmaf(sc, fq, zf0);
                        loss   = fmaf(e, e, loss);
                        e_sum += e;
                        eq_sum = fmaf(e, fq, eq_sum);
                    }
                }
                if (loss < best_err) {
                    best_err = loss; best_cand = cand * 2u; best_sc = ci; best_zc = zc0;
                    bp_lo = p_lo; bp_hi = p_hi;
                }
                const float q_mean = q_sum * inv_blen;
                const float var_q = qq_sum - q_sum * q_mean;
                if (var_q > 1.0e-6f) {
                    const float sc_star = (xq_sum - x_sum * q_mean) / var_q;
                    if (sc_star > 0.0f) {
                        const uint32_t ls_sc = static_cast<uint32_t>(
                            min(0x7E, max(1, static_cast<int>(kv_f32_to_fp8_e4m3_pos(sc_star * inv_g)))));
                        const float lsc = g * kv_fp8_e4m3_pos_to_f32(ls_sc);
                        const float z_star = x_mean - lsc * q_mean;
                        const uint32_t ls_zc = kv_f32_to_fp8_e4m3_signed(z_star * inv_7g);
                        const float lzf = g * 7.0f * kv_fp8_e4m3_signed_to_f32(ls_zc);
                        // Exact O(1) residual MSE without storing qq[16] or re-looping 16 elements:
                        // sum (e - (ds*q + dz))^2 = loss + ds*(ds*qq_sum + 2*(dz*q_sum - eq_sum)) + dz*(blen*dz - 2*e_sum)
                        const float ds = lsc - sc;
                        const float dz = lzf - zf0;
                        const float err_ls = loss +
                            ds * fmaf(ds, qq_sum, 2.0f * fmaf(dz, q_sum, -eq_sum)) +
                            dz * fmaf(f_blen, dz, -2.0f * e_sum);
                        if (err_ls < best_err) {
                            best_err = err_ls; best_cand = cand * 2u + 1u; best_sc = ls_sc; best_zc = ls_zc;
                            bp_lo = p_lo; bp_hi = p_hi;
                        }
                    }
                }
            }
        }
    }
    // Unconditional warp-shuffle min-reduction across tpb contiguous lanes (same 32-lane warp).
    for (uint32_t mask = tpb >> 1u; mask > 0u; mask >>= 1u) {
        const float    o_err  = kv_rht_shfl_xor32(best_err, static_cast<int>(mask));
        const uint32_t o_cand = kv_shfl_xor32_u32(best_cand, static_cast<int>(mask));
        const uint32_t o_sc   = kv_shfl_xor32_u32(best_sc, static_cast<int>(mask));
        const uint32_t o_zc   = kv_shfl_xor32_u32(best_zc, static_cast<int>(mask));
        const uint32_t o_lo   = kv_shfl_xor32_u32(bp_lo, static_cast<int>(mask));
        const uint32_t o_hi   = kv_shfl_xor32_u32(bp_hi, static_cast<int>(mask));
        if (!const_blk && (o_err < best_err || (o_err == best_err && o_cand < best_cand))) {
            best_err = o_err; best_cand = o_cand;
            best_sc = o_sc; best_zc = o_zc;
            bp_lo = o_lo; bp_hi = o_hi;
        }
    }
    // Post-winner coordinate-descent + parallel 3x3 FP8 (sc, zc) neighbor polish across tpb lanes!
    {
        const uint32_t w_sc = best_sc;
        const uint32_t w_zc = best_zc;
        if (b < n_blks && !const_blk) {
            const uint32_t d0 = b << 4u;
            const uint32_t blen = min(16u, head_dim - d0);
            const float inv_blen = 1.0f / static_cast<float>(blen);
            float x_sum_l = 0.0f;
            for (uint32_t i = 0u; i < blen; ++i) x_sum_l += s_head[d0 + i];
            const float x_mean_l = x_sum_l * inv_blen;
            const uint32_t zs = w_zc & 0x80u;
            const int zm0 = static_cast<int>(w_zc & 0x7Fu);
            // 9 candidates: nb=0 is CD1 re-quant + re-OLS on winner, nb=1..8 are 3x3 FP8 neighbors!
            #pragma unroll 1
            for (uint32_t nb = sub; nb < 9u; nb += tpb) {
                uint32_t ci = w_sc;
                uint32_t zc = w_zc;
                bool ok = true;
                if (nb > 0u) {
                    const int kDs[8] = {-1, -1, -1,  0,  0,  1,  1,  1};
                    const int kDz[8] = {-1,  0,  1, -1,  1, -1,  0,  1};
                    ci = static_cast<uint32_t>(min(0x7E, max(1, static_cast<int>(w_sc) + kDs[nb - 1u])));
                    const int zm = zm0 + kDz[nb - 1u];
                    if (zm < 0 || zm > 0x7E) ok = false;
                    else zc = zs | static_cast<uint32_t>(zm);
                }
                if (!ok) continue;
                const float sc = g * kv_fp8_e4m3_pos_to_f32(ci);
                const float zf = g * 7.0f * kv_fp8_e4m3_signed_to_f32(zc);
                const float inv = 1.0f / sc;
                uint32_t p_lo = 0u, p_hi = 0u;
                float q_sum = 0.0f, qq_sum = 0.0f, xq_sum = 0.0f, err = 0.0f;
                for (uint32_t i = 0u; i < blen; ++i) {
                    const float x = s_head[d0 + i];
                    const int32_t q = kv_f32_to_e0m3_s32((x - zf) * inv);
                    const uint32_t nib = kv_s32_to_e0m3_nib(q);
                    if (i < 8u) p_lo |= (nib << (i * 4u));
                    else        p_hi |= (nib << ((i - 8u) * 4u));
                    const float fq = static_cast<float>(q);
                    q_sum += fq; qq_sum = fmaf(fq, fq, qq_sum); xq_sum = fmaf(x, fq, xq_sum);
                    const float e = x - fmaf(sc, fq, zf);
                    err = fmaf(e, e, err);
                }
                if (err < best_err) {
                    best_err = err; best_cand = 100u + nb * 2u; best_sc = ci; best_zc = zc;
                    bp_lo = p_lo; bp_hi = p_hi;
                }
                if (nb == 0u) {
                    const float q_mean = q_sum * inv_blen;
                    const float var_q  = qq_sum - q_sum * q_mean;
                    if (var_q > 1.0e-6f) {
                        const float sc_star = (xq_sum - x_sum_l * q_mean) / var_q;
                        if (sc_star > 0.0f) {
                            const uint32_t ls_sc = static_cast<uint32_t>(min(0x7E, max(1, static_cast<int>(kv_f32_to_fp8_e4m3_pos(sc_star * inv_g)))));
                            const float lsc = g * kv_fp8_e4m3_pos_to_f32(ls_sc);
                            const uint32_t ls_zc = kv_f32_to_fp8_e4m3_signed((x_mean_l - lsc * q_mean) * inv_7g);
                            const float lzf = g * 7.0f * kv_fp8_e4m3_signed_to_f32(ls_zc);
                            const float linv = 1.0f / lsc;
                            uint32_t q2_lo = 0u, q2_hi = 0u;
                            float err2 = 0.0f;
                            for (uint32_t i = 0u; i < blen; ++i) {
                                const float x = s_head[d0 + i];
                                const int32_t q = kv_f32_to_e0m3_s32((x - lzf) * linv);
                                const uint32_t nib = kv_s32_to_e0m3_nib(q);
                                if (i < 8u) q2_lo |= (nib << (i * 4u));
                                else        q2_hi |= (nib << ((i - 8u) * 4u));
                                const float e = x - fmaf(lsc, static_cast<float>(q), lzf);
                                err2 = fmaf(e, e, err2);
                            }
                            if (err2 < best_err) {
                                best_err = err2; best_cand = 101u; best_sc = ls_sc; best_zc = ls_zc;
                                bp_lo = q2_lo; bp_hi = q2_hi;
                            }
                        }
                    }
                }
            }
        }
        for (uint32_t mask = tpb >> 1u; mask > 0u; mask >>= 1u) {
            const float    o_err  = kv_rht_shfl_xor32(best_err, static_cast<int>(mask));
            const uint32_t o_cand = kv_shfl_xor32_u32(best_cand, static_cast<int>(mask));
            const uint32_t o_sc   = kv_shfl_xor32_u32(best_sc, static_cast<int>(mask));
            const uint32_t o_zc   = kv_shfl_xor32_u32(best_zc, static_cast<int>(mask));
            const uint32_t o_lo   = kv_shfl_xor32_u32(bp_lo, static_cast<int>(mask));
            const uint32_t o_hi   = kv_shfl_xor32_u32(bp_hi, static_cast<int>(mask));
            if (!const_blk && (o_err < best_err || (o_err == best_err && o_cand < best_cand))) {
                best_err = o_err; best_cand = o_cand;
                best_sc = o_sc; best_zc = o_zc;
                bp_lo = o_lo; bp_hi = o_hi;
            }
        }
    }
    if (b < n_blks && sub == 0u) {
        s_sc[b] = static_cast<uint8_t>(best_sc);
        s_zc[b] = static_cast<uint8_t>(best_zc);
        const uint32_t p_off = 1u + 2u * sc_w;
        dst[p_off + b * 2u] = bp_lo;
        if (b * 2u + 1u < dat_w) dst[p_off + b * 2u + 1u] = bp_hi;
    }
    __syncthreads();
    if (tid < sc_w) {
        uint32_t sw = 0u, zw = 0u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t b = tid * 4u + k;
            if (b < n_blks) {
                sw |= static_cast<uint32_t>(s_sc[b]) << (k * 8u);
                zw |= static_cast<uint32_t>(s_zc[b]) << (k * 8u);
            }
        }
        dst[1u + tid]        = sw;
        dst[1u + sc_w + tid] = zw;
    }
}

// Bit-identical to CPU TightAff INT5/INT6 V encoder (zero rotation, block size 16)
// Parallelized across all 64 CTA threads (tpb = 8/4/2/1 threads/block) with intra-warp shuffle OLS & packing!
template <int BITS>
__device__ __forceinline__ void kv_int56_cta_dev(
    const float* __restrict__ s_head, uint32_t* __restrict__ dst,
    uint32_t head_dim, uint32_t tid, float* __restrict__ s_red)
{
    static_assert(BITS == 5 || BITS == 6);
    constexpr int32_t kLevels = 1 << BITS;
    constexpr int32_t kHalf   = 1 << (BITS - 1);
    constexpr float kFLevels  = static_cast<float>(kLevels);
    constexpr float kInvLvl   = 1.0f / kFLevels;
    const uint32_t n_blks = (head_dim + 15u) >> 4u;
    const uint32_t sc_w   = (n_blks + 3u) >> 2u;
    const uint32_t lo_w   = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
    const uint32_t hi_w   = (BITS == 5) ? ((((head_dim + 7u) >> 3u) + 3u) >> 2u)
                                        : ((((head_dim + 3u) >> 2u) + 3u) >> 2u);

    __shared__ uint8_t  s_su[64];
    __shared__ int8_t   s_zi[64];
    __shared__ uint16_t s_hi16[64];

    const uint32_t tpb = (n_blks <= 8u) ? 8u : ((n_blks <= 16u) ? 4u : ((n_blks <= 32u) ? 2u : 1u));
    const uint32_t b   = tid / tpb;
    const uint32_t sub = tid & (tpb - 1u);
    const bool active  = (b < n_blks);
    const uint32_t d0  = b << 4u;
    const uint32_t blen = active ? min(16u, head_dim - d0) : 0u;
    const float inv_blen = active ? (1.0f / static_cast<float>(blen)) : 0.0f;

    float vmin = 3.402823466e+38f;
    float vmax = -3.402823466e+38f;
    float x_sum = 0.0f;
    if (active) {
        for (uint32_t i = sub; i < blen; i += tpb) {
            const float v = s_head[d0 + i];
            vmin = fminf(vmin, v);
            vmax = fmaxf(vmax, v);
            x_sum += v;
        }
    }
    for (uint32_t mask = tpb >> 1u; mask > 0u; mask >>= 1u) {
        vmin  = fminf(vmin,  kv_rht_shfl_xor32(vmin,  static_cast<int>(mask)));
        vmax  = fmaxf(vmax,  kv_rht_shfl_xor32(vmax,  static_cast<int>(mask)));
        x_sum += kv_rht_shfl_xor32(x_sum, static_cast<int>(mask));
    }
    const float x_mean = x_sum * inv_blen;
    float my_sc = 0.0f;
    float my_zf = active ? (0.5f * (vmin + vmax)) : 0.0f;
    const bool non_const = active && (vmax > vmin);
    if (non_const) my_sc = (vmax - vmin) * kInvLvl;
    #pragma unroll 1
    for (int it = 0; it < 4; ++it) {
        const float inv = (non_const && my_sc > 1.0e-30f) ? (1.0f / my_sc) : 0.0f;
        float q_sum = 0.0f, qq_sum = 0.0f, xq_sum = 0.0f;
        if (non_const) {
            for (uint32_t i = sub; i < blen; i += tpb) {
                const float v = s_head[d0 + i];
                const int32_t qi = max(-kHalf, min(kHalf - 1, static_cast<int32_t>(floorf((v - my_zf) * inv))));
                const float fq = static_cast<float>(qi) + 0.5f;
                q_sum += fq;
                qq_sum = fmaf(fq, fq, qq_sum);
                xq_sum = fmaf(v, fq, xq_sum);
            }
        }
        for (uint32_t mask = tpb >> 1u; mask > 0u; mask >>= 1u) {
            q_sum  += kv_rht_shfl_xor32(q_sum,  static_cast<int>(mask));
            qq_sum += kv_rht_shfl_xor32(qq_sum, static_cast<int>(mask));
            xq_sum += kv_rht_shfl_xor32(xq_sum, static_cast<int>(mask));
        }
        if (non_const) {
            const float q_mean = q_sum * inv_blen;
            const float var_q = qq_sum - q_sum * q_mean;
            if (var_q > 1.0e-6f) {
                const float sc_new = (xq_sum - x_sum * q_mean) / var_q;
                if (sc_new > 1.0e-30f) {
                    my_sc = sc_new;
                    my_zf = x_mean - my_sc * q_mean;
                }
            }
        }
    }
    // Warp-shuffle reduction for both gs_max & gz_max (replaces 12 __syncthreads() with 1!)
    float gs_w = (active && sub == 0u) ? my_sc : 0.0f;
    float gz_w = (active && sub == 0u) ? fabsf(my_zf) : 0.0f;
    gs_w = fmaxf(gs_w, kv_rht_shfl_xor32(gs_w, 16)); gz_w = fmaxf(gz_w, kv_rht_shfl_xor32(gz_w, 16));
    gs_w = fmaxf(gs_w, kv_rht_shfl_xor32(gs_w, 8));  gz_w = fmaxf(gz_w, kv_rht_shfl_xor32(gz_w, 8));
    gs_w = fmaxf(gs_w, kv_rht_shfl_xor32(gs_w, 4));  gz_w = fmaxf(gz_w, kv_rht_shfl_xor32(gz_w, 4));
    gs_w = fmaxf(gs_w, kv_rht_shfl_xor32(gs_w, 2));  gz_w = fmaxf(gz_w, kv_rht_shfl_xor32(gz_w, 2));
    gs_w = fmaxf(gs_w, kv_rht_shfl_xor32(gs_w, 1));  gz_w = fmaxf(gz_w, kv_rht_shfl_xor32(gz_w, 1));
    if ((tid & 31u) == 0u) {
        s_red[(tid >> 5u) * 2u + 0u] = gs_w;
        s_red[(tid >> 5u) * 2u + 1u] = gz_w;
    }
    __syncthreads();
    const float gs_max = fmaxf(s_red[0], s_red[2]);
    const float gz_max = fmaxf(s_red[1], s_red[3]);

    const uint32_t gs_h = kv_f32_to_f16(gs_max * kFLevels);
    const uint32_t gz_h = kv_f32_to_f16(gz_max);
    if (tid == 0u) dst[0] = (gs_h & 0xFFFFu) | ((gz_h & 0xFFFFu) << 16u);
    const float gs_f = kv_f16_to_f32(static_cast<uint16_t>(gs_h)) * kInvLvl;
    const float gz_f = kv_f16_to_f32(static_cast<uint16_t>(gz_h));
    const float inv_gs = (gs_f > 0.0f) ? (255.0f / gs_f) : 0.0f;
    const float inv_gz = (gz_f > 0.0f) ? (127.0f / gz_f) : 0.0f;

    const int32_t su_i = (active && gs_f > 0.0f) ? max(0, min(255, __float2int_rn(my_sc * inv_gs))) : 0;
    const float sc_q   = gs_f * (static_cast<float>(su_i) * (1.0f / 255.0f));
    const float inv_q  = (sc_q > 1.0e-30f) ? (1.0f / sc_q) : 0.0f;
    float zf_adj = my_zf;
    {
        float q_sum_r = 0.0f;
        if (active && sc_q > 1.0e-30f && gz_f > 0.0f) {
            for (uint32_t i = sub; i < blen; i += tpb) {
                const int32_t qi = max(-kHalf, min(kHalf - 1, static_cast<int32_t>(floorf((s_head[d0 + i] - my_zf) * inv_q))));
                q_sum_r += static_cast<float>(qi) + 0.5f;
            }
        }
        for (uint32_t mask = tpb >> 1u; mask > 0u; mask >>= 1u) {
            q_sum_r += kv_rht_shfl_xor32(q_sum_r, static_cast<int>(mask));
        }
        if (active && sc_q > 1.0e-30f && gz_f > 0.0f) {
            zf_adj = (x_sum - sc_q * q_sum_r) * inv_blen;
        }
    }
    const int32_t zi_i = (active && gz_f > 0.0f) ? max(-127, min(127, __float2int_rn(zf_adj * inv_gz))) : 0;
    const float zf_q   = gz_f * (static_cast<float>(zi_i) * (1.0f / 127.0f));
    uint32_t lo_a = 0u, lo_b = 0u, hi_w_val = 0u;
    if (active) {
        for (uint32_t i = sub; i < blen; i += tpb) {
            const int32_t qi = (sc_q > 1.0e-30f)
                ? max(-kHalf, min(kHalf - 1, static_cast<int32_t>(floorf((s_head[d0 + i] - zf_q) * inv_q))))
                : 0;
            const uint32_t u = static_cast<uint32_t>(qi + kHalf);
            if (i < 8u) lo_a |= (u & 0x0Fu) << (i * 4u);
            else        lo_b |= (u & 0x0Fu) << ((i - 8u) * 4u);
            if constexpr (BITS == 5) {
                hi_w_val |= ((u >> 4u) & 0x01u) << i;
            } else {
                hi_w_val |= ((u >> 4u) & 0x03u) << (i * 2u);
            }
        }
    }
    for (uint32_t mask = tpb >> 1u; mask > 0u; mask >>= 1u) {
        lo_a     |= kv_shfl_xor32_u32(lo_a,     static_cast<int>(mask));
        lo_b     |= kv_shfl_xor32_u32(lo_b,     static_cast<int>(mask));
        hi_w_val |= kv_shfl_xor32_u32(hi_w_val, static_cast<int>(mask));
    }
    if (active && sub == 0u) {
        s_su[b] = static_cast<uint8_t>(su_i);
        s_zi[b] = static_cast<int8_t>(zi_i);
        const uint32_t lo_off = 1u + 2u * sc_w;
        dst[lo_off + b * 2u] = lo_a;
        if (b * 2u + 1u < lo_w) dst[lo_off + b * 2u + 1u] = lo_b;
        if constexpr (BITS == 6) {
            dst[lo_off + lo_w + b] = hi_w_val;
        } else {
            s_hi16[b] = static_cast<uint16_t>(hi_w_val);
        }
    }
    __syncthreads();
    if (tid < sc_w) {
        uint32_t sw = 0u, zw = 0u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t b = tid * 4u + k;
            if (b < n_blks) {
                sw |= static_cast<uint32_t>(s_su[b]) << (k * 8u);
                zw |= (static_cast<uint32_t>(static_cast<uint8_t>(s_zi[b]))) << (k * 8u);
            }
        }
        dst[1u + tid]        = sw;
        dst[1u + sc_w + tid] = zw;
    }
    if constexpr (BITS == 5) {
        const uint32_t hi_off = 1u + 2u * sc_w + lo_w;
        for (uint32_t w = tid; w < hi_w; w += 64u) {
            const uint32_t b0 = w * 2u;
            const uint32_t v0 = (b0 < n_blks) ? static_cast<uint32_t>(s_hi16[b0]) : 0u;
            const uint32_t v1 = (b0 + 1u < n_blks) ? static_cast<uint32_t>(s_hi16[b0 + 1u]) : 0u;
            dst[hi_off + w] = v0 | (v1 << 16u);
        }
    }
}

// Bit-identical to CPU Option A: Shared-2P Rescaled E0M3 INT4 V (bijective radix 15, 225 levels, max_q=112/15)
__device__ __forceinline__ void kv_int4_2p_cta_dev(
    const float* __restrict__ s_head, uint32_t* __restrict__ dst,
    uint32_t head_dim, uint32_t tid, float* __restrict__ s_red)
{
    constexpr float kRadix = 15.0f;
    constexpr float kInvRadix = 1.0f / 15.0f;
    constexpr float kMaxQ = 112.0f / 15.0f;
    const uint32_t n_blks = (head_dim + 15u) >> 4u;
    const uint32_t sc_w   = (n_blks + 3u) >> 2u;
    const uint32_t dat_w  = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
    const uint32_t tot_w  = 1u + sc_w + 2u * dat_w;

    float am = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += 64u) am = fmaxf(am, fabsf(s_head[d]));
    s_red[tid] = am;
    __syncthreads();
    for (uint32_t st = 32u; st > 0u; st >>= 1u) {
        if (tid < st) s_red[tid] = fmaxf(s_red[tid], s_red[tid + st]);
        __syncthreads();
    }
    const float head_amax = s_red[0];
    if (!(head_amax > 0.0f)) {
        for (uint32_t w = tid; w < tot_w; w += 64u) dst[w] = 0u;
        return;
    }
    const float g = head_amax / (448.0f * kMaxQ);
    const float inv_g = 1.0f / g;
    __shared__ uint8_t s_sc[64];
    if (tid == 0u) dst[0] = __float_as_uint(g);
    if (tid < n_blks) {
        const uint32_t d0 = tid << 4u;
        const uint32_t d1 = min(d0 + 16u, head_dim);
        const uint32_t blen = d1 - d0;
        float bmax = 0.0f;
        float bx[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float v = (i < blen) ? s_head[d0 + i] : 0.0f;
            bx[i] = v;
            bmax = fmaxf(bmax, fabsf(v));
        }
        uint32_t best_sc = 0u;
        uint32_t bp0_lo = 0u, bp0_hi = 0u, bp1_lo = 0u, bp1_hi = 0u;
        if (bmax > 0.0f) {
            const int base = static_cast<int>(kv_f32_to_fp8_e4m3_pos((bmax * inv_g) / kMaxQ));
            float best_err = 3.402823466e+38f;
            best_sc = static_cast<uint32_t>(min(0x7E, max(1, base)));
            for (int dd = 0; dd <= 3; ++dd) {
                const uint32_t ci = static_cast<uint32_t>(min(0x7E, max(1, base + dd)));
                const float sc = g * kv_fp8_e4m3_pos_to_f32(ci);
                const float inv = 1.0f / sc;
                uint32_t p0_lo = 0u, p0_hi = 0u, p1_lo = 0u, p1_hi = 0u;
                float loss = 0.0f, num = 0.0f, den = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    if (i < blen) {
                        const float x = bx[i];
                        const float u = x * inv;
                        const int32_t q0 = kv_f32_to_e0m3_s32(u);
                        const int32_t q1 = kv_f32_to_e0m3_s32((u - static_cast<float>(q0)) * kRadix);
                        const uint32_t n0 = kv_s32_to_e0m3_nib(q0);
                        const uint32_t n1 = kv_s32_to_e0m3_nib(q1);
                        if (i < 8u) { p0_lo |= (n0 << (i * 4u)); p1_lo |= (n1 << (i * 4u)); }
                        else        { p0_hi |= (n0 << ((i - 8u) * 4u)); p1_hi |= (n1 << ((i - 8u) * 4u)); }
                        const float qt = static_cast<float>(q0) + kInvRadix * static_cast<float>(q1);
                        const float e = x - sc * qt;
                        loss = fmaf(e, e, loss);
                        num  = fmaf(x, qt, num);
                        den  = fmaf(qt, qt, den);
                    }
                }
                if (!(den > 0.0f)) continue;
                if (loss < best_err) {
                    best_err = loss; best_sc = ci;
                    bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = p1_lo; bp1_hi = p1_hi;
                }
                if (num > 0.0f) {
                    const uint32_t ls = kv_f32_to_fp8_e4m3_pos((num / den) * inv_g);
                    if (ls > 0u && ls != ci) {
                        const float lsc = g * kv_fp8_e4m3_pos_to_f32(ls);
                        const float de = lsc - sc;
                        const float err_ls = loss + de * (de * den + 2.0f * (sc * den - num));
                        if (err_ls < best_err) {
                            best_err = err_ls; best_sc = ls;
                            bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = p1_lo; bp1_hi = p1_hi;
                        }
                    }
                }
            }
        }
        s_sc[tid] = static_cast<uint8_t>(best_sc);
        const uint32_t w0 = tid << 1u;
        if (w0 < dat_w)      { dst[1u + sc_w + w0] = bp0_lo; dst[1u + sc_w + dat_w + w0] = bp1_lo; }
        if (w0 + 1u < dat_w) { dst[1u + sc_w + w0 + 1u] = bp0_hi; dst[1u + sc_w + dat_w + w0 + 1u] = bp1_hi; }
    }
    __syncthreads();
    for (uint32_t w = tid; w < sc_w; w += 64u) {
        uint32_t pk = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t b = (w << 2u) + k;
            if (b < n_blks) pk |= static_cast<uint32_t>(s_sc[b]) << (k * 8u);
        }
        dst[1u + w] = pk;
    }
}

// Bit-identical to CPU Option B: Joint-2P Independent-Scale Rescaled E0M3 INT4 V
__device__ __forceinline__ void kv_int4_j2p_cta_dev(
    const float* __restrict__ s_head, uint32_t* __restrict__ dst,
    uint32_t head_dim, uint32_t tid, float* __restrict__ s_red)
{
    const uint32_t n_blks = (head_dim + 15u) >> 4u;
    const uint32_t sc_w   = (n_blks + 3u) >> 2u;
    const uint32_t dat_w  = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
    const uint32_t tot_w  = 1u + 2u * sc_w + 2u * dat_w;

    float am = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += 64u) am = fmaxf(am, fabsf(s_head[d]));
    s_red[tid] = am;
    __syncthreads();
    for (uint32_t st = 32u; st > 0u; st >>= 1u) {
        if (tid < st) s_red[tid] = fmaxf(s_red[tid], s_red[tid + st]);
        __syncthreads();
    }
    const float head_amax = s_red[0];
    if (!(head_amax > 0.0f)) {
        for (uint32_t w = tid; w < tot_w; w += 64u) dst[w] = 0u;
        return;
    }
    const float g = head_amax / (448.0f * 7.0f);
    const float inv_g = 1.0f / g;
    __shared__ uint8_t s_sc0[64];
    __shared__ uint8_t s_sc1[64];
    if (tid == 0u) dst[0] = __float_as_uint(g);
    if (tid < n_blks) {
        const uint32_t d0 = tid << 4u;
        const uint32_t d1 = min(d0 + 16u, head_dim);
        const uint32_t blen = d1 - d0;
        float bmax = 0.0f;
        float bx[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float v = (i < blen) ? s_head[d0 + i] : 0.0f;
            bx[i] = v;
            bmax = fmaxf(bmax, fabsf(v));
        }
        uint32_t best_s0 = 0u, best_s1 = 0u;
        uint32_t bp0_lo = 0u, bp0_hi = 0u, bp1_lo = 0u, bp1_hi = 0u;
        if (bmax > 0.0f) {
            const int base0 = static_cast<int>(kv_f32_to_fp8_e4m3_pos((bmax * inv_g) / 7.0f));
            float best_err = 3.402823466e+38f;
            best_s0 = static_cast<uint32_t>(min(0x7E, max(1, base0)));
            const int kD0[4] = {-1, 0, 1, 2};
            const int kD1[2] = {0, 2};
            for (int k0 = 0; k0 < 4; ++k0) {
                const uint32_t ci0 = static_cast<uint32_t>(min(0x7E, max(1, base0 + kD0[k0])));
                const float sc0 = g * kv_fp8_e4m3_pos_to_f32(ci0);
                const float inv0 = 1.0f / sc0;
                uint32_t p0_lo = 0u, p0_hi = 0u;
                float r1[16], r1_max = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    if (i < blen) {
                        const int32_t q0 = kv_f32_to_e0m3_s32(bx[i] * inv0);
                        const uint32_t n0 = kv_s32_to_e0m3_nib(q0);
                        if (i < 8u) p0_lo |= (n0 << (i * 4u));
                        else        p0_hi |= (n0 << ((i - 8u) * 4u));
                        const float rv = bx[i] - static_cast<float>(q0) * sc0;
                        r1[i] = rv;
                        r1_max = fmaxf(r1_max, fabsf(rv));
                    } else {
                        r1[i] = 0.0f;
                    }
                }
                if (!(r1_max > 0.0f)) {
                    best_err = 0.0f; best_s0 = ci0; best_s1 = 0u;
                    bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = 0u; bp1_hi = 0u;
                    break;
                }
                const int base1 = static_cast<int>(kv_f32_to_fp8_e4m3_pos((r1_max * 16.0f * inv_g) / 7.0f));
                for (int k1 = 0; k1 < 2; ++k1) {
                    const uint32_t ci1 = static_cast<uint32_t>(min(0x7E, max(1, base1 + kD1[k1])));
                    const float sc1 = g * kv_fp8_e4m3_pos_to_f32(ci1) * 0.0625f;
                    const float inv1 = 1.0f / sc1;
                    uint32_t p1_lo = 0u, p1_hi = 0u;
                    float loss = 0.0f, num = 0.0f, den = 0.0f;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        if (i < blen) {
                            const int32_t q1 = kv_f32_to_e0m3_s32(r1[i] * inv1);
                            const uint32_t n1 = kv_s32_to_e0m3_nib(q1);
                            if (i < 8u) p1_lo |= (n1 << (i * 4u));
                            else        p1_hi |= (n1 << ((i - 8u) * 4u));
                            const float fq1 = static_cast<float>(q1);
                            const float e = r1[i] - sc1 * fq1;
                            loss = fmaf(e, e, loss);
                            num  = fmaf(r1[i], fq1, num);
                            den  = fmaf(fq1, fq1, den);
                        }
                    }
                    if (!(den > 0.0f)) continue;
                    if (loss < best_err) {
                        best_err = loss; best_s0 = ci0; best_s1 = ci1;
                        bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = p1_lo; bp1_hi = p1_hi;
                    }
                    if (num > 0.0f) {
                        const uint32_t ls1 = kv_f32_to_fp8_e4m3_pos((num / den) * 16.0f * inv_g);
                        if (ls1 > 0u && ls1 != ci1) {
                            const float lsc1 = g * kv_fp8_e4m3_pos_to_f32(ls1) * 0.0625f;
                            const float de = lsc1 - sc1;
                            const float err_ls = loss + de * (de * den + 2.0f * (sc1 * den - num));
                            if (err_ls < best_err) {
                                best_err = err_ls; best_s0 = ci0; best_s1 = ls1;
                                bp0_lo = p0_lo; bp0_hi = p0_hi; bp1_lo = p1_lo; bp1_hi = p1_hi;
                            }
                        }
                    }
                }
            }
        }
        s_sc0[tid] = static_cast<uint8_t>(best_s0);
        s_sc1[tid] = static_cast<uint8_t>(best_s1);
        const uint32_t w0 = tid << 1u;
        const uint32_t p0_base = 1u + 2u * sc_w;
        if (w0 < dat_w)      { dst[p0_base + w0] = bp0_lo; dst[p0_base + dat_w + w0] = bp1_lo; }
        if (w0 + 1u < dat_w) { dst[p0_base + w0 + 1u] = bp0_hi; dst[p0_base + dat_w + w0 + 1u] = bp1_hi; }
    }
    __syncthreads();
    for (uint32_t w = tid; w < sc_w; w += 64u) {
        uint32_t pk0 = 0u, pk1 = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t b = (w << 2u) + k;
            if (b < n_blks) {
                pk0 |= static_cast<uint32_t>(s_sc0[b]) << (k * 8u);
                pk1 |= static_cast<uint32_t>(s_sc1[b]) << (k * 8u);
            }
        }
        dst[1u + w] = pk0;
        dst[1u + sc_w + w] = pk1;
    }
}

// KPC Page-0 BOS sink helpers (all sk4/sk5/sk6 use 6-bit per-channel K, 28*HD B/page;
// token 0 lives alone in Page 0 -> exact FP16 zp with sc=0; tokens 1..32 live in Page 1, etc.)
__device__ __forceinline__ uint32_t kv_kpc_tok_page_dev(uint32_t tok) {
    return (tok == 0u) ? 0u : (((tok - 1u) >> 5u) + 1u);
}
__device__ __forceinline__ uint32_t kv_kpc_tok_slot_dev(uint32_t tok) {
    return (tok == 0u) ? 0u : ((tok - 1u) & 31u);
}
__device__ __forceinline__ uint32_t kv_kpc_page_t0_dev(uint32_t pg) {
    return (pg == 0u) ? 0u : (((pg - 1u) << 5u) + 1u);
}
__device__ __forceinline__ uint32_t kv_kpc_page_len_dev(uint32_t pg) {
    return (pg == 0u) ? 1u : 32u;
}
__device__ __forceinline__ uint32_t kv_kpc_page_bytes_dev(uint32_t head_dim) {
    return head_dim * 28u;
}
__device__ __forceinline__ uint32_t kv_shfl32_u32(uint32_t v, int src_lane) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__shfl(static_cast<int>(v), src_lane, 32));
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane);
#endif
}
__device__ __forceinline__ void kv_syncwarp32() {
#if defined(__CUDA_ARCH__)
    __syncwarp();
#endif
}
__device__ __forceinline__ int32_t kv_dp4a_s8s8(uint32_t a, uint32_t b, int32_t acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int32_t out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(acc));
    return out;
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), acc, false);
#else
    int32_t r = acc;
    r += static_cast<int32_t>(static_cast<int8_t>(a & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>(b & 0xFFu));
    r += static_cast<int32_t>(static_cast<int8_t>((a >> 8u) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 8u) & 0xFFu));
    r += static_cast<int32_t>(static_cast<int8_t>((a >> 16u) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 16u) & 0xFFu));
    r += static_cast<int32_t>(static_cast<int8_t>((a >> 24u) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 24u) & 0xFFu));
    return r;
#endif
}
__device__ __forceinline__ int32_t kv_dp4a_u8s8(uint32_t u, uint32_t s, int32_t acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int32_t out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(u), "r"(s), "r"(acc));
    return out;
#else
    int32_t r = acc;
    r += static_cast<int32_t>(u & 0xFFu) * static_cast<int32_t>(static_cast<int8_t>(s & 0xFFu));
    r += static_cast<int32_t>((u >> 8u) & 0xFFu) * static_cast<int32_t>(static_cast<int8_t>((s >> 8u) & 0xFFu));
    r += static_cast<int32_t>((u >> 16u) & 0xFFu) * static_cast<int32_t>(static_cast<int8_t>((s >> 16u) & 0xFFu));
    r += static_cast<int32_t>((u >> 24u) & 0xFFu) * static_cast<int32_t>(static_cast<int8_t>((s >> 24u) & 0xFFu));
    return r;
#endif
}
__device__ __forceinline__ float kv_rht32_warp_fwd(float v, uint32_t d, uint32_t lane) {
    if (kv_i4r_sign_bit(d)) v = -v;
    #pragma unroll
    for (uint32_t st = 1u; st < 32u; st <<= 1u) {
        const float o = kv_rht_shfl_xor32(v, static_cast<int>(st));
        v = ((lane & st) != 0u) ? (o - v) : (v + o);
    }
    return v * 0.17677669529663688f;
}
__device__ __forceinline__ uint32_t kv_pack_byte_ch4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t ch) {
#if defined(__CUDA_ARCH__)
    const uint32_t sel = ch | ((4u + ch) << 4u);
    const uint32_t p01 = __byte_perm(w0, w1, sel);
    const uint32_t p23 = __byte_perm(w2, w3, sel);
    return __byte_perm(p01, p23, 0x5410u);
#else
    const uint32_t sh = ch * 8u;
    return ((w0 >> sh) & 0xFFu) | (((w1 >> sh) & 0xFFu) << 8u) |
           (((w2 >> sh) & 0xFFu) << 16u) | (((w3 >> sh) & 0xFFu) << 24u);
#endif
}
// Branchless SWAR 8-token 6-bit K unpack: (lo_w, h16) -> u03=[u3,u2,u1,u0], u47=[u7,u6,u5,u4] (u in [0..63])
__device__ __forceinline__ void kv_kpc_k_unpack8_u8(uint32_t lo_w, uint32_t h16,
                                                    uint32_t& u03, uint32_t& u47) {
    const uint32_t lo_ev = lo_w & 0x0F0F0F0Fu;
    const uint32_t lo_od = (lo_w >> 4u) & 0x0F0F0F0Fu;
#if defined(__CUDA_ARCH__)
    const uint32_t l03 = __byte_perm(lo_ev, lo_od, 0x5140u);
    const uint32_t l47 = __byte_perm(lo_ev, lo_od, 0x7362u);
#else
    const uint32_t l03 = (lo_ev & 0x000000FFu) | ((lo_od & 0x000000FFu) << 8u) |
                         ((lo_ev & 0x0000FF00u) << 8u) | ((lo_od & 0x0000FF00u) << 16u);
    const uint32_t l47 = ((lo_ev >> 16u) & 0x000000FFu) | (((lo_od >> 16u) & 0x000000FFu) << 8u) |
                         ((lo_ev >> 8u) & 0x00FF0000u) | (lo_od & 0xFF000000u);
#endif
    const uint32_t h0 = h16 & 0xFFu;
    const uint32_t h4 = (h16 >> 8u) & 0xFFu;
    u03 = l03 | (((h0 & 0x33u) * 0x00010010u) & 0x00300030u)
              | (((h0 & 0xCCu) * 0x00400400u) & 0x30003000u);
    u47 = l47 | (((h4 & 0x33u) * 0x00010010u) & 0x00300030u)
              | (((h4 & 0xCCu) * 0x00400400u) & 0x30003000u);
}

// Branchless SWAR 4-element signed KPC V unpack (VBITS in {4,5,6}) -> packed int8x4
template <uint32_t VBITS>
__device__ __forceinline__ uint32_t kv_kpc_v_unpack4_i8(uint32_t lo16, uint32_t hi_bits) {
    if constexpr (VBITS == 4u) {
        const uint32_t t = (lo16 & 0x00FFu) | ((lo16 & 0xFF00u) << 8u);
        const uint32_t u = (t & 0x000F000Fu) | ((t & 0x00F000F0u) << 4u);
        return (u & 0x07070707u) | (((u ^ 0x08080808u) & 0x08080808u) * 0x1Fu);
    } else if constexpr (VBITS == 5u) {
        return kv_int56_unpack4_swar<true>(lo16, hi_bits);
    } else {
        return kv_int56_unpack4_swar<false>(lo16, hi_bits);
    }
}

// Zero-barrier, zero-SMEM warp-shuffle RHT-32 + register-resident LS-quant + shuffle/ballot bit-pack for KPC V!
// Requires head_dim >= 32 && (head_dim & 31) == 0 && (bdim & 31) == 0.
template <uint32_t VBITS, bool DO_RHT>
__device__ __forceinline__ void kv_store_kpc_v_warp_dev(const float* src, uint32_t* dst,
                                                        uint32_t head_dim, uint32_t tid, uint32_t bdim) {
    static_assert(VBITS == 4u || VBITS == 5u || VBITS == 6u);
    constexpr int kHalf = (1 << (VBITS - 1u));
    constexpr int kQMax = kHalf - 1;
    const uint32_t n_blks  = head_dim >> 5u;
    const uint32_t sc_w    = ((n_blks * 2u) + 3u) >> 2u;
    const uint32_t lo_w    = head_dim >> 3u;
    const uint32_t n_warps = bdim >> 5u;
    const uint32_t warp    = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    uint16_t* sc_dst = reinterpret_cast<uint16_t*>(dst);
    uint32_t* lo_dst = dst + sc_w;
    uint32_t* hi_dst = lo_dst + lo_w;

    for (uint32_t b = warp; b < n_blks; b += n_warps) {
        const uint32_t d = (b << 5u) + lane;
        float x = src[d];
        if constexpr (DO_RHT) {
            if (kv_i4r_sign_bit(d)) x = -x;
            #pragma unroll
            for (int mask = 1; mask < 32; mask <<= 1) {
                const float peer = kv_rht_shfl_xor32(x, mask);
                x = (lane & static_cast<uint32_t>(mask)) ? (peer - x) : (x + peer);
            }
            x *= 0.17677669529663688f;
        }

        float amax = fabsf(x);
        amax = fmaxf(amax, kv_rht_shfl_xor32(amax, 16));
        amax = fmaxf(amax, kv_rht_shfl_xor32(amax, 8));
        amax = fmaxf(amax, kv_rht_shfl_xor32(amax, 4));
        amax = fmaxf(amax, kv_rht_shfl_xor32(amax, 2));
        amax = fmaxf(amax, kv_rht_shfl_xor32(amax, 1));

        uint16_t sc_h = kv_f32_to_f16(amax / static_cast<float>(kQMax));
        float sc = kv_f16_to_f32(sc_h);
        int qi = 0;
        if (sc > 0.0f) {
            const float inv0 = 1.0f / sc;
            qi = min(kQMax, max(-kQMax, __float2int_rn(x * inv0)));
            const float qf = static_cast<float>(qi);
            float qq = qf * qf;
            float xq = x * qf;
            qq += kv_rht_shfl_xor32(qq, 16); xq += kv_rht_shfl_xor32(xq, 16);
            qq += kv_rht_shfl_xor32(qq, 8);  xq += kv_rht_shfl_xor32(xq, 8);
            qq += kv_rht_shfl_xor32(qq, 4);  xq += kv_rht_shfl_xor32(xq, 4);
            qq += kv_rht_shfl_xor32(qq, 2);  xq += kv_rht_shfl_xor32(xq, 2);
            qq += kv_rht_shfl_xor32(qq, 1);  xq += kv_rht_shfl_xor32(xq, 1);

            if (qq > 0.0f && xq > 0.0f) {
                const uint16_t ls_h = kv_f32_to_f16(xq / qq);
                const float sc_ls = kv_f16_to_f32(ls_h);
                if (sc_ls > 0.0f && ls_h != sc_h && amax <= (static_cast<float>(kQMax) + 0.5f) * sc_ls) {
                    const float inv_ls = 1.0f / sc_ls;
                    const int qi_ls = min(kQMax, max(-kQMax, __float2int_rn(x * inv_ls)));
                    const float d0e = x - sc * qf;
                    const float d1e = x - sc_ls * static_cast<float>(qi_ls);
                    float e0 = d0e * d0e;
                    float e1 = d1e * d1e;
                    e0 += kv_rht_shfl_xor32(e0, 16); e1 += kv_rht_shfl_xor32(e1, 16);
                    e0 += kv_rht_shfl_xor32(e0, 8);  e1 += kv_rht_shfl_xor32(e1, 8);
                    e0 += kv_rht_shfl_xor32(e0, 4);  e1 += kv_rht_shfl_xor32(e1, 4);
                    e0 += kv_rht_shfl_xor32(e0, 2);  e1 += kv_rht_shfl_xor32(e1, 2);
                    e0 += kv_rht_shfl_xor32(e0, 1);  e1 += kv_rht_shfl_xor32(e1, 1);
                    if (e1 < e0) {
                        sc_h = ls_h;
                        qi   = qi_ls;
                    }
                }
            }
        }
        const uint32_t u = static_cast<uint32_t>(qi + kHalf);

        uint32_t lo_pk = u & 0x0Fu;
        lo_pk |= (kv_shfl_xor32_u32(lo_pk, 1) << 4u);
        lo_pk |= (kv_shfl_xor32_u32(lo_pk, 2) << 8u);
        lo_pk |= (kv_shfl_xor32_u32(lo_pk, 4) << 16u);
        if ((lane & 7u) == 0u) lo_dst[(b << 2u) + (lane >> 3u)] = lo_pk;

        if constexpr (VBITS == 5u) {
#if defined(__CUDA_ARCH__)
            const uint32_t hi_pk = __ballot_sync(0xFFFFFFFFu, ((u >> 4u) & 1u) != 0u);
#else
            uint32_t hi_pk = (u >> 4u) & 1u;
            hi_pk |= (kv_shfl_xor32_u32(hi_pk, 1) << 1u);
            hi_pk |= (kv_shfl_xor32_u32(hi_pk, 2) << 2u);
            hi_pk |= (kv_shfl_xor32_u32(hi_pk, 4) << 4u);
            hi_pk |= (kv_shfl_xor32_u32(hi_pk, 8) << 8u);
            hi_pk |= (kv_shfl_xor32_u32(hi_pk, 16) << 16u);
#endif
            if (lane == 0u) hi_dst[b] = hi_pk;
        } else if constexpr (VBITS == 6u) {
            uint32_t hi_pk = (u >> 4u) & 3u;
            hi_pk |= (kv_shfl_xor32_u32(hi_pk, 1) << 2u);
            hi_pk |= (kv_shfl_xor32_u32(hi_pk, 2) << 4u);
            hi_pk |= (kv_shfl_xor32_u32(hi_pk, 4) << 8u);
            hi_pk |= (kv_shfl_xor32_u32(hi_pk, 8) << 16u);
            if ((lane & 15u) == 0u) hi_dst[(b << 1u) + (lane >> 4u)] = hi_pk;
        }

        if (lane == 0u) {
            sc_dst[b] = sc_h;
            if ((n_blks & 1u) != 0u && b + 1u == n_blks) sc_dst[b + 1u] = 0u;
        }
    }
}

template <uint32_t VBITS>
__device__ __forceinline__ void kv_store_kpc_v_cta_dev(const float* s_vec, uint32_t* dst,
                                                       uint32_t head_dim, uint32_t tid) {
    constexpr int kHalf = (1 << (VBITS - 1u));
    constexpr int kQMax = kHalf - 1;
    __shared__ uint16_t s_sc[16];
    __shared__ float    s_inv[16];
    const uint32_t n_blks = (head_dim + 31u) >> 5u;
    const uint32_t sc_w   = ((n_blks * 2u) + 3u) >> 2u;
    const uint32_t lo_w   = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
    const uint32_t tpb = (n_blks <= 2u) ? 32u : ((n_blks <= 4u) ? 16u : ((n_blks <= 8u) ? 8u : 4u));
    const uint32_t b   = tid / tpb;
    const uint32_t sub = tid & (tpb - 1u);
    float amax = 0.0f;
    if (b < n_blks) {
        const uint32_t d0 = b << 5u;
        const uint32_t d1 = min(d0 + 32u, head_dim);
        for (uint32_t d = d0 + sub; d < d1; d += tpb) amax = fmaxf(amax, fabsf(s_vec[d]));
    }
    for (uint32_t m = tpb >> 1u; m > 0u; m >>= 1u) {
        amax = fmaxf(amax, kv_rht_shfl_xor32(amax, static_cast<int>(m)));
    }
    uint16_t sc_h = kv_f32_to_f16(amax / static_cast<float>(kQMax));
    float sc = kv_f16_to_f32(sc_h);
    const float inv0 = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    float qq = 0.0f, xq = 0.0f;
    if (b < n_blks && sc > 0.0f) {
        const uint32_t d0 = b << 5u;
        const uint32_t d1 = min(d0 + 32u, head_dim);
        for (uint32_t d = d0 + sub; d < d1; d += tpb) {
            const float xv = s_vec[d];
            const float qf = static_cast<float>(min(kQMax, max(-kQMax, __float2int_rn(xv * inv0))));
            qq = fmaf(qf, qf, qq);
            xq = fmaf(xv, qf, xq);
        }
    }
    for (uint32_t m = tpb >> 1u; m > 0u; m >>= 1u) {
        qq += kv_rht_shfl_xor32(qq, static_cast<int>(m));
        xq += kv_rht_shfl_xor32(xq, static_cast<int>(m));
    }
    uint16_t ls_h = sc_h;
    float sc_ls = 0.0f;
    if (b < n_blks && qq > 0.0f && xq > 0.0f) {
        ls_h = kv_f32_to_f16(xq / qq);
        sc_ls = kv_f16_to_f32(ls_h);
    }
    const bool try_ls = (b < n_blks && sc_ls > 0.0f && ls_h != sc_h && amax <= (static_cast<float>(kQMax) + 0.5f) * sc_ls);
    float e0 = 0.0f, e1 = 0.0f;
    if (try_ls) {
        const float inv_ls = 1.0f / sc_ls;
        const uint32_t d0 = b << 5u;
        const uint32_t d1 = min(d0 + 32u, head_dim);
        for (uint32_t d = d0 + sub; d < d1; d += tpb) {
            const float xv = s_vec[d];
            const float d0e = xv - sc * static_cast<float>(min(kQMax, max(-kQMax, __float2int_rn(xv * inv0))));
            const float d1e = xv - sc_ls * static_cast<float>(min(kQMax, max(-kQMax, __float2int_rn(xv * inv_ls))));
            e0 = fmaf(d0e, d0e, e0);
            e1 = fmaf(d1e, d1e, e1);
        }
    }
    for (uint32_t m = tpb >> 1u; m > 0u; m >>= 1u) {
        e0 += kv_rht_shfl_xor32(e0, static_cast<int>(m));
        e1 += kv_rht_shfl_xor32(e1, static_cast<int>(m));
    }
    if (try_ls && e1 < e0) { sc_h = ls_h; sc = sc_ls; }
    if (b < n_blks && sub == 0u) {
        s_sc[b]  = sc_h;
        s_inv[b] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    __syncthreads();
    __shared__ uint8_t s_q[512];
    for (uint32_t d = tid; d < head_dim; d += 64u) {
        const float inv = s_inv[d >> 5u];
        const int qi = (inv > 0.0f) ? min(kQMax, max(-kQMax, __float2int_rn(s_vec[d] * inv))) : 0;
        s_q[d] = static_cast<uint8_t>(qi + kHalf);
    }
    __syncthreads();
    if (tid < sc_w) {
        const uint32_t b0 = tid << 1u;
        const uint32_t h0 = (b0 < n_blks) ? static_cast<uint32_t>(s_sc[b0]) : 0u;
        const uint32_t h1 = (b0 + 1u < n_blks) ? static_cast<uint32_t>(s_sc[b0 + 1u]) : 0u;
        dst[tid] = h0 | (h1 << 16u);
    }
    const uint32_t hi_w = (VBITS == 5u) ? ((((head_dim + 7u) >> 3u) + 3u) >> 2u)
                        : ((VBITS == 6u) ? ((((head_dim + 3u) >> 2u) + 3u) >> 2u) : 0u);
    for (uint32_t idx = tid; idx < lo_w + hi_w; idx += 64u) {
        if (idx < lo_w) {
            const uint32_t d0 = idx << 3u;
            uint32_t pk = 0u;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t u = (d0 + i < head_dim) ? static_cast<uint32_t>(s_q[d0 + i]) : 0u;
                pk |= (u & 0x0Fu) << (i * 4u);
            }
            dst[sc_w + idx] = pk;
        } else if constexpr (VBITS == 5u) {
            const uint32_t w = idx - lo_w;
            const uint32_t d0 = w << 5u;
            uint32_t pk = 0u;
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) {
                const uint32_t u = (d0 + i < head_dim) ? static_cast<uint32_t>(s_q[d0 + i]) : 0u;
                pk |= ((u >> 4u) & 1u) << i;
            }
            dst[sc_w + lo_w + w] = pk;
        } else if constexpr (VBITS == 6u) {
            const uint32_t w = idx - lo_w;
            const uint32_t d0 = w << 4u;
            uint32_t pk = 0u;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t u = (d0 + i < head_dim) ? static_cast<uint32_t>(s_q[d0 + i]) : 0u;
                pk |= ((u >> 4u) & 3u) << (i * 2u);
            }
            dst[sc_w + lo_w + w] = pk;
        }
    }
}
__device__ __forceinline__ void kv_store_kpc_k_m1_elem_dev(float x, uint32_t d, uint32_t slot,
                                                           uint16_t* zp_p, uint16_t* sc_p,
                                                           uint32_t* lo_base, uint32_t* hi_base) {
    constexpr float kLevelsF = 63.0f;
    uint32_t* lo_row = lo_base + static_cast<std::size_t>(d) * 4u;
    uint32_t* hi_row = hi_base + static_cast<std::size_t>(d) * 2u;
    if (slot == 0u) {
        zp_p[d] = kv_f32_to_f16(x);
        sc_p[d] = 0u;
        lo_row[0] = 0u;
        hi_row[0] = 0u;
    } else if (slot == 1u) {
        // Fast 2-token page init: zero lo/hi reads, zero loops!
        const float z_old  = kv_f16_to_f32(zp_p[d]);
        const float new_mn = fminf(z_old, x);
        const float new_mx = fmaxf(z_old, x);
        const uint16_t z_h = kv_f32_to_f16(new_mn);
        const float z      = kv_f16_to_f32(z_h);
        const uint16_t s_h = kv_f32_to_f16((new_mx > z) ? ((new_mx - z) / kLevelsF) : 0.0f);
        const float sc     = kv_f16_to_f32(s_h);
        const float inv    = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const uint32_t q0  = static_cast<uint32_t>((sc > 0.0f) ? min(63, max(0, __float2int_rn((z_old - z) * inv))) : 0);
        const uint32_t q1  = static_cast<uint32_t>((sc > 0.0f) ? min(63, max(0, __float2int_rn((x     - z) * inv))) : 0);
        lo_row[0] = (q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4u);
        hi_row[0] = ((q0 >> 4u) & 3u) | (((q1 >> 4u) & 3u) << 2u);
        zp_p[d]   = z_h;
        sc_p[d]   = s_h;
    } else {
        const float z_old  = kv_f16_to_f32(zp_p[d]);
        const float s_old  = kv_f16_to_f32(sc_p[d]);
        const float mx_old = z_old + kLevelsF * s_old;
        const bool fits = (x >= z_old - 0.5f * s_old && x <= mx_old + 0.5f * s_old &&
                           (s_old > 0.0f || x == z_old));
        if (fits) {
            const float inv = (s_old > 0.0f) ? (1.0f / s_old) : 0.0f;
            const uint32_t qi = static_cast<uint32_t>((s_old > 0.0f) ? min(63, max(0, __float2int_rn((x - z_old) * inv))) : 0);
            const uint32_t lw = slot >> 3u, ls = (slot & 7u) * 4u;
            lo_row[lw] = (lo_row[lw] & ~(0x0Fu << ls)) | ((qi & 0x0Fu) << ls);
            const uint32_t hw = slot >> 4u, sh2 = (slot & 15u) * 2u;
            hi_row[hw] = (hi_row[hw] & ~(3u << sh2)) | (((qi >> 4u) & 3u) << sh2);
        } else {
            // Trimmed upfront parallel loads + unrolled Q15 fixed-point re-quantization!
            const uint32_t g_max   = slot >> 3u;
            const uint32_t lo_old[4] = {
                lo_row[0],
                (slot >= 9u)  ? lo_row[1] : 0u,
                (slot >= 17u) ? lo_row[2] : 0u,
                (slot >= 25u) ? lo_row[3] : 0u
            };
            const uint32_t hi0_old = hi_row[0];
            const uint32_t hi1_old = (slot >= 16u) ? hi_row[1] : 0u;
            const float new_mn = fminf(z_old, x);
            const float new_mx = fmaxf(mx_old, x);
            const uint16_t z_h = kv_f32_to_f16(new_mn);
            const float z      = kv_f16_to_f32(z_h);
            const uint16_t s_h = kv_f32_to_f16((new_mx > z) ? ((new_mx - z) / kLevelsF) : 0.0f);
            const float sc     = kv_f16_to_f32(s_h);
            const float inv    = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            const uint32_t r_q15 = static_cast<uint32_t>(max(0, __float2int_rn((s_old * inv) * 32768.0f)));
            const uint32_t b_q15 = static_cast<uint32_t>(max(0, __float2int_rn(((z_old - z) * inv) * 32768.0f))) + 16384u;
            const uint32_t qi_x  = static_cast<uint32_t>((sc > 0.0f) ? min(63, max(0, __float2int_rn((x - z) * inv))) : 0);
            uint32_t hi0_new = 0u, hi1_new = 0u;
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                if (g > g_max) break;
                const uint32_t s0     = g << 3u;
                const uint32_t lw_old = lo_old[g];
                const uint32_t hw_old = (g < 2u) ? hi0_old : hi1_old;
                const uint32_t hsh    = (g & 1u) * 16u;
                uint32_t lw_new = 0u;
                uint32_t h_part = 0u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t tp = s0 + j;
                    if (tp <= slot) {
                        uint32_t qi;
                        if (tp < slot) {
                            const uint32_t u_old = ((lw_old >> (j * 4u)) & 0x0Fu) |
                                                   (((hw_old >> (hsh + j * 2u)) & 3u) << 4u);
                            qi = (sc > 0.0f) ? min(63u, (u_old * r_q15 + b_q15) >> 15u) : 0u;
                        } else {
                            qi = qi_x;
                        }
                        lw_new |= (qi & 0x0Fu) << (j * 4u);
                        h_part |= ((qi >> 4u) & 3u) << (hsh + j * 2u);
                    }
                }
                lo_row[g] = lw_new;
                if (g < 2u) hi0_new |= h_part;
                else        hi1_new |= h_part;
            }
            hi_row[0] = hi0_new;
            if (slot >= 16u) hi_row[1] = hi1_new;
            zp_p[d] = z_h;
            sc_p[d] = s_h;
        }
    }
}

__device__ __forceinline__ void kv_store_kpc_k_m1_cta_dev(const float* s_head, uint8_t* KDst,
                                                          uint32_t dst_pos, uint32_t kvh,
                                                          uint32_t n_kv_heads, uint32_t head_dim,
                                                          uint32_t tid, uint32_t bdim = 64u) {
    const uint32_t pg   = kv_kpc_tok_page_dev(dst_pos);
    const uint32_t slot = kv_kpc_tok_slot_dev(dst_pos);
    const std::size_t pg_bytes = static_cast<std::size_t>(kv_kpc_page_bytes_dev(head_dim));
    uint8_t*  page_ptr = KDst + (static_cast<std::size_t>(pg) * n_kv_heads + kvh) * pg_bytes;
    uint16_t* zp_p     = reinterpret_cast<uint16_t*>(page_ptr);
    uint16_t* sc_p     = reinterpret_cast<uint16_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 2u);
    uint32_t* lo_base  = reinterpret_cast<uint32_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 4u);
    uint32_t* hi_base  = reinterpret_cast<uint32_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 20u);

    for (uint32_t d = tid; d < head_dim; d += bdim) {
        kv_store_kpc_k_m1_elem_dev(s_head[d], d, slot, zp_p, sc_p, lo_base, hi_base);
    }
}

// Dedicated 128-thread zero-barrier fast QK-Norm + RoPE + KPC M=1 KV store kernel for sk4/sk5/sk6!
//   - Q/K without RMSNorm: register-only RoPE (0 SMEM, 0 barriers!)
//   - V without V-norm: direct zero-barrier warp-shuffle RHT-32 + LS + shuffle/ballot pack
//   - KPC K: 128-thread 1-channel/thread trimmed Q15 widening (~0.063 ms vs 0.150 ms at 64t!)
template <uint32_t VBITS>
__global__ void k_qk_norm_rope_kv_store_kpc(float* __restrict__ Q,
                                            const float* __restrict__ K_src,
                                            const float* __restrict__ V_src,
                                            const float* __restrict__ QW,
                                            const float* __restrict__ KW,
                                            uint32_t* __restrict__ K_dst,
                                            uint32_t* __restrict__ V_dst,
                                            uint32_t tokens, uint32_t n_q_heads, uint32_t n_kv_heads,
                                            uint32_t head_dim, uint32_t pos_offset,
                                            float theta, float eps, uint32_t flags, uint32_t rope_dim,
                                            const uint32_t* __restrict__ d_pos = nullptr) {
    static_assert(VBITS == 4u || VBITS == 5u || VBITS == 6u);
    constexpr uint32_t kKvDt = (VBITS == 4u) ? 21u : ((VBITS == 5u) ? 22u : 23u);
    const uint32_t tok = blockIdx.x;
    const uint32_t hh  = blockIdx.y;
    if (tok >= tokens || hh >= n_q_heads + 2u * n_kv_heads) return;
    si_pdl_launch_dependents();
    si_pdl_wait();

    __shared__ float s_head[512];
    __shared__ float s_red[128];

    const uint32_t tid      = threadIdx.x;
    const uint32_t bdim     = blockDim.x;
    const uint32_t base_pos = d_pos ? *d_pos : pos_offset;
    const uint32_t dst_pos  = base_pos + tok;

    const bool neox       = (flags & 1u) != 0u;
    const bool add_one    = (flags & 2u) != 0u;
    const bool weightless = (flags & 16u) != 0u;
    const bool skip_rope  = (flags & 32u) != 0u;
    const bool do_v_norm  = (flags & 64u) != 0u;
    const uint32_t rot         = (rope_dim > 0u && rope_dim <= head_dim) ? rope_dim : head_dim;
    const uint32_t half_d      = rot >> 1u;
    const bool prop            = ((flags & 128u) != 0u) && (rot < head_dim);
    const uint32_t freq_denom  = prop ? head_dim : rot;
    const uint32_t pair_stride = (prop && neox) ? (head_dim >> 1u) : half_d;
    const float inv_fd         = 1.0f / static_cast<float>(freq_denom);
    const float pos_f          = static_cast<float>(dst_pos);

    if (hh < n_q_heads) {
        float* ptr = Q + (static_cast<std::size_t>(tok) * n_q_heads + hh) * head_dim;
        const bool do_norm = weightless || ((flags & 4u) != 0u && QW != nullptr);
        if (!do_norm) {
            if (theta <= 0.0f || skip_rope) return;
            for (uint32_t i = tid; i < half_d; i += bdim) {
                const float freq = powf(theta, -2.0f * static_cast<float>(i) * inv_fd);
                float sn, cs;
                sincosf(pos_f * freq, &sn, &cs);
                if (neox) {
                    const float x0 = ptr[i], x1 = ptr[i + pair_stride];
                    ptr[i]               = x0 * cs - x1 * sn;
                    ptr[i + pair_stride] = x0 * sn + x1 * cs;
                } else {
                    const float x0 = ptr[2u * i], x1 = ptr[2u * i + 1u];
                    ptr[2u * i]      = x0 * cs - x1 * sn;
                    ptr[2u * i + 1u] = x0 * sn + x1 * cs;
                }
            }
            return;
        }
        float partial = 0.0f;
        for (uint32_t d = tid; d < head_dim; d += bdim) {
            const float v = ptr[d];
            s_head[d] = v;
            partial = fmaf(v, v, partial);
        }
        s_red[tid] = partial;
        __syncthreads();
        for (uint32_t st = bdim >> 1u; st > 0u; st >>= 1u) {
            if (tid < st) s_red[tid] += s_red[tid + st];
            __syncthreads();
        }
        const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(head_dim) + eps);
        for (uint32_t d = tid; d < head_dim; d += bdim) {
            const float w = weightless ? 1.0f : (add_one ? (1.0f + QW[d]) : QW[d]);
            s_head[d] = s_head[d] * inv_rms * w;
        }
        __syncthreads();
        if (theta <= 0.0f || skip_rope) {
            for (uint32_t d = tid; d < head_dim; d += bdim) ptr[d] = s_head[d];
            return;
        }
        for (uint32_t i = tid; i < half_d; i += bdim) {
            const float freq = powf(theta, -2.0f * static_cast<float>(i) * inv_fd);
            float sn, cs;
            sincosf(pos_f * freq, &sn, &cs);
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
            for (uint32_t i = half_d + tid; i < pair_stride; i += bdim) {
                ptr[i]               = s_head[i];
                ptr[i + pair_stride] = s_head[i + pair_stride];
            }
        } else if (rot < head_dim) {
            for (uint32_t d = rot + tid; d < head_dim; d += bdim) ptr[d] = s_head[d];
        }
        return;
    }

    const bool is_v    = (hh >= n_q_heads + n_kv_heads);
    const uint32_t kvh = is_v ? (hh - n_q_heads - n_kv_heads) : (hh - n_q_heads);
    if (!is_v) {
        const float* src   = K_src + (static_cast<std::size_t>(tok) * n_kv_heads + kvh) * head_dim;
        const bool do_norm = weightless || ((flags & 8u) != 0u && KW != nullptr);
        if (!do_norm) {
            // Register-only K RoPE + direct KPC M=1 store (0 SMEM, 0 barriers!)
            const uint32_t pg   = kv_kpc_tok_page_dev(dst_pos);
            const uint32_t slot = kv_kpc_tok_slot_dev(dst_pos);
            const std::size_t pg_bytes = static_cast<std::size_t>(kv_kpc_page_bytes_dev(head_dim));
            uint8_t*  page_ptr = reinterpret_cast<uint8_t*>(K_dst) + (static_cast<std::size_t>(pg) * n_kv_heads + kvh) * pg_bytes;
            uint16_t* zp_p     = reinterpret_cast<uint16_t*>(page_ptr);
            uint16_t* sc_p     = reinterpret_cast<uint16_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 2u);
            uint32_t* lo_base  = reinterpret_cast<uint32_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 4u);
            uint32_t* hi_base  = reinterpret_cast<uint32_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 20u);
            for (uint32_t d = tid; d < head_dim; d += bdim) {
                float x = src[d];
                if (theta > 0.0f && !skip_rope) {
                    if (neox) {
                        if (d < half_d) {
                            const float freq = powf(theta, -2.0f * static_cast<float>(d) * inv_fd);
                            float sn, cs; sincosf(pos_f * freq, &sn, &cs);
                            x = x * cs - src[d + pair_stride] * sn;
                        } else if (d >= pair_stride && d < pair_stride + half_d) {
                            const uint32_t i = d - pair_stride;
                            const float freq = powf(theta, -2.0f * static_cast<float>(i) * inv_fd);
                            float sn, cs; sincosf(pos_f * freq, &sn, &cs);
                            x = src[i] * sn + x * cs;
                        }
                    } else if (d < rot) {
                        const uint32_t pair = d >> 1u;
                        const float2 f2 = *reinterpret_cast<const float2*>(src + (pair << 1u));
                        const float freq = powf(theta, -2.0f * static_cast<float>(pair) * inv_fd);
                        float sn, cs; sincosf(pos_f * freq, &sn, &cs);
                        x = (d & 1u) ? (f2.x * sn + f2.y * cs) : (f2.x * cs - f2.y * sn);
                    }
                }
                kv_store_kpc_k_m1_elem_dev(x, d, slot, zp_p, sc_p, lo_base, hi_base);
            }
            return;
        }
        float partial = 0.0f;
        for (uint32_t d = tid; d < head_dim; d += bdim) {
            const float v = src[d];
            s_head[d] = v;
            partial = fmaf(v, v, partial);
        }
        s_red[tid] = partial;
        __syncthreads();
        for (uint32_t st = bdim >> 1u; st > 0u; st >>= 1u) {
            if (tid < st) s_red[tid] += s_red[tid + st];
            __syncthreads();
        }
        const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(head_dim) + eps);
        for (uint32_t d = tid; d < head_dim; d += bdim) {
            const float w = weightless ? 1.0f : (add_one ? (1.0f + KW[d]) : KW[d]);
            s_head[d] = s_head[d] * inv_rms * w;
        }
        __syncthreads();
        if (theta > 0.0f && !skip_rope) {
            for (uint32_t i = tid; i < half_d; i += bdim) {
                const float freq = powf(theta, -2.0f * static_cast<float>(i) * inv_fd);
                float sn, cs; sincosf(pos_f * freq, &sn, &cs);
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
        kv_store_kpc_k_m1_cta_dev(s_head, reinterpret_cast<uint8_t*>(K_dst), dst_pos, kvh, n_kv_heads, head_dim, tid, bdim);
        return;
    }

    // V head: zero-barrier warp-shuffle RHT-32 + LS + shuffle/ballot pack!
    const float* src       = V_src + (static_cast<std::size_t>(tok) * n_kv_heads + kvh) * head_dim;
    const uint32_t h_words = kv_head_words_dev(kKvDt, head_dim);
    uint32_t* dst          = V_dst + (static_cast<std::size_t>(dst_pos) * n_kv_heads + kvh) * h_words;
    if (!do_v_norm && head_dim >= 32u && (head_dim & 31u) == 0u && (bdim & 31u) == 0u) {
        kv_store_kpc_v_warp_dev<VBITS, true>(src, dst, head_dim, tid, bdim);
        return;
    }
    float partial = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += bdim) {
        const float v = src[d];
        s_head[d] = v;
        partial = fmaf(v, v, partial);
    }
    if (do_v_norm) {
        s_red[tid] = partial;
        __syncthreads();
        for (uint32_t st = bdim >> 1u; st > 0u; st >>= 1u) {
            if (tid < st) s_red[tid] += s_red[tid + st];
            __syncthreads();
        }
        const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(head_dim) + eps);
        for (uint32_t d = tid; d < head_dim; d += bdim) s_head[d] *= inv_rms;
    }
    __syncthreads();
    if (head_dim >= 32u && (head_dim & 31u) == 0u && (bdim & 31u) == 0u) {
        kv_store_kpc_v_warp_dev<VBITS, true>(s_head, dst, head_dim, tid, bdim);
    } else {
        kv_store_kpc_v_cta_dev<VBITS>(s_head, dst, head_dim, tid);
    }
}

template <int STATIC_DT>
__device__ __forceinline__ void
qk_norm_rope_kv_store_body(float* __restrict__ Q,
                           const float* __restrict__ K_src,
                           const float* __restrict__ V_src,
                           const float* __restrict__ QW,
                           const float* __restrict__ KW,
                           uint32_t* __restrict__ K_dst,
                           uint32_t* __restrict__ V_dst,
                           uint32_t tokens, uint32_t n_q_heads, uint32_t n_kv_heads,
                           uint32_t head_dim, uint32_t pos_offset,
                           float theta, float eps, uint32_t flags, uint32_t rope_dim,
                           uint32_t kv_dtype_rt, const uint32_t* __restrict__ d_pos) {
    uint32_t kv_dtype = (STATIC_DT >= 0) ? static_cast<uint32_t>(STATIC_DT) : kv_dtype_rt;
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
    const uint32_t nv4_soar_mode = kv_dtype >> 8u;
    kv_dtype &= 0xFFu;
    const bool use_x05 = ((kv_dtype == 9u || kv_dtype == 10u) && is_v) ||
                         (kv_dtype == 5u && (nv4_soar_mode == 0u || nv4_soar_mode == 2u || (nv4_soar_mode == 1u && is_v)));
    const uint32_t eff_dt = is_v ? kv_v_dt_dev(kv_dtype) : kv_k_dt_dev(kv_dtype);
    const uint32_t h_words = kv_head_words_dev(eff_dt, head_dim);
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

    if constexpr (STATIC_DT == 21 || STATIC_DT == 22 || STATIC_DT == 23) {
        if (!is_v) {
            kv_store_kpc_k_m1_cta_dev(s_head, reinterpret_cast<uint8_t*>(K_dst), dst_pos, kvh, n_kv_heads, head_dim, tid, 64u);
            return;
        } else {
            constexpr uint32_t kVb = (STATIC_DT == 21) ? 4u : ((STATIC_DT == 22) ? 5u : 6u);
            if (head_dim >= 32u && (head_dim & 31u) == 0u) {
                kv_store_kpc_v_warp_dev<kVb, true>(s_head, dst, head_dim, tid, 64u);
            } else {
                kv_store_kpc_v_cta_dev<kVb>(s_head, dst, head_dim, tid);
            }
            return;
        }
    }
    // Store s_head directly into KV cache (F32 / F16 / I8 / NVFP4 / Q8_NVFP4)
    if (eff_dt == 0u) {
        for (uint32_t d = tid; d < head_dim; d += 64u) dst[d] = __float_as_uint(s_head[d]);
        return;
    }
    if (eff_dt == 1u) {
        const uint32_t half_hd = head_dim >> 1u;
        for (uint32_t i = tid; i < half_hd; i += 64u) {
            const uint32_t lo = kv_f32_to_f16(s_head[2u * i]);
            const uint32_t hi = kv_f32_to_f16(s_head[2u * i + 1u]);
            dst[i] = lo | (hi << 16u);
        }
        return;
    }

    const uint32_t rht_blk = is_v ? kv_v_rht_block_dev(kv_dtype) : kv_k_rht_block_dev(kv_dtype);
    if (rht_blk > 0u && head_dim >= rht_blk && (head_dim % rht_blk) == 0u) {
        kv_rht_block_shared(s_head, tid, head_dim, rht_blk);
    }

    if (eff_dt == 11u) {
        kv_int4_2p_cta_dev(s_head, dst, head_dim, tid, s_red);
        return;
    }
    if (eff_dt == 13u) {
        kv_int4_j2p_cta_dev(s_head, dst, head_dim, tid, s_red);
        return;
    }
    if (eff_dt == 15u) {
        kv_int4_1p_cta_dev(s_head, dst, head_dim, tid, s_red);
        return;
    }
    if (eff_dt == 17u) {
        kv_int56_cta_dev<5>(s_head, dst, head_dim, tid, s_red);
        return;
    }
    if (eff_dt == 18u) {
        kv_int56_cta_dev<6>(s_head, dst, head_dim, tid, s_red);
        return;
    }
    if (eff_dt == 9u) {
        // Planar FP16-per-32 Q8_0 key/value layout: parallelized across all 64 CTA threads via intra-warp shuffle!
        __shared__ uint16_t s_f16[16];
        const uint32_t n_blks = (head_dim + 31u) >> 5u;
        const uint32_t sc_w   = ((n_blks * 2u) + 3u) >> 2u;
        const uint32_t tpb = (n_blks <= 2u) ? 32u : ((n_blks <= 4u) ? 16u : ((n_blks <= 8u) ? 8u : 4u));
        const uint32_t b   = tid / tpb;
        const uint32_t sub = tid & (tpb - 1u);
        float bam = 0.0f;
        if (b < n_blks) {
            const uint32_t d0 = b << 5u;
            const uint32_t d1 = min(d0 + 32u, head_dim);
            for (uint32_t d = d0 + sub; d < d1; d += tpb) bam = fmaxf(bam, fabsf(s_head[d]));
        }
        for (uint32_t mask = tpb >> 1u; mask > 0u; mask >>= 1u) {
            bam = fmaxf(bam, kv_rht_shfl_xor32(bam, static_cast<int>(mask)));
        }
        uint16_t sc_h = kv_f32_to_f16(bam / 127.0f);
        if (kv_dtype >= 15u && kv_dtype <= 20u) {
            const float sc0 = kv_f16_to_f32(sc_h);
            const float inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
            float qq = 0.0f, xq = 0.0f;
            if (b < n_blks && sc0 > 0.0f) {
                const uint32_t d0 = b << 5u;
                const uint32_t d1 = min(d0 + 32u, head_dim);
                for (uint32_t d = d0 + sub; d < d1; d += tpb) {
                    const float xv = s_head[d];
                    const float fq = static_cast<float>(min(127, max(-127, __float2int_rn(xv * inv0))));
                    qq = fmaf(fq, fq, qq);
                    xq = fmaf(xv, fq, xq);
                }
            }
            for (uint32_t mask = tpb >> 1u; mask > 0u; mask >>= 1u) {
                qq += kv_rht_shfl_xor32(qq, static_cast<int>(mask));
                xq += kv_rht_shfl_xor32(xq, static_cast<int>(mask));
            }
            uint16_t ls_h = sc_h;
            float sc_ls = 0.0f;
            if (b < n_blks && qq > 0.0f && xq > 0.0f) {
                ls_h = kv_f32_to_f16(xq / qq);
                sc_ls = kv_f16_to_f32(ls_h);
            }
            const bool try_ls = (b < n_blks && sc_ls > 0.0f && ls_h != sc_h && bam <= 127.5f * sc_ls);
            float err0 = 0.0f, err1 = 0.0f;
            if (try_ls) {
                const float inv_ls = 1.0f / sc_ls;
                const uint32_t d0 = b << 5u;
                const uint32_t d1 = min(d0 + 32u, head_dim);
                for (uint32_t d = d0 + sub; d < d1; d += tpb) {
                    const float xv = s_head[d];
                    const float q0 = static_cast<float>(min(127, max(-127, __float2int_rn(xv * inv0))));
                    const float q1 = static_cast<float>(min(127, max(-127, __float2int_rn(xv * inv_ls))));
                    const float e0 = xv - sc0 * q0;
                    const float e1 = xv - sc_ls * q1;
                    err0 = fmaf(e0, e0, err0);
                    err1 = fmaf(e1, e1, err1);
                }
            }
            for (uint32_t mask = tpb >> 1u; mask > 0u; mask >>= 1u) {
                err0 += kv_rht_shfl_xor32(err0, static_cast<int>(mask));
                err1 += kv_rht_shfl_xor32(err1, static_cast<int>(mask));
            }
            if (try_ls && err1 < err0) sc_h = ls_h;
        }
        if (b < n_blks && sub == 0u) s_f16[b] = sc_h;
        __syncthreads();
        for (uint32_t w = tid; w < sc_w; w += 64u) {
            const uint32_t b0 = w << 1u;
            const uint32_t lo = (b0 < n_blks) ? static_cast<uint32_t>(s_f16[b0]) : 0u;
            const uint32_t hi = (b0 + 1u < n_blks) ? static_cast<uint32_t>(s_f16[b0 + 1u]) : 0u;
            dst[w] = lo | (hi << 16u);
        }
        const uint32_t n_words = (head_dim + 3u) >> 2u;
        for (uint32_t w = tid; w < n_words; w += 64u) {
            const uint32_t d_base = w << 2u;
            const uint32_t b = d_base >> 5u;
            const float sc_f = (b < n_blks) ? kv_f16_to_f32(s_f16[b]) : 0.0f;
            const float inv  = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            uint32_t pk = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t d = d_base + k;
                if (d < head_dim) {
                    const int q = min(127, max(-127, __float2int_rn(s_head[d] * inv)));
                    pk |= (static_cast<uint32_t>(q) & 0xFFu) << (k * 8u);
                }
            }
            dst[sc_w + w] = pk;
        }
        return;
    }

    if (eff_dt == 7u || eff_dt == 8u) {
        // MXFP8 / MXFP4: per-32-elem UE8M0 micro-scales (zero head amax reduction!)
        const uint32_t n_blks = (head_dim + 31u) >> 5u;
        const uint32_t sc_w   = (n_blks + 3u) >> 2u;
        const float fmt_max   = (eff_dt == 7u) ? 448.0f : 6.0f;
        if (tid < n_blks) {
            const uint32_t d0 = tid << 5u;
            const uint32_t d1 = min(d0 + 32u, head_dim);
            float bam = 0.0f;
            for (uint32_t d = d0; d < d1; ++d) bam = fmaxf(bam, fabsf(s_head[d]));
            s_fp8[tid] = static_cast<uint8_t>(kv_ue8m0_from_amax(bam, fmt_max));
        }
        __syncthreads();
        for (uint32_t w = tid; w < sc_w; w += 64u) {
            uint32_t pk = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t b = (w << 2u) + k;
                if (b < n_blks) pk |= static_cast<uint32_t>(s_fp8[b]) << (k * 8u);
            }
            dst[w] = pk;
        }
        if (kv_dtype == 7u) {
            const uint32_t n_words = (head_dim + 3u) >> 2u;
            for (uint32_t w = tid; w < n_words; w += 64u) {
                const uint32_t d_base = w << 2u;
                const uint32_t b = d_base >> 5u;
                const float inv_s = (b < n_blks) ? kv_ue8m0_inv_f32(s_fp8[b]) : 0.0f;
                uint32_t pk = 0u;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t d = d_base + k;
                    if (d < head_dim) pk |= kv_f32_to_fp8_e4m3_signed(s_head[d] * inv_s) << (k * 8u);
                }
                dst[sc_w + w] = pk;
            }
        } else {
            const uint32_t dat_w = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
            for (uint32_t w = tid; w < dat_w; w += 64u) {
                const uint32_t d_base = w << 3u;
                const uint32_t b = d_base >> 5u;
                const float inv_s = (b < n_blks) ? kv_ue8m0_inv_f32(s_fp8[b]) : 0.0f;
                uint32_t pk = 0u;
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t d0 = d_base + (p << 1u);
                    const float v0 = (d0 < head_dim) ? (s_head[d0] * inv_s) : 0.0f;
                    const float v1 = (d0 + 1u < head_dim) ? (s_head[d0 + 1u] * inv_s) : 0.0f;
                    pk |= kv_f32x2_to_fp4_e2m1x2(v0, v1) << (p * 8u);
                }
                dst[sc_w + w] = pk;
            }
        }
        return;
    }

    // Compute per-head amax for I8 / NVFP4 / FP8
    float am = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += 64u) am = fmaxf(am, fabsf(s_head[d]));
    s_red[tid] = am;
    __syncthreads();
    for (uint32_t st = 32u; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] = fmaxf(s_red[tid], s_red[tid + st]);
        __syncthreads();
    }
    const float amax = s_red[0];

    if (eff_dt == 2u) {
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

    if (eff_dt == 5u) {
        const float head_scale = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 0.0f;
        if (tid == 0u) dst[0] = __float_as_uint(head_scale);
        const uint32_t n_blks = (head_dim + 15u) >> 4u;
        const uint32_t sc_w   = (n_blks + 3u) >> 2u;
        const uint32_t dat_w  = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
        const float inv_head_6 = (head_scale > 0.0f) ? (1.0f / (6.0f * head_scale)) : 0.0f;
        if (use_x05) {
            kv_nvfp4_soar_ls_cta_dev(s_head, head_dim, amax, tid, dst, sc_w, dat_w, s_fp8, s_red);
        } else {
            if (tid < n_blks) {
                const uint32_t d0 = tid << 4u;
                const uint32_t d1 = min(d0 + 16u, head_dim);
                float bam = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) bam = fmaxf(bam, fabsf(s_head[d]));
                s_fp8[tid] = static_cast<uint8_t>(head_scale > 0.0f ? kv_f32_to_fp8_e4m3_pos(bam * inv_head_6) : 0u);
            }
            __syncthreads();
        }
        for (uint32_t w = tid; w < sc_w; w += 64u) {
            uint32_t pk = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t b = (w << 2u) + k;
                if (b < n_blks) pk |= static_cast<uint32_t>(s_fp8[b]) << (k * 8u);
            }
            dst[1u + w] = pk;
        }
        if (!use_x05) {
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
        return;
    }

    if (eff_dt == 6u) {
        const float sc = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (tid == 0u) dst[0] = __float_as_uint(sc);
        const uint32_t n_words = (head_dim + 3u) >> 2u;
        for (uint32_t w = tid; w < n_words; w += 64u) {
            uint32_t pk = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t d = (w << 2u) + k;
                if (d < head_dim) pk |= kv_f32_to_fp8_e4m3_signed(s_head[d] * inv) << (k * 8u);
            }
            dst[1u + w] = pk;
        }
    }

}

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
    qk_norm_rope_kv_store_body<-1>(Q, K_src, V_src, QW, KW, K_dst, V_dst,
                                   tokens, n_q_heads, n_kv_heads, head_dim,
                                   pos_offset, theta, eps, flags, rope_dim, kv_dtype, d_pos);
}

template <int STATIC_DT>
__global__ void __launch_bounds__(64)
k_qk_norm_rope_kv_store_qs(float* __restrict__ Q,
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
    qk_norm_rope_kv_store_body<STATIC_DT>(Q, K_src, V_src, QW, KW, K_dst, V_dst,
                                          tokens, n_q_heads, n_kv_heads, head_dim,
                                          pos_offset, theta, eps, flags, rope_dim, kv_dtype, d_pos);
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
    const uint32_t nv4_soar_mode = kv_dtype >> 8u;
    kv_dtype &= 0xFFu;
    const bool use_x05 = ((kv_dtype == 9u || kv_dtype == 10u) && is_v != 0u) ||
                         (kv_dtype == 5u && (nv4_soar_mode == 0u || nv4_soar_mode == 2u || (nv4_soar_mode == 1u && is_v != 0u)));
    const uint32_t eff_dt = (is_v == 0u) ? kv_k_dt_dev(kv_dtype) : kv_v_dt_dev(kv_dtype);
    const uint32_t h_words = kv_head_words_dev(eff_dt, head_dim);
    const uint32_t base_pos = d_pos ? *d_pos : dst_pos_offset;
    uint32_t* dst = (is_v == 0u ? KDst : VDst) + static_cast<std::size_t>((base_pos + t) * n_kv_heads + h) * h_words;

    if (eff_dt == 0u) {
        for (uint32_t d = tid; d < head_dim; d += 64u) dst[d] = __float_as_uint(src[d]);
        return;
    }
    if (eff_dt == 1u) {
        const uint32_t half_d = head_dim >> 1u;
        for (uint32_t w = tid; w < half_d; w += 64u) {
            const uint32_t h0 = kv_f32_to_f16(src[w << 1u]);
            const uint32_t h1 = kv_f32_to_f16(src[(w << 1u) + 1u]);
            dst[w] = h0 | (h1 << 16u);
        }
        return;
    }

    const bool is_rot = (eff_dt == 3u || eff_dt == 4u);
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

    const uint32_t rht_blk = is_v ? kv_v_rht_block_dev(kv_dtype) : kv_k_rht_block_dev(kv_dtype);
    if (rht_blk > 0u && head_dim >= rht_blk && (head_dim % rht_blk) == 0u) {
        kv_rht_block_shared(s_vec, tid, head_dim, rht_blk);
    }

    if (eff_dt == 11u) {
        kv_int4_2p_cta_dev(s_vec, dst, head_dim, tid, s_red);
        return;
    }
    if (eff_dt == 13u) {
        kv_int4_j2p_cta_dev(s_vec, dst, head_dim, tid, s_red);
        return;
    }
    if (eff_dt == 15u) {
        kv_int4_1p_cta_dev(s_vec, dst, head_dim, tid, s_red);
        return;
    }
    if (eff_dt == 17u) {
        kv_int56_cta_dev<5>(s_vec, dst, head_dim, tid, s_red);
        return;
    }
    if (eff_dt == 18u) {
        kv_int56_cta_dev<6>(s_vec, dst, head_dim, tid, s_red);
        return;
    }
    if (eff_dt == 9u) {
        // Planar FP16-per-32 Q8_0 key layout: [n_blk32 x uint16_t FP16 scales (4B-aligned)][head_dim x int8_t]
        __shared__ uint16_t s_f16[16];
        const uint32_t n_blks = (head_dim + 31u) >> 5u;
        const uint32_t sc_w   = ((n_blks * 2u) + 3u) >> 2u;
        const uint32_t tpb = (n_blks <= 2u) ? 32u : ((n_blks <= 4u) ? 16u : ((n_blks <= 8u) ? 8u : 4u));
        const uint32_t b_q = tid / tpb;
        const uint32_t sub = tid & (tpb - 1u);
        float bam = 0.0f;
        if (b_q < n_blks) {
            const uint32_t d0 = b_q << 5u;
            const uint32_t d1 = min(d0 + 32u, head_dim);
            for (uint32_t d = d0 + sub; d < d1; d += tpb) bam = fmaxf(bam, fabsf(s_vec[d]));
        }
        for (uint32_t m = tpb >> 1u; m > 0u; m >>= 1u) bam = fmaxf(bam, kv_rht_shfl_xor32(bam, static_cast<int>(m)));
        uint16_t sc_h = kv_f32_to_f16(bam / 127.0f);
        if (kv_dtype >= 15u && kv_dtype <= 20u) {
            const float sc0 = kv_f16_to_f32(sc_h);
            const float inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
            float qq = 0.0f, xq = 0.0f;
            if (b_q < n_blks && sc0 > 0.0f) {
                const uint32_t d0 = b_q << 5u;
                const uint32_t d1 = min(d0 + 32u, head_dim);
                for (uint32_t d = d0 + sub; d < d1; d += tpb) {
                    const float xv = s_vec[d];
                    const float fq = static_cast<float>(min(127, max(-127, __float2int_rn(xv * inv0))));
                    qq = fmaf(fq, fq, qq);
                    xq = fmaf(xv, fq, xq);
                }
            }
            for (uint32_t m = tpb >> 1u; m > 0u; m >>= 1u) {
                qq += kv_rht_shfl_xor32(qq, static_cast<int>(m));
                xq += kv_rht_shfl_xor32(xq, static_cast<int>(m));
            }
            uint16_t ls_h = sc_h;
            float sc_ls = 0.0f;
            if (b_q < n_blks && qq > 0.0f && xq > 0.0f) {
                ls_h = kv_f32_to_f16(xq / qq);
                sc_ls = kv_f16_to_f32(ls_h);
            }
            const bool try_ls = (b_q < n_blks && sc_ls > 0.0f && ls_h != sc_h && bam <= 127.5f * sc_ls);
            float err0 = 0.0f, err1 = 0.0f;
            if (try_ls) {
                const float inv_ls = 1.0f / sc_ls;
                const uint32_t d0 = b_q << 5u;
                const uint32_t d1 = min(d0 + 32u, head_dim);
                for (uint32_t d = d0 + sub; d < d1; d += tpb) {
                    const float xv = s_vec[d];
                    const float q0 = static_cast<float>(min(127, max(-127, __float2int_rn(xv * inv0))));
                    const float q1 = static_cast<float>(min(127, max(-127, __float2int_rn(xv * inv_ls))));
                    const float e0 = xv - sc0 * q0;
                    const float e1 = xv - sc_ls * q1;
                    err0 = fmaf(e0, e0, err0);
                    err1 = fmaf(e1, e1, err1);
                }
            }
            for (uint32_t m = tpb >> 1u; m > 0u; m >>= 1u) {
                err0 += kv_rht_shfl_xor32(err0, static_cast<int>(m));
                err1 += kv_rht_shfl_xor32(err1, static_cast<int>(m));
            }
            if (try_ls && err1 < err0) sc_h = ls_h;
        }
        if (b_q < n_blks && sub == 0u) s_f16[b_q] = sc_h;
        __syncthreads();
        for (uint32_t w = tid; w < sc_w; w += 64u) {
            const uint32_t b0 = w << 1u;
            const uint32_t lo = (b0 < n_blks) ? static_cast<uint32_t>(s_f16[b0]) : 0u;
            const uint32_t hi = (b0 + 1u < n_blks) ? static_cast<uint32_t>(s_f16[b0 + 1u]) : 0u;
            dst[w] = lo | (hi << 16u);
        }
        const uint32_t n_words = (head_dim + 3u) >> 2u;
        for (uint32_t w = tid; w < n_words; w += 64u) {
            const uint32_t d_base = w << 2u;
            const uint32_t b = d_base >> 5u;
            const float sc_f = (b < n_blks) ? kv_f16_to_f32(s_f16[b]) : 0.0f;
            const float inv  = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            uint32_t pk = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t d = d_base + k;
                if (d < head_dim) {
                    const int q = min(127, max(-127, __float2int_rn(s_vec[d] * inv)));
                    pk |= (static_cast<uint32_t>(q) & 0xFFu) << (k * 8u);
                }
            }
            dst[sc_w + w] = pk;
        }
        return;
    }

    if (eff_dt == 7u || eff_dt == 8u) {
        __shared__ uint8_t s_ue[32];
        const uint32_t n_blks = (head_dim + 31u) >> 5u;
        const uint32_t sc_w   = (n_blks + 3u) >> 2u;
        const float fmt_max   = (eff_dt == 7u) ? 448.0f : 6.0f;
        if (tid < n_blks) {
            const uint32_t d0 = tid << 5u;
            const uint32_t d1 = min(d0 + 32u, head_dim);
            float bam = 0.0f;
            for (uint32_t d = d0; d < d1; ++d) bam = fmaxf(bam, fabsf(s_vec[d]));
            s_ue[tid] = static_cast<uint8_t>(kv_ue8m0_from_amax(bam, fmt_max));
        }
        __syncthreads();
        for (uint32_t w = tid; w < sc_w; w += 64u) {
            uint32_t pk = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t b = (w << 2u) + k;
                if (b < n_blks) pk |= static_cast<uint32_t>(s_ue[b]) << (k * 8u);
            }
            dst[w] = pk;
        }
        if (kv_dtype == 7u) {
            const uint32_t n_words = (head_dim + 3u) >> 2u;
            for (uint32_t w = tid; w < n_words; w += 64u) {
                const uint32_t d_base = w << 2u;
                const uint32_t b = d_base >> 5u;
                const float inv_s = (b < n_blks) ? kv_ue8m0_inv_f32(s_ue[b]) : 0.0f;
                uint32_t pk = 0u;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t d = d_base + k;
                    if (d < head_dim) pk |= kv_f32_to_fp8_e4m3_signed(s_vec[d] * inv_s) << (k * 8u);
                }
                dst[sc_w + w] = pk;
            }
        } else {
            const uint32_t dat_w = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
            for (uint32_t w = tid; w < dat_w; w += 64u) {
                const uint32_t d_base = w << 3u;
                const uint32_t b = d_base >> 5u;
                const float inv_s = (b < n_blks) ? kv_ue8m0_inv_f32(s_ue[b]) : 0.0f;
                uint32_t pk = 0u;
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t d0 = d_base + (p << 1u);
                    const float v0 = (d0 < head_dim) ? (s_vec[d0] * inv_s) : 0.0f;
                    const float v1 = (d0 + 1u < head_dim) ? (s_vec[d0 + 1u] * inv_s) : 0.0f;
                    pk |= kv_f32x2_to_fp4_e2m1x2(v0, v1) << (p * 8u);
                }
                dst[sc_w + w] = pk;
            }
        }
        return;
    }

    float am = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += 64u) am = fmaxf(am, fabsf(s_vec[d]));
    s_red[tid] = am;
    __syncthreads();
    for (uint32_t st = 32u; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] = fmaxf(s_red[tid], s_red[tid + st]);
        __syncthreads();
    }
    const float amax = s_red[0];

    if (eff_dt == 2u) {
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

    if (eff_dt == 5u) {
        // NVFP4: per-head FP32 scale + per-16-elem FP8 E4M3 micro-scales + FP4 E2M1 nibbles (+ X05 for Q8_NVFP4 V)!
        const float head_scale = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 0.0f;
        if (tid == 0) dst[0] = __float_as_uint(head_scale);
        const uint32_t n_blks = (head_dim + 15u) >> 4u;
        const uint32_t sc_w   = (n_blks + 3u) >> 2u;
        const uint32_t dat_w  = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
        const float inv_head_6 = (head_scale > 0.0f) ? (1.0f / (6.0f * head_scale)) : 0.0f;

        __shared__ uint8_t s_fp8[32];  // up to head_dim = 512 (32 blocks of 16)
        if (use_x05) {
            kv_nvfp4_soar_ls_cta_dev(s_vec, head_dim, amax, tid, dst, sc_w, dat_w, s_fp8, s_red);
        } else {
            if (tid < n_blks) {
                const uint32_t d0 = tid << 4u;
                const uint32_t d1 = min(d0 + 16u, head_dim);
                float bam = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) bam = fmaxf(bam, fabsf(s_vec[d]));
                s_fp8[tid] = static_cast<uint8_t>(head_scale > 0.0f ? kv_f32_to_fp8_e4m3_pos(bam * inv_head_6) : 0u);
            }
            __syncthreads();
        }

        for (uint32_t w = tid; w < sc_w; w += 64u) {
            uint32_t pk = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t b = (w << 2u) + k;
                if (b < n_blks) pk |= static_cast<uint32_t>(s_fp8[b]) << (k * 8u);
            }
            dst[1u + w] = pk;
        }
        if (!use_x05) {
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
        }
        return;
    }

    if (eff_dt == 6u) {
        const float scale = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
        const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        if (tid == 0) dst[0] = __float_as_uint(scale);
        const uint32_t n_words = (head_dim + 3u) >> 2u;
        for (uint32_t w = tid; w < n_words; w += 64u) {
            uint32_t pk = 0u;
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                const uint32_t d = (w << 2u) + b;
                if (d < head_dim) pk |= kv_f32_to_fp8_e4m3_signed(s_vec[d] * inv) << (b * 8u);
            }
            dst[1u + w] = pk;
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

    const uint32_t k_dtype = kv_k_dt_dev(kv_dtype);
    const uint32_t v_dtype = kv_v_dt_dev(kv_dtype);
    const uint32_t h_words_k = kv_head_words_dev(k_dtype, head_dim);
    const uint32_t h_words_v = kv_head_words_dev(v_dtype, head_dim);
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;

    for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 8u) {
        const uint32_t tile_n = min(8u, wg_max_kv - t0);
        const uint32_t total_elems = tile_n * head_dim;
        for (uint32_t idx = tid; idx < total_elems; idx += 128u) {
            const uint32_t kt = idx / head_dim;
            const uint32_t d  = idx % head_dim;
            const uint32_t kv_base_k = ((t0 + kt) * n_kv_heads + kv_h) * h_words_k;
            const uint32_t kv_base_v = ((t0 + kt) * n_kv_heads + kv_h) * h_words_v;
            const float k_sc = (k_dtype >= 2u && k_dtype != 9u) ? __uint_as_float(K[kv_base_k]) : 1.0f;
            const float v_sc = (v_dtype >= 2u) ? __uint_as_float(V[kv_base_v]) : 1.0f;
            s_K[kt][d] = kv_load_elem(K, kv_base_k, d, head_dim, k_dtype, k_sc);
            s_V[kt][d] = kv_load_elem(V, kv_base_v, d, head_dim, v_dtype, v_sc);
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

__device__ __forceinline__ uint32_t fa2_pack_f2_to_h2(float a, float b) {
    uint32_t r;
    const half2 h2 = __floats2half2_rn(a, b);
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

__device__ __forceinline__ void fa2_mma_m16n8k16_f16(uint32_t& d0, uint32_t& d1,
                                                     uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void fa2_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                      const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ float fa2_fast_exp2f(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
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

    const uint32_t kv_h      = h / (n_heads / n_kv_heads);
    const uint32_t k_dt      = (kv_dtype == 10u) ? 1u : kv_dtype;
    const uint32_t v_dt      = (kv_dtype == 10u) ? 5u : kv_dtype;
    const uint32_t h_words_k = kv_head_words_dev(k_dt, HD);
    const uint32_t h_words_v = kv_head_words_dev(v_dt, HD);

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

    auto load_kv_tile = [&](const uint32_t* Src, uint32_t t0, uint32_t tile_n, uint32_t src_dt, uint32_t h_words) {
        // 8 warps cooperatively load 32 rows (4 rows per warp), warp-broadcasting per-row scale ONCE!
        if (src_dt == 2u) {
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
        } else if (src_dt == 0u) {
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
        } else if (src_dt == 1u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const uint32_t* rp = Src + kv_base_w;
                #pragma unroll
                for (uint32_t p = lane; p < kPairsPerRow; p += 32u) {
                    *reinterpret_cast<uint32_t*>(&s_KV[kt][p << 1u]) = rp[p];
                }
            }
        } else if (src_dt == 5u) {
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
                s_KV[kt][d] = __float2half(kv_load_elem(Src, kv_base_w, d, HD, src_dt, sc));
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
        load_kv_tile(K, t0, tile_n, k_dt, h_words_k);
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
        load_kv_tile(V, t0, tile_n, v_dt, h_words_v);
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

    const uint32_t k_dt      = (kv_dtype == 10u) ? 1u : kv_dtype;
    const uint32_t v_dt      = (kv_dtype == 10u) ? 5u : kv_dtype;
    const uint32_t h_words_k = kv_head_words_dev(k_dt, HD);
    const uint32_t h_words_v = kv_head_words_dev(v_dt, HD);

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

    auto load_kv_tile = [&](const uint32_t* Src, uint32_t t0, uint32_t tile_n, uint32_t src_dt, uint32_t h_words) {
        if (src_dt == 2u) {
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
        } else if (src_dt == 1u) {
            constexpr uint32_t kPairsPerRow = HD >> 1u;
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const uint32_t* rp = Src + kv_base_w;
                #pragma unroll
                for (uint32_t p = lane; p < kPairsPerRow; p += 32u) {
                    *reinterpret_cast<uint32_t*>(&s_KV[kt][p << 1u]) = rp[p];
                }
            }
        } else if (src_dt == 0u) {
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
        } else if (src_dt == 5u) {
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
        load_kv_tile(K, t0, tile_n, k_dt, h_words_k);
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
        load_kv_tile(V, t0, tile_n, v_dt, h_words_v);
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

    const uint32_t k_dt      = (kv_dtype == 10u) ? 1u : kv_dtype;
    const uint32_t v_dt      = (kv_dtype == 10u) ? 5u : kv_dtype;
    const uint32_t h_words_k = kv_head_words_dev(k_dt, HD);
    const uint32_t h_words_v = kv_head_words_dev(v_dt, HD);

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

    auto load_kv_tile = [&](const uint32_t* Src, uint32_t t0, uint32_t tile_n, uint32_t src_dt, uint32_t h_words) {
        if (src_dt == 2u) {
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
        } else if (src_dt == 1u) {
            constexpr uint32_t kVecsPerRow = HD >> 3u; // uint4 = 8 halfs (16B)
            for (uint32_t kt = warp; kt < tile_n; kt += 8u) {
                const uint32_t kv_base_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words;
                const uint4* rp = reinterpret_cast<const uint4*>(Src + kv_base_w);
                uint4* dst_v = reinterpret_cast<uint4*>(s_KV + kt * kLdm);
                #pragma unroll
                for (uint32_t v = lane; v < kVecsPerRow; v += 32u) {
                    dst_v[v] = __ldg(rp + v);
                }
            }
        } else if (src_dt == 0u) {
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
        } else if (src_dt == 5u) {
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
        load_kv_tile(K, t0, tile_n, k_dt, h_words_k);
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
        load_kv_tile(V, t0, tile_n, v_dt, h_words_v);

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

template <uint32_t HD, uint32_t KV_DT, bool HI_PREC_Q>
constexpr std::size_t fa2_i8_tc_dyn_smem() noexcept {
    constexpr uint32_t kBr       = (HD == 512u) ? 32u : 128u;
    constexpr bool     kUseF16Pv = (KV_DT >= 15u && KV_DT <= 20u);
    constexpr bool     kIsF16K   = (KV_DT == 12u || KV_DT == 14u || KV_DT == 16u || KV_DT == 20u);
    constexpr uint32_t kLdmB     = kUseF16Pv ? HD : (HD + 16u);
    constexpr uint32_t kQPlanes  = HI_PREC_Q ? 2u : 1u;
    constexpr bool     kAliasSvt = kUseF16Pv && (kIsF16K || HD >= 256u);
    if constexpr (kUseF16Pv) {
        constexpr std::size_t kF16VtB = static_cast<std::size_t>(HD) * 16u * sizeof(uint32_t);
        if constexpr (kAliasSvt) {
            constexpr std::size_t kKB = (kIsF16K ? 64u : 32u) * static_cast<std::size_t>(kLdmB);
            return static_cast<std::size_t>(kQPlanes * kBr) * kLdmB + ((kF16VtB > kKB) ? kF16VtB : kKB);
        } else {
            return static_cast<std::size_t>(kQPlanes * kBr + 32u) * kLdmB + kF16VtB;
        }
    } else {
        constexpr std::size_t kVtB = (static_cast<std::size_t>(HD) * 9u * sizeof(uint32_t) > 32u * static_cast<std::size_t>(kLdmB))
                                   ? (static_cast<std::size_t>(HD) * 9u * sizeof(uint32_t))
                                   : (32u * static_cast<std::size_t>(kLdmB));
        return static_cast<std::size_t>(kQPlanes * kBr + 32u) * kLdmB + kVtB;
    }
}

template <uint32_t HD, uint32_t G_PACK, uint32_t KV_DT = 2u, bool SPLIT_K = false, bool HI_PREC_Q = false>
__global__ void __launch_bounds__(256, (HD <= 128u) ? 2 : 1)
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
    constexpr bool     kSplitD4  = (HD == 512u);   // HD=512: 8 warps = 2 row-groups (kBr=32) x 4 D-quarters (16 tiles/warp)!
    constexpr uint32_t kBr       = kSplitD4 ? 32u : 128u;
    constexpr uint32_t kQPerBlk  = kBr / G_PACK;   // 16 (G_PACK=8), 32 (G_PACK=4), 128 (G_PACK=1) [or /4 for HD=512]
    constexpr uint32_t kGShift   = (G_PACK == 16u) ? 4u : ((G_PACK == 8u) ? 3u : ((G_PACK == 4u) ? 2u : 0u));
    constexpr uint32_t kGMask    = G_PACK - 1u;
    constexpr bool     kUseF16Pv = (KV_DT >= 15u && KV_DT <= 20u);
    constexpr uint32_t kLdmB     = kUseF16Pv ? HD : (HD + 16u); // XOR-swizzled 0-pad for kUseF16Pv (fits 2 CTAs/SM!)
    constexpr uint32_t kSwzMask16 = (HD == 64u) ? 3u : 7u;
    auto swz_qk_b = [](uint32_t row, uint32_t byte_col) -> uint32_t {
        if constexpr (kUseF16Pv) return byte_col ^ ((row & kSwzMask16) << 4u);
        else                     return byte_col;
    };
    constexpr uint32_t kWords    = HD >> 2u;       // 16 / 32 / 64 / 128 uint32s per row
    constexpr uint32_t kRepsMax  = (kWords + 31u) >> 5u; // 1 / 1 / 2 / 4
    constexpr uint32_t kNTiles   = kSplitD4 ? 16u : (HD >> 3u); // 8 / 16 / 32 / 16(x4 warps) m16n8 tiles

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;              // 0..7
    const uint32_t warp_r = kSplitD4 ? (warp >> 2u) : warp;
    const uint32_t warp_d = kSplitD4 ? (warp & 3u) : 0u;
    const uint32_t d_tile_base = kSplitD4 ? (warp_d * 16u) : 0u;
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

    const uint32_t m_base_w     = warp_r * 16u;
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
            if (tig == 0u && warp_d == 0u) {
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

    constexpr bool     kIsInt4_1P  = (KV_DT == 15u || KV_DT == 16u);
    constexpr bool     kIsInt4_2P  = (KV_DT == 11u || KV_DT == 12u);
    constexpr bool     kIsInt4_J2P = (KV_DT == 13u || KV_DT == 14u);
    constexpr bool     kIsInt4V    = (kIsInt4_1P || kIsInt4_2P || kIsInt4_J2P);
    constexpr bool     kIsInt5     = (KV_DT == 17u);
    constexpr bool     kIsInt6     = (KV_DT == 18u);
    constexpr bool     kIsInt56    = (kIsInt5 || kIsInt6);
    constexpr bool     kIsQ8Blk32V = (KV_DT == 19u || KV_DT == 20u);
    constexpr bool     kIsF16K     = (KV_DT == 12u || KV_DT == 14u || KV_DT == 16u || KV_DT == 20u);
    constexpr bool     kIsQ8K      = (KV_DT == 9u  || KV_DT == 11u || KV_DT == 13u || KV_DT == 15u ||
                                      KV_DT == 17u || KV_DT == 18u || KV_DT == 19u);
    constexpr uint32_t kKDt = kIsF16K ? 1u : (kIsQ8K ? 9u : KV_DT);
    constexpr uint32_t kVDt = (KV_DT == 9u) ? 5u
                            : (kIsInt4_1P ? 15u : (kIsInt4_2P ? 11u : (kIsInt4_J2P ? 13u
                            : (kIsInt5 ? 17u : (kIsInt6 ? 18u : (kIsQ8Blk32V ? 9u : KV_DT))))));
    constexpr uint32_t kNBlk32 = (HD + 31u) >> 5u;
    constexpr uint32_t kNBlk16 = (HD + 15u) >> 4u;
    constexpr uint32_t kKScW9  = ((kNBlk32 * 2u) + 3u) >> 2u;
    constexpr uint32_t kScW = (KV_DT == 5u || KV_DT == 9u || kIsInt4V || kIsInt56) ? ((((HD + 15u) >> 4u) + 3u) >> 2u)
                            : (KV_DT == 7u || KV_DT == 8u) ? ((((HD + 31u) >> 5u) + 3u) >> 2u)
                            : 0u;
    const uint32_t h_words_k = kv_head_words_dev(kKDt, HD);
    const uint32_t h_words_v = kv_head_words_dev(kVDt, HD);

    // Dynamic shared memory: with kUsePer32Q (dt=15,17,18,19), Q uses 1 plane + per-32 FP32 scales -> 28 KB at HD=128!
    extern __shared__ __align__(16) uint8_t fa2_smem[];
    constexpr bool     kUsePer32Q = (!HI_PREC_Q && kUseF16Pv && kIsQ8K);
    constexpr bool     kDoHiPrecQ = HI_PREC_Q;
    constexpr uint32_t kQPlanes  = kDoHiPrecQ ? 2u : 1u;
    constexpr bool     kPer32KSc = (KV_DT == 9u || KV_DT == 5u || KV_DT == 7u || KV_DT == 8u || kIsInt4V || kIsInt56 || kIsQ8Blk32V);
    constexpr bool     kPer32VSc = (KV_DT == 9u || KV_DT == 5u || KV_DT == 7u || KV_DT == 8u || kIsQ8Blk32V);
    constexpr bool     kPer16VSc = (kIsInt4V || kIsInt56);
    constexpr bool     kHasVz    = (kIsInt4_1P || kIsInt56);
    constexpr uint32_t kKScCols  = kPer32KSc ? kNBlk32 : 1u;
    int8_t   (*s_Q)[kLdmB]    = reinterpret_cast<int8_t (*)[kLdmB]>(fa2_smem);
    int8_t   (*s_Q_lo)[kLdmB] = reinterpret_cast<int8_t (*)[kLdmB]>(fa2_smem + (kDoHiPrecQ ? (kBr * kLdmB) : 0u));
    int8_t   (*s_K)[kLdmB]    = reinterpret_cast<int8_t (*)[kLdmB]>(fa2_smem + kQPlanes * kBr * kLdmB);
    uint32_t (*s_VT)[9]       = reinterpret_cast<uint32_t (*)[9]>(fa2_smem + (kQPlanes * kBr + 32u) * kLdmB);
    int8_t   (*s_K_lo)[kLdmB] = reinterpret_cast<int8_t (*)[kLdmB]>(s_VT); // Aliased with s_VT during QK for F16 K (dt=12,14,16,20)
    constexpr bool     kAliasSvt = kUseF16Pv && (kIsF16K || HD >= 256u);
    uint32_t (*s_VT_f16)[16]  = reinterpret_cast<uint32_t (*)[16]>(
        kAliasSvt ? reinterpret_cast<uint8_t*>(s_K) : reinterpret_cast<uint8_t*>(s_VT));
    constexpr uint32_t kVScCols = kUseF16Pv ? 1u : (kPer16VSc ? kNBlk16 : (kPer32VSc ? kNBlk32 : (kSplitD4 ? 4u : 1u)));
    __shared__ float s_qsc[kBr][kUsePer32Q ? kNBlk32 : 1u];
    __shared__ float s_ksc[32][kKScCols];
    __shared__ float s_vsc[kUseF16Pv ? 1u : 32u][kVScCols];
    __shared__ float s_vz[(kHasVz && !kUseF16Pv) ? 32u : 1u][(kHasVz && !kUseF16Pv) ? kNBlk16 : 1u];
    __shared__ float s_S[kSplitD4 ? 2u : 1u][kSplitD4 ? 4u : 1u][kSplitD4 ? 32u : 1u][kSplitD4 ? 16u : 1u];

    constexpr uint32_t kKRht = kv_k_rht_block_dev(KV_DT);
    constexpr uint32_t kVRht = kv_v_rht_block_dev(KV_DT);
    constexpr bool     kFuseKVLoad = !kIsF16K && !kAliasSvt && (kIsInt4_1P || kIsInt56 || kIsQ8Blk32V);

    // Helper: collaboratively dequantize 32 KV tokens' V into XOR-swizzled s_VT_f16[HD][16] (zero bank conflicts!).
    auto load_v_to_f16 = [&](uint32_t t0_v, uint32_t tile_n_v) {
        if constexpr (kUseF16Pv) {
            const uint32_t tw  = warp;
            const uint32_t kt0 = tw << 2u;
            const uint32_t v_step = n_kv_heads * h_words_v;
            const uint32_t vb0 = ((t0_v + kt0) * n_kv_heads + kv_h) * h_words_v;
            const uint32_t col0 = tw * 2u;
            const uint32_t col1 = col0 + 1u;
            // Zero-I2F magic-0x6400 FP16 unpack: 0x6400|u == IEEE FP16 (1024.0 + u) bit-exact for u in [0..255]!
            // Eliminates 16x scalar __int2half_rn (I2F+F2F) per thread/tile + warp-broadcasts per-block scales!
            constexpr uint32_t kF16Magic1024 = 0x64006400u;
            constexpr uint32_t kLoadMask = (kWords < 32u) ? ((1u << kWords) - 1u) : 0xFFFFFFFFu;
            if constexpr (kIsQ8Blk32V) {
                const half2 h_m1152 = __float2half2_rn(-1152.0f);
                const bool ok0 = (kt0 + 0u < tile_n_v), ok1 = (kt0 + 1u < tile_n_v);
                const bool ok2 = (kt0 + 2u < tile_n_v), ok3 = (kt0 + 3u < tile_n_v);
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    const uint32_t b32  = w >> 3u;
                    const uint32_t sw_i = b32 >> 1u;
                    const uint32_t sh_s = (b32 & 1u) * 16u;
                    uint32_t sc01_u = 0u, sc23_u = 0u;
                    if ((lane & 7u) == 0u) {
                        const uint32_t s0 = ok0 ? ((__ldg(V + vb0 + 0u * v_step + sw_i) >> sh_s) & 0xFFFFu) : 0u;
                        const uint32_t s1 = ok1 ? ((__ldg(V + vb0 + 1u * v_step + sw_i) >> sh_s) & 0xFFFFu) : 0u;
                        const uint32_t s2 = ok2 ? ((__ldg(V + vb0 + 2u * v_step + sw_i) >> sh_s) & 0xFFFFu) : 0u;
                        const uint32_t s3 = ok3 ? ((__ldg(V + vb0 + 3u * v_step + sw_i) >> sh_s) & 0xFFFFu) : 0u;
                        sc01_u = s0 | (s1 << 16u);
                        sc23_u = s2 | (s3 << 16u);
                    }
                    sc01_u = __shfl_sync(kLoadMask, sc01_u, static_cast<int>(lane & ~7u));
                    sc23_u = __shfl_sync(kLoadMask, sc23_u, static_cast<int>(lane & ~7u));
                    const half2 sc01 = *reinterpret_cast<const half2*>(&sc01_u);
                    const half2 sc23 = *reinterpret_cast<const half2*>(&sc23_u);
                    const uint32_t u0 = (ok0 ? __ldg(V + vb0 + 0u * v_step + kKScW9 + w) : 0u) ^ 0x80808080u;
                    const uint32_t u1 = (ok1 ? __ldg(V + vb0 + 1u * v_step + kKScW9 + w) : 0u) ^ 0x80808080u;
                    const uint32_t u2 = (ok2 ? __ldg(V + vb0 + 2u * v_step + kKScW9 + w) : 0u) ^ 0x80808080u;
                    const uint32_t u3 = (ok3 ? __ldg(V + vb0 + 3u * v_step + kKScW9 + w) : 0u) ^ 0x80808080u;
                    const uint32_t lo01 = __byte_perm(u0, u1, 0x5140u);
                    const uint32_t hi01 = __byte_perm(u0, u1, 0x7362u);
                    const uint32_t lo23 = __byte_perm(u2, u3, 0x5140u);
                    const uint32_t hi23 = __byte_perm(u2, u3, 0x7362u);
                    const uint32_t d_base = w << 2u;
                    auto store_row = [&](uint32_t j, uint32_t p01, uint32_t p23, uint32_t sel) {
                        const uint32_t d_row = d_base + j;
                        const uint32_t swz   = (d_row & 6u) << 1u;
                        const uint32_t r01_u = __byte_perm(p01, kF16Magic1024, sel);
                        const uint32_t r23_u = __byte_perm(p23, kF16Magic1024, sel);
                        const half2 h01 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&r01_u), h_m1152), sc01);
                        const half2 h23 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&r23_u), h_m1152), sc23);
                        s_VT_f16[d_row][col0 ^ swz] = *reinterpret_cast<const uint32_t*>(&h01);
                        s_VT_f16[d_row][col1 ^ swz] = *reinterpret_cast<const uint32_t*>(&h23);
                    };
                    store_row(0u, lo01, lo23, 0x5150u);
                    store_row(1u, lo01, lo23, 0x5352u);
                    store_row(2u, hi01, hi23, 0x5150u);
                    store_row(3u, hi01, hi23, 0x5352u);
                }
            } else if constexpr (kIsInt56) {
                constexpr uint32_t kDatW = HD >> 3u;
                constexpr float kInvLvl  = kIsInt5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
                const half2 h_mbias      = __float2half2_rn(kIsInt5 ? -1040.0f : -1056.0f);
                const uint32_t lo_off    = 1u + 2u * kScW;
                const uint32_t hi_off    = lo_off + kDatW;
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    const uint32_t b16 = w >> 2u;
                    const uint32_t b_w = b16 >> 2u;
                    const uint32_t b_s = (b16 & 3u) * 8u;
                    const uint32_t dw  = w >> 1u;
                    const uint32_t lo_sh    = (w & 1u) * 16u;
                    const uint32_t hi_w_idx = kIsInt5 ? (w >> 3u) : (w >> 2u);
                    const uint32_t hi_sh    = kIsInt5 ? ((w & 7u) * 4u) : ((w & 3u) * 8u);
                    uint32_t sc01_u = 0u, sc23_u = 0u, ze01_u = 0u, ze23_u = 0u;
                    if ((lane & 3u) == 0u) {
                        float sc[4], ze[4];
                        #pragma unroll
                        for (uint32_t t = 0u; t < 4u; ++t) {
                            if (kt0 + t < tile_n_v) {
                                const uint32_t vbt = vb0 + t * v_step;
                                const uint32_t hdr = __ldg(V + vbt);
                                const float gs_s = kv_f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (kInvLvl * (1.0f / 255.0f));
                                const float gz_s = kv_f16_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
                                const uint32_t su = (__ldg(V + vbt + 1u + b_w) >> b_s) & 0xFFu;
                                const int8_t   zi = static_cast<int8_t>((__ldg(V + vbt + 1u + kScW + b_w) >> b_s) & 0xFFu);
                                sc[t] = gs_s * static_cast<float>(su);
                                ze[t] = gz_s * static_cast<float>(zi) + 0.5f * sc[t];
                            } else {
                                sc[t] = 0.0f; ze[t] = 0.0f;
                            }
                        }
                        const half2 h_s01 = __floats2half2_rn(sc[0], sc[1]);
                        const half2 h_s23 = __floats2half2_rn(sc[2], sc[3]);
                        const half2 h_z01 = __floats2half2_rn(ze[0], ze[1]);
                        const half2 h_z23 = __floats2half2_rn(ze[2], ze[3]);
                        sc01_u = *reinterpret_cast<const uint32_t*>(&h_s01);
                        sc23_u = *reinterpret_cast<const uint32_t*>(&h_s23);
                        ze01_u = *reinterpret_cast<const uint32_t*>(&h_z01);
                        ze23_u = *reinterpret_cast<const uint32_t*>(&h_z23);
                    }
                    const int src_l = static_cast<int>(lane & ~3u);
                    sc01_u = __shfl_sync(kLoadMask, sc01_u, src_l);
                    sc23_u = __shfl_sync(kLoadMask, sc23_u, src_l);
                    ze01_u = __shfl_sync(kLoadMask, ze01_u, src_l);
                    ze23_u = __shfl_sync(kLoadMask, ze23_u, src_l);
                    const half2 sc01 = *reinterpret_cast<const half2*>(&sc01_u);
                    const half2 sc23 = *reinterpret_cast<const half2*>(&sc23_u);
                    const half2 ze01 = *reinterpret_cast<const half2*>(&ze01_u);
                    const half2 ze23 = *reinterpret_cast<const half2*>(&ze23_u);
                    uint32_t vu[4];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        if (kt0 + t < tile_n_v) {
                            const uint32_t vbt = vb0 + t * v_step;
                            const uint32_t lp = __ldg(V + vbt + lo_off + dw) >> lo_sh;
                            const uint32_t hp = __ldg(V + vbt + hi_off + hi_w_idx) >> hi_sh;
                            vu[t] = kv_int56_unpack4_u8_swar<kIsInt5>(lp, hp);
                        } else {
                            vu[t] = 0u;
                        }
                    }
                    const uint32_t lo01 = __byte_perm(vu[0], vu[1], 0x5140u);
                    const uint32_t hi01 = __byte_perm(vu[0], vu[1], 0x7362u);
                    const uint32_t lo23 = __byte_perm(vu[2], vu[3], 0x5140u);
                    const uint32_t hi23 = __byte_perm(vu[2], vu[3], 0x7362u);
                    const uint32_t d_base = w << 2u;
                    auto store_row = [&](uint32_t j, uint32_t p01, uint32_t p23, uint32_t sel) {
                        const uint32_t d_row = d_base + j;
                        const uint32_t swz   = (d_row & 6u) << 1u;
                        const uint32_t r01_u = __byte_perm(p01, kF16Magic1024, sel);
                        const uint32_t r23_u = __byte_perm(p23, kF16Magic1024, sel);
                        const half2 h01 = __hfma2(__hadd2(*reinterpret_cast<const half2*>(&r01_u), h_mbias), sc01, ze01);
                        const half2 h23 = __hfma2(__hadd2(*reinterpret_cast<const half2*>(&r23_u), h_mbias), sc23, ze23);
                        s_VT_f16[d_row][col0 ^ swz] = *reinterpret_cast<const uint32_t*>(&h01);
                        s_VT_f16[d_row][col1 ^ swz] = *reinterpret_cast<const uint32_t*>(&h23);
                    };
                    store_row(0u, lo01, lo23, 0x5150u);
                    store_row(1u, lo01, lo23, 0x5352u);
                    store_row(2u, hi01, hi23, 0x5150u);
                    store_row(3u, hi01, hi23, 0x5352u);
                }
            } else if constexpr (kIsInt4_1P) {
                const half2 h_m1031   = __float2half2_rn(-1031.0f);
                const uint32_t p0_off = 1u + 2u * kScW;
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    const uint32_t b16 = w >> 2u;
                    const uint32_t b_w = b16 >> 2u;
                    const uint32_t b_s = (b16 & 3u) * 8u;
                    const uint32_t dw  = w >> 1u;
                    const uint32_t sh  = (w & 1u) * 16u;
                    uint32_t sc01_u = 0u, sc23_u = 0u, ze01_u = 0u, ze23_u = 0u;
                    if ((lane & 3u) == 0u) {
                        float sc[4], ze[4];
                        #pragma unroll
                        for (uint32_t t = 0u; t < 4u; ++t) {
                            if (kt0 + t < tile_n_v) {
                                const uint32_t vbt = vb0 + t * v_step;
                                const float g = __uint_as_float(__ldg(V + vbt));
                                const uint32_t sw = __ldg(V + vbt + 1u + b_w);
                                const uint32_t zw = __ldg(V + vbt + 1u + kScW + b_w);
                                sc[t] = g * kv_fp8_e4m3_pos_to_f32((sw >> b_s) & 0xFFu);
                                ze[t] = g * 7.0f * kv_fp8_e4m3_signed_to_f32((zw >> b_s) & 0xFFu);
                            } else {
                                sc[t] = 0.0f; ze[t] = 0.0f;
                            }
                        }
                        const half2 h_s01 = __floats2half2_rn(sc[0], sc[1]);
                        const half2 h_s23 = __floats2half2_rn(sc[2], sc[3]);
                        const half2 h_z01 = __floats2half2_rn(ze[0], ze[1]);
                        const half2 h_z23 = __floats2half2_rn(ze[2], ze[3]);
                        sc01_u = *reinterpret_cast<const uint32_t*>(&h_s01);
                        sc23_u = *reinterpret_cast<const uint32_t*>(&h_s23);
                        ze01_u = *reinterpret_cast<const uint32_t*>(&h_z01);
                        ze23_u = *reinterpret_cast<const uint32_t*>(&h_z23);
                    }
                    const int src_l = static_cast<int>(lane & ~3u);
                    sc01_u = __shfl_sync(kLoadMask, sc01_u, src_l);
                    sc23_u = __shfl_sync(kLoadMask, sc23_u, src_l);
                    ze01_u = __shfl_sync(kLoadMask, ze01_u, src_l);
                    ze23_u = __shfl_sync(kLoadMask, ze23_u, src_l);
                    const half2 sc01 = *reinterpret_cast<const half2*>(&sc01_u);
                    const half2 sc23 = *reinterpret_cast<const half2*>(&sc23_u);
                    const half2 ze01 = *reinterpret_cast<const half2*>(&ze01_u);
                    const half2 ze23 = *reinterpret_cast<const half2*>(&ze23_u);
                    uint32_t nib[4];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        nib[t] = (kt0 + t < tile_n_v) ? (__ldg(V + vb0 + t * v_step + p0_off + dw) >> sh) : 0u;
                    }
                    auto sm_to_u7 = [](uint32_t n) -> uint32_t {
                        const uint32_t m = n & 7u;
                        return (n & 8u) ? (7u - m) : (7u + m);
                    };
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t d_row = (w << 2u) + j;
                        const uint32_t swz   = (d_row & 6u) << 1u;
                        const uint32_t r01_u = kF16Magic1024 | sm_to_u7(nib[0] >> (j * 4u)) | (sm_to_u7(nib[1] >> (j * 4u)) << 16u);
                        const uint32_t r23_u = kF16Magic1024 | sm_to_u7(nib[2] >> (j * 4u)) | (sm_to_u7(nib[3] >> (j * 4u)) << 16u);
                        const half2 h01 = __hfma2(__hadd2(*reinterpret_cast<const half2*>(&r01_u), h_m1031), sc01, ze01);
                        const half2 h23 = __hfma2(__hadd2(*reinterpret_cast<const half2*>(&r23_u), h_m1031), sc23, ze23);
                        s_VT_f16[d_row][col0 ^ swz] = *reinterpret_cast<const uint32_t*>(&h01);
                        s_VT_f16[d_row][col1 ^ swz] = *reinterpret_cast<const uint32_t*>(&h23);
                    }
                }
            }
        }
    };

    constexpr float kLog2E = 1.4426950408889634f;
    const bool use_softcap = (logit_softcap > 0.0f);
    const float scale_eff = use_softcap ? scale : (scale * kLog2E);

    // 1. Load & quantize Q[kBr][HD] -> s_Q (+ optional X08 15-bit residual s_Q_lo or per-32 block scales)!
    for (uint32_t r = warp; r < kBr; r += 8u) {
        const uint32_t tq = q0 + (r >> kGShift);
        const uint32_t h  = h_base + (r & kGMask);
        if (tq < seq_q) {
            const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
            if constexpr (kUsePer32Q) {
                // Per-32-element block INT8 Q matching Q8_0 K & RHT-32 1:1 (single Q plane, 3-step shfl!).
                if constexpr (kWords >= 32u) {
                    #pragma unroll
                    for (uint32_t b = 0u; b < (kWords >> 5u); ++b) {
                        const uint32_t w = b * 32u + lane;
                        const uint32_t d_base = w << 2u;
                        const float4 f4 = *reinterpret_cast<const float4*>(qp + d_base);
                        float q4[4] = {f4.x, f4.y, f4.z, f4.w};
                        if constexpr (kKRht == 32u) {
                            kv_rht32_reg_fwd<4u>(q4, d_base);
                        }
                        float am32 = fmaxf(fmaxf(fabsf(q4[0]), fabsf(q4[1])), fmaxf(fabsf(q4[2]), fabsf(q4[3])));
                        am32 = fmaxf(am32, __shfl_xor_sync(0xFFFFFFFFu, am32, 4));
                        am32 = fmaxf(am32, __shfl_xor_sync(0xFFFFFFFFu, am32, 2));
                        am32 = fmaxf(am32, __shfl_xor_sync(0xFFFFFFFFu, am32, 1));
                        const float q_sc = am32 * (1.0f / 127.0f);
                        const float inv  = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
                        if ((lane & 7u) == 0u) s_qsc[r][(b << 2u) + (lane >> 3u)] = q_sc * scale_eff;
                        uint32_t pk = 0u;
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            int qi = max(-127, min(127, __float2int_rn(q4[j] * inv)));
                            pk |= (static_cast<uint32_t>(qi) & 0xFFu) << (j * 8u);
                        }
                        *reinterpret_cast<uint32_t*>(&s_Q[r][swz_qk_b(r, d_base)]) = pk;
                    }
                } else {
                    float4 f4 = (lane < kWords) ? *reinterpret_cast<const float4*>(qp + (lane << 2u)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float q4[4] = {f4.x, f4.y, f4.z, f4.w};
                    if constexpr (kKRht == 32u) {
                        kv_rht32_reg_fwd<4u>(q4, lane << 2u);
                    }
                    float am32 = (lane < kWords) ? fmaxf(fmaxf(fabsf(q4[0]), fabsf(q4[1])), fmaxf(fabsf(q4[2]), fabsf(q4[3]))) : 0.0f;
                    am32 = fmaxf(am32, __shfl_xor_sync(0xFFFFFFFFu, am32, 4));
                    am32 = fmaxf(am32, __shfl_xor_sync(0xFFFFFFFFu, am32, 2));
                    am32 = fmaxf(am32, __shfl_xor_sync(0xFFFFFFFFu, am32, 1));
                    const float q_sc = am32 * (1.0f / 127.0f);
                    const float inv  = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
                    if (lane < kWords) {
                        if ((lane & 7u) == 0u) s_qsc[r][lane >> 3u] = q_sc * scale_eff;
                        uint32_t pk = 0u;
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            int qi = max(-127, min(127, __float2int_rn(q4[j] * inv)));
                            pk |= (static_cast<uint32_t>(qi) & 0xFFu) << (j * 8u);
                        }
                        *reinterpret_cast<uint32_t*>(&s_Q[r][swz_qk_b(r, lane << 2u)]) = pk;
                    }
                }
            } else {
                float amax = 0.0f;
                if constexpr (kWords >= 32u) {
                    float q_tmp[HD >> 5u];
                    #pragma unroll
                    for (uint32_t b = 0u; b < (kWords >> 5u); ++b) {
                        const uint32_t d_base = (b * 32u + lane) << 2u;
                        const float4 f4 = *reinterpret_cast<const float4*>(qp + d_base);
                        q_tmp[b * 4u + 0u] = f4.x; q_tmp[b * 4u + 1u] = f4.y;
                        q_tmp[b * 4u + 2u] = f4.z; q_tmp[b * 4u + 3u] = f4.w;
                        if constexpr (kKRht == 32u) {
                            kv_rht32_reg_fwd<4u>(&q_tmp[b * 4u], d_base);
                        }
                        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(q_tmp[b * 4u + 0u]), fabsf(q_tmp[b * 4u + 1u])),
                                                 fmaxf(fabsf(q_tmp[b * 4u + 2u]), fabsf(q_tmp[b * 4u + 3u]))));
                    }
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                    const float q_sc = amax * (1.0f / 127.0f);
                    const float inv  = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
                    if (lane == 0u) s_qsc[r][0u] = q_sc;
                    #pragma unroll
                    for (uint32_t b = 0u; b < (kWords >> 5u); ++b) {
                        const uint32_t w = b * 32u + lane;
                        uint32_t pk = 0u;
                        uint32_t pk_lo = 0u;
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const float qs = q_tmp[b * 4u + j] * inv;
                            int qi = max(-127, min(127, __float2int_rn(qs)));
                            pk |= (static_cast<uint32_t>(qi) & 0xFFu) << (j * 8u);
                            if constexpr (kDoHiPrecQ) {
                                int qlo = max(-127, min(127, __float2int_rn((qs - static_cast<float>(qi)) * 128.0f)));
                                pk_lo |= (static_cast<uint32_t>(qlo) & 0xFFu) << (j * 8u);
                            }
                        }
                        const uint32_t qb = swz_qk_b(r, w << 2u);
                        *reinterpret_cast<uint32_t*>(&s_Q[r][qb]) = pk;
                        if constexpr (kDoHiPrecQ) *reinterpret_cast<uint32_t*>(&s_Q_lo[r][qb]) = pk_lo;
                    }
                } else {
                    float4 f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (lane < kWords) {
                        f4 = *reinterpret_cast<const float4*>(qp + (lane << 2u));
                    }
                    if constexpr (kKRht == 32u) {
                        float q4[4] = {f4.x, f4.y, f4.z, f4.w};
                        kv_rht32_reg_fwd<4u>(q4, lane << 2u);
                        f4 = make_float4(q4[0], q4[1], q4[2], q4[3]);
                    }
                    if (lane < kWords) {
                        amax = fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f4.z), fabsf(f4.w)));
                    }
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                    const float q_sc = amax * (1.0f / 127.0f);
                    const float inv  = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
                    if (lane == 0u) s_qsc[r][0u] = q_sc;
                    if (lane < kWords) {
                        const float s0 = f4.x * inv, s1 = f4.y * inv, s2 = f4.z * inv, s3 = f4.w * inv;
                        int q0i = max(-127, min(127, __float2int_rn(s0)));
                        int q1i = max(-127, min(127, __float2int_rn(s1)));
                        int q2i = max(-127, min(127, __float2int_rn(s2)));
                        int q3i = max(-127, min(127, __float2int_rn(s3)));
                        const uint32_t qb = swz_qk_b(r, lane << 2u);
                        *reinterpret_cast<uint32_t*>(&s_Q[r][qb]) =
                            (static_cast<uint32_t>(q0i) & 0xFFu) |
                            ((static_cast<uint32_t>(q1i) & 0xFFu) << 8u) |
                            ((static_cast<uint32_t>(q2i) & 0xFFu) << 16u) |
                            ((static_cast<uint32_t>(q3i) & 0xFFu) << 24u);
                        if constexpr (kDoHiPrecQ) {
                            int l0i = max(-127, min(127, __float2int_rn((s0 - static_cast<float>(q0i)) * 128.0f)));
                            int l1i = max(-127, min(127, __float2int_rn((s1 - static_cast<float>(q1i)) * 128.0f)));
                            int l2i = max(-127, min(127, __float2int_rn((s2 - static_cast<float>(q2i)) * 128.0f)));
                            int l3i = max(-127, min(127, __float2int_rn((s3 - static_cast<float>(q3i)) * 128.0f)));
                            *reinterpret_cast<uint32_t*>(&s_Q_lo[r][qb]) =
                                (static_cast<uint32_t>(l0i) & 0xFFu) |
                                ((static_cast<uint32_t>(l1i) & 0xFFu) << 8u) |
                                ((static_cast<uint32_t>(l2i) & 0xFFu) << 16u) |
                                ((static_cast<uint32_t>(l3i) & 0xFFu) << 24u);
                        }
                    }
                }
            }
        } else {
            if constexpr (kUsePer32Q) {
                if (lane < kNBlk32) s_qsc[r][lane] = 0.0f;
            } else {
                if (lane == 0u) s_qsc[r][0u] = 0.0f;
            }
            for (uint32_t w = lane; w < kWords; w += 32u) {
                const uint32_t qb = swz_qk_b(r, w << 2u);
                *reinterpret_cast<uint32_t*>(&s_Q[r][qb]) = 0u;
                if constexpr (kDoHiPrecQ) *reinterpret_cast<uint32_t*>(&s_Q_lo[r][qb]) = 0u;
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

    const float qsc0_s = kUsePer32Q ? 1.0f : (s_qsc[r0_w][0u] * scale_eff);
    const float qsc1_s = kUsePer32Q ? 1.0f : (s_qsc[r1_w][0u] * scale_eff);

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
            const uint32_t b0 = ((t0 + kt0 + 0u) * n_kv_heads + kv_h) * h_words_k;
            const uint32_t b1 = ((t0 + kt0 + 1u) * n_kv_heads + kv_h) * h_words_k;
            const uint32_t b2 = ((t0 + kt0 + 2u) * n_kv_heads + kv_h) * h_words_k;
            const uint32_t b3 = ((t0 + kt0 + 3u) * n_kv_heads + kv_h) * h_words_k;
            const uint32_t bv0 = ((t0 + kt0 + 0u) * n_kv_heads + kv_h) * h_words_v;
            const uint32_t bv1 = ((t0 + kt0 + 1u) * n_kv_heads + kv_h) * h_words_v;
            const uint32_t bv2 = ((t0 + kt0 + 2u) * n_kv_heads + kv_h) * h_words_v;
            const uint32_t bv3 = ((t0 + kt0 + 3u) * n_kv_heads + kv_h) * h_words_v;
            if constexpr (kIsInt4V || kIsInt56 || kIsQ8Blk32V) {
                if constexpr (kIsQ8K) {
                    if (lane < kKScW9) {
                        const uint32_t w0 = v0 ? __ldg(K + b0 + lane) : 0u;
                        const uint32_t w1 = v1 ? __ldg(K + b1 + lane) : 0u;
                        const uint32_t w2 = v2 ? __ldg(K + b2 + lane) : 0u;
                        const uint32_t w3 = v3 ? __ldg(K + b3 + lane) : 0u;
                        const uint32_t bb = lane << 1u;
                        if (bb < kNBlk32) {
                            s_ksc[kt0 + 0u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w0 & 0xFFFFu));
                            s_ksc[kt0 + 1u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w1 & 0xFFFFu));
                            s_ksc[kt0 + 2u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w2 & 0xFFFFu));
                            s_ksc[kt0 + 3u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w3 & 0xFFFFu));
                        }
                        if (bb + 1u < kNBlk32) {
                            s_ksc[kt0 + 0u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w0 >> 16u));
                            s_ksc[kt0 + 1u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w1 >> 16u));
                            s_ksc[kt0 + 2u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w2 >> 16u));
                            s_ksc[kt0 + 3u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w3 >> 16u));
                        }
                    }
                    for (uint32_t w = lane; w < kWords; w += 32u) {
                        const uint32_t wb = w << 2u;
                        *reinterpret_cast<uint32_t*>(&s_K[kt0 + 0u][swz_qk_b(kt0 + 0u, wb)]) = v0 ? __ldg(K + b0 + kKScW9 + w) : 0u;
                        *reinterpret_cast<uint32_t*>(&s_K[kt0 + 1u][swz_qk_b(kt0 + 1u, wb)]) = v1 ? __ldg(K + b1 + kKScW9 + w) : 0u;
                        *reinterpret_cast<uint32_t*>(&s_K[kt0 + 2u][swz_qk_b(kt0 + 2u, wb)]) = v2 ? __ldg(K + b2 + kKScW9 + w) : 0u;
                        *reinterpret_cast<uint32_t*>(&s_K[kt0 + 3u][swz_qk_b(kt0 + 3u, wb)]) = v3 ? __ldg(K + b3 + kKScW9 + w) : 0u;
                    }
                    // Fused K+V load for Q8_INT4/INT5/INT6/INT8: overlaps V DRAM latency with K and eliminates 2 __syncthreads() per tile!
                    if constexpr (kFuseKVLoad && kUseF16Pv) {
                        load_v_to_f16(t0, tile_n);
                    } else if constexpr (kFuseKVLoad) {
                        const uint32_t vb_f[4] = {bv0, bv1, bv2, bv3};
                        const bool vv_f[4] = {v0, v1, v2, v3};
                        if constexpr (kIsQ8Blk32V) {
                            if (lane < kKScW9) {
                                const uint32_t w0 = v0 ? __ldg(V + bv0 + lane) : 0u;
                                const uint32_t w1 = v1 ? __ldg(V + bv1 + lane) : 0u;
                                const uint32_t w2 = v2 ? __ldg(V + bv2 + lane) : 0u;
                                const uint32_t w3 = v3 ? __ldg(V + bv3 + lane) : 0u;
                                const uint32_t bb = lane << 1u;
                                if (bb < kNBlk32) {
                                    s_vsc[kt0 + 0u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w0 & 0xFFFFu));
                                    s_vsc[kt0 + 1u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w1 & 0xFFFFu));
                                    s_vsc[kt0 + 2u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w2 & 0xFFFFu));
                                    s_vsc[kt0 + 3u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w3 & 0xFFFFu));
                                }
                                if (bb + 1u < kNBlk32) {
                                    s_vsc[kt0 + 0u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w0 >> 16u));
                                    s_vsc[kt0 + 1u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w1 >> 16u));
                                    s_vsc[kt0 + 2u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w2 >> 16u));
                                    s_vsc[kt0 + 3u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w3 >> 16u));
                                }
                            }
                            for (uint32_t w = lane; w < kWords; w += 32u) {
                                const uint32_t vw0 = v0 ? __ldg(V + bv0 + kKScW9 + w) : 0u;
                                const uint32_t vw1 = v1 ? __ldg(V + bv1 + kKScW9 + w) : 0u;
                                const uint32_t vw2 = v2 ? __ldg(V + bv2 + kKScW9 + w) : 0u;
                                const uint32_t vw3 = v3 ? __ldg(V + bv3 + kKScW9 + w) : 0u;
                                uint32_t c0, c1, c2, c3;
                                kv_transpose_4x4_u8(vw0, vw1, vw2, vw3, c0, c1, c2, c3);
                                const uint32_t d_base = w << 2u;
                                s_VT[d_base + 0u][tw] = c0; s_VT[d_base + 1u][tw] = c1;
                                s_VT[d_base + 2u][tw] = c2; s_VT[d_base + 3u][tw] = c3;
                            }
                        } else if constexpr (kIsInt56) {
                            constexpr uint32_t kDatW = HD >> 3u;
                            constexpr float kInvLvl = kIsInt5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
                            const uint32_t lo_off = 1u + 2u * kScW;
                            const uint32_t hi_off = lo_off + kDatW;
                            #pragma unroll
                            for (uint32_t t = 0u; t < 4u; ++t) {
                                if (lane < kNBlk16) {
                                    if (vv_f[t]) {
                                        const uint32_t hdr = __ldg(V + vb_f[t]);
                                        const float gs_step = kv_f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (kInvLvl * (1.0f / 255.0f));
                                        const float gz_step = kv_f16_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
                                        const uint32_t su = (__ldg(V + vb_f[t] + 1u + (lane >> 2u)) >> ((lane & 3u) * 8u)) & 0xFFu;
                                        const int8_t   zi = static_cast<int8_t>((__ldg(V + vb_f[t] + 1u + kScW + (lane >> 2u)) >> ((lane & 3u) * 8u)) & 0xFFu);
                                        const float sc_b  = gs_step * static_cast<float>(su);
                                        s_vsc[kt0 + t][lane] = sc_b;
                                        s_vz[kt0 + t][lane]  = gz_step * static_cast<float>(zi) + 0.5f * sc_b;
                                    } else {
                                        s_vsc[kt0 + t][lane] = 0.0f;
                                        s_vz[kt0 + t][lane]  = 0.0f;
                                    }
                                }
                            }
                            for (uint32_t w = lane; w < kWords; w += 32u) {
                                const uint32_t dw = w >> 1u;
                                const uint32_t lo_sh = (w & 1u) * 16u;
                                const uint32_t hi_w_idx = kIsInt5 ? (w >> 3u) : (w >> 2u);
                                const uint32_t hi_sh    = kIsInt5 ? ((w & 7u) * 4u) : ((w & 3u) * 8u);
                                uint32_t vw[4];
                                #pragma unroll
                                for (uint32_t t = 0u; t < 4u; ++t) {
                                    if (!vv_f[t]) {
                                        vw[t] = 0u;
                                    } else {
                                        const uint32_t lp = __ldg(V + vb_f[t] + lo_off + dw) >> lo_sh;
                                        const uint32_t hp = __ldg(V + vb_f[t] + hi_off + hi_w_idx) >> hi_sh;
                                        vw[t] = kv_int56_unpack4_swar<kIsInt5>(lp, hp);
                                    }
                                }
                                uint32_t c0, c1, c2, c3;
                                kv_transpose_4x4_u8(vw[0], vw[1], vw[2], vw[3], c0, c1, c2, c3);
                                const uint32_t d_base = w << 2u;
                                s_VT[d_base + 0u][tw] = c0; s_VT[d_base + 1u][tw] = c1;
                                s_VT[d_base + 2u][tw] = c2; s_VT[d_base + 3u][tw] = c3;
                            }
                        } else if constexpr (kIsInt4_1P) {
                            const uint32_t p0_off = 1u + 2u * kScW;
                            #pragma unroll
                            for (uint32_t t = 0u; t < 4u; ++t) {
                                if (lane < kNBlk16) {
                                    if (vv_f[t]) {
                                        const float g = __uint_as_float(__ldg(V + vb_f[t]));
                                        const uint32_t sw = __ldg(V + vb_f[t] + 1u + (lane >> 2u));
                                        const uint32_t zw = __ldg(V + vb_f[t] + 1u + kScW + (lane >> 2u));
                                        s_vsc[kt0 + t][lane] = g * kv_fp8_e4m3_pos_to_f32((sw >> ((lane & 3u) * 8u)) & 0xFFu);
                                        s_vz[kt0 + t][lane]  = g * 7.0f * kv_fp8_e4m3_signed_to_f32((zw >> ((lane & 3u) * 8u)) & 0xFFu);
                                    } else {
                                        s_vsc[kt0 + t][lane] = 0.0f;
                                        s_vz[kt0 + t][lane]  = 0.0f;
                                    }
                                }
                            }
                            for (uint32_t w = lane; w < kWords; w += 32u) {
                                const uint32_t dw = w >> 1u;
                                const uint32_t sh = (w & 1u) * 16u;
                                uint32_t vw[4];
                                #pragma unroll
                                for (uint32_t t = 0u; t < 4u; ++t) {
                                    vw[t] = vv_f[t] ? kv_int4_sm4_to_i8x4(__ldg(V + vb_f[t] + p0_off + dw) >> sh) : 0u;
                                }
                                uint32_t c0, c1, c2, c3;
                                kv_transpose_4x4_u8(vw[0], vw[1], vw[2], vw[3], c0, c1, c2, c3);
                                const uint32_t d_base = w << 2u;
                                s_VT[d_base + 0u][tw] = c0; s_VT[d_base + 1u][tw] = c1;
                                s_VT[d_base + 2u][tw] = c2; s_VT[d_base + 3u][tw] = c3;
                            }
                        }
                    }
                } else {
                    // F16 K (dt=12, 14): lossless 15-bit (K_hi + K_lo/128) per-32-elem quantization (>11-bit FP16 mantissa!)
                    const uint32_t kb_arr[4] = {b0, b1, b2, b3};
                    const bool kv_ok[4] = {v0, v1, v2, v3};
                    const uint32_t sub16 = lane & 15u;
                    const uint32_t half_w = lane >> 4u;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const uint32_t kt = kt0 + t;
                        const bool ok = kv_ok[t];
                        const uint32_t base = kb_arr[t];
                        #pragma unroll
                        for (uint32_t pair = 0u; pair < (kNBlk32 >> 1u); ++pair) {
                            const uint32_t b32 = pair * 2u + half_w;
                            const uint32_t w_idx = (b32 << 4u) + sub16;
                            float x0 = 0.0f, x1 = 0.0f;
                            if (ok) {
                                const uint32_t pk = __ldg(K + base + w_idx);
                                const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&pk));
                                x0 = f2.x; x1 = f2.y;
                            }
                            float am = fmaxf(fabsf(x0), fabsf(x1));
                            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
                            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
                            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                            const float ksc = am * (1.0f / 127.0f);
                            const float inv = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;
                            if (sub16 == 0u) s_ksc[kt][b32] = ksc;
                            const float u0 = x0 * inv, u1 = x1 * inv;
                            const int h0i = max(-127, min(127, __float2int_rn(u0)));
                            const int h1i = max(-127, min(127, __float2int_rn(u1)));
                            const int l0i = max(-127, min(127, __float2int_rn((u0 - static_cast<float>(h0i)) * 128.0f)));
                            const int l1i = max(-127, min(127, __float2int_rn((u1 - static_cast<float>(h1i)) * 128.0f)));
                            const uint32_t ph2 = (static_cast<uint32_t>(h0i) & 0xFFu) | ((static_cast<uint32_t>(h1i) & 0xFFu) << 8u);
                            const uint32_t pl2 = (static_cast<uint32_t>(l0i) & 0xFFu) | ((static_cast<uint32_t>(l1i) & 0xFFu) << 8u);
                            const uint32_t ph2_nb = __shfl_xor_sync(0xFFFFFFFFu, ph2, 1);
                            const uint32_t pl2_nb = __shfl_xor_sync(0xFFFFFFFFu, pl2, 1);
                            if ((sub16 & 1u) == 0u) {
                                const uint32_t d_byte = swz_qk_b(kt, (b32 << 5u) + (sub16 << 1u));
                                *reinterpret_cast<uint32_t*>(&s_K[kt][d_byte])    = ph2 | (ph2_nb << 16u);
                                *reinterpret_cast<uint32_t*>(&s_K_lo[kt][d_byte]) = pl2 | (pl2_nb << 16u);
                            }
                        }
                    }
                }
            } else if constexpr (KV_DT == 2u) {
                if (lane == 0u) {
                    s_ksc[kt0 + 0u][0u] = v0 ? __uint_as_float(__ldg(K + b0)) : 0.0f;
                    s_ksc[kt0 + 1u][0u] = v1 ? __uint_as_float(__ldg(K + b1)) : 0.0f;
                    s_ksc[kt0 + 2u][0u] = v2 ? __uint_as_float(__ldg(K + b2)) : 0.0f;
                    s_ksc[kt0 + 3u][0u] = v3 ? __uint_as_float(__ldg(K + b3)) : 0.0f;
                    #pragma unroll
                    for (uint32_t q = 0u; q < kVScCols; ++q) {
                        s_vsc[kt0 + 0u][q] = v0 ? __uint_as_float(__ldg(V + b0)) : 0.0f;
                        s_vsc[kt0 + 1u][q] = v1 ? __uint_as_float(__ldg(V + b1)) : 0.0f;
                        s_vsc[kt0 + 2u][q] = v2 ? __uint_as_float(__ldg(V + b2)) : 0.0f;
                        s_vsc[kt0 + 3u][q] = v3 ? __uint_as_float(__ldg(V + b3)) : 0.0f;
                    }
                }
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
                    uint32_t c0, c1, c2, c3;
                    kv_transpose_4x4_u8(vw0, vw1, vw2, vw3, c0, c1, c2, c3);
                    const uint32_t d_base = w << 2u;
                    s_VT[d_base + 0u][tw] = c0;
                    s_VT[d_base + 1u][tw] = c1;
                    s_VT[d_base + 2u][tw] = c2;
                    s_VT[d_base + 3u][tw] = c3;
                }
            } else {
                // Pure-integer zero-FP16/FP32 re-quantized INT8 load for NVFP4(5), FP8(6), MXFP8(7), MXFP4(8)!
                auto store_vt4 = [&](uint32_t d_base, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
                    uint32_t c0, c1, c2, c3;
                    kv_transpose_4x4_u8(w0, w1, w2, w3, c0, c1, c2, c3);
                    s_VT[d_base + 0u][tw] = c0;
                    s_VT[d_base + 1u][tw] = c1;
                    s_VT[d_base + 2u][tw] = c2;
                    s_VT[d_base + 3u][tw] = c3;
                };
                // Pure-integer scale normalization into int8 [-127, 127] (NO FP16/FP32 KV dequant!)
                // MXFP8 (7) and MXFP4 (8) preserve exact per-32-elem UE8M0 micro-block scales (ZERO per-head collapse!).
                auto load_tok_i8 = [&](const uint32_t* Src, uint32_t base, bool ok, float& out_sc, float* sc_blk_dst, uint32_t* out_w) {
                    if (!ok) {
                        out_sc = 0.0f;
                        if (sc_blk_dst && lane < kNBlk32) sc_blk_dst[lane] = 0.0f;
                        #pragma unroll
                        for (uint32_t r = 0u; r < kRepsMax; ++r) out_w[r] = 0u;
                        return;
                    }
                    if constexpr (KV_DT == 6u) {
                        // FP8: pure integer exponent alignment across head -> int8 [-120, 120]
                        const float hsc = __uint_as_float(__ldg(Src + base));
                        uint32_t emax = 1u;
                        uint32_t raw[kRepsMax];
                        #pragma unroll
                        for (uint32_t r = 0u; r < kRepsMax; ++r) raw[r] = 0u;
                        for (uint32_t w = lane; w < kWords; w += 32u) {
                            const uint32_t r = __ldg(Src + base + 1u + w);
                            raw[w >> 5u] = r;
                            emax = max(emax, kv_fp8x4_max_exp(r));
                        }
                        emax = max(emax, __shfl_xor_sync(0xFFFFFFFFu, emax, 16));
                        emax = max(emax, __shfl_xor_sync(0xFFFFFFFFu, emax, 8));
                        emax = max(emax, __shfl_xor_sync(0xFFFFFFFFu, emax, 4));
                        emax = max(emax, __shfl_xor_sync(0xFFFFFFFFu, emax, 2));
                        emax = max(emax, __shfl_xor_sync(0xFFFFFFFFu, emax, 1));
                        out_sc = hsc * kv_exp_eff_to_scale(emax);
                        for (uint32_t w = lane; w < kWords; w += 32u) {
                            out_w[w >> 5u] = kv_fp8x4_to_i8x4(raw[w >> 5u], emax);
                        }
                    } else if constexpr (KV_DT == 7u) {
                        // MXFP8: exact per-32-elem UE8M0 + per-32 fp8 max exponent -> ZERO cross-block dynamic range loss!
                        out_sc = 0.0f;
                        #pragma unroll
                        for (uint32_t rep = 0u; rep < kRepsMax; ++rep) {
                            const uint32_t w = rep * 32u + lane;
                            const uint32_t b = w >> 3u;
                            const bool in_b = (w < kWords);
                            const uint32_t r  = in_b ? __ldg(Src + base + kScW + w) : 0u;
                            const uint32_t ue = in_b ? ((__ldg(Src + base + (b >> 2u)) >> ((b & 3u) * 8u)) & 0xFFu) : 0u;
                            uint32_t emax = in_b ? max(1u, kv_fp8x4_max_exp(r)) : 1u;
                            emax = max(emax, __shfl_xor_sync(0xFFFFFFFFu, emax, 4));
                            emax = max(emax, __shfl_xor_sync(0xFFFFFFFFu, emax, 2));
                            emax = max(emax, __shfl_xor_sync(0xFFFFFFFFu, emax, 1));
                            if ((lane & 7u) == 0u && b < kNBlk32) {
                                sc_blk_dst[b] = (ue > 0u) ? (kv_ue8m0_to_f32(ue) * kv_exp_eff_to_scale(emax)) : 0.0f;
                            }
                            out_w[rep] = (in_b && ue > 0u) ? kv_fp8x4_to_i8x4(r, emax) : 0u;
                        }
                    } else if constexpr (KV_DT == 8u) {
                        // MXFP4: exact per-32-elem UE8M0 scale + 100% lossless 2*E2M1 int8 [-12, 12] (ZERO bit shifts!)
                        out_sc = 0.0f;
                        #pragma unroll
                        for (uint32_t rep = 0u; rep < kRepsMax; ++rep) {
                            const uint32_t w = rep * 32u + lane;
                            const uint32_t b = w >> 3u;
                            const bool in_b = (w < kWords);
                            const uint32_t ue = in_b ? ((__ldg(Src + base + (b >> 2u)) >> ((b & 3u) * 8u)) & 0xFFu) : 0u;
                            if ((lane & 7u) == 0u && b < kNBlk32) {
                                sc_blk_dst[b] = (ue > 0u) ? (kv_ue8m0_to_f32(ue) * 0.5f) : 0.0f;
                            }
                            if (in_b && ue > 0u) {
                                const uint32_t pk = __ldg(Src + base + kScW + (w >> 1u));
                                uint32_t lo4, hi4;
                                kv_e2m1x8_to_i8x8(pk, lo4, hi4);
                                out_w[rep] = (w & 1u) ? hi4 : lo4;
                            } else {
                                out_w[rep] = 0u;
                            }
                        }
                    } else {
                        // NVFP4 (KV_DT == 5u / 9u V): fast packed-scale load + direct 4-nibble bitfield scaling (zero sc_b[] spills!)
                        const float hsc = __uint_as_float(__ldg(Src + base));
                        uint32_t sw[kScW];
                        uint32_t emax = 1u;
                        #pragma unroll
                        for (uint32_t si = 0u; si < kScW; ++si) {
                            const uint32_t wv = __ldg(Src + base + 1u + si);
                            sw[si] = wv;
                            const uint32_t e0 = (wv >> 3u) & 0xFu;
                            const uint32_t e1 = (wv >> 11u) & 0xFu;
                            const uint32_t e2 = (wv >> 19u) & 0xFu;
                            const uint32_t e3 = (wv >> 27u) & 0xFu;
                            emax = max(emax, max(max(e0, e1), max(e2, e3)));
                        }
                        out_sc = hsc * __uint_as_float((emax + 117u) << 23u);
                        #pragma unroll
                        for (uint32_t rep = 0u; rep < ((kWords + 31u) >> 5u); ++rep) {
                            const uint32_t w = rep * 32u + lane;
                            if (w >= kWords) break;
                            const uint32_t b = w >> 2u;
                            const uint32_t f8 = (sw[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu;
                            const uint32_t e = (f8 >> 3u) & 0xFu;
                            const uint32_t m = f8 & 7u;
                            const uint32_t e_nz = (e > 0u) ? e : 1u;
                            const uint32_t sig = (e > 0u) ? (8u | m) : m;
                            const uint32_t sh = (emax - e_nz) + 1u;
                            const uint32_t pk = __ldg(Src + base + 1u + kScW + (w >> 1u));
                            const uint32_t nib16 = (w & 1u) ? (pk >> 16u) : pk;
                            uint32_t pk_out = 0u;
                            if (sh <= 8u) {
                                const uint32_t hbias = 1u << (sh - 1u);
                                #pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    const uint32_t nb = (nib16 >> (j * 4u)) & 0xFu;
                                    const uint32_t av = (0xC8643210u >> ((nb & 7u) << 2u)) & 0xFu;
                                    const int32_t r = static_cast<int32_t>((av * sig + hbias) >> sh);
                                    const int32_t q = (nb & 8u) ? -r : r;
                                    pk_out |= (static_cast<uint32_t>(q) & 0xFFu) << (j * 8u);
                                }
                            }
                            out_w[rep] = pk_out;
                        }
                    }
                };
                float ksc0, ksc1, ksc2, ksc3, vsc0, vsc1, vsc2, vsc3;
                uint32_t kw0[kRepsMax], kw1[kRepsMax], kw2[kRepsMax], kw3[kRepsMax];
                uint32_t vw0[kRepsMax], vw1[kRepsMax], vw2[kRepsMax], vw3[kRepsMax];
                if constexpr (KV_DT == 9u || KV_DT == 5u) {
                    // Pipelined 4-token batch load: issue ALL K + V global loads simultaneously so all 4 DRAM latencies overlap!
                    constexpr uint32_t kReps = (kWords + 31u) >> 5u;
                    auto max_f8_u8 = [](uint32_t wv) -> uint32_t {
                        const uint32_t b0 = wv & 0x7Fu;
                        const uint32_t b1 = (wv >> 8u) & 0x7Fu;
                        const uint32_t b2 = (wv >> 16u) & 0x7Fu;
                        const uint32_t b3 = (wv >> 24u) & 0x7Fu;
                        return max(max(b0, b1), max(b2, b3));
                    };
                    // Full-range [-120, 120] exact-multiple E2M1 -> int8 unpack using max E4M3FN byte f8_max!
                    // Uses 10.0/f8m so uniform-scale blocks are 100% lossless (av*10 in {0,10,20,30,40,60,80,120})!
                    auto unpack_nv4_rep = [&](uint32_t pk, uint32_t w, uint32_t sw_val, float inv_f8max_10) -> uint32_t {
                        const uint32_t b = w >> 2u;
                        const uint32_t f8 = (sw_val >> ((b & 3u) * 8u)) & 0x7Fu;
                        if (f8 == 0u) return 0u;
                        // Fixed-point Q10 scale ratio: av (0..12) * mul_q10 / 1024 -> exact [-120, 120]!
                        const uint32_t mul_q10 = static_cast<uint32_t>(__float2int_rn(
                            kv_fp8_e4m3_pos_to_f32(f8) * inv_f8max_10 * 1024.0f));
                        if (mul_q10 == 0u) return 0u;
                        const uint32_t nib16 = (w & 1u) ? (pk >> 16u) : pk;
                        uint32_t out = 0u;
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const uint32_t nb = (nib16 >> (j * 4u)) & 0xFu;
                            const uint32_t av = (0xC8643210u >> ((nb & 7u) << 2u)) & 0xFu;
                            const int32_t r = min(127, static_cast<int32_t>((av * mul_q10 + 512u) >> 10u));
                            const int32_t q = (nb & 8u) ? -r : r;
                            out |= (static_cast<uint32_t>(q) & 0xFFu) << (j * 8u);
                        }
                        return out;
                    };

                    // Issue ALL K loads up front
                    uint32_t k_hsc[4], k_sw[4][kScW], k_pk[4][kReps];
                    if constexpr (KV_DT == 9u) {
                        ksc0 = 0.0f; ksc1 = 0.0f; ksc2 = 0.0f; ksc3 = 0.0f;
                        if (lane < kKScW9) {
                            const uint32_t w0 = v0 ? __ldg(K + b0 + lane) : 0u;
                            const uint32_t w1 = v1 ? __ldg(K + b1 + lane) : 0u;
                            const uint32_t w2 = v2 ? __ldg(K + b2 + lane) : 0u;
                            const uint32_t w3 = v3 ? __ldg(K + b3 + lane) : 0u;
                            const uint32_t bb = lane << 1u;
                            if (bb < kNBlk32) {
                                s_ksc[kt0 + 0u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w0 & 0xFFFFu));
                                s_ksc[kt0 + 1u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w1 & 0xFFFFu));
                                s_ksc[kt0 + 2u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w2 & 0xFFFFu));
                                s_ksc[kt0 + 3u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w3 & 0xFFFFu));
                            }
                            if (bb + 1u < kNBlk32) {
                                s_ksc[kt0 + 0u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w0 >> 16u));
                                s_ksc[kt0 + 1u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w1 >> 16u));
                                s_ksc[kt0 + 2u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w2 >> 16u));
                                s_ksc[kt0 + 3u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w3 >> 16u));
                            }
                        }
                        #pragma unroll
                        for (uint32_t rep = 0u; rep < kReps; ++rep) {
                            const uint32_t w = rep * 32u + lane;
                            if (w < kWords) {
                                kw0[rep] = v0 ? __ldg(K + b0 + kKScW9 + w) : 0u;
                                kw1[rep] = v1 ? __ldg(K + b1 + kKScW9 + w) : 0u;
                                kw2[rep] = v2 ? __ldg(K + b2 + kKScW9 + w) : 0u;
                                kw3[rep] = v3 ? __ldg(K + b3 + kKScW9 + w) : 0u;
                            }
                        }
                    } else {
                        const uint32_t kb[4] = {b0, b1, b2, b3};
                        const bool kv_ok[4] = {v0, v1, v2, v3};
                        #pragma unroll
                        for (uint32_t t = 0u; t < 4u; ++t) {
                            k_hsc[t] = kv_ok[t] ? __ldg(K + kb[t]) : 0u;
                            #pragma unroll
                            for (uint32_t si = 0u; si < kScW; ++si)
                                k_sw[t][si] = kv_ok[t] ? __ldg(K + kb[t] + 1u + si) : 0u;
                            #pragma unroll
                            for (uint32_t rep = 0u; rep < kReps; ++rep) {
                                const uint32_t w = rep * 32u + lane;
                                k_pk[t][rep] = (kv_ok[t] && w < kWords) ? __ldg(K + kb[t] + 1u + kScW + (w >> 1u)) : 0u;
                            }
                        }
                    }

                    // Issue ALL 4 V tokens' header, scale, and nibble loads simultaneously!
                    const uint32_t vb[4] = {bv0, bv1, bv2, bv3};
                    const bool vv_ok[4] = {v0, v1, v2, v3};
                    uint32_t v_hsc[4], v_sw[4][kScW], v_pk[4][kReps];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        v_hsc[t] = vv_ok[t] ? __ldg(V + vb[t]) : 0u;
                        #pragma unroll
                        for (uint32_t si = 0u; si < kScW; ++si)
                            v_sw[t][si] = vv_ok[t] ? __ldg(V + vb[t] + 1u + si) : 0u;
                        #pragma unroll
                        for (uint32_t rep = 0u; rep < kReps; ++rep) {
                            const uint32_t w = rep * 32u + lane;
                            v_pk[t][rep] = (vv_ok[t] && w < kWords) ? __ldg(V + vb[t] + 1u + kScW + (w >> 1u)) : 0u;
                        }
                    }

                    // Now unpack K (if NVFP4, per-32-dim block!) and V from registers with ZERO remaining global stalls!
                    if constexpr (KV_DT == 5u) {
                        uint32_t* kw_ptrs[4] = {kw0, kw1, kw2, kw3};
                        #pragma unroll
                        for (uint32_t t = 0u; t < 4u; ++t) {
                            if (!vv_ok[t]) {
                                if (lane < kNBlk32) s_ksc[kt0 + t][lane] = 0.0f;
                                #pragma unroll
                                for (uint32_t rep = 0u; rep < kReps; ++rep) kw_ptrs[t][rep] = 0u;
                            } else {
                                const float hsc_f = __uint_as_float(k_hsc[t]);
                                if (lane < kNBlk32) {
                                    const uint32_t swv = k_sw[t][lane >> 1u];
                                    const uint32_t sh  = (lane & 1u) << 4u;
                                    const uint32_t f8m = max((swv >> sh) & 0x7Fu, (swv >> (sh + 8u)) & 0x7Fu);
                                    s_ksc[kt0 + t][lane] = hsc_f * kv_fp8_e4m3_pos_to_f32(f8m) * (6.0f / 120.0f);
                                }
                                #pragma unroll
                                for (uint32_t rep = 0u; rep < kReps; ++rep) {
                                    const uint32_t w = rep * 32u + lane;
                                    if (w < kWords) {
                                        const uint32_t b32 = w >> 3u;
                                        const uint32_t swv = k_sw[t][b32 >> 1u];
                                        const uint32_t sh  = (b32 & 1u) << 4u;
                                        const uint32_t f8m = max((swv >> sh) & 0x7Fu, (swv >> (sh + 8u)) & 0x7Fu);
                                        const float f8m_f  = kv_fp8_e4m3_pos_to_f32(f8m);
                                        const float inv_m  = (f8m_f > 0.0f) ? (10.0f / f8m_f) : 0.0f;
                                        kw_ptrs[t][rep] = unpack_nv4_rep(k_pk[t][rep], w, swv, inv_m);
                                    } else {
                                        kw_ptrs[t][rep] = 0u;
                                    }
                                }
                            }
                        }
                        ksc0 = 0.0f; ksc1 = 0.0f; ksc2 = 0.0f; ksc3 = 0.0f;
                    }
                    {
                        // Unpack V per-32-dim block (2x16 NVFP4 blocks share 1 scale -> ZERO whole-head collapse!)
                        uint32_t* vw_ptrs[4] = {vw0, vw1, vw2, vw3};
                        #pragma unroll
                        for (uint32_t t = 0u; t < 4u; ++t) {
                            if (!vv_ok[t]) {
                                if (lane < kNBlk32) s_vsc[kt0 + t][lane] = 0.0f;
                                #pragma unroll
                                for (uint32_t rep = 0u; rep < kReps; ++rep) vw_ptrs[t][rep] = 0u;
                            } else {
                                const float hsc_f = __uint_as_float(v_hsc[t]);
                                if (lane < kNBlk32) {
                                    const uint32_t swv = v_sw[t][lane >> 1u];
                                    const uint32_t sh  = (lane & 1u) << 4u;
                                    const uint32_t f8m = max((swv >> sh) & 0x7Fu, (swv >> (sh + 8u)) & 0x7Fu);
                                    s_vsc[kt0 + t][lane] = hsc_f * kv_fp8_e4m3_pos_to_f32(f8m) * (6.0f / 120.0f);
                                }
                                #pragma unroll
                                for (uint32_t rep = 0u; rep < kReps; ++rep) {
                                    const uint32_t w = rep * 32u + lane;
                                    if (w < kWords) {
                                        const uint32_t b32 = w >> 3u;
                                        const uint32_t swv = v_sw[t][b32 >> 1u];
                                        const uint32_t sh  = (b32 & 1u) << 4u;
                                        const uint32_t f8m = max((swv >> sh) & 0x7Fu, (swv >> (sh + 8u)) & 0x7Fu);
                                        const float f8m_f  = kv_fp8_e4m3_pos_to_f32(f8m);
                                        const float inv_m  = (f8m_f > 0.0f) ? (10.0f / f8m_f) : 0.0f;
                                        vw_ptrs[t][rep] = unpack_nv4_rep(v_pk[t][rep], w, swv, inv_m);
                                    } else {
                                        vw_ptrs[t][rep] = 0u;
                                    }
                                }
                            }
                        }
                        vsc0 = 0.0f; vsc1 = 0.0f; vsc2 = 0.0f; vsc3 = 0.0f;
                    }
                } else {
                    load_tok_i8(K, b0, v0, ksc0, kPer32KSc ? s_ksc[kt0 + 0u] : nullptr, kw0);
                    load_tok_i8(K, b1, v1, ksc1, kPer32KSc ? s_ksc[kt0 + 1u] : nullptr, kw1);
                    load_tok_i8(K, b2, v2, ksc2, kPer32KSc ? s_ksc[kt0 + 2u] : nullptr, kw2);
                    load_tok_i8(K, b3, v3, ksc3, kPer32KSc ? s_ksc[kt0 + 3u] : nullptr, kw3);
                    load_tok_i8(V, bv0, v0, vsc0, kPer32VSc ? s_vsc[kt0 + 0u] : nullptr, vw0);
                    load_tok_i8(V, bv1, v1, vsc1, kPer32VSc ? s_vsc[kt0 + 1u] : nullptr, vw1);
                    load_tok_i8(V, bv2, v2, vsc2, kPer32VSc ? s_vsc[kt0 + 2u] : nullptr, vw2);
                    load_tok_i8(V, bv3, v3, vsc3, kPer32VSc ? s_vsc[kt0 + 3u] : nullptr, vw3);
                }
                if (lane == 0u) {
                    if constexpr (!kPer32KSc) {
                        s_ksc[kt0 + 0u][0u] = ksc0; s_ksc[kt0 + 1u][0u] = ksc1;
                        s_ksc[kt0 + 2u][0u] = ksc2; s_ksc[kt0 + 3u][0u] = ksc3;
                    }
                    if constexpr (!kPer32VSc) {
                        #pragma unroll
                        for (uint32_t q = 0u; q < kVScCols; ++q) {
                            s_vsc[kt0 + 0u][q] = vsc0; s_vsc[kt0 + 1u][q] = vsc1;
                            s_vsc[kt0 + 2u][q] = vsc2; s_vsc[kt0 + 3u][q] = vsc3;
                        }
                    }
                }
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    *reinterpret_cast<uint32_t*>(&s_K[kt0 + 0u][w << 2u]) = kw0[w >> 5u];
                    *reinterpret_cast<uint32_t*>(&s_K[kt0 + 1u][w << 2u]) = kw1[w >> 5u];
                    *reinterpret_cast<uint32_t*>(&s_K[kt0 + 2u][w << 2u]) = kw2[w >> 5u];
                    *reinterpret_cast<uint32_t*>(&s_K[kt0 + 3u][w << 2u]) = kw3[w >> 5u];
                    store_vt4(w << 2u, vw0[w >> 5u], vw1[w >> 5u], vw2[w >> 5u], vw3[w >> 5u]);
                }
            }
        }
        __syncthreads();

        // 3. INT8 Tensor Core S[16][32] = Q_i8 @ K_i8^T (+ optional X08 15-bit Q residual!)
        //    For KV_DT == 9u (FP16/32 Q8_0 K), each mma.m16n8k32.s8 tile matches one 32-element K scale block 1:1!
        int32_t si[4][4]    = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        int32_t si_lo[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        float sf_acc[4][4]  = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        const uint32_t kk_beg = kSplitD4 ? (warp_d * 128u) : 0u;
        constexpr uint32_t kKkStepCnt = kSplitD4 ? 4u : (HD >> 5u);
        #pragma unroll
        for (uint32_t kks = 0u; kks < kKkStepCnt; ++kks) {
            const uint32_t kk = kk_beg + (kks << 5u);
            uint32_t a0, a1, a2, a3;
            const uint32_t a_col_swz = swz_qk_b(a_ld_row, kk + a_ld_col_off);
            fa2_ldmatrix_x4(a0, a1, a2, a3, &s_Q[a_ld_row][a_col_swz]);
            uint32_t a0l = 0u, a1l = 0u, a2l = 0u, a3l = 0u;
            if constexpr (kDoHiPrecQ) {
                fa2_ldmatrix_x4(a0l, a1l, a2l, a3l, &s_Q_lo[a_ld_row][a_col_swz]);
            }
            const uint32_t b32 = kk >> 5u;
            const float q0s = kUsePer32Q ? s_qsc[r0_w][b32] : 0.0f;
            const float q1s = kUsePer32Q ? s_qsc[r1_w][b32] : 0.0f;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t k_row = nt * 8u + k_ld_off;
                const uint32_t k_col_swz = swz_qk_b(k_row, kk + k_ld_col_off);
                uint32_t b0, b1;
                fa2_ldmatrix_x2(b0, b1, &s_K[k_row][k_col_swz]);
                if constexpr (kUsePer32Q) {
                    int32_t sb[4] = {0, 0, 0, 0};
                    fa2_mma_m16n8k32_s8(sb[0], sb[1], sb[2], sb[3], a0, a1, a2, a3, b0, b1);
                    const uint32_t c0 = nt * 8u + (tig << 1u);
                    const float ks0 = s_ksc[c0][b32];
                    const float ks1 = s_ksc[c0 + 1u][b32];
                    sf_acc[nt][0] = fmaf(static_cast<float>(sb[0]), q0s * ks0, sf_acc[nt][0]);
                    sf_acc[nt][1] = fmaf(static_cast<float>(sb[1]), q0s * ks1, sf_acc[nt][1]);
                    sf_acc[nt][2] = fmaf(static_cast<float>(sb[2]), q1s * ks0, sf_acc[nt][2]);
                    sf_acc[nt][3] = fmaf(static_cast<float>(sb[3]), q1s * ks1, sf_acc[nt][3]);
                } else if constexpr (kPer32KSc) {
                    int32_t sb[4] = {0, 0, 0, 0};
                    fa2_mma_m16n8k32_s8(sb[0], sb[1], sb[2], sb[3], a0, a1, a2, a3, b0, b1);
                    int32_t sbl[4] = {0, 0, 0, 0};
                    if constexpr (kDoHiPrecQ) {
                        fa2_mma_m16n8k32_s8(sbl[0], sbl[1], sbl[2], sbl[3], a0l, a1l, a2l, a3l, b0, b1);
                    }
                    if constexpr (kIsF16K) {
                        uint32_t b0l, b1l;
                        fa2_ldmatrix_x2(b0l, b1l, &s_K_lo[k_row][k_col_swz]);
                        fa2_mma_m16n8k32_s8(sbl[0], sbl[1], sbl[2], sbl[3], a0, a1, a2, a3, b0l, b1l);
                    }
                    const uint32_t c0 = nt * 8u + (tig << 1u);
                    const float ks0 = s_ksc[c0][b32];
                    const float ks1 = s_ksc[c0 + 1u][b32];
                    constexpr bool kHasLoS = (kDoHiPrecQ || kIsF16K);
                    const float f0 = kHasLoS ? fmaf(static_cast<float>(sbl[0]), (1.0f / 128.0f), static_cast<float>(sb[0])) : static_cast<float>(sb[0]);
                    const float f1 = kHasLoS ? fmaf(static_cast<float>(sbl[1]), (1.0f / 128.0f), static_cast<float>(sb[1])) : static_cast<float>(sb[1]);
                    const float f2 = kHasLoS ? fmaf(static_cast<float>(sbl[2]), (1.0f / 128.0f), static_cast<float>(sb[2])) : static_cast<float>(sb[2]);
                    const float f3 = kHasLoS ? fmaf(static_cast<float>(sbl[3]), (1.0f / 128.0f), static_cast<float>(sb[3])) : static_cast<float>(sb[3]);
                    sf_acc[nt][0] = fmaf(f0, ks0, sf_acc[nt][0]);
                    sf_acc[nt][1] = fmaf(f1, ks1, sf_acc[nt][1]);
                    sf_acc[nt][2] = fmaf(f2, ks0, sf_acc[nt][2]);
                    sf_acc[nt][3] = fmaf(f3, ks1, sf_acc[nt][3]);
                } else {
                    fa2_mma_m16n8k32_s8(si[nt][0], si[nt][1], si[nt][2], si[nt][3],
                                        a0, a1, a2, a3, b0, b1);
                    if constexpr (kDoHiPrecQ) {
                        fa2_mma_m16n8k32_s8(si_lo[nt][0], si_lo[nt][1], si_lo[nt][2], si_lo[nt][3],
                                            a0l, a1l, a2l, a3l, b0, b1);
                    }
                }
            }
        }

        // 4. Register-Resident Online Softmax + V-scale folding -> P_u8[16][32]!
        const bool tile_unmasked =
            (tile_n == 32u) && (q0 + kQPerBlk <= seq_q) && !use_softcap &&
            (!causal || (t0 + 32u <= eff_pos + q0 + 1u)) &&
            (sliding_window == 0u || (eff_pos + q_last + 1u <= sliding_window) ||
             (t0 >= eff_pos + q_last + 1u - sliding_window));

        if constexpr (kSplitD4) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    float val = 0.0f;
                    if constexpr (kPer32KSc)         val = sf_acc[nt][j];
                    else if constexpr (kDoHiPrecQ)   val = fmaf(static_cast<float>(si_lo[nt][j]), (1.0f / 128.0f), static_cast<float>(si[nt][j]));
                    else                             val = static_cast<float>(si[nt][j]);
                    s_S[warp_r][warp_d][lane][nt * 4u + j] = val;
                }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t idx = nt * 4u + j;
                    sf_acc[nt][j] = s_S[warp_r][0u][lane][idx] + s_S[warp_r][1u][lane][idx] +
                                    s_S[warp_r][2u][lane][idx] + s_S[warp_r][3u][lane][idx];
                }
            }
        }

        auto combine_s = [&](uint32_t nt, uint32_t j) -> float {
            if constexpr (kSplitD4 || kPer32KSc) {
                return sf_acc[nt][j];
            } else if constexpr (kDoHiPrecQ) {
                return fmaf(static_cast<float>(si_lo[nt][j]), (1.0f / 128.0f), static_cast<float>(si[nt][j]));
            } else {
                return static_cast<float>(si[nt][j]);
            }
        };

        float sf[4][4];
        float rmax0 = -3.402823466e+38f;
        float rmax1 = -3.402823466e+38f;
        if (tile_unmasked) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t c0 = nt * 8u + (tig << 1u);
                const float ks0 = kPer32KSc ? 1.0f : s_ksc[c0][0u];
                const float ks1 = kPer32KSc ? 1.0f : s_ksc[c0 + 1u][0u];
                sf[nt][0] = combine_s(nt, 0u) * (qsc0_s * ks0);
                sf[nt][1] = combine_s(nt, 1u) * (qsc0_s * ks1);
                sf[nt][2] = combine_s(nt, 2u) * (qsc1_s * ks0);
                sf[nt][3] = combine_s(nt, 3u) * (qsc1_s * ks1);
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
                const float ks0 = kPer32KSc ? 1.0f : s_ksc[c0][0u];
                const float ks1 = kPer32KSc ? 1.0f : s_ksc[c1][0u];
                const bool act00 = (tq0 < seq_q) && (c0 < tile_n) && (tk0 >= min_kv0) && (tk0 < max_kv0);
                const bool act01 = (tq0 < seq_q) && (c1 < tile_n) && (tk1 >= min_kv0) && (tk1 < max_kv0);
                const bool act10 = (tq1 < seq_q) && (c0 < tile_n) && (tk0 >= min_kv1) && (tk0 < max_kv1);
                const bool act11 = (tq1 < seq_q) && (c1 < tile_n) && (tk1 >= min_kv1) && (tk1 < max_kv1);
                float v00 = combine_s(nt, 0u) * (qsc0_s * ks0);
                float v01 = combine_s(nt, 1u) * (qsc0_s * ks1);
                float v10 = combine_s(nt, 2u) * (qsc1_s * ks0);
                float v11 = combine_s(nt, 3u) * (qsc1_s * ks1);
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
        float pr0[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        float pr1[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        const bool valid0 = (rmax0 > -1.0e30f);
        const bool valid1 = (rmax1 > -1.0e30f);
        {
            float rsum = 0.0f;
            if (valid0) {
                const float m_new = fmaxf(m0, rmax0);
                a0_scale = (m0 > -1.0e30f) ? (use_softcap ? expf(m0 - m_new) : exp2f(m0 - m_new)) : 0.0f;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const float p0 = (sf[nt][0] > -1.0e30f) ? (use_softcap ? expf(sf[nt][0] - m_new) : exp2f(sf[nt][0] - m_new)) : 0.0f;
                    const float p1 = (sf[nt][1] > -1.0e30f) ? (use_softcap ? expf(sf[nt][1] - m_new) : exp2f(sf[nt][1] - m_new)) : 0.0f;
                    pr0[nt][0] = p0; pr0[nt][1] = p1;
                    rsum += p0 + p1;
                }
                m0 = m_new;
            }
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            if (valid0) l0 = l0 * a0_scale + rsum;
        }
        {
            float rsum = 0.0f;
            if (valid1) {
                const float m_new = fmaxf(m1, rmax1);
                a1_scale = (m1 > -1.0e30f) ? (use_softcap ? expf(m1 - m_new) : exp2f(m1 - m_new)) : 0.0f;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const float p0 = (sf[nt][2] > -1.0e30f) ? (use_softcap ? expf(sf[nt][2] - m_new) : exp2f(sf[nt][2] - m_new)) : 0.0f;
                    const float p1 = (sf[nt][3] > -1.0e30f) ? (use_softcap ? expf(sf[nt][3] - m_new) : exp2f(sf[nt][3] - m_new)) : 0.0f;
                    pr1[nt][0] = p0; pr1[nt][1] = p1;
                    rsum += p0 + p1;
                }
                m1 = m_new;
            }
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            if (valid1) l1 = l1 * a1_scale + rsum;
        }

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

        auto quant_pack_pv = [&](uint32_t vsc_col, uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3,
                                 float& pv_sc0, float& pv_sc1) {
            uint32_t p0_16[4] = {0u, 0u, 0u, 0u};
            uint32_t p1_16[4] = {0u, 0u, 0u, 0u};
            pv_sc0 = 0.0f; pv_sc1 = 0.0f;
            {
                float pv_max = 0.0f;
                float pv[4][2];
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const uint32_t c0 = nt * 8u + (tig << 1u);
                    pv[nt][0] = pr0[nt][0] * s_vsc[c0][vsc_col];
                    pv[nt][1] = pr0[nt][1] * s_vsc[c0 + 1u][vsc_col];
                    pv_max = fmaxf(pv_max, fmaxf(pv[nt][0], pv[nt][1]));
                }
                pv_max = fmaxf(pv_max, __shfl_xor_sync(0xFFFFFFFFu, pv_max, 1));
                pv_max = fmaxf(pv_max, __shfl_xor_sync(0xFFFFFFFFu, pv_max, 2));
                if (valid0 && pv_max > 0.0f) {
                    pv_sc0 = pv_max * (1.0f / 255.0f);
                    const float inv_pv = 255.0f * __frcp_rn(pv_max);
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        const uint32_t q0u = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pv[nt][0] * inv_pv))));
                        const uint32_t q1u = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pv[nt][1] * inv_pv))));
                        p0_16[nt] = q0u | (q1u << 8u);
                    }
                }
            }
            {
                float pv_max = 0.0f;
                float pv[4][2];
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const uint32_t c0 = nt * 8u + (tig << 1u);
                    pv[nt][0] = pr1[nt][0] * s_vsc[c0][vsc_col];
                    pv[nt][1] = pr1[nt][1] * s_vsc[c0 + 1u][vsc_col];
                    pv_max = fmaxf(pv_max, fmaxf(pv[nt][0], pv[nt][1]));
                }
                pv_max = fmaxf(pv_max, __shfl_xor_sync(0xFFFFFFFFu, pv_max, 1));
                pv_max = fmaxf(pv_max, __shfl_xor_sync(0xFFFFFFFFu, pv_max, 2));
                if (valid1 && pv_max > 0.0f) {
                    pv_sc1 = pv_max * (1.0f / 255.0f);
                    const float inv_pv = 255.0f * __frcp_rn(pv_max);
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
            pa0 = (tig < 2u) ? (p0_lo0 | (p0_hi0 << 16u)) : (p0_lo1 | (p0_hi1 << 16u));
            pa1 = (tig < 2u) ? (p1_lo0 | (p1_hi0 << 16u)) : (p1_lo1 | (p1_hi1 << 16u));
            pa2 = (tig < 2u) ? (p0_lo2 | (p0_hi2 << 16u)) : (p0_lo3 | (p0_hi3 << 16u));
            pa3 = (tig < 2u) ? (p1_lo2 | (p1_hi2 << 16u)) : (p1_lo3 | (p1_hi3 << 16u));
        };

        if constexpr (kUseF16Pv) {
            if constexpr (!kFuseKVLoad) {
                __syncthreads();
                load_v_to_f16(t0, tile_n);
                __syncthreads();
            }
            // Zero-shuffle FP16 Tensor Core PV: MMA-C layout of pr0/pr1 matches MMA-A layout of m16n8k16 1:1!
            // On GeForce SM89/SM120, m16n8k16.f16 runs at 2x TC throughput vs .f32; accumulate one 32-tok tile in
            // FP16 (with exact 0.5x/2.0x power-of-2 headroom) then fold into FP32 o_acc for qs4..qs8 (keep FP32 for qs16).
            constexpr bool kTileF16Acc = (KV_DT == 18u || KV_DT == 19u);
            constexpr float kPScale = kTileF16Acc ? 0.5f : 1.0f;
            const uint32_t pa0 = fa2_pack_f2_to_h2(pr0[0][0] * kPScale, pr0[0][1] * kPScale);
            const uint32_t pa1 = fa2_pack_f2_to_h2(pr1[0][0] * kPScale, pr1[0][1] * kPScale);
            const uint32_t pa2 = fa2_pack_f2_to_h2(pr0[1][0] * kPScale, pr0[1][1] * kPScale);
            const uint32_t pa3 = fa2_pack_f2_to_h2(pr1[1][0] * kPScale, pr1[1][1] * kPScale);
            const uint32_t pb0 = fa2_pack_f2_to_h2(pr0[2][0] * kPScale, pr0[2][1] * kPScale);
            const uint32_t pb1 = fa2_pack_f2_to_h2(pr1[2][0] * kPScale, pr1[2][1] * kPScale);
            const uint32_t pb2 = fa2_pack_f2_to_h2(pr0[3][0] * kPScale, pr0[3][1] * kPScale);
            const uint32_t pb3 = fa2_pack_f2_to_h2(pr1[3][0] * kPScale, pr1[3][1] * kPScale);
            auto ld_vt_tile = [&](uint32_t nt_i, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint32_t d_ld_row = (d_tile_base + nt_i) * 8u + (lane & 7u);
                const uint32_t v_ld_col = ((lane >> 3u) << 2u) ^ ((d_ld_row & 6u) << 1u);
                fa2_ldmatrix_x4(r0, r1, r2, r3, &s_VT_f16[d_ld_row][v_ld_col]);
#else
                const uint32_t d_col = (d_tile_base + nt_i) * 8u + grp;
                const uint32_t swz   = (d_col & 6u) << 1u;
                r0 = s_VT_f16[d_col][tig ^ swz];
                r1 = s_VT_f16[d_col][(4u + tig) ^ swz];
                r2 = s_VT_f16[d_col][(8u + tig) ^ swz];
                r3 = s_VT_f16[d_col][(12u + tig) ^ swz];
#endif
            };
            uint32_t b0, b1, b2, b3;
            ld_vt_tile(0u, b0, b1, b2, b3);
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                uint32_t nb0 = 0u, nb1 = 0u, nb2 = 0u, nb3 = 0u;
                if (nt + 1u < kNTiles) ld_vt_tile(nt + 1u, nb0, nb1, nb2, nb3);
                if constexpr (kTileF16Acc) {
                    uint32_t h01 = 0u, h23 = 0u;
                    fa2_mma_m16n8k16_f16(h01, h23, pa0, pa1, pa2, pa3, b0, b1);
                    fa2_mma_m16n8k16_f16(h01, h23, pb0, pb1, pb2, pb3, b2, b3);
                    const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&h01));
                    const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&h23));
                    o_acc[nt][0] = fmaf(f01.x, 2.0f, o_acc[nt][0]);
                    o_acc[nt][1] = fmaf(f01.y, 2.0f, o_acc[nt][1]);
                    o_acc[nt][2] = fmaf(f23.x, 2.0f, o_acc[nt][2]);
                    o_acc[nt][3] = fmaf(f23.y, 2.0f, o_acc[nt][3]);
                } else {
                    fa2_mma_m16n8k16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                     pa0, pa1, pa2, pa3, b0, b1);
                    fa2_mma_m16n8k16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                     pb0, pb1, pb2, pb3, b2, b3);
                }
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            }
        } else if constexpr (kPer16VSc) {
            constexpr uint32_t kDatW = HD >> 3u;
            const uint32_t tw  = warp;
            const uint32_t kt0 = tw << 2u;
            const bool vv_ok[4] = {kt0 + 0u < tile_n, kt0 + 1u < tile_n, kt0 + 2u < tile_n, kt0 + 3u < tile_n};
            const uint32_t vb[4] = {
                ((t0 + kt0 + 0u) * n_kv_heads + kv_h) * h_words_v,
                ((t0 + kt0 + 1u) * n_kv_heads + kv_h) * h_words_v,
                ((t0 + kt0 + 2u) * n_kv_heads + kv_h) * h_words_v,
                ((t0 + kt0 + 3u) * n_kv_heads + kv_h) * h_words_v
            };
            auto load_v_int4_plane = [&](uint32_t plane) {
                if constexpr (kIsInt56) {
                    constexpr int32_t kHalf = kIsInt5 ? 16 : 32;
                    constexpr float kInvLvl = kIsInt5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
                    const uint32_t lo_off = 1u + 2u * kScW;
                    const uint32_t hi_off = lo_off + kDatW;
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        if (lane < kNBlk16) {
                            if (vv_ok[t]) {
                                const uint32_t hdr = __ldg(V + vb[t]);
                                const float gs_step = kv_f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (kInvLvl * (1.0f / 255.0f));
                                const float gz_step = kv_f16_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
                                const uint32_t su = (__ldg(V + vb[t] + 1u + (lane >> 2u)) >> ((lane & 3u) * 8u)) & 0xFFu;
                                const int8_t   zi = static_cast<int8_t>((__ldg(V + vb[t] + 1u + kScW + (lane >> 2u)) >> ((lane & 3u) * 8u)) & 0xFFu);
                                const float sc_b  = gs_step * static_cast<float>(su);
                                s_vsc[kt0 + t][lane] = sc_b;
                                s_vz[kt0 + t][lane]  = gz_step * static_cast<float>(zi) + 0.5f * sc_b;
                            } else {
                                s_vsc[kt0 + t][lane] = 0.0f;
                                s_vz[kt0 + t][lane]  = 0.0f;
                            }
                        }
                    }
                    for (uint32_t w = lane; w < kWords; w += 32u) {
                        const uint32_t dw = w >> 1u;
                        const uint32_t lo_sh = (w & 1u) * 16u;
                        const uint32_t hi_w_idx = kIsInt5 ? (w >> 3u) : (w >> 2u);
                        const uint32_t hi_sh    = kIsInt5 ? ((w & 7u) * 4u) : ((w & 3u) * 8u);
                        uint32_t vw[4];
                        #pragma unroll
                        for (uint32_t t = 0u; t < 4u; ++t) {
                            if (!vv_ok[t]) {
                                vw[t] = 0u;
                            } else {
                                const uint32_t lp = __ldg(V + vb[t] + lo_off + dw) >> lo_sh;
                                const uint32_t hp = __ldg(V + vb[t] + hi_off + hi_w_idx) >> hi_sh;
                                uint32_t pk = 0u;
                                #pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    const uint32_t lo4 = (lp >> (j * 4u)) & 0x0Fu;
                                    const uint32_t hi  = kIsInt5 ? ((hp >> j) & 0x01u) : ((hp >> (j * 2u)) & 0x03u);
                                    const int32_t qi   = static_cast<int32_t>(lo4 | (hi << 4u)) - kHalf;
                                    pk |= (static_cast<uint32_t>(qi) & 0xFFu) << (j * 8u);
                                }
                                vw[t] = pk;
                            }
                        }
                        uint32_t c0, c1, c2, c3;
                        kv_transpose_4x4_u8(vw[0], vw[1], vw[2], vw[3], c0, c1, c2, c3);
                        const uint32_t d_base = w << 2u;
                        s_VT[d_base + 0u][tw] = c0;
                        s_VT[d_base + 1u][tw] = c1;
                        s_VT[d_base + 2u][tw] = c2;
                        s_VT[d_base + 3u][tw] = c3;
                    }
                    return;
                }
                const uint32_t sc_off = 1u + ((kIsInt4_J2P && plane == 1u) ? kScW : 0u);
                const uint32_t p0_off = 1u + ((kIsInt4_J2P || kIsInt4_1P) ? (2u * kScW) : kScW);
                const uint32_t p1_off = p0_off + kDatW;
                const float plane_mul = kIsInt4_2P ? (1.0f / 15.0f) : ((plane == 1u) ? 0.0625f : 1.0f);
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    if (lane < kNBlk16) {
                        if (vv_ok[t]) {
                            const float g = __uint_as_float(__ldg(V + vb[t]));
                            const uint32_t sw = __ldg(V + vb[t] + sc_off + (lane >> 2u));
                            const uint32_t sb = (sw >> ((lane & 3u) * 8u)) & 0xFFu;
                            s_vsc[kt0 + t][lane] = g * kv_fp8_e4m3_pos_to_f32(sb) * plane_mul;
                            if constexpr (kIsInt4_1P) {
                                const uint32_t zw = __ldg(V + vb[t] + 1u + kScW + (lane >> 2u));
                                const uint32_t zb = (zw >> ((lane & 3u) * 8u)) & 0xFFu;
                                s_vz[kt0 + t][lane] = g * 7.0f * kv_fp8_e4m3_signed_to_f32(zb);
                            }
                        } else {
                            s_vsc[kt0 + t][lane] = 0.0f;
                            if constexpr (kIsInt4_1P) s_vz[kt0 + t][lane] = 0.0f;
                        }
                    }
                }
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    const uint32_t dw = w >> 1u;
                    const uint32_t sh = (w & 1u) * 16u;
                    uint32_t vw[4];
                    #pragma unroll
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        if (!vv_ok[t]) {
                            vw[t] = 0u;
                        } else if constexpr (kIsInt4_2P) {
                            const uint32_t pk0 = __ldg(V + vb[t] + p0_off + dw) >> sh;
                            const uint32_t pk1 = __ldg(V + vb[t] + p1_off + dw) >> sh;
                            vw[t] = kv_int4_2p_comb4_to_i8x4(pk0, pk1);
                        } else {
                            const uint32_t pk = __ldg(V + vb[t] + ((plane == 1u) ? p1_off : p0_off) + dw) >> sh;
                            vw[t] = kv_int4_sm4_to_i8x4(pk);
                        }
                    }
                    uint32_t c0, c1, c2, c3;
                    kv_transpose_4x4_u8(vw[0], vw[1], vw[2], vw[3], c0, c1, c2, c3);
                    const uint32_t d_base = w << 2u;
                    s_VT[d_base + 0u][tw] = c0;
                    s_VT[d_base + 1u][tw] = c1;
                    s_VT[d_base + 2u][tw] = c2;
                    s_VT[d_base + 3u][tw] = c3;
                }
            };
            auto run_pv_per16 = [&]() {
                constexpr uint32_t kVBlks16Warp = kNTiles >> 1u;
                #pragma unroll
                for (uint32_t vb16 = 0u; vb16 < kVBlks16Warp; ++vb16) {
                    uint32_t pa0, pa1, pa2, pa3;
                    float pv_sc0, pv_sc1;
                    quant_pack_pv((d_tile_base >> 1u) + vb16, pa0, pa1, pa2, pa3, pv_sc0, pv_sc1);
                    #pragma unroll
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        const uint32_t nt = vb16 * 2u + sub;
                        const uint32_t d_col = (d_tile_base + nt) * 8u + grp;
                        const uint32_t b0 = s_VT[d_col][tig];
                        const uint32_t b1 = s_VT[d_col][4u + tig];
                        int32_t oi0 = 0, oi1 = 0, oi2 = 0, oi3 = 0;
                        fa2_mma_m16n8k32_u8s8(oi0, oi1, oi2, oi3, pa0, pa1, pa2, pa3, b0, b1);
                        o_acc[nt][0] = fmaf(static_cast<float>(oi0), pv_sc0, o_acc[nt][0]);
                        o_acc[nt][1] = fmaf(static_cast<float>(oi1), pv_sc0, o_acc[nt][1]);
                        o_acc[nt][2] = fmaf(static_cast<float>(oi2), pv_sc1, o_acc[nt][2]);
                        o_acc[nt][3] = fmaf(static_cast<float>(oi3), pv_sc1, o_acc[nt][3]);
                    }
                    if constexpr (kHasVz) {
                        const uint32_t vb_col = (d_tile_base >> 1u) + vb16;
                        float z0 = 0.0f, z1 = 0.0f;
                        #pragma unroll
                        for (uint32_t nt_c = 0u; nt_c < 4u; ++nt_c) {
                            const uint32_t c0 = nt_c * 8u + (tig << 1u);
                            const float zv0 = s_vz[c0][vb_col];
                            const float zv1 = s_vz[c0 + 1u][vb_col];
                            z0 = fmaf(pr0[nt_c][0], zv0, fmaf(pr0[nt_c][1], zv1, z0));
                            z1 = fmaf(pr1[nt_c][0], zv0, fmaf(pr1[nt_c][1], zv1, z1));
                        }
                        z0 += __shfl_xor_sync(0xFFFFFFFFu, z0, 1);
                        z0 += __shfl_xor_sync(0xFFFFFFFFu, z0, 2);
                        z1 += __shfl_xor_sync(0xFFFFFFFFu, z1, 1);
                        z1 += __shfl_xor_sync(0xFFFFFFFFu, z1, 2);
                        if (valid0) {
                            o_acc[vb16 * 2u + 0u][0] += z0; o_acc[vb16 * 2u + 0u][1] += z0;
                            o_acc[vb16 * 2u + 1u][0] += z0; o_acc[vb16 * 2u + 1u][1] += z0;
                        }
                        if (valid1) {
                            o_acc[vb16 * 2u + 0u][2] += z1; o_acc[vb16 * 2u + 0u][3] += z1;
                            o_acc[vb16 * 2u + 1u][2] += z1; o_acc[vb16 * 2u + 1u][3] += z1;
                        }
                    }
                }
            };
            if constexpr (!kFuseKVLoad) {
                __syncthreads();
                load_v_int4_plane(0u);
                __syncthreads();
            }
            run_pv_per16();
            if constexpr (kIsInt4_J2P) {
                __syncthreads();
                load_v_int4_plane(1u);
                __syncthreads();
                run_pv_per16();
            }
        } else if constexpr (kPer32VSc) {
            if constexpr (kIsQ8Blk32V && !kFuseKVLoad) {
                __syncthreads();
                const uint32_t tw  = warp;
                const uint32_t kt0 = tw << 2u;
                const bool vv_ok[4] = {kt0 + 0u < tile_n, kt0 + 1u < tile_n, kt0 + 2u < tile_n, kt0 + 3u < tile_n};
                const uint32_t vb[4] = {
                    ((t0 + kt0 + 0u) * n_kv_heads + kv_h) * h_words_v,
                    ((t0 + kt0 + 1u) * n_kv_heads + kv_h) * h_words_v,
                    ((t0 + kt0 + 2u) * n_kv_heads + kv_h) * h_words_v,
                    ((t0 + kt0 + 3u) * n_kv_heads + kv_h) * h_words_v
                };
                if (lane < kKScW9) {
                    const uint32_t w0 = vv_ok[0] ? __ldg(V + vb[0] + lane) : 0u;
                    const uint32_t w1 = vv_ok[1] ? __ldg(V + vb[1] + lane) : 0u;
                    const uint32_t w2 = vv_ok[2] ? __ldg(V + vb[2] + lane) : 0u;
                    const uint32_t w3 = vv_ok[3] ? __ldg(V + vb[3] + lane) : 0u;
                    const uint32_t bb = lane << 1u;
                    if (bb < kNBlk32) {
                        s_vsc[kt0 + 0u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w0 & 0xFFFFu));
                        s_vsc[kt0 + 1u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w1 & 0xFFFFu));
                        s_vsc[kt0 + 2u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w2 & 0xFFFFu));
                        s_vsc[kt0 + 3u][bb] = kv_f16_to_f32(static_cast<uint16_t>(w3 & 0xFFFFu));
                    }
                    if (bb + 1u < kNBlk32) {
                        s_vsc[kt0 + 0u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w0 >> 16u));
                        s_vsc[kt0 + 1u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w1 >> 16u));
                        s_vsc[kt0 + 2u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w2 >> 16u));
                        s_vsc[kt0 + 3u][bb + 1u] = kv_f16_to_f32(static_cast<uint16_t>(w3 >> 16u));
                    }
                }
                for (uint32_t w = lane; w < kWords; w += 32u) {
                    const uint32_t vw0 = vv_ok[0] ? __ldg(V + vb[0] + kKScW9 + w) : 0u;
                    const uint32_t vw1 = vv_ok[1] ? __ldg(V + vb[1] + kKScW9 + w) : 0u;
                    const uint32_t vw2 = vv_ok[2] ? __ldg(V + vb[2] + kKScW9 + w) : 0u;
                    const uint32_t vw3 = vv_ok[3] ? __ldg(V + vb[3] + kKScW9 + w) : 0u;
                    uint32_t c0, c1, c2, c3;
                    kv_transpose_4x4_u8(vw0, vw1, vw2, vw3, c0, c1, c2, c3);
                    const uint32_t d_base = w << 2u;
                    s_VT[d_base + 0u][tw] = c0;
                    s_VT[d_base + 1u][tw] = c1;
                    s_VT[d_base + 2u][tw] = c2;
                    s_VT[d_base + 3u][tw] = c3;
                }
                __syncthreads();
            }
            constexpr uint32_t kVBlksWarp = kNTiles >> 2u;
            #pragma unroll
            for (uint32_t vb = 0u; vb < kVBlksWarp; ++vb) {
                uint32_t pa0, pa1, pa2, pa3;
                float pv_sc0, pv_sc1;
                quant_pack_pv((d_tile_base >> 2u) + vb, pa0, pa1, pa2, pa3, pv_sc0, pv_sc1);
                #pragma unroll
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t nt = vb * 4u + sub;
                    const uint32_t d_col = (d_tile_base + nt) * 8u + grp;
                    const uint32_t b0 = s_VT[d_col][tig];
                    const uint32_t b1 = s_VT[d_col][4u + tig];
                    int32_t oi0 = 0, oi1 = 0, oi2 = 0, oi3 = 0;
                    fa2_mma_m16n8k32_u8s8(oi0, oi1, oi2, oi3, pa0, pa1, pa2, pa3, b0, b1);
                    o_acc[nt][0] = fmaf(static_cast<float>(oi0), pv_sc0, o_acc[nt][0]);
                    o_acc[nt][1] = fmaf(static_cast<float>(oi1), pv_sc0, o_acc[nt][1]);
                    o_acc[nt][2] = fmaf(static_cast<float>(oi2), pv_sc1, o_acc[nt][2]);
                    o_acc[nt][3] = fmaf(static_cast<float>(oi3), pv_sc1, o_acc[nt][3]);
                }
            }
        } else {
            uint32_t pa0, pa1, pa2, pa3;
            float pv_sc0, pv_sc1;
            quant_pack_pv(warp_d, pa0, pa1, pa2, pa3, pv_sc0, pv_sc1);
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                const uint32_t d_col = (d_tile_base + nt) * 8u + grp;
                const uint32_t b0 = s_VT[d_col][tig];
                const uint32_t b1 = s_VT[d_col][4u + tig];
                int32_t oi0 = 0, oi1 = 0, oi2 = 0, oi3 = 0;
                fa2_mma_m16n8k32_u8s8(oi0, oi1, oi2, oi3, pa0, pa1, pa2, pa3, b0, b1);
                o_acc[nt][0] = fmaf(static_cast<float>(oi0), pv_sc0, o_acc[nt][0]);
                o_acc[nt][1] = fmaf(static_cast<float>(oi1), pv_sc0, o_acc[nt][1]);
                o_acc[nt][2] = fmaf(static_cast<float>(oi2), pv_sc1, o_acc[nt][2]);
                o_acc[nt][3] = fmaf(static_cast<float>(oi3), pv_sc1, o_acc[nt][3]);
            }
        }
        __syncthreads();
    }

    if constexpr (SPLIT_K) {
        const uint32_t sp = blockIdx.z;
        constexpr float kLn2 = 0.6931471805599453f;
        if (tq0 < seq_q) {
            const std::size_t slot0 = (static_cast<std::size_t>(tq0) * n_heads + h0) * num_splits + sp;
            if (tig == 0u && warp_d == 0u) {
                const float m0_ln = (l0 > 0.0f) ? (use_softcap ? m0 : (m0 * kLn2)) : -3.402823466e+38f;
                reinterpret_cast<float2*>(PartialML)[slot0] = make_float2(m0_ln, l0);
            }
            if (l0 > 0.0f) {
                float* po0 = PartialO + slot0 * HD;
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
                    *reinterpret_cast<float2*>(po0 + dc) = make_float2(o_acc[nt][0], o_acc[nt][1]);
                }
            }
        }
        if (tq1 < seq_q) {
            const std::size_t slot1 = (static_cast<std::size_t>(tq1) * n_heads + h1) * num_splits + sp;
            if (tig == 0u && warp_d == 0u) {
                const float m1_ln = (l1 > 0.0f) ? (use_softcap ? m1 : (m1 * kLn2)) : -3.402823466e+38f;
                reinterpret_cast<float2*>(PartialML)[slot1] = make_float2(m1_ln, l1);
            }
            if (l1 > 0.0f) {
                float* po1 = PartialO + slot1 * HD;
                #pragma unroll
                for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                    const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
                    *reinterpret_cast<float2*>(po1 + dc) = make_float2(o_acc[nt][2], o_acc[nt][3]);
                }
            }
        }
        return;
    }

    if constexpr (kVRht > 0u) {
        kv_rht_mma_epilogue_inv<kNTiles, kVRht>(o_acc, d_tile_base, tig);
    }
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if (tq0 < seq_q) {
        float* o_dst0 = O + (static_cast<std::size_t>(tq0) * n_heads + h0) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
            *reinterpret_cast<float2*>(o_dst0 + dc) = make_float2(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        }
    }
    if (tq1 < seq_q) {
        float* o_dst1 = O + (static_cast<std::size_t>(tq1) * n_heads + h1) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t dc = (d_tile_base + nt) * 8u + (tig << 1u);
            *reinterpret_cast<float2*>(o_dst1 + dc) = make_float2(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)seq_q; (void)seq_kv; (void)n_heads;
    (void)n_kv_heads; (void)pos_offset; (void)scale; (void)causal; (void)sliding_window; (void)pos_ptr;
    (void)logit_softcap; (void)num_splits; (void)PartialO; (void)PartialML;
#endif
}


// ============================================================================
// Direct Zero-FP16/FP32-Dequant Hardware Prefill Kernels (NVFP4/FP8/MXFP8/MXFP4/I8):
//   1. k_attention_prefill_wmma_i8_rdna   : AMD RDNA3 (gfx11xx) native INT8 WMMA
//   2. k_attention_prefill_wmma_fp8_rdna4 : AMD RDNA4 (gfx12xx) native FP8 WMMA
//   3. k_attention_prefill_mfma_fp8_cdna  : AMD CDNA3 (gfx942) / CDNA4 (gfx950) native FP8/FP4 MFMA
//   4. k_attention_prefill_fa2_fp8_fp4_tc : NVIDIA Ada/Hopper/Blackwell native FP8/FP4 Tensor Core
// ============================================================================

template <uint32_t HD, uint32_t KV_DT, bool HI_PREC_Q = false>
__global__ void __launch_bounds__((HD >= 256u) ? 256 : 128)
k_attention_prefill_wmma_i8_rdna(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                                 const uint32_t* __restrict__ V, float* __restrict__ O,
                                 uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                                 uint32_t n_kv_heads, uint32_t pos_offset,
                                 float scale, uint32_t causal, uint32_t sliding_window,
                                 float logit_softcap, uint32_t g_pack = 1u) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
    using v4i = int32_t __attribute__((ext_vector_type(4)));
    using v8i = int32_t __attribute__((ext_vector_type(8)));
    using v8f = float   __attribute__((ext_vector_type(8)));

    // Optimal tile geometry on RDNA3 Wave32 (+ GQA head packing for 4x-8x K/V reuse!):
    //   - HD=64/128: kBr=64, 128 threads (4 warps x 16 rows), kOTiles=4/8, 2 WGs/CU
    //   - HD=256:    kBr=64, 256 threads (4x2 warps), kOTiles=8 (64 VGPRs, 0 spills!)
    //   - HD=512:    kBr=32, 256 threads (2x4 warps -> kOTiles=8, 0 spills, 2x parallel K/V unpack!)
    constexpr bool     kIsInt4_1P  = (KV_DT == 15u || KV_DT == 16u);
    constexpr bool     kIsInt4_2P  = (KV_DT == 11u || KV_DT == 12u);
    constexpr bool     kIsInt4_J2P = (KV_DT == 13u || KV_DT == 14u);
    constexpr bool     kIsInt4V    = (kIsInt4_1P || kIsInt4_2P || kIsInt4_J2P);
    constexpr bool     kIsInt5     = (KV_DT == 17u);
    constexpr bool     kIsInt6     = (KV_DT == 18u);
    constexpr bool     kIsInt56    = (kIsInt5 || kIsInt6);
    constexpr bool     kIsQ8Blk32V = (KV_DT == 19u || KV_DT == 20u);
    constexpr bool     kHasVz      = (kIsInt4_1P || kIsInt56);
    constexpr bool     kIsF16K     = (KV_DT == 12u || KV_DT == 14u || KV_DT == 16u || KV_DT == 20u);
    constexpr bool     kIsQ8K      = (KV_DT == 9u  || KV_DT == 11u || KV_DT == 13u || KV_DT == 15u ||
                                      KV_DT == 17u || KV_DT == 18u || KV_DT == 19u);
    constexpr bool     kKBlk32  = (KV_DT == 6u || KV_DT == 7u || KV_DT == 8u || kIsQ8K || kIsF16K);
    constexpr bool     kVBlk32  = (KV_DT == 6u || KV_DT == 7u || KV_DT == 8u || kIsQ8Blk32V);
    constexpr uint32_t kBr      = (HD <= 256u) ? 64u : 32u;
    constexpr uint32_t kThreads = (HD >= 256u) ? 256u : 128u;
    constexpr uint32_t kWarps   = kThreads >> 5u;
    constexpr uint32_t kNWarps  = (HD == 512u) ? 4u : ((HD == 256u) ? 2u : 1u);
    constexpr uint32_t kQTiles  = HD >> 4u;  // 4, 8, 16, 32
    constexpr uint32_t kKBlks   = kKBlk32 ? (HD >> 5u) : kQTiles;
    constexpr uint32_t kVBlks   = kVBlk32 ? (HD >> 5u) : kQTiles;
    constexpr uint32_t kMaxBlks = (kKBlks > kVBlks) ? kKBlks : kVBlks;
    constexpr uint32_t kScW16   = (((HD + 15u) >> 4u) + 3u) >> 2u;
    constexpr uint32_t kScW32   = (((HD + 31u) >> 5u) + 3u) >> 2u;
    constexpr uint32_t kQLoR    = HI_PREC_Q ? kBr : 1u;
    constexpr uint32_t kQLoC    = HI_PREC_Q ? HD  : 4u;
    constexpr uint32_t kVtStr   = (HD <= 128u) ? 36u : 32u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t r16    = lane & 15u;
    const uint32_t half_w = lane >> 4u;

    const uint32_t g_shift = (g_pack == 8u) ? 3u : ((g_pack == 4u) ? 2u : 0u);
    const uint32_t g_mask  = g_pack - 1u;
    const uint32_t q_per_blk = kBr >> g_shift;
    const uint32_t q0     = blockIdx.x * q_per_blk;
    const uint32_t gqa    = n_heads / n_kv_heads;
    const uint32_t g_grps = (g_pack == 1u) ? gqa : (gqa >> g_shift);
    const uint32_t kv_h   = (g_pack == 1u) ? (blockIdx.y / gqa) : (blockIdx.y / g_grps);
    const uint32_t hg     = (g_pack == 1u) ? (blockIdx.y % gqa) : (blockIdx.y % g_grps);
    const uint32_t h_base = kv_h * gqa + ((g_pack == 1u) ? hg : (hg << g_shift));
    if (q0 >= seq_q || kv_h >= n_kv_heads) return;

    constexpr uint32_t kKDt = kIsF16K ? 1u : (kIsQ8K ? 9u : KV_DT);
    constexpr uint32_t kVDt = (KV_DT == 9u) ? 5u
                            : (kIsInt4_1P ? 15u : (kIsInt4_2P ? 11u : (kIsInt4_J2P ? 13u
                            : (kIsInt5 ? 17u : (kIsInt6 ? 18u : (kIsQ8Blk32V ? 9u : KV_DT))))));
    const uint32_t h_words_k = kv_head_words_dev(kKDt, HD);
    const uint32_t h_words_v = kv_head_words_dev(kVDt, HD);

    __shared__ alignas(16) int8_t s_Q[kBr][HD];
    __shared__ alignas(16) int8_t s_Q_lo[kQLoR][kQLoC];
    __shared__ alignas(16) union {
        int8_t k[32][HD];
        float  S[kBr][32];
        int8_t vt[HD][kVtStr];
    } s_kv;
    __shared__ alignas(16) float s_P[kBr][32];
    __shared__ float s_qblk[kBr][kKBlks];
    __shared__ alignas(16) float s_kvblk[kMaxBlks][32];
    __shared__ alignas(16) float s_vz[kHasVz ? kMaxBlks : 1u][32];
    __shared__ float s_m[kBr];
    __shared__ float s_l[kBr];
    __shared__ float s_alpha[kBr];

    // 1. Quantize Q[kBr][HD] -> int8 s_Q (+ optional s_Q_lo when HI_PREC_Q)
    for (uint32_t r = warp; r < kBr; r += kWarps) {
        const uint32_t tq = q0 + (r >> g_shift);
        const uint32_t hr = h_base + (r & g_mask);
        if (tq < seq_q) {
            const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + hr) * HD;
            if constexpr (kKBlk32) {
                for (uint32_t b32 = 0u; b32 < kKBlks; ++b32) {
                    const float v = qp[(b32 << 5u) + lane];
                    float am = fabsf(v);
                    am = fmaxf(am, __shfl_xor(am, 16, 32));
                    am = fmaxf(am, __shfl_xor(am, 8, 32));
                    am = fmaxf(am, __shfl_xor(am, 4, 32));
                    am = fmaxf(am, __shfl_xor(am, 2, 32));
                    am = fmaxf(am, __shfl_xor(am, 1, 32));
                    const float qsc = am * (1.0f / 127.0f);
                    const float inv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
                    if (lane == 0u) s_qblk[r][b32] = qsc;
                    const int hi = min(127, max(-127, __float2int_rn(v * inv)));
                    s_Q[r][(b32 << 5u) + lane] = static_cast<int8_t>(hi);
                    if constexpr (HI_PREC_Q) {
                        const int lo = min(127, max(-127, __float2int_rn((v - static_cast<float>(hi) * qsc) * (inv * 128.0f))));
                        s_Q_lo[r][(b32 << 5u) + lane] = static_cast<int8_t>(lo);
                    }
                }
            } else {
                for (uint32_t p = 0u; p < (kQTiles >> 1u); ++p) {
                    const uint32_t b16 = p * 2u + half_w;
                    const float v = qp[(b16 << 4u) + r16];
                    float am = fabsf(v);
                    am = fmaxf(am, __shfl_xor(am, 8, 32));
                    am = fmaxf(am, __shfl_xor(am, 4, 32));
                    am = fmaxf(am, __shfl_xor(am, 2, 32));
                    am = fmaxf(am, __shfl_xor(am, 1, 32));
                    const float qsc = am * (1.0f / 127.0f);
                    const float inv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
                    if (r16 == 0u) s_qblk[r][b16] = qsc;
                    const int hi = min(127, max(-127, __float2int_rn(v * inv)));
                    s_Q[r][(b16 << 4u) + r16] = static_cast<int8_t>(hi);
                    if constexpr (HI_PREC_Q) {
                        const int lo = min(127, max(-127, __float2int_rn((v - static_cast<float>(hi) * qsc) * (inv * 128.0f))));
                        s_Q_lo[r][(b16 << 4u) + r16] = static_cast<int8_t>(lo);
                    }
                }
            }
        } else {
            if (lane < kKBlks) s_qblk[r][lane] = 0.0f;
            constexpr uint32_t kWordsQ = HD >> 2u;
            for (uint32_t w = lane; w < kWordsQ; w += 32u) {
                *reinterpret_cast<uint32_t*>(&s_Q[r][w << 2u]) = 0u;
                if constexpr (HI_PREC_Q) *reinterpret_cast<uint32_t*>(&s_Q_lo[r][w << 2u]) = 0u;
            }
        }
    }
    if (tid < kBr) {
        s_m[tid] = -3.402823466e+38f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    auto ld_v4i = [](const int8_t* p) -> v4i {
        union { uint4 u; v4i v; } c;
        c.u = *reinterpret_cast<const uint4*>(p);
        return c.v;
    };
    auto ld_v4i_4b = [](const int8_t* p) -> v4i {
        const uint32_t* up = reinterpret_cast<const uint32_t*>(p);
        return v4i{static_cast<int32_t>(up[0]), static_cast<int32_t>(up[1]),
                   static_cast<int32_t>(up[2]), static_cast<int32_t>(up[3])};
    };

    auto unpack_blk_i8 = [&]<uint32_t DT_SRC>(const uint32_t* Src, uint32_t h_words_src, uint32_t tok_idx, uint32_t blk,
                                               uint4& out_u4_a, uint4& out_u4_b, float& out_sc) {
        const uint32_t kv_base_w = (tok_idx * n_kv_heads + kv_h) * h_words_src;
        if constexpr (DT_SRC == 5u) {
            const float hsc = __uint_as_float(Src[kv_base_w]) * 0.5f;
            const uint32_t fp8 = (Src[kv_base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
            out_sc = hsc * kv_fp8_e4m3_pos_to_f32(fp8);
            const uint2 pk2 = *reinterpret_cast<const uint2*>(Src + kv_base_w + 1u + kScW16 + (blk << 1u));
            kv_e2m1x8_to_i8x8(pk2.x, out_u4_a.x, out_u4_a.y);
            kv_e2m1x8_to_i8x8(pk2.y, out_u4_a.z, out_u4_a.w);
        } else if constexpr (DT_SRC == 8u) {
            const uint32_t ue = (Src[kv_base_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
            out_sc = 0.5f * kv_ue8m0_to_f32(ue);
            const uint4 pk4 = *reinterpret_cast<const uint4*>(Src + kv_base_w + kScW32 + (blk << 2u));
            kv_e2m1x8_to_i8x8(pk4.x, out_u4_a.x, out_u4_a.y);
            kv_e2m1x8_to_i8x8(pk4.y, out_u4_a.z, out_u4_a.w);
            kv_e2m1x8_to_i8x8(pk4.z, out_u4_b.x, out_u4_b.y);
            kv_e2m1x8_to_i8x8(pk4.w, out_u4_b.z, out_u4_b.w);
        } else if constexpr (DT_SRC == 6u || DT_SRC == 7u) {
            float base_sc;
            uint32_t dat;
            if constexpr (DT_SRC == 6u) {
                base_sc = __uint_as_float(Src[kv_base_w]);
                dat = kv_base_w + 1u + (blk << 3u);
            } else {
                const uint32_t ue = (Src[kv_base_w + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
                base_sc = kv_ue8m0_to_f32(ue);
                dat = kv_base_w + kScW32 + (blk << 3u);
            }
            const uint4 ra = *reinterpret_cast<const uint4*>(Src + dat + 0u);
            const uint4 rb = *reinterpret_cast<const uint4*>(Src + dat + 4u);
            const uint32_t ea = max(max(kv_fp8x4_max_exp(ra.x), kv_fp8x4_max_exp(ra.y)),
                                    max(kv_fp8x4_max_exp(ra.z), kv_fp8x4_max_exp(ra.w)));
            const uint32_t eb = max(max(kv_fp8x4_max_exp(rb.x), kv_fp8x4_max_exp(rb.y)),
                                    max(kv_fp8x4_max_exp(rb.z), kv_fp8x4_max_exp(rb.w)));
            const uint32_t e_eff = max(1u, max(ea, eb));
            out_sc = base_sc * kv_exp_eff_to_scale(e_eff);
            out_u4_a.x = kv_fp8x4_to_i8x4(ra.x, e_eff); out_u4_a.y = kv_fp8x4_to_i8x4(ra.y, e_eff);
            out_u4_a.z = kv_fp8x4_to_i8x4(ra.z, e_eff); out_u4_a.w = kv_fp8x4_to_i8x4(ra.w, e_eff);
            out_u4_b.x = kv_fp8x4_to_i8x4(rb.x, e_eff); out_u4_b.y = kv_fp8x4_to_i8x4(rb.y, e_eff);
            out_u4_b.z = kv_fp8x4_to_i8x4(rb.z, e_eff); out_u4_b.w = kv_fp8x4_to_i8x4(rb.w, e_eff);
        } else if constexpr (DT_SRC == 9u) {
            constexpr uint32_t kNBlk32 = (HD + 31u) >> 5u;
            constexpr uint32_t kKScW9  = ((kNBlk32 * 2u) + 3u) >> 2u;
            const uint32_t sc_word = Src[kv_base_w + (blk >> 1u)];
            const uint16_t sc_h = static_cast<uint16_t>((sc_word >> ((blk & 1u) * 16u)) & 0xFFFFu);
            out_sc = kv_f16_to_f32(sc_h);
            out_u4_a = *reinterpret_cast<const uint4*>(Src + kv_base_w + kKScW9 + (blk << 3u) + 0u);
            out_u4_b = *reinterpret_cast<const uint4*>(Src + kv_base_w + kKScW9 + (blk << 3u) + 4u);
        } else if constexpr (DT_SRC == 1u || DT_SRC == 101u) {
            // F16 K 2-plane 15-bit quantization (DT_SRC=1 -> hi plane, DT_SRC=101 -> lo residual plane)
            const uint32_t* kp = Src + kv_base_w + (blk << 4u);
            float vals[32];
            float am = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t pk = kp[i];
                const float f0 = kv_f16_to_f32(static_cast<uint16_t>(pk & 0xFFFFu));
                const float f1 = kv_f16_to_f32(static_cast<uint16_t>(pk >> 16u));
                vals[i * 2u + 0u] = f0; vals[i * 2u + 1u] = f1;
                am = fmaxf(am, fmaxf(fabsf(f0), fabsf(f1)));
            }
            const float ksc = am * (1.0f / 127.0f);
            const float inv = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;
            out_sc = (DT_SRC == 101u) ? (ksc * (1.0f / 128.0f)) : ksc;
            uint32_t ws[8];
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                uint32_t pk = 0u;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float u = vals[w * 4u + j] * inv;
                    const int hi = min(127, max(-127, __float2int_rn(u)));
                    const int qv = (DT_SRC == 101u) ? min(127, max(-127, __float2int_rn((u - static_cast<float>(hi)) * 128.0f))) : hi;
                    pk |= (static_cast<uint32_t>(qv) & 0xFFu) << (j * 8u);
                }
                ws[w] = pk;
            }
            out_u4_a = make_uint4(ws[0], ws[1], ws[2], ws[3]);
            out_u4_b = make_uint4(ws[4], ws[5], ws[6], ws[7]);
        } else if constexpr (DT_SRC == 11u) {
            constexpr uint32_t kDatW = HD >> 3u;
            const float g = __uint_as_float(Src[kv_base_w]);
            const uint32_t s0 = (Src[kv_base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
            out_sc = g * kv_fp8_e4m3_pos_to_f32(s0) * (1.0f / 15.0f);
            const uint2 pk0 = *reinterpret_cast<const uint2*>(Src + kv_base_w + 1u + kScW16 + (blk << 1u));
            const uint2 pk1 = *reinterpret_cast<const uint2*>(Src + kv_base_w + 1u + kScW16 + kDatW + (blk << 1u));
            kv_int4_2px8_comb_to_i8x8(pk0.x, pk1.x, out_u4_a.x, out_u4_a.y);
            kv_int4_2px8_comb_to_i8x8(pk0.y, pk1.y, out_u4_a.z, out_u4_a.w);
        } else if constexpr (DT_SRC == 13u || DT_SRC == 14u) {
            constexpr uint32_t kDatW = HD >> 3u;
            constexpr uint32_t kPl   = (DT_SRC == 14u) ? 1u : 0u;
            const float g = __uint_as_float(Src[kv_base_w]);
            const uint32_t sb = (Src[kv_base_w + 1u + kPl * kScW16 + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
            out_sc = g * kv_fp8_e4m3_pos_to_f32(sb) * (kPl ? 0.0625f : 1.0f);
            const uint2 pk = *reinterpret_cast<const uint2*>(Src + kv_base_w + 1u + 2u * kScW16 + kPl * kDatW + (blk << 1u));
            kv_int4_smx8_to_i8x8(pk.x, out_u4_a.x, out_u4_a.y);
            kv_int4_smx8_to_i8x8(pk.y, out_u4_a.z, out_u4_a.w);
        } else if constexpr (DT_SRC == 15u) {
            const float g = __uint_as_float(Src[kv_base_w]);
            const uint32_t sb = (Src[kv_base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
            out_sc = g * kv_fp8_e4m3_pos_to_f32(sb);
            const uint2 pk = *reinterpret_cast<const uint2*>(Src + kv_base_w + 1u + 2u * kScW16 + (blk << 1u));
            kv_int4_smx8_to_i8x8(pk.x, out_u4_a.x, out_u4_a.y);
            kv_int4_smx8_to_i8x8(pk.y, out_u4_a.z, out_u4_a.w);
        } else if constexpr (DT_SRC == 17u || DT_SRC == 18u) {
            constexpr bool kB5 = (DT_SRC == 17u);
            constexpr int32_t kHalf = kB5 ? 16 : 32;
            constexpr float kInvLvl = kB5 ? (1.0f / 32.0f) : (1.0f / 64.0f);
            constexpr uint32_t kLoW = HD >> 3u;
            const uint32_t hdr = Src[kv_base_w];
            const float gs_step = kv_f16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * (kInvLvl * (1.0f / 255.0f));
            const uint32_t su = (Src[kv_base_w + 1u + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
            out_sc = gs_step * static_cast<float>(su);
            const uint32_t lo_off = 1u + 2u * kScW16;
            const uint2 lo_p = *reinterpret_cast<const uint2*>(Src + kv_base_w + lo_off + (blk << 1u));
            const uint32_t hi_w = kB5
                ? ((Src[kv_base_w + lo_off + kLoW + (blk >> 1u)] >> ((blk & 1u) * 16u)) & 0xFFFFu)
                : Src[kv_base_w + lo_off + kLoW + blk];
            uint32_t ws[4];
            #pragma unroll
            for (uint32_t wi = 0u; wi < 4u; ++wi) {
                const uint32_t lp = ((wi < 2u) ? lo_p.x : lo_p.y) >> ((wi & 1u) * 16u);
                const uint32_t hp = kB5 ? (hi_w >> (wi * 4u)) : (hi_w >> (wi * 8u));
                uint32_t pk = 0u;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t lo4 = (lp >> (j * 4u)) & 0x0Fu;
                    const uint32_t hi  = kB5 ? ((hp >> j) & 0x01u) : ((hp >> (j * 2u)) & 0x03u);
                    const int32_t qi   = static_cast<int32_t>(lo4 | (hi << 4u)) - kHalf;
                    pk |= (static_cast<uint32_t>(qi) & 0xFFu) << (j * 8u);
                }
                ws[wi] = pk;
            }
            out_u4_a = make_uint4(ws[0], ws[1], ws[2], ws[3]);
        } else {
            out_sc = __uint_as_float(Src[kv_base_w]);
            out_u4_a = *reinterpret_cast<const uint4*>(Src + kv_base_w + 1u + (blk << 2u));
        }
    };

    const uint32_t q_last    = min(seq_q - 1u, q0 + q_per_blk - 1u);
    const uint32_t wg_max_kv = causal ? min(seq_kv, pos_offset + q_last + 1u) : seq_kv;
    const uint32_t q0_max    = causal ? min(seq_kv, pos_offset + q0 + 1u) : seq_kv;
    const uint32_t wg_min_kv = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

    constexpr float kLog2E = 1.4426950408889634f;
    const bool use_softcap = (logit_softcap > 0.0f);
    const float scale_l2 = use_softcap ? scale : (scale * kLog2E);

    constexpr uint32_t kOTiles = kQTiles / kNWarps;
    const uint32_t warp_m = warp / kNWarps;
    const uint32_t warp_n = warp % kNWarps;
    const uint32_t q_warp_base = warp_m * 16u;
    const uint32_t nt_base     = warp_n * kOTiles;

    v8f o_acc[kOTiles];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kOTiles; ++nt) {
        o_acc[nt] = {0,0,0,0,0,0,0,0};
    }
    const v8i zero8 = {0,0,0,0,0,0,0,0};

    for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 32u) {
        const uint32_t tile_n = min(32u, wg_max_kv - t0);

        // 2a. Load K tile directly into int8 s_kv.k[32][HD] + transposed s_kvblk[kKBlks][32]
        auto load_k_tile_rdna = [&]<uint32_t DT_K>() {
            const uint32_t total_kb = 32u * kKBlks;
            for (uint32_t idx = tid; idx < total_kb; idx += kThreads) {
                const uint32_t kt  = idx / kKBlks;
                const uint32_t blk = idx % kKBlks;
                if (kt < tile_n) {
                    uint4 ua, ub; float bsc;
                    unpack_blk_i8.template operator()<DT_K>(K, h_words_k, t0 + kt, blk, ua, ub, bsc);
                    if constexpr (kKBlk32) {
                        *reinterpret_cast<uint4*>(&s_kv.k[kt][(blk << 5u) +  0u]) = ua;
                        *reinterpret_cast<uint4*>(&s_kv.k[kt][(blk << 5u) + 16u]) = ub;
                    } else {
                        *reinterpret_cast<uint4*>(&s_kv.k[kt][blk << 4u]) = ua;
                    }
                    s_kvblk[blk][kt] = bsc;
                } else {
                    if constexpr (kKBlk32) {
                        *reinterpret_cast<uint4*>(&s_kv.k[kt][(blk << 5u) +  0u]) = make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(&s_kv.k[kt][(blk << 5u) + 16u]) = make_uint4(0u, 0u, 0u, 0u);
                    } else {
                        *reinterpret_cast<uint4*>(&s_kv.k[kt][blk << 4u]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    s_kvblk[blk][kt] = 0.0f;
                }
            }
            __syncthreads();
        };
        load_k_tile_rdna.template operator()<kKDt>();

        // 2b. Native RDNA3 INT8 WMMA: S = Q_i8 @ K_i8^T (with 2-pass K_lo for 15-bit F16 K when kIsF16K)
        if constexpr (kNWarps == 1u) {
            v8f s0 = {0,0,0,0,0,0,0,0};
            v8f s1 = {0,0,0,0,0,0,0,0};
            const uint32_t q_row = q_warp_base + r16;
            auto qk_pass_1w = [&]<bool DO_Q_LO>() {
                #pragma unroll
                for (uint32_t blk = 0u; blk < kKBlks; ++blk) {
                    v8i c0, c1, c0l = zero8, c1l = zero8;
                    if constexpr (kKBlk32) {
                        const uint32_t d0 = blk << 5u;
                        const v4i mq0 = ld_v4i(&s_Q[q_row][d0 + 0u]);
                        const v4i mq1 = ld_v4i(&s_Q[q_row][d0 + 16u]);
                        const v4i mk0a = ld_v4i(&s_kv.k[r16][d0 + 0u]);
                        const v4i mk0b = ld_v4i(&s_kv.k[r16][d0 + 16u]);
                        const v4i mk1a = ld_v4i(&s_kv.k[16u + r16][d0 + 0u]);
                        const v4i mk1b = ld_v4i(&s_kv.k[16u + r16][d0 + 16u]);
                        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mq0, true, mk0a, zero8, false);
                        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mq1, true, mk0b, c0,    false);
                        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mq0, true, mk1a, zero8, false);
                        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mq1, true, mk1b, c1,    false);
                        if constexpr (DO_Q_LO) {
                            const v4i mql0 = ld_v4i(&s_Q_lo[q_row][d0 + 0u]);
                            const v4i mql1 = ld_v4i(&s_Q_lo[q_row][d0 + 16u]);
                            c0l = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mql0, true, mk0a, zero8, false);
                            c0l = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mql1, true, mk0b, c0l,   false);
                            c1l = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mql0, true, mk1a, zero8, false);
                            c1l = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mql1, true, mk1b, c1l,   false);
                        }
                    } else {
                        const uint32_t d0 = blk << 4u;
                        const v4i mq  = ld_v4i(&s_Q[q_row][d0]);
                        const v4i mk0 = ld_v4i(&s_kv.k[r16][d0]);
                        const v4i mk1 = ld_v4i(&s_kv.k[16u + r16][d0]);
                        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mq, true, mk0, zero8, false);
                        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mq, true, mk1, zero8, false);
                        if constexpr (DO_Q_LO) {
                            const v4i mql = ld_v4i(&s_Q_lo[q_row][d0]);
                            c0l = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mql, true, mk0, zero8, false);
                            c1l = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mql, true, mk1, zero8, false);
                        }
                    }
                    const float ks0 = s_kvblk[blk][r16];
                    const float ks1 = s_kvblk[blk][16u + r16];
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const float qsc = s_qblk[q_warp_base + 2u * e + half_w][blk];
                        const float f0 = DO_Q_LO ? (static_cast<float>(c0[e]) + static_cast<float>(c0l[e]) * (1.0f / 128.0f)) : static_cast<float>(c0[e]);
                        const float f1 = DO_Q_LO ? (static_cast<float>(c1[e]) + static_cast<float>(c1l[e]) * (1.0f / 128.0f)) : static_cast<float>(c1[e]);
                        s0[e] = fmaf(f0, qsc * ks0, s0[e]);
                        s1[e] = fmaf(f1, qsc * ks1, s1[e]);
                    }
                }
            };
            qk_pass_1w.template operator()<HI_PREC_Q>();
            if constexpr (kIsF16K) {
                __syncthreads();
                load_k_tile_rdna.template operator()<101u>();
                qk_pass_1w.template operator()<false>();
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t sr = q_warp_base + 2u * e + half_w;
                s_kv.S[sr][r16]       = s0[e];
                s_kv.S[sr][16u + r16] = s1[e];
            }
            __threadfence_block();
        } else if constexpr (kNWarps == 2u) {
            v8f s_half = {0,0,0,0,0,0,0,0};
            const uint32_t q_row = q_warp_base + r16;
            const uint32_t k_off = warp_n * 16u;
            auto qk_pass_2w = [&]<bool DO_Q_LO>() {
                #pragma unroll
                for (uint32_t blk = 0u; blk < kKBlks; ++blk) {
                    v8i c, cl = zero8;
                    if constexpr (kKBlk32) {
                        const uint32_t d0 = blk << 5u;
                        const v4i mq0 = ld_v4i(&s_Q[q_row][d0 + 0u]);
                        const v4i mq1 = ld_v4i(&s_Q[q_row][d0 + 16u]);
                        const v4i mk0 = ld_v4i(&s_kv.k[k_off + r16][d0 + 0u]);
                        const v4i mk1 = ld_v4i(&s_kv.k[k_off + r16][d0 + 16u]);
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mq0, true, mk0, zero8, false);
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mq1, true, mk1, c,     false);
                        if constexpr (DO_Q_LO) {
                            const v4i mql0 = ld_v4i(&s_Q_lo[q_row][d0 + 0u]);
                            const v4i mql1 = ld_v4i(&s_Q_lo[q_row][d0 + 16u]);
                            cl = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mql0, true, mk0, zero8, false);
                            cl = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mql1, true, mk1, cl,    false);
                        }
                    } else {
                        const uint32_t d0 = blk << 4u;
                        const v4i mq = ld_v4i(&s_Q[q_row][d0]);
                        const v4i mk = ld_v4i(&s_kv.k[k_off + r16][d0]);
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mq, true, mk, zero8, false);
                        if constexpr (DO_Q_LO) {
                            const v4i mql = ld_v4i(&s_Q_lo[q_row][d0]);
                            cl = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mql, true, mk, zero8, false);
                        }
                    }
                    const float ks = s_kvblk[blk][k_off + r16];
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const float qsc = s_qblk[q_warp_base + 2u * e + half_w][blk];
                        const float fc = DO_Q_LO ? (static_cast<float>(c[e]) + static_cast<float>(cl[e]) * (1.0f / 128.0f)) : static_cast<float>(c[e]);
                        s_half[e] = fmaf(fc, qsc * ks, s_half[e]);
                    }
                }
            };
            qk_pass_2w.template operator()<HI_PREC_Q>();
            if constexpr (kIsF16K) {
                __syncthreads();
                load_k_tile_rdna.template operator()<101u>();
                qk_pass_2w.template operator()<false>();
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t sr = q_warp_base + 2u * e + half_w;
                s_kv.S[sr][k_off + r16] = s_half[e];
            }
            __syncthreads();
        } else {
            // HD=512 (kNWarps=4): warp_n>>1 selects K-tile (0 or 16), warp_n&1 splits D-blocks in half!
            v8f s_part = {0,0,0,0,0,0,0,0};
            const uint32_t q_row = q_warp_base + r16;
            const uint32_t k_off = (warp_n >> 1u) * 16u;
            const uint32_t d_half = warp_n & 1u;
            constexpr uint32_t kHalfBlks = kKBlks >> 1u;
            const uint32_t b_beg = d_half * kHalfBlks;
            auto qk_pass_4w = [&]<bool DO_Q_LO>() {
                #pragma unroll
                for (uint32_t bi = 0u; bi < kHalfBlks; ++bi) {
                    const uint32_t blk = b_beg + bi;
                    v8i c, cl = zero8;
                    if constexpr (kKBlk32) {
                        const uint32_t d0 = blk << 5u;
                        const v4i mq0 = ld_v4i(&s_Q[q_row][d0 + 0u]);
                        const v4i mq1 = ld_v4i(&s_Q[q_row][d0 + 16u]);
                        const v4i mk0 = ld_v4i(&s_kv.k[k_off + r16][d0 + 0u]);
                        const v4i mk1 = ld_v4i(&s_kv.k[k_off + r16][d0 + 16u]);
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mq0, true, mk0, zero8, false);
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mq1, true, mk1, c,     false);
                        if constexpr (DO_Q_LO) {
                            const v4i mql0 = ld_v4i(&s_Q_lo[q_row][d0 + 0u]);
                            const v4i mql1 = ld_v4i(&s_Q_lo[q_row][d0 + 16u]);
                            cl = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mql0, true, mk0, zero8, false);
                            cl = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mql1, true, mk1, cl,    false);
                        }
                    } else {
                        const uint32_t d0 = blk << 4u;
                        const v4i mq = ld_v4i(&s_Q[q_row][d0]);
                        const v4i mk = ld_v4i(&s_kv.k[k_off + r16][d0]);
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mq, true, mk, zero8, false);
                        if constexpr (DO_Q_LO) {
                            const v4i mql = ld_v4i(&s_Q_lo[q_row][d0]);
                            cl = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, mql, true, mk, zero8, false);
                        }
                    }
                    const float ks = s_kvblk[blk][k_off + r16];
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const float qsc = s_qblk[q_warp_base + 2u * e + half_w][blk];
                        const float fc = DO_Q_LO ? (static_cast<float>(c[e]) + static_cast<float>(cl[e]) * (1.0f / 128.0f)) : static_cast<float>(c[e]);
                        s_part[e] = fmaf(fc, qsc * ks, s_part[e]);
                    }
                }
            };
            qk_pass_4w.template operator()<HI_PREC_Q>();
            if constexpr (kIsF16K) {
                __syncthreads();
                load_k_tile_rdna.template operator()<101u>();
                qk_pass_4w.template operator()<false>();
            }
            __syncthreads();
            if (d_half == 0u) {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) s_kv.S[q_warp_base + 2u * e + half_w][k_off + r16] = s_part[e];
            }
            __syncthreads();
            if (d_half == 1u) {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) s_kv.S[q_warp_base + 2u * e + half_w][k_off + r16] += s_part[e];
            }
            __syncthreads();
        }

        // 3. Exact FP32 Online Softmax -> store s_P[kBr][32]
        constexpr uint32_t kRowsPerWarp = kBr / kWarps;
        const uint32_t sm_r0 = warp * kRowsPerWarp;
        #pragma unroll
        for (uint32_t i = 0u; i < kRowsPerWarp; ++i) {
            const uint32_t r  = sm_r0 + i;
            const uint32_t tq = q0 + (r >> g_shift);
            const uint32_t tk = t0 + lane;
            const uint32_t my_max = causal ? min(seq_kv, pos_offset + tq + 1u) : seq_kv;
            const uint32_t my_min = (sliding_window > 0u && my_max > sliding_window) ? (my_max - sliding_window) : 0u;
            const bool active = (tq < seq_q) && (lane < tile_n) && (tk >= my_min) && (tk < my_max);

            float score = -3.402823466e+38f;
            if (active) {
                score = s_kv.S[r][lane] * scale_l2;
                if (use_softcap) score = logit_softcap * tanhf(score / logit_softcap);
            }
            float rmax = score;
            rmax = fmaxf(rmax, __shfl_xor(rmax, 16, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));

            const float m_old = s_m[r];
            float p_val = 0.0f;
            if (rmax > -1.0e30f) {
                const float m_new = fmaxf(m_old, rmax);
                const float a_sc  = (m_old > -1.0e30f) ? (use_softcap ? expf(m_old - m_new) : exp2f(m_old - m_new)) : 0.0f;
                p_val = active ? (use_softcap ? expf(score - m_new) : exp2f(score - m_new)) : 0.0f;
                float rsum = p_val;
                rsum += __shfl_xor(rsum, 16, 32);
                rsum += __shfl_xor(rsum, 8, 32);
                rsum += __shfl_xor(rsum, 4, 32);
                rsum += __shfl_xor(rsum, 2, 32);
                rsum += __shfl_xor(rsum, 1, 32);
                if (lane == 0u) {
                    s_m[r]     = m_new;
                    s_l[r]     = s_l[r] * a_sc + rsum;
                    s_alpha[r] = a_sc;
                }
            } else {
                if (lane == 0u) s_alpha[r] = 1.0f;
            }
            s_P[r][lane] = p_val;
        }
        __syncthreads();

        // 4. Load V directly into transposed int8_t s_kv.vt[HD][kVtStr] via 4-lane __shfl 4x4 word-stores (ZERO ds_write_b8!)
        const uint32_t lane_base4 = lane & ~3u;
        auto store_vt16_words = [&](uint32_t d0, uint32_t kt_grp, uint32_t kt_sub, const uint4& u4) {
            const uint32_t ws[4] = {u4.x, u4.y, u4.z, u4.w};
            const uint32_t sh = kt_sub * 8u;
            #pragma unroll
            for (uint32_t wi = 0u; wi < 4u; ++wi) {
                const uint32_t mw = ws[wi];
                const uint32_t r0 = static_cast<uint32_t>(__shfl(static_cast<int>(mw), static_cast<int>(lane_base4 + 0u), 32));
                const uint32_t r1 = static_cast<uint32_t>(__shfl(static_cast<int>(mw), static_cast<int>(lane_base4 + 1u), 32));
                const uint32_t r2 = static_cast<uint32_t>(__shfl(static_cast<int>(mw), static_cast<int>(lane_base4 + 2u), 32));
                const uint32_t r3 = static_cast<uint32_t>(__shfl(static_cast<int>(mw), static_cast<int>(lane_base4 + 3u), 32));
                const uint32_t col = ((r0 >> sh) & 0xFFu)
                                   | (((r1 >> sh) & 0xFFu) << 8u)
                                   | (((r2 >> sh) & 0xFFu) << 16u)
                                   | (((r3 >> sh) & 0xFFu) << 24u);
                *reinterpret_cast<uint32_t*>(&s_kv.vt[d0 + wi * 4u + kt_sub][kt_grp << 2u]) = col;
            }
        };
        auto load_v_tile_rdna = [&]<uint32_t DT_V>() {
            const uint32_t total_vb = 32u * kVBlks;
            for (uint32_t idx = tid; idx < total_vb; idx += kThreads) {
                const uint32_t kt_sub = idx & 3u;
                const uint32_t rem    = idx >> 2u;
                const uint32_t blk    = rem % kVBlks;
                const uint32_t kt_grp = rem / kVBlks;
                const uint32_t kt     = (kt_grp << 2u) | kt_sub;
                uint4 ua = make_uint4(0u, 0u, 0u, 0u), ub = make_uint4(0u, 0u, 0u, 0u);
                float bsc = 0.0f;
                float bzc = 0.0f;
                if (kt < tile_n) {
                    unpack_blk_i8.template operator()<DT_V>(V, h_words_v, t0 + kt, blk, ua, ub, bsc);
                    if constexpr (kIsInt4_1P) {
                        const uint32_t vb_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words_v;
                        const float g = __uint_as_float(V[vb_w]);
                        const uint32_t zb = (V[vb_w + 1u + kScW16 + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu;
                        bzc = g * 7.0f * kv_fp8_e4m3_signed_to_f32(zb);
                    } else if constexpr (kIsInt56) {
                        const uint32_t vb_w = ((t0 + kt) * n_kv_heads + kv_h) * h_words_v;
                        const uint32_t hdr = V[vb_w];
                        const float gz_step = kv_f16_to_f32(static_cast<uint16_t>(hdr >> 16u)) * (1.0f / 127.0f);
                        const int8_t zi = static_cast<int8_t>((V[vb_w + 1u + kScW16 + (blk >> 2u)] >> ((blk & 3u) * 8u)) & 0xFFu);
                        bzc = gz_step * static_cast<float>(zi) + 0.5f * bsc;
                    }
                }
                s_kvblk[blk][kt] = bsc;
                if constexpr (kHasVz) s_vz[blk][kt] = bzc;
                if constexpr (kVBlk32) {
                    store_vt16_words((blk << 5u) +  0u, kt_grp, kt_sub, ua);
                    store_vt16_words((blk << 5u) + 16u, kt_grp, kt_sub, ub);
                } else {
                    store_vt16_words(blk << 4u, kt_grp, kt_sub, ua);
                }
            }
            __syncthreads();
        };
        load_v_tile_rdna.template operator()<kVDt>();

        float a_vec[8];
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) a_vec[e] = s_alpha[q_warp_base + 2u * e + half_w];
        #pragma unroll
        for (uint32_t nt = 0u; nt < kOTiles; ++nt) {
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) o_acc[nt][e] *= a_vec[e];
        }

        // 5. Native RDNA3 INT8 WMMA (u8 * s8 -> i32): O += P_u8 @ V_i8
        const uint32_t p_row  = q_warp_base + r16;
        const uint32_t k_half = half_w * 16u;
        const float4 pl0 = *reinterpret_cast<const float4*>(&s_P[p_row][k_half +  0u]);
        const float4 pl1 = *reinterpret_cast<const float4*>(&s_P[p_row][k_half +  4u]);
        const float4 pl2 = *reinterpret_cast<const float4*>(&s_P[p_row][k_half +  8u]);
        const float4 pl3 = *reinterpret_cast<const float4*>(&s_P[p_row][k_half + 12u]);
        const float p_loc[16] = {
            pl0.x, pl0.y, pl0.z, pl0.w, pl1.x, pl1.y, pl1.z, pl1.w,
            pl2.x, pl2.y, pl2.z, pl2.w, pl3.x, pl3.y, pl3.z, pl3.w
        };
        auto pack_p32_for_blk = [&](uint32_t blk, v4i& mp0, v4i& mp1, float& sc_row) {
            const float4 vs0 = *reinterpret_cast<const float4*>(&s_kvblk[blk][k_half +  0u]);
            const float4 vs1 = *reinterpret_cast<const float4*>(&s_kvblk[blk][k_half +  4u]);
            const float4 vs2 = *reinterpret_cast<const float4*>(&s_kvblk[blk][k_half +  8u]);
            const float4 vs3 = *reinterpret_cast<const float4*>(&s_kvblk[blk][k_half + 12u]);
            float pv[16];
            pv[ 0] = p_loc[ 0] * vs0.x; pv[ 1] = p_loc[ 1] * vs0.y; pv[ 2] = p_loc[ 2] * vs0.z; pv[ 3] = p_loc[ 3] * vs0.w;
            pv[ 4] = p_loc[ 4] * vs1.x; pv[ 5] = p_loc[ 5] * vs1.y; pv[ 6] = p_loc[ 6] * vs1.z; pv[ 7] = p_loc[ 7] * vs1.w;
            pv[ 8] = p_loc[ 8] * vs2.x; pv[ 9] = p_loc[ 9] * vs2.y; pv[10] = p_loc[10] * vs2.z; pv[11] = p_loc[11] * vs2.w;
            pv[12] = p_loc[12] * vs3.x; pv[13] = p_loc[13] * vs3.y; pv[14] = p_loc[14] * vs3.z; pv[15] = p_loc[15] * vs3.w;
            float pm = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; ++k) pm = fmaxf(pm, pv[k]);
            pm = fmaxf(pm, __shfl_xor(pm, 16, 32));
            const float inv = (pm > 0.0f) ? (255.0f / pm) : 0.0f;
            sc_row = pm * (1.0f / 255.0f);
            v4i mp_mine;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t u = 0u;
                u = __builtin_amdgcn_cvt_pk_u8_f32(pv[w * 4u + 0u] * inv, 0u, u);
                u = __builtin_amdgcn_cvt_pk_u8_f32(pv[w * 4u + 1u] * inv, 1u, u);
                u = __builtin_amdgcn_cvt_pk_u8_f32(pv[w * 4u + 2u] * inv, 2u, u);
                u = __builtin_amdgcn_cvt_pk_u8_f32(pv[w * 4u + 3u] * inv, 3u, u);
                mp_mine[w] = static_cast<int32_t>(u);
            }
            v4i mp_other;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                mp_other[w] = __shfl_xor(mp_mine[w], 16, 32);
            }
            mp0 = (half_w == 0u) ? mp_mine  : mp_other;
            mp1 = (half_w == 0u) ? mp_other : mp_mine;
        };
        if constexpr (kVBlk32) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOTiles; nt += 2u) {
                const uint32_t b16_0 = nt_base + nt;
                const uint32_t blk   = b16_0 >> 1u;
                v4i mp0, mp1; float sc_row;
                pack_p32_for_blk(blk, mp0, mp1, sc_row);
                const uint32_t d_row0 = (b16_0 << 4u) + r16;
                const uint32_t d_row1 = ((b16_0 + 1u) << 4u) + r16;
                const v4i mv0a = (kVtStr == 32u) ? ld_v4i(&s_kv.vt[d_row0][0])  : ld_v4i_4b(&s_kv.vt[d_row0][0]);
                const v4i mv0b = (kVtStr == 32u) ? ld_v4i(&s_kv.vt[d_row0][16]) : ld_v4i_4b(&s_kv.vt[d_row0][16]);
                const v4i mv1a = (kVtStr == 32u) ? ld_v4i(&s_kv.vt[d_row1][0])  : ld_v4i_4b(&s_kv.vt[d_row1][0]);
                const v4i mv1b = (kVtStr == 32u) ? ld_v4i(&s_kv.vt[d_row1][16]) : ld_v4i_4b(&s_kv.vt[d_row1][16]);
                v8i oi0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, mp0, true, mv0a, zero8, false);
                oi0     = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, mp1, true, mv0b, oi0,   false);
                v8i oi1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, mp0, true, mv1a, zero8, false);
                oi1     = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, mp1, true, mv1b, oi1,   false);
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const float rsc = __shfl(sc_row, static_cast<int>(2u * e + half_w), 32);
                    o_acc[nt + 0u][e] = fmaf(static_cast<float>(oi0[e]), rsc, o_acc[nt + 0u][e]);
                    o_acc[nt + 1u][e] = fmaf(static_cast<float>(oi1[e]), rsc, o_acc[nt + 1u][e]);
                }
            }
        } else {
            auto run_pv_blk16 = [&]() {
                #pragma unroll
                for (uint32_t nt = 0u; nt < kOTiles; ++nt) {
                    const uint32_t b16 = nt_base + nt;
                    v4i mp0, mp1; float sc_row;
                    pack_p32_for_blk(b16, mp0, mp1, sc_row);
                    const uint32_t d_row = (b16 << 4u) + r16;
                    const v4i mva = (kVtStr == 32u) ? ld_v4i(&s_kv.vt[d_row][0])  : ld_v4i_4b(&s_kv.vt[d_row][0]);
                    const v4i mvb = (kVtStr == 32u) ? ld_v4i(&s_kv.vt[d_row][16]) : ld_v4i_4b(&s_kv.vt[d_row][16]);
                    v8i oi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, mp0, true, mva, zero8, false);
                    oi     = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, mp1, true, mvb, oi,    false);
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const float rsc = __shfl(sc_row, static_cast<int>(2u * e + half_w), 32);
                        o_acc[nt][e] = fmaf(static_cast<float>(oi[e]), rsc, o_acc[nt][e]);
                    }
                    if constexpr (kHasVz) {
                        const float4 vz0 = *reinterpret_cast<const float4*>(&s_vz[b16][k_half +  0u]);
                        const float4 vz1 = *reinterpret_cast<const float4*>(&s_vz[b16][k_half +  4u]);
                        const float4 vz2 = *reinterpret_cast<const float4*>(&s_vz[b16][k_half +  8u]);
                        const float4 vz3 = *reinterpret_cast<const float4*>(&s_vz[b16][k_half + 12u]);
                        float z_row = p_loc[ 0]*vz0.x + p_loc[ 1]*vz0.y + p_loc[ 2]*vz0.z + p_loc[ 3]*vz0.w
                                    + p_loc[ 4]*vz1.x + p_loc[ 5]*vz1.y + p_loc[ 6]*vz1.z + p_loc[ 7]*vz1.w
                                    + p_loc[ 8]*vz2.x + p_loc[ 9]*vz2.y + p_loc[10]*vz2.z + p_loc[11]*vz2.w
                                    + p_loc[12]*vz3.x + p_loc[13]*vz3.y + p_loc[14]*vz3.z + p_loc[15]*vz3.w;
                        z_row += __shfl_xor(z_row, 16, 32);
                        #pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) {
                            const float rz = __shfl(z_row, static_cast<int>(2u * e + half_w), 32);
                            o_acc[nt][e] += rz;
                        }
                    }
                }
            };
            run_pv_blk16();
            if constexpr (kIsInt4_J2P) {
                __syncthreads();
                load_v_tile_rdna.template operator()<14u>();
                run_pv_blk16();
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t r  = q_warp_base + 2u * e + half_w;
        const uint32_t tq = q0 + (r >> g_shift);
        const uint32_t hr = h_base + (r & g_mask);
        if (tq < seq_q) {
            const float l_v = s_l[r];
            const float inv_l = (l_v > 0.0f) ? (1.0f / l_v) : 0.0f;
            float* o_dst = O + (static_cast<std::size_t>(tq) * n_heads + hr) * HD;
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOTiles; ++nt) {
                o_dst[((nt_base + nt) << 4u) + r16] = o_acc[nt][e] * inv_l;
            }
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)seq_q; (void)seq_kv; (void)n_heads;
    (void)n_kv_heads; (void)pos_offset; (void)scale; (void)causal; (void)sliding_window; (void)logit_softcap; (void)g_pack;
#endif
}

template <uint32_t HD, uint32_t KV_DT>
__global__ void __launch_bounds__(128)
k_attention_prefill_wmma_fp8_rdna4(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                                   const uint32_t* __restrict__ V, float* __restrict__ O,
                                   uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                                   uint32_t n_kv_heads, uint32_t pos_offset,
                                   float scale, uint32_t causal, uint32_t sliding_window,
                                   float logit_softcap) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1202__) || defined(__gfx1250__))
    using v2i = int32_t __attribute__((ext_vector_type(2)));
    using v8f = float   __attribute__((ext_vector_type(8)));

    constexpr uint32_t kBr     = (HD <= 256u) ? 64u : 32u;
    constexpr uint32_t kQTiles = HD >> 4u;
    constexpr uint32_t kScW16  = (((HD + 15u) >> 4u) + 3u) >> 2u;
    constexpr uint32_t kScW32  = (((HD + 31u) >> 5u) + 3u) >> 2u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t r16    = lane & 15u;
    const uint32_t half_w = lane >> 4u;

    const uint32_t q0 = blockIdx.x * kBr;
    const uint32_t h  = blockIdx.y;
    if (q0 >= seq_q || h >= n_heads) return;

    const uint32_t kv_h    = h / (n_heads / n_kv_heads);
    const uint32_t h_words = kv_head_words_dev(KV_DT, HD);

    __shared__ alignas(16) uint8_t s_Q[kBr][HD];
    __shared__ alignas(16) union {
        uint8_t k[32][HD];
        float   S[kBr][32];
        uint8_t vt[HD][32];
    } s_kv;
    __shared__ alignas(16) float s_P[kBr][32];
    __shared__ float s_kvblk[32][kQTiles];
    __shared__ float s_qsc[kBr];
    __shared__ float s_m[kBr];
    __shared__ float s_l[kBr];
    __shared__ float s_alpha[kBr];

    // 1. Direct Q -> FP8 E4M3 (zero FP16!)
    for (uint32_t r = warp; r < kBr; r += 4u) {
        const uint32_t tq = q0 + r;
        if (tq < seq_q) {
            const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
            float am = 0.0f;
            for (uint32_t d = lane; d < HD; d += 32u) am = fmaxf(am, fabsf(qp[d]));
            am = fmaxf(am, __shfl_xor(am, 16, 32));
            am = fmaxf(am, __shfl_xor(am, 8, 32));
            am = fmaxf(am, __shfl_xor(am, 4, 32));
            am = fmaxf(am, __shfl_xor(am, 2, 32));
            am = fmaxf(am, __shfl_xor(am, 1, 32));
            const float qsc = (am > 0.0f) ? (am / 448.0f) : 0.0f;
            const float inv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
            if (lane == 0u) s_qsc[r] = qsc;
            constexpr uint32_t kWordsQ = HD >> 2u;
            for (uint32_t w = lane; w < kWordsQ; w += 32u) {
                const float4 fv = *reinterpret_cast<const float4*>(qp + (w << 2u));
                *reinterpret_cast<uint32_t*>(&s_Q[r][w << 2u]) =
                      kv_f32_to_fp8_e4m3_signed(fv.x * inv)
                    | (kv_f32_to_fp8_e4m3_signed(fv.y * inv) << 8u)
                    | (kv_f32_to_fp8_e4m3_signed(fv.z * inv) << 16u)
                    | (kv_f32_to_fp8_e4m3_signed(fv.w * inv) << 24u);
            }
        } else {
            if (lane == 0u) s_qsc[r] = 0.0f;
            constexpr uint32_t kWordsQ = HD >> 2u;
            for (uint32_t w = lane; w < kWordsQ; w += 32u) *reinterpret_cast<uint32_t*>(&s_Q[r][w << 2u]) = 0u;
        }
    }
    if (tid < kBr) { s_m[tid] = -3.402823466e+38f; s_l[tid] = 0.0f; }
    __syncthreads();

    auto ld_v2i = [&](const uint8_t* p) -> v2i {
        union { uint2 u; v2i v; } c;
        c.u = *reinterpret_cast<const uint2*>(p + half_w * 8u);
        return c.v;
    };

    auto unpack_blk16_fp8 = [&](const uint32_t* Src, uint32_t tok_idx, uint32_t b16, uint4& out_u4, float& out_sc) {
        const uint32_t kv_base_w = (tok_idx * n_kv_heads + kv_h) * h_words;
        if constexpr (KV_DT == 5u) {
            const float hsc = __uint_as_float(Src[kv_base_w]);
            const uint32_t fp8 = (Src[kv_base_w + 1u + (b16 >> 2u)] >> ((b16 & 3u) * 8u)) & 0xFFu;
            out_sc = hsc * kv_fp8_e4m3_pos_to_f32(fp8);
            const uint2 pk2 = *reinterpret_cast<const uint2*>(Src + kv_base_w + 1u + kScW16 + (b16 << 1u));
            kv_e2m1x8_to_fp8x8(pk2.x, out_u4.x, out_u4.y);
            kv_e2m1x8_to_fp8x8(pk2.y, out_u4.z, out_u4.w);
        } else if constexpr (KV_DT == 8u) {
            const uint32_t b32 = b16 >> 1u;
            const uint32_t ue = (Src[kv_base_w + (b32 >> 2u)] >> ((b32 & 3u) * 8u)) & 0xFFu;
            out_sc = kv_ue8m0_to_f32(ue);
            const uint2 pk2 = *reinterpret_cast<const uint2*>(Src + kv_base_w + kScW32 + (b16 << 1u));
            kv_e2m1x8_to_fp8x8(pk2.x, out_u4.x, out_u4.y);
            kv_e2m1x8_to_fp8x8(pk2.y, out_u4.z, out_u4.w);
        } else if constexpr (KV_DT == 6u) {
            out_sc = __uint_as_float(Src[kv_base_w]);
            out_u4 = *reinterpret_cast<const uint4*>(Src + kv_base_w + 1u + (b16 << 2u));
        } else { // KV_DT == 7u (MXFP8)
            const uint32_t b32 = b16 >> 1u;
            const uint32_t ue = (Src[kv_base_w + (b32 >> 2u)] >> ((b32 & 3u) * 8u)) & 0xFFu;
            out_sc = kv_ue8m0_to_f32(ue);
            out_u4 = *reinterpret_cast<const uint4*>(Src + kv_base_w + kScW32 + (b16 << 2u));
        }
    };

    const uint32_t q_last    = min(seq_q - 1u, q0 + kBr - 1u);
    const uint32_t wg_max_kv = causal ? min(seq_kv, pos_offset + q_last + 1u) : seq_kv;
    const uint32_t q0_max    = causal ? min(seq_kv, pos_offset + q0 + 1u) : seq_kv;
    const uint32_t wg_min_kv = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

    constexpr float kLog2E = 1.4426950408889634f;
    const bool use_softcap = (logit_softcap > 0.0f);
    const float scale_l2 = use_softcap ? scale : (scale * kLog2E);

    constexpr uint32_t kOTiles = (HD <= 256u) ? kQTiles : 16u;
    const uint32_t warp_m = (HD <= 256u) ? warp : (warp >> 1u);
    const uint32_t warp_n = (HD <= 256u) ? 0u   : (warp & 1u);
    const uint32_t q_warp_base = warp_m * 16u;
    const uint32_t nt_base     = (HD <= 256u) ? 0u : (warp_n * 16u);

    v8f o_acc[kOTiles];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kOTiles; ++nt) o_acc[nt] = {0,0,0,0,0,0,0,0};
    const v8f z8f = {0,0,0,0,0,0,0,0};

    for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 32u) {
        const uint32_t tile_n = min(32u, wg_max_kv - t0);
        const uint32_t total_b = 32u * kQTiles;
        for (uint32_t idx = tid; idx < total_b; idx += 128u) {
            const uint32_t kt = idx / kQTiles, b16 = idx % kQTiles;
            if (kt < tile_n) {
                uint4 u4; float bsc;
                unpack_blk16_fp8(K, t0 + kt, b16, u4, bsc);
                *reinterpret_cast<uint4*>(&s_kv.k[kt][b16 << 4u]) = u4;
                s_kvblk[kt][b16] = bsc;
            } else {
                *reinterpret_cast<uint4*>(&s_kv.k[kt][b16 << 4u]) = make_uint4(0u, 0u, 0u, 0u);
                s_kvblk[kt][b16] = 0.0f;
            }
        }
        __syncthreads();

        if constexpr (HD <= 256u) {
            v8f s0 = z8f, s1 = z8f;
            const uint32_t q_row = q_warp_base + r16;
            #pragma unroll
            for (uint32_t qt = 0u; qt < kQTiles; ++qt) {
                const v2i mq  = ld_v2i(&s_Q[q_row][qt << 4u]);
                const v2i mk0 = ld_v2i(&s_kv.k[r16][qt << 4u]);
                const v2i mk1 = ld_v2i(&s_kv.k[16u + r16][qt << 4u]);
                if constexpr (KV_DT == 6u) {
                    s0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(mq, mk0, s0);
                    s1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(mq, mk1, s1);
                } else {
                    const v8f c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(mq, mk0, z8f);
                    const v8f c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(mq, mk1, z8f);
                    const float ks0 = s_kvblk[r16][qt], ks1 = s_kvblk[16u + r16][qt];
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        s0[e] = fmaf(c0[e], ks0, s0[e]);
                        s1[e] = fmaf(c1[e], ks1, s1[e]);
                    }
                }
            }
            if constexpr (KV_DT == 6u) {
                const float ks0 = s_kvblk[r16][0], ks1 = s_kvblk[16u + r16][0];
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) { s0[e] *= ks0; s1[e] *= ks1; }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t sr = q_warp_base + half_w * 8u + e;
                const float qsc = s_qsc[sr];
                s_kv.S[sr][r16]       = s0[e] * qsc;
                s_kv.S[sr][16u + r16] = s1[e] * qsc;
            }
            __threadfence_block();
        } else {
            v8f s_half = z8f;
            const uint32_t q_row = q_warp_base + r16;
            const uint32_t k_off = warp_n * 16u;
            #pragma unroll
            for (uint32_t qt = 0u; qt < kQTiles; ++qt) {
                const v2i mq = ld_v2i(&s_Q[q_row][qt << 4u]);
                const v2i mk = ld_v2i(&s_kv.k[k_off + r16][qt << 4u]);
                const v8f c  = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(mq, mk, z8f);
                const float ks = s_kvblk[k_off + r16][qt];
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) s_half[e] = fmaf(c[e], ks, s_half[e]);
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t sr = q_warp_base + half_w * 8u + e;
                s_kv.S[sr][k_off + r16] = s_half[e] * s_qsc[sr];
            }
            __syncthreads();
        }

        constexpr uint32_t kRowsPerWarp = kBr >> 2u;
        const uint32_t sm_r0 = warp * kRowsPerWarp;
        #pragma unroll
        for (uint32_t i = 0u; i < kRowsPerWarp; ++i) {
            const uint32_t r  = sm_r0 + i;
            const uint32_t tq = q0 + r;
            const uint32_t tk = t0 + lane;
            const uint32_t my_max = causal ? min(seq_kv, pos_offset + tq + 1u) : seq_kv;
            const uint32_t my_min = (sliding_window > 0u && my_max > sliding_window) ? (my_max - sliding_window) : 0u;
            const bool active = (tq < seq_q) && (lane < tile_n) && (tk >= my_min) && (tk < my_max);
            float score = -3.402823466e+38f;
            if (active) {
                score = s_kv.S[r][lane] * scale_l2;
                if (use_softcap) score = logit_softcap * tanhf(score / logit_softcap);
            }
            float rmax = score;
            rmax = fmaxf(rmax, __shfl_xor(rmax, 16, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));
            const float m_old = s_m[r];
            float p_val = 0.0f;
            if (rmax > -1.0e30f) {
                const float m_new = fmaxf(m_old, rmax);
                const float a_sc  = (m_old > -1.0e30f) ? (use_softcap ? expf(m_old - m_new) : exp2f(m_old - m_new)) : 0.0f;
                p_val = active ? (use_softcap ? expf(score - m_new) : exp2f(score - m_new)) : 0.0f;
                float rsum = p_val;
                rsum += __shfl_xor(rsum, 16, 32);
                rsum += __shfl_xor(rsum, 8, 32);
                rsum += __shfl_xor(rsum, 4, 32);
                rsum += __shfl_xor(rsum, 2, 32);
                rsum += __shfl_xor(rsum, 1, 32);
                if (lane == 0u) { s_m[r] = m_new; s_l[r] = s_l[r] * a_sc + rsum; s_alpha[r] = a_sc; }
            } else {
                if (lane == 0u) s_alpha[r] = 1.0f;
            }
            s_P[r][lane] = p_val;
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < total_b; idx += 128u) {
            const uint32_t kt = idx / kQTiles, b16 = idx % kQTiles, d0 = b16 << 4u;
            if (kt < tile_n) {
                uint4 u4; float bsc;
                unpack_blk16_fp8(V, t0 + kt, b16, u4, bsc);
                s_kvblk[kt][b16] = bsc;
                const uint32_t ws[4] = {u4.x, u4.y, u4.z, u4.w};
                #pragma unroll
                for (uint32_t w = 0u; w < 4u; ++w) {
                    s_kv.vt[d0 + w * 4u + 0u][kt] = static_cast<uint8_t>(ws[w] & 0xFFu);
                    s_kv.vt[d0 + w * 4u + 1u][kt] = static_cast<uint8_t>((ws[w] >> 8u) & 0xFFu);
                    s_kv.vt[d0 + w * 4u + 2u][kt] = static_cast<uint8_t>((ws[w] >> 16u) & 0xFFu);
                    s_kv.vt[d0 + w * 4u + 3u][kt] = static_cast<uint8_t>((ws[w] >> 24u) & 0xFFu);
                }
            } else {
                s_kvblk[kt][b16] = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) s_kv.vt[d0 + j][kt] = 0u;
            }
        }
        __syncthreads();

        float a_vec[8];
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) a_vec[e] = s_alpha[q_warp_base + half_w * 8u + e];
        #pragma unroll
        for (uint32_t nt = 0u; nt < kOTiles; ++nt) {
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) o_acc[nt][e] *= a_vec[e];
        }

        const uint32_t p_row = q_warp_base + r16;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kOTiles; ++nt) {
            const uint32_t b16 = nt_base + nt;
            float p0[8], p1[8];
            float pm0 = 0.0f, pm1 = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t kk0 = half_w * 8u + k;
                const uint32_t kk1 = 16u + kk0;
                p0[k] = s_P[p_row][kk0] * s_kvblk[kk0][b16]; pm0 = fmaxf(pm0, p0[k]);
                p1[k] = s_P[p_row][kk1] * s_kvblk[kk1][b16]; pm1 = fmaxf(pm1, p1[k]);
            }
            pm0 = fmaxf(pm0, __shfl_xor(pm0, 16, 32));
            pm1 = fmaxf(pm1, __shfl_xor(pm1, 16, 32));
            const float inv0 = (pm0 > 0.0f) ? (448.0f / pm0) : 0.0f;
            const float inv1 = (pm1 > 0.0f) ? (448.0f / pm1) : 0.0f;
            const float sc0  = pm0 * (1.0f / 448.0f);
            const float sc1  = pm1 * (1.0f / 448.0f);
            v2i mp0, mp1;
            #pragma unroll
            for (uint32_t w = 0u; w < 2u; ++w) {
                uint32_t u0 = 0u, u1 = 0u;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    u0 |= kv_f32_to_fp8_e4m3_pos(p0[w * 4u + j] * inv0) << (j * 8u);
                    u1 |= kv_f32_to_fp8_e4m3_pos(p1[w * 4u + j] * inv1) << (j * 8u);
                }
                mp0[w] = static_cast<int32_t>(u0);
                mp1[w] = static_cast<int32_t>(u1);
            }
            const uint32_t d_row = (b16 << 4u) + r16;
            const v2i mv0 = ld_v2i(&s_kv.vt[d_row][0]);
            const v2i mv1 = ld_v2i(&s_kv.vt[d_row][16]);
            const v8f d0f = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(mp0, mv0, z8f);
            const v8f d1f = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(mp1, mv1, z8f);
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const int src_lane = static_cast<int>(half_w * 8u + e);
                const float rsc0 = __shfl(sc0, src_lane, 32);
                const float rsc1 = __shfl(sc1, src_lane, 32);
                o_acc[nt][e] = fmaf(d0f[e], rsc0, fmaf(d1f[e], rsc1, o_acc[nt][e]));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t r  = q_warp_base + half_w * 8u + e;
        const uint32_t tq = q0 + r;
        if (tq < seq_q) {
            const float l_v = s_l[r];
            const float inv_l = (l_v > 0.0f) ? (1.0f / l_v) : 0.0f;
            float* o_dst = O + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOTiles; ++nt) {
                o_dst[((nt_base + nt) << 4u) + r16] = o_acc[nt][e] * inv_l;
            }
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)seq_q; (void)seq_kv; (void)n_heads;
    (void)n_kv_heads; (void)pos_offset; (void)scale; (void)causal; (void)sliding_window; (void)logit_softcap;
#endif
}

template <uint32_t HD, uint32_t KV_DT>
__global__ void __launch_bounds__(256)
k_attention_prefill_mfma_fp8_cdna(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                                  const uint32_t* __restrict__ V, float* __restrict__ O,
                                  uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                                  uint32_t n_kv_heads, uint32_t pos_offset,
                                  float scale, uint32_t causal, uint32_t sliding_window,
                                  float logit_softcap) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx942__) || defined(__gfx950__))
    using v4f = float   __attribute__((ext_vector_type(4)));
    using v8i = int32_t __attribute__((ext_vector_type(8)));

    constexpr uint32_t kBr     = 64u;
    constexpr uint32_t kQTiles = HD >> 4u;
    constexpr uint32_t kK32    = HD >> 5u;
    constexpr uint32_t kScW16  = (((HD + 15u) >> 4u) + 3u) >> 2u;
    constexpr uint32_t kScW32  = (((HD + 31u) >> 5u) + 3u) >> 2u;

    const uint32_t tid   = threadIdx.x;
    const uint32_t wave  = tid >> 6u;   // 0..3 (wave64)
    const uint32_t lane  = tid & 63u;
    const uint32_t r16   = lane & 15u;
    const uint32_t grp4  = lane >> 4u;  // 0..3

    const uint32_t q0 = blockIdx.x * kBr;
    const uint32_t h  = blockIdx.y;
    if (q0 >= seq_q || h >= n_heads) return;

    const uint32_t kv_h    = h / (n_heads / n_kv_heads);
    const uint32_t h_words = kv_head_words_dev(KV_DT, HD);

    __shared__ alignas(16) uint8_t s_Q[kBr][HD];
    __shared__ alignas(16) union {
        uint8_t k[32][HD];
        float   S[kBr][32];
        uint8_t vt[HD][32];
    } s_kv;
    __shared__ alignas(16) float s_P[kBr][32];
    __shared__ float s_kvblk[32][kK32];
    __shared__ float s_qsc[kBr];
    __shared__ float s_m[kBr];
    __shared__ float s_l[kBr];
    __shared__ float s_alpha[kBr];

    for (uint32_t r = wave; r < kBr; r += 4u) {
        const uint32_t tq = q0 + r;
        if (tq < seq_q) {
            const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
            float am = 0.0f;
            for (uint32_t d = lane; d < HD; d += 64u) am = fmaxf(am, fabsf(qp[d]));
            am = fmaxf(am, __shfl_xor(am, 32, 64));
            am = fmaxf(am, __shfl_xor(am, 16, 64));
            am = fmaxf(am, __shfl_xor(am, 8, 64));
            am = fmaxf(am, __shfl_xor(am, 4, 64));
            am = fmaxf(am, __shfl_xor(am, 2, 64));
            am = fmaxf(am, __shfl_xor(am, 1, 64));
            const float qsc = (am > 0.0f) ? (am / 448.0f) : 0.0f;
            const float inv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
            if (lane == 0u) s_qsc[r] = qsc;
            for (uint32_t d = lane; d < HD; d += 64u) s_Q[r][d] = static_cast<uint8_t>(kv_f32_to_fp8_e4m3_signed(qp[d] * inv));
        } else {
            if (lane == 0u) s_qsc[r] = 0.0f;
            for (uint32_t d = lane; d < HD; d += 64u) s_Q[r][d] = 0u;
        }
    }
    if (tid < kBr) { s_m[tid] = -3.402823466e+38f; s_l[tid] = 0.0f; }
    __syncthreads();

    auto unpack_blk32_fp8 = [&](const uint32_t* Src, uint32_t tok_idx, uint32_t b32, uint8_t* dst32, float& out_sc) {
        const uint32_t kv_base_w = (tok_idx * n_kv_heads + kv_h) * h_words;
        if constexpr (KV_DT == 7u) {
            const uint32_t ue = (Src[kv_base_w + (b32 >> 2u)] >> ((b32 & 3u) * 8u)) & 0xFFu;
            out_sc = kv_ue8m0_to_f32(ue);
            const uint32_t* sp = Src + kv_base_w + kScW32 + (b32 << 3u);
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) *reinterpret_cast<uint32_t*>(dst32 + (w << 2u)) = sp[w];
        } else if constexpr (KV_DT == 6u) {
            out_sc = __uint_as_float(Src[kv_base_w]);
            const uint32_t* sp = Src + kv_base_w + 1u + (b32 << 3u);
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) *reinterpret_cast<uint32_t*>(dst32 + (w << 2u)) = sp[w];
        } else if constexpr (KV_DT == 8u) {
            const uint32_t ue = (Src[kv_base_w + (b32 >> 2u)] >> ((b32 & 3u) * 8u)) & 0xFFu;
            out_sc = kv_ue8m0_to_f32(ue);
            const uint32_t* sp = Src + kv_base_w + kScW32 + (b32 << 2u);
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t lo4, hi4;
                kv_e2m1x8_to_fp8x8(sp[w], lo4, hi4);
                *reinterpret_cast<uint32_t*>(dst32 + (w << 3u))      = lo4;
                *reinterpret_cast<uint32_t*>(dst32 + (w << 3u) + 4u) = hi4;
            }
        } else { // KV_DT == 5u (NVFP4): combine 2x16-dim blocks into common scale (max of the 2 FP8 scales -> exact!)
            const float hsc = __uint_as_float(Src[kv_base_w]);
            const uint32_t b16 = b32 << 1u;
            const uint32_t f0 = (Src[kv_base_w + 1u + (b16 >> 2u)] >> ((b16 & 3u) * 8u)) & 0xFFu;
            const uint32_t f1 = (Src[kv_base_w + 1u + ((b16 + 1u) >> 2u)] >> (((b16 + 1u) & 3u) * 8u)) & 0xFFu;
            const float s0 = kv_fp8_e4m3_pos_to_f32(f0), s1 = kv_fp8_e4m3_pos_to_f32(f1);
            const float sm = fmaxf(s0, s1);
            out_sc = hsc * sm;
            const uint32_t* sp = Src + kv_base_w + 1u + kScW16 + (b32 << 2u);
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t lo4, hi4;
                kv_e2m1x8_to_fp8x8(sp[w], lo4, hi4);
                const float r_sc = (w < 2u) ? ((sm > 0.0f) ? (s0 / sm) : 0.0f) : ((sm > 0.0f) ? (s1 / sm) : 0.0f);
                if (r_sc == 1.0f) {
                    *reinterpret_cast<uint32_t*>(dst32 + (w << 3u))      = lo4;
                    *reinterpret_cast<uint32_t*>(dst32 + (w << 3u) + 4u) = hi4;
                } else {
                    const uint32_t ws[2] = {lo4, hi4};
                    #pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        uint32_t pk_o = 0u;
                        #pragma unroll
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            const float fv = kv_fp8_e4m3_signed_to_f32((ws[j] >> (c * 8u)) & 0xFFu) * r_sc;
                            pk_o |= kv_f32_to_fp8_e4m3_signed(fv) << (c * 8u);
                        }
                        *reinterpret_cast<uint32_t*>(dst32 + (w << 3u) + j * 4u) = pk_o;
                    }
                }
            }
        }
    };

    const uint32_t q_last    = min(seq_q - 1u, q0 + kBr - 1u);
    const uint32_t wg_max_kv = causal ? min(seq_kv, pos_offset + q_last + 1u) : seq_kv;
    const uint32_t q0_max    = causal ? min(seq_kv, pos_offset + q0 + 1u) : seq_kv;
    const uint32_t wg_min_kv = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;

    constexpr float kLog2E = 1.4426950408889634f;
    const bool use_softcap = (logit_softcap > 0.0f);
    const float scale_l2 = use_softcap ? scale : (scale * kLog2E);

    const uint32_t q_warp_base = wave * 16u;
    v4f o_acc[kQTiles];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kQTiles; ++nt) o_acc[nt] = {0,0,0,0};
    const v4f z4f = {0,0,0,0};

    auto mfma_fp8_32 = [](long a, long b, v4f c) -> v4f {
#if defined(__gfx950__)
        v8i va = {static_cast<int32_t>(a & 0xFFFFFFFFll), static_cast<int32_t>(a >> 32), 0, 0, 0, 0, 0, 0};
        v8i vb = {static_cast<int32_t>(b & 0xFFFFFFFFll), static_cast<int32_t>(b >> 32), 0, 0, 0, 0, 0, 0};
        return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(va, vb, c, 0, 0, 0, 127, 0, 127);
#else
        return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c, 0, 0, 0);
#endif
    };

    for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 32u) {
        const uint32_t tile_n = min(32u, wg_max_kv - t0);
        const uint32_t total_b = 32u * kK32;
        for (uint32_t idx = tid; idx < total_b; idx += 256u) {
            const uint32_t kt = idx / kK32, b32 = idx % kK32;
            if (kt < tile_n) {
                unpack_blk32_fp8(K, t0 + kt, b32, &s_kv.k[kt][b32 << 5u], s_kvblk[kt][b32]);
            } else {
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) *reinterpret_cast<uint32_t*>(&s_kv.k[kt][(b32 << 5u) + (w << 2u)]) = 0u;
                s_kvblk[kt][b32] = 0.0f;
            }
        }
        __syncthreads();

        v4f s0 = z4f, s1 = z4f;
        const uint32_t q_row = q_warp_base + r16;
        #pragma unroll
        for (uint32_t b32 = 0u; b32 < kK32; ++b32) {
            const long mq  = *reinterpret_cast<const long*>(&s_Q[q_row][(b32 << 5u) + grp4 * 8u]);
            const long mk0 = *reinterpret_cast<const long*>(&s_kv.k[r16][(b32 << 5u) + grp4 * 8u]);
            const long mk1 = *reinterpret_cast<const long*>(&s_kv.k[16u + r16][(b32 << 5u) + grp4 * 8u]);
            const v4f c0 = mfma_fp8_32(mq, mk0, z4f);
            const v4f c1 = mfma_fp8_32(mq, mk1, z4f);
            const float ks0 = s_kvblk[r16][b32], ks1 = s_kvblk[16u + r16][b32];
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                s0[e] = fmaf(c0[e], ks0, s0[e]);
                s1[e] = fmaf(c1[e], ks1, s1[e]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t sr = q_warp_base + grp4 * 4u + e;
            const float qsc = s_qsc[sr];
            s_kv.S[sr][r16]       = s0[e] * qsc;
            s_kv.S[sr][16u + r16] = s1[e] * qsc;
        }
        __syncthreads();

        // Wave64 softmax: 2 rows per wave step (lane 0..31 = row 2*i, lane 32..63 = row 2*i+1)
        const uint32_t col32 = lane & 31u;
        const uint32_t half64 = lane >> 5u;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t r  = q_warp_base + i * 2u + half64;
            const uint32_t tq = q0 + r;
            const uint32_t tk = t0 + col32;
            const uint32_t my_max = causal ? min(seq_kv, pos_offset + tq + 1u) : seq_kv;
            const uint32_t my_min = (sliding_window > 0u && my_max > sliding_window) ? (my_max - sliding_window) : 0u;
            const bool active = (tq < seq_q) && (col32 < tile_n) && (tk >= my_min) && (tk < my_max);
            float score = -3.402823466e+38f;
            if (active) {
                score = s_kv.S[r][col32] * scale_l2;
                if (use_softcap) score = logit_softcap * tanhf(score / logit_softcap);
            }
            float rmax = score;
            rmax = fmaxf(rmax, __shfl_xor(rmax, 16, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));
            const float m_old = s_m[r];
            float p_val = 0.0f;
            if (rmax > -1.0e30f) {
                const float m_new = fmaxf(m_old, rmax);
                const float a_sc  = (m_old > -1.0e30f) ? (use_softcap ? expf(m_old - m_new) : exp2f(m_old - m_new)) : 0.0f;
                p_val = active ? (use_softcap ? expf(score - m_new) : exp2f(score - m_new)) : 0.0f;
                float rsum = p_val;
                rsum += __shfl_xor(rsum, 16, 32);
                rsum += __shfl_xor(rsum, 8, 32);
                rsum += __shfl_xor(rsum, 4, 32);
                rsum += __shfl_xor(rsum, 2, 32);
                rsum += __shfl_xor(rsum, 1, 32);
                if (col32 == 0u) { s_m[r] = m_new; s_l[r] = s_l[r] * a_sc + rsum; s_alpha[r] = a_sc; }
            } else {
                if (col32 == 0u) s_alpha[r] = 1.0f;
            }
            s_P[r][col32] = p_val;
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < total_b; idx += 256u) {
            const uint32_t kt = idx / kK32, b32 = idx % kK32, d0 = b32 << 5u;
            if (kt < tile_n) {
                uint8_t tmp[32];
                unpack_blk32_fp8(V, t0 + kt, b32, tmp, s_kvblk[kt][b32]);
                #pragma unroll
                for (uint32_t j = 0u; j < 32u; ++j) s_kv.vt[d0 + j][kt] = tmp[j];
            } else {
                s_kvblk[kt][b32] = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 32u; ++j) s_kv.vt[d0 + j][kt] = 0u;
            }
        }
        __syncthreads();

        float a_vec[4];
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) a_vec[e] = s_alpha[q_warp_base + grp4 * 4u + e];
        #pragma unroll
        for (uint32_t nt = 0u; nt < kQTiles; ++nt) {
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) o_acc[nt][e] *= a_vec[e];
        }

        const uint32_t p_row = q_warp_base + r16;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kQTiles; ++nt) {
            const uint32_t b32 = nt >> 1u;
            float p_loc[8];
            float pm = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t kk = grp4 * 8u + k;
                p_loc[k] = s_P[p_row][kk] * s_kvblk[kk][b32];
                pm = fmaxf(pm, p_loc[k]);
            }
            pm = fmaxf(pm, __shfl_xor(pm, 16, 64));
            pm = fmaxf(pm, __shfl_xor(pm, 32, 64));
            const float inv = (pm > 0.0f) ? (448.0f / pm) : 0.0f;
            const float sc  = pm * (1.0f / 448.0f);
            uint32_t u0 = 0u, u1 = 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                u0 |= kv_f32_to_fp8_e4m3_pos(p_loc[j] * inv) << (j * 8u);
                u1 |= kv_f32_to_fp8_e4m3_pos(p_loc[4u + j] * inv) << (j * 8u);
            }
            const long mp = (static_cast<long>(u1) << 32) | static_cast<long>(u0);
            const long mv = *reinterpret_cast<const long*>(&s_kv.vt[(nt << 4u) + r16][grp4 * 8u]);
            const v4f df = mfma_fp8_32(mp, mv, z4f);
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const float rsc = __shfl(sc, static_cast<int>(grp4 * 4u + e), 64);
                o_acc[nt][e] = fmaf(df[e], rsc, o_acc[nt][e]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        const uint32_t r  = q_warp_base + grp4 * 4u + e;
        const uint32_t tq = q0 + r;
        if (tq < seq_q) {
            const float l_v = s_l[r];
            const float inv_l = (l_v > 0.0f) ? (1.0f / l_v) : 0.0f;
            float* o_dst = O + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
            #pragma unroll
            for (uint32_t nt = 0u; nt < kQTiles; ++nt) {
                o_dst[(nt << 4u) + r16] = o_acc[nt][e] * inv_l;
            }
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)seq_q; (void)seq_kv; (void)n_heads;
    (void)n_kv_heads; (void)pos_offset; (void)scale; (void)causal; (void)sliding_window; (void)logit_softcap;
#endif
}

// ============================================================================
// NVIDIA Ada (sm_89) / Hopper (sm_90) / Blackwell (sm_100a/sm_120a) Native FP8/FP4
// Tensor Core Prefill Attention (ZERO FP16/FP32 dequant of K or V!)
// ============================================================================
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void fa2_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Hardware sm_89+ single-instruction FP32x2 -> E4M3x2 conversion (lo in bits[7:0], hi in bits[15:8]).
__device__ __forceinline__ uint32_t fa2_f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t res;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(res) : "f"(lo), "f"(hi));
    return static_cast<uint32_t>(res);
}
#endif

template <uint32_t HD, uint32_t G_PACK, uint32_t KV_DT>
__global__ void __launch_bounds__(256, HD <= 128u ? 2 : 1)
k_attention_prefill_fa2_fp8_fp4_tc(const float* __restrict__ Q, const uint32_t* __restrict__ K,
                                   const uint32_t* __restrict__ V, float* __restrict__ O,
                                   uint32_t seq_q, uint32_t seq_kv, uint32_t n_heads,
                                   uint32_t n_kv_heads, uint32_t pos_offset,
                                   float scale, uint32_t causal, uint32_t sliding_window,
                                   float logit_softcap) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr uint32_t kBr      = 128u;
    constexpr uint32_t kQPerBlk = kBr / G_PACK;
    constexpr uint32_t kGShift  = (G_PACK == 16u) ? 4u : ((G_PACK == 8u) ? 3u : ((G_PACK == 4u) ? 2u : 0u));
    constexpr uint32_t kGMask   = G_PACK - 1u;
    constexpr uint32_t kLdmB    = HD + 16u;
    constexpr uint32_t kWords   = HD >> 2u;
    constexpr uint32_t kK32     = HD >> 5u;
    constexpr uint32_t kNTiles  = HD >> 3u;
    constexpr uint32_t kScW16   = (((HD + 15u) >> 4u) + 3u) >> 2u;
    constexpr uint32_t kScW32   = (((HD + 31u) >> 5u) + 3u) >> 2u;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 2u;
    const uint32_t tig   = lane & 3u;

    const uint32_t q0     = blockIdx.x * kQPerBlk;
    const uint32_t gqa    = n_heads / n_kv_heads;
    const uint32_t g_grps = (G_PACK == 1u) ? gqa : (gqa >> kGShift);
    const uint32_t kv_h   = (G_PACK == 1u) ? (blockIdx.y / gqa) : (blockIdx.y / g_grps);
    const uint32_t hg     = (G_PACK == 1u) ? (blockIdx.y % gqa) : (blockIdx.y % g_grps);
    const uint32_t h_base = kv_h * gqa + ((G_PACK == 1u) ? hg : (hg << kGShift));
    if (q0 >= seq_q || kv_h >= n_kv_heads) return;

    const uint32_t h_words = kv_head_words_dev(KV_DT, HD);
    extern __shared__ __align__(16) uint8_t fp8_smem[];
    uint8_t  (*s_Q)[kLdmB] = reinterpret_cast<uint8_t (*)[kLdmB]>(fp8_smem);
    uint8_t  (*s_K)[kLdmB] = reinterpret_cast<uint8_t (*)[kLdmB]>(fp8_smem + kBr * kLdmB);
    uint32_t (*s_VT)[9]    = reinterpret_cast<uint32_t (*)[9]>(fp8_smem + (kBr + 32u) * kLdmB);
    __shared__ float s_qsc[kBr];
    __shared__ float s_kblk[32][kK32];
    __shared__ float s_vblk[32][kK32];

    // 1. Direct Q -> FP8 E4M3 (zero FP16!)
    for (uint32_t r = warp; r < kBr; r += 8u) {
        const uint32_t tq = q0 + (r >> kGShift);
        const uint32_t h  = h_base + (r & kGMask);
        if (tq < seq_q) {
            const float* qp = Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD;
            float am = 0.0f;
            for (uint32_t d = lane; d < HD; d += 32u) am = fmaxf(am, fabsf(qp[d]));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
            const float qsc = (am > 0.0f) ? (am / 448.0f) : 0.0f;
            const float inv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
            if (lane == 0u) s_qsc[r] = qsc;
            for (uint32_t w = lane; w < kWords; w += 32u) {
                const float4 f4 = *reinterpret_cast<const float4*>(qp + (w << 2u));
                *reinterpret_cast<uint32_t*>(&s_Q[r][w << 2u]) =
                      fa2_f32x2_to_e4m3x2(f4.x * inv, f4.y * inv)
                    | (fa2_f32x2_to_e4m3x2(f4.z * inv, f4.w * inv) << 16u);
            }
        } else {
            if (lane == 0u) s_qsc[r] = 0.0f;
            for (uint32_t w = lane; w < kWords; w += 32u) *reinterpret_cast<uint32_t*>(&s_Q[r][w << 2u]) = 0u;
        }
    }
    __syncthreads();

    float o_acc[kNTiles][4];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kNTiles; ++nt) { o_acc[nt][0]=0; o_acc[nt][1]=0; o_acc[nt][2]=0; o_acc[nt][3]=0; }
    float m0 = -3.402823466e+38f, l0 = 0.0f;
    float m1 = -3.402823466e+38f, l1 = 0.0f;

    const uint32_t m_base_w = warp * 16u;
    const uint32_t r0_w     = m_base_w + grp;
    const uint32_t r1_w     = r0_w + 8u;
    const uint32_t tq0      = q0 + (r0_w >> kGShift);
    const uint32_t tq1      = q0 + (r1_w >> kGShift);
    const uint32_t h0       = h_base + (r0_w & kGMask);
    const uint32_t h1       = h_base + (r1_w & kGMask);
    const uint32_t q_last    = min(seq_q - 1u, q0 + kQPerBlk - 1u);
    const uint32_t wg_max_kv = causal ? min(seq_kv, pos_offset + q_last + 1u) : seq_kv;
    const uint32_t q0_max    = causal ? min(seq_kv, pos_offset + q0 + 1u) : seq_kv;
    const uint32_t wg_min_kv = (sliding_window > 0u && q0_max > sliding_window) ? (q0_max - sliding_window) : 0u;
    const uint32_t max_kv0   = causal ? min(seq_kv, pos_offset + tq0 + 1u) : seq_kv;
    const uint32_t max_kv1   = causal ? min(seq_kv, pos_offset + tq1 + 1u) : seq_kv;
    const uint32_t min_kv0   = (sliding_window > 0u && max_kv0 > sliding_window) ? (max_kv0 - sliding_window) : 0u;
    const uint32_t min_kv1   = (sliding_window > 0u && max_kv1 > sliding_window) ? (max_kv1 - sliding_window) : 0u;

    constexpr float kLog2E = 1.4426950408889634f;
    const bool use_softcap = (logit_softcap > 0.0f);
    const float qsc0_s = s_qsc[r0_w] * (use_softcap ? scale : (scale * kLog2E));
    const float qsc1_s = s_qsc[r1_w] * (use_softcap ? scale : (scale * kLog2E));

    const uint32_t a_ld_row     = m_base_w + (lane & 15u);
    const uint32_t a_ld_col_off = (lane >> 4u) << 4u;
    const uint32_t k_ld_off     = (lane & 7u);
    const uint32_t k_ld_col_off = ((lane >> 3u) & 1u) << 4u;

    for (uint32_t t0 = wg_min_kv; t0 < wg_max_kv; t0 += 32u) {
        const uint32_t tile_n = min(32u, wg_max_kv - t0);
        const uint32_t tw  = warp;
        const uint32_t kt0 = tw << 2u;

        // Load raw FP8 / bit-exact E2M1->FP8 K & V into s_K and s_VT (ZERO FP16/FP32!)
        const bool ok0 = (kt0 + 0u < tile_n);
        const bool ok1 = (kt0 + 1u < tile_n);
        const bool ok2 = (kt0 + 2u < tile_n);
        const bool ok3 = (kt0 + 3u < tile_n);
        const uint32_t b0_kv = ((t0 + kt0 + 0u) * n_kv_heads + kv_h) * h_words;
        const uint32_t b1_kv = ((t0 + kt0 + 1u) * n_kv_heads + kv_h) * h_words;
        const uint32_t b2_kv = ((t0 + kt0 + 2u) * n_kv_heads + kv_h) * h_words;
        const uint32_t b3_kv = ((t0 + kt0 + 3u) * n_kv_heads + kv_h) * h_words;

        if constexpr (KV_DT == 6u) {
            if (lane == 0u) {
                s_kblk[kt0 + 0u][0] = ok0 ? __uint_as_float(__ldg(K + b0_kv)) : 0.0f;
                s_kblk[kt0 + 1u][0] = ok1 ? __uint_as_float(__ldg(K + b1_kv)) : 0.0f;
                s_kblk[kt0 + 2u][0] = ok2 ? __uint_as_float(__ldg(K + b2_kv)) : 0.0f;
                s_kblk[kt0 + 3u][0] = ok3 ? __uint_as_float(__ldg(K + b3_kv)) : 0.0f;
                s_vblk[kt0 + 0u][0] = ok0 ? __uint_as_float(__ldg(V + b0_kv)) : 0.0f;
                s_vblk[kt0 + 1u][0] = ok1 ? __uint_as_float(__ldg(V + b1_kv)) : 0.0f;
                s_vblk[kt0 + 2u][0] = ok2 ? __uint_as_float(__ldg(V + b2_kv)) : 0.0f;
                s_vblk[kt0 + 3u][0] = ok3 ? __uint_as_float(__ldg(V + b3_kv)) : 0.0f;
            }
            for (uint32_t w = lane; w < kWords; w += 32u) {
                *reinterpret_cast<uint32_t*>(&s_K[kt0 + 0u][w << 2u]) = ok0 ? __ldg(K + b0_kv + 1u + w) : 0u;
                *reinterpret_cast<uint32_t*>(&s_K[kt0 + 1u][w << 2u]) = ok1 ? __ldg(K + b1_kv + 1u + w) : 0u;
                *reinterpret_cast<uint32_t*>(&s_K[kt0 + 2u][w << 2u]) = ok2 ? __ldg(K + b2_kv + 1u + w) : 0u;
                *reinterpret_cast<uint32_t*>(&s_K[kt0 + 3u][w << 2u]) = ok3 ? __ldg(K + b3_kv + 1u + w) : 0u;
                const uint32_t vw0 = ok0 ? __ldg(V + b0_kv + 1u + w) : 0u;
                const uint32_t vw1 = ok1 ? __ldg(V + b1_kv + 1u + w) : 0u;
                const uint32_t vw2 = ok2 ? __ldg(V + b2_kv + 1u + w) : 0u;
                const uint32_t vw3 = ok3 ? __ldg(V + b3_kv + 1u + w) : 0u;
                uint32_t c0, c1, c2, c3;
                kv_transpose_4x4_u8(vw0, vw1, vw2, vw3, c0, c1, c2, c3);
                s_VT[(w << 2u) + 0u][tw] = c0; s_VT[(w << 2u) + 1u][tw] = c1;
                s_VT[(w << 2u) + 2u][tw] = c2; s_VT[(w << 2u) + 3u][tw] = c3;
            }
        } else if constexpr (KV_DT == 7u) {
            if (lane < kK32) {
                const uint32_t sh = (lane & 3u) * 8u;
                const uint32_t sw = lane >> 2u;
                s_kblk[kt0 + 0u][lane] = ok0 ? kv_ue8m0_to_f32((__ldg(K + b0_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_kblk[kt0 + 1u][lane] = ok1 ? kv_ue8m0_to_f32((__ldg(K + b1_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_kblk[kt0 + 2u][lane] = ok2 ? kv_ue8m0_to_f32((__ldg(K + b2_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_kblk[kt0 + 3u][lane] = ok3 ? kv_ue8m0_to_f32((__ldg(K + b3_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_vblk[kt0 + 0u][lane] = ok0 ? kv_ue8m0_to_f32((__ldg(V + b0_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_vblk[kt0 + 1u][lane] = ok1 ? kv_ue8m0_to_f32((__ldg(V + b1_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_vblk[kt0 + 2u][lane] = ok2 ? kv_ue8m0_to_f32((__ldg(V + b2_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_vblk[kt0 + 3u][lane] = ok3 ? kv_ue8m0_to_f32((__ldg(V + b3_kv + sw) >> sh) & 0xFFu) : 0.0f;
            }
            for (uint32_t w = lane; w < kWords; w += 32u) {
                *reinterpret_cast<uint32_t*>(&s_K[kt0 + 0u][w << 2u]) = ok0 ? __ldg(K + b0_kv + kScW32 + w) : 0u;
                *reinterpret_cast<uint32_t*>(&s_K[kt0 + 1u][w << 2u]) = ok1 ? __ldg(K + b1_kv + kScW32 + w) : 0u;
                *reinterpret_cast<uint32_t*>(&s_K[kt0 + 2u][w << 2u]) = ok2 ? __ldg(K + b2_kv + kScW32 + w) : 0u;
                *reinterpret_cast<uint32_t*>(&s_K[kt0 + 3u][w << 2u]) = ok3 ? __ldg(K + b3_kv + kScW32 + w) : 0u;
                const uint32_t vw0 = ok0 ? __ldg(V + b0_kv + kScW32 + w) : 0u;
                const uint32_t vw1 = ok1 ? __ldg(V + b1_kv + kScW32 + w) : 0u;
                const uint32_t vw2 = ok2 ? __ldg(V + b2_kv + kScW32 + w) : 0u;
                const uint32_t vw3 = ok3 ? __ldg(V + b3_kv + kScW32 + w) : 0u;
                uint32_t c0, c1, c2, c3;
                kv_transpose_4x4_u8(vw0, vw1, vw2, vw3, c0, c1, c2, c3);
                s_VT[(w << 2u) + 0u][tw] = c0; s_VT[(w << 2u) + 1u][tw] = c1;
                s_VT[(w << 2u) + 2u][tw] = c2; s_VT[(w << 2u) + 3u][tw] = c3;
            }
        } else if constexpr (KV_DT == 8u) {
            // MXFP4: 1 UE8M0 load per 32-elem block + 1 global uint32 load per 8 elements (halves loads & unpacks!)
            if (lane < kK32) {
                const uint32_t sh = (lane & 3u) * 8u;
                const uint32_t sw = lane >> 2u;
                s_kblk[kt0 + 0u][lane] = ok0 ? kv_ue8m0_to_f32((__ldg(K + b0_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_kblk[kt0 + 1u][lane] = ok1 ? kv_ue8m0_to_f32((__ldg(K + b1_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_kblk[kt0 + 2u][lane] = ok2 ? kv_ue8m0_to_f32((__ldg(K + b2_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_kblk[kt0 + 3u][lane] = ok3 ? kv_ue8m0_to_f32((__ldg(K + b3_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_vblk[kt0 + 0u][lane] = ok0 ? kv_ue8m0_to_f32((__ldg(V + b0_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_vblk[kt0 + 1u][lane] = ok1 ? kv_ue8m0_to_f32((__ldg(V + b1_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_vblk[kt0 + 2u][lane] = ok2 ? kv_ue8m0_to_f32((__ldg(V + b2_kv + sw) >> sh) & 0xFFu) : 0.0f;
                s_vblk[kt0 + 3u][lane] = ok3 ? kv_ue8m0_to_f32((__ldg(V + b3_kv + sw) >> sh) & 0xFFu) : 0.0f;
            }
            constexpr uint32_t kPairs = kWords >> 1u;
            for (uint32_t p = lane; p < kPairs; p += 32u) {
                uint32_t kl0=0u, kh0=0u, kl1=0u, kh1=0u, kl2=0u, kh2=0u, kl3=0u, kh3=0u;
                if (ok0) kv_e2m1x8_to_fp8x8(__ldg(K + b0_kv + kScW32 + p), kl0, kh0);
                if (ok1) kv_e2m1x8_to_fp8x8(__ldg(K + b1_kv + kScW32 + p), kl1, kh1);
                if (ok2) kv_e2m1x8_to_fp8x8(__ldg(K + b2_kv + kScW32 + p), kl2, kh2);
                if (ok3) kv_e2m1x8_to_fp8x8(__ldg(K + b3_kv + kScW32 + p), kl3, kh3);
                const uint32_t off = p << 3u;
                *reinterpret_cast<uint2*>(&s_K[kt0 + 0u][off]) = make_uint2(kl0, kh0);
                *reinterpret_cast<uint2*>(&s_K[kt0 + 1u][off]) = make_uint2(kl1, kh1);
                *reinterpret_cast<uint2*>(&s_K[kt0 + 2u][off]) = make_uint2(kl2, kh2);
                *reinterpret_cast<uint2*>(&s_K[kt0 + 3u][off]) = make_uint2(kl3, kh3);

                uint32_t vl0=0u, vh0=0u, vl1=0u, vh1=0u, vl2=0u, vh2=0u, vl3=0u, vh3=0u;
                if (ok0) kv_e2m1x8_to_fp8x8(__ldg(V + b0_kv + kScW32 + p), vl0, vh0);
                if (ok1) kv_e2m1x8_to_fp8x8(__ldg(V + b1_kv + kScW32 + p), vl1, vh1);
                if (ok2) kv_e2m1x8_to_fp8x8(__ldg(V + b2_kv + kScW32 + p), vl2, vh2);
                if (ok3) kv_e2m1x8_to_fp8x8(__ldg(V + b3_kv + kScW32 + p), vl3, vh3);
                uint32_t c0, c1, c2, c3;
                kv_transpose_4x4_u8(vl0, vl1, vl2, vl3, c0, c1, c2, c3);
                s_VT[off + 0u][tw] = c0; s_VT[off + 1u][tw] = c1;
                s_VT[off + 2u][tw] = c2; s_VT[off + 3u][tw] = c3;
                kv_transpose_4x4_u8(vh0, vh1, vh2, vh3, c0, c1, c2, c3);
                s_VT[off + 4u][tw] = c0; s_VT[off + 5u][tw] = c1;
                s_VT[off + 6u][tw] = c2; s_VT[off + 7u][tw] = c3;
            }
        } else { // KV_DT == 5u (NVFP4 fallback if ever invoked directly)
            auto load_nv_w = [&](const uint32_t* Src, uint32_t base, bool ok, uint32_t w, float& bsc_out) -> uint32_t {
                if (!ok) { bsc_out = 0.0f; return 0u; }
                const uint32_t b32 = w >> 3u;
                const float hsc = __uint_as_float(__ldg(Src + base));
                const uint32_t b16_0 = b32 << 1u;
                const uint32_t f0 = (__ldg(Src + base + 1u + (b16_0 >> 2u)) >> ((b16_0 & 3u) * 8u)) & 0xFFu;
                const uint32_t f1 = (__ldg(Src + base + 1u + ((b16_0 + 1u) >> 2u)) >> (((b16_0 + 1u) & 3u) * 8u)) & 0xFFu;
                const float s0 = kv_fp8_e4m3_pos_to_f32(f0), s1 = kv_fp8_e4m3_pos_to_f32(f1);
                const float sm = fmaxf(s0, s1);
                bsc_out = hsc * sm;
                const uint32_t pk = __ldg(Src + base + 1u + kScW16 + (w >> 1u));
                uint32_t lo4, hi4;
                kv_e2m1x8_to_fp8x8(pk, lo4, hi4);
                const uint32_t fw = (w & 1u) ? hi4 : lo4;
                const float r_sc = ((w & 7u) < 4u) ? ((sm > 0.0f) ? (s0 / sm) : 0.0f) : ((sm > 0.0f) ? (s1 / sm) : 0.0f);
                if (r_sc == 1.0f) return fw;
                return fa2_f32x2_to_e4m3x2(kv_fp8_e4m3_signed_to_f32(fw & 0xFFu) * r_sc,
                                           kv_fp8_e4m3_signed_to_f32((fw >> 8u) & 0xFFu) * r_sc)
                     | (fa2_f32x2_to_e4m3x2(kv_fp8_e4m3_signed_to_f32((fw >> 16u) & 0xFFu) * r_sc,
                                            kv_fp8_e4m3_signed_to_f32((fw >> 24u) & 0xFFu) * r_sc) << 16u);
            };
            for (uint32_t w = lane; w < kWords; w += 32u) {
                float ks0, ks1, ks2, ks3, vs0, vs1, vs2, vs3;
                *reinterpret_cast<uint32_t*>(&s_K[kt0 + 0u][w << 2u]) = load_nv_w(K, b0_kv, ok0, w, ks0);
                *reinterpret_cast<uint32_t*>(&s_K[kt0 + 1u][w << 2u]) = load_nv_w(K, b1_kv, ok1, w, ks1);
                *reinterpret_cast<uint32_t*>(&s_K[kt0 + 2u][w << 2u]) = load_nv_w(K, b2_kv, ok2, w, ks2);
                *reinterpret_cast<uint32_t*>(&s_K[kt0 + 3u][w << 2u]) = load_nv_w(K, b3_kv, ok3, w, ks3);
                const uint32_t vw0 = load_nv_w(V, b0_kv, ok0, w, vs0);
                const uint32_t vw1 = load_nv_w(V, b1_kv, ok1, w, vs1);
                const uint32_t vw2 = load_nv_w(V, b2_kv, ok2, w, vs2);
                const uint32_t vw3 = load_nv_w(V, b3_kv, ok3, w, vs3);
                if ((w & 7u) == 0u) {
                    const uint32_t b32 = w >> 3u;
                    s_kblk[kt0 + 0u][b32] = ks0; s_kblk[kt0 + 1u][b32] = ks1;
                    s_kblk[kt0 + 2u][b32] = ks2; s_kblk[kt0 + 3u][b32] = ks3;
                    s_vblk[kt0 + 0u][b32] = vs0; s_vblk[kt0 + 1u][b32] = vs1;
                    s_vblk[kt0 + 2u][b32] = vs2; s_vblk[kt0 + 3u][b32] = vs3;
                }
                uint32_t c0, c1, c2, c3;
                kv_transpose_4x4_u8(vw0, vw1, vw2, vw3, c0, c1, c2, c3);
                s_VT[(w << 2u) + 0u][tw] = c0; s_VT[(w << 2u) + 1u][tw] = c1;
                s_VT[(w << 2u) + 2u][tw] = c2; s_VT[(w << 2u) + 3u][tw] = c3;
            }
        }
        __syncthreads();

        // 2. Native FP8 Tensor Core S = Q_fp8 @ K_fp8^T (m16n8k32.f32.e4m3.e4m3.f32!)
        float sf[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        if constexpr (KV_DT == 6u) {
            // Per-head FP8 scale: accumulate directly across ALL b32 and multiply s_kblk[*][0] ONCE!
            #pragma unroll
            for (uint32_t b32 = 0u; b32 < kK32; ++b32) {
                const uint32_t kk = b32 << 5u;
                uint32_t a0, a1, a2, a3;
                fa2_ldmatrix_x4(a0, a1, a2, a3, &s_Q[a_ld_row][kk + a_ld_col_off]);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    uint32_t b0, b1;
                    fa2_ldmatrix_x2(b0, b1, &s_K[nt * 8u + k_ld_off][kk + k_ld_col_off]);
                    fa2_mma_m16n8k32_e4m3(sf[nt][0], sf[nt][1], sf[nt][2], sf[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t c0 = nt * 8u + (tig << 1u);
                const float ks0 = s_kblk[c0][0], ks1 = s_kblk[c0 + 1u][0];
                sf[nt][0] *= ks0; sf[nt][1] *= ks1;
                sf[nt][2] *= ks0; sf[nt][3] *= ks1;
            }
        } else {
            #pragma unroll
            for (uint32_t b32 = 0u; b32 < kK32; ++b32) {
                const uint32_t kk = b32 << 5u;
                uint32_t a0, a1, a2, a3;
                fa2_ldmatrix_x4(a0, a1, a2, a3, &s_Q[a_ld_row][kk + a_ld_col_off]);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    uint32_t b0, b1;
                    fa2_ldmatrix_x2(b0, b1, &s_K[nt * 8u + k_ld_off][kk + k_ld_col_off]);
                    float t0f = 0.0f, t1f = 0.0f, t2f = 0.0f, t3f = 0.0f;
                    fa2_mma_m16n8k32_e4m3(t0f, t1f, t2f, t3f, a0, a1, a2, a3, b0, b1);
                    const uint32_t c0 = nt * 8u + (tig << 1u);
                    const float ks0 = s_kblk[c0][b32], ks1 = s_kblk[c0 + 1u][b32];
                    sf[nt][0] = fmaf(t0f, ks0, sf[nt][0]);
                    sf[nt][1] = fmaf(t1f, ks1, sf[nt][1]);
                    sf[nt][2] = fmaf(t2f, ks0, sf[nt][2]);
                    sf[nt][3] = fmaf(t3f, ks1, sf[nt][3]);
                }
            }
        }

        // 3. Register Online Softmax
        float rmax0 = -3.402823466e+38f, rmax1 = -3.402823466e+38f;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t c0 = nt * 8u + (tig << 1u), c1 = c0 + 1u;
            const uint32_t tk0 = t0 + c0, tk1 = t0 + c1;
            const bool a00 = (tq0 < seq_q) && (c0 < tile_n) && (tk0 >= min_kv0) && (tk0 < max_kv0);
            const bool a01 = (tq0 < seq_q) && (c1 < tile_n) && (tk1 >= min_kv0) && (tk1 < max_kv0);
            const bool a10 = (tq1 < seq_q) && (c0 < tile_n) && (tk0 >= min_kv1) && (tk0 < max_kv1);
            const bool a11 = (tq1 < seq_q) && (c1 < tile_n) && (tk1 >= min_kv1) && (tk1 < max_kv1);
            float v00 = sf[nt][0] * qsc0_s, v01 = sf[nt][1] * qsc0_s;
            float v10 = sf[nt][2] * qsc1_s, v11 = sf[nt][3] * qsc1_s;
            if (use_softcap) {
                v00 = logit_softcap * tanhf(v00 / logit_softcap);
                v01 = logit_softcap * tanhf(v01 / logit_softcap);
                v10 = logit_softcap * tanhf(v10 / logit_softcap);
                v11 = logit_softcap * tanhf(v11 / logit_softcap);
            }
            sf[nt][0] = a00 ? v00 : -3.402823466e+38f;
            sf[nt][1] = a01 ? v01 : -3.402823466e+38f;
            sf[nt][2] = a10 ? v10 : -3.402823466e+38f;
            sf[nt][3] = a11 ? v11 : -3.402823466e+38f;
            rmax0 = fmaxf(rmax0, fmaxf(sf[nt][0], sf[nt][1]));
            rmax1 = fmaxf(rmax1, fmaxf(sf[nt][2], sf[nt][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float a0_sc = 1.0f, a1_sc = 1.0f;
        float p0_r[4][2] = {{0,0},{0,0},{0,0},{0,0}};
        float p1_r[4][2] = {{0,0},{0,0},{0,0},{0,0}};
        {
            const bool valid0 = (rmax0 > -1.0e30f);
            float rs = 0.0f;
            if (valid0) {
                const float mn = fmaxf(m0, rmax0);
                a0_sc = (m0 > -1.0e30f) ? (use_softcap ? expf(m0 - mn) : exp2f(m0 - mn)) : 0.0f;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    p0_r[nt][0] = (sf[nt][0] > -1.0e30f) ? (use_softcap ? expf(sf[nt][0] - mn) : exp2f(sf[nt][0] - mn)) : 0.0f;
                    p0_r[nt][1] = (sf[nt][1] > -1.0e30f) ? (use_softcap ? expf(sf[nt][1] - mn) : exp2f(sf[nt][1] - mn)) : 0.0f;
                    rs += p0_r[nt][0] + p0_r[nt][1];
                }
                m0 = mn;
            }
            // Warp-convergent shuffle (prevents Blackwell sm_120a deadlock when rows in a warp diverge!)
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
            if (valid0) l0 = l0 * a0_sc + rs;
        }
        {
            const bool valid1 = (rmax1 > -1.0e30f);
            float rs = 0.0f;
            if (valid1) {
                const float mn = fmaxf(m1, rmax1);
                a1_sc = (m1 > -1.0e30f) ? (use_softcap ? expf(m1 - mn) : exp2f(m1 - mn)) : 0.0f;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    p1_r[nt][0] = (sf[nt][2] > -1.0e30f) ? (use_softcap ? expf(sf[nt][2] - mn) : exp2f(sf[nt][2] - mn)) : 0.0f;
                    p1_r[nt][1] = (sf[nt][3] > -1.0e30f) ? (use_softcap ? expf(sf[nt][3] - mn) : exp2f(sf[nt][3] - mn)) : 0.0f;
                    rs += p1_r[nt][0] + p1_r[nt][1];
                }
                m1 = mn;
            }
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
            if (valid1) l1 = l1 * a1_sc + rs;
        }

        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            o_acc[nt][0] *= a0_sc; o_acc[nt][1] *= a0_sc;
            o_acc[nt][2] *= a1_sc; o_acc[nt][3] *= a1_sc;
        }

        // 4. Native FP8 Tensor Core O += P_fp8 @ V_fp8 (hardware cvt.rn.satfinite.e4m3x2.f32!)
        const uint32_t shfl_lo = grp * 4u + ((tig & 1u) << 1u);
        const uint32_t shfl_hi = shfl_lo + 1u;
        if constexpr (KV_DT == 6u) {
            // Per-head FP8 V scale: quantize & shuffle P ONCE per KV tile (4x-8x less ALU)!
            float pm0 = 0.0f, pm1 = 0.0f;
            float w0[4][2], w1[4][2];
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t c0 = nt * 8u + (tig << 1u);
                const float vs0 = s_vblk[c0][0], vs1 = s_vblk[c0 + 1u][0];
                w0[nt][0] = p0_r[nt][0] * vs0; w0[nt][1] = p0_r[nt][1] * vs1;
                w1[nt][0] = p1_r[nt][0] * vs0; w1[nt][1] = p1_r[nt][1] * vs1;
                pm0 = fmaxf(pm0, fmaxf(w0[nt][0], w0[nt][1]));
                pm1 = fmaxf(pm1, fmaxf(w1[nt][0], w1[nt][1]));
            }
            pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1));
            pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 1));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 2));
            const float inv0 = (pm0 > 0.0f) ? (448.0f / pm0) : 0.0f;
            const float inv1 = (pm1 > 0.0f) ? (448.0f / pm1) : 0.0f;
            const float sc0  = pm0 * (1.0f / 448.0f), sc1 = pm1 * (1.0f / 448.0f);
            uint32_t p0_16[4], p1_16[4];
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                p0_16[nt] = fa2_f32x2_to_e4m3x2(w0[nt][0] * inv0, w0[nt][1] * inv0);
                p1_16[nt] = fa2_f32x2_to_e4m3x2(w1[nt][0] * inv1, w1[nt][1] * inv1);
            }
            const uint32_t p0_0 = __shfl_sync(0xFFFFFFFFu, p0_16[0], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p0_16[0], shfl_hi) << 16u);
            const uint32_t p0_1 = __shfl_sync(0xFFFFFFFFu, p0_16[1], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p0_16[1], shfl_hi) << 16u);
            const uint32_t p1_0 = __shfl_sync(0xFFFFFFFFu, p1_16[0], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p1_16[0], shfl_hi) << 16u);
            const uint32_t p1_1 = __shfl_sync(0xFFFFFFFFu, p1_16[1], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p1_16[1], shfl_hi) << 16u);
            const uint32_t p0_2 = __shfl_sync(0xFFFFFFFFu, p0_16[2], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p0_16[2], shfl_hi) << 16u);
            const uint32_t p0_3 = __shfl_sync(0xFFFFFFFFu, p0_16[3], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p0_16[3], shfl_hi) << 16u);
            const uint32_t p1_2 = __shfl_sync(0xFFFFFFFFu, p1_16[2], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p1_16[2], shfl_hi) << 16u);
            const uint32_t p1_3 = __shfl_sync(0xFFFFFFFFu, p1_16[3], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p1_16[3], shfl_hi) << 16u);
            const uint32_t a0 = (tig < 2u) ? p0_0 : p0_1;
            const uint32_t a1 = (tig < 2u) ? p1_0 : p1_1;
            const uint32_t a2 = (tig < 2u) ? p0_2 : p0_3;
            const uint32_t a3 = (tig < 2u) ? p1_2 : p1_3;
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
                const uint32_t b0 = s_VT[nt * 8u + grp][tig];
                const uint32_t b1 = s_VT[nt * 8u + grp][tig + 4u];
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                fa2_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                o_acc[nt][0] = fmaf(d0, sc0, o_acc[nt][0]);
                o_acc[nt][1] = fmaf(d1, sc0, o_acc[nt][1]);
                o_acc[nt][2] = fmaf(d2, sc1, o_acc[nt][2]);
                o_acc[nt][3] = fmaf(d3, sc1, o_acc[nt][3]);
            }
        } else {
            #pragma unroll
            for (uint32_t b32 = 0u; b32 < kK32; ++b32) {
                float pm0 = 0.0f, pm1 = 0.0f;
                float w0[4][2], w1[4][2];
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const uint32_t c0 = nt * 8u + (tig << 1u);
                    w0[nt][0] = p0_r[nt][0] * s_vblk[c0][b32];      w0[nt][1] = p0_r[nt][1] * s_vblk[c0 + 1u][b32];
                    w1[nt][0] = p1_r[nt][0] * s_vblk[c0][b32];      w1[nt][1] = p1_r[nt][1] * s_vblk[c0 + 1u][b32];
                    pm0 = fmaxf(pm0, fmaxf(w0[nt][0], w0[nt][1]));
                    pm1 = fmaxf(pm1, fmaxf(w1[nt][0], w1[nt][1]));
                }
                pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1));
                pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
                pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 1));
                pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 2));
                const float inv0 = (pm0 > 0.0f) ? (448.0f / pm0) : 0.0f;
                const float inv1 = (pm1 > 0.0f) ? (448.0f / pm1) : 0.0f;
                const float sc0  = pm0 * (1.0f / 448.0f), sc1 = pm1 * (1.0f / 448.0f);
                uint32_t p0_16[4], p1_16[4];
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    p0_16[nt] = fa2_f32x2_to_e4m3x2(w0[nt][0] * inv0, w0[nt][1] * inv0);
                    p1_16[nt] = fa2_f32x2_to_e4m3x2(w1[nt][0] * inv1, w1[nt][1] * inv1);
                }
                const uint32_t p0_0 = __shfl_sync(0xFFFFFFFFu, p0_16[0], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p0_16[0], shfl_hi) << 16u);
                const uint32_t p0_1 = __shfl_sync(0xFFFFFFFFu, p0_16[1], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p0_16[1], shfl_hi) << 16u);
                const uint32_t p1_0 = __shfl_sync(0xFFFFFFFFu, p1_16[0], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p1_16[0], shfl_hi) << 16u);
                const uint32_t p1_1 = __shfl_sync(0xFFFFFFFFu, p1_16[1], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p1_16[1], shfl_hi) << 16u);
                const uint32_t p0_2 = __shfl_sync(0xFFFFFFFFu, p0_16[2], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p0_16[2], shfl_hi) << 16u);
                const uint32_t p0_3 = __shfl_sync(0xFFFFFFFFu, p0_16[3], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p0_16[3], shfl_hi) << 16u);
                const uint32_t p1_2 = __shfl_sync(0xFFFFFFFFu, p1_16[2], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p1_16[2], shfl_hi) << 16u);
                const uint32_t p1_3 = __shfl_sync(0xFFFFFFFFu, p1_16[3], shfl_lo) | (__shfl_sync(0xFFFFFFFFu, p1_16[3], shfl_hi) << 16u);
                const uint32_t a0 = (tig < 2u) ? p0_0 : p0_1;
                const uint32_t a1 = (tig < 2u) ? p1_0 : p1_1;
                const uint32_t a2 = (tig < 2u) ? p0_2 : p0_3;
                const uint32_t a3 = (tig < 2u) ? p1_2 : p1_3;
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t nt = b32 * 4u + s;
                    const uint32_t b0 = s_VT[nt * 8u + grp][tig];
                    const uint32_t b1 = s_VT[nt * 8u + grp][tig + 4u];
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    fa2_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    o_acc[nt][0] = fmaf(d0, sc0, o_acc[nt][0]);
                    o_acc[nt][1] = fmaf(d1, sc0, o_acc[nt][1]);
                    o_acc[nt][2] = fmaf(d2, sc1, o_acc[nt][2]);
                    o_acc[nt][3] = fmaf(d3, sc1, o_acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (tq0 < seq_q) {
        float* o_dst0 = O + (static_cast<std::size_t>(tq0) * n_heads + h0) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            *reinterpret_cast<float2*>(o_dst0 + nt * 8u + (tig << 1u)) = make_float2(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        }
    }
    if (tq1 < seq_q) {
        float* o_dst1 = O + (static_cast<std::size_t>(tq1) * n_heads + h1) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            *reinterpret_cast<float2*>(o_dst1 + nt * 8u + (tig << 1u)) = make_float2(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O; (void)seq_q; (void)seq_kv; (void)n_heads;
    (void)n_kv_heads; (void)pos_offset; (void)scale; (void)causal; (void)sliding_window; (void)logit_softcap;
#endif
}


// ============================================================================
// 11. Paged-32 Per-Channel Affine INT6 K (Page-0 FP16 BOS sink) + RHT-32 Sym V
//     Canonical formats: sk4 (K4_INT4=21, 184 B/hd), sk5 (K5_INT5=22, 200 B/hd), sk6 (K6_INT6=23, 216 B/hd)
// ============================================================================

// 11a. On-device 6-bit KPC K store (supports bulk prefill AND incremental partial-page M=1 append).
//      Grid: (num_pages, n_kv_heads), Block: 128 threads.
__global__ void k_kv_store_kpc_k(const float* __restrict__ KSrc,
                                 uint8_t* __restrict__ KDst,
                                 uint32_t seq_q, uint32_t n_kv_heads, uint32_t head_dim,
                                 uint32_t dst_pos_offset,
                                 const uint32_t* __restrict__ d_pos = nullptr) {
    constexpr float kLevelsF = 63.0f;

    const uint32_t h = blockIdx.y;
    if (seq_q == 0u || h >= n_kv_heads) return;

    const uint32_t base_pos = d_pos ? *d_pos : dst_pos_offset;
    const uint32_t first_pg = kv_kpc_tok_page_dev(base_pos);
    const uint32_t pg       = first_pg + blockIdx.x;
    const uint32_t pg_start = kv_kpc_page_t0_dev(pg);
    const uint32_t pg_len   = kv_kpc_page_len_dev(pg);
    const uint32_t t_begin  = (pg_start > base_pos) ? pg_start : base_pos;
    const uint32_t t_end    = min(pg_start + pg_len, base_pos + seq_q);
    if (t_begin >= t_end) return;

    const uint32_t ti    = t_begin - base_pos;
    const uint32_t slot0 = t_begin - pg_start;
    const uint32_t cnt   = t_end - t_begin;

    const std::size_t pg_bytes = static_cast<std::size_t>(kv_kpc_page_bytes_dev(head_dim));
    uint8_t* page_ptr = KDst + (static_cast<std::size_t>(pg) * n_kv_heads + h) * pg_bytes;
    uint16_t* zp_p    = reinterpret_cast<uint16_t*>(page_ptr);
    uint16_t* sc_p    = reinterpret_cast<uint16_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 2u);
    uint32_t* lo_base = reinterpret_cast<uint32_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 4u);
    uint32_t* hi_base = reinterpret_cast<uint32_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 20u);

    const std::size_t tok_stride = static_cast<std::size_t>(n_kv_heads) * head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float* k_col = KSrc + (static_cast<std::size_t>(ti) * n_kv_heads + h) * head_dim + d;
        uint32_t* lo_row = lo_base + static_cast<std::size_t>(d) * 4u;
        uint32_t* hi_row = hi_base + static_cast<std::size_t>(d) * 2u;

        if (slot0 == 0u) {
            if (cnt == 1u) {
                zp_p[d]   = kv_f32_to_f16(__ldg(k_col));
                sc_p[d]   = 0u;
                lo_row[0] = 0u;
                hi_row[0] = 0u;
                continue;
            }
            // Single-pass register-cached bulk page store (halves strided DRAM loads!)
            float xv[32];
            float mn = 1e30f, mx = -1e30f;
            if (cnt == 32u) {
                #pragma unroll
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const float x = __ldg(k_col + static_cast<std::size_t>(j) * tok_stride);
                    xv[j] = x;
                    mn = fminf(mn, x);
                    mx = fmaxf(mx, x);
                }
            } else {
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const float x = __ldg(k_col + static_cast<std::size_t>(j) * tok_stride);
                    xv[j] = x;
                    mn = fminf(mn, x);
                    mx = fmaxf(mx, x);
                }
            }
            const uint16_t z_h = kv_f32_to_f16(mn);
            const float z = kv_f16_to_f32(z_h);
            const uint16_t s_h = kv_f32_to_f16((mx > z) ? ((mx - z) / kLevelsF) : 0.0f);
            const float sc = kv_f16_to_f32(s_h);
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            uint32_t hi0 = 0u, hi1 = 0u;
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t s0 = g << 3u;
                const uint32_t hsh = (g & 1u) * 16u;
                uint32_t lw = 0u, hp = 0u;
                if (s0 < cnt) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t sl = s0 + j;
                        if (cnt == 32u || sl < cnt) {
                            const uint32_t qi = static_cast<uint32_t>((sc > 0.0f) ? min(63, max(0, __float2int_rn((xv[sl] - z) * inv))) : 0);
                            lw |= (qi & 0x0Fu) << (j * 4u);
                            hp |= ((qi >> 4u) & 3u) << (hsh + j * 2u);
                        }
                    }
                }
                lo_row[g] = lw;
                if (g < 2u) hi0 |= hp;
                else        hi1 |= hp;
            }
            hi_row[0] = hi0;
            hi_row[1] = hi1;
            zp_p[d] = z_h;
            sc_p[d] = s_h;
        } else {
            float mn = 1e30f, mx = -1e30f;
            for (uint32_t j = 0u; j < cnt; ++j) {
                const float x = __ldg(k_col + static_cast<std::size_t>(j) * tok_stride);
                mn = fminf(mn, x);
                mx = fmaxf(mx, x);
            }
            const float z_old = kv_f16_to_f32(zp_p[d]);
            const float s_old = kv_f16_to_f32(sc_p[d]);
            const float mx_old = z_old + kLevelsF * s_old;
            const bool fits = (mn >= z_old - 0.5f * s_old && mx <= mx_old + 0.5f * s_old &&
                               (s_old > 0.0f || (mn == z_old && mx == z_old)));
            if (fits) {
                const float inv = (s_old > 0.0f) ? (1.0f / s_old) : 0.0f;
                const uint32_t s_end = slot0 + cnt;
                uint32_t hi0 = hi_row[0], hi1 = hi_row[1];
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint32_t s0 = g << 3u;
                    if (s0 + 8u <= slot0 || s0 >= s_end) continue;
                    const uint32_t hsh = (g & 1u) * 16u;
                    uint32_t lw = lo_row[g];
                    uint32_t& hw = (g < 2u) ? hi0 : hi1;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t sl = s0 + j;
                        if (sl >= slot0 && sl < s_end) {
                            const float x = __ldg(k_col + static_cast<std::size_t>(sl - slot0) * tok_stride);
                            const uint32_t qi = static_cast<uint32_t>((s_old > 0.0f) ? min(63, max(0, __float2int_rn((x - z_old) * inv))) : 0);
                            lw = (lw & ~(0x0Fu << (j * 4u))) | ((qi & 0x0Fu) << (j * 4u));
                            hw = (hw & ~(3u << (hsh + j * 2u))) | (((qi >> 4u) & 3u) << (hsh + j * 2u));
                        }
                    }
                    lo_row[g] = lw;
                }
                hi_row[0] = hi0;
                hi_row[1] = hi1;
            } else {
                const float new_mn = fminf(z_old, mn);
                const float new_mx = fmaxf(mx_old, mx);
                const uint16_t z_h = kv_f32_to_f16(new_mn);
                const float z = kv_f16_to_f32(z_h);
                const uint16_t s_h = kv_f32_to_f16((new_mx > z) ? ((new_mx - z) / kLevelsF) : 0.0f);
                const float sc = kv_f16_to_f32(s_h);
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                const uint32_t s_end = slot0 + cnt;
                const uint32_t hi0_old = hi_row[0], hi1_old = hi_row[1];
                uint32_t hi0_new = 0u, hi1_new = 0u;
                #pragma unroll
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint32_t s0 = g << 3u;
                    if (s0 >= s_end) {
                        lo_row[g] = 0u;
                        continue;
                    }
                    const uint32_t lw_old = lo_row[g];
                    const uint32_t hw_old = (g < 2u) ? hi0_old : hi1_old;
                    const uint32_t hsh    = (g & 1u) * 16u;
                    uint32_t lw_new = 0u, h_part = 0u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t sl = s0 + j;
                        if (sl < s_end) {
                            float val;
                            if (sl < slot0) {
                                const uint32_t u_old = ((lw_old >> (j * 4u)) & 0x0Fu) |
                                                       (((hw_old >> (hsh + j * 2u)) & 3u) << 4u);
                                val = fmaf(static_cast<float>(u_old), s_old, z_old);
                            } else {
                                val = __ldg(k_col + static_cast<std::size_t>(sl - slot0) * tok_stride);
                            }
                            const uint32_t qi = static_cast<uint32_t>((sc > 0.0f) ? min(63, max(0, __float2int_rn((val - z) * inv))) : 0);
                            lw_new |= (qi & 0x0Fu) << (j * 4u);
                            h_part |= ((qi >> 4u) & 3u) << (hsh + j * 2u);
                        }
                    }
                    lo_row[g] = lw_new;
                    if (g < 2u) hi0_new |= h_part;
                    else        hi1_new |= h_part;
                }
                hi_row[0] = hi0_new;
                hi_row[1] = hi1_new;
                zp_p[d] = z_h;
                sc_p[d] = s_h;
            }
        }
    }
}

// 11b. On-device KPC V store: zero-barrier warp-shuffle RHT-32 + register-resident LS-quant + shuffle/ballot pack.
template <uint32_t VBITS>
__global__ void k_kv_store_kpc_v(const float* __restrict__ VSrc,
                                 uint32_t* __restrict__ VDst,
                                 uint32_t seq_q, uint32_t n_kv_heads, uint32_t head_dim,
                                 uint32_t dst_pos_offset,
                                 const uint32_t* __restrict__ d_pos = nullptr) {
    static_assert(VBITS == 4u || VBITS == 5u || VBITS == 6u, "KPC VBITS must be 4, 5, or 6");
    constexpr uint32_t kKvDt = (VBITS == 4u) ? 21u : ((VBITS == 5u) ? 22u : 23u);
    const uint32_t head_lin = blockIdx.x;
    if (head_lin >= seq_q * n_kv_heads) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t t        = head_lin / n_kv_heads;
    const uint32_t h        = head_lin % n_kv_heads;
    const float* src        = VSrc + static_cast<std::size_t>(head_lin) * head_dim;
    const uint32_t h_words  = kv_head_words_dev(kKvDt, head_dim);
    const uint32_t base_pos = d_pos ? *d_pos : dst_pos_offset;
    uint32_t* dst = VDst + static_cast<std::size_t>((base_pos + t) * n_kv_heads + h) * h_words;

    if (head_dim >= 32u && (head_dim & 31u) == 0u && (blockDim.x & 31u) == 0u) {
        kv_store_kpc_v_warp_dev<VBITS, true>(src, dst, head_dim, tid, blockDim.x);
        return;
    }
    __shared__ float s_vec[512];
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) s_vec[d] = src[d];
    __syncthreads();
    kv_store_kpc_v_cta_dev<VBITS>(s_vec, dst, head_dim, tid);
}

// 11b2. Single-launch fused M=1 decode K+V KPC store (zero SMEM, zero barriers, PDL-enabled):
//       blockIdx.y==0 -> K, blockIdx.y==1 -> V.
template <uint32_t VBITS>
__global__ void k_kv_store_kpc_m1(const float* __restrict__ KSrc,
                                  const float* __restrict__ VSrc,
                                  uint8_t* __restrict__ KDst,
                                  uint32_t* __restrict__ VDst,
                                  uint32_t n_kv_heads, uint32_t head_dim,
                                  uint32_t dst_pos_offset,
                                  const uint32_t* __restrict__ d_pos = nullptr) {
    static_assert(VBITS == 4u || VBITS == 5u || VBITS == 6u, "KPC VBITS must be 4, 5, or 6");
    constexpr uint32_t kKvDt = (VBITS == 4u) ? 21u : ((VBITS == 5u) ? 22u : 23u);
    const uint32_t h    = blockIdx.x;
    const uint32_t is_v = blockIdx.y;
    if (h >= n_kv_heads || is_v > 1u) return;
    si_pdl_launch_dependents();
    si_pdl_wait();

    const uint32_t tid      = threadIdx.x;
    const uint32_t base_pos = d_pos ? *d_pos : dst_pos_offset;
    if (is_v == 0u) {
        const float* k_src = KSrc + static_cast<std::size_t>(h) * head_dim;
        kv_store_kpc_k_m1_cta_dev(k_src, KDst, base_pos, h, n_kv_heads, head_dim, tid, blockDim.x);
    } else {
        const float* v_src     = VSrc + static_cast<std::size_t>(h) * head_dim;
        const uint32_t h_words = kv_head_words_dev(kKvDt, head_dim);
        uint32_t* dst = VDst + static_cast<std::size_t>(base_pos * n_kv_heads + h) * h_words;
        if (head_dim >= 32u && (head_dim & 31u) == 0u && (blockDim.x & 31u) == 0u) {
            kv_store_kpc_v_warp_dev<VBITS, true>(v_src, dst, head_dim, tid, blockDim.x);
        } else {
            __shared__ float s_vec[512];
            for (uint32_t d = tid; d < head_dim; d += blockDim.x) s_vec[d] = v_src[d];
            __syncthreads();
            kv_store_kpc_v_cta_dev<VBITS>(s_vec, dst, head_dim, tid);
        }
    }
}

// 11c. High-Occupancy 1-Barrier Split-K Decode for sk4/sk5/sk6:
//      - NWARPS=4 (128t, 100% active for gqa<=4, 10KB SMEM, 64 regs -> 8 CTAs/SM) + parallel-splits k_attention_reduce
//      - Exact 2-plane DP4A Q@K (14-bit Q precision -> handles per-channel K outliers with max_diff ~ 0.0002!)
//      - Compile-time VBITS template (4/5/6) + 1-cache-line coalesced V load + exact FP32 kv_i8x4_fma P@V!
template <uint32_t HD, bool GQA_GT8, uint32_t NWARPS = 8u, uint32_t VBITS = 6u>
__global__ void __launch_bounds__(NWARPS * 32u, (HD <= 128u) ? ((NWARPS == 4u) ? 8 : 4) : 2)
k_attention_kpc_decode_splitk(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K,
    const uint32_t* __restrict__ V,
    float* __restrict__ PartialO,
    float* __restrict__ PartialML,
    uint32_t min_kv, uint32_t max_kv,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t num_splits,
    float scale, float logit_softcap, uint32_t sliding_window,
    const uint32_t* __restrict__ d_pos = nullptr) {
    static_assert((HD & 31u) == 0u && HD <= 512u);
    static_assert(NWARPS == 4u || NWARPS == 8u);
    static_assert(VBITS == 4u || VBITS == 5u || VBITS == 6u);
    constexpr uint32_t kThreads = NWARPS * 32u;
    constexpr uint32_t kEpl     = HD >> 5u;
    constexpr uint32_t kEpl1    = GQA_GT8 ? kEpl : 1u;
    constexpr uint32_t kHD4     = HD >> 2u;
    constexpr uint32_t kVScW    = ((((HD + 31u) >> 5u) * 2u) + 3u) >> 2u;
    constexpr uint32_t kVLoW    = (((HD + 1u) >> 1u) + 3u) >> 2u;
    constexpr uint32_t kVHiW    = (VBITS == 4u) ? 0u : ((VBITS == 5u) ? ((HD + 31u) >> 5u) : ((HD + 15u) >> 4u));
    constexpr uint32_t kVWords  = kVScW + kVLoW + kVHiW;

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

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gqa  = n_heads / n_kv_heads;
    const std::size_t q_off    = static_cast<std::size_t>(qi) * n_heads * HD;
    const std::size_t slot_off = static_cast<std::size_t>(qi) * n_heads * num_splits;

    const uint32_t p_start  = (max_kv > min_kv) ? kv_kpc_tok_page_dev(min_kv) : 0u;
    const uint32_t p_end    = (max_kv > min_kv) ? (kv_kpc_tok_page_dev(max_kv - 1u) + 1u) : 0u;
    const uint32_t n_pages  = (p_end > p_start) ? (p_end - p_start) : 0u;
    const uint32_t base_pgs = n_pages / num_splits;
    const uint32_t rem_pgs  = n_pages - base_pgs * num_splits;
    const uint32_t sp_p0    = p_start + sp * base_pgs + min(sp, rem_pgs);
    const uint32_t sp_p1    = sp_p0 + base_pgs + ((sp < rem_pgs) ? 1u : 0u);

    if (sp_p0 >= sp_p1) {
        if (lane == 0u) {
            for (uint32_t gh = warp; gh < gqa; gh += NWARPS) {
                const uint32_t h = kv_h * gqa + gh;
                const std::size_t slot = slot_off + static_cast<std::size_t>(h) * num_splits + sp;
                PartialML[slot * 2u + 0u] = -3.402823466e+38f;
                PartialML[slot * 2u + 1u] = 0.0f;
            }
        }
        return;
    }

    const bool has_h0 = (warp < gqa);
    const bool has_h1 = GQA_GT8 && ((warp + 8u) < gqa);
    const uint32_t h0 = kv_h * gqa + warp;
    const uint32_t h1 = h0 + 8u;

    float q0[kEpl], o0[kEpl];
    float q1[kEpl1], o1[kEpl1];
    #pragma unroll
    for (uint32_t b = 0u; b < kEpl; ++b) {
        const uint32_t d = (b << 5u) + lane;
        q0[b] = has_h0 ? (Q[q_off + static_cast<std::size_t>(h0) * HD + d] * scale) : 0.0f;
        o0[b] = 0.0f;
        if constexpr (GQA_GT8) {
            q1[b] = has_h1 ? (Q[q_off + static_cast<std::size_t>(h1) * HD + d] * scale) : 0.0f;
            o1[b] = 0.0f;
        }
    }

    __shared__ uint32_t s_Ku[kHD4][32];
    __shared__ uint32_t s_V[32][kHD4];
    __shared__ float    s_zp[HD];
    __shared__ float    s_sc[HD];
    __shared__ uint32_t s_qe[NWARPS][kHD4];
    __shared__ uint32_t s_qe_lo[NWARPS][kHD4];
    __shared__ float    s_qsc[NWARPS][kEpl];
    __shared__ float    s_vsc[32][kEpl];

    const std::size_t pg_bytes = static_cast<std::size_t>(kv_kpc_page_bytes_dev(HD));
    const bool use_softcap     = (logit_softcap > 0.0f);
    const uint32_t b_o         = (lane * kEpl) >> 5u;

    float m0 = -3.402823466e+38f, l0 = 0.0f;
    float m1 = -3.402823466e+38f, l1 = 0.0f;

    for (uint32_t pg = sp_p0; pg < sp_p1; ++pg) {
        const uint32_t pt0    = kv_kpc_page_t0_dev(pg);
        const uint32_t pg_len = kv_kpc_page_len_dev(pg);
        const uint32_t tile_n = min(pg_len, max_kv - pt0);
        const uint8_t* page_ptr = K + (static_cast<std::size_t>(pg) * n_kv_heads + kv_h) * pg_bytes;
        const uint16_t* zp_p    = reinterpret_cast<const uint16_t*>(page_ptr);
        const uint16_t* sc_p    = reinterpret_cast<const uint16_t*>(page_ptr + static_cast<std::size_t>(HD) * 2u);
        const uint32_t* lo_base = reinterpret_cast<const uint32_t*>(page_ptr + static_cast<std::size_t>(HD) * 4u);
        const uint32_t* hi_base = reinterpret_cast<const uint32_t*>(page_ptr + static_cast<std::size_t>(HD) * 20u);

        for (uint32_t d = tid; d < HD; d += kThreads) {
            s_zp[d] = kv_f16_to_f32(__ldg(zp_p + d));
            s_sc[d] = (pg > 0u) ? kv_f16_to_f32(__ldg(sc_p + d)) : 0.0f;
        }
        if (pg > 0u) {
            const uint32_t g8        = lane & 3u;
            const uint32_t lane_base = (lane & ~15u) | g8;
            for (uint32_t idx = tid; idx < HD * 4u; idx += kThreads) {
                const uint32_t d    = idx >> 2u;
                const uint32_t c4   = d >> 2u;
                const uint32_t ch   = d & 3u;
                const uint32_t lo_w = __ldg(lo_base + idx);
                const uint32_t hi_w = __ldg(hi_base + (d << 1u) + (g8 >> 1u));
                const uint32_t h16 = (g8 & 1u) ? (hi_w >> 16u) : hi_w;
                uint32_t u_lo4, u_hi4;
                kv_kpc_k_unpack8_u8(lo_w, h16, u_lo4, u_hi4);
                const uint32_t a0 = kv_shfl32_u32(u_lo4, static_cast<int>(lane_base + 0u));
                const uint32_t a1 = kv_shfl32_u32(u_lo4, static_cast<int>(lane_base + 4u));
                const uint32_t a2 = kv_shfl32_u32(u_lo4, static_cast<int>(lane_base + 8u));
                const uint32_t a3 = kv_shfl32_u32(u_lo4, static_cast<int>(lane_base + 12u));
                s_Ku[c4][g8 * 8u + ch] = kv_pack_byte_ch4(a0, a1, a2, a3, ch);
                const uint32_t b0 = kv_shfl32_u32(u_hi4, static_cast<int>(lane_base + 0u));
                const uint32_t b1 = kv_shfl32_u32(u_hi4, static_cast<int>(lane_base + 4u));
                const uint32_t b2 = kv_shfl32_u32(u_hi4, static_cast<int>(lane_base + 8u));
                const uint32_t b3 = kv_shfl32_u32(u_hi4, static_cast<int>(lane_base + 12u));
                s_Ku[c4][g8 * 8u + 4u + ch] = kv_pack_byte_ch4(b0, b1, b2, b3, ch);
            }
        }

        // 1-cache-line-per-token coalesced V load directly into zero-transpose s_V[kt][w] + s_vsc[kt][b]
        for (uint32_t kt = warp; kt < tile_n; kt += NWARPS) {
            const uint32_t* vp = V + static_cast<std::size_t>((pt0 + kt) * n_kv_heads + kv_h) * kVWords;
            if constexpr (HD <= 128u) {
                const uint32_t raw = (lane < kVWords) ? __ldg(vp + lane) : 0u;
                if (lane < kVScW) {
                    const uint32_t b0 = lane << 1u;
                    if (b0 < kEpl)      s_vsc[kt][b0]      = kv_f16_to_f32(static_cast<uint16_t>(raw & 0xFFFFu));
                    if (b0 + 1u < kEpl) s_vsc[kt][b0 + 1u] = kv_f16_to_f32(static_cast<uint16_t>(raw >> 16u));
                }
                const uint32_t lo_w = kv_shfl32_u32(raw, static_cast<int>(kVScW + (lane >> 1u))) >> ((lane & 1u) * 16u);
                uint32_t hi_w = 0u;
                if constexpr (VBITS == 5u)      hi_w = kv_shfl32_u32(raw, static_cast<int>(kVScW + kVLoW + (lane >> 3u))) >> ((lane & 7u) * 4u);
                else if constexpr (VBITS == 6u) hi_w = kv_shfl32_u32(raw, static_cast<int>(kVScW + kVLoW + (lane >> 2u))) >> ((lane & 3u) * 8u);
                if (lane < kHD4) {
                    s_V[kt][lane] = kv_kpc_v_unpack4_i8<VBITS>(lo_w, hi_w);
                }
            } else {
                const uint16_t* vsc_p = reinterpret_cast<const uint16_t*>(vp);
                const uint32_t* vlo_p = vp + kVScW;
                const uint32_t* vhi_p = vlo_p + kVLoW;
                if (lane < kEpl) s_vsc[kt][lane] = kv_f16_to_f32(__ldg(vsc_p + lane));
                for (uint32_t w = lane; w < kHD4; w += 32u) {
                    const uint32_t lo_w = __ldg(vlo_p + (w >> 1u)) >> ((w & 1u) * 16u);
                    uint32_t hi_w = 0u;
                    if constexpr (VBITS == 5u)      hi_w = __ldg(vhi_p + (w >> 3u)) >> ((w & 7u) * 4u);
                    else if constexpr (VBITS == 6u) hi_w = __ldg(vhi_p + (w >> 2u)) >> ((w & 3u) * 8u);
                    s_V[kt][w] = kv_kpc_v_unpack4_i8<VBITS>(lo_w, hi_w);
                }
            }
        }
        __syncthreads();

        auto process_head = [&](const float* qv, float& m_run, float& l_run, float* o_vec) {
            float base_s = 0.0f;
            #pragma unroll
            for (uint32_t b = 0u; b < kEpl; ++b) {
                base_s = fmaf(qv[b], s_zp[(b << 5u) + lane], base_s);
            }
            base_s += kv_rht_shfl_xor32(base_s, 16);
            base_s += kv_rht_shfl_xor32(base_s, 8);
            base_s += kv_rht_shfl_xor32(base_s, 4);
            base_s += kv_rht_shfl_xor32(base_s, 2);
            base_s += kv_rht_shfl_xor32(base_s, 1);

            float sc_t = base_s;
            if (pg > 0u) {
                #pragma unroll
                for (uint32_t b = 0u; b < kEpl; ++b) {
                    const float qe = qv[b] * s_sc[(b << 5u) + lane];
                    float am = fabsf(qe);
                    am = fmaxf(am, kv_rht_shfl_xor32(am, 16));
                    am = fmaxf(am, kv_rht_shfl_xor32(am, 8));
                    am = fmaxf(am, kv_rht_shfl_xor32(am, 4));
                    am = fmaxf(am, kv_rht_shfl_xor32(am, 2));
                    am = fmaxf(am, kv_rht_shfl_xor32(am, 1));
                    const float qsc = am * (1.0f / 127.0f);
                    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    const int qhi_i = min(127, max(-127, __float2int_rn(qe * inv)));
                    const int qlo_i = min(127, max(-127, __float2int_rn((qe - static_cast<float>(qhi_i) * qsc) * (inv * 128.0f))));
                    const uint32_t qi  = static_cast<uint32_t>(qhi_i) & 0xFFu;
                    const uint32_t ql  = static_cast<uint32_t>(qlo_i) & 0xFFu;
                    const uint32_t p0  = qi | (kv_shfl32_u32(qi, static_cast<int>(lane | 1u)) << 8u);
                    const uint32_t pl  = ql | (kv_shfl32_u32(ql, static_cast<int>(lane | 1u)) << 8u);
                    const uint32_t p2  = kv_shfl32_u32(p0, static_cast<int>(lane | 2u));
                    const uint32_t pl2 = kv_shfl32_u32(pl, static_cast<int>(lane | 2u));
                    if ((lane & 3u) == 0u) {
                        s_qe[warp][(b << 3u) + (lane >> 2u)]    = p0 | (p2 << 16u);
                        s_qe_lo[warp][(b << 3u) + (lane >> 2u)] = pl | (pl2 << 16u);
                    }
                    if (lane == 0u) s_qsc[warp][b] = qsc;
                }
                kv_syncwarp32();
                #pragma unroll
                for (uint32_t b = 0u; b < kEpl; ++b) {
                    int32_t acc_h = 0, acc_l = 0;
                    const uint32_t c_base = b << 3u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t ku = s_Ku[c_base + j][lane];
                        acc_h = kv_dp4a_s8s8(s_qe[warp][c_base + j], ku, acc_h);
                        acc_l = kv_dp4a_s8s8(s_qe_lo[warp][c_base + j], ku, acc_l);
                    }
                    sc_t = fmaf(static_cast<float>(acc_h) + static_cast<float>(acc_l) * (1.0f / 128.0f),
                                s_qsc[warp][b], sc_t);
                }
            }

            const uint32_t t_abs = pt0 + lane;
            const bool t_valid = (lane < tile_n) && (t_abs >= min_kv) && (t_abs < max_kv);
            float sg = t_valid ? (use_softcap ? logit_softcap * tanhf(sc_t / logit_softcap) : sc_t) : -3.402823466e+38f;
            float mp = sg;
            mp = fmaxf(mp, kv_rht_shfl_xor32(mp, 16));
            mp = fmaxf(mp, kv_rht_shfl_xor32(mp, 8));
            mp = fmaxf(mp, kv_rht_shfl_xor32(mp, 4));
            mp = fmaxf(mp, kv_rht_shfl_xor32(mp, 2));
            mp = fmaxf(mp, kv_rht_shfl_xor32(mp, 1));
            if (mp <= -1.0e30f) return;

            const float m_new = fmaxf(m_run, mp);
            const float alpha = (m_run > -1.0e30f) ? __expf(m_run - m_new) : 0.0f;
            const float wt    = (t_valid && sg > -1.0e30f) ? __expf(sg - m_new) : 0.0f;
            float ls = wt;
            ls += kv_rht_shfl_xor32(ls, 16);
            ls += kv_rht_shfl_xor32(ls, 8);
            ls += kv_rht_shfl_xor32(ls, 4);
            ls += kv_rht_shfl_xor32(ls, 2);
            ls += kv_rht_shfl_xor32(ls, 1);
            if (alpha != 1.0f) {
                #pragma unroll
                for (uint32_t e = 0u; e < kEpl; ++e) o_vec[e] *= alpha;
            }
            m_run = m_new;
            l_run = fmaf(l_run, alpha, ls);

            // Branchless unrolled exact FP32 kv_i8x4_fma P@V!
            uint32_t kt = 0u;
            for (; kt + 4u <= tile_n; kt += 4u) {
                #pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint32_t kti = kt + u;
#if defined(__HIPCC__)
                    const float wt_k = __shfl(wt, static_cast<int>(kti), 32);
#else
                    const float wt_k = __shfl_sync(0xFFFFFFFFu, wt, static_cast<int>(kti));
#endif
                    const float c0 = wt_k * s_vsc[kti][b_o];
                    if constexpr (HD == 64u) {
                        const uint32_t vw = s_V[kti][lane >> 1u] >> ((lane & 1u) * 16u);
                        o_vec[0] = fmaf(static_cast<float>(static_cast<int8_t>(vw & 0xFFu)), c0, o_vec[0]);
                        o_vec[1] = fmaf(static_cast<float>(static_cast<int8_t>((vw >> 8u) & 0xFFu)), c0, o_vec[1]);
                    } else if constexpr (HD == 128u) {
                        kv_i8x4_fma(s_V[kti][lane], c0, o_vec[0], o_vec[1], o_vec[2], o_vec[3]);
                    } else if constexpr (HD == 256u) {
                        const uint2 v2 = *reinterpret_cast<const uint2*>(&s_V[kti][lane * 2u]);
                        kv_i8x4_fma(v2.x, c0, o_vec[0], o_vec[1], o_vec[2], o_vec[3]);
                        kv_i8x4_fma(v2.y, c0, o_vec[4], o_vec[5], o_vec[6], o_vec[7]);
                    } else {
                        const uint4 v4 = *reinterpret_cast<const uint4*>(&s_V[kti][lane * 4u]);
                        kv_i8x4_fma(v4.x, c0, o_vec[0],  o_vec[1],  o_vec[2],  o_vec[3]);
                        kv_i8x4_fma(v4.y, c0, o_vec[4],  o_vec[5],  o_vec[6],  o_vec[7]);
                        kv_i8x4_fma(v4.z, c0, o_vec[8],  o_vec[9],  o_vec[10], o_vec[11]);
                        kv_i8x4_fma(v4.w, c0, o_vec[12], o_vec[13], o_vec[14], o_vec[15]);
                    }
                }
            }
            for (; kt < tile_n; ++kt) {
#if defined(__HIPCC__)
                const float wt_k = __shfl(wt, static_cast<int>(kt), 32);
#else
                const float wt_k = __shfl_sync(0xFFFFFFFFu, wt, static_cast<int>(kt));
#endif
                const float c0 = wt_k * s_vsc[kt][b_o];
                if constexpr (HD == 64u) {
                    const uint32_t vw = s_V[kt][lane >> 1u] >> ((lane & 1u) * 16u);
                    o_vec[0] = fmaf(static_cast<float>(static_cast<int8_t>(vw & 0xFFu)), c0, o_vec[0]);
                    o_vec[1] = fmaf(static_cast<float>(static_cast<int8_t>((vw >> 8u) & 0xFFu)), c0, o_vec[1]);
                } else if constexpr (HD == 128u) {
                    kv_i8x4_fma(s_V[kt][lane], c0, o_vec[0], o_vec[1], o_vec[2], o_vec[3]);
                } else if constexpr (HD == 256u) {
                    const uint2 v2 = *reinterpret_cast<const uint2*>(&s_V[kt][lane * 2u]);
                    kv_i8x4_fma(v2.x, c0, o_vec[0], o_vec[1], o_vec[2], o_vec[3]);
                    kv_i8x4_fma(v2.y, c0, o_vec[4], o_vec[5], o_vec[6], o_vec[7]);
                } else {
                    const uint4 v4 = *reinterpret_cast<const uint4*>(&s_V[kt][lane * 4u]);
                    kv_i8x4_fma(v4.x, c0, o_vec[0],  o_vec[1],  o_vec[2],  o_vec[3]);
                    kv_i8x4_fma(v4.y, c0, o_vec[4],  o_vec[5],  o_vec[6],  o_vec[7]);
                    kv_i8x4_fma(v4.z, c0, o_vec[8],  o_vec[9],  o_vec[10], o_vec[11]);
                    kv_i8x4_fma(v4.w, c0, o_vec[12], o_vec[13], o_vec[14], o_vec[15]);
                }
            }
        };

        if (has_h0) process_head(q0, m0, l0, o0);
        if constexpr (GQA_GT8) {
            if (has_h1) process_head(q1, m1, l1, o1);
        }
        if (pg + 1u < sp_p1) __syncthreads();
    }

    if (has_h0) {
        const std::size_t slot0 = slot_off + static_cast<std::size_t>(h0) * num_splits + sp;
        if (lane == 0u) {
            PartialML[slot0 * 2u + 0u] = (l0 > 0.0f) ? m0 : -3.402823466e+38f;
            PartialML[slot0 * 2u + 1u] = l0;
        }
        #pragma unroll
        for (uint32_t e = 0u; e < kEpl; ++e) PartialO[slot0 * HD + lane * kEpl + e] = o0[e];
    }
    if constexpr (GQA_GT8) {
        if (has_h1) {
            const std::size_t slot1 = slot_off + static_cast<std::size_t>(h1) * num_splits + sp;
            if (lane == 0u) {
                PartialML[slot1 * 2u + 0u] = (l1 > 0.0f) ? m1 : -3.402823466e+38f;
                PartialML[slot1 * 2u + 1u] = l1;
            }
            #pragma unroll
            for (uint32_t e = 0u; e < kEpl; ++e) PartialO[slot1 * HD + lane * kEpl + e] = o1[e];
        }
    }
}

// 11d. CUDA SM80+ 48KB XOR-Swizzled Dual-2x-Rate FP16 TC FA2 Prefill for sk4/sk5/sk6:
//      - Zero-padding XOR-swizzled s_Q[128][HD] + s_K[32][HD] + s_V[32][HD] = 48KB at HD=128 (2 CTAs/SM, 2 barriers/page!)
//      - Magic-0x6400 half2 K/V dequant (zero I2F, zero bank conflicts, parallel 4-token V __ldg)
//      - Hoisted exact-FP32 Page-0 BOS + 2x-rate m16n8k16.f16 Phase 1 (ldmatrix.x4) & Phase 2 (ldmatrix.x4.trans)
//      - Zero register spills (__launch_bounds__(256, 2) at HD<=128) + ex2.approx.ftz.f32 online softmax!
template <uint32_t HD>
constexpr std::size_t fa2_kpc_f16_dyn_smem() noexcept {
    return ((HD <= 128u) ? (128u + 32u + 32u) : (128u + 32u)) * static_cast<std::size_t>(HD) * sizeof(uint16_t);
}

template <uint32_t HD, uint32_t G_PACK, uint32_t VBITS = 6u>
__global__ void __launch_bounds__(256, (HD <= 128u) ? 2 : 1)
k_attention_prefill_fa2_kpc(const float* __restrict__ Q,
                            const uint8_t* __restrict__ K,
                            const uint32_t* __restrict__ V,
                            float* __restrict__ O,
                            uint32_t seq_q, uint32_t seq_kv,
                            uint32_t n_heads, uint32_t n_kv_heads,
                            uint32_t pos_offset, float scale,
                            uint32_t causal, uint32_t sliding_window,
                            float logit_softcap) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(HD == 64u || HD == 128u || HD == 256u);
    static_assert(VBITS == 4u || VBITS == 5u || VBITS == 6u);
    constexpr uint32_t kBr      = 128u;
    constexpr uint32_t kHD2     = HD >> 1u;
    constexpr uint32_t kHD4     = HD >> 2u;
    constexpr uint32_t kNTiles  = HD >> 3u;
    constexpr uint32_t kGShift  = (G_PACK == 16u) ? 4u : ((G_PACK == 8u) ? 3u : ((G_PACK == 4u) ? 2u : 0u));
    constexpr uint32_t kGMask   = G_PACK - 1u;
    constexpr uint32_t kQPerBlk = kBr >> kGShift;
    constexpr bool     kAliasV  = (HD >= 256u);
    constexpr int32_t  kHalf    = (1 << (VBITS - 1u));
    constexpr uint32_t kVScW    = ((((HD + 31u) >> 5u) * 2u) + 3u) >> 2u;
    constexpr uint32_t kVLoW    = (((HD + 1u) >> 1u) + 3u) >> 2u;
    constexpr uint32_t kVHiW    = (VBITS == 4u) ? 0u : ((VBITS == 5u) ? ((HD + 31u) >> 5u) : ((HD + 15u) >> 4u));
    constexpr uint32_t kVWords  = kVScW + kVLoW + kVHiW;
    constexpr std::size_t kPgBytes = static_cast<std::size_t>(HD) * 28u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2u;
    const uint32_t tig  = lane & 3u;

    const uint32_t q0     = blockIdx.x * kQPerBlk;
    const uint32_t gqa    = n_heads / n_kv_heads;
    const uint32_t g_grps = (G_PACK == 1u) ? gqa : (gqa >> kGShift);
    const uint32_t kv_h   = (G_PACK == 1u) ? (blockIdx.y / gqa) : (blockIdx.y / g_grps);
    const uint32_t hg     = (G_PACK == 1u) ? (blockIdx.y % gqa) : (blockIdx.y % g_grps);
    const uint32_t h_base = kv_h * gqa + ((G_PACK == 1u) ? hg : (hg << kGShift));
    if (q0 >= seq_q || kv_h >= n_kv_heads) return;

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    half*  s_Q    = reinterpret_cast<half*>(dyn_smem);
    half*  s_K    = s_Q + static_cast<std::size_t>(kBr) * HD;
    half*  s_V    = kAliasV ? s_K : (s_K + static_cast<std::size_t>(32u) * HD);
    half2* s_Q_h2 = reinterpret_cast<half2*>(s_Q);
    half2* s_K_h2 = reinterpret_cast<half2*>(s_K);
    half2* s_V_h2 = reinterpret_cast<half2*>(s_V);

    constexpr float kLog2E = 1.4426950408889634f;
    const bool use_softcap = (logit_softcap > 0.0f);
    const float q_pre_sc   = (use_softcap ? scale : (scale * kLog2E)) * 0.25f;

    // 1. Load pre-scaled Q[128][HD] -> XOR-swizzled s_Q[128][HD]
    {
        for (uint32_t r = warp; r < kBr; r += 8u) {
            const uint32_t tq = q0 + (r >> kGShift);
            const uint32_t h  = h_base + (r & kGMask);
            const uint32_t swz_p = (r & 7u) << 2u;
            half2* dst_r = s_Q_h2 + r * kHD2;
            if (tq < seq_q) {
                const float2* qp = reinterpret_cast<const float2*>(
                    Q + (static_cast<std::size_t>(tq) * n_heads + h) * HD);
                #pragma unroll
                for (uint32_t p = lane; p < kHD2; p += 32u) {
                    const float2 f2 = qp[p];
                    dst_r[p ^ swz_p] = __floats2half2_rn(f2.x * q_pre_sc, f2.y * q_pre_sc);
                }
            } else {
                const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (uint32_t p = lane; p < kHD2; p += 32u) dst_r[p ^ swz_p] = z2;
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

    const uint32_t p_beg = (wg_max_kv > wg_min_kv) ? kv_kpc_tok_page_dev(wg_min_kv) : 0u;
    const uint32_t p_end = (wg_max_kv > wg_min_kv) ? (kv_kpc_tok_page_dev(wg_max_kv - 1u) + 1u) : 0u;

    const uint32_t m_base_w = warp * 16u;
    const uint32_t a_ld_row = m_base_w + (lane & 15u);
    const uint32_t a_swz    = (a_ld_row & 7u) << 3u;
    const uint32_t a_ld_col = (lane >> 4u) << 3u;
    const uint32_t k_row_x4 = ((lane >> 4u) << 3u) + (lane & 7u);
    const uint32_t k_swz_x4 = (k_row_x4 & 7u) << 3u;
    const uint32_t k_col_x4 = ((lane >> 3u) & 1u) << 3u;

    constexpr uint32_t kF16Magic1024 = 0x64006400u;
    const half2 h_m1024  = __float2half2_rn(-1024.0f);
    const half2 h_mvbias = __float2half2_rn(-1024.0f - static_cast<float>(kHalf));
    const std::size_t v_step = static_cast<std::size_t>(n_kv_heads) * kVWords;

    // Unpack pre-fetched 4-token V registers into zero-bank-conflict XOR-swizzled s_V[32][HD] via STS.64!
    auto unpack_v_regs = [&](const uint32_t raw[4], uint32_t tile_n_v, bool full32) {
        const uint32_t kt0    = warp << 2u;
        const uint32_t b32    = lane >> 3u;
        const int      sw_i   = static_cast<int>(b32 >> 1u);
        const uint32_t sh_s   = (b32 & 1u) * 16u;
        const int      lo_src = static_cast<int>(kVScW + (lane >> 1u));
        const uint32_t lo_sh  = (lane & 1u) * 16u;
        const uint32_t p0     = lane << 1u;
        #pragma unroll
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint32_t kt    = kt0 + t;
            const uint32_t swz_p = (kt & 7u) << 2u;
            half2* dst_r         = s_V_h2 + kt * kHD2;
            const uint32_t s_u   = (__shfl_sync(0xFFFFFFFFu, raw[t], sw_i) >> sh_s) & 0xFFFFu;
            const uint32_t sc2_u = s_u | (s_u << 16u);
            const half2 sc2      = *reinterpret_cast<const half2*>(&sc2_u);
            const uint32_t lo_w  = __shfl_sync(0xFFFFFFFFu, raw[t], lo_src) >> lo_sh;
            uint32_t hi_w = 0u;
            if constexpr (VBITS == 5u)      hi_w = __shfl_sync(0xFFFFFFFFu, raw[t], static_cast<int>(kVScW + kVLoW + (lane >> 3u))) >> ((lane & 7u) * 4u);
            else if constexpr (VBITS == 6u) hi_w = __shfl_sync(0xFFFFFFFFu, raw[t], static_cast<int>(kVScW + kVLoW + (lane >> 2u))) >> ((lane & 3u) * 8u);
            if (lane < kHD4) {
                uint2 st_val = make_uint2(0u, 0u);
                if (full32 || kt < tile_n_v) {
                    uint32_t m01 = kF16Magic1024 | (lo_w & 0x0Fu) | ((lo_w & 0xF0u) << 12u);
                    uint32_t m23 = kF16Magic1024 | ((lo_w >> 8u) & 0x0Fu) | ((lo_w & 0xF000u) << 4u);
                    if constexpr (VBITS == 5u) {
                        m01 |= ((hi_w & 0x01u) << 4u) | ((hi_w & 0x02u) << 19u);
                        m23 |= ((hi_w & 0x04u) << 2u) | ((hi_w & 0x08u) << 17u);
                    } else if constexpr (VBITS == 6u) {
                        m01 |= ((hi_w & 0x03u) << 4u) | ((hi_w & 0x0Cu) << 18u);
                        m23 |= (hi_w & 0x30u) | ((hi_w & 0xC0u) << 14u);
                    }
                    const half2 hv01 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&m01), h_mvbias), sc2);
                    const half2 hv23 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&m23), h_mvbias), sc2);
                    st_val = make_uint2(*reinterpret_cast<const uint32_t*>(&hv01),
                                        *reinterpret_cast<const uint32_t*>(&hv23));
                }
                *reinterpret_cast<uint2*>(dst_r + (p0 ^ swz_p)) = st_val;
            }
        }
    };

    auto load_v_par = [&](uint32_t t0_v, uint32_t tile_n_v, bool full32) {
        const uint32_t kt0 = warp << 2u;
        if constexpr (HD <= 128u) {
            const std::size_t vb0 = static_cast<std::size_t>((t0_v + kt0) * n_kv_heads + kv_h) * kVWords;
            const uint32_t raw[4] = {
                ((full32 || (kt0 + 0u) < tile_n_v) && lane < kVWords) ? __ldg(V + vb0 + 0u * v_step + lane) : 0u,
                ((full32 || (kt0 + 1u) < tile_n_v) && lane < kVWords) ? __ldg(V + vb0 + 1u * v_step + lane) : 0u,
                ((full32 || (kt0 + 2u) < tile_n_v) && lane < kVWords) ? __ldg(V + vb0 + 2u * v_step + lane) : 0u,
                ((full32 || (kt0 + 3u) < tile_n_v) && lane < kVWords) ? __ldg(V + vb0 + 3u * v_step + lane) : 0u
            };
            unpack_v_regs(raw, tile_n_v, full32);
        } else {
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint32_t kt    = kt0 + t;
                const uint32_t swz_p = (kt & 7u) << 2u;
                half2* dst_r         = s_V_h2 + kt * kHD2;
                if (full32 || kt < tile_n_v) {
                    const uint32_t* vp    = V + static_cast<std::size_t>((t0_v + kt) * n_kv_heads + kv_h) * kVWords;
                    const uint16_t* vsc_p = reinterpret_cast<const uint16_t*>(vp);
                    const uint32_t* vlo_p = vp + kVScW;
                    const uint32_t* vhi_p = vlo_p + kVLoW;
                    #pragma unroll
                    for (uint32_t w = lane; w < kHD4; w += 32u) {
                        const uint32_t s_u   = __ldg(vsc_p + (w >> 3u));
                        const uint32_t sc2_u = s_u | (s_u << 16u);
                        const half2 sc2      = *reinterpret_cast<const half2*>(&sc2_u);
                        const uint32_t lo_w  = __ldg(vlo_p + (w >> 1u)) >> ((w & 1u) * 16u);
                        uint32_t hi_w = 0u;
                        if constexpr (VBITS == 5u)      hi_w = __ldg(vhi_p + (w >> 3u)) >> ((w & 7u) * 4u);
                        else if constexpr (VBITS == 6u) hi_w = __ldg(vhi_p + (w >> 2u)) >> ((w & 3u) * 8u);
                        uint32_t m01 = kF16Magic1024 | (lo_w & 0x0Fu) | ((lo_w & 0xF0u) << 12u);
                        uint32_t m23 = kF16Magic1024 | ((lo_w >> 8u) & 0x0Fu) | ((lo_w & 0xF000u) << 4u);
                        if constexpr (VBITS == 5u) {
                            m01 |= ((hi_w & 0x01u) << 4u) | ((hi_w & 0x02u) << 19u);
                            m23 |= ((hi_w & 0x04u) << 2u) | ((hi_w & 0x08u) << 17u);
                        } else if constexpr (VBITS == 6u) {
                            m01 |= ((hi_w & 0x03u) << 4u) | ((hi_w & 0x0Cu) << 18u);
                            m23 |= (hi_w & 0x30u) | ((hi_w & 0xC0u) << 14u);
                        }
                        const half2 hv01 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&m01), h_mvbias), sc2);
                        const half2 hv23 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&m23), h_mvbias), sc2);
                        const uint32_t p0 = w << 1u;
                        *reinterpret_cast<uint2*>(dst_r + (p0 ^ swz_p)) = make_uint2(
                            *reinterpret_cast<const uint32_t*>(&hv01),
                            *reinterpret_cast<const uint32_t*>(&hv23));
                    }
                } else {
                    #pragma unroll
                    for (uint32_t w = lane; w < kHD4; w += 32u) {
                        *reinterpret_cast<uint2*>(dst_r + ((w << 1u) ^ swz_p)) = make_uint2(0u, 0u);
                    }
                }
            }
        }
    };

    // Hoisted Page-0 BOS (exact FP32 m16n8k16 Phase 1 -> zero overflow/rounding on BOS sink!)
    // o_acc is maintained at 0.5x scale across Page-0 BOS + hot loop (scaled by 2.0/l in epilogue).
    // When !use_softcap, m0/m1 stay in 0.25x log2 units to fuse *4.0f and -1.0f into 1 FFMA per score!
    if (p_beg == 0u && p_end > 0u) {
        const uint32_t* zp2_p = reinterpret_cast<const uint32_t*>(K + static_cast<std::size_t>(kv_h) * kPgBytes);
        if (tid < kHD2) {
            const uint32_t z2u = __ldg(zp2_p + tid);
            s_K_h2[tid] = *reinterpret_cast<const half2*>(&z2u);
        }
        const half2 zero2 = __floats2half2_rn(0.0f, 0.0f);
        for (uint32_t idx = tid; idx < 7u * kHD2; idx += 256u) {
            const uint32_t r = 1u + idx / kHD2;
            const uint32_t p = idx % kHD2;
            s_K_h2[r * kHD2 + (p ^ ((r & 7u) << 2u))] = zero2;
        }
        if constexpr (!kAliasV) load_v_par(0u, 1u, false);
        __syncthreads();

        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        #pragma unroll
        for (uint32_t kk = 0u; kk < HD; kk += 16u) {
            uint32_t a0, a1, a2, a3, b0, b1;
            fa2_ldmatrix_x4(a0, a1, a2, a3, s_Q + a_ld_row * HD + ((kk + a_ld_col) ^ a_swz));
            fa2_ldmatrix_x2(b0, b1, s_K + (lane & 7u) * HD + ((kk + k_col_x4) ^ ((lane & 7u) << 3u)));
            fa2_mma_m16n8k16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1);
        }
        if (use_softcap) { s00 *= 4.0f; s02 *= 4.0f; }

        const uint32_t r0_w    = m_base_w + grp;
        const uint32_t r1_w    = r0_w + 8u;
        const uint32_t tq0     = q0 + (r0_w >> kGShift);
        const uint32_t tq1     = q0 + (r1_w >> kGShift);
        const uint32_t max_kv0 = causal ? min(seq_kv, pos_offset + tq0 + 1u) : seq_kv;
        const uint32_t max_kv1 = causal ? min(seq_kv, pos_offset + tq1 + 1u) : seq_kv;
        const uint32_t min_kv0 = (sliding_window > 0u && max_kv0 > sliding_window) ? (max_kv0 - sliding_window) : 0u;
        const uint32_t min_kv1 = (sliding_window > 0u && max_kv1 > sliding_window) ? (max_kv1 - sliding_window) : 0u;
        const bool a00 = (tig == 0u) && (tq0 < seq_q) && (0u >= min_kv0) && (0u < max_kv0);
        const bool a10 = (tig == 0u) && (tq1 < seq_q) && (0u >= min_kv1) && (0u < max_kv1);
        const float sv0 = a00 ? (use_softcap ? logit_softcap * tanhf(s00 / logit_softcap) : s00) : -1.0e32f;
        const float sv1 = a10 ? (use_softcap ? logit_softcap * tanhf(s02 / logit_softcap) : s02) : -1.0e32f;
        const float rm0 = __shfl_sync(0xFFFFFFFFu, sv0, static_cast<int>(grp << 2u));
        const float rm1 = __shfl_sync(0xFFFFFFFFu, sv1, static_cast<int>(grp << 2u));
        uint32_t p0_0 = 0u, p1_0 = 0u;
        if (rm0 > -1.0e30f) { m0 = rm0; l0 = 1.0f; p0_0 = (tig == 0u) ? fa2_pack_f2_to_h2(0.5f, 0.0f) : 0u; }
        if (rm1 > -1.0e30f) { m1 = rm1; l1 = 1.0f; p1_0 = (tig == 0u) ? fa2_pack_f2_to_h2(0.5f, 0.0f) : 0u; }

        if constexpr (kAliasV) {
            __syncthreads();
            load_v_par(0u, 1u, false);
            __syncthreads();
        }
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            const uint32_t vr = lane & 15u;
            uint32_t b0, b1;
            fa2_ldmatrix_x2_trans(b0, b1, s_V + vr * HD + ((nt * 8u) ^ ((vr & 7u) << 3u)));
            uint32_t h01 = 0u, h23 = 0u;
            fa2_mma_m16n8k16_f16(h01, h23, p0_0, p1_0, 0u, 0u, b0, b1);
            const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&h01));
            const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&h23));
            o_acc[nt][0] = f01.x; o_acc[nt][1] = f01.y;
            o_acc[nt][2] = f23.x; o_acc[nt][3] = f23.y;
        }
        if (1u < p_end) __syncthreads();
    }

    // Hot interior loop: pg >= 1 ONLY (2 barriers/page at HD<=128, 0 spills!)
    for (uint32_t pg = max(p_beg, 1u); pg < p_end; ++pg) {
        const uint32_t t0     = 1u + ((pg - 1u) << 5u);
        const uint32_t tile_n = min(32u, wg_max_kv - t0);
        const bool full32     = (tile_n == 32u);

        // Pre-issue V DRAM loads so they overlap completely with K load + SWAR unpack!
        uint32_t v_raw[4];
        if constexpr (!kAliasV && HD <= 128u) {
            const uint32_t kt0    = warp << 2u;
            const std::size_t vb0 = static_cast<std::size_t>((t0 + kt0) * n_kv_heads + kv_h) * kVWords;
            v_raw[0] = ((full32 || (kt0 + 0u) < tile_n) && lane < kVWords) ? __ldg(V + vb0 + 0u * v_step + lane) : 0u;
            v_raw[1] = ((full32 || (kt0 + 1u) < tile_n) && lane < kVWords) ? __ldg(V + vb0 + 1u * v_step + lane) : 0u;
            v_raw[2] = ((full32 || (kt0 + 2u) < tile_n) && lane < kVWords) ? __ldg(V + vb0 + 2u * v_step + lane) : 0u;
            v_raw[3] = ((full32 || (kt0 + 3u) < tile_n) && lane < kVWords) ? __ldg(V + vb0 + 3u * v_step + lane) : 0u;
        }

        // 2a. Zero-shuffle (p, g8) SWAR + magic-0x6400 half2 K load into XOR-swizzled s_K[32][HD] (0 bank conflicts!)
        {
            const uint8_t* page_ptr  = K + (static_cast<std::size_t>(pg) * n_kv_heads + kv_h) * kPgBytes;
            const uint32_t* zp2_p    = reinterpret_cast<const uint32_t*>(page_ptr);
            const uint32_t* sc2_p    = reinterpret_cast<const uint32_t*>(page_ptr + static_cast<std::size_t>(HD) * 2u);
            const uint32_t* lo_base  = reinterpret_cast<const uint32_t*>(page_ptr + static_cast<std::size_t>(HD) * 4u);
            const uint32_t* hi_base  = reinterpret_cast<const uint32_t*>(page_ptr + static_cast<std::size_t>(HD) * 20u);
            const uint32_t g8        = tid & 3u;
            const uint32_t s0        = g8 << 3u;
            const uint32_t rot       = g8 << 1u;
            const half2 zero2        = __floats2half2_rn(0.0f, 0.0f);
            #pragma unroll
            for (uint32_t idx = tid; idx < kHD2 * 4u; idx += 256u) {
                const uint32_t p     = idx >> 2u;
                const uint32_t zp2_u = __ldg(zp2_p + p);
                const uint32_t sc2_u = __ldg(sc2_p + p);
                const uint32_t lo_ev = __ldg(lo_base + (p << 3u) + g8);
                const uint32_t lo_od = __ldg(lo_base + (p << 3u) + 4u + g8);
                const uint32_t hi_ev = __ldg(hi_base + (p << 2u) + (g8 >> 1u));
                const uint32_t hi_od = __ldg(hi_base + (p << 2u) + 2u + (g8 >> 1u));
                const half2 zp2 = *reinterpret_cast<const half2*>(&zp2_u);
                const half2 sc2 = *reinterpret_cast<const half2*>(&sc2_u);
                uint32_t u_ev0, u_ev1, u_od0, u_od1;
                kv_kpc_k_unpack8_u8(lo_ev, (g8 & 1u) ? (hi_ev >> 16u) : hi_ev, u_ev0, u_ev1);
                kv_kpc_k_unpack8_u8(lo_od, (g8 & 1u) ? (hi_od >> 16u) : hi_od, u_od0, u_od1);
                uint32_t a_ev = (g8 & 2u) ? u_ev1 : u_ev0;
                uint32_t b_ev = (g8 & 2u) ? u_ev0 : u_ev1;
                uint32_t a_od = (g8 & 2u) ? u_od1 : u_od0;
                uint32_t b_od = (g8 & 2u) ? u_od0 : u_od1;
                if (g8 & 1u) {
                    const uint32_t te = __funnelshift_r(a_ev, b_ev, 16u);
                    b_ev = __funnelshift_r(b_ev, a_ev, 16u);
                    a_ev = te;
                    const uint32_t to = __funnelshift_r(a_od, b_od, 16u);
                    b_od = __funnelshift_r(b_od, a_od, 16u);
                    a_od = to;
                }
                const uint32_t p01 = __byte_perm(a_ev, a_od, 0x5140u);
                const uint32_t p23 = __byte_perm(a_ev, a_od, 0x7362u);
                const uint32_t p45 = __byte_perm(b_ev, b_od, 0x5140u);
                const uint32_t p67 = __byte_perm(b_ev, b_od, 0x7362u);
                auto emit_k = [&](uint32_t j, uint32_t pr, uint32_t sel) {
                    const uint32_t slot = s0 + ((j + rot) & 7u);
                    half2 hv = zero2;
                    if (full32 || slot < tile_n) {
                        const uint32_t m_u = __byte_perm(pr, kF16Magic1024, sel);
                        hv = __hfma2(__hadd2(*reinterpret_cast<const half2*>(&m_u), h_m1024), sc2, zp2);
                    }
                    s_K_h2[slot * kHD2 + (p ^ ((slot & 7u) << 2u))] = hv;
                };
                emit_k(0u, p01, 0x5150u); emit_k(1u, p01, 0x5352u);
                emit_k(2u, p23, 0x5150u); emit_k(3u, p23, 0x5352u);
                emit_k(4u, p45, 0x5150u); emit_k(5u, p45, 0x5352u);
                emit_k(6u, p67, 0x5150u); emit_k(7u, p67, 0x5352u);
            }
        }
        if constexpr (!kAliasV) {
            if constexpr (HD <= 128u) unpack_v_regs(v_raw, tile_n, full32);
            else                      load_v_par(t0, tile_n, full32);
        }
        __syncthreads();

        // 2b. 2x-rate FP16 TC Phase 1 Q@K^T using ldmatrix.x4
        uint32_t sh0[4] = {0u, 0u, 0u, 0u}, sh1[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (uint32_t kk = 0u; kk < HD; kk += 16u) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            fa2_ldmatrix_x4(a0, a1, a2, a3, s_Q + a_ld_row * HD + ((kk + a_ld_col) ^ a_swz));
            fa2_ldmatrix_x4(b0, b1, b2, b3, s_K + (0u  + k_row_x4) * HD + ((kk + k_col_x4) ^ k_swz_x4));
            fa2_mma_m16n8k16_f16(sh0[0], sh1[0], a0, a1, a2, a3, b0, b1);
            fa2_mma_m16n8k16_f16(sh0[1], sh1[1], a0, a1, a2, a3, b2, b3);
            fa2_ldmatrix_x4(b0, b1, b2, b3, s_K + (16u + k_row_x4) * HD + ((kk + k_col_x4) ^ k_swz_x4));
            fa2_mma_m16n8k16_f16(sh0[2], sh1[2], a0, a1, a2, a3, b0, b1);
            fa2_mma_m16n8k16_f16(sh0[3], sh1[3], a0, a1, a2, a3, b2, b3);
        }
        float s[4][4];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&sh0[nt]));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&sh1[nt]));
            s[nt][0] = f0.x; s[nt][1] = f0.y;
            s[nt][2] = f1.x; s[nt][3] = f1.y;
        }

        // 2c. Branchless fused-scale online softmax -> pack half2 P registers (0.5x scale baked into exp2 bias!)
        const bool tile_unmasked = full32 && (t0 >= wg_min_kv) && (q0 + kQPerBlk <= seq_q) && !use_softcap &&
            (!causal || (t0 + 32u <= pos_offset + q0 + 1u)) &&
            (sliding_window == 0u || (pos_offset + q_last + 1u <= sliding_window) ||
             (t0 >= pos_offset + q_last + 1u - sliding_window));

        float rmax0 = -1.0e32f;
        float rmax1 = -1.0e32f;
        if (tile_unmasked) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                rmax0 = fmaxf(rmax0, fmaxf(s[nt][0], s[nt][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
            const uint32_t r0_w    = m_base_w + grp;
            const uint32_t r1_w    = r0_w + 8u;
            const uint32_t tq0     = q0 + (r0_w >> kGShift);
            const uint32_t tq1     = q0 + (r1_w >> kGShift);
            const uint32_t max_kv0 = causal ? min(seq_kv, pos_offset + tq0 + 1u) : seq_kv;
            const uint32_t max_kv1 = causal ? min(seq_kv, pos_offset + tq1 + 1u) : seq_kv;
            const uint32_t min_kv0 = (sliding_window > 0u && max_kv0 > sliding_window) ? (max_kv0 - sliding_window) : 0u;
            const uint32_t min_kv1 = (sliding_window > 0u && max_kv1 > sliding_window) ? (max_kv1 - sliding_window) : 0u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t c0  = nt * 8u + (tig << 1u);
                const uint32_t c1  = c0 + 1u;
                const uint32_t tk0 = t0 + c0;
                const uint32_t tk1 = t0 + c1;
                const bool act00 = (tq0 < seq_q) && (c0 < tile_n) && (tk0 >= min_kv0) && (tk0 < max_kv0);
                const bool act01 = (tq0 < seq_q) && (c1 < tile_n) && (tk1 >= min_kv0) && (tk1 < max_kv0);
                const bool act10 = (tq1 < seq_q) && (c0 < tile_n) && (tk0 >= min_kv1) && (tk0 < max_kv1);
                const bool act11 = (tq1 < seq_q) && (c1 < tile_n) && (tk1 >= min_kv1) && (tk1 < max_kv1);
                s[nt][0] = act00 ? (use_softcap ? logit_softcap * tanhf((s[nt][0] * 4.0f) / logit_softcap) : s[nt][0]) : -1.0e32f;
                s[nt][1] = act01 ? (use_softcap ? logit_softcap * tanhf((s[nt][1] * 4.0f) / logit_softcap) : s[nt][1]) : -1.0e32f;
                s[nt][2] = act10 ? (use_softcap ? logit_softcap * tanhf((s[nt][2] * 4.0f) / logit_softcap) : s[nt][2]) : -1.0e32f;
                s[nt][3] = act11 ? (use_softcap ? logit_softcap * tanhf((s[nt][3] * 4.0f) / logit_softcap) : s[nt][3]) : -1.0e32f;
                rmax0 = fmaxf(rmax0, fmaxf(s[nt][0], s[nt][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s[nt][2], s[nt][3]));
            }
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float a0_scale = 1.0f, a1_scale = 1.0f;
        uint32_t p0_h2[4] = {0u, 0u, 0u, 0u}, p1_h2[4] = {0u, 0u, 0u, 0u};
        if (!use_softcap) {
            {
                float rsum_h = 0.0f;
                if (rmax0 > -1.0e30f) {
                    const float m_new = fmaxf(m0, rmax0);
                    a0_scale = (m0 > -1.0e30f) ? fa2_fast_exp2f(4.0f * (m0 - m_new)) : 0.0f;
                    const float neg_4m_bias = fmaf(-4.0f, m_new, -1.0f);
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        const float p0 = fa2_fast_exp2f(fmaf(s[nt][0], 4.0f, neg_4m_bias));
                        const float p1 = fa2_fast_exp2f(fmaf(s[nt][1], 4.0f, neg_4m_bias));
                        rsum_h += p0 + p1;
                        p0_h2[nt] = fa2_pack_f2_to_h2(p0, p1);
                    }
                    m0 = m_new;
                }
                rsum_h += __shfl_xor_sync(0xFFFFFFFFu, rsum_h, 1);
                rsum_h += __shfl_xor_sync(0xFFFFFFFFu, rsum_h, 2);
                if (rmax0 > -1.0e30f) l0 = fmaf(l0, a0_scale, rsum_h * 2.0f);
            }
            {
                float rsum_h = 0.0f;
                if (rmax1 > -1.0e30f) {
                    const float m_new = fmaxf(m1, rmax1);
                    a1_scale = (m1 > -1.0e30f) ? fa2_fast_exp2f(4.0f * (m1 - m_new)) : 0.0f;
                    const float neg_4m_bias = fmaf(-4.0f, m_new, -1.0f);
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        const float p0 = fa2_fast_exp2f(fmaf(s[nt][2], 4.0f, neg_4m_bias));
                        const float p1 = fa2_fast_exp2f(fmaf(s[nt][3], 4.0f, neg_4m_bias));
                        rsum_h += p0 + p1;
                        p1_h2[nt] = fa2_pack_f2_to_h2(p0, p1);
                    }
                    m1 = m_new;
                }
                rsum_h += __shfl_xor_sync(0xFFFFFFFFu, rsum_h, 1);
                rsum_h += __shfl_xor_sync(0xFFFFFFFFu, rsum_h, 2);
                if (rmax1 > -1.0e30f) l1 = fmaf(l1, a1_scale, rsum_h * 2.0f);
            }
        } else {
            {
                float rsum = 0.0f;
                if (rmax0 > -1.0e30f) {
                    const float m_new = fmaxf(m0, rmax0);
                    a0_scale = (m0 > -1.0e30f) ? __expf(m0 - m_new) : 0.0f;
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        const float p0 = (s[nt][0] > -1.0e30f) ? __expf(s[nt][0] - m_new) : 0.0f;
                        const float p1 = (s[nt][1] > -1.0e30f) ? __expf(s[nt][1] - m_new) : 0.0f;
                        rsum += p0 + p1;
                        p0_h2[nt] = fa2_pack_f2_to_h2(p0 * 0.5f, p1 * 0.5f);
                    }
                    m0 = m_new;
                }
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                if (rmax0 > -1.0e30f) l0 = fmaf(l0, a0_scale, rsum);
            }
            {
                float rsum = 0.0f;
                if (rmax1 > -1.0e30f) {
                    const float m_new = fmaxf(m1, rmax1);
                    a1_scale = (m1 > -1.0e30f) ? __expf(m1 - m_new) : 0.0f;
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        const float p0 = (s[nt][2] > -1.0e30f) ? __expf(s[nt][2] - m_new) : 0.0f;
                        const float p1 = (s[nt][3] > -1.0e30f) ? __expf(s[nt][3] - m_new) : 0.0f;
                        rsum += p0 + p1;
                        p1_h2[nt] = fa2_pack_f2_to_h2(p0 * 0.5f, p1 * 0.5f);
                    }
                    m1 = m_new;
                }
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                if (rmax1 > -1.0e30f) l1 = fmaf(l1, a1_scale, rsum);
            }
        }
        if (a0_scale != 1.0f) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) { o_acc[nt][0] *= a0_scale; o_acc[nt][1] *= a0_scale; }
        }
        if (a1_scale != 1.0f) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < kNTiles; ++nt) { o_acc[nt][2] *= a1_scale; o_acc[nt][3] *= a1_scale; }
        }

        if constexpr (kAliasV) {
            __syncthreads();
            load_v_par(t0, tile_n, full32);
            __syncthreads();
        }

        // 2d. Software-pipelined 2x-rate FP16 TC Phase 2 P@V via ldmatrix.x4.trans directly on s_V[32][HD]!
        const uint32_t v_swz_r = (lane & 7u) << 3u;
        auto ld_v_tile = [&](uint32_t nt_i, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
            fa2_ldmatrix_x4_trans(r0, r1, r2, r3, s_V + lane * HD + ((nt_i * 8u) ^ v_swz_r));
        };
        uint32_t b0, b1, b2, b3;
        ld_v_tile(0u, b0, b1, b2, b3);
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            uint32_t nb0 = 0u, nb1 = 0u, nb2 = 0u, nb3 = 0u;
            if (nt + 1u < kNTiles) ld_v_tile(nt + 1u, nb0, nb1, nb2, nb3);
            uint32_t h01 = 0u, h23 = 0u;
            fa2_mma_m16n8k16_f16(h01, h23, p0_h2[0], p1_h2[0], p0_h2[1], p1_h2[1], b0, b1);
            if (full32 || tile_n > 16u) {
                fa2_mma_m16n8k16_f16(h01, h23, p0_h2[2], p1_h2[2], p0_h2[3], p1_h2[3], b2, b3);
            }
            const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&h01));
            const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&h23));
            o_acc[nt][0] += f01.x;
            o_acc[nt][1] += f01.y;
            o_acc[nt][2] += f23.x;
            o_acc[nt][3] += f23.y;
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
        }
        if (pg + 1u < p_end) __syncthreads();
    }

    kv_rht_mma_epilogue_inv<kNTiles, 32u>(o_acc, 0u, tig);

    const uint32_t r0_w = m_base_w + grp;
    const uint32_t r1_w = r0_w + 8u;
    const uint32_t tq0  = q0 + (r0_w >> kGShift);
    const uint32_t tq1  = q0 + (r1_w >> kGShift);
    const uint32_t h0   = h_base + (r0_w & kGMask);
    const uint32_t h1   = h_base + (r1_w & kGMask);
    const float inv_l0  = (l0 > 0.0f) ? (2.0f / l0) : 0.0f;
    const float inv_l1  = (l1 > 0.0f) ? (2.0f / l1) : 0.0f;

    if (tq0 < seq_q) {
        float* o0 = O + (static_cast<std::size_t>(tq0) * n_heads + h0) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            *reinterpret_cast<float2*>(o0 + nt * 8u + (tig << 1u)) =
                make_float2(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        }
    }
    if (tq1 < seq_q) {
        float* o1 = O + (static_cast<std::size_t>(tq1) * n_heads + h1) * HD;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kNTiles; ++nt) {
            *reinterpret_cast<float2*>(o1 + nt * 8u + (tig << 1u)) =
                make_float2(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O;
    (void)seq_q; (void)seq_kv; (void)n_heads; (void)n_kv_heads;
    (void)pos_offset; (void)scale; (void)causal; (void)sliding_window;
    (void)logit_softcap;
#endif
}

// 11e. Portable CUDA/HIP FP32 KPC Prefill (HIP RDNA3/CDNA, CUDA pre-SM80, HD=512 / generic HD).
template <uint32_t VBITS>
__global__ void k_attention_kpc_prefill_f32(const float* __restrict__ Q,
                                            const uint8_t* __restrict__ K,
                                            const uint32_t* __restrict__ V,
                                            float* __restrict__ O,
                                            uint32_t seq_q, uint32_t seq_kv,
                                            uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                            uint32_t pos_offset, float scale,
                                            uint32_t causal, uint32_t sliding_window,
                                            float logit_softcap) {
    static_assert(VBITS == 4u || VBITS == 5u || VBITS == 6u);
    constexpr uint32_t kKvDt = (VBITS == 4u) ? 21u : ((VBITS == 5u) ? 22u : 23u);
    constexpr int      kHalf = (1 << (VBITS - 1u));

    const uint32_t tq = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    if (tq >= seq_q || h >= n_heads) return;

    __shared__ float s_q[512];
    __shared__ float s_o[512];
    const uint32_t lane = threadIdx.x;

    const float* q_ptr = Q + (static_cast<std::size_t>(tq) * n_heads + h) * head_dim;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        s_q[d] = q_ptr[d] * scale;
        s_o[d] = 0.0f;
    }
    __syncthreads();

    const uint32_t gqa    = n_heads / n_kv_heads;
    const uint32_t kv_h   = h / gqa;
    const uint32_t max_kv = causal ? min(seq_kv, pos_offset + tq + 1u) : seq_kv;
    const uint32_t min_kv = (sliding_window > 0u && max_kv > sliding_window) ? (max_kv - sliding_window) : 0u;
    const uint32_t p_start = (max_kv > min_kv) ? kv_kpc_tok_page_dev(min_kv) : 0u;
    const uint32_t p_end   = (max_kv > min_kv) ? (kv_kpc_tok_page_dev(max_kv - 1u) + 1u) : 0u;

    const std::size_t pg_bytes = static_cast<std::size_t>(kv_kpc_page_bytes_dev(head_dim));
    const uint32_t h_words_v   = kv_head_words_dev(kKvDt, head_dim);
    const uint32_t v_sc_w      = ((((head_dim + 31u) >> 5u) * 2u) + 3u) >> 2u;
    const uint32_t v_lo_w      = (((head_dim + 1u) >> 1u) + 3u) >> 2u;
    const bool use_softcap     = (logit_softcap > 0.0f);

    const uint32_t lo_word_idx = lane >> 3u;
    const uint32_t lo_shift    = (lane & 7u) * 4u;
    const uint32_t hi2_word    = lane >> 4u;
    const uint32_t hi2_shift   = (lane & 15u) * 2u;

    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;

    for (uint32_t pg = p_start; pg < p_end; ++pg) {
        const uint32_t pt0    = kv_kpc_page_t0_dev(pg);
        const uint32_t pg_len = kv_kpc_page_len_dev(pg);
        const uint8_t* page_ptr = K + (static_cast<std::size_t>(pg) * n_kv_heads + kv_h) * pg_bytes;
        const uint16_t* zp_p    = reinterpret_cast<const uint16_t*>(page_ptr);
        const uint16_t* sc_p    = reinterpret_cast<const uint16_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 2u);
        const uint32_t* lo_base = reinterpret_cast<const uint32_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 4u);
        const uint32_t* hi_base = reinterpret_cast<const uint32_t*>(page_ptr + static_cast<std::size_t>(head_dim) * 20u);

        float sc_t = 0.0f;
        for (uint32_t d = 0u; d < head_dim; ++d) {
            const float zp_d = kv_f16_to_f32(zp_p[d]);
            if (pg == 0u) {
                sc_t = fmaf(s_q[d], zp_d, sc_t);
            } else {
                const float sc_d = kv_f16_to_f32(sc_p[d]);
                const uint32_t u = ((lo_base[d * 4u + lo_word_idx] >> lo_shift) & 0x0Fu) |
                                   (((hi_base[d * 2u + hi2_word] >> hi2_shift) & 3u) << 4u);
                sc_t = fmaf(s_q[d], fmaf(static_cast<float>(u), sc_d, zp_d), sc_t);
            }
        }

        const uint32_t t_lane = pt0 + lane;
        const bool t_valid    = (lane < pg_len) && (t_lane >= min_kv && t_lane < max_kv);
        float sg = t_valid ? (use_softcap ? logit_softcap * tanhf(sc_t / logit_softcap) : sc_t) : -3.402823466e+38f;
        float mp = sg;
        mp = fmaxf(mp, kv_rht_shfl_xor32(mp, 16));
        mp = fmaxf(mp, kv_rht_shfl_xor32(mp, 8));
        mp = fmaxf(mp, kv_rht_shfl_xor32(mp, 4));
        mp = fmaxf(mp, kv_rht_shfl_xor32(mp, 2));
        mp = fmaxf(mp, kv_rht_shfl_xor32(mp, 1));
        if (!(mp > -1.0e30f)) continue;

        const float m_new = fmaxf(m_run, mp);
        const float alpha = (m_run > -1.0e30f) ? __expf(m_run - m_new) : 0.0f;
        const float wt    = (t_valid && sg > -1.0e30f) ? __expf(sg - m_new) : 0.0f;
        float ls = wt;
        ls += kv_rht_shfl_xor32(ls, 16);
        ls += kv_rht_shfl_xor32(ls, 8);
        ls += kv_rht_shfl_xor32(ls, 4);
        ls += kv_rht_shfl_xor32(ls, 2);
        ls += kv_rht_shfl_xor32(ls, 1);

        if (alpha != 1.0f) {
            for (uint32_t d = lane; d < head_dim; d += 32u) s_o[d] *= alpha;
        }
        m_run = m_new;
        l_run = fmaf(l_run, alpha, ls);

        const uint32_t s_begin = (min_kv > pt0) ? (min_kv - pt0) : 0u;
        const uint32_t s_end   = min(pg_len, max_kv - pt0);
        for (uint32_t s = s_begin; s < s_end; ++s) {
            const float ws = kv_shfl32_f32(wt, static_cast<int>(s));
            if (ws == 0.0f) continue;
            const uint32_t tok = pt0 + s;
            const uint32_t* vp    = V + static_cast<std::size_t>(tok * n_kv_heads + kv_h) * h_words_v;
            const uint16_t* vsc_p = reinterpret_cast<const uint16_t*>(vp);
            const uint32_t* vlo_p = vp + v_sc_w;
            const uint32_t* vhi_p = vlo_p + v_lo_w;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                const float sc_v = kv_f16_to_f32(vsc_p[d >> 5u]);
                uint32_t uv = (vlo_p[d >> 3u] >> ((d & 7u) * 4u)) & 0x0Fu;
                if constexpr (VBITS == 5u)      uv |= ((vhi_p[d >> 5u] >> (d & 31u)) & 1u) << 4u;
                else if constexpr (VBITS == 6u) uv |= ((vhi_p[d >> 4u] >> ((d & 15u) * 2u)) & 3u) << 4u;
                s_o[d] = fmaf(ws, static_cast<float>(static_cast<int32_t>(uv) - kHalf) * sc_v, s_o[d]);
            }
        }
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) s_o[d] *= inv_l;
    if (head_dim >= 32u && (head_dim & 31u) == 0u) {
        kv_rht_block_shared_inv_bdim(s_o, lane, 32u, head_dim, 32u);
    }
    float* o_ptr = O + (static_cast<std::size_t>(tq) * n_heads + h) * head_dim;
    for (uint32_t d = lane; d < head_dim; d += 32u) o_ptr[d] = s_o[d];
}

} // namespace si::gpu
