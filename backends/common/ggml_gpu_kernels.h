// Portable CUDA + HIP quantized GPU decoders & hardware dp4a/sudot4/sdot4 kernels
// adapted from Smooth-Radiance kernelcommon/rad_ggml_decode.h + libgeneric/gen_ggml.hip.
// Supports F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, FP8_E4M3, and OCP MXFP4 across
// NVIDIA sm_75..sm_120 (__dp4a), AMD RDNA3/4 (__builtin_amdgcn_sudot4), and MI50/CDNA (__builtin_amdgcn_sdot4).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace si::gpu {

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8));
}

__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ int32_t pack_i8x4(int a, int b, int c, int d) {
    return static_cast<int32_t>(
        (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24));
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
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
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t v) {
    const bool neg = (v & 0x80u) != 0u;
    const uint32_t e = (v >> 3u) & 0x0Fu;
    const uint32_t m = v & 0x07u;
    const float val = (e == 0u)
        ? (static_cast<float>(m) * (1.0f / 512.0f))
        : ((1.0f + static_cast<float>(m) * 0.125f) * exp2f(static_cast<float>(static_cast<int>(e) - 7)));
    return neg ? -val : val;
}

__device__ __forceinline__ float fp4_e2m1_to_f32(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0x0Fu];
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j] >> 6) << 4));
    }
}

// Hardware 4x int8 dot-product accumulate (Smooth-Radiance rad_ggml_sdot4).
__device__ __forceinline__ int32_t sdot4(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || \
      defined(__gfx1012__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const int32_t a0 = static_cast<int8_t>(a & 0xFF), a1 = static_cast<int8_t>((a >> 8) & 0xFF),
                  a2 = static_cast<int8_t>((a >> 16) & 0xFF), a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int32_t b0 = static_cast<int8_t>(b & 0xFF), b1 = static_cast<int8_t>((b >> 8) & 0xFF),
                  b2 = static_cast<int8_t>((b >> 16) & 0xFF), b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
#else
    const int32_t a0 = static_cast<int8_t>(a & 0xFF), a1 = static_cast<int8_t>((a >> 8) & 0xFF),
                  a2 = static_cast<int8_t>((a >> 16) & 0xFF), a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int32_t b0 = static_cast<int8_t>(b & 0xFF), b1 = static_cast<int8_t>((b >> 8) & 0xFF),
                  b2 = static_cast<int8_t>((b >> 16) & 0xFF), b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

struct Q8_1Slab {
    int32_t q[8];
    float d;
    float s0;
    float s1;
};

__device__ __forceinline__ void quantize_q8_1_slab(const float* x, Q8_1Slab& out) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float ax = fabsf(x[i]);
        if (ax > amax) amax = ax;
    }
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int32_t sum0 = 0, sum1 = 0;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int qv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = x[4 * g + j] * id;
            int qi = static_cast<int>(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            qv[j] = qi;
            if (g < 4) sum0 += qi;
            else       sum1 += qi;
        }
        out.q[g] = pack_i8x4(qv[0], qv[1], qv[2], qv[3]);
    }
    out.d = d;
    out.s0 = d * static_cast<float>(sum0);
    out.s1 = d * static_cast<float>(sum1);
}

// b_dtype codes:
// 1=F16, 2=BF16, 3=Q8_0, 4=Q4_0, 5=Q4_K, 6=Q6_K, 7=FP8_E4M3, 8=MXFP4, 9=Q5_K
__global__ void k_gemm_quant_sr(const float* A, const uint8_t* B, float* C,
                                uint32_t M, uint32_t N, uint32_t K,
                                uint32_t b_dtype, float alpha, float beta) {
    const uint32_t col = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (row >= M || col >= N) return;

    __shared__ float s_sum[64];
    const uint32_t tid = threadIdx.x;
    const float* a_row = A + static_cast<std::size_t>(row) * K;
    float acc = 0.0f;

    if (b_dtype == 1u) {
        const auto* b_row = reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(col) * K;
        for (uint32_t k = tid; k < K; k += blockDim.x) {
            acc = fmaf(a_row[k], f16_bits_to_f32(b_row[k]), acc);
        }
    } else if (b_dtype == 2u) {
        const auto* b_row = reinterpret_cast<const uint16_t*>(B) + static_cast<std::size_t>(col) * K;
        for (uint32_t k = tid; k < K; k += blockDim.x) {
            acc = fmaf(a_row[k], bf16_bits_to_f32(b_row[k]), acc);
        }
    } else if (b_dtype == 3u) {
        // Q8_0 via hardware dp4a / sudot4 / sdot4
        const uint32_t nb = K >> 5;
        const uint8_t* b_row = B + static_cast<std::size_t>(col) * nb * 34u;
        for (uint32_t blk = tid; blk < nb; blk += blockDim.x) {
            const uint8_t* bp = b_row + blk * 34u;
            const float d = f16_bits_to_f32(ld_u16(bp));
            Q8_1Slab aq;
            quantize_q8_1_slab(a_row + (blk << 5), aq);
            int32_t isum = 0;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                isum = sdot4(static_cast<int32_t>(ld_u32(bp + 2 + 4 * g)), aq.q[g], isum);
            }
            acc = fmaf(d * aq.d, static_cast<float>(isum), acc);
        }
    } else if (b_dtype == 4u) {
        // Q4_0 via hardware dp4a / sudot4 / sdot4
        const uint32_t nb = K >> 5;
        const uint8_t* b_row = B + static_cast<std::size_t>(col) * nb * 18u;
        for (uint32_t blk = tid; blk < nb; blk += blockDim.x) {
            const uint8_t* bp = b_row + blk * 18u;
            const float d = f16_bits_to_f32(ld_u16(bp));
            Q8_1Slab aq;
            quantize_q8_1_slab(a_row + (blk << 5), aq);
            int32_t isum = 0;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t raw = ld_u32(bp + 2 + 4 * g);
                isum = sdot4(static_cast<int32_t>(raw & 0x0F0F0F0Fu), aq.q[g], isum);
                isum = sdot4(static_cast<int32_t>((raw >> 4) & 0x0F0F0F0Fu), aq.q[g + 4], isum);
            }
            acc += (d * aq.d) * static_cast<float>(isum) - (8.0f * d) * (aq.s0 + aq.s1);
        }
    } else if (b_dtype == 5u) {
        // Q4_K via hardware dp4a / sudot4 / sdot4 (Smooth-Radiance rad_ggml_dot32_q8_1)
        const uint32_t n_units = K >> 5;
        const uint32_t nb = K >> 8;
        const uint8_t* b_row = B + static_cast<std::size_t>(col) * nb * 144u;
        for (uint32_t unit = tid; unit < n_units; unit += blockDim.x) {
            const uint32_t blk = unit >> 3;
            const int u = static_cast<int>(unit & 7u);
            const uint8_t* bp = b_row + blk * 144u;
            const float d = f16_bits_to_f32(ld_u16(bp));
            const float dmin = f16_bits_to_f32(ld_u16(bp + 2));
            uint8_t sc, mn;
            get_scale_min_k4(u, bp + 4, sc, mn);
            const uint8_t* q = bp + 16 + 32 * (u >> 1);
            Q8_1Slab aq;
            quantize_q8_1_slab(a_row + (unit << 5), aq);
            int32_t isum = 0;
            if ((u & 1) == 0) {
                #pragma unroll
                for (int g = 0; g < 8; ++g) isum = sdot4(static_cast<int32_t>(ld_u32(q + 4 * g) & 0x0F0F0F0Fu), aq.q[g], isum);
            } else {
                #pragma unroll
                for (int g = 0; g < 8; ++g) isum = sdot4(static_cast<int32_t>((ld_u32(q + 4 * g) >> 4) & 0x0F0F0F0Fu), aq.q[g], isum);
            }
            acc += (d * static_cast<float>(sc)) * (aq.d * static_cast<float>(isum))
                 - (dmin * static_cast<float>(mn)) * (aq.s0 + aq.s1);
        }
    } else if (b_dtype == 6u) {
        // Q6_K via hardware dp4a / sudot4 / sdot4 (Smooth-Radiance rad_ggml_dot32_q8_1)
        const uint32_t n_units = K >> 5;
        const uint32_t nb = K >> 8;
        const uint8_t* b_row = B + static_cast<std::size_t>(col) * nb * 210u;
        for (uint32_t unit = tid; unit < n_units; unit += blockDim.x) {
            const uint32_t blk = unit >> 3;
            const int u = static_cast<int>(unit & 7u);
            const uint8_t* bp = b_row + blk * 210u;
            const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192);
            const float d = f16_bits_to_f32(ld_u16(bp + 208));
            const int n = u >> 2, t = u & 3;
            const uint8_t* ql_p = bp + 64 * n + 32 * (t & 1);
            const uint8_t* qh_p = bp + 128 + 32 * n;
            const int qh_sh = 2 * t;
            Q8_1Slab aq;
            quantize_q8_1_slab(a_row + (unit << 5), aq);
            int32_t acc0 = 0, acc1 = 0;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const uint32_t lo = (t < 2) ? (ld_u32(ql_p + 4 * g) & 0x0F0F0F0Fu)
                                            : ((ld_u32(ql_p + 4 * g) >> 4) & 0x0F0F0F0Fu);
                const uint32_t hi = ((ld_u32(qh_p + 4 * g) >> qh_sh) & 0x03030303u) << 4;
                const uint32_t q6 = lo | hi;
                const int32_t w4 = pack_i8x4(
                    static_cast<int>(q6 & 0xFFu) - 32, static_cast<int>((q6 >> 8) & 0xFFu) - 32,
                    static_cast<int>((q6 >> 16) & 0xFFu) - 32, static_cast<int>((q6 >> 24) & 0xFFu) - 32);
                if (g < 4) acc0 = sdot4(w4, aq.q[g], acc0);
                else       acc1 = sdot4(w4, aq.q[g], acc1);
            }
            acc += (d * aq.d) * static_cast<float>(static_cast<int>(sc[8 * n + 2 * t + 0]) * acc0 +
                                                   static_cast<int>(sc[8 * n + 2 * t + 1]) * acc1);
        }
    } else if (b_dtype == 7u) {
        // FP8 E4M3FN
        const uint8_t* b_row = B + static_cast<std::size_t>(col) * K;
        for (uint32_t k = tid; k < K; k += blockDim.x) {
            acc = fmaf(a_row[k], fp8_e4m3_to_f32(b_row[k]), acc);
        }
    } else if (b_dtype == 8u) {
        // OCP MXFP4 (17 bytes per 32 elements)
        const uint32_t nb = K >> 5;
        const uint8_t* b_row = B + static_cast<std::size_t>(col) * nb * 17u;
        for (uint32_t blk = tid; blk < nb; blk += blockDim.x) {
            const uint8_t* bp = b_row + blk * 17u;
            const uint32_t ebits = static_cast<uint32_t>(bp[0]) << 23;
            float sc;
            std::memcpy(&sc, &ebits, sizeof(sc));
            const float* ab = a_row + (blk << 5);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t pk = bp[1 + j];
                s = fmaf(ab[2 * j],     fp4_e2m1_to_f32(pk & 0x0Fu), s);
                s = fmaf(ab[2 * j + 1], fp4_e2m1_to_f32(pk >> 4), s);
            }
            acc = fmaf(s, sc, acc);
        }
    } else if (b_dtype == 9u) {
        // Q5_K via hardware dp4a / sudot4 / sdot4
        const uint32_t n_units = K >> 5;
        const uint32_t nb = K >> 8;
        const uint8_t* b_row = B + static_cast<std::size_t>(col) * nb * 176u;
        for (uint32_t unit = tid; unit < n_units; unit += blockDim.x) {
            const uint32_t blk = unit >> 3;
            const int u = static_cast<int>(unit & 7u);
            const uint8_t* bp = b_row + blk * 176u;
            const float d = f16_bits_to_f32(ld_u16(bp));
            const float dmin = f16_bits_to_f32(ld_u16(bp + 2));
            uint8_t sc, mn;
            get_scale_min_k4(u, bp + 4, sc, mn);
            const uint8_t* qh = bp + 16;
            const uint8_t* ql = bp + 48 + 32 * (u >> 1);
            Q8_1Slab aq;
            quantize_q8_1_slab(a_row + (unit << 5), aq);
            int32_t isum = 0;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const uint32_t lo = ((u & 1) == 0) ? (ld_u32(ql + 4 * g) & 0x0F0F0F0Fu)
                                                   : ((ld_u32(ql + 4 * g) >> 4) & 0x0F0F0F0Fu);
                const uint32_t hi = ((ld_u32(qh + 4 * g) >> u) & 0x01010101u) << 4;
                isum = sdot4(static_cast<int32_t>(lo | hi), aq.q[g], isum);
            }
            acc += (d * static_cast<float>(sc)) * (aq.d * static_cast<float>(isum))
                 - (dmin * static_cast<float>(mn)) * (aq.s0 + aq.s1);
        }
    }

    s_sum[tid] = acc;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        const uint32_t out_idx = row * N + col;
        float val = alpha * s_sum[0];
        if (beta != 0.0f) val += beta * C[out_idx];
        C[out_idx] = val;
    }
}

__global__ void k_embedding_sr(const uint8_t* table, const int32_t* ids, float* out,
                               uint32_t tokens, uint32_t hidden_dim, uint32_t vocab_size,
                               uint32_t w_dtype, float scale) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * hidden_dim) return;
    const uint32_t t = idx / hidden_dim;
    const uint32_t d = idx % hidden_dim;
    const int32_t tid = ids[t];
    if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) {
        out[idx] = 0.0f;
        return;
    }
    const uint32_t ut = static_cast<uint32_t>(tid);
    float val = 0.0f;
    if (w_dtype == 0u) {
        val = reinterpret_cast<const float*>(table)[static_cast<std::size_t>(ut) * hidden_dim + d];
    } else if (w_dtype == 1u) {
        val = f16_bits_to_f32(reinterpret_cast<const uint16_t*>(table)[static_cast<std::size_t>(ut) * hidden_dim + d]);
    } else if (w_dtype == 2u) {
        val = bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(table)[static_cast<std::size_t>(ut) * hidden_dim + d]);
    } else if (w_dtype == 3u) {
        const uint32_t nb = hidden_dim >> 5;
        const uint8_t* bp = table + (static_cast<std::size_t>(ut) * nb + (d >> 5)) * 34u;
        val = static_cast<float>(reinterpret_cast<const int8_t*>(bp + 2)[d & 31u]) * f16_bits_to_f32(ld_u16(bp));
    } else if (w_dtype == 4u) {
        const uint32_t nb = hidden_dim >> 5;
        const uint8_t* bp = table + (static_cast<std::size_t>(ut) * nb + (d >> 5)) * 18u;
        const uint32_t j = d & 31u;
        const uint8_t pk = bp[2 + (j & 15u)];
        const int q = (j < 16u) ? (static_cast<int>(pk & 0xFu) - 8) : (static_cast<int>(pk >> 4) - 8);
        val = static_cast<float>(q) * f16_bits_to_f32(ld_u16(bp));
    } else if (w_dtype == 5u) {
        const uint32_t nb = hidden_dim >> 8;
        const uint8_t* bp = table + (static_cast<std::size_t>(ut) * nb + (d >> 8)) * 144u;
        const uint32_t off = d & 255u;
        const uint32_t grp = off >> 6, in_grp = off & 63u;
        const int sub = static_cast<int>(grp * 2u + (in_grp >= 32u ? 1u : 0u));
        uint8_t sc, mn;
        get_scale_min_k4(sub, bp + 4, sc, mn);
        const uint8_t qb = bp[16 + grp * 32u + (in_grp & 31u)];
        const uint32_t q = (in_grp < 32u) ? (qb & 0x0Fu) : (qb >> 4);
        val = f16_bits_to_f32(ld_u16(bp)) * static_cast<float>(sc) * static_cast<float>(q)
            - f16_bits_to_f32(ld_u16(bp + 2)) * static_cast<float>(mn);
    } else if (w_dtype == 6u) {
        const uint32_t nb = hidden_dim >> 8;
        const uint8_t* bp = table + (static_cast<std::size_t>(ut) * nb + (d >> 8)) * 210u;
        const uint32_t off = d & 255u;
        const uint32_t half_idx = off >> 7, in_half = off & 127u;
        const uint32_t quad = in_half >> 5, l = in_half & 31u;
        const uint8_t ql_b = bp[half_idx * 64u + ((quad & 1u) * 32u) + l];
        const uint32_t q_lo = (quad < 2u) ? (ql_b & 0x0Fu) : (ql_b >> 4);
        const uint32_t q_hi = (bp[128u + half_idx * 32u + l] >> (quad * 2u)) & 3u;
        const int q = static_cast<int>(q_lo | (q_hi << 4)) - 32;
        const int sc = static_cast<int>(reinterpret_cast<const int8_t*>(bp + 192u + half_idx * 8u)[(l >> 4) + quad * 2u]);
        val = f16_bits_to_f32(ld_u16(bp + 208)) * static_cast<float>(sc * q);
    } else if (w_dtype == 7u) {
        val = fp8_e4m3_to_f32(table[static_cast<std::size_t>(ut) * hidden_dim + d]);
    } else if (w_dtype == 8u) {
        const uint32_t nb = hidden_dim >> 5;
        const uint8_t* bp = table + (static_cast<std::size_t>(ut) * nb + (d >> 5)) * 17u;
        const uint32_t ebits = static_cast<uint32_t>(bp[0]) << 23;
        float sc;
        std::memcpy(&sc, &ebits, sizeof(sc));
        const uint32_t j = d & 31u;
        const uint8_t pk = bp[1 + (j >> 1)];
        val = fp4_e2m1_to_f32(((j & 1u) == 0u) ? (pk & 0x0Fu) : (pk >> 4)) * sc;
    } else if (w_dtype == 9u) {
        const uint32_t nb = hidden_dim >> 8;
        const uint8_t* bp = table + (static_cast<std::size_t>(ut) * nb + (d >> 8)) * 176u;
        const uint32_t off = d & 255u;
        const uint32_t grp = off >> 6, in_grp = off & 63u;
        const int sub = static_cast<int>(grp * 2u + (in_grp >= 32u ? 1u : 0u));
        uint8_t sc, mn;
        get_scale_min_k4(sub, bp + 4, sc, mn);
        const uint32_t l = in_grp & 31u;
        const uint8_t qb = bp[48 + grp * 32u + l];
        const uint32_t q_lo = (in_grp < 32u) ? (qb & 0x0Fu) : (qb >> 4);
        const uint32_t q_hi = ((bp[16 + l] >> sub) & 1u) << 4;
        val = f16_bits_to_f32(ld_u16(bp)) * static_cast<float>(sc) * static_cast<float>(q_lo | q_hi)
            - f16_bits_to_f32(ld_u16(bp + 2)) * static_cast<float>(mn);
    }
    out[idx] = val * scale;
}

} // namespace si::gpu
