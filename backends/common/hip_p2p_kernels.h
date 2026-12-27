// HIP 2-Rank Zero-Event Full-Duplex Posted-Write BF16 P2P AllReduce Kernels
// (extracted from hip_backend.hip with unified lockstep counter, pack/hash, publish & verify helpers).
#pragma once

#if defined(__HIPCC__)

#include <cstdint>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "ggml_gpu_kernels.h"

namespace si::gpu {

static constexpr uint32_t kP2pMaxBlocks = 32u;
static constexpr uint32_t kP2pChkSalt   = 0x6C8E9CF5u;

// MurmurHash3 finalizer for RDNA3 P2P posted-write integrity verification (matches halo_ar_seq.h).
__device__ __forceinline__ uint32_t p2p_mix32(uint32_t v, uint32_t e) {
    uint32_t x = v ^ (e * 0x9E3779B9u);
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ uint32_t p2p_f32_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return u >> 16u;
}

__device__ __forceinline__ float p2p_bf16_bits_to_f32(uint32_t h) {
    return __uint_as_float(h << 16u);
}

__device__ __forceinline__ void p2p_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ void p2p_wait_stores() {
#if defined(__GFX10__) || defined(__GFX11__)
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
#else
    __threadfence_system();
#endif
}

using p2p_u32x4 = unsigned int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 p2p_ld_u4_uncached(const uint32_t* base, uint32_t q) {
    const volatile p2p_u32x4* vp = reinterpret_cast<const volatile p2p_u32x4*>(base + (q << 2u));
    const p2p_u32x4 r = *vp;
    return make_uint4(r[0], r[1], r[2], r[3]);
}

__device__ __forceinline__ void p2p_st_u4_uncached(uint32_t* base, uint32_t q, uint4 v) {
    p2p_u32x4* dp = reinterpret_cast<p2p_u32x4*>(base + (q << 2u));
    const p2p_u32x4 vv = {v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(vv, dp);
}

__device__ __forceinline__ uint32_t p2p_ld_u32_uncached(const uint32_t* base, uint32_t p) {
    return reinterpret_cast<const volatile uint32_t*>(base)[p];
}

__device__ __forceinline__ uint4 p2p_pack_bf16_u4(float4 v0, float4 v1) {
    uint4 pk;
    pk.x = p2p_f32_to_bf16_bits(v0.x) | (p2p_f32_to_bf16_bits(v0.y) << 16u);
    pk.y = p2p_f32_to_bf16_bits(v0.z) | (p2p_f32_to_bf16_bits(v0.w) << 16u);
    pk.z = p2p_f32_to_bf16_bits(v1.x) | (p2p_f32_to_bf16_bits(v1.y) << 16u);
    pk.w = p2p_f32_to_bf16_bits(v1.z) | (p2p_f32_to_bf16_bits(v1.w) << 16u);
    return pk;
}

__device__ __forceinline__ uint32_t p2p_hash_u4(uint4 pk, uint32_t q) {
    const uint32_t idx = q << 2u;
    return p2p_mix32(pk.x, idx) + p2p_mix32(pk.y, idx + 1u) +
           p2p_mix32(pk.z, idx + 2u) + p2p_mix32(pk.w, idx + 3u);
}

__device__ __forceinline__ void p2p_add_bf16_u4(uint4 rx, float4& v0, float4& v1) {
    v0.x += p2p_bf16_bits_to_f32(rx.x & 0xFFFFu);
    v0.y += p2p_bf16_bits_to_f32(rx.x >> 16u);
    v0.z += p2p_bf16_bits_to_f32(rx.y & 0xFFFFu);
    v0.w += p2p_bf16_bits_to_f32(rx.y >> 16u);
    v1.x += p2p_bf16_bits_to_f32(rx.z & 0xFFFFu);
    v1.y += p2p_bf16_bits_to_f32(rx.z >> 16u);
    v1.z += p2p_bf16_bits_to_f32(rx.w & 0xFFFFu);
    v1.w += p2p_bf16_bits_to_f32(rx.w >> 16u);
}

// Advance per-block handshake seq & lockstep global slot parity (LDS-only barrier!).
template <uint32_t THREADS>
__device__ __forceinline__ void p2p_advance_counters(uint32_t* my_ctrs, uint32_t b, uint32_t nb,
                                                     uint32_t tid, uint32_t& s_seq, uint32_t& s_slot,
                                                     uint32_t& seq, uint32_t& slot) {
    uint32_t* const par = my_ctrs + kP2pMaxBlocks;
    if (tid == 0u)  s_seq  = atomicAdd(&my_ctrs[b], 1u) + 1u;
    if (tid == 32u) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (uint32_t j = b + (tid + 1u) * nb; j < kP2pMaxBlocks; j += THREADS * nb) {
        atomicAdd(&par[j], 1u);
    }
    p2p_lds_barrier();
    seq  = s_seq;
    slot = s_slot;
}

// Reduce block TX hash, drain PCIe vector stores, and publish salted checksum with system release.
template <uint32_t WARPS>
__device__ __forceinline__ void p2p_publish_checksum(uint32_t h_put, uint32_t* s_red,
                                                     uint32_t* peer_flags, uint32_t slot,
                                                     uint32_t b, uint32_t seq,
                                                     uint32_t tid, uint32_t warp, uint32_t lane) {
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) h_put += __shfl_xor(h_put, sh, 32);
    if (lane == 0u) s_red[warp] = h_put;
    p2p_wait_stores();
    p2p_lds_barrier();
    if (tid == 0u) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < WARPS; ++w) tot += s_red[w];
        __hip_atomic_store(&peer_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + b],
                           tot + seq * kP2pChkSalt, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// Verify block RX hash against peer's published checksum (returns true when peer posted writes landed).
template <uint32_t WARPS>
__device__ __forceinline__ bool p2p_check_rx_hash(uint32_t h_chk, uint32_t want, uint32_t seq,
                                                  unsigned long long t0, uint32_t* s_red_rx,
                                                  uint32_t& s_ok, uint32_t tid, uint32_t warp,
                                                  uint32_t lane) {
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) h_chk += __shfl_xor(h_chk, sh, 32);
    if (lane == 0u) s_red_rx[warp] = h_chk;
    p2p_lds_barrier();
    if (tid == 0u) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < WARPS; ++w) tot += s_red_rx[w];
        const bool ok = ((tot + seq * kP2pChkSalt) == want);
        if (!ok && (wall_clock64() - t0 > 200000000ull)) __builtin_trap();
        s_ok = ok ? 1u : 0u;
    }
    p2p_lds_barrier();
    return s_ok != 0u;
}

__global__ void __launch_bounds__(256)
k_p2p_ar_2rank_bf16(float* __restrict__ my_buf,
                    uint32_t* my_rx_bf16,
                    uint32_t* peer_rx_bf16,
                    uint32_t* my_flags,
                    uint32_t* peer_flags,
                    uint32_t* __restrict__ my_ctrs,
                    uint32_t count,
                    uint32_t slot_stride_u32) {
    const uint32_t b    = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_slot;
    __shared__ uint32_t s_red[8];
    __shared__ uint32_t s_red_rx[8];
    __shared__ uint32_t s_ok;

    const uint32_t total_pairs = (count + 1u) >> 1u;
    const uint32_t total_q4    = (total_pairs + 3u) >> 2u;
    const uint32_t q4_beg = (total_q4 * b) / nb;
    const uint32_t q4_end = (total_q4 * (b + 1u)) / nb;
    const uint32_t p_beg  = q4_beg << 2u;
    const uint32_t p_end  = min(total_pairs, q4_end << 2u);
    const bool single_q4  = (q4_end - q4_beg <= 256u) && ((total_pairs & 3u) == 0u) && ((count & 7u) == 0u);

    // Preload local FP32 values into registers BEFORE waiting on atomic seq counters!
    float4 pre_v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 pre_v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint32_t sq = q4_beg + tid;
    const bool has_sq = single_q4 && (sq < q4_end);
    if (has_sq) {
        const uint32_t base_e = sq << 3u;
        pre_v0 = *reinterpret_cast<const float4*>(my_buf + base_e);
        pre_v1 = *reinterpret_cast<const float4*>(my_buf + base_e + 4u);
    }

    // 1. Advance per-block handshake seq & lockstep global slot parity (LDS-only barrier!)
    uint32_t seq, slot;
    p2p_advance_counters<256u>(my_ctrs, b, nb, tid, s_seq, s_slot, seq, slot);

    uint32_t* const tx_dst = peer_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;
    const uint32_t* const rx_src = my_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;

    // 2. Full-duplex PCIe POSTED WRITE: FP32 -> packed uint4 BF16x8 & Murmur3 hash!
    uint32_t h_put = 0u;
    if (single_q4) {
        if (has_sq) {
            const uint4 pk = p2p_pack_bf16_u4(pre_v0, pre_v1);
            p2p_st_u4_uncached(tx_dst, sq, pk);
            h_put = p2p_hash_u4(pk, sq);
        }
    } else {
        const uint32_t full_q4_end = min(q4_end, total_pairs >> 2u);
        for (uint32_t q = q4_beg + tid; q < full_q4_end; q += 256u) {
            const uint32_t base_e = q << 3u;
            const float4 a0 = *reinterpret_cast<const float4*>(my_buf + base_e);
            const float4 a1 = *reinterpret_cast<const float4*>(my_buf + base_e + 4u);
            const uint4 pk = p2p_pack_bf16_u4(a0, a1);
            p2p_st_u4_uncached(tx_dst, q, pk);
            h_put += p2p_hash_u4(pk, q);
        }
        const uint32_t tail_p_beg = max(p_beg, full_q4_end << 2u);
        for (uint32_t p = tail_p_beg + tid; p < p_end; p += 256u) {
            const uint32_t e0 = p << 1u;
            const float v0 = (e0 < count) ? my_buf[e0] : 0.0f;
            const float v1 = (e0 + 1u < count) ? my_buf[e0 + 1u] : 0.0f;
            const uint32_t pk = p2p_f32_to_bf16_bits(v0) | (p2p_f32_to_bf16_bits(v1) << 16u);
            tx_dst[p] = pk;
            h_put += p2p_mix32(pk, p);
        }
    }

    p2p_publish_checksum<8u>(h_put, s_red, peer_flags, slot, b, seq, tid, warp, lane);

    // 4. Verify posted writes landed (volatile uncached loads so LLVM never hoists!), then reduce locally!
    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    if (single_q4) {
        uint4 rx = make_uint4(0u, 0u, 0u, 0u);
        for (;;) {
            const uint32_t want = (tid == 0u)
                ? __hip_atomic_load(&my_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + b],
                                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                : 0u;
            uint32_t h_chk = 0u;
            if (has_sq) {
                rx = p2p_ld_u4_uncached(rx_src, sq);
                h_chk = p2p_hash_u4(rx, sq);
            }
            if (p2p_check_rx_hash<8u>(h_chk, want, seq, t0, s_red_rx, s_ok, tid, warp, lane)) break;
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
            __builtin_amdgcn_s_sleep(1);
        }
        if (has_sq) {
            const uint32_t base_e = sq << 3u;
            float4* a4 = reinterpret_cast<float4*>(my_buf + base_e);
            p2p_add_bf16_u4(rx, pre_v0, pre_v1);
            a4[0] = pre_v0;
            a4[1] = pre_v1;
        }
        return;
    }

    for (;;) {
        const uint32_t want = (tid == 0u)
            ? __hip_atomic_load(&my_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + b],
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        uint32_t h_chk = 0u;
        const uint32_t full_q4_end = min(q4_end, total_pairs >> 2u);
        for (uint32_t q = q4_beg + tid; q < full_q4_end; q += 256u) {
            const uint4 rx = p2p_ld_u4_uncached(rx_src, q);
            h_chk += p2p_hash_u4(rx, q);
        }
        const uint32_t tail_p_beg = max(p_beg, full_q4_end << 2u);
        for (uint32_t p = tail_p_beg + tid; p < p_end; p += 256u) {
            h_chk += p2p_mix32(p2p_ld_u32_uncached(rx_src, p), p);
        }
        if (p2p_check_rx_hash<8u>(h_chk, want, seq, t0, s_red_rx, s_ok, tid, warp, lane)) break;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
    }

    const uint32_t full_q4_end = min(q4_end, total_pairs >> 2u);
    for (uint32_t q = q4_beg + tid; q < full_q4_end; q += 256u) {
        const uint4 rx = p2p_ld_u4_uncached(rx_src, q);
        const uint32_t base_e = q << 3u;
        float4* a4 = reinterpret_cast<float4*>(my_buf + base_e);
        float4 v0 = a4[0];
        float4 v1 = a4[1];
        p2p_add_bf16_u4(rx, v0, v1);
        a4[0] = v0;
        a4[1] = v1;
    }
    const uint32_t tail_p_beg = max(p_beg, full_q4_end << 2u);
    for (uint32_t p = tail_p_beg + tid; p < p_end; p += 256u) {
        const uint32_t pk = p2p_ld_u32_uncached(rx_src, p);
        const uint32_t e0 = p << 1u;
        if (e0 < count)      my_buf[e0]      += p2p_bf16_bits_to_f32(pk & 0xFFFFu);
        if (e0 + 1u < count) my_buf[e0 + 1u] += p2p_bf16_bits_to_f32(pk >> 16u);
    }
}

// Fused 2-GPU P2P BF16 AllReduce + Static HC Write (NemoChonk):
// Exchanges Y[tokens, hidden_dim] over P2P in BF16, sums in registers, and updates H[tokens, hc, hidden_dim]
// directly without writing/reading Y back through VRAM (eliminates 80 kernel launches/step!).
template <uint32_t HC_FIXED>
__global__ void __launch_bounds__(256)
k_p2p_ar_static_hc_write_2rank_bf16(const float* __restrict__ my_y,
                                    float* __restrict__ H,
                                    const float* __restrict__ Mix,
                                    const float* __restrict__ W_write,
                                    uint32_t* my_rx_bf16,
                                    uint32_t* peer_rx_bf16,
                                    uint32_t* my_flags,
                                    uint32_t* peer_flags,
                                    uint32_t* __restrict__ my_ctrs,
                                    uint32_t tokens,
                                    uint32_t hidden_dim,
                                    uint32_t hc_count,
                                    uint32_t slot_stride_u32) {
    const uint32_t b    = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_slot;
    __shared__ uint32_t s_red[8];
    __shared__ uint32_t s_red_rx[8];
    __shared__ uint32_t s_ok;
    __shared__ float s_mix[64];
    __shared__ float s_ww[8];

    if (tid < hc_count * hc_count && tid < 64u) s_mix[tid] = Mix[tid];
    if (tid < hc_count && tid < 8u) s_ww[tid] = W_write[tid];

    const uint32_t count = tokens * hidden_dim;
    const uint32_t total_pairs = (count + 1u) >> 1u;
    const uint32_t total_q4    = (total_pairs + 3u) >> 2u;
    const uint32_t q4_beg = (total_q4 * b) / nb;
    const uint32_t q4_end = (total_q4 * (b + 1u)) / nb;
    const bool single_q4  = (q4_end - q4_beg <= 256u) && ((total_pairs & 3u) == 0u) && ((count & 7u) == 0u);

    float4 pre_v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 pre_v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint32_t sq = q4_beg + tid;
    const bool has_sq = single_q4 && (sq < q4_end);
    if (has_sq) {
        const uint32_t base_e = sq << 3u;
        pre_v0 = *reinterpret_cast<const float4*>(my_y + base_e);
        pre_v1 = *reinterpret_cast<const float4*>(my_y + base_e + 4u);
    }

    uint32_t seq, slot;
    p2p_advance_counters<256u>(my_ctrs, b, nb, tid, s_seq, s_slot, seq, slot);

    uint32_t* const tx_dst = peer_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;
    const uint32_t* const rx_src = my_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;

    uint32_t h_put = 0u;
    if (single_q4) {
        if (has_sq) {
            const uint4 pk = p2p_pack_bf16_u4(pre_v0, pre_v1);
            p2p_st_u4_uncached(tx_dst, sq, pk);
            h_put = p2p_hash_u4(pk, sq);
        }
    } else {
        for (uint32_t q = q4_beg + tid; q < q4_end; q += 256u) {
            const uint32_t base_e = q << 3u;
            const float4 a0 = *reinterpret_cast<const float4*>(my_y + base_e);
            const float4 a1 = *reinterpret_cast<const float4*>(my_y + base_e + 4u);
            const uint4 pk = p2p_pack_bf16_u4(a0, a1);
            p2p_st_u4_uncached(tx_dst, q, pk);
            h_put += p2p_hash_u4(pk, q);
        }
    }

    p2p_publish_checksum<8u>(h_put, s_red, peer_flags, slot, b, seq, tid, warp, lane);

    const uint32_t hn = ((HC_FIXED > 0u) ? HC_FIXED : hc_count) * hidden_dim;
    auto apply_shc_f4 = [&](uint32_t base_e, float4 yv) {
        const uint32_t t = base_e / hidden_dim;
        const uint32_t d = base_e - t * hidden_dim;
        const std::size_t t_base = static_cast<std::size_t>(t) * hn + d;
        if constexpr (HC_FIXED == 3u) {
            float4* p0 = reinterpret_cast<float4*>(H + t_base);
            float4* p1 = reinterpret_cast<float4*>(H + t_base + hidden_dim);
            float4* p2 = reinterpret_cast<float4*>(H + t_base + 2u * hidden_dim);
            const float4 h0 = *p0;
            const float4 h1 = *p1;
            const float4 h2 = *p2;
            const float w0 = s_ww[0], w1 = s_ww[1], w2 = s_ww[2];
            const float m00 = s_mix[0], m01 = s_mix[1], m02 = s_mix[2];
            const float m10 = s_mix[3], m11 = s_mix[4], m12 = s_mix[5];
            const float m20 = s_mix[6], m21 = s_mix[7], m22 = s_mix[8];
            *p0 = make_float4(
                fmaf(m02, h2.x, fmaf(m01, h1.x, fmaf(m00, h0.x, w0 * yv.x))),
                fmaf(m02, h2.y, fmaf(m01, h1.y, fmaf(m00, h0.y, w0 * yv.y))),
                fmaf(m02, h2.z, fmaf(m01, h1.z, fmaf(m00, h0.z, w0 * yv.z))),
                fmaf(m02, h2.w, fmaf(m01, h1.w, fmaf(m00, h0.w, w0 * yv.w))));
            *p1 = make_float4(
                fmaf(m12, h2.x, fmaf(m11, h1.x, fmaf(m10, h0.x, w1 * yv.x))),
                fmaf(m12, h2.y, fmaf(m11, h1.y, fmaf(m10, h0.y, w1 * yv.y))),
                fmaf(m12, h2.z, fmaf(m11, h1.z, fmaf(m10, h0.z, w1 * yv.z))),
                fmaf(m12, h2.w, fmaf(m11, h1.w, fmaf(m10, h0.w, w1 * yv.w))));
            *p2 = make_float4(
                fmaf(m22, h2.x, fmaf(m21, h1.x, fmaf(m20, h0.x, w2 * yv.x))),
                fmaf(m22, h2.y, fmaf(m21, h1.y, fmaf(m20, h0.y, w2 * yv.y))),
                fmaf(m22, h2.z, fmaf(m21, h1.z, fmaf(m20, h0.z, w2 * yv.z))),
                fmaf(m22, h2.w, fmaf(m21, h1.w, fmaf(m20, h0.w, w2 * yv.w))));
        } else {
            float4 s_old[8];
            for (uint32_t c = 0u; c < hc_count && c < 8u; ++c) {
                s_old[c] = *reinterpret_cast<const float4*>(H + t_base + static_cast<std::size_t>(c) * hidden_dim);
            }
            for (uint32_t co = 0u; co < hc_count && co < 8u; ++co) {
                const float ww = s_ww[co];
                float4 acc = make_float4(ww * yv.x, ww * yv.y, ww * yv.z, ww * yv.w);
                for (uint32_t ci = 0u; ci < hc_count && ci < 8u; ++ci) {
                    const float mv = s_mix[co * hc_count + ci];
                    acc.x = fmaf(mv, s_old[ci].x, acc.x);
                    acc.y = fmaf(mv, s_old[ci].y, acc.y);
                    acc.z = fmaf(mv, s_old[ci].z, acc.z);
                    acc.w = fmaf(mv, s_old[ci].w, acc.w);
                }
                *reinterpret_cast<float4*>(H + t_base + static_cast<std::size_t>(co) * hidden_dim) = acc;
            }
        }
    };

    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    if (single_q4) {
        uint4 rx = make_uint4(0u, 0u, 0u, 0u);
        for (;;) {
            const uint32_t want = (tid == 0u)
                ? __hip_atomic_load(&my_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + b],
                                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
                : 0u;
            uint32_t h_chk = 0u;
            if (has_sq) {
                rx = p2p_ld_u4_uncached(rx_src, sq);
                h_chk = p2p_hash_u4(rx, sq);
            }
            if (p2p_check_rx_hash<8u>(h_chk, want, seq, t0, s_red_rx, s_ok, tid, warp, lane)) break;
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
            __builtin_amdgcn_s_sleep(1);
        }
        if (has_sq) {
            const uint32_t base_e = sq << 3u;
            p2p_add_bf16_u4(rx, pre_v0, pre_v1);
            apply_shc_f4(base_e, pre_v0);
            apply_shc_f4(base_e + 4u, pre_v1);
        }
        return;
    }

    for (;;) {
        const uint32_t want = (tid == 0u)
            ? __hip_atomic_load(&my_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + b],
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        uint32_t h_chk = 0u;
        for (uint32_t q = q4_beg + tid; q < q4_end; q += 256u) {
            const uint4 rx = p2p_ld_u4_uncached(rx_src, q);
            h_chk += p2p_hash_u4(rx, q);
        }
        if (p2p_check_rx_hash<8u>(h_chk, want, seq, t0, s_red_rx, s_ok, tid, warp, lane)) break;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(1);
    }
    for (uint32_t q = q4_beg + tid; q < q4_end; q += 256u) {
        const uint4 rx = p2p_ld_u4_uncached(rx_src, q);
        const uint32_t base_e = q << 3u;
        float4 v0 = *reinterpret_cast<const float4*>(my_y + base_e);
        float4 v1 = *reinterpret_cast<const float4*>(my_y + base_e + 4u);
        p2p_add_bf16_u4(rx, v0, v1);
        apply_shc_f4(base_e, v0);
        apply_shc_f4(base_e + 4u, v1);
    }
}

// Wave H3: Fused 2-GPU P2P BF16 AllReduce + Static HC=3 Write + Next Static HC=3 Read + RMSNorm + Q8_1
// (+ optional secondary shortcut read + RMSNorm + Q8_1 for NemoChonk MoE layers!).
// Grid = (tokens), block = 512 (supports H <= 4096, (H & 31) == 0, HC == 3).
__global__ void __launch_bounds__(512)
k_p2p_ar_static_hc_write_read_2rank_bf16(const float* __restrict__ my_y,
                                         float* __restrict__ H,
                                         const float* __restrict__ Mix,
                                         const float* __restrict__ W_write,
                                         const float* __restrict__ W_read,
                                         const float* __restrict__ W_norm,
                                         float* __restrict__ X_out,
                                         RadGgmlQ8_1* __restrict__ Q8_out,
                                         const float* __restrict__ W_sread,
                                         const float* __restrict__ W_snorm,
                                         float* __restrict__ SX_out,
                                         RadGgmlQ8_1* __restrict__ SQ8_out,
                                         uint32_t* my_rx_base,
                                         uint32_t* peer_rx_base,
                                         uint32_t* my_flags,
                                         uint32_t* peer_flags,
                                         uint32_t* my_ctrs,
                                         uint32_t tokens, uint32_t hidden_dim,
                                         float eps, uint32_t slot_stride_u32) {
    const uint32_t t = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t q4_count = hidden_dim >> 3u; // <= 512 for H <= 4096
    const uint32_t h4       = hidden_dim >> 2u; // <= 1024 for H <= 4096

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_slot;
    __shared__ uint32_t s_red[16];
    __shared__ uint32_t s_red_rx[16];
    __shared__ uint32_t s_ok;
    __shared__ float    s_y[4096];
    __shared__ float    s_w1[16];
    __shared__ float    s_w2[16];

    const uint32_t nb = gridDim.x;
    uint32_t seq, slot;
    p2p_advance_counters<512u>(my_ctrs, t, nb, tid, s_seq, s_slot, seq, slot);
    uint32_t* tx_dst = peer_rx_base + static_cast<std::size_t>(slot) * slot_stride_u32;
    const uint32_t* rx_src = my_rx_base + static_cast<std::size_t>(slot) * slot_stride_u32;

    const uint32_t q4_beg = t * q4_count;
    float4 my_v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 my_v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint32_t tx_chk = 0u;
    if (tid < q4_count) {
        const uint32_t q = q4_beg + tid;
        const float4* a4 = reinterpret_cast<const float4*>(my_y + (q << 3u));
        my_v0 = a4[0];
        my_v1 = a4[1];
        const uint4 pk = p2p_pack_bf16_u4(my_v0, my_v1);
            p2p_st_u4_uncached(tx_dst, q, pk);
            tx_chk = p2p_hash_u4(pk, q);
    }
    p2p_publish_checksum<16u>(tx_chk, s_red, peer_flags, slot, t, seq, tid, warp, lane);

    // Overlap H_t[0..2] + Mix/Write/Read/Norm DRAM preloads into registers with peer PCIe RTT!
    const float m00 = Mix[0], m01 = Mix[1], m02 = Mix[2];
    const float m10 = Mix[3], m11 = Mix[4], m12 = Mix[5];
    const float m20 = Mix[6], m21 = Mix[7], m22 = Mix[8];
    const float ww0 = W_write[0], ww1 = W_write[1], ww2 = W_write[2];
    const float wr0 = W_read[0],  wr1 = W_read[1],  wr2 = W_read[2];
    const bool has_sec = (W_sread != nullptr && W_snorm != nullptr && SX_out != nullptr);
    const float swr0 = has_sec ? W_sread[0] : 0.0f;
    const float swr1 = has_sec ? W_sread[1] : 0.0f;
    const float swr2 = has_sec ? W_sread[2] : 0.0f;

    const std::size_t t_base = static_cast<std::size_t>(t) * (3u * hidden_dim);
    float4* H0_4 = reinterpret_cast<float4*>(H + t_base);
    float4* H1_4 = reinterpret_cast<float4*>(H + t_base + hidden_dim);
    float4* H2_4 = reinterpret_cast<float4*>(H + t_base + 2u * hidden_dim);
    const float4* WN_4  = reinterpret_cast<const float4*>(W_norm);
    const float4* SWN_4 = has_sec ? reinterpret_cast<const float4*>(W_snorm) : nullptr;

    const uint32_t i0 = tid;
    const uint32_t i1 = tid + 512u;
    float4 h0_a = make_float4(0,0,0,0), h1_a = make_float4(0,0,0,0), h2_a = make_float4(0,0,0,0);
    float4 h0_b = make_float4(0,0,0,0), h1_b = make_float4(0,0,0,0), h2_b = make_float4(0,0,0,0);
    float4 nw_a = make_float4(0,0,0,0), nw_b = make_float4(0,0,0,0);
    float4 snw_a = make_float4(0,0,0,0), snw_b = make_float4(0,0,0,0);
    if (i0 < h4) {
        h0_a = H0_4[i0]; h1_a = H1_4[i0]; h2_a = H2_4[i0];
        nw_a = WN_4[i0];
        if (has_sec) snw_a = SWN_4[i0];
    }
    if (i1 < h4) {
        h0_b = H0_4[i1]; h1_b = H1_4[i1]; h2_b = H2_4[i1];
        nw_b = WN_4[i1];
        if (has_sec) snw_b = SWN_4[i1];
    }

    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    uint4 rx = make_uint4(0u, 0u, 0u, 0u);
    for (;;) {
        const uint32_t want = (tid == 0u)
            ? __hip_atomic_load(&my_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + t],
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        uint32_t h_chk = 0u;
        if (tid < q4_count) {
            const uint32_t q = q4_beg + tid;
            rx = p2p_ld_u4_uncached(rx_src, q);
            h_chk = p2p_hash_u4(rx, q);
        }
        if (p2p_check_rx_hash<16u>(h_chk, want, seq, t0, s_red_rx, s_ok, tid, warp, lane)) break;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(1);
    }

    if (tid < q4_count) {
        p2p_add_bf16_u4(rx, my_v0, my_v1);
        float4* sy4 = reinterpret_cast<float4*>(s_y);
        sy4[tid * 2u + 0u] = my_v0;
        sy4[tid * 2u + 1u] = my_v1;
    }
    p2p_lds_barrier();

    const float4* sy4 = reinterpret_cast<const float4*>(s_y);
    float4 acc_a = make_float4(0,0,0,0), acc_b = make_float4(0,0,0,0);
    float4 sacc_a = make_float4(0,0,0,0), sacc_b = make_float4(0,0,0,0);
    float local_ss1 = 0.0f;
    float local_ss2 = 0.0f;

    auto hc3_step = [&](uint32_t idx, float4 h0, float4 h1, float4 h2, float4& out_acc, float4& out_sacc) {
        const float4 yv = sy4[idx];
        const float4 n0 = make_float4(
            fmaf(m02, h2.x, fmaf(m01, h1.x, fmaf(m00, h0.x, ww0 * yv.x))),
            fmaf(m02, h2.y, fmaf(m01, h1.y, fmaf(m00, h0.y, ww0 * yv.y))),
            fmaf(m02, h2.z, fmaf(m01, h1.z, fmaf(m00, h0.z, ww0 * yv.z))),
            fmaf(m02, h2.w, fmaf(m01, h1.w, fmaf(m00, h0.w, ww0 * yv.w))));
        const float4 n1 = make_float4(
            fmaf(m12, h2.x, fmaf(m11, h1.x, fmaf(m10, h0.x, ww1 * yv.x))),
            fmaf(m12, h2.y, fmaf(m11, h1.y, fmaf(m10, h0.y, ww1 * yv.y))),
            fmaf(m12, h2.z, fmaf(m11, h1.z, fmaf(m10, h0.z, ww1 * yv.z))),
            fmaf(m12, h2.w, fmaf(m11, h1.w, fmaf(m10, h0.w, ww1 * yv.w))));
        const float4 n2 = make_float4(
            fmaf(m22, h2.x, fmaf(m21, h1.x, fmaf(m20, h0.x, ww2 * yv.x))),
            fmaf(m22, h2.y, fmaf(m21, h1.y, fmaf(m20, h0.y, ww2 * yv.y))),
            fmaf(m22, h2.z, fmaf(m21, h1.z, fmaf(m20, h0.z, ww2 * yv.z))),
            fmaf(m22, h2.w, fmaf(m21, h1.w, fmaf(m20, h0.w, ww2 * yv.w))));
        H0_4[idx] = n0;
        H1_4[idx] = n1;
        H2_4[idx] = n2;
        out_acc = make_float4(
            fmaf(wr2, n2.x, fmaf(wr1, n1.x, wr0 * n0.x)),
            fmaf(wr2, n2.y, fmaf(wr1, n1.y, wr0 * n0.y)),
            fmaf(wr2, n2.z, fmaf(wr1, n1.z, wr0 * n0.z)),
            fmaf(wr2, n2.w, fmaf(wr1, n1.w, wr0 * n0.w)));
        local_ss1 += fmaf(out_acc.x, out_acc.x, fmaf(out_acc.y, out_acc.y, fmaf(out_acc.z, out_acc.z, out_acc.w * out_acc.w)));
        if (has_sec) {
            out_sacc = make_float4(
                fmaf(swr2, n2.x, fmaf(swr1, n1.x, swr0 * n0.x)),
                fmaf(swr2, n2.y, fmaf(swr1, n1.y, swr0 * n0.y)),
                fmaf(swr2, n2.z, fmaf(swr1, n1.z, swr0 * n0.z)),
                fmaf(swr2, n2.w, fmaf(swr1, n1.w, swr0 * n0.w)));
            local_ss2 += fmaf(out_sacc.x, out_sacc.x, fmaf(out_sacc.y, out_sacc.y, fmaf(out_sacc.z, out_sacc.z, out_sacc.w * out_sacc.w)));
        }
    };

    if (i0 < h4) hc3_step(i0, h0_a, h1_a, h2_a, acc_a, sacc_a);
    if (i1 < h4) hc3_step(i1, h0_b, h1_b, h2_b, acc_b, sacc_b);

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) local_ss1 += subwarp32_xor(local_ss1, sh);
    if (lane == 0u) s_w1[warp] = local_ss1;
    if (has_sec) {
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) local_ss2 += subwarp32_xor(local_ss2, sh);
        if (lane == 0u) s_w2[warp] = local_ss2;
    }
    p2p_lds_barrier();

    float tot1 = (lane < 16u) ? s_w1[lane] : 0.0f;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) tot1 += subwarp32_xor(tot1, sh);
    const float inv_rms1 = rsqrtf(tot1 / static_cast<float>(hidden_dim) + eps);
    float inv_rms2 = 0.0f;
    if (has_sec) {
        float tot2 = (lane < 16u) ? s_w2[lane] : 0.0f;
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) tot2 += subwarp32_xor(tot2, sh);
        inv_rms2 = rsqrtf(tot2 / static_cast<float>(hidden_dim) + eps);
    }

    float4* out_t4  = reinterpret_cast<float4*>(X_out + static_cast<std::size_t>(t) * hidden_dim);
    float4* sout_t4 = has_sec ? reinterpret_cast<float4*>(SX_out + static_cast<std::size_t>(t) * hidden_dim) : nullptr;
    const uint32_t n_blks = hidden_dim >> 5u;
    RadGgmlQ8_1* q8_t  = Q8_out  ? (Q8_out  + static_cast<std::size_t>(t) * n_blks) : nullptr;
    RadGgmlQ8_1* sq8_t = SQ8_out ? (SQ8_out + static_cast<std::size_t>(t) * n_blks) : nullptr;

    if (i0 < h4) {
        const float4 ov1 = make_float4(acc_a.x * inv_rms1 * nw_a.x, acc_a.y * inv_rms1 * nw_a.y,
                                       acc_a.z * inv_rms1 * nw_a.z, acc_a.w * inv_rms1 * nw_a.w);
        out_t4[i0] = ov1;
        if (q8_t) q8_1_emit_8lane_f4(ov1, &q8_t[i0 >> 3u], i0 & 7u);
        if (has_sec) {
            const float4 ov2 = make_float4(sacc_a.x * inv_rms2 * snw_a.x, sacc_a.y * inv_rms2 * snw_a.y,
                                           sacc_a.z * inv_rms2 * snw_a.z, sacc_a.w * inv_rms2 * snw_a.w);
            sout_t4[i0] = ov2;
            if (sq8_t) q8_1_emit_8lane_f4(ov2, &sq8_t[i0 >> 3u], i0 & 7u);
        }
    }
    if (i1 < h4) {
        const float4 ov1 = make_float4(acc_b.x * inv_rms1 * nw_b.x, acc_b.y * inv_rms1 * nw_b.y,
                                       acc_b.z * inv_rms1 * nw_b.z, acc_b.w * inv_rms1 * nw_b.w);
        out_t4[i1] = ov1;
        if (q8_t) q8_1_emit_8lane_f4(ov1, &q8_t[i1 >> 3u], i1 & 7u);
        if (has_sec) {
            const float4 ov2 = make_float4(sacc_b.x * inv_rms2 * snw_b.x, sacc_b.y * inv_rms2 * snw_b.y,
                                           sacc_b.z * inv_rms2 * snw_b.z, sacc_b.w * inv_rms2 * snw_b.w);
            sout_t4[i1] = ov2;
            if (sq8_t) q8_1_emit_8lane_f4(ov2, &sq8_t[i1 >> 3u], i1 & 7u);
        }
    }
}

// Wave I1: Fused 2-GPU P2P BF16 AllReduce + RMSNorm + Q8_1 (NemoChonk latent MoE routed_norm: cols=768, M<=8!).
// Grid = (rows), block = 256 (supports cols <= 2048, (cols & 31) == 0).
__global__ void __launch_bounds__(256)
k_p2p_ar_rmsnorm_q8_2rank_bf16(const float* __restrict__ my_x,
                               const float* __restrict__ W_norm,
                               float* __restrict__ Y_out,
                               RadGgmlQ8_1* __restrict__ Q8_out,
                               uint32_t* my_rx_base,
                               uint32_t* peer_rx_base,
                               uint32_t* my_flags,
                               uint32_t* peer_flags,
                               uint32_t* my_ctrs,
                               uint32_t rows, uint32_t cols,
                               float eps, uint32_t add_one, uint32_t slot_stride_u32) {
    const uint32_t t = blockIdx.x;
    if (t >= rows) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t q4_count = cols >> 3u; // <= 256 for cols <= 2048
    const uint32_t h4       = cols >> 2u; // <= 512 for cols <= 2048

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_slot;
    __shared__ uint32_t s_red[8];
    __shared__ uint32_t s_red_rx[8];
    __shared__ uint32_t s_ok;
    __shared__ float    s_y[2048];
    __shared__ float    s_w[8];

    const uint32_t nb = gridDim.x;
    uint32_t seq, slot;
    p2p_advance_counters<256u>(my_ctrs, t, nb, tid, s_seq, s_slot, seq, slot);
    uint32_t* tx_dst = peer_rx_base + static_cast<std::size_t>(slot) * slot_stride_u32;
    const uint32_t* rx_src = my_rx_base + static_cast<std::size_t>(slot) * slot_stride_u32;

    const uint32_t q4_beg = t * q4_count;
    float4 my_v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 my_v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint32_t tx_chk = 0u;
    if (tid < q4_count) {
        const uint32_t q = q4_beg + tid;
        const float4* a4 = reinterpret_cast<const float4*>(my_x + (q << 3u));
        my_v0 = a4[0];
        my_v1 = a4[1];
        const uint4 pk = p2p_pack_bf16_u4(my_v0, my_v1);
            p2p_st_u4_uncached(tx_dst, q, pk);
            tx_chk = p2p_hash_u4(pk, q);
    }
    p2p_publish_checksum<8u>(tx_chk, s_red, peer_flags, slot, t, seq, tid, warp, lane);

    // Overlap W_norm DRAM preload with peer PCIe RTT!
    const float4* WN_4 = reinterpret_cast<const float4*>(W_norm);
    const uint32_t i0 = tid;
    const uint32_t i1 = tid + 256u;
    float4 nw_a = (i0 < h4) ? WN_4[i0] : make_float4(0,0,0,0);
    float4 nw_b = (i1 < h4) ? WN_4[i1] : make_float4(0,0,0,0);

    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    uint4 rx = make_uint4(0u, 0u, 0u, 0u);
    for (;;) {
        const uint32_t want = (tid == 0u)
            ? __hip_atomic_load(&my_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + t],
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        uint32_t h_chk = 0u;
        if (tid < q4_count) {
            const uint32_t q = q4_beg + tid;
            rx = p2p_ld_u4_uncached(rx_src, q);
            h_chk = p2p_hash_u4(rx, q);
        }
        if (p2p_check_rx_hash<8u>(h_chk, want, seq, t0, s_red_rx, s_ok, tid, warp, lane)) break;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(1);
    }

    if (tid < q4_count) {
        p2p_add_bf16_u4(rx, my_v0, my_v1);
        float4* sy4 = reinterpret_cast<float4*>(s_y);
        sy4[tid * 2u + 0u] = my_v0;
        sy4[tid * 2u + 1u] = my_v1;
    }
    p2p_lds_barrier();

    const float4* sy4 = reinterpret_cast<const float4*>(s_y);
    float4 ya = make_float4(0,0,0,0), yb = make_float4(0,0,0,0);
    float local_ss = 0.0f;
    if (i0 < h4) {
        ya = sy4[i0];
        local_ss += fmaf(ya.x, ya.x, fmaf(ya.y, ya.y, fmaf(ya.z, ya.z, ya.w * ya.w)));
    }
    if (i1 < h4) {
        yb = sy4[i1];
        local_ss += fmaf(yb.x, yb.x, fmaf(yb.y, yb.y, fmaf(yb.z, yb.z, yb.w * yb.w)));
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) local_ss += subwarp32_xor(local_ss, sh);
    if (lane == 0u) s_w[warp] = local_ss;
    p2p_lds_barrier();

    float tot = (lane < 8u) ? s_w[lane] : 0.0f;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) tot += subwarp32_xor(tot, sh);
    const float inv_rms = rsqrtf(tot / static_cast<float>(cols) + eps);
    const float wadd = add_one ? 1.0f : 0.0f;

    float4* out_t4 = reinterpret_cast<float4*>(Y_out + static_cast<std::size_t>(t) * cols);
    const uint32_t n_blks = cols >> 5u;
    RadGgmlQ8_1* q8_t = Q8_out ? (Q8_out + static_cast<std::size_t>(t) * n_blks) : nullptr;
    if (i0 < h4) {
        const float4 ov = make_float4(
            ya.x * inv_rms * (nw_a.x + wadd), ya.y * inv_rms * (nw_a.y + wadd),
            ya.z * inv_rms * (nw_a.z + wadd), ya.w * inv_rms * (nw_a.w + wadd));
        out_t4[i0] = ov;
        if (q8_t) q8_1_emit_8lane_f4(ov, &q8_t[i0 >> 3u], i0 & 7u);
    }
    if (i1 < h4) {
        const float4 ov = make_float4(
            yb.x * inv_rms * (nw_b.x + wadd), yb.y * inv_rms * (nw_b.y + wadd),
            yb.z * inv_rms * (nw_b.z + wadd), yb.w * inv_rms * (nw_b.w + wadd));
        out_t4[i1] = ov;
        if (q8_t) q8_1_emit_8lane_f4(ov, &q8_t[i1 >> 3u], i1 & 7u);
    }
}

// Direct 2-GPU P2P in-place sum kernel: reads peer BAR via float4, writes sum to both GPUs!
__global__ void __launch_bounds__(256)
k_p2p_allreduce_pair_f32(float* __restrict__ a, float* __restrict__ b, uint32_t count) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t n4 = count >> 2u;
    if (idx < n4) {
        float4* a4 = reinterpret_cast<float4*>(a);
        float4* b4 = reinterpret_cast<float4*>(b);
        const float4 va = a4[idx];
        const float4 vb = b4[idx];
        const float4 vs = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
        a4[idx] = vs;
        b4[idx] = vs;
        return;
    }
    const uint32_t tail_base = n4 << 2u;
    const uint32_t ti = idx - n4;
    if (tail_base + ti < count) {
        const float s = a[tail_base + ti] + b[tail_base + ti];
        a[tail_base + ti] = s;
        b[tail_base + ti] = s;
    }
}

// Fused 2-GPU P2P BF16 AllReduce + Dynamic HC Write + Grouped RMSNorm + Q8_1 (Qwen4: HC=4, H=2048)!
__global__ void __launch_bounds__(512)
k_p2p_ar_hc_write_norm_q8_2rank_bf16(const float* __restrict__ my_y,
                                     float* __restrict__ H,
                                     const float* __restrict__ Inj,
                                     const float* __restrict__ W_norm,
                                     float* __restrict__ N_out,
                                     RadGgmlQ8_1* __restrict__ N_q8,
                                     uint32_t* my_rx_base,
                                     uint32_t* peer_rx_base,
                                     uint32_t* my_flags,
                                     uint32_t* peer_flags,
                                     uint32_t* my_ctrs,
                                     uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count,
                                     float eps, uint32_t add_one, uint32_t slot_stride_u32) {
    const uint32_t t    = blockIdx.x;
    if (t >= tokens) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t q4_count = hidden_dim >> 3u;

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_slot;
    __shared__ uint32_t s_red[16];
    __shared__ uint32_t s_red_rx[16];
    __shared__ uint32_t s_ok;
    __shared__ float    s_y[2048];
    __shared__ float    s_h[4][2048];
    __shared__ float    s_w[4][16];

    const uint32_t nb = gridDim.x;
    uint32_t seq, slot;
    p2p_advance_counters<512u>(my_ctrs, t, nb, tid, s_seq, s_slot, seq, slot);
    uint32_t* tx_dst = peer_rx_base + static_cast<std::size_t>(slot) * slot_stride_u32;
    const uint32_t* rx_src = my_rx_base + static_cast<std::size_t>(slot) * slot_stride_u32;

    const uint32_t q4_beg = t * q4_count;
    float4 my_v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 my_v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint32_t tx_chk = 0u;
    if (tid < q4_count) {
        const uint32_t q = q4_beg + tid;
        const float4* a4 = reinterpret_cast<const float4*>(my_y + (q << 3u));
        my_v0 = a4[0];
        my_v1 = a4[1];
        const uint4 pk = p2p_pack_bf16_u4(my_v0, my_v1);
            p2p_st_u4_uncached(tx_dst, q, pk);
            tx_chk = p2p_hash_u4(pk, q);
    }
    p2p_publish_checksum<16u>(tx_chk, s_red, peer_flags, slot, t, seq, tid, warp, lane);

    // Overlap H_t[0..hc-1] + Inj DRAM preloads into LDS with the ~8us peer PCIe RTT!
    const uint32_t h4 = hidden_dim >> 2u;
    const uint32_t hn = hc_count * hidden_dim;
    float* H_t = H + static_cast<std::size_t>(t) * hn;
    float p_gains_pre[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (hc_count <= 4u && hidden_dim <= 2048u) {
        for (uint32_t c = 0u; c < hc_count; ++c) {
            p_gains_pre[c] = Inj[static_cast<std::size_t>(t) * hc_count + c];
        }
        if (tid < h4) {
            for (uint32_t c = 0u; c < hc_count; ++c) {
                reinterpret_cast<float4*>(s_h[c])[tid] =
                    reinterpret_cast<const float4*>(H_t + c * hidden_dim)[tid];
            }
        }
    }

    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    uint4 rx = make_uint4(0u, 0u, 0u, 0u);
    for (;;) {
        const uint32_t want = (tid == 0u)
            ? __hip_atomic_load(&my_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + t],
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        uint32_t h_chk = 0u;
        if (tid < q4_count) {
            const uint32_t q = q4_beg + tid;
            rx = p2p_ld_u4_uncached(rx_src, q);
            h_chk = p2p_hash_u4(rx, q);
        }
        if (p2p_check_rx_hash<16u>(h_chk, want, seq, t0, s_red_rx, s_ok, tid, warp, lane)) break;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(1);
    }

    if (tid < q4_count) {
        p2p_add_bf16_u4(rx, my_v0, my_v1);
        float4* sy4 = reinterpret_cast<float4*>(s_y);
        sy4[tid * 2u + 0u] = my_v0;
        sy4[tid * 2u + 1u] = my_v1;
    }
    p2p_lds_barrier();

    const float4 yv = (tid < h4) ? reinterpret_cast<const float4*>(s_y)[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint32_t n_slabs = hidden_dim >> 5u;
    float* N_t = N_out + static_cast<std::size_t>(t) * hn;
    RadGgmlQ8_1* Q8_t = N_q8 + static_cast<std::size_t>(t) * (hn >> 5u);

    if (hc_count <= 4u && hidden_dim <= 2048u) {
        // Single-barrier LDS-staged HC write + norm + Q8_1 (H_t & Inj already preloaded during PCIe RTT!)
        float ss_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (tid < h4) {
            for (uint32_t c = 0u; c < hc_count; ++c) {
                const uint32_t off = c * hidden_dim;
                float4* hp = reinterpret_cast<float4*>(H_t + off);
                float4 hv = reinterpret_cast<const float4*>(s_h[c])[tid];
                const float pg = p_gains_pre[c];
                hv.x = fmaf(pg, yv.x, hv.x);
                hv.y = fmaf(pg, yv.y, hv.y);
                hv.z = fmaf(pg, yv.z, hv.z);
                hv.w = fmaf(pg, yv.w, hv.w);
                hp[tid] = hv;
                reinterpret_cast<float4*>(s_h[c])[tid] = hv;
                ss_arr[c] = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, hv.w * hv.w)));
            }
        }
        for (uint32_t c = 0u; c < hc_count; ++c) {
            const float wsum = subwarp32_sum(ss_arr[c]);
            if (lane == 0u) s_w[c][warp] = wsum;
        }
        p2p_lds_barrier();
        const float inv_h = 1.0f / static_cast<float>(hidden_dim);
        for (uint32_t c = 0u; c < hc_count; ++c) {
            float tot = (lane < 16u) ? s_w[c][lane] : 0.0f;
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) tot += __shfl_xor(tot, sh, 32);
            const float inv_rms = rsqrtf(tot * inv_h + eps);
            if (tid < h4) {
                const uint32_t off = c * hidden_dim;
                const float4 hv = reinterpret_cast<const float4*>(s_h[c])[tid];
                const float4 wv = reinterpret_cast<const float4*>(W_norm + off)[tid];
                const float4 nv = add_one
                    ? make_float4(hv.x * inv_rms * (1.0f + wv.x), hv.y * inv_rms * (1.0f + wv.y),
                                  hv.z * inv_rms * (1.0f + wv.z), hv.w * inv_rms * (1.0f + wv.w))
                    : make_float4(hv.x * inv_rms * wv.x, hv.y * inv_rms * wv.y,
                                  hv.z * inv_rms * wv.z, hv.w * inv_rms * wv.w);
                reinterpret_cast<float4*>(N_t + off)[tid] = nv;
                q8_1_emit_8lane_f4(nv, &Q8_t[c * n_slabs + (tid >> 3u)], tid & 7u);
            }
        }
    } else {
        for (uint32_t c = 0u; c < hc_count; ++c) {
            const float p_gain = Inj[static_cast<std::size_t>(t) * hc_count + c];
            const uint32_t off = c * hidden_dim;
            float4 hv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float ss = 0.0f;
            if (tid < h4) {
                float4* hp = reinterpret_cast<float4*>(H_t + off);
                hv = hp[tid];
                hv.x = fmaf(p_gain, yv.x, hv.x);
                hv.y = fmaf(p_gain, yv.y, hv.y);
                hv.z = fmaf(p_gain, yv.z, hv.z);
                hv.w = fmaf(p_gain, yv.w, hv.w);
                hp[tid] = hv;
                ss = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, hv.w * hv.w)));
            }
            ss = subwarp32_sum(ss);
            if (lane == 0u) s_w[0][warp] = ss;
            p2p_lds_barrier();
            float tot = (lane < 16u) ? s_w[0][lane] : 0.0f;
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) tot += __shfl_xor(tot, sh, 32);
            const float inv_rms = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);
            if (tid < h4) {
                const float4 wv = reinterpret_cast<const float4*>(W_norm + off)[tid];
                const float4 nv = add_one
                    ? make_float4(hv.x * inv_rms * (1.0f + wv.x), hv.y * inv_rms * (1.0f + wv.y),
                                  hv.z * inv_rms * (1.0f + wv.z), hv.w * inv_rms * (1.0f + wv.w))
                    : make_float4(hv.x * inv_rms * wv.x, hv.y * inv_rms * wv.y,
                                  hv.z * inv_rms * wv.z, hv.w * inv_rms * wv.w);
                reinterpret_cast<float4*>(N_t + off)[tid] = nv;
                q8_1_emit_8lane_f4(nv, &Q8_t[c * n_slabs + (tid >> 3u)], tid & 7u);
            }
            if (c + 1u < hc_count) p2p_lds_barrier();
        }
    }
}


__global__ void __launch_bounds__(512)
k_p2p_ar_postnorm_add_prenorm_2rank_bf16(
    const float* __restrict__ my_buf,
    uint32_t* my_rx_bf16,
    uint32_t* peer_rx_bf16,
    uint32_t* my_flags,
    uint32_t* peer_flags,
    uint32_t* __restrict__ my_ctrs,
    const float* __restrict__ h_in,
    const float* __restrict__ w_post,
    const float* __restrict__ w_pre,
    float* __restrict__ h_out,
    float* __restrict__ y_out,
    uint2* __restrict__ y_f16_u2,
    RadGgmlQ8_1* __restrict__ y_q8,
    const float* __restrict__ w_rtr,
    float* __restrict__ rtr_out,
    const float* __restrict__ w_pre2,
    float* __restrict__ exp_out,
    RadGgmlQ8_1* __restrict__ exp_q8,
    uint2* __restrict__ exp_f16_u2,
    uint32_t rows,
    uint32_t cols,
    uint32_t slot_stride_u32,
    float post_eps,
    float pre_eps,
    uint32_t add_one,
    float layer_scalar = 1.0f) {
    const uint32_t b    = blockIdx.x;   // row index (0..rows-1)
    const uint32_t nb   = gridDim.x;    // == rows (<= 6 <= kP2pMaxBlocks)
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_slot;
    __shared__ uint32_t s_red[16];
    __shared__ uint32_t s_red_rx[16];
    __shared__ uint32_t s_ok;
    __shared__ float s_flt[16];

    const uint32_t q4_row = cols >> 3u;  // cols/8 (<= 1024 for cols <= 8192 -> <= 2 iters per 512 threads!)
    const uint32_t q4_off = b * q4_row;
    const std::size_t row_base = static_cast<std::size_t>(b) * cols;

    float4 xv0[2], xv1[2];
    #pragma unroll
    for (uint32_t k = 0u; k < 2u; ++k) {
        const uint32_t q = tid + k * 512u;
        if (q < q4_row) {
            const uint32_t e = q << 3u;
            xv0[k] = *reinterpret_cast<const float4*>(my_buf + row_base + e);
            xv1[k] = *reinterpret_cast<const float4*>(my_buf + row_base + e + 4u);
        }
    }

    // 1. Lockstep handshake counters (compatible with k_p2p_ar_2rank_bf16!)
    uint32_t seq, slot;
    p2p_advance_counters<512u>(my_ctrs, b, nb, tid, s_seq, s_slot, seq, slot);

    uint32_t* const tx_dst = peer_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;
    const uint32_t* const rx_src = my_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;

    // 2. Posted PCIe write of BF16x8 + Murmur3 checksum
    uint32_t h_put = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 2u; ++k) {
        const uint32_t q = tid + k * 512u;
        if (q < q4_row) {
            const uint32_t gq = q4_off + q;
            const uint4 pk = p2p_pack_bf16_u4(xv0[k], xv1[k]);
            p2p_st_u4_uncached(tx_dst, gq, pk);
            h_put += p2p_hash_u4(pk, gq);
        }
    }
    p2p_publish_checksum<16u>(h_put, s_red, peer_flags, slot, b, seq, tid, warp, lane);

    // Overlap h_in + w_post DRAM preloads (53 KB for H=6656) into registers with peer PCIe RTT!
    const float4* h4  = reinterpret_cast<const float4*>(h_in + row_base);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_pre);
    float4* ho4       = reinterpret_cast<float4*>(h_out + row_base);
    float4* yo4       = reinterpret_cast<float4*>(y_out + row_base);
    uint2* f16_row    = y_f16_u2 ? (y_f16_u2 + static_cast<std::size_t>(b) * (cols >> 2u)) : nullptr;
    float4 hv0_pre[2], hv1_pre[2], wp0_pre[2], wp1_pre[2];
    #pragma unroll
    for (uint32_t k = 0u; k < 2u; ++k) {
        const uint32_t q = tid + k * 512u;
        if (q < q4_row) {
            const uint32_t c0 = q << 1u;
            const uint32_t c1 = c0 + 1u;
            hv0_pre[k] = h4[c0];  hv1_pre[k] = h4[c1];
            wp0_pre[k] = wp4[c0]; wp1_pre[k] = wp4[c1];
        }
    }

    // 4. Verify peer posted writes landed
    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    uint4 rx[2];
    for (;;) {
        const uint32_t want = (tid == 0u)
            ? __hip_atomic_load(&my_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + b],
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        uint32_t h_chk = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t q = tid + k * 512u;
            if (q < q4_row) {
                const uint32_t gq = q4_off + q;
                rx[k] = p2p_ld_u4_uncached(rx_src, gq);
                h_chk += p2p_hash_u4(rx[k], gq);
            }
        }
        if (p2p_check_rx_hash<16u>(h_chk, want, seq, t0, s_red_rx, s_ok, tid, warp, lane)) break;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(1);
    }

    // 5. Sum local + peer in registers & compute post-norm RMS
    float ss_x = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 2u; ++k) {
        const uint32_t q = tid + k * 512u;
        if (q < q4_row) {
            p2p_add_bf16_u4(rx[k], xv0[k], xv1[k]);
            ss_x = fmaf(xv0[k].x, xv0[k].x, fmaf(xv0[k].y, xv0[k].y, fmaf(xv0[k].z, xv0[k].z, fmaf(xv0[k].w, xv0[k].w, ss_x))));
            ss_x = fmaf(xv1[k].x, xv1[k].x, fmaf(xv1[k].y, xv1[k].y, fmaf(xv1[k].z, xv1[k].z, fmaf(xv1[k].w, xv1[k].w, ss_x))));
        }
    }
    ss_x = subwarp32_sum(ss_x);
    if (lane == 0u) s_flt[warp] = ss_x;
    p2p_lds_barrier();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) tot += s_flt[i];
        s_flt[0] = rsqrtf(tot / static_cast<float>(cols) + post_eps);
    }
    p2p_lds_barrier();
    const float inv_post = s_flt[0];

    // 6. Post-norm + Residual add -> store h_out & accumulate pre-norm RMS (uses RTT-preloaded h_in & w_post!)
    float ss_h = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 2u; ++k) {
        const uint32_t q = tid + k * 512u;
        if (q < q4_row) {
            const uint32_t c0 = q << 1u;
            const uint32_t c1 = c0 + 1u;
            const float4 wp0 = wp0_pre[k], wp1 = wp1_pre[k];
            const float4 hv0 = hv0_pre[k], hv1 = hv1_pre[k];
            if (add_one) {
                xv0[k] = make_float4(fmaf(xv0[k].x * inv_post, 1.0f + wp0.x, hv0.x),
                                     fmaf(xv0[k].y * inv_post, 1.0f + wp0.y, hv0.y),
                                     fmaf(xv0[k].z * inv_post, 1.0f + wp0.z, hv0.z),
                                     fmaf(xv0[k].w * inv_post, 1.0f + wp0.w, hv0.w));
                xv1[k] = make_float4(fmaf(xv1[k].x * inv_post, 1.0f + wp1.x, hv1.x),
                                     fmaf(xv1[k].y * inv_post, 1.0f + wp1.y, hv1.y),
                                     fmaf(xv1[k].z * inv_post, 1.0f + wp1.z, hv1.z),
                                     fmaf(xv1[k].w * inv_post, 1.0f + wp1.w, hv1.w));
            } else {
                xv0[k] = make_float4(fmaf(xv0[k].x * inv_post, wp0.x, hv0.x),
                                     fmaf(xv0[k].y * inv_post, wp0.y, hv0.y),
                                     fmaf(xv0[k].z * inv_post, wp0.z, hv0.z),
                                     fmaf(xv0[k].w * inv_post, wp0.w, hv0.w));
                xv1[k] = make_float4(fmaf(xv1[k].x * inv_post, wp1.x, hv1.x),
                                     fmaf(xv1[k].y * inv_post, wp1.y, hv1.y),
                                     fmaf(xv1[k].z * inv_post, wp1.z, hv1.z),
                                     fmaf(xv1[k].w * inv_post, wp1.w, hv1.w));
            }
            if (layer_scalar != 1.0f) {
                xv0[k] = make_float4(xv0[k].x * layer_scalar, xv0[k].y * layer_scalar, xv0[k].z * layer_scalar, xv0[k].w * layer_scalar);
                xv1[k] = make_float4(xv1[k].x * layer_scalar, xv1[k].y * layer_scalar, xv1[k].z * layer_scalar, xv1[k].w * layer_scalar);
            }
            ho4[c0] = xv0[k];
            ho4[c1] = xv1[k];
            ss_h = fmaf(xv0[k].x, xv0[k].x, fmaf(xv0[k].y, xv0[k].y, fmaf(xv0[k].z, xv0[k].z, fmaf(xv0[k].w, xv0[k].w, ss_h))));
            ss_h = fmaf(xv1[k].x, xv1[k].x, fmaf(xv1[k].y, xv1[k].y, fmaf(xv1[k].z, xv1[k].z, fmaf(xv1[k].w, xv1[k].w, ss_h))));
        }
    }
    if (!w_pre || !y_out) return;
    ss_h = subwarp32_sum(ss_h);
    if (lane == 0u) s_flt[warp] = ss_h;
    p2p_lds_barrier();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) tot += s_flt[i];
        s_flt[0] = rsqrtf(tot / static_cast<float>(cols) + pre_eps);
    }
    p2p_lds_barrier();
    const float inv_pre = s_flt[0];

    auto pk_u2 = [](float4 v) -> uint2 {
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                          *reinterpret_cast<const uint32_t*>(&h1));
    };

    // 7. Next Pre-norm -> store y_out (+ direct FP16x2 / Q8_1 pack + optional Gemma4 router/pre2 norms!)
    const uint32_t n_q8_blks = cols >> 5u;
    RadGgmlQ8_1* y_q8_row = y_q8 ? (y_q8 + static_cast<std::size_t>(b) * n_q8_blks) : nullptr;
    const float4* wr4 = w_rtr ? reinterpret_cast<const float4*>(w_rtr) : nullptr;
    float4* ro4 = rtr_out ? reinterpret_cast<float4*>(rtr_out + row_base) : nullptr;
    const float4* w2_4 = w_pre2 ? reinterpret_cast<const float4*>(w_pre2) : nullptr;
    float4* eo4 = exp_out ? reinterpret_cast<float4*>(exp_out + row_base) : nullptr;
    RadGgmlQ8_1* e_q8_row = exp_q8 ? (exp_q8 + static_cast<std::size_t>(b) * n_q8_blks) : nullptr;
    uint2* e_f16_row = exp_f16_u2 ? (exp_f16_u2 + static_cast<std::size_t>(b) * (cols >> 2u)) : nullptr;
    #pragma unroll
    for (uint32_t k = 0u; k < 2u; ++k) {
        const uint32_t q = tid + k * 512u;
        if (q < q4_row) {
            const uint32_t c0 = q << 1u;
            const uint32_t c1 = c0 + 1u;
            const float4 wn0 = wn4[c0], wn1 = wn4[c1];
            float4 y0, y1;
            if (add_one) {
                y0 = make_float4(xv0[k].x * inv_pre * (1.0f + wn0.x), xv0[k].y * inv_pre * (1.0f + wn0.y),
                                 xv0[k].z * inv_pre * (1.0f + wn0.z), xv0[k].w * inv_pre * (1.0f + wn0.w));
                y1 = make_float4(xv1[k].x * inv_pre * (1.0f + wn1.x), xv1[k].y * inv_pre * (1.0f + wn1.y),
                                 xv1[k].z * inv_pre * (1.0f + wn1.z), xv1[k].w * inv_pre * (1.0f + wn1.w));
            } else {
                y0 = make_float4(xv0[k].x * inv_pre * wn0.x, xv0[k].y * inv_pre * wn0.y,
                                 xv0[k].z * inv_pre * wn0.z, xv0[k].w * inv_pre * wn0.w);
                y1 = make_float4(xv1[k].x * inv_pre * wn1.x, xv1[k].y * inv_pre * wn1.y,
                                 xv1[k].z * inv_pre * wn1.z, xv1[k].w * inv_pre * wn1.w);
            }
            yo4[c0] = y0;
            yo4[c1] = y1;
            if (f16_row) {
                f16_row[c0] = pk_u2(y0);
                f16_row[c1] = pk_u2(y1);
            }
            if (y_q8_row) {
                q8_1_emit_4lane_f4x2(y0, y1, &y_q8_row[q >> 2u], q & 3u);
            }
            if (wr4 && ro4) {
                const float4 wr0 = wr4[c0], wr1 = wr4[c1];
                ro4[c0] = make_float4(xv0[k].x * inv_pre * wr0.x, xv0[k].y * inv_pre * wr0.y,
                                      xv0[k].z * inv_pre * wr0.z, xv0[k].w * inv_pre * wr0.w);
                ro4[c1] = make_float4(xv1[k].x * inv_pre * wr1.x, xv1[k].y * inv_pre * wr1.y,
                                      xv1[k].z * inv_pre * wr1.z, xv1[k].w * inv_pre * wr1.w);
            }
            if (w2_4 && eo4) {
                const float4 wp0 = w2_4[c0], wp1 = w2_4[c1];
                float4 e0, e1;
                if (add_one) {
                    e0 = make_float4(xv0[k].x * inv_pre * (1.0f + wp0.x), xv0[k].y * inv_pre * (1.0f + wp0.y),
                                     xv0[k].z * inv_pre * (1.0f + wp0.z), xv0[k].w * inv_pre * (1.0f + wp0.w));
                    e1 = make_float4(xv1[k].x * inv_pre * (1.0f + wp1.x), xv1[k].y * inv_pre * (1.0f + wp1.y),
                                     xv1[k].z * inv_pre * (1.0f + wp1.z), xv1[k].w * inv_pre * (1.0f + wp1.w));
                } else {
                    e0 = make_float4(xv0[k].x * inv_pre * wp0.x, xv0[k].y * inv_pre * wp0.y,
                                     xv0[k].z * inv_pre * wp0.z, xv0[k].w * inv_pre * wp0.w);
                    e1 = make_float4(xv1[k].x * inv_pre * wp1.x, xv1[k].y * inv_pre * wp1.y,
                                     xv1[k].z * inv_pre * wp1.z, xv1[k].w * inv_pre * wp1.w);
                }
                eo4[c0] = e0;
                eo4[c1] = e1;
                if (e_f16_row) {
                    e_f16_row[c0] = pk_u2(e0);
                    e_f16_row[c1] = pk_u2(e1);
                }
                if (e_q8_row) {
                    q8_1_emit_4lane_f4x2(e0, e1, &e_q8_row[q >> 2u], q & 3u);
                }
            }
        }
    }
}

// Fused Dual-Arm P2P BF16 AllReduce + PostNorm1 + PostNorm2 + Add + PostNorm + Residual + LayerScalar + optional Next PreNorm (+ Q8_1/FP16).
// Eliminates 4 copy_buffers + 4 rmsnorms + 2 adds + 1 scale_add + 1 quantize_q8_1 per layer on Gemma 4 26B-A4B (360+ nodes/token!).
// Grid = (rows), block = 512 (supports cols <= 4096, (cols & 7) == 0).
__global__ void __launch_bounds__(512)
k_p2p_ar_dual_postnorm_add_prenorm_2rank_bf16(
    const float* __restrict__ my_a,
    const float* __restrict__ my_b,
    uint32_t* my_rx_bf16,
    uint32_t* peer_rx_bf16,
    uint32_t* my_flags,
    uint32_t* peer_flags,
    uint32_t* __restrict__ my_ctrs,
    const float* __restrict__ h_in,
    const float* __restrict__ w_post1,
    const float* __restrict__ w_post2,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next_pre,
    float* __restrict__ h_out,
    float* __restrict__ y_out,
    uint2* __restrict__ y_f16_u2,
    RadGgmlQ8_1* __restrict__ y_q8,
    uint32_t rows,
    uint32_t cols,
    uint32_t slot_stride_u32,
    float rms_eps,
    float post_eps,
    float layer_scalar,
    uint32_t add_one) {
    const uint32_t b    = blockIdx.x;   // row index (0..rows-1)
    const uint32_t nb   = gridDim.x;    // == rows (<= 6)
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_slot;
    __shared__ uint32_t s_red[16];
    __shared__ uint32_t s_red_rx[16];
    __shared__ uint32_t s_ok;
    __shared__ float s_flt[16];
    __shared__ float s_flt2[16];

    const uint32_t q4_row = cols >> 3u;   // <= 512 for cols <= 4096
    const uint32_t q4_off_a = (b * 2u + 0u) * q4_row;
    const uint32_t q4_off_b = (b * 2u + 1u) * q4_row;
    const std::size_t row_base = static_cast<std::size_t>(b) * cols;

    float4 av0 = make_float4(0,0,0,0), av1 = make_float4(0,0,0,0);
    float4 bv0 = make_float4(0,0,0,0), bv1 = make_float4(0,0,0,0);
    if (tid < q4_row) {
        const uint32_t e = tid << 3u;
        av0 = *reinterpret_cast<const float4*>(my_a + row_base + e);
        av1 = *reinterpret_cast<const float4*>(my_a + row_base + e + 4u);
        bv0 = *reinterpret_cast<const float4*>(my_b + row_base + e);
        bv1 = *reinterpret_cast<const float4*>(my_b + row_base + e + 4u);
    }

    // 1. Lockstep handshake counters (compatible with all other 2-rank P2P kernels!)
    uint32_t seq, slot;
    p2p_advance_counters<512u>(my_ctrs, b, nb, tid, s_seq, s_slot, seq, slot);

    uint32_t* const tx_dst = peer_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;
    const uint32_t* const rx_src = my_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;

    // 2. Posted PCIe write of BOTH arms in BF16x8 + combined Murmur3 checksum
    uint32_t h_put = 0u;
    if (tid < q4_row) {
                const uint32_t gqa = q4_off_a + tid;
        const uint32_t gqb = q4_off_b + tid;
        const uint4 pka = p2p_pack_bf16_u4(av0, av1);
        const uint4 pkb = p2p_pack_bf16_u4(bv0, bv1);
        p2p_st_u4_uncached(tx_dst, gqa, pka);
        p2p_st_u4_uncached(tx_dst, gqb, pkb);
        const uint32_t ia = gqa << 2u;
        const uint32_t ib = gqb << 2u;
        h_put += p2p_mix32(pka.x, ia) + p2p_mix32(pka.y, ia + 1u) +
                 p2p_mix32(pka.z, ia + 2u) + p2p_mix32(pka.w, ia + 3u) +
                 p2p_mix32(pkb.x, ib) + p2p_mix32(pkb.y, ib + 1u) +
                 p2p_mix32(pkb.z, ib + 2u) + p2p_mix32(pkb.w, ib + 3u);
    }
    p2p_publish_checksum<16u>(h_put, s_red, peer_flags, slot, b, seq, tid, warp, lane);

    // Preload h_in, w_post1, w_post2, w_post during peer PCIe RTT!
    const float4* h4   = reinterpret_cast<const float4*>(h_in + row_base);
    const float4* w1_4 = reinterpret_cast<const float4*>(w_post1);
    const float4* w2_4 = reinterpret_cast<const float4*>(w_post2);
    const float4* wp4  = reinterpret_cast<const float4*>(w_post);
    float4 hv0 = make_float4(0,0,0,0), hv1 = make_float4(0,0,0,0);
    float4 w1a = make_float4(0,0,0,0), w1b = make_float4(0,0,0,0);
    float4 w2a = make_float4(0,0,0,0), w2b = make_float4(0,0,0,0);
    float4 wpa = make_float4(0,0,0,0), wpb = make_float4(0,0,0,0);
    if (tid < q4_row) {
        const uint32_t c0 = tid << 1u;
        const uint32_t c1 = c0 + 1u;
        hv0 = h4[c0];   hv1 = h4[c1];
        w1a = w1_4[c0]; w1b = w1_4[c1];
        w2a = w2_4[c0]; w2b = w2_4[c1];
        wpa = wp4[c0];  wpb = wp4[c1];
    }

    // 3. Spin-verify peer posted writes landed
    const unsigned long long t0 = (tid == 0u) ? wall_clock64() : 0ull;
    uint4 rxa = make_uint4(0,0,0,0), rxb = make_uint4(0,0,0,0);
    for (;;) {
        const uint32_t want = (tid == 0u)
            ? __hip_atomic_load(&my_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + b],
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        uint32_t h_chk = 0u;
        if (tid < q4_row) {
            const uint32_t gqa = q4_off_a + tid;
            const uint32_t gqb = q4_off_b + tid;
            rxa = p2p_ld_u4_uncached(rx_src, gqa);
            rxb = p2p_ld_u4_uncached(rx_src, gqb);
            const uint32_t ia = gqa << 2u;
            const uint32_t ib = gqb << 2u;
            h_chk += p2p_mix32(rxa.x, ia) + p2p_mix32(rxa.y, ia + 1u) +
                     p2p_mix32(rxa.z, ia + 2u) + p2p_mix32(rxa.w, ia + 3u) +
                     p2p_mix32(rxb.x, ib) + p2p_mix32(rxb.y, ib + 1u) +
                     p2p_mix32(rxb.z, ib + 2u) + p2p_mix32(rxb.w, ib + 3u);
        }
        if (p2p_check_rx_hash<16u>(h_chk, want, seq, t0, s_red_rx, s_ok, tid, warp, lane)) break;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(1);
    }

    // 4. Sum both arms in registers & compute BOTH arm RMS norms in ONE barrier!
    float ss_a = 0.0f, ss_b = 0.0f;
    if (tid < q4_row) {
        p2p_add_bf16_u4(rxa, av0, av1);
        p2p_add_bf16_u4(rxb, bv0, bv1);
        ss_a = fmaf(av0.x, av0.x, fmaf(av0.y, av0.y, fmaf(av0.z, av0.z, fmaf(av0.w, av0.w, ss_a))));
        ss_a = fmaf(av1.x, av1.x, fmaf(av1.y, av1.y, fmaf(av1.z, av1.z, fmaf(av1.w, av1.w, ss_a))));
        ss_b = fmaf(bv0.x, bv0.x, fmaf(bv0.y, bv0.y, fmaf(bv0.z, bv0.z, fmaf(bv0.w, bv0.w, ss_b))));
        ss_b = fmaf(bv1.x, bv1.x, fmaf(bv1.y, bv1.y, fmaf(bv1.z, bv1.z, fmaf(bv1.w, bv1.w, ss_b))));
    }
    ss_a = subwarp32_sum(ss_a);
    ss_b = subwarp32_sum(ss_b);
    if (lane == 0u) { s_flt[warp] = ss_a; s_flt2[warp] = ss_b; }
    p2p_lds_barrier();
    if (tid == 0u) {
        float ta = 0.0f, tb = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) { ta += s_flt[i]; tb += s_flt2[i]; }
        s_flt[0]  = rsqrtf(ta / static_cast<float>(cols) + rms_eps);
        s_flt2[0] = rsqrtf(tb / static_cast<float>(cols) + rms_eps);
    }
    p2p_lds_barrier();
    const float inv1 = s_flt[0];
    const float inv2 = s_flt2[0];

    // 5. Merge: m = rmsnorm1(a) + rmsnorm2(b), then compute post_ffn_norm RMS
    float4 mv0 = make_float4(0,0,0,0), mv1 = make_float4(0,0,0,0);
    float ss_m = 0.0f;
    if (tid < q4_row) {
        const float a1 = add_one ? 1.0f : 0.0f;
        mv0 = make_float4(av0.x * inv1 * (a1 + w1a.x) + bv0.x * inv2 * (a1 + w2a.x),
                          av0.y * inv1 * (a1 + w1a.y) + bv0.y * inv2 * (a1 + w2a.y),
                          av0.z * inv1 * (a1 + w1a.z) + bv0.z * inv2 * (a1 + w2a.z),
                          av0.w * inv1 * (a1 + w1a.w) + bv0.w * inv2 * (a1 + w2a.w));
        mv1 = make_float4(av1.x * inv1 * (a1 + w1b.x) + bv1.x * inv2 * (a1 + w2b.x),
                          av1.y * inv1 * (a1 + w1b.y) + bv1.y * inv2 * (a1 + w2b.y),
                          av1.z * inv1 * (a1 + w1b.z) + bv1.z * inv2 * (a1 + w2b.z),
                          av1.w * inv1 * (a1 + w1b.w) + bv1.w * inv2 * (a1 + w2b.w));
        ss_m = fmaf(mv0.x, mv0.x, fmaf(mv0.y, mv0.y, fmaf(mv0.z, mv0.z, fmaf(mv0.w, mv0.w, ss_m))));
        ss_m = fmaf(mv1.x, mv1.x, fmaf(mv1.y, mv1.y, fmaf(mv1.z, mv1.z, fmaf(mv1.w, mv1.w, ss_m))));
    }
    ss_m = subwarp32_sum(ss_m);
    if (lane == 0u) s_flt[warp] = ss_m;
    p2p_lds_barrier();
    if (tid == 0u) {
        float tm = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) tm += s_flt[i];
        s_flt[0] = rsqrtf(tm / static_cast<float>(cols) + post_eps);
    }
    p2p_lds_barrier();
    const float inv_post = s_flt[0];

    // 6. Residual add + optional layer_scalar -> store h_out & optionally compute next attn_norm (+ Q8_1 / FP16)!
    float4* ho4 = reinterpret_cast<float4*>(h_out + row_base);
    float ss_h = 0.0f;
    if (tid < q4_row) {
        const float a1 = add_one ? 1.0f : 0.0f;
        hv0 = make_float4(fmaf(mv0.x * inv_post, a1 + wpa.x, hv0.x) * layer_scalar,
                          fmaf(mv0.y * inv_post, a1 + wpa.y, hv0.y) * layer_scalar,
                          fmaf(mv0.z * inv_post, a1 + wpa.z, hv0.z) * layer_scalar,
                          fmaf(mv0.w * inv_post, a1 + wpa.w, hv0.w) * layer_scalar);
        hv1 = make_float4(fmaf(mv1.x * inv_post, a1 + wpb.x, hv1.x) * layer_scalar,
                          fmaf(mv1.y * inv_post, a1 + wpb.y, hv1.y) * layer_scalar,
                          fmaf(mv1.z * inv_post, a1 + wpb.z, hv1.z) * layer_scalar,
                          fmaf(mv1.w * inv_post, a1 + wpb.w, hv1.w) * layer_scalar);
        const uint32_t c0 = tid << 1u;
        const uint32_t c1 = c0 + 1u;
        ho4[c0] = hv0;
        ho4[c1] = hv1;
        if (w_next_pre && y_out) {
            ss_h = fmaf(hv0.x, hv0.x, fmaf(hv0.y, hv0.y, fmaf(hv0.z, hv0.z, fmaf(hv0.w, hv0.w, ss_h))));
            ss_h = fmaf(hv1.x, hv1.x, fmaf(hv1.y, hv1.y, fmaf(hv1.z, hv1.z, fmaf(hv1.w, hv1.w, ss_h))));
        }
    }
    if (!w_next_pre || !y_out) return;

    ss_h = subwarp32_sum(ss_h);
    if (lane == 0u) s_flt[warp] = ss_h;
    p2p_lds_barrier();
    if (tid == 0u) {
        float th = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) th += s_flt[i];
        s_flt[0] = rsqrtf(th / static_cast<float>(cols) + rms_eps);
    }
    p2p_lds_barrier();
    const float inv_pre = s_flt[0];

    auto pk_u2 = [](float4 v) -> uint2 {
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                          *reinterpret_cast<const uint32_t*>(&h1));
    };

    const float4* wn4 = reinterpret_cast<const float4*>(w_next_pre);
    float4* yo4 = reinterpret_cast<float4*>(y_out + row_base);
    uint2* f16_row = y_f16_u2 ? (y_f16_u2 + static_cast<std::size_t>(b) * (cols >> 2u)) : nullptr;
    RadGgmlQ8_1* q8_row = y_q8 ? (y_q8 + static_cast<std::size_t>(b) * (cols >> 5u)) : nullptr;
    if (tid < q4_row) {
        const uint32_t c0 = tid << 1u;
        const uint32_t c1 = c0 + 1u;
        const float4 wn0 = wn4[c0], wn1 = wn4[c1];
        const float a1 = add_one ? 1.0f : 0.0f;
        const float4 y0 = make_float4(hv0.x * inv_pre * (a1 + wn0.x), hv0.y * inv_pre * (a1 + wn0.y),
                                      hv0.z * inv_pre * (a1 + wn0.z), hv0.w * inv_pre * (a1 + wn0.w));
        const float4 y1 = make_float4(hv1.x * inv_pre * (a1 + wn1.x), hv1.y * inv_pre * (a1 + wn1.y),
                                      hv1.z * inv_pre * (a1 + wn1.z), hv1.w * inv_pre * (a1 + wn1.w));
        yo4[c0] = y0;
        yo4[c1] = y1;
        if (f16_row) {
            f16_row[c0] = pk_u2(y0);
            f16_row[c1] = pk_u2(y1);
        }
        if (q8_row) {
            q8_1_emit_4lane_f4x2(y0, y1, &q8_row[tid >> 2u], tid & 3u);
        }
    }
}


} // namespace si::gpu

#endif // __HIPCC__
