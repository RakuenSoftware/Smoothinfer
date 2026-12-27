#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "smoothinfer/hal.h"
#include "../common/ggml_gpu_kernels.h"
#include "../common/attn_gpu_kernels.h"
#include "../common/qwen4_gpu_kernels.h"
#include "../common/dflash2_gpu_kernels.h"

namespace si::hip {

namespace {

std::string hip_err_str(hipError_t e) {
    return std::string(hipGetErrorName(e)) + ": " + hipGetErrorString(e);
}

std::string clean_gcn_arch(const char* raw) {
    if (!raw || !raw[0]) return "amdgpu";
    std::string s(raw);
    if (auto colon = s.find(':'); colon != std::string::npos) {
        s.resize(colon);
    }
    return s;
}

// ============================================================================
// Wave32/Wave64-compatible AMD HIP Kernels (gfx906 MI50, gfx1100 7900XTX, gfx1103 780M, gfx120x)
// ============================================================================

__global__ void k_add(const float* a, const float* b, float* y, uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = a[i] + b[i];
}

__global__ void k_add_col_slice(const float* a, const float* b, float* y,
                                uint32_t count, uint32_t dst_stride, uint32_t src_stride, uint32_t dst_col_off) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const uint32_t row = i / src_stride;
        const uint32_t col = i - row * src_stride;
        const uint32_t di  = row * dst_stride + dst_col_off + col;
        y[di] = a[di] + b[i];
    }
}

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

// Zero-Event Full-Duplex Posted-Write BF16 P2P AllReduce (2-rank, RDNA3 gfx1100 verified!):
//   - Both GPUs launch concurrently on their own streams (0 hipEventRecord / 0 hipStreamWaitEvent!)
//   - Full-duplex PCIe posted writes of packed uint4 BF16x8 (2 B/elem -> 2x bandwidth, 0 non-posted reads!)
//   - Lockstep alternating double-buffer slots (slot 0 / slot 1) + Murmur3 checksum verification
//   - 100% device-resident counters -> HIP Graph capturable!
static constexpr uint32_t kP2pMaxBlocks = 32u;
static constexpr uint32_t kP2pChkSalt   = 0x6C8E9CF5u;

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
    uint32_t* const par = my_ctrs + kP2pMaxBlocks;
    if (tid == 0u)  s_seq  = atomicAdd(&my_ctrs[b], 1u) + 1u;
    if (tid == 32u) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (uint32_t j = b + (tid + 1u) * nb; j < kP2pMaxBlocks; j += 256u * nb) {
        atomicAdd(&par[j], 1u);
    }
    p2p_lds_barrier();
    const uint32_t seq  = s_seq;
    const uint32_t slot = s_slot;

    uint32_t* const tx_dst = peer_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;
    const uint32_t* const rx_src = my_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;

    // 2. Full-duplex PCIe POSTED WRITE: FP32 -> packed uint4 BF16x8 & Murmur3 hash!
    uint32_t h_put = 0u;
    if (single_q4) {
        if (has_sq) {
            uint4 pk;
            pk.x = p2p_f32_to_bf16_bits(pre_v0.x) | (p2p_f32_to_bf16_bits(pre_v0.y) << 16u);
            pk.y = p2p_f32_to_bf16_bits(pre_v0.z) | (p2p_f32_to_bf16_bits(pre_v0.w) << 16u);
            pk.z = p2p_f32_to_bf16_bits(pre_v1.x) | (p2p_f32_to_bf16_bits(pre_v1.y) << 16u);
            pk.w = p2p_f32_to_bf16_bits(pre_v1.z) | (p2p_f32_to_bf16_bits(pre_v1.w) << 16u);
            p2p_st_u4_uncached(tx_dst, sq, pk);
            const uint32_t idx = sq << 2u;
            h_put = p2p_mix32(pk.x, idx) + p2p_mix32(pk.y, idx + 1u) +
                    p2p_mix32(pk.z, idx + 2u) + p2p_mix32(pk.w, idx + 3u);
        }
    } else {
        const uint32_t full_q4_end = min(q4_end, total_pairs >> 2u);
        for (uint32_t q = q4_beg + tid; q < full_q4_end; q += 256u) {
            const uint32_t base_e = q << 3u;
            const float4 a0 = *reinterpret_cast<const float4*>(my_buf + base_e);
            const float4 a1 = *reinterpret_cast<const float4*>(my_buf + base_e + 4u);
            uint4 pk;
            pk.x = p2p_f32_to_bf16_bits(a0.x) | (p2p_f32_to_bf16_bits(a0.y) << 16u);
            pk.y = p2p_f32_to_bf16_bits(a0.z) | (p2p_f32_to_bf16_bits(a0.w) << 16u);
            pk.z = p2p_f32_to_bf16_bits(a1.x) | (p2p_f32_to_bf16_bits(a1.y) << 16u);
            pk.w = p2p_f32_to_bf16_bits(a1.z) | (p2p_f32_to_bf16_bits(a1.w) << 16u);
            p2p_st_u4_uncached(tx_dst, q, pk);
            const uint32_t idx = q << 2u;
            h_put += p2p_mix32(pk.x, idx) + p2p_mix32(pk.y, idx + 1u) +
                     p2p_mix32(pk.z, idx + 2u) + p2p_mix32(pk.w, idx + 3u);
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

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) h_put += __shfl_xor(h_put, sh, 32);
    if (lane == 0u) s_red[warp] = h_put;
    // Drain outstanding PCIe vector stores without invalidating local L1/L2 caches!
    p2p_wait_stores();
    p2p_lds_barrier();

    // 3. Single-atomic system-scope release: publish salted checksum directly (zero 2nd flag RTT!)
    if (tid == 0u) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_red[w];
        __hip_atomic_store(&peer_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + b],
                           tot + seq * kP2pChkSalt, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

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
                const uint32_t idx = sq << 2u;
                h_chk = p2p_mix32(rx.x, idx) + p2p_mix32(rx.y, idx + 1u) +
                        p2p_mix32(rx.z, idx + 2u) + p2p_mix32(rx.w, idx + 3u);
            }
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) h_chk += __shfl_xor(h_chk, sh, 32);
            if (lane == 0u) s_red_rx[warp] = h_chk;
            p2p_lds_barrier();
            if (tid == 0u) {
                uint32_t tot = 0u;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) tot += s_red_rx[w];
                const bool ok = ((tot + seq * kP2pChkSalt) == want);
                if (!ok && (wall_clock64() - t0 > 200000000ull)) __builtin_trap();
                s_ok = ok ? 1u : 0u;
            }
            p2p_lds_barrier();
            if (s_ok) break;
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
            __builtin_amdgcn_s_sleep(1);
        }
        if (has_sq) {
            const uint32_t base_e = sq << 3u;
            float4* a4 = reinterpret_cast<float4*>(my_buf + base_e);
            pre_v0.x += p2p_bf16_bits_to_f32(rx.x & 0xFFFFu);
            pre_v0.y += p2p_bf16_bits_to_f32(rx.x >> 16u);
            pre_v0.z += p2p_bf16_bits_to_f32(rx.y & 0xFFFFu);
            pre_v0.w += p2p_bf16_bits_to_f32(rx.y >> 16u);
            pre_v1.x += p2p_bf16_bits_to_f32(rx.z & 0xFFFFu);
            pre_v1.y += p2p_bf16_bits_to_f32(rx.z >> 16u);
            pre_v1.z += p2p_bf16_bits_to_f32(rx.w & 0xFFFFu);
            pre_v1.w += p2p_bf16_bits_to_f32(rx.w >> 16u);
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
            const uint32_t idx = q << 2u;
            h_chk += p2p_mix32(rx.x, idx) + p2p_mix32(rx.y, idx + 1u) +
                     p2p_mix32(rx.z, idx + 2u) + p2p_mix32(rx.w, idx + 3u);
        }
        const uint32_t tail_p_beg = max(p_beg, full_q4_end << 2u);
        for (uint32_t p = tail_p_beg + tid; p < p_end; p += 256u) {
            h_chk += p2p_mix32(p2p_ld_u32_uncached(rx_src, p), p);
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) h_chk += __shfl_xor(h_chk, sh, 32);
        if (lane == 0u) s_red_rx[warp] = h_chk;
        p2p_lds_barrier();
        if (tid == 0u) {
            uint32_t tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_red_rx[w];
            const bool ok = ((tot + seq * kP2pChkSalt) == want);
            if (!ok && (wall_clock64() - t0 > 200000000ull)) __builtin_trap();
            s_ok = ok ? 1u : 0u;
        }
        p2p_lds_barrier();
        if (s_ok) break;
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
        v0.x += p2p_bf16_bits_to_f32(rx.x & 0xFFFFu);
        v0.y += p2p_bf16_bits_to_f32(rx.x >> 16u);
        v0.z += p2p_bf16_bits_to_f32(rx.y & 0xFFFFu);
        v0.w += p2p_bf16_bits_to_f32(rx.y >> 16u);
        v1.x += p2p_bf16_bits_to_f32(rx.z & 0xFFFFu);
        v1.y += p2p_bf16_bits_to_f32(rx.z >> 16u);
        v1.z += p2p_bf16_bits_to_f32(rx.w & 0xFFFFu);
        v1.w += p2p_bf16_bits_to_f32(rx.w >> 16u);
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

    uint32_t* const par = my_ctrs + kP2pMaxBlocks;
    if (tid == 0u)  s_seq  = atomicAdd(&my_ctrs[b], 1u) + 1u;
    if (tid == 32u) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (uint32_t j = b + (tid + 1u) * nb; j < kP2pMaxBlocks; j += 256u * nb) {
        atomicAdd(&par[j], 1u);
    }
    p2p_lds_barrier();
    const uint32_t seq  = s_seq;
    const uint32_t slot = s_slot;

    uint32_t* const tx_dst = peer_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;
    const uint32_t* const rx_src = my_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;

    uint32_t h_put = 0u;
    if (single_q4) {
        if (has_sq) {
            uint4 pk;
            pk.x = p2p_f32_to_bf16_bits(pre_v0.x) | (p2p_f32_to_bf16_bits(pre_v0.y) << 16u);
            pk.y = p2p_f32_to_bf16_bits(pre_v0.z) | (p2p_f32_to_bf16_bits(pre_v0.w) << 16u);
            pk.z = p2p_f32_to_bf16_bits(pre_v1.x) | (p2p_f32_to_bf16_bits(pre_v1.y) << 16u);
            pk.w = p2p_f32_to_bf16_bits(pre_v1.z) | (p2p_f32_to_bf16_bits(pre_v1.w) << 16u);
            p2p_st_u4_uncached(tx_dst, sq, pk);
            const uint32_t idx = sq << 2u;
            h_put = p2p_mix32(pk.x, idx) + p2p_mix32(pk.y, idx + 1u) +
                    p2p_mix32(pk.z, idx + 2u) + p2p_mix32(pk.w, idx + 3u);
        }
    } else {
        for (uint32_t q = q4_beg + tid; q < q4_end; q += 256u) {
            const uint32_t base_e = q << 3u;
            const float4 a0 = *reinterpret_cast<const float4*>(my_y + base_e);
            const float4 a1 = *reinterpret_cast<const float4*>(my_y + base_e + 4u);
            uint4 pk;
            pk.x = p2p_f32_to_bf16_bits(a0.x) | (p2p_f32_to_bf16_bits(a0.y) << 16u);
            pk.y = p2p_f32_to_bf16_bits(a0.z) | (p2p_f32_to_bf16_bits(a0.w) << 16u);
            pk.z = p2p_f32_to_bf16_bits(a1.x) | (p2p_f32_to_bf16_bits(a1.y) << 16u);
            pk.w = p2p_f32_to_bf16_bits(a1.z) | (p2p_f32_to_bf16_bits(a1.w) << 16u);
            p2p_st_u4_uncached(tx_dst, q, pk);
            const uint32_t idx = q << 2u;
            h_put += p2p_mix32(pk.x, idx) + p2p_mix32(pk.y, idx + 1u) +
                     p2p_mix32(pk.z, idx + 2u) + p2p_mix32(pk.w, idx + 3u);
        }
    }

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) h_put += __shfl_xor(h_put, sh, 32);
    if (lane == 0u) s_red[warp] = h_put;
    p2p_wait_stores();
    p2p_lds_barrier();

    if (tid == 0u) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_red[w];
        __hip_atomic_store(&peer_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + b],
                           tot + seq * kP2pChkSalt, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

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
                const uint32_t idx = sq << 2u;
                h_chk = p2p_mix32(rx.x, idx) + p2p_mix32(rx.y, idx + 1u) +
                        p2p_mix32(rx.z, idx + 2u) + p2p_mix32(rx.w, idx + 3u);
            }
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) h_chk += __shfl_xor(h_chk, sh, 32);
            if (lane == 0u) s_red_rx[warp] = h_chk;
            p2p_lds_barrier();
            if (tid == 0u) {
                uint32_t tot = 0u;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) tot += s_red_rx[w];
                const bool ok = ((tot + seq * kP2pChkSalt) == want);
                if (!ok && (wall_clock64() - t0 > 200000000ull)) __builtin_trap();
                s_ok = ok ? 1u : 0u;
            }
            p2p_lds_barrier();
            if (s_ok) break;
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
            __builtin_amdgcn_s_sleep(1);
        }
        if (has_sq) {
            const uint32_t base_e = sq << 3u;
            pre_v0.x += p2p_bf16_bits_to_f32(rx.x & 0xFFFFu);
            pre_v0.y += p2p_bf16_bits_to_f32(rx.x >> 16u);
            pre_v0.z += p2p_bf16_bits_to_f32(rx.y & 0xFFFFu);
            pre_v0.w += p2p_bf16_bits_to_f32(rx.y >> 16u);
            pre_v1.x += p2p_bf16_bits_to_f32(rx.z & 0xFFFFu);
            pre_v1.y += p2p_bf16_bits_to_f32(rx.z >> 16u);
            pre_v1.z += p2p_bf16_bits_to_f32(rx.w & 0xFFFFu);
            pre_v1.w += p2p_bf16_bits_to_f32(rx.w >> 16u);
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
            const uint32_t idx = q << 2u;
            h_chk += p2p_mix32(rx.x, idx) + p2p_mix32(rx.y, idx + 1u) +
                     p2p_mix32(rx.z, idx + 2u) + p2p_mix32(rx.w, idx + 3u);
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) h_chk += __shfl_xor(h_chk, sh, 32);
        if (lane == 0u) s_red_rx[warp] = h_chk;
        p2p_lds_barrier();
        if (tid == 0u) {
            uint32_t tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_red_rx[w];
            const bool ok = ((tot + seq * kP2pChkSalt) == want);
            if (!ok && (wall_clock64() - t0 > 200000000ull)) __builtin_trap();
            s_ok = ok ? 1u : 0u;
        }
        p2p_lds_barrier();
        if (s_ok) break;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(1);
    }
    for (uint32_t q = q4_beg + tid; q < q4_end; q += 256u) {
        const uint4 rx = p2p_ld_u4_uncached(rx_src, q);
        const uint32_t base_e = q << 3u;
        float4 v0 = *reinterpret_cast<const float4*>(my_y + base_e);
        float4 v1 = *reinterpret_cast<const float4*>(my_y + base_e + 4u);
        v0.x += p2p_bf16_bits_to_f32(rx.x & 0xFFFFu); v0.y += p2p_bf16_bits_to_f32(rx.x >> 16u);
        v0.z += p2p_bf16_bits_to_f32(rx.y & 0xFFFFu); v0.w += p2p_bf16_bits_to_f32(rx.y >> 16u);
        v1.x += p2p_bf16_bits_to_f32(rx.z & 0xFFFFu); v1.y += p2p_bf16_bits_to_f32(rx.z >> 16u);
        v1.z += p2p_bf16_bits_to_f32(rx.w & 0xFFFFu); v1.w += p2p_bf16_bits_to_f32(rx.w >> 16u);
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
    uint32_t* const par = my_ctrs + kP2pMaxBlocks;
    if (tid == 0u)  s_seq  = atomicAdd(&my_ctrs[t], 1u) + 1u;
    if (tid == 32u) s_slot = (atomicAdd(&par[t], 1u) + 1u) & 1u;
    for (uint32_t j = t + (tid + 1u) * nb; j < kP2pMaxBlocks; j += 512u * nb) {
        atomicAdd(&par[j], 1u);
    }
    p2p_lds_barrier();

    const uint32_t seq  = s_seq;
    const uint32_t slot = s_slot;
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
        uint4 pk;
        pk.x = p2p_f32_to_bf16_bits(my_v0.x) | (p2p_f32_to_bf16_bits(my_v0.y) << 16u);
        pk.y = p2p_f32_to_bf16_bits(my_v0.z) | (p2p_f32_to_bf16_bits(my_v0.w) << 16u);
        pk.z = p2p_f32_to_bf16_bits(my_v1.x) | (p2p_f32_to_bf16_bits(my_v1.y) << 16u);
        pk.w = p2p_f32_to_bf16_bits(my_v1.z) | (p2p_f32_to_bf16_bits(my_v1.w) << 16u);
        p2p_st_u4_uncached(tx_dst, q, pk);
        const uint32_t idx = q << 2u;
        tx_chk = p2p_mix32(pk.x, idx) + p2p_mix32(pk.y, idx + 1u) +
                 p2p_mix32(pk.z, idx + 2u) + p2p_mix32(pk.w, idx + 3u);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) tx_chk += __shfl_xor(tx_chk, sh, 32);
    if (lane == 0u) s_red[warp] = tx_chk;
    p2p_wait_stores();
    p2p_lds_barrier();
    if (tid == 0u) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) tot += s_red[w];
        __hip_atomic_store(&peer_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + t],
                           tot + seq * kP2pChkSalt, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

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

    const unsigned long long t0 = wall_clock64();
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
            const uint32_t idx = q << 2u;
            h_chk = p2p_mix32(rx.x, idx) + p2p_mix32(rx.y, idx + 1u) +
                    p2p_mix32(rx.z, idx + 2u) + p2p_mix32(rx.w, idx + 3u);
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) h_chk += __shfl_xor(h_chk, sh, 32);
        if (lane == 0u) s_red_rx[warp] = h_chk;
        p2p_lds_barrier();
        if (tid == 0u) {
            uint32_t tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) tot += s_red_rx[w];
            const bool ok = ((tot + seq * kP2pChkSalt) == want);
            if (!ok && (wall_clock64() - t0 > 200000000ull)) __builtin_trap();
            s_ok = ok ? 1u : 0u;
        }
        p2p_lds_barrier();
        if (s_ok) break;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(1);
    }

    if (tid < q4_count) {
        my_v0.x += p2p_bf16_bits_to_f32(rx.x & 0xFFFFu);
        my_v0.y += p2p_bf16_bits_to_f32(rx.x >> 16u);
        my_v0.z += p2p_bf16_bits_to_f32(rx.y & 0xFFFFu);
        my_v0.w += p2p_bf16_bits_to_f32(rx.y >> 16u);
        my_v1.x += p2p_bf16_bits_to_f32(rx.z & 0xFFFFu);
        my_v1.y += p2p_bf16_bits_to_f32(rx.z >> 16u);
        my_v1.z += p2p_bf16_bits_to_f32(rx.w & 0xFFFFu);
        my_v1.w += p2p_bf16_bits_to_f32(rx.w >> 16u);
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
    for (int sh = 16; sh > 0; sh >>= 1) local_ss1 += si::gpu::subwarp32_xor(local_ss1, sh);
    if (lane == 0u) s_w1[warp] = local_ss1;
    if (has_sec) {
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) local_ss2 += si::gpu::subwarp32_xor(local_ss2, sh);
        if (lane == 0u) s_w2[warp] = local_ss2;
    }
    p2p_lds_barrier();

    float tot1 = (lane < 16u) ? s_w1[lane] : 0.0f;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) tot1 += si::gpu::subwarp32_xor(tot1, sh);
    const float inv_rms1 = rsqrtf(tot1 / static_cast<float>(hidden_dim) + eps);
    float inv_rms2 = 0.0f;
    if (has_sec) {
        float tot2 = (lane < 16u) ? s_w2[lane] : 0.0f;
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) tot2 += si::gpu::subwarp32_xor(tot2, sh);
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
        if (q8_t) si::gpu::q8_1_emit_8lane_f4(ov1, &q8_t[i0 >> 3u], i0 & 7u);
        if (has_sec) {
            const float4 ov2 = make_float4(sacc_a.x * inv_rms2 * snw_a.x, sacc_a.y * inv_rms2 * snw_a.y,
                                           sacc_a.z * inv_rms2 * snw_a.z, sacc_a.w * inv_rms2 * snw_a.w);
            sout_t4[i0] = ov2;
            if (sq8_t) si::gpu::q8_1_emit_8lane_f4(ov2, &sq8_t[i0 >> 3u], i0 & 7u);
        }
    }
    if (i1 < h4) {
        const float4 ov1 = make_float4(acc_b.x * inv_rms1 * nw_b.x, acc_b.y * inv_rms1 * nw_b.y,
                                       acc_b.z * inv_rms1 * nw_b.z, acc_b.w * inv_rms1 * nw_b.w);
        out_t4[i1] = ov1;
        if (q8_t) si::gpu::q8_1_emit_8lane_f4(ov1, &q8_t[i1 >> 3u], i1 & 7u);
        if (has_sec) {
            const float4 ov2 = make_float4(sacc_b.x * inv_rms2 * snw_b.x, sacc_b.y * inv_rms2 * snw_b.y,
                                           sacc_b.z * inv_rms2 * snw_b.z, sacc_b.w * inv_rms2 * snw_b.w);
            sout_t4[i1] = ov2;
            if (sq8_t) si::gpu::q8_1_emit_8lane_f4(ov2, &sq8_t[i1 >> 3u], i1 & 7u);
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
    uint32_t* const par = my_ctrs + kP2pMaxBlocks;
    if (tid == 0u)  s_seq  = atomicAdd(&my_ctrs[t], 1u) + 1u;
    if (tid == 32u) s_slot = (atomicAdd(&par[t], 1u) + 1u) & 1u;
    for (uint32_t j = t + (tid + 1u) * nb; j < kP2pMaxBlocks; j += 256u * nb) {
        atomicAdd(&par[j], 1u);
    }
    p2p_lds_barrier();

    const uint32_t seq  = s_seq;
    const uint32_t slot = s_slot;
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
        uint4 pk;
        pk.x = p2p_f32_to_bf16_bits(my_v0.x) | (p2p_f32_to_bf16_bits(my_v0.y) << 16u);
        pk.y = p2p_f32_to_bf16_bits(my_v0.z) | (p2p_f32_to_bf16_bits(my_v0.w) << 16u);
        pk.z = p2p_f32_to_bf16_bits(my_v1.x) | (p2p_f32_to_bf16_bits(my_v1.y) << 16u);
        pk.w = p2p_f32_to_bf16_bits(my_v1.z) | (p2p_f32_to_bf16_bits(my_v1.w) << 16u);
        p2p_st_u4_uncached(tx_dst, q, pk);
        const uint32_t idx = q << 2u;
        tx_chk = p2p_mix32(pk.x, idx) + p2p_mix32(pk.y, idx + 1u) +
                 p2p_mix32(pk.z, idx + 2u) + p2p_mix32(pk.w, idx + 3u);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) tx_chk += __shfl_xor(tx_chk, sh, 32);
    if (lane == 0u) s_red[warp] = tx_chk;
    p2p_wait_stores();
    p2p_lds_barrier();
    if (tid == 0u) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_red[w];
        __hip_atomic_store(&peer_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + t],
                           tot + seq * kP2pChkSalt, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    // Overlap W_norm DRAM preload with peer PCIe RTT!
    const float4* WN_4 = reinterpret_cast<const float4*>(W_norm);
    const uint32_t i0 = tid;
    const uint32_t i1 = tid + 256u;
    float4 nw_a = (i0 < h4) ? WN_4[i0] : make_float4(0,0,0,0);
    float4 nw_b = (i1 < h4) ? WN_4[i1] : make_float4(0,0,0,0);

    const unsigned long long t0 = wall_clock64();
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
            const uint32_t idx = q << 2u;
            h_chk = p2p_mix32(rx.x, idx) + p2p_mix32(rx.y, idx + 1u) +
                    p2p_mix32(rx.z, idx + 2u) + p2p_mix32(rx.w, idx + 3u);
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) h_chk += __shfl_xor(h_chk, sh, 32);
        if (lane == 0u) s_red_rx[warp] = h_chk;
        p2p_lds_barrier();
        if (tid == 0u) {
            uint32_t tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_red_rx[w];
            const bool ok = ((tot + seq * kP2pChkSalt) == want);
            if (!ok && (wall_clock64() - t0 > 200000000ull)) __builtin_trap();
            s_ok = ok ? 1u : 0u;
        }
        p2p_lds_barrier();
        if (s_ok) break;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(1);
    }

    if (tid < q4_count) {
        my_v0.x += p2p_bf16_bits_to_f32(rx.x & 0xFFFFu);
        my_v0.y += p2p_bf16_bits_to_f32(rx.x >> 16u);
        my_v0.z += p2p_bf16_bits_to_f32(rx.y & 0xFFFFu);
        my_v0.w += p2p_bf16_bits_to_f32(rx.y >> 16u);
        my_v1.x += p2p_bf16_bits_to_f32(rx.z & 0xFFFFu);
        my_v1.y += p2p_bf16_bits_to_f32(rx.z >> 16u);
        my_v1.z += p2p_bf16_bits_to_f32(rx.w & 0xFFFFu);
        my_v1.w += p2p_bf16_bits_to_f32(rx.w >> 16u);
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
    for (int sh = 16; sh > 0; sh >>= 1) local_ss += si::gpu::subwarp32_xor(local_ss, sh);
    if (lane == 0u) s_w[warp] = local_ss;
    p2p_lds_barrier();

    float tot = (lane < 8u) ? s_w[lane] : 0.0f;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) tot += si::gpu::subwarp32_xor(tot, sh);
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
        if (q8_t) si::gpu::q8_1_emit_8lane_f4(ov, &q8_t[i0 >> 3u], i0 & 7u);
    }
    if (i1 < h4) {
        const float4 ov = make_float4(
            yb.x * inv_rms * (nw_b.x + wadd), yb.y * inv_rms * (nw_b.y + wadd),
            yb.z * inv_rms * (nw_b.z + wadd), yb.w * inv_rms * (nw_b.w + wadd));
        out_t4[i1] = ov;
        if (q8_t) si::gpu::q8_1_emit_8lane_f4(ov, &q8_t[i1 >> 3u], i1 & 7u);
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
    uint32_t* const par = my_ctrs + kP2pMaxBlocks;
    if (tid == 0u)  s_seq  = atomicAdd(&my_ctrs[t], 1u) + 1u;
    if (tid == 32u) s_slot = (atomicAdd(&par[t], 1u) + 1u) & 1u;
    for (uint32_t j = t + (tid + 1u) * nb; j < kP2pMaxBlocks; j += 512u * nb) {
        atomicAdd(&par[j], 1u);
    }
    p2p_lds_barrier();

    const uint32_t seq  = s_seq;
    const uint32_t slot = s_slot;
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
        uint4 pk;
        pk.x = p2p_f32_to_bf16_bits(my_v0.x) | (p2p_f32_to_bf16_bits(my_v0.y) << 16u);
        pk.y = p2p_f32_to_bf16_bits(my_v0.z) | (p2p_f32_to_bf16_bits(my_v0.w) << 16u);
        pk.z = p2p_f32_to_bf16_bits(my_v1.x) | (p2p_f32_to_bf16_bits(my_v1.y) << 16u);
        pk.w = p2p_f32_to_bf16_bits(my_v1.z) | (p2p_f32_to_bf16_bits(my_v1.w) << 16u);
        p2p_st_u4_uncached(tx_dst, q, pk);
        const uint32_t idx = q << 2u;
        tx_chk = p2p_mix32(pk.x, idx) + p2p_mix32(pk.y, idx + 1u) +
                 p2p_mix32(pk.z, idx + 2u) + p2p_mix32(pk.w, idx + 3u);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) tx_chk += __shfl_xor(tx_chk, sh, 32);
    if (lane == 0u) s_red[warp] = tx_chk;
    p2p_wait_stores();
    p2p_lds_barrier();
    if (tid == 0u) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) tot += s_red[w];
        __hip_atomic_store(&peer_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + t],
                           tot + seq * kP2pChkSalt, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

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

    const unsigned long long t0 = wall_clock64();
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
            const uint32_t idx = q << 2u;
            h_chk = p2p_mix32(rx.x, idx) + p2p_mix32(rx.y, idx + 1u) +
                    p2p_mix32(rx.z, idx + 2u) + p2p_mix32(rx.w, idx + 3u);
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) h_chk += __shfl_xor(h_chk, sh, 32);
        if (lane == 0u) s_red_rx[warp] = h_chk;
        p2p_lds_barrier();
        if (tid == 0u) {
            uint32_t tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) tot += s_red_rx[w];
            const bool ok = ((tot + seq * kP2pChkSalt) == want);
            if (!ok && (wall_clock64() - t0 > 200000000ull)) __builtin_trap();
            s_ok = ok ? 1u : 0u;
        }
        p2p_lds_barrier();
        if (s_ok) break;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(1);
    }

    if (tid < q4_count) {
        my_v0.x += p2p_bf16_bits_to_f32(rx.x & 0xFFFFu);
        my_v0.y += p2p_bf16_bits_to_f32(rx.x >> 16u);
        my_v0.z += p2p_bf16_bits_to_f32(rx.y & 0xFFFFu);
        my_v0.w += p2p_bf16_bits_to_f32(rx.y >> 16u);
        my_v1.x += p2p_bf16_bits_to_f32(rx.z & 0xFFFFu);
        my_v1.y += p2p_bf16_bits_to_f32(rx.z >> 16u);
        my_v1.z += p2p_bf16_bits_to_f32(rx.w & 0xFFFFu);
        my_v1.w += p2p_bf16_bits_to_f32(rx.w >> 16u);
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
            const float wsum = si::gpu::subwarp32_sum(ss_arr[c]);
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
                si::gpu::q8_1_emit_8lane_f4(nv, &Q8_t[c * n_slabs + (tid >> 3u)], tid & 7u);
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
            ss = si::gpu::subwarp32_sum(ss);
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
                si::gpu::q8_1_emit_8lane_f4(nv, &Q8_t[c * n_slabs + (tid >> 3u)], tid & 7u);
            }
            if (c + 1u < hc_count) p2p_lds_barrier();
        }
    }
}

struct HipBatchCopyArg {
    static constexpr uint32_t kMaxOps = 72u;
    uint64_t dst[kMaxOps];
    uint64_t src[kMaxOps];
    uint32_t q4_end[kMaxOps];
    uint32_t n_ops;
};

__global__ void __launch_bounds__(256)
k_batch_copy_u4(HipBatchCopyArg arg) {
    const uint32_t n = arg.n_ops;
    if (n == 0u) return;
    const uint32_t total_q4 = arg.q4_end[n - 1u];
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t idx = blockIdx.x * 256u + threadIdx.x; idx < total_q4; idx += stride) {
        uint32_t lo = 0u, hi = n - 1u;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1u;
            if (idx < arg.q4_end[mid]) hi = mid;
            else lo = mid + 1u;
        }
        const uint32_t base = (lo > 0u) ? arg.q4_end[lo - 1u] : 0u;
        const uint32_t local = idx - base;
        reinterpret_cast<uint4*>(arg.dst[lo])[local] = reinterpret_cast<const uint4*>(arg.src[lo])[local];
    }
}

__global__ void __launch_bounds__(256)
k_silu_mul_f16_rdna3(const float* __restrict__ gate, const float* __restrict__ up,
                     float* __restrict__ y, uint32_t* __restrict__ y_f16_u32,
                     uint32_t count4, uint32_t gelu) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= count4) return;
    const float4 g = reinterpret_cast<const float4*>(gate)[idx];
    const float4 u = reinterpret_cast<const float4*>(up)[idx];
    auto act_fn = [&](float v) -> float {
        return gelu ? (0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))))
                    : (v / (1.0f + expf(-v)));
    };
    const float4 o = make_float4(act_fn(g.x) * u.x, act_fn(g.y) * u.y,
                                 act_fn(g.z) * u.z, act_fn(g.w) * u.w);
    reinterpret_cast<float4*>(y)[idx] = o;
#if defined(__HIP_DEVICE_COMPILE__)
    union { __fp16 h[2]; uint32_t u; } p0, p1;
    p0.h[0] = static_cast<__fp16>(o.x); p0.h[1] = static_cast<__fp16>(o.y);
    p1.h[0] = static_cast<__fp16>(o.z); p1.h[1] = static_cast<__fp16>(o.w);
    reinterpret_cast<uint2*>(y_f16_u32)[idx] = make_uint2(p0.u, p1.u);
#else
    (void)y_f16_u32;
#endif
}

__global__ void k_silu_mul(const float* gate, const float* up, float* y, uint32_t count, uint32_t use_gelu) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float g = gate[i];
        float act;
        if (use_gelu) {
            const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
            act = 0.5f * g * (1.0f + tanhf(inner));
        } else {
            act = g / (1.0f + expf(-g));
        }
        y[i] = act * up[i];
    }
}

__global__ void __launch_bounds__(256)
k_silu_mul_q8(const float* __restrict__ gate, const float* __restrict__ up,
              float* __restrict__ y, RadGgmlQ8_1* __restrict__ q8_out,
              uint32_t count4, uint32_t use_gelu) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= count4) return;
    const float4 g = reinterpret_cast<const float4*>(gate)[idx];
    const float4 u = reinterpret_cast<const float4*>(up)[idx];
    auto act_fn = [&](float v) -> float {
        return use_gelu ? (0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))))
                        : (v / (1.0f + expf(-v)));
    };
    const float4 o = make_float4(act_fn(g.x) * u.x, act_fn(g.y) * u.y,
                                 act_fn(g.z) * u.z, act_fn(g.w) * u.w);
    reinterpret_cast<float4*>(y)[idx] = o;
    si::gpu::q8_1_emit_8lane_f4(o, &q8_out[idx >> 3u], idx & 7u);
}

__global__ void k_scale_add(const float* x, float* y, uint32_t count, float scale) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] += scale * x[i];
}

__global__ void k_bias_add(const float* bias, float* y, uint32_t total, uint32_t cols) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] += bias[i % cols];
}

__global__ void __launch_bounds__(256)
k_rmsnorm_q8_small(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                   RadGgmlQ8_1* __restrict__ q8_out, uint32_t rows, uint32_t cols, float eps, uint32_t add_one) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t c4   = cols >> 2u;
    const std::size_t base = static_cast<std::size_t>(row) * cols;

    float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float partial = 0.0f;
    if (tid < c4) {
        xv = reinterpret_cast<const float4*>(x + base)[tid];
        partial = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
    }
    partial = si::gpu::subwarp32_sum(partial);
    if (lane == 0u) s_warp[warp] = partial;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) tot += s_warp[i];
        s_warp[0] = rsqrtf(tot / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];
    if (tid < c4) {
        const float4 wv = reinterpret_cast<const float4*>(w)[tid];
        const float4 yv = add_one
            ? make_float4(xv.x * inv_rms * (1.0f + wv.x), xv.y * inv_rms * (1.0f + wv.y),
                          xv.z * inv_rms * (1.0f + wv.z), xv.w * inv_rms * (1.0f + wv.w))
            : make_float4(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y,
                          xv.z * inv_rms * wv.z, xv.w * inv_rms * wv.w);
        reinterpret_cast<float4*>(y + base)[tid] = yv;
        const uint32_t n_blks = cols >> 5u;
        si::gpu::q8_1_emit_8lane_f4(yv, &q8_out[static_cast<std::size_t>(row) * n_blks + (tid >> 3u)], tid & 7u);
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
    uint32_t* const par = my_ctrs + kP2pMaxBlocks;
    if (tid == 0u)  s_seq  = atomicAdd(&my_ctrs[b], 1u) + 1u;
    if (tid == 32u) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (uint32_t j = b + (tid + 1u) * nb; j < kP2pMaxBlocks; j += 512u * nb) {
        atomicAdd(&par[j], 1u);
    }
    p2p_lds_barrier();
    const uint32_t seq  = s_seq;
    const uint32_t slot = s_slot;

    uint32_t* const tx_dst = peer_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;
    const uint32_t* const rx_src = my_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;

    // 2. Posted PCIe write of BF16x8 + Murmur3 checksum
    uint32_t h_put = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 2u; ++k) {
        const uint32_t q = tid + k * 512u;
        if (q < q4_row) {
            const uint32_t gq = q4_off + q;
            uint4 pk;
            pk.x = p2p_f32_to_bf16_bits(xv0[k].x) | (p2p_f32_to_bf16_bits(xv0[k].y) << 16u);
            pk.y = p2p_f32_to_bf16_bits(xv0[k].z) | (p2p_f32_to_bf16_bits(xv0[k].w) << 16u);
            pk.z = p2p_f32_to_bf16_bits(xv1[k].x) | (p2p_f32_to_bf16_bits(xv1[k].y) << 16u);
            pk.w = p2p_f32_to_bf16_bits(xv1[k].z) | (p2p_f32_to_bf16_bits(xv1[k].w) << 16u);
            p2p_st_u4_uncached(tx_dst, gq, pk);
            const uint32_t idx = gq << 2u;
            h_put += p2p_mix32(pk.x, idx) + p2p_mix32(pk.y, idx + 1u) +
                     p2p_mix32(pk.z, idx + 2u) + p2p_mix32(pk.w, idx + 3u);
        }
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) h_put += __shfl_xor(h_put, sh, 32);
    if (lane == 0u) s_red[warp] = h_put;
    p2p_wait_stores();
    p2p_lds_barrier();

    // 3. Single-atomic release of salted checksum to peer (zero 2nd flag RTT!)
    if (tid == 0u) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) tot += s_red[w];
        __hip_atomic_store(&peer_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + b],
                           tot + seq * kP2pChkSalt, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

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
                const uint32_t idx = gq << 2u;
                h_chk += p2p_mix32(rx[k].x, idx) + p2p_mix32(rx[k].y, idx + 1u) +
                         p2p_mix32(rx[k].z, idx + 2u) + p2p_mix32(rx[k].w, idx + 3u);
            }
        }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) h_chk += __shfl_xor(h_chk, sh, 32);
        if (lane == 0u) s_red_rx[warp] = h_chk;
        p2p_lds_barrier();
        if (tid == 0u) {
            uint32_t tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) tot += s_red_rx[w];
            const bool ok = ((tot + seq * kP2pChkSalt) == want);
            if (!ok && (wall_clock64() - t0 > 200000000ull)) __builtin_trap();
            s_ok = ok ? 1u : 0u;
        }
        p2p_lds_barrier();
        if (s_ok) break;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(1);
    }

    // 5. Sum local + peer in registers & compute post-norm RMS
    float ss_x = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 2u; ++k) {
        const uint32_t q = tid + k * 512u;
        if (q < q4_row) {
            xv0[k].x += p2p_bf16_bits_to_f32(rx[k].x & 0xFFFFu);
            xv0[k].y += p2p_bf16_bits_to_f32(rx[k].x >> 16u);
            xv0[k].z += p2p_bf16_bits_to_f32(rx[k].y & 0xFFFFu);
            xv0[k].w += p2p_bf16_bits_to_f32(rx[k].y >> 16u);
            xv1[k].x += p2p_bf16_bits_to_f32(rx[k].z & 0xFFFFu);
            xv1[k].y += p2p_bf16_bits_to_f32(rx[k].z >> 16u);
            xv1[k].z += p2p_bf16_bits_to_f32(rx[k].w & 0xFFFFu);
            xv1[k].w += p2p_bf16_bits_to_f32(rx[k].w >> 16u);
            ss_x = fmaf(xv0[k].x, xv0[k].x, fmaf(xv0[k].y, xv0[k].y, fmaf(xv0[k].z, xv0[k].z, fmaf(xv0[k].w, xv0[k].w, ss_x))));
            ss_x = fmaf(xv1[k].x, xv1[k].x, fmaf(xv1[k].y, xv1[k].y, fmaf(xv1[k].z, xv1[k].z, fmaf(xv1[k].w, xv1[k].w, ss_x))));
        }
    }
    ss_x = si::gpu::subwarp32_sum(ss_x);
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
    ss_h = si::gpu::subwarp32_sum(ss_h);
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
                si::gpu::q8_1_emit_4lane_f4x2(y0, y1, &y_q8_row[q >> 2u], q & 3u);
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
                    si::gpu::q8_1_emit_4lane_f4x2(e0, e1, &e_q8_row[q >> 2u], q & 3u);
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
    uint32_t* const par = my_ctrs + kP2pMaxBlocks;
    if (tid == 0u)  s_seq  = atomicAdd(&my_ctrs[b], 1u) + 1u;
    if (tid == 32u) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (uint32_t j = b + (tid + 1u) * nb; j < kP2pMaxBlocks; j += 512u * nb) {
        atomicAdd(&par[j], 1u);
    }
    p2p_lds_barrier();
    const uint32_t seq  = s_seq;
    const uint32_t slot = s_slot;

    uint32_t* const tx_dst = peer_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;
    const uint32_t* const rx_src = my_rx_bf16 + static_cast<std::size_t>(slot) * slot_stride_u32;

    // 2. Posted PCIe write of BOTH arms in BF16x8 + combined Murmur3 checksum
    uint32_t h_put = 0u;
    if (tid < q4_row) {
        auto pack8 = [](float4 u0, float4 u1) -> uint4 {
            uint4 pk;
            pk.x = p2p_f32_to_bf16_bits(u0.x) | (p2p_f32_to_bf16_bits(u0.y) << 16u);
            pk.y = p2p_f32_to_bf16_bits(u0.z) | (p2p_f32_to_bf16_bits(u0.w) << 16u);
            pk.z = p2p_f32_to_bf16_bits(u1.x) | (p2p_f32_to_bf16_bits(u1.y) << 16u);
            pk.w = p2p_f32_to_bf16_bits(u1.z) | (p2p_f32_to_bf16_bits(u1.w) << 16u);
            return pk;
        };
        const uint32_t gqa = q4_off_a + tid;
        const uint32_t gqb = q4_off_b + tid;
        const uint4 pka = pack8(av0, av1);
        const uint4 pkb = pack8(bv0, bv1);
        p2p_st_u4_uncached(tx_dst, gqa, pka);
        p2p_st_u4_uncached(tx_dst, gqb, pkb);
        const uint32_t ia = gqa << 2u;
        const uint32_t ib = gqb << 2u;
        h_put += p2p_mix32(pka.x, ia) + p2p_mix32(pka.y, ia + 1u) +
                 p2p_mix32(pka.z, ia + 2u) + p2p_mix32(pka.w, ia + 3u) +
                 p2p_mix32(pkb.x, ib) + p2p_mix32(pkb.y, ib + 1u) +
                 p2p_mix32(pkb.z, ib + 2u) + p2p_mix32(pkb.w, ib + 3u);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) h_put += __shfl_xor(h_put, sh, 32);
    if (lane == 0u) s_red[warp] = h_put;
    p2p_wait_stores();
    p2p_lds_barrier();

    if (tid == 0u) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) tot += s_red[w];
        __hip_atomic_store(&peer_flags[kP2pMaxBlocks + slot * kP2pMaxBlocks + b],
                           tot + seq * kP2pChkSalt, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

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
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) h_chk += __shfl_xor(h_chk, sh, 32);
        if (lane == 0u) s_red_rx[warp] = h_chk;
        p2p_lds_barrier();
        if (tid == 0u) {
            uint32_t tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) tot += s_red_rx[w];
            const bool ok = ((tot + seq * kP2pChkSalt) == want);
            if (!ok && (wall_clock64() - t0 > 200000000ull)) __builtin_trap();
            s_ok = ok ? 1u : 0u;
        }
        p2p_lds_barrier();
        if (s_ok) break;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(1);
    }

    // 4. Sum both arms in registers & compute BOTH arm RMS norms in ONE barrier!
    float ss_a = 0.0f, ss_b = 0.0f;
    if (tid < q4_row) {
        av0.x += p2p_bf16_bits_to_f32(rxa.x & 0xFFFFu); av0.y += p2p_bf16_bits_to_f32(rxa.x >> 16u);
        av0.z += p2p_bf16_bits_to_f32(rxa.y & 0xFFFFu); av0.w += p2p_bf16_bits_to_f32(rxa.y >> 16u);
        av1.x += p2p_bf16_bits_to_f32(rxa.z & 0xFFFFu); av1.y += p2p_bf16_bits_to_f32(rxa.z >> 16u);
        av1.z += p2p_bf16_bits_to_f32(rxa.w & 0xFFFFu); av1.w += p2p_bf16_bits_to_f32(rxa.w >> 16u);
        bv0.x += p2p_bf16_bits_to_f32(rxb.x & 0xFFFFu); bv0.y += p2p_bf16_bits_to_f32(rxb.x >> 16u);
        bv0.z += p2p_bf16_bits_to_f32(rxb.y & 0xFFFFu); bv0.w += p2p_bf16_bits_to_f32(rxb.y >> 16u);
        bv1.x += p2p_bf16_bits_to_f32(rxb.z & 0xFFFFu); bv1.y += p2p_bf16_bits_to_f32(rxb.z >> 16u);
        bv1.z += p2p_bf16_bits_to_f32(rxb.w & 0xFFFFu); bv1.w += p2p_bf16_bits_to_f32(rxb.w >> 16u);
        ss_a = fmaf(av0.x, av0.x, fmaf(av0.y, av0.y, fmaf(av0.z, av0.z, fmaf(av0.w, av0.w, ss_a))));
        ss_a = fmaf(av1.x, av1.x, fmaf(av1.y, av1.y, fmaf(av1.z, av1.z, fmaf(av1.w, av1.w, ss_a))));
        ss_b = fmaf(bv0.x, bv0.x, fmaf(bv0.y, bv0.y, fmaf(bv0.z, bv0.z, fmaf(bv0.w, bv0.w, ss_b))));
        ss_b = fmaf(bv1.x, bv1.x, fmaf(bv1.y, bv1.y, fmaf(bv1.z, bv1.z, fmaf(bv1.w, bv1.w, ss_b))));
    }
    ss_a = si::gpu::subwarp32_sum(ss_a);
    ss_b = si::gpu::subwarp32_sum(ss_b);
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
    ss_m = si::gpu::subwarp32_sum(ss_m);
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

    ss_h = si::gpu::subwarp32_sum(ss_h);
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
            si::gpu::q8_1_emit_4lane_f4x2(y0, y1, &q8_row[tid >> 2u], tid & 3u);
        }
    }
}

__global__ void __launch_bounds__(512)
k_postnorm_add_prenorm(const float* __restrict__ x, const float* __restrict__ h_in,
                       const float* __restrict__ w_post, const float* __restrict__ w_pre,
                       float* __restrict__ h_out, float* __restrict__ y_out,
                       uint2* __restrict__ y_f16_u2,
                       uint32_t rows, uint32_t cols,
                       float post_eps, float pre_eps, uint32_t add_one) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[16];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const std::size_t base = static_cast<std::size_t>(row) * cols;
    const uint32_t c4 = cols >> 2u;
    const float4* x4 = reinterpret_cast<const float4*>(x + base);
    const float4* h4 = reinterpret_cast<const float4*>(h_in + base);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_pre);
    float4* ho4 = reinterpret_cast<float4*>(h_out + base);
    float4* yo4 = reinterpret_cast<float4*>(y_out + base);
    uint2* f16_row = y_f16_u2 ? (y_f16_u2 + static_cast<std::size_t>(row) * c4) : nullptr;

    auto pk_u2 = [](float4 v) -> uint2 {
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                          *reinterpret_cast<const uint32_t*>(&h1));
    };

    if ((cols & 3u) == 0u && c4 <= 2048u) {
        float4 xr[4];
        float ss_x = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t c = tid + k * 512u;
            if (c < c4) {
                const float4 v = x4[c];
                xr[k] = v;
                ss_x = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss_x))));
            }
        }
        ss_x = si::gpu::subwarp32_sum(ss_x);
        if (lane == 0u) s_warp[warp] = ss_x;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) tot += s_warp[i];
            s_warp[0] = rsqrtf(tot / static_cast<float>(cols) + post_eps);
        }
        __syncthreads();
        const float inv_post = s_warp[0];

        float4 hr[4];
        float ss_h = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t c = tid + k * 512u;
            if (c < c4) {
                const float4 xv = xr[k];
                const float4 wp = wp4[c];
                const float4 hv = h4[c];
                float4 nh;
                if (add_one) {
                    nh = make_float4(fmaf(xv.x * inv_post, 1.0f + wp.x, hv.x),
                                     fmaf(xv.y * inv_post, 1.0f + wp.y, hv.y),
                                     fmaf(xv.z * inv_post, 1.0f + wp.z, hv.z),
                                     fmaf(xv.w * inv_post, 1.0f + wp.w, hv.w));
                } else {
                    nh = make_float4(fmaf(xv.x * inv_post, wp.x, hv.x),
                                     fmaf(xv.y * inv_post, wp.y, hv.y),
                                     fmaf(xv.z * inv_post, wp.z, hv.z),
                                     fmaf(xv.w * inv_post, wp.w, hv.w));
                }
                hr[k] = nh;
                ho4[c] = nh;
                ss_h = fmaf(nh.x, nh.x, fmaf(nh.y, nh.y, fmaf(nh.z, nh.z, fmaf(nh.w, nh.w, ss_h))));
            }
        }
        ss_h = si::gpu::subwarp32_sum(ss_h);
        if (lane == 0u) s_warp[warp] = ss_h;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) tot += s_warp[i];
            s_warp[0] = rsqrtf(tot / static_cast<float>(cols) + pre_eps);
        }
        __syncthreads();
        const float inv_pre = s_warp[0];

        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t c = tid + k * 512u;
            if (c < c4) {
                const float4 nh = hr[k];
                const float4 wn = wn4[c];
                float4 yv;
                if (add_one) {
                    yv = make_float4(nh.x * inv_pre * (1.0f + wn.x), nh.y * inv_pre * (1.0f + wn.y),
                                     nh.z * inv_pre * (1.0f + wn.z), nh.w * inv_pre * (1.0f + wn.w));
                } else {
                    yv = make_float4(nh.x * inv_pre * wn.x, nh.y * inv_pre * wn.y,
                                     nh.z * inv_pre * wn.z, nh.w * inv_pre * wn.w);
                }
                yo4[c] = yv;
                if (f16_row) f16_row[c] = pk_u2(yv);
            }
        }
        return;
    }

    float ss_x = 0.0f;
    for (uint32_t c = tid; c < cols; c += 512u) {
        const float v = x[base + c];
        ss_x = fmaf(v, v, ss_x);
    }
    ss_x = si::gpu::subwarp32_sum(ss_x);
    if (lane == 0u) s_warp[warp] = ss_x;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) tot += s_warp[i];
        s_warp[0] = rsqrtf(tot / static_cast<float>(cols) + post_eps);
    }
    __syncthreads();
    const float inv_post = s_warp[0];

    float ss_h = 0.0f;
    for (uint32_t c = tid; c < cols; c += 512u) {
        const float wp = add_one ? (1.0f + w_post[c]) : w_post[c];
        const float nh = fmaf(x[base + c] * inv_post, wp, h_in[base + c]);
        h_out[base + c] = nh;
        ss_h = fmaf(nh, nh, ss_h);
    }
    ss_h = si::gpu::subwarp32_sum(ss_h);
    if (lane == 0u) s_warp[warp] = ss_h;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) tot += s_warp[i];
        s_warp[0] = rsqrtf(tot / static_cast<float>(cols) + pre_eps);
    }
    __syncthreads();
    const float inv_pre = s_warp[0];

    for (uint32_t c = tid; c < cols; c += 512u) {
        const float wn = add_one ? (1.0f + w_pre[c]) : w_pre[c];
        const float yv = h_out[base + c] * inv_pre * wn;
        y_out[base + c] = yv;
        if (y_f16_u2) reinterpret_cast<__fp16*>(y_f16_u2)[base + c] = static_cast<__fp16>(yv);
    }
}

__global__ void __launch_bounds__(256)
k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
          uint32_t rows, uint32_t cols, float eps, uint32_t add_one,
          uint32_t slice_off, uint32_t slice_cols, uint2* __restrict__ y_f16 = nullptr) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const std::size_t base = static_cast<std::size_t>(row) * cols;

    float partial = 0.0f;
    if ((cols & 3u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const uint32_t c4 = cols >> 2u;
        for (uint32_t c = tid; c < c4; c += 256u) {
            const float4 v = x4[c];
            partial = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, partial))));
        }
    } else {
        for (uint32_t c = tid; c < cols; c += 256u) {
            const float v = x[base + c];
            partial = fmaf(v, v, partial);
        }
    }
    partial = si::gpu::subwarp32_sum(partial);
    if (lane == 0u) s_warp[warp] = partial;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) tot += s_warp[i];
        s_warp[0] = rsqrtf(tot / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];
    if (slice_cols > 0u) {
        const std::size_t y_base = static_cast<std::size_t>(row) * slice_cols;
        if (((slice_off | slice_cols) & 3u) == 0u) {
            const float4* x4 = reinterpret_cast<const float4*>(x + base + slice_off);
            const float4* w4 = reinterpret_cast<const float4*>(w + slice_off);
            float4* y4 = reinterpret_cast<float4*>(y + y_base);
            const uint32_t sc4 = slice_cols >> 2u;
            for (uint32_t c = tid; c < sc4; c += 256u) {
                const float4 xv = x4[c];
                const float4 wv = w4[c];
                if (add_one) {
                    y4[c] = make_float4(xv.x * inv_rms * (1.0f + wv.x), xv.y * inv_rms * (1.0f + wv.y),
                                        xv.z * inv_rms * (1.0f + wv.z), xv.w * inv_rms * (1.0f + wv.w));
                } else {
                    y4[c] = make_float4(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y,
                                        xv.z * inv_rms * wv.z, xv.w * inv_rms * wv.w);
                }
            }
        } else {
            for (uint32_t c = tid; c < slice_cols; c += 256u) {
                const float g = add_one ? (1.0f + w[slice_off + c]) : w[slice_off + c];
                y[y_base + c] = x[base + slice_off + c] * inv_rms * g;
            }
        }
        return;
    }
    if ((cols & 3u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y + base);
        const uint32_t c4 = cols >> 2u;
        for (uint32_t c = tid; c < c4; c += 256u) {
            const float4 vx = x4[c];
            const float4 vw = w4[c];
            const float4 wy = add_one
                ? make_float4(vx.x * inv_rms * (1.0f + vw.x), vx.y * inv_rms * (1.0f + vw.y),
                              vx.z * inv_rms * (1.0f + vw.z), vx.w * inv_rms * (1.0f + vw.w))
                : make_float4(vx.x * inv_rms * vw.x, vx.y * inv_rms * vw.y,
                              vx.z * inv_rms * vw.z, vx.w * inv_rms * vw.w);
            y4[c] = wy;
            if (y_f16) {
#if defined(__HIP_DEVICE_COMPILE__)
                union { __fp16 h[2]; uint32_t u; } p0, p1;
                p0.h[0] = static_cast<__fp16>(wy.x); p0.h[1] = static_cast<__fp16>(wy.y);
                p1.h[0] = static_cast<__fp16>(wy.z); p1.h[1] = static_cast<__fp16>(wy.w);
                y_f16[static_cast<std::size_t>(row) * c4 + c] = make_uint2(p0.u, p1.u);
#endif
            }
        }
    } else {
        for (uint32_t c = tid; c < cols; c += 256u) {
            const float weight = add_one ? (1.0f + w[c]) : w[c];
            y[base + c] = x[base + c] * inv_rms * weight;
        }
    }
}

__device__ __forceinline__ float hip_block_sum_f32(float v, float* s_warp) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid % static_cast<uint32_t>(warpSize);
    const uint32_t warp = tid / static_cast<uint32_t>(warpSize);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    v += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x401Fu));
    v += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x201Fu));
    v += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x101Fu));
    v += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x081Fu));
    v += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v), 0x041Fu));
#else
    for (int off = warpSize >> 1; off > 0; off >>= 1) v += __shfl_xor(v, off);
#endif
    if (lane == 0u) s_warp[warp] = v;
    __syncthreads();
    const uint32_t nwarps = blockDim.x / static_cast<uint32_t>(warpSize);
    float total = 0.0f;
    if (tid == 0u) {
        for (uint32_t w = 0u; w < nwarps; ++w) total += s_warp[w];
        s_warp[0] = total;
    }
    __syncthreads();
    return s_warp[0];
}

__global__ void k_postnorm_add_rmsnorm(const float* __restrict__ a, const float* __restrict__ b,
                                       const float* __restrict__ w_post, const float* __restrict__ w_next,
                                       float* __restrict__ h_out, float* __restrict__ y_norm,
                                       uint32_t rows, uint32_t cols,
                                       float post_eps, uint32_t post_add_one,
                                       float next_eps, uint32_t next_add_one,
                                       uint2* __restrict__ y_f16 = nullptr) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[16];
    const uint32_t tid = threadIdx.x;
    const std::size_t base = static_cast<std::size_t>(row) * cols;

    if ((cols & 3u) == 0u) {
        const uint32_t c4 = cols >> 2u;
        const float4* a4  = reinterpret_cast<const float4*>(a + base);
        const float4* b4  = reinterpret_cast<const float4*>(b + base);
        const float4* wp4 = reinterpret_cast<const float4*>(w_post);
        const float4* wn4 = reinterpret_cast<const float4*>(w_next);
        float4* h4 = reinterpret_cast<float4*>(h_out + base);
        float4* y4 = reinterpret_cast<float4*>(y_norm + base);
        float sum_b = 0.0f;
        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 bv = b4[i];
            sum_b = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, sum_b))));
        }
        const float inv_post = rsqrtf(hip_block_sum_f32(sum_b, s_warp) / static_cast<float>(cols) + post_eps);

        float sum_h = 0.0f;
        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 av = a4[i];
            const float4 bv = b4[i];
            const float4 wp = wp4[i];
            const float p0 = post_add_one ? (1.0f + wp.x) : wp.x;
            const float p1 = post_add_one ? (1.0f + wp.y) : wp.y;
            const float p2 = post_add_one ? (1.0f + wp.z) : wp.z;
            const float p3 = post_add_one ? (1.0f + wp.w) : wp.w;
            const float4 hv = make_float4(
                fmaf(bv.x * inv_post, p0, av.x),
                fmaf(bv.y * inv_post, p1, av.y),
                fmaf(bv.z * inv_post, p2, av.z),
                fmaf(bv.w * inv_post, p3, av.w));
            h4[i] = hv;
            sum_h = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sum_h))));
        }
        const float inv_next = rsqrtf(hip_block_sum_f32(sum_h, s_warp) / static_cast<float>(cols) + next_eps);

        for (uint32_t i = tid; i < c4; i += blockDim.x) {
            const float4 hv = h4[i];
            const float4 wn = wn4[i];
            const float n0 = next_add_one ? (1.0f + wn.x) : wn.x;
            const float n1 = next_add_one ? (1.0f + wn.y) : wn.y;
            const float n2 = next_add_one ? (1.0f + wn.z) : wn.z;
            const float n3 = next_add_one ? (1.0f + wn.w) : wn.w;
            const float4 yv = make_float4(hv.x * inv_next * n0, hv.y * inv_next * n1,
                                          hv.z * inv_next * n2, hv.w * inv_next * n3);
            y4[i] = yv;
            if (y_f16) {
#if defined(__HIP_DEVICE_COMPILE__)
                union { __fp16 h[2]; uint32_t u; } p0, p1;
                p0.h[0] = static_cast<__fp16>(yv.x); p0.h[1] = static_cast<__fp16>(yv.y);
                p1.h[0] = static_cast<__fp16>(yv.z); p1.h[1] = static_cast<__fp16>(yv.w);
                y_f16[static_cast<std::size_t>(row) * c4 + i] = make_uint2(p0.u, p1.u);
#endif
            }
        }
        return;
    }
    float sum_b = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float bv = b[base + c];
        sum_b = fmaf(bv, bv, sum_b);
    }
    const float inv_post = rsqrtf(hip_block_sum_f32(sum_b, s_warp) / static_cast<float>(cols) + post_eps);
    float sum_h = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float wp = post_add_one ? (1.0f + w_post[c]) : w_post[c];
        const float hv = fmaf(b[base + c] * inv_post, wp, a[base + c]);
        h_out[base + c] = hv;
        sum_h = fmaf(hv, hv, sum_h);
    }
    const float inv_next = rsqrtf(hip_block_sum_f32(sum_h, s_warp) / static_cast<float>(cols) + next_eps);
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float wn = next_add_one ? (1.0f + w_next[c]) : w_next[c];
        y_norm[base + c] = h_out[base + c] * inv_next * wn;
    }
}

__global__ void __launch_bounds__(256)
k_add_rmsnorm(const float* __restrict__ a, const float* __restrict__ b,
              const float* __restrict__ w, float* __restrict__ h_out,
              float* __restrict__ y_norm, uint32_t rows, uint32_t cols,
              float eps, uint32_t add_one, uint2* __restrict__ y_f16 = nullptr) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_warp[16];
    const uint32_t tid = threadIdx.x;
    const std::size_t off = static_cast<std::size_t>(row) * cols;

    if ((cols & 3u) == 0u) {
        const uint32_t c4 = cols >> 2u;
        const float4* a4 = reinterpret_cast<const float4*>(a + off);
        const float4* b4 = reinterpret_cast<const float4*>(b + off);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* h4 = reinterpret_cast<float4*>(h_out + off);
        float4* y4 = reinterpret_cast<float4*>(y_norm + off);
        float sum_sq = 0.0f;
        for (uint32_t c = tid; c < c4; c += 256u) {
            const float4 av = a4[c];
            const float4 bv = b4[c];
            const float4 hv = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
            h4[c] = hv;
            sum_sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sum_sq))));
        }
        const float inv_rms = rsqrtf(hip_block_sum_f32(sum_sq, s_warp) / static_cast<float>(cols) + eps);
        for (uint32_t c = tid; c < c4; c += 256u) {
            const float4 hv = h4[c];
            const float4 wv = w4[c];
            const float4 yv = add_one
                ? make_float4(hv.x * inv_rms * (1.0f + wv.x), hv.y * inv_rms * (1.0f + wv.y),
                              hv.z * inv_rms * (1.0f + wv.z), hv.w * inv_rms * (1.0f + wv.w))
                : make_float4(hv.x * inv_rms * wv.x, hv.y * inv_rms * wv.y,
                              hv.z * inv_rms * wv.z, hv.w * inv_rms * wv.w);
            y4[c] = yv;
            if (y_f16) {
#if defined(__HIP_DEVICE_COMPILE__)
                union { __fp16 h[2]; uint32_t u; } p0, p1;
                p0.h[0] = static_cast<__fp16>(yv.x); p0.h[1] = static_cast<__fp16>(yv.y);
                p1.h[0] = static_cast<__fp16>(yv.z); p1.h[1] = static_cast<__fp16>(yv.w);
                y_f16[static_cast<std::size_t>(row) * c4 + c] = make_uint2(p0.u, p1.u);
#endif
            }
        }
        return;
    }

    const float* ra = a + off;
    const float* rb = b + off;
    float* rh = h_out + off;
    float* ry = y_norm + off;
    float sum_sq = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        const float v = ra[c] + rb[c];
        rh[c] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float inv_rms = rsqrtf(hip_block_sum_f32(sum_sq, s_warp) / static_cast<float>(cols) + eps);
    for (uint32_t c = tid; c < cols; c += 256u) {
        const float g = add_one ? (1.0f + w[c]) : w[c];
        ry[c] = rh[c] * inv_rms * g;
    }
}

__global__ void k_softmax(const float* x, float* y, uint32_t rows, uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_buf[256];
    const uint32_t tid = threadIdx.x;
    const uint32_t base = row * cols;

    float lmax = -3.402823466e+38f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        lmax = fmaxf(lmax, x[base + c]);
    }
    s_buf[tid] = lmax;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + s]);
        __syncthreads();
    }
    const float rmax = s_buf[0];
    __syncthreads();

    float lsum = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        lsum += expf(x[base + c] - rmax);
    }
    s_buf[tid] = lsum;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_buf[0];
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        y[base + c] = expf(x[base + c] - rmax) * inv_sum;
    }
}

__global__ void k_rope(const float* x, float* y, uint32_t tokens, uint32_t n_heads,
                       uint32_t head_dim, uint32_t pos_offset, float theta, uint32_t neox,
                       uint32_t rope_dim, uint32_t proportional = 0u) {
    const uint32_t rot = (rope_dim > 0u && rope_dim <= head_dim) ? rope_dim : head_dim;
    const uint32_t half = rot >> 1u;
    const uint32_t full_half = head_dim >> 1u;
    const uint32_t total = tokens * n_heads * full_half;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t pair = idx % full_half;
    const uint32_t head_lin = idx / full_half;
    const uint32_t base = head_lin * head_dim;

    const bool is_neox = (neox & 1u) != 0u;
    const bool prop_rope = (((neox & 2u) != 0u) || (proportional != 0u)) && is_neox && (rot < head_dim);
    if (pair >= half) {
        if (prop_rope) {
            y[base + pair] = x[base + pair];
            y[base + pair + full_half] = x[base + pair + full_half];
        } else {
            const uint32_t d0 = rot + (pair - half) * 2u;
            if (d0 < head_dim) y[base + d0] = x[base + d0];
            if (d0 + 1u < head_dim) y[base + d0 + 1u] = x[base + d0 + 1u];
        }
        return;
    }

    const uint32_t tok = head_lin / n_heads;
    const float pos = static_cast<float>(pos_offset + tok);
    const float freq_denom = prop_rope ? static_cast<float>(head_dim) : static_cast<float>(rot);
    const uint32_t pair_stride = prop_rope ? full_half : half;
    const float freq = powf(theta, -2.0f * static_cast<float>(pair) / freq_denom);
    float sn, cs;
    sincosf(pos * freq, &sn, &cs);

    if (is_neox) {
        const float x0 = x[base + pair];
        const float x1 = x[base + pair + pair_stride];
        y[base + pair] = x0 * cs - x1 * sn;
        y[base + pair + pair_stride] = x0 * sn + x1 * cs;
    } else {
        const float x0 = x[base + 2u * pair];
        const float x1 = x[base + 2u * pair + 1u];
        y[base + 2u * pair] = x0 * cs - x1 * sn;
        y[base + 2u * pair + 1u] = x0 * sn + x1 * cs;
    }
}

// 2-stage on-device F32 argmax (deterministic: lower index wins ties).
__global__ void __launch_bounds__(256)
k_argmax_stage1(const float* __restrict__ X, float* __restrict__ OutVal, int32_t* __restrict__ OutIdx,
                uint32_t count) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t stride = gridDim.x * 256u;

    float bv = -3.402823466e+38f;
    int32_t bi = 0;
    bool has = false;
    for (uint32_t i = blockIdx.x * 256u + tid; i < count; i += stride) {
        const float v = X[i];
        if (!has || v > bv || (v == bv && static_cast<int32_t>(i) < bi)) {
            bv = v; bi = static_cast<int32_t>(i); has = true;
        }
    }
    if (!has) bi = 0x7fffffff;

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = si::gpu::subwarp32_xor(bv, sh);
        const int32_t oi = si::gpu::subwarp32_xor(bi, sh);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0]; int32_t gi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        OutVal[blockIdx.x] = gv;
        OutIdx[blockIdx.x] = gi;
    }
}

__global__ void __launch_bounds__(128)
k_argmax_stage2(const float* __restrict__ InVal, const int32_t* __restrict__ InIdx,
                int32_t* __restrict__ OutIdx, uint32_t n) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    float bv = (tid < n) ? InVal[tid] : -3.402823466e+38f;
    int32_t bi = (tid < n) ? InIdx[tid] : 0x7fffffff;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = si::gpu::subwarp32_xor(bv, sh);
        const int32_t oi = si::gpu::subwarp32_xor(bi, sh);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0]; int32_t gi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        *OutIdx = gi;
        __threadfence_system();
    }
}

// Batched 2-stage F32 argmax over [rows, cols] -> OutIdx[rows], OutVal[rows] (graph-capturable!).
__global__ void __launch_bounds__(256)
k_argmax_batch_stage1(const float* __restrict__ X, float* __restrict__ TmpVal, int32_t* __restrict__ TmpIdx,
                      uint32_t cols) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.y;
    const uint32_t stride = gridDim.x * 256u;
    const float* Xr = X + static_cast<std::size_t>(row) * cols;

    float bv = -3.402823466e+38f;
    int32_t bi = 0;
    bool has = false;
    for (uint32_t i = blockIdx.x * 256u + tid; i < cols; i += stride) {
        const float v = Xr[i];
        if (!has || v > bv || (v == bv && static_cast<int32_t>(i) < bi)) {
            bv = v; bi = static_cast<int32_t>(i); has = true;
        }
    }
    if (!has) bi = 0x7fffffff;

    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = si::gpu::subwarp32_xor(bv, sh);
        const int32_t oi = si::gpu::subwarp32_xor(bi, sh);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0]; int32_t gi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        const uint32_t out_off = row * gridDim.x + blockIdx.x;
        TmpVal[out_off] = gv;
        TmpIdx[out_off] = gi;
    }
}

__global__ void __launch_bounds__(128)
k_argmax_batch_stage2(const float* __restrict__ InVal, const int32_t* __restrict__ InIdx,
                      int32_t* __restrict__ OutIdx, float* __restrict__ OutVal, uint32_t n) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.y;
    const uint32_t base = row * n;
    float bv = (tid < n) ? InVal[base + tid] : -3.402823466e+38f;
    int32_t bi = (tid < n) ? InIdx[base + tid] : 0x7fffffff;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = si::gpu::subwarp32_xor(bv, sh);
        const int32_t oi = si::gpu::subwarp32_xor(bi, sh);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0]; int32_t gi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) { gv = s_v[w]; gi = s_i[w]; }
        }
        OutIdx[row] = gi;
        OutVal[row] = gv;
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(256)
k_logit_filter_stage1(const float* __restrict__ X, float* __restrict__ TmpVal,
                      si::Device::LogitFilterRow* __restrict__ OutRows,
                      uint32_t cols, float softcap) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.y;
    const uint32_t stride = gridDim.x * 256u;
    const float* Xr = X + static_cast<std::size_t>(row) * cols;

    float bv = -3.402823466e+38f;
    for (uint32_t i = blockIdx.x * 256u + tid; i < cols; i += stride) {
        float v = Xr[i];
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        if (isfinite(v) && v > bv) bv = v;
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = si::gpu::subwarp32_xor(bv, sh);
        if (ov > bv) bv = ov;
    }
    __shared__ float s_v[8];
    if (lane == 0u) s_v[warp] = bv;
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv) gv = s_v[w];
        }
        TmpVal[row * gridDim.x + blockIdx.x] = gv;
        if (blockIdx.x == 0u) {
            OutRows[row].sum_exp = 0.0f;
            OutRows[row].count   = 0u;
        }
    }
}

__global__ void __launch_bounds__(256)
k_logit_filter_stage2(const float* __restrict__ X, const float* __restrict__ TmpVal,
                      si::Device::LogitFilterRow* __restrict__ OutRows,
                      uint32_t cols, uint32_t n_blocks,
                      float inv_temp, float keep_delta, float tail_delta, float softcap) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.y;

    __shared__ float s_v[8];
    __shared__ float s_row_max;
    float mv = (tid < n_blocks) ? TmpVal[row * n_blocks + tid] : -3.402823466e+38f;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
        const float ov = si::gpu::subwarp32_xor(mv, sh);
        if (ov > mv) mv = ov;
    }
    if (lane == 0u) s_v[warp] = mv;
    __syncthreads();
    if (tid == 0u) {
        float gv = s_v[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv) gv = s_v[w];
        }
        s_row_max = gv;
        if (blockIdx.x == 0u) OutRows[row].max_val = gv;
    }
    __syncthreads();

    const float rmax = s_row_max;
    if (!isfinite(rmax) || rmax <= -3.0e+38f) return;
    const float keep_cut = rmax - keep_delta;
    const float tail_cut = rmax - tail_delta;
    const uint32_t stride = gridDim.x * 256u;
    const float* Xr = X + static_cast<std::size_t>(row) * cols;

    float local_sum = 0.0f;
    for (uint32_t i = blockIdx.x * 256u + tid; i < cols; i += stride) {
        float v = Xr[i];
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        if (!isfinite(v)) continue;
        if (v >= tail_cut) local_sum += __expf((v - rmax) * inv_temp);
        if (v >= keep_cut) {
            const uint32_t pos = atomicAdd(&OutRows[row].count, 1u);
            if (pos < si::Device::LogitFilterRow::kCap) {
                OutRows[row].ids[pos]  = static_cast<int32_t>(i);
                OutRows[row].vals[pos] = v;
            }
        }
    }
    local_sum = si::gpu::subwarp32_sum(local_sum);
    if (lane == 0u) s_v[warp] = local_sum;
    __syncthreads();
    if (tid == 0u) {
        float bsum = s_v[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) bsum += s_v[w];
        if (bsum > 0.0f) atomicAdd(&OutRows[row].sum_exp, bsum);
    }
}

__global__ void __launch_bounds__(128)
k_gemv_f32_tb_1row(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                   uint32_t N, uint32_t K, float alpha, float beta) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col  = blockIdx.x;
    if (col >= N) return;

    const float4* a4 = reinterpret_cast<const float4*>(A);
    const float4* b4 = reinterpret_cast<const float4*>(B + static_cast<std::size_t>(col) * K);
    const uint32_t k4 = K >> 2u;
    float acc = 0.0f;
    for (uint32_t i = tid; i < k4; i += 128u) {
        const float4 va = a4[i];
        const float4 vb = b4[i];
        acc = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, acc))));
    }
    acc = si::gpu::subwarp32_sum(acc);
    __shared__ float s_w[4];
    if (lane == 0u) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        const float sum = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[col];
        C[col] = val;
    }
}

// Weight-reusing small-M F32 GEMV (1 block = 128 threads per output row, reads B ONCE across M tokens!):
// Speeds up Qwen4 router GEMM (M=4, N=256, K=2048) by ~3.5x!
template <uint32_t M_FIXED>
__global__ void __launch_bounds__(128)
k_gemv_f32_tb_msmall(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                     uint32_t N, uint32_t K, float alpha, float beta) {
    const uint32_t col = blockIdx.x;
    if (col >= N) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float4* b4 = reinterpret_cast<const float4*>(B + static_cast<std::size_t>(col) * K);
    const uint32_t k4 = K >> 2u;
    float acc[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) acc[m] = 0.0f;
    for (uint32_t i = tid; i < k4; i += 128u) {
        const float4 vb = b4[i];
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            const float4 va = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m) * K)[i];
            acc[m] = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, acc[m]))));
        }
    }
    __shared__ float s_w[M_FIXED][4];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        const float ws = si::gpu::subwarp32_sum(acc[m]);
        if (lane == 0u) s_w[m][warp] = ws;
    }
    __syncthreads();
    if (tid < M_FIXED) {
        const float sum = (s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3]);
        const std::size_t oi = static_cast<std::size_t>(tid) * N + col;
        float val = alpha * sum;
        if (beta != 0.0f) val += beta * C[oi];
        C[oi] = val;
    }
}

__global__ void __launch_bounds__(128)
k_gemv_f32_tb(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
              uint32_t M, uint32_t N, uint32_t K, float alpha, float beta) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (col >= N || m >= M) return;

    const float4* a4 = reinterpret_cast<const float4*>(A + static_cast<std::size_t>(m) * K);
    const float4* b4 = reinterpret_cast<const float4*>(B + static_cast<std::size_t>(col) * K);
    const uint32_t k4 = K >> 2u;
    float acc = 0.0f;
    for (uint32_t i = lane; i < k4; i += 32u) {
        const float4 va = a4[i];
        const float4 vb = b4[i];
        acc = fmaf(va.x, vb.x, fmaf(va.y, vb.y, fmaf(va.z, vb.z, fmaf(va.w, vb.w, acc))));
    }
    acc = si::gpu::subwarp32_sum(acc);
    if (lane == 0u) {
        const std::size_t oi = static_cast<std::size_t>(m) * N + col;
        float val = alpha * acc;
        if (beta != 0.0f) val += beta * C[oi];
        C[oi] = val;
    }
}

__global__ void __launch_bounds__(256)
k_gemm_f32_tb_tiled(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                    uint32_t M, uint32_t N, uint32_t K, float alpha, float beta) {
    const uint32_t tid = threadIdx.x;
    const uint32_t ty  = tid >> 4u;
    const uint32_t tx  = tid & 15u;
    const uint32_t n0  = blockIdx.x * 32u;
    const uint32_t m0  = blockIdx.y * 32u;

    const uint32_t total_t = K >> 5u;
    const uint32_t sk = gridDim.z;
    const uint32_t kz = blockIdx.z;
    const uint32_t t_beg = (total_t * kz) / sk;
    const uint32_t t_end = (total_t * (kz + 1u)) / sk;

    __shared__ float As[32][33];
    __shared__ float Bs[32][33];

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    const uint32_t load_r = tid >> 3u;
    const uint32_t load_c = (tid & 7u) << 2u;

    for (uint32_t t = t_beg; t < t_end; ++t) {
        const uint32_t k0 = t << 5u;
        const uint32_t gm = m0 + load_r;
        if (gm < M) {
            const float4 va = *reinterpret_cast<const float4*>(A + static_cast<std::size_t>(gm) * K + k0 + load_c);
            As[load_r][load_c + 0u] = va.x;
            As[load_r][load_c + 1u] = va.y;
            As[load_r][load_c + 2u] = va.z;
            As[load_r][load_c + 3u] = va.w;
        } else {
            As[load_r][load_c + 0u] = 0.0f;
            As[load_r][load_c + 1u] = 0.0f;
            As[load_r][load_c + 2u] = 0.0f;
            As[load_r][load_c + 3u] = 0.0f;
        }

        const uint32_t gn = n0 + load_r;
        if (gn < N) {
            const float4 vb = *reinterpret_cast<const float4*>(B + static_cast<std::size_t>(gn) * K + k0 + load_c);
            Bs[load_r][load_c + 0u] = vb.x;
            Bs[load_r][load_c + 1u] = vb.y;
            Bs[load_r][load_c + 2u] = vb.z;
            Bs[load_r][load_c + 3u] = vb.w;
        } else {
            Bs[load_r][load_c + 0u] = 0.0f;
            Bs[load_r][load_c + 1u] = 0.0f;
            Bs[load_r][load_c + 2u] = 0.0f;
            Bs[load_r][load_c + 3u] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t k = 0u; k < 32u; ++k) {
            const float a0 = As[ty][k];
            const float a1 = As[ty + 16u][k];
            const float b0 = Bs[tx][k];
            const float b1 = Bs[tx + 16u][k];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }

    auto store_c = [&](uint32_t r, uint32_t c, float acc) {
        const uint32_t gm = m0 + r;
        const uint32_t gn = n0 + c;
        if (gm < M && gn < N) {
            const std::size_t oi = static_cast<std::size_t>(gm) * N + gn;
            const float val = alpha * acc;
            if (sk > 1u) {
                atomicAdd(&C[oi], val);
            } else {
                C[oi] = (beta != 0.0f) ? (val + beta * C[oi]) : val;
            }
        }
    };
    store_c(ty,       tx,       c00);
    store_c(ty,       tx + 16u, c01);
    store_c(ty + 16u, tx,       c10);
    store_c(ty + 16u, tx + 16u, c11);
}

__global__ void k_gemm_f32(const float* A, const float* B, float* C,
                           uint32_t M, uint32_t N, uint32_t K,
                           uint32_t trans_b, float alpha, float beta) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    const uint32_t row = blockIdx.y * 16u + threadIdx.y;
    const uint32_t col = blockIdx.x * 16u + threadIdx.x;
    float acc = 0.0f;

    const uint32_t tiles = (K + 15u) / 16u;
    for (uint32_t t = 0; t < tiles; ++t) {
        const uint32_t ka = t * 16u + threadIdx.x;
        As[threadIdx.y][threadIdx.x] = (row < M && ka < K) ? A[row * K + ka] : 0.0f;

        const uint32_t kb = t * 16u + threadIdx.y;
        if (col < N && kb < K) {
            Bs[threadIdx.y][threadIdx.x] = trans_b ? B[col * K + kb] : B[kb * N + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t k = 0; k < 16u; ++k) {
            acc = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        const uint32_t out_idx = row * N + col;
        float val = alpha * acc;
        if (beta != 0.0f) val += beta * C[out_idx];
        C[out_idx] = val;
    }
}

// ============================================================================
// HAL Device / Buffer / Stream implementation
// ============================================================================

class HipDevice;

class HipBuffer final : public Buffer {
public:
    HipBuffer(HipDevice& dev, int dev_id, void* ptr, std::size_t size, MemDomain dom, bool host_visible,
              void* dev_ptr = nullptr, bool is_host_alloc = false)
        : dev_(dev), dev_id_(dev_id), ptr_(ptr), dev_ptr_(dev_ptr ? dev_ptr : ptr),
          size_(size), domain_(dom), host_visible_(host_visible), is_host_alloc_(is_host_alloc) {}

    ~HipBuffer() override {
        if (!ptr_) return;
        (void)hipSetDevice(dev_id_);
        if (domain_ == MemDomain::HostPinned || is_host_alloc_) {
            (void)hipHostFree(ptr_);
        } else {
            (void)hipFree(ptr_);
        }
    }

    Device& device() const noexcept override;
    std::size_t size_bytes() const noexcept override { return size_; }
    MemDomain domain() const noexcept override { return domain_; }
    void* host_ptr() const noexcept override { return host_visible_ ? ptr_ : nullptr; }
    void* native_handle() const noexcept override { return dev_ptr_; }
    int hip_dev_id() const noexcept { return dev_id_; }

private:
    HipDevice& dev_;
    int dev_id_ = 0;
    void* ptr_ = nullptr;
    void* dev_ptr_ = nullptr;
    std::size_t size_ = 0;
    MemDomain domain_ = MemDomain::DeviceLocal;
    bool host_visible_ = false;
    bool is_host_alloc_ = false;
};

class HipStream final : public Stream {
public:
    HipStream(HipDevice& dev, int dev_id, hipStream_t stream)
        : dev_(dev), dev_id_(dev_id), stream_(stream) {}
    ~HipStream() override {
        if (stream_) {
            (void)hipSetDevice(dev_id_);
            (void)hipStreamDestroy(stream_);
        }
    }
    Device& device() const noexcept override;
    hipStream_t handle() const noexcept { return stream_; }
    Status synchronize() override {
        (void)hipSetDevice(dev_id_);
        hipError_t e = hipStreamSynchronize(stream_);
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }

private:
    HipDevice& dev_;
    int dev_id_ = 0;
    hipStream_t stream_ = nullptr;
};

class HipDevice final : public Device {
public:
    explicit HipDevice(int dev_id) : dev_id_(dev_id) {}

    Status init() {
        hipError_t e = hipSetDevice(dev_id_);
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));

        hipDeviceProp_t prop{};
        if ((e = hipGetDeviceProperties(&prop, dev_id_)) != hipSuccess) {
            return Status::device_error(hip_err_str(e));
        }
        hipStream_t s = nullptr;
        if ((e = hipStreamCreateWithFlags(&s, hipStreamNonBlocking)) != hipSuccess) {
            return Status::device_error(hip_err_str(e));
        }
        stream_ = std::make_unique<HipStream>(*this, dev_id_, s);

        std::size_t mem_free = 0, mem_total = prop.totalGlobalMem;
        (void)hipMemGetInfo(&mem_free, &mem_total);

        info_.id = "hip:" + std::to_string(dev_id_);
        info_.backend_name = "hip";
        info_.name = prop.name;
        info_.vendor = "AMD";
        info_.arch = clean_gcn_arch(prop.gcnArchName);
        info_.kind = prop.integrated ? DeviceKind::IntegratedGpu : DeviceKind::DiscreteGpu;
        info_.device_index = static_cast<uint32_t>(dev_id_);
        info_.mem_total_bytes = mem_total;
        info_.mem_avail_bytes = mem_free;
        info_.unified_memory = prop.integrated != 0;
        info_.supports_dmabuf = false;
        info_.coherent_host_group_id = info_.unified_memory ? 1u : 0u;
        info_.compute_units = static_cast<uint32_t>(prop.multiProcessorCount);
        info_.clock_mhz = static_cast<uint32_t>(prop.clockRate / 1000);
        info_.supported_ops = OpBit::CoreM0 | OpBit::MoeRoute;
        info_.supported_quants = QuantBit::F32 | QuantBit::F16 | QuantBit::BF16 |
                                 QuantBit::FP8_E4M3 | QuantBit::I8 | QuantBit::MXFP4 | QuantBit::MXFP8 |
                                 QuantBit::NVFP4 | QuantBit::NVFP4_SPLIT | QuantBit::AllGgml;
        if (info_.arch.rfind("gfx12", 0) == 0) {
            mma_kind_ = si::gpu::GpuMmaKind::Rdna4Wmma;
        } else if (info_.arch.rfind("gfx11", 0) == 0) {
            mma_kind_ = si::gpu::GpuMmaKind::Rdna3Wmma;
        } else if (info_.arch == "gfx908" || info_.arch == "gfx90a" || info_.arch == "gfx942") {
            mma_kind_ = si::gpu::GpuMmaKind::CdnaMfma;
        } else {
            mma_kind_ = si::gpu::GpuMmaKind::None;
        }

        (void)hipHostMalloc(&pinned_h2d_, kPinnedH2DBytes * kH2DRingSlots);
        for (uint32_t i = 0; i < kH2DRingSlots; ++i) {
            (void)hipEventCreateWithFlags(&h2d_ev_[i], hipEventDisableTiming);
            h2d_in_flight_[i] = false;
        }
        (void)hipHostMalloc(&pinned_d2h_, kPinnedD2HBytes);
        (void)hipMalloc(&d_pos_, sizeof(uint32_t));
        (void)hipHostMalloc(&h_pos_pinned_, sizeof(uint32_t) * kH2DRingSlots);
        if (h_pos_pinned_) {
            void* dp = nullptr;
            if (hipHostGetDevicePointer(&dp, h_pos_pinned_, 0) == hipSuccess && dp) {
                d_pos_host_ = static_cast<uint32_t*>(dp);
            }
        }

        (void)hipMalloc(&d_argmax_val_, kMaxArgmaxBatch * 128u * sizeof(float));
        (void)hipMalloc(&d_argmax_idx_, kMaxArgmaxBatch * 128u * sizeof(int32_t));
        (void)hipMalloc(&d_argmax_out_, kMaxArgmaxBatch * sizeof(int32_t));
        (void)hipMalloc(&d_argmax_out_val_, kMaxArgmaxBatch * sizeof(float));
        (void)hipHostMalloc(&h_argmax_pinned_, kMaxArgmaxBatch * sizeof(int32_t));
        (void)hipHostMalloc(&h_argmax_val_pinned_, kMaxArgmaxBatch * sizeof(float));
        if (h_argmax_pinned_ && h_argmax_val_pinned_) {
            void* di = nullptr;
            void* dv = nullptr;
            if (hipHostGetDevicePointer(&di, h_argmax_pinned_, 0) == hipSuccess &&
                hipHostGetDevicePointer(&dv, h_argmax_val_pinned_, 0) == hipSuccess && di && dv) {
                d_argmax_host_idx_ = static_cast<int32_t*>(di);
                d_argmax_host_val_ = static_cast<float*>(dv);
            }
        }
        (void)hipMalloc(&d_lf_rows_, kMaxArgmaxBatch * sizeof(LogitFilterRow));
        (void)hipHostMalloc(&h_lf_rows_pinned_, kMaxArgmaxBatch * sizeof(LogitFilterRow));
        (void)hipStreamCreateWithFlags(&bg_copy_stream_, hipStreamNonBlocking);
        (void)hipEventCreateWithFlags(&bg_copy_ev_, hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&p2p_ev_, hipEventDisableTiming);
        if (hipExtMallocWithFlags(reinterpret_cast<void**>(&p2p_rx_bf16_),
                                  2u * kP2pSlotStrideU32 * sizeof(uint32_t),
                                  hipDeviceMallocUncached) != hipSuccess) {
            p2p_rx_bf16_ = nullptr;
        }
        if (hipExtMallocWithFlags(reinterpret_cast<void**>(&p2p_flags_),
                                  (3u * kP2pMaxBlocks + 1u) * sizeof(uint32_t),
                                  hipDeviceMallocUncached) == hipSuccess) {
            (void)hipMemset(p2p_flags_, 0, (3u * kP2pMaxBlocks + 1u) * sizeof(uint32_t));
        } else {
            p2p_flags_ = nullptr;
        }
        if (hipMalloc(reinterpret_cast<void**>(&p2p_ctrs_),
                      2u * kP2pMaxBlocks * sizeof(uint32_t)) == hipSuccess) {
            (void)hipMemset(p2p_ctrs_, 0, 2u * kP2pMaxBlocks * sizeof(uint32_t));
        } else {
            p2p_ctrs_ = nullptr;
        }

        // Enable peer access with all capable HIP peers once at init!
        int dev_count = 0;
        if (hipGetDeviceCount(&dev_count) == hipSuccess) {
            for (int p = 0; p < dev_count; ++p) {
                if (p == dev_id_) continue;
                int can = 0;
                if (hipDeviceCanAccessPeer(&can, dev_id_, p) == hipSuccess && can != 0) {
                    hipError_t pe = hipDeviceEnablePeerAccess(p, 0);
                    if (pe == hipSuccess || pe == hipErrorPeerAccessAlreadyEnabled) {
                        peer_enabled_mask_ |= (1u << static_cast<uint32_t>(p));
                    }
                    (void)hipGetLastError();
                }
            }
        }

        char extra[256];
        std::snprintf(extra, sizeof(extra), "gcn=%s wave=%d cus=%d integrated=%d mma=%u p2p_mask=0x%x",
                      prop.gcnArchName, prop.warpSize, prop.multiProcessorCount, prop.integrated,
                      static_cast<unsigned>(mma_kind_), peer_enabled_mask_);
        info_.extra_info = extra;
        return Status::ok();
    }

    ~HipDevice() override {
        (void)hipSetDevice(dev_id_);
        invalidate_decode_graph();
        for (auto& s : preq_) { s.buf.reset(); s.kind = 0u; }
        bf16_act_.reset();
        moe_x_f16_.reset();
        hc_q8_act_.reset();
        splitk_po_.reset();
        splitk_ml_.reset();
        gdn_conv_out_.reset();
        gdn_c16_ws_.reset();
        moe_top_ids_.reset();
        moe_top_w_.reset();
        moe_rtr_logits_.reset();
        moe_rtr_done_.reset();
        moe_gate_tmp_.reset();
        moe_act_.reset();
        moe_q8_act_.reset();
        moe_exp_off_.reset();
        moe_sorted_pair_.reset();
        hc_n_.reset();
        hc_lo_.reset();
        shexp_act_.reset();
        shexp_scale_.reset();
        ple_gv_.reset();
        ple_gvn_.reset();
        topk_part_ids_.reset();
        topk_part_vals_.reset();
        if (stream_) (void)stream_->synchronize();
        if (bg_copy_stream_) (void)hipStreamSynchronize(bg_copy_stream_);
        for (uint32_t i = 0; i < kH2DRingSlots; ++i) {
            if (h2d_ev_[i]) (void)hipEventDestroy(h2d_ev_[i]);
            if (large_h2d_ev_[i]) (void)hipEventDestroy(large_h2d_ev_[i]);
            if (bg_h2d_ev_[i]) (void)hipEventDestroy(bg_h2d_ev_[i]);
        }
        if (bg_pinned_h2d_) (void)hipHostFree(bg_pinned_h2d_);
        if (bg_small_pinned_h2d_) (void)hipHostFree(bg_small_pinned_h2d_);
        if (bg_copy_ev_) (void)hipEventDestroy(bg_copy_ev_);
        for (uint32_t i = 0; i < 4u; ++i) {
            if (bg_ev_[i]) (void)hipEventDestroy(bg_ev_[i]);
            if (bg_compute_ev_[i]) (void)hipEventDestroy(bg_compute_ev_[i]);
        }
        splitk_done_.reset();
        if (aux_fork_ev_) (void)hipEventDestroy(aux_fork_ev_);
        if (aux_join_ev_) (void)hipEventDestroy(aux_join_ev_);
        aux_stream_.reset();
        if (bg_copy_stream_) (void)hipStreamDestroy(bg_copy_stream_);
        if (p2p_ev_) (void)hipEventDestroy(p2p_ev_);
        if (p2p_rx_bf16_) (void)hipFree(p2p_rx_bf16_);
        if (p2p_flags_) (void)hipFree(p2p_flags_);
        if (p2p_ctrs_) (void)hipFree(p2p_ctrs_);
        if (pinned_h2d_) (void)hipHostFree(pinned_h2d_);
        if (large_pinned_h2d_) (void)hipHostFree(large_pinned_h2d_);
        if (pinned_d2h_) (void)hipHostFree(pinned_d2h_);
        if (d_pos_) (void)hipFree(d_pos_);
        if (h_pos_pinned_) (void)hipHostFree(h_pos_pinned_);
        if (d_argmax_val_) (void)hipFree(d_argmax_val_);
        if (d_argmax_idx_) (void)hipFree(d_argmax_idx_);
        if (d_argmax_out_) (void)hipFree(d_argmax_out_);
        if (d_argmax_out_val_) (void)hipFree(d_argmax_out_val_);
        if (h_argmax_pinned_) (void)hipHostFree(h_argmax_pinned_);
        if (h_argmax_val_pinned_) (void)hipHostFree(h_argmax_val_pinned_);
        if (d_lf_rows_) (void)hipFree(d_lf_rows_);
        if (h_lf_rows_pinned_) (void)hipHostFree(h_lf_rows_pinned_);
    }

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }
    uint64_t query_free_mem_bytes() const noexcept override {
        (void)hipSetDevice(dev_id_);
        std::size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
            return static_cast<uint64_t>(free_b);
        }
        return info_.mem_avail_bytes;
    }

    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override {
        if (capturing_graph_) {
            return Status::device_error("HIP allocation (" + std::to_string(bytes) + "B on hip:" + std::to_string(dev_id_) + ") attempted during decode graph capture");
        }
        if (bytes == 0) bytes = 64;
        (void)hipSetDevice(dev_id_);
        void* ptr = nullptr;
        void* dev_ptr = nullptr;
        bool host_vis = false;
        bool is_host_alloc = false;
        hipError_t e = hipSuccess;
        if (domain == MemDomain::HostPinned) {
            // HostPinned MUST remain coherent (fine-grained) so CPU<->GPU system-scope atomics
            // (e.g. cputail_ring_buf_ req_seq/done_seq) are visible without stale GPU L2 caching.
            e = hipHostMalloc(&ptr, bytes, hipHostMallocMapped);
            if (e == hipSuccess) {
                void* dp = nullptr;
                if (hipHostGetDevicePointer(&dp, ptr, 0) == hipSuccess && dp) dev_ptr = dp;
                is_host_alloc = true;
            }
            host_vis = true;
        } else if (domain == MemDomain::UnifiedShared) {
            // On APUs (e.g. Radeon 780M with 512MB VRAM carveout + 15.3GiB GTT), coarse-grained
            // (hipHostMallocNonCoherent) mapped GTT memory avoids both uncached fine-grained SVM
            // (hipMallocManaged) and VRAM-carveout eviction thrashing (hipMalloc on >512MB models),
            // while giving full GPU L2 caching (MTYPE_RW) + WB-cached zero-copy CPU/NPU access!
            e = hipHostMalloc(&ptr, bytes, hipHostMallocMapped | hipHostMallocNonCoherent);
            if (e == hipSuccess) {
                void* dp = nullptr;
                if (hipHostGetDevicePointer(&dp, ptr, 0) == hipSuccess && dp) dev_ptr = dp;
                is_host_alloc = true;
                host_vis = true;
            } else {
                e = hipMalloc(&ptr, bytes);
            }
        } else {
            e = hipMalloc(&ptr, bytes);
        }
        if (e != hipSuccess) return Status::out_of_memory(std::string(hip_err_str(e)) + " (dev=" + std::to_string(dev_id_) + " req=" + std::to_string(bytes) + "B)");
        return BufferPtr(std::make_shared<HipBuffer>(*this, dev_id_, ptr, bytes, domain, host_vis, dev_ptr, is_host_alloc));
    }

    Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                          const void* src, std::size_t bytes) override {
        if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("hip copy_to_device OOB");
        if (bytes == 0) return Status::ok();
        preq_invalidate(dst.native_handle());
        (void)hipSetDevice(dev_id_);
        auto* dst_ptr = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
        if (pinned_h2d_ && bytes <= kPinnedH2DBytes) {
            const uint32_t slot = h2d_slot_++ & (kH2DRingSlots - 1u);
            if (h2d_in_flight_[slot] && h2d_ev_[slot]) {
                (void)hipEventSynchronize(h2d_ev_[slot]);
            }
            auto* slot_ptr = static_cast<uint8_t*>(pinned_h2d_) + static_cast<std::size_t>(slot) * kPinnedH2DBytes;
            std::memcpy(slot_ptr, src, bytes);
            hipError_t e = hipMemcpyAsync(dst_ptr, slot_ptr, bytes, hipMemcpyHostToDevice, stream_->handle());
            if (e != hipSuccess) return Status::device_error(hip_err_str(e));
            if (h2d_ev_[slot]) {
                (void)hipEventRecord(h2d_ev_[slot], stream_->handle());
                h2d_in_flight_[slot] = true;
                return Status::ok();
            }
            return stream_->synchronize();
        }
        // Always stage large H2D copies through pinned host memory in chunks so ROCm's
        // SDMA engine never faults on pageable [heap] pointers.
        if (pinned_h2d_) {
            const auto* src_b = static_cast<const uint8_t*>(src);
            std::size_t off = 0;
            while (off < bytes) {
                const std::size_t chunk = std::min<std::size_t>(kPinnedH2DBytes, bytes - off);
                const uint32_t slot = h2d_slot_++ & (kH2DRingSlots - 1u);
                if (h2d_in_flight_[slot] && h2d_ev_[slot]) {
                    (void)hipEventSynchronize(h2d_ev_[slot]);
                }
                auto* slot_ptr = static_cast<uint8_t*>(pinned_h2d_) + static_cast<std::size_t>(slot) * kPinnedH2DBytes;
                std::memcpy(slot_ptr, src_b + off, chunk);
                hipError_t e = hipMemcpyAsync(dst_ptr + off, slot_ptr, chunk, hipMemcpyHostToDevice, stream_->handle());
                if (e != hipSuccess) return Status::device_error(hip_err_str(e));
                if (h2d_ev_[slot]) {
                    (void)hipEventRecord(h2d_ev_[slot], stream_->handle());
                    h2d_in_flight_[slot] = true;
                } else {
                    Status st = stream_->synchronize();
                    if (!st) return st;
                }
                off += chunk;
            }
            return stream_->synchronize();
        }
        hipError_t e = hipMemcpy(dst_ptr, src, bytes, hipMemcpyHostToDevice);
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    Status copy_to_device_async(Stream&, Buffer& dst, std::size_t dst_offset,
                                const void* src, std::size_t bytes) override {
        if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("hip copy_to_device_async OOB");
        if (bytes == 0) return Status::ok();
        preq_invalidate(dst.native_handle());
        if (bytes <= kPinnedH2DBytes) {
            return copy_to_device(dst, dst_offset, src, bytes);
        }
        if (bytes > kLargePinnedH2DBytes) {
            return copy_to_device(dst, dst_offset, src, bytes);
        }
        (void)hipSetDevice(dev_id_);
        if (!large_pinned_h2d_) {
            if (hipHostMalloc(&large_pinned_h2d_, static_cast<std::size_t>(kH2DRingSlots) * kLargePinnedH2DBytes) != hipSuccess) {
                large_pinned_h2d_ = nullptr;
                return copy_to_device(dst, dst_offset, src, bytes);
            }
            for (uint32_t i = 0; i < kH2DRingSlots; ++i) {
                if (hipEventCreateWithFlags(&large_h2d_ev_[i], hipEventDisableTiming) != hipSuccess) {
                    large_h2d_ev_[i] = nullptr;
                }
                large_h2d_in_flight_[i] = false;
            }
        }
        const uint32_t slot = large_h2d_slot_++ & (kH2DRingSlots - 1u);
        if (large_h2d_in_flight_[slot] && large_h2d_ev_[slot]) {
            (void)hipEventSynchronize(large_h2d_ev_[slot]);
        }
        auto* slot_ptr = static_cast<uint8_t*>(large_pinned_h2d_) + static_cast<std::size_t>(slot) * kLargePinnedH2DBytes;
        std::memcpy(slot_ptr, src, bytes);
        auto* dst_ptr = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
        hipError_t e = hipMemcpyAsync(dst_ptr, slot_ptr, bytes, hipMemcpyHostToDevice, stream_->handle());
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        if (large_h2d_ev_[slot]) {
            (void)hipEventRecord(large_h2d_ev_[slot], stream_->handle());
            large_h2d_in_flight_[slot] = true;
            return Status::ok();
        }
        return stream_->synchronize();
    }

    bool register_host_memory(void* ptr, std::size_t bytes) override {
        if (!ptr || bytes == 0u) return false;
        (void)hipSetDevice(dev_id_);
        hipError_t e = hipHostRegister(ptr, bytes, hipHostRegisterMapped);
        if (e == hipErrorHostMemoryAlreadyRegistered) {
            (void)hipGetLastError();
            return true;
        }
        if (e != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        return true;
    }

    void unregister_host_memory(void* ptr) override {
        if (!ptr) return;
        (void)hipSetDevice(dev_id_);
        (void)hipHostUnregister(ptr);
        (void)hipGetLastError();
    }

    Status copy_to_device_bg_async(Buffer& dst, std::size_t dst_offset,
                                   const void* src, std::size_t bytes,
                                   uint32_t event_slot, bool src_is_pinned = false) override {
        if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("hip copy_to_device_bg_async OOB");
        if (bytes == 0u) return Status::ok();
        preq_invalidate(dst.native_handle());
        if (!src_is_pinned || !bg_copy_stream_) {
            return copy_to_device_bg(dst, dst_offset, src, bytes, src_is_pinned);
        }
        (void)hipSetDevice(dev_id_);
        const uint32_t sidx = event_slot & 3u;
        if (!bg_ev_[sidx]) {
            (void)hipEventCreateWithFlags(&bg_ev_[sidx], hipEventDisableTiming);
        }
        auto* dst_base = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
        hipError_t e = hipMemcpyAsync(dst_base, src, bytes, hipMemcpyHostToDevice, bg_copy_stream_);
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        if (bg_ev_[sidx]) (void)hipEventRecord(bg_ev_[sidx], bg_copy_stream_);
        return Status::ok();
    }

    Status wait_bg_copy_on_stream(Stream&, uint32_t event_slot) override {
        const uint32_t sidx = event_slot & 3u;
        if (!bg_ev_[sidx]) return Status::ok();
        (void)hipSetDevice(dev_id_);
        hipError_t e = hipStreamWaitEvent(stream_->handle(), bg_ev_[sidx], 0u);
        return (e == hipSuccess) ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    Status record_compute_event(Stream&, uint32_t event_slot) override {
        const uint32_t sidx = event_slot & 3u;
        (void)hipSetDevice(dev_id_);
        if (!bg_compute_ev_[sidx]) {
            if (hipEventCreateWithFlags(&bg_compute_ev_[sidx], hipEventDisableTiming) != hipSuccess) {
                bg_compute_ev_[sidx] = nullptr;
                return Status::ok();
            }
        }
        hipError_t e = hipEventRecord(bg_compute_ev_[sidx], stream_->handle());
        return (e == hipSuccess) ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    Status wait_compute_event_on_bg(uint32_t event_slot) override {
        const uint32_t sidx = event_slot & 3u;
        if (!bg_compute_ev_[sidx] || !bg_copy_stream_) return Status::ok();
        (void)hipSetDevice(dev_id_);
        hipError_t e = hipStreamWaitEvent(bg_copy_stream_, bg_compute_ev_[sidx], 0u);
        return (e == hipSuccess) ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    Status wait_compute_event_host(uint32_t event_slot) override {
        const uint32_t sidx = event_slot & 3u;
        if (!bg_compute_ev_[sidx]) return stream_->synchronize();
        (void)hipSetDevice(dev_id_);
        hipError_t e = hipEventSynchronize(bg_compute_ev_[sidx]);
        return (e == hipSuccess) ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    Status copy_to_device_bg(Buffer& dst, std::size_t dst_offset,
                             const void* src, std::size_t bytes,
                             bool src_is_pinned = false) override {
        if (dst_offset + bytes > dst.size_bytes()) return Status::invalid_argument("hip copy_to_device_bg OOB");
        if (bytes == 0) return Status::ok();
        preq_invalidate(dst.native_handle());
        if (!bg_copy_stream_) {
            return copy_to_device_async(*stream_, dst, dst_offset, src, bytes);
        }
        std::lock_guard<std::mutex> lk(bg_copy_mu_);
        (void)hipSetDevice(dev_id_);
        if (src_is_pinned) {
            auto* dptr = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
            hipError_t e = hipMemcpyAsync(dptr, src, bytes, hipMemcpyHostToDevice, bg_copy_stream_);
            if (e != hipSuccess) return Status::device_error(hip_err_str(e));
            bg_copy_pending_.store(true, std::memory_order_release);
            return Status::ok();
        }
        // Dedicated 64-slot x 256B ring for small metadata updates (e.g. 4B zc_moe_slot_map) so they never wrap the 2MB weight ring!
        if (bytes <= kBgSmallBytes) {
            if (!bg_small_pinned_h2d_) {
                if (hipHostMalloc(&bg_small_pinned_h2d_, static_cast<std::size_t>(kBgSmallSlots) * kBgSmallBytes) != hipSuccess) {
                    bg_small_pinned_h2d_ = nullptr;
                }
            }
            if (bg_small_pinned_h2d_) {
                const uint32_t sslot = bg_small_slot_++ & (kBgSmallSlots - 1u);
                auto* sptr = static_cast<uint8_t*>(bg_small_pinned_h2d_) + static_cast<std::size_t>(sslot) * kBgSmallBytes;
                std::memcpy(sptr, src, bytes);
                auto* dptr = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
                hipError_t se = hipMemcpyAsync(dptr, sptr, bytes, hipMemcpyHostToDevice, bg_copy_stream_);
                if (se != hipSuccess) return Status::device_error(hip_err_str(se));
                bg_copy_pending_.store(true, std::memory_order_release);
                return Status::ok();
            }
        }
        if (!bg_pinned_h2d_) {
            if (hipHostMalloc(&bg_pinned_h2d_, static_cast<std::size_t>(kH2DRingSlots) * kLargePinnedH2DBytes) != hipSuccess) {
                bg_pinned_h2d_ = nullptr;
                return Status::device_error("hip copy_to_device_bg failed to allocate pinned ring");
            }
            for (uint32_t i = 0; i < kH2DRingSlots; ++i) {
                if (hipEventCreateWithFlags(&bg_h2d_ev_[i], hipEventDisableTiming) != hipSuccess) {
                    bg_h2d_ev_[i] = nullptr;
                }
                bg_h2d_in_flight_[i] = false;
            }
        }
        // Chunk arbitrary sizes through the 2 MiB pinned ring on bg_copy_stream_ so we NEVER touch
        // the compute stream from a background thread or feed pageable memory to ROCm SDMA0!
        const auto* src_base = static_cast<const uint8_t*>(src);
        auto* dst_base = static_cast<uint8_t*>(dst.native_handle()) + dst_offset;
        std::size_t off = 0u;
        while (off < bytes) {
            const std::size_t chunk = std::min(kLargePinnedH2DBytes, bytes - off);
            const uint32_t slot = bg_h2d_slot_++ & (kH2DRingSlots - 1u);
            if (bg_h2d_in_flight_[slot] && bg_h2d_ev_[slot]) {
                (void)hipEventSynchronize(bg_h2d_ev_[slot]);
            }
            auto* slot_ptr = static_cast<uint8_t*>(bg_pinned_h2d_) + static_cast<std::size_t>(slot) * kLargePinnedH2DBytes;
            std::memcpy(slot_ptr, src_base + off, chunk);
            hipError_t e = hipMemcpyAsync(dst_base + off, slot_ptr, chunk, hipMemcpyHostToDevice, bg_copy_stream_);
            if (e != hipSuccess) return Status::device_error(hip_err_str(e));
            if (bg_h2d_ev_[slot]) {
                (void)hipEventRecord(bg_h2d_ev_[slot], bg_copy_stream_);
                bg_h2d_in_flight_[slot] = true;
            }
            off += chunk;
        }
        bg_copy_pending_.store(true, std::memory_order_release);
        return Status::ok();
    }

    Status wait_bg_copies_host() override {
        if (!bg_copy_stream_) return Status::ok();
        std::lock_guard<std::mutex> lk(bg_copy_mu_);
        (void)hipSetDevice(dev_id_);
        hipError_t e = hipStreamSynchronize(bg_copy_stream_);
        bg_copy_pending_.store(false, std::memory_order_release);
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    Status sync_bg_copies_on_default() override {
        if (!bg_copy_pending_.load(std::memory_order_acquire) || !bg_copy_stream_ || !bg_copy_ev_) return Status::ok();
        std::lock_guard<std::mutex> lk(bg_copy_mu_);
        if (!bg_copy_pending_.load(std::memory_order_relaxed)) return Status::ok();
        (void)hipSetDevice(dev_id_);
        (void)hipEventRecord(bg_copy_ev_, bg_copy_stream_);
        (void)hipStreamWaitEvent(stream_->handle(), bg_copy_ev_, 0u);
        bg_copy_pending_.store(false, std::memory_order_release);
        return Status::ok();
    }

    Status copy_from_device_async(Stream&, void* dst, const Buffer& src, std::size_t src_offset,
                                  std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes()) return Status::invalid_argument("hip copy_from_device_async OOB");
        if (bytes == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        const auto* src_ptr = static_cast<const uint8_t*>(src.native_handle()) + src_offset;
        hipError_t e = hipMemcpyAsync(dst, src_ptr, bytes, hipMemcpyDeviceToHost, stream_->handle());
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                            std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes()) return Status::invalid_argument("hip copy_from_device OOB");
        if (bytes == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        const auto* src_ptr = static_cast<const uint8_t*>(src.native_handle()) + src_offset;
        if (pinned_d2h_) {
            auto* dst_b = static_cast<uint8_t*>(dst);
            std::size_t off = 0;
            while (off < bytes) {
                const std::size_t chunk = std::min<std::size_t>(kPinnedD2HBytes, bytes - off);
                hipError_t e = hipMemcpyAsync(pinned_d2h_, src_ptr + off, chunk, hipMemcpyDeviceToHost, stream_->handle());
                if (e != hipSuccess) return Status::device_error(hip_err_str(e));
                Status st = stream_->synchronize();
                if (!st) return st;
                std::memcpy(dst_b + off, pinned_d2h_, chunk);
                off += chunk;
            }
            return Status::ok();
        }
        Status st = stream_->synchronize();
        if (!st) return st;
        hipError_t e = hipMemcpy(dst, src_ptr, bytes, hipMemcpyDeviceToHost);
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    bool can_access_peer(const Device& other) const noexcept override {
        if (other.info().backend_name != "hip") return false;
        const auto* peer = dynamic_cast<const HipDevice*>(&other);
        if (!peer || peer->dev_id_ == dev_id_) return false;
        return (peer_enabled_mask_ & (1u << static_cast<uint32_t>(peer->dev_id_))) != 0u;
    }

    Status copy_from_peer(Buffer& dst, std::size_t dst_offset,
                          const Buffer& src, std::size_t src_offset,
                          std::size_t bytes) override {
        const auto* src_hb = dynamic_cast<const HipBuffer*>(&src);
        if (!src_hb) return Status::invalid_argument("Non-HIP source buffer in copy_from_peer");
        auto* src_dev = dynamic_cast<HipDevice*>(&src.device());
        if (src_dev && src_dev->dev_id_ != dev_id_) {
            if (src_dev->p2p_ev_) {
                (void)hipSetDevice(src_dev->dev_id_);
                hipError_t re = hipEventRecord(src_dev->p2p_ev_, src_dev->stream_->handle());
                if (re != hipSuccess) return Status::device_error(hip_err_str(re));
                (void)hipSetDevice(dev_id_);
                hipError_t we = hipStreamWaitEvent(stream_->handle(), src_dev->p2p_ev_, 0);
                if (we != hipSuccess) return Status::device_error(hip_err_str(we));
            } else {
                Status st = src_dev->synchronize();
                if (!st) return st;
                (void)hipSetDevice(dev_id_);
            }
        } else {
            (void)hipSetDevice(dev_id_);
        }
        hipError_t e = hipMemcpyPeerAsync(
            static_cast<uint8_t*>(dst.native_handle()) + dst_offset, dev_id_,
            static_cast<const uint8_t*>(src.native_handle()) + src_offset, src_hb->hip_dev_id(),
            bytes, stream_->handle());
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        if (src_dev && src_dev->dev_id_ != dev_id_ && p2p_ev_) {
            hipError_t re = hipEventRecord(p2p_ev_, stream_->handle());
            if (re != hipSuccess) return Status::device_error(hip_err_str(re));
            (void)hipSetDevice(src_dev->dev_id_);
            hipError_t we = hipStreamWaitEvent(src_dev->stream_->handle(), p2p_ev_, 0);
            if (we != hipSuccess) return Status::device_error(hip_err_str(we));
            (void)hipSetDevice(dev_id_);
            return Status::ok();
        }
        return stream_->synchronize();
    }

    Status op_allreduce_peer_pair(Device& peer_base, Buffer& buf0, Buffer& buf1, uint32_t count) override {
        auto* peer = dynamic_cast<HipDevice*>(&peer_base);
        if (!peer || !can_access_peer(*peer) || !p2p_ev_ || !peer->p2p_ev_) {
            return Status::unimplemented("HIP P2P allreduce pair unavailable");
        }
        if (count == 0) return Status::ok();
        preq_invalidate(buf0.native_handle());
        peer->preq_invalidate(buf1.native_handle());

        const uint32_t pairs = (count + 1u) >> 1u;
        if (p2p_rx_bf16_ && peer->p2p_rx_bf16_ && p2p_flags_ && peer->p2p_flags_ &&
            p2p_ctrs_ && peer->p2p_ctrs_ && pairs <= kP2pSlotStrideU32) {
            const uint32_t blocks = std::min<uint32_t>(kP2pMaxBlocks, std::max<uint32_t>(1u, (count + 2047u) / 2048u));
            (void)hipSetDevice(dev_id_);
            hipLaunchKernelGGL(k_p2p_ar_2rank_bf16, dim3(blocks), dim3(256u), 0, stream_->handle(),
                               static_cast<float*>(buf0.native_handle()),
                               p2p_rx_bf16_, peer->p2p_rx_bf16_,
                               p2p_flags_, peer->p2p_flags_, p2p_ctrs_,
                               count, kP2pSlotStrideU32);
            Status st = check_launch();
            if (!st) return st;
            (void)hipSetDevice(peer->dev_id_);
            hipLaunchKernelGGL(k_p2p_ar_2rank_bf16, dim3(blocks), dim3(256u), 0, peer->stream_->handle(),
                               static_cast<float*>(buf1.native_handle()),
                               peer->p2p_rx_bf16_, p2p_rx_bf16_,
                               peer->p2p_flags_, p2p_flags_, peer->p2p_ctrs_,
                               count, kP2pSlotStrideU32);
            st = peer->check_launch();
            (void)hipSetDevice(dev_id_);
            return st;
        }

        // 1. Signal peer stream completion via GPU event (zero host stall!).
        (void)hipSetDevice(peer->dev_id_);
        hipError_t e = hipEventRecord(peer->p2p_ev_, peer->stream_->handle());
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));

        // 2. Make local stream wait on peer's event, launch 1-pass direct P2P sum kernel, record done event.
        (void)hipSetDevice(dev_id_);
        e = hipStreamWaitEvent(stream_->handle(), peer->p2p_ev_, 0);
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));

        const uint32_t work = (count >> 2u) + (count & 3u);
        const uint32_t blocks = (work + 255u) / 256u;
        hipLaunchKernelGGL(k_p2p_allreduce_pair_f32, dim3(blocks), dim3(256u), 0, stream_->handle(),
                           static_cast<float*>(buf0.native_handle()),
                           static_cast<float*>(buf1.native_handle()),
                           count);
        Status st = check_launch();
        if (!st) return st;

        e = hipEventRecord(p2p_ev_, stream_->handle());
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));

        // 3. Make peer stream wait on local reduction event before peer continues!
        (void)hipSetDevice(peer->dev_id_);
        e = hipStreamWaitEvent(peer->stream_->handle(), p2p_ev_, 0);
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));

        (void)hipSetDevice(dev_id_);
        return Status::ok();
    }

    Status copy_buffer(Stream&, const Buffer& src, std::size_t src_offset,
                       Buffer& dst, std::size_t dst_offset, std::size_t bytes) override {
        if (src_offset + bytes > src.size_bytes() || dst_offset + bytes > dst.size_bytes()) {
            return Status::invalid_argument("hip copy_buffer OOB");
        }
        if (bytes == 0) return Status::ok();
        preq_invalidate(dst.native_handle());
        (void)hipSetDevice(dev_id_);
        preq_invalidate(dst.native_handle());
        hipError_t e = hipMemcpyAsync(
            static_cast<uint8_t*>(dst.native_handle()) + dst_offset,
            static_cast<const uint8_t*>(src.native_handle()) + src_offset,
            bytes, hipMemcpyDeviceToDevice, stream_->handle());
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    Status copy_buffers_batch(Stream& s, std::span<const BufferCopyOp> ops) override {
        if (ops.empty()) return Status::ok();
        if (ops.size() == 1u) {
            const auto& op = ops[0];
            return copy_buffer(s, *op.src, op.src_offset, *op.dst, op.dst_offset, op.bytes);
        }
        for (const auto& op : ops) {
            if (op.dst) preq_invalidate(op.dst->native_handle());
        }
        (void)hipSetDevice(dev_id_);
        std::size_t i = 0;
        while (i < ops.size()) {
            HipBatchCopyArg arg{};
            uint32_t acc_q4 = 0u;
            while (i < ops.size() && arg.n_ops < HipBatchCopyArg::kMaxOps) {
                const auto& op = ops[i];
                if (!op.src || !op.dst || op.bytes == 0) { ++i; continue; }
                const uintptr_t sp = reinterpret_cast<uintptr_t>(op.src->native_handle()) + op.src_offset;
                const uintptr_t dp = reinterpret_cast<uintptr_t>(op.dst->native_handle()) + op.dst_offset;
                if ((sp & 15u) != 0u || (dp & 15u) != 0u || (op.bytes & 15u) != 0u) {
                    Status st = copy_buffer(s, *op.src, op.src_offset, *op.dst, op.dst_offset, op.bytes);
                    if (!st) return st;
                    ++i;
                    continue;
                }
                const uint32_t q4 = static_cast<uint32_t>(op.bytes >> 4u);
                if (acc_q4 + q4 < acc_q4) break;
                acc_q4 += q4;
                arg.src[arg.n_ops]    = static_cast<uint64_t>(sp);
                arg.dst[arg.n_ops]    = static_cast<uint64_t>(dp);
                arg.q4_end[arg.n_ops] = acc_q4;
                ++arg.n_ops;
                ++i;
            }
            if (arg.n_ops > 0u) {
                const uint32_t nblk = std::min<uint32_t>(384u, (acc_q4 + 255u) / 256u);
                hipLaunchKernelGGL(k_batch_copy_u4, dim3(nblk), dim3(256u), 0, stream_->handle(), arg);
                Status st = check_launch();
                if (!st) return st;
            }
        }
        return Status::ok();
    }

    Stream& default_stream() noexcept override { return *stream_; }
    Stream* aux_stream() noexcept override {
        if (!aux_stream_ && !aux_stream_init_tried_) {
            aux_stream_init_tried_ = true;
            (void)hipSetDevice(dev_id_);
            hipStream_t aux_s = nullptr;
            if (hipStreamCreateWithFlags(&aux_s, hipStreamNonBlocking) == hipSuccess && aux_s) {
                aux_stream_ = std::make_unique<HipStream>(*this, dev_id_, aux_s);
                (void)hipEventCreateWithFlags(&aux_fork_ev_, hipEventDisableTiming);
                (void)hipEventCreateWithFlags(&aux_join_ev_, hipEventDisableTiming);
            }
        }
        return (aux_stream_ && aux_fork_ev_ && aux_join_ev_) ? aux_stream_.get() : nullptr;
    }
    Status fork_aux_stream() override {
        if (!aux_stream_ || !aux_fork_ev_) return Status::unimplemented("aux_stream unavailable");
        (void)hipSetDevice(dev_id_);
        hipError_t e = hipEventRecord(aux_fork_ev_, stream_->handle());
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        e = hipStreamWaitEvent(aux_stream_->handle(), aux_fork_ev_, 0);
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }
    Status join_aux_stream() override {
        if (!aux_stream_ || !aux_join_ev_) return Status::unimplemented("aux_stream unavailable");
        (void)hipSetDevice(dev_id_);
        hipError_t e = hipEventRecord(aux_join_ev_, aux_stream_->handle());
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        e = hipStreamWaitEvent(stream_->handle(), aux_join_ev_, 0);
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }
    Status synchronize() override { return stream_->synchronize(); }

    Status fill_zero(Stream&, Buffer& dst, std::size_t offset, std::size_t bytes) override {
        if (bytes == 0) return Status::ok();
        preq_invalidate(dst.native_handle());
        (void)hipSetDevice(dev_id_);
        hipError_t e = hipMemsetAsync(
            static_cast<uint8_t*>(dst.native_handle()) + offset,
            0, bytes, stream_->handle());
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    Status check_launch() {
        hipError_t e = hipGetLastError();
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    Status op_allreduce_static_hc_write_peer_pair(
        Device& peer_base,
        Buffer& y0, Buffer& y1,
        Buffer& h0, Buffer& h1,
        const Buffer& mix0, const Buffer& mix1,
        const Buffer& w0, const Buffer& w1,
        uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count) override {
        auto* peer = dynamic_cast<HipDevice*>(&peer_base);
        const uint32_t count = tokens * hidden_dim;
        const uint32_t pairs = (count + 1u) >> 1u;
        if (!peer || !can_access_peer(*peer) || !p2p_rx_bf16_ || !peer->p2p_rx_bf16_ ||
            !p2p_flags_ || !peer->p2p_flags_ || !p2p_ctrs_ || !peer->p2p_ctrs_ ||
            (hidden_dim & 7u) != 0u || hc_count == 0u || hc_count > 8u || pairs > kP2pSlotStrideU32) {
            return Status::unimplemented("HIP fused P2P AR+StaticHCWrite unavailable");
        }
        if (count == 0u) return Status::ok();
        preq_invalidate(h0.native_handle());
        peer->preq_invalidate(h1.native_handle());
        const uint32_t blocks = std::min<uint32_t>(kP2pMaxBlocks, std::max<uint32_t>(1u, (count + 2047u) / 2048u));
        auto launch_shc = [&](int did, hipStream_t strm, const float* y, float* h, const float* mix, const float* w,
                              uint32_t* my_rx, uint32_t* pr_rx, uint32_t* my_fl, uint32_t* pr_fl, uint32_t* ctrs) {
            (void)hipSetDevice(did);
            if (hc_count == 3u) {
                hipLaunchKernelGGL(k_p2p_ar_static_hc_write_2rank_bf16<3u>, dim3(blocks), dim3(256u), 0, strm,
                                   y, h, mix, w, my_rx, pr_rx, my_fl, pr_fl, ctrs,
                                   tokens, hidden_dim, 3u, kP2pSlotStrideU32);
            } else {
                hipLaunchKernelGGL(k_p2p_ar_static_hc_write_2rank_bf16<0u>, dim3(blocks), dim3(256u), 0, strm,
                                   y, h, mix, w, my_rx, pr_rx, my_fl, pr_fl, ctrs,
                                   tokens, hidden_dim, hc_count, kP2pSlotStrideU32);
            }
        };
        launch_shc(dev_id_, stream_->handle(),
                   static_cast<const float*>(y0.native_handle()), static_cast<float*>(h0.native_handle()),
                   static_cast<const float*>(mix0.native_handle()), static_cast<const float*>(w0.native_handle()),
                   p2p_rx_bf16_, peer->p2p_rx_bf16_, p2p_flags_, peer->p2p_flags_, p2p_ctrs_);
        Status st = check_launch();
        if (!st) return st;
        launch_shc(peer->dev_id_, peer->stream_->handle(),
                   static_cast<const float*>(y1.native_handle()), static_cast<float*>(h1.native_handle()),
                   static_cast<const float*>(mix1.native_handle()), static_cast<const float*>(w1.native_handle()),
                   peer->p2p_rx_bf16_, p2p_rx_bf16_, peer->p2p_flags_, p2p_flags_, peer->p2p_ctrs_);
        st = peer->check_launch();
        (void)hipSetDevice(dev_id_);
        return st;
    }

    Status op_allreduce_static_hc_write_read_peer_pair(
        Device& peer_base,
        Buffer& y0, Buffer& y1,
        Buffer& h0, Buffer& h1,
        const Buffer& mix0, const Buffer& mix1,
        const Buffer& ww0, const Buffer& ww1,
        const Buffer& wr0, const Buffer& wr1,
        const Buffer& wn0, const Buffer& wn1,
        Buffer& xout0, Buffer& xout1,
        const Buffer* swr0, const Buffer* swr1,
        const Buffer* swn0, const Buffer* swn1,
        Buffer* sxout0, Buffer* sxout1,
        uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count, float eps, bool emit_q8) override {
        auto* peer = dynamic_cast<HipDevice*>(&peer_base);
        const uint32_t count = tokens * hidden_dim;
        const uint32_t pairs = (count + 1u) >> 1u;
        if (!peer || !can_access_peer(*peer) || !p2p_rx_bf16_ || !peer->p2p_rx_bf16_ ||
            !p2p_flags_ || !peer->p2p_flags_ || !p2p_ctrs_ || !peer->p2p_ctrs_ ||
            tokens == 0u || tokens > 8u || tokens > kP2pMaxBlocks ||
            hc_count != 3u || hidden_dim == 0u || hidden_dim > 4096u || (hidden_dim & 31u) != 0u ||
            pairs > kP2pSlotStrideU32) {
            return Status::unimplemented("HIP fused P2P AR+StaticHC3 Write+Read unavailable");
        }
        const std::size_t q8_b = static_cast<std::size_t>(tokens) * (hidden_dim >> 5u) * sizeof(RadGgmlQ8_1);
        auto launch_rank = [&](HipDevice* d, HipDevice* pr,
                               Buffer& y, Buffer& h, const Buffer& mix, const Buffer& ww,
                               const Buffer& wr, const Buffer& wn, Buffer& xout,
                               const Buffer* swr, const Buffer* swn, Buffer* sxout) -> Status {
            (void)hipSetDevice(d->dev_id_);
            d->preq_invalidate(h.native_handle());
            RadGgmlQ8_1* q8_p = nullptr;
            RadGgmlQ8_1* sq8_p = nullptr;
            PreqSlot* s1 = nullptr;
            PreqSlot* s2 = nullptr;
            if (emit_q8) {
                s1 = d->preq_alloc(xout.native_handle(), q8_b);
                if (s1) q8_p = static_cast<RadGgmlQ8_1*>(s1->buf->native_handle());
                if (sxout && swr && swn) {
                    s2 = d->preq_alloc(sxout->native_handle(), q8_b, xout.native_handle());
                    if (s2) sq8_p = static_cast<RadGgmlQ8_1*>(s2->buf->native_handle());
                }
            }
            if (!q8_p) d->preq_invalidate(xout.native_handle());
            if (sxout && !sq8_p) d->preq_invalidate(sxout->native_handle());
            hipLaunchKernelGGL(k_p2p_ar_static_hc_write_read_2rank_bf16,
                               dim3(tokens), dim3(512u), 0, d->stream_->handle(),
                               static_cast<const float*>(y.native_handle()),
                               static_cast<float*>(h.native_handle()),
                               static_cast<const float*>(mix.native_handle()),
                               static_cast<const float*>(ww.native_handle()),
                               static_cast<const float*>(wr.native_handle()),
                               static_cast<const float*>(wn.native_handle()),
                               static_cast<float*>(xout.native_handle()), q8_p,
                               swr ? static_cast<const float*>(swr->native_handle()) : nullptr,
                               swn ? static_cast<const float*>(swn->native_handle()) : nullptr,
                               sxout ? static_cast<float*>(sxout->native_handle()) : nullptr, sq8_p,
                               d->p2p_rx_bf16_, pr->p2p_rx_bf16_,
                               d->p2p_flags_, pr->p2p_flags_, d->p2p_ctrs_,
                               tokens, hidden_dim, eps, kP2pSlotStrideU32);
            Status st = d->check_launch();
            if (!st) return st;
            if (q8_p) d->preq_commit(s1, xout.native_handle(), tokens, hidden_dim, 1u);
            if (sq8_p && sxout) d->preq_commit(s2, sxout->native_handle(), tokens, hidden_dim, 1u);
            return Status::ok();
        };
        Status st = launch_rank(this, peer, y0, h0, mix0, ww0, wr0, wn0, xout0, swr0, swn0, sxout0);
        if (!st) return st;
        st = launch_rank(peer, this, y1, h1, mix1, ww1, wr1, wn1, xout1, swr1, swn1, sxout1);
        (void)hipSetDevice(dev_id_);
        return st;
    }

    Status op_allreduce_rmsnorm_q8_peer_pair(
        Device& peer_base,
        const Buffer& x0, const Buffer& x1,
        const Buffer& w0, const Buffer& w1,
        Buffer& y0, Buffer& y1,
        uint32_t rows, uint32_t cols,
        float eps, bool add_one, bool emit_q8) override {
        auto* peer = dynamic_cast<HipDevice*>(&peer_base);
        const uint32_t count = rows * cols;
        const uint32_t pairs = (count + 1u) >> 1u;
        if (!peer || !can_access_peer(*peer) || !p2p_rx_bf16_ || !peer->p2p_rx_bf16_ ||
            !p2p_flags_ || !peer->p2p_flags_ || !p2p_ctrs_ || !peer->p2p_ctrs_ ||
            rows == 0u || rows > 8u || rows > kP2pMaxBlocks ||
            cols == 0u || cols > 2048u || (cols & 31u) != 0u ||
            pairs > kP2pSlotStrideU32) {
            return Status::unimplemented("HIP fused P2P AR+RMSNorm+Q8 unavailable");
        }
        const std::size_t q8_b = static_cast<std::size_t>(rows) * (cols >> 5u) * sizeof(RadGgmlQ8_1);
        auto launch_rank = [&](HipDevice* d, HipDevice* pr, const Buffer& x, const Buffer& w, Buffer& y) -> Status {
            (void)hipSetDevice(d->dev_id_);
            RadGgmlQ8_1* q8_p = nullptr;
            PreqSlot* s = nullptr;
            if (emit_q8) {
                s = d->preq_alloc(y.native_handle(), q8_b);
                if (s) q8_p = static_cast<RadGgmlQ8_1*>(s->buf->native_handle());
            }
            if (!q8_p) d->preq_invalidate(y.native_handle());
            hipLaunchKernelGGL(k_p2p_ar_rmsnorm_q8_2rank_bf16,
                               dim3(rows), dim3(256u), 0, d->stream_->handle(),
                               static_cast<const float*>(x.native_handle()),
                               static_cast<const float*>(w.native_handle()),
                               static_cast<float*>(y.native_handle()), q8_p,
                               d->p2p_rx_bf16_, pr->p2p_rx_bf16_,
                               d->p2p_flags_, pr->p2p_flags_, d->p2p_ctrs_,
                               rows, cols, eps, add_one ? 1u : 0u, kP2pSlotStrideU32);
            Status st = d->check_launch();
            if (!st) return st;
            if (q8_p) d->preq_commit(s, y.native_handle(), rows, cols, 1u);
            return Status::ok();
        };
        Status st = launch_rank(this, peer, x0, w0, y0);
        if (!st) return st;
        st = launch_rank(peer, this, x1, w1, y1);
        (void)hipSetDevice(dev_id_);
        return st;
    }

    Status op_allreduce_postnorm_add_prenorm_peer_pair(
        Device& peer_base,
        Buffer& x0, Buffer& x1,
        const Buffer& h_in0, const Buffer& h_in1,
        const Buffer& w_post0, const Buffer& w_post1,
        const Buffer& w_pre0, const Buffer& w_pre1,
        Buffer& h_out0, Buffer& h_out1,
        Buffer& y_out0, Buffer& y_out1,
        uint32_t rows, uint32_t cols,
        float post_eps, float pre_eps, bool add_one, bool emit_f16_preq,
        bool emit_q8_preq = false,
        const Buffer* w_rtr0 = nullptr, const Buffer* w_rtr1 = nullptr,
        Buffer* rtr_out0 = nullptr, Buffer* rtr_out1 = nullptr,
        const Buffer* w_pre2_0 = nullptr, const Buffer* w_pre2_1 = nullptr,
        Buffer* exp_out0 = nullptr, Buffer* exp_out1 = nullptr,
        bool emit_exp_q8 = false, bool emit_exp_f16 = false, float layer_scalar = 1.0f) override {
        auto* peer = dynamic_cast<HipDevice*>(&peer_base);
        const uint32_t count = rows * cols;
        const uint32_t pairs = (count + 1u) >> 1u;
        if (!peer || !can_access_peer(*peer) || !p2p_rx_bf16_ || !peer->p2p_rx_bf16_ ||
            !p2p_flags_ || !peer->p2p_flags_ || !p2p_ctrs_ || !peer->p2p_ctrs_ ||
            rows == 0u || rows > 6u || cols == 0u || cols > 8192u || (cols & 7u) != 0u ||
            pairs > kP2pSlotStrideU32) {
            return Status::unimplemented("HIP fused P2P AR+postnorm+add+prenorm unavailable");
        }
        auto prep_preq = [&](HipDevice& d, Buffer& y_out, bool want_f16, bool want_q8,
                             uint2*& out_f16, RadGgmlQ8_1*& out_q8) {
            out_f16 = nullptr;
            out_q8 = nullptr;
            if (want_f16 && d.mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma && (cols & 31u) == 0u) {
                const std::size_t need_b = static_cast<std::size_t>(count) * sizeof(uint16_t);
                if (PreqSlot* s = d.preq_alloc(y_out.native_handle(), need_b)) {
                    d.preq_commit(s, y_out.native_handle(), rows, cols, 3u);
                    out_f16 = static_cast<uint2*>(s->buf->native_handle());
                    return;
                }
            } else if (want_q8 && (cols & 31u) == 0u) {
                const std::size_t need_b = static_cast<std::size_t>(rows) * (cols >> 5u) * sizeof(RadGgmlQ8_1);
                if (PreqSlot* s = d.preq_alloc(y_out.native_handle(), need_b)) {
                    d.preq_commit(s, y_out.native_handle(), rows, cols, 1u);
                    out_q8 = static_cast<RadGgmlQ8_1*>(s->buf->native_handle());
                    return;
                }
            }
            d.preq_invalidate(y_out.native_handle());
        };
        (void)hipSetDevice(dev_id_);
        preq_invalidate(h_out0.native_handle());
        if (rtr_out0) preq_invalidate(rtr_out0->native_handle());
        uint2* f16_0 = nullptr; RadGgmlQ8_1* q8_0 = nullptr;
        prep_preq(*this, y_out0, emit_f16_preq, emit_q8_preq, f16_0, q8_0);
        uint2* ef16_0 = nullptr; RadGgmlQ8_1* eq8_0 = nullptr;
        if (exp_out0) prep_preq(*this, *exp_out0, emit_exp_f16, emit_exp_q8, ef16_0, eq8_0);
        hipLaunchKernelGGL(k_p2p_ar_postnorm_add_prenorm_2rank_bf16,
                           dim3(rows), dim3(512u), 0, stream_->handle(),
                           static_cast<const float*>(x0.native_handle()),
                           p2p_rx_bf16_, peer->p2p_rx_bf16_,
                           p2p_flags_, peer->p2p_flags_, p2p_ctrs_,
                           static_cast<const float*>(h_in0.native_handle()),
                           static_cast<const float*>(w_post0.native_handle()),
                           static_cast<const float*>(w_pre0.native_handle()),
                           static_cast<float*>(h_out0.native_handle()),
                           static_cast<float*>(y_out0.native_handle()),
                           f16_0, q8_0,
                           w_rtr0 ? static_cast<const float*>(w_rtr0->native_handle()) : nullptr,
                           rtr_out0 ? static_cast<float*>(rtr_out0->native_handle()) : nullptr,
                           w_pre2_0 ? static_cast<const float*>(w_pre2_0->native_handle()) : nullptr,
                           exp_out0 ? static_cast<float*>(exp_out0->native_handle()) : nullptr,
                           eq8_0, ef16_0,
                           rows, cols, kP2pSlotStrideU32, post_eps, pre_eps, add_one ? 1u : 0u, layer_scalar);
        Status st = check_launch();
        if (!st) return st;

        (void)hipSetDevice(peer->dev_id_);
        peer->preq_invalidate(h_out1.native_handle());
        if (rtr_out1) peer->preq_invalidate(rtr_out1->native_handle());
        uint2* f16_1 = nullptr; RadGgmlQ8_1* q8_1 = nullptr;
        prep_preq(*peer, y_out1, emit_f16_preq, emit_q8_preq, f16_1, q8_1);
        uint2* ef16_1 = nullptr; RadGgmlQ8_1* eq8_1 = nullptr;
        if (exp_out1) prep_preq(*peer, *exp_out1, emit_exp_f16, emit_exp_q8, ef16_1, eq8_1);
        hipLaunchKernelGGL(k_p2p_ar_postnorm_add_prenorm_2rank_bf16,
                           dim3(rows), dim3(512u), 0, peer->stream_->handle(),
                           static_cast<const float*>(x1.native_handle()),
                           peer->p2p_rx_bf16_, p2p_rx_bf16_,
                           peer->p2p_flags_, p2p_flags_, peer->p2p_ctrs_,
                           static_cast<const float*>(h_in1.native_handle()),
                           static_cast<const float*>(w_post1.native_handle()),
                           static_cast<const float*>(w_pre1.native_handle()),
                           static_cast<float*>(h_out1.native_handle()),
                           static_cast<float*>(y_out1.native_handle()),
                           f16_1, q8_1,
                           w_rtr1 ? static_cast<const float*>(w_rtr1->native_handle()) : nullptr,
                           rtr_out1 ? static_cast<float*>(rtr_out1->native_handle()) : nullptr,
                           w_pre2_1 ? static_cast<const float*>(w_pre2_1->native_handle()) : nullptr,
                           exp_out1 ? static_cast<float*>(exp_out1->native_handle()) : nullptr,
                           eq8_1, ef16_1,
                           rows, cols, kP2pSlotStrideU32, post_eps, pre_eps, add_one ? 1u : 0u, layer_scalar);
        st = peer->check_launch();
        (void)hipSetDevice(dev_id_);
        return st;
    }

    Status op_allreduce_dual_postnorm_add_prenorm_peer_pair(
        Device& peer_base,
        const Buffer& a0, const Buffer& a1,
        const Buffer& b0, const Buffer& b1,
        const Buffer& h_in0, const Buffer& h_in1,
        const Buffer& w_post1_0, const Buffer& w_post1_1,
        const Buffer& w_post2_0, const Buffer& w_post2_1,
        const Buffer& w_post_0, const Buffer& w_post_1,
        const Buffer* w_next_pre0, const Buffer* w_next_pre1,
        Buffer& h_out0, Buffer& h_out1,
        Buffer* y_out0, Buffer* y_out1,
        uint32_t rows, uint32_t cols,
        float rms_eps, float post_eps, float layer_scalar,
        bool add_one, bool emit_f16_preq, bool emit_q8_preq) override {
        auto* peer = dynamic_cast<HipDevice*>(&peer_base);
        const uint32_t count = rows * cols;
        const uint32_t dual_u32 = count; // 2 * (count / 2) BF16 pairs
        if (!peer || !can_access_peer(*peer) || !p2p_rx_bf16_ || !peer->p2p_rx_bf16_ ||
            !p2p_flags_ || !peer->p2p_flags_ || !p2p_ctrs_ || !peer->p2p_ctrs_ ||
            rows == 0u || rows > 6u || cols == 0u || cols > 4096u || (cols & 7u) != 0u ||
            dual_u32 > kP2pSlotStrideU32) {
            return Status::unimplemented("HIP fused dual-arm P2P AR+postnorm unavailable");
        }
        auto prep_preq = [&](HipDevice& d, Buffer* y_out, uint2*& out_f16, RadGgmlQ8_1*& out_q8) {
            out_f16 = nullptr;
            out_q8 = nullptr;
            if (!y_out) return;
            if (emit_f16_preq && d.mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma && (cols & 31u) == 0u) {
                const std::size_t need_b = static_cast<std::size_t>(count) * sizeof(uint16_t);
                if (PreqSlot* s = d.preq_alloc(y_out->native_handle(), need_b)) {
                    d.preq_commit(s, y_out->native_handle(), rows, cols, 3u);
                    out_f16 = static_cast<uint2*>(s->buf->native_handle());
                    return;
                }
            } else if (emit_q8_preq && (cols & 31u) == 0u) {
                const std::size_t need_b = static_cast<std::size_t>(rows) * (cols >> 5u) * sizeof(RadGgmlQ8_1);
                if (PreqSlot* s = d.preq_alloc(y_out->native_handle(), need_b)) {
                    d.preq_commit(s, y_out->native_handle(), rows, cols, 1u);
                    out_q8 = static_cast<RadGgmlQ8_1*>(s->buf->native_handle());
                    return;
                }
            }
            d.preq_invalidate(y_out->native_handle());
        };
        (void)hipSetDevice(dev_id_);
        preq_invalidate(h_out0.native_handle());
        uint2* f16_0 = nullptr; RadGgmlQ8_1* q8_0 = nullptr;
        prep_preq(*this, y_out0, f16_0, q8_0);
        hipLaunchKernelGGL(k_p2p_ar_dual_postnorm_add_prenorm_2rank_bf16,
                           dim3(rows), dim3(512u), 0, stream_->handle(),
                           static_cast<const float*>(a0.native_handle()),
                           static_cast<const float*>(b0.native_handle()),
                           p2p_rx_bf16_, peer->p2p_rx_bf16_,
                           p2p_flags_, peer->p2p_flags_, p2p_ctrs_,
                           static_cast<const float*>(h_in0.native_handle()),
                           static_cast<const float*>(w_post1_0.native_handle()),
                           static_cast<const float*>(w_post2_0.native_handle()),
                           static_cast<const float*>(w_post_0.native_handle()),
                           w_next_pre0 ? static_cast<const float*>(w_next_pre0->native_handle()) : nullptr,
                           static_cast<float*>(h_out0.native_handle()),
                           y_out0 ? static_cast<float*>(y_out0->native_handle()) : nullptr,
                           f16_0, q8_0, rows, cols, kP2pSlotStrideU32,
                           rms_eps, post_eps, layer_scalar, add_one ? 1u : 0u);
        Status st = check_launch();
        if (!st) return st;

        (void)hipSetDevice(peer->dev_id_);
        peer->preq_invalidate(h_out1.native_handle());
        uint2* f16_1 = nullptr; RadGgmlQ8_1* q8_1 = nullptr;
        prep_preq(*peer, y_out1, f16_1, q8_1);
        hipLaunchKernelGGL(k_p2p_ar_dual_postnorm_add_prenorm_2rank_bf16,
                           dim3(rows), dim3(512u), 0, peer->stream_->handle(),
                           static_cast<const float*>(a1.native_handle()),
                           static_cast<const float*>(b1.native_handle()),
                           peer->p2p_rx_bf16_, p2p_rx_bf16_,
                           peer->p2p_flags_, p2p_flags_, peer->p2p_ctrs_,
                           static_cast<const float*>(h_in1.native_handle()),
                           static_cast<const float*>(w_post1_1.native_handle()),
                           static_cast<const float*>(w_post2_1.native_handle()),
                           static_cast<const float*>(w_post_1.native_handle()),
                           w_next_pre1 ? static_cast<const float*>(w_next_pre1->native_handle()) : nullptr,
                           static_cast<float*>(h_out1.native_handle()),
                           y_out1 ? static_cast<float*>(y_out1->native_handle()) : nullptr,
                           f16_1, q8_1, rows, cols, kP2pSlotStrideU32,
                           rms_eps, post_eps, layer_scalar, add_one ? 1u : 0u);
        st = peer->check_launch();
        (void)hipSetDevice(dev_id_);
        return st;
    }

    Status op_allreduce_hc_write_norm_q8_peer_pair(
        Device& peer_base,
        Buffer& y0, Buffer& y1,
        Buffer& h0, Buffer& h1,
        const Buffer& inj0, const Buffer& inj1,
        const Buffer& wnorm0, const Buffer& wnorm1,
        uint32_t tokens, uint32_t hidden_dim, uint32_t hc_count, float eps, bool add_one) override {
        auto* peer = dynamic_cast<HipDevice*>(&peer_base);
        const uint32_t count = tokens * hidden_dim;
        const uint32_t pairs = (count + 1u) >> 1u;
        if (!peer || !can_access_peer(*peer) || !p2p_rx_bf16_ || !peer->p2p_rx_bf16_ ||
            !p2p_flags_ || !peer->p2p_flags_ || !p2p_ctrs_ || !peer->p2p_ctrs_ ||
            tokens == 0u || tokens > kP2pMaxBlocks || hidden_dim == 0u || hidden_dim > 2048u ||
            (hidden_dim & 31u) != 0u || hc_count == 0u || hc_count > 8u || pairs > kP2pSlotStrideU32) {
            return Status::unimplemented("hip fused P2P AR+HC-write-norm unavailable");
        }
        const uint32_t hn = hc_count * hidden_dim;
        const std::size_t n_bytes  = static_cast<std::size_t>(tokens) * hn * sizeof(float);
        const std::size_t q8_bytes = static_cast<std::size_t>(tokens) * (hn >> 5u) * sizeof(RadGgmlQ8_1);
        auto prep_rank = [&](HipDevice* d) -> Status {
            (void)hipSetDevice(d->dev_id_);
            if (!d->hc_n_ || d->hc_n_->size_bytes() < n_bytes) {
                auto b = d->allocate(n_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                d->hc_n_ = std::move(*b);
            }
            if (!d->hc_q8_act_ || d->hc_q8_act_->size_bytes() < q8_bytes) {
                auto b = d->allocate(q8_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                d->hc_q8_act_ = std::move(*b);
            }
            return Status::ok();
        };
        Status st = prep_rank(this); if (!st) return st;
        st = prep_rank(peer); if (!st) return st;

        (void)hipSetDevice(dev_id_);
        preq_invalidate(h0.native_handle());
        hipLaunchKernelGGL(k_p2p_ar_hc_write_norm_q8_2rank_bf16, dim3(tokens), dim3(512u), 0, stream_->handle(),
                           static_cast<const float*>(y0.native_handle()),
                           static_cast<float*>(h0.native_handle()),
                           static_cast<const float*>(inj0.native_handle()),
                           static_cast<const float*>(wnorm0.native_handle()),
                           static_cast<float*>(hc_n_->native_handle()),
                           static_cast<RadGgmlQ8_1*>(hc_q8_act_->native_handle()),
                           p2p_rx_bf16_, peer->p2p_rx_bf16_,
                           p2p_flags_, peer->p2p_flags_, p2p_ctrs_,
                           tokens, hidden_dim, hc_count, eps, add_one ? 1u : 0u, kP2pSlotStrideU32);
        st = check_launch(); if (!st) return st;
        hc_norm_ready_h_ = h0.native_handle();
        hc_norm_ready_wn_ = wnorm0.native_handle();
        hc_norm_ready_tokens_ = tokens;

        (void)hipSetDevice(peer->dev_id_);
        peer->preq_invalidate(h1.native_handle());
        hipLaunchKernelGGL(k_p2p_ar_hc_write_norm_q8_2rank_bf16, dim3(tokens), dim3(512u), 0, peer->stream_->handle(),
                           static_cast<const float*>(y1.native_handle()),
                           static_cast<float*>(h1.native_handle()),
                           static_cast<const float*>(inj1.native_handle()),
                           static_cast<const float*>(wnorm1.native_handle()),
                           static_cast<float*>(peer->hc_n_->native_handle()),
                           static_cast<RadGgmlQ8_1*>(peer->hc_q8_act_->native_handle()),
                           peer->p2p_rx_bf16_, p2p_rx_bf16_,
                           peer->p2p_flags_, p2p_flags_, peer->p2p_ctrs_,
                           tokens, hidden_dim, hc_count, eps, add_one ? 1u : 0u, kP2pSlotStrideU32);
        st = peer->check_launch();
        peer->hc_norm_ready_h_ = h1.native_handle();
        peer->hc_norm_ready_wn_ = wnorm1.native_handle();
        peer->hc_norm_ready_tokens_ = tokens;
        (void)hipSetDevice(dev_id_);
        return st;
    }

    Status op_add(Stream&, const Buffer& a, const Buffer& b, Buffer& y, const AddParams& p) override {
        if (p.count == 0) return Status::ok();
        preq_invalidate(y.native_handle());
        (void)hipSetDevice(dev_id_);
        if (p.dst_stride > 0u && p.src_stride > 0u) {
            hipLaunchKernelGGL(k_add_col_slice, dim3((p.count + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                               static_cast<const float*>(a.native_handle()),
                               static_cast<const float*>(b.native_handle()),
                               static_cast<float*>(y.native_handle()),
                               p.count, p.dst_stride, p.src_stride, p.dst_col_off);
        } else {
            hipLaunchKernelGGL(k_add, dim3((p.count + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                               static_cast<const float*>(a.native_handle()),
                               static_cast<const float*>(b.native_handle()),
                               static_cast<float*>(y.native_handle()), p.count);
        }
        return check_launch();
    }

    Status op_silu_mul(Stream&, const Buffer& gate, const Buffer& up, Buffer& y, const SiluMulParams& p) override {
        if (p.count == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        if (p.emit_q8_preq && p.preq_rows > 0u && p.preq_cols > 0u &&
            (p.preq_cols & 31u) == 0u && p.count == p.preq_rows * p.preq_cols) {
            const std::size_t q8_bytes = static_cast<std::size_t>(p.count >> 5u) * sizeof(RadGgmlQ8_1);
            if (PreqSlot* s = preq_alloc(y.native_handle(), q8_bytes)) {
                const uint32_t n4 = p.count >> 2u;
                hipLaunchKernelGGL(k_silu_mul_q8, dim3((n4 + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                                   static_cast<const float*>(gate.native_handle()),
                                   static_cast<const float*>(up.native_handle()),
                                   static_cast<float*>(y.native_handle()),
                                   static_cast<RadGgmlQ8_1*>(s->buf->native_handle()),
                                   n4, p.gelu ? 1u : 0u);
                preq_commit(s, y.native_handle(), p.preq_rows, p.preq_cols, 1u);
                return check_launch();
            }
        }
        if (mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma && !capturing_graph_ &&
            p.count >= 8192u && (p.count & 3u) == 0u) {
            const std::size_t a16_bytes = static_cast<std::size_t>(p.count) * sizeof(uint16_t);
            PreqSlot* s = preq_alloc(y.native_handle(), a16_bytes);
            if (s && s->buf->size_bytes() >= a16_bytes) {
                const uint32_t n4 = p.count >> 2u;
                hipLaunchKernelGGL(k_silu_mul_f16_rdna3, dim3((n4 + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                                   static_cast<const float*>(gate.native_handle()),
                                   static_cast<const float*>(up.native_handle()),
                                   static_cast<float*>(y.native_handle()),
                                   static_cast<uint32_t*>(s->buf->native_handle()),
                                   n4, p.gelu ? 1u : 0u);
                preq_commit(s, y.native_handle(), 0u, p.count, 3u);
                return check_launch();
            }
        }
        preq_invalidate(y.native_handle());
        hipLaunchKernelGGL(k_silu_mul, dim3((p.count + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(gate.native_handle()),
                           static_cast<const float*>(up.native_handle()),
                           static_cast<float*>(y.native_handle()), p.count, p.gelu ? 1u : 0u);
        return check_launch();
    }

    Status op_scale_add(Stream&, const Buffer& x, Buffer& y, const ScaleAddParams& p) override {
        if (p.count == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        preq_invalidate(y.native_handle());
        hipLaunchKernelGGL(k_scale_add, dim3((p.count + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()),
                           static_cast<float*>(y.native_handle()), p.count, p.scale);
        return check_launch();
    }

    Status op_bias_add(Stream&, const Buffer& bias, Buffer& y, const BiasAddParams& p) override {
        const uint32_t total = p.rows * p.cols;
        if (total == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        preq_invalidate(y.native_handle());
        hipLaunchKernelGGL(k_bias_add, dim3((total + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(bias.native_handle()),
                           static_cast<float*>(y.native_handle()), total, p.cols);
        return check_launch();
    }

    Status op_rmsnorm(Stream&, const Buffer& x, const Buffer& w, Buffer& y, const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        if (p.slice_cols == 0u && p.rows < 16u && p.cols >= 32u && p.cols <= 1024u && (p.cols & 31u) == 0u) {
            const std::size_t q8_b = static_cast<std::size_t>(p.rows) * (p.cols >> 5u) * sizeof(RadGgmlQ8_1);
            PreqSlot* s = preq_alloc(y.native_handle(), q8_b);
            if (s) {
                auto* q8_ptr = static_cast<RadGgmlQ8_1*>(s->buf->native_handle());
                hipLaunchKernelGGL(k_rmsnorm_q8_small, dim3(p.rows), dim3(256u), 0, stream_->handle(),
                                   static_cast<const float*>(x.native_handle()),
                                   static_cast<const float*>(w.native_handle()),
                                   static_cast<float*>(y.native_handle()),
                                   q8_ptr, p.rows, p.cols, p.eps, p.add_one ? 1u : 0u);
                preq_commit(s, y.native_handle(), p.rows, p.cols, 1u);
                return check_launch();
            }
        }
        uint2* y_f16 = nullptr;
        PreqSlot* f16_slot = nullptr;
        if (p.slice_cols == 0u && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma && !capturing_graph_ &&
            p.rows >= 8u && p.cols >= 256u && (p.cols & 3u) == 0u) {
            const std::size_t a16_b = static_cast<std::size_t>(p.rows) * p.cols * sizeof(uint16_t);
            f16_slot = preq_alloc(y.native_handle(), a16_b);
            if (f16_slot && f16_slot->buf->size_bytes() >= a16_b) {
                y_f16 = static_cast<uint2*>(f16_slot->buf->native_handle());
            }
        }
        hipLaunchKernelGGL(k_rmsnorm, dim3(p.rows), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()),
                           static_cast<const float*>(w.native_handle()),
                           static_cast<float*>(y.native_handle()), p.rows, p.cols, p.eps, p.add_one ? 1u : 0u,
                           p.slice_offset, p.slice_cols, y_f16);
        if (y_f16) preq_commit(f16_slot, y.native_handle(), p.rows, p.cols, 3u);
        else       preq_invalidate(y.native_handle());
        return check_launch();
    }

    Status op_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b,
                          const Buffer& w, Buffer& h_out, Buffer& y_norm,
                          const RmsNormParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        if (p.slice_cols != 0u) {
            Status st = op_add(default_stream(), a, b, h_out, {.count = p.rows * p.cols});
            if (!st) return st;
            return op_rmsnorm(default_stream(), h_out, w, y_norm, p);
        }
        (void)hipSetDevice(dev_id_);
        uint2* y_f16 = nullptr;
        PreqSlot* f16_slot = nullptr;
        if (mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma && !capturing_graph_ &&
            p.rows >= 8u && p.cols >= 256u && (p.cols & 3u) == 0u) {
            const std::size_t a16_b = static_cast<std::size_t>(p.rows) * p.cols * sizeof(uint16_t);
            f16_slot = preq_alloc(y_norm.native_handle(), a16_b);
            if (f16_slot && f16_slot->buf->size_bytes() >= a16_b) {
                y_f16 = static_cast<uint2*>(f16_slot->buf->native_handle());
            }
        }
        hipLaunchKernelGGL(k_add_rmsnorm, dim3(p.rows), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(a.native_handle()),
                           static_cast<const float*>(b.native_handle()),
                           static_cast<const float*>(w.native_handle()),
                           static_cast<float*>(h_out.native_handle()),
                           static_cast<float*>(y_norm.native_handle()),
                           p.rows, p.cols, p.eps, p.add_one ? 1u : 0u, y_f16);
        preq_invalidate(h_out.native_handle());
        if (y_f16) preq_commit(f16_slot, y_norm.native_handle(), p.rows, p.cols, 3u);
        else       preq_invalidate(y_norm.native_handle());
        return check_launch();
    }

    Status op_postnorm_add_rmsnorm(Stream&, const Buffer& a, const Buffer& b,
                                   const Buffer& w_post, const Buffer& w_next,
                                   Buffer& h_out, Buffer& y_norm,
                                   uint32_t rows, uint32_t cols,
                                   float post_eps, bool post_add_one,
                                   float next_eps, bool next_add_one) override {
        if (rows == 0u || cols == 0u) return Status::ok();
        (void)hipSetDevice(dev_id_);
        const uint32_t blk = (cols >= 2048u) ? 512u : 256u;
        uint2* y_f16 = nullptr;
        PreqSlot* f16_slot = nullptr;
        if (mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma && !capturing_graph_ &&
            rows >= 8u && cols >= 256u && (cols & 3u) == 0u) {
            const std::size_t a16_b = static_cast<std::size_t>(rows) * cols * sizeof(uint16_t);
            f16_slot = preq_alloc(y_norm.native_handle(), a16_b);
            if (f16_slot && f16_slot->buf->size_bytes() >= a16_b) {
                y_f16 = static_cast<uint2*>(f16_slot->buf->native_handle());
            }
        }
        hipLaunchKernelGGL(k_postnorm_add_rmsnorm, dim3(rows), dim3(blk), 0, stream_->handle(),
                           static_cast<const float*>(a.native_handle()),
                           static_cast<const float*>(b.native_handle()),
                           static_cast<const float*>(w_post.native_handle()),
                           static_cast<const float*>(w_next.native_handle()),
                           static_cast<float*>(h_out.native_handle()),
                           static_cast<float*>(y_norm.native_handle()),
                           rows, cols, post_eps, post_add_one ? 1u : 0u, next_eps, next_add_one ? 1u : 0u, y_f16);
        preq_invalidate(h_out.native_handle());
        if (y_f16) preq_commit(f16_slot, y_norm.native_handle(), rows, cols, 3u);
        else       preq_invalidate(y_norm.native_handle());
        return check_launch();
    }

    Status op_fused_gate_up_silu(Stream& s_arg, const Buffer& x,
                                 const Buffer& w_gate, const Buffer& w_up, Buffer& act,
                                 uint32_t M, uint32_t FF, uint32_t H,
                                 DType gate_dt, DType up_dt, bool gelu) override {
        if (M != 1u || gate_dt != up_dt || FF == 0u || H == 0u) {
            return Status::unimplemented("hip op_fused_gate_up_silu requires M=1 matching gate/up");
        }
        (void)hipSetDevice(dev_id_);
        if (gate_dt == DType::Q4_K && (H & 255u) == 0u && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma) {
            si::gpu::k_fused_gate_up_silu_q4_k_m1<<<dim3((FF + 3u) / 4u), dim3(128u), 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()),
                static_cast<const uint8_t*>(w_gate.native_handle()),
                static_cast<const uint8_t*>(w_up.native_handle()),
                static_cast<float*>(act.native_handle()), FF, H, gelu ? 1u : 0u);
            preq_invalidate(act.native_handle());
            return check_launch();
        }
        if (gate_dt == DType::NVFP4 && (H & 63u) == 0u) {
            si::gpu::k_fused_gate_up_silu_nvfp4_m1<<<dim3((FF + 3u) / 4u), dim3(128u), 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()),
                static_cast<const uint8_t*>(w_gate.native_handle()),
                static_cast<const uint8_t*>(w_up.native_handle()),
                static_cast<float*>(act.native_handle()), FF, H, gelu ? 1u : 0u);
            preq_invalidate(act.native_handle());
            return check_launch();
        }
        if (gate_dt == DType::MXFP4 && (H & 31u) == 0u && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma) {
            const std::size_t in_b = static_cast<std::size_t>(H) * sizeof(uint16_t);
            PreqSlot* s_in = preq_find(x.native_handle(), 1u, H, 3u);
            const bool skip_preq = (s_in != nullptr);
            if (!s_in) {
                s_in = preq_alloc(x.native_handle(), in_b);
                if (!s_in) return Status::out_of_memory("hip op_fused_gate_up_silu MXFP4 preq alloc failed");
            }
            uint4* a_f16 = static_cast<uint4*>(s_in->buf->native_handle());
            if (!skip_preq) {
                const uint32_t n_vec8 = H >> 3u;
                hipLaunchKernelGGL(si::gpu::k_f32_to_f16_vec8, dim3((n_vec8 + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                                   static_cast<const float*>(x.native_handle()), a_f16, n_vec8);
                preq_commit(s_in, x.native_handle(), 1u, H, 3u);
            }
            hipLaunchKernelGGL((si::gpu::k_gemv_mxfp4_gate_up_act_rdna3<1u>),
                               dim3((FF + 3u) / 4u), dim3(128u), 0, stream_->handle(),
                               a_f16,
                               static_cast<const uint8_t*>(w_gate.native_handle()),
                               static_cast<const uint8_t*>(w_up.native_handle()),
                               static_cast<float*>(act.native_handle()),
                               static_cast<__fp16*>(nullptr),
                               FF, H, 1.0f, 1.0f, gelu ? 1u : 0u);
            preq_invalidate(act.native_handle());
            return check_launch();
        }
        if (gate_dt == DType::Q8_0 && (H & 31u) == 0u && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma) {
            hipStream_t hs_run = static_cast<HipStream&>(s_arg).handle();
            const std::size_t q8_b = static_cast<std::size_t>(H >> 5u) * sizeof(RadGgmlQ8_1);
            PreqSlot* s_in = (x.domain() == MemDomain::DeviceLocal) ? preq_find(x.native_handle(), 1u, H, 1u) : nullptr;
            RadGgmlQ8_1* q8_ptr = nullptr;
            if (s_in) {
                q8_ptr = static_cast<RadGgmlQ8_1*>(s_in->buf->native_handle());
            } else {
                s_in = preq_alloc(x.native_handle(), q8_b);
                if (!s_in) return Status::out_of_memory("hip op_fused_gate_up_silu Q8_0 preq alloc failed");
                q8_ptr = static_cast<RadGgmlQ8_1*>(s_in->buf->native_handle());
                const uint32_t total_slabs = H >> 5u;
                si::gpu::k_quantize_q8_1<<<(total_slabs + 3u) / 4u, 128u, 0, hs_run>>>(
                    static_cast<const float*>(x.native_handle()), q8_ptr, total_slabs);
                preq_commit(s_in, x.native_handle(), 1u, H, 1u);
            }
            const std::size_t rb = dtype_nbytes(DType::Q8_0, H);
            if ((FF & 31u) == 0u && FF > 1152u) {
                const std::size_t out_q8_b = static_cast<std::size_t>(FF >> 5u) * sizeof(RadGgmlQ8_1);
                PreqSlot* s_out = preq_alloc(act.native_handle(), out_q8_b, x.native_handle());
                RadGgmlQ8_1* out_q8 = s_out ? static_cast<RadGgmlQ8_1*>(s_out->buf->native_handle()) : nullptr;
                if (FF <= 6144u) {
                    si::gpu::k_fused_gate_up_silu_q8_0_m1_q8out<true><<<dim3(FF >> 5u), dim3(512u), 0, hs_run>>>(
                        q8_ptr,
                        static_cast<const uint8_t*>(w_gate.native_handle()),
                        static_cast<const uint8_t*>(w_up.native_handle()),
                        static_cast<float*>(act.native_handle()),
                        out_q8, FF, H, rb, gelu ? 1u : 0u);
                } else {
                    si::gpu::k_fused_gate_up_silu_q8_0_m1_q8out<false><<<dim3(FF >> 5u), dim3(512u), 0, hs_run>>>(
                        q8_ptr,
                        static_cast<const uint8_t*>(w_gate.native_handle()),
                        static_cast<const uint8_t*>(w_up.native_handle()),
                        static_cast<float*>(act.native_handle()),
                        out_q8, FF, H, rb, gelu ? 1u : 0u);
                }
                if (out_q8) preq_commit(s_out, act.native_handle(), 1u, FF, 1u);
                else preq_invalidate(act.native_handle());
            } else {
                si::gpu::k_fused_gate_up_silu_q8_0_m1<<<dim3((FF + 3u) / 4u), dim3(128u), 0, hs_run>>>(
                    q8_ptr,
                    static_cast<const uint8_t*>(w_gate.native_handle()),
                    static_cast<const uint8_t*>(w_up.native_handle()),
                    static_cast<float*>(act.native_handle()), FF, H, rb, gelu ? 1u : 0u);
                preq_invalidate(act.native_handle());
            }
            return check_launch();
        }
        return Status::unimplemented("hip op_fused_gate_up_silu unsupported dtype");
    }

    Status op_fused_qkv(Stream&, const Buffer& x,
                        const Buffer& wq, const Buffer& wk, const Buffer& wv,
                        Buffer& q, Buffer& k, Buffer& v,
                        uint32_t M, uint32_t Q_dim, uint32_t KV_dim, uint32_t H,
                        DType q_dt, DType k_dt, DType v_dt) override {
        if (M != 1u || H == 0u || (Q_dim & 1u) != 0u || (KV_dim & 1u) != 0u) {
            return Status::unimplemented("hip op_fused_qkv requires M=1 even dims");
        }
        (void)hipSetDevice(dev_id_);
        const uint32_t total_out = Q_dim + 2u * KV_dim;
        if (q_dt == DType::NVFP4 && k_dt == DType::NVFP4 && v_dt == DType::NVFP4 && (H & 63u) == 0u) {
            si::gpu::k_fused_qkv_nvfp4_m1<<<dim3((total_out + 7u) / 8u), dim3(128u), 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()),
                static_cast<const uint8_t*>(wq.native_handle()),
                static_cast<const uint8_t*>(wk.native_handle()),
                static_cast<const uint8_t*>(wv.native_handle()),
                static_cast<float*>(q.native_handle()),
                static_cast<float*>(k.native_handle()),
                static_cast<float*>(v.native_handle()),
                Q_dim, KV_dim, H);
            preq_invalidate(q.native_handle()); preq_invalidate(k.native_handle()); preq_invalidate(v.native_handle());
            return check_launch();
        }
        if (q_dt == DType::Q4_K && k_dt == DType::Q4_K &&
            (v_dt == DType::Q4_K || v_dt == DType::Q6_K) && (H & 255u) == 0u &&
            mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma) {
            si::gpu::k_fused_qkv_q4_k_m1<<<dim3((total_out + 7u) / 8u), dim3(128u), 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()),
                static_cast<const uint8_t*>(wq.native_handle()),
                static_cast<const uint8_t*>(wk.native_handle()),
                static_cast<const uint8_t*>(wv.native_handle()),
                static_cast<float*>(q.native_handle()),
                static_cast<float*>(k.native_handle()),
                static_cast<float*>(v.native_handle()),
                Q_dim, KV_dim, H, (v_dt == DType::Q6_K) ? 1u : 0u);
            preq_invalidate(q.native_handle()); preq_invalidate(k.native_handle()); preq_invalidate(v.native_handle());
            return check_launch();
        }
        if (q_dt == DType::Q8_0 && k_dt == DType::Q8_0 && v_dt == DType::Q8_0 &&
            (H & 31u) == 0u && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma) {
            const std::size_t q8_b = static_cast<std::size_t>(H >> 5u) * sizeof(RadGgmlQ8_1);
            if (!hc_q8_act_ || hc_q8_act_->size_bytes() < q8_b) {
                auto qb = allocate(q8_b, MemDomain::DeviceLocal);
                if (!qb) return qb.status();
                hc_q8_act_ = std::move(*qb);
            }
            auto* q8_ptr = static_cast<RadGgmlQ8_1*>(hc_q8_act_->native_handle());
            const uint32_t total_slabs = H >> 5u;
            si::gpu::k_quantize_q8_1<<<(total_slabs + 3u) / 4u, 128u, 0, stream_->handle()>>>(
                static_cast<const float*>(x.native_handle()), q8_ptr, total_slabs);
            const std::size_t rb = dtype_nbytes(DType::Q8_0, H);
            si::gpu::k_fused_qkv_q8_0_m1<<<dim3((total_out + 7u) / 8u), dim3(128u), 0, stream_->handle()>>>(
                q8_ptr,
                static_cast<const uint8_t*>(wq.native_handle()),
                static_cast<const uint8_t*>(wk.native_handle()),
                static_cast<const uint8_t*>(wv.native_handle()),
                static_cast<float*>(q.native_handle()),
                static_cast<float*>(k.native_handle()),
                static_cast<float*>(v.native_handle()),
                Q_dim, KV_dim, H, rb);
            preq_invalidate(q.native_handle()); preq_invalidate(k.native_handle()); preq_invalidate(v.native_handle());
            return check_launch();
        }
        return Status::unimplemented("hip op_fused_qkv unsupported dtypes");
    }

    Status op_softmax(Stream&, const Buffer& x, Buffer& y, const SoftmaxParams& p) override {
        if (p.rows == 0 || p.cols == 0) return Status::ok();
        preq_invalidate(y.native_handle());
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(k_softmax, dim3(p.rows), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()),
                           static_cast<float*>(y.native_handle()), p.rows, p.cols);
        return check_launch();
    }

    Status op_rope(Stream&, const Buffer& x, Buffer& y, const RopeParams& p) override {
        const uint32_t total = p.tokens * p.n_heads * (p.head_dim >> 1u);
        if (total == 0) return Status::ok();
        preq_invalidate(y.native_handle());
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(k_rope, dim3((total + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()),
                           static_cast<float*>(y.native_handle()),
                           p.tokens, p.n_heads, p.head_dim, p.pos_offset, p.theta,
                           (p.neox_style ? 1u : 0u) | (p.rope_proportional ? 2u : 0u), p.rope_dim);
        return check_launch();
    }

    Status op_gemm(Stream& s_arg, const Buffer& a, const Buffer& b, Buffer& c, const GemmParams& p) override {
        if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        if (p.b_dtype == DType::F32) {
            if (p.ldc != 0u && p.ldc != p.N) {
                return Status::unimplemented("hip op_gemm ldc unsupported for F32");
            }
            preq_invalidate(c.native_handle());
            if (p.trans_b && p.M == 1u && p.N <= 512u && (p.K & 3u) == 0u) {
                hipLaunchKernelGGL(k_gemv_f32_tb_1row, dim3(p.N), dim3(128u), 0, stream_->handle(),
                                   static_cast<const float*>(a.native_handle()),
                                   static_cast<const float*>(b.native_handle()),
                                   static_cast<float*>(c.native_handle()),
                                   p.N, p.K, p.alpha, p.beta);
                return check_launch();
            }
            if (p.trans_b && p.M >= 2u && p.M <= 6u && p.N <= 1024u && (p.K & 3u) == 0u) {
                auto launch_f32_ms = [&]<uint32_t MF>() {
                    k_gemv_f32_tb_msmall<MF><<<dim3(p.N), dim3(128u), 0, stream_->handle()>>>(
                        static_cast<const float*>(a.native_handle()),
                        static_cast<const float*>(b.native_handle()),
                        static_cast<float*>(c.native_handle()),
                        p.N, p.K, p.alpha, p.beta);
                };
                if (p.M == 2u) launch_f32_ms.template operator()<2u>();
                else if (p.M == 3u) launch_f32_ms.template operator()<3u>();
                else if (p.M == 4u) launch_f32_ms.template operator()<4u>();
                else if (p.M == 5u) launch_f32_ms.template operator()<5u>();
                else launch_f32_ms.template operator()<6u>();
                return check_launch();
            }
            if (p.trans_b && p.M < 8u && (p.K & 3u) == 0u) {
                hipLaunchKernelGGL(k_gemv_f32_tb, dim3((p.N + 3u) / 4u, p.M), dim3(128u), 0, stream_->handle(),
                                   static_cast<const float*>(a.native_handle()),
                                   static_cast<const float*>(b.native_handle()),
                                   static_cast<float*>(c.native_handle()),
                                   p.M, p.N, p.K, p.alpha, p.beta);
                return check_launch();
            }
            if (p.trans_b && p.M >= 8u && (p.K & 31u) == 0u) {
                const uint32_t gx = (p.N + 31u) / 32u;
                const uint32_t gy = (p.M + 31u) / 32u;
                uint32_t sk = 1u;
                if (p.beta == 0.0f && (gx * gy) < 96u && p.K >= 1024u) {
                    const uint32_t max_sk = std::min<uint32_t>(8u, p.K >> 8);
                    sk = std::min<uint32_t>(max_sk, (96u + gx * gy - 1u) / (gx * gy));
                    if (sk > 1u) {
                        (void)hipMemsetAsync(c.native_handle(), 0,
                                             static_cast<std::size_t>(p.M) * p.N * sizeof(float),
                                             stream_->handle());
                    }
                }
                hipLaunchKernelGGL(k_gemm_f32_tb_tiled, dim3(gx, gy, sk), dim3(256u), 0, stream_->handle(),
                                   static_cast<const float*>(a.native_handle()),
                                   static_cast<const float*>(b.native_handle()),
                                   static_cast<float*>(c.native_handle()),
                                   p.M, p.N, p.K, p.alpha, p.beta);
                return check_launch();
            }
            hipLaunchKernelGGL(k_gemm_f32,
                               dim3((p.N + 15u) / 16u, (p.M + 15u) / 16u), dim3(16u, 16u),
                               0, stream_->handle(),
                               static_cast<const float*>(a.native_handle()),
                               static_cast<const float*>(b.native_handle()),
                               static_cast<float*>(c.native_handle()),
                               p.M, p.N, p.K, p.trans_b ? 1u : 0u, p.alpha, p.beta);
            return check_launch();
        }
        const void* a_ptr = a.native_handle();
        const void* c_ptr = c.native_handle();
        RadGgmlQ8_1* q8_ptr = nullptr;
        uint8_t preq_kind = 0u;
        std::size_t need_b = 0u;
        const int rty = si::gpu::dtype_to_rad_ggml(p.b_dtype);
        const bool is_mx_nv_rdna3 = (p.b_dtype == DType::MXFP4 || p.b_dtype == DType::MXFP8 || p.b_dtype == DType::NVFP4_SPLIT) &&
                                    mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma &&
                                    p.M >= 1u && p.M <= 6u && (p.K & 31u) == 0u;
        const bool rdna3_wmma_a16 =
            (mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma &&
             ((((rty == RAD_GG_Q8_0 && (p.K & 31u) == 0u) ||
                (rty == RAD_GG_Q4_K && (p.K & 255u) == 0u) ||
                (rty == RAD_GG_Q5_K && (p.K & 255u) == 0u) ||
                (rty == RAD_GG_Q6_K && (p.K & 255u) == 0u)) && p.M >= 8u) ||
              (p.b_dtype == DType::NVFP4 && (p.K & 63u) == 0u && p.M >= 2u)));
        if (rdna3_wmma_a16) {
            need_b = static_cast<std::size_t>(p.M) * p.K * sizeof(uint16_t);
            preq_kind = 3u;
        } else if (p.M < 16u && (p.K & 7u) == 0u) {
            if (is_mx_nv_rdna3) {
                need_b = static_cast<std::size_t>(p.M) * p.K * sizeof(uint16_t);
                preq_kind = 3u;
            } else if (p.b_dtype == DType::BF16 && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma && p.M >= 1u && p.M <= 6u) {
                need_b = static_cast<std::size_t>(p.M) * p.K * sizeof(uint16_t);
                preq_kind = 2u;
            } else if ((p.K & 31u) == 0u) {
                const bool is_q8 = (rty >= RAD_GG_Q4_0 && rty <= RAD_GG_IQ4_XS) ||
                                   (rty >= RAD_GG_IQ2_XXS && rty <= RAD_GG_IQ3_XXS) ||
                                   (p.b_dtype == DType::MXFP4 && p.M == 1u);
                const bool wmma_skip = (mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma &&
                                        ((rty == RAD_GG_Q4_K && p.M == 1u && (p.K & 255u) == 0u) ||
                                         (p.M >= 8u &&
                                          ((rty == RAD_GG_Q8_0 && (p.K & 63u) == 0u) ||
                                           (rty == RAD_GG_Q4_K && (p.K & 255u) == 0u) ||
                                           (rty == RAD_GG_Q5_K && (p.K & 255u) == 0u) ||
                                           (rty == RAD_GG_Q6_K && (p.K & 255u) == 0u)))));
                if (is_q8 && !wmma_skip) {
                    need_b = static_cast<std::size_t>(p.M) * ((p.K + 31u) >> 5) * sizeof(RadGgmlQ8_1);
                    preq_kind = 1u;
                }
            }
        }
        PreqSlot* slot = nullptr;
        bool skip_preq = false;
        // Auto-reuse already-populated Q8_1 (kind 1) or RDNA3 F16 (kind 3) activation cache entries
        // produced by op_rmsnorm/op_hc_read_fused/op_gdn_step/op_attention/prior op_gemm on the same
        // stream (both eager and inside HIP decode graph capture). Exclude HostPinned buffers unless
        // p.reuse_a_preq is explicit so direct CPU writes to host_ptr() cannot hit stale entries.
        const bool auto_reuse_preq =
            (a.domain() == MemDomain::DeviceLocal) &&
            ((preq_kind == 1u) || ((rdna3_wmma_a16 || is_mx_nv_rdna3) && preq_kind == 3u));
        if (preq_kind == 2u) {
            if (!bf16_act_ || bf16_act_->size_bytes() < need_b) {
                auto qb = allocate(need_b, MemDomain::DeviceLocal);
                if (qb) bf16_act_ = std::move(*qb);
            }
            if (bf16_act_) q8_ptr = static_cast<RadGgmlQ8_1*>(bf16_act_->native_handle());
        } else if (preq_kind == 1u || preq_kind == 3u) {
            if ((p.reuse_a_preq || auto_reuse_preq) && c_ptr != a_ptr) {
                slot = preq_find(a_ptr, p.M, p.K, preq_kind);
                if (slot) skip_preq = true;
            }
            if (!slot) {
                slot = preq_alloc(a_ptr, need_b);
            }
            if (slot) q8_ptr = static_cast<RadGgmlQ8_1*>(slot->buf->native_handle());
        }
        const bool nvfp4_ldc_ok = (p.b_dtype == DType::NVFP4 && (p.K & 63u) == 0u) ||
                                  (p.b_dtype == DType::MXFP4 && is_mx_nv_rdna3 && q8_ptr != nullptr);
        if (p.ldc != 0u && p.ldc != p.N && !(rdna3_wmma_a16 && q8_ptr != nullptr) && !nvfp4_ldc_ok) {
            return Status::unimplemented("hip op_gemm ldc unsupported for this dtype/shape");
        }
        hipStream_t hs_run = static_cast<HipStream&>(s_arg).handle();
        const bool is_f32in_lds = (p.b_dtype == DType::Q8_0 && p.M == 1u && !skip_preq &&
                                   (p.K & 31u) == 0u && p.K > 0u && p.K <= 1152u && p.N >= 1024u && p.N < 32768u);
        if (!si::gpu::launch_ggml_gemm(p.b_dtype, hs_run, mma_kind_,
                                       static_cast<const float*>(a_ptr),
                                       static_cast<const uint8_t*>(b.native_handle()),
                                       static_cast<float*>(c.native_handle()),
                                       p.M, p.N, p.K, p.alpha, p.beta, is_f32in_lds ? nullptr : q8_ptr, false, skip_preq, p.ldc)) {
            if (slot) slot->kind = 0u;
            return Status::unimplemented(std::string("hip op_gemm unsupported b_dtype: ") + dtype_name(p.b_dtype));
        }
        if (slot && !is_f32in_lds && (preq_kind == 1u || preq_kind == 3u) && c_ptr != a_ptr) {
            if (!skip_preq) preq_commit(slot, a_ptr, p.M, p.K, preq_kind);
        }
        preq_invalidate(c_ptr);
        return check_launch();
    }

    Status op_embedding(Stream&, const Buffer& table, const Buffer& token_ids,
                        Buffer& out, const EmbeddingParams& p) override {
        if (p.tokens == 0 || p.hidden_dim == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        preq_invalidate(out.native_handle());
        if (!si::gpu::launch_ggml_embedding(p.weight_dtype, stream_->handle(),
                                            static_cast<const uint8_t*>(table.native_handle()),
                                            static_cast<const int32_t*>(token_ids.native_handle()),
                                            static_cast<float*>(out.native_handle()),
                                            p.tokens, p.hidden_dim, p.vocab_size, p.scale)) {
            return Status::unimplemented(std::string("hip op_embedding unsupported dtype: ") + dtype_name(p.weight_dtype));
        }
        return check_launch();
    }

    Status op_qk_norm_rope(Stream&, Buffer& q, Buffer& k,
                           const Buffer* q_norm_w, const Buffer* k_norm_w,
                           const QkNormRopeParams& p) override {
        if (p.tokens == 0 || p.head_dim == 0 || (p.n_q_heads + p.n_kv_heads) == 0) return Status::ok();
        preq_invalidate(q.native_handle()); preq_invalidate(k.native_handle());
        (void)hipSetDevice(dev_id_);
        const uint32_t flags = (p.neox_style ? 1u : 0u) | (p.add_one ? 2u : 0u) |
                               (q_norm_w ? 4u : 0u) | (k_norm_w ? 8u : 0u) |
                               (p.weightless_qk_norm ? 16u : 0u) | (p.skip_rope ? 32u : 0u) |
                               (p.rope_proportional ? 128u : 0u);
        hipLaunchKernelGGL(si::gpu::k_qk_norm_rope,
                           dim3(p.tokens, p.n_q_heads + p.n_kv_heads), dim3(64u),
                           0, stream_->handle(),
                           static_cast<float*>(q.native_handle()),
                           static_cast<float*>(k.native_handle()),
                           q_norm_w ? static_cast<const float*>(q_norm_w->native_handle()) : nullptr,
                           k_norm_w ? static_cast<const float*>(k_norm_w->native_handle()) : nullptr,
                           p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset, p.theta, p.eps, flags,
                           p.rope_dim, capturing_graph_ ? (d_pos_host_ ? d_pos_host_ : d_pos_) : nullptr);
        return check_launch();
    }

    Status op_qk_norm_rope_kv_store(Stream&, Buffer& q,
                                    const Buffer& k_src, const Buffer& v_src,
                                    const Buffer* q_norm_w, const Buffer* k_norm_w,
                                    Buffer& k_dst, Buffer& v_dst,
                                    const QkNormRopeParams& p, KVDType kv_dtype) override {
        const uint32_t kv_dt = static_cast<uint32_t>(kv_dtype);
        if (kv_dt == 3u || kv_dt == 4u || p.head_dim > 512u) {
            return Status::unimplemented("hip op_qk_norm_rope_kv_store: unsupported kv_dtype/head_dim");
        }
        if (p.tokens == 0u || p.head_dim == 0u || (p.n_q_heads + p.n_kv_heads) == 0u) return Status::ok();
        preq_invalidate(q.native_handle());
        preq_invalidate(k_dst.native_handle());
        preq_invalidate(v_dst.native_handle());
        (void)hipSetDevice(dev_id_);
        const uint32_t flags = (p.neox_style ? 1u : 0u) | (p.add_one ? 2u : 0u) |
                               (q_norm_w ? 4u : 0u) | (k_norm_w ? 8u : 0u) |
                               (p.weightless_qk_norm ? 16u : 0u) | (p.skip_rope ? 32u : 0u) |
                               (p.v_norm ? 64u : 0u) | (p.rope_proportional ? 128u : 0u);
        hipLaunchKernelGGL(si::gpu::k_qk_norm_rope_kv_store,
                           dim3(p.tokens, p.n_q_heads + 2u * p.n_kv_heads), dim3(64u),
                           0, stream_->handle(),
                           static_cast<float*>(q.native_handle()),
                           static_cast<const float*>(k_src.native_handle()),
                           static_cast<const float*>(v_src.native_handle()),
                           q_norm_w ? static_cast<const float*>(q_norm_w->native_handle()) : nullptr,
                           k_norm_w ? static_cast<const float*>(k_norm_w->native_handle()) : nullptr,
                           static_cast<uint32_t*>(k_dst.native_handle()),
                           static_cast<uint32_t*>(v_dst.native_handle()),
                           p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim,
                           p.pos_offset, p.theta, p.eps, flags, p.rope_dim, kv_dt,
                           capturing_graph_ ? (d_pos_host_ ? d_pos_host_ : d_pos_) : nullptr);
        return check_launch();
    }

    Status op_kv_store(Stream&, const Buffer& k_src, const Buffer& v_src,
                       Buffer& k_dst, Buffer& v_dst, const KvStoreParams& p) override {
        if (p.seq_q == 0 || p.n_kv_heads == 0 || p.head_dim == 0) return Status::ok();
        preq_invalidate(k_dst.native_handle()); preq_invalidate(v_dst.native_handle());
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(si::gpu::k_kv_store,
                           dim3(p.seq_q * p.n_kv_heads, 2u), dim3(64u), 0, stream_->handle(),
                           static_cast<const float*>(k_src.native_handle()),
                           static_cast<const float*>(v_src.native_handle()),
                           static_cast<uint32_t*>(k_dst.native_handle()),
                           static_cast<uint32_t*>(v_dst.native_handle()),
                           p.seq_q, p.n_kv_heads, p.head_dim, p.dst_pos_offset, static_cast<uint32_t>(p.kv_dtype),
                           capturing_graph_ ? (d_pos_host_ ? d_pos_host_ : d_pos_) : nullptr);
        return check_launch();
    }

    Status op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                        Buffer& out, const AttentionParams& p) override {
        if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
            return Status::ok();
        }
        preq_invalidate(out.native_handle());
        const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
        const uint32_t kv_dt = static_cast<uint32_t>(p.kv_dtype);
        (void)hipSetDevice(dev_id_);

        if (p.seq_q <= 8u) {
            const std::size_t max_po_bytes = static_cast<std::size_t>(p.seq_q) * p.n_heads * 16u * p.head_dim * sizeof(float);
            const std::size_t max_ml_bytes = static_cast<std::size_t>(p.seq_q) * p.n_heads * 16u * 2u * sizeof(float);
            if (!splitk_po_ || splitk_po_->size_bytes() < max_po_bytes) {
                auto bo = allocate(max_po_bytes, MemDomain::DeviceLocal);
                if (!bo) return bo.status();
                splitk_po_ = std::move(*bo);
            }
            if (!splitk_ml_ || splitk_ml_->size_bytes() < max_ml_bytes) {
                auto bm = allocate(max_ml_bytes, MemDomain::DeviceLocal);
                if (!bm) return bm.status();
                splitk_ml_ = std::move(*bm);
            }

            const uint32_t max_kv = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
            const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window)
                                        ? (max_kv - p.sliding_window) : 0u;
            const uint32_t span_max = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + p.seq_q) : p.seq_kv;
            const uint32_t span = (span_max > min_kv) ? (span_max - min_kv) : 0u;
            if (capturing_graph_ || span >= 1u) {
                const uint32_t gqa = (p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads) == 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
                const bool can_gqa = (gqa >= 2u && gqa <= 16u && p.causal &&
                                      (kv_dt == 0u || kv_dt == 1u || kv_dt == 2u || kv_dt == 5u) &&
                                      (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u));
                const uint32_t max_sp = can_gqa ? 8u : 16u;
                const uint32_t num_splits = capturing_graph_
                    ? max_sp
                    : std::max<uint32_t>(1u, std::min<uint32_t>(max_sp, (span + 31u) / 32u));
                if (can_gqa) {
                    const std::size_t done_need = std::max<std::size_t>(1024u, static_cast<std::size_t>(p.seq_q) * p.n_kv_heads) * sizeof(uint32_t);
                    if (!splitk_done_ || splitk_done_->size_bytes() < done_need) {
                        auto bd = allocate(done_need, MemDomain::DeviceLocal);
                        if (!bd) return bd.status();
                        (void)hipMemset((*bd)->native_handle(), 0, done_need);
                        splitk_done_ = std::move(*bd);
                    }
                    uint16_t* out_f16_ptr = nullptr;
                    RadGgmlQ8_1* out_q8_ptr = nullptr;
                    PreqSlot* out_slot = nullptr;
                    if (p.emit_f16_preq && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma &&
                        p.seq_q >= 1u && p.seq_q <= 6u && ((p.n_heads * p.head_dim) & 31u) == 0u) {
                        const std::size_t need_b = static_cast<std::size_t>(p.seq_q) * p.n_heads * p.head_dim * sizeof(uint16_t);
                        out_slot = preq_alloc(out.native_handle(), need_b);
                        if (out_slot) out_f16_ptr = static_cast<uint16_t*>(out_slot->buf->native_handle());
                    } else if (p.emit_q8_preq && p.seq_q >= 1u && p.seq_q <= 6u && (p.head_dim & 31u) == 0u) {
                        const std::size_t need_b = static_cast<std::size_t>(p.seq_q) * ((p.n_heads * p.head_dim) >> 5u) * sizeof(RadGgmlQ8_1);
                        out_slot = preq_alloc(out.native_handle(), need_b);
                        if (out_slot) out_q8_ptr = static_cast<RadGgmlQ8_1*>(out_slot->buf->native_handle());
                    }
                    const float* gate_ptr = p.out_gate ? static_cast<const float*>(p.out_gate->native_handle()) : nullptr;
                    auto launch_gqa_gt = [&]<uint32_t HD_V, uint32_t DT_V, bool GT8>() {
                        if (out_q8_ptr) {
                            si::gpu::k_attention_splitk_gqa<HD_V, DT_V, true, GT8>
                                <<<dim3(p.n_kv_heads, num_splits, p.seq_q), dim3(256u), 0, stream_->handle()>>>(
                                    static_cast<const float*>(q.native_handle()),
                                    static_cast<const uint32_t*>(k.native_handle()),
                                    static_cast<const uint32_t*>(v.native_handle()),
                                    static_cast<float*>(splitk_po_->native_handle()),
                                    static_cast<float*>(splitk_ml_->native_handle()),
                                    min_kv, max_kv, p.n_heads, p.n_kv_heads, num_splits,
                                    scale, p.logit_softcap, p.sliding_window,
                                    capturing_graph_ ? (d_pos_host_ ? d_pos_host_ : d_pos_) : nullptr,
                                    static_cast<float*>(out.native_handle()),
                                    static_cast<uint32_t*>(splitk_done_->native_handle()),
                                    gate_ptr, out_f16_ptr, out_q8_ptr);
                        } else {
                            si::gpu::k_attention_splitk_gqa<HD_V, DT_V, false, GT8>
                                <<<dim3(p.n_kv_heads, num_splits, p.seq_q), dim3(256u), 0, stream_->handle()>>>(
                                    static_cast<const float*>(q.native_handle()),
                                    static_cast<const uint32_t*>(k.native_handle()),
                                    static_cast<const uint32_t*>(v.native_handle()),
                                    static_cast<float*>(splitk_po_->native_handle()),
                                    static_cast<float*>(splitk_ml_->native_handle()),
                                    min_kv, max_kv, p.n_heads, p.n_kv_heads, num_splits,
                                    scale, p.logit_softcap, p.sliding_window,
                                    capturing_graph_ ? (d_pos_host_ ? d_pos_host_ : d_pos_) : nullptr,
                                    static_cast<float*>(out.native_handle()),
                                    static_cast<uint32_t*>(splitk_done_->native_handle()),
                                    gate_ptr, out_f16_ptr, nullptr);
                        }
                    };
                    auto launch_gqa = [&]<uint32_t HD_V, uint32_t DT_V>() {
                        if (gqa > 8u) launch_gqa_gt.template operator()<HD_V, DT_V, true>();
                        else          launch_gqa_gt.template operator()<HD_V, DT_V, false>();
                    };
                    auto disp_dt = [&]<uint32_t HD_V>() {
                        if (kv_dt == 0u) launch_gqa.template operator()<HD_V, 0u>();
                        else if (kv_dt == 1u) launch_gqa.template operator()<HD_V, 1u>();
                        else if (kv_dt == 2u) launch_gqa.template operator()<HD_V, 2u>();
                        else launch_gqa.template operator()<HD_V, 5u>();
                    };
                    if (p.head_dim == 64u) disp_dt.template operator()<64u>();
                    else if (p.head_dim == 128u) disp_dt.template operator()<128u>();
                    else if (p.head_dim == 256u) disp_dt.template operator()<256u>();
                    else disp_dt.template operator()<512u>();
                    if (out_f16_ptr) {
                        preq_commit(out_slot, out.native_handle(), p.seq_q, p.n_heads * p.head_dim, 3u);
                    } else if (out_q8_ptr) {
                        preq_commit(out_slot, out.native_handle(), p.seq_q, p.n_heads * p.head_dim, 1u);
                    }
                    return check_launch();
                } else if (kv_dt == 1u && p.head_dim == 256u) {
                    si::gpu::k_attention_splitk_f16<256u><<<dim3(p.n_heads, num_splits, p.seq_q), dim3(32u), 0, stream_->handle()>>>(
                        static_cast<const float*>(q.native_handle()),
                        static_cast<const uint32_t*>(k.native_handle()),
                        static_cast<const uint32_t*>(v.native_handle()),
                        static_cast<float*>(splitk_po_->native_handle()),
                        static_cast<float*>(splitk_ml_->native_handle()),
                        min_kv, max_kv, p.n_heads, p.n_kv_heads, num_splits,
                        scale, p.logit_softcap, p.sliding_window,
                        capturing_graph_ ? (d_pos_host_ ? d_pos_host_ : d_pos_) : nullptr,
                        p.seq_kv, p.causal ? 1u : 0u,
                        static_cast<float*>(out.native_handle()));
                } else if (kv_dt == 1u && p.head_dim == 128u) {
                    si::gpu::k_attention_splitk_f16<128u><<<dim3(p.n_heads, num_splits, p.seq_q), dim3(32u), 0, stream_->handle()>>>(
                        static_cast<const float*>(q.native_handle()),
                        static_cast<const uint32_t*>(k.native_handle()),
                        static_cast<const uint32_t*>(v.native_handle()),
                        static_cast<float*>(splitk_po_->native_handle()),
                        static_cast<float*>(splitk_ml_->native_handle()),
                        min_kv, max_kv, p.n_heads, p.n_kv_heads, num_splits,
                        scale, p.logit_softcap, p.sliding_window,
                        capturing_graph_ ? (d_pos_host_ ? d_pos_host_ : d_pos_) : nullptr,
                        p.seq_kv, p.causal ? 1u : 0u,
                        static_cast<float*>(out.native_handle()));
                } else {
                    hipLaunchKernelGGL(si::gpu::k_attention_splitk,
                                       dim3(p.n_heads, num_splits, p.seq_q), dim3(64u), 0, stream_->handle(),
                                       static_cast<const float*>(q.native_handle()),
                                       static_cast<const uint32_t*>(k.native_handle()),
                                       static_cast<const uint32_t*>(v.native_handle()),
                                       static_cast<float*>(splitk_po_->native_handle()),
                                       static_cast<float*>(splitk_ml_->native_handle()),
                                       min_kv, max_kv, p.n_heads, p.n_kv_heads, p.head_dim, num_splits,
                                       scale, p.logit_softcap, kv_dt, p.sliding_window,
                                       capturing_graph_ ? (d_pos_host_ ? d_pos_host_ : d_pos_) : nullptr,
                                       p.seq_kv, p.causal ? 1u : 0u,
                                       static_cast<float*>(out.native_handle()));
                }
                Status st = check_launch();
                if (!st) return st;
                hipLaunchKernelGGL(si::gpu::k_attention_reduce,
                                   dim3(p.n_heads, p.seq_q), dim3(64u), 0, stream_->handle(),
                                   static_cast<const float*>(splitk_po_->native_handle()),
                                   static_cast<const float*>(splitk_ml_->native_handle()),
                                   static_cast<float*>(out.native_handle()),
                                   p.n_heads, p.head_dim, num_splits, kv_dt);
                Status rst = check_launch();
                if (!rst) return rst;
                if (p.out_gate) {
                    return op_sigmoid_mul(*stream_, *p.out_gate, out,
                                          {.rows = p.seq_q, .cols = p.n_heads * p.head_dim, .emit_f16_preq = p.emit_f16_preq});
                }
                return Status::ok();
            }
        }

        if (mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma && p.seq_q >= 4u &&
            (kv_dt == 0u || kv_dt == 1u || kv_dt == 2u || kv_dt == 5u) &&
            (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u)) {
            const uint32_t q_tile = (p.head_dim <= 128u) ? 64u : ((p.head_dim == 256u) ? 32u : 16u);
            dim3 grd((p.seq_q + q_tile - 1u) / q_tile, p.n_heads);
            if (p.head_dim == 64u) {
                si::gpu::k_attention_prefill_wmma<64u><<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            } else if (p.head_dim == 128u && kv_dt == 1u) {
                si::gpu::k_attention_prefill_wmma<128u, 1u><<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            } else if (p.head_dim == 128u && kv_dt == 5u) {
                si::gpu::k_attention_prefill_wmma<128u, 5u><<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            } else if (p.head_dim == 128u) {
                si::gpu::k_attention_prefill_wmma<128u><<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            } else if (p.head_dim == 256u && kv_dt == 1u) {
                si::gpu::k_attention_prefill_wmma<256u, 1u><<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            } else if (p.head_dim == 256u && kv_dt == 5u) {
                si::gpu::k_attention_prefill_wmma<256u, 5u><<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            } else if (p.head_dim == 256u) {
                si::gpu::k_attention_prefill_wmma<256u><<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            } else if (kv_dt == 1u) {
                si::gpu::k_attention_prefill_wmma<512u, 1u><<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            } else if (kv_dt == 5u) {
                si::gpu::k_attention_prefill_wmma<512u, 5u><<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            } else {
                si::gpu::k_attention_prefill_wmma<512u><<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(q.native_handle()),
                    static_cast<const uint32_t*>(k.native_handle()),
                    static_cast<const uint32_t*>(v.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads,
                    p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            }
            Status pst = check_launch();
            if (!pst) return pst;
            if (p.out_gate) {
                return op_sigmoid_mul(*stream_, *p.out_gate, out,
                                      {.rows = p.seq_q, .cols = p.n_heads * p.head_dim, .emit_f16_preq = p.emit_f16_preq});
            }
            return Status::ok();
        }

        if (p.seq_q >= 2u && p.head_dim <= 256u) {
            hipLaunchKernelGGL(si::gpu::k_attention_prefill,
                               dim3((p.seq_q + 3u) / 4u, p.n_heads), dim3(32u, 4u),
                               0, stream_->handle(),
                               static_cast<const float*>(q.native_handle()),
                               static_cast<const uint32_t*>(k.native_handle()),
                               static_cast<const uint32_t*>(v.native_handle()),
                               static_cast<float*>(out.native_handle()),
                               p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim,
                               p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
            Status pst = check_launch();
            if (!pst) return pst;
            if (p.out_gate) {
                return op_sigmoid_mul(*stream_, *p.out_gate, out,
                                      {.rows = p.seq_q, .cols = p.n_heads * p.head_dim, .emit_f16_preq = p.emit_f16_preq});
            }
            return Status::ok();
        }

        hipLaunchKernelGGL(si::gpu::k_attention_quant,
                           dim3(p.seq_q * p.n_heads), dim3(64u), 0, stream_->handle(),
                           static_cast<const float*>(q.native_handle()),
                           static_cast<const uint32_t*>(k.native_handle()),
                           static_cast<const uint32_t*>(v.native_handle()),
                           static_cast<float*>(out.native_handle()),
                           p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim,
                           p.pos_offset, scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt);
        Status qst = check_launch();
        if (!qst) return qst;
        if (p.out_gate) {
            return op_sigmoid_mul(*stream_, *p.out_gate, out,
                                  {.rows = p.seq_q, .cols = p.n_heads * p.head_dim, .emit_f16_preq = p.emit_f16_preq});
        }
        return Status::ok();
    }

    Status op_hc_enter(Stream&, const Buffer& x, Buffer& h, const HcParams& p) override {
        const uint32_t total = p.tokens * p.hc_count * p.hidden_dim;
        if (total == 0) return Status::ok();
        preq_invalidate(h.native_handle());
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(si::gpu::k_hc_enter, dim3((total + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()),
                           static_cast<float*>(h.native_handle()),
                           p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }

    Status op_hc_norm(Stream&, const Buffer& h, const Buffer& w, Buffer& n_out, const HcParams& p) override {
        const uint32_t blocks = p.tokens * p.hc_count;
        if (blocks == 0 || p.hidden_dim == 0) return Status::ok();
        preq_invalidate(n_out.native_handle());
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(si::gpu::k_hc_norm, dim3(blocks), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(h.native_handle()),
                           static_cast<const float*>(w.native_handle()),
                           static_cast<float*>(n_out.native_handle()),
                           p.tokens, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
        return check_launch();
    }

    Status op_hc_split_gate(Stream&, const Buffer& lo_inj, Buffer& lo, Buffer* inj, const HcParams& p) override {
        const uint32_t stride = inj ? (p.low_rank + p.hc_count) : p.low_rank;
        const uint32_t total = p.tokens * stride;
        if (total == 0) return Status::ok();
        preq_invalidate(lo.native_handle());
        if (inj) preq_invalidate(inj->native_handle());
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(si::gpu::k_hc_split_gate, dim3((total + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(lo_inj.native_handle()),
                           static_cast<float*>(lo.native_handle()),
                           inj ? static_cast<float*>(inj->native_handle()) : nullptr,
                           p.tokens, p.low_rank, p.hc_count);
        return check_launch();
    }

    Status op_hc_mix(Stream&, const Buffer& n_in, const Buffer& gate, Buffer& x_out, const HcParams& p) override {
        const uint32_t total = p.tokens * p.hidden_dim;
        if (total == 0) return Status::ok();
        preq_invalidate(x_out.native_handle());
        (void)hipSetDevice(dev_id_);
        if ((p.hidden_dim & 3u) == 0u) {
            const uint32_t total4 = total >> 2u;
            hipLaunchKernelGGL(si::gpu::k_hc_mix_f4, dim3((total4 + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                               static_cast<const float*>(n_in.native_handle()),
                               static_cast<const float*>(gate.native_handle()),
                               static_cast<float*>(x_out.native_handle()),
                               p.tokens, p.hidden_dim, p.hc_count);
            return check_launch();
        }
        hipLaunchKernelGGL(si::gpu::k_hc_mix, dim3((total + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(n_in.native_handle()),
                           static_cast<const float*>(gate.native_handle()),
                           static_cast<float*>(x_out.native_handle()),
                           p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }

    Status op_hc_write(Stream&, const Buffer& y, const Buffer& inj, Buffer& h, const HcParams& p) override {
        const uint32_t total = p.tokens * p.hc_count * p.hidden_dim;
        if (total == 0) return Status::ok();
        preq_invalidate(h.native_handle());
        (void)hipSetDevice(dev_id_);
        if ((p.hidden_dim & 3u) == 0u) {
            const uint32_t total4 = total >> 2u;
            hipLaunchKernelGGL(si::gpu::k_hc_write_f4, dim3((total4 + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                               static_cast<const float*>(y.native_handle()),
                               static_cast<const float*>(inj.native_handle()),
                               static_cast<float*>(h.native_handle()),
                               p.tokens, p.hidden_dim, p.hc_count);
            return check_launch();
        }
        hipLaunchKernelGGL(si::gpu::k_hc_write, dim3((total + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(y.native_handle()),
                           static_cast<const float*>(inj.native_handle()),
                           static_cast<float*>(h.native_handle()),
                           p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }

    Status op_hc_static_read(Stream&, const Buffer& h_streams,
                             const Buffer& w_read, const Buffer& norm_w,
                             Buffer& x_out, const HcParams& p) override {
        if (p.tokens == 0 || p.hidden_dim == 0 || p.hc_count == 0 || p.hc_count > 8u) {
            return Status::unimplemented("hip op_hc_static_read unsupported shape");
        }
        (void)hipSetDevice(dev_id_);
        const uint32_t hcr_blk = (p.hidden_dim >= 1024u && (p.hidden_dim & 3u) == 0u) ? 1024u : 256u;
        if (p.hc_count == 3u && (p.hidden_dim & 31u) == 0u && (p.hidden_dim >> 2u) <= hcr_blk) {
            RadGgmlQ8_1* q8_ptr = nullptr;
            PreqSlot* s = nullptr;
            if (p.tokens < 16u) {
                const std::size_t q8_b = static_cast<std::size_t>(p.tokens) * (p.hidden_dim >> 5u) * sizeof(RadGgmlQ8_1);
                s = preq_alloc(x_out.native_handle(), q8_b);
                if (s) q8_ptr = static_cast<RadGgmlQ8_1*>(s->buf->native_handle());
            }
            hipLaunchKernelGGL(si::gpu::k_hc_static_read_hc3_q8, dim3(p.tokens), dim3(hcr_blk), 0, stream_->handle(),
                               static_cast<const float*>(h_streams.native_handle()),
                               static_cast<const float*>(w_read.native_handle()),
                               static_cast<const float*>(norm_w.native_handle()),
                               static_cast<float*>(x_out.native_handle()),
                               q8_ptr, p.tokens, p.hidden_dim, p.eps);
            if (q8_ptr) {
                preq_commit(s, x_out.native_handle(), p.tokens, p.hidden_dim, 1u);
            } else {
                preq_invalidate(x_out.native_handle());
            }
            return check_launch();
        }
        preq_invalidate(x_out.native_handle());
        hipLaunchKernelGGL(si::gpu::k_hc_static_read, dim3(p.tokens), dim3(hcr_blk), 0, stream_->handle(),
                           static_cast<const float*>(h_streams.native_handle()),
                           static_cast<const float*>(w_read.native_handle()),
                           static_cast<const float*>(norm_w.native_handle()),
                           static_cast<float*>(x_out.native_handle()),
                           p.tokens, p.hidden_dim, p.hc_count, p.eps);
        return check_launch();
    }

    Status op_hc_static_write(Stream&, Buffer& h_streams,
                              const Buffer& mix_w, const Buffer& w_write,
                              const Buffer& y, const HcParams& p) override {
        const uint32_t total = p.tokens * p.hidden_dim;
        if (total == 0 || p.hc_count == 0 || p.hc_count > 8u) return Status::ok();
        preq_invalidate(h_streams.native_handle());
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(si::gpu::k_hc_static_write, dim3((total + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<float*>(h_streams.native_handle()),
                           static_cast<const float*>(mix_w.native_handle()),
                           static_cast<const float*>(w_write.native_handle()),
                           static_cast<const float*>(y.native_handle()),
                           p.tokens, p.hidden_dim, p.hc_count);
        return check_launch();
    }

    Status op_relu_clamp_sqr(Stream&, const Buffer& x, Buffer& y, uint32_t count, float cap) override {
        if (count == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        if ((count & 31u) == 0u && count <= 16u * 8192u) {
            const std::size_t q8_b = static_cast<std::size_t>(count >> 5u) * sizeof(RadGgmlQ8_1);
            PreqSlot* s = preq_alloc(y.native_handle(), q8_b);
            if (s) {
                auto* q8_ptr = static_cast<RadGgmlQ8_1*>(s->buf->native_handle());
                const uint32_t c4 = count >> 2u;
                hipLaunchKernelGGL(si::gpu::k_relu_clamp_sqr_q8, dim3((c4 + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                                   static_cast<const float*>(x.native_handle()),
                                   static_cast<float*>(y.native_handle()),
                                   q8_ptr, count, cap);
                preq_commit(s, y.native_handle(), 0u, count, 1u);
                return check_launch();
            }
        }
        preq_invalidate(y.native_handle());
        hipLaunchKernelGGL(si::gpu::k_relu_clamp_sqr, dim3((count + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()),
                           static_cast<float*>(y.native_handle()),
                           count, cap);
        return check_launch();
    }

    Status op_hc_read_fused(Stream&, Buffer& h,
                            const Buffer* prev_y, const Buffer* prev_inj,
                            const Buffer& w_norm, const Buffer& w_down_inj, const Buffer& w_up,
                            Buffer& x_out, Buffer& inj_out, const HcParams& p) override {
        if (p.tokens == 0u || p.hc_count == 0u || p.hidden_dim == 0u || p.low_rank == 0u) {
            return Status::unimplemented("hip op_hc_read_fused invalid shape");
        }
        // Prefill fused HC path (M > 8): single-pass k_hc_write_norm_f16 -> pre-cached a16 down_inj -> split -> fused up+mix!
        if (p.tokens > 8u && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma && (p.hidden_dim & 3u) == 0u) {
            const uint32_t hn = p.hc_count * p.hidden_dim;
            const uint32_t out_cols = p.low_rank + p.hc_count;
            const std::size_t n_bytes   = static_cast<std::size_t>(p.tokens) * hn * sizeof(float);
            const std::size_t li_bytes  = static_cast<std::size_t>(p.tokens) * out_cols * sizeof(float);
            const std::size_t lo_bytes  = static_cast<std::size_t>(p.tokens) * p.low_rank * sizeof(float);
            const std::size_t a16_bytes = static_cast<std::size_t>(p.tokens) * hn * sizeof(uint16_t);
            const int dn_rty = si::gpu::dtype_to_rad_ggml(p.down_inj_dtype);
            const bool dn_uses_a16 =
                (dn_rty == RAD_GG_Q8_0 && (hn & 31u) == 0u) ||
                ((dn_rty == RAD_GG_Q4_K || dn_rty == RAD_GG_Q5_K || dn_rty == RAD_GG_Q6_K) && (hn & 255u) == 0u) ||
                (p.down_inj_dtype == DType::NVFP4 && (hn & 63u) == 0u);
            const bool up_fused_dtype = (p.up_dtype == DType::Q6_K || p.up_dtype == DType::Q5_K ||
                                         p.up_dtype == DType::Q4_K || p.up_dtype == DType::Q8_0);
            const bool want_fused_up_mix = dn_uses_a16 && up_fused_dtype &&
                                           p.hc_count == 4u && p.low_rank == 256u && ((p.hidden_dim & 31u) == 0u);
            const std::size_t need_n_bytes = want_fused_up_mix ? 4096u : n_bytes;
            if (!hc_n_ || hc_n_->size_bytes() < need_n_bytes) {
                auto b = allocate(need_n_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                hc_n_ = std::move(*b);
            }
            if (!hc_lo_inj_ || hc_lo_inj_->size_bytes() < li_bytes) {
                auto b = allocate(li_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                hc_lo_inj_ = std::move(*b);
            }
            if (!hc_lo_ || hc_lo_->size_bytes() < lo_bytes) {
                auto b = allocate(lo_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                hc_lo_ = std::move(*b);
            }
            (void)hipSetDevice(dev_id_);
            preq_invalidate(h.native_handle());
            preq_invalidate(hc_n_->native_handle());
            preq_invalidate(x_out.native_handle());
            preq_invalidate(inj_out.native_handle());
            PreqSlot* a16_slot = dn_uses_a16 ? preq_alloc(hc_n_->native_handle(), a16_bytes) : nullptr;
            uint32_t* a16_u32  = a16_slot ? static_cast<uint32_t*>(a16_slot->buf->native_handle()) : nullptr;
            const bool do_fused_up_mix = want_fused_up_mix && (a16_u32 != nullptr);
            if (!do_fused_up_mix) {
                if (!hc_n_ || hc_n_->size_bytes() < n_bytes) {
                    auto b = allocate(n_bytes, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    hc_n_ = std::move(*b);
                }
                if (!hc_gate_ || hc_gate_->size_bytes() < n_bytes) {
                    auto b = allocate(n_bytes, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    hc_gate_ = std::move(*b);
                }
            }
            hipLaunchKernelGGL(si::gpu::k_hc_write_norm_f16, dim3(p.hc_count, p.tokens), dim3(256u), 0, stream_->handle(),
                               static_cast<float*>(h.native_handle()),
                               prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
                               prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
                               static_cast<const float*>(w_norm.native_handle()),
                               do_fused_up_mix ? nullptr : static_cast<float*>(hc_n_->native_handle()),
                               a16_u32, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
            Status st = check_launch();
            if (!st) return st;
            if (a16_slot) preq_commit(a16_slot, hc_n_->native_handle(), p.tokens, hn, 3u);

            if (!(st = op_gemm(*stream_, *hc_n_, w_down_inj, *hc_lo_inj_,
                               {.M = p.tokens, .N = out_cols, .K = hn, .trans_b = true,
                                .b_dtype = p.down_inj_dtype, .reuse_a_preq = true}))) return st;
            if (!(st = op_hc_split_gate(*stream_, *hc_lo_inj_, *hc_lo_, &inj_out, p))) return st;
            if (do_fused_up_mix) {
                const std::size_t xf16_bytes = static_cast<std::size_t>(p.tokens) * p.hidden_dim * sizeof(uint16_t);
                PreqSlot* xs = preq_alloc(x_out.native_handle(), xf16_bytes);
                __fp16* x_f16 = (xs && xs != a16_slot) ? static_cast<__fp16*>(xs->buf->native_handle()) : nullptr;
                dim3 um_grd(p.hidden_dim >> 5u, (p.tokens + 63u) >> 6u);
                auto launch_um = [&]<int RAD_TY>() {
                    si::gpu::k_hc_up_mix_prefill_rdna3<RAD_TY><<<um_grd, dim3(128u), 0, stream_->handle()>>>(
                        static_cast<const float*>(hc_lo_->native_handle()),
                        static_cast<const uint32_t*>(w_up.native_handle()),
                        reinterpret_cast<const __fp16*>(a16_u32),
                        static_cast<float*>(x_out.native_handle()), x_f16,
                        p.tokens, p.hidden_dim);
                };
                if (p.up_dtype == DType::Q6_K)      launch_um.template operator()<RAD_GG_Q6_K>();
                else if (p.up_dtype == DType::Q5_K) launch_um.template operator()<RAD_GG_Q5_K>();
                else if (p.up_dtype == DType::Q4_K) launch_um.template operator()<RAD_GG_Q4_K>();
                else                                launch_um.template operator()<RAD_GG_Q8_0>();
                if (x_f16) preq_commit(xs, x_out.native_handle(), p.tokens, p.hidden_dim, 3u);
                else preq_invalidate(x_out.native_handle());
                return check_launch();
            }
            if (!(st = op_gemm(*stream_, *hc_lo_, w_up, *hc_gate_,
                               {.M = p.tokens, .N = hn, .K = p.low_rank, .trans_b = true,
                                .b_dtype = p.up_dtype}))) return st;
            return op_hc_mix(*stream_, *hc_n_, *hc_gate_, x_out, p);
        }
        const bool up_is_ggml_k = (p.up_dtype == DType::Q6_K || p.up_dtype == DType::Q5_K || p.up_dtype == DType::Q4_K);
        if (p.tokens > 8u ||
            p.down_inj_dtype != DType::Q8_0 || (p.up_dtype != DType::Q8_0 && !up_is_ggml_k) ||
            p.low_rank > 512u || (p.low_rank & 31u) != 0u ||
            (p.hidden_dim & 31u) != 0u ||
            ((p.tokens > 1u || up_is_ggml_k) && !(p.hc_count == 4u && p.low_rank == 256u))) {
            return Status::unimplemented("hip op_hc_read_fused unsupported shape/dtype");
        }
        (void)hipSetDevice(dev_id_);
        const uint32_t hn = p.hc_count * p.hidden_dim;
        const std::size_t n_bytes = static_cast<std::size_t>(p.tokens) * hn * sizeof(float);
        const std::size_t q8_bytes = static_cast<std::size_t>(p.tokens) * (hn >> 5u) * sizeof(RadGgmlQ8_1);
        const std::size_t lo_bytes = static_cast<std::size_t>(p.tokens) * p.low_rank * sizeof(float);
        if (!hc_n_ || hc_n_->size_bytes() < n_bytes) {
            auto b = allocate(n_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            hc_n_ = std::move(*b);
        }
        if (!hc_q8_act_ || hc_q8_act_->size_bytes() < q8_bytes) {
            auto b = allocate(q8_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            hc_q8_act_ = std::move(*b);
        }
        if (!hc_lo_ || hc_lo_->size_bytes() < lo_bytes) {
            auto b = allocate(lo_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            hc_lo_ = std::move(*b);
        }

        preq_invalidate(h.native_handle());
        preq_invalidate(x_out.native_handle());
        preq_invalidate(inj_out.native_handle());
        auto* n_ptr  = static_cast<float*>(hc_n_->native_handle());
        auto* n_q8   = static_cast<RadGgmlQ8_1*>(hc_q8_act_->native_handle());
        auto* lo_ptr = static_cast<float*>(hc_lo_->native_handle());

        const bool skip_hc_norm = (!prev_y && !prev_inj &&
                                   hc_norm_ready_h_ == h.native_handle() &&
                                   hc_norm_ready_wn_ == w_norm.native_handle() &&
                                   hc_norm_ready_tokens_ == p.tokens);
        hc_norm_ready_h_ = nullptr;
        hc_norm_ready_wn_ = nullptr;
        hc_norm_ready_tokens_ = 0u;
        Status st = Status::ok();
        if (!skip_hc_norm) {
            const uint32_t hc_blk = (p.hidden_dim >= 1024u) ? 1024u : 256u;
            hipLaunchKernelGGL(si::gpu::k_hc_write_norm_q8_1_m1, dim3(p.hc_count, p.tokens), dim3(hc_blk), 0, stream_->handle(),
                               static_cast<float*>(h.native_handle()),
                               prev_y ? static_cast<const float*>(prev_y->native_handle()) : nullptr,
                               prev_inj ? static_cast<const float*>(prev_inj->native_handle()) : nullptr,
                               static_cast<const float*>(w_norm.native_handle()),
                               n_ptr, n_q8, p.hidden_dim, p.hc_count, p.eps, p.add_one ? 1u : 0u);
            st = check_launch();
            if (!st) return st;
        }

        const uint32_t out_cols = p.low_rank + p.hc_count;
        const std::size_t down_rb = dtype_nbytes(DType::Q8_0, hn);
        if (p.tokens == 1u) {
            if (hn >= 4096u) {
                hipLaunchKernelGGL(si::gpu::k_hc_down_inj_split_q8_0_m1_256, dim3(out_cols), dim3(256u), 0, stream_->handle(),
                                   n_q8, static_cast<const uint8_t*>(w_down_inj.native_handle()),
                                   lo_ptr, static_cast<float*>(inj_out.native_handle()),
                                   p.low_rank, p.hc_count, hn, down_rb);
            } else {
                hipLaunchKernelGGL(si::gpu::k_hc_down_inj_split_q8_0_m1, dim3(out_cols), dim3(128u), 0, stream_->handle(),
                                   n_q8, static_cast<const uint8_t*>(w_down_inj.native_handle()),
                                   lo_ptr, static_cast<float*>(inj_out.native_handle()),
                                   p.low_rank, p.hc_count, hn, down_rb);
            }
        } else if (p.tokens >= 2u && p.tokens <= 6u) {
            auto launch_hcdn = [&]<uint32_t MF>() {
                si::gpu::k_hc_down_inj_split_q8_0_msmall_fast<MF><<<dim3(out_cols), dim3(256u), 0, stream_->handle()>>>(
                    n_q8, static_cast<const uint8_t*>(w_down_inj.native_handle()),
                    lo_ptr, static_cast<float*>(inj_out.native_handle()),
                    p.low_rank, p.hc_count, hn, down_rb);
            };
            if (p.tokens == 2u) launch_hcdn.template operator()<2u>();
            else if (p.tokens == 3u) launch_hcdn.template operator()<3u>();
            else if (p.tokens == 4u) launch_hcdn.template operator()<4u>();
            else if (p.tokens == 5u) launch_hcdn.template operator()<5u>();
            else launch_hcdn.template operator()<6u>();
        } else {
            hipLaunchKernelGGL(si::gpu::k_hc_down_inj_split_q8_0_msmall, dim3(out_cols), dim3(128u), 0, stream_->handle(),
                               n_q8, static_cast<const uint8_t*>(w_down_inj.native_handle()),
                               lo_ptr, static_cast<float*>(inj_out.native_handle()),
                               p.tokens, p.low_rank, p.hc_count, hn, down_rb);
        }
        st = check_launch();
        if (!st) return st;

        if (p.hc_count == 4u && p.low_rank == 256u) {
            if (up_is_ggml_k) {
                const std::size_t up_rb = dtype_nbytes(p.up_dtype, p.low_rank);
                const std::size_t x_q8_b = static_cast<std::size_t>(p.tokens) * (p.hidden_dim >> 5u) * sizeof(RadGgmlQ8_1);
                PreqSlot* xs = preq_alloc(x_out.native_handle(), x_q8_b);
                RadGgmlQ8_1* x_q8_out = xs ? static_cast<RadGgmlQ8_1*>(xs->buf->native_handle()) : nullptr;
                auto launch_up = [&]<int T>() {
                    si::gpu::k_hc_up_mix_ggml_hc4_lr256<T><<<dim3(p.hidden_dim >> 5u), dim3(256u), 0, stream_->handle()>>>(
                        lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
                        static_cast<float*>(x_out.native_handle()), x_q8_out,
                        p.tokens, p.hidden_dim, up_rb);
                };
                if (p.up_dtype == DType::Q6_K && p.tokens == 1u) {
                    hipLaunchKernelGGL(si::gpu::k_hc_up_mix_q6_k_m1_hc4_lr256,
                                       dim3(p.hidden_dim >> 5u), dim3(256u), 0, stream_->handle(),
                                       lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
                                       static_cast<float*>(x_out.native_handle()), x_q8_out,
                                       p.hidden_dim, up_rb);
                } else if (p.up_dtype == DType::Q6_K) launch_up.template operator()<RAD_GG_Q6_K>();
                else if (p.up_dtype == DType::Q5_K) launch_up.template operator()<RAD_GG_Q5_K>();
                else                                launch_up.template operator()<RAD_GG_Q4_K>();
                if (x_q8_out) preq_commit(xs, x_out.native_handle(), p.tokens, p.hidden_dim, 1u);
                else preq_invalidate(x_out.native_handle());
            } else if (p.tokens >= 2u && p.tokens <= 6u && (p.hidden_dim & 31u) == 0u) {
                const std::size_t x_q8_b = static_cast<std::size_t>(p.tokens) * (p.hidden_dim >> 5u) * sizeof(RadGgmlQ8_1);
                PreqSlot* xs = preq_alloc(x_out.native_handle(), x_q8_b);
                RadGgmlQ8_1* x_q8_out = xs ? static_cast<RadGgmlQ8_1*>(xs->buf->native_handle()) : nullptr;
                hipLaunchKernelGGL(si::gpu::k_hc_up_mix_q8_0_msmall_hc4_lr256_fast,
                                   dim3((p.tokens + 1u) >> 1u, p.hidden_dim >> 5u), dim3(256u), 0, stream_->handle(),
                                   lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
                                   static_cast<float*>(x_out.native_handle()), x_q8_out, p.tokens, p.hidden_dim);
                if (x_q8_out) preq_commit(xs, x_out.native_handle(), p.tokens, p.hidden_dim, 1u);
                else preq_invalidate(x_out.native_handle());
            } else if (p.tokens >= 7u && p.tokens <= 8u) {
                hipLaunchKernelGGL(si::gpu::k_hc_up_mix_q8_0_msmall_hc4_lr256,
                                   dim3((p.hidden_dim + 7u) / 8u), dim3(256u), 0, stream_->handle(),
                                   lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
                                   static_cast<float*>(x_out.native_handle()), p.tokens, p.hidden_dim);
            } else {
                hipLaunchKernelGGL(si::gpu::k_hc_up_mix_q8_0_m1_hc4_lr256,
                                   dim3((p.hidden_dim + 7u) / 8u, p.tokens), dim3(256u), 0, stream_->handle(),
                                   lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
                                   static_cast<float*>(x_out.native_handle()), p.hidden_dim);
            }
            return check_launch();
        }
        const std::size_t up_rb = dtype_nbytes(DType::Q8_0, p.low_rank);
        hipLaunchKernelGGL(si::gpu::k_hc_up_mix_q8_0_m1,
                           dim3((p.hidden_dim + 3u) / 4u), dim3(128u), 0, stream_->handle(),
                           lo_ptr, n_ptr, static_cast<const uint8_t*>(w_up.native_handle()),
                           static_cast<float*>(x_out.native_handle()),
                           p.hidden_dim, p.hc_count, p.low_rank, up_rb);
        return check_launch();
    }

    Status op_q_gate_split(Stream&, const Buffer& qg, Buffer& q, Buffer& gate, const QGateSplitParams& p) override {
        const uint32_t total = p.tokens * p.n_heads * p.head_dim;
        if (total == 0) return Status::ok();
        preq_invalidate(q.native_handle());
        preq_invalidate(gate.native_handle());
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(si::gpu::k_q_gate_split, dim3((total + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(qg.native_handle()),
                           static_cast<float*>(q.native_handle()),
                           static_cast<float*>(gate.native_handle()),
                           p.tokens, p.n_heads, p.head_dim);
        return check_launch();
    }

    Status op_sigmoid_mul(Stream&, const Buffer& gate, Buffer& y, const SigmoidMulParams& p) override {
        const uint32_t total = p.rows * p.cols;
        if (total == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        if (p.emit_f16_preq && !p.scalar_gate && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma &&
            p.rows >= 1u && p.rows <= 6u && (p.cols & 31u) == 0u) {
            const std::size_t need_b = static_cast<std::size_t>(total) * sizeof(uint16_t);
            PreqSlot* s = preq_alloc(y.native_handle(), need_b);
            if (s) {
                hipLaunchKernelGGL(si::gpu::k_sigmoid_mul_f16, dim3((total + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                                   static_cast<const float*>(gate.native_handle()),
                                   static_cast<float*>(y.native_handle()),
                                   static_cast<__fp16*>(s->buf->native_handle()), total);
                preq_commit(s, y.native_handle(), p.rows, p.cols, 3u);
                return check_launch();
            }
        }
        preq_invalidate(y.native_handle());
        hipLaunchKernelGGL(si::gpu::k_sigmoid_mul, dim3((total + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(gate.native_handle()),
                           static_cast<float*>(y.native_handle()),
                           p.rows, p.cols, p.scalar_gate ? 1u : 0u);
        return check_launch();
    }

    Status op_postnorm_add_prenorm(Stream&,
                                   const Buffer& x, const Buffer& h_in,
                                   const Buffer& w_post, const Buffer& w_pre,
                                   Buffer& h_out, Buffer& y_out,
                                   uint32_t rows, uint32_t cols,
                                   float post_eps, float pre_eps, bool add_one,
                                   bool emit_f16_preq) override {
        if (rows == 0 || cols == 0) return Status::ok();
        (void)hipSetDevice(dev_id_);
        uint2* f16_ptr = nullptr;
        PreqSlot* s = nullptr;
        if (emit_f16_preq && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma &&
            rows >= 1u && rows <= 6u && (cols & 31u) == 0u) {
            const std::size_t need_b = static_cast<std::size_t>(rows) * cols * sizeof(uint16_t);
            s = preq_alloc(y_out.native_handle(), need_b);
            if (s) f16_ptr = static_cast<uint2*>(s->buf->native_handle());
        }
        hipLaunchKernelGGL(k_postnorm_add_prenorm, dim3(rows), dim3(512u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()),
                           static_cast<const float*>(h_in.native_handle()),
                           static_cast<const float*>(w_post.native_handle()),
                           static_cast<const float*>(w_pre.native_handle()),
                           static_cast<float*>(h_out.native_handle()),
                           static_cast<float*>(y_out.native_handle()),
                           f16_ptr, rows, cols, post_eps, pre_eps, add_one ? 1u : 0u);
        preq_invalidate(h_out.native_handle());
        if (f16_ptr) {
            preq_commit(s, y_out.native_handle(), rows, cols, 3u);
        } else {
            preq_invalidate(y_out.native_handle());
        }
        return check_launch();
    }

    Status op_fused_gate_up_silu_scaled(Stream&, const Buffer& x,
                                        const Buffer& w_gate, const Buffer& w_up, Buffer& act,
                                        uint32_t M, uint32_t FF, uint32_t H,
                                        DType dt, float alpha_gate, float alpha_up,
                                        bool gelu, bool reuse_a_preq, bool emit_f16_preq) override {
        if (mma_kind_ != si::gpu::GpuMmaKind::Rdna3Wmma ||
            (dt != DType::MXFP4 && dt != DType::NVFP4_SPLIT && dt != DType::MXFP8) ||
            (gelu && dt != DType::MXFP4) ||
            M < 1u || M > 6u || (H & 31u) != 0u || FF == 0u) {
            return Status::unimplemented("op_fused_gate_up_silu_scaled fallback");
        }
        (void)hipSetDevice(dev_id_);
        const std::size_t in_b = static_cast<std::size_t>(M) * H * sizeof(uint16_t);
        PreqSlot* s_in = reuse_a_preq ? preq_find(x.native_handle(), M, H, 3u) : nullptr;
        const bool skip_preq = (s_in != nullptr);
        if (!s_in) {
            s_in = preq_alloc(x.native_handle(), in_b);
            if (!s_in) return Status::out_of_memory("hip op_fused_gate_up_silu_scaled preq alloc failed");
        }
        uint4* a_f16 = static_cast<uint4*>(s_in->buf->native_handle());
        if (!skip_preq) {
            const uint32_t n_vec8 = (M * H) >> 3u;
            hipLaunchKernelGGL(si::gpu::k_f32_to_f16_vec8, dim3((n_vec8 + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                               static_cast<const float*>(x.native_handle()), a_f16, n_vec8);
            preq_commit(s_in, x.native_handle(), M, H, 3u);
        }
        __fp16* out_f16 = nullptr;
        PreqSlot* s_out = nullptr;
        if (emit_f16_preq && (FF & 31u) == 0u) {
            const std::size_t out_b = static_cast<std::size_t>(M) * FF * sizeof(uint16_t);
            s_out = preq_alloc(act.native_handle(), out_b, x.native_handle());
            if (s_out) out_f16 = static_cast<__fp16*>(s_out->buf->native_handle());
        }
        const auto* wg_p = static_cast<const uint8_t*>(w_gate.native_handle());
        const auto* wu_p = static_cast<const uint8_t*>(w_up.native_handle());
        auto* out_p = static_cast<float*>(act.native_handle());
        auto launch_gu = [&]<uint32_t MF>() {
            if (dt == DType::MXFP4) {
                hipLaunchKernelGGL((si::gpu::k_gemv_mxfp4_gate_up_act_rdna3<MF>),
                                   dim3((FF + 3u) / 4u), dim3(128u), 0, stream_->handle(),
                                   a_f16, wg_p, wu_p, out_p, out_f16, FF, H, alpha_gate, alpha_up, gelu ? 1u : 0u);
            } else if (dt == DType::NVFP4_SPLIT) {
                hipLaunchKernelGGL((si::gpu::k_gemv_mxnv_gate_up_silu_rdna3<MF, true>),
                                   dim3((FF + 7u) / 8u), dim3(256u), 0, stream_->handle(),
                                   a_f16, wg_p, wu_p, out_p, out_f16, FF, H, alpha_gate, alpha_up);
            } else {
                hipLaunchKernelGGL((si::gpu::k_gemv_mxnv_gate_up_silu_rdna3<MF, false>),
                                   dim3((FF + 3u) / 4u), dim3(128u), 0, stream_->handle(),
                                   a_f16, wg_p, wu_p, out_p, out_f16, FF, H, alpha_gate, alpha_up);
            }
        };
        if (M == 1u) launch_gu.template operator()<1u>();
        else if (M == 2u) launch_gu.template operator()<2u>();
        else if (M == 3u) launch_gu.template operator()<3u>();
        else if (M == 4u) launch_gu.template operator()<4u>();
        else if (M == 5u) launch_gu.template operator()<5u>();
        else launch_gu.template operator()<6u>();
        if (out_f16) {
            preq_commit(s_out, act.native_handle(), M, FF, 3u);
        } else {
            preq_invalidate(act.native_handle());
        }
        return check_launch();
    }

    Status op_gemm_multi(Stream&, const Buffer& a,
                         const GemmMultiOut* outs, uint32_t count,
                         uint32_t M, uint32_t K) override {
        static const bool disable_multi = []() { const char* v = std::getenv("SI_NO_GEMM_MULTI"); return v && v[0] == '1'; }();
        if (disable_multi || count == 0u || count > 4u || M == 0u || M > 6u || K == 0u || (K & 31u) != 0u) {
            return Status::unimplemented("hip op_gemm_multi: unsupported shape/count");
        }
        si::gpu::Q8MultiFastDesc desc{};
        desc.count = count;
        uint32_t running_n = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!outs[i].b || !outs[i].c || outs[i].b_dtype != DType::Q8_0 || outs[i].N == 0u) {
                return Status::unimplemented("hip op_gemm_multi: requires Q8_0 outputs");
            }
            running_n += outs[i].N;
            desc.B[i] = static_cast<const uint8_t*>(outs[i].b->native_handle());
            desc.C[i] = static_cast<float*>(outs[i].c->native_handle());
            desc.n_end[i] = running_n;
            desc.c_off[i] = outs[i].c_col_offset;
            desc.c_str[i] = (outs[i].c_row_stride > 0u) ? outs[i].c_row_stride : outs[i].N;
            desc.alpha[i] = outs[i].alpha;
            desc.beta[i]  = outs[i].beta;
        }
        desc.total_n = running_n;
        (void)hipSetDevice(dev_id_);
        const std::size_t q8_need = static_cast<std::size_t>(M) * (K >> 5u) * sizeof(RadGgmlQ8_1);
        PreqSlot* s = preq_find(a.native_handle(), M, K, 1u);
        const bool skip_preq = (s != nullptr);
        if (!s) {
            s = preq_alloc(a.native_handle(), q8_need);
            if (!s) return Status::out_of_memory("hip op_gemm_multi preq alloc failed");
        }
        auto* q8_ptr = static_cast<RadGgmlQ8_1*>(s->buf->native_handle());
        if (!skip_preq) {
            const uint32_t n_blks = M * (K >> 5u);
            hipLaunchKernelGGL(si::gpu::k_quantize_q8_1, dim3((n_blks + 3u) / 4u), dim3(128u), 0, stream_->handle(),
                               static_cast<const float*>(a.native_handle()), q8_ptr, n_blks);
            preq_commit(s, a.native_handle(), M, K, 1u);
        }
        for (uint32_t i = 0u; i < count; ++i) preq_invalidate(outs[i].c->native_handle());
        const std::size_t rb = dtype_nbytes(DType::Q8_0, K);
        const dim3 grd((running_n + 3u) / 4u);
        auto launch_m = [&]<uint32_t MF>() {
            hipLaunchKernelGGL((si::gpu::k_gemv_q8_0_msmall_multi<MF>), grd, dim3(128u), 0, stream_->handle(),
                               q8_ptr, desc, K, rb);
        };
        if (M == 1u) launch_m.template operator()<1u>();
        else if (M == 2u) launch_m.template operator()<2u>();
        else if (M == 3u) launch_m.template operator()<3u>();
        else if (M == 4u) launch_m.template operator()<4u>();
        else if (M == 5u) launch_m.template operator()<5u>();
        else launch_m.template operator()<6u>();
        return check_launch();
    }

    Status op_fused_qkvg(Stream&, const Buffer& x,
                         const Buffer& wq, const Buffer* wg, const Buffer& wk, const Buffer& wv,
                         Buffer& q, Buffer* gate, Buffer& k, Buffer& v,
                         uint32_t M, uint32_t nq, uint32_t ng, uint32_t nk, uint32_t nv, uint32_t K,
                         DType dt, float aq, float ag, float ak, float av, bool reuse_a_preq) override {
        if (mma_kind_ != si::gpu::GpuMmaKind::Rdna3Wmma ||
            (dt != DType::NVFP4_SPLIT && dt != DType::MXFP8) ||
            M < 1u || M > 6u || (K & 31u) != 0u) {
            return Status::unimplemented("op_fused_qkvg fallback");
        }
        (void)hipSetDevice(dev_id_);
        const std::size_t in_b = static_cast<std::size_t>(M) * K * sizeof(uint16_t);
        PreqSlot* s = reuse_a_preq ? preq_find(x.native_handle(), M, K, 3u) : nullptr;
        const bool skip_preq = (s != nullptr);
        if (!s) {
            s = preq_alloc(x.native_handle(), in_b);
            if (!s) return Status::out_of_memory("hip op_fused_qkvg preq alloc failed");
        }
        uint4* a_f16 = static_cast<uint4*>(s->buf->native_handle());
        if (!skip_preq) {
            const uint32_t n_vec8 = (M * K) >> 3u;
            hipLaunchKernelGGL(si::gpu::k_f32_to_f16_vec8, dim3((n_vec8 + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                               static_cast<const float*>(x.native_handle()), a_f16, n_vec8);
            preq_commit(s, x.native_handle(), M, K, 3u);
        }
        const uint32_t n_tot = nq + ng + nk + nv;
        const auto* wq_p = static_cast<const uint8_t*>(wq.native_handle());
        const auto* wg_p = wg ? static_cast<const uint8_t*>(wg->native_handle()) : nullptr;
        const auto* wk_p = static_cast<const uint8_t*>(wk.native_handle());
        const auto* wv_p = static_cast<const uint8_t*>(wv.native_handle());
        auto* q_p = static_cast<float*>(q.native_handle());
        auto* g_p = gate ? static_cast<float*>(gate->native_handle()) : nullptr;
        auto* k_p = static_cast<float*>(k.native_handle());
        auto* v_p = static_cast<float*>(v.native_handle());
        auto launch_qkvg = [&]<uint32_t MF>() {
            if (dt == DType::NVFP4_SPLIT) {
                hipLaunchKernelGGL((si::gpu::k_gemv_mxnv_qkvg_rdna3<MF, true>),
                                   dim3((n_tot + 7u) / 8u), dim3(256u), 0, stream_->handle(),
                                   a_f16, wq_p, wg_p, wk_p, wv_p, q_p, g_p, k_p, v_p,
                                   nq, ng, nk, nv, K, aq, ag, ak, av);
            } else {
                hipLaunchKernelGGL((si::gpu::k_gemv_mxnv_qkvg_rdna3<MF, false>),
                                   dim3((n_tot + 3u) / 4u), dim3(128u), 0, stream_->handle(),
                                   a_f16, wq_p, wg_p, wk_p, wv_p, q_p, g_p, k_p, v_p,
                                   nq, ng, nk, nv, K, aq, ag, ak, av);
            }
        };
        if (M == 1u) launch_qkvg.template operator()<1u>();
        else if (M == 2u) launch_qkvg.template operator()<2u>();
        else if (M == 3u) launch_qkvg.template operator()<3u>();
        else if (M == 4u) launch_qkvg.template operator()<4u>();
        else if (M == 5u) launch_qkvg.template operator()<5u>();
        else launch_qkvg.template operator()<6u>();
        preq_invalidate(q.native_handle());
        if (gate) preq_invalidate(gate->native_handle());
        preq_invalidate(k.native_handle());
        preq_invalidate(v.native_handle());
        return check_launch();
    }

    Status op_gdn_step(Stream&,
                       const Buffer& qkvz, const Buffer* z_sep,
                       const Buffer& ba, const Buffer* alpha_sep,
                       const Buffer& conv_w, const Buffer* a_log,
                       const Buffer* dt_bias, const Buffer* norm_w,
                       Buffer& conv_state, Buffer& ssm_state,
                       Buffer& out, const GdnGpuParams& p,
                       Buffer* snap_conv = nullptr, Buffer* snap_ssm = nullptr) override {
        if (p.seq_len == 0 || p.n_v_heads == 0 || p.conv_dim == 0) return Status::ok();
        if (p.head_k_dim > 256u || p.head_v_dim > 256u) {
            return Status::unimplemented("hip op_gdn_step head_dim > 256");
        }
        (void)hipSetDevice(dev_id_);
        const uint32_t R_c16 = (p.householder_count > 0u) ? p.householder_count : 1u;
        const bool try_c16_rdna3 = (mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma &&
                                    p.seq_len >= 16u && !snap_conv && !snap_ssm &&
                                    p.head_k_dim == 128u && (p.head_v_dim == 128u || p.head_v_dim == 64u) &&
                                    (R_c16 >= 1u && R_c16 <= 3u));
        if (try_c16_rdna3) {
            const uint32_t gdn_slice_len = std::min<uint32_t>(p.seq_len, (R_c16 == 1u) ? 1024u : 512u);
            const std::size_t co_bytes = static_cast<std::size_t>(gdn_slice_len) * p.conv_dim * sizeof(float);
            if (!gdn_conv_out_ || gdn_conv_out_->size_bytes() < co_bytes) {
                auto b = allocate(co_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                gdn_conv_out_ = std::move(*b);
            }
            const uint32_t max_n_chunks = (gdn_slice_len * R_c16 + 15u) >> 4u;
            const std::size_t max_n_blk = static_cast<std::size_t>(p.n_v_heads) * max_n_chunks;
            const std::size_t max_ws_bytes =
                max_n_blk * (2048u + 16u * p.head_v_dim + 2048u + 2048u + 256u) * sizeof(__half) +
                max_n_blk * sizeof(float) + 256u;
            if (!gdn_c16_ws_ || gdn_c16_ws_->size_bytes() < max_ws_bytes) {
                auto b = allocate(max_ws_bytes, MemDomain::DeviceLocal);
                if (b) gdn_c16_ws_ = std::move(*b);
            }
            if (gdn_c16_ws_) {
                auto* co_ptr = static_cast<float*>(gdn_conv_out_->native_handle());
                auto* c16_base = static_cast<uint8_t*>(gdn_c16_ws_->native_handle());
                const auto* qkvz_base = static_cast<const float*>(qkvz.native_handle());
                const auto* zsep_base = z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr;
                const auto* ba_base   = static_cast<const float*>(ba.native_handle());
                const auto* asep_base = alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr;
                auto*       out_base  = static_cast<float*>(out.native_handle());
                const uint32_t v_dim  = p.n_v_heads * p.head_v_dim;
                PreqSlot* gs = nullptr;
                uint32_t* gdn_f16_base = nullptr;
                if ((p.head_v_dim & 1u) == 0u && p.head_v_dim <= 128u) {
                    const std::size_t f16_b = static_cast<std::size_t>(p.seq_len) * v_dim * sizeof(uint16_t);
                    gs = preq_alloc(out.native_handle(), f16_b);
                    if (gs) gdn_f16_base = static_cast<uint32_t*>(gs->buf->native_handle());
                }
                Status st = Status::ok();
                for (uint32_t off = 0u; off < p.seq_len; off += gdn_slice_len) {
                    const uint32_t sn = std::min<uint32_t>(gdn_slice_len, p.seq_len - off);
                    const float* qkvz_s = qkvz_base + static_cast<std::size_t>(off) * p.qkvz_stride;
                    const float* zsep_s = zsep_base ? (zsep_base + static_cast<std::size_t>(off) * v_dim) : nullptr;
                    const float* ba_s   = ba_base + static_cast<std::size_t>(off) * p.ba_stride;
                    const float* asep_s = asep_base ? (asep_base + static_cast<std::size_t>(off) * p.n_v_heads) : nullptr;
                    float*       out_s  = out_base + static_cast<std::size_t>(off) * v_dim;
                    uint32_t*    f16_s  = gdn_f16_base ? (gdn_f16_base + ((static_cast<std::size_t>(off) * v_dim) >> 1u)) : nullptr;

                    if (sn >= 16u && p.conv_kernel <= 4u) {
                        dim3 cgrd((p.conv_dim + 255u) / 256u, (sn + 7u) / 8u);
                        hipLaunchKernelGGL(si::gpu::k_gdn_conv1d_prefill, cgrd, dim3(256u), 0, stream_->handle(),
                                           qkvz_s, p.qkvz_stride,
                                           static_cast<const float*>(conv_w.native_handle()),
                                           static_cast<const float*>(conv_state.native_handle()),
                                           co_ptr, sn, p.conv_dim, p.conv_kernel);
                        st = check_launch();
                        if (!st) return st;
                        hipLaunchKernelGGL(si::gpu::k_gdn_conv1d_state_upd, dim3((p.conv_dim + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                                           qkvz_s, p.qkvz_stride,
                                           static_cast<float*>(conv_state.native_handle()),
                                           sn, p.conv_dim, p.conv_kernel);
                        st = check_launch();
                        if (!st) return st;
                    } else {
                        hipLaunchKernelGGL(si::gpu::k_gdn_conv1d, dim3((p.conv_dim + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                                           qkvz_s, p.qkvz_stride,
                                           static_cast<const float*>(conv_w.native_handle()),
                                           static_cast<float*>(conv_state.native_handle()),
                                           co_ptr, sn, p.conv_dim, p.conv_kernel, nullptr, 0u);
                        st = check_launch();
                        if (!st) return st;
                    }

                    const uint32_t n_chunks = (sn * R_c16 + 15u) >> 4u;
                    const std::size_t n_blk = static_cast<std::size_t>(p.n_v_heads) * n_chunks;
                    const std::size_t sz_w   = n_blk * 2048u * sizeof(__half);
                    const std::size_t sz_u0  = n_blk * 16u * p.head_v_dim * sizeof(__half);
                    const std::size_t sz_qd  = n_blk * 2048u * sizeof(__half);
                    const std::size_t sz_kd  = n_blk * 2048u * sizeof(__half);
                    const std::size_t sz_mqk = n_blk * 256u * sizeof(__half);
                    auto* d_w    = reinterpret_cast<__half*>(c16_base);
                    auto* d_u0   = reinterpret_cast<__half*>(c16_base + sz_w);
                    auto* d_qd   = reinterpret_cast<__half*>(c16_base + sz_w + sz_u0);
                    auto* d_kd   = reinterpret_cast<__half*>(c16_base + sz_w + sz_u0 + sz_qd);
                    auto* d_mqk  = reinterpret_cast<__half*>(c16_base + sz_w + sz_u0 + sz_qd + sz_kd);
                    auto* d_gend = reinterpret_cast<float*>(c16_base + ((sz_w + sz_u0 + sz_qd + sz_kd + sz_mqk + 15u) & ~std::size_t{15u}));

                    hipLaunchKernelGGL(si::gpu::k_gdn_chunk16_prep_rdna3, dim3(p.n_v_heads, n_chunks), dim3(128u), 0, stream_->handle(),
                                       co_ptr, ba_s, p.ba_stride, asep_s,
                                       a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
                                       dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
                                       d_w, d_u0, d_qd, d_kd, d_mqk, d_gend,
                                       sn, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_v_dim,
                                       p.a_is_neg_exp ? 1u : 0u, p.tiled_v_heads ? 1u : 0u, p.decay_min, 1u, R_c16);
                    st = check_launch();
                    if (!st) return st;

                    hipLaunchKernelGGL(si::gpu::k_gdn_chunk16_recurrence_v32_rdna3, dim3(p.n_v_heads, p.head_v_dim >> 5u), dim3(256u), 0, stream_->handle(),
                                       d_w, d_u0, d_qd, d_kd, d_mqk, d_gend,
                                       static_cast<float*>(ssm_state.native_handle()),
                                       out_s, sn, p.n_v_heads, p.head_v_dim, R_c16);
                    st = check_launch();
                    if (!st) return st;

                    hipLaunchKernelGGL(si::gpu::k_gdn_rmsnorm_gate, dim3(sn * p.n_v_heads), dim3(128u), 0, stream_->handle(),
                                       out_s, qkvz_s, p.qkvz_stride, zsep_s,
                                       norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr,
                                       sn, p.conv_dim, p.n_v_heads, p.head_v_dim, p.norm_eps,
                                       p.sigmoid_gate ? 1u : 0u, p.gate_before_norm ? 1u : 0u,
                                       static_cast<RadGgmlQ8_1*>(nullptr), f16_s);
                    st = check_launch();
                    if (!st) return st;
                }
                if (gdn_f16_base) preq_commit(gs, out.native_handle(), p.seq_len, v_dim, 3u);
                else preq_invalidate(out.native_handle());
                return Status::ok();
            }
        }
        const std::size_t co_bytes = static_cast<std::size_t>(p.seq_len) * p.conv_dim * sizeof(float);
        if (!gdn_conv_out_ || gdn_conv_out_->size_bytes() < co_bytes) {
            auto b = allocate(co_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            gdn_conv_out_ = std::move(*b);
        }
        auto* co_ptr = static_cast<float*>(gdn_conv_out_->native_handle());
        Status st = Status::ok();
        if (p.seq_len >= 16u && p.conv_kernel <= 4u && !snap_conv) {
            dim3 cgrd((p.conv_dim + 255u) / 256u, (p.seq_len + 7u) / 8u);
            hipLaunchKernelGGL(si::gpu::k_gdn_conv1d_prefill, cgrd, dim3(256u), 0, stream_->handle(),
                               static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
                               static_cast<const float*>(conv_w.native_handle()),
                               static_cast<const float*>(conv_state.native_handle()),
                               co_ptr, p.seq_len, p.conv_dim, p.conv_kernel);
            st = check_launch();
            if (!st) return st;
            hipLaunchKernelGGL(si::gpu::k_gdn_conv1d_state_upd, dim3((p.conv_dim + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                               static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
                               static_cast<float*>(conv_state.native_handle()),
                               p.seq_len, p.conv_dim, p.conv_kernel);
            st = check_launch();
            if (!st) return st;
        } else {
            const std::size_t sc_stride = static_cast<std::size_t>(p.conv_dim) * ((p.conv_kernel > 1u) ? (p.conv_kernel - 1u) : 1u);
            hipLaunchKernelGGL(si::gpu::k_gdn_conv1d, dim3((p.conv_dim + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                               static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
                               static_cast<const float*>(conv_w.native_handle()),
                               static_cast<float*>(conv_state.native_handle()),
                               co_ptr, p.seq_len, p.conv_dim, p.conv_kernel,
                               snap_conv ? static_cast<float*>(snap_conv->native_handle()) : nullptr,
                               sc_stride);
            st = check_launch();
            if (!st) return st;
        }

        const uint32_t R = (p.householder_count > 0u) ? p.householder_count : 1u;
        const bool use_vtile = (p.seq_len >= 1u && p.head_k_dim == 128u && (p.head_v_dim == 128u || p.head_v_dim == 64u));
        const bool use_r1_rdna3 = (use_vtile && R == 1u && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma);
        const bool pre_l2norm_r1 = (use_r1_rdna3 && p.seq_len >= 8u);
        if (!use_vtile || pre_l2norm_r1) {
            dim3 norm_grd(p.seq_len, (1u + R) * p.n_k_heads);
            hipLaunchKernelGGL(si::gpu::k_gdn_l2norm_qk, norm_grd, dim3(64u), 0, stream_->handle(),
                               co_ptr, p.seq_len, p.conv_dim, p.n_k_heads, p.head_k_dim, R);
            st = check_launch();
            if (!st) return st;
        }

        if (use_vtile) {
            const std::size_t ss_stride = static_cast<std::size_t>(p.n_v_heads) * p.head_v_dim * 128u;
            if (use_r1_rdna3) {
                dim3 vt_grd(p.n_v_heads, p.head_v_dim >> 3u);
                auto launch_r1 = [&]<bool HAS_SNAP, bool FUSE_L2>() {
                    si::gpu::k_gdn_recurrence_r1_rdna3<HAS_SNAP, FUSE_L2><<<vt_grd, dim3(128u), 0, stream_->handle()>>>(
                        co_ptr,
                        static_cast<const float*>(ba.native_handle()), p.ba_stride,
                        alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr,
                        a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
                        dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
                        static_cast<float*>(ssm_state.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.seq_len, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_v_dim,
                        p.a_is_neg_exp ? 1u : 0u, p.tiled_v_heads ? 1u : 0u, p.decay_min,
                        snap_ssm ? static_cast<float*>(snap_ssm->native_handle()) : nullptr,
                        ss_stride);
                };
                if (snap_ssm != nullptr) {
                    if (pre_l2norm_r1) launch_r1.template operator()<true, false>();
                    else               launch_r1.template operator()<true, true>();
                } else {
                    if (pre_l2norm_r1) launch_r1.template operator()<false, false>();
                    else               launch_r1.template operator()<false, true>();
                }
            } else if (R == 2u || R == 3u) {
                const bool pre_l2norm_r = (p.seq_len >= 8u);
                if (pre_l2norm_r) {
                    dim3 ngrd(p.seq_len, (1u + R) * p.n_k_heads);
                    hipLaunchKernelGGL(si::gpu::k_gdn_l2norm_qk, ngrd, dim3(64u), 0, stream_->handle(),
                                       co_ptr, p.seq_len, p.conv_dim, p.n_k_heads, p.head_k_dim, R);
                    st = check_launch();
                    if (!st) return st;
                }
                dim3 vt_grd(p.n_v_heads, p.head_v_dim >> 2u);
                auto launch_rx = [&]<uint32_t RF, bool HS, bool FL2>() {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(si::gpu::k_gdn_recurrence_prefill_vtile_r<RF, HS, FL2>),
                                       vt_grd, dim3(128u), 0, stream_->handle(),
                                       co_ptr,
                                       static_cast<const float*>(ba.native_handle()), p.ba_stride,
                                       alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr,
                                       a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
                                       dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
                                       static_cast<float*>(ssm_state.native_handle()),
                                       static_cast<float*>(out.native_handle()),
                                       p.seq_len, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_v_dim,
                                       p.a_is_neg_exp ? 1u : 0u, p.tiled_v_heads ? 1u : 0u, p.decay_min,
                                       snap_ssm ? static_cast<float*>(snap_ssm->native_handle()) : nullptr,
                                       ss_stride, FL2 ? 1u : 0u);
                };
                if (R == 2u) {
                    if (snap_ssm) {
                        if (pre_l2norm_r) launch_rx.template operator()<2u, true, false>();
                        else              launch_rx.template operator()<2u, true, true>();
                    } else {
                        if (pre_l2norm_r) launch_rx.template operator()<2u, false, false>();
                        else              launch_rx.template operator()<2u, false, true>();
                    }
                } else {
                    if (snap_ssm) {
                        if (pre_l2norm_r) launch_rx.template operator()<3u, true, false>();
                        else              launch_rx.template operator()<3u, true, true>();
                    } else {
                        if (pre_l2norm_r) launch_rx.template operator()<3u, false, false>();
                        else              launch_rx.template operator()<3u, false, true>();
                    }
                }
            } else {
                dim3 vt_grd(p.n_v_heads, p.head_v_dim >> 3u);
                hipLaunchKernelGGL(si::gpu::k_gdn_recurrence_prefill_vtile, vt_grd, dim3(128u), 0, stream_->handle(),
                                   co_ptr,
                                   static_cast<const float*>(ba.native_handle()), p.ba_stride,
                                   alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr,
                                   a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
                                   dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
                                   static_cast<float*>(ssm_state.native_handle()),
                                   static_cast<float*>(out.native_handle()),
                                   p.seq_len, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_v_dim,
                                   p.a_is_neg_exp ? 1u : 0u, p.tiled_v_heads ? 1u : 0u, R, p.decay_min,
                                   snap_ssm ? static_cast<float*>(snap_ssm->native_handle()) : nullptr,
                                   ss_stride, 1u);
            }
            st = check_launch();
            if (!st) return st;

            RadGgmlQ8_1* gdn_q8 = nullptr;
            uint32_t* gdn_f16 = nullptr;
            const uint32_t v_dim = p.n_v_heads * p.head_v_dim;
            PreqSlot* gs = nullptr;
            if (p.seq_len < 8u && (p.head_v_dim & 31u) == 0u && p.head_v_dim <= 128u) {
                const std::size_t q8_b = static_cast<std::size_t>(p.seq_len) * (v_dim >> 5u) * sizeof(RadGgmlQ8_1);
                gs = preq_alloc(out.native_handle(), q8_b);
                if (gs) gdn_q8 = static_cast<RadGgmlQ8_1*>(gs->buf->native_handle());
            } else if (p.seq_len >= 8u && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma &&
                       (p.head_v_dim & 1u) == 0u && p.head_v_dim <= 128u) {
                const std::size_t f16_b = static_cast<std::size_t>(p.seq_len) * v_dim * sizeof(uint16_t);
                gs = preq_alloc(out.native_handle(), f16_b);
                if (gs) gdn_f16 = static_cast<uint32_t*>(gs->buf->native_handle());
            }
            hipLaunchKernelGGL(si::gpu::k_gdn_rmsnorm_gate, dim3(p.seq_len * p.n_v_heads), dim3(128u), 0, stream_->handle(),
                               static_cast<float*>(out.native_handle()),
                               static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
                               z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr,
                               norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr,
                               p.seq_len, p.conv_dim, p.n_v_heads, p.head_v_dim, p.norm_eps,
                               p.sigmoid_gate ? 1u : 0u, p.gate_before_norm ? 1u : 0u, gdn_q8, gdn_f16);
            if (gdn_q8) {
                preq_commit(gs, out.native_handle(), p.seq_len, v_dim, 1u);
            } else if (gdn_f16) {
                preq_commit(gs, out.native_handle(), p.seq_len, v_dim, 3u);
            } else {
                preq_invalidate(out.native_handle());
            }
            return check_launch();
        }

        hipLaunchKernelGGL(si::gpu::k_gdn_recurrence, dim3(p.n_v_heads), dim3(256u), 0, stream_->handle(),
                           co_ptr,
                           static_cast<const float*>(qkvz.native_handle()), p.qkvz_stride,
                           z_sep ? static_cast<const float*>(z_sep->native_handle()) : nullptr,
                           static_cast<const float*>(ba.native_handle()), p.ba_stride,
                           alpha_sep ? static_cast<const float*>(alpha_sep->native_handle()) : nullptr,
                           a_log ? static_cast<const float*>(a_log->native_handle()) : nullptr,
                           dt_bias ? static_cast<const float*>(dt_bias->native_handle()) : nullptr,
                           norm_w ? static_cast<const float*>(norm_w->native_handle()) : nullptr,
                           static_cast<float*>(ssm_state.native_handle()),
                           static_cast<float*>(out.native_handle()),
                           p.seq_len, p.conv_dim, p.n_k_heads, p.n_v_heads, p.head_k_dim, p.head_v_dim,
                           p.norm_eps, p.a_is_neg_exp ? 1u : 0u, p.sigmoid_gate ? 1u : 0u, p.tiled_v_heads ? 1u : 0u,
                           R, p.decay_min, p.gate_before_norm ? 1u : 0u);
        preq_invalidate(out.native_handle());
        return check_launch();
    }

    Status op_ple_gate_conv_add(Stream&,
                                const Buffer& k_proj, const Buffer& v_proj,
                                const Buffer& w_norm_key, const Buffer& w_norm_query,
                                const Buffer& w_norm_conv, const Buffer& w_conv1d,
                                Buffer& conv_hist, Buffer& h_stream,
                                const PleGpuParams& p) override {
        if (p.seq_len == 0 || p.hidden_dim == 0 || p.hc_count == 0) return Status::ok();
        const uint32_t hlen = (p.conv_width > 1u) ? (p.conv_width - 1u) * p.dilation : 0u;
        if (hlen > 32u) return Status::unimplemented("hip op_ple_gate_conv_add hist_len > 32");
        preq_invalidate(h_stream.native_handle());
        (void)hipSetDevice(dev_id_);
        const uint32_t hn = p.hc_count * p.hidden_dim;
        const std::size_t buf_bytes = static_cast<std::size_t>(p.seq_len) * hn * sizeof(float);
        if (!ple_gv_ || ple_gv_->size_bytes() < buf_bytes) {
            auto b = allocate(buf_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            ple_gv_ = std::move(*b);
        }
        if (!ple_gvn_ || ple_gvn_->size_bytes() < buf_bytes) {
            auto b = allocate(buf_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            ple_gvn_ = std::move(*b);
        }
        auto* gv_ptr  = static_cast<float*>(ple_gv_->native_handle());
        auto* gvn_ptr = static_cast<float*>(ple_gvn_->native_handle());
        dim3 g1(p.seq_len, p.hc_count);
        hipLaunchKernelGGL(si::gpu::k_ple_gate, g1, dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(k_proj.native_handle()),
                           static_cast<const float*>(v_proj.native_handle()),
                           static_cast<const float*>(h_stream.native_handle()),
                           static_cast<const float*>(w_norm_key.native_handle()),
                           static_cast<const float*>(w_norm_query.native_handle()),
                           static_cast<const float*>(w_norm_conv.native_handle()),
                           gv_ptr, gvn_ptr, p.seq_len, p.hidden_dim, p.hc_count, p.rms_eps, p.add_one ? 1u : 0u);
        Status st = check_launch();
        if (!st) return st;
        hipLaunchKernelGGL(si::gpu::k_ple_conv_add, dim3((hn + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                           gv_ptr, gvn_ptr,
                           static_cast<const float*>(w_conv1d.native_handle()),
                           static_cast<float*>(conv_hist.native_handle()),
                           static_cast<float*>(h_stream.native_handle()),
                           p.seq_len, hn, p.conv_width, p.dilation);
        return check_launch();
    }

    // (invalidates last_preq_kind_)
    Status op_moe_router_topk(Stream&, const Buffer& x, const Buffer& router_w,
                              Buffer& top_ids, Buffer& top_w,
                              uint32_t M, uint32_t H, uint32_t E, uint32_t top_k,
                              DType router_dtype, float router_scale,
                              bool norm_topk, const Buffer* post_scale = nullptr,
                              uint32_t ep_start = 0u, uint32_t ep_count = 0u) override {
        if (M == 0u || M > 6u || E == 0u || E > 128u || top_k == 0u || top_k > 16u || (H & 31u) != 0u) {
            return Status::unimplemented("hip op_moe_router_topk: unsupported shape");
        }
        if (router_dtype != DType::BF16 && router_dtype != DType::Q8_0 && router_dtype != DType::F32) {
            return Status::unimplemented("hip op_moe_router_topk: unsupported router_dtype");
        }
        (void)hipSetDevice(dev_id_);
        const std::size_t log_b = static_cast<std::size_t>(M) * E * sizeof(float);
        if (!moe_rtr_logits_ || moe_rtr_logits_->size_bytes() < log_b) {
            auto b = allocate(std::max<std::size_t>(log_b, 4096u), MemDomain::DeviceLocal);
            if (!b) return b.status();
            moe_rtr_logits_ = std::move(*b);
        }
        if (!moe_rtr_done_) {
            auto b = allocate(64u * sizeof(uint32_t), MemDomain::DeviceLocal);
            if (!b) return b.status();
            (void)hipMemset((*b)->native_handle(), 0, 64u * sizeof(uint32_t));
            moe_rtr_done_ = std::move(*b);
        }
        const RadGgmlQ8_1* x_q8_ptr = nullptr;
        if (router_dtype == DType::Q8_0) {
            const uint32_t slabs = M * (H >> 5u);
            const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
            PreqSlot* xs = (x.domain() == MemDomain::DeviceLocal) ? preq_find(x.native_handle(), M, H, 1u) : nullptr;
            if (xs) {
                x_q8_ptr = static_cast<const RadGgmlQ8_1*>(xs->buf->native_handle());
            } else {
                xs = preq_alloc(x.native_handle(), q8_b);
                if (!xs) return Status::out_of_memory("hip op_moe_router_topk Q8_1 alloc failed");
                auto* qm = static_cast<RadGgmlQ8_1*>(xs->buf->native_handle());
                hipLaunchKernelGGL(si::gpu::k_quantize_q8_1, dim3((slabs + 3u) / 4u), dim3(128u), 0, stream_->handle(),
                                   static_cast<const float*>(x.native_handle()), qm, slabs);
                preq_commit(xs, x.native_handle(), M, H, 1u);
                x_q8_ptr = qm;
            }
        }
        const std::size_t rb = dtype_nbytes(router_dtype, H);
        const dim3 grd((E + 1u) / 2u, M);
        const float* ps_ptr = post_scale ? static_cast<const float*>(post_scale->native_handle()) : nullptr;
        if (router_dtype == DType::BF16) {
            hipLaunchKernelGGL((si::gpu::k_moe_router_topk_softmax_rdna3<0>), grd, dim3(64u), 0, stream_->handle(),
                               static_cast<const float*>(x.native_handle()), nullptr,
                               static_cast<const uint8_t*>(router_w.native_handle()),
                               static_cast<float*>(moe_rtr_logits_->native_handle()),
                               static_cast<uint32_t*>(moe_rtr_done_->native_handle()),
                               static_cast<int32_t*>(top_ids.native_handle()),
                               static_cast<float*>(top_w.native_handle()),
                               ps_ptr, M, H, E, top_k, rb, router_scale, norm_topk ? 1u : 0u, ep_start, ep_count);
        } else if (router_dtype == DType::Q8_0) {
            hipLaunchKernelGGL((si::gpu::k_moe_router_topk_softmax_rdna3<1>), grd, dim3(64u), 0, stream_->handle(),
                               nullptr, x_q8_ptr,
                               static_cast<const uint8_t*>(router_w.native_handle()),
                               static_cast<float*>(moe_rtr_logits_->native_handle()),
                               static_cast<uint32_t*>(moe_rtr_done_->native_handle()),
                               static_cast<int32_t*>(top_ids.native_handle()),
                               static_cast<float*>(top_w.native_handle()),
                               ps_ptr, M, H, E, top_k, rb, router_scale, norm_topk ? 1u : 0u, ep_start, ep_count);
        } else {
            hipLaunchKernelGGL((si::gpu::k_moe_router_topk_softmax_rdna3<2>), grd, dim3(64u), 0, stream_->handle(),
                               static_cast<const float*>(x.native_handle()), nullptr,
                               static_cast<const uint8_t*>(router_w.native_handle()),
                               static_cast<float*>(moe_rtr_logits_->native_handle()),
                               static_cast<uint32_t*>(moe_rtr_done_->native_handle()),
                               static_cast<int32_t*>(top_ids.native_handle()),
                               static_cast<float*>(top_w.native_handle()),
                               ps_ptr, M, H, E, top_k, rb, router_scale, norm_topk ? 1u : 0u, ep_start, ep_count);
        }
        return check_launch();
    }

    Status op_moe_fused_ffn(Stream&,
                            const Buffer& x, const Buffer& router_logits,
                            const Buffer& gate_exps, const Buffer& up_exps,
                            const Buffer& down_exps, Buffer& out,
                            const MoeFusedParams& p,
                            const Buffer* shexp_gate = nullptr,
                            const Buffer* shexp_up = nullptr,
                            const Buffer* shexp_down = nullptr,
                            const Buffer* shexp_gate_inp = nullptr,
                            const Buffer* router_bias = nullptr,
                            const Buffer* expert_slot_map = nullptr,
                            const Buffer* host_up_exps = nullptr,
                            const Buffer* host_down_exps = nullptr,
                            void* cputail_slot_dev = nullptr,
                            uint32_t* cputail_dseq = nullptr,
                            uint32_t* cputail_hits = nullptr,
                            const Buffer* host_gate_exps = nullptr) override {
        if (p.M == 0 || p.H == 0 || p.FF == 0 || p.num_experts == 0 || p.top_k == 0) return Status::ok();
        if (!p.preselected_topk && p.num_experts > 512u) {
            return Status::unimplemented("hip op_moe_fused_ffn num_experts > 512");
        }
        if (p.preselected_topk && router_bias == nullptr) {
            return Status::invalid_argument("hip op_moe_fused_ffn preselected_topk requires top_weights in router_bias");
        }
        const bool want_shexp = (shexp_gate != nullptr && shexp_up != nullptr &&
                                 shexp_down != nullptr && p.shexp_ff > 0u);
        if (want_shexp) {
            if (p.M == 0u || p.M > 8u || p.shexp_dtype != DType::Q8_0 || p.shexp_ff > 1024u ||
                (p.shexp_ff & 31u) != 0u || (p.H & 31u) != 0u) {
                return Status::unimplemented("hip op_moe_fused_ffn fused shexp requires M<=8, Q8_0, sff<=1024");
            }
        }
        (void)hipSetDevice(dev_id_);

        const std::size_t act_bytes = static_cast<std::size_t>(p.M) * p.top_k * p.FF * sizeof(float);
        if (!moe_act_ || moe_act_->size_bytes() < act_bytes) {
            auto b = allocate(act_bytes, MemDomain::DeviceLocal);
            if (!b) return b.status();
            moe_act_ = std::move(*b);
        }
        auto* act_ptr = static_cast<float*>(moe_act_->native_handle());

        const bool rdna3_mxfp4_f16 = (mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma);
        auto uses_q8_1 = [rdna3_mxfp4_f16](DType dt, int rad_ty) {
            return (dt == DType::MXFP4 && !rdna3_mxfp4_f16) ||
                   (rad_ty >= RAD_GG_Q4_0 && rad_ty <= RAD_GG_IQ4_XS) ||
                   (rad_ty >= RAD_GG_IQ2_XXS && rad_ty <= RAD_GG_IQ3_XXS);
        };
        const int g_rad = si::gpu::dtype_to_rad_ggml(p.gate_dtype);
        const int u_rad = si::gpu::dtype_to_rad_ggml(p.up_dtype);
        const int d_rad = si::gpu::dtype_to_rad_ggml(p.down_dtype);
        const bool is_iq2_wmma_rdna3 = (mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma &&
                                        !p.non_gated && p.M >= 32u && p.num_experts <= 512u &&
                                        (static_cast<uint64_t>(p.M) * p.top_k >= static_cast<uint64_t>(p.num_experts) * 6u) &&
                                        (p.H & 31u) == 0u && (p.FF & 63u) == 0u &&
                                        p.gate_dtype == p.up_dtype &&
                                        g_rad >= RAD_GG_IQ2_XXS && g_rad <= RAD_GG_IQ2_S &&
                                        d_rad >= RAD_GG_IQ2_XXS && d_rad <= RAD_GG_IQ3_XXS);

        RadGgmlQ8_1* x_q8_ptr = nullptr;
        if (((!is_iq2_wmma_rdna3 && (uses_q8_1(p.gate_dtype, g_rad) || uses_q8_1(p.up_dtype, u_rad))) || want_shexp) && (p.H & 31u) == 0u) {
            const uint32_t slabs = p.M * (p.H >> 5u);
            const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
            PreqSlot* xs = (x.native_handle() != out.native_handle())
                               ? preq_find(x.native_handle(), p.M, p.H, 1u)
                               : nullptr;
            const bool reuse_q8 = (xs != nullptr);
            if (!xs) xs = preq_alloc(x.native_handle(), q8_b);
            if (xs) {
                x_q8_ptr = static_cast<RadGgmlQ8_1*>(xs->buf->native_handle());
                if (!reuse_q8) {
                    hipLaunchKernelGGL(si::gpu::k_quantize_q8_1, dim3((slabs + 3u) / 4u), dim3(128u), 0, stream_->handle(),
                                       static_cast<const float*>(x.native_handle()), x_q8_ptr, slabs);
                    if (x.native_handle() != out.native_handle()) {
                        preq_commit(xs, x.native_handle(), p.M, p.H, 1u);
                    }
                }
            }
        }
        preq_invalidate(out.native_handle());

        const bool is_nvfp4_gated = (!p.non_gated && p.gate_dtype == DType::NVFP4 &&
                                     p.up_dtype == DType::NVFP4 && p.down_dtype == DType::NVFP4 &&
                                     (p.H & 63u) == 0u && (p.FF & 63u) == 0u);
        const bool is_nvfp4_split_gated = (!p.non_gated && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma &&
                                           p.gate_dtype == DType::NVFP4_SPLIT &&
                                           p.up_dtype == DType::NVFP4_SPLIT && p.down_dtype == DType::NVFP4_SPLIT &&
                                           (p.H & 31u) == 0u && (p.FF & 31u) == 0u &&
                                           !host_gate_exps && !host_up_exps && !host_down_exps);
        const bool is_h2048_iq2_same = (!p.non_gated && p.H == 2048u && p.gate_dtype == p.up_dtype &&
                                        g_rad >= RAD_GG_IQ2_XXS && g_rad <= RAD_GG_IQ2_S);
        const bool can_grouped =
            ((p.M >= 4u) || (p.M >= 2u && is_h2048_iq2_same) ||
             ((p.M >= 2u || p.accumulate_out) && is_nvfp4_gated) ||
             ((p.M >= 2u || p.skip_neg_slots || p.split_mxfp4 || p.accumulate_out) && p.non_gated && p.up_dtype == DType::MXFP4 && rdna3_mxfp4_f16)) &&
            (p.num_experts <= 512u) &&
            ((p.H & 31u) == 0u) && ((p.FF & 31u) == 0u) &&
            (x_q8_ptr != nullptr || (p.non_gated && p.up_dtype == DType::MXFP4 && rdna3_mxfp4_f16) || is_nvfp4_gated || is_nvfp4_split_gated || is_iq2_wmma_rdna3) &&
            (p.non_gated ? (p.up_dtype == DType::MXFP4)
                         : (is_nvfp4_gated || is_nvfp4_split_gated ||
                            (si::gpu::moe_dtype_supports_grouped(p.gate_dtype) &&
                             p.gate_dtype != DType::MXFP4 && p.gate_dtype != DType::NVFP4 &&
                             si::gpu::moe_dtype_supports_grouped(p.up_dtype) &&
                             p.up_dtype != DType::MXFP4 && p.up_dtype != DType::NVFP4))) &&
            (is_nvfp4_gated || is_nvfp4_split_gated || (si::gpu::moe_dtype_supports_grouped(p.down_dtype) && p.down_dtype != DType::NVFP4));

        const bool fuse_topk_group =
            (!p.preselected_topk && !p.accumulate_out && can_grouped && p.M <= 8u && p.num_experts <= 512u && p.top_k <= 16u);

        const int32_t* top_ids = nullptr;
        const float* top_w = nullptr;
        Status st = Status::ok();
        if (p.preselected_topk) {
            top_ids = static_cast<const int32_t*>(router_logits.native_handle());
            top_w   = static_cast<const float*>(router_bias->native_handle());
        } else {
            const std::size_t ids_bytes = static_cast<std::size_t>(p.M) * p.top_k * sizeof(int32_t);
            const std::size_t w_bytes   = static_cast<std::size_t>(p.M) * p.top_k * sizeof(float);
            if (!moe_top_ids_ || moe_top_ids_->size_bytes() < ids_bytes) {
                auto b = allocate(ids_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_top_ids_ = std::move(*b);
            }
            if (!moe_top_w_ || moe_top_w_->size_bytes() < w_bytes) {
                auto b = allocate(w_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_top_w_ = std::move(*b);
            }
            auto* tids_mut = static_cast<int32_t*>(moe_top_ids_->native_handle());
            auto* tw_mut   = static_cast<float*>(moe_top_w_->native_handle());
            if (!fuse_topk_group) {
                if (p.sigmoid_gating) {
                    if (p.num_experts <= 512u) {
                        hipLaunchKernelGGL(si::gpu::k_moe_topk_sigmoid_w32, dim3(p.M), dim3(32u), 0, stream_->handle(),
                                           static_cast<const float*>(router_logits.native_handle()),
                                           router_bias ? static_cast<const float*>(router_bias->native_handle()) : nullptr,
                                           tids_mut, tw_mut, p.M, p.num_experts, p.top_k,
                                           p.norm_topk_prob ? 1u : 0u, p.router_bias_on_logits ? 1u : 0u, p.weights_scale,
                                           p.ep_start, p.ep_count);
                    } else {
                        hipLaunchKernelGGL(si::gpu::k_moe_topk_sigmoid, dim3(p.M), dim3(256u), 0, stream_->handle(),
                                           static_cast<const float*>(router_logits.native_handle()),
                                           router_bias ? static_cast<const float*>(router_bias->native_handle()) : nullptr,
                                           tids_mut, tw_mut, p.M, p.num_experts, p.top_k,
                                           p.norm_topk_prob ? 1u : 0u, p.router_bias_on_logits ? 1u : 0u, p.weights_scale,
                                           p.ep_start, p.ep_count);
                    }
                } else {
                    const float* ps_ptr = (p.post_topk_expert_scale && router_bias)
                                              ? static_cast<const float*>(router_bias->native_handle()) : nullptr;
                    if (p.num_experts <= 128u) {
                        hipLaunchKernelGGL((si::gpu::k_moe_topk_softmax_w32<4u>), dim3(p.M), dim3(32u), 0, stream_->handle(),
                                           static_cast<const float*>(router_logits.native_handle()),
                                           tids_mut, tw_mut, p.M, p.num_experts, p.top_k, p.norm_topk_prob ? 1u : 0u, ps_ptr,
                                           p.ep_start, p.ep_count);
                    } else if (p.num_experts <= 256u) {
                        hipLaunchKernelGGL((si::gpu::k_moe_topk_softmax_w32<8u>), dim3(p.M), dim3(32u), 0, stream_->handle(),
                                           static_cast<const float*>(router_logits.native_handle()),
                                           tids_mut, tw_mut, p.M, p.num_experts, p.top_k, p.norm_topk_prob ? 1u : 0u, ps_ptr,
                                           p.ep_start, p.ep_count);
                    } else {
                        hipLaunchKernelGGL(si::gpu::k_moe_topk_softmax, dim3(p.M), dim3(256u), 0, stream_->handle(),
                                           static_cast<const float*>(router_logits.native_handle()),
                                           tids_mut, tw_mut, p.M, p.num_experts, p.top_k, p.norm_topk_prob ? 1u : 0u, ps_ptr,
                                           p.ep_start, p.ep_count);
                    }
                }
                st = check_launch();
                if (!st) return st;
            }
            top_ids = tids_mut;
            top_w   = tw_mut;
        }

        if (can_grouped) {
            const uint32_t eff_E = (p.ep_count > 0u) ? p.ep_count : p.num_experts;
            const uint32_t n_pairs = p.M * p.top_k;
            const uint32_t max_active = std::min<uint32_t>(eff_E, n_pairs);
            const bool use_compact = (max_active < eff_E);
            const std::size_t off_bytes = static_cast<std::size_t>(eff_E + 1u) * sizeof(uint32_t);
            const std::size_t sp_bytes  = static_cast<std::size_t>(n_pairs) * sizeof(int32_t);
            const std::size_t ae_bytes  = static_cast<std::size_t>(eff_E) * sizeof(int32_t);
            if (!moe_exp_off_ || moe_exp_off_->size_bytes() < off_bytes) {
                auto b = allocate(off_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_exp_off_ = std::move(*b);
            }
            if (!moe_sorted_pair_ || moe_sorted_pair_->size_bytes() < sp_bytes) {
                auto b = allocate(sp_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_sorted_pair_ = std::move(*b);
            }
            if (!moe_active_exp_ || moe_active_exp_->size_bytes() < ae_bytes) {
                auto b = allocate(ae_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_active_exp_ = std::move(*b);
            }
            auto* exp_off_ptr = static_cast<uint32_t*>(moe_exp_off_->native_handle());
            auto* sp_ptr      = static_cast<int32_t*>(moe_sorted_pair_->native_handle());
            int32_t* act_exp_ptr = use_compact ? static_cast<int32_t*>(moe_active_exp_->native_handle()) : nullptr;
            const uint32_t gy_exps = use_compact ? max_active : eff_E;

            const bool use_split_mx_pre = p.split_mxfp4 && p.non_gated && !host_up_exps && !host_down_exps &&
                                          mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma && p.H <= 1024u && (p.H & 31u) == 0u &&
                                          (p.FF & 31u) == 0u && p.FF <= 2048u;
            uint64_t* act_mask_pre = use_split_mx_pre ? reinterpret_cast<uint64_t*>(
                reinterpret_cast<uint8_t*>(act_ptr) + ((static_cast<std::size_t>(p.M) * p.top_k * p.FF * sizeof(uint16_t) + 7u) & ~std::size_t(7u))) : nullptr;
            uint32_t* x_f16x2_pre = nullptr;
            if (use_split_mx_pre) {
                const std::size_t xf16_b = static_cast<std::size_t>((p.M * p.H) >> 1u) * sizeof(uint32_t);
                if (!moe_x_f16_ || moe_x_f16_->size_bytes() < xf16_b) {
                    auto qb = allocate(xf16_b, MemDomain::DeviceLocal);
                    if (!qb) return qb.status();
                    moe_x_f16_ = std::move(*qb);
                }
                x_f16x2_pre = static_cast<uint32_t*>(moe_x_f16_->native_handle());
            }
            bool act_mask_zeroed = false;
            bool x_f16_ready = false;
            if (fuse_topk_group && p.skip_neg_slots && expert_slot_map != nullptr) {
                hipLaunchKernelGGL(si::gpu::k_moe_topk_group_cputail_msmall, dim3(1u), dim3(256u), 0, stream_->handle(),
                                   static_cast<const float*>(router_logits.native_handle()),
                                   router_bias ? static_cast<const float*>(router_bias->native_handle()) : nullptr,
                                   static_cast<const float*>(x.native_handle()),
                                   static_cast<const int32_t*>(expert_slot_map->native_handle()),
                                   static_cast<int32_t*>(moe_top_ids_->native_handle()),
                                   static_cast<float*>(moe_top_w_->native_handle()),
                                   exp_off_ptr, sp_ptr, act_exp_ptr,
                                   static_cast<float*>(out.native_handle()),
                                   static_cast<si::CpuTailLayerSlot*>(cputail_slot_dev),
                                   cputail_dseq, cputail_hits,
                                   p.M, p.H, p.num_experts, p.top_k, max_active,
                                   p.sigmoid_gating ? 1u : 0u, p.norm_topk_prob ? 1u : 0u,
                                   p.router_bias_on_logits ? 1u : 0u, p.weights_scale,
                                   act_mask_pre, x_f16x2_pre);
                act_mask_zeroed = (act_mask_pre != nullptr);
                x_f16_ready = (x_f16x2_pre != nullptr);
            } else if (fuse_topk_group) {
                hipLaunchKernelGGL(si::gpu::k_moe_topk_group_msmall, dim3(1u), dim3(256u), 0, stream_->handle(),
                                   static_cast<const float*>(router_logits.native_handle()),
                                   router_bias ? static_cast<const float*>(router_bias->native_handle()) : nullptr,
                                   static_cast<int32_t*>(moe_top_ids_->native_handle()),
                                   static_cast<float*>(moe_top_w_->native_handle()),
                                   exp_off_ptr, sp_ptr, act_exp_ptr,
                                   p.M, p.num_experts, p.top_k, max_active,
                                   p.sigmoid_gating ? 1u : 0u, p.norm_topk_prob ? 1u : 0u,
                                   p.router_bias_on_logits ? 1u : 0u, p.weights_scale,
                                   static_cast<float*>(out.native_handle()), p.M * p.H,
                                   p.post_topk_expert_scale ? 1u : 0u,
                                   p.ep_start, p.ep_count);
            } else {
                hipLaunchKernelGGL(si::gpu::k_moe_group_by_expert, dim3(1u), dim3(256u), 0, stream_->handle(),
                                   top_ids, exp_off_ptr, sp_ptr, n_pairs, eff_E, act_exp_ptr, max_active);
            }
            st = check_launch();
            if (!st) return st;

            const bool use_split_mx = p.split_mxfp4 && p.non_gated && !host_up_exps && !host_down_exps &&
                                      mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma && p.H <= 1024u && (p.H & 31u) == 0u &&
                                      (p.FF & 31u) == 0u && p.FF <= 2048u;
            uint16_t* act_half_ptr = reinterpret_cast<uint16_t*>(act_ptr);
            uint64_t* act_mask_ptr = reinterpret_cast<uint64_t*>(
                reinterpret_cast<uint8_t*>(act_ptr) + ((static_cast<std::size_t>(p.M) * p.top_k * p.FF * sizeof(uint16_t) + 7u) & ~std::size_t(7u)));
            RadGgmlQ8_1* act_q8_ptr = nullptr;
            bool act_q8_ready = false;
            const bool want_act_q8 = !(p.down_dtype == DType::MXFP4 && rdna3_mxfp4_f16) && p.down_dtype != DType::NVFP4 && p.down_dtype != DType::NVFP4_SPLIT;
            auto ensure_act_q8 = [&]() -> Status {
                const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
                const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
                if (!moe_q8_act_ || moe_q8_act_->size_bytes() < q8_b) {
                    auto b = allocate(q8_b, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    moe_q8_act_ = std::move(*b);
                }
                act_q8_ptr = static_cast<RadGgmlQ8_1*>(moe_q8_act_->native_handle());
                return Status::ok();
            };
            if (p.non_gated) {
                const std::size_t rb = dtype_nbytes(DType::MXFP4, p.H);
                const std::size_t eb = static_cast<std::size_t>(p.FF) * rb;
                const int32_t* sm_ptr = expert_slot_map ? static_cast<const int32_t*>(expert_slot_map->native_handle()) : nullptr;
                const uint8_t* h_up_ptr = host_up_exps ? static_cast<const uint8_t*>(host_up_exps->native_handle()) : nullptr;
                if (use_split_mx) {
                    const uint32_t x_pairs = (p.M * p.H) >> 1u;
                    const std::size_t xf16_b = static_cast<std::size_t>(x_pairs) * sizeof(uint32_t);
                    if (!moe_x_f16_ || moe_x_f16_->size_bytes() < xf16_b) {
                        auto qb = allocate(xf16_b, MemDomain::DeviceLocal);
                        if (!qb) return qb.status();
                        moe_x_f16_ = std::move(*qb);
                    }
                    uint32_t* x_f16x2 = static_cast<uint32_t*>(moe_x_f16_->native_handle());
                    if (!x_f16_ready) {
                        hipLaunchKernelGGL(si::gpu::k_f32_to_f16_vec2, dim3((x_pairs + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                                           static_cast<const float*>(x.native_handle()), x_f16x2, x_pairs);
                    }
                    if (!act_mask_zeroed) {
                        (void)hipMemsetAsync(act_mask_ptr, 0, static_cast<std::size_t>(p.M) * p.top_k * sizeof(uint64_t), stream_->handle());
                    }
                    if (p.H == 768u && (p.FF & 31u) == 0u) {
                        dim3 grd((p.FF + 31u) / 32u, gy_exps, 1u);
                        hipLaunchKernelGGL(si::gpu::k_moe_grouped_up_relu_sqr_mxfp4_split_h768_rdna3, grd, dim3(256u), 0, stream_->handle(),
                                           x_f16x2, exp_off_ptr, sp_ptr,
                                           static_cast<const uint8_t*>(up_exps.native_handle()),
                                           act_half_ptr, act_mask_ptr, p.FF, p.top_k, eb, p.relu_clamp, sm_ptr, act_exp_ptr);
                    } else {
                        dim3 grd((p.FF + 7u) / 8u, gy_exps, 1u);
                        hipLaunchKernelGGL(si::gpu::k_moe_grouped_up_relu_sqr_mxfp4_split_rdna3, grd, dim3(256u), 0, stream_->handle(),
                                           x_f16x2, exp_off_ptr, sp_ptr,
                                           static_cast<const uint8_t*>(up_exps.native_handle()),
                                           act_half_ptr, act_mask_ptr, p.H, p.FF, p.top_k, eb, p.relu_clamp, sm_ptr, act_exp_ptr);
                    }
                } else if (mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma) {
                    dim3 grd((p.FF + 3u) / 4u, gy_exps, 1u);
                    hipLaunchKernelGGL(si::gpu::k_moe_grouped_up_relu_sqr_mxfp4_rdna3, grd, dim3(128u), 0, stream_->handle(),
                                       static_cast<const float*>(x.native_handle()), exp_off_ptr, sp_ptr,
                                       static_cast<const uint8_t*>(up_exps.native_handle()),
                                       act_ptr, p.H, p.FF, p.top_k, rb, eb, p.relu_clamp, sm_ptr, act_exp_ptr, h_up_ptr);
                } else {
                    dim3 grd((p.FF + 3u) / 4u, p.num_experts, 1u);
                    hipLaunchKernelGGL(si::gpu::k_moe_grouped_up_relu_sqr_mxfp4, grd, dim3(128u), 0, stream_->handle(),
                                       x_q8_ptr, exp_off_ptr, sp_ptr,
                                       static_cast<const uint8_t*>(up_exps.native_handle()),
                                       act_ptr, p.H, p.FF, p.top_k, rb, eb, p.relu_clamp, sm_ptr);
                }
            } else if (p.H == 2048u && p.gate_dtype == DType::Q8_0 && p.up_dtype == DType::Q8_0) {
                const std::size_t g_rb = dtype_nbytes(DType::Q8_0, 2048u);
                const std::size_t g_eb = static_cast<std::size_t>(p.FF) * g_rb;
                if (p.M <= 8u && want_act_q8 && (p.FF & 31u) == 0u) {
                    st = ensure_act_q8();
                    if (!st) return st;
                    dim3 grd(p.FF >> 5u, gy_exps, 1u);
                    si::gpu::k_moe_grouped_gate_up_h2048_msmall_q8out<RAD_GG_Q8_0, RAD_GG_Q8_0>
                        <<<grd, 1024u, 0, stream_->handle()>>>(
                            x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(gate_exps.native_handle()),
                            static_cast<const uint8_t*>(up_exps.native_handle()),
                            act_q8_ptr, p.FF, p.top_k, g_rb, g_eb, g_rb, g_eb, p.gelu ? 1u : 0u, act_exp_ptr);
                    act_q8_ready = true;
                } else if (p.M <= 8u) {
                    dim3 grd((p.FF + 3u) / 4u, gy_exps, 1u);
                    si::gpu::k_moe_grouped_gate_up_h2048_msmall<RAD_GG_Q8_0, RAD_GG_Q8_0>
                        <<<grd, 128u, 0, stream_->handle()>>>(
                            x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(gate_exps.native_handle()),
                            static_cast<const uint8_t*>(up_exps.native_handle()),
                            act_ptr, p.FF, p.top_k, g_rb, g_eb, g_rb, g_eb, p.gelu ? 1u : 0u, act_exp_ptr);
                } else {
                    dim3 grd((p.FF + 7u) / 8u, gy_exps, 1u);
                    si::gpu::k_moe_grouped_gate_up_mixed_h2048<RAD_GG_Q8_0, RAD_GG_Q8_0>
                        <<<grd, 256u, 0, stream_->handle()>>>(
                            x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(gate_exps.native_handle()),
                            static_cast<const uint8_t*>(up_exps.native_handle()),
                            act_ptr, p.FF, p.top_k, g_rb, g_eb, g_rb, g_eb, p.gelu ? 1u : 0u, act_exp_ptr);
                }
            } else if (p.H == 2048u && p.gate_dtype == DType::Q6_K && p.up_dtype == DType::Q6_K) {
                const std::size_t g_rb = dtype_nbytes(DType::Q6_K, 2048u);
                const std::size_t g_eb = static_cast<std::size_t>(p.FF) * g_rb;
                if (p.M <= 8u && want_act_q8 && (p.FF & 31u) == 0u) {
                    st = ensure_act_q8();
                    if (!st) return st;
                    dim3 grd(p.FF >> 5u, gy_exps, 1u);
                    si::gpu::k_moe_grouped_gate_up_h2048_msmall_q8out<RAD_GG_Q6_K, RAD_GG_Q6_K>
                        <<<grd, 1024u, 0, stream_->handle()>>>(
                            x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(gate_exps.native_handle()),
                            static_cast<const uint8_t*>(up_exps.native_handle()),
                            act_q8_ptr, p.FF, p.top_k, g_rb, g_eb, g_rb, g_eb, p.gelu ? 1u : 0u, act_exp_ptr);
                    act_q8_ready = true;
                } else if (p.M <= 8u) {
                    dim3 grd((p.FF + 3u) / 4u, gy_exps, 1u);
                    si::gpu::k_moe_grouped_gate_up_h2048_msmall<RAD_GG_Q6_K, RAD_GG_Q6_K>
                        <<<grd, 128u, 0, stream_->handle()>>>(
                            x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(gate_exps.native_handle()),
                            static_cast<const uint8_t*>(up_exps.native_handle()),
                            act_ptr, p.FF, p.top_k, g_rb, g_eb, g_rb, g_eb, p.gelu ? 1u : 0u, act_exp_ptr);
                } else {
                    dim3 grd((p.FF + 7u) / 8u, gy_exps, 1u);
                    si::gpu::k_moe_grouped_gate_up_mixed_h2048<RAD_GG_Q6_K, RAD_GG_Q6_K>
                        <<<grd, 256u, 0, stream_->handle()>>>(
                            x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(gate_exps.native_handle()),
                            static_cast<const uint8_t*>(up_exps.native_handle()),
                            act_ptr, p.FF, p.top_k, g_rb, g_eb, g_rb, g_eb, p.gelu ? 1u : 0u, act_exp_ptr);
                }
            } else if (p.H == 2048u && p.gate_dtype == DType::Q6_K && p.up_dtype == DType::Q8_0) {
                const std::size_t g_rb = dtype_nbytes(DType::Q6_K, 2048u);
                const std::size_t g_eb = static_cast<std::size_t>(p.FF) * g_rb;
                const std::size_t u_rb = dtype_nbytes(DType::Q8_0, 2048u);
                const std::size_t u_eb = static_cast<std::size_t>(p.FF) * u_rb;
                if (p.M <= 8u && want_act_q8 && (p.FF & 31u) == 0u) {
                    st = ensure_act_q8();
                    if (!st) return st;
                    dim3 grd(p.FF >> 5u, gy_exps, 1u);
                    si::gpu::k_moe_grouped_gate_up_h2048_msmall_q8out<RAD_GG_Q6_K, RAD_GG_Q8_0>
                        <<<grd, 1024u, 0, stream_->handle()>>>(
                            x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(gate_exps.native_handle()),
                            static_cast<const uint8_t*>(up_exps.native_handle()),
                            act_q8_ptr, p.FF, p.top_k, g_rb, g_eb, u_rb, u_eb, p.gelu ? 1u : 0u, act_exp_ptr);
                    act_q8_ready = true;
                } else if (p.M <= 8u) {
                    dim3 grd((p.FF + 3u) / 4u, gy_exps, 1u);
                    si::gpu::k_moe_grouped_gate_up_h2048_msmall<RAD_GG_Q6_K, RAD_GG_Q8_0>
                        <<<grd, 128u, 0, stream_->handle()>>>(
                            x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(gate_exps.native_handle()),
                            static_cast<const uint8_t*>(up_exps.native_handle()),
                            act_ptr, p.FF, p.top_k, g_rb, g_eb, u_rb, u_eb, p.gelu ? 1u : 0u, act_exp_ptr);
                } else {
                    dim3 grd((p.FF + 7u) / 8u, gy_exps, 1u);
                    si::gpu::k_moe_grouped_gate_up_mixed_h2048<RAD_GG_Q6_K, RAD_GG_Q8_0>
                        <<<grd, 256u, 0, stream_->handle()>>>(
                            x_q8_ptr, exp_off_ptr, sp_ptr,
                            static_cast<const uint8_t*>(gate_exps.native_handle()),
                            static_cast<const uint8_t*>(up_exps.native_handle()),
                            act_ptr, p.FF, p.top_k, g_rb, g_eb, u_rb, u_eb, p.gelu ? 1u : 0u, act_exp_ptr);
                }
            } else if (is_iq2_wmma_rdna3) {
                const uint32_t x_pairs = (p.M * p.H) >> 1u;
                const std::size_t xf16_b = static_cast<std::size_t>(x_pairs) * sizeof(uint32_t);
                uint32_t* x_f16x2 = nullptr;
                if (x.domain() == MemDomain::DeviceLocal && x.native_handle() != out.native_handle()) {
                    if (PreqSlot* xs = preq_find(x.native_handle(), p.M, p.H, 3u)) {
                        x_f16x2 = static_cast<uint32_t*>(xs->buf->native_handle());
                    }
                }
                if (!x_f16x2) {
                    if (!moe_x_f16_ || moe_x_f16_->size_bytes() < xf16_b) {
                        auto qb = allocate(xf16_b, MemDomain::DeviceLocal);
                        if (!qb) return qb.status();
                        moe_x_f16_ = std::move(*qb);
                    }
                    x_f16x2 = static_cast<uint32_t*>(moe_x_f16_->native_handle());
                    hipLaunchKernelGGL(si::gpu::k_f32_to_f16_vec2, dim3((x_pairs + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                                       static_cast<const float*>(x.native_handle()), x_f16x2, x_pairs);
                }
                const std::size_t g_rb = dtype_nbytes(p.gate_dtype, p.H);
                const std::size_t g_eb = static_cast<std::size_t>(p.FF) * g_rb;
                auto* act_fp16 = reinterpret_cast<__fp16*>(act_ptr);
                dim3 grd((p.FF + 127u) / 128u, gy_exps, 1u);
                auto launch_gu_wmma = [&]<int T>() {
                    si::gpu::k_moe_grouped_gate_up_act_ggml_wmma_rdna3<T, T><<<grd, dim3(256u), 0, stream_->handle()>>>(
                        reinterpret_cast<const uint4*>(x_f16x2), exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_fp16, p.H, p.FF, p.top_k, g_rb, g_eb, g_rb, g_eb, p.gelu ? 1u : 0u, act_exp_ptr);
                };
                if (g_rad == RAD_GG_IQ2_XS)      launch_gu_wmma.template operator()<RAD_GG_IQ2_XS>();
                else if (g_rad == RAD_GG_IQ2_S)  launch_gu_wmma.template operator()<RAD_GG_IQ2_S>();
                else                             launch_gu_wmma.template operator()<RAD_GG_IQ2_XXS>();
                act_q8_ready = true;
            } else if (is_h2048_iq2_same) {
                const std::size_t g_rb = dtype_nbytes(p.gate_dtype, 2048u);
                const std::size_t g_eb = static_cast<std::size_t>(p.FF) * g_rb;
                auto launch_h2048_iq2 = [&]<int T>() -> Status {
                    if (p.M <= 8u && want_act_q8 && (p.FF & 31u) == 0u) {
                        Status s_q8 = ensure_act_q8();
                        if (!s_q8) return s_q8;
                        dim3 grd(p.FF >> 5u, gy_exps, 1u);
                        si::gpu::k_moe_grouped_gate_up_h2048_msmall_q8out<T, T>
                            <<<grd, 1024u, 0, stream_->handle()>>>(
                                x_q8_ptr, exp_off_ptr, sp_ptr,
                                static_cast<const uint8_t*>(gate_exps.native_handle()),
                                static_cast<const uint8_t*>(up_exps.native_handle()),
                                act_q8_ptr, p.FF, p.top_k, g_rb, g_eb, g_rb, g_eb, p.gelu ? 1u : 0u, act_exp_ptr);
                        act_q8_ready = true;
                    } else if (p.M <= 8u) {
                        dim3 grd((p.FF + 3u) / 4u, gy_exps, 1u);
                        si::gpu::k_moe_grouped_gate_up_h2048_msmall<T, T>
                            <<<grd, 128u, 0, stream_->handle()>>>(
                                x_q8_ptr, exp_off_ptr, sp_ptr,
                                static_cast<const uint8_t*>(gate_exps.native_handle()),
                                static_cast<const uint8_t*>(up_exps.native_handle()),
                                act_ptr, p.FF, p.top_k, g_rb, g_eb, g_rb, g_eb, p.gelu ? 1u : 0u, act_exp_ptr);
                    } else {
                        dim3 grd((p.FF + 7u) / 8u, gy_exps, 1u);
                        si::gpu::k_moe_grouped_gate_up_mixed_h2048<T, T>
                            <<<grd, 256u, 0, stream_->handle()>>>(
                                x_q8_ptr, exp_off_ptr, sp_ptr,
                                static_cast<const uint8_t*>(gate_exps.native_handle()),
                                static_cast<const uint8_t*>(up_exps.native_handle()),
                                act_ptr, p.FF, p.top_k, g_rb, g_eb, g_rb, g_eb, p.gelu ? 1u : 0u, act_exp_ptr);
                    }
                    return Status::ok();
                };
                if (g_rad == RAD_GG_IQ2_XS)       st = launch_h2048_iq2.template operator()<RAD_GG_IQ2_XS>();
                else if (g_rad == RAD_GG_IQ2_S)   st = launch_h2048_iq2.template operator()<RAD_GG_IQ2_S>();
                else                              st = launch_h2048_iq2.template operator()<RAD_GG_IQ2_XXS>();
                if (!st) return st;
            } else if (is_nvfp4_split_gated) {
                uint32_t* x_f16x2 = nullptr;
                if (x.domain() == MemDomain::DeviceLocal && x.native_handle() != out.native_handle()) {
                    if (PreqSlot* xs = preq_find(x.native_handle(), p.M, p.H, 3u)) {
                        x_f16x2 = static_cast<uint32_t*>(xs->buf->native_handle());
                    }
                }
                if (!x_f16x2) {
                    const uint32_t x_pairs = (p.M * p.H) >> 1u;
                    const std::size_t xf16_b = static_cast<std::size_t>(x_pairs) * sizeof(uint32_t);
                    if (!moe_x_f16_ || moe_x_f16_->size_bytes() < xf16_b) {
                        auto qb = allocate(xf16_b, MemDomain::DeviceLocal);
                        if (!qb) return qb.status();
                        moe_x_f16_ = std::move(*qb);
                    }
                    x_f16x2 = static_cast<uint32_t*>(moe_x_f16_->native_handle());
                    hipLaunchKernelGGL(si::gpu::k_f32_to_f16_vec2, dim3((x_pairs + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                                       static_cast<const float*>(x.native_handle()), x_f16x2, x_pairs);
                }
                auto* act_fp16 = reinterpret_cast<__fp16*>(act_ptr);
                dim3 grd((p.FF + 3u) / 4u, gy_exps, 1u);
                hipLaunchKernelGGL(si::gpu::k_moe_grouped_gate_up_act_nvfp4_split_fdot2_rdna3, grd, dim3(128u), 0, stream_->handle(),
                                   reinterpret_cast<const uint4*>(x_f16x2), exp_off_ptr, sp_ptr,
                                   static_cast<const uint8_t*>(gate_exps.native_handle()),
                                   static_cast<const uint8_t*>(up_exps.native_handle()),
                                   act_fp16, p.H, p.FF, p.top_k, p.gelu ? 1u : 0u, act_exp_ptr);
            } else if (is_nvfp4_gated) {
                const std::size_t rb = dtype_nbytes(DType::NVFP4, p.H);
                const std::size_t eb = static_cast<std::size_t>(p.FF) * rb;
                const int32_t* sm_g = expert_slot_map ? static_cast<const int32_t*>(expert_slot_map->native_handle()) : nullptr;
                const uint8_t* h_g = host_gate_exps ? static_cast<const uint8_t*>(host_gate_exps->native_handle()) : nullptr;
                const uint8_t* h_u = host_up_exps ? static_cast<const uint8_t*>(host_up_exps->native_handle()) : nullptr;
                if (mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma) {
                    const uint32_t x_pairs = (p.M * p.H) >> 1u;
                    const std::size_t xf16_b = static_cast<std::size_t>(x_pairs) * sizeof(uint32_t);
                    if (!moe_x_f16_ || moe_x_f16_->size_bytes() < xf16_b) {
                        auto qb = allocate(xf16_b, MemDomain::DeviceLocal);
                        if (!qb) return qb.status();
                        moe_x_f16_ = std::move(*qb);
                    }
                    auto* x_f16x2 = static_cast<uint32_t*>(moe_x_f16_->native_handle());
                    hipLaunchKernelGGL(si::gpu::k_f32_to_f16_vec2, dim3((x_pairs + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                                       static_cast<const float*>(x.native_handle()), x_f16x2, x_pairs);
                    auto* act_fp16 = reinterpret_cast<__fp16*>(act_ptr);
                    if (p.M >= 32u) {
                        dim3 grd((p.FF + 63u) / 64u, gy_exps, 1u);
                        hipLaunchKernelGGL(si::gpu::k_moe_grouped_gate_up_act_nvfp4_wmma_rdna3, grd, dim3(128u), 0, stream_->handle(),
                                           reinterpret_cast<const uint4*>(x_f16x2), exp_off_ptr, sp_ptr,
                                           static_cast<const uint8_t*>(gate_exps.native_handle()),
                                           static_cast<const uint8_t*>(up_exps.native_handle()),
                                           act_fp16, p.H, p.FF, p.top_k, rb, eb, p.gelu ? 1u : 0u,
                                           sm_g, act_exp_ptr, h_g, h_u);
                    } else {
                        dim3 grd((p.FF + 3u) / 4u, gy_exps, 1u);
                        hipLaunchKernelGGL(si::gpu::k_moe_grouped_gate_up_act_nvfp4_fdot2_rdna3, grd, dim3(128u), 0, stream_->handle(),
                                           reinterpret_cast<const uint4*>(x_f16x2), exp_off_ptr, sp_ptr,
                                           static_cast<const uint8_t*>(gate_exps.native_handle()),
                                           static_cast<const uint8_t*>(up_exps.native_handle()),
                                           act_fp16, p.H, p.FF, p.top_k, rb, eb, p.gelu ? 1u : 0u,
                                           sm_g, act_exp_ptr, h_g, h_u);
                    }
                } else {
                    dim3 grd((p.FF + 3u) / 4u, gy_exps, 1u);
                    hipLaunchKernelGGL(si::gpu::k_moe_grouped_gate_up_act_nvfp4, grd, dim3(128u), 0, stream_->handle(),
                                       static_cast<const float*>(x.native_handle()), exp_off_ptr, sp_ptr,
                                       static_cast<const uint8_t*>(gate_exps.native_handle()),
                                       static_cast<const uint8_t*>(up_exps.native_handle()),
                                       act_ptr, p.H, p.FF, p.top_k, rb, eb, p.gelu ? 1u : 0u,
                                       sm_g, act_exp_ptr, h_g, h_u);
                }
            } else if (p.gate_dtype == p.up_dtype) {
                if (!si::gpu::launch_moe_grouped_gate_up_act(
                        p.gate_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, eff_E, p.H, p.FF, p.top_k, p.gelu)) {
                    return Status::unimplemented("hip grouped MoE unsupported gate/up dtype");
                }
            } else if (p.H == 2048u && p.gate_dtype == DType::IQ3_XXS && p.up_dtype == DType::IQ4_XS) {
                const std::size_t g_rb = dtype_nbytes(DType::IQ3_XXS, 2048u);
                const std::size_t g_eb = static_cast<std::size_t>(p.FF) * g_rb;
                const std::size_t u_rb = dtype_nbytes(DType::IQ4_XS, 2048u);
                const std::size_t u_eb = static_cast<std::size_t>(p.FF) * u_rb;
                dim3 grd((p.FF + 7u) / 8u, p.num_experts, 1u);
                si::gpu::k_moe_grouped_gate_up_mixed_h2048<RAD_GG_IQ3_XXS, RAD_GG_IQ4_XS>
                    <<<grd, 256u, 0, stream_->handle()>>>(
                        x_q8_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, p.FF, p.top_k, g_rb, g_eb, u_rb, u_eb, p.gelu ? 1u : 0u);
            } else {
                if (!moe_gate_tmp_ || moe_gate_tmp_->size_bytes() < act_bytes) {
                    auto b = allocate(act_bytes, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    moe_gate_tmp_ = std::move(*b);
                }
                auto* g_ptr = static_cast<float*>(moe_gate_tmp_->native_handle());
                if (!si::gpu::launch_moe_grouped_single_proj(
                        p.gate_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(gate_exps.native_handle()),
                        g_ptr, nullptr, p.num_experts, p.H, p.FF, p.top_k, false, false)) {
                    return Status::unimplemented("hip grouped MoE unsupported gate dtype");
                }
                st = check_launch();
                if (!st) return st;
                if (!si::gpu::launch_moe_grouped_single_proj(
                        p.up_dtype, stream_->handle(), x_q8_ptr, exp_off_ptr, sp_ptr,
                        static_cast<const uint8_t*>(up_exps.native_handle()),
                        act_ptr, g_ptr, p.num_experts, p.H, p.FF, p.top_k, true, p.gelu)) {
                    return Status::unimplemented("hip grouped MoE unsupported up dtype");
                }
            }
            st = check_launch();
            if (!st) return st;

            if (want_act_q8 && !act_q8_ready) {
                st = ensure_act_q8();
                if (!st) return st;
                const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
                hipLaunchKernelGGL(si::gpu::k_quantize_q8_1, dim3((slabs + 3u) / 4u), dim3(128u), 0, stream_->handle(),
                                   act_ptr, act_q8_ptr, slabs);
                st = check_launch();
                if (!st) return st;
            }

            if (!fuse_topk_group && !p.accumulate_out) {
                (void)hipMemsetAsync(out.native_handle(), 0,
                                     static_cast<std::size_t>(p.M) * p.H * sizeof(float),
                                     stream_->handle());
            }
            const int32_t* sm_dn = expert_slot_map ? static_cast<const int32_t*>(expert_slot_map->native_handle()) : nullptr;
            const uint8_t* h_dn_ptr = host_down_exps ? static_cast<const uint8_t*>(host_down_exps->native_handle()) : nullptr;
            if (use_split_mx && p.down_dtype == DType::MXFP4) {
                const std::size_t d_rb = dtype_nbytes(DType::MXFP4, p.FF);
                const std::size_t d_eb = static_cast<std::size_t>(p.H) * d_rb;
                dim3 grd((p.H + 3u) / 4u, gy_exps, 1u);
                hipLaunchKernelGGL(si::gpu::k_moe_grouped_down_mxfp4_split_rdna3, grd, dim3(128u), 0, stream_->handle(),
                                   act_half_ptr, act_mask_ptr, exp_off_ptr, sp_ptr, top_w,
                                   static_cast<const uint8_t*>(down_exps.native_handle()),
                                   static_cast<float*>(out.native_handle()),
                                   p.H, p.FF, p.top_k, d_eb, sm_dn, act_exp_ptr);
            } else if (is_iq2_wmma_rdna3) {
                const std::size_t d_rb = dtype_nbytes(p.down_dtype, p.FF);
                const std::size_t d_eb = static_cast<std::size_t>(p.H) * d_rb;
                const uint32_t dn_tiles = (p.H + 127u) / 128u;
                dim3 grd(std::min(dn_tiles, 4u), gy_exps, 1u);
                auto launch_dn_wmma = [&]<int T>() {
                    si::gpu::k_moe_grouped_down_scatter_ggml_wmma_rdna3<T><<<grd, dim3(256u), 0, stream_->handle()>>>(
                        reinterpret_cast<const uint4*>(act_ptr), exp_off_ptr, sp_ptr, top_w,
                        static_cast<const uint8_t*>(down_exps.native_handle()),
                        static_cast<float*>(out.native_handle()),
                        p.H, p.FF, p.top_k, d_rb, d_eb, act_exp_ptr);
                };
                if (d_rad == RAD_GG_IQ2_S)        launch_dn_wmma.template operator()<RAD_GG_IQ2_S>();
                else if (d_rad == RAD_GG_IQ3_XXS) launch_dn_wmma.template operator()<RAD_GG_IQ3_XXS>();
                else if (d_rad == RAD_GG_IQ2_XS)  launch_dn_wmma.template operator()<RAD_GG_IQ2_XS>();
                else                              launch_dn_wmma.template operator()<RAD_GG_IQ2_XXS>();
            } else if (is_nvfp4_split_gated) {
                dim3 grd((p.H + 3u) / 4u, gy_exps, 1u);
                hipLaunchKernelGGL(si::gpu::k_moe_grouped_down_scatter_nvfp4_split_fdot2_rdna3, grd, dim3(128u), 0, stream_->handle(),
                                   reinterpret_cast<const uint4*>(act_ptr), exp_off_ptr, sp_ptr, top_w,
                                   static_cast<const uint8_t*>(down_exps.native_handle()),
                                   static_cast<float*>(out.native_handle()),
                                   p.H, p.FF, p.top_k, act_exp_ptr);
            } else if (p.down_dtype == DType::NVFP4 && (p.FF & 63u) == 0u) {
                const std::size_t d_rb = dtype_nbytes(DType::NVFP4, p.FF);
                const std::size_t d_eb = static_cast<std::size_t>(p.H) * d_rb;
                if (is_nvfp4_gated && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma) {
                    if (p.M >= 32u) {
                        dim3 grd((p.H + 63u) / 64u, gy_exps, 1u);
                        hipLaunchKernelGGL(si::gpu::k_moe_grouped_down_scatter_nvfp4_wmma_rdna3, grd, dim3(128u), 0, stream_->handle(),
                                           reinterpret_cast<const uint4*>(act_ptr), exp_off_ptr, sp_ptr, top_w,
                                           static_cast<const uint8_t*>(down_exps.native_handle()),
                                           static_cast<float*>(out.native_handle()),
                                           p.H, p.FF, p.top_k, d_rb, d_eb, sm_dn, act_exp_ptr, h_dn_ptr);
                    } else {
                        dim3 grd((p.H + 3u) / 4u, gy_exps, 1u);
                        hipLaunchKernelGGL(si::gpu::k_moe_grouped_down_scatter_nvfp4_fdot2_rdna3, grd, dim3(128u), 0, stream_->handle(),
                                           reinterpret_cast<const uint4*>(act_ptr), exp_off_ptr, sp_ptr, top_w,
                                           static_cast<const uint8_t*>(down_exps.native_handle()),
                                           static_cast<float*>(out.native_handle()),
                                           p.H, p.FF, p.top_k, d_rb, d_eb, sm_dn, act_exp_ptr, h_dn_ptr);
                    }
                } else {
                    dim3 grd((p.H + 3u) / 4u, gy_exps, 1u);
                    hipLaunchKernelGGL(si::gpu::k_moe_grouped_down_scatter_nvfp4, grd, dim3(128u), 0, stream_->handle(),
                                       act_ptr, exp_off_ptr, sp_ptr, top_w,
                                       static_cast<const uint8_t*>(down_exps.native_handle()),
                                       static_cast<float*>(out.native_handle()),
                                       p.H, p.FF, p.top_k, d_rb, d_eb, sm_dn, act_exp_ptr, h_dn_ptr);
                }
            } else if (p.down_dtype == DType::MXFP4 && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma) {
                const std::size_t d_rb = dtype_nbytes(DType::MXFP4, p.FF);
                const std::size_t d_eb = static_cast<std::size_t>(p.H) * d_rb;
                dim3 grd((p.H + 3u) / 4u, gy_exps, 1u);
                hipLaunchKernelGGL(si::gpu::k_moe_grouped_down_mxfp4_rdna3, grd, dim3(128u), 0, stream_->handle(),
                                   act_ptr, exp_off_ptr, sp_ptr, top_w,
                                   static_cast<const uint8_t*>(down_exps.native_handle()),
                                   static_cast<float*>(out.native_handle()),
                                   p.H, p.FF, p.top_k, d_rb, d_eb, sm_dn, act_exp_ptr, h_dn_ptr);
            } else if (!si::gpu::launch_moe_grouped_down_scatter(
                    p.down_dtype, stream_->handle(), act_q8_ptr, exp_off_ptr, sp_ptr, top_w,
                    static_cast<const uint8_t*>(down_exps.native_handle()),
                    static_cast<float*>(out.native_handle()),
                    eff_E, p.H, p.FF, p.top_k, sm_dn, act_exp_ptr, gy_exps)) {
                return Status::unimplemented("hip grouped MoE unsupported down dtype");
            }
            st = check_launch();
            if (!st) return st;
            if (want_shexp && x_q8_ptr) {
                const std::size_t sa_bytes = static_cast<std::size_t>(p.M) * p.shexp_ff * sizeof(float);
                if (!shexp_act_ || shexp_act_->size_bytes() < sa_bytes) {
                    auto b = allocate(sa_bytes, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    shexp_act_ = std::move(*b);
                }
                if (!shexp_scale_) {
                    auto b = allocate(64u, MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    shexp_scale_ = std::move(*b);
                }
                auto* sa_ptr = static_cast<float*>(shexp_act_->native_handle());
                auto* sc_ptr = static_cast<float*>(shexp_scale_->native_handle());
                const std::size_t gu_rb = dtype_nbytes(DType::Q8_0, p.H);
                const std::size_t dn_rb = dtype_nbytes(DType::Q8_0, p.shexp_ff);
                if (p.M >= 2u && p.M <= 8u && p.shexp_ff <= 512u) {
                    if (p.M >= 2u && p.M <= 6u) {
                        auto launch_sh4w = [&]<uint32_t MF>() {
                            si::gpu::k_shexp_gu_silu_sg_q8_0_msmall_4w<MF><<<dim3(p.shexp_ff + 1u), dim3(128u), 0, stream_->handle()>>>(
                                x_q8_ptr, static_cast<const float*>(x.native_handle()),
                                static_cast<const uint8_t*>(shexp_gate->native_handle()),
                                static_cast<const uint8_t*>(shexp_up->native_handle()),
                                shexp_gate_inp ? static_cast<const float*>(shexp_gate_inp->native_handle()) : nullptr,
                                sa_ptr, sc_ptr, p.H, p.shexp_ff, gu_rb, p.gelu ? 1u : 0u);
                        };
                        if (p.M == 2u) launch_sh4w.template operator()<2u>();
                        else if (p.M == 3u) launch_sh4w.template operator()<3u>();
                        else if (p.M == 4u) launch_sh4w.template operator()<4u>();
                        else if (p.M == 5u) launch_sh4w.template operator()<5u>();
                        else launch_sh4w.template operator()<6u>();
                    } else {
                        hipLaunchKernelGGL(si::gpu::k_shexp_gu_silu_sg_q8_0_msmall,
                                           dim3(((p.shexp_ff + 1u) / 2u) + 1u), dim3(64u), 0, stream_->handle(),
                                           x_q8_ptr, static_cast<const float*>(x.native_handle()),
                                           static_cast<const uint8_t*>(shexp_gate->native_handle()),
                                           static_cast<const uint8_t*>(shexp_up->native_handle()),
                                           shexp_gate_inp ? static_cast<const float*>(shexp_gate_inp->native_handle()) : nullptr,
                                           sa_ptr, sc_ptr, p.M, p.H, p.shexp_ff, gu_rb, p.gelu ? 1u : 0u);
                    }
                    st = check_launch();
                    if (!st) return st;
                    if (p.M >= 2u && p.M <= 6u && p.shexp_ff == 256u) {
                        auto launch_shdn = [&]<uint32_t MF>() {
                            si::gpu::k_shexp_down_add_q8_0_msmall_sff256<MF><<<dim3((p.H + 15u) / 16u), dim3(256u), 0, stream_->handle()>>>(
                                sa_ptr, sc_ptr, static_cast<const uint8_t*>(shexp_down->native_handle()),
                                static_cast<float*>(out.native_handle()), p.H, dn_rb);
                        };
                        if (p.M == 2u) launch_shdn.template operator()<2u>();
                        else if (p.M == 3u) launch_shdn.template operator()<3u>();
                        else if (p.M == 4u) launch_shdn.template operator()<4u>();
                        else if (p.M == 5u) launch_shdn.template operator()<5u>();
                        else launch_shdn.template operator()<6u>();
                    } else {
                        hipLaunchKernelGGL(si::gpu::k_shexp_down_add_q8_0_msmall,
                                           dim3((p.H + 7u) / 8u), dim3(256u), 0, stream_->handle(),
                                           sa_ptr, sc_ptr, static_cast<const uint8_t*>(shexp_down->native_handle()),
                                           static_cast<float*>(out.native_handle()), p.M, p.H, p.shexp_ff, dn_rb);
                    }
                } else {
                    hipLaunchKernelGGL(si::gpu::k_shexp_gu_silu_sg_q8_0_m1,
                                       dim3(((p.shexp_ff + 1u) / 2u) + 1u, p.M), dim3(64u), 0, stream_->handle(),
                                       x_q8_ptr, static_cast<const float*>(x.native_handle()),
                                       static_cast<const uint8_t*>(shexp_gate->native_handle()),
                                       static_cast<const uint8_t*>(shexp_up->native_handle()),
                                       shexp_gate_inp ? static_cast<const float*>(shexp_gate_inp->native_handle()) : nullptr,
                                       sa_ptr, sc_ptr, p.H, p.shexp_ff, gu_rb, p.gelu ? 1u : 0u);
                    st = check_launch();
                    if (!st) return st;
                    hipLaunchKernelGGL(si::gpu::k_shexp_down_add_q8_0_m1,
                                       dim3((p.H + 7u) / 8u, p.M), dim3(256u), 0, stream_->handle(),
                                       sa_ptr, sc_ptr, static_cast<const uint8_t*>(shexp_down->native_handle()),
                                       static_cast<float*>(out.native_handle()), p.H, p.shexp_ff, dn_rb);
                }
                return check_launch();
            }
            return Status::ok();
        }

        const int32_t* sm_ung = expert_slot_map ? static_cast<const int32_t*>(expert_slot_map->native_handle()) : nullptr;
        const uint8_t* h_g_ung  = host_gate_exps ? static_cast<const uint8_t*>(host_gate_exps->native_handle()) : nullptr;
        const uint8_t* h_up_ung = host_up_exps ? static_cast<const uint8_t*>(host_up_exps->native_handle()) : nullptr;
        const uint8_t* h_dn_ung = host_down_exps ? static_cast<const uint8_t*>(host_down_exps->native_handle()) : nullptr;
        if (is_nvfp4_split_gated) {
            uint32_t* x_f16x2 = nullptr;
            if (x.domain() == MemDomain::DeviceLocal && x.native_handle() != out.native_handle()) {
                if (PreqSlot* xs = preq_find(x.native_handle(), p.M, p.H, 3u)) {
                    x_f16x2 = static_cast<uint32_t*>(xs->buf->native_handle());
                }
            }
            if (!x_f16x2) {
                const uint32_t x_pairs = (p.M * p.H) >> 1u;
                const std::size_t xf16_b = static_cast<std::size_t>(x_pairs) * sizeof(uint32_t);
                if (!moe_x_f16_ || moe_x_f16_->size_bytes() < xf16_b) {
                    auto qb = allocate(xf16_b, MemDomain::DeviceLocal);
                    if (!qb) return qb.status();
                    moe_x_f16_ = std::move(*qb);
                }
                x_f16x2 = static_cast<uint32_t*>(moe_x_f16_->native_handle());
                hipLaunchKernelGGL(si::gpu::k_f32_to_f16_vec2, dim3((x_pairs + 255u) / 256u), dim3(256u), 0, stream_->handle(),
                                   static_cast<const float*>(x.native_handle()), x_f16x2, x_pairs);
            }
            auto* act_fp16 = reinterpret_cast<__fp16*>(act_ptr);
            hipLaunchKernelGGL(si::gpu::k_moe_gate_up_act_nvfp4_split_rdna3,
                               dim3((p.FF + 3u) / 4u, p.top_k, p.M), dim3(128u), 0, stream_->handle(),
                               reinterpret_cast<const uint4*>(x_f16x2), top_ids,
                               static_cast<const uint8_t*>(gate_exps.native_handle()),
                               static_cast<const uint8_t*>(up_exps.native_handle()),
                               act_fp16, p.M, p.H, p.FF, p.top_k, p.gelu ? 1u : 0u);
            st = check_launch();
            if (!st) return st;
            hipLaunchKernelGGL(si::gpu::k_moe_down_reduce_nvfp4_split_rdna3,
                               dim3((p.H + 3u) / 4u, p.M), dim3(128u), 0, stream_->handle(),
                               act_fp16, top_ids, top_w,
                               static_cast<const uint8_t*>(down_exps.native_handle()),
                               static_cast<float*>(out.native_handle()),
                               p.M, p.H, p.FF, p.top_k);
            return check_launch();
        }
        if (is_nvfp4_gated && mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma) {
            const std::size_t gu_rb = dtype_nbytes(DType::NVFP4, p.H);
            const std::size_t gu_eb = static_cast<std::size_t>(p.FF) * gu_rb;
            const std::size_t dn_rb = dtype_nbytes(DType::NVFP4, p.FF);
            const std::size_t dn_eb = static_cast<std::size_t>(p.H) * dn_rb;
            auto* act_fp16 = reinterpret_cast<__fp16*>(act_ptr);
            hipLaunchKernelGGL(si::gpu::k_moe_gate_up_act_nvfp4_rdna3_2r,
                               dim3((p.FF + 7u) / 8u, p.top_k, p.M), dim3(128u), 0, stream_->handle(),
                               static_cast<const float*>(x.native_handle()), top_ids,
                               static_cast<const uint8_t*>(gate_exps.native_handle()),
                               static_cast<const uint8_t*>(up_exps.native_handle()),
                               act_fp16, p.M, p.H, p.FF, p.top_k, gu_rb, gu_eb, p.gelu ? 1u : 0u,
                               sm_ung, h_g_ung, h_up_ung);
            st = check_launch();
            if (!st) return st;
            hipLaunchKernelGGL(si::gpu::k_moe_down_reduce_nvfp4_rdna3_2r,
                               dim3((p.H + 7u) / 8u, p.M), dim3(128u), 0, stream_->handle(),
                               act_fp16, top_ids, top_w,
                               static_cast<const uint8_t*>(down_exps.native_handle()),
                               static_cast<float*>(out.native_handle()),
                               p.M, p.H, p.FF, p.top_k, dn_rb, dn_eb, sm_ung, h_dn_ung);
            return check_launch();
        }
        if (p.non_gated) {
            if (!si::gpu::launch_moe_up_relu_sqr(p.up_dtype, stream_->handle(),
                                                 static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                                 top_ids, static_cast<const uint8_t*>(up_exps.native_handle()),
                                                 act_ptr, p.M, p.H, p.FF, p.top_k, p.relu_clamp, sm_ung, h_up_ung)) {
                return Status::unimplemented("hip op_moe_fused_ffn unsupported non-gated up dtype");
            }
        } else if (p.gate_dtype == p.up_dtype) {
            if (!si::gpu::launch_moe_gate_up_act(p.gate_dtype, stream_->handle(),
                                                 static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                                 top_ids,
                                                 static_cast<const uint8_t*>(gate_exps.native_handle()),
                                                 static_cast<const uint8_t*>(up_exps.native_handle()),
                                                 act_ptr, p.M, p.H, p.FF, p.top_k, p.gelu,
                                                 sm_ung, h_g_ung, h_up_ung)) {
                return Status::unimplemented("hip op_moe_fused_ffn unsupported gate/up dtype");
            }
        } else if (p.gate_dtype == DType::Q6_K && p.up_dtype == DType::Q8_0 && (p.H & 31u) == 0u) {
            const std::size_t g_rb = dtype_nbytes(DType::Q6_K, p.H);
            const std::size_t g_eb = static_cast<std::size_t>(p.FF) * g_rb;
            const std::size_t u_rb = dtype_nbytes(DType::Q8_0, p.H);
            const std::size_t u_eb = static_cast<std::size_t>(p.FF) * u_rb;
            const dim3 grd((p.FF + 3u) / 4u, p.top_k, p.M);
            si::gpu::k_moe_gate_up_act_mixed_ggml<RAD_GG_Q6_K, RAD_GG_Q8_0>
                <<<grd, 128u, 0, stream_->handle()>>>(
                    static_cast<const float*>(x.native_handle()), x_q8_ptr, top_ids,
                    static_cast<const uint8_t*>(gate_exps.native_handle()),
                    static_cast<const uint8_t*>(up_exps.native_handle()),
                    act_ptr, p.M, p.H, p.FF, p.top_k, g_rb, g_eb, u_rb, u_eb, p.gelu ? 1u : 0u);
        } else {
            if (!moe_gate_tmp_ || moe_gate_tmp_->size_bytes() < act_bytes) {
                auto b = allocate(act_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                moe_gate_tmp_ = std::move(*b);
            }
            auto* g_ptr = static_cast<float*>(moe_gate_tmp_->native_handle());
            if (!si::gpu::launch_moe_single_proj(p.gate_dtype, stream_->handle(),
                                                 static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                                 top_ids,
                                                 static_cast<const uint8_t*>(gate_exps.native_handle()),
                                                 g_ptr, nullptr, p.M, p.H, p.FF, p.top_k, false, false)) {
                return Status::unimplemented("hip op_moe_fused_ffn unsupported gate dtype");
            }
            st = check_launch();
            if (!st) return st;
            if (!si::gpu::launch_moe_single_proj(p.up_dtype, stream_->handle(),
                                                 static_cast<const float*>(x.native_handle()), x_q8_ptr,
                                                 top_ids,
                                                 static_cast<const uint8_t*>(up_exps.native_handle()),
                                                 act_ptr, g_ptr, p.M, p.H, p.FF, p.top_k, true, p.gelu)) {
                return Status::unimplemented("hip op_moe_fused_ffn unsupported up dtype");
            }
        }
        st = check_launch();
        if (!st) return st;

        RadGgmlQ8_1* act_q8_ptr = nullptr;
        if (uses_q8_1(p.down_dtype, d_rad) && (p.FF & 31u) == 0u) {
            const uint32_t slabs = p.M * p.top_k * (p.FF >> 5u);
            const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
            if (!moe_q8_act_ || moe_q8_act_->size_bytes() < q8_b) {
                auto b = allocate(q8_b, MemDomain::DeviceLocal);
                if (b) moe_q8_act_ = std::move(*b);
            }
            if (moe_q8_act_) {
                act_q8_ptr = static_cast<RadGgmlQ8_1*>(moe_q8_act_->native_handle());
                hipLaunchKernelGGL(si::gpu::k_quantize_q8_1, dim3((slabs + 3u) / 4u), dim3(128u), 0, stream_->handle(),
                                   act_ptr, act_q8_ptr, slabs);
            }
        }

        if (!si::gpu::launch_moe_down_reduce(p.down_dtype, stream_->handle(),
                                             act_ptr, act_q8_ptr, top_ids, top_w,
                                             static_cast<const uint8_t*>(down_exps.native_handle()),
                                             static_cast<float*>(out.native_handle()),
                                             p.M, p.H, p.FF, p.top_k, sm_ung, h_dn_ung)) {
            return Status::unimplemented("hip op_moe_fused_ffn unsupported down dtype");
        }
        st = check_launch();
        if (!st) return st;

        if (want_shexp && x_q8_ptr) {
            const std::size_t sa_bytes = static_cast<std::size_t>(p.M) * p.shexp_ff * sizeof(float);
            if (!shexp_act_ || shexp_act_->size_bytes() < sa_bytes) {
                auto b = allocate(sa_bytes, MemDomain::DeviceLocal);
                if (!b) return b.status();
                shexp_act_ = std::move(*b);
            }
            if (!shexp_scale_) {
                auto b = allocate(64u, MemDomain::DeviceLocal);
                if (!b) return b.status();
                shexp_scale_ = std::move(*b);
            }
            auto* sa_ptr = static_cast<float*>(shexp_act_->native_handle());
            auto* sc_ptr = static_cast<float*>(shexp_scale_->native_handle());
            const std::size_t gu_rb = dtype_nbytes(DType::Q8_0, p.H);
            const std::size_t dn_rb = dtype_nbytes(DType::Q8_0, p.shexp_ff);
            hipLaunchKernelGGL(si::gpu::k_shexp_gu_silu_sg_q8_0_m1,
                               dim3(((p.shexp_ff + 1u) / 2u) + 1u, p.M), dim3(64u), 0, stream_->handle(),
                               x_q8_ptr, static_cast<const float*>(x.native_handle()),
                               static_cast<const uint8_t*>(shexp_gate->native_handle()),
                               static_cast<const uint8_t*>(shexp_up->native_handle()),
                               shexp_gate_inp ? static_cast<const float*>(shexp_gate_inp->native_handle()) : nullptr,
                               sa_ptr, sc_ptr, p.H, p.shexp_ff, gu_rb, p.gelu ? 1u : 0u);
            st = check_launch();
            if (!st) return st;
            hipLaunchKernelGGL(si::gpu::k_shexp_down_add_q8_0_m1,
                               dim3((p.H + 7u) / 8u, p.M), dim3(256u), 0, stream_->handle(),
                               sa_ptr, sc_ptr, static_cast<const uint8_t*>(shexp_down->native_handle()),
                               static_cast<float*>(out.native_handle()), p.H, p.shexp_ff, dn_rb);
            return check_launch();
        }
        return Status::ok();
    }

    Status op_cputail_merge_add(Stream&, void* cputail_slot_dev,
                                uint32_t* cputail_dseq, Buffer& out, uint32_t count) override {
        if (!cputail_slot_dev || !cputail_dseq || count == 0u) return Status::ok();
        preq_invalidate(out.native_handle());
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(si::gpu::k_cputail_merge_add, dim3(1u), dim3(256u), 0, stream_->handle(),
                           static_cast<const si::CpuTailLayerSlot*>(cputail_slot_dev),
                           cputail_dseq, static_cast<float*>(out.native_handle()), count);
        return check_launch();
    }

    Status op_quantize_u2g64(Stream&, const Buffer& src, Buffer& dst,
                             uint32_t N, uint32_t K, DType src_dtype) override {
        if (N == 0u || K == 0u || (K & 63u) != 0u) {
            return Status::invalid_argument("op_quantize_u2g64 requires K % 64 == 0");
        }
        (void)hipSetDevice(dev_id_);
        if (!si::gpu::launch_quantize_u2g64(src_dtype, stream_->handle(),
                                            static_cast<const uint8_t*>(src.native_handle()),
                                            static_cast<uint8_t*>(dst.native_handle()), N, K)) {
            return Status::unimplemented(std::string("hip op_quantize_u2g64 unsupported dtype: ") + dtype_name(src_dtype));
        }
        return check_launch();
    }

    Status op_gemv_u2g64_m1(Stream&, const Buffer& a, const Buffer& b_u2g64, Buffer& c,
                            uint32_t N, uint32_t K) override {
        if (N == 0u || K == 0u || (K & 63u) != 0u) {
            return Status::invalid_argument("op_gemv_u2g64_m1 requires K % 64 == 0");
        }
        (void)hipSetDevice(dev_id_);
        const std::size_t q8_bytes = static_cast<std::size_t>(K >> 5u) * sizeof(RadGgmlQ8_1);
        if (!hc_q8_act_ || hc_q8_act_->size_bytes() < q8_bytes) {
            auto qb = allocate(q8_bytes, MemDomain::DeviceLocal);
            if (!qb) return qb.status();
            hc_q8_act_ = std::move(*qb);
        }
        preq_invalidate(c.native_handle());
        si::gpu::launch_gemv_u2g64_m1(stream_->handle(),
                                      static_cast<const float*>(a.native_handle()),
                                      static_cast<const uint8_t*>(b_u2g64.native_handle()),
                                      static_cast<float*>(c.native_handle()),
                                      N, K, static_cast<RadGgmlQ8_1*>(hc_q8_act_->native_handle()));
        return check_launch();
    }

    Status op_gemv_u2g64_rerank_argmax_launch(Stream&, const Buffer& a,
                                              const Buffer& b_u2g64, const Buffer& b_full,
                                              DType full_dtype, Buffer& logits_scratch,
                                              uint32_t N, uint32_t K) override {
        if (N == 0u || K == 0u || (K & 63u) != 0u || !d_argmax_val_ || !d_argmax_idx_ ||
            !d_argmax_out_ || !d_argmax_out_val_) {
            return Status::unimplemented("hip op_gemv_u2g64_rerank_argmax unavailable");
        }
        (void)hipSetDevice(dev_id_);
        const std::size_t q8_bytes = static_cast<std::size_t>(K >> 5u) * sizeof(RadGgmlQ8_1);
        if (!hc_q8_act_ || hc_q8_act_->size_bytes() < q8_bytes) {
            auto qb = allocate(q8_bytes, MemDomain::DeviceLocal);
            if (!qb) return qb.status();
            hc_q8_act_ = std::move(*qb);
        }
        if (!si::gpu::launch_u2g64_rerank_argmax(full_dtype, stream_->handle(),
                                                 static_cast<const float*>(a.native_handle()),
                                                 static_cast<const uint8_t*>(b_u2g64.native_handle()),
                                                 static_cast<const uint8_t*>(b_full.native_handle()),
                                                 static_cast<float*>(logits_scratch.native_handle()),
                                                 d_argmax_val_, d_argmax_idx_,
                                                 d_argmax_host_idx_ ? d_argmax_host_idx_ : d_argmax_out_,
                                                 d_argmax_host_val_ ? d_argmax_host_val_ : d_argmax_out_val_,
                                                 N, K, static_cast<RadGgmlQ8_1*>(hc_q8_act_->native_handle()))) {
            return Status::unimplemented(std::string("hip op_gemv_u2g64_rerank unsupported dtype: ") + dtype_name(full_dtype));
        }
        return check_launch();
    }

    Status op_quantize_u4g64(Stream&, const Buffer& src, Buffer& dst,
                             uint32_t N, uint32_t K, DType src_dtype) override {
        if (N == 0u || K == 0u || (K & 63u) != 0u) return Status::invalid_argument("op_quantize_u4g64 requires K % 64 == 0");
        (void)hipSetDevice(dev_id_);
        if (!si::gpu::launch_quantize_u4g64(src_dtype, stream_->handle(),
                                            static_cast<const uint8_t*>(src.native_handle()),
                                            static_cast<uint8_t*>(dst.native_handle()), N, K)) {
            return Status::unimplemented(std::string("hip op_quantize_u4g64 unsupported dtype: ") + dtype_name(src_dtype));
        }
        return check_launch();
    }

    Status op_gemv_u4g64_rerank_argmax_launch(Stream&, const Buffer& a,
                                              const Buffer& b_u4g64, const Buffer& b_full,
                                              DType full_dtype, Buffer& logits_scratch,
                                              uint32_t N, uint32_t K) override {
        if (N == 0u || K == 0u || (K & 63u) != 0u || !d_argmax_val_ || !d_argmax_idx_ ||
            !d_argmax_out_ || !d_argmax_out_val_) {
            return Status::unimplemented("hip op_gemv_u4g64_rerank_argmax unavailable");
        }
        (void)hipSetDevice(dev_id_);
        const std::size_t q8_bytes = static_cast<std::size_t>(K >> 5u) * sizeof(RadGgmlQ8_1);
        if (!hc_q8_act_ || hc_q8_act_->size_bytes() < q8_bytes) {
            auto qb = allocate(q8_bytes, MemDomain::DeviceLocal);
            if (!qb) return qb.status();
            hc_q8_act_ = std::move(*qb);
        }
        if (!si::gpu::launch_u4g64_rerank_argmax(full_dtype, stream_->handle(),
                                                 static_cast<const float*>(a.native_handle()),
                                                 static_cast<const uint8_t*>(b_u4g64.native_handle()),
                                                 static_cast<const uint8_t*>(b_full.native_handle()),
                                                 static_cast<float*>(logits_scratch.native_handle()),
                                                 d_argmax_val_, d_argmax_idx_,
                                                 d_argmax_host_idx_ ? d_argmax_host_idx_ : d_argmax_out_,
                                                 d_argmax_host_val_ ? d_argmax_host_val_ : d_argmax_out_val_,
                                                 N, K, static_cast<RadGgmlQ8_1*>(hc_q8_act_->native_handle()))) {
            return Status::unimplemented(std::string("hip op_gemv_u4g64_rerank unsupported dtype: ") + dtype_name(full_dtype));
        }
        return check_launch();
    }

    bool supports_decode_graph() const noexcept override {
        return d_pos_ != nullptr && h_pos_pinned_ != nullptr;
    }

    Status begin_decode_graph_capture(uint32_t pos_offset, uint32_t gslot = 0u) override {
        if (!supports_decode_graph()) return Status::unimplemented("HIP decode graph unavailable");
        if (gslot >= kMaxGraphSlots) return Status::invalid_argument("HIP graph slot out of range");
        (void)hipSetDevice(dev_id_);
        invalidate_decode_graph(gslot);
        Status st = stream_->synchronize();
        if (!st) return st;
        // Pre-size all 4 preq_ cache slots + dedicated scratch buffers BEFORE stream capture so hipMalloc never runs inside capture!
        std::size_t preq_min = 256u * 1024u;
        for (const auto& s : preq_) {
            if (s.buf) preq_min = std::max(preq_min, s.buf->size_bytes());
        }
        for (auto& s : preq_) {
            if (!s.buf || s.buf->size_bytes() < preq_min) {
                auto qb = allocate(preq_min, MemDomain::DeviceLocal);
                if (qb) s.buf = std::move(*qb);
            }
            s.kind = 0u;
        }
        if (!bf16_act_ || bf16_act_->size_bytes() < preq_min) {
            auto qb = allocate(preq_min, MemDomain::DeviceLocal);
            if (qb) bf16_act_ = std::move(*qb);
        }
        if (!moe_x_f16_ || moe_x_f16_->size_bytes() < 64u * 1024u) {
            auto qb = allocate(64u * 1024u, MemDomain::DeviceLocal);
            if (qb) moe_x_f16_ = std::move(*qb);
        }
        if (!hc_q8_act_ || hc_q8_act_->size_bytes() < 128u * 1024u) {
            auto qb = allocate(128u * 1024u, MemDomain::DeviceLocal);
            if (qb) hc_q8_act_ = std::move(*qb);
        }
        if (!hc_n_ || hc_n_->size_bytes() < 256u * 1024u) {
            auto qb = allocate(256u * 1024u, MemDomain::DeviceLocal);
            if (qb) hc_n_ = std::move(*qb);
        }
        if (!hc_lo_ || hc_lo_->size_bytes() < 16u * 1024u) {
            auto qb = allocate(16u * 1024u, MemDomain::DeviceLocal);
            if (qb) hc_lo_ = std::move(*qb);
        }
        hipError_t e = hipSuccess;
        if (d_pos_host_) {
            h_pos_pinned_[0] = pos_offset;
            std::atomic_thread_fence(std::memory_order_release);
        } else {
            const uint32_t pslot = pos_slot_++ & (kH2DRingSlots - 1u);
            h_pos_pinned_[pslot] = pos_offset;
            e = hipMemcpyAsync(d_pos_, &h_pos_pinned_[pslot], sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream_->handle());
            if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        }
        e = hipStreamBeginCapture(stream_->handle(), hipStreamCaptureModeRelaxed);
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        capturing_graph_ = true;
        preq_invalidate_all();
        hc_norm_ready_h_ = nullptr;
        hc_norm_ready_wn_ = nullptr;
        hc_norm_ready_tokens_ = 0u;
        capturing_slot_ = gslot;
        return Status::ok();
    }

    Status end_decode_graph_capture(uint32_t gslot = 0u) override {
        if (!capturing_graph_) return Status::invalid_argument("not capturing HIP decode graph");
        if (gslot >= kMaxGraphSlots) gslot = capturing_slot_;
        (void)hipSetDevice(dev_id_);
        capturing_graph_ = false;
        preq_invalidate_all();
        hc_norm_ready_h_ = nullptr;
        hc_norm_ready_wn_ = nullptr;
        hc_norm_ready_tokens_ = 0u;
        hipGraph_t graph = nullptr;
        hipError_t e = hipStreamEndCapture(stream_->handle(), &graph);
        if (e != hipSuccess || !graph) {
            if (graph) (void)hipGraphDestroy(graph);
            return Status::device_error(e != hipSuccess ? hip_err_str(e) : "empty HIP graph");
        }
        e = hipGraphInstantiate(&decode_graph_exec_[gslot], graph, nullptr, nullptr, 0);
        (void)hipGraphDestroy(graph);
        if (e != hipSuccess || !decode_graph_exec_[gslot]) {
            decode_graph_exec_[gslot] = nullptr;
            return Status::device_error(hip_err_str(e));
        }
        return Status::ok();
    }

    Status launch_decode_graph(uint32_t pos_offset, uint32_t gslot = 0u) override {
        if (gslot >= kMaxGraphSlots || !decode_graph_exec_[gslot]) {
            return Status::invalid_argument("no captured HIP decode graph in slot");
        }
        (void)hipSetDevice(dev_id_);
        preq_invalidate_all();
        hc_norm_ready_h_ = nullptr;
        hc_norm_ready_wn_ = nullptr;
        hc_norm_ready_tokens_ = 0u;
        hipError_t e = hipSuccess;
        if (d_pos_host_) {
            h_pos_pinned_[0] = pos_offset;
            std::atomic_thread_fence(std::memory_order_release);
        } else {
            const uint32_t pslot = pos_slot_++ & (kH2DRingSlots - 1u);
            h_pos_pinned_[pslot] = pos_offset;
            e = hipMemcpyAsync(d_pos_, &h_pos_pinned_[pslot], sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream_->handle());
            if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        }
        e = hipGraphLaunch(decode_graph_exec_[gslot], stream_->handle());
        return e == hipSuccess ? Status::ok() : Status::device_error(hip_err_str(e));
    }

    void invalidate_decode_graph(uint32_t gslot = 0xFFFFFFFFu) noexcept override {
        if (capturing_graph_ && (gslot == 0xFFFFFFFFu || gslot == capturing_slot_)) {
            (void)hipSetDevice(dev_id_);
            hipGraph_t g = nullptr;
            (void)hipStreamEndCapture(stream_->handle(), &g);
            if (g) (void)hipGraphDestroy(g);
            capturing_graph_ = false;
            preq_invalidate_all();
            hc_norm_ready_h_ = nullptr;
            hc_norm_ready_wn_ = nullptr;
            hc_norm_ready_tokens_ = 0u;
        }
        if (gslot == 0xFFFFFFFFu) {
            for (uint32_t i = 0u; i < kMaxGraphSlots; ++i) {
                if (decode_graph_exec_[i]) {
                    (void)hipSetDevice(dev_id_);
                    (void)hipGraphExecDestroy(decode_graph_exec_[i]);
                    decode_graph_exec_[i] = nullptr;
                }
            }
        } else if (gslot < kMaxGraphSlots && decode_graph_exec_[gslot]) {
            (void)hipSetDevice(dev_id_);
            (void)hipGraphExecDestroy(decode_graph_exec_[gslot]);
            decode_graph_exec_[gslot] = nullptr;
        }
    }

    void trim_prefill_scratch() noexcept override {
        if (stream_) (void)stream_->synchronize();
        for (auto& s : preq_) {
            if (s.buf && s.buf->size_bytes() > 1024u * 1024u) {
                s.buf.reset();
                s.kind = 0u;
            }
        }
        if (bf16_act_ && bf16_act_->size_bytes() > 1024u * 1024u) bf16_act_.reset();
        if (moe_x_f16_ && moe_x_f16_->size_bytes() > 1024u * 1024u) moe_x_f16_.reset();
        if (moe_act_ && moe_act_->size_bytes() > 2u * 1024u * 1024u) moe_act_.reset();
        if (moe_q8_act_ && moe_q8_act_->size_bytes() > 1024u * 1024u) moe_q8_act_.reset();
        if (gdn_conv_out_ && gdn_conv_out_->size_bytes() > 1024u * 1024u) gdn_conv_out_.reset();
        if (gdn_c16_ws_ && gdn_c16_ws_->size_bytes() > 1024u * 1024u) gdn_c16_ws_.reset();
        if (hc_n_ && hc_n_->size_bytes() > 1024u * 1024u) hc_n_.reset();
        if (hc_lo_inj_ && hc_lo_inj_->size_bytes() > 1024u * 1024u) hc_lo_inj_.reset();
        if (hc_gate_ && hc_gate_->size_bytes() > 1024u * 1024u) hc_gate_.reset();
        if (moe_gate_tmp_ && moe_gate_tmp_->size_bytes() > 2u * 1024u * 1024u) moe_gate_tmp_.reset();
    }

    Status op_build_draft_head_1bit(Stream&, const Buffer& lm_head_w, DType w_dtype,
                                    uint32_t vocab, uint32_t K,
                                    Buffer& out_signs, Buffer& out_scales) override {
        if (K != 2048u || vocab == 0u) {
            return Status::unimplemented("hip 2-bit draft head requires K=2048");
        }
        const int rty = si::gpu::dtype_to_rad_ggml(w_dtype);
        if (rty != RAD_GG_Q8_0 && rty != RAD_GG_Q6_K && rty != RAD_GG_Q5_K &&
            rty != RAD_GG_Q4_K && rty != RAD_GG_Q4_0) {
            return Status::unimplemented("hip 2-bit draft head unsupported dtype");
        }
        (void)hipSetDevice(dev_id_);
        const std::size_t rb = dtype_nbytes(w_dtype, K);
        auto launch = [&]<int T>() {
            si::gpu::k_draft_head_2bit_build_ggml<T><<<dim3(vocab), dim3(64u), 0, stream_->handle()>>>(
                static_cast<const uint8_t*>(lm_head_w.native_handle()),
                static_cast<uint32_t*>(out_signs.native_handle()),
                static_cast<__half*>(out_scales.native_handle()),
                vocab, K, rb);
        };
        if (rty == RAD_GG_Q8_0)      launch.template operator()<RAD_GG_Q8_0>();
        else if (rty == RAD_GG_Q6_K) launch.template operator()<RAD_GG_Q6_K>();
        else if (rty == RAD_GG_Q5_K) launch.template operator()<RAD_GG_Q5_K>();
        else if (rty == RAD_GG_Q4_K) launch.template operator()<RAD_GG_Q4_K>();
        else                         launch.template operator()<RAD_GG_Q4_0>();
        return check_launch();
    }

    Status op_draft_head_1bit_argmax_launch(Stream&, const Buffer& x,
                                            const Buffer& signs, const Buffer& scales,
                                            const Buffer& lm_head_w, DType w_dtype,
                                            uint32_t vocab, uint32_t K) override {
        if (K != 2048u || vocab == 0u ||
            !d_argmax_val_ || !d_argmax_idx_ || !d_argmax_out_ || !h_argmax_pinned_) {
            return Status::unimplemented("hip 2-bit draft head argmax unavailable");
        }
        const int rty = si::gpu::dtype_to_rad_ggml(w_dtype);
        if (rty != RAD_GG_Q8_0 && rty != RAD_GG_Q6_K && rty != RAD_GG_Q5_K &&
            rty != RAD_GG_Q4_K && rty != RAD_GG_Q4_0) {
            return Status::unimplemented("hip 2-bit draft head argmax unsupported dtype");
        }
        (void)hipSetDevice(dev_id_);
        constexpr uint32_t kCands = 128u;
        hipLaunchKernelGGL(si::gpu::k_draft_head_2bit_screen_k2048, dim3(kCands), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()),
                           static_cast<const uint32_t*>(signs.native_handle()),
                           static_cast<const __half*>(scales.native_handle()),
                           d_argmax_idx_, vocab);
        Status st = check_launch();
        if (!st) return st;

        const uint32_t slabs = K >> 5u;
        const std::size_t q8_b = static_cast<std::size_t>(slabs) * sizeof(RadGgmlQ8_1);
        if (!hc_q8_act_ || hc_q8_act_->size_bytes() < q8_b) {
            auto b = allocate(std::max<std::size_t>(q8_b, 64u * 1024u), MemDomain::DeviceLocal);
            if (!b) return b.status();
            hc_q8_act_ = std::move(*b);
        }
        auto* x_q8 = static_cast<RadGgmlQ8_1*>(hc_q8_act_->native_handle());
        hipLaunchKernelGGL(si::gpu::k_quantize_q8_1, dim3((slabs + 3u) / 4u), dim3(128u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()), x_q8, slabs);
        const std::size_t rb = dtype_nbytes(w_dtype, K);
        auto launch_rr = [&]<int T>() {
            si::gpu::k_draft_head_rerank_ggml<T><<<dim3(kCands / 4u), dim3(128u), 0, stream_->handle()>>>(
                x_q8, static_cast<const uint8_t*>(lm_head_w.native_handle()),
                d_argmax_idx_, d_argmax_val_, kCands, K, rb);
        };
        if (rty == RAD_GG_Q8_0)      launch_rr.template operator()<RAD_GG_Q8_0>();
        else if (rty == RAD_GG_Q6_K) launch_rr.template operator()<RAD_GG_Q6_K>();
        else if (rty == RAD_GG_Q5_K) launch_rr.template operator()<RAD_GG_Q5_K>();
        else if (rty == RAD_GG_Q4_K) launch_rr.template operator()<RAD_GG_Q4_K>();
        else                         launch_rr.template operator()<RAD_GG_Q4_0>();
        st = check_launch();
        if (!st) return st;

        hipLaunchKernelGGL(k_argmax_stage2, dim3(1u), dim3(128u), 0, stream_->handle(),
                           d_argmax_val_, d_argmax_idx_,
                           d_argmax_host_idx_ ? d_argmax_host_idx_ : d_argmax_out_, kCands);
        return check_launch();
    }

    StatusOr<int32_t> op_draft_head_1bit_argmax(Stream& s, const Buffer& x,
                                                const Buffer& signs, const Buffer& scales,
                                                const Buffer& lm_head_w, DType w_dtype,
                                                uint32_t vocab, uint32_t K) override {
        Status st = op_draft_head_1bit_argmax_launch(s, x, signs, scales, lm_head_w, w_dtype, vocab, K);
        if (!st) return st;
        int32_t tok = 0;
        st = read_argmax_results(s, &tok, 1u);
        if (!st) return st;
        return tok;
    }

    StatusOr<int32_t> op_argmax(Stream& s, const Buffer& x, uint32_t count) override {
        return op_argmax_offset(s, x, 0u, count);
    }

    StatusOr<int32_t> op_argmax_offset(Stream&, const Buffer& x,
                                       std::size_t elem_offset, uint32_t count) override {
        if (count == 0 || !d_argmax_val_ || !d_argmax_idx_ || !d_argmax_out_ || !h_argmax_pinned_) {
            return Status::unimplemented("hip op_argmax unavailable");
        }
        (void)hipSetDevice(dev_id_);
        const uint32_t blocks = std::min<uint32_t>(128u, (count + 255u) / 256u);
        hipLaunchKernelGGL(k_argmax_stage1, dim3(blocks), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()) + elem_offset, d_argmax_val_, d_argmax_idx_, count);
        Status st = check_launch();
        if (!st) return st;
        hipLaunchKernelGGL(k_argmax_stage2, dim3(1u), dim3(128u), 0, stream_->handle(),
                           d_argmax_val_, d_argmax_idx_,
                           d_argmax_host_idx_ ? d_argmax_host_idx_ : d_argmax_out_, blocks);
        st = check_launch();
        if (!st) return st;
        if (!d_argmax_host_idx_) {
            hipError_t e = hipMemcpyAsync(h_argmax_pinned_, d_argmax_out_, sizeof(int32_t),
                                          hipMemcpyDeviceToHost, stream_->handle());
            if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        }
        st = stream_->synchronize();
        if (!st) return st;
        return *h_argmax_pinned_;
    }

    Status op_argmax_batch_launch(Stream&, const Buffer& x, uint32_t rows, uint32_t cols) override {
        if (rows == 0 || cols == 0 || rows > kMaxArgmaxBatch || !d_argmax_val_ || !d_argmax_idx_ ||
            !d_argmax_out_ || !d_argmax_out_val_) {
            return Status::unimplemented("hip op_argmax_batch unavailable");
        }
        (void)hipSetDevice(dev_id_);
        const uint32_t blocks = std::min<uint32_t>(128u, (cols + 255u) / 256u);
        hipLaunchKernelGGL(k_argmax_batch_stage1, dim3(blocks, rows), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()), d_argmax_val_, d_argmax_idx_, cols);
        Status st = check_launch();
        if (!st) return st;
        int32_t* out_idx_ptr = d_argmax_host_idx_ ? d_argmax_host_idx_ : d_argmax_out_;
        float*   out_val_ptr = d_argmax_host_val_ ? d_argmax_host_val_ : d_argmax_out_val_;
        hipLaunchKernelGGL(k_argmax_batch_stage2, dim3(1u, rows), dim3(128u), 0, stream_->handle(),
                           d_argmax_val_, d_argmax_idx_, out_idx_ptr, out_val_ptr, blocks);
        return check_launch();
    }

    Status read_argmax_results(Stream&, int32_t* dst, uint32_t rows) override {
        if (rows == 0u || rows > kMaxArgmaxBatch || !dst || !d_argmax_out_ || !h_argmax_pinned_) {
            return Status::invalid_argument("hip read_argmax_results invalid");
        }
        (void)hipSetDevice(dev_id_);
        if (!d_argmax_host_idx_) {
            hipError_t e = hipMemcpyAsync(h_argmax_pinned_, d_argmax_out_,
                                          static_cast<std::size_t>(rows) * sizeof(int32_t),
                                          hipMemcpyDeviceToHost, stream_->handle());
            if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        }
        Status st = stream_->synchronize();
        if (!st) return st;
        std::memcpy(dst, h_argmax_pinned_, static_cast<std::size_t>(rows) * sizeof(int32_t));
        return Status::ok();
    }

    StatusOr<std::vector<int32_t>> op_argmax_rows(Stream& s, const Buffer& x,
                                                  uint32_t rows, uint32_t cols) override {
        if (rows == 0u || rows > kMaxArgmaxBatch || cols == 0u || !d_argmax_val_ || !d_argmax_idx_ ||
            !d_argmax_out_ || !h_argmax_pinned_) {
            return Status::unimplemented("hip op_argmax_rows unavailable");
        }
        Status st = op_argmax_batch_launch(s, x, rows, cols);
        if (!st) return st;
        std::vector<int32_t> out(rows);
        st = read_argmax_results(s, out.data(), rows);
        if (!st) return st;
        return out;
    }

    Status op_argmax_batch_read(Stream&, uint32_t rows, int32_t* out_ids, float* out_vals) override {
        if (rows == 0 || rows > kMaxArgmaxBatch || !h_argmax_pinned_ || !h_argmax_val_pinned_) {
            return Status::invalid_argument("hip op_argmax_batch_read invalid rows");
        }
        (void)hipSetDevice(dev_id_);
        if (!d_argmax_host_idx_ || !d_argmax_host_val_) {
            hipError_t e1 = hipMemcpyAsync(h_argmax_pinned_, d_argmax_out_, rows * sizeof(int32_t),
                                           hipMemcpyDeviceToHost, stream_->handle());
            if (e1 != hipSuccess) return Status::device_error(hip_err_str(e1));
            hipError_t e2 = hipMemcpyAsync(h_argmax_val_pinned_, d_argmax_out_val_, rows * sizeof(float),
                                           hipMemcpyDeviceToHost, stream_->handle());
            if (e2 != hipSuccess) return Status::device_error(hip_err_str(e2));
        }
        Status st = stream_->synchronize();
        if (!st) return st;
        for (uint32_t r = 0u; r < rows; ++r) {
            out_ids[r] = h_argmax_pinned_[r];
            out_vals[r] = h_argmax_val_pinned_[r];
        }
        return Status::ok();
    }

    Status op_logit_filter_batch_launch(Stream&, const Buffer& x, uint32_t rows, uint32_t cols,
                                        float inv_temp, float keep_delta, float tail_delta,
                                        float softcap) override {
        if (rows == 0 || cols == 0 || rows > kMaxArgmaxBatch || !d_argmax_val_ || !d_lf_rows_) {
            return Status::unimplemented("hip op_logit_filter_batch unavailable");
        }
        (void)hipSetDevice(dev_id_);
        const uint32_t blocks = std::min<uint32_t>(64u, (cols + 255u) / 256u);
        hipLaunchKernelGGL(k_logit_filter_stage1, dim3(blocks, rows), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()), d_argmax_val_, d_lf_rows_, cols, softcap);
        Status st = check_launch();
        if (!st) return st;
        hipLaunchKernelGGL(k_logit_filter_stage2, dim3(blocks, rows), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()), d_argmax_val_, d_lf_rows_,
                           cols, blocks, inv_temp, keep_delta, tail_delta, softcap);
        return check_launch();
    }

    Status op_logit_filter_batch_read(Stream&, uint32_t rows, LogitFilterRow* out_rows) override {
        if (rows == 0 || rows > kMaxArgmaxBatch || !d_lf_rows_ || !h_lf_rows_pinned_ || !out_rows) {
            return Status::invalid_argument("hip op_logit_filter_batch_read invalid rows");
        }
        (void)hipSetDevice(dev_id_);
        const std::size_t bytes = static_cast<std::size_t>(rows) * sizeof(LogitFilterRow);
        hipError_t e = hipMemcpyAsync(h_lf_rows_pinned_, d_lf_rows_, bytes,
                                      hipMemcpyDeviceToHost, stream_->handle());
        if (e != hipSuccess) return Status::device_error(hip_err_str(e));
        Status st = stream_->synchronize();
        if (!st) return st;
        std::memcpy(out_rows, h_lf_rows_pinned_, bytes);
        return Status::ok();
    }

    Status op_dflash_tap_copy(Stream&, const Buffer& residual, Buffer& tap_src,
                              uint32_t src_row_start, uint32_t rows, uint32_t hidden,
                              uint32_t tap_idx, uint32_t n_taps) override {
        if (rows == 0u || hidden == 0u || tap_idx >= n_taps) return Status::ok();
        (void)hipSetDevice(dev_id_);
        const uint32_t work = ((hidden & 3u) == 0u) ? (hidden >> 2u) : hidden;
        dim3 grd((work + 255u) / 256u, rows);
        hipLaunchKernelGGL(si::gpu::k_dflash_tap_copy, grd, dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(residual.native_handle()),
                           static_cast<float*>(tap_src.native_handle()),
                           src_row_start, rows, hidden, tap_idx, n_taps);
        preq_invalidate(tap_src.native_handle());
        return check_launch();
    }

    Status op_dflash_conv(Stream&, const Buffer& x, const Buffer& coef,
                          const Buffer& base_kernel, Buffer& out,
                          uint32_t rows, uint32_t hidden, uint32_t coef_pitch,
                          uint32_t coef_col_off, uint32_t base_row_off,
                          uint32_t taps, uint32_t group_size, uint32_t block_size) override {
        if (rows == 0u || hidden == 0u) return Status::ok();
        (void)hipSetDevice(dev_id_);
        const uint32_t work = ((hidden & 3u) == 0u && (group_size & 3u) == 0u) ? (hidden >> 2u) : hidden;
        dim3 grd((work + 255u) / 256u, rows);
        hipLaunchKernelGGL(si::gpu::k_dflash_conv, grd, dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(x.native_handle()),
                           static_cast<const float*>(coef.native_handle()),
                           static_cast<const float*>(base_kernel.native_handle()),
                           static_cast<float*>(out.native_handle()),
                           rows, hidden, coef_pitch, coef_col_off, base_row_off, taps, group_size, block_size);
        preq_invalidate(out.native_handle());
        return check_launch();
    }

    Status op_dflash_conv_add_rmsnorm(Stream&, const Buffer& h, const Buffer& coef,
                                      const Buffer& base_kernel, Buffer& x_res,
                                      const Buffer& norm_w, Buffer& y_norm,
                                      uint32_t rows, uint32_t hidden, uint32_t coef_pitch,
                                      uint32_t coef_col_off, uint32_t base_row_off,
                                      uint32_t taps, uint32_t group_size, uint32_t block_size,
                                      float eps) override {
        if (rows == 0u || hidden == 0u) return Status::ok();
        (void)hipSetDevice(dev_id_);
        hipLaunchKernelGGL(si::gpu::k_dflash_conv_add_rmsnorm, dim3(rows), dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(h.native_handle()),
                           static_cast<const float*>(coef.native_handle()),
                           static_cast<const float*>(base_kernel.native_handle()),
                           static_cast<float*>(x_res.native_handle()),
                           static_cast<const float*>(norm_w.native_handle()),
                           static_cast<float*>(y_norm.native_handle()),
                           rows, hidden, coef_pitch, coef_col_off, base_row_off, taps, group_size, block_size, eps);
        preq_invalidate(x_res.native_handle());
        preq_invalidate(y_norm.native_handle());
        return check_launch();
    }

    Status op_dflash_kv_store(Stream&, const Buffer& k_f32, const Buffer& v_f32,
                              Buffer& ctx_k_f16, Buffer& ctx_v_f16,
                              uint32_t rows, uint32_t kv_dim,
                              uint32_t pos_start, uint32_t window) override {
        if (rows == 0u || kv_dim == 0u || window == 0u) return Status::ok();
        (void)hipSetDevice(dev_id_);
        dim3 grd((kv_dim + 255u) / 256u, rows);
        hipLaunchKernelGGL(si::gpu::k_dflash_kv_store_f16, grd, dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(k_f32.native_handle()),
                           static_cast<const float*>(v_f32.native_handle()),
                           static_cast<half*>(ctx_k_f16.native_handle()),
                           static_cast<half*>(ctx_v_f16.native_handle()),
                           rows, kv_dim, pos_start, window);
        return check_launch();
    }

    Status op_dflash_attn(Stream&, const Buffer& q_f32,
                          const Buffer& ctx_k_f16, const Buffer& ctx_v_f16,
                          const Buffer& blk_k_f32, const Buffer& blk_v_f32,
                          Buffer& out_f32, uint32_t rows,
                          uint32_t ctx_start_pos, uint32_t ctx_end_pos,
                          uint32_t q_pos_start, uint32_t window,
                          uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                          float scale) override {
        if (rows == 0u || n_heads == 0u || n_kv_heads == 0u) return Status::ok();
        if (head_dim != 64u && head_dim != 128u && head_dim != 256u) {
            return Status::unimplemented("hip op_dflash_attn supports head_dim 64/128/256");
        }
        (void)hipSetDevice(dev_id_);
        const uint32_t win_lo = (window > 0u && q_pos_start + 1u > window) ? (q_pos_start + 1u - window) : 0u;
        const uint32_t p_lo = std::max(win_lo, ctx_start_pos);
        const uint32_t n_ctx = (ctx_end_pos > p_lo) ? (ctx_end_pos - p_lo) : 0u;
        const uint32_t total_kv = n_ctx + rows;
        const uint32_t num_splits = (total_kv >= 256u)
            ? std::min<uint32_t>(16u, std::max<uint32_t>(2u, total_kv / 128u))
            : 1u;

        if (num_splits > 1u) {
            const std::size_t need_po = static_cast<std::size_t>(rows) * n_heads * num_splits * head_dim * sizeof(float);
            const std::size_t need_ml = static_cast<std::size_t>(rows) * n_heads * num_splits * 2u * sizeof(float);
            if (!splitk_po_ || splitk_po_->size_bytes() < need_po) {
                auto bo = allocate(need_po, MemDomain::DeviceLocal);
                if (!bo) return bo.status();
                splitk_po_ = std::move(*bo);
            }
            if (!splitk_ml_ || splitk_ml_->size_bytes() < need_ml) {
                auto bm = allocate(need_ml, MemDomain::DeviceLocal);
                if (!bm) return bm.status();
                splitk_ml_ = std::move(*bm);
            }
            dim3 sk_grd(n_heads, rows * num_splits);
            auto launch_sk = [&]<uint32_t HD>() {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(si::gpu::k_dflash_attn_f16_splitk<HD>), sk_grd, dim3(128u), 0, stream_->handle(),
                                   static_cast<const float*>(q_f32.native_handle()),
                                   static_cast<const half*>(ctx_k_f16.native_handle()),
                                   static_cast<const half*>(ctx_v_f16.native_handle()),
                                   static_cast<const float*>(blk_k_f32.native_handle()),
                                   static_cast<const float*>(blk_v_f32.native_handle()),
                                   static_cast<float*>(splitk_po_->native_handle()),
                                   static_cast<float*>(splitk_ml_->native_handle()),
                                   rows, ctx_start_pos, ctx_end_pos, q_pos_start, window,
                                   n_heads, n_kv_heads, scale, num_splits);
            };
            if (head_dim == 128u)      launch_sk.template operator()<128u>();
            else if (head_dim == 64u)  launch_sk.template operator()<64u>();
            else                       launch_sk.template operator()<256u>();
            Status st = check_launch();
            if (!st) return st;
            dim3 red_grd(n_heads, rows);
            hipLaunchKernelGGL(si::gpu::k_attention_reduce, red_grd, dim3(64u), 0, stream_->handle(),
                               static_cast<const float*>(splitk_po_->native_handle()),
                               static_cast<const float*>(splitk_ml_->native_handle()),
                               static_cast<float*>(out_f32.native_handle()),
                               n_heads, head_dim, num_splits, 0u);
            preq_invalidate(out_f32.native_handle());
            return check_launch();
        }

        dim3 grd(n_heads, rows);
        auto launch_1 = [&]<uint32_t HD>() {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(si::gpu::k_dflash_attn_f16<HD>), grd, dim3(128u), 0, stream_->handle(),
                               static_cast<const float*>(q_f32.native_handle()),
                               static_cast<const half*>(ctx_k_f16.native_handle()),
                               static_cast<const half*>(ctx_v_f16.native_handle()),
                               static_cast<const float*>(blk_k_f32.native_handle()),
                               static_cast<const float*>(blk_v_f32.native_handle()),
                               static_cast<float*>(out_f32.native_handle()),
                               rows, ctx_start_pos, ctx_end_pos, q_pos_start, window, n_heads, n_kv_heads, scale);
        };
        if (head_dim == 128u)      launch_1.template operator()<128u>();
        else if (head_dim == 64u)  launch_1.template operator()<64u>();
        else                       launch_1.template operator()<256u>();
        preq_invalidate(out_f32.native_handle());
        return check_launch();
    }

    Status op_row_topk(Stream&, const Buffer& logits,
                       Buffer& out_ids, Buffer& out_vals,
                       uint32_t rows, uint32_t cols, uint32_t k) override {
        if (rows == 0u || cols == 0u || k == 0u || k > 32u) {
            return Status::invalid_argument("hip op_row_topk invalid shape");
        }
        const uint32_t blocks = (cols + 2047u) / 2048u;
        const uint32_t n_cand = blocks * k;
        if (n_cand > 4096u) {
            return Status::unimplemented("hip op_row_topk: blocks*k exceeds 4096");
        }
        const std::size_t part_id_b  = static_cast<std::size_t>(rows) * n_cand * sizeof(int32_t);
        const std::size_t part_val_b = static_cast<std::size_t>(rows) * n_cand * sizeof(float);
        if (!topk_part_ids_ || topk_part_ids_->size_bytes() < part_id_b) {
            auto b = allocate(part_id_b, MemDomain::DeviceLocal);
            if (!b) return b.status();
            topk_part_ids_ = std::move(*b);
        }
        if (!topk_part_vals_ || topk_part_vals_->size_bytes() < part_val_b) {
            auto b = allocate(part_val_b, MemDomain::DeviceLocal);
            if (!b) return b.status();
            topk_part_vals_ = std::move(*b);
        }
        (void)hipSetDevice(dev_id_);
        dim3 g1(blocks, rows);
        hipLaunchKernelGGL(si::gpu::k_row_topk_stage1, g1, dim3(256u), 0, stream_->handle(),
                           static_cast<const float*>(logits.native_handle()),
                           static_cast<int32_t*>(topk_part_ids_->native_handle()),
                           static_cast<float*>(topk_part_vals_->native_handle()),
                           rows, cols, k, blocks);
        Status st = check_launch();
        if (!st) return st;
        dim3 g2(1u, rows);
        hipLaunchKernelGGL(si::gpu::k_row_topk_stage2, g2, dim3(256u), 0, stream_->handle(),
                           static_cast<const int32_t*>(topk_part_ids_->native_handle()),
                           static_cast<const float*>(topk_part_vals_->native_handle()),
                           static_cast<int32_t*>(out_ids.native_handle()),
                           static_cast<float*>(out_vals.native_handle()),
                           rows, n_cand, k);
        return check_launch();
    }

    Status op_gemm_nf2g32(Stream&, const Buffer& a, const Buffer& b_nf2,
                          Buffer& c, uint32_t M, uint32_t N, uint32_t K,
                          std::size_t sc_offset, float alpha = 1.0f) override {
        if (M == 0u || N == 0u || K == 0u || (K & 31u) != 0u) {
            return Status::invalid_argument("hip op_gemm_nf2g32 invalid shape");
        }
        (void)hipSetDevice(dev_id_);
        const auto* a_base = static_cast<const float*>(a.native_handle());
        const auto* qs_u8  = static_cast<const uint8_t*>(b_nf2.native_handle());
        const auto* qs     = static_cast<const uint2*>(b_nf2.native_handle());
        const auto* sc     = reinterpret_cast<const half*>(qs_u8 + sc_offset);
        auto* c_base       = static_cast<float*>(c.native_handle());
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)) || defined(__HIP_PLATFORM_AMD__)
        if (mma_kind_ == si::gpu::GpuMmaKind::Rdna3Wmma) {
            if (M == 1u) {
                hipLaunchKernelGGL(si::gpu::k_gemm_nf2g32_rdna3_m1_t8, dim3((N + 31u) / 32u), dim3(128u), 0, stream_->handle(),
                                   a_base, qs, sc, c_base, N, K, alpha);
                preq_invalidate(c.native_handle());
                return check_launch();
            }
            dim3 grd_wmma((N + 127u) / 128u, (M + 15u) / 16u);
            hipLaunchKernelGGL(si::gpu::k_gemm_nf2g32_rdna3_wmma_m16, grd_wmma, dim3(128u), 0, stream_->handle(),
                               a_base, qs, sc, c_base, M, N, K, alpha);
            preq_invalidate(c.native_handle());
            return check_launch();
        }
#endif
        const uint32_t grd = (N + 3u) / 4u;
        uint32_t m0 = 0u;
        while (m0 < M) {
            const uint32_t chunk = std::min<uint32_t>(16u, M - m0);
            const float* ap = a_base + static_cast<std::size_t>(m0) * K;
            float* cp = c_base + static_cast<std::size_t>(m0) * N;
            auto go = [&]<uint32_t MB>() {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(si::gpu::k_gemm_nf2g32_mb<MB>), dim3(grd), dim3(128u), 0, stream_->handle(),
                                   ap, qs, sc, cp, N, K, alpha);
            };
            switch (chunk) {
                case 1u:  go.template operator()<1u>();  break;
                case 2u:  go.template operator()<2u>();  break;
                case 3u:  go.template operator()<3u>();  break;
                case 4u:  go.template operator()<4u>();  break;
                case 5u:  go.template operator()<5u>();  break;
                case 6u:  go.template operator()<6u>();  break;
                case 7u:  go.template operator()<7u>();  break;
                case 8u:  go.template operator()<8u>();  break;
                case 9u:  go.template operator()<9u>();  break;
                case 10u: go.template operator()<10u>(); break;
                case 11u: go.template operator()<11u>(); break;
                case 12u: go.template operator()<12u>(); break;
                case 13u: go.template operator()<13u>(); break;
                case 14u: go.template operator()<14u>(); break;
                case 15u: go.template operator()<15u>(); break;
                case 16u: go.template operator()<16u>(); break;
                default: break;
            }
            Status st = check_launch();
            if (!st) return st;
            m0 += chunk;
        }
        preq_invalidate(c.native_handle());
        return Status::ok();
    }

    Status op_fused_gate_up_silu_nf2g32(Stream&, const Buffer& a,
                                        const Buffer& w_gate, std::size_t sc_off_g,
                                        const Buffer& w_up, std::size_t sc_off_u,
                                        Buffer& act_out, uint32_t M, uint32_t N, uint32_t K) override {
        if (mma_kind_ != si::gpu::GpuMmaKind::Rdna3Wmma || M == 0u || M > 16u || N == 0u || (K & 31u) != 0u) {
            return Status::unimplemented("hip op_fused_gate_up_silu_nf2g32 requires RDNA3 WMMA");
        }
        (void)hipSetDevice(dev_id_);
        const auto* qg = static_cast<const uint2*>(w_gate.native_handle());
        const auto* sg = reinterpret_cast<const half*>(static_cast<const uint8_t*>(w_gate.native_handle()) + sc_off_g);
        const auto* qu = static_cast<const uint2*>(w_up.native_handle());
        const auto* su = reinterpret_cast<const half*>(static_cast<const uint8_t*>(w_up.native_handle()) + sc_off_u);
        const uint32_t grd = (N + 127u) / 128u;
        hipLaunchKernelGGL(si::gpu::k_fused_gate_up_silu_nf2g32_rdna3_wmma_m16, dim3(grd), dim3(128u), 0, stream_->handle(),
                           static_cast<const float*>(a.native_handle()), qg, sg, qu, su,
                           static_cast<float*>(act_out.native_handle()), M, N, K);
        preq_invalidate(act_out.native_handle());
        return check_launch();
    }

private:
    static constexpr std::size_t kPinnedH2DBytes = 64u * 1024u;
    static constexpr std::size_t kLargePinnedH2DBytes = 2u * 1024u * 1024u;
    static constexpr uint32_t kH2DRingSlots = 16u;
    static constexpr std::size_t kPinnedD2HBytes = 1024u * 1024u;
    int dev_id_ = 0;
    uint32_t peer_enabled_mask_ = 0u;
    si::gpu::GpuMmaKind mma_kind_ = si::gpu::GpuMmaKind::None;
    void* pinned_h2d_ = nullptr;
    hipEvent_t h2d_ev_[kH2DRingSlots]{};
    bool h2d_in_flight_[kH2DRingSlots]{};
    uint32_t h2d_slot_ = 0u;
    void* large_pinned_h2d_ = nullptr;
    hipEvent_t large_h2d_ev_[kH2DRingSlots]{};
    bool large_h2d_in_flight_[kH2DRingSlots]{};
    uint32_t large_h2d_slot_ = 0u;
    hipStream_t bg_copy_stream_ = nullptr;
    hipEvent_t bg_copy_ev_ = nullptr;
    hipEvent_t bg_ev_[4]{};
    hipEvent_t bg_compute_ev_[4]{};
    static constexpr std::size_t kBgSmallBytes = 256u;
    static constexpr uint32_t kBgSmallSlots = 64u;
    void* bg_pinned_h2d_ = nullptr;
    void* bg_small_pinned_h2d_ = nullptr;
    uint32_t bg_small_slot_ = 0u;
    hipEvent_t bg_h2d_ev_[kH2DRingSlots]{};
    bool bg_h2d_in_flight_[kH2DRingSlots]{};
    uint32_t bg_h2d_slot_ = 0u;
    std::mutex bg_copy_mu_;
    std::atomic<bool> bg_copy_pending_{false};
    void* pinned_d2h_ = nullptr;
    static constexpr uint32_t kP2pSlotStrideU32 = 2u * 1024u * 1024u;
    hipEvent_t p2p_ev_ = nullptr;
    uint32_t* p2p_rx_bf16_ = nullptr;
    uint32_t* p2p_flags_ = nullptr;
    uint32_t* p2p_ctrs_ = nullptr;
    DeviceInfo info_{};
    std::unique_ptr<HipStream> stream_;
    struct PreqSlot {
        BufferPtr buf;
        const void* a = nullptr;
        uint32_t m = 0u;
        uint32_t k = 0u;
        uint8_t kind = 0u; // 1=Q8_1, 3=FP16x2
        uint64_t lru = 0u;
    };
    PreqSlot preq_[4];
    uint64_t preq_clock_ = 0u;
    BufferPtr bf16_act_;
    BufferPtr moe_x_f16_;
    BufferPtr hc_q8_act_;

    void preq_invalidate(const void* p) noexcept {
        if (!p) return;
        for (auto& s : preq_) {
            if (s.a == p) s.kind = 0u;
        }
    }
    void preq_invalidate_all() noexcept {
        for (auto& s : preq_) s.kind = 0u;
    }
    PreqSlot* preq_find(const void* a, uint32_t m, uint32_t k, uint8_t kind) noexcept {
        if (!a || kind == 0u) return nullptr;
        for (auto& s : preq_) {
            if (s.kind == kind && s.a == a && s.buf) {
                const bool ok = (s.m == m && s.k == k) ||
                                ((kind == 1u || kind == 3u) && s.m == 0u && s.k == m * k && (k & 31u) == 0u);
                if (ok) {
                    s.lru = ++preq_clock_;
                    return &s;
                }
            }
        }
        return nullptr;
    }
    PreqSlot* preq_alloc(const void* a, std::size_t bytes, const void* protect_a = nullptr) {
        auto fits = [bytes](const PreqSlot& s) { return s.buf && s.buf->size_bytes() >= bytes; };
        PreqSlot* pick = nullptr;
        if (a) {
            for (auto& s : preq_) {
                if (s.kind != 0u && s.a == a && s.a != protect_a && (!capturing_graph_ || fits(s))) { pick = &s; break; }
            }
        }
        if (!pick) {
            for (auto& s : preq_) {
                if (s.kind == 0u && (!protect_a || s.a != protect_a) && (!capturing_graph_ || fits(s))) { pick = &s; break; }
            }
        }
        if (!pick) {
            for (auto& s : preq_) {
                if (protect_a && s.kind != 0u && s.a == protect_a) continue;
                if (capturing_graph_ && !fits(s)) continue;
                if (!pick || s.lru < pick->lru) pick = &s;
            }
        }
        if (!pick) {
            if (capturing_graph_) return nullptr;
            pick = &preq_[0];
        }
        if (!fits(*pick)) {
            if (capturing_graph_) return nullptr;
            auto qb = allocate(bytes, MemDomain::DeviceLocal);
            if (!qb) return nullptr;
            pick->buf = std::move(*qb);
            pick->kind = 0u;
        }
        pick->lru = ++preq_clock_;
        return pick;
    }
    void preq_commit(PreqSlot* s, const void* a, uint32_t m, uint32_t k, uint8_t kind) noexcept {
        if (!s) return;
        for (auto& other : preq_) {
            if (&other != s && other.a == a) other.kind = 0u;
        }
        s->a = a;
        s->m = m;
        s->k = k;
        s->kind = kind;
        s->lru = ++preq_clock_;
    }
    BufferPtr splitk_po_;
    BufferPtr splitk_ml_;
    BufferPtr splitk_done_;
    BufferPtr gdn_conv_out_;
    BufferPtr gdn_c16_ws_;
    BufferPtr moe_top_ids_;
    BufferPtr moe_top_w_;
    BufferPtr moe_rtr_logits_;
    BufferPtr moe_rtr_done_;
    BufferPtr moe_gate_tmp_;
    BufferPtr moe_act_;
    BufferPtr moe_q8_act_;
    BufferPtr moe_exp_off_;
    BufferPtr moe_sorted_pair_;
    BufferPtr moe_active_exp_;
    BufferPtr hc_n_;
    BufferPtr hc_lo_;
    BufferPtr hc_lo_inj_;
    BufferPtr hc_gate_;
    BufferPtr shexp_act_;
    BufferPtr shexp_scale_;
    BufferPtr ple_gv_;
    BufferPtr ple_gvn_;
    BufferPtr topk_part_ids_;
    BufferPtr topk_part_vals_;
    static constexpr uint32_t kMaxGraphSlots = 16u;
    hipGraphExec_t decode_graph_exec_[kMaxGraphSlots]{};
    bool capturing_graph_ = false;
    uint32_t capturing_slot_ = 0u;
    uint32_t* d_pos_ = nullptr;
    uint32_t* d_pos_host_ = nullptr;
    uint32_t* h_pos_pinned_ = nullptr;
    std::unique_ptr<HipStream> aux_stream_;
    hipEvent_t aux_fork_ev_ = nullptr;
    hipEvent_t aux_join_ev_ = nullptr;
    bool aux_stream_init_tried_ = false;
    uint32_t pos_slot_ = 0u;
    static constexpr uint32_t kMaxArgmaxBatch = 16u;
    float* d_argmax_val_ = nullptr;
    int32_t* d_argmax_idx_ = nullptr;
    int32_t* d_argmax_out_ = nullptr;
    float* d_argmax_out_val_ = nullptr;
    int32_t* h_argmax_pinned_ = nullptr;
    float* h_argmax_val_pinned_ = nullptr;
    int32_t* d_argmax_host_idx_ = nullptr;
    float* d_argmax_host_val_ = nullptr;
    LogitFilterRow* d_lf_rows_ = nullptr;
    LogitFilterRow* h_lf_rows_pinned_ = nullptr;
    const void* hc_norm_ready_h_ = nullptr;
    const void* hc_norm_ready_wn_ = nullptr;
    uint32_t hc_norm_ready_tokens_ = 0u;
};

Device& HipBuffer::device() const noexcept { return dev_; }
Device& HipStream::device() const noexcept { return dev_; }

class HipBackend final : public Backend {
public:
    std::string name() const override { return "hip"; }
    std::string version() const override { return SI_VERSION_STRING; }

    Status initialize() override {
        int count = 0;
        hipError_t e = hipGetDeviceCount(&count);
        if (e != hipSuccess || count <= 0) {
            return Status::not_found("No AMD HIP/ROCm devices found");
        }
        for (int i = 0; i < count; ++i) {
            auto dev = std::make_unique<HipDevice>(i);
            if (dev->init()) {
                devices_.push_back(std::move(dev));
            }
        }
        if (devices_.empty()) return Status::not_found("No usable AMD HIP devices");
        return Status::ok();
    }

    std::vector<Device*> devices() override {
        std::vector<Device*> out;
        out.reserve(devices_.size());
        for (auto& d : devices_) out.push_back(d.get());
        return out;
    }

private:
    std::vector<std::unique_ptr<HipDevice>> devices_;
};

} // namespace

} // namespace si::hip

extern "C" {

si::Backend* si_create_backend(uint32_t* out_abi_version) {
    if (out_abi_version) *out_abi_version = SI_HAL_ABI_VERSION;
    return new si::hip::HipBackend();
}

void si_destroy_backend(si::Backend* backend) {
    delete backend;
}

} // extern "C"
