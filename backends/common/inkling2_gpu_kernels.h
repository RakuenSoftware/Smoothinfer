#pragma once

// ============================================================================
// Inkling 2 / Inkling 2 Mini (inkling2_loop) Dedicated GPU Kernels
//   1. k_inkling2_attn_res_mix          — Block Attention Residuals depth softmax mix
//   2. k_inkling2_sconv_res             — Stateful causal short conv + dynamic taps + residual
//   3. k_inkling2_l2clip_vnorm_kv_store — Fused Q/K/R L2-clip + log-tau + V weightless RMSNorm + KV store
//   4. k_inkling2_attn_rel_sink         — Relative-bias + attention-sink GQA attention + sigmoid(gate)
//   5. k_inkling2_rms_concat            — Controller [rms(x) | rms(msg)] concatenation
//   6. k_inkling2_controller_blend      — Controller gated blend: x - tanh(f)*x + tanh(g)*msg
//   7. k_inkling2_situ_mul              — SiTU softcapped activation
//
// Depends on KV device helpers already defined in attn_gpu_kernels.h.
// ============================================================================

#include <cstdint>
#include <cmath>

namespace si::gpu {

struct Inkling2StatePtrs {
    static constexpr uint32_t kMaxStates = 16u;
    const float* ptrs[kMaxStates];
};

// 1. Block Attention Residuals mix:
//    s_i = rms(states[i][t], eps)
//    p[q, t, i] = softmax_i( (s_i . query[q]) / sqrt(H) )
//    out[q, t, d] = sum_i p[q, t, i] * s_i[d]
//    Grid = (M, n_queries), Block = 256 threads.
__global__ void __launch_bounds__(256)
k_inkling2_attn_res_mix(Inkling2StatePtrs st, uint32_t n_states,
                        const float* __restrict__ query,
                        float* __restrict__ out,
                        uint32_t M, uint32_t n_queries, uint32_t H, float eps) {
    const uint32_t t = blockIdx.x;
    const uint32_t q = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (t >= M || q >= n_queries || n_states == 0u || n_states > Inkling2StatePtrs::kMaxStates) return;

    __shared__ float s_inv[Inkling2StatePtrs::kMaxStates];
    __shared__ float s_prob[Inkling2StatePtrs::kMaxStates];
    __shared__ float s_red[256];

    const float* qrow = query + static_cast<std::size_t>(q) * H;
    const float inv_sqrt_h = rsqrtf(static_cast<float>(H));

    // Pass 1: compute inv_rms[i] and raw score[i] = (rms(states[i]) . query) / sqrt(H)
    for (uint32_t i = 0u; i < n_states; ++i) {
        const float* srow = st.ptrs[i] + static_cast<std::size_t>(t) * H;
        float ss = 0.0f;
        float dot = 0.0f;
        for (uint32_t d = tid; d < H; d += 256u) {
            const float x = srow[d];
            ss = fmaf(x, x, ss);
            dot = fmaf(x, qrow[d], dot);
        }
        s_red[tid] = ss;
        __syncthreads();
        for (uint32_t s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(H) + eps);
        if (tid == 0u) s_inv[i] = inv_rms;

        s_red[tid] = dot;
        __syncthreads();
        for (uint32_t s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        if (tid == 0u) s_prob[i] = s_red[0] * inv_rms * inv_sqrt_h;
        __syncthreads();
    }

    // Softmax over n_states in lane 0
    if (tid == 0u) {
        float mx = s_prob[0];
        for (uint32_t i = 1u; i < n_states; ++i) mx = fmaxf(mx, s_prob[i]);
        float sum = 0.0f;
        for (uint32_t i = 0u; i < n_states; ++i) {
            s_prob[i] = expf(s_prob[i] - mx);
            sum += s_prob[i];
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (uint32_t i = 0u; i < n_states; ++i) s_prob[i] *= inv_sum;
    }
    __syncthreads();

    // Pass 2: weighted sum of rms-normed states -> out[(q * M + t) * H + d]
    float* dst = out + (static_cast<std::size_t>(q) * M + t) * H;
    for (uint32_t d = tid; d < H; d += 256u) {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < n_states; ++i) {
            const float* srow = st.ptrs[i] + static_cast<std::size_t>(t) * H;
            acc = fmaf(s_prob[i] * s_inv[i], srow[d], acc);
        }
        dst[d] = acc;
    }
}

// 2. Stateful causal short convolution with residual & optional per-head dynamic taps:
//    taps:     [kconv, C] (row = lag 0..kconv-1)
//    dyn_taps: optional [M, n_heads, kconv] (nullptr when static-only)
//    state:    [kconv - 1, C] where row s holds x[-(kconv - 1 - s)] (chronological: state[kconv-2] is most recent)
//    Grid = ((C + 255) / 256), Block = 256 threads.
__global__ void __launch_bounds__(256)
k_inkling2_sconv_res(const float* __restrict__ x,
                     const float* __restrict__ taps,
                     const float* __restrict__ dyn_taps,
                     float* __restrict__ state,
                     float* __restrict__ out,
                     uint32_t M, uint32_t C, uint32_t n_heads, uint32_t kconv,
                     uint32_t advance_state) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= C || kconv == 0u || kconv > 8u) return;

    const uint32_t km1 = kconv - 1u;
    const uint32_t head_dim = (n_heads > 0u) ? (C / n_heads) : C;
    const uint32_t h = (head_dim > 0u) ? (c / head_dim) : 0u;
    const float inv_norm = rsqrtf(static_cast<float>((dyn_taps ? 2u : 1u) * kconv + 1u));

    float hist[8];
    for (uint32_t s = 0u; s < km1; ++s) {
        hist[s] = state[static_cast<std::size_t>(s) * C + c];
    }
    float st_taps[8];
    for (uint32_t lag = 0u; lag < kconv; ++lag) {
        st_taps[lag] = taps[static_cast<std::size_t>(lag) * C + c];
    }

    for (uint32_t t = 0u; t < M; ++t) {
        const float xt = x[static_cast<std::size_t>(t) * C + c];
        const float* dt_row = dyn_taps ? (dyn_taps + (static_cast<std::size_t>(t) * n_heads + h) * kconv) : nullptr;
        float acc = 0.0f;
        for (uint32_t lag = 0u; lag < kconv; ++lag) {
            const float xs = (lag == 0u) ? xt : hist[km1 - lag];
            const float w = st_taps[lag] + (dt_row ? dt_row[lag] : 0.0f);
            acc = fmaf(xs, w, acc);
        }
        out[static_cast<std::size_t>(t) * C + c] = (xt + acc) * inv_norm;

        // Shift chronological ring buffer left by 1 and push xt at hist[km1 - 1]
        if (km1 > 0u) {
            for (uint32_t s = 0u; s + 1u < km1; ++s) hist[s] = hist[s + 1u];
            hist[km1 - 1u] = xt;
        }
    }

    if (advance_state && km1 > 0u) {
        for (uint32_t s = 0u; s < km1; ++s) {
            state[static_cast<std::size_t>(s) * C + c] = hist[s];
        }
    }
}

// 3. Fused Q/R scale + L2-clip + optional tau, K L2-clip + KV store, V weightless RMSNorm + KV store.
//    Grid = (M, nh + 2 * nkv), Block = 64 threads.
__global__ void __launch_bounds__(64)
k_inkling2_l2clip_vnorm_kv_store(float* __restrict__ Q, const float* __restrict__ QScale,
                                 const float* __restrict__ KSrc, const float* __restrict__ VSrc,
                                 float* __restrict__ R, const float* __restrict__ RScale,
                                 uint32_t* __restrict__ KDst, uint32_t* __restrict__ VDst,
                                 uint32_t M, uint32_t pos_offset,
                                 uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                 float qk_clip, float rel_clip,
                                 float log_n_floor, float log_alpha, float eps,
                                 uint32_t kv_dtype) {
    const uint32_t tok = blockIdx.x;
    const uint32_t hh  = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (tok >= M || hh >= nh + 2u * nkv) return;

    __shared__ float s_head[512];
    __shared__ float s_red[64];
    __shared__ uint8_t s_fp8[32];

    const uint32_t dst_pos = pos_offset + tok;
    float tau = 1.0f;
    if (log_n_floor > 0.0f && log_alpha != 0.0f) {
        const float ratio = static_cast<float>(dst_pos + 1u) / log_n_floor;
        if (ratio > 1.0f) tau = 1.0f + log_alpha * logf(ratio);
    }

    if (hh < nh) {
        // Q head: scale * q -> L2 clip(qk_clip) -> * tau
        float* qp = Q + (static_cast<std::size_t>(tok) * nh + hh) * hd;
        const float* qsc_row = QScale ? (QScale + static_cast<std::size_t>(hh) * hd) : nullptr;
        float ss = 0.0f;
        for (uint32_t d = tid; d < hd; d += 64u) {
            const float v = qp[d] * (qsc_row ? qsc_row[d] : 1.0f);
            s_head[d] = v;
            ss = fmaf(v, v, ss);
        }
        s_red[tid] = ss;
        __syncthreads();
        for (uint32_t st = 32u; st > 0u; st >>= 1u) {
            if (tid < st) s_red[tid] += s_red[tid + st];
            __syncthreads();
        }
        float q_mult = tau;
        if (qk_clip > 0.0f) {
            const float norm = sqrtf(s_red[0]);
            const float clip_f = fminf(1.0f, fmaxf(0.0f, qk_clip / (norm + 1e-6f)));
            q_mult *= clip_f;
        }
        for (uint32_t d = tid; d < hd; d += 64u) qp[d] = s_head[d] * q_mult;

        // Fused R head: scale * r -> L2 clip(rel_clip) -> * tau
        if (R && d_rel > 0u) {
            float* rp = R + (static_cast<std::size_t>(tok) * nh + hh) * d_rel;
            const float* rsc_row = RScale ? (RScale + static_cast<std::size_t>(hh) * d_rel) : nullptr;
            float rss = 0.0f;
            for (uint32_t d = tid; d < d_rel; d += 64u) {
                const float v = rp[d] * (rsc_row ? rsc_row[d] : 1.0f);
                s_head[d] = v;
                rss = fmaf(v, v, rss);
            }
            s_red[tid] = rss;
            __syncthreads();
            for (uint32_t st = 32u; st > 0u; st >>= 1u) {
                if (tid < st) s_red[tid] += s_red[tid + st];
                __syncthreads();
            }
            float r_mult = tau;
            if (rel_clip > 0.0f) {
                const float norm = sqrtf(s_red[0]);
                const float clip_f = fminf(1.0f, fmaxf(0.0f, rel_clip / (norm + 1e-6f)));
                r_mult *= clip_f;
            }
            for (uint32_t d = tid; d < d_rel; d += 64u) rp[d] = s_head[d] * r_mult;
        }
        return;
    }

    const bool is_k = (hh < nh + nkv);
    const uint32_t kvh = is_k ? (hh - nh) : (hh - nh - nkv);
    const float* src = (is_k ? KSrc : VSrc) + (static_cast<std::size_t>(tok) * nkv + kvh) * hd;
    const uint32_t h_words = kv_head_words_dev(kv_dtype, hd);
    uint32_t* dst = (is_k ? KDst : VDst) + (static_cast<std::size_t>(dst_pos) * nkv + kvh) * h_words;

    float ss = 0.0f;
    for (uint32_t d = tid; d < hd; d += 64u) {
        const float v = src[d];
        s_head[d] = v;
        ss = fmaf(v, v, ss);
    }
    s_red[tid] = ss;
    __syncthreads();
    for (uint32_t st = 32u; st > 0u; st >>= 1u) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }

    if (is_k) {
        if (qk_clip > 0.0f) {
            const float norm = sqrtf(s_red[0]);
            const float clip_f = fminf(1.0f, fmaxf(0.0f, qk_clip / (norm + 1e-6f)));
            for (uint32_t d = tid; d < hd; d += 64u) s_head[d] *= clip_f;
        }
    } else {
        const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(hd) + eps);
        for (uint32_t d = tid; d < hd; d += 64u) s_head[d] *= inv_rms;
    }
    __syncthreads();

    if (kv_dtype == 0u) {
        for (uint32_t d = tid; d < hd; d += 64u) dst[d] = __float_as_uint(s_head[d]);
        return;
    }
    if (kv_dtype == 1u) {
        const uint32_t half_hd = hd >> 1u;
        for (uint32_t i = tid; i < half_hd; i += 64u) {
            dst[i] = kv_f32_to_f16(s_head[2u * i]) | (kv_f32_to_f16(s_head[2u * i + 1u]) << 16u);
        }
        return;
    }

    float am = 0.0f;
    for (uint32_t d = tid; d < hd; d += 64u) am = fmaxf(am, fabsf(s_head[d]));
    s_red[tid] = am;
    __syncthreads();
    for (uint32_t st = 32u; st > 0u; st >>= 1u) {
        if (tid < st) s_red[tid] = fmaxf(s_red[tid], s_red[tid + st]);
        __syncthreads();
    }
    const float amax = s_red[0];

    if (kv_dtype == 2u) {
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (tid == 0u) dst[0] = __float_as_uint(sc);
        const uint32_t n_words = (hd + 3u) >> 2u;
        for (uint32_t w = tid; w < n_words; w += 64u) {
            uint32_t pk = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t d = (w << 2u) + k;
                if (d < hd) {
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
        const uint32_t n_blks = (hd + 15u) >> 4u;
        const uint32_t sc_w   = (n_blks + 3u) >> 2u;
        const uint32_t dat_w  = (((hd + 1u) >> 1u) + 3u) >> 2u;
        const float inv_head_6 = (head_scale > 0.0f) ? (1.0f / (6.0f * head_scale)) : 0.0f;
        if (tid < n_blks) {
            const uint32_t d0 = tid << 4u;
            const uint32_t d1 = min(d0 + 16u, hd);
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
                const float v0 = (d0 < hd) ? (s_head[d0] * inv_s) : 0.0f;
                const float v1 = (d0 + 1u < hd) ? (s_head[d0 + 1u] * inv_s) : 0.0f;
                pk |= kv_f32x2_to_fp4_e2m1x2(v0, v1) << (p * 8u);
            }
            dst[1u + sc_w + w] = pk;
        }
    }
}

// 4. Inkling 2 Attention with Relative Distance Bias + Per-Head Attention Sink Logit + Sigmoid Gate:
//    Compile-time specialized on KV_DTYPE (0=F32, 1=F16, 2=I8, 5=NVFP4) + Split-K decode for full SM occupancy!
template <uint32_t KV_DTYPE>
__device__ __forceinline__ float ik2_decode_kv_elem(const uint32_t* __restrict__ head_ptr,
                                                    uint32_t d, uint32_t hd, float head_scale, uint32_t sc_w) {
    if constexpr (KV_DTYPE == 0u) {
        return __uint_as_float(__ldg(head_ptr + d));
    } else if constexpr (KV_DTYPE == 1u) {
        const uint32_t pk = __ldg(head_ptr + (d >> 1u));
        return kv_f16_to_f32(static_cast<uint16_t>((d & 1u) ? (pk >> 16u) : (pk & 0xFFFFu)));
    } else if constexpr (KV_DTYPE == 2u) {
        const uint32_t pk = __ldg(head_ptr + 1u + (d >> 2u));
        const int8_t qi = static_cast<int8_t>((pk >> ((d & 3u) * 8u)) & 0xFFu);
        return static_cast<float>(qi) * head_scale;
    } else if constexpr (KV_DTYPE == 5u) {
        const uint32_t blk = d >> 4u;
        const uint32_t fp8 = (__ldg(head_ptr + 1u + (blk >> 2u)) >> ((blk & 3u) * 8u)) & 0xFFu;
        const float eff_s = head_scale * kv_fp8_e4m3_pos_to_f32(fp8);
        const uint32_t pk = __ldg(head_ptr + 1u + sc_w + (d >> 3u));
        const uint32_t nib = (pk >> ((d & 7u) * 4u)) & 0x0Fu;
        return kv_fp4_e2m1_to_f32(nib) * eff_s;
    }
    return 0.0f;
}

template <uint32_t KV_DTYPE>
__global__ void __launch_bounds__(128)
k_inkling2_attn_rel_sink(const float* __restrict__ Q,
                         const uint32_t* __restrict__ KCache,
                         const uint32_t* __restrict__ VCache,
                         const float* __restrict__ R,
                         const float* __restrict__ RelProjT,
                         const float* __restrict__ Sink,
                         const float* __restrict__ Gate,
                         float* __restrict__ Out,
                         uint32_t M, uint32_t seq_kv, uint32_t pos_offset,
                         uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                         uint32_t extent, uint32_t window) {
    const uint32_t tq  = blockIdx.x;
    const uint32_t h   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (tq >= M || h >= nh || hd > 256u) return;

    const uint32_t gqa = nh / nkv;
    const uint32_t kvh = h / gqa;
    const uint32_t pos_q = pos_offset + tq;
    const uint32_t max_kv = min(seq_kv, pos_q + 1u);
    const uint32_t min_kv = (window > 0u && max_kv > window) ? (max_kv - window) : 0u;
    const uint32_t h_words = kv_head_words_dev(KV_DTYPE, hd);
    const uint32_t sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
    const float inv_sqrt_hd = rsqrtf(static_cast<float>(hd));

    __shared__ float s_q[256];
    __shared__ float s_r[64];
    __shared__ float s_wmax[4];
    __shared__ float s_wsum[4];
    __shared__ float s_wo[4][256];

    const float* qp = Q + (static_cast<std::size_t>(tq) * nh + h) * hd;
    for (uint32_t d = tid; d < hd; d += 128u) s_q[d] = qp[d];
    if (R && d_rel > 0u && d_rel <= 64u) {
        const float* rp = R + (static_cast<std::size_t>(tq) * nh + h) * d_rel;
        for (uint32_t d = tid; d < d_rel; d += 128u) s_r[d] = rp[d];
    }
    __syncthreads();

    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t n_iters = (hd + 31u) >> 5u;
    float q_reg[8];
    #pragma unroll
    for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t d = it * 32u + lane;
        q_reg[it] = (d < hd) ? s_q[d] : 0.0f;
    }

    float w_max = -3.402823466e+38f;
    float w_sum = 0.0f;

    for (uint32_t j = min_kv + warp; j < max_kv; j += 4u) {
        const uint32_t* kptr = KCache + (static_cast<std::size_t>(j) * nkv + kvh) * h_words;
        const float ksc = (KV_DTYPE == 2u || KV_DTYPE == 5u) ? __uint_as_float(__ldg(kptr)) : 1.0f;
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            if (it < n_iters) {
                const uint32_t d = it * 32u + lane;
                if (d < hd) dot = fmaf(q_reg[it], ik2_decode_kv_elem<KV_DTYPE>(kptr, d, hd, ksc, sc_w), dot);
            }
        }
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);

        float bias = 0.0f;
        const uint32_t dist = pos_q - j;
        if (RelProjT && R && d_rel > 0u && dist < extent) {
            const float* proj_row = RelProjT + static_cast<std::size_t>(dist) * d_rel;
            float rb = 0.0f;
            for (uint32_t dr = lane; dr < d_rel; dr += 32u) {
                rb = fmaf(s_r[dr], __ldg(proj_row + dr), rb);
            }
            rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 16);
            rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 8);
            rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 4);
            rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 2);
            rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 1);
            bias = rb;
        }

        const float score = dot * inv_sqrt_hd + bias;
        const float m_new = fmaxf(w_max, score);
        const float alpha = (w_max > -1.0e30f) ? expf(w_max - m_new) : 0.0f;
        const float p = expf(score - m_new);
        w_sum = w_sum * alpha + p;
        w_max = m_new;

        const uint32_t* vptr = VCache + (static_cast<std::size_t>(j) * nkv + kvh) * h_words;
        const float vsc = (KV_DTYPE == 2u || KV_DTYPE == 5u) ? __uint_as_float(__ldg(vptr)) : 1.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            if (it < n_iters) {
                const uint32_t d = it * 32u + lane;
                if (d < hd) o_reg[it] = fmaf(p, ik2_decode_kv_elem<KV_DTYPE>(vptr, d, hd, vsc, sc_w), o_reg[it] * alpha);
            }
        }
    }

    if (lane == 0u) {
        s_wmax[warp] = w_max;
        s_wsum[warp] = w_sum;
    }
    #pragma unroll
    for (uint32_t it = 0u; it < 8u; ++it) {
        if (it < n_iters) {
            const uint32_t d = it * 32u + lane;
            if (d < hd) s_wo[warp][d] = o_reg[it];
        }
    }
    __syncthreads();

    const float sink_logit = Sink ? Sink[static_cast<std::size_t>(tq) * nh + h] : -3.402823466e+38f;
    float g_max = sink_logit;
    for (uint32_t w = 0u; w < 4u; ++w) g_max = fmaxf(g_max, s_wmax[w]);

    float g_sum = Sink ? expf(sink_logit - g_max) : 0.0f;
    float w_scale[4];
    for (uint32_t w = 0u; w < 4u; ++w) {
        const float sc = (s_wmax[w] > -1.0e30f) ? expf(s_wmax[w] - g_max) : 0.0f;
        w_scale[w] = sc;
        g_sum += s_wsum[w] * sc;
    }
    const float inv_gsum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

    const float* gp = Gate ? (Gate + (static_cast<std::size_t>(tq) * nh + h) * hd) : nullptr;
    float* op = Out + (static_cast<std::size_t>(tq) * nh + h) * hd;
    for (uint32_t d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint32_t w = 0u; w < 4u; ++w) acc = fmaf(w_scale[w], s_wo[w][d], acc);
        float val = acc * inv_gsum;
        if (gp) {
            const float gv = gp[d];
            val *= 1.0f / (1.0f + expf(-gv));
        }
        op[d] = val;
    }
}

// 4a-prefill. Tiled Br=4, Bc=32 FlashAttention-style prefill kernel for Inkling 2 (hd <= 128).
//     Grid = ((M + 3)/4, nh), Block = 128 (4 warps, 1 warp per query).
//     Each Bc=32 KV tile is decoded ONCE into shared memory and reused across all 4 queries (4x less KV DRAM!).
//     All __shfl_xor_sync calls execute unconditionally across 32 lanes (zero intra-warp divergence).
template <uint32_t KV_DTYPE>
__global__ void __launch_bounds__(128)
k_inkling2_attn_rel_sink_prefill(const float* __restrict__ Q,
                                 const uint32_t* __restrict__ KCache,
                                 const uint32_t* __restrict__ VCache,
                                 const float* __restrict__ R,
                                 const float* __restrict__ RelProjT,
                                 const float* __restrict__ Sink,
                                 const float* __restrict__ Gate,
                                 float* __restrict__ Out,
                                 uint32_t M, uint32_t seq_kv, uint32_t pos_offset,
                                 uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                 uint32_t extent, uint32_t window) {
    constexpr uint32_t BR = 4u;
    constexpr uint32_t BC = 32u;
    const uint32_t q_base = blockIdx.x * BR;
    const uint32_t h      = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    if (h >= nh || hd > 128u) return;

    const uint32_t tq = q_base + warp;
    const bool q_valid = (tq < M);
    const uint32_t gqa = nh / nkv;
    const uint32_t kvh = h / gqa;
    const uint32_t pos_q = pos_offset + (q_valid ? tq : (M - 1u));
    const uint32_t max_kv_q = min(seq_kv, pos_q + 1u);
    const uint32_t min_kv_q = (window > 0u && max_kv_q > window) ? (max_kv_q - window) : 0u;

    const uint32_t blk_last_q = min(M - 1u, q_base + BR - 1u);
    const uint32_t tile_end   = min(seq_kv, pos_offset + blk_last_q + 1u);
    const uint32_t blk_first_max = min(seq_kv, pos_offset + q_base + 1u);
    const uint32_t tile_start = (window > 0u && blk_first_max > window) ? (blk_first_max - window) : 0u;

    const uint32_t h_words = kv_head_words_dev(KV_DTYPE, hd);
    const uint32_t sc_w    = (((hd + 15u) >> 4u) + 3u) >> 2u;
    const float inv_sqrt_hd = rsqrtf(static_cast<float>(hd));

    __shared__ float s_k[BC][128];
    __shared__ float s_v[BC][128];

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t n_iters = (hd + 31u) >> 5u;
    if (q_valid) {
        const float* qp = Q + (static_cast<std::size_t>(tq) * nh + h) * hd;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t d = it * 32u + lane;
            if (d < hd) q_reg[it] = qp[d];
        }
    }
    float r_reg[2] = {0.0f, 0.0f};
    if (q_valid && R && d_rel > 0u && d_rel <= 64u) {
        const float* rp = R + (static_cast<std::size_t>(tq) * nh + h) * d_rel;
        if (lane < d_rel) r_reg[0] = rp[lane];
        if (lane + 32u < d_rel) r_reg[1] = rp[lane + 32u];
    }

    float w_max = -3.402823466e+38f;
    float w_sum = 0.0f;

    for (uint32_t j0 = tile_start; j0 < tile_end; j0 += BC) {
        const uint32_t tile_n = min(BC, tile_end - j0);
        // Cooperatively decode K and V for this Bc=32 tile (4 threads per KV position -> 32 positions in 1 pass!)
        for (uint32_t idx = tid; idx < tile_n * hd; idx += 128u) {
            const uint32_t jj = idx / hd;
            const uint32_t d  = idx - jj * hd;
            const uint32_t j  = j0 + jj;
            const uint32_t* kptr = KCache + (static_cast<std::size_t>(j) * nkv + kvh) * h_words;
            const uint32_t* vptr = VCache + (static_cast<std::size_t>(j) * nkv + kvh) * h_words;
            const float ksc = (KV_DTYPE == 2u || KV_DTYPE == 5u) ? __uint_as_float(__ldg(kptr)) : 1.0f;
            const float vsc = (KV_DTYPE == 2u || KV_DTYPE == 5u) ? __uint_as_float(__ldg(vptr)) : 1.0f;
            s_k[jj][d] = ik2_decode_kv_elem<KV_DTYPE>(kptr, d, hd, ksc, sc_w);
            s_v[jj][d] = ik2_decode_kv_elem<KV_DTYPE>(vptr, d, hd, vsc, sc_w);
        }
        __syncthreads();

        if (q_valid) {
            // Entire warp shares q_valid, min_kv_q, max_kv_q, pos_q -> 100% warp-uniform!
            const uint32_t jj_lo = (min_kv_q > j0) ? min(tile_n, min_kv_q - j0) : 0u;
            const uint32_t jj_hi = (max_kv_q > j0) ? min(tile_n, max_kv_q - j0) : 0u;
            for (uint32_t jj = jj_lo; jj < jj_hi; ++jj) {
                const uint32_t j = j0 + jj;
                float dot = 0.0f;
                #pragma unroll
                for (uint32_t it = 0u; it < 4u; ++it) {
                    if (it < n_iters) {
                        const uint32_t d = it * 32u + lane;
                        if (d < hd) dot = fmaf(q_reg[it], s_k[jj][d], dot);
                    }
                }
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);

                float bias = 0.0f;
                const uint32_t dist = pos_q - j;
                if (RelProjT && R && d_rel > 0u && d_rel <= 64u && dist < extent) {
                    const float* proj_row = RelProjT + static_cast<std::size_t>(dist) * d_rel;
                    float rb = 0.0f;
                    if (lane < d_rel) rb = fmaf(r_reg[0], __ldg(proj_row + lane), rb);
                    if (lane + 32u < d_rel) rb = fmaf(r_reg[1], __ldg(proj_row + lane + 32u), rb);
                    rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 16);
                    rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 8);
                    rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 4);
                    rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 2);
                    rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 1);
                    bias = rb;
                }

                const float score = dot * inv_sqrt_hd + bias;
                const float m_new = fmaxf(w_max, score);
                const float alpha = (w_max > -1.0e30f) ? expf(w_max - m_new) : 0.0f;
                const float p = expf(score - m_new);
                w_sum = w_sum * alpha + p;
                w_max = m_new;

                #pragma unroll
                for (uint32_t it = 0u; it < 4u; ++it) {
                    if (it < n_iters) {
                        const uint32_t d = it * 32u + lane;
                        if (d < hd) o_reg[it] = fmaf(p, s_v[jj][d], o_reg[it] * alpha);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const float sink_logit = Sink ? Sink[static_cast<std::size_t>(tq) * nh + h] : -3.402823466e+38f;
        const float g_max = fmaxf(w_max, sink_logit);
        const float o_sc  = (w_max > -1.0e30f) ? expf(w_max - g_max) : 0.0f;
        const float g_sum = w_sum * o_sc + (Sink ? expf(sink_logit - g_max) : 0.0f);
        const float inv_gsum = (g_sum > 0.0f) ? (o_sc / g_sum) : 0.0f;
        const float* gp = Gate ? (Gate + (static_cast<std::size_t>(tq) * nh + h) * hd) : nullptr;
        float* op = Out + (static_cast<std::size_t>(tq) * nh + h) * hd;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            if (it < n_iters) {
                const uint32_t d = it * 32u + lane;
                if (d < hd) {
                    float val = o_reg[it] * inv_gsum;
                    if (gp) {
                        const float gv = gp[d];
                        val *= 1.0f / (1.0f + expf(-gv));
                    }
                    op[d] = val;
                }
            }
        }
    }
}

// 4a-fa2. FP16 Tensor Core FlashAttention-2 (Br=64, Bc=32, mma.m16n8k16) for Inkling 2 prefill (hd <= 128, hd % 16 == 0).
//         Grid = ((M + 63)/64, nh), Block = 128 (4 warps x 16 queries = 64 queries/block -> 16x less KV DRAM!).
//         100% warp-convergent 4-lane online softmax + tile-skipped relative-position bias + per-head Sink + sigmoid(Gate).
template <uint32_t KV_DTYPE>
__global__ void __launch_bounds__(128, 3)
k_inkling2_attn_rel_sink_fa2_tc(const float* __restrict__ Q,
                                const uint32_t* __restrict__ KCache,
                                const uint32_t* __restrict__ VCache,
                                const float* __restrict__ R,
                                const float* __restrict__ RelProjT,
                                const float* __restrict__ Sink,
                                const float* __restrict__ Gate,
                                float* __restrict__ Out,
                                uint32_t M, uint32_t seq_kv, uint32_t pos_offset,
                                uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                uint32_t extent, uint32_t window) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr uint32_t BR = 64u;
    constexpr uint32_t BC = 32u;
    constexpr uint32_t kLdm = 136u;
    const uint32_t q_base = blockIdx.x * BR;
    const uint32_t h      = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t grp    = lane >> 2u;   // 0..7
    const uint32_t t_in   = lane & 3u;    // 0..3
    if (h >= nh || hd > 128u || (hd & 15u) != 0u) return;

    const uint32_t gqa = nh / nkv;
    const uint32_t kvh = h / gqa;
    const uint32_t r_base = warp * 16u;
    const uint32_t r0 = r_base + grp;
    const uint32_t r1 = r0 + 8u;
    const uint32_t tq0 = q_base + r0;
    const uint32_t tq1 = q_base + r1;
    const uint32_t pos_q0 = pos_offset + tq0;
    const uint32_t pos_q1 = pos_offset + tq1;
    const uint32_t max_kv0 = min(seq_kv, pos_q0 + 1u);
    const uint32_t max_kv1 = min(seq_kv, pos_q1 + 1u);
    const uint32_t min_kv0 = (window > 0u && max_kv0 > window) ? (max_kv0 - window) : 0u;
    const uint32_t min_kv1 = (window > 0u && max_kv1 > window) ? (max_kv1 - window) : 0u;

    const uint32_t blk_last_q = min(M - 1u, q_base + BR - 1u);
    const uint32_t tile_end   = min(seq_kv, pos_offset + blk_last_q + 1u);
    const uint32_t blk_first_max = min(seq_kv, pos_offset + q_base + 1u);
    const uint32_t tile_start = (window > 0u && blk_first_max > window) ? (blk_first_max - window) : 0u;

    const uint32_t h_words = kv_head_words_dev(KV_DTYPE, hd);
    const uint32_t sc_w    = (((hd + 15u) >> 4u) + 3u) >> 2u;
    const float inv_sqrt_hd = rsqrtf(static_cast<float>(hd));
    const uint32_t n_hd_tiles = hd >> 3u; // <= 16

    __shared__ __align__(16) half s_Q[BR][kLdm];
    __shared__ __align__(16) half s_KV[BC][kLdm];
    __shared__ __align__(16) half s_P[BR][40];

    // 1. Load Q[q_base..q_base+63][0..hd-1] into s_Q (half)
    for (uint32_t idx = tid; idx < BR * hd; idx += 128u) {
        const uint32_t r = idx / hd;
        const uint32_t d = idx - r * hd;
        const uint32_t tq = q_base + r;
        float v = 0.0f;
        if (tq < M) v = Q[(static_cast<std::size_t>(tq) * nh + h) * hd + d];
        s_Q[r][d] = __float2half(v);
    }
    __syncthreads();

    float o_acc[16][4];
#pragma unroll
    for (uint32_t nt = 0u; nt < 16u; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    float m_row0 = -1.0e30f, l_row0 = 0.0f;
    float m_row1 = -1.0e30f, l_row1 = 0.0f;

    const float* rp0 = (RelProjT && R && d_rel > 0u && tq0 < M) ? (R + (static_cast<std::size_t>(tq0) * nh + h) * d_rel) : nullptr;
    const float* rp1 = (RelProjT && R && d_rel > 0u && tq1 < M) ? (R + (static_cast<std::size_t>(tq1) * nh + h) * d_rel) : nullptr;

    const uint32_t a_ld_row = r_base + (lane & 15u);
    const uint32_t a_ld_col = (lane >> 4u) << 3u;
    const uint32_t k_ld_off = lane & 7u;
    const uint32_t k_ld_col = ((lane >> 3u) & 1u) << 3u;

    for (uint32_t j0 = tile_start; j0 < tile_end; j0 += BC) {
        const uint32_t tile_n = min(BC, tile_end - j0);

        // 2. Decode K tile into s_KV[BC][kLdm]
        for (uint32_t idx = tid; idx < BC * hd; idx += 128u) {
            const uint32_t jj = idx / hd;
            const uint32_t d  = idx - jj * hd;
            float v = 0.0f;
            if (jj < tile_n) {
                const uint32_t j = j0 + jj;
                const uint32_t* kptr = KCache + (static_cast<std::size_t>(j) * nkv + kvh) * h_words;
                const float ksc = (KV_DTYPE == 2u || KV_DTYPE == 5u) ? __uint_as_float(__ldg(kptr)) : 1.0f;
                v = ik2_decode_kv_elem<KV_DTYPE>(kptr, d, hd, ksc, sc_w);
            }
            s_KV[jj][d] = __float2half(v);
        }
        __syncthreads();

        // 3. Tensor Core S[16, 32] = Q[16, hd] @ K[32, hd]^T
        float s[4][4];
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            s[nb][0] = 0.0f; s[nb][1] = 0.0f; s[nb][2] = 0.0f; s[nb][3] = 0.0f;
        }
        for (uint32_t kk = 0u; kk < hd; kk += 16u) {
            uint32_t a0, a1, a2, a3;
            fa2_ldmatrix_x4(a0, a1, a2, a3, &s_Q[a_ld_row][kk + a_ld_col]);
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                uint32_t b0, b1;
                fa2_ldmatrix_x2(b0, b1, &s_KV[nb * 8u + k_ld_off][kk + k_ld_col]);
                fa2_mma_m16n8k16(s[nb][0], s[nb][1], s[nb][2], s[nb][3], a0, a1, a2, a3, b0, b1);
            }
        }

        // 4. Scale + Relative-position bias + Causal/Sliding mask + 4-lane warp-convergent online softmax
        float tm0 = -1.0e30f;
        float tm1 = -1.0e30f;
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t j_a = j0 + nb * 8u + (t_in << 1u);
            const uint32_t j_b = j_a + 1u;

            if (tq0 < M && j_a >= min_kv0 && j_a < max_kv0) {
                float sc = s[nb][0] * inv_sqrt_hd;
                const uint32_t dist = pos_q0 - j_a;
                if (rp0 && dist < extent) {
                    const float* pr = RelProjT + static_cast<std::size_t>(dist) * d_rel;
                    float rb = 0.0f;
                    for (uint32_t dr = 0u; dr < d_rel; ++dr) rb = fmaf(__ldg(rp0 + dr), __ldg(pr + dr), rb);
                    sc += rb;
                }
                s[nb][0] = sc;
                tm0 = fmaxf(tm0, sc);
            } else {
                s[nb][0] = -1.0e30f;
            }
            if (tq0 < M && j_b >= min_kv0 && j_b < max_kv0) {
                float sc = s[nb][1] * inv_sqrt_hd;
                const uint32_t dist = pos_q0 - j_b;
                if (rp0 && dist < extent) {
                    const float* pr = RelProjT + static_cast<std::size_t>(dist) * d_rel;
                    float rb = 0.0f;
                    for (uint32_t dr = 0u; dr < d_rel; ++dr) rb = fmaf(__ldg(rp0 + dr), __ldg(pr + dr), rb);
                    sc += rb;
                }
                s[nb][1] = sc;
                tm0 = fmaxf(tm0, sc);
            } else {
                s[nb][1] = -1.0e30f;
            }

            if (tq1 < M && j_a >= min_kv1 && j_a < max_kv1) {
                float sc = s[nb][2] * inv_sqrt_hd;
                const uint32_t dist = pos_q1 - j_a;
                if (rp1 && dist < extent) {
                    const float* pr = RelProjT + static_cast<std::size_t>(dist) * d_rel;
                    float rb = 0.0f;
                    for (uint32_t dr = 0u; dr < d_rel; ++dr) rb = fmaf(__ldg(rp1 + dr), __ldg(pr + dr), rb);
                    sc += rb;
                }
                s[nb][2] = sc;
                tm1 = fmaxf(tm1, sc);
            } else {
                s[nb][2] = -1.0e30f;
            }
            if (tq1 < M && j_b >= min_kv1 && j_b < max_kv1) {
                float sc = s[nb][3] * inv_sqrt_hd;
                const uint32_t dist = pos_q1 - j_b;
                if (rp1 && dist < extent) {
                    const float* pr = RelProjT + static_cast<std::size_t>(dist) * d_rel;
                    float rb = 0.0f;
                    for (uint32_t dr = 0u; dr < d_rel; ++dr) rb = fmaf(__ldg(rp1 + dr), __ldg(pr + dr), rb);
                    sc += rb;
                }
                s[nb][3] = sc;
                tm1 = fmaxf(tm1, sc);
            } else {
                s[nb][3] = -1.0e30f;
            }
        }

        // Unconditional 4-lane max reduction (zero Blackwell divergence!)
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));

        const float m_new0 = fmaxf(m_row0, tm0);
        const float m_new1 = fmaxf(m_row1, tm1);
        const float alpha0 = (m_row0 > -1.0e29f && m_new0 > -1.0e29f) ? expf(m_row0 - m_new0) : 1.0f;
        const float alpha1 = (m_row1 > -1.0e29f && m_new1 > -1.0e29f) ? expf(m_row1 - m_new1) : 1.0f;

        float tl0 = 0.0f, tl1 = 0.0f;
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t col = nb * 8u + (t_in << 1u);
            const float p00 = (s[nb][0] > -1.0e29f) ? expf(s[nb][0] - m_new0) : 0.0f;
            const float p01 = (s[nb][1] > -1.0e29f) ? expf(s[nb][1] - m_new0) : 0.0f;
            const float p10 = (s[nb][2] > -1.0e29f) ? expf(s[nb][2] - m_new1) : 0.0f;
            const float p11 = (s[nb][3] > -1.0e29f) ? expf(s[nb][3] - m_new1) : 0.0f;
            tl0 += p00 + p01;
            tl1 += p10 + p11;
            *reinterpret_cast<__half2*>(&s_P[r0][col]) = __floats2half2_rn(p00, p01);
            *reinterpret_cast<__half2*>(&s_P[r1][col]) = __floats2half2_rn(p10, p11);
        }
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);

        l_row0 = l_row0 * alpha0 + tl0;
        l_row1 = l_row1 * alpha1 + tl1;
        m_row0 = m_new0;
        m_row1 = m_new1;

#pragma unroll
        for (uint32_t nt = 0u; nt < 16u; ++nt) {
            if (nt < n_hd_tiles) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }
        }
        __syncthreads();

        // 5. Decode V tile into s_KV[BC][kLdm]
        for (uint32_t idx = tid; idx < BC * hd; idx += 128u) {
            const uint32_t jj = idx / hd;
            const uint32_t d  = idx - jj * hd;
            float v = 0.0f;
            if (jj < tile_n) {
                const uint32_t j = j0 + jj;
                const uint32_t* vptr = VCache + (static_cast<std::size_t>(j) * nkv + kvh) * h_words;
                const float vsc = (KV_DTYPE == 2u || KV_DTYPE == 5u) ? __uint_as_float(__ldg(vptr)) : 1.0f;
                v = ik2_decode_kv_elem<KV_DTYPE>(vptr, d, hd, vsc, sc_w);
            }
            s_KV[jj][d] = __float2half(v);
        }
        __syncthreads();

        // 6. Tensor Core O[16, hd] += P[16, 32] @ V[32, hd]
#pragma unroll
        for (uint32_t kk = 0u; kk < BC; kk += 16u) {
            uint32_t a0, a1, a2, a3;
            fa2_ldmatrix_x4(a0, a1, a2, a3, &s_P[a_ld_row][kk + a_ld_col]);
            const uint32_t v_ld_row = kk + (lane & 15u);
#pragma unroll
            for (uint32_t nt = 0u; nt < 16u; ++nt) {
                if (nt < n_hd_tiles) {
                    uint32_t b0, b1;
                    fa2_ldmatrix_x2_trans(b0, b1, &s_KV[v_ld_row][nt * 8u]);
                    fa2_mma_m16n8k16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                     a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // 7. Sink logit + sigmoid(Gate) epilogue + vectorized float2 store
    if (tq0 < M) {
        const float sink0 = Sink ? Sink[static_cast<std::size_t>(tq0) * nh + h] : -3.402823466e+38f;
        const float g_max = fmaxf(m_row0, sink0);
        const float o_sc  = (m_row0 > -1.0e29f) ? expf(m_row0 - g_max) : 0.0f;
        const float g_sum = l_row0 * o_sc + (Sink ? expf(sink0 - g_max) : 0.0f);
        const float inv   = (g_sum > 0.0f) ? (o_sc / g_sum) : 0.0f;
        const float* gp   = Gate ? (Gate + (static_cast<std::size_t>(tq0) * nh + h) * hd) : nullptr;
        float* op         = Out + (static_cast<std::size_t>(tq0) * nh + h) * hd;
#pragma unroll
        for (uint32_t nt = 0u; nt < 16u; ++nt) {
            if (nt < n_hd_tiles) {
                const uint32_t dc = nt * 8u + (t_in << 1u);
                float v0 = o_acc[nt][0] * inv;
                float v1 = o_acc[nt][1] * inv;
                if (gp) {
                    const float2 g2 = *reinterpret_cast<const float2*>(gp + dc);
                    v0 *= 1.0f / (1.0f + expf(-g2.x));
                    v1 *= 1.0f / (1.0f + expf(-g2.y));
                }
                *reinterpret_cast<float2*>(op + dc) = make_float2(v0, v1);
            }
        }
    }
    if (tq1 < M) {
        const float sink1 = Sink ? Sink[static_cast<std::size_t>(tq1) * nh + h] : -3.402823466e+38f;
        const float g_max = fmaxf(m_row1, sink1);
        const float o_sc  = (m_row1 > -1.0e29f) ? expf(m_row1 - g_max) : 0.0f;
        const float g_sum = l_row1 * o_sc + (Sink ? expf(sink1 - g_max) : 0.0f);
        const float inv   = (g_sum > 0.0f) ? (o_sc / g_sum) : 0.0f;
        const float* gp   = Gate ? (Gate + (static_cast<std::size_t>(tq1) * nh + h) * hd) : nullptr;
        float* op         = Out + (static_cast<std::size_t>(tq1) * nh + h) * hd;
#pragma unroll
        for (uint32_t nt = 0u; nt < 16u; ++nt) {
            if (nt < n_hd_tiles) {
                const uint32_t dc = nt * 8u + (t_in << 1u);
                float v0 = o_acc[nt][2] * inv;
                float v1 = o_acc[nt][3] * inv;
                if (gp) {
                    const float2 g2 = *reinterpret_cast<const float2*>(gp + dc);
                    v0 *= 1.0f / (1.0f + expf(-g2.x));
                    v1 *= 1.0f / (1.0f + expf(-g2.y));
                }
                *reinterpret_cast<float2*>(op + dc) = make_float2(v0, v1);
            }
        }
    }
#endif
}

// 4b. Split-K Phase 1 for Inkling 2 decode (M <= 4, seq_kv >= 256): saturates all 84 SMs!
//     Grid = (n_splits, nh, M), Block = 128 (4 warps).
template <uint32_t KV_DTYPE>
__global__ void __launch_bounds__(128)
k_inkling2_attn_rel_sink_splitk_p1(const float* __restrict__ Q,
                                   const uint32_t* __restrict__ KCache,
                                   const uint32_t* __restrict__ VCache,
                                   const float* __restrict__ R,
                                   const float* __restrict__ RelProjT,
                                   float* __restrict__ PartO,
                                   float* __restrict__ PartML,
                                   uint32_t M, uint32_t seq_kv, uint32_t pos_offset,
                                   uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t d_rel,
                                   uint32_t extent, uint32_t window, uint32_t n_splits) {
    const uint32_t sp  = blockIdx.x;
    const uint32_t h   = blockIdx.y;
    const uint32_t tq  = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (tq >= M || h >= nh || sp >= n_splits || hd > 256u) return;

    const uint32_t gqa = nh / nkv;
    const uint32_t kvh = h / gqa;
    const uint32_t pos_q = pos_offset + tq;
    const uint32_t max_kv = min(seq_kv, pos_q + 1u);
    const uint32_t min_kv = (window > 0u && max_kv > window) ? (max_kv - window) : 0u;
    const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
    const uint32_t chunk = (span + n_splits - 1u) / n_splits;
    const uint32_t j_begin = min_kv + sp * chunk;
    const uint32_t j_end   = min(max_kv, j_begin + chunk);

    const std::size_t slot = (static_cast<std::size_t>(tq) * nh + h) * n_splits + sp;
    if (j_begin >= j_end) {
        if (tid == 0u) {
            PartML[slot * 2u + 0u] = -3.402823466e+38f;
            PartML[slot * 2u + 1u] = 0.0f;
        }
        return;
    }

    const uint32_t h_words = kv_head_words_dev(KV_DTYPE, hd);
    const uint32_t sc_w = (((hd + 15u) >> 4u) + 3u) >> 2u;
    const float inv_sqrt_hd = rsqrtf(static_cast<float>(hd));

    __shared__ float s_q[256];
    __shared__ float s_r[64];
    __shared__ float s_wmax[4];
    __shared__ float s_wsum[4];
    __shared__ float s_wo[4][256];

    const float* qp = Q + (static_cast<std::size_t>(tq) * nh + h) * hd;
    for (uint32_t d = tid; d < hd; d += 128u) s_q[d] = qp[d];
    if (R && d_rel > 0u && d_rel <= 64u) {
        const float* rp = R + (static_cast<std::size_t>(tq) * nh + h) * d_rel;
        for (uint32_t d = tid; d < d_rel; d += 128u) s_r[d] = rp[d];
    }
    __syncthreads();

    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t n_iters = (hd + 31u) >> 5u;
    float q_reg[8];
    #pragma unroll
    for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t d = it * 32u + lane;
        q_reg[it] = (d < hd) ? s_q[d] : 0.0f;
    }

    float w_max = -3.402823466e+38f;
    float w_sum = 0.0f;

    for (uint32_t j = j_begin + warp; j < j_end; j += 4u) {
        const uint32_t* kptr = KCache + (static_cast<std::size_t>(j) * nkv + kvh) * h_words;
        const float ksc = (KV_DTYPE == 2u || KV_DTYPE == 5u) ? __uint_as_float(__ldg(kptr)) : 1.0f;
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            if (it < n_iters) {
                const uint32_t d = it * 32u + lane;
                if (d < hd) dot = fmaf(q_reg[it], ik2_decode_kv_elem<KV_DTYPE>(kptr, d, hd, ksc, sc_w), dot);
            }
        }
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);

        float bias = 0.0f;
        const uint32_t dist = pos_q - j;
        if (RelProjT && R && d_rel > 0u && dist < extent) {
            const float* proj_row = RelProjT + static_cast<std::size_t>(dist) * d_rel;
            float rb = 0.0f;
            for (uint32_t dr = lane; dr < d_rel; dr += 32u) {
                rb = fmaf(s_r[dr], __ldg(proj_row + dr), rb);
            }
            rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 16);
            rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 8);
            rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 4);
            rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 2);
            rb += __shfl_xor_sync(0xFFFFFFFFu, rb, 1);
            bias = rb;
        }

        const float score = dot * inv_sqrt_hd + bias;
        const float m_new = fmaxf(w_max, score);
        const float alpha = (w_max > -1.0e30f) ? expf(w_max - m_new) : 0.0f;
        const float p = expf(score - m_new);
        w_sum = w_sum * alpha + p;
        w_max = m_new;

        const uint32_t* vptr = VCache + (static_cast<std::size_t>(j) * nkv + kvh) * h_words;
        const float vsc = (KV_DTYPE == 2u || KV_DTYPE == 5u) ? __uint_as_float(__ldg(vptr)) : 1.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            if (it < n_iters) {
                const uint32_t d = it * 32u + lane;
                if (d < hd) o_reg[it] = fmaf(p, ik2_decode_kv_elem<KV_DTYPE>(vptr, d, hd, vsc, sc_w), o_reg[it] * alpha);
            }
        }
    }

    if (lane == 0u) {
        s_wmax[warp] = w_max;
        s_wsum[warp] = w_sum;
    }
    #pragma unroll
    for (uint32_t it = 0u; it < 8u; ++it) {
        if (it < n_iters) {
            const uint32_t d = it * 32u + lane;
            if (d < hd) s_wo[warp][d] = o_reg[it];
        }
    }
    __syncthreads();

    float b_max = s_wmax[0];
    for (uint32_t w = 1u; w < 4u; ++w) b_max = fmaxf(b_max, s_wmax[w]);
    float b_sum = 0.0f;
    float w_sc[4];
    for (uint32_t w = 0u; w < 4u; ++w) {
        const float sc = (s_wmax[w] > -1.0e30f) ? expf(s_wmax[w] - b_max) : 0.0f;
        w_sc[w] = sc;
        b_sum += s_wsum[w] * sc;
    }
    if (tid == 0u) {
        PartML[slot * 2u + 0u] = b_max;
        PartML[slot * 2u + 1u] = b_sum;
    }
    float* po = PartO + slot * hd;
    for (uint32_t d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint32_t w = 0u; w < 4u; ++w) acc = fmaf(w_sc[w], s_wo[w][d], acc);
        po[d] = acc;
    }
}

// 4c. Split-K Phase 2 combine + per-head Sink logit + sigmoid(Gate):
//     Grid = (M, nh), Block = 128.
__global__ void __launch_bounds__(128)
k_inkling2_attn_rel_sink_splitk_p2(const float* __restrict__ PartO,
                                   const float* __restrict__ PartML,
                                   const float* __restrict__ Sink,
                                   const float* __restrict__ Gate,
                                   float* __restrict__ Out,
                                   uint32_t M, uint32_t nh, uint32_t hd, uint32_t n_splits) {
    const uint32_t tq  = blockIdx.x;
    const uint32_t h   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (tq >= M || h >= nh) return;

    const std::size_t base_slot = (static_cast<std::size_t>(tq) * nh + h) * n_splits;
    const float sink_logit = Sink ? Sink[static_cast<std::size_t>(tq) * nh + h] : -3.402823466e+38f;

    float g_max = sink_logit;
    for (uint32_t sp = 0u; sp < n_splits; ++sp) {
        g_max = fmaxf(g_max, PartML[(base_slot + sp) * 2u + 0u]);
    }
    float g_sum = Sink ? expf(sink_logit - g_max) : 0.0f;
    for (uint32_t sp = 0u; sp < n_splits; ++sp) {
        const float pm = PartML[(base_slot + sp) * 2u + 0u];
        const float ps = PartML[(base_slot + sp) * 2u + 1u];
        if (pm > -1.0e30f) g_sum += ps * expf(pm - g_max);
    }
    const float inv_gsum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

    const float* gp = Gate ? (Gate + (static_cast<std::size_t>(tq) * nh + h) * hd) : nullptr;
    float* op = Out + (static_cast<std::size_t>(tq) * nh + h) * hd;
    for (uint32_t d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
            const float pm = PartML[(base_slot + sp) * 2u + 0u];
            if (pm > -1.0e30f) {
                acc = fmaf(expf(pm - g_max), PartO[(base_slot + sp) * hd + d], acc);
            }
        }
        float val = acc * inv_gsum;
        if (gp) {
            const float gv = gp[d];
            val *= 1.0f / (1.0f + expf(-gv));
        }
        op[d] = val;
    }
}

// 5. Controller [rms(x, eps) | rms(msg, eps)] -> out [M, 2 * H].
//    Grid = (M, 2), Block = 256 threads.
__global__ void __launch_bounds__(256)
k_inkling2_rms_concat(const float* __restrict__ x, const float* __restrict__ msg,
                      float* __restrict__ out, uint32_t M, uint32_t H, float eps) {
    const uint32_t t = blockIdx.x;
    const uint32_t half = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (t >= M || half > 1u) return;

    const float* src = (half == 0u ? x : msg) + static_cast<std::size_t>(t) * H;
    float* dst = out + static_cast<std::size_t>(t) * (2u * H) + (half == 0u ? 0u : H);

    __shared__ float s_red[256];
    float ss = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        const float v = src[d];
        ss = fmaf(v, v, ss);
    }
    s_red[tid] = ss;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(H) + eps);
    for (uint32_t d = tid; d < H; d += 256u) dst[d] = src[d] * inv_rms;
}

// 6. Controller gated blend: out = x - tanh(f)*x + tanh(g)*msg.
__global__ void __launch_bounds__(256)
k_inkling2_controller_blend(const float* __restrict__ x, const float* __restrict__ msg,
                            const float* __restrict__ forget_in, const float* __restrict__ gain_in,
                            float* __restrict__ out, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= count) return;
    const float xv = x[i];
    const float mv = msg[i];
    const float f = tanhf(forget_in[i]);
    const float g = tanhf(gain_in[i]);
    out[i] = xv - f * xv + g * mv;
}

// 7. SiTU gated activation with gate & up softcaps:
//    a = (gate_cap > 0 ? gate_cap * tanh(g / gate_cap) : g) * sigmoid(g)
//    u_c = (up_cap > 0 ? up_cap * tanh(u / up_cap) : u)
//    out = a * u_c
__global__ void __launch_bounds__(256)
k_inkling2_situ_mul(const float* __restrict__ gate, const float* __restrict__ up,
                    float* __restrict__ out, std::size_t count,
                    float gate_cap, float up_cap) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i >= count) return;
    const float g = gate[i];
    const float u = up[i];
    const float gc = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
    const float a  = gc / (1.0f + expf(-g));
    const float uc = (up_cap > 0.0f) ? (up_cap * tanhf(u / up_cap)) : u;
    out[i] = a * uc;
}

// 8. Native CUDA MXFP8 (planar [K bytes FP8 E4M3 | K/32 bytes UE8M0] per row) decode GEMV & FP16 TC GEMM.
__device__ __forceinline__ float ik2_ue8m0_to_f32(uint8_t e) {
    if (e == 255u) return 0.0f;
    if (e == 0u) return ldexpf(1.0f, -127);
    const uint32_t bits = static_cast<uint32_t>(e) << 23u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ __half2 ik2_e4m3x2_to_h2(uint16_t raw2) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    // Mask FP8 NaN (0x7F / 0xFF -> 0x00) to match Smoothinfer dequantize_mxfp8_planar_row exactly.
    uint16_t clean = raw2;
    if ((clean & 0x7Fu) == 0x7Fu) clean &= 0xFF00u;
    if (((clean >> 8u) & 0x7Fu) == 0x7Fu) clean &= 0x00FFu;
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u32) : "h"(clean));
    return *reinterpret_cast<const __half2*>(&h2_u32);
#else
    auto dec1 = [](uint8_t q) -> float {
        if ((q & 0x7Fu) == 0x7Fu) return 0.0f;
        const float s = (q & 0x80u) ? -1.0f : 1.0f;
        const uint32_t e = (q >> 3u) & 0x0Fu;
        const uint32_t m = q & 0x07u;
        const float val = (e == 0u) ? (static_cast<float>(m) * (1.0f / 512.0f))
                                    : ldexpf(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
        return s * val;
    };
    return __floats2half2_rn(dec1(static_cast<uint8_t>(raw2 & 0xFFu)),
                             dec1(static_cast<uint8_t>(raw2 >> 8u)));
#endif
}

// 8a. Fast M=1..15 MXFP8 CUDA GEMV: 4 warps = 4 output rows/block, vectorized 4-byte E4M3 decode.
__global__ void __launch_bounds__(128)
k_gemv_mxfp8_cuda(const float* __restrict__ A,
                  const uint8_t* __restrict__ B,
                  float* __restrict__ C,
                  uint32_t M, uint32_t N, uint32_t K,
                  float alpha, float beta) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (row >= N || m >= M) return;

    const std::size_t row_bytes = static_cast<std::size_t>(K) + (K >> 5u);
    const uint8_t* qs = B + static_cast<std::size_t>(row) * row_bytes;
    const uint8_t* sc = qs + K;
    const float* ap   = A + static_cast<std::size_t>(m) * K;

    float acc = 0.0f;
    const uint32_t n_blk = K >> 5u;
    for (uint32_t b = lane; b < n_blk; b += 32u) {
        const float s = ik2_ue8m0_to_f32(__ldg(sc + b));
        const uint8_t* qb = qs + static_cast<std::size_t>(b) * 32u;
        const float*   ab = ap + static_cast<std::size_t>(b) * 32u;
        float bsum = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 32u; j += 4u) {
            const uint16_t r0 = static_cast<uint16_t>(__ldg(qb + j + 0u)) | (static_cast<uint16_t>(__ldg(qb + j + 1u)) << 8u);
            const uint16_t r1 = static_cast<uint16_t>(__ldg(qb + j + 2u)) | (static_cast<uint16_t>(__ldg(qb + j + 3u)) << 8u);
            const float2 f0 = __half22float2(ik2_e4m3x2_to_h2(r0));
            const float2 f1 = __half22float2(ik2_e4m3x2_to_h2(r1));
            const float4 a4 = *reinterpret_cast<const float4*>(ab + j);
            bsum = fmaf(a4.x, f0.x, bsum);
            bsum = fmaf(a4.y, f0.y, bsum);
            bsum = fmaf(a4.z, f1.x, bsum);
            bsum = fmaf(a4.w, f1.y, bsum);
        }
        acc = fmaf(bsum, s, acc);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (lane == 0u) {
        float& dst = C[static_cast<std::size_t>(m) * N + row];
        dst = (beta == 0.0f) ? (alpha * acc) : (alpha * acc + beta * dst);
    }
}

// 8b. Blackwell / SM80+ FP16 Tensor Core BM=64, BN=64, BK=64 MXFP8 GEMM (M >= 16, K % 64 == 0).
//     Grid = ((N + 63)/64, (M + 63)/64), Block = 256 (8 warps x 8 output rows = 64 rows/block).
__global__ void __launch_bounds__(256, 2)
k_gemm_mxfp8_f16_tc(const float* __restrict__ A,
                    const uint8_t* __restrict__ B,
                    float* __restrict__ C,
                    uint32_t M, uint32_t N, uint32_t K,
                    float alpha, float beta) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;      // 0..7 -> 64 output rows/block
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2u;     // 0..7
    const uint32_t t_in = lane & 3u;      // 0..3

    const uint32_t n0   = blockIdx.x * 64u + warp * 8u;
    const uint32_t m0   = blockIdx.y * 64u;
    const uint32_t m_rem = (m0 < M) ? min(64u, M - m0) : 0u;
    if (m_rem == 0u) return;

    const std::size_t row_bytes = static_cast<std::size_t>(K) + (K >> 5u);
    const uint32_t w_row = n0 + grp;
    const bool w_ok = (w_row < N);
    const uint8_t* w_qs = B + static_cast<std::size_t>(w_ok ? w_row : 0u) * row_bytes;
    const uint8_t* w_sc = w_qs + K;

    __shared__ __align__(16) half s_A[2][64][72];

    float d[4][4];
#pragma unroll
    for (uint32_t mt = 0u; mt < 4u; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint32_t m_ld_base = tid >> 3u;         // 0..31
    const uint32_t c_ld      = (tid & 7u) * 8u;   // 0, 8, ..., 56
    const uint32_t a_ld_row  = lane & 15u;
    const uint32_t a_ld_col  = (lane >> 4u) << 3u;

    auto load_a = [&](uint32_t buf, uint32_t k_t) {
#pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t mr = m_ld_base + r * 32u;
            __half2* dst_h2 = reinterpret_cast<__half2*>(&s_A[buf][mr][c_ld]);
            if (mr < m_rem && (k_t + c_ld + 8u) <= K) {
                const float* ap = A + static_cast<std::size_t>(m0 + mr) * K + k_t + c_ld;
                const float4 v0 = *reinterpret_cast<const float4*>(ap);
                const float4 v1 = *reinterpret_cast<const float4*>(ap + 4u);
                dst_h2[0] = __floats2half2_rn(v0.x, v0.y);
                dst_h2[1] = __floats2half2_rn(v0.z, v0.w);
                dst_h2[2] = __floats2half2_rn(v1.x, v1.y);
                dst_h2[3] = __floats2half2_rn(v1.z, v1.w);
            } else {
                const __half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                dst_h2[0] = z2; dst_h2[1] = z2; dst_h2[2] = z2; dst_h2[3] = z2;
            }
        }
    };

    load_a(0u, 0u);
    __syncthreads();
    uint32_t buf = 0u;

    for (uint32_t k_tile = 0u; k_tile < K; k_tile += 64u) {
        if (k_tile + 64u < K) load_a(buf ^ 1u, k_tile + 64u);

#pragma unroll
        for (uint32_t blk = 0u; blk < 2u; ++blk) {
            const uint32_t b_idx = (k_tile >> 5u) + blk;
            const half sc_h = w_ok ? __float2half(ik2_ue8m0_to_f32(__ldg(w_sc + b_idx))) : __float2half(0.0f);
            const __half2 sc_h2 = __half2half2(sc_h);
            const uint8_t* qb = w_qs + k_tile + blk * 32u;

#pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t off0 = sub * 16u + (t_in << 1u);
                const uint32_t off1 = off0 + 8u;
                uint16_t raw0 = 0u, raw1 = 0u;
                if (w_ok) {
                    raw0 = static_cast<uint16_t>(__ldg(qb + off0)) | (static_cast<uint16_t>(__ldg(qb + off0 + 1u)) << 8u);
                    raw1 = static_cast<uint16_t>(__ldg(qb + off1)) | (static_cast<uint16_t>(__ldg(qb + off1 + 1u)) << 8u);
                }
                const __half2 bh0 = __hmul2(ik2_e4m3x2_to_h2(raw0), sc_h2);
                const __half2 bh1 = __hmul2(ik2_e4m3x2_to_h2(raw1), sc_h2);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bh0);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bh1);
                const uint32_t k_off = blk * 32u + sub * 16u;
#pragma unroll
                for (uint32_t mt = 0u; mt < 4u; ++mt) {
                    uint32_t a0, a1, a2, a3;
                    fa2_ldmatrix_x4(a0, a1, a2, a3, &s_A[buf][mt * 16u + a_ld_row][k_off + a_ld_col]);
                    fa2_mma_m16n8k16(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, b0, b1);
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
            if (c0 < N) {
                float& dst = C[static_cast<std::size_t>(m0 + r0) * N + c0];
                dst = (beta == 0.0f) ? (d[mt][0] * alpha) : (d[mt][0] * alpha + beta * dst);
            }
            if (c1 < N) {
                float& dst = C[static_cast<std::size_t>(m0 + r0) * N + c1];
                dst = (beta == 0.0f) ? (d[mt][1] * alpha) : (d[mt][1] * alpha + beta * dst);
            }
        }
        if (r1 < m_rem) {
            if (c0 < N) {
                float& dst = C[static_cast<std::size_t>(m0 + r1) * N + c0];
                dst = (beta == 0.0f) ? (d[mt][2] * alpha) : (d[mt][2] * alpha + beta * dst);
            }
            if (c1 < N) {
                float& dst = C[static_cast<std::size_t>(m0 + r1) * N + c1];
                dst = (beta == 0.0f) ? (d[mt][3] * alpha) : (d[mt][3] * alpha + beta * dst);
            }
        }
    }
#endif
}

} // namespace si::gpu
