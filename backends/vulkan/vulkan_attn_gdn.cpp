#include "vulkan_device.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace si::vk {

Status VulkanDevice::op_qk_norm_rope(Stream&, Buffer& q, Buffer& k,
                       const Buffer* q_norm_w, const Buffer* k_norm_w,
                       const QkNormRopeParams& p) {
    if (p.tokens == 0 || p.head_dim == 0 || (p.n_q_heads + p.n_kv_heads) == 0) return Status::ok();
    if (p.head_dim > 512) {
        return Status::invalid_argument("vulkan op_qk_norm_rope supports head_dim <= 512");
    }
    uint32_t flags = (p.neox_style ? 1u : 0u) | (p.add_one ? 2u : 0u) |
                     (q_norm_w ? 4u : 0u) | (k_norm_w ? 8u : 0u) |
                     (p.weightless_qk_norm ? 16u : 0u) | (p.skip_rope ? 32u : 0u) |
                     (p.rope_proportional ? 128u : 0u);
    struct Push {
        uint32_t tokens;
        uint32_t n_q_heads;
        uint32_t n_kv_heads;
        uint32_t head_dim;
        uint32_t pos_offset;
        float theta;
        float eps;
        uint32_t flags;
        uint32_t rope_dim;
    } pc{p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset, p.theta, p.eps, flags, p.rope_dim};
    const Buffer* qw_bind = q_norm_w ? q_norm_w : &q;
    const Buffer* kw_bind = k_norm_w ? k_norm_w : &k;
    return dispatch_compute(pipe_qk_norm_rope_, {&q, &k, qw_bind, kw_bind}, &pc, sizeof(pc),
                            p.tokens, p.n_q_heads + p.n_kv_heads, 1, (1u << 0) | (1u << 1));
}

Status VulkanDevice::op_qk_norm_rope_kv_store(Stream&, Buffer& q,
                                const Buffer& k_src, const Buffer& v_src,
                                const Buffer* q_norm_w, const Buffer* k_norm_w,
                                Buffer& k_dst, Buffer& v_dst,
                                const QkNormRopeParams& p, KVDType kv_dtype) {
    const uint32_t kv_dt = static_cast<uint32_t>(kv_dtype);
    if (pipe_qk_norm_rope_kv_store_.pipeline == VK_NULL_HANDLE ||
        kv_dt == 3u || kv_dt == 4u || kv_dt >= 21u || p.head_dim > 512u) {
        return Status::unimplemented("vulkan op_qk_norm_rope_kv_store: fallback");
    }
    if (p.tokens == 0u || p.head_dim == 0u || (p.n_q_heads + p.n_kv_heads) == 0u) return Status::ok();
    const uint32_t flags = (p.neox_style ? 1u : 0u) | (p.add_one ? 2u : 0u) |
                           (q_norm_w ? 4u : 0u) | (k_norm_w ? 8u : 0u) |
                           (p.weightless_qk_norm ? 16u : 0u) | (p.skip_rope ? 32u : 0u) |
                           (p.v_norm ? 64u : 0u) | (p.rope_proportional ? 128u : 0u);
    struct Push {
        uint32_t tokens, n_q_heads, n_kv_heads, head_dim, pos_offset;
        float theta, eps;
        uint32_t flags, rope_dim, kv_dtype;
    } pc{p.tokens, p.n_q_heads, p.n_kv_heads, p.head_dim, p.pos_offset,
         p.theta, p.eps, flags, p.rope_dim, kv_dt};
    const Buffer* qw_bind = q_norm_w ? q_norm_w : &q;
    const Buffer* kw_bind = k_norm_w ? k_norm_w : &k_src;
    return dispatch_compute(pipe_qk_norm_rope_kv_store_,
                            {&q, &k_src, &v_src, qw_bind, kw_bind, &k_dst, &v_dst},
                            &pc, sizeof(pc), p.tokens, p.n_q_heads + 2u * p.n_kv_heads, 1,
                            (1u << 0) | (1u << 5) | (1u << 6));
}

Status VulkanDevice::op_kv_store(Stream&, const Buffer& k_src, const Buffer& v_src,
                   Buffer& k_dst, Buffer& v_dst, const KvStoreParams& p) {
    if (p.seq_q == 0 || p.n_kv_heads == 0 || p.head_dim == 0) return Status::ok();
    if (p.head_dim > 512) {
        return Status::invalid_argument("vulkan op_kv_store supports head_dim <= 512");
    }
    if (kv_dtype_is_kpc(p.kv_dtype)) {
        const uint32_t first_pg = kv_kpc_tok_page(p.dst_pos_offset);
        const uint32_t last_pg  = kv_kpc_tok_page(p.dst_pos_offset + p.seq_q - 1u);
        const uint32_t num_pages = last_pg - first_pg + 1u;
        struct PushK { uint32_t seq_q, n_kv_heads, head_dim, dst_pos_offset, bits; }
            pck{p.seq_q, p.n_kv_heads, p.head_dim, p.dst_pos_offset, 6u};
        if (Status st = dispatch_compute(pipe_kv_store_kpc_k_, {&k_src, &k_dst},
                                         &pck, sizeof(pck), num_pages, p.n_kv_heads, 1, 1u << 1); !st) return st;
        struct PushV { uint32_t seq_q, n_kv_heads, head_dim, dst_pos_offset, kv_dtype; }
            pcv{p.seq_q, p.n_kv_heads, p.head_dim, p.dst_pos_offset, static_cast<uint32_t>(p.kv_dtype)};
        return dispatch_compute(pipe_kv_store_kpc_v_, {&v_src, &v_dst},
                                &pcv, sizeof(pcv), p.seq_q * p.n_kv_heads, 1, 1, 1u << 1);
    }
    struct Push {
        uint32_t seq_q;
        uint32_t n_kv_heads;
        uint32_t head_dim;
        uint32_t dst_pos_offset;
        uint32_t kv_dtype;
    } pc{p.seq_q, p.n_kv_heads, p.head_dim, p.dst_pos_offset, static_cast<uint32_t>(p.kv_dtype)};
    return dispatch_compute(pipe_kv_store_, {&k_src, &v_src, &k_dst, &v_dst},
                            &pc, sizeof(pc), p.seq_q * p.n_kv_heads, 2, 1, (1u << 2) | (1u << 3));
}

Status VulkanDevice::op_attention(Stream&, const Buffer& q, const Buffer& k, const Buffer& v,
                    Buffer& out, const AttentionParams& p) {
    if (p.seq_q == 0 || p.seq_kv == 0 || p.n_heads == 0 || p.n_kv_heads == 0 || p.head_dim == 0) {
        return Status::ok();
    }
    if (p.head_dim > 512) {
        return Status::invalid_argument("vulkan op_attention supports head_dim <= 512");
    }
    const uint32_t k_rht = kv_k_rht_block(p.kv_dtype);
    const uint32_t v_rht = kv_v_rht_block(p.kv_dtype);
    const bool do_k_rht = (k_rht > 0u && p.head_dim >= 32u && (p.head_dim & 31u) == 0u);
    const bool do_v_rht = (v_rht > 0u && p.head_dim >= 32u && (p.head_dim & 31u) == 0u);
    if (!do_k_rht && !do_v_rht) {
        return op_attention_impl(q, k, v, out, p);
    }
    const float scale_chk = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
    const uint32_t kv_dt_v = static_cast<uint32_t>(p.kv_dtype);
    const bool is_fp_micro_v = (kv_dt_v >= 15u && kv_dt_v <= 20u);
    const uint32_t hi_fp_v = (p.head_dim == 64u) ? 0u : ((p.head_dim == 128u) ? 1u : ((p.head_dim == 256u) ? 2u : 3u));
    const uint32_t hp_fp_v = (scale_chk > 0.25f || kv_dt_v == 16u || kv_dt_v == 20u) ? 1u : 0u;
    const bool hd_std_v = (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u);
    const bool can_wmma_v = (p.seq_q >= 16u) && is_fp_micro_v && hd_std_v && has_attn_wmma_i8_[hi_fp_v][hp_fp_v];
    const uint32_t max_kv0_v = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
    const uint32_t min_kv0_v = (p.sliding_window > 0u && max_kv0_v > p.sliding_window) ? (max_kv0_v - p.sliding_window) : 0u;
    const uint32_t max_kva_v = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + p.seq_q) : p.seq_kv;
    const bool qs_slm_dt_v = (kv_dt_v == 15u || kv_dt_v == 17u || kv_dt_v == 18u || kv_dt_v == 19u || kv_dt_v == 20u);
    const bool can_qs_slm_v = has_attn_prefill_qs_ && !can_wmma_v && p.seq_q >= 16u &&
                              (p.head_dim == 64u || p.head_dim == 128u) && qs_slm_dt_v;
    const bool dp4a_fused_reduce = is_fp_micro_v && has_splitk_gqa_dp4a_ && !can_wmma_v && !can_qs_slm_v && hd_std_v && (max_kva_v > min_kv0_v);
    const bool rht_fused_native  = dp4a_fused_reduce || can_wmma_v || kv_dtype_is_kpc(p.kv_dtype);
    struct RhtPush { uint32_t total_heads, head_dim, blk, fwd; };
    const Buffer* q_eff = &q;
    if (do_k_rht && !rht_fused_native) {
        const uint32_t total_qh = p.seq_q * p.n_heads;
        const std::size_t need_b = static_cast<std::size_t>(total_qh) * p.head_dim * sizeof(float);
        if (Status st = ensure_buf(rht_q_buf_, need_b); !st) return st;
        const RhtPush rpc{total_qh, p.head_dim, k_rht, 1u};
        if (Status st = dispatch_compute(pipe_rht_heads_, {&q, rht_q_buf_.get()},
                                         &rpc, sizeof(rpc), total_qh * (p.head_dim >> 5u), 1, 1, 1u << 1); !st) return st;
        q_eff = rht_q_buf_.get();
    }
    if (Status st = op_attention_impl(*q_eff, k, v, out, p); !st) return st;
    if (do_v_rht && !rht_fused_native) {
        const uint32_t total_oh = p.seq_q * p.n_heads;
        const RhtPush rpc{total_oh, p.head_dim, v_rht, 0u};
        if (Status st = dispatch_compute(pipe_rht_heads_, {&out, &out},
                                         &rpc, sizeof(rpc), total_oh * (p.head_dim >> 5u), 1, 1, 1u << 1); !st) return st;
    }
    return Status::ok();
}

Status VulkanDevice::op_attention_impl(const Buffer& q, const Buffer& k, const Buffer& v,
                    Buffer& out, const AttentionParams& p) {
    const float scale = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt(static_cast<float>(p.head_dim)));
    const uint32_t kv_dt = static_cast<uint32_t>(p.kv_dtype);

    if (kv_dtype_is_kpc(p.kv_dtype)) {
        if (has_attn_wmma_ && p.seq_q >= 16u && p.logit_softcap == 0.0f &&
            (p.head_dim == 64u || p.head_dim == 128u || (p.head_dim == 256u && has_attn_wmma_256_))) {
            struct PushKpcF16Wmma {
                uint32_t seq_q, seq_kv, n_heads, n_kv_heads, head_dim, pos_offset;
                float scale;
                uint32_t causal, sliding_window;
                float logit_softcap;
                uint32_t kv_dtype;
            } wpc{p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim, p.pos_offset,
                  scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt};
            const uint32_t gx = (p.seq_q + 63u) / 64u;
            const uint32_t pi = (p.head_dim == 64u) ? 0u : ((p.head_dim == 128u) ? 1u : 2u);
            return dispatch_compute(pipe_attention_prefill_wmma_[pi], {&q, &k, &v, &out},
                                    &wpc, sizeof(wpc), gx, p.n_heads, 1, 1u << 3);
        }
        const uint32_t hi_k = (p.head_dim == 64u) ? 0u : ((p.head_dim == 128u) ? 1u : ((p.head_dim == 256u) ? 2u : 3u));
        const uint32_t hp_k = (scale > 0.25f) ? 1u : 0u;
        const bool hd_std_k = (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u);
        if (p.seq_q >= 16u && hd_std_k && has_attn_wmma_i8_[hi_k][hp_k]) {
            const uint32_t br = (p.head_dim <= 128u) ? 64u : ((p.head_dim == 256u && hp_k == 0u) ? 64u : 32u);
            const uint32_t gqa = (p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads) == 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
            uint32_t g_pack = (gqa >= 8u && (gqa % 8u) == 0u && br >= 8u) ? 8u
                            : ((gqa >= 4u && (gqa % 4u) == 0u && br >= 4u) ? 4u : 1u);
            while (g_pack > 1u) {
                const uint32_t qpb = br / g_pack;
                const uint32_t gx_t = (p.seq_q + qpb - 1u) / qpb;
                const uint32_t gy_t = p.n_kv_heads * (gqa / g_pack);
                if (gx_t * gy_t >= 48u) break;
                g_pack = (g_pack == 8u && (gqa % 4u) == 0u) ? 4u : 1u;
            }
            auto pipe_or = get_or_create_attn_wmma_i8_pipe(p.head_dim, kv_dt, hp_k != 0u, g_pack);
            if (pipe_or) {
                struct PushKpcWmma {
                    uint32_t seq_q, seq_kv, n_heads, n_kv_heads, head_dim, pos_offset;
                    float scale;
                    uint32_t causal, sliding_window;
                    float logit_softcap;
                    uint32_t kv_dtype;
                } wpc{p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim, p.pos_offset,
                      scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt};
                const uint32_t qpb = br / g_pack;
                const uint32_t gx = (p.seq_q + qpb - 1u) / qpb;
                const uint32_t gy = (g_pack == 1u) ? p.n_heads : (p.n_kv_heads * (gqa / g_pack));
                return dispatch_compute(**pipe_or, {&q, &k, &v, &out}, &wpc, sizeof(wpc), gx, gy, 1, 1u << 3);
            }
        }
        if (p.seq_q >= 8u && p.head_dim <= 256u) {
            struct PushKpcPre {
                uint32_t seq_q, seq_kv, n_heads, n_kv_heads, head_dim, pos_offset;
                float scale;
                uint32_t causal, sliding_window;
                float logit_softcap;
                uint32_t kv_dtype;
            } ppc{p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim, p.pos_offset,
                  scale, p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt};
            return dispatch_compute(pipe_attention_kpc_prefill_, {&q, &k, &v, &out},
                                    &ppc, sizeof(ppc), (p.seq_q + 7u) / 8u, p.n_heads, 1, 1u << 3);
        }
        const uint32_t max_kv0 = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
        const uint32_t min_kv0 = (p.sliding_window > 0u && max_kv0 > p.sliding_window) ? (max_kv0 - p.sliding_window) : 0u;
        const uint32_t max_kva = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + p.seq_q) : p.seq_kv;
        const uint32_t span = (max_kva > min_kv0) ? (max_kva - min_kv0) : 0u;
        const uint32_t n_pages = std::max<uint32_t>(1u, kv_kpc_num_pages(span));
        const uint32_t max_sp = (p.seq_q == 1u) ? 16u : 4u;
        const uint32_t num_splits = std::max<uint32_t>(1u, std::min<uint32_t>(max_sp, n_pages));
        const std::size_t po_bytes = static_cast<std::size_t>(p.seq_q) * p.n_heads * num_splits * p.head_dim * sizeof(float);
        const std::size_t ml_bytes = static_cast<std::size_t>(p.seq_q) * p.n_heads * num_splits * 2u * sizeof(float);
        if (Status st = ensure_buf(attn_po_buf_, po_bytes); !st) return st;
        if (Status st = ensure_buf(attn_ml_buf_, ml_bytes); !st) return st;
        struct PushKpcSk {
            uint32_t min_kv, max_kv, n_heads, n_kv_heads, head_dim, num_splits;
            float scale, logit_softcap;
            uint32_t kv_dtype, sliding_window, causal, seq_kv;
        } spc{min_kv0, max_kv0, p.n_heads, p.n_kv_heads, p.head_dim, num_splits,
              scale, p.logit_softcap, kv_dt, p.sliding_window, p.causal ? 1u : 0u, p.seq_kv};
        const uint32_t gqa_kpc = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
        const uint32_t gx_kpc  = p.n_kv_heads * ((gqa_kpc + 3u) >> 2u);
        const bool use_dp4a_kpc = (pipe_attention_kpc_splitk_dp4a_.pipeline != VK_NULL_HANDLE) && (p.head_dim <= 256u) && ((p.head_dim & 31u) == 0u);
        const PipelineBundle& sk_pipe = use_dp4a_kpc ? pipe_attention_kpc_splitk_dp4a_ : pipe_attention_kpc_splitk_;
        if (Status st = dispatch_compute(sk_pipe, {&q, &k, &v, attn_po_buf_.get(), attn_ml_buf_.get()},
                                         &spc, sizeof(spc), gx_kpc, num_splits, p.seq_q, (1u << 3) | (1u << 4)); !st) return st;
        struct ReducePush { uint32_t n_heads, head_dim, num_splits, kv_dtype; }
            rpc{p.n_heads, p.head_dim, num_splits, kv_dt | 0x10000u};
        return dispatch_compute(pipe_attention_reduce_, {attn_po_buf_.get(), attn_ml_buf_.get(), &out},
                                &rpc, sizeof(rpc), p.n_heads, p.seq_q, 1, 1u << 2);
    }

    // Direct Zero-FP16/FP32 DP4A Split-K GQA (8-wave cooperative LDS) for NVFP4/FP8/MXFP8/MXFP4 & INT4 2P/J2P!
    // Handles seq_q <= 15 (decode & draft verify) AND seq_q >= 16 fallback when INT8 WMMA isn't available!
    const bool is_fp_micro = (kv_dt >= 5u && kv_dt <= 9u) || (kv_dt >= 11u && kv_dt <= 20u);
    const uint32_t hi_fp = (p.head_dim == 64u) ? 0u : ((p.head_dim == 128u) ? 1u : ((p.head_dim == 256u) ? 2u : 3u));
    const uint32_t hp_fp = (scale > 0.25f || kv_dt == 12u || kv_dt == 14u || kv_dt == 16u || kv_dt == 20u) ? 1u : 0u;
    const bool can_wmma_i8 = (p.seq_q >= 16u) && is_fp_micro &&
                             (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u) &&
                             has_attn_wmma_i8_[hi_fp][hp_fp];
    const bool qs_slm_dt = (kv_dt == 15u || kv_dt == 17u || kv_dt == 18u || kv_dt == 19u || kv_dt == 20u);
    if (has_attn_prefill_qs_ && !can_wmma_i8 && p.seq_q >= 16u &&
        (p.head_dim == 64u || p.head_dim == 128u) && qs_slm_dt) {
        const uint32_t hi = (p.head_dim == 64u) ? 0u : 1u;
        const uint32_t mi = (kv_dt == 19u) ? 0u : ((kv_dt == 18u) ? 1u : ((kv_dt == 15u) ? 2u : ((kv_dt == 17u) ? 3u : 4u)));
        struct PushQs {
            uint32_t seq_q, seq_kv, n_heads, n_kv_heads, head_dim, pos_offset;
            float scale;
            uint32_t causal, sliding_window;
            float logit_softcap;
            uint32_t kv_dtype;
        } qpc{p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim, p.pos_offset, scale,
              p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt};
        const uint32_t gx = (p.seq_q + attn_prefill_qs_br_ - 1u) / attn_prefill_qs_br_;
        return dispatch_compute(pipe_attention_prefill_qs_[hi][mi], {&q, &k, &v, &out},
                                &qpc, sizeof(qpc), gx, p.n_heads, 1, 1u << 3);
    }
    if (is_fp_micro && has_splitk_gqa_dp4a_ && !can_wmma_i8 &&
        (p.head_dim == 64u || p.head_dim == 128u || p.head_dim == 256u || p.head_dim == 512u)) {
        const uint32_t max_kv0 = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
        const uint32_t min_kv0 = (p.sliding_window > 0u && max_kv0 > p.sliding_window)
                                     ? (max_kv0 - p.sliding_window) : 0u;
        const uint32_t max_kv_all = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + p.seq_q) : p.seq_kv;
        const uint32_t span = (max_kv_all > min_kv0) ? (max_kv_all - min_kv0) : 0u;
        if (span >= 1u) {
            const uint32_t gqa_ratio = (p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads) == 0u)
                                           ? (p.n_heads / p.n_kv_heads) : 1u;
            const bool gt8 = (info_.vendor != "Intel" && gqa_ratio > 8u && p.head_dim <= 256u);
            const uint32_t heads_per_wg = gt8 ? 16u : 8u;
            const uint32_t wgs_per_kvh  = (gqa_ratio + heads_per_wg - 1u) / heads_per_wg;
            const uint32_t gx = p.n_kv_heads * wgs_per_kvh;
            const uint32_t max_sp = (p.seq_q == 1u) ? ((gx <= 4u) ? 24u : 12u) : ((p.seq_q <= 16u) ? 4u : 1u);
            const uint32_t num_splits = std::max<uint32_t>(1u, std::min<uint32_t>(max_sp, (span + 31u) / 32u));
            const std::size_t po_bytes = static_cast<std::size_t>(p.seq_q) * p.n_heads * num_splits * p.head_dim * sizeof(float);
            const std::size_t ml_bytes = static_cast<std::size_t>(p.seq_q) * p.n_heads * num_splits * 2u * sizeof(float);
            if (Status st = ensure_buf(attn_po_buf_, po_bytes); !st) return st;
            if (Status st = ensure_buf(attn_ml_buf_, ml_bytes); !st) return st;

            auto pipe_or = get_or_create_attn_dp4a_pipe(p.head_dim, kv_dt, gt8);
            if (!pipe_or) return pipe_or.status();

            struct SplitDp4aPush {
                uint32_t min_kv, max_kv, n_heads, n_kv_heads, head_dim, num_splits;
                float scale, logit_softcap;
                uint32_t kv_dtype, sliding_window, causal, seq_kv;
            } spc{min_kv0, max_kv0, p.n_heads, p.n_kv_heads, p.head_dim, num_splits,
                  scale, p.logit_softcap, kv_dt, p.sliding_window, p.causal ? 1u : 0u, p.seq_kv};
            Status st = dispatch_compute(**pipe_or, {&q, &k, &v, attn_po_buf_.get(), attn_ml_buf_.get()},
                                         &spc, sizeof(spc), gx, num_splits, p.seq_q, (1u << 3) | (1u << 4));
            if (!st) return st;

            struct ReducePush {
                uint32_t n_heads, head_dim, num_splits, kv_dtype;
            } rpc{p.n_heads, p.head_dim, num_splits, kv_dt | 0x10000u};
            return dispatch_compute(pipe_attention_reduce_, {attn_po_buf_.get(), attn_ml_buf_.get(), &out},
                                    &rpc, sizeof(rpc), p.n_heads, p.seq_q, 1, 1u << 2);
        }
    }

    // Split-K FlashDecoding fast path for long-context decode (seq_q == 1 && span >= 64).
    if (p.seq_q == 1) {
        const uint32_t max_kv = p.causal ? std::min<uint32_t>(p.seq_kv, p.pos_offset + 1u) : p.seq_kv;
        const uint32_t min_kv = (p.sliding_window > 0u && max_kv > p.sliding_window)
                                    ? (max_kv - p.sliding_window) : 0u;
        const uint32_t span = (max_kv > min_kv) ? (max_kv - min_kv) : 0u;
        if (span >= 64u) {
            const uint32_t num_splits = std::min<uint32_t>(16u, (span + 31u) / 32u);
            const std::size_t po_bytes = static_cast<std::size_t>(p.n_heads) * num_splits * p.head_dim * sizeof(float);
            const std::size_t ml_bytes = static_cast<std::size_t>(p.n_heads) * num_splits * 2u * sizeof(float);
            if (Status st = ensure_buf(attn_po_buf_, po_bytes); !st) return st;
            if (Status st = ensure_buf(attn_ml_buf_, ml_bytes); !st) return st;

            struct SplitPush {
                uint32_t min_kv, max_kv, n_heads, n_kv_heads, head_dim, num_splits;
                float scale, logit_softcap;
                uint32_t kv_dtype;
            } spc{min_kv, max_kv, p.n_heads, p.n_kv_heads, p.head_dim, num_splits, scale, p.logit_softcap, kv_dt};
            const uint32_t gqa_ratio = (p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads) == 0u)
                                           ? (p.n_heads / p.n_kv_heads) : 1u;
            Status st;
            const PipelineBundle* gqa_pipe = nullptr;
            uint32_t gqa_sub = 1u;
            if (has_splitk_gqa_ && kv_dt <= 2u && gqa_ratio >= 2u) {
                if (p.head_dim <= 128u) {
                    if ((gqa_ratio % 8u) == 0u)      { gqa_pipe = &pipe_attention_splitk_gqa_[2]; gqa_sub = 8u; }
                    else if ((gqa_ratio % 4u) == 0u) { gqa_pipe = &pipe_attention_splitk_gqa_[1]; gqa_sub = 4u; }
                    else if ((gqa_ratio % 2u) == 0u) { gqa_pipe = &pipe_attention_splitk_gqa_[0]; gqa_sub = 2u; }
                } else if (p.head_dim <= 256u && has_splitk_gqa_256_ && (gqa_ratio % 2u) == 0u) {
                    gqa_pipe = &pipe_attention_splitk_gqa_256_g2_; gqa_sub = 2u;
                } else if (p.head_dim <= 512u && has_splitk_gqa_512_) {
                    if ((gqa_ratio % 4u) == 0u)      { gqa_pipe = &pipe_attention_splitk_gqa_512_g4_; gqa_sub = 4u; }
                    else if ((gqa_ratio % 2u) == 0u) { gqa_pipe = &pipe_attention_splitk_gqa_512_g2_; gqa_sub = 2u; }
                }
            }
            if (gqa_pipe) {
                st = dispatch_compute(*gqa_pipe, {&q, &k, &v, attn_po_buf_.get(), attn_ml_buf_.get()},
                                      &spc, sizeof(spc), p.n_heads / gqa_sub, num_splits, 1, (1u << 3) | (1u << 4));
            } else {
                const auto& sp_pipe = (p.head_dim <= 256u) ? pipe_attention_splitk_ : pipe_attention_splitk_512_;
                st = dispatch_compute(sp_pipe, {&q, &k, &v, attn_po_buf_.get(), attn_ml_buf_.get()},
                                      &spc, sizeof(spc), p.n_heads, num_splits, 1, (1u << 3) | (1u << 4));
            }
            if (!st) return st;

            struct ReducePush {
                uint32_t n_heads, head_dim, num_splits, kv_dtype;
            } rpc{p.n_heads, p.head_dim, num_splits, kv_dt};
            return dispatch_compute(pipe_attention_reduce_, {attn_po_buf_.get(), attn_ml_buf_.get(), &out},
                                    &rpc, sizeof(rpc), p.n_heads, 1, 1, 1u << 2);
        }
    }

    struct Push {
        uint32_t seq_q;
        uint32_t seq_kv;
        uint32_t n_heads;
        uint32_t n_kv_heads;
        uint32_t head_dim;
        uint32_t pos_offset;
        float scale;
        uint32_t causal;
        uint32_t sliding_window;
        float logit_softcap;
        uint32_t kv_dtype;
    } pc{p.seq_q, p.seq_kv, p.n_heads, p.n_kv_heads, p.head_dim, p.pos_offset, scale,
         p.causal ? 1u : 0u, p.sliding_window, p.logit_softcap, kv_dt};
    // Fast 2-WG/CU Register-Resident FP16 WMMA Prefill for qs8 (kv_dt==19) — matches/beats I8 speed & precision!
    if (has_attn_wmma_ && p.seq_q >= 16u && kv_dt == 19u && p.logit_softcap == 0.0f &&
        (p.head_dim == 64u || p.head_dim == 128u || (p.head_dim == 256u && has_attn_wmma_256_))) {
        const uint32_t gx = (p.seq_q + 63u) / 64u;
        const uint32_t pi = (p.head_dim == 64u) ? 0u : ((p.head_dim == 128u) ? 1u : 2u);
        return dispatch_compute(pipe_attention_prefill_wmma_[pi], {&q, &k, &v, &out},
                                &pc, sizeof(pc), gx, p.n_heads, 1, 1u << 3);
    }
    // Direct Zero-FP16/FP32-Dequant Hardware INT8 Cooperative Matrix Prefill for NVFP4/FP8/MXFP8/MXFP4!
    if (can_wmma_i8) {
        const uint32_t br = (p.head_dim <= 128u) ? 64u : ((p.head_dim == 256u && hp_fp == 0u) ? 64u : 32u);
        const uint32_t gqa = (p.n_kv_heads > 0u && (p.n_heads % p.n_kv_heads) == 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
        uint32_t g_pack = (gqa >= 8u && (gqa % 8u) == 0u && br >= 8u) ? 8u
                        : ((gqa >= 4u && (gqa % 4u) == 0u && br >= 4u) ? 4u : 1u);
        while (g_pack > 1u) {
            const uint32_t qpb = br / g_pack;
            const uint32_t gx_t = (p.seq_q + qpb - 1u) / qpb;
            const uint32_t gy_t = p.n_kv_heads * (gqa / g_pack);
            if (gx_t * gy_t >= 48u) break;
            g_pack = (g_pack == 8u && (gqa % 4u) == 0u) ? 4u : 1u;
        }
        auto pipe_or = get_or_create_attn_wmma_i8_pipe(p.head_dim, kv_dt, hp_fp != 0u, g_pack);
        if (pipe_or) {
            const uint32_t qpb = br / g_pack;
            const uint32_t gx = (p.seq_q + qpb - 1u) / qpb;
            const uint32_t gy = (g_pack == 1u) ? p.n_heads : (p.n_kv_heads * (gqa / g_pack));
            return dispatch_compute(**pipe_or, {&q, &k, &v, &out},
                                    &pc, sizeof(pc), gx, gy, 1, 1u << 3);
        }
    }
    // Hardware RDNA3 WMMA FlashAttention-2 prefill (Br=64 x Bc=32) for F32/F16/I8 KV!
    if (has_attn_wmma_512_ && p.seq_q >= 4u && p.head_dim == 512u &&
        (kv_dt <= 2u)) {
        const uint32_t gx = (p.seq_q + 15u) / 16u;
        return dispatch_compute(pipe_attention_prefill_wmma_512_, {&q, &k, &v, &out},
                                &pc, sizeof(pc), gx, p.n_heads, 1, 1u << 3);
    }
    if (has_attn_wmma_ && p.seq_q >= 16u &&
        (p.head_dim == 64u || p.head_dim == 128u || (p.head_dim == 256u && has_attn_wmma_256_)) &&
        (kv_dt <= 2u) && p.logit_softcap == 0.0f) {
        const uint32_t gx = (p.seq_q + 63u) / 64u;
        const uint32_t pi = (p.head_dim == 64u) ? 0u : ((p.head_dim == 128u) ? 1u : 2u);
        return dispatch_compute(pipe_attention_prefill_wmma_[pi], {&q, &k, &v, &out},
                                &pc, sizeof(pc), gx, p.n_heads, 1, 1u << 3);
    }
    // FlashAttention-2 tiled prefill (Br=8xBc=4 F32 fast path / Br=4xBc=4 general) for multi-token prefill.
    if (has_attn_prefill_ && p.seq_q >= 8u && p.head_dim <= 256u) {
        if (kv_dt == 0u && pipe_attention_prefill_f32_.pipeline != VK_NULL_HANDLE) {
            const uint32_t gx = (p.seq_q + attn_prefill_f32_br_ - 1u) / attn_prefill_f32_br_;
            return dispatch_compute(pipe_attention_prefill_f32_, {&q, &k, &v, &out}, &pc, sizeof(pc), gx, p.n_heads, 1, 1u << 3);
        }
        const uint32_t gx = (p.seq_q + 3u) / 4u;
        return dispatch_compute(pipe_attention_prefill_, {&q, &k, &v, &out}, &pc, sizeof(pc), gx, p.n_heads, 1, 1u << 3);
    }
    const uint32_t gx = p.seq_q * p.n_heads;
    return dispatch_compute(p.head_dim <= 256u ? pipe_attention_ : pipe_attention_512_, {&q, &k, &v, &out}, &pc, sizeof(pc), gx, 1, 1, 1u << 3);
}

Status VulkanDevice::op_gdn_step(Stream&,
                   const Buffer& qkvz, const Buffer* z_sep,
                   const Buffer& ba, const Buffer* alpha_sep,
                   const Buffer& conv_w, const Buffer* a_log,
                   const Buffer* dt_bias, const Buffer* norm_w,
                   Buffer& conv_state, Buffer& ssm_state,
                   Buffer& out, const GdnGpuParams& p,
                   Buffer* snap_conv, Buffer* snap_ssm) {
    if (!has_gdn_ || p.seq_len == 0u || p.conv_dim == 0u || p.n_v_heads == 0u ||
        p.head_k_dim == 0u || p.head_v_dim == 0u || p.head_k_dim > 256u ||
        p.head_v_dim > 256u || p.conv_kernel == 0u || p.conv_kernel > 4u) {
        return Status::unimplemented("vulkan op_gdn_step unsupported shape");
    }
    const std::size_t conv_out_bytes = static_cast<std::size_t>(p.seq_len) * p.conv_dim * sizeof(float);
    if (Status st = ensure_buf(gdn_conv_out_, conv_out_bytes); !st) return st;

    const uint32_t R = (p.householder_count > 0u) ? p.householder_count : 1u;
    const uint32_t hist_len = (p.conv_kernel > 1u) ? (p.conv_kernel - 1u) : 1u;
    uint32_t flags = 0u;
    if (z_sep)              flags |= (1u << 0u);
    if (alpha_sep)          flags |= (1u << 1u);
    if (a_log)              flags |= (1u << 2u);
    if (dt_bias)            flags |= (1u << 3u);
    if (norm_w)             flags |= (1u << 4u);
    if (p.a_is_neg_exp)     flags |= (1u << 5u);
    if (p.sigmoid_gate)     flags |= (1u << 6u);
    if (p.tiled_v_heads)    flags |= (1u << 7u);
    if (p.gate_before_norm) flags |= (1u << 8u);
    if (snap_conv)          flags |= (1u << 9u);
    if (snap_ssm)           flags |= (1u << 10u);
    if (p.ba_stride > 0u)   flags |= (1u << 11u);

    struct GdnPush {
        uint32_t seq_len, conv_dim, conv_kernel, n_k_heads, n_v_heads;
        uint32_t head_k_dim, head_v_dim, qkvz_stride, ba_stride, householder_count, flags;
        float    norm_eps, decay_min;
        uint32_t snap_conv_stride, snap_ssm_stride, pad0;
    } pc{
        p.seq_len, p.conv_dim, p.conv_kernel, p.n_k_heads, p.n_v_heads,
        p.head_k_dim, p.head_v_dim, p.qkvz_stride, p.ba_stride, R, flags,
        p.norm_eps, p.decay_min,
        p.conv_dim * hist_len,
        p.n_v_heads * p.head_v_dim * p.head_k_dim,
        0u
    };

    // Pass 0: Causal depthwise conv1d + SiLU + optional SnapConv.
    const uint32_t wmask0 = (1u << 2u) | (1u << 3u) | (snap_conv ? (1u << 4u) : 0u);
    Status st = dispatch_compute(
        pipe_gdn_step_[0],
        {&qkvz, &conv_w, &conv_state, gdn_conv_out_.get(), snap_conv ? snap_conv : &out, &out, &out, &out},
        &pc, sizeof(pc), (p.conv_dim + 63u) / 64u, 1u, 1u, wmask0);
    if (!st) return st;

    // Pass 1: In-place L2-norm of Q and K[0..R-1] in ConvOut (4 heads/WG when has_gdn_shuf16_).
    const uint32_t n_qk_heads = (1u + R) * p.n_k_heads;
    const uint32_t p1_gy = has_gdn_shuf16_ ? ((n_qk_heads + 3u) / 4u) : n_qk_heads;
    st = dispatch_compute(
        pipe_gdn_step_[1],
        {&out, &out, &out, gdn_conv_out_.get(), &out, &out, &out, &out},
        &pc, sizeof(pc), p.seq_len, p1_gy, 1u, 1u << 3u);
    if (!st) return st;

    // Pass 2: V-tiled register-resident GDN/GDP recurrence + optional SnapSsm.
    const uint32_t wmask2 = (1u << 5u) | (1u << 6u) | (snap_ssm ? (1u << 7u) : 0u);
    const bool use_fast128 = has_gdn_shuf16_ && (R == 1u) && (p.head_k_dim == 128u);
    const uint32_t p2_gy = use_fast128 ? ((p.head_v_dim + 15u) / 16u) : ((p.head_v_dim + 7u) / 8u);
    st = dispatch_compute(
        pipe_gdn_step_[use_fast128 ? 4 : 2],
        {&ba, alpha_sep ? alpha_sep : &out, a_log ? a_log : &out, gdn_conv_out_.get(),
         dt_bias ? dt_bias : &out, &ssm_state, &out, snap_ssm ? snap_ssm : &out},
        &pc, sizeof(pc), p.n_v_heads, p2_gy, 1u, wmask2);
    if (!st) return st;

    // Pass 3: Per-head RMSNorm + SiLU/Sigmoid gate in-place on Out (4 heads/WG when has_gdn_shuf16_).
    const uint32_t p3_gy = has_gdn_shuf16_ ? ((p.n_v_heads + 3u) / 4u) : p.n_v_heads;
    return dispatch_compute(
        pipe_gdn_step_[3],
        {&qkvz, z_sep ? z_sep : &out, norm_w ? norm_w : &out, &out, &out, &out, &out, &out},
        &pc, sizeof(pc), p.seq_len, p3_gy, 1u, 1u << 6u);
}

Status VulkanDevice::op_q_gate_split(Stream&, const Buffer& qg, Buffer& q, Buffer& gate, const QGateSplitParams& p) {
    if (p.tokens == 0u || p.n_heads == 0u || p.head_dim == 0u) return Status::ok();
    HcOpsPush pc{5u, p.tokens, p.n_heads, p.head_dim, 0u, 0u, 0.0f};
    const uint32_t total = p.tokens * p.n_heads * p.head_dim;
    return dispatch_compute(pipe_hc_ops_, {&qg, &qg, &q, &gate, &qg}, &pc, sizeof(pc), (total + 255u) / 256u, 1u, 1u, (1u << 2) | (1u << 3));
}

Status VulkanDevice::op_sigmoid_mul(Stream&, const Buffer& gate, Buffer& y, const SigmoidMulParams& p) {
    if (p.rows == 0u || p.cols == 0u || p.emit_f16_preq) {
        return p.emit_f16_preq ? Status::unimplemented("vulkan op_sigmoid_mul emit_f16_preq unsupported") : Status::ok();
    }
    HcOpsPush pc{6u, p.rows, p.cols, p.scalar_gate ? 1u : 0u, 0u, 0u, 0.0f};
    const uint32_t total = p.rows * p.cols;
    return dispatch_compute(pipe_hc_ops_, {&gate, &gate, &y, &y, &gate}, &pc, sizeof(pc), (total + 255u) / 256u, 1u, 1u, 1u << 2);
}

} // namespace si::vk
