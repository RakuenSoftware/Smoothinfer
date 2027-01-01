#include "runtime/kv_quant.h"
#include "arch/transformer.h"
#include "arch/arch_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "core/log.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

bool disable_multi_gemm_env() noexcept {
    static const bool dis = []() {
        const char* v = std::getenv("SI_DISABLE_MULTI_GEMM");
        return v && v[0] == '1';
    }();
    return dis;
}

void rmsnorm_heads_f32(const float* src, float* dst, uint32_t n_heads, uint32_t hd, float eps) noexcept {
    for (uint32_t hi = 0u; hi < n_heads; ++hi) {
        const float* sp = src + static_cast<std::size_t>(hi) * hd;
        float* dp = dst + static_cast<std::size_t>(hi) * hd;
        double ss = 0.0;
        for (uint32_t d = 0u; d < hd; ++d) ss += static_cast<double>(sp[d]) * sp[d];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(hd)) + eps);
        for (uint32_t d = 0u; d < hd; ++d) dp[d] = sp[d] * inv;
    }
}

void apply_llama4_temp_scale_f32(const ModelConfig& cfg, float* q, uint32_t seq_q,
                                 uint32_t q_dim, uint32_t pos_offset) noexcept {
    for (uint32_t t = 0u; t < seq_q; ++t) {
        const float ts = cfg.llama4_temp_scale(pos_offset + t);
        if (ts == 1.0f) continue;
        float* row = q + static_cast<std::size_t>(t) * q_dim;
        for (uint32_t d = 0u; d < q_dim; ++d) row[d] *= ts;
    }
}

} // namespace


namespace {

Status run_sigmoid_mul_or_host(Device& dev, Stream& s, const Buffer& gate, Buffer& y,
                               uint32_t rows, uint32_t cols) {
    const SigmoidMulParams smp{.rows = rows, .cols = cols, .scalar_gate = false};
    if (dev.op_sigmoid_mul(s, gate, y, smp).is_ok()) return Status::ok();
    const std::size_t count = static_cast<std::size_t>(rows) * cols;
    const std::size_t bytes = count * sizeof(float);
    std::vector<float> y_h(count);
    std::vector<float> g_h(count);
    Status st;
    if (!(st = dev.copy_from_device(y_h.data(), y, 0, bytes))) return st;
    if (!(st = dev.copy_from_device(g_h.data(), gate, 0, bytes))) return st;
    for (std::size_t i = 0; i < count; ++i) y_h[i] *= arch_sigmoid_f32(g_h[i]);
    return dev.copy_to_device(y, 0, y_h.data(), bytes);
}

} // namespace

Status TransformerModel::run_layer_hetero_tp(uint32_t l, LayerWeights& lw, Device*& cur_dev,
                                             BufferPtr& h_buf, BufferPtr& precomputed_attn_norm,
                                             uint32_t seq_q, uint32_t pos_offset, std::size_t h_bytes) {
    Status st;
    const uint32_t H = cfg_.hidden_size;
    const std::size_t W = lw.tp_shards.size();
    std::vector<DeviceScratch*> shard_sc(W, nullptr);
    std::vector<BufferPtr> h_shards(W);
    std::vector<BufferPtr> proj_shards(W);
    std::vector<Buffer*> proj_ptrs(W);

    // Pre-populate persistent per-device scratch entries on the main thread (zero alloc/token!).
    for (std::size_t s = 0; s < W; ++s) {
        Device& sdev = *lw.tp_shards[s].spec.device;
        shard_sc[s] = &scratch_for(sdev);
        if (&sdev == cur_dev) {
            h_shards[s] = h_buf;
        } else {
            auto dst = ensure_scratch(sdev, shard_sc[s]->h_a, h_bytes);
            if (!dst) return dst.status();
            st = transfer_buffer(*cur_dev, *h_buf, 0, sdev, **dst, 0, h_bytes);
            if (!st) return st;
            h_shards[s] = *dst;
        }
        auto po = ensure_scratch(sdev, shard_sc[s]->proj_out, h_bytes);
        if (!po) return po.status();
        proj_shards[s] = *po;
        proj_ptrs[s] = proj_shards[s].get();
    }

    // Concurrent Attention shard execution across heterogeneous devices!
    const uint32_t seq_kv = pos_offset + seq_q;
    auto run_attn_shard = [&](std::size_t s) -> Status {
        const auto& sw = lw.tp_shards[s];
        Device& sdev = *sw.spec.device;
        Stream& ss = sdev.default_stream();
        DeviceScratch& sc = *shard_sc[s];
        const uint32_t sq_dim = sw.spec.q_head_count * cfg_.head_dim;
        const uint32_t skv_dim = sw.spec.kv_head_count * cfg_.head_dim;
        const std::size_t sq_bytes = static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float);
        const std::size_t skv_bytes = static_cast<std::size_t>(seq_q) * skv_dim * sizeof(float);

        auto norm_b = ensure_scratch(sdev, sc.norm, h_bytes);
        auto q_b = ensure_scratch(sdev, sc.q, sq_bytes);
        auto k_b = ensure_scratch(sdev, sc.k, skv_bytes);
        auto v_b = ensure_scratch(sdev, sc.v, skv_bytes);
        auto a_o = ensure_scratch(sdev, sc.attn_out, sq_bytes);
        if (!norm_b || !q_b || !k_b || !v_b || !a_o) {
            return Status::out_of_memory("Hetero-TP attention scratch allocation failed");
        }

        Status r;
        if (!(r = sdev.op_rmsnorm(ss, *h_shards[s], *sw.attn_norm.buf, **norm_b,
                                  {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                   .add_one = cfg_.rms_norm_add_one}))) return r;
        bool fused_qkv_ok = false;
        if (seq_q == 1u && !sw.bq.buf && !sw.bk.buf && !sw.bv.buf &&
            sw.wq.tensor_scale == 1.0f && sw.wk.tensor_scale == 1.0f && sw.wv.tensor_scale == 1.0f) {
            Status fr = sdev.op_fused_qkv(ss, **norm_b, *sw.wq.buf, *sw.wk.buf, *sw.wv.buf,
                                          **q_b, **k_b, **v_b, seq_q, sq_dim, skv_dim, H,
                                          sw.wq.dtype, sw.wk.dtype, sw.wv.dtype);
            if (fr.is_ok()) {
                fused_qkv_ok = true;
            } else if (fr.code() != StatusCode::Unimplemented) {
                return fr;
            }
        }
        if (!fused_qkv_ok) {
            if (!(r = sdev.op_gemm(ss, **norm_b, *sw.wq.buf, **q_b,
                                   {.M = seq_q, .N = sq_dim, .K = H, .trans_b = true, .b_dtype = sw.wq.dtype}))) return r;
            if (!(r = sdev.op_gemm(ss, **norm_b, *sw.wk.buf, **k_b,
                                   {.M = seq_q, .N = skv_dim, .K = H, .trans_b = true, .b_dtype = sw.wk.dtype}))) return r;
            if (!(r = sdev.op_gemm(ss, **norm_b, *sw.wv.buf, **v_b,
                                   {.M = seq_q, .N = skv_dim, .K = H, .trans_b = true, .b_dtype = sw.wv.dtype}))) return r;
        }
        if (sw.bq.buf && !(r = sdev.op_bias_add(ss, *sw.bq.buf, **q_b, {.rows = seq_q, .cols = sq_dim}))) return r;
        if (sw.bk.buf && !(r = sdev.op_bias_add(ss, *sw.bk.buf, **k_b, {.rows = seq_q, .cols = skv_dim}))) return r;
        if (sw.bv.buf && !(r = sdev.op_bias_add(ss, *sw.bv.buf, **v_b, {.rows = seq_q, .cols = skv_dim}))) return r;
        if (!(r = sdev.op_qk_norm_rope(ss, **q_b, **k_b, sw.q_norm.buf.get(), sw.k_norm.buf.get(),
                                       {.tokens = seq_q, .n_q_heads = sw.spec.q_head_count,
                                        .n_kv_heads = sw.spec.kv_head_count, .head_dim = cfg_.head_dim,
                                        .pos_offset = pos_offset, .theta = cfg_.rope_theta,
                                        .eps = cfg_.rms_norm_eps, .neox_style = cfg_.rope_neox,
                                        .add_one = cfg_.rms_norm_add_one}))) return r;
        if (!(r = kv_cache_.append(l, pos_offset, seq_q, **k_b, **v_b, static_cast<uint32_t>(s)))) return r;
        if (!(r = sdev.op_attention(ss, **q_b, kv_cache_.k_buffer(l, static_cast<uint32_t>(s)),
                                    kv_cache_.v_buffer(l, static_cast<uint32_t>(s)), **a_o,
                                    {.seq_q = seq_q, .seq_kv = seq_kv,
                                     .n_heads = sw.spec.q_head_count, .n_kv_heads = sw.spec.kv_head_count,
                                     .head_dim = cfg_.head_dim, .pos_offset = pos_offset,
                                     .scale = 0.0f, .causal = true,
                                     .sliding_window = cfg_.layer_window(l),
                                     .logit_softcap = cfg_.attn_logit_softcapping,
                                     .kv_dtype = kv_cache_.layer_kv_dtype(l)}))) return r;
        return sdev.op_gemm(ss, **a_o, *sw.wo.buf, *proj_shards[s],
                            {.M = seq_q, .N = H, .K = sq_dim, .trans_b = true, .b_dtype = sw.wo.dtype});
    };

    // Pre-size block_table safely before concurrent shard append.
    std::vector<std::future<Status>> futs;
    for (std::size_t s = 1; s < W; ++s) {
        futs.push_back(std::async(std::launch::async, run_attn_shard, s));
    }
    if (!(st = run_attn_shard(0))) return st;
    for (auto& f : futs) {
        if (!(st = f.get())) return st;
    }

    // Cross-vendor All-Reduce Sum across attention projections!
    if (!(st = lw.tp_comm->all_reduce_sum(proj_ptrs, seq_q * H))) return st;
    ++stats_.all_reduce_collectives;
    stats_.cross_device_bytes += h_bytes * W;

    // Residual add + concurrent FFN shards across heterogeneous devices!
    std::vector<BufferPtr> down_shards(W);
    std::vector<Buffer*> down_ptrs(W);
    for (std::size_t s = 0; s < W; ++s) {
        Device& sdev = *lw.tp_shards[s].spec.device;
        auto dn = ensure_scratch(sdev, shard_sc[s]->down, h_bytes);
        if (!dn) return dn.status();
        down_shards[s] = *dn;
        down_ptrs[s] = down_shards[s].get();
    }

    auto run_ffn_shard = [&](std::size_t s) -> Status {
        const auto& sw = lw.tp_shards[s];
        Device& sdev = *sw.spec.device;
        Stream& ss = sdev.default_stream();
        DeviceScratch& sc = *shard_sc[s];
        const uint32_t sff = sw.spec.ffn_count;
        const std::size_t sff_bytes = static_cast<std::size_t>(seq_q) * sff * sizeof(float);

        BufferPtr& h_mid_slot = (h_shards[s].get() == sc.h_a.get()) ? sc.h_b : sc.h_a;
        auto h_mid = ensure_scratch(sdev, h_mid_slot, h_bytes);
        auto fn_b = ensure_scratch(sdev, sc.post_norm, h_bytes);
        auto act_b = ensure_scratch(sdev, sc.act, sff_bytes);
        if (!h_mid || !fn_b || !act_b) {
            return Status::out_of_memory("Hetero-TP FFN scratch allocation failed");
        }
        Status r;
        if (!(r = sdev.op_add_rmsnorm(ss, *h_shards[s], *proj_shards[s], *sw.ffn_norm.buf,
                                      **h_mid, **fn_b,
                                      {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                       .add_one = cfg_.rms_norm_add_one}))) return r;
        h_shards[s] = *h_mid;
        bool fused_ffn_ok = false;
        if (seq_q == 1u && sw.ffn_gate.tensor_scale == 1.0f && sw.ffn_up.tensor_scale == 1.0f) {
            Status fr = sdev.op_fused_gate_up_silu(ss, **fn_b, *sw.ffn_gate.buf, *sw.ffn_up.buf,
                                                   **act_b, seq_q, sff, H,
                                                   sw.ffn_gate.dtype, sw.ffn_up.dtype, cfg_.use_gelu);
            if (fr.is_ok()) {
                fused_ffn_ok = true;
            } else if (fr.code() != StatusCode::Unimplemented) {
                return fr;
            }
        }
        if (!fused_ffn_ok) {
            auto g_b = ensure_scratch(sdev, sc.gate, sff_bytes);
            auto u_b = ensure_scratch(sdev, sc.up, sff_bytes);
            if (!g_b || !u_b) return Status::out_of_memory("Hetero-TP FFN gate/up scratch failed");
            if (!(r = sdev.op_gemm(ss, **fn_b, *sw.ffn_gate.buf, **g_b,
                                   {.M = seq_q, .N = sff, .K = H, .trans_b = true, .b_dtype = sw.ffn_gate.dtype}))) return r;
            if (!(r = sdev.op_gemm(ss, **fn_b, *sw.ffn_up.buf, **u_b,
                                   {.M = seq_q, .N = sff, .K = H, .trans_b = true, .b_dtype = sw.ffn_up.dtype}))) return r;
            if (!(r = sdev.op_silu_mul(ss, **g_b, **u_b, **act_b, {.count = seq_q * sff, .gelu = cfg_.use_gelu}))) return r;
        }
        return sdev.op_gemm(ss, **act_b, *sw.ffn_down.buf, *down_shards[s],
                            {.M = seq_q, .N = H, .K = sff, .trans_b = true, .b_dtype = sw.ffn_down.dtype});
    };

    futs.clear();
    for (std::size_t s = 1; s < W; ++s) {
        futs.push_back(std::async(std::launch::async, run_ffn_shard, s));
    }
    if (!(st = run_ffn_shard(0))) return st;
    for (auto& f : futs) {
        if (!(st = f.get())) return st;
    }

    if (!(st = lw.tp_comm->all_reduce_sum(down_ptrs, seq_q * H))) return st;
    ++stats_.all_reduce_collectives;
    stats_.cross_device_bytes += h_bytes * W;

    // Update rank-0 hidden state with final FFN residual (ping-pong scratch slot!).
    Device& dev0 = *lw.tp_shards[0].spec.device;
    DeviceScratch& sc0 = *shard_sc[0];
    BufferPtr& h_next_slot = (h_shards[0].get() == sc0.h_a.get()) ? sc0.h_b : sc0.h_a;
    auto h_next = ensure_scratch(dev0, h_next_slot, h_bytes);
    if (!h_next) return h_next.status();
    if (!(st = dev0.op_add(dev0.default_stream(), *h_shards[0], *down_shards[0], **h_next, {.count = seq_q * H}))) return st;
    h_buf = *h_next;
    cur_dev = &dev0;
    if (lw.layer_scalar != 1.0f) {
        if (!(st = cur_dev->op_scale_add(cur_dev->default_stream(), *h_buf, *h_buf,
                                         {.count = seq_q * H, .scale = lw.layer_scalar - 1.0f}))) return st;
        precomputed_attn_norm.reset();
    }
    return Status::ok();
}

Status TransformerModel::run_layer_qwen4_ple(LayerWeights& lw, Device& adev, DeviceScratch& asc,
                                             Buffer& h_buf, std::span<const int32_t> tokens,
                                             uint32_t seq_q, std::size_t h_bytes, std::size_t stream_bytes) {
    Status st;
    Stream& as = adev.default_stream();
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = cfg_.is_hc() ? cfg_.hc_count : 1u;
    const uint32_t stream_dim = HC * H;
    const uint32_t ple_ed = ple_state_.embed_dim();
    const std::size_t ple_bytes = static_cast<std::size_t>(seq_q) * ple_ed * sizeof(float);
    auto pe_dev = ensure_scratch(adev, asc.ple_emb, ple_bytes);
    auto pk_dev = ensure_scratch(adev, asc.gdn_qkvz, stream_bytes);
    auto pv_dev = ensure_scratch(adev, asc.gdn_out, h_bytes);
    if (!pe_dev || !pk_dev || !pv_dev) return Status::out_of_memory("PLE scratch allocation failed");
    if (!pre_uploaded_decode_) {
        std::vector<float> ple_emb_h(static_cast<std::size_t>(seq_q) * ple_ed, 0.0f);
        ple_hash_and_gather_f32(ple_state_, ple_table_, tokens,
                                cfg_.ple_layer_multipliers, cfg_.ple_head_vocab_sizes,
                                cfg_.ple_head_offsets, ple_emb_h.data());
        if (!(st = adev.copy_to_device(**pe_dev, 0, ple_emb_h.data(), ple_bytes))) return st;
    }
    if (!(st = adev.op_gemm(as, **pe_dev, *lw.ple.key_proj.buf, **pk_dev,
                            {.M = seq_q, .N = stream_dim, .K = ple_ed, .trans_b = true, .b_dtype = lw.ple.key_proj.dtype}))) return st;
    if (!(st = adev.op_gemm(as, **pe_dev, *lw.ple.value_proj.buf, **pv_dev,
                            {.M = seq_q, .N = H, .K = ple_ed, .trans_b = true, .b_dtype = lw.ple.value_proj.dtype, .reuse_a_preq = true}))) return st;

    // Try 100% on-device GPU PLE gate + dilated causal conv1d + add (ZERO D2H syncs!).
    bool ple_on_dev = false;
    if (lw.ple.norm_key_dev && lw.ple.norm_query_dev && lw.ple.norm_conv_dev &&
        lw.ple.conv1d_dev && lw.ple.conv_hist_dev) {
        if (mtp_saving_gdn_inputs_ && qwen4_mtp_.ple_save_pk && qwen4_mtp_.ple_save_pv && qwen4_mtp_.ple_save_h_in) {
            (void)adev.copy_buffer(as, **pk_dev, 0, *qwen4_mtp_.ple_save_pk, 0, stream_bytes);
            (void)adev.copy_buffer(as, **pv_dev, 0, *qwen4_mtp_.ple_save_pv, 0, h_bytes);
            (void)adev.copy_buffer(as, h_buf,   0, *qwen4_mtp_.ple_save_h_in, 0, stream_bytes);
        }
        const PleGpuParams pp{
            .seq_len = seq_q, .hidden_dim = H, .hc_count = HC,
            .conv_width = ple_state_.conv_width, .dilation = ple_state_.dilation,
            .rms_eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one,
        };
        if (adev.op_ple_gate_conv_add(as, **pk_dev, **pv_dev,
                                      *lw.ple.norm_key_dev, *lw.ple.norm_query_dev,
                                      *lw.ple.norm_conv_dev, *lw.ple.conv1d_dev,
                                      *lw.ple.conv_hist_dev, h_buf, pp).is_ok()) {
            ple_on_dev = true;
        }
    }
    if (!ple_on_dev) {
        std::vector<float> pk_h(static_cast<std::size_t>(seq_q) * stream_dim);
        std::vector<float> pv_h(static_cast<std::size_t>(seq_q) * H);
        std::vector<float> h_h(static_cast<std::size_t>(seq_q) * stream_dim);
        if (!(st = adev.copy_from_device(pk_h.data(), **pk_dev, 0, stream_bytes))) return st;
        if (!(st = adev.copy_from_device(pv_h.data(), **pv_dev, 0, h_bytes))) return st;
        if (!(st = adev.copy_from_device(h_h.data(), h_buf, 0, stream_bytes))) return st;

        ple_gate_conv_add_f32(ple_state_, seq_q, pk_h.data(), pv_h.data(),
                              lw.ple.norm_key.data(), lw.ple.norm_query.data(),
                              lw.ple.norm_conv.data(), lw.ple.conv1d.data(),
                              cfg_.rms_norm_eps, cfg_.rms_norm_add_one, h_h.data());
        if (!(st = adev.copy_to_device(h_buf, 0, h_h.data(), stream_bytes))) return st;
    }
    return Status::ok();
}

Status TransformerModel::run_layer_gdn(uint32_t l, LayerWeights& lw, Device& adev, DeviceScratch& asc,
                                       Buffer& norm_buf, Buffer& proj_out, uint32_t seq_q,
                                       TrunkProfile& prof) {
    Status st;
    Stream& as = adev.default_stream();
    const uint32_t H = cfg_.hidden_size;
    // Hybrid Gated DeltaNet (GDN) / NemoChonk Gated DeltaProduct (GDP) linear-attention layer
    const uint32_t R = std::max<uint32_t>(1u, cfg_.gdn_householder_count);
    const uint32_t conv_d = lw.gdn_state.conv_dim;
    const uint32_t nk = lw.gdn_state.n_k_heads;
    const uint32_t nv = lw.gdn_state.n_v_heads;
    const uint32_t hk = lw.gdn_state.head_k_dim;
    const uint32_t hv = lw.gdn_state.head_v_dim;
    const uint32_t v_dim = nv * hv;

    const bool has_merged_qkvz = (lw.gdn_in_qkvz.buf != nullptr);
    const bool has_merged_qkv  = (lw.gdn_in_qkv.buf != nullptr);
    const bool has_merged_ba   = (lw.gdn_in_ba.buf != nullptr);
    const uint32_t qkvz_cols   = has_merged_qkvz ? (conv_d + v_dim) : conv_d;
    const uint32_t ba_cols     = has_merged_ba ? (2u * nv) : (R * nv);

    auto qkvz_or = ensure_scratch(adev, asc.gdn_qkvz, static_cast<std::size_t>(seq_q) * qkvz_cols * sizeof(float));
    auto gdn_o_or = ensure_scratch(adev, asc.gdn_out, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
    if (!qkvz_or || !gdn_o_or) return Status::out_of_memory("GDN scratch allocation failed");

    BufferPtr z_sep_buf, ba_buf, a_sep_buf;
    bool gdp_multi_done = false;
    const bool disable_multi_gemm = disable_multi_gemm_env();
    if (!disable_multi_gemm && has_merged_qkvz && !has_merged_ba &&
        seq_q >= 1u && seq_q <= 12u && !lw.prefill_npu_dev &&
        lw.gdn_in_qkvz.dtype == DType::Q8_0 &&
        lw.gdn_in_b.buf && lw.gdn_in_b.dtype == DType::Q8_0 &&
        lw.gdn_in_a.buf && lw.gdn_in_a.dtype == DType::Q8_0) {
        auto bb = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * (R * nv) * sizeof(float));
        auto ab = ensure_scratch(adev, asc.attn_out, static_cast<std::size_t>(seq_q) * nv * sizeof(float));
        if (!bb || !ab) return Status::out_of_memory("GDP ba scratch failed");
        const Device::GemmMultiOut mouts[3] = {
            {lw.gdn_in_qkvz.buf.get(), qkvz_or->get(), qkvz_cols, 0u, qkvz_cols, lw.gdn_in_qkvz.dtype, 1.0f, 0.0f},
            {lw.gdn_in_b.buf.get(), bb->get(), R * nv, 0u, R * nv, lw.gdn_in_b.dtype, 1.0f, 0.0f},
            {lw.gdn_in_a.buf.get(), ab->get(), nv, 0u, nv, lw.gdn_in_a.dtype, 1.0f, 0.0f},
        };
        if (adev.op_gemm_multi(as, norm_buf, mouts, 3u, seq_q, H).is_ok()) {
            ba_buf = *bb;
            a_sep_buf = *ab;
            gdp_multi_done = true;
        }
    }
    if (!gdp_multi_done && !disable_multi_gemm && !has_merged_qkvz && !has_merged_qkv &&
        seq_q >= 1u && seq_q <= 12u && !lw.prefill_npu_dev &&
        lw.wq.buf && lw.wk.buf && lw.wv.buf &&
        lw.wq.dtype == DType::Q8_0 && lw.wk.dtype == DType::Q8_0 && lw.wv.dtype == DType::Q8_0) {
        const uint32_t d_q = nk * hk;
        const uint32_t d_k = R * nk * hk;
        const uint32_t d_v = R * nv * hv;
        Device::GemmMultiOut mouts[6];
        uint32_t mcnt = 0u;
        mouts[mcnt++] = {lw.wq.buf.get(), qkvz_or->get(), d_q, 0u, conv_d, lw.wq.dtype, 1.0f, 0.0f};
        mouts[mcnt++] = {lw.wk.buf.get(), qkvz_or->get(), d_k, d_q, conv_d, lw.wk.dtype, 1.0f, 0.0f};
        mouts[mcnt++] = {lw.wv.buf.get(), qkvz_or->get(), d_v, d_q + d_k, conv_d, lw.wv.dtype, 1.0f, 0.0f};
        bool z_fused = false, ba_fused = false, a_fused = false;
        if (lw.gdn_in_z.buf && lw.gdn_in_z.dtype == DType::Q8_0) {
            auto zb = ensure_scratch(adev, asc.q_gate, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
            if (!zb) return zb.status();
            z_sep_buf = *zb;
            mouts[mcnt++] = {lw.gdn_in_z.buf.get(), z_sep_buf.get(), v_dim, 0u, v_dim, lw.gdn_in_z.dtype, 1.0f, 0.0f};
            z_fused = true;
        }
        if (has_merged_ba && lw.gdn_in_ba.buf && lw.gdn_in_ba.dtype == DType::Q8_0 && mcnt < 6u) {
            auto bab = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * ba_cols * sizeof(float));
            if (!bab) return bab.status();
            ba_buf = *bab;
            mouts[mcnt++] = {lw.gdn_in_ba.buf.get(), ba_buf.get(), ba_cols, 0u, ba_cols, lw.gdn_in_ba.dtype, 1.0f, 0.0f};
            ba_fused = true;
        } else if (!has_merged_ba) {
            if (lw.gdn_in_b.buf && lw.gdn_in_b.dtype == DType::Q8_0 && mcnt < 6u) {
                auto bb = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * (R * nv) * sizeof(float));
                if (!bb) return bb.status();
                ba_buf = *bb;
                mouts[mcnt++] = {lw.gdn_in_b.buf.get(), ba_buf.get(), R * nv, 0u, R * nv, lw.gdn_in_b.dtype, 1.0f, 0.0f};
                ba_fused = true;
            }
            if (lw.gdn_in_a.buf && lw.gdn_in_a.dtype == DType::Q8_0 && mcnt < 6u) {
                auto ab = ensure_scratch(adev, asc.attn_out, static_cast<std::size_t>(seq_q) * nv * sizeof(float));
                if (!ab) return ab.status();
                a_sep_buf = *ab;
                mouts[mcnt++] = {lw.gdn_in_a.buf.get(), a_sep_buf.get(), nv, 0u, nv, lw.gdn_in_a.dtype, 1.0f, 0.0f};
                a_fused = true;
            }
        }
        if (adev.op_gemm_multi(as, norm_buf, mouts, mcnt, seq_q, H).is_ok()) {
            gdp_multi_done = true;
            if (!z_fused && lw.gdn_in_z.buf) {
                auto zb = ensure_scratch(adev, asc.q_gate, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
                if (!zb) return zb.status();
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.gdn_in_z, **zb, seq_q, v_dim, H))) return st;
                z_sep_buf = *zb;
            }
            if (!ba_fused) {
                if (has_merged_ba) {
                    auto bab = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * ba_cols * sizeof(float));
                    if (!bab) return bab.status();
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.gdn_in_ba, **bab, seq_q, ba_cols, H))) return st;
                    ba_buf = *bab;
                } else if (lw.gdn_in_b.buf) {
                    auto bb = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * (R * nv) * sizeof(float));
                    if (!bb) return bb.status();
                    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.gdn_in_b, **bb, seq_q, R * nv, H))) return st;
                    ba_buf = *bb;
                }
            }
            if (!has_merged_ba && !a_fused && lw.gdn_in_a.buf) {
                auto ab = ensure_scratch(adev, asc.attn_out, static_cast<std::size_t>(seq_q) * nv * sizeof(float));
                if (!ab) return ab.status();
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.gdn_in_a, **ab, seq_q, nv, H))) return st;
                a_sep_buf = *ab;
            }
        } else {
            z_sep_buf.reset(); ba_buf.reset(); a_sep_buf.reset();
        }
    }

    if (!gdp_multi_done) {
        if (has_merged_qkvz) {
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.gdn_in_qkvz, **qkvz_or,
                                  seq_q, qkvz_cols, H))) return st;
        } else if (has_merged_qkv) {
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.gdn_in_qkv, **qkvz_or,
                                  seq_q, conv_d, H))) return st;
        } else {
            // NemoChonk GDP: separate attn_q [nk*hk], attn_k [R*nk*hk], attn_v [R*nv*hv] -> pack into qkvz_or[seq_q, conv_d]
            const uint32_t d_q = nk * hk;
            const uint32_t d_k = R * nk * hk;
            const uint32_t d_v = R * nv * hv;
            // Fast zero-copy direct strided op_gemm (ldc = conv_d): eliminates 3*seq_q copy_buffer calls & 3 scratch buffers!
            bool direct_strided = false;
            if (seq_q >= 2u && !lw.prefill_npu_dev && !active_lora_ && active_task_id_ < 0 &&
                lw.wq.buf && lw.wk.buf && lw.wv.buf &&
                lw.wq.w8a8_act_mode == W8A8ActMode::None &&
                lw.wk.w8a8_act_mode == W8A8ActMode::None &&
                lw.wv.w8a8_act_mode == W8A8ActMode::None) {
                auto try_strided = [&](const WeightBuf& wb, uint32_t N_cols, uint32_t col_off, bool reuse_a) -> Status {
                    GemmParams gp{};
                    gp.M = seq_q; gp.N = N_cols; gp.K = H;
                    gp.trans_b = true; gp.alpha = wb.tensor_scale; gp.beta = 0.0f;
                    gp.b_dtype = wb.dtype; gp.reuse_a_preq = reuse_a;
                    gp.ldc = conv_d; gp.c_col_offset = col_off;
                    gp.qs_role = QsGemmRole::General;
                    return adev.op_gemm(as, norm_buf, *wb.buf, **qkvz_or, gp);
                };
                if (try_strided(lw.wq, d_q, 0u, false).is_ok() &&
                    try_strided(lw.wk, d_k, d_q, true).is_ok() &&
                    try_strided(lw.wv, d_v, d_q + d_k, true).is_ok()) {
                    direct_strided = true;
                }
            }
            if (!direct_strided) {
            auto qb = ensure_scratch(adev, asc.q, static_cast<std::size_t>(seq_q) * d_q * sizeof(float));
            auto kb = ensure_scratch(adev, asc.k, static_cast<std::size_t>(seq_q) * d_k * sizeof(float));
            auto vb = ensure_scratch(adev, asc.v, static_cast<std::size_t>(seq_q) * d_v * sizeof(float));
            if (!qb || !kb || !vb) return Status::out_of_memory("GDP QKV scratch failed");
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wq, **qb, seq_q, d_q, H))) return st;
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wk, **kb, seq_q, d_k, H, /*reuse_a_preq=*/true))) return st;
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wv, **vb, seq_q, d_v, H, /*reuse_a_preq=*/true))) return st;

            bool packed_on_dev = true;
            for (uint32_t t = 0; t < seq_q; ++t) {
                const std::size_t row_off = static_cast<std::size_t>(t) * conv_d * sizeof(float);
                if (!adev.copy_buffer(as, **qb, static_cast<std::size_t>(t) * d_q * sizeof(float), **qkvz_or, row_off, d_q * sizeof(float)).is_ok() ||
                    !adev.copy_buffer(as, **kb, static_cast<std::size_t>(t) * d_k * sizeof(float), **qkvz_or, row_off + d_q * sizeof(float), d_k * sizeof(float)).is_ok() ||
                    !adev.copy_buffer(as, **vb, static_cast<std::size_t>(t) * d_v * sizeof(float), **qkvz_or, row_off + (d_q + d_k) * sizeof(float), d_v * sizeof(float)).is_ok()) {
                    packed_on_dev = false;
                    break;
                }
            }
            if (!packed_on_dev) {
                std::vector<float> qh(static_cast<std::size_t>(seq_q) * d_q);
                std::vector<float> kh(static_cast<std::size_t>(seq_q) * d_k);
                std::vector<float> vh(static_cast<std::size_t>(seq_q) * d_v);
                if (!(st = adev.copy_from_device(qh.data(), **qb, 0, qh.size() * sizeof(float)))) return st;
                if (!(st = adev.copy_from_device(kh.data(), **kb, 0, kh.size() * sizeof(float)))) return st;
                if (!(st = adev.copy_from_device(vh.data(), **vb, 0, vh.size() * sizeof(float)))) return st;
                std::vector<float> packed(static_cast<std::size_t>(seq_q) * conv_d);
                for (uint32_t t = 0; t < seq_q; ++t) {
                    float* dst = packed.data() + static_cast<std::size_t>(t) * conv_d;
                    std::memcpy(dst, qh.data() + static_cast<std::size_t>(t) * d_q, d_q * sizeof(float));
                    std::memcpy(dst + d_q, kh.data() + static_cast<std::size_t>(t) * d_k, d_k * sizeof(float));
                    std::memcpy(dst + d_q + d_k, vh.data() + static_cast<std::size_t>(t) * d_v, d_v * sizeof(float));
                }
                if (!(st = adev.copy_to_device(**qkvz_or, 0, packed.data(), packed.size() * sizeof(float)))) return st;
            }
            }
        }

        if (!has_merged_qkvz && lw.gdn_in_z.buf) {
            auto zb = ensure_scratch(adev, asc.q_gate, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
            if (!zb) return zb.status();
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.gdn_in_z, **zb, seq_q, v_dim, H, /*reuse_a_preq=*/true))) return st;
            z_sep_buf = *zb;
        }
        if (has_merged_ba) {
            auto bab = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * ba_cols * sizeof(float));
            if (!bab) return bab.status();
            if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.gdn_in_ba, **bab, seq_q, ba_cols, H, /*reuse_a_preq=*/true))) return st;
            ba_buf = *bab;
        } else {
            if (lw.gdn_in_b.buf) {
                auto bb = ensure_scratch(adev, asc.gdn_ba, static_cast<std::size_t>(seq_q) * (R * nv) * sizeof(float));
                if (!bb) return bb.status();
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.gdn_in_b, **bb, seq_q, R * nv, H, /*reuse_a_preq=*/true))) return st;
                ba_buf = *bb;
            }
            if (lw.gdn_f_a.buf && lw.gdn_f_b.buf && lw.gdn_f_rank > 0u) {
                auto fa_b = ensure_scratch(adev, asc.gate, static_cast<std::size_t>(seq_q) * lw.gdn_f_rank * sizeof(float));
                auto fb_b = ensure_scratch(adev, asc.attn_out, static_cast<std::size_t>(seq_q) * nv * hk * sizeof(float));
                if (!fa_b || !fb_b) return Status::out_of_memory("KDA f_proj scratch failed");
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.gdn_f_a, **fa_b, seq_q, lw.gdn_f_rank, H, /*reuse_a_preq=*/true))) return st;
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, **fa_b, lw.gdn_f_b, **fb_b, seq_q, nv * hk, lw.gdn_f_rank))) return st;
                a_sep_buf = *fb_b;
            } else if (lw.gdn_in_a.buf) {
                const uint32_t a_cols = lw.gdn_is_kda ? (nv * hk) : nv;
                auto ab = ensure_scratch(adev, asc.attn_out, static_cast<std::size_t>(seq_q) * a_cols * sizeof(float));
                if (!ab) return ab.status();
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.gdn_in_a, **ab, seq_q, a_cols, H, /*reuse_a_preq=*/true))) return st;
                a_sep_buf = *ab;
            }
            if (!z_sep_buf && lw.gdn_g_a.buf && lw.gdn_g_b.buf && lw.gdn_g_rank > 0u) {
                auto ga_b = ensure_scratch(adev, asc.up, static_cast<std::size_t>(seq_q) * lw.gdn_g_rank * sizeof(float));
                auto gb_b = ensure_scratch(adev, asc.q_gate, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
                if (!ga_b || !gb_b) return Status::out_of_memory("KDA g_proj scratch failed");
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.gdn_g_a, **ga_b, seq_q, lw.gdn_g_rank, H))) return st;
                if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, **ga_b, lw.gdn_g_b, **gb_b, seq_q, v_dim, lw.gdn_g_rank))) return st;
                z_sep_buf = *gb_b;
            }
        }
    }

    prof.mark(adev, prof.gdn_proj_ms);
    // Try 100% on-device GPU GDN/GDP kernel first (ZERO host syncs!).
    bool ran_on_device = false;
    if (!lw.gdn_is_kda && lw.gdn_conv_w_dev && lw.gdn_conv_state_dev && lw.gdn_ssm_state_dev && lw.gdn_conv_b.empty() && ba_buf) {
        if (mtp_saving_gdn_inputs_ && l < qwen4_mtp_.gdn_save_qkvz.size() &&
            qwen4_mtp_.gdn_save_qkvz[l] && qwen4_mtp_.gdn_save_ba[l]) {
            (void)adev.copy_buffer(as, **qkvz_or, 0, *qwen4_mtp_.gdn_save_qkvz[l], 0,
                                   static_cast<std::size_t>(seq_q) * qkvz_cols * sizeof(float));
            (void)adev.copy_buffer(as, *ba_buf, 0, *qwen4_mtp_.gdn_save_ba[l], 0,
                                   static_cast<std::size_t>(seq_q) * ba_cols * sizeof(float));
            if (a_sep_buf && l < qwen4_mtp_.gdn_save_a.size() && qwen4_mtp_.gdn_save_a[l]) {
                (void)adev.copy_buffer(as, *a_sep_buf, 0, *qwen4_mtp_.gdn_save_a[l], 0,
                                       static_cast<std::size_t>(seq_q) * nv * sizeof(float));
            }
        }
        const GdnGpuParams gp{
            .seq_len = seq_q, .conv_dim = conv_d, .conv_kernel = lw.gdn_state.conv_kernel,
            .n_k_heads = nk, .n_v_heads = nv, .head_k_dim = hk, .head_v_dim = hv,
            .qkvz_stride = qkvz_cols, .ba_stride = ba_cols,
            .norm_eps = cfg_.rms_norm_eps,
            .a_is_neg_exp = lw.gdn_a_is_neg_exp,
            .sigmoid_gate = cfg_.gdn_sigmoid_gate,
            .tiled_v_heads = cfg_.gdn_tiled_v_heads,
            .householder_count = R,
            .decay_min = cfg_.gdn_decay_min,
            .gate_before_norm = cfg_.gdn_gate_before_norm,
        };
        Status gdn_st = adev.op_gdn_step(
            as, **qkvz_or, z_sep_buf.get(), *ba_buf, a_sep_buf.get(),
            *lw.gdn_conv_w_dev, lw.gdn_a_log_dev.get(), lw.gdn_dt_bias_dev.get(),
            lw.gdn_norm_w_dev.get(), *lw.gdn_conv_state_dev, *lw.gdn_ssm_state_dev,
            **gdn_o_or, gp);
        if (gdn_st.is_ok()) ran_on_device = true;
    }

    if (!ran_on_device) {
        static thread_local std::vector<float> tl_qkvz, tl_z, tl_ba, tl_a, tl_out;
        GdnStepInputs gin{};
        gin.seq_len = seq_q;
        if (has_merged_qkvz) {
            const std::size_t need = static_cast<std::size_t>(seq_q) * qkvz_cols;
            if (tl_qkvz.size() < need) tl_qkvz.resize(need);
            if (!(st = adev.copy_from_device(tl_qkvz.data(), **qkvz_or, 0, need * sizeof(float)))) return st;
            gin.qkv        = tl_qkvz.data();
            gin.qkv_stride = qkvz_cols;
            gin.z_gate     = tl_qkvz.data() + conv_d;
            gin.z_stride   = qkvz_cols;
        } else {
            const std::size_t need_qkv = static_cast<std::size_t>(seq_q) * conv_d;
            if (tl_qkvz.size() < need_qkv) tl_qkvz.resize(need_qkv);
            if (!(st = adev.copy_from_device(tl_qkvz.data(), **qkvz_or, 0, need_qkv * sizeof(float)))) return st;
            gin.qkv = tl_qkvz.data();
            if (z_sep_buf) {
                const std::size_t need_z = static_cast<std::size_t>(seq_q) * v_dim;
                if (tl_z.size() < need_z) tl_z.resize(need_z);
                if (!(st = adev.copy_from_device(tl_z.data(), *z_sep_buf, 0, need_z * sizeof(float)))) return st;
                gin.z_gate = tl_z.data();
            }
        }

        if (has_merged_ba) {
            const std::size_t need_ba = static_cast<std::size_t>(seq_q) * ba_cols;
            if (tl_ba.size() < need_ba) tl_ba.resize(need_ba);
            if (!(st = adev.copy_from_device(tl_ba.data(), *ba_buf, 0, need_ba * sizeof(float)))) return st;
            gin.beta_in      = tl_ba.data();
            gin.beta_stride  = ba_cols;
            gin.alpha        = tl_ba.data() + nv;
            gin.alpha_stride = ba_cols;
        } else {
            if (ba_buf) {
                const std::size_t need_b = static_cast<std::size_t>(seq_q) * R * nv;
                if (tl_ba.size() < need_b) tl_ba.resize(need_b);
                if (!(st = adev.copy_from_device(tl_ba.data(), *ba_buf, 0, need_b * sizeof(float)))) return st;
                gin.beta_in = tl_ba.data();
            }
            if (a_sep_buf) {
                const uint32_t a_cols = lw.gdn_is_kda ? (nv * hk) : nv;
                const std::size_t need_a = static_cast<std::size_t>(seq_q) * a_cols;
                if (tl_a.size() < need_a) tl_a.resize(need_a);
                if (!(st = adev.copy_from_device(tl_a.data(), *a_sep_buf, 0, need_a * sizeof(float)))) return st;
                gin.alpha = tl_a.data();
            }
        }

        const std::size_t out_elems = static_cast<std::size_t>(seq_q) * v_dim;
        if (tl_out.size() < out_elems) tl_out.resize(out_elems);
        gin.conv_weight = lw.gdn_conv_w.empty() ? nullptr : lw.gdn_conv_w.data();
        gin.conv_bias   = lw.gdn_conv_b.empty() ? nullptr : lw.gdn_conv_b.data();
        gin.a_log       = lw.gdn_a_log.empty() ? nullptr : lw.gdn_a_log.data();
        gin.dt_bias     = lw.gdn_dt_bias.empty() ? nullptr : lw.gdn_dt_bias.data();
        gin.a_is_neg_exp = lw.gdn_a_is_neg_exp;
        gin.norm_weight = lw.gdn_norm_w.empty() ? nullptr : lw.gdn_norm_w.data();
        gin.norm_eps    = cfg_.rms_norm_eps;
        gin.sigmoid_gate = cfg_.gdn_sigmoid_gate;
        gin.tiled_v_heads = cfg_.gdn_tiled_v_heads;
        gin.householder_count = R;
        gin.decay_min = cfg_.gdn_decay_min;
        gin.gate_before_norm = cfg_.gdn_gate_before_norm;
        gin.channel_wise_decay = lw.gdn_is_kda;
        gin.dt_bias_per_channel = lw.gdn_is_kda && (lw.gdn_dt_bias.size() >= static_cast<std::size_t>(nv) * hk);
        gdn_step_f32(lw.gdn_state, gin, tl_out.data());

        if (!(st = adev.copy_to_device(**gdn_o_or, 0, tl_out.data(), out_elems * sizeof(float)))) return st;
    }
    prof.mark(adev, prof.gdn_step_ms);
    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, **gdn_o_or, lw.gdn_out, proj_out,
                          seq_q, H, v_dim))) return st;
    prof.mark(adev, prof.gdn_out_ms);
    return Status::ok();
}

Status TransformerModel::run_layer_mla(uint32_t l, uint32_t app, uint32_t kv_slot, LayerWeights& lw,
                                       Device& adev, DeviceScratch& asc, Buffer& norm_buf, Buffer& proj_out,
                                       uint32_t seq_q, uint32_t pos_offset,
                                       const std::vector<uint32_t>& phys_first_app,
                                       std::vector<std::vector<std::vector<uint32_t>>>& dsa_app_sel) {
    Status st;
    Stream& as = adev.default_stream();
    const uint32_t H = cfg_.hidden_size;
    const uint32_t Q_dim = cfg_.num_heads * cfg_.head_dim;
    // DeepSeek-V2/V3/R1/V3.1/V3.2/V4.1 / Kimi-K2/K3 / GLM-4.5-Lite/5/5.3/5.4 Multi-Head Latent Attention (MLA):
    // Persistent scratch, YaRN RoPE + mscale_all_dim, CSA2 kv_source/IndexShare, DSA, & Kimi-K3 Gated MLA.
    const uint32_t nope_d = cfg_.qk_nope_head_dim;
    const uint32_t rope_d = cfg_.qk_rope_head_dim;
    const uint32_t v_d = cfg_.v_head_dim;
    const uint32_t qk_d = nope_d + rope_d;  // == cfg_.head_dim
    const std::size_t q_bytes = static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float);

    auto q_buf_or = ensure_scratch(adev, asc.q, q_bytes);
    if (!q_buf_or) return q_buf_or.status();
    BufferPtr q_buf = *q_buf_or;
    BufferPtr q_lat_saved;
    if (lw.wq_a.buf) {
        const std::size_t ql_bytes = static_cast<std::size_t>(seq_q) * cfg_.q_lora_rank * sizeof(float);
        auto q_lat_or = ensure_scratch(adev, asc.gate, ql_bytes);
        if (!q_lat_or) return q_lat_or.status();
        BufferPtr q_lat = *q_lat_or;
        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wq_a, *q_lat,
                              seq_q, cfg_.q_lora_rank, H))) return st;
        if (lw.q_a_norm.buf) {
            auto q_lat_n_or = ensure_scratch(adev, asc.up, ql_bytes);
            if (!q_lat_n_or) return q_lat_n_or.status();
            if (!(st = adev.op_rmsnorm(as, *q_lat, *lw.q_a_norm.buf, **q_lat_n_or,
                                       {.rows = seq_q, .cols = cfg_.q_lora_rank, .eps = cfg_.rms_norm_eps}))) return st;
            q_lat = *q_lat_n_or;
        }
        q_lat_saved = q_lat;
        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *q_lat, lw.wq_b, *q_buf,
                              seq_q, Q_dim, cfg_.q_lora_rank))) return st;
    } else {
        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wq, *q_buf,
                              seq_q, Q_dim, H))) return st;
    }

    std::vector<float> q_host(static_cast<std::size_t>(seq_q) * Q_dim);
    if (!(st = adev.copy_from_device(q_host.data(), *q_buf, 0, q_bytes))) return st;
    std::vector<float> q_pe_host(static_cast<std::size_t>(seq_q) * cfg_.num_heads * rope_d);
    for (uint32_t t = 0; t < seq_q; ++t) {
        for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
            const float* qh = q_host.data() + (static_cast<std::size_t>(t) * cfg_.num_heads + h) * qk_d;
            std::memcpy(q_pe_host.data() + (static_cast<std::size_t>(t) * cfg_.num_heads + h) * rope_d,
                        qh + nope_d, rope_d * sizeof(float));
        }
    }
    arch_apply_rope_yarn_f32(q_pe_host.data(), seq_q, cfg_.num_heads, rope_d, rope_d, pos_offset,
                             cfg_.rope_theta, cfg_.rope_neox, cfg_.rope_yarn_factor,
                             cfg_.rope_orig_max_seq_len, cfg_.rope_yarn_beta_fast, cfg_.rope_yarn_beta_slow,
                             cfg_.rope_yarn_mscale, cfg_.rope_yarn_mscale_all_dim);
    for (uint32_t t = 0; t < seq_q; ++t) {
        for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
            const std::size_t h_idx = static_cast<std::size_t>(t) * cfg_.num_heads + h;
            std::memcpy(q_host.data() + h_idx * qk_d + nope_d,
                        q_pe_host.data() + h_idx * rope_d, rope_d * sizeof(float));
        }
    }
    auto attn_out_or = ensure_scratch(adev, asc.attn_out, q_bytes);
    if (!attn_out_or) return Status::out_of_memory("MLA scratch failed");
    BufferPtr attn_out = *attn_out_or;
    if (!(st = adev.copy_to_device(*q_buf, 0, q_host.data(), q_bytes))) return st;

    if (lw.has_own_kv && lw.wkv_a.buf) {
        const uint32_t kv_a_dim = cfg_.kv_lora_rank + rope_d;
        const std::size_t kva_bytes = static_cast<std::size_t>(seq_q) * kv_a_dim * sizeof(float);
        auto kv_a_or = ensure_scratch(adev, asc.k, kva_bytes);
        if (!kv_a_or) return kv_a_or.status();
        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wkv_a, **kv_a_or,
                              seq_q, kv_a_dim, H))) return st;

        std::vector<float> kv_a_host(static_cast<std::size_t>(seq_q) * kv_a_dim);
        if (!(st = adev.copy_from_device(kv_a_host.data(), **kv_a_or, 0, kva_bytes))) return st;

        std::vector<float> c_kv_host(static_cast<std::size_t>(seq_q) * cfg_.kv_lora_rank);
        std::vector<float> k_pe_host(static_cast<std::size_t>(seq_q) * rope_d);
        for (uint32_t t = 0; t < seq_q; ++t) {
            const float* row = kv_a_host.data() + static_cast<std::size_t>(t) * kv_a_dim;
            std::memcpy(c_kv_host.data() + static_cast<std::size_t>(t) * cfg_.kv_lora_rank,
                        row, cfg_.kv_lora_rank * sizeof(float));
            std::memcpy(k_pe_host.data() + static_cast<std::size_t>(t) * rope_d,
                        row + cfg_.kv_lora_rank, rope_d * sizeof(float));
        }

        const std::size_t ckv_bytes = c_kv_host.size() * sizeof(float);
        auto c_kv_or = ensure_scratch(adev, asc.v, ckv_bytes);
        if (!c_kv_or) return c_kv_or.status();
        BufferPtr c_kv_buf = *c_kv_or;
        if (!(st = adev.copy_to_device(*c_kv_buf, 0, c_kv_host.data(), ckv_bytes))) return st;
        if (lw.kv_a_norm.buf) {
            auto c_kv_n_or = ensure_scratch(adev, asc.act, ckv_bytes);
            if (!c_kv_n_or) return c_kv_n_or.status();
            if (!(st = adev.op_rmsnorm(as, *c_kv_buf, *lw.kv_a_norm.buf, **c_kv_n_or,
                                       {.rows = seq_q, .cols = cfg_.kv_lora_rank, .eps = cfg_.rms_norm_eps}))) return st;
            c_kv_buf = *c_kv_n_or;
        }

        const uint32_t kv_b_dim = cfg_.num_heads * (nope_d + v_d);
        const std::size_t kvb_bytes = static_cast<std::size_t>(seq_q) * kv_b_dim * sizeof(float);
        auto kv_b_or = ensure_scratch(adev, asc.gdn_qkvz, kvb_bytes);
        if (!kv_b_or) return kv_b_or.status();
        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *c_kv_buf, lw.wkv_b, **kv_b_or,
                              seq_q, kv_b_dim, cfg_.kv_lora_rank))) return st;

        std::vector<float> kv_b_host(static_cast<std::size_t>(seq_q) * kv_b_dim);
        if (!(st = adev.copy_from_device(kv_b_host.data(), **kv_b_or, 0, kvb_bytes))) return st;

        arch_apply_rope_yarn_f32(k_pe_host.data(), seq_q, 1u, rope_d, rope_d, pos_offset,
                                 cfg_.rope_theta, cfg_.rope_neox, cfg_.rope_yarn_factor,
                                 cfg_.rope_orig_max_seq_len, cfg_.rope_yarn_beta_fast, cfg_.rope_yarn_beta_slow,
                                 cfg_.rope_yarn_mscale, cfg_.rope_yarn_mscale_all_dim);

        std::vector<float> k_full(static_cast<std::size_t>(seq_q) * Q_dim, 0.0f);
        std::vector<float> v_full(static_cast<std::size_t>(seq_q) * Q_dim, 0.0f);
        for (uint32_t t = 0; t < seq_q; ++t) {
            const float* kpe = k_pe_host.data() + static_cast<std::size_t>(t) * rope_d;
            for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
                const std::size_t h_idx = static_cast<std::size_t>(t) * cfg_.num_heads + h;
                const float* kv_h = kv_b_host.data() + h_idx * (nope_d + v_d);
                std::memcpy(k_full.data() + h_idx * qk_d, kv_h, nope_d * sizeof(float));
                std::memcpy(k_full.data() + h_idx * qk_d + nope_d, kpe, rope_d * sizeof(float));
                std::memcpy(v_full.data() + h_idx * qk_d, kv_h + nope_d,
                            std::min(v_d, qk_d) * sizeof(float));
            }
        }
        auto k_ready_or = ensure_scratch(adev, asc.k, q_bytes);
        auto v_ready_or = ensure_scratch(adev, asc.v, q_bytes);
        if (!k_ready_or || !v_ready_or) return Status::out_of_memory("MLA KV scratch failed");
        if (!(st = adev.copy_to_device(**k_ready_or, 0, k_full.data(), q_bytes))) return st;
        if (!(st = adev.copy_to_device(**v_ready_or, 0, v_full.data(), q_bytes))) return st;
        if (!(st = kv_cache_.append(kv_slot, pos_offset, seq_q, **k_ready_or, **v_ready_or))) return st;
    }
    const uint32_t seq_kv = pos_offset + seq_q;
    const float mla_scale = cfg_.mla_attn_scale();

    // Determine IndexShare source (cross-layer DeepSeek-V4.1/GLM-5.3 OR cross-loop GLM-5.4)
    const uint32_t idx_src_phys = cfg_.layer_index_src(l);
    uint32_t idx_share_app = app;
    if (cfg_.index_share_across_loops && app != phys_first_app[l] && !dsa_app_sel[phys_first_app[l]].empty()) {
        idx_share_app = phys_first_app[l];
    } else if (idx_src_phys != l && idx_src_phys < phys_first_app.size() &&
               phys_first_app[idx_src_phys] < app && !dsa_app_sel[phys_first_app[idx_src_phys]].empty()) {
        idx_share_app = phys_first_app[idx_src_phys];
    }

    bool dsa_sparse_done = false;
    const bool can_run_dsa = (lw.dsa_idx.active && q_lat_saved && idx_share_app == app);
    const bool can_reuse_dsa = (idx_share_app != app && !dsa_app_sel[idx_share_app].empty());
    if (can_run_dsa) {
        const uint32_t inh = cfg_.indexer_head_count;
        const uint32_t ihd = cfg_.indexer_head_dim;
        const uint32_t itk = cfg_.indexer_top_k;
        const std::size_t qi_b = static_cast<std::size_t>(seq_q) * inh * ihd * sizeof(float);
        const std::size_t ki_b = static_cast<std::size_t>(seq_q) * ihd * sizeof(float);
        const std::size_t wi_b = static_cast<std::size_t>(seq_q) * inh * sizeof(float);
        auto qi_or = ensure_scratch(adev, asc.gdn_out, qi_b);
        auto ki_or = ensure_scratch(adev, asc.gdn_ba, ki_b);
        auto wi_or = ensure_scratch(adev, asc.act, wi_b);
        if (!qi_or || !ki_or || !wi_or) return Status::out_of_memory("DSA indexer scratch failed");
        if (!(st = adev.op_gemm(as, *q_lat_saved, *lw.dsa_idx.wq_b.buf, **qi_or,
                                {.M = seq_q, .N = inh * ihd, .K = cfg_.q_lora_rank, .trans_b = true, .b_dtype = lw.dsa_idx.wq_b.dtype}))) return st;
        if (!(st = adev.op_gemm(as, norm_buf, *lw.dsa_idx.wk.buf, **ki_or,
                                {.M = seq_q, .N = ihd, .K = H, .trans_b = true, .b_dtype = lw.dsa_idx.wk.dtype}))) return st;
        if (!(st = adev.op_gemm(as, norm_buf, *lw.dsa_idx.weights_proj.buf, **wi_or,
                                {.M = seq_q, .N = inh, .K = H, .trans_b = true, .b_dtype = lw.dsa_idx.weights_proj.dtype}))) return st;
        std::vector<float> qi_h(static_cast<std::size_t>(seq_q) * inh * ihd);
        std::vector<float> ki_h(static_cast<std::size_t>(seq_q) * ihd);
        std::vector<float> wi_h(static_cast<std::size_t>(seq_q) * inh);
        if (!(st = adev.copy_from_device(qi_h.data(), **qi_or, 0, qi_b))) return st;
        if (!(st = adev.copy_from_device(ki_h.data(), **ki_or, 0, ki_b))) return st;
        if (!(st = adev.copy_from_device(wi_h.data(), **wi_or, 0, wi_b))) return st;
        if (!lw.dsa_idx.k_norm_w.empty()) {
            arch_layernorm_f32_rows(ki_h.data(), lw.dsa_idx.k_norm_w.data(),
                                    lw.dsa_idx.k_norm_b.empty() ? nullptr : lw.dsa_idx.k_norm_b.data(),
                                    ki_h.data(), seq_q, ihd, cfg_.layer_norm_eps);
        }
        const uint32_t idx_rdim = std::min(rope_d, ihd);
        arch_apply_rope_yarn_f32(qi_h.data(), seq_q, inh, ihd, idx_rdim, pos_offset,
                                 cfg_.rope_theta, cfg_.rope_neox, cfg_.rope_yarn_factor,
                                 cfg_.rope_orig_max_seq_len, cfg_.rope_yarn_beta_fast, cfg_.rope_yarn_beta_slow,
                                 cfg_.rope_yarn_mscale, cfg_.rope_yarn_mscale_all_dim);
        arch_apply_rope_yarn_f32(ki_h.data(), seq_q, 1u, ihd, idx_rdim, pos_offset,
                                 cfg_.rope_theta, cfg_.rope_neox, cfg_.rope_yarn_factor,
                                 cfg_.rope_orig_max_seq_len, cfg_.rope_yarn_beta_fast, cfg_.rope_yarn_beta_slow,
                                 cfg_.rope_yarn_mscale, cfg_.rope_yarn_mscale_all_dim);
        auto& kc_slot = (app < dsa_app_k_caches_.size() && !dsa_app_k_caches_[app].empty())
                            ? dsa_app_k_caches_[app] : lw.dsa_idx.k_cache;
        if (kc_slot.size() < static_cast<std::size_t>(seq_kv) * ihd) {
            kc_slot.resize(static_cast<std::size_t>(seq_kv) * ihd, 0.0f);
        }
        std::memcpy(kc_slot.data() + static_cast<std::size_t>(pos_offset) * ihd, ki_h.data(), ki_b);

        dsa_app_sel[app].resize(seq_q);
        for (uint32_t t = 0; t < seq_q; ++t) {
            arch_dsa_select_tokens_f32(
                qi_h.data() + static_cast<std::size_t>(t) * inh * ihd,
                wi_h.data() + static_cast<std::size_t>(t) * inh,
                kc_slot.data(), pos_offset + t, inh, ihd, itk,
                cfg_.indexer_local_window, cfg_.indexer_candidate_block_size,
                cfg_.indexer_candidate_topk_blocks, dsa_app_sel[app][t]);
        }
    }
    if ((can_run_dsa || can_reuse_dsa) && kv_cache_.layer_kv_dtype(l) == KVDType::F32) {
        const auto& sel_all = dsa_app_sel[idx_share_app];
        bool any_sparse = false;
        for (uint32_t t = 0; t < seq_q && t < sel_all.size(); ++t) {
            if (sel_all[t].size() < pos_offset + t + 1u) { any_sparse = true; break; }
        }
        if (any_sparse) {
            const std::size_t kv_tot = static_cast<std::size_t>(seq_kv) * Q_dim;
            std::vector<float> k_all(kv_tot), v_all(kv_tot);
            if (!(st = adev.copy_from_device(k_all.data(), kv_cache_.k_buffer(kv_slot), 0, kv_tot * sizeof(float)))) return st;
            if (!(st = adev.copy_from_device(v_all.data(), kv_cache_.v_buffer(kv_slot), 0, kv_tot * sizeof(float)))) return st;
            std::vector<float> ao_sparse(static_cast<std::size_t>(seq_q) * Q_dim, 0.0f);
            std::vector<float> logits_buf;
            for (uint32_t t = 0; t < seq_q; ++t) {
                const auto& sel = sel_all[t];
                const uint32_t ns = static_cast<uint32_t>(sel.size());
                logits_buf.resize(ns);
                for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
                    const float* qh = q_host.data() + (static_cast<std::size_t>(t) * cfg_.num_heads + h) * qk_d;
                    float mx = -3.402823466e+38f;
                    for (uint32_t si = 0; si < ns; ++si) {
                        const float* kh = k_all.data() + (static_cast<std::size_t>(sel[si]) * cfg_.num_heads + h) * qk_d;
                        float dp = 0.0f;
                        for (uint32_t d = 0; d < qk_d; ++d) dp += qh[d] * kh[d];
                        dp *= mla_scale;
                        logits_buf[si] = dp;
                        if (dp > mx) mx = dp;
                    }
                    float es = 0.0f;
                    for (uint32_t si = 0; si < ns; ++si) { logits_buf[si] = std::exp(logits_buf[si] - mx); es += logits_buf[si]; }
                    const float inv_e = 1.0f / std::max(es, 1e-12f);
                    float* oh = ao_sparse.data() + (static_cast<std::size_t>(t) * cfg_.num_heads + h) * qk_d;
                    for (uint32_t si = 0; si < ns; ++si) {
                        const float pr = logits_buf[si] * inv_e;
                        const float* vh = v_all.data() + (static_cast<std::size_t>(sel[si]) * cfg_.num_heads + h) * qk_d;
                        for (uint32_t d = 0; d < std::min(v_d, qk_d); ++d) oh[d] += pr * vh[d];
                    }
                }
            }
            if (!(st = adev.copy_to_device(*attn_out, 0, ao_sparse.data(), q_bytes))) return st;
            dsa_sparse_done = true;
        }
    }

    if (!dsa_sparse_done) {
        if (!(st = adev.op_attention(as, *q_buf, kv_cache_.k_buffer(kv_slot), kv_cache_.v_buffer(kv_slot), *attn_out,
                                     {.seq_q = seq_q, .seq_kv = seq_kv,
                                      .n_heads = cfg_.num_heads, .n_kv_heads = cfg_.num_heads,
                                      .head_dim = qk_d, .pos_offset = pos_offset,
                                      .scale = mla_scale, .causal = true,
                                      .sliding_window = cfg_.layer_window(l),
                                      .logit_softcap = cfg_.attn_logit_softcapping,
                                      .kv_dtype = kv_cache_.layer_kv_dtype(l)}))) return st;
    }

    const uint32_t mla_o_cols = cfg_.num_heads * v_d;
    BufferPtr mla_o_in = attn_out;
    if (v_d != qk_d) {
        std::vector<float> ao_host(static_cast<std::size_t>(seq_q) * Q_dim);
        if (!(st = adev.copy_from_device(ao_host.data(), *attn_out, 0, q_bytes))) return st;
        std::vector<float> ao_packed(static_cast<std::size_t>(seq_q) * mla_o_cols);
        for (uint32_t t = 0; t < seq_q; ++t) {
            for (uint32_t h = 0; h < cfg_.num_heads; ++h) {
                const std::size_t h_idx = static_cast<std::size_t>(t) * cfg_.num_heads + h;
                std::memcpy(ao_packed.data() + h_idx * v_d,
                            ao_host.data() + h_idx * qk_d, v_d * sizeof(float));
            }
        }
        const std::size_t aov_b = ao_packed.size() * sizeof(float);
        auto ao_v_or = ensure_scratch(adev, asc.q, aov_b);
        if (!ao_v_or) return ao_v_or.status();
        if (!(st = adev.copy_to_device(**ao_v_or, 0, ao_packed.data(), aov_b))) return st;
        mla_o_in = *ao_v_or;
    }
    if (lw.attn_gate.buf) {
        const std::size_t og_b = static_cast<std::size_t>(seq_q) * mla_o_cols * sizeof(float);
        auto og_or = ensure_scratch(adev, asc.q_gate, og_b);
        if (!og_or) return og_or.status();
        if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.attn_gate, **og_or,
                              seq_q, mla_o_cols, H))) return st;
        if (!(st = run_sigmoid_mul_or_host(adev, as, **og_or, *mla_o_in, seq_q, mla_o_cols))) return st;
    }
    if (!(st = run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *mla_o_in, lw.wo, proj_out,
                          seq_q, H, mla_o_cols))) return st;
    return Status::ok();
}

struct StandardAttnRunner {
    TransformerModel& self;
    const ModelConfig& cfg;
    uint32_t l;
    uint32_t kv_slot;
    TransformerModel::LayerWeights& lw;
    Device& adev;
    Stream& as;
    TransformerModel::DeviceScratch& asc;
    Buffer& norm_buf;
    Buffer& proj_out;
    uint32_t seq_q;
    uint32_t pos_offset;
    const std::vector<std::pair<uint32_t, uint32_t>>& mm_bidir_spans;
    TransformerModel::TrunkProfile& prof;
    const Buffer* h_in_buf = nullptr;

    uint32_t H = 0u;
    uint32_t layer_hd = 0u;
    uint32_t Q_dim = 0u;
    uint32_t layer_kvh = 0u;
    uint32_t layer_kv_dim = 0u;
    uint32_t layer_rdim = 0u;
    bool has_sep_gate = false;
    bool has_any_gate = false;
    bool gpu_attn_done = false;
    bool gpu_wo_done = false;

    BufferPtr q_buf, k_buf, v_buf, attn_out, q_gate_buf;

    StandardAttnRunner(TransformerModel& s, uint32_t layer_idx, uint32_t kv_s,
                       TransformerModel::LayerWeights& weights, Device& dev,
                       TransformerModel::DeviceScratch& scratch,
                       Buffer& norm, Buffer& out, uint32_t sq, uint32_t pos,
                       const std::vector<std::pair<uint32_t, uint32_t>>& bidir,
                       TransformerModel::TrunkProfile& profile,
                       const Buffer* h_in = nullptr)
        : self(s), cfg(s.cfg_), l(layer_idx), kv_slot(kv_s), lw(weights),
          adev(dev), as(dev.default_stream()), asc(scratch),
          norm_buf(norm), proj_out(out), seq_q(sq), pos_offset(pos),
          mm_bidir_spans(bidir), prof(profile), h_in_buf(h_in),
          H(cfg.hidden_size),
          layer_hd((lw.layer_head_dim > 0u) ? lw.layer_head_dim : cfg.head_dim),
          Q_dim(cfg.num_heads * layer_hd),
          layer_kvh(cfg.layer_num_kv_heads(l)),
          layer_kv_dim(layer_kvh * layer_hd),
          layer_rdim(cfg.layer_rdim(l)),
          has_sep_gate(lw.attn_gate.buf != nullptr),
          has_any_gate(lw.attn_has_output_gate || has_sep_gate) {}

    Status alloc_scratch() {
        // Alias attention scratch into dead GDN buffers (saves 25-69 MiB VRAM on hybrid GDN/Attn models):
        // - Non-gated (NemoChonk): q -> asc.gdn_qkvz, attn_out -> asc.gdn_out
        // - Gated (Qwen4 / Muse Glimmer): q -> asc.q, gate -> asc.gdn_out, attn_out -> asc.gdn_qkvz
        auto& q_slot = has_any_gate ? asc.q : asc.gdn_qkvz;
        auto q_buf_or = self.ensure_scratch(adev, q_slot, static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
        auto k_buf_or = self.ensure_scratch(adev, asc.k, static_cast<std::size_t>(seq_q) * layer_kv_dim * sizeof(float));
        auto v_buf_or = self.ensure_scratch(adev, asc.v, static_cast<std::size_t>(seq_q) * layer_kv_dim * sizeof(float));
        auto& ao_slot = has_any_gate ? asc.gdn_qkvz : asc.gdn_out;
        const std::size_t ao_need = lw.attn_has_output_gate
            ? (static_cast<std::size_t>(seq_q) * 2u * Q_dim * sizeof(float))
            : (static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
        auto attn_out_or = self.ensure_scratch(adev, ao_slot, ao_need);
        if (!q_buf_or || !k_buf_or || !v_buf_or || !attn_out_or) {
            return Status::out_of_memory("attention scratch allocation failed");
        }
        q_buf = *q_buf_or;
        k_buf = *k_buf_or;
        v_buf = *v_buf_or;
        attn_out = *attn_out_or;
        return Status::ok();
    }

    static bool ensure_gpu_buf(Device& gdev, BufferPtr& slot, std::size_t bytes) {
        if (slot && slot->size_bytes() >= bytes) return true;
        slot.reset();
        auto b = gdev.allocate(bytes, MemDomain::DeviceLocal);
        if (!b) return false;
        slot = std::move(*b);
        return true;
    }

    bool try_stream_qkv_gpu() {
        // Double-buffered PCIe -> GPU Tensor Core QKV prefill streaming (1 norm upload, overlapped H2D+GEMM)
        Device& gdev = *self.dense_prefill_gpu_;
        Stream& gs = gdev.default_stream();
        auto& gsc = self.scratch_for(gdev);
        const std::size_t a_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);
        const std::size_t q_bytes = static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float);
        const std::size_t kv_bytes = static_cast<std::size_t>(seq_q) * layer_kv_dim * sizeof(float);
        std::size_t max_w = lw.wq.buf->size_bytes();
        if (lw.has_own_kv) {
            max_w = std::max(max_w, lw.wk.buf->size_bytes());
            if (!lw.attn_k_eq_v) max_w = std::max(max_w, lw.wv.buf->size_bytes());
        }
        const std::size_t max_out = std::max(q_bytes, lw.has_own_kv ? kv_bytes : 0u);
        std::size_t need_new = 0u;
        if (!gsc.norm || gsc.norm->size_bytes() < a_bytes) need_new += a_bytes;
        if (!gsc.q    || gsc.q->size_bytes()    < max_out) need_new += max_out;
        if (!self.dense_stream_stage_[0] || self.dense_stream_stage_[0]->size_bytes() < max_w) need_new += max_w;
        const bool want_db = lw.has_own_kv;
        const uint64_t free_vram = (need_new > 0u || (want_db && (!self.dense_stream_stage_[1] || self.dense_stream_stage_[1]->size_bytes() < max_w)))
                                       ? gdev.query_free_mem_bytes() : (1ull << 40);
        constexpr uint64_t kHeadroom = 128ull << 20;
        if (free_vram < need_new + kHeadroom) return false;
        if (!ensure_gpu_buf(gdev, gsc.norm, a_bytes) ||
            !ensure_gpu_buf(gdev, gsc.q, max_out) ||
            !ensure_gpu_buf(gdev, self.dense_stream_stage_[0], max_w)) {
            return false;
        }
        bool use_db = false;
        if (want_db) {
            if (self.dense_stream_stage_[1] && self.dense_stream_stage_[1]->size_bytes() >= max_w) {
                use_db = true;
            } else if (gdev.query_free_mem_bytes() >= max_w + kHeadroom) {
                use_db = ensure_gpu_buf(gdev, self.dense_stream_stage_[1], max_w);
            }
        }
        const bool p_q = self.pin_dense_host_once(gdev, lw.wq.buf->host_ptr(), lw.wq.buf->size_bytes());
        const bool p_k = lw.has_own_kv ? self.pin_dense_host_once(gdev, lw.wk.buf->host_ptr(), lw.wk.buf->size_bytes()) : false;
        const bool p_v = (lw.has_own_kv && !lw.attn_k_eq_v) ? self.pin_dense_host_once(gdev, lw.wv.buf->host_ptr(), lw.wv.buf->size_bytes()) : false;
        Status gst = gdev.copy_to_device_async(gs, *gsc.norm, 0u, norm_buf.host_ptr(), a_bytes);
        if (gst) gst = gdev.copy_to_device_bg_async(*self.dense_stream_stage_[0], 0u, lw.wq.buf->host_ptr(), lw.wq.buf->size_bytes(), 0u, p_q);
        if (gst && lw.has_own_kv && use_db) {
            gst = gdev.copy_to_device_bg_async(*self.dense_stream_stage_[1], 0u, lw.wk.buf->host_ptr(), lw.wk.buf->size_bytes(), 1u, p_k);
        }
        if (gst) gst = gdev.wait_bg_copy_on_stream(gs, 0u);
        if (gst) gst = gdev.op_gemm(gs, *gsc.norm, *self.dense_stream_stage_[0], *gsc.q,
                                    {.M = seq_q, .N = Q_dim, .K = H, .trans_b = true,
                                     .alpha = lw.wq.tensor_scale, .b_dtype = lw.wq.dtype,
                                     .nvfp4_uniform_d = self.query_dense_nvfp4_uniform_d(lw.wq)});
        if (gst && lw.has_own_kv && !lw.attn_k_eq_v && use_db) {
            // Stage V into slot 0 while Q finishes & copies back
            gst = gdev.record_compute_event(gs, 0u);
            if (gst) gst = gdev.wait_compute_event_on_bg(0u);
            if (gst) gst = gdev.copy_to_device_bg_async(*self.dense_stream_stage_[0], 0u, lw.wv.buf->host_ptr(), lw.wv.buf->size_bytes(), 0u, p_v);
        }
        if (gst) gst = gdev.copy_from_device(q_buf->host_ptr(), *gsc.q, 0u, q_bytes);
        if (gst && lw.has_own_kv) {
            const uint32_t k_slot = use_db ? 1u : 0u;
            if (!use_db) {
                gst = gdev.copy_to_device_bg_async(*self.dense_stream_stage_[0], 0u, lw.wk.buf->host_ptr(), lw.wk.buf->size_bytes(), 0u, p_k);
            }
            if (gst) gst = gdev.wait_bg_copy_on_stream(gs, k_slot);
            if (gst) gst = gdev.op_gemm(gs, *gsc.norm, *self.dense_stream_stage_[k_slot], *gsc.q,
                                        {.M = seq_q, .N = layer_kv_dim, .K = H, .trans_b = true,
                                         .alpha = lw.wk.tensor_scale, .b_dtype = lw.wk.dtype,
                                         .reuse_a_preq = true,
                                         .nvfp4_uniform_d = self.query_dense_nvfp4_uniform_d(lw.wk)});
            if (gst) gst = gdev.copy_from_device(k_buf->host_ptr(), *gsc.q, 0u, kv_bytes);
            if (gst) {
                if (lw.attn_k_eq_v) {
                    v_buf = k_buf;
                } else {
                    if (!use_db) {
                        gst = gdev.copy_to_device_bg_async(*self.dense_stream_stage_[0], 0u, lw.wv.buf->host_ptr(), lw.wv.buf->size_bytes(), 0u, p_v);
                    }
                    if (gst) gst = gdev.wait_bg_copy_on_stream(gs, 0u);
                    if (gst) gst = gdev.op_gemm(gs, *gsc.norm, *self.dense_stream_stage_[0], *gsc.q,
                                                {.M = seq_q, .N = layer_kv_dim, .K = H, .trans_b = true,
                                                 .alpha = lw.wv.tensor_scale, .b_dtype = lw.wv.dtype,
                                                 .reuse_a_preq = true,
                                                 .nvfp4_uniform_d = self.query_dense_nvfp4_uniform_d(lw.wv)});
                    if (gst) gst = gdev.copy_from_device(v_buf->host_ptr(), *gsc.q, 0u, kv_bytes);
                }
            }
        }
        return gst.is_ok();
    }

    Status project_qkv() {
        Status st;
        const bool disable_multi = disable_multi_gemm_env();
        if (has_sep_gate) {
            auto g_or = self.ensure_scratch(adev, asc.gdn_out, static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
            if (!g_or) return Status::out_of_memory("separate attention gate scratch failed");
            q_gate_buf = *g_or;
            bool fused_qgkv = false;
            if (!lw.prefill_npu_dev && seq_q <= 6u &&
                lw.wq.dtype == lw.attn_gate.dtype && lw.wq.dtype == lw.wk.dtype && lw.wq.dtype == lw.wv.dtype &&
                (lw.wq.dtype == DType::NVFP4_SPLIT || lw.wq.dtype == DType::MXFP8)) {
                fused_qgkv = adev.op_fused_qkvg(as, norm_buf, *lw.wq.buf, lw.attn_gate.buf.get(), *lw.wk.buf, *lw.wv.buf,
                                                *q_buf, q_gate_buf.get(), *k_buf, *v_buf, seq_q,
                                                Q_dim, Q_dim, layer_kv_dim, layer_kv_dim, H,
                                                lw.wq.dtype, lw.wq.tensor_scale, lw.attn_gate.tensor_scale,
                                                lw.wk.tensor_scale, lw.wv.tensor_scale, true).is_ok();
            }
            if (!fused_qgkv && !disable_multi && !lw.prefill_npu_dev && !self.active_lora_ &&
                self.active_task_id_ < 0 && lw.attn_qkvg_cat && lw.attn_qkvg_count == 4u && seq_q >= 32u) {
                const uint32_t tot_n = Q_dim + Q_dim + layer_kv_dim + layer_kv_dim;
                const uint32_t m_pad = (seq_q + 15u) & ~15u;
                const bool f16_cat = !std::getenv("SI_CUDA_NVFP4_FFN_F16") || std::getenv("SI_CUDA_NVFP4_FFN_F16")[0] != '0';
                const std::size_t cat_b = static_cast<std::size_t>(m_pad) * tot_n * (f16_cat ? 2u : 4u);
                if (auto sc_or = self.ensure_scratch(adev, asc.gate, cat_b); sc_or.is_ok()) {
                    Buffer* outs4[4] = {q_buf.get(), q_gate_buf.get(), k_buf.get(), v_buf.get()};
                    const uint32_t ns4[4] = {Q_dim, Q_dim, layer_kv_dim, layer_kv_dim};
                    if (adev.op_fused_qkvg_cat_nvfp4(as, norm_buf, *lw.attn_qkvg_cat, **sc_or,
                                                     outs4, ns4, lw.attn_qkvg_rel, 4u, seq_q, H).is_ok()) {
                        fused_qgkv = true;
                    }
                }
            }
            if (!fused_qgkv && !disable_multi && !lw.prefill_npu_dev &&
                lw.wq.dtype == lw.attn_gate.dtype && lw.wq.dtype == lw.wk.dtype && lw.wq.dtype == lw.wv.dtype &&
                ((lw.wq.dtype == DType::NVFP4 && seq_q >= 1u) ||
                 (lw.wq.dtype == DType::Q8_0 && seq_q >= 1u && seq_q <= 12u))) {
                const Device::GemmMultiOut mouts[4] = {
                    {lw.wq.buf.get(),        q_buf.get(),      Q_dim,        0u, Q_dim,        lw.wq.dtype,        lw.wq.tensor_scale,        0.0f},
                    {lw.attn_gate.buf.get(), q_gate_buf.get(), Q_dim,        0u, Q_dim,        lw.attn_gate.dtype, lw.attn_gate.tensor_scale, 0.0f},
                    {lw.wk.buf.get(),        k_buf.get(),      layer_kv_dim, 0u, layer_kv_dim, lw.wk.dtype,        lw.wk.tensor_scale,        0.0f},
                    {lw.wv.buf.get(),        v_buf.get(),      layer_kv_dim, 0u, layer_kv_dim, lw.wv.dtype,        lw.wv.tensor_scale,        0.0f},
                };
                fused_qgkv = adev.op_gemm_multi(as, norm_buf, mouts, 4u, seq_q, H).is_ok();
            }
            if (!fused_qgkv) {
                if (!(st = self.run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wq, *q_buf, seq_q, Q_dim, H, false, QsGemmRole::Qkv))) return st;
                if (!(st = self.run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.attn_gate, *q_gate_buf, seq_q, Q_dim, H, /*reuse_a_preq=*/true, QsGemmRole::Qkv))) return st;
                if (!(st = self.run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wk, *k_buf, seq_q, layer_kv_dim, H, /*reuse_a_preq=*/true, QsGemmRole::Qkv))) return st;
                if (!(st = self.run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wv, *v_buf, seq_q, layer_kv_dim, H, /*reuse_a_preq=*/true, QsGemmRole::Qkv))) return st;
            }
        } else if (lw.attn_has_output_gate) {
            auto qg_or = self.ensure_scratch(adev, asc.gdn_qkvz, static_cast<std::size_t>(seq_q) * 2u * Q_dim * sizeof(float));
            auto g_or  = self.ensure_scratch(adev, asc.gdn_out, static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float));
            if (!qg_or || !g_or) return Status::out_of_memory("gated attention scratch failed");
            q_gate_buf = *g_or;
            if (!(st = self.run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wq, **qg_or, seq_q, 2u * Q_dim, H))) return st;
            const QGateSplitParams sp{.tokens = seq_q, .n_heads = cfg.num_heads, .head_dim = cfg.head_dim};
            if (!adev.op_q_gate_split(as, **qg_or, *q_buf, *q_gate_buf, sp).is_ok()) {
                std::vector<float> qg_h(static_cast<std::size_t>(seq_q) * 2u * Q_dim);
                std::vector<float> q_h(static_cast<std::size_t>(seq_q) * Q_dim);
                std::vector<float> g_h(static_cast<std::size_t>(seq_q) * Q_dim);
                if (!(st = adev.copy_from_device(qg_h.data(), **qg_or, 0, qg_h.size() * sizeof(float)))) return st;
                for (uint32_t t = 0u; t < seq_q; ++t) {
                    for (uint32_t h = 0u; h < cfg.num_heads; ++h) {
                        const std::size_t src = (static_cast<std::size_t>(t) * cfg.num_heads + h) * (2u * cfg.head_dim);
                        const std::size_t dst = (static_cast<std::size_t>(t) * cfg.num_heads + h) * cfg.head_dim;
                        std::memcpy(q_h.data() + dst, qg_h.data() + src, cfg.head_dim * sizeof(float));
                        std::memcpy(g_h.data() + dst, qg_h.data() + src + cfg.head_dim, cfg.head_dim * sizeof(float));
                    }
                }
                if (!(st = adev.copy_to_device(*q_buf, 0, q_h.data(), q_h.size() * sizeof(float)))) return st;
                if (!(st = adev.copy_to_device(*q_gate_buf, 0, g_h.data(), g_h.size() * sizeof(float)))) return st;
            }
        } else if (!lw.has_own_kv) {
            if (!(st = self.run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wq, *q_buf, seq_q, Q_dim, H))) return st;
        } else {
            const bool stream_qkv_gpu =
                (lw.wq.w8a8_act_mode == W8A8ActMode::None && lw.wk.w8a8_act_mode == W8A8ActMode::None &&
                 lw.wv.w8a8_act_mode == W8A8ActMode::None &&
                 adev.info().kind == DeviceKind::Cpu && self.dense_prefill_gpu_ != nullptr &&
                 seq_q >= dense_gpu_stream_min_m() && !self.active_lora_ &&
                 (H & 63u) == 0u && Q_dim >= 256u &&
                 dtype_supports_dense_gpu_stream(lw.wq.dtype) &&
                 lw.wq.buf && lw.wq.buf->host_ptr() && norm_buf.host_ptr() && q_buf->host_ptr() &&
                 (!lw.has_own_kv || (layer_kv_dim >= 256u && dtype_supports_dense_gpu_stream(lw.wk.dtype) &&
                                     lw.wk.buf && lw.wk.buf->host_ptr() && k_buf->host_ptr() &&
                                     (lw.attn_k_eq_v || (dtype_supports_dense_gpu_stream(lw.wv.dtype) &&
                                                         lw.wv.buf && lw.wv.buf->host_ptr() && v_buf->host_ptr())))));
            const bool use_npu_qkv = stream_qkv_gpu || !lw.has_own_kv || lw.attn_k_eq_v ||
                                     (lw.prefill_npu_dev && (seq_q >= lw.npu_prefill_thresh) &&
                                      (lw.wq.npu_buf || lw.wk.npu_buf || lw.wv.npu_buf));
            bool fused_qkv_done = stream_qkv_gpu && try_stream_qkv_gpu();
            if (!fused_qkv_done && !use_npu_qkv && self.active_task_id_ < 0) {
                if (!disable_multi && !self.active_lora_ && lw.has_own_kv && !lw.attn_k_eq_v &&
                    lw.attn_qkvg_cat && lw.attn_qkvg_count == 3u && seq_q >= 32u) {
                    const uint32_t tot_n = Q_dim + layer_kv_dim + layer_kv_dim;
                    const uint32_t m_pad = (seq_q + 15u) & ~15u;
                    const bool f16_cat = !std::getenv("SI_CUDA_NVFP4_FFN_F16") || std::getenv("SI_CUDA_NVFP4_FFN_F16")[0] != '0';
                    const std::size_t cat_b = static_cast<std::size_t>(m_pad) * tot_n * (f16_cat ? 2u : 4u);
                    if (auto sc_or = self.ensure_scratch(adev, asc.gate, cat_b); sc_or.is_ok()) {
                        Buffer* outs3[3] = {q_buf.get(), k_buf.get(), v_buf.get()};
                        const uint32_t ns3[3] = {Q_dim, layer_kv_dim, layer_kv_dim};
                        if (adev.op_fused_qkvg_cat_nvfp4(as, norm_buf, *lw.attn_qkvg_cat, **sc_or,
                                                         outs3, ns3, lw.attn_qkvg_rel, 3u, seq_q, H).is_ok()) {
                            fused_qkv_done = true;
                        }
                    }
                }
                if (!disable_multi && seq_q >= 1u && lw.has_own_kv && lw.attn_k_eq_v &&
                    lw.wq.dtype == lw.wk.dtype &&
                    (lw.wq.dtype == DType::NVFP4 || (lw.wq.dtype == DType::Q8_0 && seq_q <= 12u))) {
                    const Device::GemmMultiOut mouts[2] = {
                        {lw.wq.buf.get(), q_buf.get(), Q_dim, 0u, Q_dim, lw.wq.dtype, lw.wq.tensor_scale, 0.0f},
                        {lw.wk.buf.get(), k_buf.get(), layer_kv_dim, 0u, layer_kv_dim, lw.wk.dtype, lw.wk.tensor_scale, 0.0f},
                    };
                    if (adev.op_gemm_multi(as, norm_buf, mouts, 2u, seq_q, H).is_ok()) {
                        v_buf = k_buf;
                        fused_qkv_done = true;
                    }
                }
                if (!fused_qkv_done && !disable_multi && seq_q >= 1u && lw.has_own_kv && !lw.attn_k_eq_v &&
                    lw.wq.dtype == DType::I8 && lw.wk.dtype == DType::I8 && lw.wv.dtype == DType::I8 &&
                    lw.wq.w8a8_act_mode != W8A8ActMode::None && lw.wk.w8a8_act_mode != W8A8ActMode::None &&
                    lw.wv.w8a8_act_mode != W8A8ActMode::None &&
                    lw.wq.w8_row_scales && lw.wk.w8_row_scales && lw.wv.w8_row_scales) {
                    const Device::GemmMultiOut mouts[3] = {
                        {lw.wq.buf.get(), q_buf.get(), Q_dim, 0u, Q_dim, DType::I8, lw.wq.tensor_scale, 0.0f,
                         lw.wq.w8_row_scales.get(), lw.wq.a_static_scale, lw.wq.w8a8_act_mode, lw.wq.a_scale_policy_id},
                        {lw.wk.buf.get(), k_buf.get(), layer_kv_dim, 0u, layer_kv_dim, DType::I8, lw.wk.tensor_scale, 0.0f,
                         lw.wk.w8_row_scales.get(), lw.wk.a_static_scale, lw.wk.w8a8_act_mode, lw.wk.a_scale_policy_id},
                        {lw.wv.buf.get(), v_buf.get(), layer_kv_dim, 0u, layer_kv_dim, DType::I8, lw.wv.tensor_scale, 0.0f,
                         lw.wv.w8_row_scales.get(), lw.wv.a_static_scale, lw.wv.w8a8_act_mode, lw.wv.a_scale_policy_id},
                    };
                    fused_qkv_done = adev.op_gemm_multi(as, norm_buf, mouts, 3u, seq_q, H).is_ok();
                }
                if (!fused_qkv_done && !disable_multi && seq_q >= 1u && seq_q <= 12u && lw.has_own_kv && !lw.attn_k_eq_v &&
                    lw.wq.dtype == DType::Q8_0 && lw.wk.dtype == DType::Q8_0 && lw.wv.dtype == DType::Q8_0) {
                    const Device::GemmMultiOut mouts[3] = {
                        {lw.wq.buf.get(), q_buf.get(), Q_dim, 0u, Q_dim, lw.wq.dtype, lw.wq.tensor_scale, 0.0f},
                        {lw.wk.buf.get(), k_buf.get(), layer_kv_dim, 0u, layer_kv_dim, lw.wk.dtype, lw.wk.tensor_scale, 0.0f},
                        {lw.wv.buf.get(), v_buf.get(), layer_kv_dim, 0u, layer_kv_dim, lw.wv.dtype, lw.wv.tensor_scale, 0.0f},
                    };
                    fused_qkv_done = adev.op_gemm_multi(as, norm_buf, mouts, 3u, seq_q, H).is_ok();
                }
                if (!fused_qkv_done && lw.wq.w8a8_act_mode == W8A8ActMode::None &&
                    lw.wk.w8a8_act_mode == W8A8ActMode::None && lw.wv.w8a8_act_mode == W8A8ActMode::None &&
                    lw.wq.tensor_scale == 1.0f && lw.wk.tensor_scale == 1.0f && lw.wv.tensor_scale == 1.0f) {
                    fused_qkv_done = adev.op_fused_qkv(as, norm_buf, *lw.wq.buf, *lw.wk.buf, *lw.wv.buf,
                                                       *q_buf, *k_buf, *v_buf, seq_q, Q_dim, layer_kv_dim, H,
                                                       lw.wq.dtype, lw.wk.dtype, lw.wv.dtype).is_ok();
                }
                if (fused_qkv_done) {
                    self.record_gemm_telemetry(adev, lw.wq, seq_q);
                    if (lw.has_own_kv) {
                        self.record_gemm_telemetry(adev, lw.wk, seq_q);
                        if (!lw.attn_k_eq_v) self.record_gemm_telemetry(adev, lw.wv, seq_q);
                    }
                }
            }
            if (!fused_qkv_done) {
                if (!(st = self.run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wq, *q_buf, seq_q, Q_dim, H, false, QsGemmRole::Qkv))) return st;
                if (lw.has_own_kv) {
                    if (!(st = self.run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wk, *k_buf, seq_q, layer_kv_dim, H, /*reuse_a_preq=*/true, QsGemmRole::Qkv))) return st;
                    if (lw.attn_k_eq_v) {
                        v_buf = k_buf;
                    } else {
                        if (!(st = self.run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wv, *v_buf, seq_q, layer_kv_dim, H, /*reuse_a_preq=*/true, QsGemmRole::Qkv))) return st;
                    }
                }
            }
        }
        if (lw.attn_has_output_gate) {
            bool kv_fused = false;
            if (!disable_multi && !lw.prefill_npu_dev && seq_q >= 1u && seq_q <= 12u &&
                lw.wk.dtype == DType::Q8_0 && lw.wv.dtype == DType::Q8_0) {
                const Device::GemmMultiOut mouts[2] = {
                    {lw.wk.buf.get(), k_buf.get(), layer_kv_dim, 0u, layer_kv_dim, lw.wk.dtype, lw.wk.tensor_scale, 0.0f},
                    {lw.wv.buf.get(), v_buf.get(), layer_kv_dim, 0u, layer_kv_dim, lw.wv.dtype, lw.wv.tensor_scale, 0.0f},
                };
                kv_fused = adev.op_gemm_multi(as, norm_buf, mouts, 2u, seq_q, H).is_ok();
            }
            if (!kv_fused) {
                if (!(st = self.run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wk, *k_buf, seq_q, layer_kv_dim, H))) return st;
                if (!(st = self.run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, norm_buf, lw.wv, *v_buf, seq_q, layer_kv_dim, H))) return st;
            }
        }
        if (lw.bq.buf) {
            if (!(st = adev.op_bias_add(as, *lw.bq.buf, *q_buf, {.rows = seq_q, .cols = Q_dim}))) return st;
        }
        if (lw.bk.buf) {
            if (!(st = adev.op_bias_add(as, *lw.bk.buf, *k_buf, {.rows = seq_q, .cols = layer_kv_dim}))) return st;
        }
        if (lw.bv.buf) {
            if (!(st = adev.op_bias_add(as, *lw.bv.buf, *v_buf, {.rows = seq_q, .cols = layer_kv_dim}))) return st;
        }
        return Status::ok();
    }

    Status apply_qk_norm_rope_and_kv_store() {
        Status st;
        // Full-vector QK RMSNorm (OLMo 2/3 & MiniMax-M2: q_norm[Q_dim], k_norm[KV_dim])
        if (lw.qk_norm_full) {
            if (lw.q_norm.buf) {
                if (!(st = adev.op_rmsnorm(as, *q_buf, *lw.q_norm.buf, *q_buf,
                                           {.rows = seq_q, .cols = Q_dim, .eps = cfg.rms_norm_eps,
                                            .add_one = cfg.qk_norm_add_one}))) return st;
            }
            if (lw.has_own_kv && lw.k_norm.buf) {
                if (!(st = adev.op_rmsnorm(as, *k_buf, *lw.k_norm.buf, *k_buf,
                                           {.rows = seq_q, .cols = layer_kv_dim, .eps = cfg.rms_norm_eps,
                                            .add_one = cfg.qk_norm_add_one}))) return st;
            }
        }
        const Buffer* qk_qn_buf = lw.qk_norm_full ? nullptr : lw.q_norm.buf.get();
        const Buffer* qk_kn_buf = lw.qk_norm_full ? nullptr : lw.k_norm.buf.get();

        // Fused Q/K RMSNorm + RoPE/NoPE + direct KV-cache quantize/store in ONE dispatch
        const float layer_theta = cfg.layer_theta(l);
        const bool layer_rope_prop = cfg.layer_is_rope_proportional(l);
        const bool need_qk_op = (layer_theta > 0.0f) || (qk_qn_buf != nullptr) || (qk_kn_buf != nullptr) || cfg.has_v_norm;
        if (!lw.has_own_kv) {
            if (need_qk_op) {
                if (!(st = adev.op_qk_norm_rope(as, *q_buf, *q_buf, qk_qn_buf, nullptr,
                                                {.tokens = seq_q, .n_q_heads = cfg.num_heads,
                                                 .n_kv_heads = 0u, .head_dim = layer_hd,
                                                 .pos_offset = pos_offset, .theta = layer_theta,
                                                 .eps = cfg.rms_norm_eps, .neox_style = cfg.rope_neox,
                                                 .add_one = cfg.qk_norm_add_one,
                                                 .rope_dim = layer_rdim,
                                                 .rope_proportional = layer_rope_prop}))) return st;
            }
        } else {
            // Live data-driven QS-Auto: on fresh prefill, measure interior live V activations + dimensionless
            // residual-stream injection ratio R_l = ||V_l||_rms * gate_l * ||W_o||_rms * sqrt(Q_dim) / ||h_in||_rms
            // to promote high-injection / post-RHT outlier layers and demote low-injection unprotected layers.
            // Models where every active layer is locked on qs8 (e.g. sparse hybrid GDN) skip probing with 0.0 ms sync.
            const KVDType init_layer_dt = self.kv_cache_.layer_kv_dtype(kv_slot);
            const bool trace_auto = (std::getenv("SI_QS_AUTO_TRACE") && std::getenv("SI_QS_AUTO_TRACE")[0] == '1');
            if (self.qs_policy_.tier == QsTier::Auto && (self.qs_auto_any_adaptable_ || trace_auto) &&
                pos_offset == 0u && self.kv_cache_.seq_len() == 0u &&
                seq_q >= 8u && !cfg.has_v_norm && !lw.attn_k_eq_v &&
                (init_layer_dt == KVDType::K4_INT4 || init_layer_dt == KVDType::K5_INT5 ||
                 init_layer_dt == KVDType::K6_INT6 || init_layer_dt == KVDType::Q8_INT4 ||
                 init_layer_dt == KVDType::Q8_INT5 || init_layer_dt == KVDType::Q8_INT6 ||
                 init_layer_dt == KVDType::Q8_INT8) &&
                layer_hd >= 32u && (layer_hd & 15u) == 0u && kv_slot < self.qs_auto_layer_live_probed_.size()) {
                const bool is_cpu_v = (adev.info().kind == DeviceKind::Cpu && v_buf->host_ptr() != nullptr);
                if (is_cpu_v || self.qs_auto_layer_live_probed_[kv_slot] == 0u) {
                    const uint32_t n_slots = static_cast<uint32_t>(self.qs_auto_layer_live_probed_.size());
                    const KVDType min_dt = (kv_slot < self.qs_auto_layer_min_dtypes_.size())
                        ? self.qs_auto_layer_min_dtypes_[kv_slot] : KVDType::Q8_INT4;
                    const uint64_t kv_now = self.kv_cache_.total_kv_bytes();
                    const uint64_t cap_b  = self.qs_auto_kv_budget_bytes_;
                    const uint64_t max_toks = static_cast<uint64_t>((self.kv_cache_.max_seq_len() + PagedKVCache::kBlockSize - 1u) / PagedKVCache::kBlockSize) * PagedKVCache::kBlockSize;
                    const auto est_layer_b = [&](KVDType dt) -> uint64_t {
                        if (kv_dtype_is_kpc(dt)) {
                            return static_cast<uint64_t>(kv_kpc_num_pages(static_cast<uint32_t>(max_toks))) * layer_kvh * kv_kpc_page_head_bytes(dt, layer_hd) +
                                   max_toks * layer_kvh * kv_v_head_stride_bytes(dt, layer_hd);
                        }
                        return max_toks * layer_kvh * (kv_k_head_stride_bytes(dt, layer_hd) + kv_v_head_stride_bytes(dt, layer_hd));
                    };
                    const bool is_kpc_l = kv_dtype_is_kpc(init_layer_dt) || kv_dtype_is_kpc(min_dt);
                    const uint64_t cur_lb = est_layer_b(init_layer_dt);
                    const uint64_t b5_lb  = est_layer_b(is_kpc_l ? KVDType::K5_INT5 : KVDType::Q8_INT5);
                    const uint64_t b6_lb  = est_layer_b(is_kpc_l ? KVDType::K6_INT6 : KVDType::Q8_INT6);
                    const uint64_t b8_lb  = est_layer_b(KVDType::Q8_INT8);
                    const uint64_t extra_5 = (b5_lb > cur_lb) ? (b5_lb - cur_lb) : 0u;
                    const uint64_t extra_6 = (b6_lb > cur_lb) ? (b6_lb - cur_lb) : 0u;
                    const uint64_t extra_8 = (b8_lb > cur_lb) ? (b8_lb - cur_lb) : 0u;
                    const bool allow_promote_qs5 = (cap_b == 0u) || (kv_now + extra_5 <= cap_b);
                    const bool allow_promote_qs6 = (cap_b == 0u) || (kv_now + extra_6 <= cap_b);
                    const bool allow_promote_qs8 = (cap_b == 0u) || (kv_now + extra_8 <= cap_b);
                    const bool can_adapt = qs_layer_can_adapt_live(init_layer_dt, min_dt, allow_promote_qs6, allow_promote_qs8, allow_promote_qs5);
                    if (kv_slot == 0u) self.qs_auto_last_h_rms_ = 0.0f;
                    const uint32_t early_end = std::min<uint32_t>(n_slots, 4u);
                    const bool need_early_ref = (kv_slot >= 1u && kv_slot < early_end);
                    if (trace_auto || can_adapt || need_early_ref) {
                        const uint32_t sample_toks = std::min<uint32_t>(seq_q, 4u);
                        const uint32_t t_start = (seq_q >= 16u)
                            ? std::min<uint32_t>(seq_q - sample_toks, seq_q / 3u)
                            : ((seq_q >= 6u) ? 1u : 0u);
                        const uint32_t n_heads_s = sample_toks * layer_kvh;
                        const std::size_t n_elems_s = static_cast<std::size_t>(n_heads_s) * layer_hd;
                        const std::size_t elem_off = static_cast<std::size_t>(t_start) * layer_kv_dim;
                        std::vector<float> v_sample;
                        const float* vp = nullptr;
                        if (is_cpu_v) {
                            vp = static_cast<const float*>(v_buf->host_ptr()) + elem_off;
                        } else {
                            v_sample.resize(n_elems_s);
                            if (adev.copy_from_device(v_sample.data(), *v_buf, elem_off * sizeof(float), n_elems_s * sizeof(float)).is_ok()) {
                                vp = v_sample.data();
                            }
                        }
                        if (vp != nullptr) {
                            double sum_sq = 0.0, err_sq = 0.0;
                            float max_head_rel = 0.0f;
                            float max_chan_err = 0.0f;
                            if (can_adapt || trace_auto) {
                                const std::size_t v4_stride = kv_v_head_stride_bytes(KVDType::Q8_INT4, layer_hd);
                                std::vector<uint8_t> enc_v(static_cast<std::size_t>(n_heads_s) * v4_stride);
                                std::vector<float> dec_v(layer_hd);
                                kv_encode_v_heads(KVDType::Q8_INT4, vp, enc_v.data(), n_heads_s, layer_hd);
                                for (uint32_t hi = 0u; hi < n_heads_s; ++hi) {
                                    const float* orig_h = vp + static_cast<std::size_t>(hi) * layer_hd;
                                    kv_decode_v_head(KVDType::Q8_INT4, enc_v.data() + static_cast<std::size_t>(hi) * v4_stride,
                                                     dec_v.data(), layer_hd, /*unrotate_i4r=*/true);
                                    double h_ss = 0.0, h_es = 0.0;
                                    float h_max_ae = 0.0f;
                                    for (uint32_t d = 0u; d < layer_hd; ++d) {
                                        const double xv = orig_h[d];
                                        const double dv = xv - static_cast<double>(dec_v[d]);
                                        const float ae = static_cast<float>(std::fabs(dv));
                                        if (ae > h_max_ae) h_max_ae = ae;
                                        h_ss += xv * xv;
                                        h_es += dv * dv;
                                    }
                                    sum_sq += h_ss;
                                    err_sq += h_es;
                                    if (h_ss > 1e-10) {
                                        const float hr = static_cast<float>(std::sqrt(h_es / h_ss));
                                        if (hr > max_head_rel) max_head_rel = hr;
                                        const float h_rms = static_cast<float>(std::sqrt(h_ss / static_cast<double>(layer_hd)));
                                        const float ce = (h_rms > 1e-6f) ? (h_max_ae / h_rms) : 0.0f;
                                        if (ce > max_chan_err) max_chan_err = ce;
                                    }
                                }
                            } else {
                                for (std::size_t ei = 0u; ei < n_elems_s; ++ei) {
                                    const double xv = vp[ei];
                                    sum_sq += xv * xv;
                                }
                            }
                            const float rel_err_4 = (sum_sq > 1e-12 && err_sq > 0.0)
                                ? static_cast<float>(std::sqrt(err_sq / sum_sq)) : 0.0f;
                            const float v_rms_live = (n_elems_s > 0u)
                                ? static_cast<float>(std::sqrt(sum_sq / static_cast<double>(n_elems_s))) : 0.0f;

                            // Compute dimensionless residual-stream injection ratio R_l over the same sample_toks interior tokens.
                            const float wo_r = (kv_slot < self.qs_auto_layer_wo_rms_.size()) ? self.qs_auto_layer_wo_rms_[kv_slot] : 0.0f;
                            float gate_open = 1.0f;
                            if (wo_r > 0.0f && q_gate_buf) {
                                const std::size_t g_elems = static_cast<std::size_t>(sample_toks) * Q_dim;
                                const std::size_t g_off = static_cast<std::size_t>(t_start) * Q_dim;
                                if ((g_off + g_elems) * sizeof(float) <= q_gate_buf->size_bytes()) {
                                    std::vector<float> g_samp;
                                    const float* gp = nullptr;
                                    if (adev.info().kind == DeviceKind::Cpu && q_gate_buf->host_ptr()) {
                                        gp = static_cast<const float*>(q_gate_buf->host_ptr()) + g_off;
                                    } else {
                                        g_samp.resize(g_elems);
                                        if (adev.copy_from_device(g_samp.data(), *q_gate_buf, g_off * sizeof(float), g_elems * sizeof(float)).is_ok()) {
                                            gp = g_samp.data();
                                        }
                                    }
                                    if (gp) {
                                        double g_sq = 0.0;
                                        for (std::size_t gi = 0u; gi < g_elems; ++gi) {
                                            const double sg = 1.0 / (1.0 + std::exp(-static_cast<double>(gp[gi])));
                                            g_sq += sg * sg;
                                        }
                                        gate_open = static_cast<float>(std::sqrt(g_sq / static_cast<double>(g_elems)));
                                    }
                                }
                            }
                            float h_rms_live = self.qs_auto_last_h_rms_;
                            const bool h_is_cpu = (h_in_buf && h_in_buf->device().info().kind == DeviceKind::Cpu && h_in_buf->host_ptr());
                            const bool sample_h_now = (wo_r > 0.0f && h_in_buf) &&
                                (h_is_cpu || kv_slot < early_end || (kv_slot & 3u) == 0u || self.qs_auto_last_h_rms_ <= 0.0f);
                            if (sample_h_now) {
                                const uint32_t hc_n = (cfg.is_hc() || cfg.is_mhc()) ? std::max<uint32_t>(1u, cfg.hc_count) : 1u;
                                const std::size_t h_tok_elems = static_cast<std::size_t>(hc_n) * H;
                                const std::size_t h_elems = static_cast<std::size_t>(sample_toks) * h_tok_elems;
                                const std::size_t h_off = static_cast<std::size_t>(t_start) * h_tok_elems;
                                if ((h_off + h_elems) * sizeof(float) <= h_in_buf->size_bytes()) {
                                    std::vector<float> h_samp;
                                    const float* hp = nullptr;
                                    if (h_is_cpu) {
                                        hp = static_cast<const float*>(h_in_buf->host_ptr()) + h_off;
                                    } else {
                                        h_samp.resize(h_elems);
                                        if (h_in_buf->device().copy_from_device(h_samp.data(), *h_in_buf, h_off * sizeof(float), h_elems * sizeof(float)).is_ok()) {
                                            hp = h_samp.data();
                                        }
                                    }
                                    if (hp) {
                                        double hsq = 0.0;
                                        for (std::size_t hi2 = 0u; hi2 < h_elems; ++hi2) {
                                            hsq += static_cast<double>(hp[hi2]) * static_cast<double>(hp[hi2]);
                                        }
                                        h_rms_live = static_cast<float>(std::sqrt(hsq / static_cast<double>(h_elems)));
                                        if (h_rms_live > 1e-6f) self.qs_auto_last_h_rms_ = h_rms_live;
                                    }
                                }
                            }
                            const float res_ratio = (h_rms_live > 1e-6f && wo_r > 0.0f)
                                ? (v_rms_live * gate_open * wo_r * std::sqrt(static_cast<float>(Q_dim)) / h_rms_live) : 0.0f;
                            if (kv_slot < self.qs_auto_live_res_ratios_.size() && res_ratio > 0.0f) {
                                self.qs_auto_live_res_ratios_[kv_slot] = res_ratio;
                            }

                            float rel_r = 0.0f, loc_r = 0.0f;
                            if (res_ratio > 0.0f && kv_slot >= 1u) {
                                auto med_vec = [](std::vector<float>& v) -> float {
                                    if (v.empty()) return 0.0f;
                                    std::sort(v.begin(), v.end());
                                    const std::size_t m = v.size() / 2u;
                                    return (v.size() & 1u) ? v[m] : 0.5f * (v[m - 1u] + v[m]);
                                };
                                std::vector<float> early_v, local_v;
                                const uint32_t e_lim = std::min<uint32_t>(kv_slot + 1u, early_end);
                                for (uint32_t k = 1u; k < e_lim && k < self.qs_auto_live_res_ratios_.size(); ++k) {
                                    if (self.qs_auto_live_res_ratios_[k] > 0.0f) early_v.push_back(self.qs_auto_live_res_ratios_[k]);
                                }
                                const uint32_t w_start = (kv_slot > 6u) ? (kv_slot - 6u) : 1u;
                                for (uint32_t k = w_start; k < kv_slot && k < self.qs_auto_live_res_ratios_.size(); ++k) {
                                    if (self.qs_auto_live_res_ratios_[k] > 0.0f) local_v.push_back(self.qs_auto_live_res_ratios_[k]);
                                }
                                const float r_early = med_vec(early_v);
                                const float r_local = !local_v.empty() ? med_vec(local_v) : r_early;
                                if (r_early > 1e-6f) rel_r = res_ratio / r_early;
                                if (r_local > 1e-6f) loc_r = res_ratio / r_local;
                            }

                            // Live K-probe: evaluate 6-bit per-channel K reconstruction on interior tokens (skipping lossless Page-0 BOS)
                            float k_rel_err_6 = 0.0f;
                            const bool want_k_probe = kv_dtype_is_kpc(init_layer_dt) && allow_promote_qs8 && (can_adapt || trace_auto) &&
                                seq_q >= 9u &&
                                (is_cpu_v || adev.info().backend_name == "cuda" || trace_auto ||
                                 rel_err_4 >= 0.058f || loc_r >= 1.08f || rel_r >= 1.05f);
                            if (want_k_probe && k_buf) {
                                const uint32_t k_toks = std::min<uint32_t>(seq_q - 1u, 16u);
                                const uint32_t k_t0 = (seq_q > k_toks + 1u) ? std::min<uint32_t>(seq_q - k_toks, std::max<uint32_t>(1u, t_start)) : 1u;
                                const std::size_t k_elems = static_cast<std::size_t>(k_toks) * layer_kv_dim;
                                const std::size_t k_off   = static_cast<std::size_t>(k_t0) * layer_kv_dim;
                                std::vector<float> k_samp;
                                const float* kp = nullptr;
                                if (is_cpu_v && k_buf->host_ptr()) {
                                    kp = static_cast<const float*>(k_buf->host_ptr()) + k_off;
                                } else if ((k_off + k_elems) * sizeof(float) <= k_buf->size_bytes()) {
                                    k_samp.resize(k_elems);
                                    if (adev.copy_from_device(k_samp.data(), *k_buf, k_off * sizeof(float), k_elems * sizeof(float)).is_ok()) {
                                        kp = k_samp.data();
                                    }
                                }
                                if (kp && k_toks >= 2u) {
                                    double k_ss = 0.0, k_es = 0.0;
                                    for (uint32_t hd_i = 0u; hd_i < layer_kv_dim; ++hd_i) {
                                        float mn = 1e30f, mx = -1e30f;
                                        for (uint32_t ti = 0u; ti < k_toks; ++ti) {
                                            const float x = kp[static_cast<std::size_t>(ti) * layer_kv_dim + hd_i];
                                            if (x < mn) mn = x;
                                            if (x > mx) mx = x;
                                        }
                                        const float sc = (mx > mn) ? ((mx - mn) / 63.0f) : 0.0f;
                                        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                                        for (uint32_t ti = 0u; ti < k_toks; ++ti) {
                                            const float x = kp[static_cast<std::size_t>(ti) * layer_kv_dim + hd_i];
                                            const float q = (sc > 0.0f) ? std::clamp(std::nearbyint((x - mn) * inv), 0.0f, 63.0f) : 0.0f;
                                            const double df = static_cast<double>(x) - (static_cast<double>(mn) + static_cast<double>(q) * static_cast<double>(sc));
                                            k_ss += static_cast<double>(x) * static_cast<double>(x);
                                            k_es += df * df;
                                        }
                                    }
                                    if (k_ss > 1e-12) k_rel_err_6 = static_cast<float>(std::sqrt(k_es / k_ss));
                                }
                            }

                            const float lfrac = (n_slots > 1u)
                                ? (static_cast<float>(kv_slot) / static_cast<float>(n_slots - 1u)) : 0.5f;
                            const KVDType target_dt = can_adapt
                                ? qs_adapt_layer_kv_dtype_from_live_v(
                                      init_layer_dt, min_dt, rel_err_4, max_head_rel, max_chan_err,
                                      allow_promote_qs6, allow_promote_qs8, rel_r, loc_r, lfrac, allow_promote_qs5, k_rel_err_6)
                                : init_layer_dt;
                            if (trace_auto) {
                                SI_LOG_INFO("qs_auto_live_trace L=%02u %s->%s R=%.4f relR=%.2f locR=%.2f gate=%.3f rel4=%.4f max_h4=%.4f krel6=%.4f",
                                            l, kv_dtype_name(init_layer_dt), kv_dtype_name(target_dt),
                                            res_ratio, rel_r, loc_r, gate_open, rel_err_4, max_head_rel, k_rel_err_6);
                            }
                            if (target_dt != init_layer_dt) {
                                if (self.kv_cache_.reallocate_layer(kv_slot, target_dt).is_ok()) {
                                    self.invalidate_decode_graph();
                                    self.kv_cache_.update_representative_kv_dtype();
                                    ++self.qs_auto_live_adapted_count_;
                                    if (trace_auto) {
                                        SI_LOG_INFO("qs_auto_live: layer %u adapted %s -> %s (R=%.4f, relR=%.2f, locR=%.2f, rel4=%.4f)",
                                                    l, kv_dtype_name(init_layer_dt), kv_dtype_name(target_dt),
                                                    res_ratio, rel_r, loc_r, rel_err_4);
                                    }
                                }
                            }
                        }
                    }
                    self.qs_auto_layer_live_probed_[kv_slot] = 1u;
                    if (kv_slot == self.qs_auto_last_active_slot_ && self.qs_auto_live_adapted_count_ > 0u) {
                        uint32_t c8 = 0u, c6 = 0u, c5 = 0u, c4 = 0u;
                        const auto dts = self.kv_cache_.layer_kv_dtypes();
                        for (uint32_t k = 0u; k < dts.size(); ++k) {
                            const uint32_t phys_k = cfg.has_loop() ? cfg.app_to_phys_layer(k) : k;
                            const uint32_t src_k = cfg.has_loop() ? k : cfg.layer_kv_src(k);
                            if (cfg.is_hy4_flash() || cfg.is_gdn_layer(phys_k) || cfg.layer_num_kv_heads(phys_k) == 0u || src_k != k) continue;
                            if (dts[k] == KVDType::Q8_INT8) ++c8;
                            else if (dts[k] == KVDType::K6_INT6 || dts[k] == KVDType::Q8_INT6) ++c6;
                            else if (dts[k] == KVDType::K5_INT5 || dts[k] == KVDType::Q8_INT5) ++c5;
                            else if (dts[k] == KVDType::K4_INT4 || dts[k] == KVDType::Q8_INT4) ++c4;
                        }
                        const uint32_t tot_a = c8 + c6 + c5 + c4;
                        const double avg_b = (tot_a > 0u) ? (c8 * 272.0 + c6 * 216.0 + c5 * 200.0 + c4 * 184.0) / static_cast<double>(tot_a) : 216.0;
                        SI_LOG_INFO("qs_auto_live: adapted %u layer(s) -> final [qs8=%u, sk6=%u, sk5=%u, sk4=%u] rep=%s avg=%.1f B/hd (total=%.1f MiB)",
                                    self.qs_auto_live_adapted_count_, c8, c6, c5, c4,
                                    kv_dtype_name(self.kv_cache_.kv_dtype()), avg_b,
                                    static_cast<double>(self.kv_cache_.total_kv_bytes()) / (1024.0 * 1024.0));
                        self.qs_auto_live_adapted_count_ = 0u;
                    }
                }
            }
            const KVDType layer_kv_dt = self.kv_cache_.layer_kv_dtype(kv_slot);
            bool fused_qk_kv = false;
            if (need_qk_op && self.kv_cache_.shard_device(l) == &adev) {
                if (!(st = self.kv_cache_.ensure_blocks_for(pos_offset + seq_q))) return st;
                fused_qk_kv = adev.op_qk_norm_rope_kv_store(
                    as, *q_buf, *k_buf, *v_buf,
                    qk_qn_buf, qk_kn_buf,
                    self.kv_cache_.k_buffer_mut(l), self.kv_cache_.v_buffer_mut(l),
                    {.tokens = seq_q, .n_q_heads = cfg.num_heads,
                     .n_kv_heads = layer_kvh, .head_dim = layer_hd,
                     .pos_offset = pos_offset, .theta = layer_theta,
                     .eps = cfg.rms_norm_eps, .neox_style = cfg.rope_neox,
                     .add_one = cfg.qk_norm_add_one,
                     .rope_dim = layer_rdim,
                     .v_norm = cfg.has_v_norm,
                     .rope_proportional = layer_rope_prop},
                    layer_kv_dt).is_ok();
            }
            if (!fused_qk_kv) {
                BufferPtr v_norm_buf = v_buf;
                if (cfg.has_v_norm || lw.attn_k_eq_v) {
                    const std::size_t v_elems = static_cast<std::size_t>(seq_q) * layer_kv_dim;
                    auto vb_or = self.ensure_scratch(adev, asc.v, v_elems * sizeof(float));
                    if (!vb_or) return vb_or.status();
                    v_norm_buf = *vb_or;
                    if (adev.info().kind == DeviceKind::Cpu && v_buf->host_ptr() && v_norm_buf->host_ptr()) {
                        auto* dst_v = static_cast<float*>(v_norm_buf->host_ptr());
                        const auto* src_v = static_cast<const float*>(v_buf->host_ptr());
                        if (cfg.has_v_norm) {
                            rmsnorm_heads_f32(src_v, dst_v, seq_q * layer_kvh, layer_hd, cfg.rms_norm_eps);
                        } else if (dst_v != src_v) {
                            std::memcpy(dst_v, src_v, v_elems * sizeof(float));
                        }
                    } else {
                        std::vector<float> vh(v_elems);
                        if (!(st = adev.copy_from_device(vh.data(), *v_buf, 0, v_elems * sizeof(float)))) return st;
                        if (cfg.has_v_norm) {
                            rmsnorm_heads_f32(vh.data(), vh.data(), seq_q * layer_kvh, layer_hd, cfg.rms_norm_eps);
                        }
                        if (!(st = adev.copy_to_device(*v_norm_buf, 0, vh.data(), v_elems * sizeof(float)))) return st;
                    }
                }
                if (need_qk_op) {
                    if (!(st = adev.op_qk_norm_rope(as, *q_buf, *k_buf, qk_qn_buf, qk_kn_buf,
                                                    {.tokens = seq_q, .n_q_heads = cfg.num_heads,
                                                     .n_kv_heads = layer_kvh, .head_dim = layer_hd,
                                                     .pos_offset = pos_offset, .theta = layer_theta,
                                                     .eps = cfg.rms_norm_eps, .neox_style = cfg.rope_neox,
                                                     .add_one = cfg.qk_norm_add_one,
                                                     .rope_dim = layer_rdim,
                                                     .rope_proportional = layer_rope_prop}))) return st;
                }
                if (!(st = self.kv_cache_.append(kv_slot, pos_offset, seq_q, *k_buf, *v_norm_buf))) return st;
            }
        }
        // Llama 4 NoPE layer position-dependent attention temperature tuning
        if (cfg.attn_temperature_tuning && layer_theta <= 0.0f &&
            cfg.llama4_temp_scale(pos_offset + seq_q - 1u) != 1.0f) {
            const std::size_t q_elems = static_cast<std::size_t>(seq_q) * Q_dim;
            if (adev.info().kind == DeviceKind::Cpu && q_buf->host_ptr()) {
                apply_llama4_temp_scale_f32(cfg, static_cast<float*>(q_buf->host_ptr()), seq_q, Q_dim, pos_offset);
            } else {
                std::vector<float> qh(q_elems);
                if (!(st = adev.copy_from_device(qh.data(), *q_buf, 0, q_elems * sizeof(float)))) return st;
                apply_llama4_temp_scale_f32(cfg, qh.data(), seq_q, Q_dim, pos_offset);
                if (!(st = adev.copy_to_device(*q_buf, 0, qh.data(), q_elems * sizeof(float)))) return st;
            }
        }
        return Status::ok();
    }

    Status try_stream_sdpa_wo_gpu(uint32_t seq_kv) {
        if (!(adev.info().kind == DeviceKind::Cpu && self.dense_prefill_gpu_ != nullptr &&
              !(cfg.attention_chunk_size > 0u && !cfg.is_full_attn_layer(l) && pos_offset + seq_q > cfg.attention_chunk_size) &&
              seq_q >= dense_gpu_stream_min_m() &&
              q_buf->host_ptr() && attn_out->host_ptr() &&
              self.kv_cache_.k_buffer(kv_slot).host_ptr() && self.kv_cache_.v_buffer(kv_slot).host_ptr())) {
            return Status::ok();
        }
        // Stream CPU-offloaded layer SDPA (+ fused wo) onto discrete GPU FA2 (~25-40x faster prefill)
        Device& gdev = *self.dense_prefill_gpu_;
        Stream& gs = gdev.default_stream();
        auto& gsc = self.scratch_for(gdev);
        const std::size_t q_bytes = static_cast<std::size_t>(seq_q) * Q_dim * sizeof(float);
        const std::size_t k_bytes = static_cast<std::size_t>(seq_kv) * layer_kvh *
                                    kv_k_head_stride_bytes(self.kv_cache_.layer_kv_dtype(kv_slot), layer_hd);
        const std::size_t v_bytes = static_cast<std::size_t>(seq_kv) * layer_kvh *
                                    kv_v_head_stride_bytes(self.kv_cache_.layer_kv_dtype(kv_slot), layer_hd);
        const bool can_fuse_wo = !q_gate_buf && !self.active_lora_ &&
                                 H >= 256u && (Q_dim & 63u) == 0u &&
                                 dtype_supports_dense_gpu_stream(lw.wo.dtype) &&
                                 lw.wo.buf && lw.wo.buf->host_ptr() && proj_out.host_ptr();
        const std::size_t wo_bytes = can_fuse_wo ? lw.wo.buf->size_bytes() : 0u;
        const std::size_t p_bytes  = can_fuse_wo ? (static_cast<std::size_t>(seq_q) * H * sizeof(float)) : 0u;
        std::size_t need_new = 0u;
        if (!gsc.q        || gsc.q->size_bytes()        < q_bytes)  need_new += q_bytes;
        if (!gsc.attn_out || gsc.attn_out->size_bytes() < q_bytes)  need_new += q_bytes;
        if (!self.dense_attn_k_ || self.dense_attn_k_->size_bytes() < k_bytes) need_new += k_bytes;
        if (!self.dense_attn_v_ || self.dense_attn_v_->size_bytes() < v_bytes) need_new += v_bytes;
        if (can_fuse_wo) {
            if (!self.dense_stream_stage_[0] || self.dense_stream_stage_[0]->size_bytes() < wo_bytes) need_new += wo_bytes;
            if (!gsc.proj_out || gsc.proj_out->size_bytes() < p_bytes) need_new += p_bytes;
        }
        const uint64_t free_vram = (need_new > 0u) ? gdev.query_free_mem_bytes() : (1ull << 40);
        constexpr uint64_t kHeadroom = 128ull << 20;
        if (free_vram < need_new + kHeadroom) return Status::ok();
        if (!ensure_gpu_buf(gdev, gsc.q, q_bytes) ||
            !ensure_gpu_buf(gdev, gsc.attn_out, q_bytes) ||
            !ensure_gpu_buf(gdev, self.dense_attn_k_, k_bytes) ||
            !ensure_gpu_buf(gdev, self.dense_attn_v_, v_bytes)) {
            return Status::ok();
        }
        if (can_fuse_wo &&
            (!ensure_gpu_buf(gdev, self.dense_stream_stage_[0], wo_bytes) ||
             !ensure_gpu_buf(gdev, gsc.proj_out, p_bytes))) {
            return Status::ok();
        }

        Status gst = gdev.copy_to_device_async(gs, *gsc.q, 0u, q_buf->host_ptr(), q_bytes);
        if (gst) gst = gdev.copy_to_device_async(gs, *self.dense_attn_k_, 0u, self.kv_cache_.k_buffer(kv_slot).host_ptr(), k_bytes);
        if (gst) gst = gdev.copy_to_device_async(gs, *self.dense_attn_v_, 0u, self.kv_cache_.v_buffer(kv_slot).host_ptr(), v_bytes);
        if (gst && can_fuse_wo) {
            const bool p_wo = self.pin_dense_host_once(gdev, lw.wo.buf->host_ptr(), wo_bytes);
            gst = gdev.copy_to_device_bg_async(*self.dense_stream_stage_[0], 0u, lw.wo.buf->host_ptr(), wo_bytes, 0u, p_wo);
        }
        if (gst) gst = gdev.op_attention(gs, *gsc.q, *self.dense_attn_k_, *self.dense_attn_v_, *gsc.attn_out,
                                         {.seq_q = seq_q, .seq_kv = seq_kv,
                                          .n_heads = cfg.num_heads, .n_kv_heads = layer_kvh,
                                          .head_dim = layer_hd, .pos_offset = pos_offset,
                                          .scale = cfg.attn_scale, .causal = cfg.is_causal_attn(),
                                          .sliding_window = cfg.layer_window(l),
                                          .logit_softcap = cfg.attn_logit_softcapping,
                                          .kv_dtype = self.kv_cache_.layer_kv_dtype(kv_slot)});
        if (!gst) return Status::ok();
        gpu_attn_done = true;
        prof.mark(gdev, prof.attn_sdpa_ms);
        if (can_fuse_wo) {
            gst = gdev.wait_bg_copy_on_stream(gs, 0u);
            if (gst) gst = gdev.op_gemm(gs, *gsc.attn_out, *self.dense_stream_stage_[0], *gsc.proj_out,
                                        {.M = seq_q, .N = H, .K = Q_dim, .trans_b = true,
                                         .alpha = lw.wo.tensor_scale, .b_dtype = lw.wo.dtype,
                                         .nvfp4_uniform_d = self.query_dense_nvfp4_uniform_d(lw.wo)});
            if (gst) gst = gdev.copy_from_device(proj_out.host_ptr(), *gsc.proj_out, 0u, p_bytes);
            if (gst) gpu_wo_done = true;
        }
        if (!gpu_wo_done) {
            if (Status st = gdev.copy_from_device(attn_out->host_ptr(), *gsc.attn_out, 0u, q_bytes); !st) return st;
        }
        return Status::ok();
    }

    Status run_msa_sparse_attn(uint32_t seq_kv) {
        // MiniMax-M3 / MiniMax-M4 (MSA / MSA2) block-sparse GQA indexer
        if (gpu_attn_done || !lw.msa_idx.active || self.kv_cache_.layer_kv_dtype(kv_slot) != KVDType::F32) {
            return Status::ok();
        }
        Status st;
        const uint32_t inh = (cfg.indexer_head_count > 0u) ? cfg.indexer_head_count : layer_kvh;
        const uint32_t ihd = (cfg.indexer_head_dim > 0u) ? cfg.indexer_head_dim : layer_hd;
        const std::size_t idx_b = static_cast<std::size_t>(seq_q) * inh * ihd * sizeof(float);
        auto qi_or = self.ensure_scratch(adev, asc.gdn_out, idx_b);
        auto ki_or = self.ensure_scratch(adev, asc.gdn_ba, idx_b);
        if (!qi_or || !ki_or) return Status::out_of_memory("MSA indexer scratch failed");
        if (!(st = self.run_linear(adev, nullptr, 0u, norm_buf, lw.msa_idx.q_proj, **qi_or, seq_q, inh * ihd, H))) return st;
        if (!(st = self.run_linear(adev, nullptr, 0u, norm_buf, lw.msa_idx.k_proj, **ki_or, seq_q, inh * ihd, H))) return st;
        std::vector<float> qi_h(static_cast<std::size_t>(seq_q) * inh * ihd);
        std::vector<float> ki_h(static_cast<std::size_t>(seq_q) * inh * ihd);
        if (!(st = adev.copy_from_device(qi_h.data(), **qi_or, 0, idx_b))) return st;
        if (!(st = adev.copy_from_device(ki_h.data(), **ki_or, 0, idx_b))) return st;
        if (lw.msa_idx.k_cache.size() < static_cast<std::size_t>(seq_kv) * inh * ihd) {
            lw.msa_idx.k_cache.resize(static_cast<std::size_t>(seq_kv) * inh * ihd, 0.0f);
        }
        std::memcpy(lw.msa_idx.k_cache.data() + static_cast<std::size_t>(pos_offset) * inh * ihd, ki_h.data(), idx_b);

        const uint32_t bsz = cfg.msa_block_size;
        const uint32_t n_blks_max = (seq_kv + bsz - 1u) / bsz;
        if (n_blks_max <= cfg.msa_topk_blocks + cfg.msa_init_blocks + cfg.msa_local_blocks) {
            return Status::ok();
        }
        std::vector<float> q_h(static_cast<std::size_t>(seq_q) * Q_dim);
        std::vector<float> k_all(static_cast<std::size_t>(seq_kv) * layer_kv_dim);
        std::vector<float> v_all(static_cast<std::size_t>(seq_kv) * layer_kv_dim);
        const std::size_t q_bytes_msa = q_h.size() * sizeof(float);
        if (!(st = adev.copy_from_device(q_h.data(), *q_buf, 0, q_bytes_msa))) return st;
        if (!(st = adev.copy_from_device(k_all.data(), self.kv_cache_.k_buffer(kv_slot), 0, k_all.size() * sizeof(float)))) return st;
        if (!(st = adev.copy_from_device(v_all.data(), self.kv_cache_.v_buffer(kv_slot), 0, v_all.size() * sizeof(float)))) return st;
        const float eff_scale = (cfg.attn_scale > 0.0f) ? cfg.attn_scale : (1.0f / std::sqrt(static_cast<float>(layer_hd)));
        const uint32_t gqa_rep = std::max<uint32_t>(1u, cfg.num_heads / std::max<uint32_t>(1u, layer_kvh));
        std::vector<float> ao_msa(static_cast<std::size_t>(seq_q) * Q_dim, 0.0f);
        std::vector<uint32_t> sel;
        std::vector<float> logits_buf;
        for (uint32_t t = 0u; t < seq_q; ++t) {
            arch_msa_select_blocks_f32(
                qi_h.data() + static_cast<std::size_t>(t) * inh * ihd,
                lw.msa_idx.k_cache.data(), pos_offset + t, inh, ihd,
                bsz, cfg.msa_topk_blocks, cfg.msa_init_blocks, cfg.msa_local_blocks, sel);
            const uint32_t ns = static_cast<uint32_t>(sel.size());
            logits_buf.resize(ns);
            for (uint32_t h = 0u; h < cfg.num_heads; ++h) {
                const uint32_t kh_idx = h / gqa_rep;
                const float* qh = q_h.data() + (static_cast<std::size_t>(t) * cfg.num_heads + h) * layer_hd;
                float mx = -3.402823466e+38f;
                for (uint32_t si = 0u; si < ns; ++si) {
                    const float* kh = k_all.data() + (static_cast<std::size_t>(sel[si]) * layer_kvh + kh_idx) * layer_hd;
                    float dp = 0.0f;
                    for (uint32_t d = 0u; d < layer_hd; ++d) dp += qh[d] * kh[d];
                    dp *= eff_scale;
                    logits_buf[si] = dp;
                    if (dp > mx) mx = dp;
                }
                float es = 0.0f;
                for (uint32_t si = 0u; si < ns; ++si) { logits_buf[si] = std::exp(logits_buf[si] - mx); es += logits_buf[si]; }
                const float inv_e = 1.0f / std::max(es, 1e-12f);
                float* oh = ao_msa.data() + (static_cast<std::size_t>(t) * cfg.num_heads + h) * layer_hd;
                for (uint32_t si = 0u; si < ns; ++si) {
                    const float pr = logits_buf[si] * inv_e;
                    const float* vh = v_all.data() + (static_cast<std::size_t>(sel[si]) * layer_kvh + kh_idx) * layer_hd;
                    for (uint32_t d = 0u; d < layer_hd; ++d) oh[d] += pr * vh[d];
                }
            }
        }
        if (!(st = adev.copy_to_device(*attn_out, 0, ao_msa.data(), q_bytes_msa))) return st;
        gpu_attn_done = true;
        return Status::ok();
    }

    Status run_device_sdpa(uint32_t seq_kv) {
        if (gpu_attn_done) return Status::ok();
        Status st;
        const uint32_t l4_chunk = (cfg.attention_chunk_size > 0u && !cfg.is_full_attn_layer(l))
            ? cfg.attention_chunk_size : 0u;
        if (l4_chunk > 0u && seq_q > 1u && pos_offset + seq_q > l4_chunk) {
            const std::size_t q1_b = static_cast<std::size_t>(Q_dim) * sizeof(float);
            auto q1_or = self.ensure_scratch(adev, asc.gate, q1_b);
            auto o1_or = self.ensure_scratch(adev, asc.up, q1_b);
            if (!q1_or || !o1_or) return Status::out_of_memory("chunked attn scratch failed");
            for (uint32_t t = 0u; t < seq_q; ++t) {
                const uint32_t p = pos_offset + t;
                const uint32_t c_win = (p % l4_chunk) + 1u;
                if (!(st = self.transfer_buffer(adev, *q_buf, static_cast<std::size_t>(t) * q1_b, adev, **q1_or, 0, q1_b))) return st;
                if (!(st = adev.op_attention(as, **q1_or, self.kv_cache_.k_buffer(kv_slot), self.kv_cache_.v_buffer(kv_slot), **o1_or,
                                             {.seq_q = 1u, .seq_kv = p + 1u,
                                              .n_heads = cfg.num_heads, .n_kv_heads = layer_kvh,
                                              .head_dim = layer_hd, .pos_offset = p,
                                              .scale = cfg.attn_scale, .causal = true,
                                              .sliding_window = c_win,
                                              .logit_softcap = cfg.attn_logit_softcapping,
                                              .kv_dtype = self.kv_cache_.layer_kv_dtype(kv_slot)}))) return st;
                if (!(st = self.transfer_buffer(adev, **o1_or, 0, adev, *attn_out, static_cast<std::size_t>(t) * q1_b, q1_b))) return st;
            }
        } else {
            const uint32_t eff_sw = (l4_chunk > 0u && seq_q == 1u)
                ? ((pos_offset % l4_chunk) + 1u)
                : cfg.layer_window(l);
            if (!cfg.is_causal_attn() && eff_sw > 0u && seq_kv > eff_sw && self.kv_cache_.layer_kv_dtype(kv_slot) == KVDType::F32) {
                if (!(st = self.run_symmetric_swa_attn(adev, *q_buf, self.kv_cache_.k_buffer(kv_slot),
                                                       self.kv_cache_.v_buffer(kv_slot), *attn_out,
                                                       seq_q, seq_kv, pos_offset,
                                                       cfg.num_heads, layer_kvh, layer_hd,
                                                       cfg.attn_scale, eff_sw))) return st;
            } else {
                const bool emit_wo_q8 = (seq_q == 1u) && !q_gate_buf && !lw.prefill_npu_dev &&
                                        mm_bidir_spans.empty() && !self.active_lora_ && self.active_task_id_ < 0 &&
                                        (lw.wo.dtype == DType::Q8_0 || lw.wo.dtype == DType::Q4_K ||
                                         lw.wo.dtype == DType::Q6_K || lw.wo.dtype == DType::Q5_K ||
                                         lw.wo.dtype == DType::Q4_0 || lw.wo.dtype == DType::Q4_1 ||
                                         lw.wo.dtype == DType::Q5_0 || lw.wo.dtype == DType::Q5_1 ||
                                         lw.wo.dtype == DType::Q2_K || lw.wo.dtype == DType::Q3_K ||
                                         lw.wo.dtype == DType::IQ4_XS || lw.wo.dtype == DType::IQ4_NL ||
                                         lw.wo.dtype == DType::IQ3_XXS || lw.wo.dtype == DType::IQ3_S ||
                                         lw.wo.dtype == DType::IQ2_XXS || lw.wo.dtype == DType::IQ2_XS ||
                                         lw.wo.dtype == DType::IQ2_S || lw.wo.dtype == DType::IQ1_S ||
                                         lw.wo.dtype == DType::IQ1_M);
                if (!(st = adev.op_attention(as, *q_buf, self.kv_cache_.k_buffer(kv_slot), self.kv_cache_.v_buffer(kv_slot), *attn_out,
                                             {.seq_q = seq_q, .seq_kv = seq_kv,
                                              .n_heads = cfg.num_heads, .n_kv_heads = layer_kvh,
                                              .head_dim = layer_hd, .pos_offset = pos_offset,
                                              .scale = cfg.attn_scale, .causal = cfg.is_causal_attn(),
                                              .sliding_window = cfg.is_causal_attn() ? eff_sw : 0u,
                                              .logit_softcap = cfg.attn_logit_softcapping,
                                              .kv_dtype = self.kv_cache_.layer_kv_dtype(kv_slot),
                                              .emit_q8_preq = emit_wo_q8}))) return st;
                if (!mm_bidir_spans.empty()) {
                    const std::size_t row_b = static_cast<std::size_t>(Q_dim) * sizeof(float);
                    for (const auto& [sp_s, sp_e] : mm_bidir_spans) {
                        const uint32_t sp_len = sp_e - sp_s;
                        const std::size_t sp_b = static_cast<std::size_t>(sp_len) * row_b;
                        auto qs_or = self.ensure_scratch(adev, asc.gate, sp_b);
                        auto os_or = self.ensure_scratch(adev, asc.up, sp_b);
                        if (!qs_or || !os_or) return Status::out_of_memory("mm bidir attn scratch failed");
                        if (!(st = self.transfer_buffer(adev, *q_buf, static_cast<std::size_t>(sp_s) * row_b, adev, **qs_or, 0, sp_b))) return st;
                        if (!(st = adev.op_attention(as, **qs_or, self.kv_cache_.k_buffer(kv_slot), self.kv_cache_.v_buffer(kv_slot), **os_or,
                                                     {.seq_q = sp_len, .seq_kv = pos_offset + sp_e,
                                                      .n_heads = cfg.num_heads, .n_kv_heads = layer_kvh,
                                                      .head_dim = layer_hd, .pos_offset = pos_offset + sp_s,
                                                      .scale = cfg.attn_scale, .causal = false,
                                                      .sliding_window = eff_sw,
                                                      .logit_softcap = cfg.attn_logit_softcapping,
                                                      .kv_dtype = self.kv_cache_.layer_kv_dtype(kv_slot)}))) return st;
                        if (!(st = self.transfer_buffer(adev, **os_or, 0, adev, *attn_out, static_cast<std::size_t>(sp_s) * row_b, sp_b))) return st;
                    }
                }
            }
        }
        prof.mark(adev, prof.attn_sdpa_ms);
        return Status::ok();
    }

    Status run() {
        Status st;
        if (!(st = alloc_scratch())) return st;
        if (!(st = project_qkv())) return st;
        if (!(st = apply_qk_norm_rope_and_kv_store())) return st;
        prof.mark(adev, prof.attn_proj_ms);

        const uint32_t seq_kv = pos_offset + seq_q;
        if (!(st = try_stream_sdpa_wo_gpu(seq_kv))) return st;
        if (!(st = run_msa_sparse_attn(seq_kv))) return st;
        if (!(st = run_device_sdpa(seq_kv))) return st;

        bool fused_sig_wo = false;
        if (q_gate_buf && !gpu_wo_done && !lw.prefill_npu_dev && !self.active_lora_ &&
            self.active_task_id_ < 0 && seq_q >= 32u &&
            lw.wo.dtype == DType::NVFP4 && lw.wo.w8a8_act_mode == W8A8ActMode::None) {
            if (adev.op_sigmoid_mul_gemm(as, *q_gate_buf, *attn_out, *lw.wo.buf, proj_out,
                                         seq_q, H, Q_dim, lw.wo.dtype, lw.wo.tensor_scale).is_ok()) {
                self.record_gemm_telemetry(adev, lw.wo, seq_q);
                fused_sig_wo = true;
            }
        }
        if (!fused_sig_wo) {
            if (q_gate_buf) {
                if (!(st = run_sigmoid_mul_or_host(adev, as, *q_gate_buf, *attn_out, seq_q, Q_dim))) return st;
            }
            if (!gpu_wo_done) {
                const bool reuse_wo_q8 = (seq_q == 1u) && !q_gate_buf && !lw.prefill_npu_dev &&
                                         mm_bidir_spans.empty() && !self.active_lora_ && self.active_task_id_ < 0 &&
                                         (lw.wo.dtype == DType::Q8_0 || lw.wo.dtype == DType::Q4_K ||
                                          lw.wo.dtype == DType::Q6_K || lw.wo.dtype == DType::Q5_K ||
                                          lw.wo.dtype == DType::Q4_0 || lw.wo.dtype == DType::Q4_1 ||
                                          lw.wo.dtype == DType::Q5_0 || lw.wo.dtype == DType::Q5_1 ||
                                          lw.wo.dtype == DType::Q2_K || lw.wo.dtype == DType::Q3_K ||
                                          lw.wo.dtype == DType::IQ4_XS || lw.wo.dtype == DType::IQ4_NL ||
                                          lw.wo.dtype == DType::IQ3_XXS || lw.wo.dtype == DType::IQ3_S ||
                                          lw.wo.dtype == DType::IQ2_XXS || lw.wo.dtype == DType::IQ2_XS ||
                                          lw.wo.dtype == DType::IQ2_S || lw.wo.dtype == DType::IQ1_S ||
                                          lw.wo.dtype == DType::IQ1_M);
                if (!(st = self.run_linear(adev, lw.prefill_npu_dev, lw.npu_prefill_thresh, *attn_out, lw.wo, proj_out, seq_q, H, Q_dim, reuse_wo_q8, QsGemmRole::OProj))) return st;
            }
        }
        if (lw.bo.buf) {
            if (!(st = adev.op_bias_add(as, *lw.bo.buf, proj_out, {.rows = seq_q, .cols = H}))) return st;
        }
        prof.mark(adev, prof.attn_proj_ms);
        return Status::ok();
    }
};

Status TransformerModel::run_layer_standard_attn(uint32_t l, uint32_t kv_slot, LayerWeights& lw,
                                                 Device& adev, DeviceScratch& asc, Buffer& norm_buf,
                                                 Buffer& proj_out, uint32_t seq_q, uint32_t pos_offset,
                                                 const std::vector<std::pair<uint32_t, uint32_t>>& mm_bidir_spans,
                                                 TrunkProfile& prof, const Buffer* h_in_buf) {
    return StandardAttnRunner(*this, l, kv_slot, lw, adev, asc, norm_buf, proj_out,
                              seq_q, pos_offset, mm_bidir_spans, prof, h_in_buf).run();
}

} // namespace si
