#include "arch/transformer.h"
#include "arch/arch_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "comm/transfer.h"
#include "core/log.h"
#include "core/timer.h"
#include "smoothinfer/quant.h"

namespace si {

void TransformerModel::tp_launch_stop_worker() {
    if (!tp_launch_worker_.joinable()) return;
    tp_launch_stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(tp_launch_mu_);
        tp_launch_req_.fetch_add(1, std::memory_order_release);
    }
    tp_launch_cv_.notify_one();
    tp_launch_worker_.join();
    tp_launch_stop_.store(false, std::memory_order_relaxed);
    tp_launch_sleeping_.store(false, std::memory_order_relaxed);
}

Status TransformerModel::launch_tp2_graph_pair(Device& dev0, Device& dev1,
                                               uint32_t pos_offset, uint32_t gslot) {
    if (!tp_launch_worker_.joinable()) {
        tp_launch_stop_.store(false, std::memory_order_relaxed);
        tp_launch_sleeping_.store(false, std::memory_order_relaxed);
        tp_launch_worker_ = std::thread([this]() {
            uint64_t seen = tp_launch_done_.load(std::memory_order_relaxed);
            for (;;) {
                // Bounded ~250us active spin between consecutive decode steps -> <0.5us wakeup & 0.0% idle CPU!
                bool got = false;
                for (uint32_t iter = 0u; iter < 4000u; ++iter) {
                    if (tp_launch_req_.load(std::memory_order_acquire) != seen) { got = true; break; }
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }
                if (!got) {
                    tp_launch_sleeping_.store(true, std::memory_order_seq_cst);
                    if (tp_launch_req_.load(std::memory_order_seq_cst) == seen) {
                        std::unique_lock<std::mutex> lk(tp_launch_mu_);
                        tp_launch_cv_.wait(lk, [&]() {
                            return tp_launch_stop_.load(std::memory_order_acquire) ||
                                   tp_launch_req_.load(std::memory_order_acquire) != seen;
                        });
                    }
                    tp_launch_sleeping_.store(false, std::memory_order_relaxed);
                }
                if (tp_launch_stop_.load(std::memory_order_acquire)) break;
                const uint64_t req = tp_launch_req_.load(std::memory_order_acquire);
                if (req == seen) continue;
                tp_launch_status_ = tp_launch_dev_->launch_decode_graph(tp_launch_pos_, tp_launch_slot_);
                seen = req;
                tp_launch_done_.store(req, std::memory_order_release);
            }
        });
    }
    tp_launch_dev_  = &dev1;
    tp_launch_pos_  = pos_offset;
    tp_launch_slot_ = gslot;
    const uint64_t ticket = tp_launch_req_.load(std::memory_order_relaxed) + 1u;
    tp_launch_req_.store(ticket, std::memory_order_seq_cst);
    if (tp_launch_sleeping_.load(std::memory_order_seq_cst)) {
        { std::lock_guard<std::mutex> lk(tp_launch_mu_); }
        tp_launch_cv_.notify_one();
    }
    Status s0 = dev0.launch_decode_graph(pos_offset, gslot);
    while (tp_launch_done_.load(std::memory_order_acquire) < ticket) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }
    if (!s0) return s0;
    return tp_launch_status_;
}

// ============================================================================
// 4. Dual-GPU Zero-Sync P2P TP=2 Trunk Execution
// ============================================================================
struct Tp2TrunkRunner {
    using LayerWeights     = TransformerModel::LayerWeights;
    using DeviceScratch    = TransformerModel::DeviceScratch;
    using MtpState         = TransformerModel::MtpState;
    using GpuExpertCache   = TransformerModel::GpuExpertCache;

    TransformerModel& m;
    Device* devs[2];
    Stream* streams[2];
    TransformerModel::DeviceScratch* scs[2];
    BufferPtr hs[2];
    BufferPtr pending_hc_y[2];
    BufferPtr pending_hc_inj[2];
    BufferPtr g4_ple_all[2];

    uint32_t seq_q;
    uint32_t orig_seq_q;
    uint32_t pos_offset;
    uint32_t seq_kv;
    uint32_t H;
    uint32_t HC;
    uint32_t stream_dim;
    std::size_t h_bytes;
    std::size_t stream_bytes;
    bool attn_prenorm_ready = false;
    bool shortcut_prenorm_ready = false;

    bool do_prof = false;
    Timer tp_total_t, tp_step_t;
    double tp_ple_ms = 0, tp_hc_ms = 0, tp_gdn_proj_ms = 0, tp_gdn_step_ms = 0, tp_gdn_out_ms = 0;
    double tp_attn_proj_ms = 0, tp_attn_sdpa_ms = 0, tp_moe_rtr_ms = 0, tp_moe_ffn_ms = 0;
    double tp_shexp_ms = 0, tp_dense_ms = 0;

    Tp2TrunkRunner(TransformerModel& model, uint32_t sq, uint32_t pos_off)
        : m(model),
          seq_q(sq),
          orig_seq_q(sq),
          pos_offset(pos_off),
          seq_kv(pos_off + sq),
          H(model.cfg_.hidden_size),
          HC(model.cfg_.is_hc() ? model.cfg_.hc_count : 1u),
          stream_dim(HC * H),
          h_bytes(static_cast<std::size_t>(sq) * H * sizeof(float)),
          stream_bytes(static_cast<std::size_t>(sq) * stream_dim * sizeof(float)),
          do_prof((sq > 1u) && []() {
              const char* v = std::getenv("SI_PROFILE_PREFILL");
              return v && v[0] == '1';
          }()) {
        devs[0] = model.plan_.layers[0].tp_shards[0].device;
        devs[1] = model.tp_peer_dev_;
        streams[0] = &devs[0]->default_stream();
        streams[1] = &devs[1]->default_stream();
        scs[0] = &model.scratch_for(*devs[0]);
        scs[1] = &model.scratch_for(*devs[1]);
    }

    static bool is_f16_act_dt(DType dt) noexcept {
        return dt == DType::NVFP4_SPLIT || dt == DType::MXFP8;
    }
    static bool is_q8_act_dt(DType dt) noexcept {
        return dt == DType::Q8_0 || dt == DType::Q4_K || dt == DType::Q6_K;
    }

    BufferPtr& alt_h_slot(int r) noexcept {
        return (hs[r].get() == scs[r]->h_a.get()) ? scs[r]->h_b : scs[r]->h_a;
    }

    void record_all_reduce(std::size_t one_side_bytes) noexcept {
        ++m.stats_.all_reduce_collectives;
        m.stats_.cross_device_bytes += one_side_bytes * 2u;
    }

    Status all_reduce_sum(Buffer& b0, Buffer& b1, uint32_t elems, std::size_t one_side_bytes) {
        std::vector<Buffer*> ar_ptrs = {&b0, &b1};
        Status st = m.tp_full_comm_->all_reduce_sum(ar_ptrs, elems);
        if (!st) return st;
        record_all_reduce(one_side_bytes);
        return Status::ok();
    }

    void tp_mark(double& acc) {
        if (!do_prof) return;
        (void)devs[0]->synchronize();
        (void)devs[1]->synchronize();
        acc += tp_step_t.elapsed_ms();
        tp_step_t.reset();
    }

    Status flush_pending_hc() {
        for (int r = 0; r < 2; ++r) {
            if (pending_hc_y[r] && pending_hc_inj[r]) {
                Status rs = m.run_hc_write(*devs[r], *pending_hc_y[r], *pending_hc_inj[r], *hs[r], seq_q);
                pending_hc_y[r].reset();
                pending_hc_inj[r].reset();
                if (!rs) return rs;
            }
        }
        return Status::ok();
    }

    Status init_embeddings_and_g4_ple(BufferPtr h_buf0, std::span<const int32_t> tokens) {
        Device& dev0 = *devs[0];
        Device& dev1 = *devs[1];
        Stream& s0 = *streams[0];
        Stream& s1 = *streams[1];
        auto& sc0 = *scs[0];
        auto& sc1 = *scs[1];
        Status st = Status::ok();
        // 1. Expand narrow embedding -> wide HC stream on GPU0 & GPU1 (zero cross-dev copy when m.pre_uploaded_decode_!)
        BufferPtr h0 = std::move(h_buf0);
        BufferPtr h1;
        if (m.pre_uploaded_decode_ && (m.host_tok_embd_.valid() || (m.tp_peer_token_embd_.buf && sc1.ids))) {
            auto h1_emb = m.ensure_scratch(dev1, sc1.h_a, h_bytes);
            if (!h1_emb) return h1_emb.status();
            if (!m.host_tok_embd_.valid()) {
                if (!(st = dev1.op_embedding(s1, *m.tp_peer_token_embd_.buf, *sc1.ids, **h1_emb,
                                             {.tokens = seq_q, .hidden_dim = H, .vocab_size = m.cfg_.vocab_size,
                                              .weight_dtype = m.tp_peer_token_embd_.dtype, .scale = m.tp_peer_token_embd_.tensor_scale * m.cfg_.embedding_scale}))) return st;
            }
            h1 = *h1_emb;
            if (m.cfg_.is_hc()) {
                auto hw0 = m.ensure_scratch(dev0, sc0.h_b, stream_bytes);
                auto hw1 = m.ensure_scratch(dev1, sc1.h_b, stream_bytes);
                if (!hw0 || !hw1) return Status::out_of_memory("TP=2 HC enter scratch failed");
                const HcParams hp{.tokens = seq_q, .hidden_dim = H, .hc_count = HC};
                if (!(st = dev0.op_hc_enter(s0, *h0, **hw0, hp))) return st;
                if (!(st = dev1.op_hc_enter(s1, *h1, **hw1, hp))) return st;
                h0 = *hw0;
                h1 = *hw1;
            }
        } else {
            if (m.cfg_.is_hc()) {
                auto hw0 = m.ensure_scratch(dev0, sc0.h_b, stream_bytes);
                if (!hw0) return hw0.status();
                const HcParams hp{.tokens = seq_q, .hidden_dim = H, .hc_count = HC};
                if (!(st = dev0.op_hc_enter(s0, *h0, **hw0, hp))) return st;
                h0 = *hw0;
            }
            auto h1_or = m.ensure_scratch(dev1, m.cfg_.is_hc() ? sc1.h_b : sc1.h_a, stream_bytes);
            if (!h1_or) return h1_or.status();
            h1 = *h1_or;
            if (!(st = m.transfer_buffer(dev0, *h0, 0, dev1, *h1, 0, stream_bytes))) return st;
        }

        hs[0] = std::move(h0);
        hs[1] = std::move(h1);
        // Gemma 4 E2B/E4B Per-Layer Inputs: compute replicated [seq_q, L, ple_d] on BOTH GPUs concurrently!
        if (m.g4_ple_active_ && m.ple_table_.valid() && m.g4_ple_model_proj_.buf && m.tp_peer_g4_ple_model_proj_.buf &&
            (!tokens.empty() || m.pre_uploaded_decode_)) {
            const uint32_t ple_d = m.cfg_.gemma4_ple_dim;
            const uint32_t ple_total_d = m.cfg_.num_layers * ple_d;
            const std::size_t ple_bytes = static_cast<std::size_t>(seq_q) * ple_total_d * sizeof(float);
            std::vector<float> ple_h;
            if (!m.pre_uploaded_decode_) {
                ple_h.assign(static_cast<std::size_t>(seq_q) * ple_total_d, 0.0f);
                const float tok_sc = std::sqrt(static_cast<float>(ple_d) * 0.5f);
                const auto* tb = static_cast<const uint8_t*>(m.ple_table_.data);
                for (uint32_t t = 0; t < seq_q; ++t) {
                    const int32_t tid = (t < tokens.size()) ? tokens[t] : 0;
                    if (tid >= 0 && static_cast<uint64_t>(tid) < m.ple_table_.num_rows) {
                        float* dst = ple_h.data() + static_cast<std::size_t>(t) * ple_total_d;
                        dequantize_row(m.ple_table_.dtype, tb + static_cast<uint64_t>(tid) * m.ple_table_.row_bytes, dst, ple_total_d);
                        for (uint32_t j = 0; j < ple_total_d; ++j) dst[j] *= tok_sc;
                    }
                }
            }
            const float proj_eps = m.cfg_.rms_norm_eps * static_cast<float>(H);
            for (int r = 0; r < 2; ++r) {
                auto pe_or = m.ensure_scratch(*devs[r], scs[r]->ple_emb, ple_bytes);
                auto pa_or = m.ensure_scratch(*devs[r], scs[r]->g4_ple_all, ple_bytes);
                if (!pe_or || !pa_or) return Status::out_of_memory("TP=2 Gemma4 PLE scratch failed");
                if (!m.pre_uploaded_decode_) {
                    if (!(st = devs[r]->copy_to_device_async(*streams[r], **pe_or, 0, ple_h.data(), ple_bytes))) return st;
                }
                const WeightBuf& mproj = (r == 0) ? m.g4_ple_model_proj_ : m.tp_peer_g4_ple_model_proj_;
                const WeightBuf& pnorm = (r == 0) ? m.g4_ple_proj_norm_ : m.tp_peer_g4_ple_proj_norm_;
                if (!(st = devs[r]->op_gemm(*streams[r], *hs[r], *mproj.buf, **pa_or,
                                            {.M = seq_q, .N = ple_total_d, .K = H, .trans_b = true, .b_dtype = mproj.dtype}))) return st;
                if (!(st = devs[r]->op_rmsnorm(*streams[r], **pa_or, *pnorm.buf, **pa_or,
                                               {.rows = seq_q * m.cfg_.num_layers, .cols = ple_d, .eps = proj_eps, .add_one = false}))) return st;
                if (!(st = devs[r]->op_add(*streams[r], **pa_or, **pe_or, **pa_or, {.count = seq_q * ple_total_d}))) return st;
                g4_ple_all[r] = *pa_or;
            }
        }

        return Status::ok();
    }

    Status prune_to_last_token() {
        Status st = Status::ok();
        const std::size_t last_h_off = static_cast<std::size_t>(seq_q - 1u) * stream_dim * sizeof(float);
        const std::size_t one_h_bytes = static_cast<std::size_t>(stream_dim) * sizeof(float);
        const std::size_t ple_row_bytes = static_cast<std::size_t>(m.cfg_.num_layers) * m.cfg_.gemma4_ple_dim * sizeof(float);
        const std::size_t ple_last_off = static_cast<std::size_t>(seq_q - 1u) * ple_row_bytes;
        for (int r = 0; r < 2; ++r) {
            BufferPtr& alt = alt_h_slot(r);
            auto h1_or = m.ensure_scratch(*devs[r], alt, one_h_bytes);
            if (!h1_or) return h1_or.status();
            if (!(st = devs[r]->copy_buffer(*streams[r], *hs[r], last_h_off, **h1_or, 0, one_h_bytes))) return st;
            hs[r] = *h1_or;
            if (g4_ple_all[r]) {
                if (!(st = devs[r]->copy_buffer(*streams[r], *g4_ple_all[r], ple_last_off, *g4_ple_all[r], 0, ple_row_bytes))) return st;
            }
        }
        attn_prenorm_ready = false;
        pos_offset += (seq_q - 1u);
        seq_q = 1u;
        h_bytes = static_cast<std::size_t>(H) * sizeof(float);
        stream_bytes = one_h_bytes;
        m.last_trunk_pruned_ = true;

        return Status::ok();
    }

    Status run_qwen4_ple(uint32_t l, std::span<const int32_t> tokens) {
        TransformerModel::LayerWeights* lws[2] = {&m.layers_[l], &m.tp_peer_layers_[l]};
        Status st = Status::ok();
        if (!(st = flush_pending_hc())) return st;
        const uint32_t ple_ed = m.ple_state_.embed_dim();
        const std::size_t ple_bytes = static_cast<std::size_t>(seq_q) * ple_ed * sizeof(float);
        std::vector<float> ple_emb_h;
        if (!m.pre_uploaded_decode_) {
            ple_emb_h.assign(static_cast<std::size_t>(seq_q) * ple_ed, 0.0f);
            ple_hash_and_gather_f32(m.ple_state_, m.ple_table_, tokens,
                                    m.cfg_.ple_layer_multipliers, m.cfg_.ple_head_vocab_sizes,
                                    m.cfg_.ple_head_offsets, ple_emb_h.data());
        }
        const PleGpuParams pp{
            .seq_len = seq_q, .hidden_dim = H, .hc_count = HC,
            .conv_width = m.ple_state_.conv_width, .dilation = m.ple_state_.dilation,
            .rms_eps = m.cfg_.rms_norm_eps, .add_one = m.cfg_.rms_norm_add_one,
        };
        for (int r = 0; r < 2; ++r) {
            auto pe = m.ensure_scratch(*devs[r], scs[r]->ple_emb, ple_bytes);
            auto pk = m.ensure_scratch(*devs[r], scs[r]->hc_gate, stream_bytes);
            auto pv = m.ensure_scratch(*devs[r], scs[r]->post_norm, h_bytes);
            if (!pe || !pk || !pv) return Status::out_of_memory("TP=2 PLE scratch failed");
            if (!m.pre_uploaded_decode_) {
                if (!(st = devs[r]->copy_to_device_async(*streams[r], **pe, 0, ple_emb_h.data(), ple_bytes))) return st;
            }
            if (!(st = devs[r]->op_gemm(*streams[r], **pe, *lws[r]->ple.key_proj.buf, **pk,
                                        {.M = seq_q, .N = stream_dim, .K = ple_ed, .trans_b = true, .alpha = lws[r]->ple.key_proj.tensor_scale, .b_dtype = lws[r]->ple.key_proj.dtype}))) return st;
            if (!(st = devs[r]->op_gemm(*streams[r], **pe, *lws[r]->ple.value_proj.buf, **pv,
                                        {.M = seq_q, .N = H, .K = ple_ed, .trans_b = true, .alpha = lws[r]->ple.value_proj.tensor_scale, .b_dtype = lws[r]->ple.value_proj.dtype, .reuse_a_preq = true}))) return st;
            if (m.mtp_.snap_active && seq_q > 1u && seq_q <= MtpState::kMaxSnaps) {
                const std::size_t pk_row_b = static_cast<std::size_t>(stream_dim) * sizeof(float);
                const std::size_t pv_row_b = static_cast<std::size_t>(H) * sizeof(float);
                auto pk1 = m.ensure_scratch(*devs[r], m.mtp_.ple_1_pk[r], pk_row_b);
                auto pv1 = m.ensure_scratch(*devs[r], m.mtp_.ple_1_pv[r], pv_row_b);
                auto h1s = m.ensure_scratch(*devs[r], m.mtp_.ple_1_h[r], pk_row_b);
                if (!pk1 || !pv1 || !h1s) return Status::out_of_memory("MTP PLE 1-tok scratch failed");
                PleGpuParams pp1 = pp;
                pp1.seq_len = 1u;
                for (uint32_t t = 0u; t < seq_q; ++t) {
                    if (!(st = devs[r]->copy_buffer(*streams[r], **pk, t * pk_row_b, **pk1, 0, pk_row_b))) return st;
                    if (!(st = devs[r]->copy_buffer(*streams[r], **pv, t * pv_row_b, **pv1, 0, pv_row_b))) return st;
                    if (!(st = devs[r]->copy_buffer(*streams[r], *hs[r], t * pk_row_b, **h1s, 0, pk_row_b))) return st;
                    if (!(st = devs[r]->op_ple_gate_conv_add(*streams[r], **pk1, **pv1,
                                                             *lws[r]->ple.norm_key_dev, *lws[r]->ple.norm_query_dev,
                                                             *lws[r]->ple.norm_conv_dev, *lws[r]->ple.conv1d_dev,
                                                             *lws[r]->ple.conv_hist_dev, **h1s, pp1))) return st;
                    if (!(st = devs[r]->copy_buffer(*streams[r], **h1s, 0, *hs[r], t * pk_row_b, pk_row_b))) return st;
                    if (t + 1u < seq_q && m.mtp_.snap_ple[t][r]) {
                        if (!(st = devs[r]->copy_buffer(*streams[r], *lws[r]->ple.conv_hist_dev, 0,
                                                        *m.mtp_.snap_ple[t][r], 0,
                                                        lws[r]->ple.conv_hist_dev->size_bytes()))) return st;
                    }
                }
            } else {
                if (!(st = devs[r]->op_ple_gate_conv_add(*streams[r], **pk, **pv,
                                                         *lws[r]->ple.norm_key_dev, *lws[r]->ple.norm_query_dev,
                                                         *lws[r]->ple.norm_conv_dev, *lws[r]->ple.conv1d_dev,
                                                         *lws[r]->ple.conv_hist_dev, *hs[r], pp))) return st;
            }
        }
        tp_mark(tp_ple_ms);

        return Status::ok();
    }

    Status run_pre_attn_norm_or_hc(uint32_t l, BufferPtr norm_b[2], BufferPtr proj_out[2],
                                   BufferPtr attn_hc_inj[2], BufferPtr shortcut_b[2]) {
        TransformerModel::LayerWeights* lws[2] = {&m.layers_[l], &m.tp_peer_layers_[l]};
        Status st = Status::ok();
        for (int r = 0; r < 2; ++r) {
            auto nb = m.ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
            auto po = m.ensure_scratch(*devs[r], scs[r]->proj_out, h_bytes);
            if (!nb || !po) return Status::out_of_memory("TP=2 attn scratch failed");
            norm_b[r] = *nb;
            proj_out[r] = *po;
            if (m.cfg_.is_hc() && m.cfg_.hc_static) {
                if (lws[r]->shc_moe_read.buf && lws[r]->ffn_pre_exp_norm.buf) {
                    auto sb = m.ensure_scratch(*devs[r], scs[r]->moe_shortcut, h_bytes);
                    if (!sb) return sb.status();
                    shortcut_b[r] = *sb;
                    if (!shortcut_prenorm_ready) {
                        if (!(st = m.run_static_hc_read(*devs[r], *hs[r], *lws[r]->shc_moe_read.buf, *lws[r]->ffn_pre_exp_norm.buf, *shortcut_b[r], seq_q))) return st;
                    }
                }
                if (!attn_prenorm_ready) {
                    if (!(st = m.run_static_hc_read(*devs[r], *hs[r], *lws[r]->shc_attn.read.buf, *lws[r]->attn_norm.buf, *norm_b[r], seq_q))) return st;
                }
            } else if (m.cfg_.is_hc()) {
                auto inj = m.ensure_scratch(*devs[r], scs[r]->hc_inj, static_cast<std::size_t>(seq_q) * HC * sizeof(float));
                if (!inj) return inj.status();
                attn_hc_inj[r] = *inj;
                if (!(st = m.run_hc_read(*devs[r], *hs[r], lws[r]->hc_attn, *norm_b[r], attn_hc_inj[r].get(), seq_q,
                                       pending_hc_y[r].get(), pending_hc_inj[r].get()))) return st;
                pending_hc_y[r].reset();
                pending_hc_inj[r].reset();
            } else if (!attn_prenorm_ready) {
                if (!(st = devs[r]->op_rmsnorm(*streams[r], *hs[r], *lws[r]->attn_norm.buf, *norm_b[r],
                                               {.rows = seq_q, .cols = H, .eps = m.cfg_.rms_norm_eps, .add_one = m.cfg_.rms_norm_add_one}))) return st;
            }
        }
        attn_prenorm_ready = false;
        shortcut_prenorm_ready = false;

        return Status::ok();
    }

    Status run_gdn_sublayer(uint32_t l, BufferPtr norm_b[2], BufferPtr proj_out[2]) {
        TransformerModel::LayerWeights* lws[2] = {&m.layers_[l], &m.tp_peer_layers_[l]};
        Status st = Status::ok();
        const uint32_t R = std::max<uint32_t>(1u, m.cfg_.gdn_householder_count);
        for (int r = 0; r < 2; ++r) {
            auto& lw = *lws[r];
            const uint32_t conv_d = lw.gdn_state.conv_dim;
            const uint32_t nv = lw.gdn_state.n_v_heads;
            const uint32_t hv = lw.gdn_state.head_v_dim;
            const uint32_t v_dim = nv * hv;
            const bool has_qkvz = (lw.gdn_in_qkvz.buf != nullptr);
            const bool has_ba   = (lw.gdn_in_ba.buf != nullptr);
            const uint32_t qkvz_cols = has_qkvz ? (conv_d + v_dim) : conv_d;
            const uint32_t ba_cols   = has_ba ? (2u * nv) : (R * nv);

            auto qkvz_or = m.ensure_scratch(*devs[r], scs[r]->gdn_qkvz, static_cast<std::size_t>(seq_q) * qkvz_cols * sizeof(float));
            auto gdn_o   = m.ensure_scratch(*devs[r], scs[r]->gdn_out, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
            if (!qkvz_or || !gdn_o) return Status::out_of_memory("TP=2 GDN scratch failed");

            BufferPtr z_sep, ba_b, a_sep;
            bool gdn_multi_done = false;
            const bool qkv_is_q8 = has_qkvz ? (lw.gdn_in_qkvz.dtype == DType::Q8_0)
                                            : (lw.gdn_in_qkv.buf != nullptr && lw.gdn_in_qkv.dtype == DType::Q8_0);
            if (seq_q <= 6u && qkv_is_q8) {
                Device::GemmMultiOut mouts[4];
                uint32_t mcnt = 0u;
                if (has_qkvz) {
                    mouts[mcnt++] = {lw.gdn_in_qkvz.buf.get(), qkvz_or->get(), qkvz_cols, 0u, qkvz_cols, DType::Q8_0, lw.gdn_in_qkvz.tensor_scale, 0.0f};
                } else {
                    mouts[mcnt++] = {lw.gdn_in_qkv.buf.get(), qkvz_or->get(), conv_d, 0u, conv_d, DType::Q8_0, lw.gdn_in_qkv.tensor_scale, 0.0f};
                }
                bool all_q8 = true;
                if (!has_qkvz && lw.gdn_in_z.buf) {
                    if (lw.gdn_in_z.dtype == DType::Q8_0) {
                        auto zb = m.ensure_scratch(*devs[r], scs[r]->q_gate, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
                        if (!zb) return zb.status();
                        z_sep = *zb;
                        mouts[mcnt++] = {lw.gdn_in_z.buf.get(), z_sep.get(), v_dim, 0u, v_dim, DType::Q8_0, lw.gdn_in_z.tensor_scale, 0.0f};
                    } else {
                        all_q8 = false;
                    }
                }
                if (has_ba) {
                    if (lw.gdn_in_ba.dtype == DType::Q8_0) {
                        auto bab = m.ensure_scratch(*devs[r], scs[r]->gdn_ba, static_cast<std::size_t>(seq_q) * ba_cols * sizeof(float));
                        if (!bab) return bab.status();
                        ba_b = *bab;
                        mouts[mcnt++] = {lw.gdn_in_ba.buf.get(), ba_b.get(), ba_cols, 0u, ba_cols, DType::Q8_0, lw.gdn_in_ba.tensor_scale, 0.0f};
                    } else {
                        all_q8 = false;
                    }
                } else {
                    if (lw.gdn_in_b.buf) {
                        if (lw.gdn_in_b.dtype == DType::Q8_0) {
                            auto bb = m.ensure_scratch(*devs[r], scs[r]->gdn_ba, static_cast<std::size_t>(seq_q) * (R * nv) * sizeof(float));
                            if (!bb) return bb.status();
                            ba_b = *bb;
                            mouts[mcnt++] = {lw.gdn_in_b.buf.get(), ba_b.get(), R * nv, 0u, R * nv, DType::Q8_0, lw.gdn_in_b.tensor_scale, 0.0f};
                        } else {
                            all_q8 = false;
                        }
                    }
                    if (lw.gdn_in_a.buf) {
                        if (lw.gdn_in_a.dtype == DType::Q8_0) {
                            auto ab = m.ensure_scratch(*devs[r], scs[r]->attn_out, static_cast<std::size_t>(seq_q) * nv * sizeof(float));
                            if (!ab) return ab.status();
                            a_sep = *ab;
                            mouts[mcnt++] = {lw.gdn_in_a.buf.get(), a_sep.get(), nv, 0u, nv, DType::Q8_0, lw.gdn_in_a.tensor_scale, 0.0f};
                        } else {
                            all_q8 = false;
                        }
                    }
                }
                if (all_q8 && mcnt >= 2u && devs[r]->op_gemm_multi(*streams[r], *norm_b[r], mouts, mcnt, seq_q, H).is_ok()) {
                    gdn_multi_done = true;
                }
            }
            if (!gdn_multi_done) {
                if (has_qkvz) {
                    if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.gdn_in_qkvz.buf, **qkvz_or,
                                                {.M = seq_q, .N = qkvz_cols, .K = H, .trans_b = true, .alpha = lw.gdn_in_qkvz.tensor_scale, .b_dtype = lw.gdn_in_qkvz.dtype, .reuse_a_preq = true}))) return st;
                } else {
                    if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.gdn_in_qkv.buf, **qkvz_or,
                                                {.M = seq_q, .N = conv_d, .K = H, .trans_b = true, .alpha = lw.gdn_in_qkv.tensor_scale, .b_dtype = lw.gdn_in_qkv.dtype, .reuse_a_preq = true}))) return st;
                }
                if (!has_qkvz && lw.gdn_in_z.buf) {
                    auto zb = m.ensure_scratch(*devs[r], scs[r]->q_gate, static_cast<std::size_t>(seq_q) * v_dim * sizeof(float));
                    if (!zb) return zb.status();
                    if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.gdn_in_z.buf, **zb,
                                                {.M = seq_q, .N = v_dim, .K = H, .trans_b = true, .alpha = lw.gdn_in_z.tensor_scale, .b_dtype = lw.gdn_in_z.dtype, .reuse_a_preq = true}))) return st;
                    z_sep = *zb;
                }
                if (has_ba) {
                    auto bab = m.ensure_scratch(*devs[r], scs[r]->gdn_ba, static_cast<std::size_t>(seq_q) * ba_cols * sizeof(float));
                    if (!bab) return bab.status();
                    if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.gdn_in_ba.buf, **bab,
                                                {.M = seq_q, .N = ba_cols, .K = H, .trans_b = true, .alpha = lw.gdn_in_ba.tensor_scale, .b_dtype = lw.gdn_in_ba.dtype, .reuse_a_preq = true}))) return st;
                    ba_b = *bab;
                } else {
                    if (lw.gdn_in_b.buf) {
                        auto bb = m.ensure_scratch(*devs[r], scs[r]->gdn_ba, static_cast<std::size_t>(seq_q) * (R * nv) * sizeof(float));
                        if (!bb) return bb.status();
                        if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.gdn_in_b.buf, **bb,
                                                    {.M = seq_q, .N = R * nv, .K = H, .trans_b = true, .alpha = lw.gdn_in_b.tensor_scale, .b_dtype = lw.gdn_in_b.dtype, .reuse_a_preq = true}))) return st;
                        ba_b = *bb;
                    }
                    if (lw.gdn_in_a.buf) {
                        auto ab = m.ensure_scratch(*devs[r], scs[r]->attn_out, static_cast<std::size_t>(seq_q) * nv * sizeof(float));
                        if (!ab) return ab.status();
                        if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.gdn_in_a.buf, **ab,
                                                    {.M = seq_q, .N = nv, .K = H, .trans_b = true, .alpha = lw.gdn_in_a.tensor_scale, .b_dtype = lw.gdn_in_a.dtype, .reuse_a_preq = true}))) return st;
                        a_sep = *ab;
                    }
                }
            }
        }
        tp_mark(tp_gdn_proj_ms);

        for (int r = 0; r < 2; ++r) {
            auto& lw = *lws[r];
            const uint32_t conv_d = lw.gdn_state.conv_dim;
            const uint32_t nv = lw.gdn_state.n_v_heads;
            const uint32_t hv = lw.gdn_state.head_v_dim;
            const uint32_t v_dim = nv * hv;
            const bool has_qkvz = (lw.gdn_in_qkvz.buf != nullptr);
            const bool has_ba   = (lw.gdn_in_ba.buf != nullptr);
            const GdnGpuParams gp{
                .seq_len = seq_q, .conv_dim = conv_d, .conv_kernel = lw.gdn_state.conv_kernel,
                .n_k_heads = lw.gdn_state.n_k_heads, .n_v_heads = nv, .head_k_dim = lw.gdn_state.head_k_dim, .head_v_dim = hv,
                .qkvz_stride = has_qkvz ? (conv_d + v_dim) : conv_d,
                .ba_stride = has_ba ? (2u * nv) : (R * nv),
                .norm_eps = m.cfg_.rms_norm_eps,
                .a_is_neg_exp = lw.gdn_a_is_neg_exp,
                .sigmoid_gate = m.cfg_.gdn_sigmoid_gate,
                .tiled_v_heads = m.cfg_.gdn_tiled_v_heads,
                .householder_count = R,
                .decay_min = m.cfg_.gdn_decay_min,
                .gate_before_norm = m.cfg_.gdn_gate_before_norm,
            };
            Buffer* sc_slab = (m.mtp_.snap_active && seq_q > 1u && seq_q <= MtpState::kMaxSnaps && l < m.mtp_.snap_conv_slab.size())
                                  ? m.mtp_.snap_conv_slab[l][r].get() : nullptr;
            Buffer* ss_slab = (m.mtp_.snap_active && seq_q > 1u && seq_q <= MtpState::kMaxSnaps && l < m.mtp_.snap_ssm_slab.size())
                                  ? m.mtp_.snap_ssm_slab[l][r].get() : nullptr;
            if (!(st = devs[r]->op_gdn_step(
                      *streams[r], *scs[r]->gdn_qkvz,
                      (!has_qkvz && lw.gdn_in_z.buf) ? scs[r]->q_gate.get() : nullptr,
                      *scs[r]->gdn_ba,
                      (!has_ba && lw.gdn_in_a.buf) ? scs[r]->attn_out.get() : nullptr,
                      *lw.gdn_conv_w_dev, lw.gdn_a_log_dev.get(), lw.gdn_dt_bias_dev.get(),
                      lw.gdn_norm_w_dev.get(), *lw.gdn_conv_state_dev, *lw.gdn_ssm_state_dev,
                      *scs[r]->gdn_out, gp, sc_slab, ss_slab))) return st;
        }
        tp_mark(tp_gdn_step_ms);

        for (int r = 0; r < 2; ++r) {
            auto& lw = *lws[r];
            const uint32_t v_dim = lw.gdn_state.n_v_heads * lw.gdn_state.head_v_dim;
            if (!(st = devs[r]->op_gemm(*streams[r], *scs[r]->gdn_out, *lw.gdn_out.buf, *proj_out[r],
                                        {.M = seq_q, .N = H, .K = v_dim, .trans_b = true, .alpha = lw.gdn_out.tensor_scale, .b_dtype = lw.gdn_out.dtype, .reuse_a_preq = true}))) return st;
        }
        const bool fuse_attn_shc = (m.cfg_.is_hc() && m.cfg_.hc_static && !lws[0]->post_attn_norm.buf);
        const bool fuse_attn_dhc = (m.cfg_.is_hc() && !m.cfg_.hc_static && !lws[0]->post_attn_norm.buf &&
                                    seq_q <= 8u && lws[0]->has_ffn && lws[0]->hc_ffn.norm.buf != nullptr);
        if (!fuse_attn_shc && !fuse_attn_dhc) {
            if (!(st = all_reduce_sum(*proj_out[0], *proj_out[1], seq_q * H, h_bytes))) return st;
        }
        tp_mark(tp_gdn_out_ms);

        return Status::ok();
    }

    Status run_attn_sublayer(uint32_t l, BufferPtr norm_b[2], BufferPtr proj_out[2]) {
        TransformerModel::LayerWeights* lws[2] = {&m.layers_[l], &m.tp_peer_layers_[l]};
        Status st = Status::ok();
        // Head-Split Attention on BOTH GPUs concurrently (supports per-layer head_dim, shared-KV, attn_k_eq_v, v_norm, proportional_rope)!
        const uint32_t lhd = m.cfg_.layer_hd(l);
        const uint32_t layer_rdim = (l < m.cfg_.layer_rope_dim.size() && m.cfg_.layer_rope_dim[l] > 0u) ? m.cfg_.layer_rope_dim[l] : m.cfg_.rope_dim;
        const int32_t kv_src_l = m.cfg_.kv_source_layer(l);
        const uint32_t kv_layer = (kv_src_l >= 0) ? static_cast<uint32_t>(kv_src_l) : l;
        for (int r = 0; r < 2; ++r) {
            auto& lw = *lws[r];
            const uint32_t sq_h = lw.tp_num_q_heads;
            const uint32_t skv_h = lw.tp_num_kv_heads;
            const uint32_t sq_dim = sq_h * lhd;
            const uint32_t skv_dim = skv_h * lhd;
            auto qb = m.ensure_scratch(*devs[r], scs[r]->q, static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
            if (!qb) return Status::out_of_memory("TP=2 Q scratch failed");
            BufferPtr k_ptr, v_ptr;
            if (kv_src_l < 0) {
                auto kb = m.ensure_scratch(*devs[r], scs[r]->k, static_cast<std::size_t>(seq_q) * skv_dim * sizeof(float));
                if (!kb) return Status::out_of_memory("TP=2 K scratch failed");
                k_ptr = *kb;
                if (lw.attn_k_eq_v) {
                    v_ptr = k_ptr;
                } else {
                    auto vb = m.ensure_scratch(*devs[r], scs[r]->v, static_cast<std::size_t>(seq_q) * skv_dim * sizeof(float));
                    if (!vb) return Status::out_of_memory("TP=2 V scratch failed");
                    v_ptr = *vb;
                }
            }

            bool fused_qkvg_done = false;
            if (kv_src_l >= 0) {
                if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wq.buf, **qb,
                                            {.M = seq_q, .N = sq_dim, .K = H, .trans_b = true, .alpha = lw.wq.tensor_scale, .b_dtype = lw.wq.dtype, .reuse_a_preq = true}))) return st;
                fused_qkvg_done = true;
            } else if (lw.attn_has_output_gate) {
                auto qgb = m.ensure_scratch(*devs[r], scs[r]->qg, static_cast<std::size_t>(seq_q) * 2u * sq_dim * sizeof(float));
                auto qgate = m.ensure_scratch(*devs[r], scs[r]->q_gate, static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
                if (!qgb || !qgate) return Status::out_of_memory("TP=2 Q-gate scratch failed");
                if (!lw.attn_k_eq_v && seq_q <= 6u && lw.wq.dtype == DType::Q8_0 && lw.wk.dtype == DType::Q8_0 && lw.wv.dtype == DType::Q8_0) {
                    const Device::GemmMultiOut mouts[3] = {
                        {lw.wq.buf.get(), qgb->get(),  2u * sq_dim, 0u, 2u * sq_dim, DType::Q8_0, lw.wq.tensor_scale, 0.0f},
                        {lw.wk.buf.get(), k_ptr.get(), skv_dim,     0u, skv_dim,     DType::Q8_0, lw.wk.tensor_scale, 0.0f},
                        {lw.wv.buf.get(), v_ptr.get(), skv_dim,     0u, skv_dim,     DType::Q8_0, lw.wv.tensor_scale, 0.0f},
                    };
                    if (devs[r]->op_gemm_multi(*streams[r], *norm_b[r], mouts, 3u, seq_q, H).is_ok()) {
                        fused_qkvg_done = true;
                    }
                }
                if (!fused_qkvg_done) {
                    if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wq.buf, **qgb,
                                                {.M = seq_q, .N = 2u * sq_dim, .K = H, .trans_b = true, .alpha = lw.wq.tensor_scale, .b_dtype = lw.wq.dtype, .reuse_a_preq = true}))) return st;
                }
                if (!(st = devs[r]->op_q_gate_split(*streams[r], **qgb, **qb, **qgate,
                                                    {.tokens = seq_q, .n_heads = sq_h, .head_dim = lhd}))) return st;
            } else {
                const bool same_dt = (lw.wq.dtype == lw.wk.dtype && (lw.attn_k_eq_v || lw.wq.dtype == lw.wv.dtype) &&
                                      (!lw.attn_gate.buf || lw.wq.dtype == lw.attn_gate.dtype));
                if (!lw.attn_k_eq_v && same_dt && is_f16_act_dt(lw.wq.dtype) &&
                    seq_q >= 1u && seq_q <= 6u) {
                    Buffer* g_out = nullptr;
                    if (lw.attn_gate.buf) {
                        auto qgate = m.ensure_scratch(*devs[r], scs[r]->q_gate, static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
                        if (!qgate) return qgate.status();
                        g_out = qgate->get();
                    }
                    Status fq = devs[r]->op_fused_qkvg(
                        *streams[r], *norm_b[r],
                        *lw.wq.buf, lw.attn_gate.buf.get(), *lw.wk.buf, *lw.wv.buf,
                        **qb, g_out, *k_ptr, *v_ptr,
                        seq_q, sq_dim, lw.attn_gate.buf ? sq_dim : 0u, skv_dim, skv_dim, H,
                        lw.wq.dtype, lw.wq.tensor_scale, lw.attn_gate.tensor_scale,
                        lw.wk.tensor_scale, lw.wv.tensor_scale, true);
                    if (fq.is_ok()) fused_qkvg_done = true;
                    else if (fq.code() != StatusCode::Unimplemented) return fq;
                } else if (same_dt && lw.wq.dtype == DType::Q8_0 && !lw.attn_gate.buf &&
                           seq_q >= 1u && seq_q <= 6u) {
                    const Device::GemmMultiOut mouts[3] = {
                        {lw.wq.buf.get(), qb->get(),   sq_dim,  0u, sq_dim,  DType::Q8_0, lw.wq.tensor_scale, 0.0f},
                        {lw.wk.buf.get(), k_ptr.get(), skv_dim, 0u, skv_dim, DType::Q8_0, lw.wk.tensor_scale, 0.0f},
                        {lw.wv.buf.get(), v_ptr.get(), skv_dim, 0u, skv_dim, DType::Q8_0, lw.wv.tensor_scale, 0.0f},
                    };
                    const uint32_t mcnt = lw.attn_k_eq_v ? 2u : 3u;
                    if (devs[r]->op_gemm_multi(*streams[r], *norm_b[r], mouts, mcnt, seq_q, H).is_ok()) {
                        fused_qkvg_done = true;
                    }
                } else if (!lw.attn_k_eq_v && kv_src_l < 0 && !lw.attn_gate.buf && seq_q == 1u &&
                           lw.wq.dtype == DType::Q4_K && lw.wk.dtype == DType::Q4_K &&
                           (lw.wv.dtype == DType::Q4_K || lw.wv.dtype == DType::Q6_K) &&
                           lw.wq.tensor_scale == 1.0f && lw.wk.tensor_scale == 1.0f && lw.wv.tensor_scale == 1.0f) {
                    Status fq = devs[r]->op_fused_qkv(*streams[r], *norm_b[r],
                                                      *lw.wq.buf, *lw.wk.buf, *lw.wv.buf,
                                                      **qb, *k_ptr, *v_ptr,
                                                      seq_q, sq_dim, skv_dim, H, lw.wq.dtype, lw.wk.dtype, lw.wv.dtype);
                    if (fq.is_ok()) fused_qkvg_done = true;
                    else if (fq.code() != StatusCode::Unimplemented) return fq;
                }
                if (!fused_qkvg_done) {
                    if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wq.buf, **qb,
                                                make_gemm_params(lw.wq, seq_q, sq_dim, H, true, 0.0f, 0u, 0u, 0u, 1.0f, QsGemmRole::Qkv)))) return st;
                    m.record_gemm_telemetry(*devs[r], lw.wq, seq_q);
                    if (lw.attn_gate.buf) {
                        auto qgate = m.ensure_scratch(*devs[r], scs[r]->q_gate, static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
                        if (!qgate) return qgate.status();
                        if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.attn_gate.buf, **qgate,
                                                    make_gemm_params(lw.attn_gate, seq_q, sq_dim, H, true, 0.0f, 0u, 0u, 0u, 1.0f, QsGemmRole::Qkv)))) return st;
                        m.record_gemm_telemetry(*devs[r], lw.attn_gate, seq_q);
                    }
                }
            }
            if (!fused_qkvg_done && kv_src_l < 0) {
                if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wk.buf, *k_ptr,
                                            make_gemm_params(lw.wk, seq_q, skv_dim, H, true, 0.0f, 0u, 0u, 0u, 1.0f, QsGemmRole::Qkv)))) return st;
                m.record_gemm_telemetry(*devs[r], lw.wk, seq_q);
                if (!lw.attn_k_eq_v) {
                    if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wv.buf, *v_ptr,
                                                make_gemm_params(lw.wv, seq_q, skv_dim, H, true, 0.0f, 0u, 0u, 0u, 1.0f, QsGemmRole::Qkv)))) return st;
                    m.record_gemm_telemetry(*devs[r], lw.wv, seq_q);
                }
            }
            if (lw.bq.buf && !(st = devs[r]->op_bias_add(*streams[r], *lw.bq.buf, **qb, {.rows = seq_q, .cols = sq_dim}))) return st;
            if (kv_src_l < 0) {
                if (lw.bk.buf && !(st = devs[r]->op_bias_add(*streams[r], *lw.bk.buf, *k_ptr, {.rows = seq_q, .cols = skv_dim}))) return st;
                if (!lw.attn_k_eq_v && lw.bv.buf && !(st = devs[r]->op_bias_add(*streams[r], *lw.bv.buf, *v_ptr, {.rows = seq_q, .cols = skv_dim}))) return st;
            }

            const bool l_no_rope = m.cfg_.layer_is_no_rope(l);
            const QkNormRopeParams qkrp{
                .tokens = seq_q, .n_q_heads = sq_h, .n_kv_heads = (kv_src_l >= 0) ? 0u : skv_h,
                .head_dim = lhd, .pos_offset = pos_offset,
                .theta = m.cfg_.layer_theta(l), .eps = m.cfg_.rms_norm_eps,
                .neox_style = m.cfg_.rope_neox, .add_one = m.cfg_.qk_norm_add_one,
                .rope_dim = layer_rdim,
                .weightless_qk_norm = m.cfg_.weightless_qk_norm,
                .skip_rope = l_no_rope,
                .v_norm = m.cfg_.has_v_norm,
                .rope_proportional = m.cfg_.layer_is_rope_proportional(l)};
            if (kv_src_l >= 0) {
                if (!(st = devs[r]->op_qk_norm_rope(*streams[r], **qb, **qb, lw.q_norm.buf.get(), nullptr, qkrp))) return st;
            } else {
                bool fused_qk_kv = false;
                if (m.kv_cache_.ensure_blocks_for(pos_offset + seq_q).is_ok()) {
                    Status fk = devs[r]->op_qk_norm_rope_kv_store(
                        *streams[r], **qb, *k_ptr, *v_ptr,
                        lw.q_norm.buf.get(), lw.k_norm.buf.get(),
                        m.kv_cache_.k_buffer_mut(l, static_cast<uint32_t>(r)),
                        m.kv_cache_.v_buffer_mut(l, static_cast<uint32_t>(r)),
                        qkrp, m.kv_cache_.layer_kv_dtype(l));
                    if (fk.is_ok()) fused_qk_kv = true;
                }
                if (!fused_qk_kv) {
                    BufferPtr v_norm_buf = v_ptr;
                    if (m.cfg_.has_v_norm || lw.attn_k_eq_v) {
                        const std::size_t v_elems = static_cast<std::size_t>(seq_q) * skv_dim;
                        std::vector<float> vh(v_elems);
                        if (!(st = devs[r]->copy_from_device(vh.data(), *v_ptr, 0, v_elems * sizeof(float)))) return st;
                        if (m.cfg_.has_v_norm) {
                            const uint32_t n_vh = seq_q * skv_h;
                            for (uint32_t hi = 0; hi < n_vh; ++hi) {
                                float* hp = vh.data() + static_cast<std::size_t>(hi) * lhd;
                                double ss = 0.0;
                                for (uint32_t d = 0; d < lhd; ++d) ss += static_cast<double>(hp[d]) * hp[d];
                                const float inv = 1.0f / std::sqrt(static_cast<float>(ss / lhd) + m.cfg_.rms_norm_eps);
                                for (uint32_t d = 0; d < lhd; ++d) hp[d] *= inv;
                            }
                        }
                        auto vb_or = m.ensure_scratch(*devs[r], scs[r]->v, v_elems * sizeof(float));
                        if (!vb_or) return vb_or.status();
                        v_norm_buf = *vb_or;
                        if (!(st = devs[r]->copy_to_device(*v_norm_buf, 0, vh.data(), v_elems * sizeof(float)))) return st;
                    }
                    if (l_no_rope && !m.cfg_.weightless_qk_norm) {
                        if (lw.q_norm.buf && !(st = devs[r]->op_rmsnorm(*streams[r], **qb, *lw.q_norm.buf, **qb,
                                                                        {.rows = seq_q * sq_h, .cols = lhd, .eps = m.cfg_.rms_norm_eps, .add_one = m.cfg_.qk_norm_add_one}))) return st;
                        if (lw.k_norm.buf && !(st = devs[r]->op_rmsnorm(*streams[r], *k_ptr, *lw.k_norm.buf, *k_ptr,
                                                                        {.rows = seq_q * skv_h, .cols = lhd, .eps = m.cfg_.rms_norm_eps, .add_one = m.cfg_.qk_norm_add_one}))) return st;
                    } else {
                        if (!(st = devs[r]->op_qk_norm_rope(*streams[r], **qb, *k_ptr, lw.q_norm.buf.get(), lw.k_norm.buf.get(), qkrp))) return st;
                    }
                    if (!(st = m.kv_cache_.append(l, pos_offset, seq_q, *k_ptr, *v_norm_buf, static_cast<uint32_t>(r)))) return st;
                }
            }
        }
        tp_mark(tp_attn_proj_ms);

        for (int r = 0; r < 2; ++r) {
            auto& lw = *lws[r];
            const uint32_t sq_h = lw.tp_num_q_heads;
            const uint32_t skv_h = (kv_src_l >= 0) ? ((r == 0) ? m.layers_[kv_layer].tp_num_kv_heads : m.tp_peer_layers_[kv_layer].tp_num_kv_heads) : lw.tp_num_kv_heads;
            const uint32_t sq_dim = sq_h * lhd;
            auto ao = m.ensure_scratch(*devs[r], scs[r]->attn_out, static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
            if (!ao) return ao.status();
            const bool wo_f16_preq = is_f16_act_dt(lw.wo.dtype) && seq_q <= 6u;
            const bool wo_q8_preq  = is_q8_act_dt(lw.wo.dtype) && seq_q <= 6u;
            const Buffer* gate_buf = (lw.attn_has_output_gate || lw.attn_gate.buf) ? scs[r]->q_gate.get() : nullptr;
            if (!(st = devs[r]->op_attention(*streams[r], *scs[r]->q,
                                             m.kv_cache_.k_buffer(kv_layer, static_cast<uint32_t>(r)),
                                             m.kv_cache_.v_buffer(kv_layer, static_cast<uint32_t>(r)), **ao,
                                             {.seq_q = seq_q, .seq_kv = seq_kv,
                                              .n_heads = sq_h, .n_kv_heads = skv_h,
                                              .head_dim = lhd, .pos_offset = pos_offset,
                                              .scale = m.cfg_.effective_attn_scale(), .causal = true,
                                              .sliding_window = m.cfg_.layer_window(l),
                                              .logit_softcap = m.cfg_.attn_logit_softcapping,
                                              .kv_dtype = m.kv_cache_.layer_kv_dtype(kv_layer),
                                              .out_gate = gate_buf,
                                              .emit_f16_preq = wo_f16_preq,
                                              .emit_q8_preq = wo_q8_preq}))) return st;
            if (!(st = devs[r]->op_gemm(*streams[r], **ao, *lw.wo.buf, *proj_out[r],
                                        make_gemm_params(lw.wo, seq_q, H, sq_dim, (wo_f16_preq || wo_q8_preq), 0.0f, 0u, 0u, 0u, 1.0f, QsGemmRole::OProj)))) return st;
            m.record_gemm_telemetry(*devs[r], lw.wo, seq_q);
        }
        const bool fuse_attn_shc = (m.cfg_.is_hc() && m.cfg_.hc_static && !lws[0]->post_attn_norm.buf);
        const bool fuse_attn_dhc = (m.cfg_.is_hc() && !m.cfg_.hc_static && !lws[0]->post_attn_norm.buf &&
                                    seq_q <= 8u && lws[0]->has_ffn && lws[0]->hc_ffn.norm.buf != nullptr);
        const bool try_fuse_attn_p2p_sand = (!m.cfg_.is_hc() && lws[0]->post_attn_norm.buf &&
                                             lws[0]->has_ffn && lws[0]->ffn_norm.buf &&
                                             seq_q >= 1u && seq_q <= 6u && H <= 8192u && (H & 7u) == 0u);
        if (!fuse_attn_shc && !fuse_attn_dhc && !try_fuse_attn_p2p_sand) {
            if (!(st = all_reduce_sum(*proj_out[0], *proj_out[1], seq_q * H, h_bytes))) return st;
        }
        tp_mark(tp_attn_sdpa_ms);

        return Status::ok();
    }

    // Deduplicated static-HC P2P all-reduce + write (+ optional fused next-read + shortcut-read) with fallback.
    Status run_static_hc_ar_write_read(Buffer* partial[2],
                                       const Buffer* write_mix[2], const Buffer* write_w[2],
                                       const Buffer* next_read[2], const Buffer* next_norm[2],
                                       const Buffer* next_sc_read[2], const Buffer* next_sc_norm[2],
                                       bool& out_prenorm_ready, bool& out_shortcut_ready) {
        Status fst = Status::unimplemented("try fused write+read");
        if (seq_q <= 8u && m.cfg_.hc_count == 3u && H <= 4096u && (H & 31u) == 0u &&
            next_read[0] && next_norm[0]) {
            auto nn0 = m.ensure_scratch(*devs[0], scs[0]->norm, h_bytes);
            auto nn1 = m.ensure_scratch(*devs[1], scs[1]->norm, h_bytes);
            const bool has_next_sc = (next_sc_read[0] != nullptr && next_sc_norm[0] != nullptr);
            BufferPtr nsc0, nsc1;
            bool sc_ok = true;
            if (has_next_sc) {
                auto sb0 = m.ensure_scratch(*devs[0], scs[0]->moe_shortcut, h_bytes);
                auto sb1 = m.ensure_scratch(*devs[1], scs[1]->moe_shortcut, h_bytes);
                if (sb0 && sb1) { nsc0 = *sb0; nsc1 = *sb1; }
                else sc_ok = false;
            }
            if (nn0 && nn1 && sc_ok) {
                fst = devs[0]->op_allreduce_static_hc_write_read_peer_pair(
                    *devs[1], *partial[0], *partial[1], *hs[0], *hs[1],
                    *write_mix[0], *write_mix[1], *write_w[0], *write_w[1],
                    *next_read[0], *next_read[1], *next_norm[0], *next_norm[1],
                    **nn0, **nn1,
                    has_next_sc ? next_sc_read[0] : nullptr,
                    has_next_sc ? next_sc_read[1] : nullptr,
                    has_next_sc ? next_sc_norm[0] : nullptr,
                    has_next_sc ? next_sc_norm[1] : nullptr,
                    has_next_sc ? nsc0.get() : nullptr,
                    has_next_sc ? nsc1.get() : nullptr,
                    seq_q, H, 3u, m.cfg_.rms_norm_eps, true);
                if (fst) {
                    out_prenorm_ready = true;
                    if (has_next_sc) out_shortcut_ready = true;
                }
            }
        }
        if (!fst) {
            fst = devs[0]->op_allreduce_static_hc_write_peer_pair(
                *devs[1], *partial[0], *partial[1], *hs[0], *hs[1],
                *write_mix[0], *write_mix[1], *write_w[0], *write_w[1],
                seq_q, H, m.cfg_.hc_count);
        }
        if (fst) {
            record_all_reduce(h_bytes);
            return Status::ok();
        }
        Status st = all_reduce_sum(*partial[0], *partial[1], seq_q * H, h_bytes);
        if (!st) return st;
        for (int r = 0; r < 2; ++r) {
            if (!(st = m.run_static_hc_write(*devs[r], *hs[r], *write_mix[r], *write_w[r], *partial[r], seq_q))) return st;
        }
        return Status::ok();
    }

    // Deduplicated dynamic-HC P2P all-reduce + write + next-norm+Q8 with deferred fallback.
    Status run_dyn_hc_ar_write_norm(BufferPtr partial[2], BufferPtr inj[2], const Buffer* next_norm[2]) {
        Status fst = devs[0]->op_allreduce_hc_write_norm_q8_peer_pair(
            *devs[1], *partial[0], *partial[1], *hs[0], *hs[1],
            *inj[0], *inj[1], *next_norm[0], *next_norm[1],
            seq_q, H, m.cfg_.hc_count, m.cfg_.rms_norm_eps, m.cfg_.rms_norm_add_one);
        if (fst) {
            record_all_reduce(h_bytes);
            return Status::ok();
        }
        Status st = all_reduce_sum(*partial[0], *partial[1], seq_q * H, h_bytes);
        if (!st) return st;
        for (int r = 0; r < 2; ++r) {
            pending_hc_y[r] = partial[r];
            pending_hc_inj[r] = inj[r];
        }
        return Status::ok();
    }

    // Deduplicated unfused post-norm + static-HC / dynamic-HC / standard residual-add fallback.
    Status run_sublayer_residual_fallback(BufferPtr partial[2],
                                          const Buffer* post_norm[2],
                                          const Buffer* shc_mix[2], const Buffer* shc_write[2],
                                          BufferPtr hc_inj[2], bool defer_hc) {
        Status st = Status::ok();
        for (int r = 0; r < 2; ++r) {
            if (post_norm[r]) {
                auto pn = m.ensure_scratch(*devs[r], scs[r]->post_norm, h_bytes);
                if (!pn) return pn.status();
                if (!(st = devs[r]->op_rmsnorm(*streams[r], *partial[r], *post_norm[r], **pn,
                                               {.rows = seq_q, .cols = H, .eps = m.cfg_.effective_post_norm_eps(), .add_one = m.cfg_.rms_norm_add_one}))) return st;
                partial[r] = *pn;
            }
            if (m.cfg_.is_hc() && m.cfg_.hc_static) {
                if (!(st = m.run_static_hc_write(*devs[r], *hs[r], *shc_mix[r], *shc_write[r], *partial[r], seq_q))) return st;
            } else if (m.cfg_.is_hc()) {
                if (defer_hc) {
                    pending_hc_y[r] = partial[r];
                    pending_hc_inj[r] = hc_inj[r];
                } else {
                    if (!(st = m.run_hc_write(*devs[r], *partial[r], *hc_inj[r], *hs[r], seq_q))) return st;
                }
            } else {
                BufferPtr& alt = alt_h_slot(r);
                auto hn = m.ensure_scratch(*devs[r], alt, h_bytes);
                if (!hn) return hn.status();
                if (!(st = devs[r]->op_add(*streams[r], *hs[r], *partial[r], **hn, {.count = seq_q * H}))) return st;
                hs[r] = *hn;
            }
        }
        return Status::ok();
    }

    // Deduplicated 2-rank local op_postnorm_add_prenorm fallback (shared by post-attn and post-FFN).
    Status try_local_postnorm_add_prenorm_pair(BufferPtr partial[2],
                                               const Buffer* post_norm[2], const Buffer* pre_norm[2],
                                               bool emit_f16, bool emit_q8, float layer_scalar,
                                               BufferPtr out_norm[2], bool& out_ok) {
        out_ok = false;
        BufferPtr hn_b[2], nb_b[2];
        for (int r = 0; r < 2; ++r) {
            auto hn = m.ensure_scratch(*devs[r], alt_h_slot(r), h_bytes);
            auto nb = m.ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
            if (!hn || !nb) return Status::out_of_memory("TP=2 fused post/pre scratch failed");
            Status fs = devs[r]->op_postnorm_add_prenorm(
                *streams[r], *partial[r], *hs[r], *post_norm[r], *pre_norm[r],
                **hn, **nb, seq_q, H, m.cfg_.effective_post_norm_eps(), m.cfg_.rms_norm_eps,
                m.cfg_.rms_norm_add_one, emit_f16, layer_scalar, emit_q8);
            if (!fs.is_ok()) {
                if (fs.code() != StatusCode::Unimplemented) return fs;
                return Status::ok();
            }
            hn_b[r] = *hn;
            nb_b[r] = *nb;
        }
        hs[0] = hn_b[0]; hs[1] = hn_b[1];
        if (out_norm) { out_norm[0] = nb_b[0]; out_norm[1] = nb_b[1]; }
        out_ok = true;
        return Status::ok();
    }

    Status run_post_attn_and_pre_ffn(uint32_t l, BufferPtr proj_out[2], BufferPtr attn_hc_inj[2],
                                     BufferPtr ffn_norm_b[2], BufferPtr ffn_hc_inj[2],
                                     bool& out_ffn_prenorm_done, bool& out_g4_rtr_pre2_fused,
                                     BufferPtr out_g4_rtr_fused[2], BufferPtr out_g4_exp_fused[2]) {
        TransformerModel::LayerWeights* lws[2] = {&m.layers_[l], &m.tp_peer_layers_[l]};
        Status st = Status::ok();
        out_g4_rtr_pre2_fused = false;

        if (m.cfg_.is_hc() && m.cfg_.hc_static && !lws[0]->post_attn_norm.buf) {
            Buffer* part[2] = {proj_out[0].get(), proj_out[1].get()};
            const Buffer* w_mix[2] = {lws[0]->shc_attn.mix.buf.get(), lws[1]->shc_attn.mix.buf.get()};
            const Buffer* w_wr[2]  = {lws[0]->shc_attn.write.buf.get(), lws[1]->shc_attn.write.buf.get()};
            const Buffer* n_rd[2]  = {nullptr, nullptr};
            const Buffer* n_nm[2]  = {nullptr, nullptr};
            const Buffer* sc_rd[2] = {nullptr, nullptr};
            const Buffer* sc_nm[2] = {nullptr, nullptr};
            if (lws[0]->has_ffn && lws[0]->shc_ffn.read.buf && lws[0]->ffn_norm.buf) {
                n_rd[0] = lws[0]->shc_ffn.read.buf.get(); n_rd[1] = lws[1]->shc_ffn.read.buf.get();
                n_nm[0] = lws[0]->ffn_norm.buf.get();     n_nm[1] = lws[1]->ffn_norm.buf.get();
            } else if (!lws[0]->has_ffn && l + 1u < m.cfg_.num_layers && !m.layers_[l + 1u].ple.active &&
                       m.layers_[l + 1u].shc_attn.read.buf && m.layers_[l + 1u].attn_norm.buf) {
                n_rd[0] = m.layers_[l + 1u].shc_attn.read.buf.get(); n_rd[1] = m.tp_peer_layers_[l + 1u].shc_attn.read.buf.get();
                n_nm[0] = m.layers_[l + 1u].attn_norm.buf.get();     n_nm[1] = m.tp_peer_layers_[l + 1u].attn_norm.buf.get();
                if (m.layers_[l + 1u].shc_moe_read.buf && m.layers_[l + 1u].ffn_pre_exp_norm.buf) {
                    sc_rd[0] = m.layers_[l + 1u].shc_moe_read.buf.get();     sc_rd[1] = m.tp_peer_layers_[l + 1u].shc_moe_read.buf.get();
                    sc_nm[0] = m.layers_[l + 1u].ffn_pre_exp_norm.buf.get(); sc_nm[1] = m.tp_peer_layers_[l + 1u].ffn_pre_exp_norm.buf.get();
                }
            }
            if (!(st = run_static_hc_ar_write_read(part, w_mix, w_wr, n_rd, n_nm, sc_rd, sc_nm,
                                                   attn_prenorm_ready, shortcut_prenorm_ready))) return st;
        } else if (m.cfg_.is_hc() && !m.cfg_.hc_static && !lws[0]->post_attn_norm.buf &&
                   seq_q <= 8u && lws[0]->has_ffn && lws[0]->hc_ffn.norm.buf != nullptr) {
            const Buffer* nn[2] = {lws[0]->hc_ffn.norm.buf.get(), lws[1]->hc_ffn.norm.buf.get()};
            if (!(st = run_dyn_hc_ar_write_norm(proj_out, attn_hc_inj, nn))) return st;
        } else {
            bool ffn_pre_fused = false;
            BufferPtr ffn_norm_fused[2];
            if (!m.cfg_.is_hc() && lws[0]->post_attn_norm.buf && lws[0]->has_ffn && lws[0]->ffn_norm.buf) {
                const bool emit_f16 = (((!lws[0]->is_moe_layer && is_f16_act_dt(lws[0]->ffn_up.dtype)) ||
                                        (m.cfg_.parallel_dense_and_moe && lws[0]->shexp_up.buf && is_f16_act_dt(lws[0]->shexp_up.dtype))) &&
                                       seq_q <= 6u);
                const bool emit_q8 = (!emit_f16 && seq_q <= 6u && (H & 31u) == 0u &&
                                      ((!lws[0]->is_moe_layer && is_q8_act_dt(lws[0]->ffn_up.dtype)) ||
                                       (m.cfg_.parallel_dense_and_moe && lws[0]->shexp_up.buf && is_q8_act_dt(lws[0]->shexp_up.dtype))));
                const bool want_g4_rtr = (m.cfg_.parallel_dense_and_moe && m.cfg_.gemma4_router && lws[0]->moe_router_scale.buf && lws[1]->moe_router_scale.buf);
                const bool want_g4_pre2 = (m.cfg_.parallel_dense_and_moe && lws[0]->pre_ffn_norm_2.buf && lws[1]->pre_ffn_norm_2.buf);
                const bool emit_exp_q8  = (want_g4_pre2 && seq_q <= 6u && (H & 31u) == 0u && lws[0]->moe_up_exps.dtype == DType::Q8_0);
                const bool emit_exp_f16 = (want_g4_pre2 && seq_q <= 6u && (H & 31u) == 0u && lws[0]->moe_up_exps.dtype == DType::NVFP4_SPLIT);
                const bool deferred_ar = (!lws[0]->is_gdn && seq_q >= 1u && seq_q <= 6u && H <= 8192u && (H & 7u) == 0u);
                if (deferred_ar) {
                    BufferPtr hn_b[2], fn_b[2], rb_b[2], eb_b[2];
                    for (int r = 0; r < 2; ++r) {
                        auto hn = m.ensure_scratch(*devs[r], alt_h_slot(r), h_bytes);
                        auto fn = m.ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
                        if (!hn || !fn) return Status::out_of_memory("TP=2 fused P2P attn scratch failed");
                        hn_b[r] = *hn;
                        fn_b[r] = *fn;
                        if (want_g4_rtr) {
                            auto rb = m.ensure_scratch(*devs[r], scs[r]->post_norm, h_bytes);
                            if (!rb) return rb.status();
                            rb_b[r] = *rb;
                        }
                        if (want_g4_pre2) {
                            auto eb = m.ensure_scratch(*devs[r], scs[r]->co_norm, h_bytes);
                            if (!eb) return eb.status();
                            eb_b[r] = *eb;
                        }
                    }
                    Status fst = devs[0]->op_allreduce_postnorm_add_prenorm_peer_pair(
                        *devs[1], *proj_out[0], *proj_out[1], *hs[0], *hs[1],
                        *lws[0]->post_attn_norm.buf, *lws[1]->post_attn_norm.buf,
                        *lws[0]->ffn_norm.buf, *lws[1]->ffn_norm.buf,
                        *hn_b[0], *hn_b[1], *fn_b[0], *fn_b[1],
                        seq_q, H, m.cfg_.effective_post_norm_eps(), m.cfg_.rms_norm_eps,
                        m.cfg_.rms_norm_add_one, emit_f16, emit_q8,
                        want_g4_rtr ? lws[0]->moe_router_scale.buf.get() : nullptr,
                        want_g4_rtr ? lws[1]->moe_router_scale.buf.get() : nullptr,
                        want_g4_rtr ? rb_b[0].get() : nullptr,
                        want_g4_rtr ? rb_b[1].get() : nullptr,
                        want_g4_pre2 ? lws[0]->pre_ffn_norm_2.buf.get() : nullptr,
                        want_g4_pre2 ? lws[1]->pre_ffn_norm_2.buf.get() : nullptr,
                        want_g4_pre2 ? eb_b[0].get() : nullptr,
                        want_g4_pre2 ? eb_b[1].get() : nullptr,
                        emit_exp_q8, emit_exp_f16);
                    if (fst.is_ok()) {
                        record_all_reduce(h_bytes);
                        hs[0] = hn_b[0]; hs[1] = hn_b[1];
                        ffn_norm_fused[0] = fn_b[0]; ffn_norm_fused[1] = fn_b[1];
                        if (want_g4_rtr) { out_g4_rtr_fused[0] = rb_b[0]; out_g4_rtr_fused[1] = rb_b[1]; }
                        if (want_g4_pre2) { out_g4_exp_fused[0] = eb_b[0]; out_g4_exp_fused[1] = eb_b[1]; }
                        out_g4_rtr_pre2_fused = (want_g4_rtr || want_g4_pre2);
                        ffn_pre_fused = true;
                    } else {
                        if (fst.code() != StatusCode::Unimplemented) return fst;
                        if (!(st = all_reduce_sum(*proj_out[0], *proj_out[1], seq_q * H, h_bytes))) return st;
                    }
                }
                if (!ffn_pre_fused) {
                    const Buffer* pn[2] = {lws[0]->post_attn_norm.buf.get(), lws[1]->post_attn_norm.buf.get()};
                    const Buffer* fn[2] = {lws[0]->ffn_norm.buf.get(), lws[1]->ffn_norm.buf.get()};
                    if (!(st = try_local_postnorm_add_prenorm_pair(proj_out, pn, fn, emit_f16, emit_q8, 1.0f,
                                                                   ffn_norm_fused, ffn_pre_fused))) return st;
                }
            }
            if (!ffn_pre_fused) {
                const Buffer* pn[2] = {lws[0]->post_attn_norm.buf.get(), lws[1]->post_attn_norm.buf.get()};
                const Buffer* sm[2] = {lws[0]->shc_attn.mix.buf.get(), lws[1]->shc_attn.mix.buf.get()};
                const Buffer* sw[2] = {lws[0]->shc_attn.write.buf.get(), lws[1]->shc_attn.write.buf.get()};
                if (!(st = run_sublayer_residual_fallback(proj_out, pn, sm, sw, attn_hc_inj,
                                                          seq_q <= 8u && lws[0]->has_ffn))) return st;
            }
            if (!lws[0]->has_ffn) return Status::ok();
            if (ffn_pre_fused) {
                scs[0]->norm = ffn_norm_fused[0];
                scs[1]->norm = ffn_norm_fused[1];
                attn_prenorm_ready = true;
            }
        }
        if (!lws[0]->has_ffn) return Status::ok();

        out_ffn_prenorm_done = attn_prenorm_ready;
        attn_prenorm_ready = false;
        for (int r = 0; r < 2; ++r) {
            auto& lw = *lws[r];
            auto fn = m.ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
            if (!fn) return fn.status();
            ffn_norm_b[r] = *fn;
            if (out_ffn_prenorm_done) continue;
            if (m.cfg_.is_hc() && m.cfg_.hc_static) {
                if (!(st = m.run_static_hc_read(*devs[r], *hs[r], *lw.shc_ffn.read.buf, *lw.ffn_norm.buf, *ffn_norm_b[r], seq_q))) return st;
            } else if (m.cfg_.is_hc()) {
                auto inj = m.ensure_scratch(*devs[r], scs[r]->hc_inj_b, static_cast<std::size_t>(seq_q) * HC * sizeof(float));
                if (!inj) return inj.status();
                ffn_hc_inj[r] = *inj;
                if (!(st = m.run_hc_read(*devs[r], *hs[r], lw.hc_ffn, *ffn_norm_b[r], ffn_hc_inj[r].get(), seq_q,
                                         pending_hc_y[r].get(), pending_hc_inj[r].get()))) return st;
                pending_hc_y[r].reset();
                pending_hc_inj[r].reset();
            } else {
                if (!(st = devs[r]->op_rmsnorm(*streams[r], *hs[r], *lw.ffn_norm.buf, *ffn_norm_b[r],
                                               {.rows = seq_q, .cols = H, .eps = m.cfg_.rms_norm_eps, .add_one = m.cfg_.rms_norm_add_one}))) return st;
            }
        }
        tp_mark(tp_hc_ms);
        return Status::ok();
    }

    Status run_dense_ffn(uint32_t l, BufferPtr ffn_norm_b[2], bool ffn_prenorm_done, BufferPtr down_b[2]) {
        TransformerModel::LayerWeights* lws[2] = {&m.layers_[l], &m.tp_peer_layers_[l]};
        Status st = Status::ok();
        for (int r = 0; r < 2; ++r) {
            auto& lw = *lws[r];
            const uint32_t ff = lw.layer_ffn_dim;
            const std::size_t ff_bytes = static_cast<std::size_t>(seq_q) * ff * sizeof(float);
            auto ub = m.ensure_scratch(*devs[r], scs[r]->up, ff_bytes);
            auto ab = m.ensure_scratch(*devs[r], scs[r]->act, ff_bytes);
            auto db = m.ensure_scratch(*devs[r], scs[r]->down, h_bytes);
            if (!ub || !ab || !db) return Status::out_of_memory("TP=2 dense FFN scratch failed");
            down_b[r] = *db;
            if (lw.ffn_gate.buf) {
                bool fused_gu_done = false;
                if (!m.cfg_.use_gelu && lw.ffn_gate.dtype == lw.ffn_up.dtype &&
                    is_f16_act_dt(lw.ffn_gate.dtype) &&
                    seq_q >= 1u && seq_q <= 6u) {
                    const bool emit_down_f16 = is_f16_act_dt(lw.ffn_down.dtype);
                    Status fg = devs[r]->op_fused_gate_up_silu_scaled(
                        *streams[r], *ffn_norm_b[r], *lw.ffn_gate.buf, *lw.ffn_up.buf, **ab,
                        seq_q, ff, H, lw.ffn_gate.dtype,
                        lw.ffn_gate.tensor_scale, lw.ffn_up.tensor_scale,
                        false, ffn_prenorm_done, emit_down_f16);
                    if (fg.is_ok()) fused_gu_done = true;
                    else if (fg.code() != StatusCode::Unimplemented) return fg;
                }
                if (!fused_gu_done && seq_q == 1u && lw.ffn_gate.dtype == lw.ffn_up.dtype &&
                    (lw.ffn_gate.dtype == DType::Q8_0 || lw.ffn_gate.dtype == DType::Q4_K) &&
                    lw.ffn_gate.tensor_scale == 1.0f && lw.ffn_up.tensor_scale == 1.0f) {
                    Status fg = devs[r]->op_fused_gate_up_silu(
                        *streams[r], *ffn_norm_b[r], *lw.ffn_gate.buf, *lw.ffn_up.buf, **ab,
                        1u, ff, H, lw.ffn_gate.dtype, lw.ffn_up.dtype, m.cfg_.use_gelu);
                    if (fg.is_ok()) fused_gu_done = true;
                    else if (fg.code() != StatusCode::Unimplemented) return fg;
                }
                if (!fused_gu_done) {
                    auto gb = m.ensure_scratch(*devs[r], scs[r]->gate, ff_bytes);
                    if (!gb) return gb.status();
                    bool multi_gu = false;
                    if (seq_q <= 6u && lw.ffn_gate.dtype == DType::Q8_0 && lw.ffn_up.dtype == DType::Q8_0) {
                        const Device::GemmMultiOut mouts[2] = {
                            {lw.ffn_gate.buf.get(), gb->get(), ff, 0u, ff, DType::Q8_0, lw.ffn_gate.tensor_scale, 0.0f},
                            {lw.ffn_up.buf.get(),   ub->get(), ff, 0u, ff, DType::Q8_0, lw.ffn_up.tensor_scale,   0.0f},
                        };
                        if (devs[r]->op_gemm_multi(*streams[r], *ffn_norm_b[r], mouts, 2u, seq_q, H).is_ok()) multi_gu = true;
                    }
                    if (!multi_gu) {
                        if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.ffn_gate.buf, **gb,
                                                    make_gemm_params(lw.ffn_gate, seq_q, ff, H, ffn_prenorm_done, 0.0f, 0u, 0u, 0u, 1.0f, QsGemmRole::FfnGateUp)))) return st;
                        m.record_gemm_telemetry(*devs[r], lw.ffn_gate, seq_q);
                        if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.ffn_up.buf, **ub,
                                                    make_gemm_params(lw.ffn_up, seq_q, ff, H, true, 0.0f, 0u, 0u, 0u, 1.0f, QsGemmRole::FfnGateUp)))) return st;
                        m.record_gemm_telemetry(*devs[r], lw.ffn_up, seq_q);
                    }
                    const bool silu_q8 = (seq_q <= 6u && is_q8_act_dt(lw.ffn_down.dtype) && (ff & 31u) == 0u);
                    if (!(st = devs[r]->op_silu_mul(*streams[r], **gb, **ub, **ab,
                                                    {.count = seq_q * ff, .gelu = m.cfg_.use_gelu,
                                                     .emit_q8_preq = silu_q8, .preq_rows = seq_q, .preq_cols = ff}))) return st;
                }
            } else {
                if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.ffn_up.buf, **ub,
                                            {.M = seq_q, .N = ff, .K = H, .trans_b = true, .alpha = lw.ffn_up.tensor_scale, .b_dtype = lw.ffn_up.dtype, .reuse_a_preq = true}))) return st;
                if (!(st = m.run_relu_clamp_sqr(*devs[r], **ub, **ab, seq_q * ff))) return st;
            }
            if (!(st = devs[r]->op_gemm(*streams[r], **ab, *lw.ffn_down.buf, *down_b[r],
                                        make_gemm_params(lw.ffn_down, seq_q, H, ff, true, 0.0f, 0u, 0u, 0u, 1.0f, QsGemmRole::FfnDown)))) return st;
            m.record_gemm_telemetry(*devs[r], lw.ffn_down, seq_q);
        }
        const bool fuse_ffn_shc = (m.cfg_.is_hc() && m.cfg_.hc_static && !lws[0]->post_ffn_norm.buf);
        const bool has_g4_ple_here = (g4_ple_all[0] && lws[0]->g4_ple_inp_gate.buf &&
                                      lws[0]->g4_ple_proj.buf && lws[0]->g4_ple_post_norm.buf);
        const bool try_fuse_ffn_p2p_sand = (!m.cfg_.is_hc() &&
                                            lws[0]->post_ffn_norm.buf &&
                                            (has_g4_ple_here ||
                                             ((l + 1u < m.cfg_.num_layers) && !m.layers_[l + 1u].ple.active &&
                                              m.layers_[l + 1u].attn_norm.buf)) &&
                                            seq_q >= 1u && seq_q <= 6u && H <= 8192u && (H & 7u) == 0u);
        if (!fuse_ffn_shc && !try_fuse_ffn_p2p_sand) {
            if (!(st = all_reduce_sum(*down_b[0], *down_b[1], seq_q * H, h_bytes))) return st;
        }
        tp_mark(tp_dense_ms);

        return Status::ok();
    }

    Status run_gemma4_dual_arm_moe(uint32_t l, BufferPtr ffn_norm_b[2], bool ffn_prenorm_done,
                                   bool g4_rtr_pre2_fused, BufferPtr g4_rtr_fused[2], BufferPtr g4_exp_fused[2],
                                   BufferPtr down_b[2], bool& out_dual_fused) {
        Device& dev0 = *devs[0];
        Device& dev1 = *devs[1];
        TransformerModel::LayerWeights* lws[2] = {&m.layers_[l], &m.tp_peer_layers_[l]};
        Status st = Status::ok();
        out_dual_fused = false;
        // Gemma 4 26B-A4B: TP-split dense MLP + Expert-Parallel MoE (64+64 whole experts) -> Fused Dual-Arm P2P AllReduce!
        const uint32_t E = m.cfg_.num_experts;
        const uint32_t K_top = m.cfg_.num_experts_per_tok;
        BufferPtr dense_out[2], moe_out[2];
        for (int r = 0; r < 2; ++r) {
            auto& lw = *lws[r];
            const uint32_t sff = lw.tp_shexp_ffn_dim;
            const std::size_t sff_b = static_cast<std::size_t>(seq_q) * sff * sizeof(float);
            auto sg = m.ensure_scratch(*devs[r], scs[r]->shexp_gate, sff_b);
            auto su = m.ensure_scratch(*devs[r], scs[r]->shexp_up, sff_b);
            auto sa = m.ensure_scratch(*devs[r], scs[r]->shexp_act, sff_b);
            auto so = m.ensure_scratch(*devs[r], scs[r]->shexp_out, h_bytes);
            auto rl = m.ensure_scratch(*devs[r], scs[r]->moe_logits, static_cast<std::size_t>(seq_q) * E * sizeof(float));
            auto mo = m.ensure_scratch(*devs[r], scs[r]->moe_out, h_bytes);
            if (!sg || !su || !sa || !so || !rl || !mo) return Status::out_of_memory("TP=2 Gemma4 parallel MoE scratch failed");
            dense_out[r] = *so;
            moe_out[r] = *mo;

            // Fork aux_stream BEFORE launching MoE on primary stream so HIP Graph keeps the longer
            // MoE arm on queue 1 (0 cross-queue fork/join delay!) and hides the shorter dense MLP arm on queue 2!
            Stream* aux_s = nullptr;
            if (seq_q == 1u && g4_rtr_pre2_fused && sff <= 1152u &&
                lw.shexp_gate.dtype == DType::Q8_0 && lw.shexp_up.dtype == DType::Q8_0 && lw.shexp_down.dtype == DType::Q8_0 &&
                lw.shexp_gate.tensor_scale == 1.0f && lw.shexp_up.tensor_scale == 1.0f &&
                devs[r]->aux_stream() != nullptr && devs[r]->fork_aux_stream().is_ok()) {
                aux_s = devs[r]->aux_stream();
            }

            // 1) Gemma 4 MoE arm FIRST on primary stream (critical path -> stays on primary HW queue!)
            Buffer* rtr_in = ffn_norm_b[r].get();
            Buffer* exp_in = ffn_norm_b[r].get();
            if (m.cfg_.gemma4_router && lw.moe_router_scale.buf) {
                if (g4_rtr_pre2_fused && g4_rtr_fused[r]) {
                    rtr_in = g4_rtr_fused[r].get();
                } else {
                    auto rb = m.ensure_scratch(*devs[r], scs[r]->post_norm, h_bytes);
                    if (!rb) return rb.status();
                    if (!(st = devs[r]->op_rmsnorm(*streams[r], *hs[r], *lw.moe_router_scale.buf, **rb,
                                                   {.rows = seq_q, .cols = H, .eps = m.cfg_.rms_norm_eps, .add_one = false}))) return st;
                    rtr_in = rb->get();
                }
            }
            if (lw.pre_ffn_norm_2.buf) {
                if (g4_rtr_pre2_fused && g4_exp_fused[r]) {
                    exp_in = g4_exp_fused[r].get();
                } else {
                    auto en2 = m.ensure_scratch(*devs[r], scs[r]->co_norm, h_bytes);
                    if (!en2) return en2.status();
                    if (!(st = devs[r]->op_rmsnorm(*streams[r], *hs[r], *lw.pre_ffn_norm_2.buf, **en2,
                                                   {.rows = seq_q, .cols = H, .eps = m.cfg_.rms_norm_eps, .add_one = m.cfg_.rms_norm_add_one}))) return st;
                    exp_in = en2->get();
                }
            }
            bool fused_rtr_ok = false;
            BufferPtr r_tids, r_tw;
            if (seq_q <= 6u && E <= 128u && !lw.moe_router_bias.buf) {
                const std::size_t tb = static_cast<std::size_t>(seq_q) * K_top * sizeof(int32_t);
                auto tid_or = m.ensure_scratch(*devs[r], scs[r]->moe_gpu_ids, tb);
                auto tw_or  = m.ensure_scratch(*devs[r], scs[r]->moe_gpu_w, tb);
                if (tid_or && tw_or) {
                    Status rs = devs[r]->op_moe_router_topk(
                        *streams[r], *rtr_in, *lw.moe_router.buf, **tid_or, **tw_or,
                        seq_q, H, E, K_top, lw.moe_router.dtype, lw.moe_router.tensor_scale,
                        m.cfg_.norm_topk_prob, lw.moe_per_expert_scale_dev.buf.get(),
                        lw.tp_ep_start, lw.tp_ep_count);
                    if (rs.is_ok()) {
                        r_tids = *tid_or;
                        r_tw = *tw_or;
                        fused_rtr_ok = true;
                    } else if (rs.code() != StatusCode::Unimplemented) return rs;
                }
            }
            if (!fused_rtr_ok) {
                if (!(st = devs[r]->op_gemm(*streams[r], *rtr_in, *lw.moe_router.buf, **rl,
                                            {.M = seq_q, .N = E, .K = H, .trans_b = true, .alpha = lw.moe_router.tensor_scale, .b_dtype = lw.moe_router.dtype}))) return st;
            }
            const MoeFusedParams mp{
                .M = seq_q, .H = H, .FF = lw.layer_moe_ffn_dim, .num_experts = E, .top_k = K_top,
                .norm_topk_prob = fused_rtr_ok ? false : m.cfg_.norm_topk_prob, .gelu = m.cfg_.use_gelu,
                .gate_dtype = lw.moe_gate_exps.dtype, .up_dtype = lw.moe_up_exps.dtype, .down_dtype = lw.moe_down_exps.dtype,
                .preselected_topk = fused_rtr_ok,
                .post_topk_expert_scale = fused_rtr_ok ? false : !lw.moe_per_expert_scale.empty(),
                .ep_start = fused_rtr_ok ? 0u : lw.tp_ep_start, .ep_count = fused_rtr_ok ? 0u : lw.tp_ep_count,
            };
            if (!(st = devs[r]->op_moe_fused_ffn(*streams[r], *exp_in, fused_rtr_ok ? *r_tids : **rl,
                                                 *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                                 *lw.moe_down_exps.buf, *moe_out[r], mp,
                                                 nullptr, nullptr, nullptr, nullptr,
                                                 fused_rtr_ok ? r_tw.get() : lw.moe_per_expert_scale_dev.buf.get()))) return st;

            // 2) TP-split dense MLP arm SECOND on aux_stream (100% hidden behind MoE!)
            Stream& shexp_s = aux_s ? *aux_s : *streams[r];
            bool fused_sgu = false;
            if (seq_q == 1u && lw.shexp_gate.dtype == DType::Q8_0 && lw.shexp_up.dtype == DType::Q8_0 &&
                lw.shexp_gate.tensor_scale == 1.0f && lw.shexp_up.tensor_scale == 1.0f) {
                Status fg = devs[r]->op_fused_gate_up_silu(
                    shexp_s, *ffn_norm_b[r], *lw.shexp_gate.buf, *lw.shexp_up.buf, **sa,
                    1u, sff, H, DType::Q8_0, DType::Q8_0, m.cfg_.use_gelu);
                if (fg.is_ok()) fused_sgu = true;
                else if (fg.code() != StatusCode::Unimplemented) return fg;
            }
            const bool silu_q8 = (seq_q <= 6u && lw.shexp_down.dtype == DType::Q8_0 && (sff & 31u) == 0u);
            if (!fused_sgu) {
                bool multi_sgu = false;
                if (seq_q <= 6u && lw.shexp_gate.dtype == DType::Q8_0 && lw.shexp_up.dtype == DType::Q8_0) {
                    const Device::GemmMultiOut mouts[2] = {
                        {lw.shexp_gate.buf.get(), sg->get(), sff, 0u, sff, DType::Q8_0, lw.shexp_gate.tensor_scale, 0.0f},
                        {lw.shexp_up.buf.get(),   su->get(), sff, 0u, sff, DType::Q8_0, lw.shexp_up.tensor_scale,   0.0f},
                    };
                    if (devs[r]->op_gemm_multi(shexp_s, *ffn_norm_b[r], mouts, 2u, seq_q, H).is_ok()) multi_sgu = true;
                }
                if (!multi_sgu) {
                    if (!(st = devs[r]->op_gemm(shexp_s, *ffn_norm_b[r], *lw.shexp_gate.buf, **sg,
                                                {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_gate.tensor_scale, .b_dtype = lw.shexp_gate.dtype, .reuse_a_preq = ffn_prenorm_done}))) return st;
                    if (!(st = devs[r]->op_gemm(shexp_s, *ffn_norm_b[r], *lw.shexp_up.buf, **su,
                                                {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype, .reuse_a_preq = true}))) return st;
                }
                if (!(st = devs[r]->op_silu_mul(shexp_s, **sg, **su, **sa,
                                                {.count = seq_q * sff, .gelu = m.cfg_.use_gelu,
                                                 .emit_q8_preq = silu_q8, .preq_rows = seq_q, .preq_cols = sff}))) return st;
            }
            if (!(st = devs[r]->op_gemm(shexp_s, **sa, *lw.shexp_down.buf, *dense_out[r],
                                        {.M = seq_q, .N = H, .K = sff, .trans_b = true, .alpha = lw.shexp_down.tensor_scale, .b_dtype = lw.shexp_down.dtype, .reuse_a_preq = silu_q8 && !aux_s}))) return st;
            if (aux_s) {
                if (!(st = devs[r]->join_aux_stream())) return st;
            }
        }
        m.stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;

        // 4) Try 1-kernel Fused Dual-Arm P2P AllReduce + PostNorm1 + PostNorm2 + Add + PostNorm + Residual + LayerScalar + Next AttnNorm!
        bool dual_fused_ok = false;
        if (!m.cfg_.is_hc() && !m.g4_ple_active_ && seq_q >= 1u && seq_q <= 6u && H <= 4096u && (H & 7u) == 0u &&
            lws[0]->post_ffn_norm_1.buf && lws[0]->post_ffn_norm_2.buf && lws[0]->post_ffn_norm.buf) {
            const bool has_next_attn = (l + 1u < m.cfg_.num_layers && !m.layers_[l + 1u].ple.active && m.layers_[l + 1u].attn_norm.buf);
            LayerWeights* nlws[2] = {has_next_attn ? &m.layers_[l + 1u] : nullptr,
                                     has_next_attn ? &m.tp_peer_layers_[l + 1u] : nullptr};
            const bool next_f16 = (has_next_attn && is_f16_act_dt(nlws[0]->wq.dtype));
            const bool next_q8  = (has_next_attn && !next_f16 && (H & 31u) == 0u && nlws[0]->wq.dtype == DType::Q8_0);
            BufferPtr hn_b[2], nb_b[2];
            for (int r = 0; r < 2; ++r) {
                BufferPtr& alt = alt_h_slot(r);
                auto hn = m.ensure_scratch(*devs[r], alt, h_bytes);
                if (!hn) return hn.status();
                hn_b[r] = *hn;
                if (has_next_attn) {
                    auto nb = m.ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
                    if (!nb) return nb.status();
                    nb_b[r] = *nb;
                }
            }
            Status fst = dev0.op_allreduce_dual_postnorm_add_prenorm_peer_pair(
                dev1, *dense_out[0], *dense_out[1], *moe_out[0], *moe_out[1],
                *hs[0], *hs[1],
                *lws[0]->post_ffn_norm_1.buf, *lws[1]->post_ffn_norm_1.buf,
                *lws[0]->post_ffn_norm_2.buf, *lws[1]->post_ffn_norm_2.buf,
                *lws[0]->post_ffn_norm.buf,   *lws[1]->post_ffn_norm.buf,
                has_next_attn ? nlws[0]->attn_norm.buf.get() : nullptr,
                has_next_attn ? nlws[1]->attn_norm.buf.get() : nullptr,
                *hn_b[0], *hn_b[1],
                has_next_attn ? nb_b[0].get() : nullptr,
                has_next_attn ? nb_b[1].get() : nullptr,
                seq_q, H, m.cfg_.rms_norm_eps, m.cfg_.effective_post_norm_eps(), lws[0]->layer_scalar,
                m.cfg_.rms_norm_add_one, next_f16, next_q8);
            if (fst.is_ok()) {
                ++m.stats_.all_reduce_collectives;
                m.stats_.cross_device_bytes += h_bytes * 4u;
                hs[0] = hn_b[0]; hs[1] = hn_b[1];
                attn_prenorm_ready = has_next_attn;
                dual_fused_ok = true;
            } else if (fst.code() != StatusCode::Unimplemented) {
                return fst;
            }
        }
        if (!dual_fused_ok) {
            BufferPtr packed_ar[2];
            for (int r = 0; r < 2; ++r) {
                auto pa = m.ensure_scratch(*devs[r], scs[r]->tp_packed_ar, 2u * h_bytes);
                if (!pa) return pa.status();
                packed_ar[r] = *pa;
                if (!(st = devs[r]->copy_buffer(*streams[r], *dense_out[r], 0, *packed_ar[r], 0, h_bytes))) return st;
                if (!(st = devs[r]->copy_buffer(*streams[r], *moe_out[r],   0, *packed_ar[r], h_bytes, h_bytes))) return st;
            }
            if (!(st = all_reduce_sum(*packed_ar[0], *packed_ar[1], 2u * seq_q * H, 2u * h_bytes))) return st;

            for (int r = 0; r < 2; ++r) {
                auto& lw = *lws[r];
                if (!(st = devs[r]->copy_buffer(*streams[r], *packed_ar[r], 0,       *dense_out[r], 0, h_bytes))) return st;
                if (!(st = devs[r]->copy_buffer(*streams[r], *packed_ar[r], h_bytes, *moe_out[r],   0, h_bytes))) return st;
                if (lw.post_ffn_norm_1.buf) {
                    auto p1 = m.ensure_scratch(*devs[r], scs[r]->post_norm, h_bytes);
                    if (!p1) return p1.status();
                    if (!(st = devs[r]->op_rmsnorm(*streams[r], *dense_out[r], *lw.post_ffn_norm_1.buf, **p1,
                                                   {.rows = seq_q, .cols = H, .eps = m.cfg_.rms_norm_eps, .add_one = m.cfg_.rms_norm_add_one}))) return st;
                    dense_out[r] = *p1;
                }
                if (lw.post_ffn_norm_2.buf) {
                    auto p2 = m.ensure_scratch(*devs[r], scs[r]->down, h_bytes);
                    if (!p2) return p2.status();
                    if (!(st = devs[r]->op_rmsnorm(*streams[r], *moe_out[r], *lw.post_ffn_norm_2.buf, **p2,
                                                   {.rows = seq_q, .cols = H, .eps = m.cfg_.rms_norm_eps, .add_one = m.cfg_.rms_norm_add_one}))) return st;
                    moe_out[r] = *p2;
                }
                if (!(st = devs[r]->op_add(*streams[r], *moe_out[r], *dense_out[r], *moe_out[r], {.count = seq_q * H}))) return st;
                down_b[r] = moe_out[r];
            }
        }
        tp_mark(tp_moe_ffn_ms);
        out_dual_fused = dual_fused_ok;

        return Status::ok();
    }

    struct EpMoeState {
        uint32_t l = 0;
        uint32_t E = 0;
        uint32_t K_top = 0;
        uint32_t exp_dim = 0;
        std::size_t exp_bytes_tok = 0;
        bool is_latent_moe = false;
        bool has_shexp = false;
        bool shexp_gated = false;
        TransformerModel::LayerWeights* lws[2] = {nullptr, nullptr};
        BufferPtr r_logits[2];
        BufferPtr moe_out[2];
        BufferPtr lat_in[2];
        BufferPtr lat_out[2];
        BufferPtr shexp_out[2];
        bool shexp_fused = false;
        bool shexp_async = false;
        bool shexp_aux_active[2] = {false, false};
    };

    Status ensure_shexp_scratch(int r, uint32_t sff,
                                BufferPtr& out_su, BufferPtr& out_sa, BufferPtr& out_so) {
        const std::size_t sff_b = static_cast<std::size_t>(seq_q) * sff * sizeof(float);
        auto su = m.ensure_scratch(*devs[r], scs[r]->shexp_up, sff_b);
        auto sa = m.ensure_scratch(*devs[r], scs[r]->shexp_act, sff_b);
        auto so = m.ensure_scratch(*devs[r], scs[r]->shexp_out, h_bytes);
        if (!su || !sa || !so) return Status::out_of_memory("TP=2 shexp scratch failed");
        out_su = *su;
        out_sa = *sa;
        out_so = *so;
        return Status::ok();
    }

    Status run_relu_clamp_sqr_on_stream(int r, Stream& strm, const Buffer& x, Buffer& y, uint32_t count) {
        if (&strm == streams[r]) {
            return m.run_relu_clamp_sqr(*devs[r], x, y, count);
        }
        return devs[r]->op_relu_clamp_sqr(strm, x, y, count, m.cfg_.relu_clamp);
    }

    // Regime 2 (NemoChonk): D2H router+latent from GPU0, overlap half-shexp on BOTH GPUs,
    // then run synchronized 2-GPU + CPU hybrid MoE.
    Status run_ep_moe_regime2_host(EpMoeState& s, BufferPtr ffn_norm_b[2], BufferPtr shortcut_b[2]) {
        Device& dev0 = *devs[0];
        Stream& s0 = *streams[0];
        auto& sc0 = *scs[0];
        Status st = Status::ok();

        const std::size_t rl_bytes = static_cast<std::size_t>(seq_q) * s.E * sizeof(float);
        auto ensure_pin = [&](BufferPtr& slot, std::size_t bytes) -> float* {
            if (!slot || slot->size_bytes() < bytes) {
                auto p = dev0.allocate(bytes, MemDomain::HostPinned);
                if (p && (*p)->host_ptr()) slot = std::move(*p);
            }
            return (slot && slot->host_ptr()) ? static_cast<float*>(slot->host_ptr()) : nullptr;
        };
        float* rl_ptr  = ensure_pin(sc0.moe_rl_pin[0], rl_bytes);
        float* lat_ptr = ensure_pin(sc0.moe_lat_pin[0], s.exp_bytes_tok);
        float* out_ptr = ensure_pin(sc0.moe_out_pin[0], s.exp_bytes_tok);
        std::vector<float> rl_fb, lat_fb, out_fb;
        if (!rl_ptr)  { rl_fb.resize(static_cast<std::size_t>(seq_q) * s.E); rl_ptr = rl_fb.data(); }
        if (!lat_ptr) { lat_fb.resize(static_cast<std::size_t>(seq_q) * s.exp_dim); lat_ptr = lat_fb.data(); }
        if (!out_ptr) { out_fb.resize(static_cast<std::size_t>(seq_q) * s.exp_dim, 0.0f); out_ptr = out_fb.data(); }

        Buffer* ein0 = s.is_latent_moe ? s.lat_in[0].get()  : (shortcut_b[0] ? shortcut_b[0].get() : ffn_norm_b[0].get());
        Buffer* ein1 = s.is_latent_moe ? s.lat_in[1].get()  : (shortcut_b[1] ? shortcut_b[1].get() : ffn_norm_b[1].get());
        Buffer* eout0 = s.is_latent_moe ? s.lat_out[0].get() : s.moe_out[0].get();
        Buffer* eout1 = s.is_latent_moe ? s.lat_out[1].get() : s.moe_out[1].get();

        // Enqueue GPU1 shared expert FIRST so GPU1 runs concurrently while GPU0 completes D2H!
        auto launch_shexp_rank = [&](int r) -> Status {
            const uint32_t sff = s.lws[r]->tp_shexp_ffn_dim;
            BufferPtr su, sa;
            if (Status es = ensure_shexp_scratch(r, sff, su, sa, s.shexp_out[r]); !es) return es;
            if (Status gs = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *s.lws[r]->shexp_up.buf, *su,
                                             {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = s.lws[r]->shexp_up.tensor_scale, .b_dtype = s.lws[r]->shexp_up.dtype, .reuse_a_preq = true}); !gs) return gs;
            if (Status as = m.run_relu_clamp_sqr(*devs[r], *su, *sa, seq_q * sff); !as) return as;
            return devs[r]->op_gemm(*streams[r], *sa, *s.lws[r]->shexp_down.buf, *s.shexp_out[r],
                                    {.M = seq_q, .N = H, .K = sff, .trans_b = true, .alpha = s.lws[r]->shexp_down.tensor_scale, .b_dtype = s.lws[r]->shexp_down.dtype});
        };
        if (s.has_shexp && !s.shexp_gated) {
            s.shexp_async = true;
            if (!(st = launch_shexp_rank(1))) return st;
        }

        Timer d2h_t;
        if (!(st = dev0.copy_from_device_async(s0, rl_ptr, *s.r_logits[0], 0, rl_bytes))) return st;
        if (!(st = dev0.copy_from_device_async(s0, lat_ptr, *ein0, 0, s.exp_bytes_tok))) return st;
        if (!(st = s0.synchronize())) return st;
        if (m.profile_moe_) m.prof_d2h_ms_ += d2h_t.elapsed_ms();

        if (s.shexp_async) {
            if (!(st = launch_shexp_rank(0))) return st;
        }

        const uint32_t total_ff = s.lws[0]->layer_moe_ffn_dim + s.lws[1]->layer_moe_ffn_dim;
        return m.run_hybrid_moe_tp2(s.l, *ein0, *ein1, *eout0, *eout1,
                                    lat_ptr, rl_ptr, out_ptr, seq_q, s.exp_dim, total_ff);
    }

    // Regime 1 (All-in-VRAM — Qwen4) OR Zero-Copy / Zero-Sync CPU-Tail Regime 2 (NemoChonk): 100% on-GPU MoE.
    Status run_ep_moe_on_gpu(EpMoeState& s, BufferPtr ffn_norm_b[2], BufferPtr shortcut_b[2], bool use_cputail_gpu) {
        Status st = Status::ok();
        const bool zc_layer = (m.tp_zc_moe_active_ && s.lws[0]->zc_moe_slot_map != nullptr);
        const bool ct_layer = use_cputail_gpu;
        const bool pooled_layer = zc_layer || ct_layer;
        const bool is_non_gated = pooled_layer || (!s.lws[0]->moe_gate_exps.buf && s.lws[0]->moe_up_exps.buf && s.lws[0]->moe_down_exps.buf);
        void* ct_slot0 = nullptr;
        uint32_t* ct_dseq0 = nullptr;
        if (ct_layer) {
            const uint32_t ord = s.lws[0]->moe_layer_ordinal;
            ct_slot0 = static_cast<CpuTailLayerSlot*>(m.cputail_ring_buf_->native_handle()) + ord;
            ct_dseq0 = static_cast<uint32_t*>(m.cputail_dseq_buf_->native_handle()) + static_cast<std::size_t>(ord) * 2u;
        }
        for (int r = 0; r < 2; ++r) {
            auto& lw = *s.lws[r];
            const uint32_t ff = lw.layer_moe_ffn_dim;
            const uint32_t sff = lw.tp_shexp_ffn_dim;
            Buffer* ein = s.is_latent_moe ? s.lat_in[r].get() : (shortcut_b[r] ? shortcut_b[r].get() : ffn_norm_b[r].get());
            Buffer* eout = s.is_latent_moe ? s.lat_out[r].get() : s.moe_out[r].get();

            if (is_non_gated) {
                GpuExpertCache* gc = pooled_layer ? m.gpu_cache_for(devs[r]) : nullptr;
                const DType up_dt = pooled_layer ? gc->up_dtype : lw.moe_up_exps.dtype;
                const DType dn_dt = pooled_layer ? gc->down_dtype : lw.moe_down_exps.dtype;
                const Buffer& up_buf = pooled_layer ? *gc->up_buf : *lw.moe_up_exps.buf;
                const Buffer& dn_buf = pooled_layer ? *gc->down_buf : *lw.moe_down_exps.buf;
                const MoeFusedParams mp{
                    .M = seq_q, .H = s.exp_dim, .FF = ff, .num_experts = s.E, .top_k = s.K_top,
                    .norm_topk_prob = m.cfg_.norm_topk_prob, .gelu = false,
                    .gate_dtype = up_dt, .up_dtype = up_dt, .down_dtype = dn_dt,
                    .non_gated = true, .relu_clamp = m.cfg_.relu_clamp,
                    .sigmoid_gating = m.cfg_.expert_gating_sigmoid,
                    .router_bias_on_logits = m.cfg_.router_bias_on_logits,
                    .weights_scale = m.cfg_.expert_weights_scale,
                    .skip_neg_slots = ct_layer,
                    .split_mxfp4 = (pooled_layer && gc && gc->split_mxfp4),
                };
                uint32_t* ct_hits0 = (ct_layer && r == 0 && m.cputail_hits_buf_)
                    ? (static_cast<uint32_t*>(m.cputail_hits_buf_->native_handle()) + static_cast<std::size_t>(s.l) * s.E)
                    : nullptr;
                // 2-stream overlap for NemoChonk latent MoE: fork aux_stream right before MoE (ffn_norm_b is ready!),
                // enqueue longer MoE arm FIRST on streams[r] (q=1), then enqueue shexp_up->relu_clamp_sqr->shexp_down
                // on aux_stream (q=2) so 100% of shexp (~53us/layer) overlaps with MoE + cputail + P2P AR+RMSNorm!
                Stream* sh_stream = streams[r];
                const bool want_lat_shexp = (s.is_latent_moe && s.has_shexp && !s.shexp_gated);
                BufferPtr sh_su, sh_sa;
                if (want_lat_shexp) {
                    if (!(st = ensure_shexp_scratch(r, sff, sh_su, sh_sa, s.shexp_out[r]))) return st;
                    if (seq_q <= 8u && devs[r]->aux_stream() && devs[r]->fork_aux_stream().is_ok()) {
                        sh_stream = devs[r]->aux_stream();
                        s.shexp_aux_active[r] = true;
                    }
                }
                if (!(st = devs[r]->op_moe_fused_ffn(*streams[r], *ein, *s.r_logits[r],
                                                     up_buf, up_buf, dn_buf, *eout, mp,
                                                     nullptr, nullptr, nullptr, nullptr,
                                                     lw.moe_exp_probs_b.buf.get(),
                                                     pooled_layer ? lw.zc_moe_slot_map.get() : nullptr,
                                                     zc_layer ? m.zc_host_up_buf_[r].get() : nullptr,
                                                     zc_layer ? m.zc_host_down_buf_[r].get() : nullptr,
                                                     (ct_layer && r == 0) ? ct_slot0 : nullptr,
                                                     (ct_layer && r == 0) ? ct_dseq0 : nullptr,
                                                     ct_hits0))) return st;
                if (want_lat_shexp) {
                    if (!(st = devs[r]->op_gemm(*sh_stream, *ffn_norm_b[r], *lw.shexp_up.buf, *sh_su,
                                                {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype, .reuse_a_preq = true}))) return st;
                    if (!(st = run_relu_clamp_sqr_on_stream(r, *sh_stream, *sh_su, *sh_sa, seq_q * sff))) return st;
                    if (!(st = devs[r]->op_gemm(*sh_stream, *sh_sa, *lw.shexp_down.buf, *s.shexp_out[r],
                                                {.M = seq_q, .N = H, .K = sff, .trans_b = true, .alpha = lw.shexp_down.tensor_scale, .b_dtype = lw.shexp_down.dtype, .reuse_a_preq = true}))) return st;
                    if (r == 1) s.shexp_async = true;
                }
            } else {
                const bool can_fuse_sh =
                    (seq_q <= 8u) && !s.is_latent_moe && !shortcut_b[r] &&
                    s.has_shexp && s.shexp_gated &&
                    lw.shexp_gate.dtype == DType::Q8_0 && lw.shexp_up.dtype == DType::Q8_0 && lw.shexp_down.dtype == DType::Q8_0 &&
                    sff > 0u && sff <= 1024u && (sff & 31u) == 0u && (H & 31u) == 0u &&
                    (!lw.shexp_gate_inp.buf || lw.shexp_gate_inp.dtype == DType::F32);
                if (can_fuse_sh) {
                    const MoeFusedParams mp{
                        .M = seq_q, .H = H, .FF = ff, .num_experts = s.E, .top_k = s.K_top,
                        .norm_topk_prob = m.cfg_.norm_topk_prob, .gelu = m.cfg_.use_gelu,
                        .gate_dtype = lw.moe_gate_exps.dtype, .up_dtype = lw.moe_up_exps.dtype, .down_dtype = lw.moe_down_exps.dtype,
                        .shexp_ff = sff, .shexp_dtype = lw.shexp_gate.dtype,
                    };
                    if (!(st = devs[r]->op_moe_fused_ffn(*streams[r], *ein, *s.r_logits[r],
                                                         *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                                         *lw.moe_down_exps.buf, *eout, mp,
                                                         lw.shexp_gate.buf.get(), lw.shexp_up.buf.get(),
                                                         lw.shexp_down.buf.get(), lw.shexp_gate_inp.buf.get()))) return st;
                    if (r == 1) s.shexp_fused = true;
                } else {
                    const MoeFusedParams mp{
                        .M = seq_q, .H = s.exp_dim, .FF = ff, .num_experts = s.E, .top_k = s.K_top,
                        .norm_topk_prob = m.cfg_.norm_topk_prob, .gelu = m.cfg_.use_gelu,
                        .gate_dtype = lw.moe_gate_exps.dtype, .up_dtype = lw.moe_up_exps.dtype, .down_dtype = lw.moe_down_exps.dtype,
                    };
                    if (!(st = devs[r]->op_moe_fused_ffn(*streams[r], *ein, *s.r_logits[r],
                                                         *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                                         *lw.moe_down_exps.buf, *eout, mp))) return st;
                }
            }
        }
        if (ct_layer) {
            Buffer* eout0 = s.is_latent_moe ? s.lat_out[0].get() : s.moe_out[0].get();
            if (!(st = devs[0]->op_cputail_merge_add(*streams[0], ct_slot0, ct_dseq0, *eout0, seq_q * s.exp_dim))) return st;
        }
        m.stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * s.K_top;
        return Status::ok();
    }

    // Latent MoE: Fused P2P AllReduce+RMSNorm+Q8_1 -> HALF row-split latent_up -> 1 P2P AllReduce H.
    Status run_ep_moe_latent_up(EpMoeState& s, BufferPtr down_b[2]) {
        Device& dev0 = *devs[0];
        Device& dev1 = *devs[1];
        auto& sc0 = *scs[0];
        auto& sc1 = *scs[1];
        Status st = Status::ok();

        BufferPtr lat_norm[2];
        bool fused_lat_norm = false;
        if (s.lws[0]->moe_routed_norm.buf && seq_q <= 8u && s.exp_dim <= 2048u && (s.exp_dim & 31u) == 0u) {
            auto ln0 = m.ensure_scratch(dev0, sc0.moe_latent_norm, s.exp_bytes_tok);
            auto ln1 = m.ensure_scratch(dev1, sc1.moe_latent_norm, s.exp_bytes_tok);
            if (ln0 && ln1) {
                Status fst = dev0.op_allreduce_rmsnorm_q8_peer_pair(
                    dev1, *s.lat_out[0], *s.lat_out[1],
                    *s.lws[0]->moe_routed_norm.buf, *s.lws[1]->moe_routed_norm.buf,
                    **ln0, **ln1, seq_q, s.exp_dim,
                    m.cfg_.rms_norm_eps, m.cfg_.rms_norm_add_one, true);
                if (fst) {
                    lat_norm[0] = *ln0;
                    lat_norm[1] = *ln1;
                    fused_lat_norm = true;
                    ++m.stats_.all_reduce_collectives;
                    m.stats_.cross_device_bytes += s.exp_bytes_tok * 2u;
                }
            }
        }
        if (!fused_lat_norm) {
            if (!(st = all_reduce_sum(*s.lat_out[0], *s.lat_out[1], seq_q * s.exp_dim, s.exp_bytes_tok))) return st;
        }

        const uint32_t h0 = H / 2u;
        const uint32_t h_cnts[2] = {h0, H - h0};
        const uint32_t h_offs[2] = {0u, h0};
        for (int r = 0; r < 2; ++r) {
            auto& lw = *s.lws[r];
            Buffer* lu_in = s.lat_out[r].get();
            if (fused_lat_norm) {
                lu_in = lat_norm[r].get();
            } else if (lw.moe_routed_norm.buf) {
                auto ln = m.ensure_scratch(*devs[r], scs[r]->moe_latent_norm, s.exp_bytes_tok);
                if (!ln) return ln.status();
                if (!(st = devs[r]->op_rmsnorm(*streams[r], *s.lat_out[r], *lw.moe_routed_norm.buf, **ln,
                                               {.rows = seq_q, .cols = s.exp_dim, .eps = m.cfg_.rms_norm_eps, .add_one = m.cfg_.rms_norm_add_one}))) return st;
                lu_in = ln->get();
            }
            if (s.shexp_aux_active[r]) {
                if (!(st = devs[r]->join_aux_stream())) return st;
                s.shexp_aux_active[r] = false;
            }
            if (s.has_shexp && s.shexp_async) {
                const Device::GemmMultiOut lu_out{
                    lw.moe_latent_up.buf.get(), s.shexp_out[r].get(),
                    h_cnts[r], h_offs[r], H, lw.moe_latent_up.dtype, lw.moe_latent_up.tensor_scale, 1.0f};
                if (!(seq_q <= 6u && lw.moe_latent_up.dtype == DType::Q8_0 &&
                      devs[r]->op_gemm_multi(*streams[r], *lu_in, &lu_out, 1u, seq_q, s.exp_dim).is_ok())) {
                    if (!(st = devs[r]->op_gemm(*streams[r], *lu_in, *lw.moe_latent_up.buf, *s.moe_out[r],
                                                {.M = seq_q, .N = h_cnts[r], .K = s.exp_dim, .trans_b = true, .alpha = lw.moe_latent_up.tensor_scale, .b_dtype = lw.moe_latent_up.dtype, .reuse_a_preq = (lw.moe_routed_norm.buf != nullptr)}))) return st;
                    if (!(st = devs[r]->op_add(*streams[r], *s.shexp_out[r], *s.moe_out[r], *s.shexp_out[r],
                                               {.count = seq_q * h_cnts[r], .dst_stride = H, .src_stride = h_cnts[r], .dst_col_off = h_offs[r]}))) return st;
                }
                s.moe_out[r] = s.shexp_out[r];
            } else {
                auto tmp_half = m.ensure_scratch(*devs[r], scs[r]->down, static_cast<std::size_t>(seq_q) * h_cnts[r] * sizeof(float));
                if (!tmp_half) return tmp_half.status();
                if (!(st = devs[r]->fill_zero(*streams[r], *s.moe_out[r], 0, h_bytes))) return st;
                if (!(st = devs[r]->op_gemm(*streams[r], *lu_in, *lw.moe_latent_up.buf, **tmp_half,
                                            {.M = seq_q, .N = h_cnts[r], .K = s.exp_dim, .trans_b = true, .alpha = lw.moe_latent_up.tensor_scale, .b_dtype = lw.moe_latent_up.dtype}))) return st;
                if (!(st = devs[r]->op_add(*streams[r], *s.moe_out[r], **tmp_half, *s.moe_out[r],
                                           {.count = seq_q * h_cnts[r], .dst_stride = H, .src_stride = h_cnts[r], .dst_col_off = h_offs[r]}))) return st;
            }
        }
        const bool fuse_ffn_shc = (m.cfg_.is_hc() && m.cfg_.hc_static && !s.lws[0]->post_ffn_norm.buf);
        if (!fuse_ffn_shc) {
            if (!(st = all_reduce_sum(*s.moe_out[0], *s.moe_out[1], seq_q * H, h_bytes))) return st;
        }
        down_b[0] = s.moe_out[0];
        down_b[1] = s.moe_out[1];
        return Status::ok();
    }

    // Non-latent MoE (Qwen4): run unfused FF-split shexp (M > 1) on both GPUs, then 1 SINGLE P2P AllReduce.
    Status run_ep_moe_unfused_shexp(EpMoeState& s, BufferPtr ffn_norm_b[2], BufferPtr down_b[2]) {
        Status st = Status::ok();
        if (s.has_shexp && !s.shexp_fused) {
            for (int r = 0; r < 2; ++r) {
                auto& lw = *s.lws[r];
                const uint32_t sff = lw.tp_shexp_ffn_dim;
                BufferPtr su, sa, so;
                if (!(st = ensure_shexp_scratch(r, sff, su, sa, so))) return st;
                if (s.shexp_gated) {
                    const std::size_t sff_b = static_cast<std::size_t>(seq_q) * sff * sizeof(float);
                    auto sg = m.ensure_scratch(*devs[r], scs[r]->shexp_gate, sff_b);
                    if (!sg) return sg.status();
                    if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.shexp_gate.buf, **sg,
                                                {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_gate.tensor_scale, .b_dtype = lw.shexp_gate.dtype}))) return st;
                    if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.shexp_up.buf, *su,
                                                {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype, .reuse_a_preq = true}))) return st;
                    if (!(st = devs[r]->op_silu_mul(*streams[r], **sg, *su, *sa, {.count = seq_q * sff, .gelu = m.cfg_.use_gelu}))) return st;
                } else {
                    if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.shexp_up.buf, *su,
                                                {.M = seq_q, .N = sff, .K = H, .trans_b = true, .alpha = lw.shexp_up.tensor_scale, .b_dtype = lw.shexp_up.dtype, .reuse_a_preq = true}))) return st;
                    if (!(st = m.run_relu_clamp_sqr(*devs[r], *su, *sa, seq_q * sff))) return st;
                }
                if (!(st = devs[r]->op_gemm(*streams[r], *sa, *lw.shexp_down.buf, *so,
                                            {.M = seq_q, .N = H, .K = sff, .trans_b = true, .alpha = lw.shexp_down.tensor_scale, .b_dtype = lw.shexp_down.dtype}))) return st;
                if (lw.shexp_gate_inp.buf) {
                    auto sc = m.ensure_scratch(*devs[r], scs[r]->shexp_sg, static_cast<std::size_t>(seq_q) * sizeof(float));
                    if (!sc) return sc.status();
                    if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.shexp_gate_inp.buf, **sc,
                                                {.M = seq_q, .N = 1u, .K = H, .trans_b = true, .alpha = lw.shexp_gate_inp.tensor_scale, .b_dtype = lw.shexp_gate_inp.dtype}))) return st;
                    if (!(st = devs[r]->op_sigmoid_mul(*streams[r], **sc, *so, {.rows = seq_q, .cols = H, .scalar_gate = true}))) return st;
                }
                if (!(st = devs[r]->op_add(*streams[r], *s.moe_out[r], *so, *s.moe_out[r], {.count = seq_q * H}))) return st;
            }
        }
        const bool fuse_ffn_dhc = (m.cfg_.is_hc() && !m.cfg_.hc_static && !s.lws[0]->post_ffn_norm.buf &&
                                   seq_q <= 8u && s.l + 1u < m.cfg_.num_layers &&
                                   !m.layers_[s.l + 1u].ple.active && m.layers_[s.l + 1u].hc_attn.norm.buf != nullptr);
        if (!fuse_ffn_dhc) {
            if (!(st = all_reduce_sum(*s.moe_out[0], *s.moe_out[1], seq_q * H, h_bytes))) return st;
        }
        down_b[0] = s.moe_out[0];
        down_b[1] = s.moe_out[1];
        return Status::ok();
    }

    Status run_ep_moe_ffn(uint32_t l, BufferPtr ffn_norm_b[2], BufferPtr shortcut_b[2], BufferPtr down_b[2]) {
        EpMoeState s{};
        s.l = l;
        s.lws[0] = &m.layers_[l];
        s.lws[1] = &m.tp_peer_layers_[l];
        s.E = m.cfg_.num_experts;
        s.K_top = m.cfg_.num_experts_per_tok;
        s.is_latent_moe = (m.cfg_.moe_latent_size > 0 && s.lws[0]->moe_latent_down.buf && s.lws[0]->moe_latent_up.buf);
        s.exp_dim = s.is_latent_moe ? m.cfg_.moe_latent_size : H;
        s.exp_bytes_tok = static_cast<std::size_t>(seq_q) * s.exp_dim * sizeof(float);
        s.has_shexp = (s.lws[0]->shexp_up.buf && s.lws[0]->shexp_down.buf);
        s.shexp_gated = (s.lws[0]->shexp_gate.buf != nullptr);

        const bool use_cputail_gpu = m.tp_cputail_active_ && m.cputail_armed_ && seq_q <= 8u && s.lws[0]->zc_moe_slot_map != nullptr;
        const bool use_host_moe = !m.tp_zc_moe_active_ && !use_cputail_gpu && s.lws[0]->host_moe_up_exps.valid() && s.lws[0]->host_moe_down_exps.valid();

        Status st = Status::ok();
        for (int r = 0; r < 2; ++r) {
            auto& lw = *s.lws[r];
            Buffer& routed_in = shortcut_b[r] ? *shortcut_b[r] : *ffn_norm_b[r];
            auto rl = m.ensure_scratch(*devs[r], scs[r]->moe_logits, static_cast<std::size_t>(seq_q) * s.E * sizeof(float));
            auto mo = m.ensure_scratch(*devs[r], scs[r]->moe_out, h_bytes);
            if (!rl || !mo) return Status::out_of_memory("TP=2 MoE scratch failed");
            s.r_logits[r] = *rl;
            s.moe_out[r]  = *mo;
            if (r == 0 || !use_host_moe) {
                if (!(st = devs[r]->op_gemm(*streams[r], routed_in, *lw.moe_router.buf, *s.r_logits[r],
                                            {.M = seq_q, .N = s.E, .K = H, .trans_b = true, .alpha = lw.moe_router.tensor_scale, .b_dtype = lw.moe_router.dtype}))) return st;
            }
            if (s.is_latent_moe) {
                auto li = m.ensure_scratch(*devs[r], scs[r]->moe_latent, s.exp_bytes_tok);
                auto lo = m.ensure_scratch(*devs[r], scs[r]->moe_latent_out, s.exp_bytes_tok);
                if (!li || !lo) return Status::out_of_memory("TP=2 latent MoE scratch failed");
                s.lat_in[r] = *li;
                s.lat_out[r] = *lo;
                if (!(st = devs[r]->op_gemm(*streams[r], routed_in, *lw.moe_latent_down.buf, *s.lat_in[r],
                                            {.M = seq_q, .N = s.exp_dim, .K = H, .trans_b = true, .alpha = lw.moe_latent_down.tensor_scale, .b_dtype = lw.moe_latent_down.dtype, .reuse_a_preq = true}))) return st;
            }
        }
        tp_mark(tp_moe_rtr_ms);

        if (use_host_moe) {
            if (!(st = run_ep_moe_regime2_host(s, ffn_norm_b, shortcut_b))) return st;
        } else {
            if (!(st = run_ep_moe_on_gpu(s, ffn_norm_b, shortcut_b, use_cputail_gpu))) return st;
        }
        tp_mark(tp_moe_ffn_ms);

        if (s.is_latent_moe) {
            if (!(st = run_ep_moe_latent_up(s, down_b))) return st;
        } else {
            if (!(st = run_ep_moe_unfused_shexp(s, ffn_norm_b, down_b))) return st;
        }
        tp_mark(tp_shexp_ms);

        return Status::ok();
    }

    Status run_post_ffn_residual_or_hc(uint32_t l, BufferPtr down_b[2], BufferPtr ffn_hc_inj[2],
                                       bool& out_layer_scalar_applied) {
        TransformerModel::LayerWeights* lws[2] = {&m.layers_[l], &m.tp_peer_layers_[l]};
        Status st = Status::ok();
        out_layer_scalar_applied = false;

        if (m.cfg_.is_hc() && m.cfg_.hc_static && !lws[0]->post_ffn_norm.buf) {
            Buffer* part[2] = {down_b[0].get(), down_b[1].get()};
            const Buffer* w_mix[2] = {lws[0]->shc_ffn.mix.buf.get(), lws[1]->shc_ffn.mix.buf.get()};
            const Buffer* w_wr[2]  = {lws[0]->shc_ffn.write.buf.get(), lws[1]->shc_ffn.write.buf.get()};
            const Buffer* n_rd[2]  = {nullptr, nullptr};
            const Buffer* n_nm[2]  = {nullptr, nullptr};
            const Buffer* sc_rd[2] = {nullptr, nullptr};
            const Buffer* sc_nm[2] = {nullptr, nullptr};
            if (l + 1u < m.cfg_.num_layers && !m.layers_[l + 1u].ple.active &&
                m.layers_[l + 1u].shc_attn.read.buf && m.layers_[l + 1u].attn_norm.buf) {
                n_rd[0] = m.layers_[l + 1u].shc_attn.read.buf.get(); n_rd[1] = m.tp_peer_layers_[l + 1u].shc_attn.read.buf.get();
                n_nm[0] = m.layers_[l + 1u].attn_norm.buf.get();     n_nm[1] = m.tp_peer_layers_[l + 1u].attn_norm.buf.get();
                if (m.layers_[l + 1u].shc_moe_read.buf && m.layers_[l + 1u].ffn_pre_exp_norm.buf) {
                    sc_rd[0] = m.layers_[l + 1u].shc_moe_read.buf.get();     sc_rd[1] = m.tp_peer_layers_[l + 1u].shc_moe_read.buf.get();
                    sc_nm[0] = m.layers_[l + 1u].ffn_pre_exp_norm.buf.get(); sc_nm[1] = m.tp_peer_layers_[l + 1u].ffn_pre_exp_norm.buf.get();
                }
            }
            return run_static_hc_ar_write_read(part, w_mix, w_wr, n_rd, n_nm, sc_rd, sc_nm,
                                               attn_prenorm_ready, shortcut_prenorm_ready);
        }
        if (m.cfg_.is_hc() && !m.cfg_.hc_static && !lws[0]->post_ffn_norm.buf &&
            seq_q <= 8u && l + 1u < m.cfg_.num_layers && lws[0]->is_moe_layer &&
            !lws[0]->moe_latent_down.buf &&
            !m.layers_[l + 1u].ple.active && m.layers_[l + 1u].hc_attn.norm.buf != nullptr) {
            const Buffer* nn[2] = {m.layers_[l + 1u].hc_attn.norm.buf.get(), m.tp_peer_layers_[l + 1u].hc_attn.norm.buf.get()};
            return run_dyn_hc_ar_write_norm(down_b, ffn_hc_inj, nn);
        }

        const bool has_g4_ple_here = (g4_ple_all[0] && lws[0]->g4_ple_inp_gate.buf &&
                                      lws[0]->g4_ple_proj.buf && lws[0]->g4_ple_post_norm.buf);
        bool fused_next_ok = false;
        if (!m.cfg_.is_hc() && has_g4_ple_here && !lws[0]->is_moe_layer &&
            lws[0]->post_ffn_norm.buf && seq_q >= 1u && seq_q <= 6u && H <= 8192u && (H & 7u) == 0u) {
            BufferPtr hn_b[2];
            for (int r = 0; r < 2; ++r) {
                auto hn = m.ensure_scratch(*devs[r], alt_h_slot(r), h_bytes);
                if (!hn) return hn.status();
                hn_b[r] = *hn;
            }
            Status fst = devs[0]->op_allreduce_postnorm_add_prenorm_peer_pair(
                *devs[1], *down_b[0], *down_b[1], *hs[0], *hs[1],
                *lws[0]->post_ffn_norm.buf, *lws[1]->post_ffn_norm.buf,
                *lws[0]->post_ffn_norm.buf, *lws[1]->post_ffn_norm.buf,
                *hn_b[0], *hn_b[1], *hn_b[0], *hn_b[1],
                seq_q, H, m.cfg_.effective_post_norm_eps(), m.cfg_.rms_norm_eps,
                m.cfg_.rms_norm_add_one, false, false,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                false, false, 1.0f, /*skip_prenorm=*/true);
            if (fst.is_ok()) {
                record_all_reduce(h_bytes);
                hs[0] = hn_b[0]; hs[1] = hn_b[1];
                fused_next_ok = true;
            } else {
                if (fst.code() != StatusCode::Unimplemented) return fst;
                if (!(st = all_reduce_sum(*down_b[0], *down_b[1], seq_q * H, h_bytes))) return st;
            }
        } else if (!m.cfg_.is_hc() && !has_g4_ple_here &&
                   lws[0]->post_ffn_norm.buf && (l + 1u < m.cfg_.num_layers) &&
                   !m.layers_[l + 1u].ple.active && m.layers_[l + 1u].attn_norm.buf) {
            TransformerModel::LayerWeights* nlws[2] = {&m.layers_[l + 1u], &m.tp_peer_layers_[l + 1u]};
            const bool emit_f16 = (is_f16_act_dt(nlws[0]->wq.dtype) && seq_q <= 6u);
            const bool emit_q8  = (!emit_f16 && seq_q <= 6u && (H & 31u) == 0u && is_q8_act_dt(nlws[0]->wq.dtype));
            const bool deferred_ar = (!lws[0]->is_moe_layer && seq_q >= 1u && seq_q <= 6u && H <= 8192u && (H & 7u) == 0u);
            if (deferred_ar) {
                BufferPtr hn_b[2], nb_b[2];
                for (int r = 0; r < 2; ++r) {
                    auto hn = m.ensure_scratch(*devs[r], alt_h_slot(r), h_bytes);
                    auto nb = m.ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
                    if (!hn || !nb) return Status::out_of_memory("TP=2 fused P2P ffn scratch failed");
                    hn_b[r] = *hn;
                    nb_b[r] = *nb;
                }
                Status fst = devs[0]->op_allreduce_postnorm_add_prenorm_peer_pair(
                    *devs[1], *down_b[0], *down_b[1], *hs[0], *hs[1],
                    *lws[0]->post_ffn_norm.buf, *lws[1]->post_ffn_norm.buf,
                    *nlws[0]->attn_norm.buf, *nlws[1]->attn_norm.buf,
                    *hn_b[0], *hn_b[1], *nb_b[0], *nb_b[1],
                    seq_q, H, m.cfg_.effective_post_norm_eps(), m.cfg_.rms_norm_eps,
                    m.cfg_.rms_norm_add_one, emit_f16, emit_q8,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    false, false, lws[0]->layer_scalar);
                if (fst.is_ok()) {
                    record_all_reduce(h_bytes);
                    hs[0] = hn_b[0]; hs[1] = hn_b[1];
                    fused_next_ok = true;
                    out_layer_scalar_applied = true;
                    attn_prenorm_ready = true;
                } else {
                    if (fst.code() != StatusCode::Unimplemented) return fst;
                    if (!(st = all_reduce_sum(*down_b[0], *down_b[1], seq_q * H, h_bytes))) return st;
                }
            }
            if (!fused_next_ok) {
                const Buffer* pn[2] = {lws[0]->post_ffn_norm.buf.get(), lws[1]->post_ffn_norm.buf.get()};
                const Buffer* an[2] = {nlws[0]->attn_norm.buf.get(), nlws[1]->attn_norm.buf.get()};
                if (!(st = try_local_postnorm_add_prenorm_pair(down_b, pn, an, emit_f16, emit_q8,
                                                               lws[0]->layer_scalar, nullptr, fused_next_ok))) return st;
                if (fused_next_ok) {
                    out_layer_scalar_applied = true;
                    attn_prenorm_ready = true;
                }
            }
        }
        if (!fused_next_ok) {
            const Buffer* pn[2] = {lws[0]->post_ffn_norm.buf.get(), lws[1]->post_ffn_norm.buf.get()};
            const Buffer* sm[2] = {lws[0]->shc_ffn.mix.buf.get(), lws[1]->shc_ffn.mix.buf.get()};
            const Buffer* sw[2] = {lws[0]->shc_ffn.write.buf.get(), lws[1]->shc_ffn.write.buf.get()};
            return run_sublayer_residual_fallback(down_b, pn, sm, sw, ffn_hc_inj,
                                                  seq_q <= 8u && l + 1u < m.cfg_.num_layers);
        }
        return Status::ok();
    }

    Status run_gemma4_ple_residual(uint32_t l, bool& layer_scalar_applied) {
        TransformerModel::LayerWeights* lws[2] = {&m.layers_[l], &m.tp_peer_layers_[l]};
        Status st = Status::ok();
        const uint32_t ple_d = m.cfg_.gemma4_ple_dim;
        const std::size_t ple_l_bytes = static_cast<std::size_t>(seq_q) * ple_d * sizeof(float);
        const bool has_next_attn = (!m.cfg_.is_hc() && (l + 1u < m.cfg_.num_layers) &&
                                    !m.layers_[l + 1u].ple.active && m.layers_[l + 1u].attn_norm.buf);
        LayerWeights* nlws[2] = {has_next_attn ? &m.layers_[l + 1u] : nullptr,
                                 has_next_attn ? &m.tp_peer_layers_[l + 1u] : nullptr};
        const bool next_f16 = (has_next_attn && seq_q <= 6u &&
                               is_f16_act_dt(nlws[0]->wq.dtype));
        const bool next_q8  = (has_next_attn && !next_f16 && seq_q <= 6u && (H & 31u) == 0u &&
                               is_q8_act_dt(nlws[0]->wq.dtype));
        bool ple_post_fused_all = true;
        for (int r = 0; r < 2; ++r) {
            auto& lw = *lws[r];
            auto ac_or = m.ensure_scratch(*devs[r], scs[r]->g4_ple_act, ple_l_bytes);
            auto pr_or = m.ensure_scratch(*devs[r], scs[r]->g4_ple_proj, h_bytes);
            if (!ac_or || !pr_or) return Status::out_of_memory("TP=2 Gemma4 PLE layer scratch failed");
            bool gate_fused = false;
            if (lw.g4_ple_inp_gate.dtype == DType::F32 && lw.g4_ple_inp_gate.tensor_scale == 1.0f && seq_q <= 8u) {
                Status gs = devs[r]->op_gemv_f32_gelu_mul(
                    *streams[r], *hs[r], *lw.g4_ple_inp_gate.buf, *g4_ple_all[r],
                    l * ple_d, m.cfg_.num_layers * ple_d, **ac_or, seq_q, ple_d, H);
                if (gs.is_ok()) {
                    gate_fused = true;
                } else if (gs.code() != StatusCode::Unimplemented) {
                    return gs;
                }
            }
            if (!gate_fused) {
                auto sl_or = m.ensure_scratch(*devs[r], scs[r]->g4_ple_slice, ple_l_bytes);
                auto gt_or = m.ensure_scratch(*devs[r], scs[r]->g4_ple_gate, ple_l_bytes);
                if (!sl_or || !gt_or) return Status::out_of_memory("TP=2 Gemma4 PLE fallback scratch failed");
                if (seq_q == 1u) {
                    if (!(st = devs[r]->copy_buffer(*streams[r], *g4_ple_all[r], static_cast<std::size_t>(l) * ple_d * sizeof(float),
                                                    **sl_or, 0, ple_l_bytes))) return st;
                } else {
                    for (uint32_t t = 0; t < seq_q; ++t) {
                        const std::size_t soff = (static_cast<std::size_t>(t) * m.cfg_.num_layers + l) * ple_d * sizeof(float);
                        const std::size_t doff = static_cast<std::size_t>(t) * ple_d * sizeof(float);
                        if (!(st = devs[r]->copy_buffer(*streams[r], *g4_ple_all[r], soff, **sl_or, doff, ple_d * sizeof(float)))) return st;
                    }
                }
                if (!(st = devs[r]->op_gemm(*streams[r], *hs[r], *lw.g4_ple_inp_gate.buf, **gt_or,
                                            {.M = seq_q, .N = ple_d, .K = H, .trans_b = true, .b_dtype = lw.g4_ple_inp_gate.dtype}))) return st;
                if (!(st = devs[r]->op_silu_mul(*streams[r], **gt_or, **sl_or, **ac_or, {.count = seq_q * ple_d, .gelu = true}))) return st;
            }
            if (!(st = devs[r]->op_gemm(*streams[r], **ac_or, *lw.g4_ple_proj.buf, **pr_or,
                                        {.M = seq_q, .N = H, .K = ple_d, .trans_b = true, .b_dtype = lw.g4_ple_proj.dtype}))) return st;
            BufferPtr& alt = alt_h_slot(r);
            auto hn_or = m.ensure_scratch(*devs[r], alt, h_bytes);
            if (!hn_or) return hn_or.status();
            BufferPtr nb_ptr;
            if (has_next_attn) {
                auto nb_or = m.ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
                if (!nb_or) return nb_or.status();
                nb_ptr = *nb_or;
            }
            Status ps = devs[r]->op_postnorm_add_prenorm(
                *streams[r], **pr_or, *hs[r], *lw.g4_ple_post_norm.buf,
                has_next_attn ? *nlws[r]->attn_norm.buf : *lw.g4_ple_post_norm.buf,
                **hn_or, has_next_attn ? *nb_ptr : **hn_or,
                seq_q, H, m.cfg_.rms_norm_eps, m.cfg_.rms_norm_eps,
                m.cfg_.rms_norm_add_one, next_f16, lw.layer_scalar, next_q8,
                /*skip_prenorm=*/!has_next_attn, /*post_add_one_override=*/0);
            if (ps.is_ok()) {
                hs[r] = *hn_or;
            } else {
                if (ps.code() != StatusCode::Unimplemented) return ps;
                ple_post_fused_all = false;
                auto po_or = m.ensure_scratch(*devs[r], scs[r]->g4_ple_out, h_bytes);
                if (!po_or) return po_or.status();
                if (!(st = devs[r]->op_rmsnorm(*streams[r], **pr_or, *lw.g4_ple_post_norm.buf, **po_or,
                                               {.rows = seq_q, .cols = H, .eps = m.cfg_.rms_norm_eps, .add_one = false}))) return st;
                if (!(st = devs[r]->op_add(*streams[r], *hs[r], **po_or, *hs[r], {.count = seq_q * H}))) return st;
            }
        }
        if (ple_post_fused_all) {
            layer_scalar_applied = true;
            attn_prenorm_ready = has_next_attn;
        } else {
            attn_prenorm_ready = false;
        }

        return Status::ok();
    }

    StatusOr<std::pair<Device*, BufferPtr>> run(BufferPtr h_buf0, std::span<const int32_t> tokens,
                                                bool prune_shared_kv_to_last, bool skip_shared_kv_layers) {
        m.last_trunk_pruned_ = false;
        Status st = init_embeddings_and_g4_ple(std::move(h_buf0), tokens);
        if (!st) return st;

        const uint32_t g4_n_own_kv = (m.cfg_.num_kv_shared_layers > 0u && m.cfg_.num_kv_shared_layers < m.cfg_.num_layers)
                                         ? (m.cfg_.num_layers - m.cfg_.num_kv_shared_layers) : m.cfg_.num_layers;

        for (uint32_t l = 0; l < m.cfg_.num_layers; ++l) {
            if (l == g4_n_own_kv && (prune_shared_kv_to_last || skip_shared_kv_layers) && seq_q > 1u && !m.dflash2_tap_active_) {
                if (skip_shared_kv_layers) break;
                if (!(st = prune_to_last_token())) return st;
            }
            TransformerModel::LayerWeights* lws[2] = {&m.layers_[l], &m.tp_peer_layers_[l]};

            if (lws[0]->ple.active && m.ple_table_.valid() && !tokens.empty()) {
                if (!(st = run_qwen4_ple(l, tokens))) return st;
            }

            BufferPtr norm_b[2], proj_out[2], attn_hc_inj[2], shortcut_b[2];
            if (!(st = run_pre_attn_norm_or_hc(l, norm_b, proj_out, attn_hc_inj, shortcut_b))) return st;

            if (lws[0]->is_gdn) {
                if (!(st = run_gdn_sublayer(l, norm_b, proj_out))) return st;
            } else {
                if (!(st = run_attn_sublayer(l, norm_b, proj_out))) return st;
            }

            BufferPtr ffn_norm_b[2], ffn_hc_inj[2], g4_rtr_fused[2], g4_exp_fused[2];
            bool ffn_prenorm_done = false;
            bool g4_rtr_pre2_fused = false;
            if (!(st = run_post_attn_and_pre_ffn(l, proj_out, attn_hc_inj, ffn_norm_b, ffn_hc_inj,
                                                 ffn_prenorm_done, g4_rtr_pre2_fused,
                                                 g4_rtr_fused, g4_exp_fused))) return st;
            if (!lws[0]->has_ffn) continue;

            BufferPtr down_b[2];
            if (!lws[0]->is_moe_layer) {
                if (!(st = run_dense_ffn(l, ffn_norm_b, ffn_prenorm_done, down_b))) return st;
            } else if (m.cfg_.parallel_dense_and_moe) {
                bool dual_fused_ok = false;
                if (!(st = run_gemma4_dual_arm_moe(l, ffn_norm_b, ffn_prenorm_done, g4_rtr_pre2_fused,
                                                   g4_rtr_fused, g4_exp_fused, down_b, dual_fused_ok))) return st;
                if (dual_fused_ok) continue;
            } else {
                if (!(st = run_ep_moe_ffn(l, ffn_norm_b, shortcut_b, down_b))) return st;
            }

            bool layer_scalar_applied = false;
            if (!(st = run_post_ffn_residual_or_hc(l, down_b, ffn_hc_inj, layer_scalar_applied))) return st;

            if (g4_ple_all[0] && lws[0]->g4_ple_inp_gate.buf && lws[0]->g4_ple_proj.buf && lws[0]->g4_ple_post_norm.buf) {
                if (!(st = run_gemma4_ple_residual(l, layer_scalar_applied))) return st;
            }
            if (!layer_scalar_applied && lws[0]->layer_scalar != 1.0f) {
                for (int r = 0; r < 2; ++r) {
                    if (!(st = devs[r]->op_scale_add(*streams[r], *hs[r], *hs[r],
                                                     {.count = seq_q * H, .scale = lws[r]->layer_scalar - 1.0f}))) return st;
                }
                attn_prenorm_ready = false;
            }
        }

        if (!(st = flush_pending_hc())) return st;
        if (do_prof) {
            (void)devs[0]->synchronize();
            (void)devs[1]->synchronize();
            const double tot = tp_total_t.elapsed_ms();
            SI_LOG_INFO("PrefillProfile[TP=2] M=%u total=%.1fms (%.1f tok/s) | "
                        "ple=%.1f hc=%.1f gdn_proj=%.1f gdn_step=%.1f gdn_out=%.1f "
                        "attn_proj=%.1f attn_sdpa=%.1f moe_rtr=%.1f moe_ffn=%.1f shexp=%.1f dense=%.1f",
                        seq_q, tot, tot > 0.0 ? (1000.0 * seq_q / tot) : 0.0,
                        tp_ple_ms, tp_hc_ms, tp_gdn_proj_ms, tp_gdn_step_ms, tp_gdn_out_ms,
                        tp_attn_proj_ms, tp_attn_sdpa_ms, tp_moe_rtr_ms, tp_moe_ffn_ms, tp_shexp_ms, tp_dense_ms);
        }

        m.tp_last_h0_ = hs[0];
        m.tp_last_h1_ = hs[1];
        m.kv_cache_.advance(orig_seq_q);
        return std::make_pair(devs[0], std::move(hs[0]));
    }
};

StatusOr<std::pair<Device*, BufferPtr>> TransformerModel::forward_trunk_tp2(
    BufferPtr h_buf0, uint32_t seq_q, uint32_t pos_offset, std::span<const int32_t> tokens,
    bool prune_shared_kv_to_last, bool skip_shared_kv_layers) {
    Tp2TrunkRunner runner(*this, seq_q, pos_offset);
    return runner.run(std::move(h_buf0), tokens, prune_shared_kv_to_last, skip_shared_kv_layers);
}

// ============================================================================
// 5. Vocab-Split TP=2 LM Head (Full Logits, Batched KLD, and Zero-D2H Greedy Argmax!)
// ============================================================================
StatusOr<std::vector<float>> TransformerModel::run_lm_head_last_tp2(
    Buffer& h0, Buffer& h1, uint32_t seq_q) {
    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    Buffer* hs[2] = {&h0, &h1};
    const uint32_t H = cfg_.hidden_size;
    const uint32_t stream_dim = cfg_.is_hc() ? (cfg_.hc_count * H) : H;
    const std::size_t last_in_bytes = static_cast<std::size_t>(stream_dim) * sizeof(float);
    const std::size_t last_tok_bytes = static_cast<std::size_t>(H) * sizeof(float);
    const std::size_t last_tok_off = static_cast<std::size_t>(seq_q - 1u) * last_in_bytes;
    Status st = Status::ok();

    BufferPtr logits_b[2];
    for (int r = 0; r < 2; ++r) {
        Device& d = *devs[r];
        Stream& ds = d.default_stream();
        auto& sc = scratch_for(d);
        Buffer* norm_in = hs[r];
        if (seq_q > 1u) {
            auto lh = ensure_scratch(d, sc.lm_h, last_in_bytes);
            if (!lh) return lh.status();
            if (!(st = d.copy_buffer(ds, *hs[r], last_tok_off, **lh, 0, last_in_bytes))) return st;
            norm_in = lh->get();
        }
        auto fn = ensure_scratch(d, sc.lm_norm, last_tok_bytes);
        if (!fn) return fn.status();
        const WeightBuf& onorm = (r == 0) ? output_norm_ : tp_peer_output_norm_;
        const WeightBuf& hrd   = (r == 0) ? hc_head_read_ : tp_peer_hc_head_read_;
        const HcWeights& ohc   = (r == 0) ? output_hc_ : tp_peer_output_hc_;
        const WeightBuf& lmh   = (r == 0) ? lm_head_ : tp_peer_lm_head_;
        if (cfg_.is_hc() && cfg_.hc_static) {
            if (!(st = run_static_hc_read(d, *norm_in, *hrd.buf, *onorm.buf, **fn, 1u))) return st;
        } else if (cfg_.is_hc()) {
            if (!(st = run_hc_read(d, *norm_in, ohc, **fn, nullptr, 1u))) return st;
        } else {
            if (!(st = d.op_rmsnorm(ds, *norm_in, *onorm.buf, **fn,
                                    {.rows = 1u, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.final_norm_add_one}))) return st;
        }
        const uint32_t vc = tp_vocab_counts_[r];
        auto lb = ensure_scratch(d, sc.logits, static_cast<std::size_t>(vc) * sizeof(float));
        if (!lb) return lb.status();
        logits_b[r] = *lb;
        if (!(st = d.op_gemm(ds, **fn, *lmh.buf, *logits_b[r],
                             {.M = 1u, .N = vc, .K = H, .trans_b = true, .alpha = lmh.tensor_scale * cfg_.output_multiplier, .b_dtype = lmh.dtype, .reuse_a_preq = true}))) return st;
    }

    std::vector<float> logits(cfg_.vocab_size);
    for (int r = 0; r < 2; ++r) {
        if (!(st = devs[r]->copy_from_device(
                  logits.data() + tp_vocab_starts_[r], *logits_b[r], 0,
                  static_cast<std::size_t>(tp_vocab_counts_[r]) * sizeof(float)))) return st;
    }
    if (cfg_.final_logit_softcapping > 0.0f) {
        const float cap = cfg_.final_logit_softcapping;
        for (float& v : logits) v = cap * std::tanh(v / cap);
    }
    return logits;
}

StatusOr<int32_t> TransformerModel::forward_decode_greedy_tp2(int32_t token, uint32_t pos_offset) {
    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    const uint32_t H = cfg_.hidden_size;
    const std::size_t last_tok_bytes = static_cast<std::size_t>(H) * sizeof(float);
    int32_t one[1] = {token};
    Status st = Status::ok();

    auto argmax_pair = [&]() -> StatusOr<int32_t> {
        int32_t idx[2] = {0, 0};
        float val[2] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        if (tp2_argmax_batched_) {
            Status r0 = devs[0]->op_argmax_batch_read(devs[0]->default_stream(), 1u, &idx[0], &val[0]);
            if (!r0) return r0;
            Status r1 = devs[1]->op_argmax_batch_read(devs[1]->default_stream(), 1u, &idx[1], &val[1]);
            if (!r1) return r1;
            return (val[1] > val[0]) ? (static_cast<int32_t>(tp_vocab_starts_[1]) + idx[1])
                                     : (static_cast<int32_t>(tp_vocab_starts_[0]) + idx[0]);
        }
        for (int r = 0; r < 2; ++r) {
            auto& sc = scratch_for(*devs[r]);
            auto id_or = devs[r]->op_argmax(devs[r]->default_stream(), *sc.logits, tp_vocab_counts_[r]);
            if (!id_or) return id_or.status();
            idx[r] = *id_or;
            if (!(st = devs[r]->copy_from_device(&val[r], *sc.logits,
                                                 static_cast<std::size_t>(idx[r]) * sizeof(float), sizeof(float)))) return st;
        }
        return (val[1] > val[0]) ? (static_cast<int32_t>(tp_vocab_starts_[1]) + idx[1])
                                 : (static_cast<int32_t>(tp_vocab_starts_[0]) + idx[0]);
    };

    auto run_lm_pair = [&](Buffer& h0, Buffer& h1) -> Status {
        Buffer* hs[2] = {&h0, &h1};
        bool both_batched = true;
        for (int r = 0; r < 2; ++r) {
            Device& d = *devs[r];
            Stream& ds = d.default_stream();
            auto& sc = scratch_for(d);
            auto fn = ensure_scratch(d, sc.lm_norm, last_tok_bytes);
            if (!fn) return fn.status();
            const WeightBuf& onorm = (r == 0) ? output_norm_ : tp_peer_output_norm_;
            const WeightBuf& hrd   = (r == 0) ? hc_head_read_ : tp_peer_hc_head_read_;
            const HcWeights& ohc   = (r == 0) ? output_hc_ : tp_peer_output_hc_;
            const WeightBuf& lmh   = (r == 0) ? lm_head_ : tp_peer_lm_head_;
            if (cfg_.is_hc() && cfg_.hc_static) {
                if (!(st = run_static_hc_read(d, *hs[r], *hrd.buf, *onorm.buf, **fn, 1u))) return st;
            } else if (cfg_.is_hc()) {
                if (!(st = run_hc_read(d, *hs[r], ohc, **fn, nullptr, 1u))) return st;
            } else {
                if (!(st = d.op_rmsnorm(ds, *hs[r], *onorm.buf, **fn,
                                        {.rows = 1u, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.final_norm_add_one}))) return st;
            }
            const uint32_t vc = tp_vocab_counts_[r];
            auto lb = ensure_scratch(d, sc.logits, static_cast<std::size_t>(vc) * sizeof(float));
            if (!lb) return lb.status();
            if (!(st = d.op_gemm(ds, **fn, *lmh.buf, **lb,
                                 {.M = 1u, .N = vc, .K = H, .trans_b = true, .alpha = lmh.tensor_scale * cfg_.output_multiplier, .b_dtype = lmh.dtype, .reuse_a_preq = true}))) return st;
            if (!d.op_argmax_batch_launch(ds, **lb, 1u, vc).is_ok()) both_batched = false;
        }
        tp2_argmax_batched_ = both_batched;
        return Status::ok();
    };

    const bool can_graph = tp2_graph_eligible_ && tp2_graph_state_ != DecodeGraphState::Disabled &&
                           (host_tok_embd_.valid() || tp_peer_token_embd_.buf != nullptr) &&
                           !std::getenv("SI_NO_TP2_GRAPH");
    if (can_graph) {
        auto prep_inputs = [&]() -> Status {
            if (host_tok_embd_.valid()) {
                std::vector<float> emb_h(H, 0.0f);
                if (token >= 0 && static_cast<uint64_t>(token) < host_tok_embd_.num_rows) {
                    const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
                    dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(token) * host_tok_embd_.row_bytes,
                                   emb_h.data(), H);
                    const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
                    if (escale != 1.0f) {
                        for (uint32_t d = 0; d < H; ++d) emb_h[d] *= escale;
                    }
                    if (cfg_.embed_norm) {
                        float ss = 0.0f;
                        for (uint32_t d = 0; d < H; ++d) ss += emb_h[d] * emb_h[d];
                        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(H) + cfg_.rms_norm_eps);
                        for (uint32_t d = 0; d < H; ++d) emb_h[d] *= inv_rms;
                    }
                }
                for (int r = 0; r < 2; ++r) {
                    auto& sc = scratch_for(*devs[r]);
                    auto hb = ensure_scratch(*devs[r], sc.h_a, last_tok_bytes);
                    if (!hb) return hb.status();
                    if (!(st = devs[r]->copy_to_device_async(devs[r]->default_stream(), **hb, 0, emb_h.data(), last_tok_bytes))) return st;
                }
            } else {
                for (int r = 0; r < 2; ++r) {
                    auto& sc = scratch_for(*devs[r]);
                    if (!sc.ids || sc.ids->size_bytes() < sizeof(int32_t) || !sc.ids->host_ptr()) {
                        auto pb = devs[r]->allocate(64u, MemDomain::HostPinned);
                        if (pb && (*pb)->host_ptr()) sc.ids = std::move(*pb);
                    }
                    if (sc.ids && sc.ids->host_ptr()) {
                        *static_cast<int32_t*>(sc.ids->host_ptr()) = token;
                        std::atomic_thread_fence(std::memory_order_release);
                    } else {
                        auto id_b = ensure_scratch(*devs[r], sc.ids, sizeof(int32_t));
                        if (!id_b) return id_b.status();
                        if (!(st = devs[r]->copy_to_device_async(devs[r]->default_stream(), **id_b, 0, one, sizeof(int32_t)))) return st;
                    }
                }
            }
            if (g4_ple_active_ && ple_table_.valid()) {
                const uint32_t ple_total_d = cfg_.num_layers * cfg_.gemma4_ple_dim;
                const std::size_t ple_bytes = static_cast<std::size_t>(ple_total_d) * sizeof(float);
                std::vector<float> ple_h(ple_total_d, 0.0f);
                if (token >= 0 && static_cast<uint64_t>(token) < ple_table_.num_rows) {
                    const auto* tb = static_cast<const uint8_t*>(ple_table_.data);
                    dequantize_row(ple_table_.dtype, tb + static_cast<uint64_t>(token) * ple_table_.row_bytes, ple_h.data(), ple_total_d);
                    const float tok_sc = std::sqrt(static_cast<float>(cfg_.gemma4_ple_dim) * 0.5f);
                    for (uint32_t j = 0; j < ple_total_d; ++j) ple_h[j] *= tok_sc;
                }
                for (int r = 0; r < 2; ++r) {
                    auto& sc = scratch_for(*devs[r]);
                    auto pe = ensure_scratch(*devs[r], sc.ple_emb, ple_bytes);
                    if (!pe) return pe.status();
                    if (!(st = devs[r]->copy_to_device_async(devs[r]->default_stream(), **pe, 0, ple_h.data(), ple_bytes))) return st;
                }
            } else if (ple_layer_count_ == 1u && ple_table_.valid()) {
                const uint32_t ple_ed = ple_state_.embed_dim();
                const std::size_t ple_bytes = static_cast<std::size_t>(ple_ed) * sizeof(float);
                std::vector<float> ple_emb_h(ple_ed, 0.0f);
                ple_hash_and_gather_f32(ple_state_, ple_table_, std::span<const int32_t>(one, 1),
                                        cfg_.ple_layer_multipliers, cfg_.ple_head_vocab_sizes,
                                        cfg_.ple_head_offsets, ple_emb_h.data());
                for (int r = 0; r < 2; ++r) {
                    auto& sc = scratch_for(*devs[r]);
                    auto pe = ensure_scratch(*devs[r], sc.ple_emb, ple_bytes);
                    if (!pe) return pe.status();
                    if (!(st = devs[r]->copy_to_device_async(devs[r]->default_stream(), **pe, 0, ple_emb_h.data(), ple_bytes))) return st;
                }
            }
            return Status::ok();
        };

        if (tp2_graph_state_ == DecodeGraphState::Captured) {
            if (!(st = prep_inputs())) return st;
            if (!(st = kv_cache_.ensure_blocks_for(pos_offset + 1u))) return st;
            cputail_begin_step(1u);
            if (!(st = launch_tp2_graph_pair(*devs[0], *devs[1], pos_offset, 0u))) { cputail_end_step(true); return st; }
            kv_cache_.advance(1u);
            if (cfg_.is_moe()) stats_.moe_expert_dispatches += static_cast<uint64_t>(cfg_.num_layers) * cfg_.num_experts_per_tok;
            auto res = argmax_pair();
            cputail_end_step(!res.is_ok());
            if (res.is_ok()) cputail_promote_hot_experts_tp2(8u);
            return res;
        }

        if (tp2_graph_state_ == DecodeGraphState::Warmed) {
            if (!(st = prep_inputs())) return st;
            if (!(st = kv_cache_.ensure_blocks_for(kv_cache_.max_seq_len()))) return st;
            (void)devs[0]->synchronize();
            (void)devs[1]->synchronize();
            Status b0 = devs[0]->begin_decode_graph_capture(pos_offset);
            Status b1 = b0.is_ok() ? devs[1]->begin_decode_graph_capture(pos_offset) : Status::ok();
            if (b0.is_ok() && b1.is_ok()) {
                pre_uploaded_decode_ = true;
                cputail_armed_ = tp_cputail_active_;
                auto trunk_or = forward_trunk(one, pos_offset);
                Status cap_st = trunk_or.status();
                if (cap_st.is_ok() && tp_last_h1_) cap_st = run_lm_pair(*trunk_or->second, *tp_last_h1_);
                cputail_armed_ = false;
                pre_uploaded_decode_ = false;
                Status e0 = devs[0]->end_decode_graph_capture();
                Status e1 = devs[1]->end_decode_graph_capture();
                if (cap_st.is_ok() && e0.is_ok() && e1.is_ok()) {
                    tp2_graph_state_ = DecodeGraphState::Captured;
                    SI_LOG_INFO("Captured Dual-GPU TP=2 decode HIP Graph across %s + %s",
                                devs[0]->info().id.c_str(), devs[1]->info().id.c_str());
                    cputail_begin_step(1u);
                    if (!(st = launch_tp2_graph_pair(*devs[0], *devs[1], pos_offset, 0u))) { cputail_end_step(true); return st; }
                    auto res = argmax_pair();
                    cputail_end_step(!res.is_ok());
                    if (res.is_ok()) cputail_promote_hot_experts_tp2(8u);
                    return res;
                }
                devs[0]->invalidate_decode_graph();
                devs[1]->invalidate_decode_graph();
                tp2_graph_state_ = DecodeGraphState::Disabled;
                SI_LOG_INFO("Dual-GPU TP=2 decode graph capture disabled: %s / %s / %s",
                            cap_st.to_string().c_str(), e0.to_string().c_str(), e1.to_string().c_str());
                kv_cache_.set_seq_len(pos_offset);
                pre_uploaded_decode_ = true;
                auto t2 = forward_trunk(one, pos_offset);
                pre_uploaded_decode_ = false;
                if (!t2) return t2.status();
                if (!(st = run_lm_pair(*t2->second, *tp_last_h1_))) return st;
                return argmax_pair();
            } else {
                SI_LOG_INFO("Dual-GPU TP=2 decode graph begin_capture failed: %s / %s",
                            b0.to_string().c_str(), b1.to_string().c_str());
                devs[0]->invalidate_decode_graph();
                devs[1]->invalidate_decode_graph();
                tp2_graph_state_ = DecodeGraphState::Disabled;
            }
        }

        if (tp2_graph_state_ == DecodeGraphState::Cold) {
            if (!(st = prep_inputs())) return st;
            cputail_begin_step(1u);
            pre_uploaded_decode_ = true;
            auto trunk_or = forward_trunk(one, pos_offset);
            pre_uploaded_decode_ = false;
            if (!trunk_or) { cputail_end_step(true); return trunk_or.status(); }
            if (!(st = run_lm_pair(*trunk_or->second, *tp_last_h1_))) { cputail_end_step(true); return st; }
            tp2_graph_state_ = DecodeGraphState::Warmed;
            auto res = argmax_pair();
            cputail_end_step(!res.is_ok());
            if (res.is_ok()) cputail_promote_hot_experts_tp2(8u);
            return res;
        }
    }

    cputail_begin_step(1u);
    auto trunk_or = forward_trunk(one, pos_offset);
    if (!trunk_or) { cputail_end_step(true); return trunk_or.status(); }
    if (!tp_last_h1_) { cputail_end_step(true); return Status::unimplemented("TP=2 peer hidden state missing"); }
    if (!(st = run_lm_pair(*trunk_or->second, *tp_last_h1_))) { cputail_end_step(true); return st; }
    auto res = argmax_pair();
    cputail_end_step(!res.is_ok());
    if (res.is_ok()) cputail_promote_hot_experts_tp2(8u);
    return res;
}

StatusOr<std::vector<std::vector<float>>> TransformerModel::forward_logits_batch_tp2(
    std::span<const int32_t> tokens, uint32_t pos_offset) {
    auto trunk_or = forward_trunk(tokens, pos_offset);
    if (!trunk_or) return trunk_or.status();
    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
    const std::size_t all_h_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);
    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    Buffer* hs[2] = {trunk_or->second.get(), tp_last_h1_.get()};
    Status st = Status::ok();

    std::vector<std::vector<float>> out(seq_q, std::vector<float>(cfg_.vocab_size));
    for (int r = 0; r < 2; ++r) {
        Device& d = *devs[r];
        Stream& ds = d.default_stream();
        auto fn = d.allocate(all_h_bytes);
        if (!fn) return fn.status();
        const WeightBuf& onorm = (r == 0) ? output_norm_ : tp_peer_output_norm_;
        const WeightBuf& hrd   = (r == 0) ? hc_head_read_ : tp_peer_hc_head_read_;
        const HcWeights& ohc   = (r == 0) ? output_hc_ : tp_peer_output_hc_;
        const WeightBuf& lmh   = (r == 0) ? lm_head_ : tp_peer_lm_head_;
        if (cfg_.is_hc() && cfg_.hc_static) {
            if (!(st = run_static_hc_read(d, *hs[r], *hrd.buf, *onorm.buf, **fn, seq_q))) return st;
        } else if (cfg_.is_hc()) {
            if (!(st = run_hc_read(d, *hs[r], ohc, **fn, nullptr, seq_q))) return st;
        } else {
            if (!(st = d.op_rmsnorm(ds, *hs[r], *onorm.buf, **fn,
                                    {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.final_norm_add_one}))) return st;
        }
        const uint32_t vc = tp_vocab_counts_[r];
        auto lb = d.allocate(static_cast<std::size_t>(seq_q) * vc * sizeof(float));
        if (!lb) return lb.status();
        if (!(st = d.op_gemm(ds, **fn, *lmh.buf, **lb,
                             {.M = seq_q, .N = vc, .K = H, .trans_b = true, .alpha = lmh.tensor_scale * cfg_.output_multiplier, .b_dtype = lmh.dtype}))) return st;
        std::vector<float> flat(static_cast<std::size_t>(seq_q) * vc);
        if (!(st = d.copy_from_device(flat.data(), **lb, 0, flat.size() * sizeof(float)))) return st;
        for (uint32_t t = 0; t < seq_q; ++t) {
            std::memcpy(out[t].data() + tp_vocab_starts_[r],
                        flat.data() + static_cast<std::size_t>(t) * vc,
                        static_cast<std::size_t>(vc) * sizeof(float));
        }
    }
    if (cfg_.final_logit_softcapping > 0.0f) {
        const float cap = cfg_.final_logit_softcapping;
        for (auto& row : out) for (float& v : row) v = cap * std::tanh(v / cap);
    }
    return out;
}

} // namespace si
