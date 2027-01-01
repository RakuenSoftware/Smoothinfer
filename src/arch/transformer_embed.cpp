#include "arch/transformer.h"
#include "arch/arch_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "core/log.h"
#include "core/timer.h"
#include "smoothinfer/quant.h"

namespace si {

int32_t TransformerModel::resolve_task_id(std::string_view task) const noexcept {
    if (task.empty() || cfg_.lora_task_names.empty()) return -1;
    for (std::size_t i = 0; i < cfg_.lora_task_names.size(); ++i) {
        if (cfg_.lora_task_names[i] == task) return static_cast<int32_t>(i);
    }
    // Friendly aliases (e.g. "query" -> "retrieval.query", "passage" -> "retrieval.passage")
    if (task == "query") return resolve_task_id("retrieval.query");
    if (task == "passage" || task == "document") return resolve_task_id("retrieval.passage");
    return -1;
}

bool TransformerModel::can_batched_packed_rerank() const noexcept {
    if (const char* dis = std::getenv("SI_DISABLE_RERANK_BATCH"); dis && dis[0] == '1') {
        return false;
    }
    if (!plan_.embed_device || plan_.cross_device_cuts != 0u || tp_full_active_) return false;
    if (plan_.lm_head_device && plan_.lm_head_device != plan_.embed_device) return false;
    if (cfg_.num_layers == 0u || layers_.size() != cfg_.num_layers) return false;
    if (cfg_.is_moe() || cfg_.is_mla() || has_recurrent_state() ||
        cfg_.is_hc() || cfg_.is_mhc() || cfg_.is_inkling2() || cfg_.is_hy4_flash() ||
        cfg_.post_norm_only || cfg_.embed_norm || cfg_.residual_multiplier != 1.0f ||
        !cvecs_.empty() || active_lora_) {
        return false;
    }
    Device* dev = plan_.embed_device;
    for (const auto& lw : layers_) {
        if (lw.attn_dev != dev || lw.ffn_dev != dev) return false;
        if (!lw.tp_shards.empty() || lw.is_moe_layer || lw.is_gdn || !lw.has_ffn || !lw.has_own_kv) return false;
        if (lw.attn_has_output_gate || lw.attn_gate.buf || lw.attn_k_eq_v ||
            lw.post_attn_norm.buf || lw.post_ffn_norm.buf || lw.qk_norm_full ||
            lw.layer_scalar != 1.0f || lw.g4_ple_inp_gate.buf || lw.ple.active ||
            lw.dsa_idx.active || lw.msa_idx.active || !lw.attn_res_q.empty()) {
            return false;
        }
        if (!cfg_.post_layernorm && cfg_.arch != "modernbert" &&
            !lw.attn_norm.buf && lw.attn_norm_w.empty()) {
            return false;
        }
        if (!cfg_.post_layernorm && !lw.ffn_norm.buf && lw.ffn_norm_w.empty()) {
            return false;
        }
        if (!lw.wq.buf || !lw.wk.buf || !lw.wv.buf || !lw.wo.buf ||
            !lw.ffn_up.buf || !lw.ffn_down.buf) {
            return false;
        }
        if (!cfg_.non_gated_gelu_ffn && !lw.ffn_gate.buf) {
            return false;
        }
    }
    return true;
}

Status TransformerModel::ensure_yes_no_head_rows(int32_t yes_id, int32_t no_id) {
    if (cached_yes_no_ids_[0] == yes_id && cached_yes_no_ids_[1] == no_id &&
        cached_yes_no_w_[0].size() == cfg_.hidden_size &&
        cached_yes_no_w_[1].size() == cfg_.hidden_size) {
        return Status::ok();
    }
    if (!lm_head_.buf || !plan_.lm_head_device) {
        return Status::invalid_argument("lm_head buffer unavailable");
    }
    const uint32_t H = cfg_.hidden_size;
    const std::size_t row_bytes = dtype_nbytes(lm_head_.dtype, H);
    if (row_bytes == 0u ||
        lm_head_.buf->size_bytes() < static_cast<std::size_t>(cfg_.vocab_size) * row_bytes) {
        return Status::unimplemented("lm_head layout not row-addressable for 2-row scoring");
    }
    // Verify dequantize_row supports this dtype (standard dense & GGML/MXFP4/NVFP4 row formats)
    if (lm_head_.dtype == DType::NVFP4_SPLIT ||
        lm_head_.dtype == DType::FP8_E4M3) {
        return Status::unimplemented("lm_head dtype defers to full GEMM");
    }
    const int32_t ids[2] = {yes_id, no_id};
    std::vector<uint8_t> raw(row_bytes);
    for (int k = 0; k < 2; ++k) {
        if (ids[k] < 0 || static_cast<uint32_t>(ids[k]) >= cfg_.vocab_size) {
            return Status::invalid_argument("yes/no token ID out of vocab range");
        }
        const std::size_t off = static_cast<std::size_t>(ids[k]) * row_bytes;
        Status st = plan_.lm_head_device->copy_from_device(raw.data(), *lm_head_.buf, off, row_bytes);
        if (!st) return st;
        cached_yes_no_w_[k].resize(H);
        dequantize_row(lm_head_.dtype, raw.data(), cached_yes_no_w_[k].data(), H);
        if (lm_head_.tensor_scale != 1.0f) {
            for (float& v : cached_yes_no_w_[k]) v *= lm_head_.tensor_scale;
        }
    }
    cached_yes_no_ids_[0] = yes_id;
    cached_yes_no_ids_[1] = no_id;
    return Status::ok();
}

bool TransformerModel::score_yes_no_cached(const float* normed_h, int32_t yes_id, int32_t no_id,
                                           float& out_yes, float& out_no) const noexcept {
    const uint32_t H = cfg_.hidden_size;
    if (cached_yes_no_ids_[0] != yes_id || cached_yes_no_ids_[1] != no_id ||
        cached_yes_no_w_[0].size() != H || cached_yes_no_w_[1].size() != H) {
        return false;
    }
    double sy = 0.0, sn = 0.0;
    const float* wy = cached_yes_no_w_[0].data();
    const float* wn = cached_yes_no_w_[1].data();
    for (uint32_t d = 0u; d < H; ++d) {
        const double hv = static_cast<double>(normed_h[d]);
        sy += hv * static_cast<double>(wy[d]);
        sn += hv * static_cast<double>(wn[d]);
    }
    float fy = static_cast<float>(sy);
    float fn = static_cast<float>(sn);
    if (cfg_.final_logit_softcapping > 0.0f) {
        const float cap = cfg_.final_logit_softcapping;
        fy = cap * std::tanh(fy / cap);
        fn = cap * std::tanh(fn / cap);
    }
    out_yes = fy;
    out_no = fn;
    return true;
}

StatusOr<std::vector<float>> TransformerModel::forward_batched_packed(
    std::span<const int32_t> prefix_ids,
    const std::vector<std::vector<int32_t>>& seqs,
    const std::vector<std::vector<int32_t>>* token_type_seqs,
    PackedReadout readout) {
    if (seqs.empty()) return std::vector<float>{};
    if (!can_batched_packed_rerank()) {
        return Status::unimplemented("Model architecture does not support packed batched forward");
    }

    Device& dev = *plan_.embed_device;
    Stream& s = dev.default_stream();
    DeviceScratch& sc = scratch_for(dev);

    const uint32_t H = cfg_.hidden_size;
    const uint32_t P = static_cast<uint32_t>(prefix_ids.size());
    const uint32_t n_heads = cfg_.num_heads;
    const uint32_t n_kv_heads = cfg_.num_kv_heads;
    uint32_t max_hd = cfg_.head_dim;
    for (uint32_t l = 0u; l < cfg_.num_layers; ++l) max_hd = std::max(max_hd, cfg_.layer_hd(l));
    const uint32_t max_q_dim = n_heads * max_hd;
    const uint32_t max_kv_dim = n_kv_heads * max_hd;
    uint32_t max_ff = cfg_.intermediate_size;
    for (const auto& lw : layers_) {
        if (lw.layer_ffn_dim > max_ff) max_ff = lw.layer_ffn_dim;
    }

    // Bound packed chunk token count by SI_RERANK_BATCH_TOKENS (default 6144) and available VRAM
    // (including already-allocated persistent scratch buffers so budget never self-shrinks across calls).
    uint32_t max_packed_tokens = 6144u;
    if (const char* env_bt = std::getenv("SI_RERANK_BATCH_TOKENS"); env_bt && *env_bt) {
        const unsigned long v = std::strtoul(env_bt, nullptr, 10);
        if (v > 0ul) max_packed_tokens = static_cast<uint32_t>(v);
    }
    if (dev.info().kind != DeviceKind::Cpu) {
        std::size_t existing_sc = 0u;
        auto add_sz = [&](const BufferPtr& bp) { if (bp) existing_sc += bp->size_bytes(); };
        add_sz(sc.h_a); add_sz(sc.norm); add_sz(sc.proj_out);
        add_sz(sc.q); add_sz(sc.k); add_sz(sc.v); add_sz(sc.attn_out);
        add_sz(sc.gate); add_sz(sc.up);
        const std::size_t avail_b = dev.query_free_mem_bytes() + existing_sc;
        const std::size_t bytes_per_tok =
            (static_cast<std::size_t>(3u) * H + 2u * max_q_dim + 2u * max_kv_dim + 2u * max_ff) * sizeof(float);
        const std::size_t budget = (avail_b > (512ull << 20)) ? ((avail_b - (512ull << 20)) * 3u / 4u) : (256ull << 20);
        if (bytes_per_tok > 0u) {
            const uint32_t vram_cap = static_cast<uint32_t>(std::max<std::size_t>(256u, budget / bytes_per_tok));
            max_packed_tokens = std::min(max_packed_tokens, vram_cap);
        }
    }

    uint64_t sum_tail_tokens = 0u;
    uint32_t global_max_tail = 0u;
    for (const auto& t : seqs) {
        if (t.empty()) return Status::invalid_argument("forward_batched_packed() received empty sequence");
        sum_tail_tokens += t.size();
        global_max_tail = std::max<uint32_t>(global_max_tail, static_cast<uint32_t>(t.size()));
    }
    // Multi-chunk prefix caching in KV cache (only for causal/RMSNorm prefix-shared rerankers)
    const bool use_kv_prefix_multi =
        (P > 0u && seqs.size() > 1u && (P + sum_tail_tokens > max_packed_tokens) &&
         kv_cache_.max_seq_len() >= P + global_max_tail && !cfg_.use_layernorm &&
         !cfg_.post_layernorm && pos_embd_host_.empty() && token_type_embd_host_.empty());
    if (use_kv_prefix_multi) {
        kv_cache_.reset();
        cached_prefix_tokens_.clear();
        auto pt_or = forward_trunk(prefix_ids, 0u);
        if (!pt_or) { kv_cache_.reset(); return pt_or.status(); }
    }

    const std::size_t total_out_rows = (readout == PackedReadout::All)
        ? static_cast<std::size_t>(sum_tail_tokens)
        : seqs.size();
    std::vector<float> all_out(total_out_rows * H, 0.0f);
    std::size_t all_tok_cursor = 0u;

    const bool is_causal = cfg_.is_causal_attn();
    const float ln_eps = cfg_.effective_layer_norm_eps();

    std::size_t doc_start = 0u;
    while (doc_start < seqs.size()) {
        const uint32_t inline_P = use_kv_prefix_multi ? 0u : P;
        std::size_t doc_end = doc_start;
        uint32_t chunk_tokens = inline_P;
        uint32_t max_tail_len = 0u;
        while (doc_end < seqs.size()) {
            const uint32_t tl = static_cast<uint32_t>(seqs[doc_end].size());
            if (doc_end > doc_start && chunk_tokens + tl > max_packed_tokens) break;
            chunk_tokens += tl;
            if (tl > max_tail_len) max_tail_len = tl;
            ++doc_end;
        }
        const std::size_t B = doc_end - doc_start;
        const uint32_t total_M = chunk_tokens;

        std::vector<int32_t> packed_ids;
        packed_ids.reserve(total_M);
        if (inline_P > 0u) packed_ids.insert(packed_ids.end(), prefix_ids.begin(), prefix_ids.end());
        std::vector<uint32_t> tail_offs(B);
        std::vector<uint32_t> tail_lens(B);
        for (std::size_t j = 0u; j < B; ++j) {
            tail_offs[j] = static_cast<uint32_t>(packed_ids.size());
            tail_lens[j] = static_cast<uint32_t>(seqs[doc_start + j].size());
            packed_ids.insert(packed_ids.end(), seqs[doc_start + j].begin(), seqs[doc_start + j].end());
        }

        const std::size_t h_bytes    = static_cast<std::size_t>(total_M) * H * sizeof(float);
        const std::size_t q_bytes    = static_cast<std::size_t>(total_M) * max_q_dim * sizeof(float);
        const std::size_t kv_bytes   = static_cast<std::size_t>(total_M) * max_kv_dim * sizeof(float);
        const std::size_t ff_bytes   = static_cast<std::size_t>(total_M) * max_ff * sizeof(float);
        const uint32_t max_seg_q     = std::max(P, max_tail_len);
        const uint32_t max_seg_kv    = P + max_tail_len;
        const std::size_t sq_bytes   = static_cast<std::size_t>(max_seg_q) * max_q_dim * sizeof(float);
        const std::size_t skt_bytes  = static_cast<std::size_t>(max_tail_len) * max_kv_dim * sizeof(float);
        const std::size_t skv_bytes  = static_cast<std::size_t>(max_seg_kv) * max_kv_dim * sizeof(float);
        const std::size_t lm_bytes   = B * H * sizeof(float);

        auto h_or        = ensure_scratch(dev, sc.h_a, h_bytes);
        auto norm_or     = ensure_scratch(dev, sc.norm, h_bytes);
        auto proj_or     = ensure_scratch(dev, sc.proj_out, h_bytes);
        auto q_or        = ensure_scratch(dev, sc.q, q_bytes);
        auto k_or        = ensure_scratch(dev, sc.k, kv_bytes);
        auto v_or        = ensure_scratch(dev, sc.v, kv_bytes);
        auto ao_or       = ensure_scratch(dev, sc.attn_out, q_bytes);
        auto gate_or     = ensure_scratch(dev, sc.gate, ff_bytes);
        auto up_or       = ensure_scratch(dev, sc.up, ff_bytes);
        auto seg_q_or    = ensure_scratch(dev, sc.rr_seg_q, sq_bytes);
        auto seg_kt_or   = ensure_scratch(dev, sc.rr_seg_k_tail, skt_bytes);
        auto seg_k_or    = ensure_scratch(dev, sc.rr_seg_k, skv_bytes);
        auto seg_v_or    = ensure_scratch(dev, sc.rr_seg_v, skv_bytes);
        auto seg_o_or    = ensure_scratch(dev, sc.rr_seg_o, sq_bytes);
        auto lm_h_or     = ensure_scratch(dev, sc.lm_h, lm_bytes);
        auto lm_norm_or  = ensure_scratch(dev, sc.lm_norm, lm_bytes);
        if (!h_or || !norm_or || !proj_or || !q_or || !k_or || !v_or || !ao_or ||
            !gate_or || !up_or || !seg_q_or || !seg_kt_or || !seg_k_or || !seg_v_or ||
            !seg_o_or || !lm_h_or || !lm_norm_or) {
            return Status::out_of_memory("Batched packed trunk scratch allocation failed");
        }

        // 1. Embedding lookup for all packed tokens in one call
        Status st = Status::ok();
        if (host_tok_embd_.valid()) {
            std::vector<float> emb_host(static_cast<std::size_t>(total_M) * H, 0.0f);
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
            for (uint32_t t = 0u; t < total_M; ++t) {
                const int32_t tid = packed_ids[t];
                float* dst = emb_host.data() + static_cast<std::size_t>(t) * H;
                if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                    dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes, dst, H);
                    if (escale != 1.0f) {
                        for (uint32_t d = 0u; d < H; ++d) dst[d] *= escale;
                    }
                }
            }
            if (!(st = dev.copy_to_device(**h_or, 0u, emb_host.data(), h_bytes))) return st;
        } else {
            auto ids_or = ensure_scratch(dev, sc.ids, static_cast<std::size_t>(total_M) * sizeof(int32_t));
            if (!ids_or) return ids_or.status();
            if (!(st = dev.copy_to_device(**ids_or, 0u, packed_ids.data(),
                                          static_cast<std::size_t>(total_M) * sizeof(int32_t)))) return st;
            if (!(st = dev.op_embedding(s, *token_embd_.buf, **ids_or, **h_or,
                                        EmbeddingParams{
                                            .tokens = total_M,
                                            .hidden_dim = H,
                                            .vocab_size = cfg_.vocab_size,
                                            .weight_dtype = token_embd_.dtype,
                                            .scale = token_embd_.tensor_scale * cfg_.embedding_scale,
                                        }))) return st;
        }

        // 1b. Optional encoder embeddings (learned position_embd + token_type_embd + embeddings.LayerNorm)
        if (!pos_embd_host_.empty() || !token_type_embd_host_.empty() || !embed_ln_w_.empty()) {
            std::vector<float> eh(static_cast<std::size_t>(total_M) * H);
            if (dev.info().kind == DeviceKind::Cpu && (*h_or)->host_ptr()) {
                std::memcpy(eh.data(), (*h_or)->host_ptr(), h_bytes);
            } else {
                if (!(st = dev.copy_from_device(eh.data(), **h_or, 0u, h_bytes))) return st;
            }
            auto apply_pos_tt = [&](uint32_t base_off, uint32_t len, uint32_t pos0,
                                    const std::vector<int32_t>* tt_vec) {
                if (!pos_embd_host_.empty() && pos_embd_rows_ > 0u) {
                    for (uint32_t t = 0u; t < len; ++t) {
                        const uint32_t pid = std::min<uint32_t>(pos0 + t + cfg_.pos_emb_offset, pos_embd_rows_ - 1u);
                        const float* prow = pos_embd_host_.data() + static_cast<std::size_t>(pid) * H;
                        float* dst = eh.data() + static_cast<std::size_t>(base_off + t) * H;
                        for (uint32_t d = 0u; d < H; ++d) dst[d] += prow[d];
                    }
                }
                if (!token_type_embd_host_.empty() && token_type_embd_rows_ > 0u) {
                    for (uint32_t t = 0u; t < len; ++t) {
                        const uint32_t tid = (tt_vec && t < tt_vec->size() && (*tt_vec)[t] >= 0)
                            ? std::min<uint32_t>(static_cast<uint32_t>((*tt_vec)[t]), token_type_embd_rows_ - 1u)
                            : 0u;
                        const float* trow = token_type_embd_host_.data() + static_cast<std::size_t>(tid) * H;
                        float* dst = eh.data() + static_cast<std::size_t>(base_off + t) * H;
                        for (uint32_t d = 0u; d < H; ++d) dst[d] += trow[d];
                    }
                }
            };
            if (inline_P > 0u) apply_pos_tt(0u, inline_P, 0u, nullptr);
            for (std::size_t j = 0u; j < B; ++j) {
                const std::vector<int32_t>* tt = (token_type_seqs && (doc_start + j) < token_type_seqs->size())
                    ? &(*token_type_seqs)[doc_start + j] : nullptr;
                apply_pos_tt(tail_offs[j], tail_lens[j], P, tt);
            }
            if (!embed_ln_w_.empty()) {
                arch_layernorm_f32_rows(eh.data(), embed_ln_w_.data(),
                                        embed_ln_b_.empty() ? nullptr : embed_ln_b_.data(),
                                        eh.data(), total_M, H, ln_eps);
            }
            if (dev.info().kind == DeviceKind::Cpu && (*h_or)->host_ptr()) {
                std::memcpy((*h_or)->host_ptr(), eh.data(), h_bytes);
            } else {
                if (!(st = dev.copy_to_device(**h_or, 0u, eh.data(), h_bytes))) return st;
            }
        }

        // 2. Single-sweep transformer trunk: every linear GEMM runs ONCE across all packed tokens!
        for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
            const auto& lw = layers_[l];
            const uint32_t hd = (lw.layer_head_dim > 0u) ? lw.layer_head_dim : cfg_.head_dim;
            const uint32_t Q_dim = n_heads * hd;
            const uint32_t KV_dim = n_kv_heads * hd;
            const uint32_t FF = (lw.layer_ffn_dim > 0u) ? lw.layer_ffn_dim : cfg_.intermediate_size;
            const float l_theta = cfg_.layer_theta(l);
            const uint32_t l_rdim = cfg_.layer_rdim(l);
            const bool l_rprop = cfg_.layer_is_rope_proportional(l);
            const bool l_nope = (l_theta <= 0.0f);
            const uint32_t l_sw = cfg_.layer_window(l);
            const float l_scale = (cfg_.attn_scale > 0.0f) ? cfg_.attn_scale : 0.0f;

            // Attention pre-norm (Pre-LN RMSNorm / Pre-LN LayerNorm / identity for Post-LN & ModernBERT layer 0)
            Buffer* attn_in = h_or->get();
            if (!cfg_.post_layernorm) {
                if (cfg_.use_layernorm && !lw.attn_norm_w.empty()) {
                    if (!(st = run_layernorm_buf(dev, **h_or, lw.attn_norm_w, lw.attn_norm_b,
                                                 **norm_or, total_M, H, ln_eps))) return st;
                    attn_in = norm_or->get();
                } else if (lw.attn_norm.buf) {
                    if (!(st = dev.op_rmsnorm(s, **h_or, *lw.attn_norm.buf, **norm_or,
                                              {.rows = total_M, .cols = H, .eps = cfg_.rms_norm_eps,
                                               .add_one = cfg_.rms_norm_add_one}))) return st;
                    attn_in = norm_or->get();
                }
            }

            if (!(st = run_linear(dev, nullptr, 0u, *attn_in, lw.wq, **q_or, total_M, Q_dim, H, false))) return st;
            if (!(st = run_linear(dev, nullptr, 0u, *attn_in, lw.wk, **k_or, total_M, KV_dim, H, true))) return st;
            if (!(st = run_linear(dev, nullptr, 0u, *attn_in, lw.wv, **v_or, total_M, KV_dim, H, true))) return st;
            if (lw.bq.buf && !(st = dev.op_bias_add(s, *lw.bq.buf, **q_or, {.rows = total_M, .cols = Q_dim}))) return st;
            if (lw.bk.buf && !(st = dev.op_bias_add(s, *lw.bk.buf, **k_or, {.rows = total_M, .cols = KV_dim}))) return st;
            if (lw.bv.buf && !(st = dev.op_bias_add(s, *lw.bv.buf, **v_or, {.rows = total_M, .cols = KV_dim}))) return st;

            const std::size_t q_row_b  = static_cast<std::size_t>(Q_dim) * sizeof(float);
            const std::size_t kv_row_b = static_cast<std::size_t>(KV_dim) * sizeof(float);

            auto run_seg_attn = [&](const Buffer& qb, const Buffer& kb, const Buffer& vb, Buffer& ob,
                                    uint32_t sq, uint32_t skv, uint32_t poff, KVDType kdt) -> Status {
                if (!is_causal && l_sw > 0u && skv > l_sw && kdt == KVDType::F32) {
                    return run_symmetric_swa_attn(dev, qb, kb, vb, ob, sq, skv, poff,
                                                  n_heads, n_kv_heads, hd, l_scale, l_sw);
                }
                return dev.op_attention(s, qb, kb, vb, ob,
                                        {.seq_q = sq, .seq_kv = skv, .n_heads = n_heads, .n_kv_heads = n_kv_heads,
                                         .head_dim = hd, .pos_offset = poff, .scale = l_scale,
                                         .causal = is_causal, .sliding_window = is_causal ? l_sw : 0u,
                                         .logit_softcap = cfg_.attn_logit_softcapping,
                                         .kv_dtype = kdt});
            };

            // 2a. Inline shared prefix segment [0..P)
            if (inline_P > 0u) {
                if (!(st = dev.copy_buffer(s, **q_or, 0u, **seg_q_or, 0u, inline_P * q_row_b))) return st;
                if (!(st = dev.copy_buffer(s, **k_or, 0u, **seg_k_or, 0u, inline_P * kv_row_b))) return st;
                if (!(st = dev.copy_buffer(s, **v_or, 0u, **seg_v_or, 0u, inline_P * kv_row_b))) return st;
                if (!l_nope || lw.q_norm.buf || lw.k_norm.buf) {
                    if (!(st = dev.op_qk_norm_rope(s, **seg_q_or, **seg_k_or, lw.q_norm.buf.get(), lw.k_norm.buf.get(),
                                                   {.tokens = inline_P, .n_q_heads = n_heads, .n_kv_heads = n_kv_heads,
                                                    .head_dim = hd, .pos_offset = 0u, .theta = l_theta,
                                                    .eps = cfg_.rms_norm_eps, .neox_style = cfg_.rope_neox,
                                                    .add_one = cfg_.qk_norm_add_one, .rope_dim = l_rdim,
                                                    .skip_rope = l_nope, .rope_proportional = l_rprop}))) return st;
                }
                if (!(st = run_seg_attn(**seg_q_or, **seg_k_or, **seg_v_or, **seg_o_or, inline_P, inline_P, 0u, KVDType::F32))) return st;
                if (!(st = dev.copy_buffer(s, **seg_o_or, 0u, **ao_or, 0u, inline_P * q_row_b))) return st;
            }

            // 2b. Per-sequence segments: isolated attention over [prefix (0..P) | seq_j (P..P+L_j)]
            for (std::size_t j = 0u; j < B; ++j) {
                const uint32_t off_t = tail_offs[j];
                const uint32_t len_t = tail_lens[j];
                if (!(st = dev.copy_buffer(s, **q_or, off_t * q_row_b, **seg_q_or, 0u, len_t * q_row_b))) return st;
                if (!(st = dev.copy_buffer(s, **k_or, off_t * kv_row_b, **seg_kt_or, 0u, len_t * kv_row_b))) return st;
                if (!l_nope || lw.q_norm.buf || lw.k_norm.buf) {
                    if (!(st = dev.op_qk_norm_rope(s, **seg_q_or, **seg_kt_or, lw.q_norm.buf.get(), lw.k_norm.buf.get(),
                                                   {.tokens = len_t, .n_q_heads = n_heads, .n_kv_heads = n_kv_heads,
                                                    .head_dim = hd, .pos_offset = P, .theta = l_theta,
                                                    .eps = cfg_.rms_norm_eps, .neox_style = cfg_.rope_neox,
                                                    .add_one = cfg_.qk_norm_add_one, .rope_dim = l_rdim,
                                                    .skip_rope = l_nope, .rope_proportional = l_rprop}))) return st;
                }
                if (use_kv_prefix_multi) {
                    if (!(st = dev.copy_buffer(s, **v_or, off_t * kv_row_b, **seg_v_or, 0u, len_t * kv_row_b))) return st;
                    if (!(st = kv_cache_.append(l, P, len_t, **seg_kt_or, **seg_v_or))) return st;
                    if (!(st = run_seg_attn(**seg_q_or, kv_cache_.k_buffer(l), kv_cache_.v_buffer(l), **seg_o_or,
                                            len_t, P + len_t, P, kv_cache_.layer_kv_dtype(l)))) return st;
                } else {
                    if (!(st = dev.copy_buffer(s, **seg_kt_or, 0u, **seg_k_or, P * kv_row_b, len_t * kv_row_b))) return st;
                    if (!(st = dev.copy_buffer(s, **v_or, off_t * kv_row_b, **seg_v_or, P * kv_row_b, len_t * kv_row_b))) return st;
                    if (!(st = run_seg_attn(**seg_q_or, **seg_k_or, **seg_v_or, **seg_o_or,
                                            len_t, P + len_t, P, KVDType::F32))) return st;
                }
                if (!(st = dev.copy_buffer(s, **seg_o_or, 0u, **ao_or, off_t * q_row_b, len_t * q_row_b))) return st;
            }

            // O-proj + residual add (+ optional Post-LN) across ALL total_M tokens
            if (!(st = run_linear(dev, nullptr, 0u, **ao_or, lw.wo, **proj_or, total_M, H, Q_dim))) return st;
            if (lw.bo.buf && !(st = dev.op_bias_add(s, *lw.bo.buf, **proj_or, {.rows = total_M, .cols = H}))) return st;
            if (!(st = dev.op_add(s, **h_or, **proj_or, **h_or, {.count = total_M * H}))) return st;
            if (cfg_.post_layernorm && !lw.post_attn_norm_w.empty()) {
                if (!(st = run_layernorm_buf(dev, **h_or, lw.post_attn_norm_w, lw.post_attn_norm_b,
                                             **h_or, total_M, H, ln_eps))) return st;
            }

            // FFN norm + batched FFN (SwiGLU/GeGLU OR non-gated GELU) + residual (+ optional Post-LN)
            Buffer* ffn_in = h_or->get();
            if (!cfg_.post_layernorm) {
                if (cfg_.use_layernorm && !lw.ffn_norm_w.empty()) {
                    if (!(st = run_layernorm_buf(dev, **h_or, lw.ffn_norm_w, lw.ffn_norm_b,
                                                 **norm_or, total_M, H, ln_eps))) return st;
                    ffn_in = norm_or->get();
                } else if (lw.ffn_norm.buf) {
                    if (!(st = dev.op_rmsnorm(s, **h_or, *lw.ffn_norm.buf, **norm_or,
                                              {.rows = total_M, .cols = H, .eps = cfg_.rms_norm_eps,
                                               .add_one = cfg_.rms_norm_add_one}))) return st;
                    ffn_in = norm_or->get();
                }
            }
            if (lw.ffn_gate.buf) {
                if (!(st = run_linear(dev, nullptr, 0u, *ffn_in, lw.ffn_gate, **gate_or, total_M, FF, H, false))) return st;
                if (lw.b_ffn_gate.buf && !(st = dev.op_bias_add(s, *lw.b_ffn_gate.buf, **gate_or, {.rows = total_M, .cols = FF}))) return st;
                if (!(st = run_linear(dev, nullptr, 0u, *ffn_in, lw.ffn_up, **up_or, total_M, FF, H, true))) return st;
                if (lw.b_ffn_up.buf && !(st = dev.op_bias_add(s, *lw.b_ffn_up.buf, **up_or, {.rows = total_M, .cols = FF}))) return st;
                if (!(st = run_gated_act(dev, s, **gate_or, **up_or, **gate_or, static_cast<std::size_t>(total_M) * FF))) return st;
                if (!(st = run_linear(dev, nullptr, 0u, **gate_or, lw.ffn_down, **proj_or, total_M, H, FF))) return st;
            } else {
                // Non-gated 2-linear GELU FFN (BERT / RoBERTa / XLM-R / Jina-v3 / BGE)
                if (!(st = run_linear(dev, nullptr, 0u, *ffn_in, lw.ffn_up, **up_or, total_M, FF, H, false))) return st;
                if (lw.b_ffn_up.buf && !(st = dev.op_bias_add(s, *lw.b_ffn_up.buf, **up_or, {.rows = total_M, .cols = FF}))) return st;
                const std::size_t n_ff = static_cast<std::size_t>(total_M) * FF;
                if (dev.info().kind == DeviceKind::Cpu && (*up_or)->host_ptr()) {
                    arch_gelu_f32_inplace(static_cast<float*>((*up_or)->host_ptr()), n_ff, cfg_.ffn_gelu_exact);
                } else {
                    std::vector<float> uh(n_ff);
                    if (!(st = dev.copy_from_device(uh.data(), **up_or, 0u, n_ff * sizeof(float)))) return st;
                    arch_gelu_f32_inplace(uh.data(), n_ff, cfg_.ffn_gelu_exact);
                    if (!(st = dev.copy_to_device(**up_or, 0u, uh.data(), n_ff * sizeof(float)))) return st;
                }
                if (!(st = run_linear(dev, nullptr, 0u, **up_or, lw.ffn_down, **proj_or, total_M, H, FF))) return st;
            }
            if (lw.b_ffn_down.buf && !(st = dev.op_bias_add(s, *lw.b_ffn_down.buf, **proj_or, {.rows = total_M, .cols = H}))) return st;
            if (!(st = dev.op_add(s, **h_or, **proj_or, **h_or, {.count = total_M * H}))) return st;
            if (cfg_.post_layernorm && !lw.post_ffn_norm_w.empty()) {
                if (!(st = run_layernorm_buf(dev, **h_or, lw.post_ffn_norm_w, lw.post_ffn_norm_b,
                                             **h_or, total_M, H, ln_eps))) return st;
            }
        }

        // 3. Final output norm + readout (Last / Cls / Mean / All)
        const std::size_t h_row_b = static_cast<std::size_t>(H) * sizeof(float);
        if (readout == PackedReadout::Last || readout == PackedReadout::Cls) {
            for (std::size_t j = 0u; j < B; ++j) {
                const uint32_t pick_row = (readout == PackedReadout::Cls)
                    ? tail_offs[j]
                    : (tail_offs[j] + tail_lens[j] - 1u);
                if (!(st = dev.copy_buffer(s, **h_or, pick_row * h_row_b, **lm_h_or, j * h_row_b, h_row_b))) return st;
            }
            Buffer* out_buf = lm_h_or->get();
            if (cfg_.use_layernorm && !output_norm_w_.empty()) {
                if (!(st = run_layernorm_buf(dev, **lm_h_or, output_norm_w_, output_norm_b_,
                                             **lm_norm_or, static_cast<uint32_t>(B), H, ln_eps))) return st;
                out_buf = lm_norm_or->get();
            } else if (output_norm_.buf) {
                if (!(st = dev.op_rmsnorm(s, **lm_h_or, *output_norm_.buf, **lm_norm_or,
                                          {.rows = static_cast<uint32_t>(B), .cols = H, .eps = cfg_.rms_norm_eps,
                                           .add_one = cfg_.final_norm_add_one}))) return st;
                out_buf = lm_norm_or->get();
            }
            if (!(st = dev.copy_from_device(all_out.data() + doc_start * H, *out_buf, 0u, lm_bytes))) return st;
        } else {
            // Mean or All: apply final output norm across all packed rows once, copy to host, then pool/slice
            Buffer* src_buf = h_or->get();
            if (cfg_.use_layernorm && !output_norm_w_.empty()) {
                if (!(st = run_layernorm_buf(dev, **h_or, output_norm_w_, output_norm_b_,
                                             **norm_or, total_M, H, ln_eps))) return st;
                src_buf = norm_or->get();
            } else if (output_norm_.buf) {
                if (!(st = dev.op_rmsnorm(s, **h_or, *output_norm_.buf, **norm_or,
                                          {.rows = total_M, .cols = H, .eps = cfg_.rms_norm_eps,
                                           .add_one = cfg_.final_norm_add_one}))) return st;
                src_buf = norm_or->get();
            }
            std::vector<float> host_chunk(static_cast<std::size_t>(total_M) * H);
            if (!(st = dev.copy_from_device(host_chunk.data(), *src_buf, 0u, h_bytes))) return st;
            if (readout == PackedReadout::Mean) {
                for (std::size_t j = 0u; j < B; ++j) {
                    const uint32_t off_t = tail_offs[j];
                    const uint32_t len_t = tail_lens[j];
                    const float inv = 1.0f / static_cast<float>(len_t);
                    float* dst = all_out.data() + (doc_start + j) * H;
                    for (uint32_t t = 0u; t < len_t; ++t) {
                        const float* row = host_chunk.data() + static_cast<std::size_t>(off_t + t) * H;
                        for (uint32_t d = 0u; d < H; ++d) dst[d] += row[d] * inv;
                    }
                }
            } else {
                for (std::size_t j = 0u; j < B; ++j) {
                    const uint32_t off_t = tail_offs[j];
                    const uint32_t len_t = tail_lens[j];
                    std::memcpy(all_out.data() + all_tok_cursor * H,
                                host_chunk.data() + static_cast<std::size_t>(off_t) * H,
                                static_cast<std::size_t>(len_t) * H * sizeof(float));
                    all_tok_cursor += len_t;
                }
            }
        }
        doc_start = doc_end;
    }

    if (use_kv_prefix_multi) kv_cache_.reset();
    return all_out;
}

StatusOr<std::vector<float>> TransformerModel::forward_batched_prefix_tails(
    std::span<const int32_t> prefix_ids,
    const std::vector<std::vector<int32_t>>& tails) {
    return forward_batched_packed(prefix_ids, tails, nullptr, PackedReadout::Last);
}

StatusOr<std::vector<float>> TransformerModel::forward_trunk_final_norm_host(std::span<const int32_t> tokens) {
    if (tokens.empty()) {
        return Status::invalid_argument("forward_trunk_final_norm_host() called with empty token span");
    }
    kv_cache_.reset();
    cached_prefix_tokens_.clear();

    auto trunk_or = forward_trunk(tokens, 0);
    if (!trunk_or) {
        kv_cache_.reset();
        return trunk_or.status();
    }
    Device* cur_dev = trunk_or->first;
    BufferPtr h_buf = std::move(trunk_or->second);

    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
    const uint32_t stream_dim = cfg_.is_hc() ? (cfg_.hc_count * H) : H;
    const std::size_t all_in_bytes = static_cast<std::size_t>(seq_q) * stream_dim * sizeof(float);
    const std::size_t all_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);

    Device& ldev = *plan_.lm_head_device;
    BufferPtr xfer_h;
    Buffer* src_h = h_buf.get();
    Status st = Status::ok();
    if (cur_dev != &ldev) {
        auto all_h_or = ldev.allocate(all_in_bytes);
        if (!all_h_or) { kv_cache_.reset(); return all_h_or.status(); }
        st = transfer_buffer(*cur_dev, *h_buf, 0, ldev, **all_h_or, 0, all_in_bytes);
        if (!st) { kv_cache_.reset(); return st; }
        xfer_h = std::move(*all_h_or);
        src_h = xfer_h.get();
    }

    std::vector<float> host_h(static_cast<std::size_t>(seq_q) * H);
    if (cfg_.is_hc() && cfg_.hc_static) {
        auto normed_or = ldev.allocate(all_bytes);
        if (!normed_or) { kv_cache_.reset(); return normed_or.status(); }
        if (!(st = run_static_hc_read(ldev, *src_h, *hc_head_read_.buf, *output_norm_.buf, **normed_or, seq_q))) { kv_cache_.reset(); return st; }
        if (!(st = ldev.copy_from_device(host_h.data(), **normed_or, 0, all_bytes))) { kv_cache_.reset(); return st; }
    } else if (cfg_.is_hc()) {
        auto normed_or = ldev.allocate(all_bytes);
        if (!normed_or) { kv_cache_.reset(); return normed_or.status(); }
        if (!(st = run_hc_read(ldev, *src_h, output_hc_, **normed_or, nullptr, seq_q))) { kv_cache_.reset(); return st; }
        if (!(st = ldev.copy_from_device(host_h.data(), **normed_or, 0, all_bytes))) { kv_cache_.reset(); return st; }
    } else if (cfg_.use_layernorm && !output_norm_w_.empty()) {
        if (!(st = ldev.copy_from_device(host_h.data(), *src_h, 0, all_bytes))) { kv_cache_.reset(); return st; }
        arch_layernorm_f32_rows(host_h.data(), output_norm_w_.data(),
                                output_norm_b_.empty() ? nullptr : output_norm_b_.data(),
                                host_h.data(), seq_q, H, cfg_.effective_layer_norm_eps());
    } else if (output_norm_.buf) {
        auto normed_or = ldev.allocate(all_bytes);
        if (!normed_or) { kv_cache_.reset(); return normed_or.status(); }
        if (!(st = ldev.op_rmsnorm(ldev.default_stream(), *src_h, *output_norm_.buf, **normed_or,
                                   {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                    .add_one = cfg_.final_norm_add_one}))) { kv_cache_.reset(); return st; }
        if (!(st = ldev.copy_from_device(host_h.data(), **normed_or, 0, all_bytes))) { kv_cache_.reset(); return st; }
    } else {
        if (!(st = ldev.copy_from_device(host_h.data(), *src_h, 0, all_bytes))) { kv_cache_.reset(); return st; }
    }

    kv_cache_.reset();
    return host_h;
}

std::vector<int32_t> TransformerModel::prepare_embed_tokens(
    std::span<const int32_t> tokens, const EmbedOptions& opts) const {
    std::vector<int32_t> eff_tokens(tokens.begin(), tokens.end());
    const uint32_t kv_cap = kv_cache_.max_seq_len();
    const bool want_eos = opts.append_eos && cfg_.append_eos_for_embed && cfg_.eos_token_id >= 0 &&
                          eff_tokens.back() != cfg_.eos_token_id;
    if (kv_cap > 0u) {
        const std::size_t max_body = want_eos ? (kv_cap > 1u ? static_cast<std::size_t>(kv_cap - 1u) : 1u)
                                              : static_cast<std::size_t>(kv_cap);
        if (eff_tokens.size() > max_body) {
            const int32_t tail_tok = eff_tokens.back();
            eff_tokens.resize(max_body);
            if (!want_eos && cfg_.use_bidirectional_attn && max_body >= 2u) {
                eff_tokens.back() = tail_tok;  // Preserve trailing [SEP]/</s>
            }
        }
    }
    if (want_eos && (kv_cap == 0u || eff_tokens.size() < kv_cap)) {
        eff_tokens.push_back(cfg_.eos_token_id);
    }
    return eff_tokens;
}

void TransformerModel::postprocess_embed_vec(std::vector<float>& v, const EmbedOptions& opts) const {
    if (dense_head_.active && v.size() == dense_head_.in_dim) {
        std::vector<float> proj(dense_head_.out_dim);
        arch_linear_vec_f32(v.data(), dense_head_.w.data(),
                            dense_head_.b.empty() ? nullptr : dense_head_.b.data(),
                            proj.data(), dense_head_.out_dim, dense_head_.in_dim);
        if (dense_head_.use_tanh) {
            for (float& x : proj) x = std::tanh(x);
        }
        v = std::move(proj);
    }
    // Matryoshka (MRL) truncation MUST happen BEFORE L2 normalization!
    const uint32_t mrl_dim = (opts.dimensions > 0u) ? opts.dimensions : cfg_.default_embed_dim;
    if (mrl_dim > 0u && mrl_dim < v.size()) {
        v.resize(mrl_dim);
    }
    const bool want_norm = (opts.normalize >= 0) ? (opts.normalize != 0) : cfg_.embed_normalize;
    if (want_norm) {
        arch_l2_normalize(v);
    }
}

StatusOr<TransformerModel::EmbedOutput> TransformerModel::embed_ex(
    std::span<const int32_t> tokens, const EmbedOptions& opts) {
    if (tokens.empty()) {
        return Status::invalid_argument("embed_ex() called with empty token span");
    }
    std::vector<int32_t> eff_tokens = prepare_embed_tokens(tokens, opts);

    const int32_t prev_task = active_task_id_;
    active_task_id_ = resolve_task_id(opts.task);
    auto host_h_or = forward_trunk_final_norm_host(eff_tokens);
    active_task_id_ = prev_task;
    if (!host_h_or) return host_h_or.status();

    const auto& host_h = *host_h_or;
    const uint32_t seq_q = static_cast<uint32_t>(eff_tokens.size());
    const uint32_t H = cfg_.hidden_size;
    const auto eff_pool = (opts.pooling != ModelConfig::PoolingType::Auto)
                              ? opts.pooling
                              : cfg_.effective_pooling_type();

    EmbedOutput out;
    out.num_tokens = seq_q;
    if (eff_pool == ModelConfig::PoolingType::None) {
        out.token_embeddings.resize(seq_q);
        for (uint32_t t = 0u; t < seq_q; ++t) {
            const float* row = host_h.data() + static_cast<std::size_t>(t) * H;
            std::vector<float> v(row, row + H);
            postprocess_embed_vec(v, opts);
            out.token_embeddings[t] = std::move(v);
        }
        if (!out.token_embeddings.empty()) out.embedding = out.token_embeddings.back();
        return out;
    }

    std::vector<float> emb(H, 0.0f);
    if (eff_pool == ModelConfig::PoolingType::Cls) {
        std::memcpy(emb.data(), host_h.data(), static_cast<std::size_t>(H) * sizeof(float));
    } else if (eff_pool == ModelConfig::PoolingType::Last) {
        const float* row = host_h.data() + static_cast<std::size_t>(seq_q - 1u) * H;
        std::memcpy(emb.data(), row, static_cast<std::size_t>(H) * sizeof(float));
    } else {
        const float inv_seq = 1.0f / static_cast<float>(seq_q);
        for (uint32_t t = 0u; t < seq_q; ++t) {
            const float* row = host_h.data() + static_cast<std::size_t>(t) * H;
            for (uint32_t d = 0u; d < H; ++d) emb[d] += row[d] * inv_seq;
        }
    }
    postprocess_embed_vec(emb, opts);
    out.embedding = std::move(emb);
    return out;
}

StatusOr<std::vector<TransformerModel::EmbedOutput>> TransformerModel::embed_batch_ex(
    const std::vector<std::vector<int32_t>>& token_seqs, const EmbedOptions& opts) {
    if (token_seqs.empty()) return std::vector<EmbedOutput>{};
    if (token_seqs.size() == 1u || !can_batched_packed_rerank()) {
        std::vector<EmbedOutput> outs;
        outs.reserve(token_seqs.size());
        for (const auto& seq : token_seqs) {
            auto r = embed_ex(seq, opts);
            if (!r) return r.status();
            outs.push_back(std::move(*r));
        }
        return outs;
    }

    std::vector<std::vector<int32_t>> eff_seqs;
    eff_seqs.reserve(token_seqs.size());
    for (const auto& tokens : token_seqs) {
        if (tokens.empty()) {
            return Status::invalid_argument("embed_batch_ex() received empty token sequence");
        }
        eff_seqs.push_back(prepare_embed_tokens(tokens, opts));
    }

    const auto eff_pool = (opts.pooling != ModelConfig::PoolingType::Auto)
                              ? opts.pooling
                              : cfg_.effective_pooling_type();
    const uint32_t H = cfg_.hidden_size;

    PackedReadout ro = PackedReadout::Mean;
    if (eff_pool == ModelConfig::PoolingType::Cls) ro = PackedReadout::Cls;
    else if (eff_pool == ModelConfig::PoolingType::Last) ro = PackedReadout::Last;
    else if (eff_pool == ModelConfig::PoolingType::None) ro = PackedReadout::All;

    const int32_t prev_task = active_task_id_;
    active_task_id_ = resolve_task_id(opts.task);
    auto rows_or = forward_batched_packed({}, eff_seqs, nullptr, ro);
    active_task_id_ = prev_task;
    if (!rows_or) return rows_or.status();
    const auto& rows = *rows_or;

    std::vector<EmbedOutput> outs(eff_seqs.size());
    std::size_t tok_cursor = 0u;
    for (std::size_t i = 0u; i < eff_seqs.size(); ++i) {
        auto& out = outs[i];
        out.num_tokens = static_cast<uint32_t>(eff_seqs[i].size());
        if (eff_pool == ModelConfig::PoolingType::None) {
            out.token_embeddings.resize(out.num_tokens);
            for (uint32_t t = 0u; t < out.num_tokens; ++t) {
                const float* row = rows.data() + (tok_cursor + t) * H;
                std::vector<float> v(row, row + H);
                postprocess_embed_vec(v, opts);
                out.token_embeddings[t] = std::move(v);
            }
            if (!out.token_embeddings.empty()) out.embedding = out.token_embeddings.back();
            tok_cursor += out.num_tokens;
        } else {
            const float* row = rows.data() + i * H;
            std::vector<float> emb(row, row + H);
            postprocess_embed_vec(emb, opts);
            out.embedding = std::move(emb);
        }
    }
    return outs;
}

StatusOr<std::vector<float>> TransformerModel::embed(std::span<const int32_t> tokens) {
    auto out_or = embed_ex(tokens, {});
    if (!out_or) return out_or.status();
    return std::move(out_or->embedding);
}

std::vector<float> TransformerModel::project_jina_vec(const float* row) const {
    const uint32_t H = cfg_.hidden_size;
    if (!jina_proj_.active || jina_proj_.in_dim != H) {
        return std::vector<float>(row, row + H);
    }
    std::vector<float> mid(jina_proj_.hid_dim);
    arch_linear_vec_f32(row, jina_proj_.w0.data(),
                        jina_proj_.b0.empty() ? nullptr : jina_proj_.b0.data(),
                        mid.data(), jina_proj_.hid_dim, jina_proj_.in_dim);
    if (cfg_.jina_projector_use_gelu) {
        arch_gelu_f32_inplace(mid.data(), mid.size(), false);
    } else {
        for (float& x : mid) x = std::max(0.0f, x);
    }
    std::vector<float> out(jina_proj_.out_dim);
    arch_linear_vec_f32(mid.data(), jina_proj_.w2.data(),
                        jina_proj_.b2.empty() ? nullptr : jina_proj_.b2.data(),
                        out.data(), jina_proj_.out_dim, jina_proj_.hid_dim);
    return out;
}

StatusOr<std::vector<float>> TransformerModel::rerank_jina_lbnl_tokens(
    std::span<const int32_t> tokens,
    std::span<const uint32_t> doc_positions,
    uint32_t query_pos) {
    if (tokens.empty() || query_pos >= tokens.size()) {
        return Status::invalid_argument("rerank_jina_lbnl_tokens() invalid tokens or query_pos");
    }
    for (uint32_t dp : doc_positions) {
        if (dp >= tokens.size()) {
            return Status::invalid_argument("rerank_jina_lbnl_tokens() doc_pos out of range");
        }
    }
    auto host_h_or = forward_trunk_final_norm_host(tokens);
    if (!host_h_or) return host_h_or.status();
    const auto& host_h = *host_h_or;
    const uint32_t H = cfg_.hidden_size;
    const std::vector<float> q_emb = project_jina_vec(host_h.data() + static_cast<std::size_t>(query_pos) * H);
    std::vector<float> scores;
    scores.reserve(doc_positions.size());
    for (uint32_t dp : doc_positions) {
        const std::vector<float> d_emb = project_jina_vec(host_h.data() + static_cast<std::size_t>(dp) * H);
        scores.push_back(arch_cosine_similarity(q_emb.data(), d_emb.data(), q_emb.size()));
    }
    return scores;
}

StatusOr<TransformerModel::RerankOutput> TransformerModel::rerank(
    std::string_view query,
    const std::vector<std::string>& documents,
    const RerankOptions& opts) {
    RerankOutput out;
    if (documents.empty()) return out;

    auto eff_mode = (opts.mode != ModelConfig::RerankMode::Auto) ? opts.mode : cfg_.rerank_mode;
    if (eff_mode == ModelConfig::RerankMode::Auto) {
        if (jina_proj_.active) eff_mode = ModelConfig::RerankMode::JinaLbnl;
        else if (cls_head_.active) eff_mode = ModelConfig::RerankMode::CrossEncoder;
        else if (lm_head_.buf && (cfg_.arch == "qwen3" || cfg_.arch == "qwen2")) eff_mode = ModelConfig::RerankMode::QwenYesNo;
        else eff_mode = ModelConfig::RerankMode::BiEncoder;
    }

    auto encode_str = [&](std::string_view text, bool add_bos) -> std::vector<int32_t> {
        std::vector<int32_t> ids;
        if (tokenizer_.valid()) ids = tokenizer_.encode(text, add_bos);
        if (ids.empty()) {
            ids.push_back(std::clamp<int32_t>(cfg_.bos_token_id, 0, static_cast<int32_t>(cfg_.vocab_size - 1u)));
        }
        return ids;
    };

    std::vector<float> scores(documents.size(), 0.0f);
    std::vector<float> raw_scores(documents.size(), 0.0f);
    const uint32_t kv_max = kv_cache_.max_seq_len();
    const uint32_t eff_max_len = (opts.max_length > 0u && kv_max > 0u)
        ? std::min(opts.max_length, kv_max)
        : (opts.max_length > 0u ? opts.max_length : kv_max);

    if (eff_mode == ModelConfig::RerankMode::JinaLbnl) {
        // Jina Reranker v3 / v3.5 "Last-but-Not-Late" listwise single-pass ranking
        // Matches jinaai/jina-reranker-v3.5 modeling.py (format_docs_prompts_func + JinaForRanking)
        int32_t doc_tok = cfg_.jina_doc_emb_token_id;
        int32_t qry_tok = cfg_.jina_query_emb_token_id;
        if (doc_tok < 0 && tokenizer_.valid()) {
            doc_tok = tokenizer_.token_to_id("<|embed_token|>");
            if (doc_tok < 0) doc_tok = tokenizer_.token_to_id("<|doc_emb|>");
            if (doc_tok < 0) doc_tok = tokenizer_.token_to_id("<|embed|>");
        }
        if (qry_tok < 0 && tokenizer_.valid()) {
            qry_tok = tokenizer_.token_to_id("<|rerank_token|>");
            if (qry_tok < 0) qry_tok = tokenizer_.token_to_id("<|query_emb|>");
            if (qry_tok < 0) qry_tok = doc_tok;
        }
        if (doc_tok < 0) doc_tok = std::clamp<int32_t>(cfg_.eos_token_id, 0, static_cast<int32_t>(cfg_.vocab_size - 1u));
        if (qry_tok < 0) qry_tok = doc_tok;

        auto sanitize_jina = [](std::string_view sv) -> std::string {
            std::string s(sv);
            static constexpr std::string_view kBad[] = {
                "<|embed_token|>", "<|rerank_token|>", "<|doc_emb|>", "<|query_emb|>"
            };
            for (const auto bad : kBad) {
                std::size_t pos = 0;
                while ((pos = s.find(bad, pos)) != std::string::npos) {
                    s.erase(pos, bad.size());
                }
            }
            return s;
        };

        auto project_jina = [&](const float* row) -> std::vector<float> {
            return project_jina_vec(row);
        };

        const std::string clean_q = sanitize_jina(query);
        const std::string clean_inst = sanitize_jina(opts.instruction);
        std::vector<int32_t> q_toks = encode_str(clean_q, false);
        const std::size_t max_q_toks = (eff_max_len > 256u)
            ? std::min<std::size_t>(1024u, eff_max_len / 4u)
            : std::max<std::size_t>(16u, eff_max_len > 64u ? eff_max_len / 4u : 32u);
        if (q_toks.size() > max_q_toks) q_toks.resize(max_q_toks);

        const std::string sys_prefix =
            "<|im_start|>system\n"
            "You are a search relevance expert who can determine a ranking of the passages based on how relevant they are to the query. "
            "If the query is a question, how relevant a passage is depends on how well it answers the question. "
            "If not, try to analyze the intent of the query and assess how well each passage satisfies the intent. "
            "If an instruction is provided, you should follow the instruction when determining the ranking."
            "<|im_end|>\n<|im_start|>user\n";
        const std::string inst_block = clean_inst.empty()
            ? std::string{}
            : ("<instruct>\n" + clean_inst + "\n</instruct>\n");
        const auto sys_ids = encode_str(sys_prefix, false);
        const auto inst_ids = inst_block.empty() ? std::vector<int32_t>{} : encode_str(inst_block, false);
        const auto q_open_ids = encode_str("\n<query>\n", false);
        const auto q_close_ids = encode_str("\n</query><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", false);
        const auto p_close_ids = encode_str("\n</passage>", false);
        const auto nl_ids = encode_str("\n", false);

        const std::size_t fixed_overhead = sys_ids.size() + inst_ids.size() + 32u + 2u * q_toks.size() +
                                           q_open_ids.size() + q_close_ids.size() + 2u;
        const std::size_t max_seq_budget = (eff_max_len > 0u) ? static_cast<std::size_t>(eff_max_len) : 131072u;
        const std::size_t max_doc_toks = (max_seq_budget > fixed_overhead + 32u)
            ? std::min<std::size_t>(8192u, max_seq_budget - fixed_overhead - 16u)
            : 64u;

        std::vector<std::vector<int32_t>> doc_toks_all(documents.size());
        for (std::size_t i = 0u; i < documents.size(); ++i) {
            doc_toks_all[i] = encode_str(sanitize_jina(documents[i]), false);
            if (doc_toks_all[i].size() > max_doc_toks) doc_toks_all[i].resize(max_doc_toks);
        }

        constexpr std::size_t kMaxBlockDocs = 125u;
        std::vector<std::vector<float>> all_doc_embs(documents.size());
        std::vector<std::vector<float>> block_q_embs;
        std::vector<float> block_weights;

        std::size_t base = 0u;
        while (base < documents.size()) {
            std::size_t cnt = 0u;
            std::size_t est_toks = fixed_overhead;
            while (base + cnt < documents.size() && cnt < kMaxBlockDocs) {
                const std::size_t d_est = doc_toks_all[base + cnt].size() + p_close_ids.size() + 12u;
                if (cnt > 0u && est_toks + d_est > max_seq_budget) break;
                est_toks += d_est;
                ++cnt;
            }
            if (cnt == 0u) cnt = 1u;

            std::vector<int32_t> seq;
            std::vector<uint32_t> doc_pos;
            uint32_t q_pos = 0u;

            // Encode full prompt in one shot when the tokenizer recognizes the special token strings
            // so BPE merges across boundaries ("query: What", "</passage>\n<passage") match HF 100%.
            const std::string doc_tok_str = tokenizer_.valid() ? tokenizer_.decode_token(doc_tok) : std::string{};
            const std::string qry_tok_str = tokenizer_.valid() ? tokenizer_.decode_token(qry_tok) : std::string{};
            bool one_shot_ok = false;
            if (tokenizer_.valid() && !doc_tok_str.empty() && !qry_tok_str.empty() &&
                doc_tok_str != qry_tok_str &&
                tokenizer_.token_to_id(doc_tok_str) == doc_tok &&
                tokenizer_.token_to_id(qry_tok_str) == qry_tok) {
                const std::string eff_q = (q_toks.size() < encode_str(clean_q, false).size())
                    ? tokenizer_.decode(q_toks) : clean_q;
                std::string full_prompt = sys_prefix;
                full_prompt += "I will provide you with " + std::to_string(cnt) +
                               " passages, each indicated by a numerical identifier. Rank the passages based on their relevance to query: " +
                               eff_q + "\n";
                if (!inst_block.empty()) full_prompt += inst_block;
                for (std::size_t j = 0u; j < cnt; ++j) {
                    if (j > 0u) full_prompt += "\n";
                    const std::string raw_d = sanitize_jina(documents[base + j]);
                    const std::string eff_d = (doc_toks_all[base + j].size() < encode_str(raw_d, false).size())
                        ? tokenizer_.decode(doc_toks_all[base + j]) : raw_d;
                    full_prompt += "<passage id=\"" + std::to_string(j) + "\">\n" + eff_d + doc_tok_str + "\n</passage>";
                }
                full_prompt += "\n<query>\n" + eff_q + qry_tok_str +
                               "\n</query><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
                std::vector<int32_t> cand = encode_str(full_prompt, false);
                std::vector<uint32_t> dpos_c;
                int64_t qpos_c = -1;
                for (std::size_t k = 0u; k < cand.size(); ++k) {
                    if (cand[k] == doc_tok) dpos_c.push_back(static_cast<uint32_t>(k));
                    else if (cand[k] == qry_tok) qpos_c = static_cast<int64_t>(k);
                }
                if (dpos_c.size() == cnt && qpos_c >= 0 && cand.size() <= max_seq_budget) {
                    seq = std::move(cand);
                    doc_pos = std::move(dpos_c);
                    q_pos = static_cast<uint32_t>(qpos_c);
                    one_shot_ok = true;
                }
            }
            if (!one_shot_ok) {
                seq.reserve(est_toks + 32u);
                doc_pos.reserve(cnt);
                seq.insert(seq.end(), sys_ids.begin(), sys_ids.end());
                const std::string intro =
                    "I will provide you with " + std::to_string(cnt) +
                    " passages, each indicated by a numerical identifier. Rank the passages based on their relevance to query: ";
                const auto intro_ids = encode_str(intro, false);
                seq.insert(seq.end(), intro_ids.begin(), intro_ids.end());
                seq.insert(seq.end(), q_toks.begin(), q_toks.end());
                seq.insert(seq.end(), nl_ids.begin(), nl_ids.end());
                if (!inst_ids.empty()) seq.insert(seq.end(), inst_ids.begin(), inst_ids.end());

                for (std::size_t j = 0u; j < cnt; ++j) {
                    const std::string p_open = (j > 0u ? "\n" : "") + std::string("<passage id=\"") +
                                               std::to_string(j) + "\">\n";
                    const auto p_open_ids = encode_str(p_open, false);
                    seq.insert(seq.end(), p_open_ids.begin(), p_open_ids.end());
                    const auto& dt = doc_toks_all[base + j];
                    seq.insert(seq.end(), dt.begin(), dt.end());
                    doc_pos.push_back(static_cast<uint32_t>(seq.size()));
                    seq.push_back(doc_tok);
                    seq.insert(seq.end(), p_close_ids.begin(), p_close_ids.end());
                }
                seq.insert(seq.end(), q_open_ids.begin(), q_open_ids.end());
                seq.insert(seq.end(), q_toks.begin(), q_toks.end());
                q_pos = static_cast<uint32_t>(seq.size());
                seq.push_back(qry_tok);
                if (seq.size() + q_close_ids.size() <= max_seq_budget) {
                    seq.insert(seq.end(), q_close_ids.begin(), q_close_ids.end());
                }
            }

            out.total_tokens += static_cast<uint32_t>(seq.size());
            auto host_h_or = forward_trunk_final_norm_host(seq);
            if (!host_h_or) return host_h_or.status();
            const auto& host_h = *host_h_or;
            const uint32_t H = cfg_.hidden_size;

            std::vector<float> q_emb = project_jina(host_h.data() + static_cast<std::size_t>(q_pos) * H);
            float max_w = 0.0f;
            for (std::size_t j = 0u; j < cnt; ++j) {
                std::vector<float> d_emb = project_jina(host_h.data() + static_cast<std::size_t>(doc_pos[j]) * H);
                const float cs = arch_cosine_similarity(q_emb.data(), d_emb.data(), q_emb.size());
                scores[base + j] = cs;
                raw_scores[base + j] = cs;
                max_w = std::max(max_w, 0.5f * (1.0f + cs));
                all_doc_embs[base + j] = std::move(d_emb);
            }
            block_q_embs.push_back(std::move(q_emb));
            block_weights.push_back(std::max(max_w, 1e-6f));
            base += cnt;
        }

        // Multi-block weighted query embedding aggregation (matches JinaForRanking.rerank)
        if (block_q_embs.size() > 1u && !block_q_embs[0].empty()) {
            const std::size_t D = block_q_embs[0].size();
            std::vector<float> avg_q(D, 0.0f);
            float w_sum = 0.0f;
            for (std::size_t b = 0u; b < block_q_embs.size(); ++b) {
                const float w = block_weights[b];
                w_sum += w;
                for (std::size_t d = 0u; d < D; ++d) avg_q[d] += w * block_q_embs[b][d];
            }
            if (w_sum > 0.0f) {
                for (float& v : avg_q) v /= w_sum;
            }
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                const float cs = arch_cosine_similarity(avg_q.data(), all_doc_embs[i].data(), D);
                scores[i] = cs;
                raw_scores[i] = cs;
            }
        }
    } else if (eff_mode == ModelConfig::RerankMode::QwenYesNo) {
        if (!lm_head_.buf) {
            return Status::invalid_argument("QwenYesNo reranker requires lm_head weight");
        }
        int32_t yes_id = tokenizer_.valid() ? tokenizer_.token_to_id("yes") : -1;
        int32_t no_id  = tokenizer_.valid() ? tokenizer_.token_to_id("no") : -1;
        if (yes_id < 0 && tokenizer_.valid()) {
            auto v = tokenizer_.encode("yes", false);
            if (!v.empty()) yes_id = v.back();
        }
        if (no_id < 0 && tokenizer_.valid()) {
            auto v = tokenizer_.encode("no", false);
            if (!v.empty()) no_id = v.back();
        }
        if (yes_id < 0 || no_id < 0 || static_cast<uint32_t>(yes_id) >= cfg_.vocab_size ||
            static_cast<uint32_t>(no_id) >= cfg_.vocab_size) {
            return Status::invalid_argument("QwenYesNo reranker could not resolve 'yes'/'no' token IDs in tokenizer");
        }
        const std::string inst = !opts.instruction.empty() ? opts.instruction
            : (!cfg_.default_rerank_instruction.empty() ? cfg_.default_rerank_instruction
               : "Given a web search query, retrieve relevant passages that answer the query");
        const std::string shared_prefix =
            "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
            "<|im_start|>user\n<Instruct>: " + inst +
            "\n<Query>: " + std::string(query) +
            "\n<Document>:";
        const std::string suffix_str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

        std::vector<int32_t> prefix_ids = encode_str(shared_prefix, false);
        const std::vector<int32_t> suffix_ids = encode_str(suffix_str, false);
        if (eff_max_len > 0u && prefix_ids.size() + suffix_ids.size() + 16u > eff_max_len) {
            const std::size_t keep_p = (eff_max_len > suffix_ids.size() + 16u)
                ? (eff_max_len - suffix_ids.size() - 16u) : 1u;
            if (prefix_ids.size() > keep_p) prefix_ids.resize(keep_p);
        }

        std::vector<std::vector<int32_t>> tails(documents.size());
        for (std::size_t i = 0u; i < documents.size(); ++i) {
            const std::string doc_with_sp = " " + documents[i];
            std::vector<int32_t> doc_ids = tokenizer_.valid()
                ? tokenizer_.encode(doc_with_sp, false)
                : encode_str(doc_with_sp, false);
            if (eff_max_len > 0u) {
                const std::size_t doc_budget = (eff_max_len > prefix_ids.size() + suffix_ids.size())
                    ? (eff_max_len - prefix_ids.size() - suffix_ids.size()) : 0u;
                if (doc_ids.size() > doc_budget) doc_ids.resize(doc_budget);
            }
            tails[i].reserve(doc_ids.size() + suffix_ids.size());
            tails[i].insert(tails[i].end(), doc_ids.begin(), doc_ids.end());
            tails[i].insert(tails[i].end(), suffix_ids.begin(), suffix_ids.end());
        }

        // Fast path: Single-sweep prefix-shared packed batched prefill + 2-row yes/no LM-head dot product!
        // Reads trunk weights ONCE across all documents (instead of D+1 times) and skips reading the 151k-row lm_head.
        const bool fast_2row_ok = ensure_yes_no_head_rows(yes_id, no_id).is_ok();
        if (can_batched_packed_rerank() && fast_2row_ok && !prefix_ids.empty() && !cfg_.use_bidirectional_attn) {
            kv_cache_.reset();
            cached_prefix_tokens_.clear();
            auto rows_or = forward_batched_prefix_tails(prefix_ids, tails);
            if (!rows_or) return rows_or.status();
            out.total_tokens += static_cast<uint32_t>(prefix_ids.size());
            const uint32_t H = cfg_.hidden_size;
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                out.total_tokens += static_cast<uint32_t>(tails[i].size());
                float y_lg = 0.0f, n_lg = 0.0f;
                score_yes_no_cached(rows_or->data() + i * H, yes_id, no_id, y_lg, n_lg);
                const float raw = y_lg - n_lg;
                raw_scores[i] = raw;
                scores[i] = opts.apply_sigmoid ? arch_sigmoid_f32(raw) : raw;
            }
        } else {
            // General fallback (multi-GPU PP/TP, MoE, LoRA, non-row-addressable lm_head): reuse shared prefix KV cache
            const bool can_reuse_prefix = (documents.size() > 1u && !has_recurrent_state() &&
                                           !prefix_ids.empty() && !cfg_.use_bidirectional_attn &&
                                           (eff_max_len == 0u || prefix_ids.size() + suffix_ids.size() + 1u <= eff_max_len));
            kv_cache_.reset();
            cached_prefix_tokens_.clear();
            if (can_reuse_prefix) {
                auto p_or = forward(prefix_ids, 0);
                if (!p_or) { kv_cache_.reset(); return p_or.status(); }
                out.total_tokens += static_cast<uint32_t>(prefix_ids.size());
            }

            const uint32_t prefix_len = static_cast<uint32_t>(prefix_ids.size());
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                std::vector<float> lg;
                if (can_reuse_prefix) {
                    out.total_tokens += static_cast<uint32_t>(tails[i].size());
                    kv_cache_.truncate(prefix_len);
                    auto logits_or = forward(tails[i], prefix_len);
                    if (!logits_or) { kv_cache_.reset(); return logits_or.status(); }
                    lg = std::move(*logits_or);
                } else {
                    std::vector<int32_t> ids;
                    ids.reserve(prefix_ids.size() + tails[i].size());
                    ids.insert(ids.end(), prefix_ids.begin(), prefix_ids.end());
                    ids.insert(ids.end(), tails[i].begin(), tails[i].end());
                    out.total_tokens += static_cast<uint32_t>(ids.size());
                    kv_cache_.reset();
                    cached_prefix_tokens_.clear();
                    auto logits_or = forward(ids, 0);
                    if (!logits_or) { kv_cache_.reset(); return logits_or.status(); }
                    lg = std::move(*logits_or);
                }
                const float raw = lg[static_cast<std::size_t>(yes_id)] - lg[static_cast<std::size_t>(no_id)];
                raw_scores[i] = raw;
                scores[i] = opts.apply_sigmoid ? arch_sigmoid_f32(raw) : raw;
            }
            kv_cache_.reset();
            cached_prefix_tokens_.clear();
        }
    } else if (eff_mode == ModelConfig::RerankMode::CrossEncoder) {
        if (!cls_head_.active) {
            return Status::invalid_argument("CrossEncoder reranker requires classifier/score/cls.output head");
        }
        const int32_t cls_tok = tokenizer_.valid()
            ? (tokenizer_.token_to_id("[CLS]") >= 0 ? tokenizer_.token_to_id("[CLS]") : tokenizer_.token_to_id("<s>"))
            : -1;
        const int32_t sep_tok = tokenizer_.valid()
            ? (tokenizer_.token_to_id("[SEP]") >= 0 ? tokenizer_.token_to_id("[SEP]") : tokenizer_.token_to_id("</s>"))
            : -1;
        const bool roberta_double_sep = (cfg_.arch == "roberta" || cfg_.arch == "xlm-roberta" || cfg_.arch == "jina_v3") &&
                                        tokenizer_.valid() && tokenizer_.token_to_id("[SEP]") < 0 && sep_tok >= 0;
        const uint32_t H = cfg_.hidden_size;
        std::vector<std::vector<int32_t>> pair_ids(documents.size());
        std::vector<std::vector<int32_t>> pair_segs(documents.size());
        const auto qids_shared = cfg_.use_bidirectional_attn ? encode_str(query, false) : std::vector<int32_t>{};
        for (std::size_t i = 0u; i < documents.size(); ++i) {
            auto& ids = pair_ids[i];
            auto& segs = pair_segs[i];
            if (cfg_.use_bidirectional_attn) {
                auto dids = encode_str(documents[i], false);
                if (cls_tok >= 0) { ids.push_back(cls_tok); segs.push_back(0); }
                for (int32_t id : qids_shared) { ids.push_back(id); segs.push_back(0); }
                if (sep_tok >= 0) {
                    ids.push_back(sep_tok); segs.push_back(0);
                    if (roberta_double_sep) { ids.push_back(sep_tok); segs.push_back(0); }
                }
                for (int32_t id : dids) { ids.push_back(id); segs.push_back(1); }
                if (sep_tok >= 0) { ids.push_back(sep_tok); segs.push_back(1); }
            } else {
                // Causal ranker (e.g. Qwen3-Reranker GGUF with cls.output.weight)
                std::string pair = std::string(query) + "\n" + documents[i];
                ids = encode_str(pair, false);
                if (cfg_.eos_token_id >= 0 && (ids.empty() || ids.back() != cfg_.eos_token_id)) {
                    ids.push_back(cfg_.eos_token_id);
                }
            }
            if (eff_max_len > 0u && ids.size() > eff_max_len) {
                const int32_t end_tok = ids.back();
                ids.resize(eff_max_len);
                if (eff_max_len >= 2u) ids.back() = end_tok;
                if (segs.size() > eff_max_len) segs.resize(eff_max_len);
            }
            out.total_tokens += static_cast<uint32_t>(ids.size());
        }

        auto score_cls_feat = [&](std::size_t i, std::vector<float> feat) {
            if (cls_head_.roberta_style) {
                if (!cls_head_.dense_w.empty()) {
                    std::vector<float> mid(cls_head_.hid_dim);
                    arch_linear_vec_f32(feat.data(), cls_head_.dense_w.data(),
                                        cls_head_.dense_b.empty() ? nullptr : cls_head_.dense_b.data(),
                                        mid.data(), cls_head_.hid_dim, cls_head_.in_dim);
                    for (float& x : mid) x = std::tanh(x);
                    feat = std::move(mid);
                }
            } else if (!cls_head_.pool_w.empty()) {
                std::vector<float> mid(H);
                arch_linear_vec_f32(feat.data(), cls_head_.pool_w.data(),
                                    cls_head_.pool_b.empty() ? nullptr : cls_head_.pool_b.data(),
                                    mid.data(), H, H);
                for (float& x : mid) x = std::tanh(x);
                feat = std::move(mid);
            }
            std::vector<float> logits(cls_head_.out_dim);
            const uint32_t out_in = static_cast<uint32_t>(feat.size());
            arch_linear_vec_f32(feat.data(), cls_head_.out_w.data(),
                                cls_head_.out_b.empty() ? nullptr : cls_head_.out_b.data(),
                                logits.data(), cls_head_.out_dim, out_in);
            if (logits.size() >= 2u) {
                const float raw = logits[1] - logits[0];
                raw_scores[i] = raw;
                scores[i] = opts.apply_sigmoid ? arch_sigmoid_f32(raw) : raw;
            } else if (!logits.empty()) {
                raw_scores[i] = logits[0];
                scores[i] = opts.apply_sigmoid ? arch_sigmoid_f32(logits[0]) : logits[0];
            }
        };

        if (documents.size() > 1u && can_batched_packed_rerank()) {
            const PackedReadout ro = cfg_.use_bidirectional_attn ? PackedReadout::Cls : PackedReadout::Last;
            auto rows_or = forward_batched_packed({}, pair_ids, cfg_.has_token_type_emb ? &pair_segs : nullptr, ro);
            if (!rows_or) return rows_or.status();
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                score_cls_feat(i, std::vector<float>(rows_or->data() + i * H, rows_or->data() + (i + 1u) * H));
            }
        } else {
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                active_token_type_ids_ = cfg_.has_token_type_emb ? pair_segs[i] : std::vector<int32_t>{};
                auto host_h_or = forward_trunk_final_norm_host(pair_ids[i]);
                active_token_type_ids_.clear();
                if (!host_h_or) return host_h_or.status();
                const auto& hh = *host_h_or;
                const std::size_t pool_idx = cfg_.use_bidirectional_attn ? 0u : (pair_ids[i].size() - 1u);
                score_cls_feat(i, std::vector<float>(hh.data() + pool_idx * H, hh.data() + (pool_idx + 1u) * H));
            }
        }
    } else {
        // BiEncoder fallback: embed query and batch-embed all documents (works for ALL pooling modes,
        // architectures, 2_Dense heads, MRL dims, and Jina-v3 task LoRAs!)
        std::string q_text = std::string(query);
        if (!opts.instruction.empty()) {
            q_text = "Instruct: " + opts.instruction + "\nQuery: " + q_text;
        }
        EmbedOptions q_opts;
        q_opts.task = !opts.task.empty() ? opts.task
            : (!cfg_.lora_task_names.empty() ? "retrieval.query" : "");
        EmbedOptions d_opts;
        d_opts.task = !cfg_.lora_task_names.empty() ? "retrieval.passage" : "";

        const bool add_bos_bi = !cfg_.use_bidirectional_attn;
        auto q_ids = encode_str(q_text, add_bos_bi);
        if (eff_max_len > 0u && q_ids.size() > eff_max_len) q_ids.resize(eff_max_len);
        std::vector<std::vector<int32_t>> d_seqs;
        d_seqs.reserve(documents.size());
        for (const auto& doc : documents) {
            auto d_ids = encode_str(doc, add_bos_bi);
            if (eff_max_len > 0u && d_ids.size() > eff_max_len) d_ids.resize(eff_max_len);
            d_seqs.push_back(std::move(d_ids));
        }

        if (q_opts.task == d_opts.task) {
            // Same task (or no task LoRA): pack query + all documents into ONE batched sweep!
            std::vector<std::vector<int32_t>> all_seqs;
            all_seqs.reserve(documents.size() + 1u);
            all_seqs.push_back(std::move(q_ids));
            for (auto& ds : d_seqs) all_seqs.push_back(std::move(ds));
            auto embs_or = embed_batch_ex(all_seqs, q_opts);
            if (!embs_or) return embs_or.status();
            for (const auto& e : *embs_or) out.total_tokens += e.num_tokens;
            const auto& q_vec = (*embs_or)[0].embedding;
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                const auto& d_vec = (*embs_or)[i + 1u].embedding;
                const float cs = arch_cosine_similarity(q_vec.data(), d_vec.data(),
                                                        std::min(q_vec.size(), d_vec.size()));
                scores[i] = cs;
                raw_scores[i] = cs;
            }
        } else {
            // Distinct query/passage task LoRAs (e.g. Jina-v3): 1 call for query + 1 packed batch for all docs!
            auto q_emb = embed_ex(q_ids, q_opts);
            if (!q_emb) return q_emb.status();
            out.total_tokens += q_emb->num_tokens;
            auto d_embs = embed_batch_ex(d_seqs, d_opts);
            if (!d_embs) return d_embs.status();
            for (std::size_t i = 0u; i < documents.size(); ++i) {
                out.total_tokens += (*d_embs)[i].num_tokens;
                const float cs = arch_cosine_similarity(q_emb->embedding.data(), (*d_embs)[i].embedding.data(),
                                                        std::min(q_emb->embedding.size(), (*d_embs)[i].embedding.size()));
                scores[i] = cs;
                raw_scores[i] = cs;
            }
        }
    }

    out.results.reserve(documents.size());
    for (uint32_t i = 0u; i < static_cast<uint32_t>(documents.size()); ++i) {
        out.results.push_back(RerankItem{i, scores[i], raw_scores[i]});
    }
    std::stable_sort(out.results.begin(), out.results.end(), [](const RerankItem& a, const RerankItem& b) {
        return a.score > b.score;
    });
    if (opts.top_n > 0u && opts.top_n < out.results.size()) {
        out.results.resize(opts.top_n);
    }
    return out;
}

} // namespace si
