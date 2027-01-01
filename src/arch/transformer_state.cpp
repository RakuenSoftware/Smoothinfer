#include "arch/transformer.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "core/log.h"
#include "smoothinfer/quant.h"

namespace si {

void TransformerModel::invalidate_decode_graph() noexcept {
    if (decode_graph_dev_) {
        decode_graph_dev_->invalidate_decode_graph();
        decode_graph_dev_ = nullptr;
    } else if (plan_.embed_device && plan_.embed_device->supports_decode_graph()) {
        plan_.embed_device->invalidate_decode_graph();
    }
    if (tp_full_active_) {
        if (plan_.embed_device) plan_.embed_device->invalidate_decode_graph();
        if (tp_peer_dev_) tp_peer_dev_->invalidate_decode_graph();
        if (tp2_graph_state_ != DecodeGraphState::Disabled) {
            tp2_graph_state_ = DecodeGraphState::Cold;
        }
    }
    if (decode_graph_state_ != DecodeGraphState::Disabled) {
        decode_graph_state_ = DecodeGraphState::Cold;
    }
    qwen4_mtp_.verify_graph_state = 0;
    qwen4_mtp_.verify_graph_m = 0u;
    qwen4_mtp_.verify1_graph_state = 0;
    qwen4_mtp_.verify1_graph_m = 0u;
    qwen4_mtp_.suf_graph_state = 0;
    qwen4_mtp_.suf_graph_m = 0u;
    qwen4_mtp_.draft_graph_state = 0;
    qwen4_mtp_.kvref_graph_state[0] = 0;
    qwen4_mtp_.kvref_graph_state[1] = 0;
    qwen4_mtp_.rb_graph_state[0] = 0;
    qwen4_mtp_.rb_graph_state[1] = 0;
    qwen4_mtp_.rb_graph_state[2] = 0;
}

void TransformerModel::reset_recurrent_state() noexcept {
    if (!g4_ple_active_ && ple_table_.valid()) {
        ple_state_.reset();
    }
    auto reset_layer_vec = [&](std::vector<LayerWeights>& vec) {
        for (auto& lw : vec) {
            if (!g4_ple_active_ && ple_table_.valid() && lw.ple.active && lw.attn_dev && lw.ple.conv_hist_dev && !ple_state_.conv_hist.empty()) {
                (void)lw.attn_dev->fill_zero(lw.attn_dev->default_stream(),
                                             *lw.ple.conv_hist_dev, 0,
                                             ple_state_.conv_hist.size() * sizeof(float));
            }
            if (lw.is_gdn) {
                lw.gdn_state.reset();
                if (lw.attn_dev && lw.gdn_conv_state_dev) {
                    (void)lw.attn_dev->fill_zero(lw.attn_dev->default_stream(),
                                                 *lw.gdn_conv_state_dev, 0,
                                                 lw.gdn_state.conv_state.size() * sizeof(float));
                }
                if (lw.attn_dev && lw.gdn_ssm_state_dev) {
                    (void)lw.attn_dev->fill_zero(lw.attn_dev->default_stream(),
                                                 *lw.gdn_ssm_state_dev, 0,
                                                 lw.gdn_state.ssm_state.size() * sizeof(float));
                }
            }
        }
    };
    reset_layer_vec(layers_);
    reset_layer_vec(tp_peer_layers_);
    if (hy4_.active) {
        reset_hy4_flash_state();
    }
    if (inkling2_.active) {
        for (auto& as : inkling2_.app_states) {
            if (!as.dev) continue;
            Stream& strm = as.dev->default_stream();
            if (as.k_sconv_state)    (void)as.dev->fill_zero(strm, *as.k_sconv_state,    0, as.kv_elems * sizeof(float));
            if (as.v_sconv_state)    (void)as.dev->fill_zero(strm, *as.v_sconv_state,    0, as.kv_elems * sizeof(float));
            if (as.attn_sconv_state) (void)as.dev->fill_zero(strm, *as.attn_sconv_state, 0, as.h_elems * sizeof(float));
            if (as.mlp_sconv_state)  (void)as.dev->fill_zero(strm, *as.mlp_sconv_state,  0, as.h_elems * sizeof(float));
        }
    }
    // Exponential LFU aging across turns/requests so new prompt domains smoothly claim hot VRAM slots!
    if (gpu_exp_cache_.active()) {
        std::unique_lock<std::shared_mutex> wlock(gpu_exp_cache_.mu);
        for (auto& h : gpu_exp_cache_.hit_counts) h >>= 2u;
    }
}

bool TransformerModel::has_recurrent_state() const noexcept {
    if (inkling2_.active || hy4_.active) return true;
    if (!g4_ple_active_ && ple_table_.valid()) return true;
    for (const auto& lw : layers_) {
        if (lw.is_gdn) return true;
    }
    return false;
}

StatusOr<RecurrentStateSnapshot> TransformerModel::snapshot_recurrent_state() const {
    RecurrentStateSnapshot snap;
    if (!g4_ple_active_ && ple_table_.valid()) {
        snap.has_ple = true;
        snap.ple_state = ple_state_;
        for (uint32_t l = 0; l < layers_.size(); ++l) {
            const auto& lw = layers_[l];
            if (lw.ple.active && lw.attn_dev && lw.ple.conv_hist_dev && !ple_state_.conv_hist.empty()) {
                std::vector<float> buf(ple_state_.conv_hist.size());
                Status st = lw.attn_dev->copy_from_device(buf.data(), *lw.ple.conv_hist_dev, 0,
                                                          buf.size() * sizeof(float));
                if (!st) return st;
                snap.ple_conv_hists.emplace_back(l, std::move(buf));
            }
        }
    }
    for (uint32_t l = 0; l < layers_.size(); ++l) {
        const auto& lw = layers_[l];
        if (!lw.is_gdn) continue;
        RecurrentStateSnapshot::GdnLayerSnap gs;
        gs.layer_idx = l;
        if (lw.attn_dev && lw.gdn_conv_state_dev && lw.gdn_ssm_state_dev) {
            gs.conv_state.resize(lw.gdn_state.conv_state.size());
            gs.ssm_state.resize(lw.gdn_state.ssm_state.size());
            if (!gs.conv_state.empty()) {
                Status st = lw.attn_dev->copy_from_device(gs.conv_state.data(), *lw.gdn_conv_state_dev,
                                                          0, gs.conv_state.size() * sizeof(float));
                if (!st) return st;
            }
            if (!gs.ssm_state.empty()) {
                Status st = lw.attn_dev->copy_from_device(gs.ssm_state.data(), *lw.gdn_ssm_state_dev,
                                                          0, gs.ssm_state.size() * sizeof(float));
                if (!st) return st;
            }
        } else {
            gs.conv_state = lw.gdn_state.conv_state;
            gs.ssm_state = lw.gdn_state.ssm_state;
        }
        snap.gdn_layers.push_back(std::move(gs));
    }
    for (uint32_t l = 0; l < tp_peer_layers_.size(); ++l) {
        const auto& lw = tp_peer_layers_[l];
        if (ple_table_.valid() && lw.ple.active && lw.attn_dev && lw.ple.conv_hist_dev && !ple_state_.conv_hist.empty()) {
            std::vector<float> buf(ple_state_.conv_hist.size());
            Status st = lw.attn_dev->copy_from_device(buf.data(), *lw.ple.conv_hist_dev, 0, buf.size() * sizeof(float));
            if (!st) return st;
            snap.tp_peer_ple_conv_hists.emplace_back(l, std::move(buf));
        }
        if (!lw.is_gdn) continue;
        RecurrentStateSnapshot::GdnLayerSnap gs;
        gs.layer_idx = l;
        if (lw.attn_dev && lw.gdn_conv_state_dev && lw.gdn_ssm_state_dev) {
            gs.conv_state.resize(lw.gdn_state.conv_state.size());
            gs.ssm_state.resize(lw.gdn_state.ssm_state.size());
            if (!gs.conv_state.empty()) {
                Status st = lw.attn_dev->copy_from_device(gs.conv_state.data(), *lw.gdn_conv_state_dev, 0, gs.conv_state.size() * sizeof(float));
                if (!st) return st;
            }
            if (!gs.ssm_state.empty()) {
                Status st = lw.attn_dev->copy_from_device(gs.ssm_state.data(), *lw.gdn_ssm_state_dev, 0, gs.ssm_state.size() * sizeof(float));
                if (!st) return st;
            }
        }
        snap.tp_peer_gdn_layers.push_back(std::move(gs));
    }
    return snap;
}

Status TransformerModel::restore_recurrent_state(const RecurrentStateSnapshot& snap) {
    if (snap.empty()) {
        reset_recurrent_state();
        return Status::ok();
    }
    if (snap.has_ple && ple_table_.valid()) {
        ple_state_ = snap.ple_state;
        for (const auto& [l, buf] : snap.ple_conv_hists) {
            if (l < layers_.size() && layers_[l].ple.active && layers_[l].attn_dev &&
                layers_[l].ple.conv_hist_dev && !buf.empty()) {
                Status st = layers_[l].attn_dev->copy_to_device(*layers_[l].ple.conv_hist_dev, 0,
                                                                buf.data(), buf.size() * sizeof(float));
                if (!st) return st;
            }
        }
    }
    auto restore_gdn_layers = [](const auto& snaps,
                                 std::vector<LayerWeights>& target_layers) -> Status {
        for (const auto& gs : snaps) {
            if (gs.layer_idx >= target_layers.size()) continue;
            auto& lw = target_layers[gs.layer_idx];
            if (!lw.is_gdn) continue;
            lw.gdn_state.conv_state = gs.conv_state;
            lw.gdn_state.ssm_state = gs.ssm_state;
            if (lw.attn_dev && lw.gdn_conv_state_dev && !gs.conv_state.empty()) {
                if (Status st = lw.attn_dev->copy_to_device(*lw.gdn_conv_state_dev, 0,
                        gs.conv_state.data(), gs.conv_state.size() * sizeof(float)); !st) return st;
            }
            if (lw.attn_dev && lw.gdn_ssm_state_dev && !gs.ssm_state.empty()) {
                if (Status st = lw.attn_dev->copy_to_device(*lw.gdn_ssm_state_dev, 0,
                        gs.ssm_state.data(), gs.ssm_state.size() * sizeof(float)); !st) return st;
            }
        }
        return Status::ok();
    };
    if (Status st = restore_gdn_layers(snap.gdn_layers, layers_); !st) return st;
    for (const auto& [l, buf] : snap.tp_peer_ple_conv_hists) {
        if (l < tp_peer_layers_.size() && tp_peer_layers_[l].ple.active && tp_peer_layers_[l].attn_dev &&
            tp_peer_layers_[l].ple.conv_hist_dev && !buf.empty()) {
            Status st = tp_peer_layers_[l].attn_dev->copy_to_device(*tp_peer_layers_[l].ple.conv_hist_dev, 0,
                                                                    buf.data(), buf.size() * sizeof(float));
            if (!st) return st;
        }
    }
    if (Status st = restore_gdn_layers(snap.tp_peer_gdn_layers, tp_peer_layers_); !st) return st;
    return Status::ok();
}

void TransformerModel::reset_kv() noexcept {
    invalidate_decode_graph();
    kv_cache_.reset();
    reset_recurrent_state();
    for (auto& lw : layers_) {
        if (!lw.dsa_idx.k_cache.empty()) std::fill(lw.dsa_idx.k_cache.begin(), lw.dsa_idx.k_cache.end(), 0.0f);
        if (!lw.msa_idx.k_cache.empty()) std::fill(lw.msa_idx.k_cache.begin(), lw.msa_idx.k_cache.end(), 0.0f);
    }
    for (auto& kc : dsa_app_k_caches_) {
        if (!kc.empty()) std::fill(kc.begin(), kc.end(), 0.0f);
    }
    mtp_.kv_len = 0u;
    cached_prefix_tokens_.clear();
    // Gently age Tier-1 VRAM expert heat counts across turns so warm experts stay resident while
    // new topics in multi-turn --serve sessions smoothly promote instead of being locked out!
    if (gpu_exp_cache_.active()) {
        std::unique_lock<std::shared_mutex> wlock(gpu_exp_cache_.mu);
        for (uint32_t& h : gpu_exp_cache_.hit_counts) h >>= 1u;
    }
    const uint64_t shared_w = stats_.npu_dmabuf_shared_weights;
    stats_ = {};
    stats_.npu_dmabuf_shared_weights = shared_w;
}

StatusOr<PagedKVCache> TransformerModel::allocate_kv_cache(uint32_t max_seq_len) const {
    const uint32_t cap = (max_seq_len > 0) ? max_seq_len : kv_cache_.max_seq_len();
    PagedKVCache kv;
    Status st = kv.init(cfg_, plan_, cap, kv_cache_.kv_dtype(), kv_cache_.layer_kv_dtypes());
    if (!st) return st;
    return kv;
}

void TransformerModel::swap_kv_cache(PagedKVCache& other) noexcept {
    invalidate_decode_graph();
    std::swap(kv_cache_, other);
    cached_prefix_tokens_.clear();
}

Status TransformerModel::reinit_kv_cache(KVDType new_kv_dtype, const std::vector<KVDType>& layer_kv_dtypes) {
    invalidate_decode_graph();
    cached_prefix_tokens_.clear();
    const uint32_t cap = kv_cache_.max_seq_len();
    Status st = kv_cache_.init(cfg_, plan_, cap, new_kv_dtype, layer_kv_dtypes);
    if (!st) return st;
    reset_kv();
    return Status::ok();
}

void TransformerModel::attach_lora(const std::string& name, std::shared_ptr<LoraAdapter> adapter) {
    invalidate_decode_graph();
    loras_[name] = std::move(adapter);
}

void TransformerModel::attach_control_vector(std::shared_ptr<ControlVector> cvec) {
    invalidate_decode_graph();
    if (cvec) cvecs_.push_back(std::move(cvec));
}

Status TransformerModel::merge_lora(const LoraAdapter& adapter) {
    invalidate_decode_graph();
    if (!merged_lora_backups_.empty()) {
        Status st = unmerge_lora();
        if (!st) return st;
    }

    const uint32_t H = cfg_.hidden_size;
    const uint32_t FF = cfg_.intermediate_size;

    auto merge_one = [&](WeightBuf& wb, uint32_t N, uint32_t K) -> Status {
        if (!wb.buf || !wb.device || wb.lora_target.empty()) return Status::ok();
        const LoraAdapter::HostPair* hp = adapter.find_host_pair(wb.lora_target);
        if (!hp) return Status::ok();
        if (hp->out_dim != N || hp->in_dim != K) {
            return Status::invalid_argument("LoRA merge shape mismatch for " + wb.lora_target);
        }

        // Download & dequantize base weight W[N, K] into F32 (folding tensor_scale into W)
        const std::size_t row_bytes = dtype_nbytes(wb.dtype, K);
        std::vector<uint8_t> raw(static_cast<std::size_t>(N) * row_bytes);
        Status st = wb.device->copy_from_device(raw.data(), *wb.buf, 0, raw.size());
        if (!st) return st;

        std::vector<float> w_f32(static_cast<std::size_t>(N) * K);
        for (uint32_t r = 0; r < N; ++r) {
            dequantize_row(wb.dtype, raw.data() + static_cast<std::size_t>(r) * row_bytes,
                           w_f32.data() + static_cast<std::size_t>(r) * K, K);
        }
        if (wb.tensor_scale != 1.0f) {
            for (float& v : w_f32) v *= wb.tensor_scale;
        }

        // Fold W'[n, k] += scale * sum_{r=0..rank-1} B[n, r] * A[r, k]
        const uint32_t R = hp->rank;
        const float sc = hp->scale;
        for (uint32_t n = 0; n < N; ++n) {
            float* wrow = w_f32.data() + static_cast<std::size_t>(n) * K;
            const float* brow = hp->b_f32.data() + static_cast<std::size_t>(n) * R;
            for (uint32_t r = 0; r < R; ++r) {
                const float br = sc * brow[r];
                const float* arow = hp->a_f32.data() + static_cast<std::size_t>(r) * K;
                for (uint32_t k = 0; k < K; ++k) {
                    wrow[k] += br * arow[k];
                }
            }
        }

        auto merged_buf = wb.device->allocate(w_f32.size() * sizeof(float), MemDomain::DeviceLocal);
        if (!merged_buf) return merged_buf.status();
        st = wb.device->copy_to_device(**merged_buf, 0, w_f32.data(), (*merged_buf)->size_bytes());
        if (!st) return st;

        merged_lora_backups_.push_back(MergedWeightBackup{
            .target = &wb,
            .orig_buf = std::move(wb.buf),
            .orig_dtype = wb.dtype,
            .orig_tensor_scale = wb.tensor_scale,
        });
        wb.buf = std::move(*merged_buf);
        wb.dtype = DType::F32;
        wb.tensor_scale = 1.0f;
        return Status::ok();
    };

    for (uint32_t l = 0; l < layers_.size(); ++l) {
        auto& lw = layers_[l];
        const uint32_t lhd = (l < cfg_.layer_head_dim.size() && cfg_.layer_head_dim[l] > 0u) ? cfg_.layer_head_dim[l] : cfg_.head_dim;
        const uint32_t Q_dim = cfg_.num_heads * lhd;
        const uint32_t KV_dim = cfg_.layer_num_kv_heads(l) * lhd;
        Status st;
        if (!(st = merge_one(lw.wq, Q_dim, H))) return st;
        if (!(st = merge_one(lw.wk, KV_dim, H))) return st;
        if (!(st = merge_one(lw.wv, KV_dim, H))) return st;
        if (!(st = merge_one(lw.wo, H, Q_dim))) return st;
        if (lw.ffn_gate.buf || lw.ffn_up.buf || lw.ffn_down.buf) {
            if (!(st = merge_one(lw.ffn_gate, FF, H))) return st;
            if (!(st = merge_one(lw.ffn_up, FF, H))) return st;
            if (!(st = merge_one(lw.ffn_down, H, FF))) return st;
        }
    }

    active_lora_.reset();
    SI_LOG_INFO("Permanently merged LoRA '%s' into %zu weight tensors (0 runtime overhead)",
                adapter.name().c_str(), merged_lora_backups_.size());
    return Status::ok();
}

Status TransformerModel::unmerge_lora() {
    for (auto& bk : merged_lora_backups_) {
        if (bk.target) {
            bk.target->buf = std::move(bk.orig_buf);
            bk.target->dtype = bk.orig_dtype;
            bk.target->tensor_scale = bk.orig_tensor_scale;
        }
    }
    merged_lora_backups_.clear();
    return Status::ok();
}

Status TransformerModel::set_active_lora(const std::string& name) {
    if (name.empty()) {
        active_lora_.reset();
        return Status::ok();
    }
    auto it = loras_.find(name);
    if (it == loras_.end()) {
        return Status::not_found("LoRA adapter not attached: " + name);
    }
    active_lora_ = it->second;
    return Status::ok();
}

void TransformerModel::truncate_kv(uint32_t new_len) noexcept {
    kv_cache_.truncate(new_len);
    if (new_len < cached_prefix_tokens_.size()) {
        cached_prefix_tokens_.resize(new_len);
    }
}

Status TransformerModel::swap_moe_experts(uint32_t layer, uint32_t promote_expert,
                                          uint32_t demote_expert) {
    if (layer >= layers_.size()) return Status::invalid_argument("layer out of range");
    auto& lw = layers_[layer];
    if (promote_expert >= lw.experts.size() || demote_expert >= lw.experts.size() ||
        promote_expert == demote_expert) {
        return Status::invalid_argument("invalid expert indices for swap");
    }
    auto& ep = lw.experts[promote_expert];
    auto& ed = lw.experts[demote_expert];
    Device* fast_dev = ed.device;
    Device* slow_dev = ep.device;
    if (!fast_dev || !slow_dev || fast_dev == slow_dev) return Status::ok();

    auto move_weight = [&](WeightBuf& wb, Device& dst_dev) -> Status {
        if (!wb.buf || wb.device == &dst_dev) return Status::ok();
        auto nb_or = dst_dev.allocate(wb.buf->size_bytes(), MemDomain::DeviceLocal);
        if (!nb_or) return nb_or.status();
        Status st = transfer_buffer(*wb.device, *wb.buf, 0, dst_dev, **nb_or, 0, wb.buf->size_bytes());
        if (!st) return st;
        wb.device = &dst_dev;
        wb.buf = std::move(*nb_or);
        return Status::ok();
    };

    Status st;
    if (!(st = move_weight(ep.gate, *fast_dev))) return st;
    if (!(st = move_weight(ep.up,   *fast_dev))) return st;
    if (!(st = move_weight(ep.down, *fast_dev))) return st;
    ep.device = fast_dev;

    if (!(st = move_weight(ed.gate, *slow_dev))) return st;
    if (!(st = move_weight(ed.up,   *slow_dev))) return st;
    if (!(st = move_weight(ed.down, *slow_dev))) return st;
    ed.device = slow_dev;

    if (layer < plan_.layers.size() && promote_expert < plan_.layers[layer].expert_devices.size()) {
        plan_.layers[layer].expert_devices[promote_expert] = fast_dev;
        plan_.layers[layer].expert_devices[demote_expert] = slow_dev;
    }
    ++stats_.moe_expert_promotions;
    return Status::ok();
}

StatusOr<uint32_t> TransformerModel::promote_hot_experts(Device* fast_device, float hysteresis) {
    if (!cfg_.is_moe() || !fast_device) return 0u;
    uint32_t swaps = 0;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        auto rec = moe_heat_.recommend_swap(l, plan_.layers[l].expert_devices, fast_device, hysteresis);
        if (rec) {
            Status st = swap_moe_experts(l, rec->promote_expert, rec->demote_expert);
            if (!st) return st;
            ++swaps;
        }
    }
    return swaps;
}

} // namespace si
