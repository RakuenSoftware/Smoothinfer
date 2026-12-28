#include "arch/transformer.h"
#include "arch/arch_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "core/log.h"
#include "core/timer.h"
#include "smoothinfer/quant.h"

namespace si {

Status TransformerModel::load_dflash2_model(const std::string& path) {
    if (!plan_.lm_head_device) {
        return Status::invalid_argument("Cannot load DFlash2 drafter without lm_head_device");
    }
    Device& dev = *plan_.lm_head_device;
    auto cfg_or = DFlash2Drafter::parse_config(path);
    if (!cfg_or) return cfg_or.status();
    if (cfg_or->hidden_size != cfg_.hidden_size) {
        return Status::invalid_argument("DFlash2 hidden_size does not match target model");
    }
    if (cfg_or->vocab_size != cfg_.vocab_size) {
        return Status::invalid_argument("DFlash2 vocab_size does not match target model");
    }
    invalidate_decode_graph();
    dev.trim_prefill_scratch();
    const std::size_t free_bytes = dev.query_free_mem_bytes();

    DFlash2WeightMode wmode = DFlash2WeightMode::Nvfp4;
    if (const char* env_wm = std::getenv("SI_DFLASH2_WEIGHT_MODE")) {
        if (std::strcmp(env_wm, "nf2_all") == 0) wmode = DFlash2WeightMode::Nf2All;
        else if (std::strcmp(env_wm, "nf2_mlp_fc") == 0) wmode = DFlash2WeightMode::Nf2MlpFc;
        else if (std::strcmp(env_wm, "nf2_mlp") == 0) wmode = DFlash2WeightMode::Nf2Mlp;
        else wmode = DFlash2WeightMode::Nvfp4;
    } else {
        auto need_nvfp4_or = DFlash2Drafter::estimate_vram_bytes(path, DFlash2WeightMode::Nvfp4);
        if (!need_nvfp4_or) return need_nvfp4_or.status();
        auto need_mlpfc_or = DFlash2Drafter::estimate_vram_bytes(path, DFlash2WeightMode::Nf2MlpFc);
        if (!need_mlpfc_or) return need_mlpfc_or.status();
        if (free_bytes > 0u && free_bytes < *need_nvfp4_or + (260ull << 20)) {
            wmode = (free_bytes >= *need_mlpfc_or + (24ull << 20))
                        ? DFlash2WeightMode::Nf2MlpFc
                        : DFlash2WeightMode::Nf2All;
        }
    }
    auto need_or = DFlash2Drafter::estimate_vram_bytes(path, wmode);
    if (!need_or) return need_or.status();
    const std::size_t need_bytes = *need_or;

    std::vector<uint32_t> eligible_layers;
    std::size_t per_ffn_bytes = 0u;
    std::size_t max_w_bytes = 0u;
    for (uint32_t l = 0u; l < layers_.size(); ++l) {
        const auto& lw = layers_[l];
        if (lw.is_moe_layer || !lw.has_ffn || lw.ffn_dev != &dev) continue;
        if (lw.ffn_gate.dtype != DType::NVFP4 || lw.ffn_up.dtype != DType::NVFP4 || lw.ffn_down.dtype != DType::NVFP4) continue;
        if (!lw.ffn_gate.buf || !lw.ffn_up.buf || !lw.ffn_down.buf) continue;
        auto gm = dev.get_nvfp4_planar_info(*lw.ffn_gate.buf);
        auto um = dev.get_nvfp4_planar_info(*lw.ffn_up.buf);
        auto dm = dev.get_nvfp4_planar_info(*lw.ffn_down.buf);
        if (!gm || !um || !dm || !gm->active || !um->active || !dm->active) continue;
        eligible_layers.push_back(l);
        per_ffn_bytes = lw.ffn_gate.buf->size_bytes() + lw.ffn_up.buf->size_bytes() + lw.ffn_down.buf->size_bytes();
        max_w_bytes = std::max({max_w_bytes, lw.ffn_gate.buf->size_bytes(),
                                lw.ffn_up.buf->size_bytes(), lw.ffn_down.buf->size_bytes()});
    }

    const std::size_t kHeadroomBytes = (wmode == DFlash2WeightMode::Nf2All) ? (64ull << 20) : ((wmode == DFlash2WeightMode::Nf2MlpFc) ? (24ull << 20) : (260ull << 20));
    uint32_t n_offload = 0u;
    if (const char* env_off = std::getenv("SI_DFLASH2_OFFLOAD_FFN")) {
        n_offload = static_cast<uint32_t>(std::max(0, std::atoi(env_off)));
    } else if (free_bytes > 0u && free_bytes < need_bytes + kHeadroomBytes && per_ffn_bytes > 0u) {
        const std::size_t staging_bytes = 2ull * max_w_bytes;
        const std::size_t deficit = (need_bytes + kHeadroomBytes + staging_bytes) - free_bytes;
        n_offload = static_cast<uint32_t>((deficit + per_ffn_bytes - 1ull) / per_ffn_bytes);
    }
    n_offload = std::min<uint32_t>(n_offload, static_cast<uint32_t>(eligible_layers.size()));

    streamed_ffn_layers_.clear();
    if (n_offload > 0u) {
        for (uint32_t k = 0u; k < n_offload; ++k) {
            const uint32_t idx = static_cast<uint32_t>(
                ((static_cast<uint64_t>(k) + 1ull) * eligible_layers.size()) / (static_cast<uint64_t>(n_offload) + 1ull));
            const uint32_t l = eligible_layers[std::min<uint32_t>(idx, static_cast<uint32_t>(eligible_layers.size() - 1u))];
            auto& lw = layers_[l];
            if (lw.streamed_ffn.active) continue;
            auto gm = dev.get_nvfp4_planar_info(*lw.ffn_gate.buf);
            auto um = dev.get_nvfp4_planar_info(*lw.ffn_up.buf);
            auto dm = dev.get_nvfp4_planar_info(*lw.ffn_down.buf);
            if (!gm || !um || !dm) return Status::device_error("Failed to read NVFP4 planar info");
            lw.streamed_ffn.gate_meta = *gm;
            lw.streamed_ffn.up_meta = *um;
            lw.streamed_ffn.down_meta = *dm;
            lw.streamed_ffn.gate_host.resize(lw.ffn_gate.buf->size_bytes());
            lw.streamed_ffn.up_host.resize(lw.ffn_up.buf->size_bytes());
            lw.streamed_ffn.down_host.resize(lw.ffn_down.buf->size_bytes());
            Status st = dev.copy_from_device(lw.streamed_ffn.gate_host.data(), *lw.ffn_gate.buf, 0u, lw.streamed_ffn.gate_host.size());
            if (!st) return st;
            st = dev.copy_from_device(lw.streamed_ffn.up_host.data(), *lw.ffn_up.buf, 0u, lw.streamed_ffn.up_host.size());
            if (!st) return st;
            st = dev.copy_from_device(lw.streamed_ffn.down_host.data(), *lw.ffn_down.buf, 0u, lw.streamed_ffn.down_host.size());
            if (!st) return st;
            bool pin_ok = true;
            if (dev.register_host_memory(lw.streamed_ffn.gate_host.data(), lw.streamed_ffn.gate_host.size())) {
                pinned_ram_regs_.emplace_back(&dev, lw.streamed_ffn.gate_host.data());
            } else { pin_ok = false; }
            if (dev.register_host_memory(lw.streamed_ffn.up_host.data(), lw.streamed_ffn.up_host.size())) {
                pinned_ram_regs_.emplace_back(&dev, lw.streamed_ffn.up_host.data());
            } else { pin_ok = false; }
            if (dev.register_host_memory(lw.streamed_ffn.down_host.data(), lw.streamed_ffn.down_host.size())) {
                pinned_ram_regs_.emplace_back(&dev, lw.streamed_ffn.down_host.data());
            } else { pin_ok = false; }
            lw.streamed_ffn.pinned = pin_ok;
            lw.streamed_ffn.active = true;
            lw.ffn_gate.buf.reset();
            lw.ffn_up.buf.reset();
            lw.ffn_down.buf.reset();
            streamed_ffn_layers_.push_back(l);
        }
        std::sort(streamed_ffn_layers_.begin(), streamed_ffn_layers_.end());
        dev.trim_prefill_scratch();
        auto s0 = dev.allocate(max_w_bytes, MemDomain::DeviceLocal);
        if (!s0) return s0.status();
        auto s1 = dev.allocate(max_w_bytes, MemDomain::DeviceLocal);
        if (!s1) return s1.status();
        ffn_stream_stage_[0] = std::move(*s0);
        ffn_stream_stage_[1] = std::move(*s1);
        ffn_stream_dev_ = &dev;
        decode_graph_state_ = DecodeGraphState::Disabled;
        single_gpu_graph_eligible_ = false;
        SI_LOG_INFO("DFlash2 VRAM tiering: streamed %zu evenly-spaced trunk FFN layers (freed %.1f MiB, 2x %.1f MiB staging, free=%.1f MiB)",
                    streamed_ffn_layers_.size(),
                    static_cast<double>(streamed_ffn_layers_.size() * per_ffn_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(max_w_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(dev.query_free_mem_bytes()) / (1024.0 * 1024.0));
    }

    auto df_or = DFlash2Drafter::load(path, dev, wmode);
    if (!df_or) return df_or.status();
    dflash2_ = std::move(*df_or);

    dflash2_mask_emb_.assign(cfg_.hidden_size, 0.0f);
    Status mst = lookup_raw_embedding_host(dflash2_->config().mask_token_id, dflash2_mask_emb_.data());
    if (!mst) return mst;
    if (dflash2_->config().input_embedding_scale != 1.0f) {
        const float sc = dflash2_->config().input_embedding_scale;
        for (float& v : dflash2_mask_emb_) v *= sc;
    }
    const bool df_emb_norm = []() {
        const char* v = std::getenv("SI_DFLASH2_EMBED_NORM");
        return v && v[0] == '1';
    }();
    if (df_emb_norm) {
        float ss = 0.0f;
        for (float v : dflash2_mask_emb_) ss += v * v;
        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(cfg_.hidden_size) + cfg_.rms_norm_eps);
        for (float& v : dflash2_mask_emb_) v *= inv_rms;
    }
    SI_LOG_INFO("DFlash2 ready (free_vram=%.2f GiB)", static_cast<double>(dev.query_free_mem_bytes()) / (1024.0 * 1024.0 * 1024.0));
    return Status::ok();
}

Status TransformerModel::load_gemma4_assistant_model(const std::string& path, uint32_t draft_k, Device* cpu_fallback) {
    Device* prefer_dev = plan_.lm_head_device ? plan_.lm_head_device : plan_.embed_device;
    if (!prefer_dev) return Status::invalid_argument("Model has no active device for Gemma4 assistant");
    Device* cpu_dev = cpu_fallback;
    if (!cpu_dev) {
        if (plan_.embed_device && plan_.embed_device->info().kind == DeviceKind::Cpu) cpu_dev = plan_.embed_device;
        else if (plan_.lm_head_device && plan_.lm_head_device->info().kind == DeviceKind::Cpu) cpu_dev = plan_.lm_head_device;
        else {
            for (const auto& lw : layers_) {
                if (lw.attn_dev && lw.attn_dev->info().kind == DeviceKind::Cpu) { cpu_dev = lw.attn_dev; break; }
                if (lw.ffn_dev && lw.ffn_dev->info().kind == DeviceKind::Cpu) { cpu_dev = lw.ffn_dev; break; }
            }
        }
    }
    if (!cpu_dev) cpu_dev = prefer_dev;
    auto dr_or = Gemma4AssistantDrafter::load(path, cfg_, *prefer_dev, *cpu_dev);
    if (!dr_or) return dr_or.status();
    g4_asst_ = std::move(*dr_or);
    g4_asst_k_ = std::max<uint32_t>(1u, std::min<uint32_t>(8u, draft_k));
    return Status::ok();
}

StatusOr<std::vector<int32_t>> TransformerModel::generate_gemma4_assistant(
    std::span<const int32_t> prompt_tokens,
    uint32_t max_new_tokens,
    const SamplerConfig& sampler_cfg,
    const std::function<void(int32_t)>& on_token) {
    if (!g4_asst_) return Status::invalid_argument("Gemma4 assistant drafter not loaded");
    if (prompt_tokens.empty()) return Status::invalid_argument("generate_gemma4_assistant requires prompt tokens");

    g4_asst_->reset_stats();
    auto& gstats = g4_asst_->mutable_stats();
    Sampler sampler(sampler_cfg);
    std::mt19937 rng(sampler_cfg.seed != 0 ? sampler_cfg.seed : 42u);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);

    const uint32_t H = cfg_.hidden_size;
    const uint32_t V = cfg_.vocab_size;
    const bool greedy = (sampler_cfg.temperature <= 0.0f);
    Device& ldev = *plan_.lm_head_device;
    auto& lsc = scratch_for(ldev);

    auto run_norm_and_lm = [&](Device* cur_dev, BufferPtr& h_buf, uint32_t rows,
                               BufferPtr& out_norm_buf, BufferPtr& out_logits_buf) -> Status {
        const std::size_t h_bytes = static_cast<std::size_t>(rows) * H * sizeof(float);
        Stream& ls = ldev.default_stream();
        Buffer* norm_in = h_buf.get();
        Status r = Status::ok();
        if (cur_dev != &ldev) {
            auto all_h_or = ensure_scratch(ldev, lsc.lm_h, h_bytes);
            if (!all_h_or) return all_h_or.status();
            if (!(r = transfer_buffer(*cur_dev, *h_buf, 0, ldev, **all_h_or, 0, h_bytes))) return r;
            norm_in = all_h_or->get();
        }
        auto fn_or = ensure_scratch(ldev, lsc.lm_norm, h_bytes);
        if (!fn_or) return fn_or.status();
        if (!(r = ldev.op_rmsnorm(ls, *norm_in, *output_norm_.buf, **fn_or,
                                  {.rows = rows, .cols = H, .eps = cfg_.rms_norm_eps,
                                   .add_one = cfg_.final_norm_add_one}))) return r;
        auto lb_or = ensure_scratch(ldev, lsc.logits, static_cast<std::size_t>(rows) * V * sizeof(float));
        if (!lb_or) return lb_or.status();
        if (!(r = ldev.op_gemm(ls, **fn_or, *lm_head_.buf, **lb_or,
                               {.M = rows, .N = V, .K = H, .trans_b = true,
                                .alpha = lm_head_.tensor_scale * cfg_.output_multiplier,
                                .b_dtype = lm_head_.dtype}))) return r;
        out_norm_buf = fn_or.value();
        out_logits_buf = lb_or.value();
        return Status::ok();
    };

    // 1. Chunked prefill (keeps full GPU-streamed dense offload throughput on long prompts)
    const auto tp0 = std::chrono::steady_clock::now();
    uint32_t max_chunk = 512u;
    if (plan_.embed_device) {
        const uint64_t fv = plan_.embed_device->query_free_mem_bytes();
        if (dense_prefill_gpu_ != nullptr) {
            if (fv >= (800ULL * 1024ULL * 1024ULL))      max_chunk = 1024u;
            else if (fv >= (450ULL * 1024ULL * 1024ULL)) max_chunk = 512u;
            else if (fv >= (256ULL * 1024ULL * 1024ULL)) max_chunk = 256u;
            else                                         max_chunk = 128u;
        } else if (fv >= (1536ULL * 1024ULL * 1024ULL)) {
            max_chunk = 2048u;
        }
    }
    Device* prefill_dev = nullptr;
    BufferPtr prefill_h;
    uint32_t last_chunk_len = 0u;
    std::size_t off = 0u;
    while (off < prompt_tokens.size()) {
        const uint32_t chunk = static_cast<uint32_t>(std::min<std::size_t>(max_chunk, prompt_tokens.size() - off));
        const bool is_last = (off + chunk >= prompt_tokens.size());
        const bool do_skip = (!is_last && cfg_.num_kv_shared_layers > 0u);
        const bool do_prune = (is_last && chunk > 1u && cfg_.num_kv_shared_layers > 0u);
        auto tr_or = forward_trunk(prompt_tokens.subspan(off, chunk), static_cast<uint32_t>(off), do_prune, do_skip);
        if (!tr_or) return tr_or.status();
        prefill_dev = tr_or->first;
        prefill_h = std::move(tr_or->second);
        last_chunk_len = do_prune ? 1u : chunk;
        off += chunk;
    }

    // Extract last token's pre-norm hidden state, compute post-norm hidden state + first anchor logits.
    std::vector<float> last_h_norm(H, 0.0f);
    int32_t anchor = 0;
    {
        const std::size_t row_bytes = static_cast<std::size_t>(H) * sizeof(float);
        const std::size_t last_off = static_cast<std::size_t>(last_chunk_len - 1u) * row_bytes;
        auto last_in_or = ensure_scratch(ldev, lsc.lm_h, row_bytes);
        if (!last_in_or) return last_in_or.status();
        Status st = Status::ok();
        if (prefill_dev != &ldev) {
            if (!(st = transfer_buffer(*prefill_dev, *prefill_h, last_off, ldev, **last_in_or, 0, row_bytes))) return st;
        } else {
            if (!(st = ldev.copy_buffer(ldev.default_stream(), *prefill_h, last_off, **last_in_or, 0, row_bytes))) return st;
        }
        auto fn_or = ensure_scratch(ldev, lsc.lm_norm, row_bytes);
        if (!fn_or) return fn_or.status();
        Stream& ls = ldev.default_stream();
        if (!(st = ldev.op_rmsnorm(ls, **last_in_or, *output_norm_.buf, **fn_or,
                                   {.rows = 1u, .cols = H, .eps = cfg_.rms_norm_eps,
                                    .add_one = cfg_.final_norm_add_one}))) return st;
        if (!(st = ldev.copy_from_device(last_h_norm.data(), **fn_or, 0, row_bytes))) return st;

        auto lb_or = ensure_scratch(ldev, lsc.logits, static_cast<std::size_t>(V) * sizeof(float));
        if (!lb_or) return lb_or.status();
        if (!(st = ldev.op_gemm(ls, **fn_or, *lm_head_.buf, **lb_or,
                                {.M = 1u, .N = V, .K = H, .trans_b = true,
                                 .alpha = lm_head_.tensor_scale * cfg_.output_multiplier,
                                 .b_dtype = lm_head_.dtype}))) return st;
        std::vector<float> first_logits(V);
        if (!(st = ldev.copy_from_device(first_logits.data(), **lb_or, 0, static_cast<std::size_t>(V) * sizeof(float)))) return st;
        if (cfg_.final_logit_softcapping > 0.0f) {
            const float cap = cfg_.final_logit_softcapping;
            const float inv = 1.0f / cap;
            for (float& x : first_logits) x = cap * std::tanh(x * inv);
        }
        anchor = sampler.sample(first_logits);
    }

    stats_.prompt_tokens += static_cast<uint64_t>(prompt_tokens.size());
    stats_.prefill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    generated.push_back(anchor);
    ++stats_.generated_tokens;
    if (on_token) on_token(anchor);
    if (cfg_.is_eos_token(anchor) || generated.size() >= max_new_tokens) {
        return generated;
    }

    const uint32_t s_phys = kv_cache_.phys_layer(g4_asst_->last_sliding_trunk_layer());
    const uint32_t f_phys = kv_cache_.phys_layer(g4_asst_->last_full_trunk_layer());
    Device* s_kv_dev = (s_phys < layers_.size()) ? layers_[s_phys].attn_dev : nullptr;
    Device* f_kv_dev = (f_phys < layers_.size()) ? layers_[f_phys].attn_dev : nullptr;

    auto lookup_scaled_emb = [&](int32_t tok, float* dst) -> Status {
        Status r = lookup_raw_embedding_host(tok, dst);
        if (!r) return r;
        if (cfg_.embedding_scale != 1.0f) {
            const float sc = cfg_.embedding_scale;
            for (uint32_t d = 0u; d < H; ++d) dst[d] *= sc;
        }
        return Status::ok();
    };

    auto softmax_temp = [](const float* logits, uint32_t n, float temp, float softcap, std::vector<float>& probs) {
        probs.resize(n);
        const float inv_t = (temp > 1e-6f) ? (1.0f / temp) : 1.0f;
        float mx = -std::numeric_limits<float>::infinity();
        if (softcap > 0.0f) {
            const float inv_c = 1.0f / softcap;
            for (uint32_t i = 0u; i < n; ++i) {
                const float v = softcap * std::tanh(logits[i] * inv_c) * inv_t;
                probs[i] = v;
                if (v > mx) mx = v;
            }
        } else {
            for (uint32_t i = 0u; i < n; ++i) {
                const float v = logits[i] * inv_t;
                probs[i] = v;
                if (v > mx) mx = v;
            }
        }
        double sum = 0.0;
        for (uint32_t i = 0u; i < n; ++i) {
            const float e = std::exp(probs[i] - mx);
            probs[i] = e;
            sum += e;
        }
        const float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
        for (uint32_t i = 0u; i < n; ++i) probs[i] *= inv_s;
    };

    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());
    const auto td0 = std::chrono::steady_clock::now();
    std::vector<int32_t> verify_tokens;
    std::vector<std::vector<float>> draft_logits;
    std::vector<float> p_target, p_draft;

    while (generated.size() < max_new_tokens) {
        if (gen_cancel_ && gen_cancel_->load(std::memory_order_relaxed)) break;
        const uint32_t rem_gen = static_cast<uint32_t>(max_new_tokens - generated.size());
        const uint32_t rem_kv = (pos < kv_cache_.max_seq_len()) ? (kv_cache_.max_seq_len() - pos) : 0u;
        if (rem_kv == 0u) break;

        const uint32_t K = std::min<uint32_t>(g4_asst_k_, std::min<uint32_t>(rem_gen > 1u ? (rem_gen - 1u) : 0u, rem_kv > 1u ? (rem_kv - 1u) : 0u));
        if (K == 0u) {
            int32_t one[1] = {anchor};
            auto l_or = forward(one, pos);
            if (!l_or) return l_or.status();
            anchor = sampler.sample(*l_or);
            ++pos;
            generated.push_back(anchor);
            ++stats_.generated_tokens;
            if (on_token) on_token(anchor);
            if (cfg_.is_eos_token(anchor)) break;
            continue;
        }

        auto draft_or = g4_asst_->draft_tokens(
            anchor, last_h_norm.data(), pos - 1u, pos, K, lookup_scaled_emb,
            kv_cache_, s_kv_dev, f_kv_dev,
            greedy ? nullptr : &draft_logits,
            greedy ? std::function<int32_t(const std::vector<float>&)>{}
                   : std::function<int32_t(const std::vector<float>&)>([&](const std::vector<float>& dl) {
                         return sampler.sample(dl);
                     }));
        if (!draft_or) return draft_or.status();
        const auto& draft = *draft_or;

        const uint32_t B = K + 1u;
        verify_tokens.resize(B);
        verify_tokens[0] = anchor;
        for (uint32_t i = 0u; i < K; ++i) verify_tokens[i + 1u] = draft[i];

        const auto tv0 = std::chrono::steady_clock::now();
        auto tr_or = forward_trunk(verify_tokens, pos);
        if (!tr_or) return tr_or.status();
        BufferPtr fn_buf;
        BufferPtr lg_buf;
        Status st = run_norm_and_lm(tr_or->first, tr_or->second, B, fn_buf, lg_buf);
        if (!st) return st;

        uint32_t accepted = 0u;
        int32_t next_anchor = 0;

        if (greedy) {
            Stream& ls = ldev.default_stream();
            auto pred_or = ldev.op_argmax_rows(ls, *lg_buf, B, V);
            std::vector<int32_t> pred;
            if (pred_or) {
                pred = std::move(*pred_or);
            } else {
                std::vector<float> flat(static_cast<std::size_t>(B) * V);
                if (!(st = ldev.copy_from_device(flat.data(), *lg_buf, 0, flat.size() * sizeof(float)))) return st;
                pred.resize(B, 0);
                for (uint32_t t = 0u; t < B; ++t) {
                    const float* row = flat.data() + static_cast<std::size_t>(t) * V;
                    int32_t bi = 0;
                    float bv = -std::numeric_limits<float>::infinity();
                    for (uint32_t v = 0u; v < V; ++v) {
                        if (row[v] > bv) { bv = row[v]; bi = static_cast<int32_t>(v); }
                    }
                    pred[t] = bi;
                }
            }
            while (accepted < K && pred[accepted] == draft[accepted]) ++accepted;
            next_anchor = pred[accepted];
        } else {
            std::vector<float> flat(static_cast<std::size_t>(B) * V);
            if (!(st = ldev.copy_from_device(flat.data(), *lg_buf, 0, flat.size() * sizeof(float)))) return st;
            bool rejected = false;
            for (uint32_t i = 0u; i < K; ++i) {
                const float* row = flat.data() + static_cast<std::size_t>(i) * V;
                softmax_temp(row, V, sampler_cfg.temperature, cfg_.final_logit_softcapping, p_target);
                softmax_temp(draft_logits[i].data(), V, sampler_cfg.temperature, 0.0f, p_draft);
                const int32_t dt = draft[i];
                const float pt = (dt >= 0 && static_cast<uint32_t>(dt) < V) ? p_target[dt] : 0.0f;
                const float pd = (dt >= 0 && static_cast<uint32_t>(dt) < V) ? p_draft[dt] : 0.0f;
                if (pd > 0.0f && u01(rng) <= std::min(1.0f, pt / pd)) {
                    ++accepted;
                } else {
                    double rsum = 0.0;
                    for (uint32_t v = 0u; v < V; ++v) {
                        const float diff = std::max(0.0f, p_target[v] - p_draft[v]);
                        p_target[v] = diff;
                        rsum += diff;
                    }
                    if (rsum > 1e-12) {
                        double r = static_cast<double>(u01(rng)) * rsum;
                        int32_t pick = 0;
                        for (uint32_t v = 0u; v < V; ++v) {
                            r -= p_target[v];
                            if (r <= 0.0) { pick = static_cast<int32_t>(v); break; }
                        }
                        next_anchor = pick;
                    } else {
                        std::vector<float> row_v(row, row + V);
                        next_anchor = sampler.sample(row_v);
                    }
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                const float* row = flat.data() + static_cast<std::size_t>(K) * V;
                std::vector<float> row_v(row, row + V);
                if (cfg_.final_logit_softcapping > 0.0f) {
                    const float cap = cfg_.final_logit_softcapping;
                    const float inv = 1.0f / cap;
                    for (float& x : row_v) x = cap * std::tanh(x * inv);
                }
                next_anchor = sampler.sample(row_v);
            }
        }

        // Save post-final-norm hidden state for row `accepted` (position pos + accepted) for next draft round!
        const std::size_t row_bytes = static_cast<std::size_t>(H) * sizeof(float);
        if (!(st = ldev.copy_from_device(last_h_norm.data(), *fn_buf,
                                         static_cast<std::size_t>(accepted) * row_bytes, row_bytes))) {
            return st;
        }
        gstats.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        ++gstats.steps;
        gstats.proposed += K;
        gstats.accepted += accepted;

        pos += 1u + accepted;
        kv_cache_.truncate(pos);

        bool hit_eos = false;
        for (uint32_t i = 0u; i < accepted && generated.size() < max_new_tokens; ++i) {
            generated.push_back(draft[i]);
            ++stats_.generated_tokens;
            if (on_token) on_token(draft[i]);
            if (cfg_.is_eos_token(draft[i])) { hit_eos = true; break; }
        }
        if (hit_eos || generated.size() >= max_new_tokens) break;

        anchor = next_anchor;
        generated.push_back(anchor);
        ++stats_.generated_tokens;
        if (on_token) on_token(anchor);
        if (cfg_.is_eos_token(anchor)) break;
    }

    stats_.decode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    return generated;
}

StatusOr<std::vector<int32_t>> TransformerModel::generate_dflash2(
    std::span<const int32_t> prompt_tokens,
    uint32_t max_new_tokens,
    const SamplerConfig& sampler_cfg,
    const std::function<void(int32_t)>& on_token) {
    reset_kv();
    dflash2_->reset_kv();
    dflash2_->reset_stats();
    Sampler sampler(sampler_cfg);
    stats_.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    stats_.generated_tokens = 0u;

    const auto& dfcfg = dflash2_->config();
    const uint32_t B = dfcfg.block_size;
    const uint32_t S = dfcfg.draft_steps();
    const uint32_t H = cfg_.hidden_size;
    const uint32_t W = dfcfg.sliding_window;
    const uint32_t P = static_cast<uint32_t>(prompt_tokens.size());
    const uint32_t tap_global_start = (P > W) ? (P - W) : 0u;

    static const bool df_emb_norm = []() {
        const char* v = std::getenv("SI_DFLASH2_EMBED_NORM");
        return v && v[0] == '1';
    }();
    static const bool prof_df = []() {
        const char* v = std::getenv("SI_PROFILE_DFLASH");
        return v && v[0] == '1';
    }();

    Timer t_prefill;
    Status st = Status::ok();
    std::vector<float> first_logits;
    const uint64_t free_vram_pre = plan_.lm_head_device ? plan_.lm_head_device->query_free_mem_bytes() : 0u;
    const uint32_t max_nontap_chunk = (free_vram_pre > 0u && free_vram_pre < (256ULL << 20)) ? 128u
                                    : (free_vram_pre > 0u && free_vram_pre < (512ULL << 20)) ? 256u
                                    : (free_vram_pre > 0u && free_vram_pre < (1024ULL << 20)) ? 512u
                                    : 1024u;
    const uint32_t max_tap_chunk = (free_vram_pre > 0u && free_vram_pre < (256ULL << 20)) ? 64u : 256u;
    auto trim_lsc_above = [&](uint32_t keep_rows) {
        if (!plan_.lm_head_device) return;
        auto& lsc_pre = scratch_for(*plan_.lm_head_device);
        const std::size_t keep_h  = static_cast<std::size_t>(keep_rows) * H * sizeof(float);
        const std::size_t keep_ff = static_cast<std::size_t>(keep_rows) * cfg_.intermediate_size * sizeof(float);
        auto trim_buf = [](BufferPtr& bp, std::size_t lim) {
            if (bp && bp->size_bytes() > lim) bp.reset();
        };
        trim_buf(lsc_pre.h_a, keep_h); trim_buf(lsc_pre.h_b, keep_h);
        trim_buf(lsc_pre.norm, keep_h); trim_buf(lsc_pre.proj_out, keep_h); trim_buf(lsc_pre.post_norm, keep_h);
        trim_buf(lsc_pre.qg, keep_h); trim_buf(lsc_pre.q, keep_h); trim_buf(lsc_pre.q_gate, keep_h);
        trim_buf(lsc_pre.k, keep_h); trim_buf(lsc_pre.v, keep_h); trim_buf(lsc_pre.attn_out, keep_h);
        trim_buf(lsc_pre.gate, keep_ff); trim_buf(lsc_pre.up, keep_ff);
        trim_buf(lsc_pre.act, keep_ff); trim_buf(lsc_pre.down, keep_h);
    };
    bool trimmed_for_tap = false;
    uint32_t off = 0u;
    while (off < P) {
        const bool in_tap_tail = (off >= tap_global_start);
        uint32_t chunk = 0u;
        if (!in_tap_tail) {
            chunk = std::min<uint32_t>(max_nontap_chunk, tap_global_start - off);
            dflash2_tap_active_ = false;
        } else {
            if (!trimmed_for_tap && max_tap_chunk < max_nontap_chunk) {
                trim_lsc_above(max_tap_chunk);
                if (plan_.lm_head_device) plan_.lm_head_device->trim_prefill_scratch();
                trimmed_for_tap = true;
            }
            chunk = std::min<uint32_t>(max_tap_chunk, P - off);
            if (!(st = dflash2_->ensure_tap_buffer(chunk))) return st;
            dflash2_tap_active_ = true;
            dflash2_tap_row_start_ = 0u;
        }
        const bool is_last = (off + chunk == P);
        if (is_last) {
            auto logits_or = forward(prompt_tokens.subspan(off, chunk), off);
            dflash2_tap_active_ = false;
            if (!logits_or) return logits_or.status();
            first_logits = std::move(*logits_or);
        } else {
            auto tr_or = forward_trunk(prompt_tokens.subspan(off, chunk), off);
            dflash2_tap_active_ = false;
            if (!tr_or) return tr_or.status();
        }
        if (in_tap_tail) {
            if (!(st = dflash2_->run_context_pass(chunk, off))) return st;
        }
        off += chunk;
    }
    trim_lsc_above(B * 2u);
    dflash2_->trim_prefill_scratch();
    if (plan_.lm_head_device) plan_.lm_head_device->trim_prefill_scratch();
    stats_.prefill_ms = t_prefill.elapsed_ms();

    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    uint32_t pos = P;

    Timer t_decode;
    int32_t anchor = sampler.sample(first_logits);
    generated.push_back(anchor);
    ++stats_.generated_tokens;
    if (on_token) on_token(anchor);
    if (cfg_.is_eos_token(anchor) || generated.size() >= max_new_tokens ||
        (gen_cancel_ && gen_cancel_->load(std::memory_order_relaxed))) {
        stats_.decode_ms = t_decode.elapsed_ms();
        return generated;
    }

    std::vector<float> block_emb(static_cast<std::size_t>(B) * H, 0.0f);
    for (uint32_t r = 1u; r < B; ++r) {
        std::memcpy(block_emb.data() + static_cast<std::size_t>(r) * H,
                    dflash2_mask_emb_.data(), static_cast<std::size_t>(H) * sizeof(float));
    }

    Device& ldev = *plan_.lm_head_device;
    auto& lsc = scratch_for(ldev);
    auto logits_buf_or = ensure_scratch(ldev, lsc.logits, static_cast<std::size_t>(B) * cfg_.vocab_size * sizeof(float));
    if (!logits_buf_or) return logits_buf_or.status();
    if (!(st = dflash2_->ensure_tap_buffer(B))) return st;

    const bool greedy = (sampler_cfg.temperature <= 0.0f);
    std::vector<int32_t> verify_tokens(B, 0);
    std::vector<Device::LogitFilterRow> lf_rows(B);
    std::vector<std::pair<int32_t, float>> row_cands;
    row_cands.reserve(Device::LogitFilterRow::kCap);
    std::vector<float> fallback_row_logits;

    auto run_verify_trunk_and_lm = [&](std::span<const int32_t> vtoks, uint32_t vpos) -> Status {
        auto trunk_or = forward_trunk(vtoks, vpos);
        if (!trunk_or) return trunk_or.status();
        Device* cur_dev = trunk_or->first;
        BufferPtr h_buf = std::move(trunk_or->second);
        const uint32_t stream_dim = cfg_.is_hc() ? (cfg_.hc_count * H) : H;
        const std::size_t all_in_bytes = static_cast<std::size_t>(B) * stream_dim * sizeof(float);
        const std::size_t all_h_bytes = static_cast<std::size_t>(B) * H * sizeof(float);
        Stream& ls = ldev.default_stream();
        Buffer* norm_in = h_buf.get();
        Status r = Status::ok();
        if (cur_dev != &ldev) {
            auto all_h_or = ensure_scratch(ldev, lsc.lm_h, all_in_bytes);
            if (!all_h_or) return all_h_or.status();
            if (!(r = transfer_buffer(*cur_dev, *h_buf, 0, ldev, **all_h_or, 0, all_in_bytes))) return r;
            norm_in = all_h_or->get();
        }
        auto fn_or = ensure_scratch(ldev, lsc.lm_norm, all_h_bytes);
        if (!fn_or) return fn_or.status();
        if (cfg_.is_hc() && cfg_.hc_static) {
            if (!(r = run_static_hc_read(ldev, *norm_in, *hc_head_read_.buf, *output_norm_.buf, **fn_or, B))) return r;
        } else if (cfg_.is_hc()) {
            if (!(r = run_hc_read(ldev, *norm_in, output_hc_, **fn_or, nullptr, B))) return r;
        } else {
            if (!(r = ldev.op_rmsnorm(ls, *norm_in, *output_norm_.buf, **fn_or,
                                      {.rows = B, .cols = H, .eps = cfg_.rms_norm_eps,
                                       .add_one = cfg_.final_norm_add_one}))) return r;
        }
        const std::size_t total_logits = static_cast<std::size_t>(B) * cfg_.vocab_size;
        auto lb_or = ensure_scratch(ldev, lsc.logits, total_logits * sizeof(float));
        if (!lb_or) return lb_or.status();
        return ldev.op_gemm(ls, **fn_or, *lm_head_.buf, **lb_or,
                            {.M = B, .N = cfg_.vocab_size, .K = H, .trans_b = true,
                             .alpha = lm_head_.tensor_scale * cfg_.output_multiplier,
                             .b_dtype = lm_head_.dtype});
    };

    auto run_verify_logits = [&](std::span<const int32_t> vtoks, uint32_t vpos) -> Status {
        dflash2_tap_active_ = true;
        dflash2_tap_row_start_ = 0u;
        Status est = run_verify_trunk_and_lm(vtoks, vpos);
        dflash2_tap_active_ = false;
        return est;
    };

    // Single-GPU CUDA Graph capture/replay (slot 1) for DFlash2 M=B verify (eliminates ~420 kernel launches/step!).
    constexpr uint32_t kDFlashVerifyGraphSlot = 1u;
    static const bool disable_df_graph = []() {
        const char* g = std::getenv("SI_NO_GRAPH");
        const char* d = std::getenv("SI_NO_DFLASH_GRAPH");
        return (g && g[0] == '1') || (d && d[0] == '1');
    }();
    const bool can_graph_verify =
        single_gpu_graph_eligible_ && !disable_df_graph &&
        (plan_.lm_head_device == plan_.embed_device) &&
        !cfg_.is_hc() && cfg_.ple_embed_dim == 0u;
    int vg_state = 0; // 0=cold, 1=warmed, 2=captured, 3=disabled
    bool vg_has_batched_argmax = false;
    BufferPtr vg_ids_pin;
    BufferPtr vg_emb_pin;
    if (can_graph_verify) {
        ldev.invalidate_decode_graph(kDFlashVerifyGraphSlot);
        if (host_tok_embd_.valid()) {
            auto pm = ldev.allocate(static_cast<std::size_t>(B) * H * sizeof(float), MemDomain::HostPinned);
            if (pm && (*pm)->host_ptr()) vg_emb_pin = std::move(*pm);
        } else {
            auto pm = ldev.allocate(static_cast<std::size_t>(B) * sizeof(int32_t), MemDomain::HostPinned);
            if (pm && (*pm)->host_ptr()) vg_ids_pin = std::move(*pm);
        }
    }
    auto pre_upload_df_ids = [&](std::span<const int32_t> vtoks) -> Status {
        auto& esc = scratch_for(ldev);
        if (host_tok_embd_.valid()) {
            const std::size_t hb = vtoks.size() * H * sizeof(float);
            auto h_or = ensure_scratch(ldev, esc.h_a, hb);
            if (!h_or) return h_or.status();
            const bool use_pin = vg_emb_pin && vg_emb_pin->host_ptr() && vg_emb_pin->size_bytes() >= hb;
            std::vector<float> tmp_emb;
            float* dst_base = use_pin ? static_cast<float*>(vg_emb_pin->host_ptr())
                                      : (tmp_emb.assign(vtoks.size() * H, 0.0f), tmp_emb.data());
            if (use_pin) std::memset(dst_base, 0, hb);
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
            for (std::size_t t = 0; t < vtoks.size(); ++t) {
                const int32_t tid = vtoks[t];
                float* dst = dst_base + t * H;
                if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                    dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes, dst, H);
                    if (escale != 1.0f) {
                        for (uint32_t d = 0u; d < H; ++d) dst[d] *= escale;
                    }
                    if (cfg_.embed_norm) {
                        float ss = 0.0f;
                        for (uint32_t d = 0u; d < H; ++d) ss += dst[d] * dst[d];
                        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(H) + cfg_.rms_norm_eps);
                        for (uint32_t d = 0u; d < H; ++d) dst[d] *= inv_rms;
                    }
                }
            }
            if (use_pin) {
                return ldev.copy_to_device_async(ldev.default_stream(), **h_or, 0, dst_base, hb);
            }
            return ldev.copy_to_device(**h_or, 0, dst_base, hb);
        }
        auto ids_or = ensure_scratch(ldev, esc.ids, vtoks.size() * sizeof(int32_t));
        if (!ids_or) return ids_or.status();
        const std::size_t nb = vtoks.size() * sizeof(int32_t);
        if (vg_ids_pin && vg_ids_pin->host_ptr() && vg_ids_pin->size_bytes() >= nb) {
            std::memcpy(vg_ids_pin->host_ptr(), vtoks.data(), nb);
            return ldev.copy_to_device_async(ldev.default_stream(), **ids_or, 0, vg_ids_pin->host_ptr(), nb);
        }
        return ldev.copy_to_device(**ids_or, 0, vtoks.data(), nb);
    };

    while (generated.size() < max_new_tokens) {
        if (gen_cancel_ && gen_cancel_->load(std::memory_order_relaxed)) break;

        if (pos + B > kv_cache_.max_seq_len()) {
            int32_t one[1] = {anchor};
            auto l_or = forward(one, pos);
            if (!l_or) return l_or.status();
            anchor = sampler.sample(*l_or);
            ++pos;
            generated.push_back(anchor);
            ++stats_.generated_tokens;
            if (on_token) on_token(anchor);
            if (cfg_.is_eos_token(anchor)) break;
            continue;
        }

        if (!(st = lookup_raw_embedding_host(anchor, block_emb.data()))) return st;
        if (dfcfg.input_embedding_scale != 1.0f) {
            const float sc = dfcfg.input_embedding_scale;
            for (uint32_t d = 0u; d < H; ++d) block_emb[d] *= sc;
        }
        if (df_emb_norm) {
            float ss = 0.0f;
            for (uint32_t d = 0u; d < H; ++d) ss += block_emb[d] * block_emb[d];
            const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(H) + cfg_.rms_norm_eps);
            for (uint32_t d = 0u; d < H; ++d) block_emb[d] *= inv_rms;
        }

        auto draft_or = dflash2_->draft_block(anchor, pos, block_emb.data(),
                                              *lm_head_.buf, lm_head_.dtype,
                                              **logits_buf_or, lm_head_.tensor_scale * cfg_.output_multiplier);
        if (!draft_or) return draft_or.status();
        const auto& draft = *draft_or;

        verify_tokens[0] = anchor;
        for (uint32_t i = 0u; i < S; ++i) verify_tokens[i + 1u] = draft[i];

        const auto tv0 = std::chrono::steady_clock::now();
        bool ran_verify_graph = false;
        if (can_graph_verify && vg_state == 2) {
            if (!(st = kv_cache_.ensure_blocks_for(pos + B))) return st;
            if (!(st = pre_upload_df_ids(verify_tokens))) return st;
            if (ldev.launch_decode_graph(pos, kDFlashVerifyGraphSlot).is_ok()) {
                kv_cache_.advance(B);
                ran_verify_graph = true;
            } else {
                vg_state = 1;
                vg_has_batched_argmax = false;
            }
        }
        if (!ran_verify_graph && can_graph_verify && vg_state == 1) {
            if (!(st = kv_cache_.ensure_blocks_for(kv_cache_.max_seq_len()))) return st;
            if (!(st = pre_upload_df_ids(verify_tokens))) return st;
            if (ldev.begin_decode_graph_capture(pos, kDFlashVerifyGraphSlot).is_ok()) {
                pre_uploaded_decode_ = true;
                Status cap_st = run_verify_logits(verify_tokens, pos);
                bool argmax_ok = false;
                if (cap_st.is_ok() && greedy) {
                    argmax_ok = ldev.op_argmax_batch_launch(ldev.default_stream(), *lsc.logits, B, cfg_.vocab_size).is_ok();
                }
                pre_uploaded_decode_ = false;
                Status end_st = ldev.end_decode_graph_capture(kDFlashVerifyGraphSlot);
                if (cap_st.is_ok() && end_st.is_ok()) {
                    vg_state = 2;
                    vg_has_batched_argmax = argmax_ok;
                    SI_LOG_INFO("DFlash2 Verify CUDA graph captured (slot=%u, B=%u, pos=%u, argmax=%d)",
                                kDFlashVerifyGraphSlot, B, pos, argmax_ok ? 1 : 0);
                    if (!(st = ldev.launch_decode_graph(pos, kDFlashVerifyGraphSlot))) return st;
                    ran_verify_graph = true;
                } else {
                    vg_state = 3;
                    vg_has_batched_argmax = false;
                    ldev.invalidate_decode_graph(kDFlashVerifyGraphSlot);
                    SI_LOG_DEBUG("DFlash2 Verify CUDA graph capture skipped: %s / %s",
                                 cap_st.to_string().c_str(), end_st.to_string().c_str());
                    if (cap_st.is_ok()) kv_cache_.truncate(pos);
                }
            } else {
                vg_state = 3;
            }
        }
        if (!ran_verify_graph) {
            if (can_graph_verify && vg_state == 0) {
                if (!(st = pre_upload_df_ids(verify_tokens))) return st;
                pre_uploaded_decode_ = true;
                st = run_verify_logits(verify_tokens, pos);
                pre_uploaded_decode_ = false;
                if (!st) return st;
                vg_state = 1;
            } else {
                if (!(st = run_verify_logits(verify_tokens, pos))) return st;
            }
        }
        uint32_t accepted = 0u;
        int32_t next_anchor = 0;

        if (greedy) {
            Stream& ls = ldev.default_stream();
            std::vector<int32_t> pred;
            if (ran_verify_graph && vg_has_batched_argmax) {
                pred.resize(B, 0);
                if (!ldev.read_argmax_results(ls, pred.data(), B).is_ok()) {
                    pred.clear();
                }
            }
            if (pred.empty()) {
                auto pred_or = ldev.op_argmax_rows(ls, *lsc.logits, B, cfg_.vocab_size);
                if (pred_or) pred = std::move(*pred_or);
            }
            if (!pred.empty()) {
            } else {
                const std::size_t total_logits = static_cast<std::size_t>(B) * cfg_.vocab_size;
                std::vector<float> flat(total_logits);
                if (!(st = ldev.copy_from_device(flat.data(), *lsc.logits, 0, total_logits * sizeof(float)))) return st;
                pred.resize(B, 0);
                for (uint32_t t = 0u; t < B; ++t) {
                    const float* row = flat.data() + static_cast<std::size_t>(t) * cfg_.vocab_size;
                    int32_t bi = 0;
                    float bv = -std::numeric_limits<float>::infinity();
                    for (uint32_t v = 0u; v < cfg_.vocab_size; ++v) {
                        if (row[v] > bv) { bv = row[v]; bi = static_cast<int32_t>(v); }
                    }
                    pred[t] = bi;
                }
            }
            while (accepted < S && pred[accepted] == draft[accepted]) ++accepted;
            next_anchor = pred[accepted];
        } else {
            Stream& ls = ldev.default_stream();
            const float softcap = cfg_.final_logit_softcapping;
            const auto& scfg = sampler.config();
            const float temp = scfg.temperature;
            const float inv_t = (temp > 1e-6f) ? (1.0f / temp) : 1.0f;
            const float tail_delta = 16.5f * temp;
            float keep_delta = tail_delta;
            if (scfg.min_p > 0.0f) {
                keep_delta = std::min(tail_delta, -temp * std::log(scfg.min_p) + 1e-3f);
            } else if (scfg.top_k > 0u) {
                keep_delta = std::min(tail_delta, 8.0f * temp);
            }

            bool gpu_filtered = false;
            if (B <= 16u && temp > 1e-6f) {
                Status fl = ldev.op_logit_filter_batch_launch(
                    ls, *lsc.logits, B, cfg_.vocab_size, inv_t, keep_delta, tail_delta, softcap);
                if (fl && ldev.op_logit_filter_batch_read(ls, B, lf_rows.data()).is_ok()) {
                    gpu_filtered = true;
                }
            }

            bool rejected = false;
            for (uint32_t i = 0u; i <= S; ++i) {
                bool row_ok = false;
                if (gpu_filtered) {
                    const auto& f = lf_rows[i];
                    if (f.count > 0u && f.count <= Device::LogitFilterRow::kCap &&
                        std::isfinite(f.max_val) && f.max_val > -3.0e+38f && f.sum_exp > 0.0f) {
                        const bool enough = (scfg.min_p > 0.0f) || (scfg.top_k == 0u) || (f.count >= scfg.top_k);
                        if (enough) {
                            row_cands.clear();
                            for (uint32_t k = 0u; k < f.count; ++k) {
                                row_cands.emplace_back(f.ids[k], f.vals[k]);
                            }
                            row_ok = true;
                            if (i < S) {
                                auto [ok, tok] = sampler.verify_speculative_from_candidates(
                                    row_cands, f.max_val, f.sum_exp, draft[i]);
                                if (ok) {
                                    ++accepted;
                                } else {
                                    next_anchor = tok;
                                    rejected = true;
                                    break;
                                }
                            } else {
                                next_anchor = sampler.sample_from_candidates(row_cands, f.max_val, f.sum_exp);
                            }
                        }
                    }
                }
                if (!row_ok) {
                    if (fallback_row_logits.size() != cfg_.vocab_size) {
                        fallback_row_logits.resize(cfg_.vocab_size);
                    }
                    const std::size_t row_off = static_cast<std::size_t>(i) * cfg_.vocab_size * sizeof(float);
                    if (!(st = ldev.copy_from_device(fallback_row_logits.data(), *lsc.logits,
                                                     row_off, static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float)))) {
                        return st;
                    }
                    if (softcap > 0.0f) {
                        for (float& v : fallback_row_logits) v = softcap * std::tanh(v / softcap);
                    }
                    if (i < S) {
                        auto [ok, tok] = sampler.verify_speculative_token(fallback_row_logits, draft[i]);
                        if (ok) {
                            ++accepted;
                        } else {
                            next_anchor = tok;
                            rejected = true;
                            break;
                        }
                    } else {
                        next_anchor = sampler.sample(fallback_row_logits);
                    }
                }
            }
            (void)rejected;
        }
        if (prof_df) {
            dflash2_->stats().verify_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        }

        auto& ds = dflash2_->stats();
        ++ds.steps;
        ds.proposed += S;
        ds.accepted += accepted;
        ++ds.bonus;

        const uint32_t n_commit = accepted + 1u;
        truncate_kv(pos + n_commit);

        bool done = false;
        for (uint32_t i = 0u; i < accepted && generated.size() < max_new_tokens; ++i) {
            const int32_t tok = draft[i];
            generated.push_back(tok);
            ++stats_.generated_tokens;
            if (on_token) on_token(tok);
            if (cfg_.is_eos_token(tok)) { done = true; break; }
            if (gen_cancel_ && gen_cancel_->load(std::memory_order_relaxed)) { done = true; break; }
        }
        if (!done && generated.size() < max_new_tokens) {
            generated.push_back(next_anchor);
            ++stats_.generated_tokens;
            if (on_token) on_token(next_anchor);
            if (cfg_.is_eos_token(next_anchor)) done = true;
        }
        if (done || generated.size() >= max_new_tokens) break;

        if (!(st = dflash2_->run_context_pass(n_commit, pos))) return st;
        pos += n_commit;
        anchor = next_anchor;
    }

    stats_.decode_ms = t_decode.elapsed_ms();
    return generated;
}

} // namespace si
