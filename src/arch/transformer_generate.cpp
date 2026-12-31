#include "arch/transformer.h"
#include "arch/arch_utils.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "core/log.h"
#include "core/timer.h"
#include "smoothinfer/quant.h"

namespace si {

StatusOr<int32_t> TransformerModel::forward_decode_greedy_fast(int32_t token, uint32_t pos_offset) {
    if (decode_graph_state_ != DecodeGraphState::Captured || !single_gpu_graph_eligible_ ||
        !cvecs_.empty() || active_lora_ != nullptr) {
        return Status::unimplemented("greedy fast path not ready");
    }
    Device& dev = *plan_.embed_device;
    auto& esc = scratch_for(dev);
    if (!esc.logits) return Status::unimplemented("logits scratch missing");

    const uint32_t H = cfg_.hidden_size;
    const std::size_t h_bytes = static_cast<std::size_t>(H) * sizeof(float);
    Status st = Status::ok();
    int32_t one[1] = {token};

    if (host_tok_embd_.valid()) {
        std::vector<float> emb_host(H, 0.0f);
        if (token >= 0 && static_cast<uint64_t>(token) < host_tok_embd_.num_rows) {
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(token) * host_tok_embd_.row_bytes, emb_host.data(), H);
            const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
            if (escale != 1.0f) {
                for (uint32_t d = 0; d < H; ++d) emb_host[d] *= escale;
            }
            if (cfg_.embed_norm) {
                float ss = 0.0f;
                for (uint32_t d = 0; d < H; ++d) ss += emb_host[d] * emb_host[d];
                const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(H) + cfg_.rms_norm_eps);
                for (uint32_t d = 0; d < H; ++d) emb_host[d] *= inv_rms;
            }
        }
        if (!(st = dev.copy_to_device_async(dev.default_stream(), *esc.h_a, 0, emb_host.data(), h_bytes))) return st;
    } else if (esc.ids && esc.ids->host_ptr()) {
        *static_cast<int32_t*>(esc.ids->host_ptr()) = token;
        std::atomic_thread_fence(std::memory_order_release);
    } else {
        if (!(st = dev.copy_to_device_async(dev.default_stream(), *esc.ids, 0, one, sizeof(int32_t)))) return st;
    }

    if (ple_layer_count_ == 1u && ple_table_.valid()) {
        const uint32_t ple_ed = ple_state_.embed_dim();
        const std::size_t ple_bytes = static_cast<std::size_t>(ple_ed) * sizeof(float);
        std::vector<float> ple_emb_h(ple_ed, 0.0f);
        ple_hash_and_gather_f32(ple_state_, ple_table_, std::span<const int32_t>(one, 1),
                                cfg_.ple_layer_multipliers, cfg_.ple_head_vocab_sizes,
                                cfg_.ple_head_offsets, ple_emb_h.data());
        if (!(st = dev.copy_to_device_async(dev.default_stream(), *esc.ple_emb, 0, ple_emb_h.data(), ple_bytes))) return st;
    }
    if (cfg_.gemma4_ple_dim > 0u && ple_table_.valid() && g4_ple_model_proj_.buf && g4_ple_proj_norm_.buf) {
        const uint32_t total_pd = cfg_.num_layers * cfg_.gemma4_ple_dim;
        const std::size_t ple_bytes = static_cast<std::size_t>(total_pd) * sizeof(float);
        std::vector<float> ptok_h(total_pd, 0.0f);
        if (token >= 0 && static_cast<uint64_t>(token) < ple_table_.num_rows) {
            const auto* tb = static_cast<const uint8_t*>(ple_table_.data);
            dequantize_row(ple_table_.dtype, tb + static_cast<uint64_t>(token) * ple_table_.row_bytes, ptok_h.data(), total_pd);
            const float tok_scale = std::sqrt(static_cast<float>(cfg_.gemma4_ple_dim)) / std::sqrt(2.0f);
            for (uint32_t i = 0; i < total_pd; ++i) ptok_h[i] *= tok_scale;
        }
        if (!(st = dev.copy_to_device(*esc.g4_ple_tok, 0, ptok_h.data(), ple_bytes))) return st;
    }

    if (!(st = kv_cache_.ensure_blocks_for(pos_offset + 1u))) return st;
    if (!(st = dev.launch_decode_graph(pos_offset))) return st;
    kv_cache_.advance(1u);
    if (cached_prefix_tokens_.size() == pos_offset) {
        cached_prefix_tokens_.push_back(token);
    }
    if (cfg_.is_moe()) {
        stats_.moe_expert_dispatches += static_cast<uint64_t>(cfg_.num_layers) * cfg_.num_experts_per_tok;
    }
    if (single_gpu_argmax_batched_) {
        int32_t tok = 0;
        float val = 0.0f;
        st = dev.op_argmax_batch_read(dev.default_stream(), 1u, &tok, &val);
        if (st.is_ok()) return tok;
        if (st.code() != StatusCode::Unimplemented) return st;
        // Graph already executed & mutated KV/recurrent state: fall back to op_argmax on esc.logits rather than re-running forward()!
        single_gpu_argmax_batched_ = false;
    }
    return dev.op_argmax(dev.default_stream(), *esc.logits, effective_vocab_size());
}

StatusOr<std::vector<float>> TransformerModel::lookup_embeddings(std::span<const int32_t> tokens) {
    if (tokens.empty()) return std::vector<float>{};
    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
    if (host_tok_embd_.valid()) {
        std::vector<float> out(static_cast<std::size_t>(seq_q) * H, 0.0f);
        const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
        for (uint32_t t = 0u; t < seq_q; ++t) {
            const int32_t tid = tokens[t];
            float* dst = out.data() + static_cast<std::size_t>(t) * H;
            if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes, dst, H);
                const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
                if (escale != 1.0f) {
                    for (uint32_t d = 0u; d < H; ++d) dst[d] *= escale;
                }
            }
        }
        return out;
    }
    Device* dev = plan_.embed_device;
    auto ids_or = dev->allocate(tokens.size() * sizeof(int32_t), MemDomain::DeviceLocal);
    if (!ids_or) return ids_or.status();
    Status st = dev->copy_to_device(**ids_or, 0, tokens.data(), tokens.size() * sizeof(int32_t));
    if (!st) return st;

    auto h_or = dev->allocate(static_cast<std::size_t>(seq_q) * H * sizeof(float), MemDomain::DeviceLocal);
    if (!h_or) return h_or.status();
    st = dev->op_embedding(dev->default_stream(), *token_embd_.buf, **ids_or, **h_or,
                           EmbeddingParams{
                               .tokens = seq_q, .hidden_dim = H, .vocab_size = cfg_.vocab_size,
                               .weight_dtype = token_embd_.dtype, .scale = token_embd_.tensor_scale * cfg_.embedding_scale,
                           });
    if (!st) return st;
    std::vector<float> out(static_cast<std::size_t>(seq_q) * H);
    st = dev->copy_from_device(out.data(), **h_or, 0, out.size() * sizeof(float));
    if (!st) return st;
    return out;
}

StatusOr<std::vector<float>> TransformerModel::forward_embeddings_with_tokens(
    std::span<const float> embeddings,
    std::span<const int32_t> tokens,
    uint32_t pos_offset) {
    const uint32_t H = cfg_.hidden_size;
    if (embeddings.empty() || H == 0 || (embeddings.size() % H) != 0) {
        return Status::invalid_argument("forward_embeddings_with_tokens() requires non-empty multiple of hidden_size");
    }
    const uint32_t seq_q = static_cast<uint32_t>(embeddings.size() / H);
    Device* cur_dev = plan_.embed_device;
    auto h_or = cur_dev->allocate(embeddings.size() * sizeof(float), MemDomain::DeviceLocal);
    if (!h_or) return h_or.status();
    Status st = cur_dev->copy_to_device(**h_or, 0, embeddings.data(), (*h_or)->size_bytes());
    if (!st) return st;

    auto trunk_or = forward_trunk_from_embeddings(cur_dev, std::move(*h_or), seq_q, pos_offset, tokens);
    if (!trunk_or) return trunk_or.status();
    return run_lm_head_last(trunk_or->first, *trunk_or->second, seq_q);
}

StatusOr<std::vector<float>> TransformerModel::forward_embeddings(
    std::span<const float> embeddings, uint32_t pos_offset) {
    return forward_embeddings_with_tokens(embeddings, {}, pos_offset);
}

StatusOr<TransformerModel::MultimodalPrompt> TransformerModel::prepare_multimodal_prompt(
    std::string_view prompt_text,
    const std::vector<RgbImage>& images,
    bool add_bos,
    const std::vector<AudioClip>& audios,
    const std::vector<std::vector<RgbImage>>& videos) {
    const uint32_t H = cfg_.hidden_size;
    const bool need_vision = !images.empty() || !videos.empty();
    const bool need_audio = !audios.empty();
    if (need_vision && !vision_encoder_) {
        return Status::invalid_argument("Model has no VisionEncoder attached");
    }
    if (need_audio && !audio_encoder_) {
        return Status::invalid_argument("Model has no AudioEncoder attached");
    }
    if (need_vision) {
        const auto& vcfg = vision_encoder_->config();
        if (vcfg.projection_dim > 0u && vcfg.projection_dim != H) {
            return Status::invalid_argument("VisionEncoder projection_dim (" + std::to_string(vcfg.projection_dim) +
                                            ") does not match LLM hidden_size (" + std::to_string(H) + ")");
        }
    }
    if (need_audio) {
        const auto& acfg = audio_encoder_->config();
        if (acfg.projection_dim > 0u && acfg.projection_dim != H) {
            return Status::invalid_argument("AudioEncoder projection_dim (" + std::to_string(acfg.projection_dim) +
                                            ") does not match LLM hidden_size (" + std::to_string(H) + ")");
        }
    }

    auto resolve_tok = [&](int32_t c_id, int32_t cfg_id, std::initializer_list<std::string_view> names) -> int32_t {
        if (c_id >= 0 && static_cast<uint32_t>(c_id) < cfg_.vocab_size) return c_id;
        if (cfg_id >= 0 && static_cast<uint32_t>(cfg_id) < cfg_.vocab_size) return cfg_id;
        if (tokenizer_.valid()) {
            for (std::string_view nm : names) {
                const int32_t id = tokenizer_.token_to_id(nm);
                if (id >= 0 && static_cast<uint32_t>(id) < cfg_.vocab_size) return id;
            }
        }
        return -1;
    };

    const VisionConfig empty_vcfg{};
    const AudioConfig empty_acfg{};
    const VisionConfig& vcfg = vision_encoder_ ? vision_encoder_->config() : empty_vcfg;
    const AudioConfig& acfg = audio_encoder_ ? audio_encoder_->config() : empty_acfg;

    const int32_t img_tok = resolve_tok(vcfg.image_token_id, cfg_.vision.image_token_id,
                                        {"[IMG]", "<|image_pad|>", "<|image|>", "<image_soft_token>", "<|vision_pad|>"});
    const int32_t vid_tok = resolve_tok(-1, -1, {"<|video_pad|>", "<|video|>"});
    const int32_t brk_tok = resolve_tok(vcfg.image_break_token_id, cfg_.vision.image_break_token_id, {"[IMG_BREAK]"});
    const int32_t end_tok = resolve_tok(vcfg.image_end_token_id, cfg_.vision.image_end_token_id, {"[IMG_END]"});
    const int32_t vs_tok  = resolve_tok(vcfg.vision_start_token_id, cfg_.vision.vision_start_token_id,
                                        {"<|vision_start|>", "<|image>", "<start_of_image>"});
    const int32_t ve_tok  = resolve_tok(vcfg.vision_end_token_id, cfg_.vision.vision_end_token_id,
                                        {"<|vision_end|>", "<image|>", "<end_of_image>"});
    const int32_t boa_tok = resolve_tok(acfg.boa_token_id, cfg_.audio.boa_token_id,
                                        {"<|audio>", "<start_of_audio>", "<|audio_start|>"});
    const int32_t aud_tok = resolve_tok(acfg.audio_token_id, cfg_.audio.audio_token_id,
                                        {"<|audio|>", "<audio_soft_token>", "<|AUDIO|>"});
    const int32_t eoa_tok = resolve_tok(acfg.eoa_token_id, cfg_.audio.eoa_token_id,
                                        {"<audio|>", "<end_of_audio>", "<|audio_end|>"});

    MultimodalPrompt out;
    auto append_token_ids = [&](std::span<const int32_t> tids) -> Status {
        if (tids.empty()) return Status::ok();
        auto emb_or = lookup_embeddings(tids);
        if (!emb_or) return emb_or.status();
        out.embeddings.insert(out.embeddings.end(), emb_or->begin(), emb_or->end());
        out.tokens.insert(out.tokens.end(), tids.begin(), tids.end());
        return Status::ok();
    };
    auto append_single_tok = [&](int32_t tid) -> Status {
        if (tid < 0) return Status::ok();
        return append_token_ids(std::span<const int32_t>(&tid, 1));
    };
    auto append_text = [&](std::string_view sv, bool bos) -> Status {
        if (sv.empty() && !bos) return Status::ok();
        std::vector<int32_t> ids;
        if (tokenizer_.valid()) {
            ids = tokenizer_.encode(sv, bos);
        } else if (bos && cfg_.vocab_size > 0u) {
            ids.push_back(std::clamp<int32_t>(cfg_.bos_token_id, 0, static_cast<int32_t>(cfg_.vocab_size - 1u)));
        }
        return append_token_ids(ids);
    };
    auto splice_encoded_visual = [&](const EncodedImage& enc, bool is_video) -> Status {
        const int32_t fill_tok = is_video
            ? ((vid_tok >= 0) ? vid_tok : ((img_tok >= 0) ? img_tok : 0))
            : ((img_tok >= 0) ? img_tok : 0);
        uint32_t& counter = is_video ? out.video_tokens : out.vision_tokens;

        if (vcfg.family == ModelConfig::VisionFamily::Pixtral) {
            const uint32_t gh = (enc.grid_h > 0u) ? enc.grid_h : 1u;
            const uint32_t gw = (enc.grid_w > 0u) ? enc.grid_w : enc.num_tokens;
            for (uint32_t r = 0u; r < gh; ++r) {
                const std::size_t row_off = static_cast<std::size_t>(r) * gw * H;
                const std::size_t row_cnt = std::min<std::size_t>(gw, enc.num_tokens - std::min(enc.num_tokens, r * gw));
                out.embeddings.insert(out.embeddings.end(),
                                      enc.embeddings.begin() + row_off,
                                      enc.embeddings.begin() + row_off + row_cnt * H);
                out.tokens.insert(out.tokens.end(), row_cnt, fill_tok);
                counter += static_cast<uint32_t>(row_cnt);
                if (r + 1u < gh) {
                    Status st = append_single_tok(brk_tok);
                    if (!st) return st;
                } else {
                    Status st = append_single_tok(end_tok);
                    if (!st) return st;
                }
            }
        } else if (vcfg.family == ModelConfig::VisionFamily::Clip ||
                   vcfg.family == ModelConfig::VisionFamily::DeepSeek4V) {
            out.embeddings.insert(out.embeddings.end(), enc.embeddings.begin(), enc.embeddings.end());
            out.tokens.insert(out.tokens.end(), enc.num_tokens, fill_tok);
            counter += enc.num_tokens;
        } else {
            Status st = append_single_tok(vs_tok);
            if (!st) return st;
            out.embeddings.insert(out.embeddings.end(), enc.embeddings.begin(), enc.embeddings.end());
            out.tokens.insert(out.tokens.end(), enc.num_tokens, fill_tok);
            counter += enc.num_tokens;
            if (!(st = append_single_tok(ve_tok))) return st;
        }
        return Status::ok();
    };
    auto append_image = [&](const RgbImage& img) -> Status {
        auto enc_or = vision_encoder_->encode_image(img);
        if (!enc_or) return enc_or.status();
        return splice_encoded_visual(*enc_or, false);
    };
    auto append_video = [&](const std::vector<RgbImage>& frames) -> Status {
        if (frames.empty()) return Status::invalid_argument("Empty video frame sequence");
        if (vcfg.temporal_patch_size < 2u) {
            // Image-native encoders (Gemma4Unified, Pixtral, MuseGlimmer, Llama4, DeepSeek4V, InternVL, SigLIP, CLIP):
            // wrap each frame with its own vision delimiter so the LLM distinguishes individual frames.
            for (const auto& f : frames) {
                auto enc_or = vision_encoder_->encode_image(f);
                if (!enc_or) return enc_or.status();
                Status st = splice_encoded_visual(*enc_or, true);
                if (!st) return st;
            }
            return Status::ok();
        }
        auto enc_or = vision_encoder_->encode_video(frames);
        if (!enc_or) return enc_or.status();
        return splice_encoded_visual(*enc_or, true);
    };
    auto append_audio = [&](const AudioClip& clip) -> Status {
        auto enc_or = audio_encoder_->encode_audio(clip);
        if (!enc_or) return enc_or.status();
        const auto& enc = *enc_or;
        const int32_t fill_tok = (aud_tok >= 0) ? aud_tok : 0;
        Status st = append_single_tok(boa_tok);
        if (!st) return st;
        out.embeddings.insert(out.embeddings.end(), enc.embeddings.begin(), enc.embeddings.end());
        out.tokens.insert(out.tokens.end(), enc.num_tokens, fill_tok);
        out.audio_tokens += enc.num_tokens;
        return append_single_tok(eoa_tok);
    };

    // Scan prompt_text for "<image>", "<audio>", and "<video>" markers in order
    enum class MarkerKind { None, Image, Audio, Video };
    static constexpr std::string_view kImgM = "<image>";
    static constexpr std::string_view kAudM = "<audio>";
    static constexpr std::string_view kVidM = "<video>";

    struct Chunk { std::string_view text; MarkerKind after = MarkerKind::None; };
    std::vector<Chunk> chunks;
    std::size_t pos = 0;
    bool has_markers = false;
    while (pos <= prompt_text.size()) {
        const std::size_t hi = prompt_text.find(kImgM, pos);
        const std::size_t ha = prompt_text.find(kAudM, pos);
        const std::size_t hv = prompt_text.find(kVidM, pos);
        std::size_t best = std::string_view::npos;
        MarkerKind kind = MarkerKind::None;
        std::size_t mlen = 0;
        if (hi < best) { best = hi; kind = MarkerKind::Image; mlen = kImgM.size(); }
        if (ha < best) { best = ha; kind = MarkerKind::Audio; mlen = kAudM.size(); }
        if (hv < best) { best = hv; kind = MarkerKind::Video; mlen = kVidM.size(); }
        if (best == std::string_view::npos) {
            chunks.push_back({prompt_text.substr(pos), MarkerKind::None});
            break;
        }
        has_markers = true;
        chunks.push_back({prompt_text.substr(pos, best - pos), kind});
        pos = best + mlen;
    }

    if (!has_markers) {
        if (add_bos && cfg_.bos_token_id >= 0 && tokenizer_.valid()) {
            Status st = append_single_tok(cfg_.bos_token_id);
            if (!st) return st;
        }
        for (const auto& img : images) { Status st = append_image(img); if (!st) return st; }
        for (const auto& vid : videos) { Status st = append_video(vid); if (!st) return st; }
        for (const auto& aud : audios) { Status st = append_audio(aud); if (!st) return st; }
        Status st = append_text(prompt_text, false);
        if (!st) return st;
    } else {
        std::size_t img_i = 0, aud_i = 0, vid_i = 0;
        for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
            Status st = append_text(chunks[ci].text, (ci == 0u) && add_bos);
            if (!st) return st;
            if (chunks[ci].after == MarkerKind::Image && img_i < images.size()) {
                if (!(st = append_image(images[img_i++]))) return st;
            } else if (chunks[ci].after == MarkerKind::Audio && aud_i < audios.size()) {
                if (!(st = append_audio(audios[aud_i++]))) return st;
            } else if (chunks[ci].after == MarkerKind::Video && vid_i < videos.size()) {
                if (!(st = append_video(videos[vid_i++]))) return st;
            }
        }
        while (img_i < images.size()) { Status st = append_image(images[img_i++]); if (!st) return st; }
        while (vid_i < videos.size()) { Status st = append_video(videos[vid_i++]); if (!st) return st; }
        while (aud_i < audios.size()) { Status st = append_audio(audios[aud_i++]); if (!st) return st; }
    }

    out.total_tokens = static_cast<uint32_t>(out.tokens.size());
    if (out.total_tokens == 0u) {
        return Status::invalid_argument("prepare_multimodal_prompt() produced zero tokens");
    }
    return out;
}

StatusOr<BufferPtr> TransformerModel::forward_logits_device_batch(
    std::span<const int32_t> tokens, uint32_t pos_offset) {
    auto trunk_or = forward_trunk(tokens, pos_offset);
    if (!trunk_or) return trunk_or.status();
    Device* cur_dev = trunk_or->first;
    BufferPtr h_buf = std::move(trunk_or->second);

    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const uint32_t H = cfg_.hidden_size;
    const uint32_t stream_dim = cfg_.is_hc() ? (cfg_.hc_count * H) : H;
    const std::size_t all_in_bytes = static_cast<std::size_t>(seq_q) * stream_dim * sizeof(float);
    const std::size_t all_h_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);

    Device& ldev = *plan_.lm_head_device;
    Stream& ls = ldev.default_stream();
    auto& lsc = scratch_for(ldev);

    Buffer* norm_in = h_buf.get();
    Status st = Status::ok();
    if (cur_dev != &ldev) {
        auto all_h_or = ensure_scratch(ldev, lsc.lm_h, all_in_bytes);
        if (!all_h_or) return all_h_or.status();
        st = transfer_buffer(*cur_dev, *h_buf, 0, ldev, **all_h_or, 0, all_in_bytes);
        if (!st) return st;
        norm_in = all_h_or->get();
    }

    auto final_norm_or = ensure_scratch(ldev, lsc.lm_norm, all_h_bytes);
    if (!final_norm_or) return final_norm_or.status();
    if (cfg_.is_hc() && cfg_.hc_static) {
        if (!(st = run_static_hc_read(ldev, *norm_in, *hc_head_read_.buf, *output_norm_.buf, **final_norm_or, seq_q))) return st;
    } else if (cfg_.is_hc()) {
        if (!(st = run_hc_read(ldev, *norm_in, output_hc_, **final_norm_or, nullptr, seq_q))) return st;
    } else {
        if (!(st = ldev.op_rmsnorm(ls, *norm_in, *output_norm_.buf, **final_norm_or,
                                   {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps,
                                    .add_one = cfg_.final_norm_add_one}))) return st;
    }

    const std::size_t total_logits = static_cast<std::size_t>(seq_q) * cfg_.vocab_size;
    auto logits_buf_or = ensure_scratch(ldev, lsc.logits, total_logits * sizeof(float));
    if (!logits_buf_or) return logits_buf_or.status();
    if (!(st = ldev.op_gemm(ls, **final_norm_or, *lm_head_.buf, **logits_buf_or,
                            make_gemm_params(lm_head_, seq_q, cfg_.vocab_size, H, false, 0.0f, 0u, 0u, 0u, cfg_.output_multiplier, QsGemmRole::LmHead)))) return st;
    record_gemm_telemetry(ldev, lm_head_, seq_q);
    return *logits_buf_or;
}

StatusOr<std::vector<int32_t>> TransformerModel::forward_greedy_batch(
    std::span<const int32_t> tokens, uint32_t pos_offset) {
    auto logits_buf_or = forward_logits_device_batch(tokens, pos_offset);
    if (!logits_buf_or) return logits_buf_or.status();

    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const std::size_t total_logits = static_cast<std::size_t>(seq_q) * cfg_.vocab_size;
    Device& ldev = *plan_.lm_head_device;
    Stream& ls = ldev.default_stream();
    Status st = Status::ok();

    // Fast path: on-device batched argmax (returns 4 bytes/row instead of MBs of logits!).
    // Note: tanh softcapping is strictly monotonic, so argmax is invariant under softcapping.
    auto fast_ids = ldev.op_argmax_rows(ls, **logits_buf_or, seq_q, cfg_.vocab_size);
    if (fast_ids) return fast_ids;

    // Fallback for backends without op_argmax_rows (e.g. CPU -> already zero-copy host_ptr!).
    const float* lptr = static_cast<const float*>((*logits_buf_or)->host_ptr());
    std::vector<float> flat;
    if (!lptr) {
        flat.resize(total_logits);
        if (!(st = ldev.copy_from_device(flat.data(), **logits_buf_or, 0, total_logits * sizeof(float)))) return st;
        lptr = flat.data();
    } else {
        if (!(st = ldev.synchronize())) return st;
    }
    std::vector<int32_t> ids(seq_q, 0);
    for (uint32_t t = 0; t < seq_q; ++t) {
        const float* row = lptr + static_cast<std::size_t>(t) * cfg_.vocab_size;
        int32_t best_i = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0; v < cfg_.vocab_size; ++v) {
            if (row[v] > best_v) { best_v = row[v]; best_i = static_cast<int32_t>(v); }
        }
        ids[t] = best_i;
    }
    return ids;
}

StatusOr<std::vector<std::vector<float>>> TransformerModel::forward_logits_batch(
    std::span<const int32_t> tokens, uint32_t pos_offset) {
    if (tp_full_active_) {
        return forward_logits_batch_tp2(tokens, pos_offset);
    }
    auto logits_buf_or = forward_logits_device_batch(tokens, pos_offset);
    if (!logits_buf_or) return logits_buf_or.status();

    const uint32_t seq_q = static_cast<uint32_t>(tokens.size());
    const std::size_t total_logits = static_cast<std::size_t>(seq_q) * cfg_.vocab_size;
    Device& ldev = *plan_.lm_head_device;
    Status st = Status::ok();

    std::vector<float> flat(total_logits);
    if (!(st = ldev.copy_from_device(flat.data(), **logits_buf_or, 0, total_logits * sizeof(float)))) {
        return st;
    }
    if (cfg_.final_logit_softcapping > 0.0f) {
        const float cap = cfg_.final_logit_softcapping;
        for (float& v : flat) v = cap * std::tanh(v / cap);
    }

    std::vector<std::vector<float>> out(seq_q, std::vector<float>(cfg_.vocab_size));
    for (uint32_t t = 0; t < seq_q; ++t) {
        std::memcpy(out[t].data(), flat.data() + static_cast<std::size_t>(t) * cfg_.vocab_size,
                    cfg_.vocab_size * sizeof(float));
    }
    return out;
}

StatusOr<std::vector<float>> TransformerModel::forward_prefill_cached(
    std::span<const int32_t> prompt_tokens, uint32_t* out_reused_tokens) {
    if (prompt_tokens.empty()) {
        return Status::invalid_argument("forward_prefill_cached() requires >= 1 token");
    }

    // Compute longest common prefix with resident KV cache (leave >= 1 token to emit logits).
    uint32_t lcp = 0;
    const std::size_t max_lcp = std::min(cached_prefix_tokens_.size(), prompt_tokens.size() - 1);
    while (lcp < max_lcp && cached_prefix_tokens_[lcp] == prompt_tokens[lcp]) {
        ++lcp;
    }

    // Hybrid recurrent models (GDN/GDP/PLE) cannot rewind recurrent states to an arbitrary
    // midpoint without a saved checkpoint: reuse only on exact append-only match, else reset.
    if (has_recurrent_state() && lcp < cached_prefix_tokens_.size()) {
        lcp = 0;
        reset_recurrent_state();
    }

    kv_cache_.truncate(lcp);
    cached_prefix_tokens_.resize(lcp);

    if (lcp > 0) {
        ++stats_.prefix_cache_hits;
        stats_.prefix_cache_tokens_saved += lcp;
    }
    if (out_reused_tokens) *out_reused_tokens = lcp;

    auto suffix = prompt_tokens.subspan(lcp);
    auto logits_or = forward(suffix, lcp);
    if (!logits_or) return logits_or;

    cached_prefix_tokens_.insert(cached_prefix_tokens_.end(), suffix.begin(), suffix.end());
    return logits_or;
}

StatusOr<std::vector<float>> TransformerModel::forward_decode_step(int32_t token, uint32_t pos) {
    int32_t one[1] = {token};
    auto logits_or = forward(one, pos);
    if (!logits_or) return logits_or;
    if (cached_prefix_tokens_.size() == pos) {
        cached_prefix_tokens_.push_back(token);
    }
    return logits_or;
}

StatusOr<std::vector<int32_t>> TransformerModel::generate(
    std::span<const int32_t> prompt_tokens,
    uint32_t max_new_tokens,
    const SamplerConfig& sampler_cfg,
    const std::function<void(int32_t)>& on_token) {
    if (prompt_tokens.empty()) {
        return Status::invalid_argument("generate() requires at least 1 prompt token");
    }
    const bool use_penalties = sampler_cfg.has_penalties();
    if (!use_penalties && tp_full_active_ && has_mtp() && mtp_depth() > 0u &&
        cvecs_.empty() && active_lora_ == nullptr) {
        return generate_mtp_tp2(prompt_tokens, max_new_tokens, sampler_cfg, on_token);
    }

    if (!use_penalties && dflash2_ && cvecs_.empty() && active_lora_ == nullptr && max_new_tokens > 1u) {
        return generate_dflash2(prompt_tokens, max_new_tokens, sampler_cfg, on_token);
    }
    if (!use_penalties && g4_asst_ && cvecs_.empty() && active_lora_ == nullptr && max_new_tokens > 1u) {
        return generate_gemma4_assistant(prompt_tokens, max_new_tokens, sampler_cfg, on_token);
    }
    if (!use_penalties && qwen4_mtp_.active && mtp_draft_k_ > 0u && sampler_cfg.temperature <= 0.0f &&
        cvecs_.empty() && active_lora_ == nullptr && max_new_tokens > 1u) {
        return generate_qwen4_mtp(prompt_tokens, max_new_tokens, sampler_cfg, on_token);
    }
    static const bool disable_suf_spec = []() {
        const char* v = std::getenv("SI_DISABLE_SUFFIX_SPEC");
        return v && v[0] == '1';
    }();
    if (!use_penalties && !disable_suf_spec && !qwen4_mtp_.active && sampler_cfg.temperature <= 0.0f &&
        cvecs_.empty() && active_lora_ == nullptr && max_new_tokens > 4u &&
        gpu_exp_cache_.active() && plan_.embed_device == plan_.lm_head_device &&
        plan_.embed_device && plan_.embed_device->info().kind != DeviceKind::Cpu) {
        return generate_suffix_spec(prompt_tokens, max_new_tokens, sampler_cfg, on_token);
    }

    reset_kv();
    Sampler sampler(sampler_cfg);
    stats_.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());

    Timer t_prefill;
    auto logits_or = forward(prompt_tokens, 0);
    if (!logits_or) return logits_or.status();
    stats_.prefill_ms = t_prefill.elapsed_ms();

    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    std::vector<int32_t> penalty_hist;
    if (use_penalties) {
        penalty_hist.reserve(prompt_tokens.size() + max_new_tokens);
        penalty_hist.assign(prompt_tokens.begin(), prompt_tokens.end());
        sampler.apply_penalties(*logits_or, penalty_hist);
    }
    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());

    Timer t_decode;
    int32_t next_tok = sampler.sample(*logits_or);
    const bool greedy_fast = (sampler_cfg.temperature <= 0.0f) && !use_penalties;
    for (uint32_t step = 0; step < max_new_tokens; ++step) {
        generated.push_back(next_tok);
        if (use_penalties) penalty_hist.push_back(next_tok);
        ++stats_.generated_tokens;
        if (on_token) on_token(next_tok);
        if (cfg_.is_eos_token(next_tok) || step + 1 == max_new_tokens) {
            break;
        }
        if (greedy_fast && tp_full_active_ && cvecs_.empty() && active_lora_ == nullptr) {
            auto tok_or = forward_decode_greedy_tp2(next_tok, pos);
            if (tok_or.is_ok()) {
                next_tok = *tok_or;
                ++pos;
                continue;
            }
        }
        if (greedy_fast && decode_graph_state_ == DecodeGraphState::Captured) {
            auto tok_or = forward_decode_greedy_fast(next_tok, pos);
            if (tok_or.is_ok()) {
                next_tok = *tok_or;
                ++pos;
                continue;
            }
        }
        int32_t one[1] = {next_tok};
        logits_or = forward(one, pos);
        if (!logits_or) return logits_or.status();
        if (use_penalties) sampler.apply_penalties(*logits_or, penalty_hist);
        next_tok = sampler.sample(*logits_or);
        ++pos;
    }
    stats_.decode_ms = t_decode.elapsed_ms();
    return generated;
}

Status TransformerModel::lookup_raw_embedding_host(int32_t tok, float* dst) {
    const uint32_t H = cfg_.hidden_size;
    std::memset(dst, 0, static_cast<std::size_t>(H) * sizeof(float));
    if (host_tok_embd_.valid()) {
        if (tok >= 0 && static_cast<uint64_t>(tok) < host_tok_embd_.num_rows) {
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tok) * host_tok_embd_.row_bytes, dst, H);
            if (host_tok_embd_scale_ != 1.0f) {
                for (uint32_t d = 0u; d < H; ++d) dst[d] *= host_tok_embd_scale_;
            }
        }
        return Status::ok();
    }
    int32_t one[1] = {tok};
    auto v_or = lookup_embeddings(one);
    if (!v_or) return v_or.status();
    if (v_or->size() >= H) std::memcpy(dst, v_or->data(), static_cast<std::size_t>(H) * sizeof(float));
    return Status::ok();
}

} // namespace si
