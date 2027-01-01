#pragma once

#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "comm/comm_group.h"
#include "core/thread_pool.h"
#include "core/timer.h"
#include "model/model_config.h"
#include "model/tokenizer.h"
#include "plan/planner.h"
#include "plan/tuner.h"
#include "runtime/cvec.h"
#include "runtime/gdn.h"
#include "runtime/kv_cache.h"
#include "runtime/lora.h"
#include "arch/dflash2.h"
#include "arch/gemma4_assistant.h"
#include "runtime/qwen4_ple.h"
#include "runtime/sampler.h"
#include "runtime/audio.h"
#include "runtime/vision.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/status.h"

namespace si {

struct TaskLoraWeights {
    uint32_t num_tasks = 0;
    uint32_t rank = 0;
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
    float scale = 1.0f;
    std::vector<float> a; // [num_tasks, rank, in_dim]
    std::vector<float> b; // [num_tasks, out_dim, rank]
};

struct WeightBuf {
    Device* device = nullptr;
    BufferPtr buf;
    DType dtype = DType::F32;
    float tensor_scale = 1.0f;  // Per-tensor weight scale (e.g. NVFP4 weight_scale_2)
    // Optional zero-copy DMA-BUF peer handle on an NPU co-processor for hybrid prefill GEMM.
    Device* npu_device = nullptr;
    BufferPtr npu_buf;
    std::string lora_target;  // Canonical LoRA target name (e.g. "layers.0.q_proj")
    // Optional compact WB-cached host tail copy of rows [co_tail_row_start .. rows) so
    // NPU/CPU run concurrent N-split while 100% of GPU weights stay in full-speed DeviceLocal!
    std::vector<uint8_t> co_tail_host = {};
    uint32_t co_tail_row_start = 0;
    std::shared_ptr<TaskLoraWeights> task_lora = {}; // Jina Embeddings v3 inline multi-task LoRA
    // Native W8A8 SmoothQuant companion scales & activation policy (HAL ABI v7)
    BufferPtr w8_row_scales = {};
    float a_static_scale = 0.0f;
    W8A8ActMode w8a8_act_mode = W8A8ActMode::None;
    uint32_t a_scale_policy_id = 0u;
    bool f16_compat_fallback = false;
};

inline GemmParams make_gemm_params(const WeightBuf& w, uint32_t M, uint32_t N, uint32_t K,
                                   bool reuse_a_preq = false, float beta = 0.0f,
                                   uint32_t ldc = 0u, uint32_t c_col_offset = 0u,
                                   uint32_t max_threads = 0u,
                                   float extra_alpha = 1.0f,
                                   QsGemmRole qs_role = QsGemmRole::General) noexcept {
    GemmParams p{};
    p.M = M;
    p.N = N;
    p.K = K;
    p.trans_b = true;
    p.alpha = w.tensor_scale * extra_alpha;
    p.beta = beta;
    p.dtype = DType::F32;
    p.b_dtype = w.dtype;
    p.reuse_a_preq = reuse_a_preq;
    p.ldc = ldc;
    p.c_col_offset = c_col_offset;
    p.max_threads = max_threads;
    p.b_row_scales = w.w8_row_scales.get();
    p.a_static_scale = w.a_static_scale;
    p.w8a8_act_mode = w.w8a8_act_mode;
    p.a_scale_policy_id = w.a_scale_policy_id;
    p.qs_role = qs_role;
    return p;
}

struct ExecStats {
    uint64_t cross_device_transfers = 0;
    uint64_t cross_device_bytes = 0;
    uint64_t all_reduce_collectives = 0;
    uint64_t moe_expert_dispatches = 0;
    uint64_t moe_expert_promotions = 0;
    uint64_t moe_gpu_cache_hits = 0;
    uint64_t moe_ram_cache_hits = 0;
    uint64_t moe_nvme_cache_hits = 0;
    uint64_t npu_gemm_dispatches = 0;
    uint64_t npu_dmabuf_shared_weights = 0;
    uint64_t prefix_cache_hits = 0;
    uint64_t prefix_cache_tokens_saved = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    uint32_t prompt_tokens = 0;
    uint32_t generated_tokens = 0;
    uint64_t mtp_drafted_tokens = 0;
    uint64_t mtp_accepted_tokens = 0;
    uint64_t mtp_verify_steps = 0;
    // Stage 0 execution telemetry: distinguish native kernel precision vs F16 compat fallback.
    uint64_t gemm_native_nvfp4_w4a4 = 0;
    uint64_t gemm_native_nvfp4_w4a8 = 0;
    uint64_t gemm_native_nvfp4_w4a16 = 0;
    uint64_t gemm_native_w8a8 = 0;
    uint64_t gemm_f16_compat_fallback = 0;
};

// Host-side snapshot of all recurrent layer states (GDN/GDP conv+ssm & Qwen4 PLE rolling history)
// so multi-session KV caches and continuous batching stay 100% bit-exact on hybrid recurrent models.
struct RecurrentStateSnapshot {
    struct GdnLayerSnap {
        uint32_t layer_idx = 0;
        std::vector<float> conv_state;
        std::vector<float> ssm_state;
    };

    bool has_ple = false;
    PleState ple_state;
    std::vector<std::pair<uint32_t, std::vector<float>>> ple_conv_hists;
    std::vector<GdnLayerSnap> gdn_layers;
    std::vector<std::pair<uint32_t, std::vector<float>>> tp_peer_ple_conv_hists;
    std::vector<GdnLayerSnap> tp_peer_gdn_layers;

    bool empty() const noexcept { return !has_ple && gdn_layers.empty(); }
    std::size_t memory_bytes() const noexcept {
        std::size_t b = ple_state.conv_hist.size() * sizeof(float) +
                        ple_state.tok_hist.size() * sizeof(int32_t);
        for (const auto& [_, v] : ple_conv_hists) b += v.size() * sizeof(float);
        for (const auto& g : gdn_layers) {
            b += (g.conv_state.size() + g.ssm_state.size()) * sizeof(float);
        }
        return b;
    }
};

class TransformerModel {
public:
    static StatusOr<std::unique_ptr<TransformerModel>> load(
        const ModelArchive& archive,
        const PlacementPlan& plan,
        uint32_t max_seq_len = 0,
        KVDType kv_dtype = KVDType::F32,
        QsPolicy qs_policy = {});
    ~TransformerModel();

    const ModelConfig& config() const noexcept { return cfg_; }
    const PlacementPlan& plan() const noexcept { return plan_; }
    const Tokenizer& tokenizer() const noexcept { return tokenizer_; }
    const std::string& chat_template() const noexcept { return chat_template_; }
    const PagedKVCache& kv_cache() const noexcept { return kv_cache_; }
    PagedKVCache& mutable_kv_cache() noexcept { return kv_cache_; }
    const QsPolicy& qs_policy() const noexcept { return qs_policy_; }
    void apply_qs_policy_to_devices() noexcept;
    const ExecStats& stats() const noexcept { return stats_; }
    const MoeHeatTracker& moe_heat() const noexcept { return moe_heat_; }
    MoeHeatTracker& mutable_moe_heat() noexcept { return moe_heat_; }
    StatusOr<int32_t> forward_decode_greedy_fast(int32_t token, uint32_t pos_offset);

    void reset_kv() noexcept;
    // Re-initialize only the KV cache to a different KVDType without reloading model weights.
    Status reinit_kv_cache(KVDType new_kv_dtype, const std::vector<KVDType>& layer_kv_dtypes = {});
    void reset_recurrent_state() noexcept;
    void truncate_kv(uint32_t new_len) noexcept;

    // Recurrent-state (GDN/GDP/PLE) snapshot & restore for multi-session caching and prefix forking.
    bool has_recurrent_state() const noexcept;
    StatusOr<RecurrentStateSnapshot> snapshot_recurrent_state() const;
    Status restore_recurrent_state(const RecurrentStateSnapshot& snap);

    const std::vector<int32_t>& cached_prefix_tokens() const noexcept { return cached_prefix_tokens_; }
    void set_cached_prefix_tokens(std::vector<int32_t> tokens) { cached_prefix_tokens_ = std::move(tokens); }

    // Allocates an isolated PagedKVCache matching this model's placement & KVDType (for continuous batching).
    StatusOr<PagedKVCache> allocate_kv_cache(uint32_t max_seq_len = 0) const;

    // O(1) swap of the active PagedKVCache (clears single-stream prefix cache metadata).
    void swap_kv_cache(PagedKVCache& other) noexcept;

    // Hot-swappable runtime LoRA adapter management (zero base weight mutation).
    void attach_lora(const std::string& name, std::shared_ptr<LoraAdapter> adapter);
    Status set_active_lora(const std::string& name);
    void clear_active_lora() noexcept { active_lora_.reset(); }
    std::shared_ptr<LoraAdapter> active_lora() const noexcept { return active_lora_; }

    // Permanent LoRA weight merging: folds W' = W + scale * (B @ A) directly into weights
    // for zero runtime LoRA overhead, keeping pristine backups for O(1) unmerge_lora().
    Status merge_lora(const LoraAdapter& adapter);
    Status unmerge_lora();
    bool has_merged_lora() const noexcept { return !merged_lora_backups_.empty(); }

    // Layer-wise Control Vector steering (Project / Add modes, adapted from Smooth-Radiance).
    void attach_control_vector(std::shared_ptr<ControlVector> cvec);
    void clear_control_vectors() noexcept { cvecs_.clear(); }
    const std::vector<std::shared_ptr<ControlVector>>& control_vectors() const noexcept { return cvecs_; }

    // Live-migrates an MoE expert pair between their current resident devices (e.g. CPU -> GPU).
    Status swap_moe_experts(uint32_t layer, uint32_t promote_expert, uint32_t demote_expert);

    // Checks MoeHeatTracker across all MoE layers and promotes hot experts onto fast_device.
    StatusOr<uint32_t> promote_hot_experts(Device* fast_device, float hysteresis = 1.25f);

    // Native Multi-Token Prediction (MTP) speculative decoding for Qwen4-35B & NemoChonk-Nano-95B.
    struct MtpStats {
        uint64_t verify_steps = 0;
        uint64_t tokens_drafted = 0;
        uint64_t tokens_accepted = 0;
        uint64_t bonus_tokens = 0;
        double acceptance_rate() const noexcept {
            return tokens_drafted > 0 ? static_cast<double>(tokens_accepted) / static_cast<double>(tokens_drafted) : 0.0;
        }
        double avg_tokens_per_step() const noexcept {
            return verify_steps > 0 ? static_cast<double>(tokens_accepted + bonus_tokens) / static_cast<double>(verify_steps) : 0.0;
        }
    };
    Status load_mtp_model(const std::string& mtp_gguf_path, uint32_t depth = 3);
    void set_mtp_depth(uint32_t depth) noexcept;
    bool has_mtp() const noexcept;
    uint32_t mtp_depth() const noexcept;
    const MtpStats& mtp_stats() const noexcept { return mtp_.stats; }
    void reset_mtp_stats() noexcept { mtp_.stats = {}; }

    // Runs a prefill or decode step for tokens[0..seq_q-1] starting at pos_offset,
    // returning F32 logits[vocab_size] for the last token in the batch.
    StatusOr<std::vector<float>> forward(std::span<const int32_t> tokens, uint32_t pos_offset);

    // Looks up token embeddings [tokens.size(), hidden_size] in F32 (for multimodal splicing).
    StatusOr<std::vector<float>> lookup_embeddings(std::span<const int32_t> tokens);

    // Multimodal VisionEncoder & AudioEncoder attachment (auto-loaded or attached via --mmproj).
    bool has_vision() const noexcept { return vision_encoder_ != nullptr; }
    VisionEncoder* vision_encoder() const noexcept { return vision_encoder_.get(); }
    void set_vision_encoder(std::unique_ptr<VisionEncoder> enc) noexcept { vision_encoder_ = std::move(enc); }

    bool has_audio() const noexcept { return audio_encoder_ != nullptr; }
    AudioEncoder* audio_encoder() const noexcept { return audio_encoder_.get(); }
    void set_audio_encoder(std::unique_ptr<AudioEncoder> enc) noexcept { audio_encoder_ = std::move(enc); }

    struct MultimodalPrompt {
        std::vector<float> embeddings;  // [total_tokens * hidden_size] F32
        std::vector<int32_t> tokens;    // Synthetic token IDs (image/audio/video token IDs for PLE!)
        uint32_t total_tokens = 0;
        uint32_t vision_tokens = 0;
        uint32_t audio_tokens = 0;
        uint32_t video_tokens = 0;
    };

    // Encodes images, audio clips, and multi-frame video sequences through attached VisionEncoder /
    // AudioEncoder and splices per-family embeddings at "<image>", "<audio>", "<video>" markers.
    StatusOr<MultimodalPrompt> prepare_multimodal_prompt(
        std::string_view prompt_text,
        const std::vector<RgbImage>& images,
        bool add_bos = true,
        const std::vector<AudioClip>& audios = {},
        const std::vector<std::vector<RgbImage>>& videos = {});

    // Runs prefill/decode directly on F32 input embeddings [seq_q * hidden_size] (e.g. spliced
    // text + VisionEncoder visual patch tokens), returning F32 logits[vocab_size] for the last token.
    StatusOr<std::vector<float>> forward_embeddings(std::span<const float> embeddings, uint32_t pos_offset);
    StatusOr<std::vector<float>> forward_embeddings_with_tokens(
        std::span<const float> embeddings,
        std::span<const int32_t> tokens,
        uint32_t pos_offset);

    // Runs a batch forward pass returning F32 logits[seq_q][vocab_size] for EVERY token
    // in the batch (used by parallel speculative decoding verification).
    StatusOr<std::vector<int32_t>> forward_greedy_batch(std::span<const int32_t> tokens, uint32_t pos_offset);
    StatusOr<std::vector<std::vector<float>>> forward_logits_batch(
        std::span<const int32_t> tokens, uint32_t pos_offset);

    // Prefix-cached prefill: reuses matching KV prefix blocks and only computes the uncached suffix.
    StatusOr<std::vector<float>> forward_prefill_cached(std::span<const int32_t> prompt_tokens,
                                                        uint32_t* out_reused_tokens = nullptr);

    // Single-token decode step keeping prefix cache metadata synchronized.
    StatusOr<std::vector<float>> forward_decode_step(int32_t token, uint32_t pos);

    struct EmbedOptions {
        ModelConfig::PoolingType pooling = ModelConfig::PoolingType::Auto;
        uint32_t dimensions = 0;          // Optional Matryoshka (MRL) truncation dim (applied BEFORE L2 norm)
        int8_t normalize = -1;            // -1 = model default, 0 = false, 1 = true
        std::string task;                 // Optional task LoRA adapter name (Jina Embeddings v3)
        bool append_eos = true;           // Append EOS for Qwen3-Embedding last-token pooling
    };

    struct EmbedOutput {
        std::vector<float> embedding;                    // Pooled embedding [dim]
        std::vector<std::vector<float>> token_embeddings; // Per-token embeddings [seq, dim] when pooling==None
        uint32_t num_tokens = 0;
    };

    struct RerankOptions {
        ModelConfig::RerankMode mode = ModelConfig::RerankMode::Auto;
        std::string instruction;          // Optional instruction (Qwen3-Reranker / Jina-Reranker)
        uint32_t top_n = 0;               // 0 = return all documents
        uint32_t max_length = 0;          // Optional per-pair / per-block token limit (0 = kv_cache max)
        std::string task;                 // Optional task hint for bi-encoder fallback
        bool apply_sigmoid = true;        // Sigmoid on QwenYesNo / CrossEncoder logits (false = raw log-odds)
    };

    struct RerankItem {
        uint32_t index = 0;
        float score = 0.0f;
        float raw_score = 0.0f;           // Unsaturated pre-sigmoid logit / cosine score
    };

    struct RerankOutput {
        std::vector<RerankItem> results;
        uint32_t total_tokens = 0;
    };

    // Computes an L2-normalized embedding vector for input tokens (uses model's effective pooling mode).
    StatusOr<std::vector<float>> embed(std::span<const int32_t> tokens);

    // Full-featured embedding API supporting Mean/CLS/Last/None pooling, MRL dimensions, 2_Dense head, and Jina-v3 task LoRA.
    StatusOr<EmbedOutput> embed_ex(std::span<const int32_t> tokens, const EmbedOptions& opts);
    StatusOr<EmbedOutput> embed_ex(std::span<const int32_t> tokens) { return embed_ex(tokens, EmbedOptions{}); }

    // Packed multi-sequence batched embedding API: runs all linear GEMMs in a single packed sweep
    // with isolated per-sequence attention (supports Qwen3-Embedding, Jina-v3 task LoRA, BERT/BGE/RoBERTa/ModernBERT).
    StatusOr<std::vector<EmbedOutput>> embed_batch_ex(
        const std::vector<std::vector<int32_t>>& token_seqs, const EmbedOptions& opts);
    StatusOr<std::vector<EmbedOutput>> embed_batch_ex(
        const std::vector<std::vector<int32_t>>& token_seqs) {
        return embed_batch_ex(token_seqs, EmbedOptions{});
    }

    // Full-featured reranking API supporting Jina Reranker v3/v3.5 (LBNL), Qwen3-Reranker (yes/no), Cross-Encoder, and Bi-Encoder.
    StatusOr<RerankOutput> rerank(std::string_view query,
                                  const std::vector<std::string>& documents,
                                  const RerankOptions& opts);
    StatusOr<RerankOutput> rerank(std::string_view query,
                                  const std::vector<std::string>& documents) {
        return rerank(query, documents, RerankOptions{});
    }

    // Low-level Jina LBNL single-pass token scorer (useful for direct token-level evaluation & tests).
    StatusOr<std::vector<float>> rerank_jina_lbnl_tokens(std::span<const int32_t> tokens,
                                                         std::span<const uint32_t> doc_positions,
                                                         uint32_t query_pos);

    // Native Qwen4 blk.40 MTP speculative decoding control (0 = disabled, 1..5 = draft depth).
    bool has_native_mtp() const noexcept { return qwen4_mtp_.active; }
    // DFlash2 block-diffusion speculative decoding (e.g. Muse Glimmer 1.5 NVFP4 assistant).
    Status load_dflash2_model(const std::string& path);
    bool has_dflash2() const noexcept { return dflash2_ != nullptr; }
    const DFlash2Stats& dflash2_stats() const noexcept { return dflash2_ ? dflash2_->stats() : empty_dflash2_stats_; }
    void reset_dflash2_stats() noexcept { if (dflash2_) dflash2_->reset_stats(); }
    // Gemma 4 Unified Assistant shared-KV serial MTP drafter.
    Status load_gemma4_assistant_model(const std::string& path, uint32_t draft_k = 4u, Device* cpu_fallback = nullptr);
    bool has_gemma4_assistant() const noexcept { return g4_asst_ != nullptr; }
    const Gemma4AssistantStats& gemma4_assistant_stats() const noexcept {
        return g4_asst_ ? g4_asst_->stats() : empty_g4_asst_stats_;
    }
    void reset_gemma4_assistant_stats() noexcept { if (g4_asst_) g4_asst_->reset_stats(); }
    void set_gemma4_assistant_draft_k(uint32_t k) noexcept { g4_asst_k_ = std::max<uint32_t>(1u, std::min<uint32_t>(8u, k)); }
    void set_mtp_draft_k(uint32_t k) noexcept { mtp_draft_k_ = k; }
    uint32_t mtp_draft_k() const noexcept { return mtp_draft_k_; }
    bool has_gpu_expert_cache() const noexcept { return gpu_exp_cache_.active() || !gpu_exp_caches_.empty(); }
    void set_generate_cancel(std::atomic<bool>* flag) noexcept { gen_cancel_ = flag; }

    // Autoregressive generation helper (prefill + decode loop).
    StatusOr<std::vector<int32_t>> generate(
        std::span<const int32_t> prompt_tokens,
        uint32_t max_new_tokens,
        const SamplerConfig& sampler_cfg = {},
        const std::function<void(int32_t)>& on_token = nullptr);

private:
    struct ExpertWeights {
        Device* device = nullptr;
        WeightBuf gate;
        WeightBuf up;
        WeightBuf down;
    };

    struct TPShardWeights {
        TPShard spec{};
        WeightBuf attn_norm;
        WeightBuf wq, wk, wv, wo;
        WeightBuf bq, bk, bv;
        WeightBuf q_norm, k_norm;
        WeightBuf ffn_norm;
        WeightBuf ffn_gate, ffn_up, ffn_down;
    };

    struct HcWeights {
        WeightBuf norm;
        WeightBuf down_inject;  // Merged [low_rank + hc, hc*H] (GGUF hc_*_down_inject)
        WeightBuf down;         // Separate [low_rank, hc*H] (final output_hc_down or HF)
        WeightBuf up;           // [hc*H, low_rank]
        WeightBuf inject;       // Separate [hc, hc*H] (HF)
        bool valid() const noexcept { return norm.buf && up.buf && (down_inject.buf || down.buf); }
    };

    struct StaticHcWeights {
        WeightBuf read;   // [hc_count] F32
        WeightBuf write;  // [hc_count] F32
        WeightBuf mix;    // [hc_count, hc_count] F32
        bool valid() const noexcept { return read.buf && write.buf && mix.buf; }
    };

    // DeepSeek-V4.1 / GLM-5.3 Single-Pass Manifold-Constrained Hyper-Connections (Sinkhorn-Knopp mHC)
    struct MhcWeights {
        bool active = false;
        std::vector<float> rms_w;    // optional [n*H]
        std::vector<float> phi_pre;  // [n, n*H]
        std::vector<float> phi_post; // [n, n*H]
        std::vector<float> phi_res;  // [n*n, n*H]
        float alpha_pre = 0.01f;
        float alpha_post = 0.01f;
        float alpha_res = 0.01f;
        std::vector<float> b_pre;    // [n]
        std::vector<float> b_post;   // [n]
        std::vector<float> b_res;    // [n*n]
    };

    struct HostStackedExps {
        const uint8_t* data = nullptr;  // Pointer into ram_full_bufs_ (Regime 2) or host_mmaps_ (Regime 3)
        DType dtype = DType::MXFP4;
        std::size_t row_bytes = 0;
        std::size_t exp_bytes = 0;
        bool is_ram_resident = false;   // true = Regime 2 (preloaded in RAM, 0 NVMe I/O); false = Regime 3 (NVMe mmap)
        bool valid() const noexcept { return data != nullptr; }
    };

    struct PleLayerWeights {
        bool active = false;
        WeightBuf key_proj;     // [hc*H, ple_embed_dim]
        WeightBuf value_proj;   // [H, ple_embed_dim]
        std::vector<float> norm_key;    // [hc*H]
        std::vector<float> norm_query;  // [hc*H]
        std::vector<float> norm_conv;   // [hc*H]
        std::vector<float> conv1d;      // [hc*H, conv_width]
        // On-device GPU PLE weights & rolling conv history (eliminates 5 stream drains/token!)
        BufferPtr norm_key_dev, norm_query_dev, norm_conv_dev, conv1d_dev, conv_hist_dev;
    };

    struct LayerWeights {
        Device* attn_dev = nullptr;
        Device* ffn_dev = nullptr;
        Device* prefill_npu_dev = nullptr;
        uint32_t npu_prefill_thresh = 4;
        Device* co_prefill_dev = nullptr;
        float co_prefill_cpu_frac = 0.22f;

        WeightBuf attn_norm;
        WeightBuf wq, wk, wv, wo;
        WeightBuf attn_gate;         // Optional separate attention output gate (Muse Glimmer self_attn.gate_proj)
        WeightBuf bq, bk, bv, bo;    // Optional attention Q/K/V/O biases
        WeightBuf q_norm, k_norm;    // Optional Qwen3/Gemma3/Qwen4 QK RMSNorm
        WeightBuf post_attn_norm;    // Optional Gemma 2/3/4 post-attention RMSNorm
        bool attn_has_output_gate = false;
        uint32_t layer_head_dim = 0; // Per-layer head_dim (Gemma 4: 256 sliding / 512 global)
        bool attn_k_eq_v = false;    // Gemma 4 global attention: V shares K projection pre-RoPE
        bool has_own_kv = true;      // False for Gemma 4 E2B/E4B trailing shared-KV layers
        // Optional Gemma 4 E2B/E4B Per-Layer Embedding (PLE) layer projections
        WeightBuf g4_ple_inp_gate, g4_ple_proj, g4_ple_post_norm;

        // Optional Qwen4-Exp Hyper-Connections (replace attn_norm / ffn_norm & residual adds)
        HcWeights hc_attn;
        HcWeights hc_ffn;

        // Optional NemoChonk static multi-stream Hyper-Connections
        StaticHcWeights shc_attn;
        StaticHcWeights shc_ffn;

        // Optional DeepSeek-V4.1 / GLM-5.3 Single-Pass Sinkhorn-Knopp mHC
        MhcWeights mhc_attn;
        MhcWeights mhc_ffn;

        // Optional Kimi-K3 Block Attention Residuals pseudo-queries & norms
        std::vector<float> attn_res_q, attn_res_norm;
        std::vector<float> ffn_res_q, ffn_res_norm;
        WeightBuf shc_moe_read;       // [hc_count] F32 shortcut read before attn
        WeightBuf ffn_pre_exp_norm;   // [H] F32 shortcut RMSNorm

        // Per-layer FFN / MoE schedule flags
        bool has_ffn = true;
        bool is_moe_layer = false;
        uint32_t layer_ffn_dim = 0;
        uint32_t layer_moe_ffn_dim = 0;
        uint32_t tp_num_q_heads = 0;
        uint32_t tp_num_kv_heads = 0;
        uint32_t tp_shexp_ffn_dim = 0;
        uint32_t tp_ep_start = 0;
        uint32_t tp_ep_count = 0;
        uint32_t moe_layer_ordinal = 0;
        BufferPtr zc_moe_slot_map;  // DeviceLocal int32_t[E]: >=0 VRAM slot, <0 (~host_slot or -1 CPU tail)

        // Optional Qwen4-Exp Per-Layer Embedding (PLE) layer weights
        PleLayerWeights ple;

        // Full-projection QK RMSNorm flag (OLMo 2/3 & MiniMax-M2: q_norm[Q_dim], k_norm[KV_dim])
        bool qk_norm_full = false;

        // Optional DeepSeek Multi-Head Latent Attention (MLA) projections
        WeightBuf wq_a, q_a_norm, wq_b;
        WeightBuf wkv_a, kv_a_norm, wkv_b;
        // Optional DeepSeek-V3.2 / GLM-5 Lightning Indexer (DSA) for sparse MLA KV selection
        struct DsaIndexer {
            bool active = false;
            WeightBuf wq_b;              // [index_n_heads * index_head_dim, q_lora_rank]
            WeightBuf wk;                // [index_head_dim, H]
            std::vector<float> k_norm_w; // [index_head_dim] LayerNorm weight
            std::vector<float> k_norm_b; // [index_head_dim] LayerNorm bias
            WeightBuf weights_proj;      // [index_n_heads, H]
            std::vector<float> k_cache;  // [max_seq_len * index_head_dim]
        } dsa_idx;

        // Optional MiniMax-M3 / MiniMax-M4 (MSA / MSA2) GQA block-sparse indexer
        struct MsaIndexer {
            bool active = false;
            WeightBuf q_proj;            // [inh * ihd, H]
            WeightBuf k_proj;            // [inh * ihd, H]
            std::vector<float> k_cache;  // [max_seq_len * inh * ihd]
        } msa_idx;

        // Optional Hybrid Gated DeltaNet / Kimi Delta Attention (GDN / GDP / KDA) linear-attention layer
        bool is_gdn = false;
        bool gdn_is_kda = false;
        bool gdn_a_is_neg_exp = false;
        WeightBuf gdn_in_qkvz;  // Merged [conv_dim + v_dim, H] (GGUF attn_qkv_gate)
        WeightBuf gdn_in_ba;    // Merged [2 * n_v_heads, H] (GGUF ssm_beta_alpha)
        WeightBuf gdn_in_qkv, gdn_in_a, gdn_in_b, gdn_in_z, gdn_out;
        WeightBuf gdn_f_a, gdn_f_b;      // KDA low-rank channel-wise forget gate [rank, H] & [nv*hk, rank]
        WeightBuf gdn_g_a, gdn_g_b;      // KDA low-rank output gate [rank, H] & [nv*hv, rank]
        uint32_t gdn_f_rank = 0;
        uint32_t gdn_g_rank = 0;
        std::vector<float> gdn_conv_w, gdn_conv_b, gdn_a_log, gdn_dt_bias, gdn_norm_w;
        // On-device GPU GDN weights & recurrent state (zero host syncs when backend implements op_gdn_step!)
        BufferPtr gdn_conv_w_dev, gdn_a_log_dev, gdn_dt_bias_dev, gdn_norm_w_dev;
        BufferPtr gdn_conv_state_dev, gdn_ssm_state_dev;
        GdnLayerState gdn_state;

        WeightBuf ffn_norm;
        WeightBuf post_ffn_norm;     // Optional Gemma 2/3/4 post-feedforward RMSNorm
        WeightBuf post_ffn_norm_1;   // Optional Gemma 4 parallel dense MLP post-norm
        WeightBuf pre_ffn_norm_2;    // Optional Gemma 4 parallel MoE pre-norm
        WeightBuf post_ffn_norm_2;   // Optional Gemma 4 parallel MoE post-norm
        WeightBuf moe_router_scale;  // Optional Gemma 4 router scale [H] F32
        std::vector<float> moe_per_expert_scale; // Optional Gemma 4 per-expert scale [E] F32
        WeightBuf moe_per_expert_scale_dev;      // Device copy of moe_per_expert_scale [E] F32 (zero-sync GPU top-K!)
        float layer_scalar = 1.0f;   // Optional Gemma 4 per-layer residual scale
        // Optional LayerNorm host weights/biases & FFN biases (BERT / RoBERTa / XLM-R / Jina-v3 / ModernBERT)
        std::vector<float> attn_norm_w, attn_norm_b;
        std::vector<float> post_attn_norm_w, post_attn_norm_b;
        std::vector<float> ffn_norm_w, ffn_norm_b;
        std::vector<float> post_ffn_norm_w, post_ffn_norm_b;
        WeightBuf b_ffn_gate, b_ffn_up, b_ffn_down;
        // Dense FFN
        WeightBuf ffn_gate, ffn_up, ffn_down;
        BufferPtr ffn_gate_up_cat;
        float ffn_gu_rel[2] = {1.0f, 1.0f};
        BufferPtr attn_qkvg_cat;
        float attn_qkvg_rel[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        uint32_t attn_qkvg_count = 0u;
        // Optional pinned-RAM async-streamed planar NVFP4 FFN (for 16GB VRAM + DFlash2 headroom)
        struct StreamedFfn {
            bool active = false;
            std::vector<uint8_t> gate_host;
            std::vector<uint8_t> up_host;
            std::vector<uint8_t> down_host;
            Device::Nvfp4PlanarInfo gate_meta{};
            Device::Nvfp4PlanarInfo up_meta{};
            Device::Nvfp4PlanarInfo down_meta{};
            bool pinned = false;
        } streamed_ffn;
        // Optional GPU-accelerated async-streamed prefill (M>=16) for CPU-overflow dense layers (e.g. Gemma 4 31B on UMA APU)
        bool cpu_stream_ffn_ready = false;
        bool cpu_stream_ffn_pinned = false;
        // MoE FFN
        WeightBuf moe_router;
        WeightBuf moe_router_bias;    // Optional MoE router logit bias [E] F32 (GPT-OSS / Mixtral-bias)
        WeightBuf moe_exp_probs_b;    // Optional router selection bias [E] F32 (NemoChonk)
        std::vector<float> moe_exp_probs_b_host;
        WeightBuf moe_latent_down;    // Optional latent MoE projection [moe_latent_size, H]
        WeightBuf moe_latent_up;      // Optional latent MoE projection [H, moe_latent_size]
        WeightBuf moe_routed_norm;    // Optional latent MoE RMSNorm [moe_latent_size]
        // Contiguous stacked expert weights on ffn_dev when all experts co-locate (zero-sync GPU MoE!)
        WeightBuf moe_gate_exps, moe_up_exps, moe_down_exps;
        bool moe_split_mxfp4 = false;
        // Host-backed stacked experts (Regime 2 preloaded RAM or Regime 3 NVMe mmap, gated or non-gated, any dtype!)
        HostStackedExps host_moe_gate_exps, host_moe_up_exps, host_moe_down_exps;
        // Optional gated or non-gated shared expert (Qwen3-Next / Qwen4-Exp / NemoChonk)
        WeightBuf shexp_gate, shexp_up, shexp_down, shexp_gate_inp;
        std::vector<ExpertWeights> experts;
        // Weighted Hetero-TP shards (non-empty when TP is enabled on this layer)
        std::vector<TPShardWeights> tp_shards;
        std::unique_ptr<CommGroup> tp_comm;
    };

    Status transfer_buffer(Device& src_dev, const Buffer& src, std::size_t src_off,
                           Device& dst_dev, Buffer& dst, std::size_t dst_off,
                           std::size_t bytes);

    // Runs linear projection C = A @ W^T, dispatching to NPU when M >= thresh and NPU weight is bound.
    void record_gemm_telemetry(const Device& dev, const WeightBuf& w, uint32_t M) noexcept {
        if (w.w8a8_act_mode != W8A8ActMode::None && w.dtype == DType::I8 && w.w8_row_scales) {
            ++stats_.gemm_native_w8a8;
        } else if (w.f16_compat_fallback) {
            ++stats_.gemm_f16_compat_fallback;
        } else if (w.dtype == DType::NVFP4 || w.dtype == DType::NVFP4_SPLIT) {
            const bool is_cuda_bw = (dev.info().backend_name == "cuda" &&
                                     (dev.info().arch.find("sm_12") != std::string::npos ||
                                      dev.info().arch.find("sm_10") != std::string::npos));
            if (is_cuda_bw && M >= 3u) {
                ++stats_.gemm_native_nvfp4_w4a4;
            } else if (dev.info().kind == DeviceKind::Cpu && M >= 2u) {
                ++stats_.gemm_native_nvfp4_w4a8;
            } else {
                ++stats_.gemm_native_nvfp4_w4a16;
            }
        }
    }

    Status run_linear(Device& gpu_dev, Device* npu_dev, uint32_t npu_thresh,
                      const Buffer& a, const WeightBuf& w, Buffer& c,
                      uint32_t M, uint32_t N, uint32_t K, bool reuse_a_preq = false,
                      QsGemmRole qs_role = QsGemmRole::General);

    // Runs trunk layers [0..num_layers-1] returning final hidden state buffer on cur_dev.
    StatusOr<std::pair<Device*, BufferPtr>> forward_trunk(std::span<const int32_t> tokens,
                                                          uint32_t pos_offset,
                                                          bool prune_shared_kv_to_last = false,
                                                          bool skip_shared_kv_layers = false);
    StatusOr<std::pair<Device*, BufferPtr>> forward_trunk_from_embeddings(
        Device* cur_dev, BufferPtr h_buf, uint32_t seq_q, uint32_t pos_offset,
        std::span<const int32_t> tokens = {},
        bool prune_shared_kv_to_last = false,
        bool skip_shared_kv_layers = false);
    Status run_lm_head_last_device(Device* cur_dev, Buffer& h_buf, uint32_t seq_q,
                                   Device*& out_ldev, BufferPtr& out_logits_buf);
    StatusOr<std::vector<float>> finalize_logits_from_device(Device& ldev, const Buffer& logits_buf);
    StatusOr<std::vector<float>> run_lm_head_last(Device* cur_dev, Buffer& h_buf, uint32_t seq_q);
    void invalidate_decode_graph() noexcept;

    // Dual-GPU P2P Tensor Parallelism (TP=2) for MoE / Qwen4 / NemoChonk (implemented in transformer_tp2.cpp)
    friend struct TrunkRunner;
    friend struct HybridMoeRunner;
    friend struct StandardAttnRunner;
    friend struct DenseFfnRunner;
    friend struct MoeFfnRunner;
    friend struct Tp2TrunkRunner;
    friend struct ModelLoader;
    friend struct MtpTp2Runner;
    friend struct Qwen4MtpRunner;
    Status load_tp2_model(const ModelArchive& archive);
    StatusOr<std::pair<Device*, BufferPtr>> forward_trunk_tp2(
        BufferPtr h_buf0, uint32_t seq_q, uint32_t pos_offset, std::span<const int32_t> tokens,
        bool prune_shared_kv_to_last = false, bool skip_shared_kv_layers = false);
    Status run_hybrid_moe_tp2(uint32_t layer_idx,
                              const Buffer& exp_in0, const Buffer& exp_in1,
                              Buffer& exp_out0, Buffer& exp_out1,
                              const float* latent_host, const float* router_logits_host,
                              float* host_out_ptr, uint32_t seq_q,
                              uint32_t lat_dim, uint32_t total_ff);
    bool promote_gpu_expert_tp2(uint32_t layer_idx, uint32_t eid,
                                const HostStackedExps& host_gate,
                                const HostStackedExps& host_up,
                                const HostStackedExps& host_dn,
                                bool use_bg_stream = false);
    StatusOr<std::vector<float>> run_lm_head_last_tp2(Buffer& h0, Buffer& h1, uint32_t seq_q);
    StatusOr<int32_t> run_lm_head_greedy_tp2(Buffer& h0, Buffer& h1, uint32_t seq_q);
    StatusOr<int32_t> forward_decode_greedy_tp2(int32_t token, uint32_t pos_offset);
    StatusOr<std::vector<std::vector<float>>> forward_logits_batch_tp2(
        std::span<const int32_t> tokens, uint32_t pos_offset);
    StatusOr<BufferPtr> forward_logits_device_batch(
        std::span<const int32_t> tokens, uint32_t pos_offset);
    std::vector<float> project_jina_vec(const float* row) const;
    static Status run_symmetric_swa_attn(Device& dev,
                                         const Buffer& qb, const Buffer& kb, const Buffer& vb, Buffer& ob,
                                         uint32_t sq, uint32_t skv, uint32_t poff,
                                         uint32_t n_heads, uint32_t n_kv_heads, uint32_t hd,
                                         float scale, uint32_t sliding_window);

    // Hyper-Connection read/write helpers (on-device GPU fast path + automatic CPU fallback).
    Status run_hc_read(Device& dev, Buffer& h_wide, const HcWeights& hc,
                       Buffer& x_out, Buffer* inj_out, uint32_t seq_q,
                       const Buffer* prev_y = nullptr, const Buffer* prev_inj = nullptr);
    Status run_hc_write(Device& dev, const Buffer& y, const Buffer& inj,
                        Buffer& h_wide, uint32_t seq_q);
    Status run_static_hc_read(Device& dev, const Buffer& h_streams,
                              const Buffer& w_read, const Buffer& norm_w,
                              Buffer& x_out, uint32_t seq_q);
    Status run_static_hc_write(Device& dev, Buffer& h_streams,
                               const Buffer& mix_w, const Buffer& w_write,
                               const Buffer& y, uint32_t seq_q);
    Status run_relu_clamp_sqr(Device& dev, const Buffer& x, Buffer& y, uint32_t count);
    struct DeviceScratch;
    struct TrunkProfile {
        bool enabled = false;
        Timer total;
        Timer stage;
        double ple_ms = 0.0, hc_ms = 0.0, gdn_proj_ms = 0.0, gdn_step_ms = 0.0;
        double gdn_out_ms = 0.0, attn_proj_ms = 0.0, attn_sdpa_ms = 0.0;
        double moe_rtr_ms = 0.0, moe_ffn_ms = 0.0, shexp_ms = 0.0, dense_ms = 0.0;

        void mark(Device& d, double& acc) {
            if (!enabled) return;
            (void)d.synchronize();
            acc += stage.elapsed_ms();
            stage.reset();
        }
    };

    // Per-layer execution helpers (implemented in transformer_layers.cpp).
    Status run_layer_hetero_tp(uint32_t l, LayerWeights& lw, Device*& cur_dev,
                               BufferPtr& h_buf, BufferPtr& precomputed_attn_norm,
                               uint32_t seq_q, uint32_t pos_offset, std::size_t h_bytes);
    Status run_layer_qwen4_ple(LayerWeights& lw, Device& adev, DeviceScratch& asc,
                               Buffer& h_buf, std::span<const int32_t> tokens,
                               uint32_t seq_q, std::size_t h_bytes, std::size_t stream_bytes);
    Status run_layer_gdn(uint32_t l, LayerWeights& lw, Device& adev, DeviceScratch& asc,
                         Buffer& norm_buf, Buffer& proj_out, uint32_t seq_q, TrunkProfile& prof);
    Status run_layer_mla(uint32_t l, uint32_t app, uint32_t kv_slot, LayerWeights& lw,
                         Device& adev, DeviceScratch& asc, Buffer& norm_buf, Buffer& proj_out,
                         uint32_t seq_q, uint32_t pos_offset,
                         const std::vector<uint32_t>& phys_first_app,
                         std::vector<std::vector<std::vector<uint32_t>>>& dsa_app_sel);
    Status run_layer_standard_attn(uint32_t l, uint32_t kv_slot, LayerWeights& lw,
                                   Device& adev, DeviceScratch& asc, Buffer& norm_buf,
                                   Buffer& proj_out, uint32_t seq_q, uint32_t pos_offset,
                                   const std::vector<std::pair<uint32_t, uint32_t>>& mm_bidir_spans,
                                   TrunkProfile& prof, const Buffer* h_in_buf = nullptr);
    struct HoistedMoeState {
        bool active = false;
        uint32_t pin_slot = 0u;
        BufferPtr router_logits;
        BufferPtr latent_in;
        float* rl_ptr = nullptr;
        float* lat_ptr = nullptr;
    };
    // Per-layer FFN / MoE execution helpers (implemented in transformer_ffn.cpp).
    Status run_layer_dense_ffn(LayerWeights& lw, Device& fdev, DeviceScratch& fsc,
                               Buffer& ffn_norm_out, BufferPtr& down_buf,
                               uint32_t seq_q, std::size_t h_bytes, bool want_ffn_coh,
                               uint32_t& streamed_ffn_cursor, TrunkProfile& prof);
    Status run_layer_moe_ffn(uint32_t l, LayerWeights& lw, Device& fdev, DeviceScratch& fsc,
                             const Buffer& h_buf, Buffer& ffn_norm_out, Buffer* shortcut_buf,
                             BufferPtr& moe_out_buf, uint32_t seq_q, std::size_t h_bytes,
                             const HoistedMoeState& hoisted, TrunkProfile& prof);
    Status run_hybrid_moe(Device& fdev, Stream& fs, DeviceScratch& fsc,
                          const LayerWeights& lw, uint32_t layer_idx,
                          const Buffer& exp_in_buf, Buffer& exp_out_buf,
                          const float* latent_host, const float* router_logits_host,
                          float* host_out_ptr, uint32_t seq_q,
                          uint32_t lat_dim, uint32_t ff_dim);
    bool promote_gpu_expert(uint32_t layer_idx, uint32_t eid,
                            const HostStackedExps& host_gate,
                            const HostStackedExps& host_up,
                            const HostStackedExps& host_dn);
    void enqueue_ram_expert(uint32_t layer_idx, uint32_t eid,
                            const uint8_t* src_gate,
                            const uint8_t* src_up,
                            const uint8_t* src_dn);
    void ram_cache_worker_loop();
    void gpu_promo_worker_loop();
    void enqueue_gpu_expert(uint32_t layer_idx, uint32_t eid,
                            const uint8_t* src_gate, const uint8_t* src_up, const uint8_t* src_dn);
    int32_t alloc_ram_slot_locked(uint32_t protected_layer);

    struct MergedWeightBackup {
        WeightBuf* target = nullptr;
        BufferPtr orig_buf;
        DType orig_dtype = DType::F32;
        float orig_tensor_scale = 1.0f;
    };

    // Tier 1: Unified Dynamic GPU Hot-Expert VRAM Cache shared across all host-backed MoE layers
    // (supports ALL gated & non-gated MoE models and ALL GGML/MXFP4/FP16/BF16/F32 dtypes!).
    struct GpuExpertCache {
        struct SlotMeta {
            uint32_t layer = 0;
            uint32_t eid = 0;
            uint8_t clock_ref = 0;
            bool valid = false;
            uint64_t last_used_epoch = 0;
        };
        struct PendingPromo {
            uint32_t layer = 0;
            uint32_t eid = 0;
            const uint8_t* src_gate = nullptr;
            const uint8_t* src_up = nullptr;
            const uint8_t* src_dn = nullptr;
        };
        Device* dev = nullptr;
        BufferPtr gate_buf;     // Optional [capacity, ff_dim, gate_row_bytes] when is_gated == true
        BufferPtr up_buf;       // [capacity, ff_dim, up_row_bytes]
        BufferPtr down_buf;     // [capacity, lat_dim, dn_row_bytes]
        bool is_gated = false;
        bool split_mxfp4 = false;
        DType gate_dtype = DType::MXFP4;
        DType up_dtype = DType::MXFP4;
        DType down_dtype = DType::MXFP4;
        uint32_t capacity = 0;
        uint32_t used = 0;
        uint32_t clock_hand = 0;
        uint32_t num_layers = 0;
        uint32_t num_experts = 0;
        uint32_t lat_dim = 0;
        uint32_t ff_dim = 0;
        std::size_t gate_exp_bytes = 0;
        std::size_t up_exp_bytes = 0;
        std::size_t dn_exp_bytes = 0;
        std::vector<SlotMeta> slots;
        std::vector<int32_t> slot_map;      // [num_layers * num_experts] -> slot idx or -1
        std::vector<uint32_t> hit_counts;   // [num_layers * num_experts] -> LFU heat counter (all tiers!)
        uint64_t total_evictions = 0;
        std::atomic<uint64_t> epoch{1};
        std::atomic<uint32_t> cold_prewarm_slots{0};

        // Async background H2D promotion worker (uses Device::copy_to_device_bg on dedicated DMA stream!)
        mutable std::shared_mutex mu;
        std::mutex q_mu;
        std::condition_variable q_cv;
        std::deque<PendingPromo> promo_queue;
        std::thread worker;
        bool stop_worker = false;

        bool active() const noexcept {
            return dev != nullptr && capacity > 0 && up_buf && down_buf && (!is_gated || gate_buf);
        }
        int32_t lookup(uint32_t layer, uint32_t eid) noexcept {
            const std::size_t key = static_cast<std::size_t>(layer) * num_experts + eid;
            const int32_t s = slot_map[key];
            if (s >= 0) {
                auto& m = slots[static_cast<std::size_t>(s)];
                m.clock_ref = 2u;
                m.last_used_epoch = epoch.load(std::memory_order_relaxed);
                ++hit_counts[key];
            }
            return s;
        }
        void stop() {
            if (!worker.joinable()) return;
            {
                std::lock_guard<std::mutex> lk(q_mu);
                stop_worker = true;
                promo_queue.clear();
            }
            q_cv.notify_all();
            worker.join();
        }
    };

    // Tier 2: Independent asynchronous read-only Host RAM Expert Cache (Regime 3: warmer experts, lazy 4 KiB slabs).
    // Strictly backed by immutable Tier 3 (NVMe mmap); zero cross-tier coherency or critical-path memcpy stalls.
    struct RamExpertCache {
        struct SlotMeta {
            uint32_t layer = 0;
            uint32_t eid = 0;
            uint8_t clock_ref = 0;
            bool valid = false;
        };
        struct PendingCopy {
            uint32_t layer = 0;
            uint32_t eid = 0;
            const uint8_t* src_gate = nullptr;
            const uint8_t* src_up = nullptr;
            const uint8_t* src_dn = nullptr;
        };
        static constexpr uint32_t kSlotsPerSlab = 64u;
        bool is_gated = false;
        uint32_t capacity = 0;
        uint32_t used = 0;
        uint32_t clock_hand = 0;
        uint32_t num_layers = 0;
        uint32_t num_experts = 0;
        std::size_t gate_exp_bytes = 0;
        std::size_t up_exp_bytes = 0;
        std::size_t dn_exp_bytes = 0;
        std::vector<std::unique_ptr<uint8_t[]>> gate_slabs;
        std::vector<std::unique_ptr<uint8_t[]>> up_slabs;
        std::vector<std::unique_ptr<uint8_t[]>> dn_slabs;
        std::vector<SlotMeta> slots;
        std::vector<int32_t> slot_map;     // [num_layers * num_experts] -> ram slot or -1
        uint64_t total_evictions = 0;

        // Async background worker state (shared_lock during CPU reads; unique_lock only for ~20ns slot publish/evict)
        mutable std::shared_mutex mu;
        std::mutex q_mu;
        std::condition_variable q_cv;
        std::deque<PendingCopy> copy_queue;
        std::thread worker;
        bool stop_worker = false;

        bool active() const noexcept { return capacity > 0; }
        int32_t lookup_locked(uint32_t layer, uint32_t eid) noexcept {
            const int32_t s = slot_map[static_cast<std::size_t>(layer) * num_experts + eid];
            if (s >= 0) {
                slots[static_cast<std::size_t>(s)].clock_ref = 2u;
            }
            return s;
        }
        uint8_t* gate_ptr(uint32_t slot) noexcept {
            return is_gated ? (gate_slabs[slot / kSlotsPerSlab].get() +
                               static_cast<std::size_t>(slot % kSlotsPerSlab) * gate_exp_bytes)
                            : nullptr;
        }
        uint8_t* up_ptr(uint32_t slot) noexcept {
            return up_slabs[slot / kSlotsPerSlab].get() +
                   static_cast<std::size_t>(slot % kSlotsPerSlab) * up_exp_bytes;
        }
        uint8_t* dn_ptr(uint32_t slot) noexcept {
            return dn_slabs[slot / kSlotsPerSlab].get() +
                   static_cast<std::size_t>(slot % kSlotsPerSlab) * dn_exp_bytes;
        }
        const uint8_t* gate_ptr(uint32_t slot) const noexcept {
            return is_gated ? (gate_slabs[slot / kSlotsPerSlab].get() +
                               static_cast<std::size_t>(slot % kSlotsPerSlab) * gate_exp_bytes)
                            : nullptr;
        }
        const uint8_t* up_ptr(uint32_t slot) const noexcept {
            return up_slabs[slot / kSlotsPerSlab].get() +
                   static_cast<std::size_t>(slot % kSlotsPerSlab) * up_exp_bytes;
        }
        const uint8_t* dn_ptr(uint32_t slot) const noexcept {
            return dn_slabs[slot / kSlotsPerSlab].get() +
                   static_cast<std::size_t>(slot % kSlotsPerSlab) * dn_exp_bytes;
        }
        bool ensure_slab(uint32_t slot);
        void stop() {
            {
                std::lock_guard<std::mutex> lock(q_mu);
                stop_worker = true;
            }
            q_cv.notify_all();
            if (worker.joinable()) worker.join();
        }
    };

    // Persistent per-device activation scratch arena (eliminates ~420 allocations/token!).
    struct DeviceScratch {
        BufferPtr h_a, h_b;
        BufferPtr norm, proj_out, post_norm;
        BufferPtr qg, q, q_gate, k, v, attn_out;
        BufferPtr gate, up, act, down, co_norm, co_up;
        BufferPtr ids, emb_pin, lm_h, lm_norm, logits;
        BufferPtr rr_seg_q, rr_seg_k_tail, rr_seg_k, rr_seg_v, rr_seg_o;
        BufferPtr npu_a, npu_c;
        BufferPtr npu_a_gpu, npu_c_gpu;
        Device* npu_peer_gpu = nullptr;
        // Hyper-Connection & GDN & MoE & PLE scratch
        BufferPtr hc_n, hc_lo_inj, hc_lo, hc_inj, hc_inj_b, hc_gate, hc_x, ple_emb;
        BufferPtr g4_ple_tok, g4_ple_all, g4_ple_layer, g4_ple_slice, g4_ple_gate, g4_ple_act, g4_ple_proj, g4_ple_out;
        BufferPtr tp_packed_ar;
        BufferPtr gdn_qkvz, gdn_ba, gdn_out;
        BufferPtr moe_logits, moe_out, shexp_gate, shexp_up, shexp_act, shexp_out, shexp_sg;
        BufferPtr moe_shortcut, moe_latent, moe_latent_out, moe_latent_norm;
        // Persistent HostPinned staging & GPU cache dispatch buffers for hybrid MXFP4 MoE
        BufferPtr moe_rl_pin[2], moe_lat_pin[2], moe_out_pin[2];
        BufferPtr moe_gpu_ids, moe_gpu_w, moe_gpu_slot_map, moe_gpu_meta_pin, moe_host_part;
        // Double-buffered PCIe streaming GPU MXFP4/NVFP4 prefill tile buffers (2 x 12 experts)
        BufferPtr moe_stream_gate[2], moe_stream_up[2], moe_stream_dn[2];
        BufferPtr moe_stream_pin_gate[2], moe_stream_pin_up[2], moe_stream_pin_dn[2];
        BufferPtr moe_stream_ids[2], moe_stream_w[2];
        BufferPtr moe_stream_pin_meta;
    };
    DeviceScratch& scratch_for(Device& dev) { return scratch_[&dev]; }
    StatusOr<BufferPtr> ensure_scratch(Device& dev, BufferPtr& slot, std::size_t bytes);
    StatusOr<BufferPtr> ensure_scratch_shared(Device& dev, BufferPtr& slot, std::size_t bytes);

    ModelConfig cfg_{};
    PlacementPlan plan_{};
    Tokenizer tokenizer_{};
    std::string chat_template_;
    PagedKVCache kv_cache_{};
    QsPolicy qs_policy_{};
    uint64_t qs_auto_kv_budget_bytes_ = 0u;
    std::vector<KVDType> qs_auto_layer_min_dtypes_;
    std::vector<float>   qs_auto_layer_wo_rms_;
    std::vector<float>   qs_auto_layer_scores_;
    std::vector<float>   qs_auto_live_res_ratios_;
    std::vector<uint8_t> qs_auto_layer_live_probed_;
    uint32_t             qs_auto_last_active_slot_ = 0u;
    uint32_t             qs_auto_live_adapted_count_ = 0u;
    float                qs_auto_last_h_rms_ = 0.0f;
    bool                 qs_auto_any_adaptable_ = false;
    ExecStats stats_{};
    MoeHeatTracker moe_heat_{};
    std::vector<int32_t> cached_prefix_tokens_;
    std::unordered_map<std::string, std::shared_ptr<LoraAdapter>> loras_;
    std::shared_ptr<LoraAdapter> active_lora_;
    std::vector<MergedWeightBackup> merged_lora_backups_;
    std::vector<std::shared_ptr<ControlVector>> cvecs_;
    std::unordered_map<Device*, DeviceScratch> scratch_;
    std::unordered_map<Device*, GpuExpertCache> gpu_exp_caches_{};
    GpuExpertCache* gpu_cache_for(Device* d) noexcept {
        auto it = gpu_exp_caches_.find(d);
        return (it != gpu_exp_caches_.end() && it->second.active()) ? &it->second : nullptr;
    }
    GpuExpertCache gpu_exp_cache_{};
    std::atomic<bool>* gen_cancel_ = nullptr;
    RamExpertCache ram_exp_cache_{};
    // Speculative next-MoE-layer NVMe lookahead prefetch table (hides cold NVMe majflt!)
    std::vector<int32_t> next_moe_layer_;
    std::vector<std::array<int32_t, 4>> layer_nvme_prefetch_;

    // Optional fine-grained MoE timing breakdown (enabled only when SI_PROFILE_MOE=1)
    bool profile_moe_ = false;
    double prof_d2h_ms_ = 0.0;
    double prof_gpu_ms_ = 0.0;
    double prof_cpu_ms_ = 0.0;
    double prof_comb_ms_ = 0.0;
    double prof_vpromo_ms_ = 0.0;
    double prof_rcache_ms_ = 0.0;

    // Dual-GPU P2P TP=2 peer state (Rank 1 mirror of layers_ and LM head)
    bool tp_full_active_ = false;
    Device* tp_peer_dev_ = nullptr;
    std::vector<LayerWeights> tp_peer_layers_;
    std::unique_ptr<CommGroup> tp_full_comm_;
    WeightBuf tp_peer_token_embd_, tp_peer_output_norm_, tp_peer_hc_head_read_, tp_peer_lm_head_;
    WeightBuf tp_peer_g4_ple_model_proj_, tp_peer_g4_ple_proj_norm_;
    HcWeights tp_peer_output_hc_;
    uint32_t tp_vocab_starts_[2] = {0, 0};
    uint32_t tp_vocab_counts_[2] = {0, 0};
    uint32_t tp_moe_ff_starts_[2] = {0, 0};
    uint32_t tp_moe_ff_counts_[2] = {0, 0};
    uint32_t tp_shexp_ff_starts_[2] = {0, 0};
    uint32_t tp_shexp_ff_counts_[2] = {0, 0};
    BufferPtr tp_last_h0_;
    BufferPtr tp_last_h1_;
    bool tp_zc_moe_active_ = false;
    BufferPtr zc_host_up_buf_[2];
    BufferPtr zc_host_down_buf_[2];

    // Zero-Sync GPU-Driven CPU Tail for TP=2 Regime 2 (inside M<=8 HIP Graph, 0 d2h syncs!)
    bool tp_cputail_active_ = false;
    bool cputail_armed_ = false;
    std::vector<uint32_t> cputail_moe_layers_;
    BufferPtr cputail_ring_buf_;    // HostPinned (GPU-mapped) CpuTailLayerSlot[n_moe_layers] on dev0
    BufferPtr cputail_dseq_buf_;    // DeviceLocal uint32_t[n_moe_layers * 2] on dev0
    BufferPtr cputail_hits_buf_;    // HostPinned (GPU-mapped) uint32_t[num_layers * E] on dev0
    uint32_t cputail_lat_dim_ = 0u;
    uint32_t cputail_total_ff_ = 0u;
    uint32_t cputail_step_seq_ = 0u;
    uint64_t cputail_total_misses_ = 0u;
    std::vector<uint32_t> cputail_last_hits_;
    std::vector<uint32_t> cputail_cpu_miss_hits_;
    uint32_t cputail_hits_sync_step_ = 0u;
    std::thread cputail_worker_;
    std::thread promo_bg_thread_;
    std::mutex promo_bg_mu_;
    std::condition_variable promo_bg_cv_;
    bool promo_bg_stop_ = false;
    bool promo_bg_busy_ = false;
    uint32_t promo_bg_budget_ = 0u;
    std::mutex cputail_mu_;
    std::condition_variable cputail_cv_;
    bool cputail_stop_ = false;
    std::atomic<bool> cputail_abort_{false};
    bool cputail_busy_ = false;
    uint32_t cputail_target_seq_ = 0u;
    void cputail_begin_step(uint32_t seq_q);
    void cputail_end_step(bool abort = false, bool keep_spin = false);
    void cputail_release_spin();
    void cputail_stop_worker();

    // Persistent bounded-spin peer launcher for concurrent Dual-GPU TP=2 HIP Graph submission (~0us launch skew, 0% idle CPU)
    std::thread tp_launch_worker_;
    std::mutex tp_launch_mu_;
    std::condition_variable tp_launch_cv_;
    std::atomic<uint64_t> tp_launch_req_{0};
    std::atomic<uint64_t> tp_launch_done_{0};
    std::atomic<bool> tp_launch_stop_{false};
    std::atomic<bool> tp_launch_sleeping_{false};
    Device* tp_launch_dev_ = nullptr;
    uint32_t tp_launch_pos_ = 0u;
    uint32_t tp_launch_slot_ = 0u;
    Status tp_launch_status_ = Status::ok();
    bool tp2_argmax_batched_ = false;
    Status launch_tp2_graph_pair(Device& dev0, Device& dev1, uint32_t pos_offset, uint32_t gslot);
    void tp_launch_stop_worker();
    void cputail_promote_hot_experts_tp2(uint32_t max_promos, bool use_bg_stream = false);
    void cputail_start_async_promote_tp2(uint32_t max_promos);
    void cputail_finish_async_promote_tp2();
    // Persistent HostPinned staging ring for zero-stall async hot-expert promotions (TP=2 Regime 2)
    static constexpr uint32_t kPromoRingSlots = 8u;
    BufferPtr promo_up_pin_[2];
    BufferPtr promo_dn_pin_[2];
    BufferPtr promo_slot_pin_[2];
    uint32_t  promo_ring_idx_ = 0u;
    uint32_t  promo_ring_epoch_used_ = 0u;

    // Native MTP (Multi-Token Prediction) state for Dual-GPU TP=2 (Qwen4 HC & NemoChonk ML5)
    enum class MtpKind : uint8_t { None = 0, Qwen4Hc = 1, NemoChonkMl5 = 2 };
    struct MtpState {
        MtpKind kind = MtpKind::None;
        uint32_t depth = 0u;
        uint32_t kv_len = 0u;
        uint32_t max_seq_len = 0u;
        bool swap_eh = false;
        WeightBuf enorm[2];
        WeightBuf hnorm[2];
        WeightBuf fc_e[2];
        WeightBuf fc_h[2];
        WeightBuf out_norm[2];
        HcWeights head_hc[2];
        LayerWeights layer[2];
        BufferPtr kv_k[2];
        BufferPtr kv_v[2];
        BufferPtr carry_h[2];
        BufferPtr draft_lm_head[2];   // Compact U2G64 (NemoChonk) or U4G64 (Qwen4) draft-only lm_head!
        bool draft_lm_head_is_u4 = false;
        BufferPtr scratch_a[2], scratch_b[2], scratch_c[2], scratch_d[2], scratch_e[2];
        // Per-token on-GPU recurrent state snapshots for zero-recompute MTP rollback (slots 0..kMaxSnaps-1).
        static constexpr uint32_t kMaxSnaps = 8u;
        bool snap_active = false;
        std::vector<std::array<BufferPtr, 2>> snap_conv[kMaxSnaps];
        std::vector<std::array<BufferPtr, 2>> snap_ssm[kMaxSnaps];
        std::vector<std::array<BufferPtr, 2>> snap_conv_slab;
        std::vector<std::array<BufferPtr, 2>> snap_ssm_slab;
        std::array<BufferPtr, 2> snap_ple[kMaxSnaps];
        BufferPtr gdn_1_qkvz[2], gdn_1_z[2], gdn_1_ba[2], gdn_1_a[2], gdn_1_out[2];
        BufferPtr ple_1_pk[2], ple_1_pv[2], ple_1_h[2];
        MtpStats stats{};
    };
    MtpState mtp_{};

    Status load_mtp_nemochonk_tp2(const ModelArchive& archive);
    void build_mtp_draft_lm_head_tp2();
    Status ensure_mtp_snaps_tp2(uint32_t max_slots);
    Status restore_mtp_snap_tp2(uint32_t snap_idx);
    Status mtp_run_block_tp2(std::span<const int32_t> next_tokens,
                             const Buffer& h0_in, const Buffer& h1_in,
                             uint32_t kv_pos, bool compute_last_logits,
                             BufferPtr& out_h0, BufferPtr& out_h1,
                             int32_t* out_argmax_tok = nullptr,
                             bool pre_uploaded_emb = false,
                             bool skip_argmax_read = false);
    StatusOr<std::vector<int32_t>> generate_mtp_tp2(
        std::span<const int32_t> prompt_tokens,
        uint32_t max_new_tokens,
        const SamplerConfig& sampler_cfg,
        const std::function<void(int32_t)>& on_token);
    StatusOr<std::vector<int32_t>> run_lm_head_argmax_batch_tp2(
        Buffer& h0, Buffer& h1, uint32_t seq_q,
        BufferPtr* out_normed0 = nullptr, BufferPtr* out_normed1 = nullptr);

    // Owned host storage for Regime 2 preloaded RAM tensors, Qwen4 PLE n-gram table, and Regime 3 NVMe mmaps.
    std::vector<MmapFile> host_mmaps_;
    struct Qwen4MtpHead {
        bool active = false;
        Device* dev = nullptr;
        WeightBuf enorm, hnorm;          // F32 [H], [HC*H]
        WeightBuf eh_proj_e, eh_proj_h;  // Split Q4_0 [H, H] and [H, H] from blk.40.nextn.eh_proj
        HcWeights hc_head;               // blk.40.nextn.hc_head_{norm,down,up}
        HcWeights hc_attn, hc_ffn;       // blk.40.hc_{attn,ffn}_{norm,down_inject,up}
        WeightBuf wq, wk, wv, wo;        // blk.40.attn_{q,k,v,output}
        WeightBuf q_norm, k_norm;        // blk.40.attn_{q,k}_norm
        WeightBuf moe_router;            // blk.40.ffn_gate_inp (F32)
        WeightBuf shexp_gate, shexp_up, shexp_down, shexp_gate_inp;
        WeightBuf gpu_gate_exps, gpu_up_exps, gpu_down_exps;  // Optional VRAM Q4_0 / Q2_K blk.40 experts (0 CPU sync!)
        HostStackedExps host_gate_exps, host_up_exps, host_down_exps;
        std::vector<std::unique_ptr<uint8_t[]>> ram_bufs;

        // Dedicated 1-layer KV cache for MTP attention
        BufferPtr kv_k, kv_v;
        uint32_t kv_max_seq = 0;
        KVDType kv_dtype = KVDType::I8;

        // Optional 2-bit symmetric top-128 exact-reranked draft LM head (~72 MiB VRAM, 0.09 ms vs 0.60 ms!)
        BufferPtr dhead_signs, dhead_scales;
        uint32_t dhead_vocab = 0u;
        bool dhead_1bit_ready = false;

        // Multi-slot CUDA Graph state:
        // slot 1 = M=K+1 verify, slot 2 = blk.40 draft Part 1 (pre-MoE + shexp), slot 3 = blk.40 draft Part 2 (post-MoE + 2-bit head)
        uint32_t verify_graph_m = 0u;
        int verify_graph_state = 0;
        uint32_t verify1_graph_m = 0u;
        int verify1_graph_state = 0;
        uint32_t suf_graph_m = 0u;
        int suf_graph_state = 0;
        int draft_graph_state = 0;
        int kvref_graph_state[2] = {0, 0};
        int rb_graph_state[3] = {0, 0, 0};
        bool verify_has_batched_argmax = false;

        // Persistent scratch buffers
        BufferPtr h_carry;          // [HC*H] F32
        BufferPtr last_trunk_h;     // [max_M, HC*H] F32
        BufferPtr h_norm_b, e_raw_b, e_norm_b, e_proj_b, e_wide_b, res_hc_b;
        BufferPtr verify_logits;    // [max_M, vocab] F32
        BufferPtr verify_norm;      // [max_M, H] F32
        BufferPtr rtr_pin, x_pin, out_pin, emb_pin;
        BufferPtr verify_emb_pin, verify_ple_pin;
        BufferPtr shexp_out_b;      // [H] F32 persistent for draft CUDA Graph

        // GDN + PLE rollback snapshots (allocated lazily on first MTP decode step)
        std::vector<BufferPtr> gdn_snap_conv;
        std::vector<BufferPtr> gdn_snap_ssm;
        std::vector<BufferPtr> gdn_save_qkvz;
        std::vector<BufferPtr> gdn_save_ba;
        std::vector<BufferPtr> gdn_save_a;
        PleState ple_snap_state;
        BufferPtr ple_snap_conv_hist;
        BufferPtr ple_save_pk;
        BufferPtr ple_save_pv;
        BufferPtr ple_save_h_in;
        bool gdn_snaps_ready = false;
    };

    Status load_qwen4_mtp(const ModelArchive& archive, Device& dev, uint32_t max_seq_len, KVDType kv_dtype);
    Status mtp_ensure_gdn_snaps(uint32_t max_m);
    Status mtp_snapshot_gdn();
    Status mtp_rollback_gdn(uint32_t accepted_tokens);
    Status mtp_kv_prefill(const Buffer& h_wide, std::span<const int32_t> next_tokens, uint32_t mtp_pos_offset);
    StatusOr<int32_t> mtp_draft_step(const Buffer& h_in, int32_t tok_id, uint32_t mtp_pos, Buffer& h_out);
    StatusOr<std::vector<int32_t>> generate_suffix_spec(
        std::span<const int32_t> prompt_tokens,
        uint32_t max_new_tokens,
        const SamplerConfig& sampler_cfg,
        const std::function<void(int32_t)>& on_token);
    StatusOr<std::vector<int32_t>> generate_qwen4_mtp(
        std::span<const int32_t> prompt_tokens,
        uint32_t max_new_tokens,
        const SamplerConfig& sampler_cfg,
        const std::function<void(int32_t)>& on_token);

    struct Inkling2ControllerWeights {
        uint32_t rank = 0u;
        WeightBuf down, gain, forget;
    };
    struct Inkling2LayerWeights {
        Device* dev = nullptr;
        Device* ffn_dev = nullptr;
        bool is_full = false;
        uint32_t head_dim = 128u;
        uint32_t extent = 1024u;
        uint32_t window = 0u;
        WeightBuf attn_res_q, mlp_res_q, msg_q;
        Inkling2ControllerWeights ctrl_attn, ctrl_k, ctrl_v, ctrl_mlp;
        WeightBuf q_input_norm, k_input_norm, v_input_norm, attn_norm, mlp_norm;
        WeightBuf wq, wk, wv, wr, w_sink, w_gate, wo;
        WeightBuf q_l2_scale, r_l2_scale, rel_proj_t;
        WeightBuf k_sconv_taps, v_sconv_taps, attn_sconv_taps, mlp_sconv_taps;
        WeightBuf k_sconv_dyn_w, v_sconv_dyn_w;
        WeightBuf moe_router;
        std::vector<float> moe_router_bias;
        std::vector<WeightBuf> gate_exps, up_exps, down_exps;
    };
    struct Inkling2AppState {
        Device* dev = nullptr;
        std::size_t kv_elems = 0u;
        std::size_t h_elems = 0u;
        BufferPtr k_sconv_state, v_sconv_state, attn_sconv_state, mlp_sconv_state;
    };
    struct Inkling2ModelData {
        bool active = false;
        WeightBuf embed_norm;
        WeightBuf output_res_q;
        std::vector<Inkling2LayerWeights> layers;
        std::vector<Inkling2AppState> app_states;
    };
    Inkling2ModelData inkling2_{};
    uint32_t effective_vocab_size() const noexcept {
        return (cfg_.unpadded_vocab_size > 0u && cfg_.unpadded_vocab_size < cfg_.vocab_size)
                   ? cfg_.unpadded_vocab_size : cfg_.vocab_size;
    }
    Status load_inkling2_model(const ModelArchive& archive);
    StatusOr<std::pair<Device*, BufferPtr>> forward_inkling2_trunk(
        Device* cur_dev, BufferPtr h_buf, uint32_t seq_q, uint32_t pos_offset);

    struct Hy4EngramWeights {
        uint32_t n_ngram = 3u;
        uint32_t heads_per_ngram = 8u;
        uint32_t total_heads = 16u;
        uint32_t head_dim = 96u;
        PleTableView table{};
        std::vector<int64_t> multipliers;
        std::vector<int64_t> head_primes;
        std::vector<int64_t> head_offsets;
        std::vector<float> lookup_norm;  // [total_heads, head_dim]
        WeightBuf kv_w;                  // [(HC + 1) * H, total_heads * head_dim]
        std::vector<float> kv_b;         // [(HC + 1) * H]
        std::vector<float> gate_w;       // [HC, H] (norm_key * norm_query)
        std::vector<float> pre_gamma;    // [H]
        std::vector<float> hc_scale;     // [HC, H]
    };
    struct Hy4LayerWeights {
        Device* dev = nullptr;
        Device* ffn_dev = nullptr;
        bool is_sparse = false;
        bool is_moe = false;
        bool has_indexer = false;
        bool has_engram = false;
        uint32_t num_heads = 32u;
        uint32_t window = 0u;
        float rope_theta = 10000.0f;
        std::vector<double> rope_inv_freq; // Precomputed [rope_d / 2]

        std::vector<float> attn_hc_fn, attn_hc_base, attn_hc_scale;
        std::vector<float> ffn_hc_fn, ffn_hc_base, ffn_hc_scale;
        std::vector<float> input_norm, post_attn_norm, ffn_norm, ffn_post_norm;
        std::vector<float> q_a_norm, kv_a_norm;
        std::vector<float> attn_sinks;
        WeightBuf wq_a, wq_b, wkv_a, w_attn_gate, wo;
        std::vector<float> k_b_f32;  // [num_heads, kv_lora_rank, qk_nope_head_dim]
        std::vector<float> v_b_f32;  // [num_heads, v_head_dim, kv_lora_rank]

        // Compressed Indexer (IndexPool)
        WeightBuf idx_wq_b, idx_wk, idx_weights_proj;
        std::vector<float> idx_k_norm, idx_kpool_value, idx_kpool_gate, idx_kpool_ape, idx_kpool_norm;

        // Engram layer
        Hy4EngramWeights engram{};

        // Dense FFN (layer 0) or LatentMoE (layers 1..L-1)
        WeightBuf w_gate, w_up, w_down;
        std::vector<float> moe_router_f32;
        std::vector<float> moe_router_bias;
        WeightBuf moe_latent_down, moe_latent_up;
        WeightBuf shexp_gate, shexp_up, shexp_down;
        std::vector<WeightBuf> gate_exps, up_exps, down_exps;
        bool host_stacked_exps = false;
        const void* host_gate_ptr = nullptr;
        const void* host_up_ptr = nullptr;
        const void* host_down_ptr = nullptr;
        DType host_gate_dtype = DType::F32;
        DType host_up_dtype = DType::F32;
        DType host_down_dtype = DType::F32;
        float host_gate_scale = 1.0f;
        float host_up_scale = 1.0f;
        float host_down_scale = 1.0f;
        std::size_t host_gate_eb = 0u;
        std::size_t host_up_eb = 0u;
        std::size_t host_down_eb = 0u;
    };
    struct Hy4LayerState {
        std::vector<float> kv_cache;        // [max_seq_len, kv_lora_rank + qk_rope_head_dim]
        uint32_t kv_len = 0u;
        std::vector<float> idx_pool_cache;  // [max_groups, idx_hd]
        std::vector<float> idx_tail_keys;   // [kpool, idx_hd]
        uint32_t idx_groups = 0u;
        uint32_t idx_tail_len = 0u;
        uint32_t idx_tail_start_pos = 0u;
    };
    struct Hy4FlashModelData {
        bool active = false;
        uint32_t hc_mult = 4u;
        uint32_t max_seq_len = 0u;
        std::vector<float> hc_head_fn, hc_head_base;
        float hc_head_scale = 1.0f;
        std::vector<int32_t> engram_token_map;
        int32_t engram_pad_id = 0;
        std::vector<int32_t> tok_hist;
        std::vector<Hy4LayerWeights> layers;
        std::vector<Hy4LayerState> layer_states;
        std::unordered_map<Device*, BufferPtr> scratch_a;
        std::unordered_map<Device*, BufferPtr> scratch_c;
        std::unique_ptr<ThreadPool> pool;
        struct ForwardScratch {
            std::vector<float> h_embed, h_streams, sub_in, normed, post_w, sub_out, sub_out_norm;
            std::vector<float> eng_emb, eng_kv, q_lat, q_resid, q_full, kv_a, attn_gate, q_abs;
            std::vector<float> iq, ik_raw, ik, iw, attn_ctx;
            std::vector<float> gate_b, up_b, routed_in, exp_out, e_gate, e_up, e_down, r_probs;
            std::vector<float> sh_g, sh_u, sh_o, final_h;
            std::vector<uint8_t> valid_tok;
            std::vector<std::pair<float, uint32_t>> r_scores;
            std::vector<std::vector<uint32_t>> selected_keys;
        } fwd;
    };
    Hy4FlashModelData hy4_{};
    Status load_hy4_flash_model(const ModelArchive& archive);
    void reset_hy4_flash_state();
    StatusOr<std::pair<Device*, BufferPtr>> forward_hy4_flash_trunk(
        Device* cur_dev, BufferPtr h_buf, uint32_t seq_q, uint32_t pos_offset,
        std::span<const int32_t> tokens);

    Qwen4MtpHead qwen4_mtp_{};
    uint32_t mtp_draft_k_ = 3u;
    bool mtp_saving_gdn_inputs_ = false;
    uint32_t mtp_saved_gdn_seq_ = 0u;

    std::vector<std::unique_ptr<uint8_t[]>> ram_full_bufs_;
    std::vector<std::shared_ptr<std::vector<uint8_t>>> ram_shared_bufs_;
    std::vector<std::pair<Device*, void*>> pinned_ram_regs_;
    bool ram_full_pinned_ = false;
    std::vector<uint8_t> ple_ram_buf_;
    WeightBuf g4_ple_model_proj_, g4_ple_proj_norm_;
    PleTableView ple_table_{};
    PleState ple_state_{};
    PleTableView host_tok_embd_{};  // Non-empty when token_embd is kept zero-copy on host to save VRAM
    float host_tok_embd_scale_ = 1.0f;

    // Single-GPU M==1 CUDA Graph decode capture state
    enum class DecodeGraphState { Cold, Warmed, Captured, Disabled };
    DecodeGraphState decode_graph_state_ = DecodeGraphState::Cold;
    DecodeGraphState tp2_graph_state_ = DecodeGraphState::Cold;
    bool tp2_graph_eligible_ = false;
    Device* decode_graph_dev_ = nullptr;
    bool pre_uploaded_decode_ = false;
    uint32_t ple_layer_count_ = 0u;
    bool single_gpu_graph_eligible_ = false;
    bool single_gpu_argmax_batched_ = false;

    WeightBuf token_embd_;
    // Encoder embeddings & post-pooling heads (BERT/RoBERTa/XLM-R/Jina-v3/Jina-Reranker-v3.5/ModernBERT/Qwen3-Embedding)
    std::vector<float> pos_embd_host_;
    uint32_t pos_embd_rows_ = 0u;
    std::vector<float> token_type_embd_host_;
    uint32_t token_type_embd_rows_ = 0u;
    std::vector<float> embed_ln_w_, embed_ln_b_;
    std::vector<float> output_norm_w_, output_norm_b_;
    std::vector<int32_t> active_token_type_ids_; // Optional segment IDs (0=query, 1=doc) for cross-encoder pairs
    int32_t active_task_id_ = -1;                // Jina-v3 active task LoRA adapter index (-1 = disabled)

    struct JinaProjector {
        bool active = false;
        uint32_t in_dim = 0u, hid_dim = 0u, out_dim = 0u;
        std::vector<float> w0, b0, w2, b2;
    } jina_proj_;

    struct DenseHead {
        bool active = false;
        uint32_t in_dim = 0u, out_dim = 0u;
        bool use_tanh = false;
        std::vector<float> w, b;
    } dense_head_;

    struct ClassifierHead {
        bool active = false;
        bool roberta_style = false; // classifier.dense + tanh + classifier.out_proj
        uint32_t in_dim = 0u, hid_dim = 0u, out_dim = 0u;
        std::vector<float> pool_w, pool_b;
        std::vector<float> dense_w, dense_b;
        std::vector<float> out_w, out_b;
    } cls_head_;

    Status run_layernorm_buf(Device& dev, const Buffer& in,
                             const std::vector<float>& w, const std::vector<float>& b,
                             Buffer& out, uint32_t rows, uint32_t cols, float eps) const;
    StatusOr<std::vector<float>> forward_trunk_final_norm_host(std::span<const int32_t> tokens);
    enum class PackedReadout : uint8_t { Last = 0, Cls = 1, Mean = 2, All = 3 };
    bool can_batched_packed_rerank() const noexcept;
    StatusOr<std::vector<float>> forward_batched_packed(
        std::span<const int32_t> prefix_ids,
        const std::vector<std::vector<int32_t>>& seqs,
        const std::vector<std::vector<int32_t>>* token_type_seqs,
        PackedReadout readout);
    StatusOr<std::vector<float>> forward_batched_prefix_tails(
        std::span<const int32_t> prefix_ids,
        const std::vector<std::vector<int32_t>>& tails);
    Status ensure_yes_no_head_rows(int32_t yes_id, int32_t no_id);
    bool score_yes_no_cached(const float* normed_h, int32_t yes_id, int32_t no_id,
                             float& out_yes, float& out_no) const noexcept;
    int32_t resolve_task_id(std::string_view task) const noexcept;
    std::vector<int32_t> prepare_embed_tokens(std::span<const int32_t> tokens, const EmbedOptions& opts) const;
    void postprocess_embed_vec(std::vector<float>& v, const EmbedOptions& opts) const;

    std::unique_ptr<VisionEncoder> vision_encoder_;
    std::unique_ptr<AudioEncoder> audio_encoder_;
    WeightBuf output_norm_;
    std::vector<float> output_attn_res_q_;
    std::vector<float> output_attn_res_norm_;
    std::vector<std::vector<float>> dsa_app_k_caches_;
    Status run_gated_act(Device& dev, Stream& s, const Buffer& gate, const Buffer& up,
                         Buffer& out, std::size_t count) const;
    WeightBuf hc_head_read_;        // NemoChonk static HC head read [hc_count]
    HcWeights output_hc_;           // Qwen4-Exp final HC collapse (replaces output_norm_)
    WeightBuf lm_head_;
    int32_t cached_yes_no_ids_[2] = {-1, -1};
    std::vector<float> cached_yes_no_w_[2];
    std::vector<LayerWeights> layers_;
    Device* co_prefill_dev_ = nullptr;
    float co_prefill_cpu_frac_ = 0.22f;
    bool has_npu_prefill_ = false;

    // Persistent zero-spin event-driven helper threads for concurrent 2-way/3-way prefill
    // (eliminates per-GEMM pthread_create/join overhead without busy-spinning).
    struct CoSlot {
        std::thread thr;
        std::mutex mu;
        std::condition_variable cv_start;
        std::condition_variable cv_done;
        std::function<Status()> task;
        Status result = Status::ok();
        bool has_work = false;
        bool stop = false;
        void ensure_started() {
            if (thr.joinable()) return;
            thr = std::thread([this] {
                for (;;) {
                    std::function<Status()> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_start.wait(lk, [&] { return has_work || stop; });
                        if (stop) return;
                        fn = std::move(task);
                    }
                    Status r = fn ? fn() : Status::ok();
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        result = std::move(r);
                        has_work = false;
                    }
                    cv_done.notify_one();
                }
            });
        }
        void submit(std::function<Status()> fn) {
            ensure_started();
            {
                std::lock_guard<std::mutex> lk(mu);
                task = std::move(fn);
                has_work = true;
            }
            cv_start.notify_one();
        }
        Status wait() {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&] { return !has_work; });
            return result;
        }
        ~CoSlot() {
            if (!thr.joinable()) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_start.notify_one();
            thr.join();
        }
    };
    BufferPtr weightless_emb_norm_buf_; // [H] F32 ones for GPU weightless embedding RMSNorm (Muse Glimmer)
    // Gemma 4 E2B/E4B Per-Layer Input (PLE) global weights
    bool g4_ple_active_ = false;
    uint8_t prune_shared_kv_mode_ = 0u; // 0=off, 1=slice last token at n_own, 2=break at n_own (non-final prefill chunk)
    bool last_trunk_pruned_ = false;
    // DFlash2 block-diffusion drafter state
    std::unique_ptr<DFlash2Drafter> dflash2_;
    DFlash2Stats empty_dflash2_stats_{};
    bool dflash2_tap_active_ = false;
    uint32_t dflash2_tap_row_start_ = 0u;
    std::vector<float> dflash2_mask_emb_;
    // Interleaved async-streamed dense FFN layers (when VRAM < trunk + DFlash2)
    std::vector<uint32_t> streamed_ffn_layers_;
    BufferPtr ffn_stream_stage_[2];
    Device* ffn_stream_dev_ = nullptr;
    // Double-buffered pinned-RAM PCIe -> GPU prefill streaming for CPU-offloaded dense layers (e.g. Gemma 4 31B!)
    Device* dense_prefill_gpu_ = nullptr;
    BufferPtr dense_stream_stage_[2];
    BufferPtr dense_stream_a_;
    BufferPtr dense_stream_c_;
    BufferPtr dense_ffn_gate_;
    BufferPtr dense_ffn_up_;
    BufferPtr dense_ffn_act_;
    BufferPtr dense_attn_k_;
    BufferPtr dense_attn_v_;
    std::unordered_set<const void*> pinned_dense_ptrs_;
    std::unordered_map<const void*, float> dense_nvfp4_uniform_d_;
    bool pin_dense_host_once(Device& gdev, void* ptr, std::size_t bytes);
    float query_dense_nvfp4_uniform_d(const WeightBuf& w);
    void release_dense_stream_scratch() noexcept;
    Status lookup_raw_embedding_host(int32_t tok, float* dst);
    StatusOr<std::vector<int32_t>> generate_dflash2(
        std::span<const int32_t> prompt_tokens,
        uint32_t max_new_tokens,
        const SamplerConfig& sampler_cfg,
        const std::function<void(int32_t)>& on_token);
    // Gemma 4 Unified Assistant drafter state
    std::unique_ptr<Gemma4AssistantDrafter> g4_asst_;
    Gemma4AssistantStats empty_g4_asst_stats_{};
    uint32_t g4_asst_k_ = 4u;
    StatusOr<std::vector<int32_t>> generate_gemma4_assistant(
        std::span<const int32_t> prompt_tokens,
        uint32_t max_new_tokens,
        const SamplerConfig& sampler_cfg,
        const std::function<void(int32_t)>& on_token);
    mutable CoSlot co_gpu_slot_;
    mutable CoSlot co_npu_slot_;
};

// Decide whether an offloaded Per-Layer Embedding (PLE) table should be copied into heap RAM
// versus kept as zero-copy host mmap. On unified-memory APUs (e.g. Radeon 780M), GPU trunk weights
// share the same physical MemAvailable pool, so we reserve min(total_trunk_bytes, free_vram)
// before committing a large PLE table to heap RAM to prevent evicting GPU layers into NVMe Tier 3.
inline bool should_preload_ple_to_ram(uint64_t ple_bytes,
                                      uint64_t avail_ram,
                                      uint64_t total_trunk_bytes,
                                      uint64_t free_vram,
                                      bool unified_memory) noexcept {
    constexpr uint64_t kSmallPleBytes = 64ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kBaseHeadroom  = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    if (ple_bytes <= kSmallPleBytes) return true;
    // Always prioritize MoE experts / trunk weights in RAM over large PLE tables:
    //  - On unified-memory APUs, both GPU VRAM weights and host-RAM experts draw from avail_ram -> reserve total_trunk_bytes.
    //  - On discrete GPUs, overflow experts beyond free_vram need host RAM (Regime 2) -> reserve (total_trunk_bytes - free_vram).
    const uint64_t expert_ram_reserve = unified_memory
        ? total_trunk_bytes
        : ((total_trunk_bytes > free_vram) ? (total_trunk_bytes - free_vram) : 0ULL);
    const uint64_t need = ple_bytes + kBaseHeadroom + expert_ram_reserve;
    return need >= ple_bytes && avail_ram >= need;
}

} // namespace si
