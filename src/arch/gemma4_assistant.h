#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "model/model_config.h"
#include "runtime/kv_cache.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/status.h"

namespace si {

struct Gemma4AssistantConfig {
    uint32_t backbone_hidden_size = 0;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_layers = 0;
    uint32_t num_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t num_global_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t global_head_dim = 0;
    uint32_t sliding_window = 0;
    uint32_t vocab_size = 0;
    float rms_norm_eps = 1e-6f;
    float sliding_rope_theta = 10000.0f;
    float full_rope_theta = 1000000.0f;
    float full_partial_rotary_factor = 0.25f;
    bool full_rope_proportional = true;
    float final_logit_softcapping = 0.0f;
    std::vector<bool> layer_is_full;
};

struct Gemma4AssistantStats {
    uint64_t steps = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;

    double acceptance_rate() const noexcept {
        return proposed > 0 ? static_cast<double>(accepted) / static_cast<double>(proposed) : 0.0;
    }
    double avg_tokens_per_step() const noexcept {
        return steps > 0 ? static_cast<double>(accepted + steps) / static_cast<double>(steps) : 1.0;
    }
};

// Shared-KV serial MTP drafter for Gemma 4 Unified Assistant checkpoints
// (`model_type == "gemma4_unified_assistant"` / `Gemma4UnifiedAssistantForCausalLM`).
// Keeps no KV cache of its own: each draft layer attends directly into the trunk's
// last sliding / full KV cache at the committed position.
class Gemma4AssistantDrafter {
public:
    static bool is_gemma4_assistant_checkpoint(const std::string& path);
    static StatusOr<Gemma4AssistantConfig> parse_config(const std::string& path);

    static StatusOr<std::unique_ptr<Gemma4AssistantDrafter>> load(
        const std::string& path,
        const ModelConfig& trunk_cfg,
        Device& prefer_dev,
        Device& cpu_dev);

    const Gemma4AssistantConfig& config() const noexcept { return cfg_; }
    const Gemma4AssistantStats& stats() const noexcept { return stats_; }
    Gemma4AssistantStats& mutable_stats() noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }

    uint32_t last_sliding_trunk_layer() const noexcept { return last_sliding_layer_; }
    uint32_t last_full_trunk_layer() const noexcept { return last_full_layer_; }

    // Propose `draft_k` tokens starting from `anchor_token` and trunk's post-final-norm
    // hidden state `trunk_post_norm_h` ([backbone_hidden_size]).
    // When `out_draft_logits` is non-null (used for temperature > 0 lossless rejection sampling),
    // appends `draft_k` logit vectors of size `vocab_size` (after optional softcap) and picks
    // draft tokens via `sample_fn` if provided, else greedy argmax.
    StatusOr<std::vector<int32_t>> draft_tokens(
        int32_t anchor_token,
        const float* trunk_post_norm_h,
        uint32_t committed_pos,
        uint32_t seq_kv,
        uint32_t draft_k,
        const std::function<Status(int32_t, float*)>& lookup_scaled_trunk_emb,
        const PagedKVCache& trunk_kv,
        Device* sliding_kv_dev,
        Device* full_kv_dev,
        std::vector<std::vector<float>>* out_draft_logits = nullptr,
        const std::function<int32_t(const std::vector<float>&)>& sample_fn = nullptr);

private:
    struct Weight {
        BufferPtr buf;
        DType dtype = DType::F32;
        float tensor_scale = 1.0f;
    };

    struct Layer {
        bool is_full = false;
        uint32_t trunk_layer = 0;
        uint32_t head_dim = 0;
        uint32_t num_kv_heads = 0;
        uint32_t sliding_window = 0;
        uint32_t rope_dim = 0;
        float rope_theta = 10000.0f;
        bool rope_proportional = false;
        float layer_scalar = 1.0f;

        Weight input_norm;
        Weight q_proj;
        Weight q_norm;
        Weight o_proj;
        Weight post_attn_norm;
        Weight pre_ffn_norm;
        Weight gate_proj;
        Weight up_proj;
        Weight down_proj;
        Weight post_ffn_norm;
    };

    Gemma4AssistantDrafter(Gemma4AssistantConfig cfg, Device& body_dev, Device& lm_dev, Device& cpu_dev)
        : cfg_(std::move(cfg)), body_dev_(body_dev), lm_dev_(lm_dev), cpu_dev_(cpu_dev) {}

    Gemma4AssistantConfig cfg_{};
    Device& body_dev_;
    Device& lm_dev_;
    [[maybe_unused]] Device& cpu_dev_;
    uint32_t last_sliding_layer_ = 0;
    uint32_t last_full_layer_ = 0;

    Weight pre_proj_;
    Weight post_proj_;
    Weight final_norm_;
    Weight lm_head_;
    std::vector<Layer> layers_;

    // Reusable M=1 scratch buffers on body_dev_ and lm_dev_
    BufferPtr b_c_;       // [2 * H_trunk]
    BufferPtr b_x_;       // [H]
    BufferPtr b_h_;       // [H]
    BufferPtr b_q_s_;     // [nh * hd_s]
    BufferPtr b_a_s_;     // [nh * hd_s]
    BufferPtr b_q_f_;     // [nh * hd_f]
    BufferPtr b_a_f_;     // [nh * hd_f]
    BufferPtr b_gate_;    // [FF]
    BufferPtr b_up_;      // [FF]
    BufferPtr b_act_;     // [FF]
    BufferPtr b_hd_;      // [H]
    BufferPtr b_hn_;      // [H_trunk]
    BufferPtr lm_in_;     // [H] on lm_dev_ (when &lm_dev_ != &body_dev_)
    BufferPtr lm_logits_; // [vocab_size] on lm_dev_

    // Optional cross-device attention scratch when trunk's shared KV layer lives on another device (e.g. cpu:0)
    BufferPtr kv_q_s_;
    BufferPtr kv_a_s_;
    BufferPtr kv_q_f_;
    BufferPtr kv_a_f_;
    Device* kv_s_buf_dev_ = nullptr;
    Device* kv_f_buf_dev_ = nullptr;

    std::vector<float> h_concat_;
    std::vector<float> h_q_tmp_;
    std::vector<float> h_a_tmp_;
    std::vector<float> h_lm_tmp_;

    Gemma4AssistantStats stats_{};
};

} // namespace si
