#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "smoothinfer/hal.h"
#include "smoothinfer/status.h"
#include "smoothinfer/tensor.h"

namespace si {

struct DFlash2Config {
    uint32_t num_layers = 0;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 128;
    uint32_t vocab_size = 0;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 500000.0f;
    uint32_t sliding_window = 2048;
    bool is_causal = false;

    uint32_t block_size = 16;
    int32_t mask_token_id = -1;
    std::vector<uint32_t> target_layer_ids;
    uint32_t conv_kernel_size = 2;
    uint32_t conv_group_size = 16;
    uint32_t selector_rank = 256;
    uint32_t selector_top_k = 16;

    float input_embedding_scale = 1.0f;
    float output_multiplier = 1.0f;
    float final_logit_softcapping = 0.0f;

    uint32_t draft_steps() const noexcept { return block_size > 1u ? (block_size - 1u) : 0u; }
    uint32_t conv_ng() const noexcept { return conv_group_size > 0u ? (hidden_size / conv_group_size) : 0u; }
    uint32_t conv_coef_dim() const noexcept { return 2u * conv_kernel_size * conv_ng(); }
};

struct DFlash2Stats {
    uint64_t steps = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t bonus = 0;
    double context_ms = 0.0;
    double query_ms = 0.0;
    double head_ms = 0.0;
    double select_ms = 0.0;
    double verify_ms = 0.0;

    double acceptance_rate() const noexcept {
        return proposed > 0 ? static_cast<double>(accepted) / static_cast<double>(proposed) : 0.0;
    }
    double avg_tokens_per_step() const noexcept {
        return steps > 0 ? static_cast<double>(accepted + bonus) / static_cast<double>(steps) : 0.0;
    }
};

// Pure CPU candidate selector greedy walk (identical to DFlash2 reference & GPU selector).
// Uses host-resident BF16 predecessor/successor codebooks (~207 MB saved from VRAM, <20 us on CPU).
void dflash2_select_cpu(const int32_t* cand,
                        const float* unary,
                        const float* hp,
                        int32_t anchor_token,
                        const uint16_t* pred_bf16,
                        const uint16_t* succ_bf16,
                        int32_t* out_tokens,
                        uint32_t steps,
                        uint32_t top_k,
                        uint32_t rank,
                        uint32_t vocab_size) noexcept;

// Pure CPU reference for DFlash2 grouped dynamic depthwise convolution (for unit testing).
void dflash2_conv_cpu(const float* x,
                      const float* coef,
                      const float* base_kernel,
                      float* out,
                      uint32_t rows,
                      uint32_t hidden,
                      uint32_t coef_pitch,
                      uint32_t coef_col_off,
                      uint32_t base_row_off,
                      uint32_t taps,
                      uint32_t group_size,
                      uint32_t block_size) noexcept;

enum class DFlash2WeightMode : uint8_t {
    Nvfp4    = 0,  // Full ModelOpt NVFP4 (4.5 bpw)
    Nf2Mlp   = 1,  // 2.50-bpw Lloyd-Max NF2_G32 on 5 MLP layers, NVFP4 on Attn/fc/conv
    Nf2MlpFc = 2,  // 2.50-bpw NF2_G32 on MLP+fc+conv, full NVFP4 on 5 Attn layers (~880 MiB -> 0 trunk offload!)
    Nf2All   = 3,  // 2.50-bpw Lloyd-Max NF2_G32 on all DFlash2 linears (~800 MiB total -> 0 trunk offload on 16GB!)
};

class DFlash2Drafter {
public:
    ~DFlash2Drafter() = default;

    // Peeks <path>/config.json and returns true if architectures contains "DFlash2DraftModel".
    static bool is_dflash2_checkpoint(const std::string& path);

    // Parses <path>/config.json into DFlash2Config.
    static StatusOr<DFlash2Config> parse_config(const std::string& path);

    // Estimates VRAM (bytes) needed to load the DFlash2 drafter (weights + F16 KV cache + scratch).
    static StatusOr<std::size_t> estimate_vram_bytes(const std::string& path,
                                                     DFlash2WeightMode mode = DFlash2WeightMode::Nvfp4);

    // Loads DFlash2 assistant weights onto `dev` (keeping selector codebooks in host RAM).
    static StatusOr<std::unique_ptr<DFlash2Drafter>> load(const std::string& path, Device& dev,
                                                          DFlash2WeightMode mode = DFlash2WeightMode::Nvfp4);

    const DFlash2Config& config() const noexcept { return cfg_; }
    Device& device() const noexcept { return dev_; }
    DFlash2Stats& stats() noexcept { return stats_; }
    const DFlash2Stats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }

    void reset_kv() noexcept {
        ctx_start_pos_ = 0u;
        ctx_end_pos_ = 0u;
    }

    // Returns tap index [0..n_taps-1] if target trunk layer `layer_idx` is tapped, else -1.
    int tap_index_for_layer(uint32_t layer_idx) const noexcept {
        for (std::size_t i = 0; i < cfg_.target_layer_ids.size(); ++i) {
            if (cfg_.target_layer_ids[i] == layer_idx) return static_cast<int>(i);
        }
        return -1;
    }

    // Ensures tap_src buffer can hold at least `rows` rows of [n_taps * hidden_size] F32.
    Status ensure_tap_buffer(uint32_t rows);
    Buffer* tap_buffer() noexcept { return tap_src_.get(); }

    // Shrinks temporary prefill context buffers back to decode size (block_size).
    void trim_prefill_scratch();

    // Runs DFlash2 context pass on rows [0..n_rows) already written in tap_src_, storing
    // rotated K and V into ring-buffered F16 KV cache at positions [pos_start .. pos_start + n_rows).
    Status run_context_pass(uint32_t n_rows, uint32_t pos_start);

    // Runs DFlash2 query pass + target LM head + Top-K + CPU candidate selector, returning
    // `block_size - 1` proposed draft tokens for positions [pos_start + 1 .. pos_start + block_size - 1].
    // `block_embeddings_f32`: host F32 [block_size, hidden_size] embeddings for [anchor, mask, ..., mask].
    StatusOr<std::vector<int32_t>> draft_block(int32_t anchor_token,
                                               uint32_t pos_start,
                                               const float* block_embeddings_f32,
                                               const Buffer& target_lm_head,
                                               DType target_lm_head_dtype,
                                               Buffer& shared_logits_buf,
                                               float target_output_multiplier);

private:
    struct Weight {
        BufferPtr buf;
        DType dtype = DType::F32;
        uint32_t rows = 0;
        uint32_t cols = 0;
        bool is_nf2 = false;
        std::size_t nf2_sc_offset = 0;
    };
    Status run_w_gemm(Stream& s, const Buffer& a, const Weight& w, Buffer& c, uint32_t M);

    struct Layer {
        Weight attn_norm;
        Weight ffn_norm;
        Weight q_norm;
        Weight k_norm;
        Weight wq, wk, wv, wo;
        Weight ffn_gate, ffn_up, ffn_down;
        Weight attn_conv_proj, attn_conv_base;
        Weight ffn_conv_proj, ffn_conv_base;
        BufferPtr ctx_k_f16;
        BufferPtr ctx_v_f16;
    };

    DFlash2Drafter(DFlash2Config cfg, Device& dev) : cfg_(std::move(cfg)), dev_(dev) {}

    Status ensure_buf(BufferPtr& slot, std::size_t bytes);

    DFlash2Config cfg_{};
    Device& dev_;
    DFlash2Stats stats_{};

    Weight fc_;
    Weight hidden_norm_;
    Weight final_norm_;
    Weight sel_hidden_proj_;

    // Host-resident BF16 selector codebooks [vocab_size, selector_rank] (saves ~207 MB VRAM!).
    std::vector<uint16_t> pred_codebook_bf16_;
    std::vector<uint16_t> succ_codebook_bf16_;

    std::vector<Layer> layers_;

    uint32_t ctx_start_pos_ = 0u;
    uint32_t ctx_end_pos_ = 0u;

    // Reusable GPU scratch buffers.
    BufferPtr tap_src_;
    BufferPtr ctx_c_;
    BufferPtr ctx_k_;
    BufferPtr ctx_v_;

    BufferPtr q_x_;
    BufferPtr q_h_;
    BufferPtr q_h2_;
    BufferPtr q_coef_;
    BufferPtr q_q_;
    BufferPtr q_k_;
    BufferPtr q_v_;
    BufferPtr q_attn_;
    BufferPtr q_gate_;
    BufferPtr q_up_;
    BufferPtr q_ffn_;
    BufferPtr q_sel_h_;
    BufferPtr q_hp_;
    BufferPtr q_cand_ids_;
    BufferPtr q_cand_vals_;

    // Host staging buffers for selector readback.
    std::vector<int32_t> h_cand_ids_;
    std::vector<float> h_cand_vals_;
    std::vector<float> h_hp_;
};

} // namespace si
