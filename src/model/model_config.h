#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "model/mmap_file.h"
#include "smoothinfer/tensor.h"

namespace si {

enum class ModelFormat : uint32_t {
    Unknown = 0,
    Gguf,
    Safetensors,
};

struct ModelConfig {
    std::string arch = "llama";  // llama, qwen2, qwen3, qwen3moe, gemma, gemma2, gemma3, mistral, deepseek2
    std::string name;

    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_layers = 0;
    uint32_t num_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t max_seq_len = 4096;

    float rms_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool rope_neox = true;
    bool tie_word_embeddings = false;
    bool has_qk_norm = false;
    bool has_qkv_bias = false;

    // Gemma / Mistral architecture extensions
    bool use_gelu = false;                 // GeGLU activation (Gemma 2/3/4)
    bool rms_norm_add_one = false;         // (1 + w) RMSNorm scaling (HF Gemma)
    float embedding_scale = 1.0f;          // sqrt(hidden_size) for Gemma
    uint32_t sliding_window = 0;           // 0 = full causal; >0 = sliding window size
    uint32_t sliding_window_pattern = 0;   // 0 = all layers use sliding_window; N>0 = every Nth layer is global
    float attn_logit_softcapping = 0.0f;   // Gemma attention logit softcap
    float final_logit_softcapping = 0.0f;  // Gemma final LM head logit softcap

    // DeepSeek Multi-Head Latent Attention (MLA) parameters (0 when standard MHA/GQA)
    uint32_t kv_lora_rank = 0;
    uint32_t q_lora_rank = 0;
    uint32_t qk_nope_head_dim = 0;
    uint32_t qk_rope_head_dim = 0;
    uint32_t v_head_dim = 0;

    // MoE parameters (0 when dense)
    uint32_t num_experts = 0;
    uint32_t num_experts_per_tok = 0;
    uint32_t moe_intermediate_size = 0;
    bool norm_topk_prob = true;

    // Hybrid Linear-Attention / SSM (Gated DeltaNet / Qwen3.5 / Qwen3-Next)
    std::vector<uint8_t> layer_is_gdn;   // Empty or size == num_layers (1 = GDN linear-attn layer)
    uint32_t gdn_conv_kernel = 4;
    uint32_t gdn_num_k_heads = 0;
    uint32_t gdn_num_v_heads = 0;
    uint32_t gdn_head_k_dim = 0;
    uint32_t gdn_head_v_dim = 0;

    // Safetensors quantization metadata (awq / gptq / fp8)
    std::string quant_method;
    uint32_t quant_bits = 4;
    uint32_t quant_group_size = 128;
    bool quant_sym = false;
    uint32_t fp8_block_r = 128;
    uint32_t fp8_block_c = 128;

    int32_t bos_token_id = 1;
    int32_t eos_token_id = 2;

    bool is_moe() const noexcept { return num_experts > 0 && num_experts_per_tok > 0; }
    bool is_mla() const noexcept { return kv_lora_rank > 0; }
    bool is_gdn_layer(uint32_t l) const noexcept {
        return l < layer_is_gdn.size() && layer_is_gdn[l] != 0;
    }
};

struct WeightTensor {
    std::string name;
    DType dtype = DType::F32;
    std::vector<int64_t> shape;  // Row-major logical shape (e.g. [out_dim, in_dim])
    const void* data = nullptr;  // Zero-copy pointer into mmap region
    std::size_t nbytes = 0;
};

struct TokenizerSpec {
    std::string model_type = "bpe";  // "bpe" or "unigram"
    std::vector<std::string> vocab;
    std::vector<float> scores;
    std::vector<std::string> merges;  // "a b" pairs for BPE
    std::string chat_template;        // Jinja2 chat template from GGUF or tokenizer_config.json
    int32_t bos_id = 1;
    int32_t eos_id = 2;
    bool add_bos = true;
    bool byte_level_bpe = false;
};

struct ModelArchive {
    ModelFormat format = ModelFormat::Unknown;
    std::string source_path;
    ModelConfig config{};
    TokenizerSpec tokenizer{};
    std::unordered_map<std::string, WeightTensor> tensors;
    std::vector<MmapFile> mapped_files;
    std::vector<std::vector<uint8_t>> owned_buffers;  // Unpacked AWQ/GPTQ/FP8 weights

    const WeightTensor* find_tensor(const std::string& name) const noexcept {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    uint64_t total_weight_bytes() const noexcept {
        uint64_t total = 0;
        for (const auto& [_, t] : tensors) total += t.nbytes;
        return total;
    }
};

// Auto-detects GGUF vs HuggingFace Safetensors directory/file and loads via mmap.
StatusOr<std::unique_ptr<ModelArchive>> load_model_archive(const std::string& path);

} // namespace si
