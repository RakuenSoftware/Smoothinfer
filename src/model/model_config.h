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
    std::string arch = "llama";  // llama, qwen2, qwen3, qwen3moe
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

    // MoE parameters (0 when dense)
    uint32_t num_experts = 0;
    uint32_t num_experts_per_tok = 0;
    uint32_t moe_intermediate_size = 0;
    bool norm_topk_prob = true;

    int32_t bos_token_id = 1;
    int32_t eos_token_id = 2;

    bool is_moe() const noexcept { return num_experts > 0 && num_experts_per_tok > 0; }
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
