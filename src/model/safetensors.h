#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "model/model_config.h"
#include "smoothinfer/status.h"

namespace si {

class JsonValue;

// Loads a HuggingFace / vLLM / MXFP4 / NVFP4 / Quark / ModelOpt / EXL3 / BnB / MLX Safetensors
// directory (config.json / params.json + *.safetensors + tokenizer) or a single .safetensors file
// via zero-copy mmap.
StatusOr<std::unique_ptr<ModelArchive>> load_safetensors(const std::string& path);

// Shared HuggingFace config.json, tokenizer.json, Mistral tekken.json, and SentencePiece
// tokenizer.model parsers (reused by .strata, .basalt, .onnx, .pt, and .rad loaders).
void parse_hf_config_json(const JsonValue& root, ModelConfig& cfg);
void parse_mistral_params_json(const JsonValue& root, ModelConfig& cfg);
void parse_hf_tokenizer_json(const JsonValue& root, TokenizerSpec& tok);
void parse_tekken_json(const JsonValue& root, TokenizerSpec& tok);
void parse_vocab_merges(const JsonValue& vocab_obj, std::string_view merges_txt, TokenizerSpec& tok);
bool parse_sentencepiece_model(const uint8_t* data, std::size_t size, TokenizerSpec& tok);
void load_sibling_tokenizer(const std::string& dir_path, TokenizerSpec& tok, const ModelConfig& cfg);
void load_sibling_generation_config(const std::string& dir_path, ModelConfig& cfg);
void load_sibling_quantize_config(const std::string& dir_path, ModelConfig& cfg);

// Raw unmaterialized tensor view shared between Safetensors and PyTorch ZIP loaders
// so all 15+ HF/vLLM quantization formats unpack identically in both containers.
struct RawHfTensor {
    std::string name;
    std::string raw_dtype;
    std::vector<int64_t> shape;
    const void* data = nullptr;
    std::size_t nbytes = 0;

    std::size_t numel() const noexcept {
        if (shape.empty()) return (nbytes > 0u) ? 1u : 0u;
        std::size_t n = 1;
        for (int64_t d : shape) n *= static_cast<std::size_t>(d);
        return n;
    }
};

Status materialize_hf_raw_tensors(const std::unordered_map<std::string, RawHfTensor>& raw,
                                  ModelArchive& archive);

// Shared ExLlamaV3 (EXL3) mul1 trellis matrix decoder -> row-major F16 [N, K].
// output_major_tiles=false: Safetensors tile order [K/16, N/16, 8*k2].
// output_major_tiles=true:  Basalt .basalt EXL3 expert tile order [N/16, K/16, 8*k2].
Status decode_exl3_trellis_f16(const uint8_t* trellis_data,
                               const float* suh_f32,
                               const float* svh_f32,
                               uint32_t K,
                               uint32_t N,
                               uint32_t k2,
                               bool output_major_tiles,
                               uint16_t* dst_f16);

} // namespace si
