#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "model/model_config.h"
#include "smoothinfer/status.h"

namespace si {

class JsonValue;

// Loads a single or sharded GGUF v2/v3 file via zero-copy mmap.
StatusOr<std::unique_ptr<ModelArchive>> load_gguf(const std::string& path);

// Shared GGML tensor type utilities (reused by .basalt and .strata GGUF_RAW loaders).
StatusOr<DType> ggml_type_to_dtype(uint32_t ggml_type);
bool ggml_type_is_extended(uint32_t ggml_type) noexcept;
std::size_t ggml_type_nbytes(uint32_t ggml_type, std::size_t numel) noexcept;
Status decode_ggml_extended_tensor(uint32_t ggml_type, const void* src,
                                   const std::vector<int64_t>& shape,
                                   std::vector<uint8_t>& out_buf,
                                   DType& out_dtype,
                                   float tensor_scale = 1.0f);

// Populates ModelConfig and TokenizerSpec from a JSON map of GGUF KV entries
// (used by .basalt meta.gguf_kv).
// Parses an embedded GGUF blob (e.g. Basalt vision/mmproj section) into an existing ModelArchive
// without overwriting already-present tensors.
Status load_gguf_section_into_archive(const uint8_t* data, std::size_t size,
                                      const std::string& label, ModelArchive& archive);

void populate_config_from_gguf_json(const JsonValue& kv_obj,
                                    ModelConfig& cfg,
                                    TokenizerSpec& tok);

} // namespace si
