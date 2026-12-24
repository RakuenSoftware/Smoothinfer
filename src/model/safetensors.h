#pragma once

#include <memory>
#include <string>

#include "model/model_config.h"
#include "smoothinfer/status.h"

namespace si {

// Loads a HuggingFace Safetensors directory (config.json + *.safetensors + optional tokenizer.json)
// or a single .safetensors file via zero-copy mmap.
StatusOr<std::unique_ptr<ModelArchive>> load_safetensors(const std::string& path);

} // namespace si
