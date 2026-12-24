#pragma once

#include <memory>
#include <string>

#include "model/model_config.h"
#include "smoothinfer/status.h"

namespace si {

// Loads a single or sharded GGUF v2/v3 file via zero-copy mmap.
StatusOr<std::unique_ptr<ModelArchive>> load_gguf(const std::string& path);

} // namespace si
