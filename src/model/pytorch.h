#pragma once

#include <memory>
#include <string>

#include "model/model_config.h"
#include "smoothinfer/status.h"

namespace si {

// Loads a PyTorch ZIP checkpoint (.pt / .pth / .bin) or sharded PyTorch directory
// (pytorch_model.bin.index.json + *.bin) using a zero-dependency ZIP/ZIP64 reader and
// safe weights-only Pickle VM (no arbitrary code execution), with zero-copy mmap into
// uncompressed tensor storage entries and sibling config.json / tokenizer.json support.
StatusOr<std::unique_ptr<ModelArchive>> load_pytorch(const std::string& path);

} // namespace si
