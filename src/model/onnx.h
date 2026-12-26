#pragma once

#include <memory>
#include <string>

#include "model/model_config.h"
#include "smoothinfer/status.h"

namespace si {

// Loads an ONNX (.onnx) checkpoint (including optional external tensor data files such as
// model.onnx.data) via a zero-dependency protobuf wire reader and zero-copy mmap, plus sibling
// HuggingFace config.json / tokenizer.json metadata when present.
StatusOr<std::unique_ptr<ModelArchive>> load_onnx(const std::string& path);

} // namespace si
