#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "model/model_config.h"
#include "smoothinfer/status.h"

namespace si {

// Loads a Basalt .basalt v2 (single-file) or v3 (multi-part -01.basalt/-02.basalt...) pack
// via zero-copy mmap, parsing `meta` (gguf_kv + tensors), `gguf`, `dense`+`dense.index`,
// `experts`+`experts.layout` (v5/v6/v7), and `tokenizer/*` sections.
StatusOr<std::unique_ptr<ModelArchive>> load_basalt(const std::string& path);

// Shared `experts` + `experts.layout` (v5/v6/v7) extractor reused by Basalt packs
// and Strata pack directories.
Status load_packed_experts_layout(const uint8_t* exp_data,
                                  std::size_t exp_bytes,
                                  const std::string& layout_text,
                                  ModelArchive& archive,
                                  std::size_t& n_loaded);

} // namespace si
