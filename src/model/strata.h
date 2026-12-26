#pragma once

#include <memory>
#include <string>

#include "model/model_config.h"
#include "smoothinfer/status.h"

namespace si {

// Loads a Strata .strata v1.x container (4 KiB or 16 KiB header layout) via zero-copy mmap.
// Decompresses ZSTD Section 0 manifest, loads Section 1/2 trunk tensors (F32/BF16/F16/I8/I32
// zero-copy + S1_25..S8_K with optional Hadamard-64 inverse & paired 2-row S_K), and unpacks
// Section 3/4 MoE expert slabs (S1_25..S8_K, SF4, MX8, and GGUF_RAW).
StatusOr<std::unique_ptr<ModelArchive>> load_strata(const std::string& path);

// Loads a Strata pack directory (dense.bin / strata pack map v1 + dense.index + optional
// experts.bin / experts.layout + config.json / tokenizer.json).
StatusOr<std::unique_ptr<ModelArchive>> load_strata_pack_dir(const std::string& dir_path);

} // namespace si
