#pragma once

#include <memory>
#include <string>

#include "model/model_config.h"
#include "smoothinfer/status.h"

namespace si {

// Loads a Smooth-Radiance .rad v2 container via zero-copy mmap.
// Supports plain zero-copy weights, zero-loss MXFP4 repacking, and general affine
// encodings (including sub-byte bitstreams, codebooks, multi-level scales/mins,
// and FWHT / permutation / Givens inverse transforms) plus embedded RadVocabHeader.
StatusOr<std::unique_ptr<ModelArchive>> load_rad(const std::string& path);

} // namespace si
