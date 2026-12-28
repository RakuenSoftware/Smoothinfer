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

// Loads only RAD metadata + vision tower weights (skipping LLM weights and custom LLM encodings
// such as trellis), enabling standalone --mmproj loading from any multimodal .rad container.
StatusOr<std::unique_ptr<ModelArchive>> load_rad_vision_only(const std::string& path);

} // namespace si
