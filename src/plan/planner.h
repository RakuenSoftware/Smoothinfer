#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "model/model_config.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/status.h"

namespace si {

struct PlacementOptions {
    // Explicit per-device split ratios matching candidate order (e.g. {0.6, 0.4}).
    // When empty, computed automatically from device memory and measured bandwidth.
    std::vector<double> split_ratios;
    // When true and >= 2 compute devices are available, distribute MoE experts across devices.
    bool enable_hybrid_moe = true;
    // When true, preserve candidate device order instead of auto-sorting by speed/kind.
    bool preserve_device_order = false;
};

struct LayerPlacement {
    uint32_t layer_index = 0;
    Device* attn_device = nullptr;
    Device* ffn_device = nullptr;
    std::vector<Device*> expert_devices;  // Size == num_experts for MoE layers
};

struct PlacementPlan {
    Device* embed_device = nullptr;
    Device* lm_head_device = nullptr;
    std::vector<LayerPlacement> layers;
    std::vector<Device*> active_devices;
    uint32_t cross_device_cuts = 0;

    std::string summary() const;
};

class PlacementPlanner {
public:
    static StatusOr<PlacementPlan> plan(const ModelConfig& cfg,
                                        const std::vector<Device*>& candidates,
                                        const PlacementOptions& opts = {});
};

} // namespace si
