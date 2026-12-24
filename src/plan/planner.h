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
    // When true and >= 2 compute devices are available, use Weighted Heterogeneous Tensor
    // Parallelism (Hetero-TP) splitting KV heads & FFN width proportionally across devices.
    bool enable_hetero_tp = false;
    // When true and >= 2 compute devices are available (dense model), automatically choose
    // between Asymmetric PP and Weighted Hetero-TP using measured all-reduce latency vs BW gain.
    bool auto_parallel_mode = false;
    // Optional pre-measured all-reduce latency in microseconds (<0 -> live probe via CommGroup).
    double measured_all_reduce_us = -1.0;
    // When true and a GEMM-capable NPU shares a coherent DMA-BUF host group with a GPU,
    // offload compute-bound prefill GEMMs (M >= npu_prefill_thresh) to the NPU while
    // keeping attention, KV cache, and low-batch decode on the GPU with zero-copy weights.
    bool enable_npu_hybrid = false;
    uint32_t npu_prefill_thresh = 4;
    // When true, preserve candidate device order instead of auto-sorting by speed/kind.
    bool preserve_device_order = false;
};

struct TPShard {
    Device* device = nullptr;
    uint32_t kv_head_start = 0;
    uint32_t kv_head_count = 0;
    uint32_t q_head_start = 0;
    uint32_t q_head_count = 0;
    uint32_t ffn_start = 0;
    uint32_t ffn_count = 0;
};

struct LayerPlacement {
    uint32_t layer_index = 0;
    Device* attn_device = nullptr;
    Device* ffn_device = nullptr;
    Device* prefill_gemm_device = nullptr;  // Optional NPU co-processor for prefill GEMMs
    uint32_t npu_prefill_thresh = 4;
    std::vector<Device*> expert_devices;    // Size == num_experts for MoE layers
    std::vector<TPShard> tp_shards;         // Non-empty when Weighted Hetero-TP is active (>1 shard)
};

struct PlacementPlan {
    Device* embed_device = nullptr;
    Device* lm_head_device = nullptr;
    std::vector<LayerPlacement> layers;
    std::vector<Device*> active_devices;
    uint32_t cross_device_cuts = 0;
    std::string parallel_mode = "single";  // single | pp | hetero_tp | hybrid_moe | npu_hybrid

    std::string summary() const;
};

class PlacementPlanner {
public:
    static StatusOr<PlacementPlan> plan(const ModelConfig& cfg,
                                        const std::vector<Device*>& candidates,
                                        const PlacementOptions& opts = {});
};

} // namespace si
