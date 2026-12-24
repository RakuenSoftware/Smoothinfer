#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "smoothinfer/hal.h"

namespace si {

// Online Asymmetric Pipeline Parallelism stage-balance tuner.
// Measures per-stage wall times (EMA) and recommends shifting a boundary layer
// from the bottleneck stage to its faster neighbor when imbalance exceeds threshold.
class StageTuner {
public:
    explicit StageTuner(uint32_t num_stages = 0, double ema_alpha = 0.25);

    void reset(uint32_t num_stages);
    void record_stage_ms(uint32_t stage_idx, double ms);

    double stage_ema_ms(uint32_t stage_idx) const noexcept;
    double imbalance_ratio() const noexcept;
    uint64_t samples() const noexcept { return samples_; }

    // Given current contiguous layer counts per stage, returns an updated layer count
    // vector if imbalance exceeds `threshold` and a boundary layer can be shifted.
    std::optional<std::vector<uint32_t>> recommend_rebalance(
        const std::vector<uint32_t>& layer_counts,
        double threshold = 0.15) const;

private:
    double alpha_ = 0.25;
    std::vector<double> ema_ms_;
    std::vector<uint64_t> stage_samples_;
    uint64_t samples_ = 0;
};

struct ExpertSwap {
    uint32_t layer = 0;
    uint32_t promote_expert = 0;  // Currently on slow device -> move to fast device
    uint32_t demote_expert = 0;   // Currently on fast device -> move to slow device
    float promote_heat = 0.0f;
    float demote_heat = 0.0f;
};

// Dynamic MoE expert heat tracker for promoting hot host/iGPU experts into fast VRAM.
class MoeHeatTracker {
public:
    MoeHeatTracker() = default;
    MoeHeatTracker(uint32_t num_layers, uint32_t num_experts, float decay = 0.92f);

    void init(uint32_t num_layers, uint32_t num_experts, float decay = 0.92f);
    void decay_step() noexcept;
    void record_hit(uint32_t layer, uint32_t expert_id, float weight = 1.0f) noexcept;
    float heat(uint32_t layer, uint32_t expert_id) const noexcept;

    std::optional<ExpertSwap> recommend_swap(uint32_t layer,
                                             const std::vector<Device*>& expert_devices,
                                             const Device* fast_device,
                                             float hysteresis = 1.25f) const noexcept;

private:
    uint32_t num_layers_ = 0;
    uint32_t num_experts_ = 0;
    float decay_ = 0.92f;
    std::vector<float> heat_;  // [num_layers * num_experts]
};

} // namespace si
