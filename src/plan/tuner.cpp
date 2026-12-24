#include "plan/tuner.h"

#include <algorithm>
#include <limits>

namespace si {

StageTuner::StageTuner(uint32_t num_stages, double ema_alpha)
    : alpha_(ema_alpha) {
    reset(num_stages);
}

void StageTuner::reset(uint32_t num_stages) {
    ema_ms_.assign(num_stages, 0.0);
    stage_samples_.assign(num_stages, 0);
    samples_ = 0;
}

void StageTuner::record_stage_ms(uint32_t stage_idx, double ms) {
    if (stage_idx >= ema_ms_.size() || ms < 0.0) return;
    if (stage_samples_[stage_idx] == 0) {
        ema_ms_[stage_idx] = ms;
    } else {
        ema_ms_[stage_idx] = alpha_ * ms + (1.0 - alpha_) * ema_ms_[stage_idx];
    }
    ++stage_samples_[stage_idx];
    ++samples_;
}

double StageTuner::stage_ema_ms(uint32_t stage_idx) const noexcept {
    return stage_idx < ema_ms_.size() ? ema_ms_[stage_idx] : 0.0;
}

double StageTuner::imbalance_ratio() const noexcept {
    if (ema_ms_.size() < 2) return 0.0;
    double mn = std::numeric_limits<double>::infinity();
    double mx = 0.0;
    double sum = 0.0;
    for (std::size_t i = 0; i < ema_ms_.size(); ++i) {
        if (stage_samples_[i] == 0) return 0.0;
        mn = std::min(mn, ema_ms_[i]);
        mx = std::max(mx, ema_ms_[i]);
        sum += ema_ms_[i];
    }
    const double mean = sum / static_cast<double>(ema_ms_.size());
    return mean > 1e-9 ? (mx - mn) / mean : 0.0;
}

std::optional<std::vector<uint32_t>> StageTuner::recommend_rebalance(
    const std::vector<uint32_t>& layer_counts, double threshold) const {
    if (layer_counts.size() < 2 || layer_counts.size() != ema_ms_.size()) {
        return std::nullopt;
    }
    if (imbalance_ratio() < threshold) {
        return std::nullopt;
    }

    // Find slowest stage that owns > 1 layer so we can donate 1 boundary layer.
    std::size_t slowest = ema_ms_.size();
    double max_t = -1.0;
    for (std::size_t i = 0; i < ema_ms_.size(); ++i) {
        if (layer_counts[i] > 1 && ema_ms_[i] > max_t) {
            max_t = ema_ms_[i];
            slowest = i;
        }
    }
    if (slowest == ema_ms_.size()) return std::nullopt;

    // Pick the faster adjacent stage (maintaining contiguous PP layer ranges).
    std::size_t target = slowest;
    double best_neighbor = max_t;
    if (slowest > 0 && ema_ms_[slowest - 1] < best_neighbor) {
        best_neighbor = ema_ms_[slowest - 1];
        target = slowest - 1;
    }
    if (slowest + 1 < ema_ms_.size() && ema_ms_[slowest + 1] < best_neighbor) {
        best_neighbor = ema_ms_[slowest + 1];
        target = slowest + 1;
    }
    if (target == slowest) return std::nullopt;

    std::vector<uint32_t> updated = layer_counts;
    --updated[slowest];
    ++updated[target];
    return updated;
}

// ---------------------------------------------------------------------------
// MoeHeatTracker
// ---------------------------------------------------------------------------

MoeHeatTracker::MoeHeatTracker(uint32_t num_layers, uint32_t num_experts, float decay) {
    init(num_layers, num_experts, decay);
}

void MoeHeatTracker::init(uint32_t num_layers, uint32_t num_experts, float decay) {
    num_layers_ = num_layers;
    num_experts_ = num_experts;
    decay_ = decay;
    heat_.assign(static_cast<std::size_t>(num_layers) * num_experts, 0.0f);
}

void MoeHeatTracker::decay_step() noexcept {
    for (float& h : heat_) h *= decay_;
}

void MoeHeatTracker::record_hit(uint32_t layer, uint32_t expert_id, float weight) noexcept {
    if (layer >= num_layers_ || expert_id >= num_experts_) return;
    heat_[static_cast<std::size_t>(layer) * num_experts_ + expert_id] += weight;
}

float MoeHeatTracker::heat(uint32_t layer, uint32_t expert_id) const noexcept {
    if (layer >= num_layers_ || expert_id >= num_experts_) return 0.0f;
    return heat_[static_cast<std::size_t>(layer) * num_experts_ + expert_id];
}

std::optional<ExpertSwap> MoeHeatTracker::recommend_swap(
    uint32_t layer, const std::vector<Device*>& expert_devices,
    const Device* fast_device, float hysteresis) const noexcept {
    if (!fast_device || layer >= num_layers_ || expert_devices.size() != num_experts_) {
        return std::nullopt;
    }

    uint32_t hottest_slow = num_experts_;
    float hottest_slow_v = -1.0f;
    uint32_t coldest_fast = num_experts_;
    float coldest_fast_v = std::numeric_limits<float>::infinity();

    for (uint32_t e = 0; e < num_experts_; ++e) {
        const float h = heat(layer, e);
        if (expert_devices[e] == fast_device) {
            if (h < coldest_fast_v) {
                coldest_fast_v = h;
                coldest_fast = e;
            }
        } else {
            if (h > hottest_slow_v) {
                hottest_slow_v = h;
                hottest_slow = e;
            }
        }
    }

    if (hottest_slow == num_experts_ || coldest_fast == num_experts_) {
        return std::nullopt;
    }
    if (hottest_slow_v > std::max(0.5f, coldest_fast_v * hysteresis)) {
        return ExpertSwap{
            .layer = layer,
            .promote_expert = hottest_slow,
            .demote_expert = coldest_fast,
            .promote_heat = hottest_slow_v,
            .demote_heat = coldest_fast_v,
        };
    }
    return std::nullopt;
}

} // namespace si
