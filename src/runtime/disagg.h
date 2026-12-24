#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "arch/transformer.h"
#include "runtime/sampler.h"
#include "smoothinfer/status.h"

namespace si {

struct DisaggStats {
    double prefill_ms = 0.0;
    double kv_transfer_ms = 0.0;
    uint64_t kv_transfer_bytes = 0;
    double decode_ms = 0.0;
    uint32_t prompt_tokens = 0;
    uint32_t generated_tokens = 0;
    KVDType prefill_kv_dtype = KVDType::F32;
    KVDType decode_kv_dtype = KVDType::F32;
};

// Disaggregated Prefill / Decode Engine (adapted from Smooth-Radiance core/engine_disagg.cpp).
// Runs compute-bound prompt prefill on a dedicated prefill TransformerModel (e.g. RTX 5080 / NPU),
// transfers the populated compressed KV cache layer-by-layer via TransferEngine into a separate
// decode TransformerModel (e.g. iGPU / CPU), and runs autoregressive decode on the decode pool.
class DisaggregatedEngine {
public:
    DisaggregatedEngine(TransformerModel& prefill_model, TransformerModel& decode_model) noexcept
        : prefill_model_(prefill_model), decode_model_(decode_model) {}

    // Runs disaggregated prefill -> KV transfer -> autoregressive decode.
    StatusOr<std::vector<int32_t>> generate(
        std::span<const int32_t> prompt_tokens,
        uint32_t max_new_tokens,
        const SamplerConfig& sampler_cfg = {},
        const std::function<void(int32_t)>& on_token = nullptr);

    const DisaggStats& stats() const noexcept { return stats_; }

private:
    TransformerModel& prefill_model_;
    TransformerModel& decode_model_;
    DisaggStats stats_{};
};

} // namespace si
