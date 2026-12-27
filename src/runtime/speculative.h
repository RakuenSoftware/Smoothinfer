#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "arch/transformer.h"
#include "smoothinfer/status.h"

namespace si {

struct SpeculativeStats {
    uint32_t verify_rounds = 0;
    uint32_t draft_proposed = 0;
    uint32_t draft_accepted = 0;
    uint32_t bonus_tokens = 0;
    uint32_t total_generated = 0;
    uint32_t prompt_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;

    double acceptance_rate() const noexcept {
        return draft_proposed > 0
                   ? static_cast<double>(draft_accepted) / static_cast<double>(draft_proposed)
                   : 0.0;
    }
};

// Heterogeneous Speculative Decoder: runs a lightweight draft model on an auxiliary
// device (e.g. CPU / Intel iGPU / NPU) proposing K tokens, verified in one parallel
// forward_logits_batch pass on the primary target GPU with exact KV rollback.
class SpeculativeDecoder {
public:
    SpeculativeDecoder(TransformerModel& target, TransformerModel& draft, uint32_t draft_k = 4);

    StatusOr<std::vector<int32_t>> generate(
        std::span<const int32_t> prompt_tokens,
        uint32_t max_new_tokens,
        const std::function<void(int32_t)>& on_token = nullptr);

    const SpeculativeStats& stats() const noexcept { return stats_; }

private:
    static int32_t argmax_token(std::span<const float> logits) noexcept;

    TransformerModel& target_;
    TransformerModel& draft_;
    uint32_t draft_k_ = 4;
    SpeculativeStats stats_{};
};

} // namespace si
