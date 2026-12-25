#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <utility>

namespace si {

class GrammarConstraint;

struct SamplerConfig {
    float temperature = 0.0f;  // 0.0 = greedy argmax
    uint32_t top_k = 40;       // 0 = disabled
    float top_p = 0.95f;       // 1.0 = disabled
    float min_p = 0.05f;       // 0.0 = disabled
    uint64_t seed = 42;
};

class Sampler {
public:
    explicit Sampler(SamplerConfig cfg = {}) : cfg_(cfg), rng_(cfg.seed) {}

    int32_t sample(std::span<const float> logits);

    // Exact lossless rejection sampling for a delta draft token `draft_tok` under this sampler's
    // filtered target distribution p(x) (temperature, top_k, min_p, top_p):
    //   - Accepts `draft_tok` with probability p(draft_tok) -> returns {true, draft_tok}.
    //   - Otherwise rejects and samples from exact residual p'(x) = p(x) / (1 - p(draft_tok))
    //     for x != draft_tok -> returns {false, correction_tok}.
    // Preserves the exact marginal target distribution p(x) for every token.
    std::pair<bool, int32_t> verify_speculative_token(std::span<const float> logits, int32_t draft_tok);

    // Grammar-constrained sampling with O(1) speculative greedy fast-path (< 2 us when top-1 is valid)
    // and first-byte-indexed logit masking fallback for constrained / stochastic steps.
    int32_t sample(std::span<const float> logits, GrammarConstraint* grammar, int32_t eos_id);

private:
    SamplerConfig cfg_;
    std::mt19937_64 rng_;
};

} // namespace si
