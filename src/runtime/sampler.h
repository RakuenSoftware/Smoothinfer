#pragma once

#include <cstdint>
#include <random>
#include <span>

namespace si {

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

private:
    SamplerConfig cfg_;
    std::mt19937_64 rng_;
};

} // namespace si
