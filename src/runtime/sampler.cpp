#include "runtime/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace si {

int32_t Sampler::sample(std::span<const float> logits) {
    if (logits.empty()) return 0;

    // Greedy path
    if (cfg_.temperature <= 1e-6f) {
        std::size_t best_i = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < logits.size(); ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best_i = i;
            }
        }
        return static_cast<int32_t>(best_i);
    }

    struct Cand {
        int32_t id;
        float prob;
    };

    const float inv_t = 1.0f / cfg_.temperature;
    float max_l = -std::numeric_limits<float>::infinity();
    for (float v : logits) {
        if (v > max_l) max_l = v;
    }

    std::vector<Cand> cands;
    cands.reserve(logits.size());
    float sum = 0.0f;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float e = std::exp((logits[i] - max_l) * inv_t);
        cands.push_back({static_cast<int32_t>(i), e});
        sum += e;
    }
    const float inv_sum = 1.0f / sum;
    for (auto& c : cands) c.prob *= inv_sum;

    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b) { return a.prob > b.prob; });

    // Top-k truncation
    if (cfg_.top_k > 0 && cands.size() > cfg_.top_k) {
        cands.resize(cfg_.top_k);
    }

    // Min-p truncation (relative to top probability)
    if (cfg_.min_p > 0.0f && !cands.empty()) {
        const float threshold = cands[0].prob * cfg_.min_p;
        auto it = std::find_if(cands.begin() + 1, cands.end(),
                               [threshold](const Cand& c) { return c.prob < threshold; });
        cands.erase(it, cands.end());
    }

    // Top-p (nucleus) truncation
    if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f && cands.size() > 1) {
        float cum = 0.0f;
        std::size_t keep = 0;
        for (std::size_t i = 0; i < cands.size(); ++i) {
            cum += cands[i].prob;
            keep = i + 1;
            if (cum >= cfg_.top_p) break;
        }
        cands.resize(keep);
    }

    float renorm = 0.0f;
    for (const auto& c : cands) renorm += c.prob;

    std::uniform_real_distribution<float> dist(0.0f, renorm);
    const float r = dist(rng_);
    float acc = 0.0f;
    for (const auto& c : cands) {
        acc += c.prob;
        if (r <= acc) return c.id;
    }
    return cands.front().id;
}

} // namespace si
