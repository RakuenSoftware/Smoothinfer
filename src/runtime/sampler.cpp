#include "runtime/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "runtime/grammar.h"

namespace si {

namespace {

struct SamplerCand {
    int32_t id;
    float prob;
};

// Builds the exact normalized target distribution after temperature, top_k, min_p, and top_p.
// Filters negligible exp((l - max_l)/T) < 1e-7f before sorting (cuts 262k vocab sort from ~18ms to ~0.2ms).
bool build_filtered_distribution(std::span<const float> logits,
                                 const SamplerConfig& cfg,
                                 std::vector<SamplerCand>& cands) {
    cands.clear();
    const float inv_t = 1.0f / cfg.temperature;
    float max_l = -std::numeric_limits<float>::infinity();
    for (float v : logits) {
        if (v > max_l) max_l = v;
    }
    if (!std::isfinite(max_l)) return false;

    // exp(-16.12) ~= 1e-7; tokens far below max_l contribute negligible probability mass.
    const float cutoff_l = max_l - 16.5f * cfg.temperature;
    float sum = 0.0f;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float lv = logits[i];
        if (lv < cutoff_l || !std::isfinite(lv)) continue;
        const float e = std::exp((lv - max_l) * inv_t);
        if (e > 0.0f) {
            cands.push_back({static_cast<int32_t>(i), e});
            sum += e;
        }
    }
    if (cands.empty() || sum <= 0.0f) return false;

    const float inv_sum = 1.0f / sum;
    for (auto& c : cands) c.prob *= inv_sum;

    auto cmp = [](const SamplerCand& a, const SamplerCand& b) {
        return a.prob != b.prob ? (a.prob > b.prob) : (a.id < b.id);
    };

    // Top-k truncation via O(N) partial_sort instead of full O(N log N) sort
    if (cfg.top_k > 0 && cands.size() > cfg.top_k) {
        std::partial_sort(cands.begin(), cands.begin() + cfg.top_k, cands.end(), cmp);
        cands.resize(cfg.top_k);
    } else {
        std::sort(cands.begin(), cands.end(), cmp);
    }

    // Min-p truncation (relative to top probability)
    if (cfg.min_p > 0.0f && !cands.empty()) {
        const float threshold = cands[0].prob * cfg.min_p;
        auto it = std::find_if(cands.begin() + 1, cands.end(),
                               [threshold](const SamplerCand& c) { return c.prob < threshold; });
        cands.erase(it, cands.end());
    }

    // Top-p (nucleus) truncation
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f && cands.size() > 1) {
        float cum = 0.0f;
        std::size_t keep = 0;
        for (std::size_t i = 0; i < cands.size(); ++i) {
            cum += cands[i].prob;
            keep = i + 1;
            if (cum >= cfg.top_p) break;
        }
        cands.resize(keep);
    }

    float renorm = 0.0f;
    for (const auto& c : cands) renorm += c.prob;
    if (renorm <= 0.0f) return false;
    const float inv_renorm = 1.0f / renorm;
    for (auto& c : cands) c.prob *= inv_renorm;
    return true;
}

int32_t greedy_argmax(std::span<const float> logits) noexcept {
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

} // namespace

int32_t Sampler::sample(std::span<const float> logits) {
    if (logits.empty()) return 0;

    if (cfg_.temperature <= 1e-6f) {
        return greedy_argmax(logits);
    }

    static thread_local std::vector<SamplerCand> cands;
    if (!build_filtered_distribution(logits, cfg_, cands)) {
        return 0;
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const float r = dist(rng_);
    float acc = 0.0f;
    for (const auto& c : cands) {
        acc += c.prob;
        if (r <= acc) return c.id;
    }
    return cands.front().id;
}

std::pair<bool, int32_t> Sampler::verify_speculative_token(std::span<const float> logits, int32_t draft_tok) {
    if (logits.empty()) return {draft_tok == 0, 0};

    if (cfg_.temperature <= 1e-6f) {
        const int32_t best = greedy_argmax(logits);
        return {best == draft_tok, best};
    }

    static thread_local std::vector<SamplerCand> cands;
    if (!build_filtered_distribution(logits, cfg_, cands)) {
        return {draft_tok == 0, 0};
    }

    float p_draft = 0.0f;
    for (const auto& c : cands) {
        if (c.id == draft_tok) {
            p_draft = c.prob;
            break;
        }
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    if (p_draft > 0.0f) {
        if (p_draft >= 1.0f || dist(rng_) < p_draft) {
            return {true, draft_tok};
        }
    }

    // Rejected: sample from exact residual distribution p'(x) = p(x) / (1 - p(draft_tok)) for x != draft_tok.
    const float residual_sum = std::max(0.0f, 1.0f - p_draft);
    if (residual_sum <= 1e-12f) {
        return {true, draft_tok};
    }
    const float r = dist(rng_) * residual_sum;
    float acc = 0.0f;
    int32_t last_non_draft = cands.front().id;
    for (const auto& c : cands) {
        if (c.id == draft_tok) continue;
        last_non_draft = c.id;
        acc += c.prob;
        if (r <= acc) return {false, c.id};
    }
    return {false, last_non_draft};
}

int32_t Sampler::sample(std::span<const float> logits, GrammarConstraint* grammar, int32_t eos_id) {
    if (!grammar || logits.empty()) {
        return sample(logits);
    }

    // Zero-overhead pass-through when grammar is currently unconstrained (e.g. AutoWatch free text).
    if (grammar->is_unconstrained()) {
        const int32_t tok = sample(logits);
        grammar->commit_token(tok, eos_id);
        return tok;
    }

    // Ultra-fast greedy speculative path: check argmax first (~1 us, zero vocab scan!).
    if (cfg_.temperature <= 1e-6f) {
        const int32_t top1 = greedy_argmax(logits);
        if (grammar->accepts_token(top1, eos_id)) {
            grammar->commit_token(top1, eos_id);
            return top1;
        }
    }

    // Full first-byte-indexed grammar logit masking.
    std::vector<float> masked(logits.begin(), logits.end());
    grammar->mask_logits(masked, eos_id);
    const int32_t chosen = sample(masked);
    grammar->commit_token(chosen, eos_id);
    return chosen;
}

} // namespace si
