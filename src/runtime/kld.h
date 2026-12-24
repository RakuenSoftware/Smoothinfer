#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "smoothinfer/status.h"

namespace si {

class TransformerModel;

// KL-divergence & Perplexity evaluation summary (adapted from Smooth-Radiance core/kld.cpp).
struct KldSummary {
    uint64_t positions = 0;
    double mean_kl = 0.0;
    double median_kl = 0.0;
    double p90_kl = 0.0;
    double p95_kl = 0.0;
    double p99_kl = 0.0;
    double max_kl = 0.0;
    double top1_agreement = 0.0;
    double ppl_ref = 0.0;
    double ppl_cand = 0.0;
    double ppl_ratio = 0.0;

    std::string format_table() const;
};

// Computes exact KL(P_ref || P_cand), top-1 argmax agreement, and reference/candidate perplexity
// over aligned logit rows [N][vocab] and next-token targets [N] (optional; if empty, ppl=0).
KldSummary compute_kld_summary(const std::vector<std::vector<float>>& ref_logits,
                               const std::vector<std::vector<float>>& cand_logits,
                               std::span<const int32_t> target_tokens = {});

// Runs ref_model and cand_model over tokens[0..T-1] and evaluates KLD + perplexity over positions 0..T-2.
StatusOr<KldSummary> evaluate_model_kld(TransformerModel& ref_model,
                                        TransformerModel& cand_model,
                                        std::span<const int32_t> tokens);

} // namespace si
