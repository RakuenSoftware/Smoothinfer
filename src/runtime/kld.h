#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "smoothinfer/status.h"
#include "smoothinfer/tensor.h"

namespace si {

class TransformerModel;

// KL-divergence & Perplexity evaluation summary (adapted from Smooth-Radiance core/kld.cpp,
// extended per Stage 0 of SMOOTHQUANT_STRATEGY.md for strict two-checkpoint & forced-decode eval).
struct KldSummary {
    uint64_t positions = 0;
    double mean_kl = 0.0;
    double median_kl = 0.0;
    double p90_kl = 0.0;
    double p95_kl = 0.0;
    double p99_kl = 0.0;
    double p999_kl = 0.0;
    double max_kl = 0.0;
    uint64_t max_kl_pos = 0;
    uint64_t skipped_rows = 0;
    uint64_t nonfinite_rows = 0;
    double top1_agreement = 0.0;
    double mean_nll_ref = 0.0;
    double mean_nll_cand = 0.0;
    double ppl_ref = 0.0;
    double ppl_cand = 0.0;
    double ppl_ratio = 0.0;

    std::string format_table() const;
};

struct KldEvalOptions {
    enum class Mode : uint8_t {
        PrefillBatch = 0,
        ForcedDecode = 1,
        Both = 2,
    };

    bool strict_alignment = true;
    bool fail_on_nonfinite = true;
    Mode mode = Mode::Both;
    // Number of prefix tokens prefilled before stepping one ground-truth token at a time.
    // 0 => auto: (tokens.size() == 2 ? 0 : max(1, (tokens.size() - 1) / 2)).
    uint32_t decode_prefix_len = 0;
};

struct KldEvalReport {
    bool has_prefill = false;
    KldSummary prefill{};
    bool has_forced_decode = false;
    KldSummary forced_decode{};

    std::string format_table() const;
};

// Computes exact KL(P_ref || P_cand), top-1 argmax agreement, and reference/candidate perplexity
// over aligned logit rows [N][vocab] and next-token targets [N] (optional; if empty, ppl=0).
// Non-throwing compatibility helper: records skipped_rows and nonfinite_rows in KldSummary.
KldSummary compute_kld_summary(const std::vector<std::vector<float>>& ref_logits,
                               const std::vector<std::vector<float>>& cand_logits,
                               std::span<const int32_t> target_tokens = {});

// Strict Stage 0 KLD computation: fails closed on mismatched row/vocab shapes when
// opts.strict_alignment is true and on any NaN/Inf logits when opts.fail_on_nonfinite is true.
StatusOr<KldSummary> compute_kld_summary_checked(const std::vector<std::vector<float>>& ref_logits,
                                                 const std::vector<std::vector<float>>& cand_logits,
                                                 std::span<const int32_t> target_tokens,
                                                 const KldEvalOptions& opts);

// Runs ref_model and cand_model over tokens[0..T-1] in prefill batch mode (strict checked).
StatusOr<KldSummary> evaluate_model_kld(TransformerModel& ref_model,
                                        TransformerModel& cand_model,
                                        std::span<const int32_t> tokens);

// Runs ref_model and cand_model according to opts.mode (PrefillBatch, ForcedDecode, or Both).
// In ForcedDecode mode, both models prefill the identical prefix and then step one ground-truth
// token at a time (never feeding divergent sampled tokens), pooling total NLL before exp().
StatusOr<KldEvalReport> evaluate_model_kld(TransformerModel& ref_model,
                                           TransformerModel& cand_model,
                                           std::span<const int32_t> tokens,
                                           const KldEvalOptions& opts);

// Single-model isolated KV-cache KLD: runs ref_kv_dtype then re-initializes ONLY the KV cache
// to cand_kv_dtype on the identical loaded weights and device(s), avoiding 2x VRAM and cross-device drift.
StatusOr<KldEvalReport> evaluate_model_kv_kld(TransformerModel& model,
                                              KVDType ref_kv_dtype,
                                              KVDType cand_kv_dtype,
                                              std::span<const int32_t> tokens,
                                              const KldEvalOptions& opts);

} // namespace si
