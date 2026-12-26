#include <cstdlib>
#include "runtime/kld.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>

#include "arch/transformer.h"

namespace si {

namespace {

double quantile_sorted(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    const double x = q * static_cast<double>(sorted.size() - 1);
    const std::size_t i = static_cast<std::size_t>(x);
    if (i + 1 >= sorted.size()) return sorted.back();
    return sorted[i] + (x - static_cast<double>(i)) * (sorted[i + 1] - sorted[i]);
}

void log_softmax_f64(const std::vector<float>& logits, std::vector<double>& logp, uint32_t& argmax) {
    const std::size_t n = logits.size();
    logp.resize(n);
    double mx = -std::numeric_limits<double>::infinity();
    argmax = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (v > mx) {
            mx = v;
            argmax = static_cast<uint32_t>(i);
        }
    }
    double sum_exp = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i]) - mx);
    }
    const double lse = mx + std::log(sum_exp);
    for (std::size_t i = 0; i < n; ++i) {
        logp[i] = static_cast<double>(logits[i]) - lse;
    }
}

} // namespace

KldSummary compute_kld_summary(const std::vector<std::vector<float>>& ref_logits,
                               const std::vector<std::vector<float>>& cand_logits,
                               std::span<const int32_t> target_tokens) {
    KldSummary s{};
    const std::size_t n = std::min(ref_logits.size(), cand_logits.size());
    if (n == 0) return s;

    std::vector<double> kl_vals;
    kl_vals.reserve(n);
    std::vector<double> lp_ref, lp_cand;
    uint64_t top1_match = 0;
    double nll_ref = 0.0, nll_cand = 0.0;
    uint64_t nll_cnt = 0;

    for (std::size_t i = 0; i < n; ++i) {
        if (ref_logits[i].empty() || ref_logits[i].size() != cand_logits[i].size()) continue;
        uint32_t arg_ref = 0, arg_cand = 0;
        log_softmax_f64(ref_logits[i], lp_ref, arg_ref);
        log_softmax_f64(cand_logits[i], lp_cand, arg_cand);

        if (arg_ref == arg_cand) ++top1_match;

        double kl = 0.0;
        for (std::size_t v = 0; v < lp_ref.size(); ++v) {
            const double p = std::exp(lp_ref[v]);
            kl += p * (lp_ref[v] - lp_cand[v]);
        }
        kl_vals.push_back(std::max(0.0, kl));

        static const bool kld_dbg = []() { const char* v = std::getenv("SI_KLD_DEBUG"); return v && v[0] == '1'; }();
        if (i < target_tokens.size()) {
            const int32_t tgt = target_tokens[i];
            if (tgt >= 0 && static_cast<std::size_t>(tgt) < lp_ref.size()) {
                const double nr = -lp_ref[static_cast<std::size_t>(tgt)];
                const double nc = -lp_cand[static_cast<std::size_t>(tgt)];
                nll_ref += nr;
                nll_cand += nc;
                ++nll_cnt;
                if (kld_dbg) {
                    std::fprintf(stderr, "  pos=%2zu tgt=%6d top1=(%6u,%6u) kl=%.5f nll=(%.3f,%.3f)\n",
                                 i, tgt, arg_ref, arg_cand, kl, nr, nc);
                }
            }
        }
    }

    if (kl_vals.empty()) return s;
    std::sort(kl_vals.begin(), kl_vals.end());
    double sum = 0.0;
    for (double v : kl_vals) sum += v;

    s.positions = kl_vals.size();
    s.mean_kl = sum / static_cast<double>(s.positions);
    s.median_kl = quantile_sorted(kl_vals, 0.50);
    s.p90_kl = quantile_sorted(kl_vals, 0.90);
    s.p95_kl = quantile_sorted(kl_vals, 0.95);
    s.p99_kl = quantile_sorted(kl_vals, 0.99);
    s.max_kl = kl_vals.back();
    s.top1_agreement = static_cast<double>(top1_match) / static_cast<double>(s.positions);
    if (nll_cnt > 0) {
        s.ppl_ref = std::exp(nll_ref / static_cast<double>(nll_cnt));
        s.ppl_cand = std::exp(nll_cand / static_cast<double>(nll_cnt));
        s.ppl_ratio = (s.ppl_ref > 0.0) ? (s.ppl_cand / s.ppl_ref) : 0.0;
    }
    return s;
}

std::string KldSummary::format_table() const {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "KLD Evaluation (%llu positions):\n"
                  "  KL(ref||cand) : mean=%.6f  median=%.6f  p90=%.6f  p95=%.6f  p99=%.6f  max=%.6f\n"
                  "  Top-1 match   : %.2f%%\n"
                  "  Perplexity    : ref=%.4f  cand=%.4f  ratio=%.4f\n",
                  static_cast<unsigned long long>(positions),
                  mean_kl, median_kl, p90_kl, p95_kl, p99_kl, max_kl,
                  top1_agreement * 100.0, ppl_ref, ppl_cand, ppl_ratio);
    return buf;
}

StatusOr<KldSummary> evaluate_model_kld(TransformerModel& ref_model,
                                        TransformerModel& cand_model,
                                        std::span<const int32_t> tokens) {
    if (tokens.size() < 2) {
        return Status::invalid_argument("KLD evaluation requires at least 2 tokens");
    }
    ref_model.reset_kv();
    cand_model.reset_kv();

    const std::span<const int32_t> inputs = tokens.subspan(0, tokens.size() - 1);
    const std::span<const int32_t> targets = tokens.subspan(1);

    auto ref_or = ref_model.forward_logits_batch(inputs, 0);
    if (!ref_or) return ref_or.status();
    auto cand_or = cand_model.forward_logits_batch(inputs, 0);
    if (!cand_or) return cand_or.status();

    return compute_kld_summary(*ref_or, *cand_or, targets);
}

} // namespace si
