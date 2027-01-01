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

bool row_all_finite(const std::vector<float>& logits) noexcept {
    for (float v : logits) {
        if (!std::isfinite(v)) return false;
    }
    return true;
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

StatusOr<KldSummary> compute_kld_summary_impl(const std::vector<std::vector<float>>& ref_logits,
                                              const std::vector<std::vector<float>>& cand_logits,
                                              std::span<const int32_t> target_tokens,
                                              bool strict_alignment,
                                              bool fail_on_nonfinite) {
    KldSummary s{};
    if (strict_alignment && ref_logits.size() != cand_logits.size()) {
        return Status::invalid_argument(
            "KLD strict alignment failed: ref rows (" + std::to_string(ref_logits.size()) +
            ") != cand rows (" + std::to_string(cand_logits.size()) + ")");
    }
    if (strict_alignment && !target_tokens.empty() && target_tokens.size() != ref_logits.size()) {
        return Status::invalid_argument(
            "KLD strict alignment failed: target_tokens (" + std::to_string(target_tokens.size()) +
            ") != logit rows (" + std::to_string(ref_logits.size()) + ")");
    }

    const std::size_t n = std::min(ref_logits.size(), cand_logits.size());
    if (ref_logits.size() != cand_logits.size()) {
        s.skipped_rows += static_cast<uint64_t>(
            std::max(ref_logits.size(), cand_logits.size()) - n);
    }
    if (n == 0) {
        if (strict_alignment) {
            return Status::invalid_argument("KLD strict alignment failed: 0 logit rows");
        }
        return s;
    }

    std::vector<double> kl_vals;
    kl_vals.reserve(n);
    std::vector<double> lp_ref, lp_cand;
    uint64_t top1_match = 0;
    double nll_ref = 0.0, nll_cand = 0.0;
    uint64_t nll_cnt = 0;
    double best_max_kl = -1.0;
    uint64_t best_max_pos = 0;

    static const bool kld_dbg = []() {
        const char* v = std::getenv("SI_KLD_DEBUG");
        return v && v[0] == '1';
    }();

    for (std::size_t i = 0; i < n; ++i) {
        if (ref_logits[i].empty() || ref_logits[i].size() != cand_logits[i].size()) {
            ++s.skipped_rows;
            if (strict_alignment) {
                return Status::invalid_argument(
                    "KLD strict alignment failed at row " + std::to_string(i) +
                    ": ref vocab=" + std::to_string(ref_logits[i].size()) +
                    " cand vocab=" + std::to_string(cand_logits[i].size()));
            }
            continue;
        }
        if (!row_all_finite(ref_logits[i]) || !row_all_finite(cand_logits[i])) {
            ++s.nonfinite_rows;
            if (fail_on_nonfinite) {
                return Status::invalid_argument(
                    "KLD non-finite logits detected at row " + std::to_string(i));
            }
            ++s.skipped_rows;
            continue;
        }

        uint32_t arg_ref = 0, arg_cand = 0;
        log_softmax_f64(ref_logits[i], lp_ref, arg_ref);
        log_softmax_f64(cand_logits[i], lp_cand, arg_cand);

        if (arg_ref == arg_cand) ++top1_match;

        double kl = 0.0;
        for (std::size_t v = 0; v < lp_ref.size(); ++v) {
            const double p = std::exp(lp_ref[v]);
            kl += p * (lp_ref[v] - lp_cand[v]);
        }
        if (!std::isfinite(kl)) {
            ++s.nonfinite_rows;
            if (fail_on_nonfinite) {
                return Status::invalid_argument(
                    "KLD non-finite KL value at row " + std::to_string(i));
            }
            ++s.skipped_rows;
            continue;
        }
        const double kl_clamped = std::max(0.0, kl);
        if (kl_clamped > best_max_kl) {
            best_max_kl = kl_clamped;
            best_max_pos = static_cast<uint64_t>(i);
        }
        kl_vals.push_back(kl_clamped);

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
                                 i, tgt, arg_ref, arg_cand, kl_clamped, nr, nc);
                }
            }
        }
    }

    if (kl_vals.empty()) {
        if (strict_alignment || fail_on_nonfinite) {
            return Status::invalid_argument("KLD produced 0 valid rows");
        }
        return s;
    }

    std::sort(kl_vals.begin(), kl_vals.end());
    double sum = 0.0;
    for (double v : kl_vals) sum += v;

    s.positions = kl_vals.size();
    s.mean_kl = sum / static_cast<double>(s.positions);
    s.median_kl = quantile_sorted(kl_vals, 0.50);
    s.p90_kl = quantile_sorted(kl_vals, 0.90);
    s.p95_kl = quantile_sorted(kl_vals, 0.95);
    s.p99_kl = quantile_sorted(kl_vals, 0.99);
    s.p999_kl = quantile_sorted(kl_vals, 0.999);
    s.max_kl = kl_vals.back();
    s.max_kl_pos = best_max_pos;
    s.top1_agreement = static_cast<double>(top1_match) / static_cast<double>(s.positions);
    if (nll_cnt > 0) {
        s.mean_nll_ref = nll_ref / static_cast<double>(nll_cnt);
        s.mean_nll_cand = nll_cand / static_cast<double>(nll_cnt);
        s.ppl_ref = std::exp(s.mean_nll_ref);
        s.ppl_cand = std::exp(s.mean_nll_cand);
        s.ppl_ratio = (s.ppl_ref > 0.0) ? (s.ppl_cand / s.ppl_ref) : 0.0;
    }
    return s;
}

} // namespace

KldSummary compute_kld_summary(const std::vector<std::vector<float>>& ref_logits,
                               const std::vector<std::vector<float>>& cand_logits,
                               std::span<const int32_t> target_tokens) {
    auto res = compute_kld_summary_impl(ref_logits, cand_logits, target_tokens, false, false);
    return res ? *res : KldSummary{};
}

StatusOr<KldSummary> compute_kld_summary_checked(const std::vector<std::vector<float>>& ref_logits,
                                                 const std::vector<std::vector<float>>& cand_logits,
                                                 std::span<const int32_t> target_tokens,
                                                 const KldEvalOptions& opts) {
    return compute_kld_summary_impl(ref_logits, cand_logits, target_tokens,
                                    opts.strict_alignment, opts.fail_on_nonfinite);
}

std::string KldSummary::format_table() const {
    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "KLD Evaluation (%llu positions, skipped=%llu, nonfinite=%llu):\n"
                  "  KL(ref||cand) : mean=%.6f  median=%.6f  p90=%.6f  p95=%.6f  p99=%.6f  p99.9=%.6f  max=%.6f (pos=%llu)\n"
                  "  Top-1 match   : %.2f%%\n"
                  "  NLL / PPL     : mean_nll=(ref=%.5f, cand=%.5f)  ppl=(ref=%.4f, cand=%.4f, ratio=%.4f)\n",
                  static_cast<unsigned long long>(positions),
                  static_cast<unsigned long long>(skipped_rows),
                  static_cast<unsigned long long>(nonfinite_rows),
                  mean_kl, median_kl, p90_kl, p95_kl, p99_kl, p999_kl, max_kl,
                  static_cast<unsigned long long>(max_kl_pos),
                  top1_agreement * 100.0,
                  mean_nll_ref, mean_nll_cand, ppl_ref, ppl_cand, ppl_ratio);
    return buf;
}

std::string KldEvalReport::format_table() const {
    std::ostringstream oss;
    if (has_prefill) {
        oss << "[Prefill Batch]\n" << prefill.format_table();
    }
    if (has_forced_decode) {
        oss << "[Forced Decode (M=1)]\n" << forced_decode.format_table();
    }
    return oss.str();
}

StatusOr<KldSummary> evaluate_model_kld(TransformerModel& ref_model,
                                        TransformerModel& cand_model,
                                        std::span<const int32_t> tokens) {
    KldEvalOptions opts{};
    opts.mode = KldEvalOptions::Mode::PrefillBatch;
    auto rep_or = evaluate_model_kld(ref_model, cand_model, tokens, opts);
    if (!rep_or) return rep_or.status();
    return rep_or->prefill;
}

StatusOr<KldEvalReport> evaluate_model_kld(TransformerModel& ref_model,
                                           TransformerModel& cand_model,
                                           std::span<const int32_t> tokens,
                                           const KldEvalOptions& opts) {
    if (tokens.size() < 2) {
        return Status::invalid_argument("KLD evaluation requires at least 2 tokens");
    }

    KldEvalReport report{};

    if (opts.mode == KldEvalOptions::Mode::PrefillBatch ||
        opts.mode == KldEvalOptions::Mode::Both) {
        ref_model.reset_kv();
        cand_model.reset_kv();

        const std::span<const int32_t> inputs = tokens.subspan(0, tokens.size() - 1);
        const std::span<const int32_t> targets = tokens.subspan(1);

        auto ref_or = ref_model.forward_logits_batch(inputs, 0);
        if (!ref_or) return ref_or.status();
        auto cand_or = cand_model.forward_logits_batch(inputs, 0);
        if (!cand_or) return cand_or.status();

        auto sum_or = compute_kld_summary_checked(*ref_or, *cand_or, targets, opts);
        if (!sum_or) return sum_or.status();
        report.has_prefill = true;
        report.prefill = *sum_or;
    }

    if (opts.mode == KldEvalOptions::Mode::ForcedDecode ||
        opts.mode == KldEvalOptions::Mode::Both) {
        ref_model.reset_kv();
        cand_model.reset_kv();

        // Keep at least 1 M=1 forced-decode token predicting tokens[t+1].
        std::size_t prefix_len = 0;
        if (opts.decode_prefix_len > 0) {
            prefix_len = std::min<std::size_t>(opts.decode_prefix_len, tokens.size() - 2);
        } else if (tokens.size() >= 3) {
            prefix_len = std::max<std::size_t>(1, (tokens.size() - 1) / 2);
            if (prefix_len > tokens.size() - 2) prefix_len = tokens.size() - 2;
        }

        if (prefix_len > 0) {
            const std::span<const int32_t> prefix = tokens.subspan(0, prefix_len);
            auto r_pre = ref_model.forward(prefix, 0);
            if (!r_pre) return r_pre.status();
            auto c_pre = cand_model.forward(prefix, 0);
            if (!c_pre) return c_pre.status();
        }

        const std::size_t dec_steps = (tokens.size() - 1) - prefix_len;
        std::vector<std::vector<float>> ref_dec;
        std::vector<std::vector<float>> cand_dec;
        std::vector<int32_t> dec_targets;
        ref_dec.reserve(dec_steps);
        cand_dec.reserve(dec_steps);
        dec_targets.reserve(dec_steps);

        for (std::size_t t = prefix_len; t + 1 < tokens.size(); ++t) {
            const std::span<const int32_t> step_tok = tokens.subspan(t, 1);
            auto rl = ref_model.forward(step_tok, static_cast<uint32_t>(t));
            if (!rl) return rl.status();
            auto cl = cand_model.forward(step_tok, static_cast<uint32_t>(t));
            if (!cl) return cl.status();
            ref_dec.push_back(std::move(*rl));
            cand_dec.push_back(std::move(*cl));
            dec_targets.push_back(tokens[t + 1]);
        }

        auto sum_or = compute_kld_summary_checked(ref_dec, cand_dec, dec_targets, opts);
        if (!sum_or) return sum_or.status();
        report.has_forced_decode = true;
        report.forced_decode = *sum_or;
    }

    return report;
}

StatusOr<KldEvalReport> evaluate_model_kv_kld(TransformerModel& model,
                                              KVDType ref_kv_dtype,
                                              KVDType cand_kv_dtype,
                                              std::span<const int32_t> tokens,
                                              const KldEvalOptions& opts) {
    if (tokens.size() < 2) {
        return Status::invalid_argument("KLD evaluation requires at least 2 tokens");
    }

    KldEvalReport report{};
    std::vector<std::vector<float>> ref_prefill;
    std::vector<std::vector<float>> ref_dec;
    std::vector<int32_t> dec_targets;

    std::size_t prefix_len = 0;
    if (opts.decode_prefix_len > 0) {
        prefix_len = std::min<std::size_t>(opts.decode_prefix_len, tokens.size() - 2);
    } else if (tokens.size() >= 3) {
        prefix_len = std::max<std::size_t>(1, (tokens.size() - 1) / 2);
        if (prefix_len > tokens.size() - 2) prefix_len = tokens.size() - 2;
    }

    const auto orig_layer_dtypes = model.kv_cache().layer_kv_dtypes();
    const bool orig_hetero = model.kv_cache().is_heterogeneous();
    // Pass 1: Reference KV dtype on the exact loaded model weights
    if (Status st = model.reinit_kv_cache(ref_kv_dtype); !st) return st;
    if (opts.mode == KldEvalOptions::Mode::PrefillBatch ||
        opts.mode == KldEvalOptions::Mode::Both) {
        model.reset_kv();
        auto r_or = model.forward_logits_batch(tokens.subspan(0, tokens.size() - 1), 0);
        if (!r_or) return r_or.status();
        ref_prefill = std::move(*r_or);
    }
    if (opts.mode == KldEvalOptions::Mode::ForcedDecode ||
        opts.mode == KldEvalOptions::Mode::Both) {
        model.reset_kv();
        if (prefix_len > 0) {
            auto r_pre = model.forward(tokens.subspan(0, prefix_len), 0);
            if (!r_pre) return r_pre.status();
        }
        ref_dec.reserve((tokens.size() - 1) - prefix_len);
        dec_targets.reserve((tokens.size() - 1) - prefix_len);
        for (std::size_t t = prefix_len; t + 1 < tokens.size(); ++t) {
            auto rl = model.forward(tokens.subspan(t, 1), static_cast<uint32_t>(t));
            if (!rl) return rl.status();
            ref_dec.push_back(std::move(*rl));
            dec_targets.push_back(tokens[t + 1]);
        }
    }

    // Pass 2: Candidate KV dtype on the exact same loaded model weights
    if (orig_hetero && model.qs_policy().tier == QsTier::Auto) {
        if (Status st = model.reinit_kv_cache(cand_kv_dtype, orig_layer_dtypes); !st) return st;
    } else {
        if (Status st = model.reinit_kv_cache(cand_kv_dtype); !st) return st;
    }
    if (opts.mode == KldEvalOptions::Mode::PrefillBatch ||
        opts.mode == KldEvalOptions::Mode::Both) {
        model.reset_kv();
        auto c_or = model.forward_logits_batch(tokens.subspan(0, tokens.size() - 1), 0);
        if (!c_or) return c_or.status();
        auto sum_or = compute_kld_summary_checked(ref_prefill, *c_or, tokens.subspan(1), opts);
        if (!sum_or) return sum_or.status();
        report.has_prefill = true;
        report.prefill = *sum_or;
    }
    if (opts.mode == KldEvalOptions::Mode::ForcedDecode ||
        opts.mode == KldEvalOptions::Mode::Both) {
        model.reset_kv();
        if (prefix_len > 0) {
            auto c_pre = model.forward(tokens.subspan(0, prefix_len), 0);
            if (!c_pre) return c_pre.status();
        }
        std::vector<std::vector<float>> cand_dec;
        cand_dec.reserve(ref_dec.size());
        for (std::size_t t = prefix_len; t + 1 < tokens.size(); ++t) {
            auto cl = model.forward(tokens.subspan(t, 1), static_cast<uint32_t>(t));
            if (!cl) return cl.status();
            cand_dec.push_back(std::move(*cl));
        }
        auto sum_or = compute_kld_summary_checked(ref_dec, cand_dec, dec_targets, opts);
        if (!sum_or) return sum_or.status();
        report.has_forced_decode = true;
        report.forced_decode = *sum_or;
    }

    return report;
}

} // namespace si
