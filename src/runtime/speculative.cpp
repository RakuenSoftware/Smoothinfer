#include "runtime/speculative.h"

#include <algorithm>
#include <chrono>
#include <future>
#include <limits>

namespace si {

SpeculativeDecoder::SpeculativeDecoder(TransformerModel& target, TransformerModel& draft,
                                       uint32_t draft_k)
    : target_(target), draft_(draft), draft_k_(std::max<uint32_t>(1u, draft_k)) {}

int32_t SpeculativeDecoder::argmax_token(std::span<const float> logits) noexcept {
    int32_t best_i = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_i = static_cast<int32_t>(i);
        }
    }
    return best_i;
}

StatusOr<std::vector<int32_t>> SpeculativeDecoder::generate(
    std::span<const int32_t> prompt_tokens,
    uint32_t max_new_tokens,
    const std::function<void(int32_t)>& on_token) {
    if (prompt_tokens.empty()) {
        return Status::invalid_argument("SpeculativeDecoder::generate requires >= 1 prompt token");
    }

    stats_ = {};
    target_.reset_kv();
    draft_.reset_kv();

    const int32_t eos_id = target_.config().eos_token_id;
    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    if (max_new_tokens == 0) return generated;

    stats_.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    const auto t_prefill_start = std::chrono::steady_clock::now();

    // 1. Prefill target and draft models (concurrently when on distinct primary devices!).
    const bool distinct_devs =
        (target_.plan().embed_device != nullptr && draft_.plan().embed_device != nullptr &&
         target_.plan().embed_device != draft_.plan().embed_device);
    StatusOr<std::vector<float>> t_logits_or = Status::ok();
    StatusOr<std::vector<float>> d_logits_or = Status::ok();
    if (distinct_devs) {
        auto fut = std::async(std::launch::async, [&] { return draft_.forward(prompt_tokens, 0); });
        t_logits_or = target_.forward(prompt_tokens, 0);
        d_logits_or = fut.get();
    } else {
        t_logits_or = target_.forward(prompt_tokens, 0);
        d_logits_or = draft_.forward(prompt_tokens, 0);
    }
    if (!t_logits_or) return t_logits_or.status();
    if (!d_logits_or) return d_logits_or.status();

    const auto t_decode_start = std::chrono::steady_clock::now();
    stats_.prefill_ms = std::chrono::duration<double, std::milli>(t_decode_start - t_prefill_start).count();
    auto finish_timing = [&] {
        stats_.decode_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t_decode_start).count();
    };

    int32_t last_tok = argmax_token(*t_logits_or);
    generated.push_back(last_tok);
    ++stats_.total_generated;
    if (on_token) on_token(last_tok);
    if (last_tok == eos_id || generated.size() >= max_new_tokens) {
        return generated;
    }

    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());

    // 2. Speculative draft -> parallel verify -> exact rollback loop.
    while (generated.size() < max_new_tokens && last_tok != eos_id) {
        const uint32_t remaining = max_new_tokens - static_cast<uint32_t>(generated.size());
        const uint32_t k_steps = std::min(draft_k_, remaining);

        // Draft K candidate tokens autoregressively on draft_.
        std::vector<int32_t> draft_toks;
        draft_toks.reserve(k_steps);
        int32_t cur = last_tok;
        uint32_t dpos = pos;
        for (uint32_t i = 0; i < k_steps; ++i) {
            int32_t one[1] = {cur};
            auto dl = draft_.forward(one, dpos);
            if (!dl) return dl.status();
            ++dpos;
            cur = argmax_token(*dl);
            draft_toks.push_back(cur);
            if (cur == eos_id) break;
        }
        const uint32_t actual_k = static_cast<uint32_t>(draft_toks.size());
        stats_.draft_proposed += actual_k;
        ++stats_.verify_rounds;

        // Verify [last_tok, draft_toks[0..actual_k-1]] in ONE parallel batch forward on target_!
        std::vector<int32_t> verify_in;
        verify_in.reserve(1 + actual_k);
        verify_in.push_back(last_tok);
        verify_in.insert(verify_in.end(), draft_toks.begin(), draft_toks.end());

        auto batch_or = target_.forward_logits_batch(verify_in, pos);
        if (!batch_or) return batch_or.status();
        const auto& target_batch = *batch_or;  // size == actual_k + 1

        bool mismatch = false;
        for (uint32_t i = 0; i < actual_k; ++i) {
            const int32_t t_tok = argmax_token(target_batch[i]);
            if (t_tok == draft_toks[i]) {
                generated.push_back(t_tok);
                ++stats_.draft_accepted;
                ++stats_.total_generated;
                if (on_token) on_token(t_tok);
                if (t_tok == eos_id || generated.size() >= max_new_tokens) {
                    finish_timing();
                    return generated;
                }
            } else {
                // Reject draft[i..]: emit target's exact correction token and roll back both KV caches.
                generated.push_back(t_tok);
                ++stats_.total_generated;
                if (on_token) on_token(t_tok);
                last_tok = t_tok;
                pos = pos + 1 + i;
                target_.truncate_kv(pos);
                draft_.truncate_kv(pos);
                mismatch = true;
                break;
            }
        }

        if (!mismatch) {
            // All actual_k draft tokens matched! Emit free bonus token from target_batch[actual_k].
            const int32_t bonus = argmax_token(target_batch[actual_k]);
            generated.push_back(bonus);
            ++stats_.bonus_tokens;
            ++stats_.total_generated;
            if (on_token) on_token(bonus);
            last_tok = bonus;

            // Advance draft KV by the final accepted draft token so both KV caches align at pos + actual_k + 1.
            if (bonus != eos_id && generated.size() < max_new_tokens) {
                int32_t last_d[1] = {draft_toks.back()};
                auto sync_d = draft_.forward(last_d, pos + actual_k);
                if (!sync_d) return sync_d.status();
            }
            pos = pos + actual_k + 1;
        }
    }

    finish_timing();
    return generated;
}

} // namespace si
