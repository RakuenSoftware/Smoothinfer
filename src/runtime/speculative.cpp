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

    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    if (max_new_tokens == 0) return generated;

    stats_.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
    const auto t_prefill_start = std::chrono::steady_clock::now();

    // 1. Prefill both target and draft models (concurrently when on disjoint devices!).
    const bool disjoint_devs =
        (target_.plan().embed_device != draft_.plan().embed_device) &&
        (target_.plan().lm_head_device != draft_.plan().lm_head_device);
    StatusOr<std::vector<float>> t_logits_or = Status::ok();
    StatusOr<std::vector<float>> d_logits_or = Status::ok();
    if (disjoint_devs) {
        auto d_fut = std::async(std::launch::async, [&] { return draft_.forward(prompt_tokens, 0); });
        t_logits_or = target_.forward(prompt_tokens, 0);
        d_logits_or = d_fut.get();
    } else {
        t_logits_or = target_.forward(prompt_tokens, 0);
        if (t_logits_or) d_logits_or = draft_.forward(prompt_tokens, 0);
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
    if (target_.config().is_eos_token(last_tok) || generated.size() >= max_new_tokens) {
        finish_timing();
        return generated;
    }

    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());
    bool has_pending_draft_sync = false;
    int32_t pending_draft_tok = 0;

    // 2. Speculative draft -> parallel verify -> exact rollback loop.
    while (generated.size() < max_new_tokens && !target_.config().is_eos_token(last_tok)) {
        const uint32_t remaining = max_new_tokens - static_cast<uint32_t>(generated.size());
        const uint32_t k_steps = std::min(draft_k_, remaining);

        // Draft K candidate tokens autoregressively on draft_.
        // When the previous round emitted a bonus token, fuse the draft KV catch-up token
        // (at pos - 1) and the first new draft step (at pos) into ONE M=2 batch forward
        // (eliminating an entire draft full-model weight read per bonus round!).
        std::vector<int32_t> draft_toks;
        draft_toks.reserve(k_steps);
        int32_t cur = last_tok;
        uint32_t dpos = pos;
        uint32_t i_start = 0;
        if (has_pending_draft_sync && k_steps > 0) {
            int32_t pair[2] = {pending_draft_tok, cur};
            auto pair_or = draft_.forward_greedy_batch(pair, pos - 1u);
            if (!pair_or) return pair_or.status();
            cur = (*pair_or)[1];
            has_pending_draft_sync = false;
            ++dpos;
            draft_toks.push_back(cur);
            i_start = 1;
        }
        if (draft_toks.empty() || !target_.config().is_eos_token(draft_toks.back())) {
            for (uint32_t i = i_start; i < k_steps; ++i) {
                auto tok_or = draft_.forward_decode_greedy_fast(cur, dpos);
                if (tok_or) {
                    cur = *tok_or;
                } else {
                    int32_t one[1] = {cur};
                    auto dl = draft_.forward(one, dpos);
                    if (!dl) return dl.status();
                    cur = argmax_token(*dl);
                }
                ++dpos;
                draft_toks.push_back(cur);
                if (target_.config().is_eos_token(cur)) break;
            }
        }
        const uint32_t actual_k = static_cast<uint32_t>(draft_toks.size());
        stats_.draft_proposed += actual_k;
        ++stats_.verify_rounds;

        // Verify [last_tok, draft_toks[0..actual_k-1]] in ONE parallel batch forward on target_!
        std::vector<int32_t> verify_in;
        verify_in.reserve(1 + actual_k);
        verify_in.push_back(last_tok);
        verify_in.insert(verify_in.end(), draft_toks.begin(), draft_toks.end());

        auto batch_or = target_.forward_greedy_batch(verify_in, pos);
        if (!batch_or) return batch_or.status();
        const auto& target_ids = *batch_or;  // size == actual_k + 1

        bool mismatch = false;
        for (uint32_t i = 0; i < actual_k; ++i) {
            const int32_t t_tok = target_ids[i];
            if (t_tok == draft_toks[i]) {
                generated.push_back(t_tok);
                ++stats_.draft_accepted;
                ++stats_.total_generated;
                if (on_token) on_token(t_tok);
                if (target_.config().is_eos_token(t_tok) || generated.size() >= max_new_tokens) {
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
            const int32_t bonus = target_ids[actual_k];
            generated.push_back(bonus);
            ++stats_.bonus_tokens;
            ++stats_.total_generated;
            if (on_token) on_token(bonus);
            last_tok = bonus;

            // Defer draft KV catch-up of draft_toks.back() (at pos + actual_k) so it fuses
            // with the next round's first draft step into a single M=2 batch!
            pending_draft_tok = draft_toks.back();
            has_pending_draft_sync = true;
            pos = pos + actual_k + 1;
        }
    }

    finish_timing();
    return generated;
}

} // namespace si
