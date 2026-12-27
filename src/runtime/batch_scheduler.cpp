#include "runtime/batch_scheduler.h"

#include <algorithm>
#include <chrono>

#include "core/log.h"

namespace si {

namespace {

uint64_t now_us() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

} // namespace

ContinuousBatchScheduler::ContinuousBatchScheduler(TransformerModel& model, ContinuousBatchConfig cfg)
    : model_(model), cfg_(cfg) {
    if (cfg_.max_batch_size == 0) cfg_.max_batch_size = 1;
    if (cfg_.prefill_chunk_size == 0) cfg_.prefill_chunk_size = 128;
    if (cfg_.max_seq_len == 0) cfg_.max_seq_len = model_.kv_cache().max_seq_len();
}

ContinuousBatchScheduler::~ContinuousBatchScheduler() { shutdown(); }

Status ContinuousBatchScheduler::start() {
    std::lock_guard<std::mutex> lock(mu_);
    if (running_) return Status::ok();

    slots_.clear();
    slots_.resize(cfg_.max_batch_size);
    // Adopt model_.kv_cache() directly into slot 0 (0 extra VRAM + keeps CUDA Graph hot across steps!).
    // Slots 1..N-1 allocate their own isolated PagedKVCache lazily only when concurrent requests arrive.
    bound_kv_slot_ = 0;
    bound_recurrent_slot_ = -1;
    slots_[0].kv_allocated = true;
    for (uint32_t i = 0; i < cfg_.max_batch_size; ++i) {
        slots_[i].occupied = false;
    }

    stop_ = false;
    running_ = true;
    worker_ = std::thread([this] { loop(); });
    return Status::ok();
}

void ContinuousBatchScheduler::shutdown() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!running_) return;
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    std::lock_guard<std::mutex> lock(mu_);
    running_ = false;
    while (!queue_.empty()) {
        auto item = std::move(queue_.front());
        queue_.pop_front();
        item.promise.set_value(Status::internal("ContinuousBatchScheduler shutting down"));
    }
    for (auto& s : slots_) {
        if (s.occupied) {
            s.promise.set_value(Status::internal("ContinuousBatchScheduler shutting down"));
            s.occupied = false;
        }
    }
    if (bound_kv_slot_ > 0 && static_cast<std::size_t>(bound_kv_slot_) < slots_.size()) {
        // Restore slot 0's original PagedKVCache back into model_ before releasing slots.
        model_.swap_kv_cache(slots_[static_cast<std::size_t>(bound_kv_slot_)].kv_cache);
        model_.swap_kv_cache(slots_[0].kv_cache);
    }
    bound_kv_slot_ = -1;
    slots_.clear();
}

Status ContinuousBatchScheduler::bind_slot_kv(int32_t slot_idx) {
    if (bound_kv_slot_ == slot_idx) return Status::ok();
    auto& target = slots_[static_cast<std::size_t>(slot_idx)];
    if (!target.kv_allocated) {
        auto kv_or = model_.allocate_kv_cache(cfg_.max_seq_len);
        if (!kv_or) return kv_or.status();
        target.kv_cache = std::move(*kv_or);
        target.kv_allocated = true;
    }
    if (bound_kv_slot_ >= 0 && static_cast<std::size_t>(bound_kv_slot_) < slots_.size()) {
        // Park outgoing slot's KV cache from model_ into its slot struct.
        model_.swap_kv_cache(slots_[static_cast<std::size_t>(bound_kv_slot_)].kv_cache);
    }
    // Load incoming slot's KV cache into model_.
    model_.swap_kv_cache(target.kv_cache);
    bound_kv_slot_ = slot_idx;
    return Status::ok();
}

std::future<StatusOr<GenerationResult>> ContinuousBatchScheduler::submit(GenerationRequest req) {
    PendingItem item;
    item.req = std::move(req);
    auto fut = item.promise.get_future();
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!running_ || stop_) {
            item.promise.set_value(Status::internal("ContinuousBatchScheduler is not running"));
            return fut;
        }
        queue_.push_back(std::move(item));
        stats_.total_submitted++;
    }
    cv_.notify_one();
    return fut;
}

StatusOr<GenerationResult> ContinuousBatchScheduler::run_generation(GenerationRequest req) {
    return submit(std::move(req)).get();
}

ContinuousBatchStats ContinuousBatchScheduler::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

void ContinuousBatchScheduler::admit_pending_locked() {
    uint32_t active = 0;
    for (const auto& s : slots_) {
        if (s.occupied) active++;
    }

    for (auto& s : slots_) {
        if (s.occupied) continue;
        if (queue_.empty()) break;

        PendingItem item = std::move(queue_.front());
        queue_.pop_front();

        std::vector<int32_t> prompt_ids = item.req.prompt_tokens;
        if (prompt_ids.empty() && !item.req.prompt_text.empty()) {
            prompt_ids = model_.tokenizer().encode(item.req.prompt_text, true);
        }
        if (prompt_ids.empty()) {
            item.promise.set_value(Status::invalid_argument("ContinuousBatchScheduler received empty prompt"));
            continue;
        }

        const int32_t s_idx = static_cast<int32_t>(&s - slots_.data());
        s.occupied = true;
        if (bound_kv_slot_ == s_idx) {
            model_.mutable_kv_cache().reset();
        } else if (s.kv_allocated) {
            s.kv_cache.reset();
        }
        s.recurrent_state = {};
        s.req = std::move(item.req);
        s.promise = std::move(item.promise);
        s.prompt_ids = std::move(prompt_ids);
        s.generated_ids.clear();
        s.prefill_pos = 0;
        s.pending_token = -1;
        s.in_decode = false;
        s.full_text.clear();
        s.start_us = now_us();
        s.ttft_ms = 0.0;
        s.sampler = Sampler(s.req.sampler);
        active++;
    }

    if (active > stats_.peak_active_slots) {
        stats_.peak_active_slots = active;
    }
}

void ContinuousBatchScheduler::finish_slot(ActiveSlot& slot, StatusOr<GenerationResult> res) {
    const int32_t slot_idx = static_cast<int32_t>(&slot - slots_.data());
    if (bound_recurrent_slot_ == slot_idx) {
        bound_recurrent_slot_ = -1;
    }
    slot.occupied = false;
    if (bound_kv_slot_ == slot_idx) {
        model_.mutable_kv_cache().reset();
    } else if (slot.kv_allocated) {
        slot.kv_cache.reset();
    }
    slot.recurrent_state = {};
    slot.prompt_ids.clear();
    slot.generated_ids.clear();
    slot.full_text.clear();
    {
        std::lock_guard<std::mutex> lock(mu_);
        stats_.total_completed++;
    }
    slot.promise.set_value(std::move(res));
}

void ContinuousBatchScheduler::loop() {
    const auto& cfg = model_.config();

    while (true) {
        uint32_t active_count = 0;
        {
            std::unique_lock<std::mutex> lock(mu_);
            admit_pending_locked();
            for (const auto& s : slots_) {
                if (s.occupied) active_count++;
            }
            if (active_count == 0) {
                if (stop_) return;
                cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
                continue;
            }
            stats_.total_iterations++;
        }

        // Single-slot speculative fast path: when only 1 request is active with no queued peers or grammar,
        // delegate to model_.generate() so --serve gets full Qwen4 GPU-MTP + Hybrid Suffix and NemoChonk
        // Lossless Suffix Speculative Verify with zero 1 MB/tok D2H logits copies!
        if (active_count == 1u) {
            bool queue_empty = false;
            { std::lock_guard<std::mutex> lock(mu_); queue_empty = queue_.empty(); }
            if (queue_empty) {
                int32_t solo_idx = -1;
                for (std::size_t si = 0; si < slots_.size(); ++si) {
                    if (slots_[si].occupied) { solo_idx = static_cast<int32_t>(si); break; }
                }
                if (solo_idx >= 0) {
                    auto& slot = slots_[static_cast<std::size_t>(solo_idx)];
                    const bool want_spec_fast =
                        !slot.in_decode && slot.prefill_pos == 0u &&
                        !slot.req.grammar && !slot.req.sampler.has_penalties() &&
                        slot.req.max_tokens > 1u &&
                        (model_.has_dflash2() ||
                         model_.has_gemma4_assistant() ||
                         (slot.req.sampler.temperature <= 0.0f &&
                          cfg.final_logit_softcapping <= 0.0f &&
                          ((model_.has_native_mtp() && model_.mtp_draft_k() > 0u) ||
                           model_.has_gpu_expert_cache())));
                    if (want_spec_fast) {
                        if (Status bst = bind_slot_kv(solo_idx); !bst) {
                            finish_slot(slot, bst);
                            continue;
                        }
                        bound_recurrent_slot_ = solo_idx;
                        std::atomic<bool> cancel_flag{false};
                        std::string stop_reason;
                        std::string matched_stop;
                        model_.set_generate_cancel(&cancel_flag);
                        auto gen_or = model_.generate(
                            slot.prompt_ids, slot.req.max_tokens, slot.req.sampler,
                            [&](int32_t tok) {
                                if (cancel_flag.load(std::memory_order_relaxed)) return;
                                if (slot.generated_ids.empty()) {
                                    slot.ttft_ms = static_cast<double>(now_us() - slot.start_us) / 1000.0;
                                }
                                if (cfg.is_eos_token(tok)) {
                                    stop_reason = "stop";
                                    cancel_flag.store(true, std::memory_order_relaxed);
                                    return;
                                }
                                slot.generated_ids.push_back(tok);
                                const std::string piece = model_.tokenizer().valid()
                                    ? model_.tokenizer().decode_token(tok)
                                    : std::string();
                                slot.full_text += piece;
                                for (const auto& seq : slot.req.stop_sequences) {
                                    if (!seq.empty()) {
                                        auto pos_s = slot.full_text.find(seq);
                                        if (pos_s != std::string::npos) {
                                            slot.full_text.resize(pos_s);
                                            stop_reason = "stop_sequence";
                                            matched_stop = seq;
                                            cancel_flag.store(true, std::memory_order_relaxed);
                                            return;
                                        }
                                    }
                                }
                                if (slot.req.on_delta && !slot.req.on_delta(piece, tok)) {
                                    stop_reason = "cancelled";
                                    cancel_flag.store(true, std::memory_order_relaxed);
                                }
                            });
                        model_.set_generate_cancel(nullptr);
                        if (!gen_or) {
                            finish_slot(slot, gen_or.status());
                            continue;
                        }
                        if (stop_reason.empty()) stop_reason = "length";
                        { std::lock_guard<std::mutex> lock(mu_); stats_.total_decode_steps += slot.generated_ids.size(); }
                        GenerationResult r;
                        r.model_id = slot.req.model_id;
                        r.text = slot.full_text;
                        r.stop_reason = stop_reason;
                        r.matched_stop_sequence = matched_stop;
                        r.prompt_tokens = static_cast<uint32_t>(slot.prompt_ids.size());
                        r.completion_tokens = static_cast<uint32_t>(slot.generated_ids.size());
                        r.ttft_ms = slot.ttft_ms;
                        r.total_ms = static_cast<double>(now_us() - slot.start_us) / 1000.0;
                        finish_slot(slot, std::move(r));
                        continue;
                    }
                }
            }
        }

        // Round-robin step every active slot once (interleaving chunked prefill & single-token decode!)
        for (std::size_t si = 0; si < slots_.size(); ++si) {
            auto& slot = slots_[si];
            if (!slot.occupied) continue;
            const int32_t slot_idx = static_cast<int32_t>(si);

            // Lazily bind this slot's isolated PagedKVCache + on-device recurrent state ownership!
            // Keeping the same slot bound across consecutive decode steps avoids invalidating the CUDA Graph!
            if (Status bst = bind_slot_kv(slot_idx); !bst) {
                finish_slot(slot, bst);
                continue;
            }
            if (model_.has_recurrent_state()) {
                if (bound_recurrent_slot_ != slot_idx) {
                    if (bound_recurrent_slot_ >= 0 &&
                        static_cast<std::size_t>(bound_recurrent_slot_) < slots_.size() &&
                        slots_[static_cast<std::size_t>(bound_recurrent_slot_)].occupied) {
                        auto snap_or = model_.snapshot_recurrent_state();
                        if (snap_or) {
                            slots_[static_cast<std::size_t>(bound_recurrent_slot_)].recurrent_state = std::move(*snap_or);
                        }
                    }
                    if (slot.prefill_pos == 0) {
                        model_.reset_recurrent_state();
                    } else {
                        (void)model_.restore_recurrent_state(slot.recurrent_state);
                    }
                    bound_recurrent_slot_ = slot_idx;
                } else if (slot.prefill_pos == 0) {
                    model_.reset_recurrent_state();
                }
            }

            StatusOr<std::vector<float>> logits_or = Status::ok();
            bool produced_token = false;
            bool has_fast_tok = false;
            int32_t fast_tok = -1;

            if (!slot.in_decode) {
                const uint32_t remaining = static_cast<uint32_t>(slot.prompt_ids.size()) - slot.prefill_pos;
                const uint32_t chunk = std::min<uint32_t>(cfg_.prefill_chunk_size, remaining);
                std::span<const int32_t> chunk_span(slot.prompt_ids.data() + slot.prefill_pos, chunk);

                logits_or = model_.forward(chunk_span, slot.prefill_pos);
                slot.prefill_pos += chunk;
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    stats_.total_prefill_chunks++;
                }

                if (logits_or && slot.prefill_pos >= slot.prompt_ids.size()) {
                    slot.in_decode = true;
                    produced_token = true;
                }
            } else {
                const uint32_t pos = static_cast<uint32_t>(slot.prompt_ids.size() + slot.generated_ids.size() - 1u);
                int32_t tok = slot.pending_token;
                const bool can_greedy_fast =
                    !slot.req.grammar &&
                    !slot.req.sampler.has_penalties() &&
                    slot.req.sampler.temperature <= 0.0f &&
                    cfg.output_multiplier > 0.0f &&
                    cfg.final_logit_softcapping <= 0.0f;
                if (can_greedy_fast) {
                    auto fast_or = model_.forward_decode_greedy_fast(tok, pos);
                    if (fast_or) {
                        fast_tok = *fast_or;
                        has_fast_tok = true;
                        produced_token = true;
                        std::lock_guard<std::mutex> lock(mu_);
                        stats_.total_decode_steps++;
                    }
                }
                if (!has_fast_tok) {
                    logits_or = model_.forward(std::span<const int32_t>(&tok, 1), pos);
                    {
                        std::lock_guard<std::mutex> lock(mu_);
                        stats_.total_decode_steps++;
                    }
                    if (logits_or) produced_token = true;
                }
            }

            if (!has_fast_tok && !logits_or) {
                finish_slot(slot, logits_or.status());
                continue;
            }

            if (!produced_token) {
                // Still completing chunked prefill; yield to other slots in this iteration!
                continue;
            }

            if (slot.req.max_tokens == 0) {
                GenerationResult r;
                r.model_id = slot.req.model_id;
                r.stop_reason = "length";
                r.prompt_tokens = static_cast<uint32_t>(slot.prompt_ids.size());
                r.total_ms = static_cast<double>(now_us() - slot.start_us) / 1000.0;
                finish_slot(slot, std::move(r));
                continue;
            }

            if (!has_fast_tok && slot.req.sampler.has_penalties()) {
                std::vector<int32_t> penalty_hist;
                penalty_hist.reserve(slot.prompt_ids.size() + slot.generated_ids.size());
                penalty_hist.insert(penalty_hist.end(), slot.prompt_ids.begin(), slot.prompt_ids.end());
                penalty_hist.insert(penalty_hist.end(), slot.generated_ids.begin(), slot.generated_ids.end());
                slot.sampler.apply_penalties(*logits_or, penalty_hist);
            }
            GrammarConstraint* grammar = slot.req.grammar.get();
            const int32_t next_tok = has_fast_tok
                                         ? fast_tok
                                         : (grammar
                                                ? slot.sampler.sample(*logits_or, grammar, cfg.eos_token_id, cfg.eos_token_ids)
                                                : slot.sampler.sample(*logits_or));
            if (slot.generated_ids.empty()) {
                slot.ttft_ms = static_cast<double>(now_us() - slot.start_us) / 1000.0;
            }

            std::string stop_reason;
            std::string matched_stop;
            if (cfg.is_eos_token(next_tok)) {
                stop_reason = "stop";
            } else {
                slot.generated_ids.push_back(next_tok);
                slot.pending_token = next_tok;
                const std::string piece = model_.tokenizer().valid()
                    ? model_.tokenizer().decode_token(next_tok)
                    : std::string();
                slot.full_text += piece;

                // Check stop sequences
                for (const auto& seq : slot.req.stop_sequences) {
                    if (!seq.empty()) {
                        auto pos_s = slot.full_text.find(seq);
                        if (pos_s != std::string::npos) {
                            slot.full_text.resize(pos_s);
                            stop_reason = "stop_sequence";
                            matched_stop = seq;
                            break;
                        }
                    }
                }

                if (stop_reason.empty() && slot.req.on_delta) {
                    if (!slot.req.on_delta(piece, next_tok)) {
                        stop_reason = "cancelled";
                    }
                }

                if (stop_reason.empty() && slot.generated_ids.size() >= slot.req.max_tokens) {
                    stop_reason = "length";
                }
            }

            if (!stop_reason.empty()) {
                GenerationResult r;
                r.model_id = slot.req.model_id;
                r.text = slot.full_text;
                r.stop_reason = stop_reason;
                r.matched_stop_sequence = matched_stop;
                r.prompt_tokens = static_cast<uint32_t>(slot.prompt_ids.size());
                r.completion_tokens = static_cast<uint32_t>(slot.generated_ids.size());
                r.ttft_ms = slot.ttft_ms;
                r.total_ms = static_cast<double>(now_us() - slot.start_us) / 1000.0;
                finish_slot(slot, std::move(r));
            }
        }
    }
}

} // namespace si
