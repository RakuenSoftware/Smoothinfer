#include "runtime/scheduler.h"

#include <algorithm>

#include "core/log.h"
#include "core/timer.h"
#include "runtime/batch_scheduler.h"
#include "runtime/speculative.h"

namespace si {

FleetScheduler::ModelSlot::~ModelSlot() = default;

FleetScheduler::FleetScheduler(FleetSchedulerConfig cfg) : cfg_(cfg) {}

FleetScheduler::~FleetScheduler() { shutdown(); }

Status FleetScheduler::add_model(std::string model_id, std::string role,
                                 std::unique_ptr<TransformerModel> model,
                                 std::unique_ptr<TransformerModel> draft_model,
                                 uint32_t draft_k) {
    if (model_id.empty() || !model) {
        return Status::invalid_argument("FleetScheduler::add_model requires non-empty id and model");
    }

    auto slot = std::make_unique<ModelSlot>();
    slot->id = std::move(model_id);
    slot->role = role.empty() ? "chat" : std::move(role);
    slot->model = std::move(model);
    slot->draft_model = std::move(draft_model);
    slot->draft_k = std::max<uint32_t>(1u, draft_k);

    if (slot->model->tokenizer().valid()) {
        slot->vocab_index = std::make_shared<VocabIndex>(
            slot->model->tokenizer(), slot->model->config().vocab_size);
    }

    if (slot->role == "chat") {
        slot->session_cache = std::make_unique<SessionCache>(std::max<uint32_t>(1u, cfg_.max_kv_slots));
        slot->last_session_stats = slot->session_cache->stats(*slot->model);
        if (cfg_.max_batch_size > 1u && !slot->draft_model && !slot->model->has_mtp()) {
            ContinuousBatchConfig bcfg;
            bcfg.max_batch_size = cfg_.max_batch_size;
            bcfg.prefill_chunk_size = cfg_.prefill_chunk_size;
            slot->batch_scheduler = std::make_unique<ContinuousBatchScheduler>(*slot->model, bcfg);
            Status bst = slot->batch_scheduler->start();
            if (!bst) {
                SI_LOG_WARN("ContinuousBatchScheduler failed to start for '%s' (%s); falling back to SessionCache",
                            slot->id.c_str(), bst.to_string().c_str());
                slot->batch_scheduler.reset();
            }
        }
    }

    ModelSlot* raw = slot.get();
    {
        std::lock_guard<std::mutex> lock(fleet_mu_);
        for (const auto& existing : slots_) {
            if (existing->id == raw->id) {
                return Status::invalid_argument("Duplicate model id in fleet: " + raw->id);
            }
        }
        raw->worker = std::thread([this, raw] { worker_loop(raw); });
        slots_.push_back(std::move(slot));
    }

    SI_LOG_INFO("FleetScheduler registered model '%s' (role=%s, devices=%zu, kv_slots=%u, batch=%u)",
                raw->id.c_str(), raw->role.c_str(), raw->model->plan().active_devices.size(),
                raw->session_cache ? cfg_.max_kv_slots : 1u,
                raw->batch_scheduler ? cfg_.max_batch_size : 1u);
    return Status::ok();
}

void FleetScheduler::shutdown() {
    std::vector<std::unique_ptr<ModelSlot>> to_stop;
    {
        std::lock_guard<std::mutex> lock(fleet_mu_);
        to_stop = std::move(slots_);
    }
    for (auto& slot : to_stop) {
        if (slot->batch_scheduler) {
            slot->batch_scheduler->shutdown();
        }
        {
            std::lock_guard<std::mutex> lock(slot->mu);
            slot->stop = true;
        }
        slot->cv.notify_all();
        if (slot->worker.joinable()) slot->worker.join();
    }
}

bool FleetScheduler::has_models() const noexcept {
    std::lock_guard<std::mutex> lock(fleet_mu_);
    return !slots_.empty();
}

std::vector<FleetModelInfo> FleetScheduler::list_models() const {
    std::lock_guard<std::mutex> lock(fleet_mu_);
    std::vector<FleetModelInfo> out;
    out.reserve(slots_.size());
    for (const auto& s : slots_) {
        const auto& cfg = s->model->config();
        const auto& plan = s->model->plan();
        FleetModelInfo info;
        info.id = s->id;
        info.role = s->role;
        info.arch = cfg.arch;
        info.num_layers = cfg.num_layers;
        info.hidden_size = cfg.hidden_size;
        info.vocab_size = cfg.vocab_size;
        info.is_moe = cfg.is_moe();
        info.has_speculative_draft =
            (s->draft_model != nullptr || s->model->has_dflash2() || s->model->has_gemma4_assistant());
        info.has_recurrent_state = s->model->has_recurrent_state();
        info.has_vision = s->model->has_vision();
        info.has_audio = s->model->has_audio();
        info.max_seq_len = s->model->kv_cache().max_seq_len();
        info.max_kv_slots = s->session_cache ? cfg_.max_kv_slots : 1u;
        info.cross_device_cuts = plan.cross_device_cuts;
        for (const Device* d : plan.active_devices) {
            info.devices.push_back(d->info().id);
        }
        out.push_back(std::move(info));
    }
    return out;
}

ModelTemplateInfo FleetScheduler::model_template_info(const std::string& requested_id) const {
    ModelTemplateInfo info{};
    ModelSlot* slot = resolve_slot(requested_id, "chat");
    if (!slot || !slot->model) return info;
    const auto& cfg = slot->model->config();
    info.arch = cfg.arch;
    info.chat_template = slot->model->chat_template();
    if (slot->model->tokenizer().valid()) {
        info.bos_token = slot->model->tokenizer().decode_token(cfg.bos_token_id);
        info.eos_token = slot->model->tokenizer().decode_token(cfg.eos_token_id);
    }
    return info;
}

std::shared_ptr<const VocabIndex> FleetScheduler::model_vocab_index(const std::string& requested_id) const {
    ModelSlot* slot = resolve_slot(requested_id, "chat");
    return slot ? slot->vocab_index : nullptr;
}

StatusOr<std::pair<std::vector<int32_t>, uint32_t>> FleetScheduler::tokenize_for_model(
    const std::string& requested_id, const std::string& text) const {
    ModelSlot* slot = resolve_slot(requested_id, "chat");
    if (!slot || !slot->model) {
        return Status::not_found("No chat model loaded");
    }
    std::vector<int32_t> ids;
    if (slot->model->tokenizer().valid()) {
        ids = slot->model->tokenizer().encode(text, true);
    }
    return std::make_pair(std::move(ids), slot->model->kv_cache().max_seq_len());
}

FleetScheduler::ModelSlot* FleetScheduler::resolve_slot(
    const std::string& requested_id, const std::string& preferred_role) const {
    std::lock_guard<std::mutex> lock(fleet_mu_);
    if (slots_.empty()) return nullptr;
    if (!requested_id.empty()) {
        for (const auto& s : slots_) {
            if (s->id == requested_id) return s.get();
        }
    }
    for (const auto& s : slots_) {
        if (s->role == preferred_role) return s.get();
    }
    return slots_.front().get();
}

StatusOr<GenerationResult> FleetScheduler::run_generation(GenerationRequest req) {
    ModelSlot* slot = resolve_slot(req.model_id, "chat");
    if (!slot) {
        return Status::not_found("No model loaded in Smoothinfer fleet");
    }

    // Continuous batching fast path when enabled (--max-batch-size > 1) and no pinned session_id
    // requires persistent multi-turn SessionCache retention.
    if (slot->batch_scheduler && req.session_id.empty() && req.images.empty() && req.audios.empty() && req.videos.empty()) {
        requests_total_.fetch_add(1, std::memory_order_relaxed);
        requests_active_.fetch_add(1, std::memory_order_relaxed);
        req.model_id = slot->id;
        auto res_or = slot->batch_scheduler->run_generation(std::move(req));
        requests_active_.fetch_sub(1, std::memory_order_relaxed);
        if (res_or) {
            prompt_tokens_total_.fetch_add(res_or->prompt_tokens, std::memory_order_relaxed);
            generated_tokens_total_.fetch_add(res_or->completion_tokens, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(ttft_mu_);
            ttft_ms_sum_ += res_or->ttft_ms;
            ++ttft_ms_count_;
        }
        return res_or;
    }

    auto task = std::make_unique<PendingTask>();
    task->kind = TaskKind::Generation;
    task->gen_req = std::move(req);
    auto fut = task->gen_promise.get_future();

    {
        std::lock_guard<std::mutex> lock(slot->mu);
        if (slot->stop) return Status::internal("Model scheduler is shutting down");
        slot->queue.push_back(std::move(task));
    }
    slot->cv.notify_one();
    return fut.get();
}

StatusOr<EmbeddingResult> FleetScheduler::run_embedding(EmbeddingRequest req) {
    ModelSlot* slot = resolve_slot(req.model_id, "embeddings");
    if (!slot) {
        return Status::not_found("No model loaded in Smoothinfer fleet");
    }

    auto task = std::make_unique<PendingTask>();
    task->kind = TaskKind::Embedding;
    task->emb_req = std::move(req);
    auto fut = task->emb_promise.get_future();

    {
        std::lock_guard<std::mutex> lock(slot->mu);
        if (slot->stop) return Status::internal("Model scheduler is shutting down");
        slot->queue.push_back(std::move(task));
    }
    slot->cv.notify_one();
    return fut.get();
}

StatusOr<RerankResult> FleetScheduler::run_rerank(RerankRequest req) {
    ModelSlot* slot = resolve_slot(req.model_id, "rerank");
    if (!slot) {
        return Status::not_found("No model loaded in Smoothinfer fleet");
    }

    auto task = std::make_unique<PendingTask>();
    task->kind = TaskKind::Rerank;
    task->rerank_req = std::move(req);
    auto fut = task->rerank_promise.get_future();

    {
        std::lock_guard<std::mutex> lock(slot->mu);
        if (slot->stop) return Status::internal("Model scheduler is shutting down");
        slot->queue.push_back(std::move(task));
    }
    slot->cv.notify_one();
    return fut.get();
}

StatusOr<SessionSlotInfo> FleetScheduler::prepare_native_bank(const std::string& model_id,
                                                              const std::string& bank_id,
                                                              const std::string& revision,
                                                              const std::string& bank_text,
                                                              bool pin_qsa,
                                                              uint8_t bank_slot,
                                                              const std::string& parent_bank_id) {
    ModelSlot* slot = resolve_slot(model_id, "chat");
    if (!slot || !slot->session_cache) {
        return Status::not_found("No chat model loaded for /v1/native/banks");
    }

    auto task = std::make_unique<PendingTask>();
    task->kind = TaskKind::Warmup;
    task->session_id = bank_id;
    task->parent_bank_id = parent_bank_id;
    task->revision = revision;
    task->prefix_text = bank_text;
    task->bank_slot = bank_slot;
    task->pin_flag = true;
    task->pin_qsa = pin_qsa;
    auto fut = task->warmup_promise.get_future();

    {
        std::lock_guard<std::mutex> lock(slot->mu);
        if (slot->stop) return Status::internal("Model scheduler is shutting down");
        slot->queue.push_back(std::move(task));
    }
    slot->cv.notify_one();
    return fut.get();
}

StatusOr<bool> FleetScheduler::delete_native_bank(const std::string& model_id,
                                                  const std::string& bank_id) {
    ModelSlot* slot = resolve_slot(model_id, "chat");
    if (!slot || !slot->session_cache) {
        return Status::not_found("No chat model loaded");
    }

    auto task = std::make_unique<PendingTask>();
    task->kind = TaskKind::EvictSession;
    task->session_id = bank_id;
    auto fut = task->bool_promise.get_future();

    {
        std::lock_guard<std::mutex> lock(slot->mu);
        if (slot->stop) return Status::internal("Model scheduler is shutting down");
        slot->queue.push_back(std::move(task));
    }
    slot->cv.notify_one();
    return fut.get();
}

std::vector<std::pair<std::string, SessionSlotInfo>> FleetScheduler::list_native_banks(
    const std::string& model_id_filter) const {
    std::lock_guard<std::mutex> lock(fleet_mu_);
    std::vector<std::pair<std::string, SessionSlotInfo>> out;
    for (const auto& s : slots_) {
        if (!s->session_cache) continue;
        if (!model_id_filter.empty() && s->id != model_id_filter) continue;
        std::lock_guard<std::mutex> slock(s->mu);
        for (const auto& sl : s->last_session_stats.slots) {
            if (sl.pinned && !sl.session_id.empty()) {
                out.emplace_back(s->id, sl);
            }
        }
    }
    return out;
}

std::vector<ModelSessionStatus> FleetScheduler::session_status() const {
    std::lock_guard<std::mutex> lock(fleet_mu_);
    std::vector<ModelSessionStatus> out;
    for (const auto& s : slots_) {
        if (!s->session_cache) continue;
        std::lock_guard<std::mutex> slock(s->mu);
        ModelSessionStatus ms;
        ms.model_id = s->id;
        ms.arch = s->model->config().arch;
        ms.has_recurrent_state = s->model->has_recurrent_state();
        ms.cache = s->last_session_stats;
        out.push_back(std::move(ms));
    }
    return out;
}

void FleetScheduler::worker_loop(ModelSlot* slot) {
    while (true) {
        std::unique_ptr<PendingTask> task;
        {
            std::unique_lock<std::mutex> lock(slot->mu);
            slot->cv.wait(lock, [slot] { return slot->stop || !slot->queue.empty(); });
            if (slot->stop && slot->queue.empty()) return;
            task = std::move(slot->queue.front());
            slot->queue.pop_front();
        }

        auto publish_stats = [&] {
            if (slot->session_cache) {
                auto snap = slot->session_cache->stats(*slot->model);
                std::lock_guard<std::mutex> lock(slot->mu);
                slot->last_session_stats = std::move(snap);
            }
        };

        switch (task->kind) {
            case TaskKind::Generation:
                requests_total_.fetch_add(1, std::memory_order_relaxed);
                requests_active_.fetch_add(1, std::memory_order_relaxed);
                task->gen_promise.set_value(execute_generation(*slot, task->gen_req));
                publish_stats();
                requests_active_.fetch_sub(1, std::memory_order_relaxed);
                break;
            case TaskKind::Embedding:
                requests_total_.fetch_add(1, std::memory_order_relaxed);
                requests_active_.fetch_add(1, std::memory_order_relaxed);
                task->emb_promise.set_value(execute_embedding(*slot, task->emb_req));
                requests_active_.fetch_sub(1, std::memory_order_relaxed);
                break;
            case TaskKind::Rerank:
                requests_total_.fetch_add(1, std::memory_order_relaxed);
                requests_active_.fetch_add(1, std::memory_order_relaxed);
                task->rerank_promise.set_value(execute_rerank(*slot, task->rerank_req));
                requests_active_.fetch_sub(1, std::memory_order_relaxed);
                break;
            case TaskKind::Warmup:
                task->warmup_promise.set_value(
                    execute_warmup(*slot, task->session_id, task->revision,
                                   task->prefix_text, task->pin_flag, task->pin_qsa,
                                   task->bank_slot, task->parent_bank_id));
                publish_stats();
                break;
            case TaskKind::PinSession:
                task->status_promise.set_value(
                    slot->session_cache->pin_session(task->session_id, task->pin_flag));
                publish_stats();
                break;
            case TaskKind::EvictSession:
                task->bool_promise.set_value(
                    slot->session_cache->evict_session(*slot->model, task->session_id));
                publish_stats();
                break;
        }
    }
}

StatusOr<SessionSlotInfo> FleetScheduler::execute_warmup(ModelSlot& slot,
                                                         const std::string& bank_id,
                                                         const std::string& revision,
                                                         const std::string& prefix_text,
                                                         bool pin,
                                                         bool pin_qsa,
                                                         uint8_t bank_slot,
                                                         const std::string& parent_bank_id) {
    TransformerModel& model = *slot.model;
    const auto& cfg = model.config();
    std::vector<int32_t> ids;
    if (model.tokenizer().valid()) {
        // Only add BOS for root banks (no parent_bank_id); child banks continue seamlessly!
        ids = model.tokenizer().encode(prefix_text, parent_bank_id.empty());
    }
    if (ids.empty()) {
        ids.push_back(std::clamp<int32_t>(cfg.bos_token_id, 0,
                                          static_cast<int32_t>(cfg.vocab_size - 1)));
    }
    return slot.session_cache->warmup_prefix(model, bank_id, ids, pin, revision, pin_qsa,
                                             bank_slot, parent_bank_id);
}

StatusOr<GenerationResult> FleetScheduler::execute_generation(ModelSlot& slot,
                                                              GenerationRequest& req) {
    TransformerModel& model = *slot.model;
    const auto& cfg = model.config();

    std::vector<int32_t> bank_tokens;
    const bool has_bank = !req.native_bank_id.empty() && slot.session_cache &&
                          slot.session_cache->get_bank_tokens(model, req.native_bank_id, bank_tokens);

    std::vector<int32_t> prompt_ids = req.prompt_tokens;
    if (prompt_ids.empty()) {
        if (model.tokenizer().valid()) {
            // When prepending a warm native bank (which already includes BOS), tokenize messages without BOS.
            prompt_ids = model.tokenizer().encode(req.prompt_text, !has_bank);
        }
        if (prompt_ids.empty()) {
            // Deterministic fallback token when synthetic test model has empty vocab.
            prompt_ids.push_back(std::clamp<int32_t>(cfg.bos_token_id, 0,
                                                     static_cast<int32_t>(cfg.vocab_size - 1)));
        }
    }
    if (has_bank) {
        std::vector<int32_t> combined;
        combined.reserve(bank_tokens.size() + prompt_ids.size());
        combined.insert(combined.end(), bank_tokens.begin(), bank_tokens.end());
        combined.insert(combined.end(), prompt_ids.begin(), prompt_ids.end());
        prompt_ids = std::move(combined);
    }

    uint32_t ckpt_len = req.checkpoint_prefix_tokens;
    uint32_t slot2_toks = 0;

    // Out-of-prompt Slot 2 ephemeral memory channel:
    // prompt_ids currently holds [Slot 0 -> Slot 1 bank] + [conversation history + current user].
    // Save an EXACT KV + GDN/GDP/PLE checkpoint right here (`ckpt_len = prompt_ids.size()`),
    // then append Slot 2 memory + assistant generation header so Turn N+1 reuses 100% of
    // Slot 0 + Slot 1 + conversation history without ever mutating client messages!
    if (!req.slot2_memory_prompt.empty() && model.tokenizer().valid()) {
        ckpt_len = static_cast<uint32_t>(prompt_ids.size());
        const auto s2_ids = model.tokenizer().encode(req.slot2_memory_prompt, false);
        slot2_toks = static_cast<uint32_t>(s2_ids.size());
        prompt_ids.insert(prompt_ids.end(), s2_ids.begin(), s2_ids.end());
        if (!req.generation_suffix_prompt.empty()) {
            const auto gen_ids = model.tokenizer().encode(req.generation_suffix_prompt, false);
            prompt_ids.insert(prompt_ids.end(), gen_ids.begin(), gen_ids.end());
        }
    } else if (ckpt_len == 0 && !req.checkpoint_prefix_text.empty() && model.tokenizer().valid()) {
        const auto pfx_msg = model.tokenizer().encode(req.checkpoint_prefix_text, !has_bank);
        std::vector<int32_t> pfx;
        if (has_bank) {
            pfx.reserve(bank_tokens.size() + pfx_msg.size());
            pfx.insert(pfx.end(), bank_tokens.begin(), bank_tokens.end());
            pfx.insert(pfx.end(), pfx_msg.begin(), pfx_msg.end());
        } else {
            pfx = pfx_msg;
        }
        uint32_t match = 0;
        const std::size_t lim = std::min(pfx.size(), prompt_ids.size() > 1 ? prompt_ids.size() - 1 : 0);
        while (match < lim && pfx[match] == prompt_ids[match]) ++match;
        if (match > 0) ckpt_len = match;
    }

    Timer total_timer;
    const uint32_t max_toks = std::max<uint32_t>(1, req.max_tokens);

    // Native built-in MTP speculative decoding path (Qwen4-35B & NemoChonk-Nano-95B on TP=2)!
    // Supports both exact greedy (temperature == 0) and exact lossless speculative rejection sampling (temperature > 0).
    const bool has_multimodal = !req.images.empty() || !req.audios.empty() || !req.videos.empty();
    if (!has_multimodal && model.has_mtp() && !req.grammar && !req.sampler.has_penalties()) {
        if (slot.session_cache) {
            Status pst = slot.session_cache->prepare_for_untracked_generate(model);
            if (!pst) return pst;
        }
        GenerationResult res;
        res.model_id = slot.id;
        res.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
        res.stop_reason = "length";
        prompt_tokens_total_.fetch_add(prompt_ids.size(), std::memory_order_relaxed);

        bool first_tok = true;
        bool stopped = false;
        auto gen_or = model.generate(prompt_ids, max_toks, req.sampler, [&](int32_t tok) {
            if (stopped) return;
            if (first_tok) {
                res.ttft_ms = total_timer.elapsed_ms();
                std::lock_guard<std::mutex> lock(ttft_mu_);
                ttft_ms_sum_ += res.ttft_ms;
                ++ttft_ms_count_;
                first_tok = false;
            }
            if (cfg.is_eos_token(tok)) {
                res.stop_reason = "stop";
                stopped = true;
                return;
            }
            const std::string piece = model.tokenizer().valid()
                                          ? model.tokenizer().decode_token(tok)
                                          : ("<" + std::to_string(tok) + ">");
            res.text += piece;
            ++res.completion_tokens;
            generated_tokens_total_.fetch_add(1, std::memory_order_relaxed);
            for (const auto& stop : req.stop_sequences) {
                if (!stop.empty() && res.text.size() >= stop.size() &&
                    res.text.compare(res.text.size() - stop.size(), stop.size(), stop) == 0) {
                    res.text.resize(res.text.size() - stop.size());
                    res.stop_reason = "stop_sequence";
                    res.matched_stop_sequence = stop;
                    stopped = true;
                    return;
                }
            }
            if (req.on_delta && !req.on_delta(piece, tok)) {
                res.stop_reason = "cancelled";
                stopped = true;
            }
        });
        if (!gen_or) return gen_or.status();
        res.total_ms = total_timer.elapsed_ms();
        res.decode_ms = std::max(0.0, res.total_ms - res.ttft_ms);
        return res;
    }

    // Heterogeneous speculative decoding path when slot has a draft model, greedy sampling, and no grammar.
    if (!has_multimodal && slot.draft_model && req.sampler.temperature <= 0.0f && !req.grammar) {
        SpeculativeDecoder spec(model, *slot.draft_model, slot.draft_k);
        GenerationResult res;
        res.model_id = slot.id;
        res.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
        res.stop_reason = "length";
        prompt_tokens_total_.fetch_add(prompt_ids.size(), std::memory_order_relaxed);

        bool first_tok = true;
        bool stopped = false;
        auto gen_or = spec.generate(prompt_ids, max_toks, [&](int32_t tok) {
            if (stopped) return;
            if (first_tok) {
                res.ttft_ms = total_timer.elapsed_ms();
                std::lock_guard<std::mutex> lock(ttft_mu_);
                ttft_ms_sum_ += res.ttft_ms;
                ++ttft_ms_count_;
                first_tok = false;
            }
            if (cfg.is_eos_token(tok)) {
                res.stop_reason = "stop";
                stopped = true;
                return;
            }
            const std::string piece = model.tokenizer().valid()
                                          ? model.tokenizer().decode_token(tok)
                                          : ("<" + std::to_string(tok) + ">");
            res.text += piece;
            ++res.completion_tokens;
            generated_tokens_total_.fetch_add(1, std::memory_order_relaxed);
            for (const auto& stop : req.stop_sequences) {
                if (!stop.empty() && res.text.size() >= stop.size() &&
                    res.text.compare(res.text.size() - stop.size(), stop.size(), stop) == 0) {
                    res.text.resize(res.text.size() - stop.size());
                    res.stop_reason = "stop_sequence";
                    res.matched_stop_sequence = stop;
                    stopped = true;
                    return;
                }
            }
            if (req.on_delta && !req.on_delta(piece, tok)) {
                res.stop_reason = "cancelled";
                stopped = true;
            }
        });
        if (!gen_or) return gen_or.status();
        res.total_ms = total_timer.elapsed_ms();
        res.decode_ms = std::max(0.0, res.total_ms - res.ttft_ms);
        return res;
    }

    // Native single-request speculative fast path (DFlash2, Gemma 4 Unified Assistant,
    // Qwen4 blk.40 GPU-MTP + Hybrid Suffix, NemoChonk Lossless Suffix):
    // Activates whenever no external draft model, grammar, or multi-session pin is requested.
    const bool use_native_spec =
        !has_multimodal && !slot.draft_model && req.session_id.empty() && !req.grammar &&
        !req.sampler.has_penalties() && max_toks > 1u &&
        (model.has_dflash2() ||
         model.has_gemma4_assistant() ||
         (req.sampler.temperature <= 0.0f && cfg.final_logit_softcapping <= 0.0f &&
          ((model.has_native_mtp() && model.mtp_draft_k() > 0u) || model.has_gpu_expert_cache())));
    if (use_native_spec) {
        if (slot.session_cache) {
            Status pst = slot.session_cache->prepare_for_untracked_generate(model);
            if (!pst) return pst;
        }
        GenerationResult res;
        res.model_id = slot.id;
        res.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
        res.slot2_memory_tokens = slot2_toks;
        res.stop_reason = "length";
        std::atomic<bool> cancel_flag{false};
        bool first_tok = true;
        prompt_tokens_total_.fetch_add(prompt_ids.size(), std::memory_order_relaxed);
        model.set_generate_cancel(&cancel_flag);
        auto gen_or = model.generate(prompt_ids, max_toks, req.sampler, [&](int32_t tok) {
            if (cancel_flag.load(std::memory_order_relaxed)) return;
            if (first_tok) {
                res.ttft_ms = total_timer.elapsed_ms();
                std::lock_guard<std::mutex> lock(ttft_mu_);
                ttft_ms_sum_ += res.ttft_ms;
                ++ttft_ms_count_;
                first_tok = false;
            }
            if (cfg.is_eos_token(tok)) {
                res.stop_reason = "stop";
                cancel_flag.store(true, std::memory_order_relaxed);
                return;
            }
            const std::string piece = model.tokenizer().valid()
                                          ? model.tokenizer().decode_token(tok)
                                          : ("<" + std::to_string(tok) + ">");
            res.text += piece;
            ++res.completion_tokens;
            generated_tokens_total_.fetch_add(1, std::memory_order_relaxed);
            for (const auto& stop : req.stop_sequences) {
                if (!stop.empty() && res.text.size() >= stop.size() &&
                    res.text.compare(res.text.size() - stop.size(), stop.size(), stop) == 0) {
                    res.text.resize(res.text.size() - stop.size());
                    res.stop_reason = "stop_sequence";
                    res.matched_stop_sequence = stop;
                    cancel_flag.store(true, std::memory_order_relaxed);
                    return;
                }
            }
            if (req.on_delta && !req.on_delta(piece, tok)) {
                res.stop_reason = "cancelled";
                cancel_flag.store(true, std::memory_order_relaxed);
            }
        });
        model.set_generate_cancel(nullptr);
        if (!gen_or) return gen_or.status();
        res.total_ms = total_timer.elapsed_ms();
        res.decode_ms = std::max(0.0, res.total_ms - res.ttft_ms);
        return res;
    }

    uint32_t reused = 0;
    uint32_t active_slot_id = 0;
    bool forked_prefix = false;
    bool ckpt_saved = false;
    std::vector<float> cur_logits;

    if (has_multimodal) {
        if ((!req.images.empty() || !req.videos.empty()) && !model.has_vision()) {
            return Status::invalid_argument("Model '" + slot.id + "' has no vision encoder loaded");
        }
        if (!req.audios.empty() && !model.has_audio()) {
            return Status::invalid_argument("Model '" + slot.id + "' has no audio encoder loaded");
        }
        if (slot.session_cache) {
            Status pst = slot.session_cache->prepare_for_untracked_generate(model);
            if (!pst) return pst;
        }
        auto mm_or = model.prepare_multimodal_prompt(req.prompt_text, req.images, true, req.audios, req.videos);
        if (!mm_or) return mm_or.status();
        model.reset_kv();
        model.reset_recurrent_state();
        auto logits_or = model.forward_embeddings_with_tokens(mm_or->embeddings, mm_or->tokens, 0);
        if (!logits_or) return logits_or.status();
        cur_logits = std::move(*logits_or);
        prompt_ids = std::move(mm_or->tokens);
    } else if (slot.session_cache) {
        auto pref_or = slot.session_cache->prefill_session(model, req.session_id, prompt_ids, ckpt_len);
        if (!pref_or) return pref_or.status();
        cur_logits = std::move(pref_or->logits);
        active_slot_id = pref_or->slot_id;
        reused = pref_or->reused_tokens;
        forked_prefix = pref_or->forked_prefix;
        ckpt_saved = pref_or->checkpoint_saved;
    } else {
        auto logits_or = model.forward_prefill_cached(prompt_ids, &reused);
        if (!logits_or) return logits_or.status();
        cur_logits = std::move(*logits_or);
    }

    const double ttft_ms = total_timer.elapsed_ms();
    {
        std::lock_guard<std::mutex> lock(ttft_mu_);
        ttft_ms_sum_ += ttft_ms;
        ++ttft_ms_count_;
    }

    prompt_tokens_total_.fetch_add(prompt_ids.size(), std::memory_order_relaxed);
    if (reused > 0) {
        prefix_cache_hits_.fetch_add(1, std::memory_order_relaxed);
        prefix_cache_tokens_saved_.fetch_add(reused, std::memory_order_relaxed);
    }

    Timer decode_timer;
    Sampler sampler(req.sampler);
    GrammarConstraint* grammar = req.grammar.get();

    GenerationResult res;
    res.model_id = slot.id;
    res.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
    res.cached_prefix_tokens = reused;
    res.cache_creation_tokens = ckpt_saved ? (ckpt_len - std::min(ckpt_len, reused))
                                           : (static_cast<uint32_t>(prompt_ids.size()) - reused);
    res.slot2_memory_tokens = slot2_toks;
    res.session_slot = active_slot_id;
    res.forked_prefix = forked_prefix;
    res.ttft_ms = ttft_ms;
    res.stop_reason = "length";

    uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
    const bool use_penalties = req.sampler.has_penalties();
    std::vector<int32_t> penalty_hist;
    if (use_penalties) {
        penalty_hist.assign(prompt_ids.begin(), prompt_ids.end());
    }
    const bool can_greedy_fast =
        !grammar &&
        !use_penalties &&
        req.sampler.temperature <= 0.0f &&
        cfg.output_multiplier > 0.0f;
    bool has_fast_tok = false;
    int32_t fast_tok = -1;

    for (uint32_t step = 0; step < max_toks; ++step) {
        if (!has_fast_tok && use_penalties) {
            sampler.apply_penalties(cur_logits, penalty_hist);
        }
        const int32_t next_tok = has_fast_tok
                                     ? fast_tok
                                     : (grammar
                                            ? sampler.sample(cur_logits, grammar, cfg.eos_token_id, cfg.eos_token_ids)
                                            : sampler.sample(cur_logits));
        has_fast_tok = false;
        if (cfg.is_eos_token(next_tok)) {
            res.stop_reason = "stop";
            break;
        }
        if (use_penalties) {
            penalty_hist.push_back(next_tok);
        }

        const std::string piece = model.tokenizer().valid()
                                      ? model.tokenizer().decode_token(next_tok)
                                      : ("<" + std::to_string(next_tok) + ">");
        res.text += piece;
        ++res.completion_tokens;
        generated_tokens_total_.fetch_add(1, std::memory_order_relaxed);

        // Check stop sequences (skip when grammar is actively constraining inside JSON payload)
        bool hit_stop = false;
        if (!grammar || grammar->is_complete() || grammar->is_unconstrained()) {
            for (const auto& stop : req.stop_sequences) {
                if (!stop.empty() && res.text.size() >= stop.size() &&
                    res.text.compare(res.text.size() - stop.size(), stop.size(), stop) == 0) {
                    res.text.resize(res.text.size() - stop.size());
                    res.stop_reason = "stop_sequence";
                    res.matched_stop_sequence = stop;
                    hit_stop = true;
                    break;
                }
            }
        }
        if (hit_stop) break;

        if (req.on_delta) {
            if (!req.on_delta(piece, next_tok)) {
                res.stop_reason = "cancelled";
                break;
            }
        }

        // If a strict RawJson grammar has completed and next token would be EOS, stop immediately!
        if (step + 1 >= max_toks) {
            res.stop_reason = "length";
            break;
        }

        if (can_greedy_fast) {
            auto fast_or = model.forward_decode_greedy_fast(next_tok, pos);
            if (fast_or) {
                fast_tok = *fast_or;
                has_fast_tok = true;
                ++pos;
                continue;
            }
        }

        auto logits_or = model.forward_decode_step(next_tok, pos);
        if (!logits_or) return logits_or.status();
        cur_logits = std::move(*logits_or);
        ++pos;
    }

    if (slot.session_cache) {
        slot.session_cache->sync_after_decode(model, active_slot_id);
    }

    res.decode_ms = decode_timer.elapsed_ms();
    res.total_ms = total_timer.elapsed_ms();
    return res;
}

StatusOr<EmbeddingResult> FleetScheduler::execute_embedding(ModelSlot& slot,
                                                            EmbeddingRequest& req) {
    TransformerModel& model = *slot.model;
    const auto& cfg = model.config();

    EmbeddingResult res;
    res.model_id = slot.id;
    res.embeddings.reserve(req.inputs.size());

    const int32_t cls_tok = model.tokenizer().valid()
        ? (model.tokenizer().token_to_id("[CLS]") >= 0 ? model.tokenizer().token_to_id("[CLS]") : model.tokenizer().token_to_id("<s>"))
        : -1;
    const int32_t sep_tok = model.tokenizer().valid()
        ? (model.tokenizer().token_to_id("[SEP]") >= 0 ? model.tokenizer().token_to_id("[SEP]") : model.tokenizer().token_to_id("</s>"))
        : -1;

    TransformerModel::EmbedOptions eopts;
    eopts.pooling = req.pooling;
    eopts.dimensions = req.dimensions;
    eopts.normalize = req.normalize;
    eopts.task = req.task;

    std::vector<std::vector<int32_t>> token_seqs;
    token_seqs.reserve(req.inputs.size());
    for (const auto& raw_text : req.inputs) {
        std::string text = req.instruction.empty()
            ? raw_text
            : ("Instruct: " + req.instruction + "\nQuery: " + raw_text);
        std::vector<int32_t> ids;
        if (model.tokenizer().valid()) {
            if (cfg.use_bidirectional_attn) {
                auto body = model.tokenizer().encode(text, false);
                if (cls_tok >= 0 && (body.empty() || body.front() != cls_tok)) ids.push_back(cls_tok);
                ids.insert(ids.end(), body.begin(), body.end());
                if (sep_tok >= 0 && (ids.empty() || ids.back() != sep_tok)) ids.push_back(sep_tok);
            } else {
                ids = model.tokenizer().encode(text, !cfg.append_eos_for_embed);
            }
        }
        if (ids.empty()) {
            ids.push_back(std::clamp<int32_t>(cfg.bos_token_id, 0,
                                              static_cast<int32_t>(cfg.vocab_size - 1)));
        }
        token_seqs.push_back(std::move(ids));
    }

    auto embs_or = model.embed_batch_ex(token_seqs, eopts);
    if (!embs_or) return embs_or.status();
    for (auto& emb : *embs_or) {
        res.prompt_tokens += emb.num_tokens;
        prompt_tokens_total_.fetch_add(emb.num_tokens, std::memory_order_relaxed);
        res.embeddings.push_back(std::move(emb.embedding));
        if (!emb.token_embeddings.empty()) {
            res.token_embeddings.push_back(std::move(emb.token_embeddings));
        }
    }
    return res;
}

StatusOr<RerankResult> FleetScheduler::execute_rerank(ModelSlot& slot,
                                                      RerankRequest& req) {
    TransformerModel& model = *slot.model;
    TransformerModel::RerankOptions ropts;
    ropts.mode = req.mode;
    ropts.instruction = req.instruction;
    ropts.top_n = req.top_n;
    ropts.max_length = req.max_length;
    ropts.task = req.task;
    ropts.apply_sigmoid = !req.raw_scores;

    auto out_or = model.rerank(req.query, req.documents, ropts);
    if (!out_or) return out_or.status();

    prompt_tokens_total_.fetch_add(out_or->total_tokens, std::memory_order_relaxed);
    RerankResult res;
    res.model_id = slot.id;
    res.results = std::move(out_or->results);
    res.total_tokens = out_or->total_tokens;
    return res;
}

FleetMetricsSnapshot FleetScheduler::metrics() const {
    FleetMetricsSnapshot m{};
    m.requests_total = requests_total_.load(std::memory_order_relaxed);
    m.requests_active = requests_active_.load(std::memory_order_relaxed);
    m.prompt_tokens_total = prompt_tokens_total_.load(std::memory_order_relaxed);
    m.generated_tokens_total = generated_tokens_total_.load(std::memory_order_relaxed);
    m.prefix_cache_hits = prefix_cache_hits_.load(std::memory_order_relaxed);
    m.prefix_cache_tokens_saved = prefix_cache_tokens_saved_.load(std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(ttft_mu_);
        m.ttft_ms_sum = ttft_ms_sum_;
        m.ttft_ms_count = ttft_ms_count_;
    }
    {
        std::lock_guard<std::mutex> lock(fleet_mu_);
        for (const auto& s : slots_) {
            const auto& st = s->model->stats();
            m.cross_device_transfers += st.cross_device_transfers;
            m.cross_device_bytes += st.cross_device_bytes;
        }
    }
    return m;
}

} // namespace si
