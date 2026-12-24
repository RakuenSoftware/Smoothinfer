#include "runtime/scheduler.h"

#include <algorithm>

#include "core/log.h"
#include "core/timer.h"
#include "runtime/speculative.h"

namespace si {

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

    SI_LOG_INFO("FleetScheduler registered model '%s' (role=%s, devices=%zu)",
                raw->id.c_str(), raw->role.c_str(), raw->model->plan().active_devices.size());
    return Status::ok();
}

void FleetScheduler::shutdown() {
    std::vector<std::unique_ptr<ModelSlot>> to_stop;
    {
        std::lock_guard<std::mutex> lock(fleet_mu_);
        to_stop = std::move(slots_);
    }
    for (auto& slot : to_stop) {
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
        info.has_speculative_draft = (s->draft_model != nullptr);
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

    auto task = std::make_unique<PendingTask>();
    task->is_embedding = false;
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
    task->is_embedding = true;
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

        requests_total_.fetch_add(1, std::memory_order_relaxed);
        requests_active_.fetch_add(1, std::memory_order_relaxed);
        if (task->is_embedding) {
            task->emb_promise.set_value(execute_embedding(*slot, task->emb_req));
        } else {
            task->gen_promise.set_value(execute_generation(*slot, task->gen_req));
        }
        requests_active_.fetch_sub(1, std::memory_order_relaxed);
    }
}

StatusOr<GenerationResult> FleetScheduler::execute_generation(ModelSlot& slot,
                                                              GenerationRequest& req) {
    TransformerModel& model = *slot.model;
    const auto& cfg = model.config();

    std::vector<int32_t> prompt_ids = req.prompt_tokens;
    if (prompt_ids.empty()) {
        if (model.tokenizer().valid()) {
            prompt_ids = model.tokenizer().encode(req.prompt_text, true);
        }
        if (prompt_ids.empty()) {
            // Deterministic fallback token when synthetic test model has empty vocab.
            prompt_ids.push_back(std::clamp<int32_t>(cfg.bos_token_id, 0,
                                                     static_cast<int32_t>(cfg.vocab_size - 1)));
        }
    }

    Timer total_timer;
    const uint32_t max_toks = std::max<uint32_t>(1, req.max_tokens);

    // Heterogeneous speculative decoding path when slot has a draft model & greedy sampling.
    if (slot.draft_model && req.sampler.temperature <= 0.0f) {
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
            if (tok == cfg.eos_token_id) {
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
        return res;
    }

    uint32_t reused = 0;
    auto logits_or = model.forward_prefill_cached(prompt_ids, &reused);
    if (!logits_or) return logits_or.status();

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

    Sampler sampler(req.sampler);
    GenerationResult res;
    res.model_id = slot.id;
    res.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
    res.cached_prefix_tokens = reused;
    res.ttft_ms = ttft_ms;
    res.stop_reason = "length";

    uint32_t pos = static_cast<uint32_t>(prompt_ids.size());

    for (uint32_t step = 0; step < max_toks; ++step) {
        const int32_t next_tok = sampler.sample(*logits_or);
        if (next_tok == cfg.eos_token_id) {
            res.stop_reason = "stop";
            break;
        }

        const std::string piece = model.tokenizer().valid()
                                      ? model.tokenizer().decode_token(next_tok)
                                      : ("<" + std::to_string(next_tok) + ">");
        res.text += piece;
        ++res.completion_tokens;
        generated_tokens_total_.fetch_add(1, std::memory_order_relaxed);

        // Check stop sequences
        bool hit_stop = false;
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
        if (hit_stop) break;

        if (req.on_delta) {
            if (!req.on_delta(piece, next_tok)) {
                res.stop_reason = "cancelled";
                break;
            }
        }

        if (step + 1 >= max_toks) {
            res.stop_reason = "length";
            break;
        }

        logits_or = model.forward_decode_step(next_tok, pos);
        if (!logits_or) return logits_or.status();
        ++pos;
    }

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

    for (const auto& text : req.inputs) {
        std::vector<int32_t> ids;
        if (model.tokenizer().valid()) {
            ids = model.tokenizer().encode(text, true);
        }
        if (ids.empty()) {
            ids.push_back(std::clamp<int32_t>(cfg.bos_token_id, 0,
                                              static_cast<int32_t>(cfg.vocab_size - 1)));
        }
        res.prompt_tokens += static_cast<uint32_t>(ids.size());
        prompt_tokens_total_.fetch_add(ids.size(), std::memory_order_relaxed);

        auto emb_or = model.embed(ids);
        if (!emb_or) return emb_or.status();
        res.embeddings.push_back(std::move(*emb_or));
    }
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
