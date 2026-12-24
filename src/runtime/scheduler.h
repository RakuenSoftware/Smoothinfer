#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "arch/transformer.h"
#include "runtime/sampler.h"
#include "smoothinfer/status.h"

namespace si {

struct GenerationRequest {
    std::string model_id;  // Empty -> default chat model
    std::string prompt_text;
    std::vector<int32_t> prompt_tokens;  // If empty, tokenized from prompt_text
    uint32_t max_tokens = 128;
    SamplerConfig sampler{};
    std::vector<std::string> stop_sequences;
    // Streaming callback called for every emitted text piece; return false to cancel early.
    std::function<bool(const std::string& delta_text, int32_t token_id)> on_delta;
};

struct GenerationResult {
    std::string model_id;
    std::string text;
    std::string stop_reason = "stop";  // "stop" | "length" | "stop_sequence" | "cancelled"
    std::string matched_stop_sequence;
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    uint32_t cached_prefix_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
};

struct EmbeddingRequest {
    std::string model_id;  // Empty -> default embedding model (or fallback to first model)
    std::vector<std::string> inputs;
};

struct EmbeddingResult {
    std::string model_id;
    std::vector<std::vector<float>> embeddings;
    uint32_t prompt_tokens = 0;
};

struct FleetModelInfo {
    std::string id;
    std::string role;  // "chat" | "embeddings"
    std::string arch;
    uint32_t num_layers = 0;
    uint32_t hidden_size = 0;
    uint32_t vocab_size = 0;
    bool is_moe = false;
    bool has_speculative_draft = false;
    std::vector<std::string> devices;
    uint32_t cross_device_cuts = 0;
};

struct ModelTemplateInfo {
    std::string arch = "llama";
    std::string chat_template;
    std::string bos_token;
    std::string eos_token;
};

struct FleetMetricsSnapshot {
    uint64_t requests_total = 0;
    uint64_t requests_active = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t generated_tokens_total = 0;
    uint64_t prefix_cache_hits = 0;
    uint64_t prefix_cache_tokens_saved = 0;
    uint64_t cross_device_transfers = 0;
    uint64_t cross_device_bytes = 0;
    double ttft_ms_sum = 0.0;
    uint64_t ttft_ms_count = 0;
};

// Multi-model heterogeneous fleet scheduler with per-model worker queues & prefix caching.
class FleetScheduler {
public:
    FleetScheduler() = default;
    ~FleetScheduler();

    FleetScheduler(const FleetScheduler&) = delete;
    FleetScheduler& operator=(const FleetScheduler&) = delete;

    // Registers a loaded TransformerModel (and optional speculative draft model) into the fleet.
    Status add_model(std::string model_id, std::string role,
                     std::unique_ptr<TransformerModel> model,
                     std::unique_ptr<TransformerModel> draft_model = nullptr,
                     uint32_t draft_k = 4);

    void shutdown();

    std::vector<FleetModelInfo> list_models() const;
    ModelTemplateInfo model_template_info(const std::string& requested_id) const;
    bool has_models() const noexcept;

    StatusOr<GenerationResult> run_generation(GenerationRequest req);
    StatusOr<EmbeddingResult> run_embedding(EmbeddingRequest req);

    FleetMetricsSnapshot metrics() const;

private:
    struct PendingTask {
        bool is_embedding = false;
        GenerationRequest gen_req;
        std::promise<StatusOr<GenerationResult>> gen_promise;
        EmbeddingRequest emb_req;
        std::promise<StatusOr<EmbeddingResult>> emb_promise;
    };

    struct ModelSlot {
        std::string id;
        std::string role;
        std::unique_ptr<TransformerModel> model;
        std::unique_ptr<TransformerModel> draft_model;
        uint32_t draft_k = 4;

        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::unique_ptr<PendingTask>> queue;
        bool stop = false;
        std::thread worker;
    };

    ModelSlot* resolve_slot(const std::string& requested_id, const std::string& preferred_role) const;
    void worker_loop(ModelSlot* slot);
    StatusOr<GenerationResult> execute_generation(ModelSlot& slot, GenerationRequest& req);
    StatusOr<EmbeddingResult> execute_embedding(ModelSlot& slot, EmbeddingRequest& req);

    mutable std::mutex fleet_mu_;
    std::vector<std::unique_ptr<ModelSlot>> slots_;

    std::atomic<uint64_t> requests_total_{0};
    std::atomic<uint64_t> requests_active_{0};
    std::atomic<uint64_t> prompt_tokens_total_{0};
    std::atomic<uint64_t> generated_tokens_total_{0};
    std::atomic<uint64_t> prefix_cache_hits_{0};
    std::atomic<uint64_t> prefix_cache_tokens_saved_{0};
    mutable std::mutex ttft_mu_;
    double ttft_ms_sum_ = 0.0;
    uint64_t ttft_ms_count_ = 0;
};

} // namespace si
