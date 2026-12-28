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
#include "runtime/grammar.h"
#include "runtime/sampler.h"
#include "runtime/session_cache.h"
#include "smoothinfer/status.h"

namespace si {

class ContinuousBatchScheduler;

struct GenerationRequest {
    std::string model_id;       // Empty -> default chat model
    std::string session_id;     // Optional session ID for isolated KV slot
    std::string native_bank_id; // Active leading native bank ID (Slot 2 -> Slot 1 -> Slot 0)
    // Optional out-of-prompt Slot 2 ephemeral memory suffix (appended after conversation
    // messages and immediately before the assistant turn header, with an automatic
    // KV + GDN/GDP/PLE checkpoint right before Slot 2 so Turn N+1 never re-prefills!).
    std::string slot2_memory_prompt;
    std::string generation_suffix_prompt;
    std::string prompt_text;
    std::vector<int32_t> prompt_tokens;  // If empty, tokenized from prompt_text
    std::vector<RgbImage> images;                    // Optional decoded multimodal images (<image> markers)
    std::vector<AudioClip> audios;                   // Optional decoded multimodal audio clips (<audio> markers)
    std::vector<std::vector<RgbImage>> videos;       // Optional multi-frame video sequences (<video> markers)
    // Optional shared prefix text or token count to checkpoint KV + recurrent state.
    std::string checkpoint_prefix_text;
    uint32_t checkpoint_prefix_tokens = 0;
    uint32_t max_tokens = 128;
    SamplerConfig sampler{};
    std::vector<std::string> stop_sequences;
    std::shared_ptr<GrammarConstraint> grammar;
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
    uint32_t cache_creation_tokens = 0;
    uint32_t slot2_memory_tokens = 0;
    uint32_t session_slot = 0;
    bool forked_prefix = false;
    double ttft_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
};

struct EmbeddingRequest {
    std::string model_id;  // Empty -> default embedding model (or fallback to first model)
    std::vector<std::string> inputs;
    ModelConfig::PoolingType pooling = ModelConfig::PoolingType::Auto;
    uint32_t dimensions = 0;          // Optional Matryoshka (MRL) dimension truncation before L2 norm
    int8_t normalize = -1;            // -1 = model default, 0 = false, 1 = true
    std::string task;                 // Optional Jina-v3 task LoRA adapter name
    std::string instruction;          // Optional Qwen3-Embedding instruction prefix
    std::string encoding_format = "float"; // "float" | "base64"
};

struct EmbeddingResult {
    std::string model_id;
    std::vector<std::vector<float>> embeddings;
    std::vector<std::vector<std::vector<float>>> token_embeddings; // Populated when pooling == None
    uint32_t prompt_tokens = 0;
};

struct RerankRequest {
    std::string model_id;             // Empty -> default rerank model (or fallback to embeddings/first model)
    std::string query;
    std::vector<std::string> documents;
    std::string instruction;          // Optional instruction (Qwen3-Reranker / Jina-Reranker)
    std::string task;                 // Optional task hint for bi-encoder fallback
    uint32_t top_n = 0;               // 0 = return all documents
    uint32_t max_length = 0;          // Optional per-pair / per-block token cap (0 = model max_seq_len)
    bool raw_scores = false;          // Return raw pre-sigmoid log-odds in relevance_score
    bool return_documents = true;
    ModelConfig::RerankMode mode = ModelConfig::RerankMode::Auto;
};

struct RerankResult {
    std::string model_id;
    std::vector<TransformerModel::RerankItem> results;
    uint32_t total_tokens = 0;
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
    bool has_recurrent_state = false;
    bool has_vision = false;
    bool has_audio = false;
    uint32_t max_seq_len = 0;
    uint32_t max_kv_slots = 1;
    std::vector<std::string> devices;
    uint32_t cross_device_cuts = 0;
};

struct ModelTemplateInfo {
    std::string arch = "llama";
    std::string chat_template;
    std::string bos_token;
    std::string eos_token;
};

struct ModelSessionStatus {
    std::string model_id;
    std::string arch;
    bool has_recurrent_state = false;
    SessionCacheStats cache;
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

struct FleetSchedulerConfig {
    uint32_t max_kv_slots = 12;       // Holds up to 8 warm Aimee Native banks + active working slots
    uint32_t max_batch_size = 1;      // >1 enables ContinuousBatchScheduler chunked prefill+decode
    uint32_t prefill_chunk_size = 128;
};

// Multi-model heterogeneous fleet scheduler with per-model worker queues, multi-session
// radix/prefix KV + recurrent-state caching, and optional continuous batching.
class FleetScheduler {
public:
    explicit FleetScheduler(FleetSchedulerConfig cfg = {});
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
    std::shared_ptr<const VocabIndex> model_vocab_index(const std::string& requested_id) const;
    StatusOr<std::pair<std::vector<int32_t>, uint32_t>> tokenize_for_model(
        const std::string& requested_id, const std::string& text) const;
    bool has_models() const noexcept;

    StatusOr<GenerationResult> run_generation(GenerationRequest req);
    StatusOr<EmbeddingResult> run_embedding(EmbeddingRequest req);
    StatusOr<RerankResult> run_rerank(RerankRequest req);

    // Aimee Native named bank API (/v1/native/banks, /v1/native/banks/delete).
    // Supports true chained 3-slot banks: Slot 0 (persona) -> Slot 1 (native tools via parent_bank_id)
    // -> Slot 2 (memory bank or out-of-prompt ephemeral Slot 2).
    StatusOr<SessionSlotInfo> prepare_native_bank(const std::string& model_id,
                                                  const std::string& bank_id,
                                                  const std::string& revision,
                                                  const std::string& bank_text,
                                                  bool pin_qsa = false,
                                                  uint8_t bank_slot = 0,
                                                  const std::string& parent_bank_id = "");
    StatusOr<bool> delete_native_bank(const std::string& model_id, const std::string& bank_id);
    std::vector<std::pair<std::string, SessionSlotInfo>> list_native_banks(
        const std::string& model_id_filter = "") const;

    std::vector<ModelSessionStatus> session_status() const;

    FleetMetricsSnapshot metrics() const;

private:
    enum class TaskKind : uint8_t { Generation = 0, Embedding, Rerank, Warmup, PinSession, EvictSession };

    struct PendingTask {
        TaskKind kind = TaskKind::Generation;
        GenerationRequest gen_req;
        std::promise<StatusOr<GenerationResult>> gen_promise;
        EmbeddingRequest emb_req;
        std::promise<StatusOr<EmbeddingResult>> emb_promise;
        RerankRequest rerank_req;
        std::promise<StatusOr<RerankResult>> rerank_promise;

        // Native bank control fields
        std::string session_id;
        std::string parent_bank_id;
        std::string revision;
        std::string prefix_text;
        uint8_t bank_slot = 0;
        bool pin_flag = true;
        bool pin_qsa = false;
        std::promise<StatusOr<SessionSlotInfo>> warmup_promise;
        std::promise<Status> status_promise;
        std::promise<StatusOr<bool>> bool_promise;
    };

    struct ModelSlot {
        ModelSlot() = default;
        ~ModelSlot();

        std::string id;
        std::string role;
        std::unique_ptr<TransformerModel> model;
        std::unique_ptr<TransformerModel> draft_model;
        uint32_t draft_k = 4;
        std::shared_ptr<const VocabIndex> vocab_index;
        std::unique_ptr<SessionCache> session_cache;
        std::unique_ptr<ContinuousBatchScheduler> batch_scheduler;

        mutable std::mutex mu;
        std::condition_variable cv;
        std::deque<std::unique_ptr<PendingTask>> queue;
        SessionCacheStats last_session_stats;
        bool stop = false;
        std::thread worker;
    };

    ModelSlot* resolve_slot(const std::string& requested_id, const std::string& preferred_role) const;
    void worker_loop(ModelSlot* slot);
    StatusOr<GenerationResult> execute_generation(ModelSlot& slot, GenerationRequest& req);
    StatusOr<EmbeddingResult> execute_embedding(ModelSlot& slot, EmbeddingRequest& req);
    StatusOr<RerankResult> execute_rerank(ModelSlot& slot, RerankRequest& req);
    StatusOr<SessionSlotInfo> execute_warmup(ModelSlot& slot, const std::string& bank_id,
                                             const std::string& revision,
                                             const std::string& prefix_text,
                                             bool pin, bool pin_qsa,
                                             uint8_t bank_slot,
                                             const std::string& parent_bank_id);

    FleetSchedulerConfig cfg_{};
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
