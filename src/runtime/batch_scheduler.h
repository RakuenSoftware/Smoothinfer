#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "arch/transformer.h"
#include "runtime/kv_cache.h"
#include "runtime/scheduler.h"
#include "smoothinfer/status.h"

namespace si {

struct ContinuousBatchConfig {
    uint32_t max_batch_size = 4;       // Maximum concurrent in-flight request slots
    uint32_t prefill_chunk_size = 128; // Max prompt tokens processed per slot per iteration
    uint32_t max_seq_len = 0;          // Per-slot KV capacity (0 -> inherit model's kv_cache().max_seq_len())
};

struct ContinuousBatchStats {
    uint64_t total_submitted = 0;
    uint64_t total_completed = 0;
    uint64_t total_iterations = 0;
    uint64_t total_prefill_chunks = 0;
    uint64_t total_decode_steps = 0;
    uint32_t peak_active_slots = 0;
};

// Iteration-level continuous multi-request batching scheduler with chunked prefill and
// per-slot isolated PagedKVCache pools (adapted from Smooth-Radiance core/scheduler).
// Ensures long incoming prompts never starve streaming decode tokens of concurrent users.
class ContinuousBatchScheduler {
public:
    ContinuousBatchScheduler(TransformerModel& model, ContinuousBatchConfig cfg = {});
    ~ContinuousBatchScheduler();

    ContinuousBatchScheduler(const ContinuousBatchScheduler&) = delete;
    ContinuousBatchScheduler& operator=(const ContinuousBatchScheduler&) = delete;

    Status start();
    void shutdown();

    // Enqueues a generation request for interleaved chunked prefill + decode execution.
    std::future<StatusOr<GenerationResult>> submit(GenerationRequest req);

    // Synchronous convenience wrapper around submit().
    StatusOr<GenerationResult> run_generation(GenerationRequest req);

    ContinuousBatchStats stats() const;

private:
    struct ActiveSlot {
        bool occupied = false;
        bool kv_allocated = false;
        PagedKVCache kv_cache;
        RecurrentStateSnapshot recurrent_state;
        GenerationRequest req;
        std::promise<StatusOr<GenerationResult>> promise;

        std::vector<int32_t> prompt_ids;
        std::vector<int32_t> generated_ids;
        uint32_t prefill_pos = 0;
        int32_t pending_token = -1;
        bool in_decode = false;
        std::string full_text;
        uint64_t start_us = 0;
        double ttft_ms = 0.0;
        Sampler sampler;
    };

    struct PendingItem {
        GenerationRequest req;
        std::promise<StatusOr<GenerationResult>> promise;
    };

    void loop();
    void admit_pending_locked();
    void finish_slot(ActiveSlot& slot, StatusOr<GenerationResult> res);
    Status bind_slot_kv(int32_t slot_idx);

    TransformerModel& model_;
    ContinuousBatchConfig cfg_{};
    std::vector<ActiveSlot> slots_;
    int32_t bound_kv_slot_ = -1;         // Slot index currently bound to model_.kv_cache() (keeps CUDA Graph hot!)
    int32_t bound_recurrent_slot_ = -1;  // Slot index currently owning live on-device recurrent state

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<PendingItem> queue_;
    bool running_ = false;
    bool stop_ = false;
    std::thread worker_;

    ContinuousBatchStats stats_{};
};

} // namespace si
