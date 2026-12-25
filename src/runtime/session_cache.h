#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "arch/transformer.h"
#include "smoothinfer/status.h"

namespace si {

struct SessionSlotInfo {
    uint32_t slot_id = 0;
    std::string session_id;
    std::string parent_bank_id;
    std::string revision;
    std::string format;
    uint8_t bank_slot = 0;  // 0 = persona, 1 = native tools, 2 = memory
    bool pinned = false;
    bool pin_qsa = false;
    bool active = false;
    uint32_t cached_tokens = 0;
    uint32_t parent_tokens = 0;
    uint32_t checkpoint_tokens = 0;
    uint32_t max_seq_len = 0;
    uint64_t kv_bytes = 0;
    uint64_t recurrent_bytes = 0;
    uint64_t hits = 0;
};

struct SessionCacheStats {
    uint32_t max_slots = 1;
    uint32_t allocated_slots = 0;
    uint32_t pinned_slots = 0;
    uint64_t total_hits = 0;
    uint64_t exact_session_hits = 0;
    uint64_t prefix_fork_hits = 0;
    uint64_t tokens_saved = 0;
    std::vector<SessionSlotInfo> slots;
};

struct PrefillSessionResult {
    std::vector<float> logits;
    uint32_t slot_id = 0;
    uint32_t reused_tokens = 0;
    bool forked_prefix = false;
    bool checkpoint_saved = false;
};

// Multi-session Radix/Prefix KV + Recurrent-State (GDN/GDP/PLE) cache for agentic loops.
//
// Keeps up to `max_slots` isolated PagedKVCache + recurrent-state snapshots per model:
// - Zero-copy active slot: repeated turns on the same session never swap KV pointers,
//   keeping single-GPU CUDA Graph decode capture 100% hot!
// - Lazy allocation: extra KV slots are allocated on demand as concurrent sessions arrive.
// - Prefix forking: new subagents sharing a warmed/cached system+tools prompt fork the
//   prefix KV + checkpointed GDN/PLE recurrent state in O(1), skipping redundant prefill.
class SessionCache {
public:
    explicit SessionCache(uint32_t max_slots = 4);

    // Prefills `prompt_tokens` for `session_id` (may be empty for anonymous requests),
    // reusing or forking the best matching KV + recurrent-state slot.
    // If `checkpoint_prefix_len > 0` and `< prompt_tokens.size()`, saves a recurrent-state
    // checkpoint at `checkpoint_prefix_len` (e.g. Anthropic cache_control breakpoint).
    StatusOr<PrefillSessionResult> prefill_session(
        TransformerModel& model,
        const std::string& session_id,
        std::span<const int32_t> prompt_tokens,
        uint32_t checkpoint_prefix_len = 0);

    // Pre-warms a named native bank (Slot 0 persona, Slot 1 native tools, or Slot 2 memory)
    // into a pinned slot, saving its exact KV + GDN/GDP/PLE recurrent-state checkpoint.
    // When `parent_bank_id` is non-empty, O(1) forks the parent bank's KV + recurrent state
    // and prefills ONLY `prefix_tokens` (delta tokens) on top of the parent!
    StatusOr<SessionSlotInfo> warmup_prefix(
        TransformerModel& model,
        const std::string& bank_id,
        std::span<const int32_t> prefix_tokens,
        bool pin = true,
        const std::string& revision = "",
        bool pin_qsa = false,
        uint8_t bank_slot = 0,
        const std::string& parent_bank_id = "");

    // Looks up the exact tokenized prefix of a warm named bank (used by native_bank_id).
    bool get_bank_tokens(const TransformerModel& model, const std::string& bank_id,
                         std::vector<int32_t>& out_tokens) const;

    // Lists all warm pinned named banks (for GET /v1/native/banks).
    std::vector<SessionSlotInfo> list_banks(const TransformerModel& model) const;

    // Synchronizes the active slot's cached token sequence after autoregressive decode completes.
    void sync_after_decode(const TransformerModel& model, uint32_t slot_id);

    // Ensures a direct model.generate() call (e.g. native MTP) does not clobber a pinned bank.
    Status prepare_for_untracked_generate(TransformerModel& model);

    // Explicit Aimee session lifecycle control.
    Status pin_session(const std::string& session_id, bool pinned);
    bool evict_session(TransformerModel& model, const std::string& session_id);

    SessionCacheStats stats(const TransformerModel& model) const;

private:
    struct Slot {
        uint32_t slot_id = 0;
        std::string session_id;
        std::string parent_bank_id;
        std::string revision;
        uint8_t bank_slot = 0;
        uint32_t parent_tokens = 0;
        bool initialized = false;  // Has an owned or active PagedKVCache
        bool pinned = false;
        bool pin_qsa = false;
        uint64_t last_used_seq = 0;
        uint64_t hits = 0;

        // Parked when this slot is NOT active; empty when active (resident in model.kv_cache_).
        PagedKVCache parked_kv;
        std::vector<int32_t> token_ids;
        RecurrentStateSnapshot recurrent_state;

        // Optional exact prefix checkpoint (for recurrent-model forking at system+tools boundary).
        uint32_t checkpoint_len = 0;
        RecurrentStateSnapshot checkpoint_recurrent;
    };

    static uint32_t compute_lcp(std::span<const int32_t> a, std::span<const int32_t> b,
                                std::size_t max_len) noexcept;

    // Computes maximum reusable prefix length from slot `s` for `prompt_tokens`.
    // Sets `use_checkpoint` true if recurrent state should be restored from `s.checkpoint_recurrent`.
    static uint32_t reusable_prefix_len(const Slot& s, std::span<const int32_t> prompt_tokens,
                                        bool has_recurrent, bool allow_full_match,
                                        bool& use_checkpoint) noexcept;

    // Switches `model`'s active KV + recurrent state from `active_slot_` to `target_slot`.
    Status switch_active_slot(TransformerModel& model, uint32_t target_slot);

    // Allocates an unused slot or evicts the least-recently-used unpinned slot.
    StatusOr<uint32_t> acquire_victim_slot(TransformerModel& model, int32_t exclude_slot = -1);

    // Copies prefix KV [0..fork_len) and matching recurrent state from `src_idx` into `dst_idx`.
    Status fork_slot_prefix(TransformerModel& model, uint32_t src_idx, uint32_t dst_idx,
                            uint32_t fork_len, bool use_checkpoint);

    const PagedKVCache& slot_kv(const TransformerModel& model, uint32_t idx) const noexcept;
    PagedKVCache& slot_kv(TransformerModel& model, uint32_t idx) noexcept;

    uint32_t max_slots_ = 4;
    int32_t active_slot_ = -1;
    uint64_t lru_clock_ = 1;
    std::vector<Slot> slots_;

    uint64_t total_hits_ = 0;
    uint64_t exact_session_hits_ = 0;
    uint64_t prefix_fork_hits_ = 0;
    uint64_t tokens_saved_ = 0;
};

} // namespace si
