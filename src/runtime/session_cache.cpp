#include "runtime/session_cache.h"

#include <algorithm>
#include <limits>

#include "core/log.h"

namespace si {

SessionCache::SessionCache(uint32_t max_slots)
    : max_slots_(std::max<uint32_t>(1u, max_slots)) {
    slots_.resize(max_slots_);
    for (uint32_t i = 0; i < max_slots_; ++i) {
        slots_[i].slot_id = i;
    }
}

uint32_t SessionCache::compute_lcp(std::span<const int32_t> a, std::span<const int32_t> b,
                                   std::size_t max_len) noexcept {
    const std::size_t n = std::min({a.size(), b.size(), max_len});
    uint32_t lcp = 0;
    while (lcp < n && a[lcp] == b[lcp]) {
        ++lcp;
    }
    return lcp;
}

uint32_t SessionCache::reusable_prefix_len(const Slot& s, std::span<const int32_t> prompt_tokens,
                                           bool has_recurrent, bool allow_full_match,
                                           bool& use_checkpoint) noexcept {
    use_checkpoint = false;
    if (!s.initialized || s.token_ids.empty() || prompt_tokens.empty()) return 0;

    const std::size_t limit = allow_full_match
                                  ? prompt_tokens.size()
                                  : (prompt_tokens.size() > 1 ? prompt_tokens.size() - 1 : 0);
    if (limit == 0) return 0;

    const uint32_t lcp = compute_lcp(s.token_ids, prompt_tokens, limit);
    if (!has_recurrent) {
        return lcp;
    }

    // Recurrent models (GDN/GDP/PLE) require exact match at either the slot's full length
    // or its saved checkpoint boundary!
    if (lcp == s.token_ids.size()) {
        return lcp;
    }
    if (s.checkpoint_len > 0 && lcp >= s.checkpoint_len && !s.checkpoint_recurrent.empty()) {
        use_checkpoint = true;
        return s.checkpoint_len;
    }
    return 0;
}

const PagedKVCache& SessionCache::slot_kv(const TransformerModel& model, uint32_t idx) const noexcept {
    return (static_cast<int32_t>(idx) == active_slot_) ? model.kv_cache() : slots_[idx].parked_kv;
}

PagedKVCache& SessionCache::slot_kv(TransformerModel& model, uint32_t idx) noexcept {
    return (static_cast<int32_t>(idx) == active_slot_) ? model.mutable_kv_cache() : slots_[idx].parked_kv;
}

Status SessionCache::switch_active_slot(TransformerModel& model, uint32_t target_slot) {
    if (target_slot >= slots_.size()) {
        return Status::invalid_argument("SessionCache target_slot out of range");
    }

    // First-ever activation: adopt the model's existing kv_cache_ into target_slot (0 extra VRAM!).
    if (active_slot_ < 0) {
        active_slot_ = static_cast<int32_t>(target_slot);
        slots_[target_slot].initialized = true;
        return Status::ok();
    }

    if (static_cast<uint32_t>(active_slot_) == target_slot) {
        // Same slot! Keep model's kv_cache_ untouched so CUDA Graph stays 100% captured & hot!
        return Status::ok();
    }

    const uint32_t prev = static_cast<uint32_t>(active_slot_);

    // 1. Save outgoing slot's token sequence and recurrent state.
    slots_[prev].token_ids = model.cached_prefix_tokens();
    if (model.has_recurrent_state()) {
        auto snap_or = model.snapshot_recurrent_state();
        if (!snap_or) return snap_or.status();
        slots_[prev].recurrent_state = std::move(*snap_or);
    }

    // 2. Ensure target slot has an allocated PagedKVCache before swapping in.
    if (!slots_[target_slot].initialized) {
        auto kv_or = model.allocate_kv_cache();
        if (!kv_or) return kv_or.status();
        slots_[target_slot].parked_kv = std::move(*kv_or);
        slots_[target_slot].initialized = true;
    }

    // 3. O(1) double swap: model gets target's KV; prev gets parked; target's parked_kv becomes empty.
    model.swap_kv_cache(slots_[target_slot].parked_kv);
    std::swap(slots_[prev].parked_kv, slots_[target_slot].parked_kv);
    active_slot_ = static_cast<int32_t>(target_slot);

    // 4. Restore incoming slot's token sequence and recurrent state.
    model.set_cached_prefix_tokens(slots_[target_slot].token_ids);
    if (model.has_recurrent_state()) {
        Status st = model.restore_recurrent_state(slots_[target_slot].recurrent_state);
        if (!st) return st;
    }
    return Status::ok();
}

StatusOr<uint32_t> SessionCache::acquire_victim_slot(TransformerModel& model, int32_t exclude_slot) {
    // 1. Prefer an uninitialized slot (lazy allocation).
    for (uint32_t i = 0; i < slots_.size(); ++i) {
        if (static_cast<int32_t>(i) == exclude_slot) continue;
        if (!slots_[i].initialized) return i;
    }

    // 2. Prefer an initialized but empty unpinned slot.
    for (uint32_t i = 0; i < slots_.size(); ++i) {
        if (static_cast<int32_t>(i) == exclude_slot) continue;
        if (!slots_[i].pinned && slots_[i].token_ids.empty()) return i;
    }

    // 3. Evict LRU unpinned slot.
    int32_t best = -1;
    uint64_t best_seq = std::numeric_limits<uint64_t>::max();
    for (uint32_t i = 0; i < slots_.size(); ++i) {
        if (static_cast<int32_t>(i) == exclude_slot) continue;
        if (slots_[i].pinned) continue;
        if (slots_[i].last_used_seq < best_seq) {
            best_seq = slots_[i].last_used_seq;
            best = static_cast<int32_t>(i);
        }
    }

    // 4. If every non-excluded slot is pinned, fall back to global LRU non-excluded slot.
    if (best < 0) {
        for (uint32_t i = 0; i < slots_.size(); ++i) {
            if (static_cast<int32_t>(i) == exclude_slot) continue;
            if (slots_[i].last_used_seq < best_seq) {
                best_seq = slots_[i].last_used_seq;
                best = static_cast<int32_t>(i);
            }
        }
    }

    if (best < 0) {
        best = (exclude_slot >= 0) ? exclude_slot : 0;
    }

    (void)model;
    return static_cast<uint32_t>(best);
}

Status SessionCache::fork_slot_prefix(TransformerModel& model, uint32_t src_idx, uint32_t dst_idx,
                                      uint32_t fork_len, bool use_checkpoint) {
    if (src_idx == dst_idx) return Status::ok();

    // Ensure dst_idx has an allocated KV cache (either active or parked).
    if (!slots_[dst_idx].initialized) {
        if (active_slot_ < 0) {
            active_slot_ = static_cast<int32_t>(dst_idx);
            slots_[dst_idx].initialized = true;
        } else {
            auto kv_or = model.allocate_kv_cache();
            if (!kv_or) return kv_or.status();
            slots_[dst_idx].parked_kv = std::move(*kv_or);
            slots_[dst_idx].initialized = true;
        }
    }

    // If src_idx is active, ensure its token_ids and recurrent_state are up to date before copying.
    if (static_cast<int32_t>(src_idx) == active_slot_) {
        slots_[src_idx].token_ids = model.cached_prefix_tokens();
        if (model.has_recurrent_state() && !use_checkpoint) {
            auto snap_or = model.snapshot_recurrent_state();
            if (!snap_or) return snap_or.status();
            slots_[src_idx].recurrent_state = std::move(*snap_or);
        }
    }

    const PagedKVCache& src_kv = slot_kv(model, src_idx);
    PagedKVCache& dst_kv = slot_kv(model, dst_idx);
    Status st = dst_kv.copy_from(src_kv, fork_len);
    if (!st) return st;

    slots_[dst_idx].token_ids.assign(slots_[src_idx].token_ids.begin(),
                                     slots_[src_idx].token_ids.begin() + fork_len);
    if (model.has_recurrent_state()) {
        if (use_checkpoint) {
            slots_[dst_idx].recurrent_state = slots_[src_idx].checkpoint_recurrent;
        } else {
            slots_[dst_idx].recurrent_state = slots_[src_idx].recurrent_state;
        }
        // Preserve the forked prefix as a reusable checkpoint in the child slot as well!
        slots_[dst_idx].checkpoint_len = fork_len;
        slots_[dst_idx].checkpoint_recurrent = slots_[dst_idx].recurrent_state;
    } else {
        slots_[dst_idx].checkpoint_len = fork_len;
        slots_[dst_idx].checkpoint_recurrent = {};
    }

    // If dst_idx was already active, sync model's metadata & recurrent state immediately.
    if (static_cast<int32_t>(dst_idx) == active_slot_) {
        model.set_cached_prefix_tokens(slots_[dst_idx].token_ids);
        if (model.has_recurrent_state()) {
            st = model.restore_recurrent_state(slots_[dst_idx].recurrent_state);
            if (!st) return st;
        }
    }
    return Status::ok();
}

StatusOr<PrefillSessionResult> SessionCache::prefill_session(
    TransformerModel& model,
    const std::string& session_id,
    std::span<const int32_t> prompt_tokens,
    uint32_t checkpoint_prefix_len) {
    if (prompt_tokens.empty()) {
        return Status::invalid_argument("SessionCache::prefill_session requires >= 1 token");
    }

    // Keep currently active slot's metadata synchronized before searching.
    if (active_slot_ >= 0) {
        slots_[static_cast<std::size_t>(active_slot_)].token_ids = model.cached_prefix_tokens();
    }

    const bool has_rec = model.has_recurrent_state();
    int32_t owned_slot = -1;
    if (!session_id.empty()) {
        for (uint32_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].initialized && slots_[i].session_id == session_id) {
                owned_slot = static_cast<int32_t>(i);
                break;
            }
        }
    }

    // Search all slots for the longest reusable prefix match.
    int32_t best_prefix_slot = -1;
    uint32_t best_prefix_len = 0;
    bool best_prefix_uses_ckpt = false;
    for (uint32_t i = 0; i < slots_.size(); ++i) {
        bool ckpt = false;
        const uint32_t len = reusable_prefix_len(slots_[i], prompt_tokens, has_rec, false, ckpt);
        if (len > best_prefix_len) {
            best_prefix_len = len;
            best_prefix_slot = static_cast<int32_t>(i);
            best_prefix_uses_ckpt = ckpt;
        }
    }

    uint32_t target_slot = 0;
    uint32_t reused = 0;
    bool forked = false;
    bool restore_ckpt = false;

    if (owned_slot >= 0) {
        target_slot = static_cast<uint32_t>(owned_slot);
        bool own_ckpt = false;
        const uint32_t own_len = reusable_prefix_len(slots_[target_slot], prompt_tokens,
                                                     has_rec, false, own_ckpt);
        if (own_len >= best_prefix_len) {
            reused = own_len;
            restore_ckpt = own_ckpt;
            if (reused > 0) ++exact_session_hits_;
        } else if (best_prefix_slot >= 0 && best_prefix_slot != owned_slot && best_prefix_len > 0) {
            // Another slot (e.g. a warmed pinned system prompt) has a strictly longer prefix!
            Status st = fork_slot_prefix(model, static_cast<uint32_t>(best_prefix_slot),
                                         target_slot, best_prefix_len, best_prefix_uses_ckpt);
            if (!st) return st;
            reused = best_prefix_len;
            forked = true;
            ++prefix_fork_hits_;
        }
    } else if (session_id.empty()) {
        // Anonymous request: reuse best matching non-pinned slot in place, or fork from a pinned slot.
        if (best_prefix_slot >= 0 && !slots_[static_cast<std::size_t>(best_prefix_slot)].pinned &&
            slots_[static_cast<std::size_t>(best_prefix_slot)].session_id.empty()) {
            target_slot = static_cast<uint32_t>(best_prefix_slot);
            reused = best_prefix_len;
            restore_ckpt = best_prefix_uses_ckpt;
        } else if (best_prefix_slot >= 0 && best_prefix_len > 0 && slots_.size() > 1) {
            auto vic_or = acquire_victim_slot(model, best_prefix_slot);
            if (!vic_or) return vic_or.status();
            target_slot = *vic_or;
            if (target_slot != static_cast<uint32_t>(best_prefix_slot)) {
                Status st = fork_slot_prefix(model, static_cast<uint32_t>(best_prefix_slot),
                                             target_slot, best_prefix_len, best_prefix_uses_ckpt);
                if (!st) return st;
                forked = true;
                ++prefix_fork_hits_;
            } else {
                restore_ckpt = best_prefix_uses_ckpt;
            }
            reused = best_prefix_len;
            slots_[target_slot].session_id.clear();
            slots_[target_slot].pinned = false;
        } else {
            auto vic_or = acquire_victim_slot(model, -1);
            if (!vic_or) return vic_or.status();
            target_slot = *vic_or;
            bool ckpt = false;
            reused = reusable_prefix_len(slots_[target_slot], prompt_tokens, has_rec, false, ckpt);
            restore_ckpt = ckpt;
            slots_[target_slot].session_id.clear();
            slots_[target_slot].pinned = false;
        }
    } else {
        // New named session (e.g. a newly spawned Aimee subagent!).
        auto vic_or = acquire_victim_slot(model, best_prefix_slot);
        if (!vic_or) return vic_or.status();
        target_slot = *vic_or;
        if (best_prefix_slot >= 0 && best_prefix_len > 0) {
            if (static_cast<uint32_t>(best_prefix_slot) != target_slot) {
                Status st = fork_slot_prefix(model, static_cast<uint32_t>(best_prefix_slot),
                                             target_slot, best_prefix_len, best_prefix_uses_ckpt);
                if (!st) return st;
                forked = true;
                ++prefix_fork_hits_;
            } else {
                restore_ckpt = best_prefix_uses_ckpt;
            }
            reused = best_prefix_len;
        }
        slots_[target_slot].session_id = session_id;
        slots_[target_slot].pinned = false;
    }

    // Bind target_slot as active in the model.
    Status st = switch_active_slot(model, target_slot);
    if (!st) return st;

    auto& slot = slots_[target_slot];
    slot.last_used_seq = ++lru_clock_;
    if (reused > 0) {
        ++slot.hits;
        ++total_hits_;
        tokens_saved_ += reused;
    }

    // Prepare KV length and recurrent state at position `reused`.
    if (reused == 0) {
        model.mutable_kv_cache().truncate(0);
        if (has_rec) model.reset_recurrent_state();
        slot.token_ids.clear();
        slot.checkpoint_len = 0;
        slot.checkpoint_recurrent = {};
    } else {
        model.mutable_kv_cache().truncate(reused);
        if (has_rec && restore_ckpt) {
            st = model.restore_recurrent_state(slot.checkpoint_recurrent);
            if (!st) return st;
        }
        if (slot.token_ids.size() > reused) {
            slot.token_ids.resize(reused);
        }
    }

    // Run prefill on uncached suffix, optionally splitting at `checkpoint_prefix_len`
    // to snapshot recurrent state at the shared system+tools boundary!
    bool saved_ckpt = false;
    StatusOr<std::vector<float>> logits_or = Status::ok();

    const bool want_split_ckpt =
        (checkpoint_prefix_len > reused && checkpoint_prefix_len < prompt_tokens.size());
    if (want_split_ckpt) {
        auto part1 = prompt_tokens.subspan(reused, checkpoint_prefix_len - reused);
        auto l1 = model.forward(part1, reused);
        if (!l1) return l1.status();
        slot.checkpoint_len = checkpoint_prefix_len;
        if (has_rec) {
            auto snap_or = model.snapshot_recurrent_state();
            if (!snap_or) return snap_or.status();
            slot.checkpoint_recurrent = std::move(*snap_or);
        }
        saved_ckpt = true;

        auto part2 = prompt_tokens.subspan(checkpoint_prefix_len);
        logits_or = model.forward(part2, checkpoint_prefix_len);
    } else {
        auto suffix = prompt_tokens.subspan(reused);
        logits_or = model.forward(suffix, reused);
    }
    if (!logits_or) return logits_or.status();

    slot.token_ids.assign(prompt_tokens.begin(), prompt_tokens.end());
    model.set_cached_prefix_tokens(slot.token_ids);

    PrefillSessionResult out;
    out.logits = std::move(*logits_or);
    out.slot_id = target_slot;
    out.reused_tokens = reused;
    out.forked_prefix = forked;
    out.checkpoint_saved = saved_ckpt;
    return out;
}

static std::string describe_bank_format(const TransformerModel& model) {
    const auto& cfg = model.config();
    const bool has_gdn = model.has_recurrent_state();
    if (cfg.ple_embed_dim > 0 && has_gdn) return "kv+gdn+ple";
    if (has_gdn) return "kv+gdn";
    return "kv";
}

StatusOr<SessionSlotInfo> SessionCache::warmup_prefix(
    TransformerModel& model,
    const std::string& bank_id,
    std::span<const int32_t> prefix_tokens,
    bool pin,
    const std::string& revision,
    bool pin_qsa,
    uint8_t bank_slot,
    const std::string& parent_bank_id) {
    if (prefix_tokens.empty()) {
        return Status::invalid_argument("warmup_prefix requires >= 1 token");
    }

    if (active_slot_ >= 0) {
        slots_[static_cast<std::size_t>(active_slot_)].token_ids = model.cached_prefix_tokens();
    }

    const bool has_rec = model.has_recurrent_state();

    // If chaining onto a parent bank (e.g. Slot 1 native tools -> parent Slot 0 persona),
    // locate the warm parent slot and build full_tokens = parent_tokens + delta_tokens.
    int32_t parent_idx = -1;
    uint32_t parent_tok_count = 0;
    std::vector<int32_t> full_tokens;
    if (!parent_bank_id.empty()) {
        for (uint32_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].initialized && slots_[i].session_id == parent_bank_id &&
                !slots_[i].token_ids.empty()) {
                parent_idx = static_cast<int32_t>(i);
                break;
            }
        }
        if (parent_idx < 0) {
            return Status::not_found("Parent native bank not found: " + parent_bank_id);
        }
        const auto& ptoks = slots_[static_cast<std::size_t>(parent_idx)].token_ids;
        parent_tok_count = static_cast<uint32_t>(ptoks.size());
        full_tokens.reserve(ptoks.size() + prefix_tokens.size());
        full_tokens.insert(full_tokens.end(), ptoks.begin(), ptoks.end());
        full_tokens.insert(full_tokens.end(), prefix_tokens.begin(), prefix_tokens.end());
    } else {
        full_tokens.assign(prefix_tokens.begin(), prefix_tokens.end());
    }

    int32_t target = -1;
    if (!bank_id.empty()) {
        for (uint32_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].initialized && slots_[i].session_id == bank_id) {
                target = static_cast<int32_t>(i);
                break;
            }
        }
    }
    if (target < 0) {
        auto vic_or = acquire_victim_slot(model, parent_idx);
        if (!vic_or) return vic_or.status();
        target = static_cast<int32_t>(*vic_or);
    }

    const uint32_t tid = static_cast<uint32_t>(target);
    bool use_ckpt = false;
    uint32_t reused = reusable_prefix_len(slots_[tid], full_tokens, has_rec, true, use_ckpt);

    // If parent_idx has a strictly longer reusable prefix (e.g. cold Slot 1 forking warm Slot 0!),
    // O(1) fork KV + GDN/GDP/PLE recurrent state from parent_idx into target!
    if (parent_idx >= 0 && parent_idx != target && parent_tok_count > reused) {
        Status fst = fork_slot_prefix(model, static_cast<uint32_t>(parent_idx), tid,
                                      parent_tok_count, /*use_checkpoint=*/false);
        if (!fst) return fst;
        ++prefix_fork_hits_;
        ++slots_[static_cast<std::size_t>(parent_idx)].hits;
        reused = parent_tok_count;
        use_ckpt = false;
    }

    Status st = switch_active_slot(model, tid);
    if (!st) return st;

    auto& slot = slots_[tid];
    if (reused < full_tokens.size()) {
        if (reused == 0) {
            model.mutable_kv_cache().truncate(0);
            if (has_rec) model.reset_recurrent_state();
        } else {
            model.mutable_kv_cache().truncate(reused);
            if (has_rec && use_ckpt) {
                st = model.restore_recurrent_state(slot.checkpoint_recurrent);
                if (!st) return st;
            }
        }
        auto suffix = std::span<const int32_t>(full_tokens).subspan(reused);
        auto l_or = model.forward(suffix, reused);
        if (!l_or) return l_or.status();
    }

    slot.session_id = bank_id;
    slot.parent_bank_id = parent_bank_id;
    slot.revision = revision;
    slot.bank_slot = bank_slot;
    slot.parent_tokens = parent_tok_count;
    slot.pinned = pin;
    slot.pin_qsa = pin_qsa;
    slot.last_used_seq = ++lru_clock_;
    slot.token_ids = std::move(full_tokens);
    slot.checkpoint_len = static_cast<uint32_t>(slot.token_ids.size());
    if (has_rec) {
        auto snap_or = model.snapshot_recurrent_state();
        if (!snap_or) return snap_or.status();
        slot.recurrent_state = *snap_or;
        slot.checkpoint_recurrent = std::move(*snap_or);
    }
    model.set_cached_prefix_tokens(slot.token_ids);

    SessionSlotInfo info;
    info.slot_id = tid;
    info.session_id = slot.session_id;
    info.parent_bank_id = slot.parent_bank_id;
    info.revision = slot.revision;
    info.format = describe_bank_format(model);
    info.bank_slot = slot.bank_slot;
    info.pinned = slot.pinned;
    info.pin_qsa = slot.pin_qsa;
    info.active = (static_cast<int32_t>(tid) == active_slot_);
    info.cached_tokens = static_cast<uint32_t>(slot.token_ids.size());
    info.parent_tokens = slot.parent_tokens;
    info.checkpoint_tokens = slot.checkpoint_len;
    info.max_seq_len = slot_kv(model, tid).max_seq_len();
    info.kv_bytes = slot_kv(model, tid).total_kv_bytes();
    info.recurrent_bytes = slot.recurrent_state.memory_bytes() + slot.checkpoint_recurrent.memory_bytes();
    info.hits = slot.hits;
    return info;
}

bool SessionCache::get_bank_tokens(const TransformerModel& model, const std::string& bank_id,
                                   std::vector<int32_t>& out_tokens) const {
    if (bank_id.empty()) return false;
    for (uint32_t i = 0; i < slots_.size(); ++i) {
        const auto& s = slots_[i];
        if (!s.initialized || s.session_id != bank_id) continue;
        if (static_cast<int32_t>(i) == active_slot_) {
            out_tokens = model.cached_prefix_tokens();
        } else {
            out_tokens = s.token_ids;
        }
        return !out_tokens.empty();
    }
    return false;
}

std::vector<SessionSlotInfo> SessionCache::list_banks(const TransformerModel& model) const {
    std::vector<SessionSlotInfo> out;
    const std::string fmt = describe_bank_format(model);
    for (uint32_t i = 0; i < slots_.size(); ++i) {
        const auto& s = slots_[i];
        if (!s.initialized || !s.pinned || s.session_id.empty()) continue;
        SessionSlotInfo info;
        info.slot_id = i;
        info.session_id = s.session_id;
        info.parent_bank_id = s.parent_bank_id;
        info.revision = s.revision;
        info.format = fmt;
        info.bank_slot = s.bank_slot;
        info.pinned = s.pinned;
        info.pin_qsa = s.pin_qsa;
        info.active = (static_cast<int32_t>(i) == active_slot_);
        info.cached_tokens = info.active
                                 ? static_cast<uint32_t>(model.cached_prefix_tokens().size())
                                 : static_cast<uint32_t>(s.token_ids.size());
        info.parent_tokens = s.parent_tokens;
        info.checkpoint_tokens = s.checkpoint_len;
        const PagedKVCache& kv = slot_kv(model, i);
        info.max_seq_len = kv.max_seq_len();
        info.kv_bytes = kv.total_kv_bytes();
        info.recurrent_bytes = s.recurrent_state.memory_bytes() + s.checkpoint_recurrent.memory_bytes();
        info.hits = s.hits;
        out.push_back(std::move(info));
    }
    return out;
}

Status SessionCache::prepare_for_untracked_generate(TransformerModel& model) {
    if (active_slot_ < 0) return Status::ok();
    const uint32_t cur = static_cast<uint32_t>(active_slot_);
    if (slots_[cur].pinned && slots_.size() > 1u) {
        auto vic_or = acquire_victim_slot(model, active_slot_);
        if (!vic_or) return vic_or.status();
        Status st = switch_active_slot(model, *vic_or);
        if (!st) return st;
        auto& dst = slots_[*vic_or];
        dst.session_id.clear();
        dst.token_ids.clear();
        dst.checkpoint_len = 0;
        dst.checkpoint_recurrent = {};
        dst.last_used_seq = ++lru_clock_;
        return Status::ok();
    }
    if (!slots_[cur].pinned) {
        slots_[cur].session_id.clear();
        slots_[cur].token_ids.clear();
        slots_[cur].checkpoint_len = 0;
        slots_[cur].checkpoint_recurrent = {};
    }
    return Status::ok();
}

void SessionCache::sync_after_decode(const TransformerModel& model, uint32_t slot_id) {
    if (slot_id >= slots_.size()) return;
    if (static_cast<int32_t>(slot_id) == active_slot_) {
        slots_[slot_id].token_ids = model.cached_prefix_tokens();
    }
}

Status SessionCache::pin_session(const std::string& session_id, bool pinned) {
    if (session_id.empty()) {
        return Status::invalid_argument("pin_session requires non-empty session_id");
    }
    for (auto& s : slots_) {
        if (s.initialized && s.session_id == session_id) {
            s.pinned = pinned;
            return Status::ok();
        }
    }
    return Status::not_found("Session not found: " + session_id);
}

bool SessionCache::evict_session(TransformerModel& model, const std::string& session_id) {
    if (session_id.empty()) return false;
    for (uint32_t i = 0; i < slots_.size(); ++i) {
        auto& s = slots_[i];
        if (!s.initialized || s.session_id != session_id) continue;
        s.session_id.clear();
        s.parent_bank_id.clear();
        s.revision.clear();
        s.bank_slot = 0;
        s.parent_tokens = 0;
        s.pinned = false;
        s.pin_qsa = false;
        s.token_ids.clear();
        s.recurrent_state = {};
        s.checkpoint_len = 0;
        s.checkpoint_recurrent = {};
        if (static_cast<int32_t>(i) == active_slot_) {
            model.reset_kv();
        } else {
            s.parked_kv.reset();
        }
        return true;
    }
    return false;
}

SessionCacheStats SessionCache::stats(const TransformerModel& model) const {
    SessionCacheStats st;
    st.max_slots = max_slots_;
    st.total_hits = total_hits_;
    st.exact_session_hits = exact_session_hits_;
    st.prefix_fork_hits = prefix_fork_hits_;
    st.tokens_saved = tokens_saved_;
    st.slots.reserve(slots_.size());

    for (uint32_t i = 0; i < slots_.size(); ++i) {
        const auto& s = slots_[i];
        if (!s.initialized) continue;
        ++st.allocated_slots;
        if (s.pinned) ++st.pinned_slots;

        SessionSlotInfo info;
        info.slot_id = i;
        info.session_id = s.session_id;
        info.parent_bank_id = s.parent_bank_id;
        info.revision = s.revision;
        info.format = describe_bank_format(model);
        info.bank_slot = s.bank_slot;
        info.pinned = s.pinned;
        info.pin_qsa = s.pin_qsa;
        info.active = (static_cast<int32_t>(i) == active_slot_);
        info.cached_tokens = info.active
                                 ? static_cast<uint32_t>(model.cached_prefix_tokens().size())
                                 : static_cast<uint32_t>(s.token_ids.size());
        info.parent_tokens = s.parent_tokens;
        info.checkpoint_tokens = s.checkpoint_len;
        const PagedKVCache& kv = slot_kv(model, i);
        info.max_seq_len = kv.max_seq_len();
        info.kv_bytes = kv.total_kv_bytes();
        info.recurrent_bytes = s.recurrent_state.memory_bytes() + s.checkpoint_recurrent.memory_bytes();
        info.hits = s.hits;
        st.slots.push_back(std::move(info));
    }
    return st;
}

} // namespace si
