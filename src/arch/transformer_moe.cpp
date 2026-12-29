#include "arch/transformer.h"
#include "arch/arch_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "core/log.h"
#include "core/thread_pool.h"
#include "core/timer.h"
#include "smoothinfer/quant.h"
#include "smoothinfer/simd_math.h"

namespace si {

namespace {

// Asynchronous non-blocking NVMe readahead hint (read-only mmap_lock, 0 TLB shootdowns!)
// so Tier 3 NVMe reads overlap with GPU execution and CPU Stage 1 compute.
void advise_willneed_pages(const void* ptr, std::size_t nbytes) noexcept {
#if defined(__linux__) && defined(MADV_WILLNEED)
    if (!ptr || nbytes == 0u) return;
    static const std::size_t pg = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr) & ~(pg - 1u);
    const uintptr_t end = (reinterpret_cast<uintptr_t>(ptr) + nbytes + pg - 1u) & ~(pg - 1u);
    if (end > start) {
        (void)::madvise(reinterpret_cast<void*>(start), end - start, MADV_WILLNEED);
    }
#else
    (void)ptr; (void)nbytes;
#endif
}

struct MoeSpinGuard {
    ThreadPool& p;
    bool on;
    MoeSpinGuard(ThreadPool& tp, bool enable) : p(tp), on(enable) { if (on) p.set_active_spin(true); }
    ~MoeSpinGuard() { if (on) p.set_active_spin(false); }
};

} // namespace

bool TransformerModel::RamExpertCache::ensure_slab(uint32_t slot) {
    const std::size_t slab = slot / kSlotsPerSlab;
    if (slab >= up_slabs.size()) {
        if (is_gated) gate_slabs.resize(slab + 1u);
        up_slabs.resize(slab + 1u);
        dn_slabs.resize(slab + 1u);
    }
    if (!up_slabs[slab]) {
        const uint32_t rem = capacity - static_cast<uint32_t>(slab * kSlotsPerSlab);
        const uint32_t n = std::min<uint32_t>(kSlotsPerSlab, rem);
        const std::size_t ub = static_cast<std::size_t>(n) * up_exp_bytes;
        const std::size_t db = static_cast<std::size_t>(n) * dn_exp_bytes;
        // Allocate uninitialized 4 KiB slabs (no MADV_HUGEPAGE to avoid Linux 2 MiB direct compaction stalls!).
        if (is_gated) {
            gate_slabs[slab] = std::make_unique_for_overwrite<uint8_t[]>(static_cast<std::size_t>(n) * gate_exp_bytes);
        }
        up_slabs[slab] = std::make_unique_for_overwrite<uint8_t[]>(ub);
        dn_slabs[slab] = std::make_unique_for_overwrite<uint8_t[]>(db);
    }
    return true;
}

int32_t TransformerModel::alloc_ram_slot_locked(uint32_t protected_layer) {
    auto& rc = ram_exp_cache_;
    if (!rc.active()) return -1;
    if (rc.used < rc.capacity) {
        const uint32_t s = rc.used++;
        rc.ensure_slab(s);
        return static_cast<int32_t>(s);
    }
    // Independent read-only Clock eviction in Tier 2 RAM (weights remain immutable on NVMe!).
    const uint32_t max_probes = std::min<uint32_t>(rc.capacity, 128u);
    for (uint32_t p = 0; p < max_probes; ++p) {
        const uint32_t cand = rc.clock_hand;
        rc.clock_hand = (rc.clock_hand + 1u == rc.capacity) ? 0u : (rc.clock_hand + 1u);
        auto& m = rc.slots[cand];
        if (!m.valid) {
            rc.ensure_slab(cand);
            return static_cast<int32_t>(cand);
        }
        if (m.layer == protected_layer) continue;
        if (m.clock_ref == 0u) {
            rc.slot_map[static_cast<std::size_t>(m.layer) * rc.num_experts + m.eid] = -1;
            m.valid = false;
            ++rc.total_evictions;
            return static_cast<int32_t>(cand);
        }
        --m.clock_ref;
    }
    return -1;
}

void TransformerModel::enqueue_ram_expert(uint32_t layer_idx, uint32_t eid,
                                          const uint8_t* src_gate,
                                          const uint8_t* src_up,
                                          const uint8_t* src_dn) {
    auto& rc = ram_exp_cache_;
    if (!rc.active()) return;
    {
        std::lock_guard<std::mutex> qlock(rc.q_mu);
        if (rc.stop_worker || rc.copy_queue.size() >= 64u) return;
        rc.copy_queue.push_back({layer_idx, eid, src_gate, src_up, src_dn});
    }
    rc.q_cv.notify_one();
}

void TransformerModel::ram_cache_worker_loop() {
    auto& rc = ram_exp_cache_;
    while (true) {
        RamExpertCache::PendingCopy item{};
        {
            std::unique_lock<std::mutex> qlock(rc.q_mu);
            rc.q_cv.wait(qlock, [&] { return rc.stop_worker || !rc.copy_queue.empty(); });
            if (rc.stop_worker) return;
            item = rc.copy_queue.front();
            rc.copy_queue.pop_front();
        }
        const std::size_t key = static_cast<std::size_t>(item.layer) * rc.num_experts + item.eid;

        // Reserve & unmap destination slot briefly under unique_lock, then run memcpy completely unlocked!
        int32_t rslot = -1;
        uint8_t* dst_gate = nullptr;
        uint8_t* dst_up = nullptr;
        uint8_t* dst_dn = nullptr;
        {
            std::unique_lock<std::shared_mutex> wlock(rc.mu);
            if (rc.slot_map[key] >= 0) continue;
            rslot = alloc_ram_slot_locked(item.layer);
            if (rslot < 0) continue;
            const uint32_t us = static_cast<uint32_t>(rslot);
            dst_gate = rc.gate_ptr(us);
            dst_up = rc.up_ptr(us);
            dst_dn = rc.dn_ptr(us);
        }

        if (rc.is_gated && dst_gate && item.src_gate) {
            std::memcpy(dst_gate, item.src_gate, rc.gate_exp_bytes);
        }
        std::memcpy(dst_up, item.src_up, rc.up_exp_bytes);
        std::memcpy(dst_dn, item.src_dn, rc.dn_exp_bytes);

        {
            std::unique_lock<std::shared_mutex> wlock(rc.mu);
            const uint32_t us = static_cast<uint32_t>(rslot);
            rc.slots[us] = {item.layer, item.eid, 2u, true};
            rc.slot_map[key] = rslot;
        }
    }
}

void TransformerModel::enqueue_gpu_expert(uint32_t layer_idx, uint32_t eid,
                                          const uint8_t* src_gate,
                                          const uint8_t* src_up,
                                          const uint8_t* src_dn) {
    static const bool disable_promo = []() {
        const char* v = std::getenv("SI_DISABLE_VRAM_PROMO");
        return v && v[0] == '1';
    }();
    if (disable_promo) return;
    auto& gc = gpu_exp_cache_;
    if (!gc.active() || !src_up || !src_dn) return;
    {
        std::lock_guard<std::mutex> lk(gc.q_mu);
        if (gc.promo_queue.size() >= 2048u) return;
        for (const auto& item : gc.promo_queue) {
            if (item.layer == layer_idx && item.eid == eid) return;
        }
        gc.promo_queue.push_back({layer_idx, eid, src_gate, src_up, src_dn});
    }
    gc.q_cv.notify_one();
}

void TransformerModel::gpu_promo_worker_loop() {
    auto& gc = gpu_exp_cache_;
    auto& rc = ram_exp_cache_;
    while (true) {
        GpuExpertCache::PendingPromo item{};
        {
            std::unique_lock<std::mutex> qlock(gc.q_mu);
            gc.q_cv.wait(qlock, [&] { return gc.stop_worker || !gc.promo_queue.empty(); });
            if (gc.stop_worker) return;
            // Heat-prioritized dequeue: always promote the hottest queued expert first!
            auto best_it = gc.promo_queue.begin();
            uint32_t best_heat = gc.hit_counts[static_cast<std::size_t>(best_it->layer) * gc.num_experts + best_it->eid];
            for (auto it = std::next(best_it); it != gc.promo_queue.end(); ++it) {
                const uint32_t h = gc.hit_counts[static_cast<std::size_t>(it->layer) * gc.num_experts + it->eid];
                if (h > best_heat) {
                    best_heat = h;
                    best_it = it;
                }
            }
            item = *best_it;
            gc.promo_queue.erase(best_it);
        }
        const std::size_t key = static_cast<std::size_t>(item.layer) * gc.num_experts + item.eid;
        const uint64_t cur_epoch = gc.epoch.load(std::memory_order_acquire);

        int32_t vslot = -1;
        {
            std::unique_lock<std::shared_mutex> wlock(gc.mu);
            if (gc.slot_map[key] >= 0) continue;
            const uint32_t heat = gc.hit_counts[key];
            if (gc.used < gc.capacity) {
                vslot = static_cast<int32_t>(gc.used++);
            } else {
                // Full-table Global Min-LFU victim selection (~2us for 2,800 slots!):
                // Immediately replaces cold vh==0 pre-warmed slots with real active experts,
                // then enforces strict 2*min_vheat+4 hysteresis so the hot working set NEVER thrashes!
                int32_t best_cand = -1;
                uint32_t min_vheat = UINT32_MAX;
                for (uint32_t p = 0u; p < gc.capacity; ++p) {
                    const uint32_t cand = (gc.clock_hand + p) % gc.capacity;
                    auto& m = gc.slots[cand];
                    if (!m.valid) { best_cand = static_cast<int32_t>(cand); min_vheat = 0u; break; }
                    const uint32_t vh = gc.hit_counts[static_cast<std::size_t>(m.layer) * gc.num_experts + m.eid];
                    if (m.last_used_epoch > 0u) {
                        if (m.layer == item.layer) continue;
                        if (m.last_used_epoch + 8u >= cur_epoch) continue;
                    }
                    if (vh < min_vheat) {
                        min_vheat = vh;
                        best_cand = static_cast<int32_t>(cand);
                        if (vh == 0u) break;
                    }
                }
                gc.clock_hand = (gc.clock_hand + 1u) % gc.capacity;
                const uint32_t min_promote_heat =
                    min_vheat + std::max<uint32_t>(2u, min_vheat / 2u);
                const bool allow_replace =
                    (best_cand >= 0) &&
                    ((min_vheat == 0u && heat >= 1u) ||
                     (min_vheat > 0u && heat >= 3u && heat >= min_promote_heat));
                if (allow_replace) {
                    vslot = best_cand;
                    auto& vm = gc.slots[static_cast<std::size_t>(best_cand)];
                    if (vm.valid) {
                        gc.slot_map[static_cast<std::size_t>(vm.layer) * gc.num_experts + vm.eid] = -1;
                        vm.valid = false;
                        ++gc.total_evictions;
                    }
                }
            }
        }
        if (vslot < 0) continue;

        const uint32_t uv = static_cast<uint32_t>(vslot);
        // Prefer Tier 2 RAM copy if resident so background H2D DMA runs at ~50 GB/s PCIe 5.0 with zero NVMe I/O!
        std::shared_lock<std::shared_mutex> rlock(rc.mu, std::defer_lock);
        const uint8_t* sg = item.src_gate;
        const uint8_t* su = item.src_up;
        const uint8_t* sd = item.src_dn;
        bool is_pin = ram_full_pinned_;
        if (rc.active()) {
            rlock.lock();
            const int32_t rslot = rc.slot_map[key];
            if (rslot >= 0) {
                const uint32_t ur = static_cast<uint32_t>(rslot);
                if (gc.is_gated) sg = rc.gate_ptr(ur);
                su = rc.up_ptr(ur);
                sd = rc.dn_ptr(ur);
                is_pin = false;
            } else {
                rlock.unlock();
            }
        }

        bool ok = true;
        if (gc.is_gated && sg) {
            ok = is_pin
                     ? gc.dev->copy_to_device_bg_async(*gc.gate_buf, static_cast<std::size_t>(uv) * gc.gate_exp_bytes,
                                                       sg, gc.gate_exp_bytes, 3u, true).is_ok()
                     : gc.dev->copy_to_device_bg(*gc.gate_buf, static_cast<std::size_t>(uv) * gc.gate_exp_bytes,
                                                 sg, gc.gate_exp_bytes, false).is_ok();
        }
        if (ok) {
            ok = is_pin
                     ? gc.dev->copy_to_device_bg_async(*gc.up_buf, static_cast<std::size_t>(uv) * gc.up_exp_bytes,
                                                       su, gc.up_exp_bytes, 3u, true).is_ok()
                     : gc.dev->copy_to_device_bg(*gc.up_buf, static_cast<std::size_t>(uv) * gc.up_exp_bytes,
                                                 su, gc.up_exp_bytes, false).is_ok();
        }
        if (ok) {
            ok = gc.dev->copy_to_device_bg(*gc.down_buf, static_cast<std::size_t>(uv) * gc.dn_exp_bytes,
                                           sd, gc.dn_exp_bytes, is_pin).is_ok();
        }
        if (rlock.owns_lock()) rlock.unlock();

        if (ok) {
            // Wait on the background DMA stream BEFORE publishing slot_map so the compute stream never reads half-written weights!
            ok = gc.dev->wait_bg_copies_host().is_ok();
        }
        if (ok) {
            std::unique_lock<std::shared_mutex> wlock(gc.mu);
            gc.slots[uv] = {item.layer, item.eid, 2u, true, cur_epoch};
            gc.slot_map[key] = vslot;
            ++stats_.moe_expert_promotions;
        }
    }
}

bool TransformerModel::promote_gpu_expert(uint32_t layer_idx, uint32_t eid,
                                          const HostStackedExps& host_gate,
                                          const HostStackedExps& host_up,
                                          const HostStackedExps& host_dn) {
    auto& gc = gpu_exp_cache_;
    auto& rc = ram_exp_cache_;
    if (!gc.active()) return false;
    const std::size_t key = static_cast<std::size_t>(layer_idx) * gc.num_experts + eid;
    if (gc.slot_map[key] >= 0) return false;

    const uint32_t heat = gc.hit_counts[key];
    int32_t vslot = -1;
    bool evicting = false;
    if (gc.used < gc.capacity) {
        vslot = static_cast<int32_t>(gc.used++);
    } else {
        if (heat < 3u) return false;  // Require proven heat before ever evicting from full VRAM
        const uint32_t max_probes = std::min<uint32_t>(gc.capacity, 64u);
        for (uint32_t p = 0; p < max_probes; ++p) {
            const uint32_t cand = gc.clock_hand;
            gc.clock_hand = (gc.clock_hand + 1u == gc.capacity) ? 0u : (gc.clock_hand + 1u);
            auto& m = gc.slots[cand];
            if (!m.valid) { vslot = static_cast<int32_t>(cand); break; }
            if (m.layer == layer_idx) continue;  // Never overwrite a slot active in this layer!
            const uint32_t victim_heat = gc.hit_counts[static_cast<std::size_t>(m.layer) * gc.num_experts + m.eid];
            // Strict Clock-LFU hysteresis: never evict a hot VRAM expert for a colder or equal candidate!
            if (m.clock_ref == 0u && heat >= victim_heat + 2u) {
                vslot = static_cast<int32_t>(cand);
                evicting = true;
                break;
            }
            if (m.clock_ref > 0u) --m.clock_ref;
        }
        if (vslot < 0) return false;
    }

    const uint32_t uv = static_cast<uint32_t>(vslot);
    if (evicting) {
        // Pure read-only eviction: just drop the VRAM slot (no D2H writeback or coherency coupling!).
        const auto old = gc.slots[uv];
        gc.slot_map[static_cast<std::size_t>(old.layer) * gc.num_experts + old.eid] = -1;
        gc.slots[uv].valid = false;
        ++gc.total_evictions;
    }

    // Hold shared_lock if reading from Tier 2 RAM while copy_to_device_async stages into pinned H2D ring!
    std::shared_lock<std::shared_mutex> rlock(rc.mu, std::defer_lock);
    const uint8_t* src_gate = (gc.is_gated && host_gate.valid())
                                  ? (host_gate.data + static_cast<std::size_t>(eid) * host_gate.exp_bytes)
                                  : nullptr;
    const uint8_t* src_up = host_up.data + static_cast<std::size_t>(eid) * host_up.exp_bytes;
    const uint8_t* src_dn = host_dn.data + static_cast<std::size_t>(eid) * host_dn.exp_bytes;
    if (rc.active()) {
        rlock.lock();
        const int32_t src_rslot = rc.slot_map[key];
        if (src_rslot >= 0) {
            const uint32_t us = static_cast<uint32_t>(src_rslot);
            if (gc.is_gated) src_gate = rc.gate_ptr(us);
            src_up = rc.up_ptr(us);
            src_dn = rc.dn_ptr(us);
        } else {
            rlock.unlock();
        }
    }

    // Non-blocking event-ring H2D DMA: zero GPU compute stream stalls!
    Stream& s = gc.dev->default_stream();
    if (gc.is_gated && src_gate) {
        if (!gc.dev->copy_to_device_async(s, *gc.gate_buf, static_cast<std::size_t>(uv) * gc.gate_exp_bytes,
                                          src_gate, gc.gate_exp_bytes).is_ok()) {
            return false;
        }
    }
    if (!gc.dev->copy_to_device_async(s, *gc.up_buf, static_cast<std::size_t>(uv) * gc.up_exp_bytes,
                                      src_up, gc.up_exp_bytes).is_ok() ||
        !gc.dev->copy_to_device_async(s, *gc.down_buf, static_cast<std::size_t>(uv) * gc.dn_exp_bytes,
                                      src_dn, gc.dn_exp_bytes).is_ok()) {
        return false;
    }

    gc.slots[uv] = {layer_idx, eid, 2u, true};
    gc.slot_map[key] = vslot;
    ++stats_.moe_expert_promotions;
    return true;
}

Status TransformerModel::run_hybrid_moe(Device& fdev, Stream& fs, DeviceScratch& fsc,
                                        const LayerWeights& lw, uint32_t layer_idx,
                                        const Buffer& exp_in_buf, Buffer& exp_out_buf,
                                        const float* latent_host, const float* router_logits_host,
                                        float* host_out_ptr, uint32_t seq_q,
                                        uint32_t lat_dim, uint32_t ff_dim) {
    const bool host_is_full_ram = lw.host_moe_up_exps.is_ram_resident;
    // Regime 2 (Full-RAM, 0 mmap): saturate DDR5 bandwidth across physical P+E cores (e.g. 16 threads on i7-14700K)!
    // Regime 3 (NVMe mmap): cap at 4 threads to avoid Linux filemap_fault lock contention!
    static ThreadPool moe_pool_ram([]() -> std::size_t {
        if (const char* env_t = std::getenv("SI_MOE_THREADS")) {
            const long v = std::strtol(env_t, nullptr, 10);
            if (v > 0) return static_cast<std::size_t>(v);
        }
        std::size_t hw = std::thread::hardware_concurrency();
#if defined(__linux__)
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        if (sched_getaffinity(0, sizeof(cpuset), &cpuset) == 0) {
            const int cnt = CPU_COUNT(&cpuset);
            if (cnt > 0 && static_cast<std::size_t>(cnt) > hw) hw = static_cast<std::size_t>(cnt);
        }
#endif
        const std::size_t phys = std::min(ThreadPool::physical_core_count(), hw);
        // Saturate multi-channel DDR4/DDR5 across all available physical cores (up to 32 on 32C Threadripper 3970X,
        // 20 on bare-metal i7-14700K), while leaving headroom on 8-16 vCPU containers/hosts to avoid CFS thrash.
        if (phys >= 20u) return std::min<std::size_t>(phys, 32u);
        if (hw >= 24u && phys >= 16u) return 20u;
        if (hw >= 10u && hw <= 14u) return 8u;
        if (hw >= 8u && hw <= 16u) return hw - 2u;
        return std::max<std::size_t>(4u, std::min<std::size_t>(hw > 0 ? hw : 16u, 20u));
    }());
    static ThreadPool moe_pool_nvme([]() -> std::size_t {
        if (const char* env_t = std::getenv("SI_MOE_THREADS")) {
            const long v = std::strtol(env_t, nullptr, 10);
            if (v > 0) return static_cast<std::size_t>(v);
        }
        const unsigned hw = std::thread::hardware_concurrency();
        return std::max<std::size_t>(1u, std::min<std::size_t>(hw > 0 ? hw : 4u, 4u));
    }());
    ThreadPool& moe_pool = host_is_full_ram ? moe_pool_ram : moe_pool_nvme;
    const uint32_t E = cfg_.num_experts;
    const uint32_t K_top = cfg_.num_experts_per_tok;
    const float cap = cfg_.relu_clamp;
    const bool is_gated = lw.host_moe_gate_exps.valid();
    const bool mxfp4_fast_path = (!is_gated &&
                                  lw.host_moe_up_exps.dtype == DType::MXFP4 &&
                                  lw.host_moe_down_exps.dtype == DType::MXFP4 &&
                                  (lat_dim & 31u) == 0u && (ff_dim & 31u) == 0u);
    const uint32_t nb_lat = lat_dim >> 5u;
    const uint32_t nb_ff  = ff_dim >> 5u;
    const float* bias_p = lw.moe_exp_probs_b_host.empty() ? nullptr : lw.moe_exp_probs_b_host.data();
    const std::size_t exp_bytes_tok = static_cast<std::size_t>(seq_q) * lat_dim * sizeof(float);

    // Persistent thread-local scratch buffers eliminate per-layer heap allocs on decode!
    static thread_local std::vector<BlockQ8_1> lat_q8;
    static thread_local std::vector<BlockQ8_1> act_q8;
    static thread_local std::vector<uint32_t> top_ids;
    static thread_local std::vector<float> top_w;

    auto quantize_32_to_q8_1 = [](const float* x, BlockQ8_1& dst) noexcept {
        quantize_row_q8_1(x, &dst, 32u);
    };

    auto apply_act = [cap](float v) noexcept -> float {
        return si::simd::relu_clamp_sqr_f32(v, cap);
    };

    // 1. Exact top-K routing selection on CPU (supports softmax, sigmoid, bias & DeepSeek Noaux-TC groups)
    top_ids.resize(static_cast<std::size_t>(seq_q) * K_top);
    top_w.resize(static_cast<std::size_t>(seq_q) * K_top);
    arch_select_moe_topk(router_logits_host, seq_q, E, K_top, cfg_, bias_p,
                         lw.moe_per_expert_scale.empty() ? nullptr : lw.moe_per_expert_scale.data(),
                         static_cast<uint32_t>(lw.moe_per_expert_scale.size()),
                         top_ids.data(), top_w.data());
    for (std::size_t i = 0; i < top_ids.size(); ++i) {
        moe_heat_.record_hit(layer_idx, top_ids[i], top_w[i]);
    }
    stats_.moe_expert_dispatches += static_cast<uint64_t>(seq_q) * K_top;

    // 2. Strict 3-tier lookup: Tier 1 (VRAM) -> Tier 2 (RAM / Regime 2 Full RAM) -> Tier 3 (NVMe mmap)!
    GpuExpertCache* gc_ptr = gpu_exp_cache_.active() ? &gpu_exp_cache_ : gpu_cache_for(&fdev);
    const bool use_gpu_cache = (gc_ptr != nullptr) &&
                               lat_dim == gc_ptr->lat_dim && ff_dim == gc_ptr->ff_dim &&
                               is_gated == gc_ptr->is_gated;
    const bool use_ram_cache = !host_is_full_ram && ram_exp_cache_.active();

    struct HostDispatchItem {
        uint32_t tok;
        uint32_t eid;
        float w;
        const uint8_t* gate_ptr;
        const uint8_t* up_ptr;
        const uint8_t* dn_ptr;
        bool from_nvme;
    };
    static thread_local std::vector<int32_t> gpu_slots_flat;
    static thread_local std::vector<float> gpu_w_flat;
    static thread_local std::vector<uint32_t> tok_gpu_cnt;
    static thread_local std::vector<HostDispatchItem> host_items;
    host_items.clear();
    tok_gpu_cnt.assign(seq_q, 0u);

    uint32_t max_gpu_k = 0u;
    if (use_gpu_cache) {
        gpu_slots_flat.assign(static_cast<std::size_t>(seq_q) * K_top, -1);
        gpu_w_flat.assign(static_cast<std::size_t>(seq_q) * K_top, 0.0f);
    }

    // Hold shared_lock across Tier 1 GPU lookup and Tier 2 RAM lookup/reads so background workers never race!
    std::shared_lock<std::shared_mutex> gpu_read_lock(gpu_exp_cache_.mu, std::defer_lock);
    if (use_gpu_cache) gpu_read_lock.lock();
    std::shared_lock<std::shared_mutex> ram_read_lock(ram_exp_cache_.mu, std::defer_lock);
    if (use_ram_cache) ram_read_lock.lock();

    for (uint32_t t = 0; t < seq_q; ++t) {
        for (uint32_t k = 0; k < K_top; ++k) {
            const uint32_t eid = top_ids[static_cast<std::size_t>(t) * K_top + k];
            const float w = top_w[static_cast<std::size_t>(t) * K_top + k];
            if (use_gpu_cache) {
                const int32_t vslot = gc_ptr->lookup(layer_idx, eid);
                if (vslot >= 0) {
                    const uint32_t gi = tok_gpu_cnt[t]++;
                    gpu_slots_flat[static_cast<std::size_t>(t) * K_top + gi] = vslot;
                    gpu_w_flat[static_cast<std::size_t>(t) * K_top + gi] = w;
                    ++stats_.moe_gpu_cache_hits;
                    continue;
                }
            }
            if (host_is_full_ram) {
                // Regime 2: 100% of host experts are preloaded in RAM (0 NVMe I/O!).
                ++stats_.moe_ram_cache_hits;
                host_items.push_back({
                    t, eid, w,
                    is_gated ? (lw.host_moe_gate_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_gate_exps.exp_bytes) : nullptr,
                    lw.host_moe_up_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_up_exps.exp_bytes,
                    lw.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_down_exps.exp_bytes,
                    false});
                continue;
            }
            const int32_t rslot = use_ram_cache ? ram_exp_cache_.lookup_locked(layer_idx, eid) : -1;
            if (rslot >= 0) {
                const uint32_t us = static_cast<uint32_t>(rslot);
                ++stats_.moe_ram_cache_hits;
                host_items.push_back({t, eid, w,
                                      is_gated ? ram_exp_cache_.gate_ptr(us) : nullptr,
                                      ram_exp_cache_.up_ptr(us),
                                      ram_exp_cache_.dn_ptr(us),
                                      false});
            } else {
                ++stats_.moe_nvme_cache_hits;
                host_items.push_back({
                    t, eid, w,
                    is_gated ? (lw.host_moe_gate_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_gate_exps.exp_bytes) : nullptr,
                    lw.host_moe_up_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_up_exps.exp_bytes,
                    lw.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_down_exps.exp_bytes,
                    true});
            }
        }
        if (tok_gpu_cnt[t] > max_gpu_k) max_gpu_k = tok_gpu_cnt[t];
    }

    if (gpu_read_lock.owns_lock()) gpu_read_lock.unlock();

    // 2b. Schedule Tier 2 RAM hits ahead of Tier 3 NVMe misses on decode.
    if (!host_is_full_ram && seq_q == 1u && host_items.size() > 1u) {
        std::stable_partition(host_items.begin(), host_items.end(),
                              [](const HostDispatchItem& x) { return !x.from_nvme; });
    }

    // 3. Asynchronously launch Tier 1 (VRAM) cached experts on GPU FIRST (runs IN PARALLEL with NVMe readahead & CPU!).
    Timer prof_t;
    bool gpu_launched = false;
    Status st = Status::ok();
    if (use_gpu_cache && max_gpu_k > 0u) {
        static thread_local std::vector<int32_t> packed_ids;
        static thread_local std::vector<float> packed_w;
        uint32_t k_slice = max_gpu_k;
        if (seq_q >= 64u) {
            const std::size_t per_k_bytes = static_cast<std::size_t>(seq_q) * ff_dim * sizeof(float);
            constexpr std::size_t kMaxActBytes = 64ull * 1024ull * 1024ull;
            k_slice = std::max<uint32_t>(1u, static_cast<uint32_t>(kMaxActBytes / std::max<std::size_t>(per_k_bytes, 1u)));
            k_slice = std::min<uint32_t>(k_slice, max_gpu_k);
        }
        bool all_k_ok = true;
        const Buffer& gbuf = gpu_exp_cache_.is_gated ? *gpu_exp_cache_.gate_buf : *gpu_exp_cache_.up_buf;
        for (uint32_t k_off = 0u; k_off < max_gpu_k; k_off += k_slice) {
            const uint32_t k_take = std::min<uint32_t>(k_slice, max_gpu_k - k_off);
            packed_ids.assign(static_cast<std::size_t>(seq_q) * k_take, -1);
            packed_w.assign(static_cast<std::size_t>(seq_q) * k_take, 0.0f);
            for (uint32_t t = 0; t < seq_q; ++t) {
                const uint32_t cnt = tok_gpu_cnt[t];
                for (uint32_t j = 0; j < k_take && (k_off + j) < cnt; ++j) {
                    packed_ids[static_cast<std::size_t>(t) * k_take + j] =
                        gpu_slots_flat[static_cast<std::size_t>(t) * K_top + k_off + j];
                    packed_w[static_cast<std::size_t>(t) * k_take + j] =
                        gpu_w_flat[static_cast<std::size_t>(t) * K_top + k_off + j];
                }
            }
            const std::size_t id_bytes = packed_ids.size() * sizeof(int32_t);
            const std::size_t w_bytes = packed_w.size() * sizeof(float);
            const std::size_t id_aligned = (id_bytes + 63u) & ~std::size_t{63u};
            const std::size_t meta_need = id_aligned + w_bytes;
            if (!fsc.moe_gpu_meta_pin || fsc.moe_gpu_meta_pin->size_bytes() < meta_need) {
                auto pm = fdev.allocate(std::max<std::size_t>(meta_need, 65536u), MemDomain::HostPinned);
                if (pm && (*pm)->host_ptr()) fsc.moe_gpu_meta_pin = std::move(*pm);
            }
            const void* ids_src = packed_ids.data();
            const void* w_src   = packed_w.data();
            if (fsc.moe_gpu_meta_pin && fsc.moe_gpu_meta_pin->size_bytes() >= meta_need && fsc.moe_gpu_meta_pin->host_ptr()) {
                auto* pm_base = static_cast<uint8_t*>(fsc.moe_gpu_meta_pin->host_ptr());
                std::memcpy(pm_base, packed_ids.data(), id_bytes);
                std::memcpy(pm_base + id_aligned, packed_w.data(), w_bytes);
                ids_src = pm_base;
                w_src   = pm_base + id_aligned;
            }
            auto ids_or = ensure_scratch(fdev, fsc.moe_gpu_ids, id_bytes);
            auto w_or   = ensure_scratch(fdev, fsc.moe_gpu_w, w_bytes);
            if (!ids_or || !w_or ||
                !fdev.copy_to_device_async(fs, **ids_or, 0, ids_src, id_bytes).is_ok() ||
                !fdev.copy_to_device_async(fs, **w_or, 0, w_src, w_bytes).is_ok()) {
                all_k_ok = false;
                break;
            }
            const MoeFusedParams mp_gpu{
                .M = seq_q, .H = lat_dim, .FF = ff_dim,
                .num_experts = gpu_exp_cache_.capacity, .top_k = k_take,
                .norm_topk_prob = false, .gelu = cfg_.use_gelu,
                .gate_dtype = gc_ptr->gate_dtype,
                .up_dtype = gc_ptr->up_dtype,
                .down_dtype = gc_ptr->down_dtype,
                .non_gated = !gc_ptr->is_gated, .relu_clamp = cap,
                .sigmoid_gating = false, .router_bias_on_logits = false, .weights_scale = 1.0f,
                .preselected_topk = true,
                .accumulate_out = (k_off > 0u),
            };
            if (!fdev.op_moe_fused_ffn(fs, exp_in_buf, **ids_or,
                                       gbuf, *gpu_exp_cache_.up_buf,
                                       *gpu_exp_cache_.down_buf, exp_out_buf, mp_gpu,
                                       nullptr, nullptr, nullptr, nullptr, w_or->get()).is_ok()) {
                all_k_ok = false;
                break;
            }
        }
        gpu_launched = all_k_ok;
        // Fallback safety: if GPU backend refused preselected_topk, fold all experts back onto host!
        if (!gpu_launched) {
            host_items.clear();
            for (uint32_t t = 0; t < seq_q; ++t) {
                for (uint32_t k = 0; k < K_top; ++k) {
                    const uint32_t eid = top_ids[static_cast<std::size_t>(t) * K_top + k];
                    const float w = top_w[static_cast<std::size_t>(t) * K_top + k];
                    if (host_is_full_ram) {
                        host_items.push_back({
                            t, eid, w,
                            is_gated ? (lw.host_moe_gate_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_gate_exps.exp_bytes) : nullptr,
                            lw.host_moe_up_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_up_exps.exp_bytes,
                            lw.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_down_exps.exp_bytes, false});
                        continue;
                    }
                    const int32_t rslot = use_ram_cache ? ram_exp_cache_.lookup_locked(layer_idx, eid) : -1;
                    if (rslot >= 0) {
                        const uint32_t us = static_cast<uint32_t>(rslot);
                        host_items.push_back({t, eid, w,
                                              is_gated ? ram_exp_cache_.gate_ptr(us) : nullptr,
                                              ram_exp_cache_.up_ptr(us), ram_exp_cache_.dn_ptr(us), false});
                    } else {
                        host_items.push_back({
                            t, eid, w,
                            is_gated ? (lw.host_moe_gate_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_gate_exps.exp_bytes) : nullptr,
                            lw.host_moe_up_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_up_exps.exp_bytes,
                            lw.host_moe_down_exps.data + static_cast<std::size_t>(eid) * lw.host_moe_down_exps.exp_bytes, true});
                    }
                }
            }
        }
    }

    if (profile_moe_) { prof_gpu_ms_ += prof_t.elapsed_ms(); prof_t.reset(); }

    // 3b. In Regime 3 (NVMe), fire deduplicated async NVMe readahead AFTER GPU Tier 1 launch so GPU overlaps!
    if (!host_is_full_ram && !host_items.empty()) {
        static const bool disable_willneed = []() {
            const char* v = std::getenv("SI_DISABLE_WILLNEED");
            return v && v[0] == '1';
        }();
        if (!disable_willneed) {
            static thread_local std::vector<uint8_t> seen_willneed;
            if (seq_q > 1u) seen_willneed.assign(E, 0u);
            for (const auto& hi : host_items) {
                if (!hi.from_nvme) continue;
                if (seq_q > 1u) {
                    if (seen_willneed[hi.eid]) continue;
                    seen_willneed[hi.eid] = 1u;
                }
                if (is_gated && hi.gate_ptr) advise_willneed_pages(hi.gate_ptr, lw.host_moe_gate_exps.exp_bytes);
                advise_willneed_pages(hi.up_ptr, lw.host_moe_up_exps.exp_bytes);
                advise_willneed_pages(hi.dn_ptr, lw.host_moe_down_exps.exp_bytes);
            }
        }
    }

    // 4. Execute Tier 2 (RAM) & Tier 3 (NVMe) missed experts:
    //    4a. For large prefill (seq_q >= 64) on non-gated MXFP4 (NemoChonk), stream missed experts in
    //        double-buffered 16-expert tiles over PCIe 5.0 x16 directly onto Blackwell MXFP4 Tensor Cores!
    const uint32_t n_host = static_cast<uint32_t>(host_items.size());
    bool host_ran_on_gpu = false;
    static const bool disable_stream_prefill = []() {
        const char* v = std::getenv("SI_DISABLE_STREAM_MOE_PREFILL");
        return v && v[0] == '1';
    }();
    const bool stream_mxfp4 = mxfp4_fast_path && !is_gated &&
                              (lat_dim & 255u) == 0u && (ff_dim & 127u) == 0u;
    const bool stream_nvfp4 = is_gated &&
                              lw.host_moe_gate_exps.dtype == DType::NVFP4 &&
                              lw.host_moe_up_exps.dtype == DType::NVFP4 &&
                              lw.host_moe_down_exps.dtype == DType::NVFP4 &&
                              (lat_dim & 63u) == 0u && (ff_dim & 63u) == 0u;
    // 4a-UMA. Zero-copy Unified-Memory Regime 2 MoE on coherent APUs (e.g. Radeon 780M hip:0):
    //         host_moe_*_exps are hipHostRegisterMapped (dev == host), so the iGPU executes ALL missed
    //         experts directly from unified RAM in 1 fused RDNA3 WMMA/fdot2 launch with ZERO RAM->RAM copies!
    if (n_host > 0u && seq_q >= 4u && seq_q < 32u && (stream_mxfp4 || stream_nvfp4) && !disable_stream_prefill &&
        fdev.info().kind != DeviceKind::Cpu && fdev.info().unified_memory &&
        host_is_full_ram && ram_full_pinned_ && E <= 512u) {
        const DType uma_dt = stream_nvfp4 ? DType::NVFP4 : DType::MXFP4;
        static thread_local std::vector<uint32_t> uma_tok_cnt;
        uma_tok_cnt.assign(seq_q, 0u);
        uint32_t uma_max_k = 0u;
        for (const auto& hi : host_items) {
            const uint32_t c = ++uma_tok_cnt[hi.tok];
            if (c > uma_max_k) uma_max_k = c;
        }
        if (uma_max_k > 0u) {
            uint32_t k_slice = uma_max_k;
            if (seq_q >= 64u) {
                const std::size_t per_k_b = static_cast<std::size_t>(seq_q) * ff_dim * sizeof(float);
                constexpr std::size_t kMaxActBytes = 64ULL * 1024ULL * 1024ULL;
                k_slice = std::max<uint32_t>(1u, static_cast<uint32_t>(kMaxActBytes / std::max<std::size_t>(per_k_b, 1u)));
                k_slice = std::min<uint32_t>(k_slice, uma_max_k);
            }
            static thread_local std::vector<int32_t> uma_ids_all;
            static thread_local std::vector<float> uma_w_all;
            uma_ids_all.assign(static_cast<std::size_t>(seq_q) * uma_max_k, -1);
            uma_w_all.assign(static_cast<std::size_t>(seq_q) * uma_max_k, 0.0f);
            uma_tok_cnt.assign(seq_q, 0u);
            for (const auto& hi : host_items) {
                const uint32_t slot = uma_tok_cnt[hi.tok]++;
                uma_ids_all[static_cast<std::size_t>(hi.tok) * uma_max_k + slot] = static_cast<int32_t>(hi.eid);
                uma_w_all[static_cast<std::size_t>(hi.tok) * uma_max_k + slot] = hi.w;
            }
            HostViewBuffer h_up_v(fdev, const_cast<uint8_t*>(lw.host_moe_up_exps.data),
                                  static_cast<std::size_t>(E) * lw.host_moe_up_exps.exp_bytes);
            HostViewBuffer h_dn_v(fdev, const_cast<uint8_t*>(lw.host_moe_down_exps.data),
                                  static_cast<std::size_t>(E) * lw.host_moe_down_exps.exp_bytes);
            HostViewBuffer h_gt_v(fdev,
                                  const_cast<uint8_t*>(stream_nvfp4 ? lw.host_moe_gate_exps.data : lw.host_moe_up_exps.data),
                                  static_cast<std::size_t>(E) * (stream_nvfp4 ? lw.host_moe_gate_exps.exp_bytes : lw.host_moe_up_exps.exp_bytes));

            static thread_local std::vector<int32_t> sl_ids;
            static thread_local std::vector<float> sl_w;
            bool uma_ok = true;
            for (uint32_t k_off = 0u; k_off < uma_max_k; k_off += k_slice) {
                const uint32_t k_take = std::min<uint32_t>(k_slice, uma_max_k - k_off);
                const int32_t* ids_src = uma_ids_all.data();
                const float* w_src = uma_w_all.data();
                if (k_take != uma_max_k) {
                    sl_ids.assign(static_cast<std::size_t>(seq_q) * k_take, -1);
                    sl_w.assign(static_cast<std::size_t>(seq_q) * k_take, 0.0f);
                    for (uint32_t t = 0u; t < seq_q; ++t) {
                        for (uint32_t j = 0u; j < k_take; ++j) {
                            sl_ids[static_cast<std::size_t>(t) * k_take + j] =
                                uma_ids_all[static_cast<std::size_t>(t) * uma_max_k + k_off + j];
                            sl_w[static_cast<std::size_t>(t) * k_take + j] =
                                uma_w_all[static_cast<std::size_t>(t) * uma_max_k + k_off + j];
                        }
                    }
                    ids_src = sl_ids.data();
                    w_src = sl_w.data();
                }
                const std::size_t id_b = static_cast<std::size_t>(seq_q) * k_take * sizeof(int32_t);
                const std::size_t w_b  = static_cast<std::size_t>(seq_q) * k_take * sizeof(float);
                auto ids_or = ensure_scratch(fdev, fsc.moe_stream_ids[0], id_b);
                auto w_or   = ensure_scratch(fdev, fsc.moe_stream_w[0], w_b);
                if (!ids_or || !w_or ||
                    !fdev.copy_to_device_async(fs, **ids_or, 0, ids_src, id_b).is_ok() ||
                    !fdev.copy_to_device_async(fs, **w_or, 0, w_src, w_b).is_ok()) {
                    uma_ok = false;
                    break;
                }
                const MoeFusedParams mp_uma{
                    .M = seq_q, .H = lat_dim, .FF = ff_dim,
                    .num_experts = E, .top_k = k_take,
                    .norm_topk_prob = false, .gelu = stream_nvfp4 ? cfg_.use_gelu : false,
                    .gate_dtype = uma_dt, .up_dtype = uma_dt, .down_dtype = uma_dt,
                    .non_gated = !stream_nvfp4, .relu_clamp = stream_nvfp4 ? 0.0f : cap,
                    .sigmoid_gating = false, .router_bias_on_logits = false, .weights_scale = 1.0f,
                    .preselected_topk = true,
                    .accumulate_out = (gpu_launched || k_off > 0u),
                };
                if (!fdev.op_moe_fused_ffn(fs, exp_in_buf, **ids_or,
                                           stream_nvfp4 ? h_gt_v : h_up_v, h_up_v, h_dn_v,
                                           exp_out_buf, mp_uma,
                                           nullptr, nullptr, nullptr, nullptr, w_or->get()).is_ok()) {
                    uma_ok = false;
                    break;
                }
            }
            if (uma_ok) {
                gpu_launched = true;
                host_ran_on_gpu = true;
            }
        }
    }

    const uint32_t min_tile_seq = fdev.info().unified_memory ? 32u : 64u;
    if (!host_ran_on_gpu && n_host > 0u && seq_q >= min_tile_seq && (stream_mxfp4 || stream_nvfp4) && !disable_stream_prefill &&
        fdev.info().kind != DeviceKind::Cpu) {
        constexpr uint32_t kTileExps = 12u;
        const std::size_t gt_eb = stream_nvfp4 ? lw.host_moe_gate_exps.exp_bytes : 0u;
        const std::size_t up_eb = lw.host_moe_up_exps.exp_bytes;
        const std::size_t dn_eb = lw.host_moe_down_exps.exp_bytes;
        const std::size_t tile_gt_bytes = static_cast<std::size_t>(kTileExps) * gt_eb;
        const std::size_t tile_up_bytes = static_cast<std::size_t>(kTileExps) * up_eb;
        const std::size_t tile_dn_bytes = static_cast<std::size_t>(kTileExps) * dn_eb;
        bool alloc_ok = true;
        for (int b = 0; b < 2; ++b) {
            if ((stream_nvfp4 && !ensure_scratch(fdev, fsc.moe_stream_gate[b], tile_gt_bytes)) ||
                !ensure_scratch(fdev, fsc.moe_stream_up[b], tile_up_bytes) ||
                !ensure_scratch(fdev, fsc.moe_stream_dn[b], tile_dn_bytes)) {
                alloc_ok = false;
                break;
            }
            if (!(host_is_full_ram && ram_full_pinned_)) {
                if (stream_nvfp4 &&
                    (!fsc.moe_stream_pin_gate[b] || fsc.moe_stream_pin_gate[b]->size_bytes() < tile_gt_bytes)) {
                    auto pg = fdev.allocate(tile_gt_bytes, MemDomain::HostPinned);
                    if (!pg || !(*pg)->host_ptr()) { alloc_ok = false; break; }
                    fsc.moe_stream_pin_gate[b] = std::move(*pg);
                }
                if (!fsc.moe_stream_pin_up[b] || fsc.moe_stream_pin_up[b]->size_bytes() < tile_up_bytes) {
                    auto pu = fdev.allocate(tile_up_bytes, MemDomain::HostPinned);
                    if (!pu || !(*pu)->host_ptr()) { alloc_ok = false; break; }
                    fsc.moe_stream_pin_up[b] = std::move(*pu);
                }
                if (!fsc.moe_stream_pin_dn[b] || fsc.moe_stream_pin_dn[b]->size_bytes() < tile_dn_bytes) {
                    auto pd = fdev.allocate(tile_dn_bytes, MemDomain::HostPinned);
                    if (!pd || !(*pd)->host_ptr()) { alloc_ok = false; break; }
                    fsc.moe_stream_pin_dn[b] = std::move(*pd);
                }
            }
        }
        const DType tile_dt = stream_nvfp4 ? DType::NVFP4 : DType::MXFP4;
        auto make_tile_moe_params = [&](uint32_t cnt, uint32_t tile_max_k, bool accum) -> MoeFusedParams {
            return MoeFusedParams{
                .M = seq_q, .H = lat_dim, .FF = ff_dim,
                .num_experts = cnt, .top_k = tile_max_k,
                .norm_topk_prob = false, .gelu = stream_nvfp4 ? cfg_.use_gelu : false,
                .gate_dtype = tile_dt, .up_dtype = tile_dt, .down_dtype = tile_dt,
                .non_gated = !stream_nvfp4, .relu_clamp = stream_nvfp4 ? 0.0f : cap,
                .sigmoid_gating = false, .router_bias_on_logits = false, .weights_scale = 1.0f,
                .preselected_topk = true,
                .accumulate_out = accum,
            };
        };
        if (alloc_ok && host_is_full_ram && ram_full_pinned_) {
            // Ultra-fast Zero-Copy Missed-Only PCIe Streaming + CPU/GPU Hybrid Co-Execution (Regime 2 pinned RAM!):
            // Streams densest missed experts over PCIe to RTX 5080 MXFP4/NVFP4 Tensor Cores while the host CPU (AVX-VNNI)
            // computes the sparsest ~35% of missed experts concurrently using the unused DDR5 bandwidth!
            struct TokW { uint32_t tok; float w; };
            struct HybridStreamTls {
                std::vector<std::vector<TokW>> by_exp;
                std::vector<uint32_t> active_eids;
                std::vector<uint32_t> cpu_eids;
                std::vector<uint32_t> gpu_eids;
                std::vector<float> cpu_out_h;
                std::vector<BlockQ8_1> x_q8_all;
                std::vector<uint32_t> tile_k;
                std::vector<uint32_t> tok_cnt;
            };
            static thread_local HybridStreamTls s_tls;
            auto& by_exp      = s_tls.by_exp;
            auto& active_eids = s_tls.active_eids;
            auto& cpu_eids    = s_tls.cpu_eids;
            auto& gpu_eids    = s_tls.gpu_eids;
            auto& cpu_out_h   = s_tls.cpu_out_h;
            auto& x_q8_all    = s_tls.x_q8_all;
            auto& tile_k      = s_tls.tile_k;
            auto& tok_cnt     = s_tls.tok_cnt;
            if (by_exp.size() < E) by_exp.resize(E);
            for (uint32_t e = 0u; e < E; ++e) by_exp[e].clear();
            active_eids.clear();
            active_eids.reserve(std::min<uint32_t>(E, n_host));
            for (const auto& hi : host_items) {
                if (by_exp[hi.eid].empty()) active_eids.push_back(hi.eid);
                by_exp[hi.eid].push_back({hi.tok, hi.w});
            }

            static const int cpu_prefill_pct = []() {
                if (const char* d = std::getenv("SI_DISABLE_HYBRID_PREFILL"); d && d[0] == '1') return 0;
                if (const char* v = std::getenv("SI_CPU_PREFILL_PCT")) {
                    const int p = std::atoi(v);
                    return std::max(0, std::min(60, p));
                }
                return (std::thread::hardware_concurrency() >= 10u) ? 35 : 25;
            }();
            cpu_eids.clear();
            gpu_eids.clear();
            const uint32_t min_hybrid_exps = stream_nvfp4 ? 16u : 32u;
            const uint32_t min_hybrid_seq  = stream_nvfp4 ? 128u : 64u;
            const bool explicit_pct = (std::getenv("SI_CPU_PREFILL_PCT") != nullptr);
            if (cpu_prefill_pct > 0 && seq_q >= min_hybrid_seq && active_eids.size() >= min_hybrid_exps && moe_pool.num_threads() >= 4u) {
                std::sort(active_eids.begin(), active_eids.end(), [&](uint32_t a, uint32_t b) {
                    return by_exp[a].size() < by_exp[b].size();
                });
                std::size_t n_cpu = (active_eids.size() * static_cast<std::size_t>(stream_nvfp4 && !explicit_pct ? std::min(cpu_prefill_pct, 20) : cpu_prefill_pct)) / 100u;
                if (stream_nvfp4 && !explicit_pct) {
                    // Dense gated GeGLU/SiLU has 3 full matrices (no ReLU^2 sparsity): only offload truly sparse
                    // tail experts (<= 12 tokens) to CPU AVX-VNNI so CPU never stalls GPU PCIe streaming!
                    std::size_t cap_cpu = 0u;
                    while (cap_cpu < n_cpu && by_exp[active_eids[cap_cpu]].size() <= 12u) ++cap_cpu;
                    n_cpu = cap_cpu;
                } else if (stream_mxfp4 && !explicit_pct) {
                    // Balance CPU AVX-VNNI work against GPU PCIe streaming on large diverse chunks (M=3600..6144)
                    // so cpu_thr.join() never stalls behind the GPU PCIe stream, while preserving full 35% on
                    // sparser/skewed prompts.
                    std::size_t cap_cpu = 0u;
                    std::size_t cum_pairs = 0u;
                    const std::size_t n_act = active_eids.size();
                    while (cap_cpu < n_cpu) {
                        const std::size_t tok_cnt_e = by_exp[active_eids[cap_cpu]].size();
                        const std::size_t rem_gpu_exps = n_act - (cap_cpu + 1u);
                        if (tok_cnt_e > 24u || (cum_pairs + tok_cnt_e) > rem_gpu_exps * 3u) break;
                        cum_pairs += tok_cnt_e;
                        ++cap_cpu;
                    }
                    n_cpu = cap_cpu;
                }
                cpu_eids.assign(active_eids.begin(), active_eids.begin() + static_cast<std::ptrdiff_t>(n_cpu));
                gpu_eids.assign(active_eids.begin() + static_cast<std::ptrdiff_t>(n_cpu), active_eids.end());
                std::sort(gpu_eids.begin(), gpu_eids.end()); // Coalesce contiguous PCIe DMA runs!
            } else {
                gpu_eids.swap(active_eids);
                std::sort(gpu_eids.begin(), gpu_eids.end());
            }

            // Launch CPU sparse-expert Q8_1 quantization + AVX-VNNI execution concurrently BEFORE GPU tile prep/submission
            // so host P-cores overlap tile metadata prep, PCIe DMA, AND Blackwell Tensor Core MMA from t=0!
            std::thread cpu_thr;
            if (!cpu_eids.empty()) {
                cpu_out_h.assign(static_cast<std::size_t>(seq_q) * lat_dim, 0.0f);
                x_q8_all.resize(static_cast<std::size_t>(seq_q) * nb_lat);
                cpu_thr = std::thread([&]() {
                    const std::size_t x_q8_blocks = static_cast<std::size_t>(nb_lat);
                    moe_pool.parallel_for(seq_q, [&](std::size_t b, std::size_t e) {
                        for (std::size_t t_i = b; t_i < e; ++t_i) {
                            const float* xrow = latent_host + t_i * lat_dim;
                            BlockQ8_1* qrow = x_q8_all.data() + t_i * x_q8_blocks;
                            for (uint32_t u = 0u; u < nb_lat; ++u) quantize_32_to_q8_1(xrow + u * 32u, qrow[u]);
                        }
                    });
                    const std::size_t gt_rb = stream_nvfp4 ? lw.host_moe_gate_exps.row_bytes : 0u;
                    const std::size_t up_rb = lw.host_moe_up_exps.row_bytes;
                    const std::size_t dn_rb = lw.host_moe_down_exps.row_bytes;
                    const std::size_t ff_q8_blocks = static_cast<std::size_t>(ff_dim >> 5u);
                    const bool use_gelu = cfg_.use_gelu;
                    std::mutex out_merge_mu;
                    moe_pool.parallel_for(cpu_eids.size(), [&](std::size_t eb, std::size_t ee) {
                        thread_local std::vector<float> act_f32;
                        thread_local std::vector<BlockQ8_1> act_q8;
                        thread_local std::vector<float> local_o;
                        for (std::size_t ci = eb; ci < ee; ++ci) {
                            const uint32_t eid = cpu_eids[ci];
                            const auto& toks = by_exp[eid];
                            const std::size_t nt = toks.size();
                            if (nt == 0u) continue;
                            const uint8_t* up_base = lw.host_moe_up_exps.data + static_cast<std::size_t>(eid) * up_eb;
                            const uint8_t* dn_base = lw.host_moe_down_exps.data + static_cast<std::size_t>(eid) * dn_eb;
                            act_f32.resize(nt * ff_dim);
                            act_q8.resize(nt * ff_q8_blocks);
                            local_o.resize(nt * lat_dim);

                            if (stream_nvfp4) {
                                const uint8_t* gt_base = lw.host_moe_gate_exps.data + static_cast<std::size_t>(eid) * gt_eb;
                                for (uint32_t n = 0u; n < ff_dim; n += 4u) {
                                    const uint8_t* g0 = gt_base + static_cast<std::size_t>(n) * gt_rb;
                                    const uint8_t* u0 = up_base + static_cast<std::size_t>(n) * up_rb;
                                    for (std::size_t ti0 = 0u; ti0 < nt; ti0 += 4u) {
                                        const uint32_t mc = static_cast<uint32_t>(std::min<std::size_t>(4u, nt - ti0));
                                        const BlockQ8_1* x_ptrs[4];
                                        for (uint32_t m = 0u; m < mc; ++m) {
                                            x_ptrs[m] = x_q8_all.data() + static_cast<std::size_t>(toks[ti0 + m].tok) * x_q8_blocks;
                                        }
                                        float g44[4][4], u44[4][4];
                                        vec_dot_nvfp4_q8_1_4x4(x_ptrs, mc, g0, g0 + gt_rb, g0 + 2u * gt_rb, g0 + 3u * gt_rb, lat_dim, g44);
                                        vec_dot_nvfp4_q8_1_4x4(x_ptrs, mc, u0, u0 + up_rb, u0 + 2u * up_rb, u0 + 3u * up_rb, lat_dim, u44);
                                        for (uint32_t m = 0u; m < mc; ++m) {
                                            float* dst = act_f32.data() + (ti0 + m) * ff_dim + n;
                                            for (int j = 0; j < 4; ++j) {
                                                const float gv = g44[m][j];
                                                if (use_gelu) {
                                                    constexpr float kSqrt2OverPi = 0.7978845608028654f;
                                                    dst[j] = 0.5f * gv * (1.0f + std::tanh(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv))) * u44[m][j];
                                                } else {
                                                    dst[j] = (gv / (1.0f + std::exp(-gv))) * u44[m][j];
                                                }
                                            }
                                        }
                                    }
                                }
                                for (std::size_t ti_k = 0u; ti_k < nt; ++ti_k) {
                                    const float* arow = act_f32.data() + ti_k * ff_dim;
                                    BlockQ8_1* aqrow = act_q8.data() + ti_k * ff_q8_blocks;
                                    for (uint32_t u = 0u; u < nb_ff; ++u) quantize_32_to_q8_1(arow + u * 32u, aqrow[u]);
                                }
                                for (uint32_t d = 0u; d < lat_dim; d += 4u) {
                                    const uint8_t* d0 = dn_base + static_cast<std::size_t>(d) * dn_rb;
                                    for (std::size_t ti0 = 0u; ti0 < nt; ti0 += 4u) {
                                        const uint32_t mc = static_cast<uint32_t>(std::min<std::size_t>(4u, nt - ti0));
                                        const BlockQ8_1* a_ptrs[4];
                                        for (uint32_t m = 0u; m < mc; ++m) a_ptrs[m] = act_q8.data() + (ti0 + m) * ff_q8_blocks;
                                        float o44[4][4];
                                        vec_dot_nvfp4_q8_1_4x4(a_ptrs, mc, d0, d0 + dn_rb, d0 + 2u * dn_rb, d0 + 3u * dn_rb, ff_dim, o44);
                                        for (uint32_t m = 0u; m < mc; ++m) {
                                            const float w = toks[ti0 + m].w;
                                            float* dst = local_o.data() + (ti0 + m) * lat_dim + d;
                                            dst[0] = o44[m][0] * w; dst[1] = o44[m][1] * w;
                                            dst[2] = o44[m][2] * w; dst[3] = o44[m][3] * w;
                                        }
                                    }
                                }
                            } else {
                                for (uint32_t n = 0u; n < ff_dim; n += 4u) {
                                    const uint8_t* r0 = up_base + static_cast<std::size_t>(n + 0u) * up_rb;
                                    const uint8_t* r1 = up_base + static_cast<std::size_t>(n + 1u) * up_rb;
                                    const uint8_t* r2 = up_base + static_cast<std::size_t>(n + 2u) * up_rb;
                                    const uint8_t* r3 = up_base + static_cast<std::size_t>(n + 3u) * up_rb;
                                    for (std::size_t ti0 = 0u; ti0 < nt; ti0 += 4u) {
                                        const uint32_t mc = static_cast<uint32_t>(std::min<std::size_t>(4u, nt - ti0));
                                        const BlockQ8_1* x_ptrs[4];
                                        for (uint32_t m = 0u; m < mc; ++m) {
                                            x_ptrs[m] = x_q8_all.data() + static_cast<std::size_t>(toks[ti0 + m].tok) * x_q8_blocks;
                                        }
                                        float o44[4][4];
                                        vec_dot_mxfp4_q8_1_4x4(x_ptrs, mc, r0, r1, r2, r3, lat_dim, o44);
                                        for (uint32_t m = 0u; m < mc; ++m) {
                                            float* dst = act_f32.data() + (ti0 + m) * ff_dim + n;
                                            for (int j = 0; j < 4; ++j) {
                                                dst[j] = apply_act(o44[m][j]);
                                            }
                                        }
                                    }
                                }
                                // Keep sparse_x4 on relu^2 down_proj (~80% zero blocks/token!) while using 4x4 on dense up_proj.
                                thread_local std::vector<uint16_t> act_nz_blks;
                                thread_local std::vector<uint32_t> act_nz_cnt;
                                if (act_nz_blks.size() < nt * nb_ff) act_nz_blks.resize(nt * nb_ff);
                                if (act_nz_cnt.size() < nt) act_nz_cnt.resize(nt);
                                for (std::size_t ti_k = 0u; ti_k < nt; ++ti_k) {
                                    const float* arow = act_f32.data() + ti_k * ff_dim;
                                    BlockQ8_1* aqrow = act_q8.data() + ti_k * ff_q8_blocks;
                                    uint16_t* nzb = act_nz_blks.data() + ti_k * nb_ff;
                                    uint32_t cnt = 0u;
                                    for (uint32_t u = 0u; u < nb_ff; ++u) {
                                        quantize_32_to_q8_1(arow + u * 32u, aqrow[u]);
                                        if (aqrow[u].d != 0.0f) nzb[cnt++] = static_cast<uint16_t>(u);
                                    }
                                    act_nz_cnt[ti_k] = cnt;
                                }
                                for (uint32_t d = 0u; d < lat_dim; d += 4u) {
                                    const uint8_t* r0 = dn_base + static_cast<std::size_t>(d + 0u) * dn_rb;
                                    const uint8_t* r1 = dn_base + static_cast<std::size_t>(d + 1u) * dn_rb;
                                    const uint8_t* r2 = dn_base + static_cast<std::size_t>(d + 2u) * dn_rb;
                                    const uint8_t* r3 = dn_base + static_cast<std::size_t>(d + 3u) * dn_rb;
                                    for (std::size_t ti_k = 0u; ti_k < nt; ++ti_k) {
                                        const uint32_t n_act = act_nz_cnt[ti_k];
                                        float* dst = local_o.data() + ti_k * lat_dim + d;
                                        if (n_act == 0u) {
                                            dst[0] = dst[1] = dst[2] = dst[3] = 0.0f;
                                            continue;
                                        }
                                        float o4[4];
                                        vec_dot_mxfp4_q8_1_sparse_x4(act_q8.data() + ti_k * ff_q8_blocks,
                                                                     act_nz_blks.data() + ti_k * nb_ff,
                                                                     n_act, r0, r1, r2, r3, o4);
                                        const float w = toks[ti_k].w;
                                        dst[0] = o4[0] * w; dst[1] = o4[1] * w;
                                        dst[2] = o4[2] * w; dst[3] = o4[3] * w;
                                    }
                                }
                            }
                            std::lock_guard<std::mutex> lk(out_merge_mu);
                            for (std::size_t ti_k = 0u; ti_k < nt; ++ti_k) {
                                float* gdst = cpu_out_h.data() + static_cast<std::size_t>(toks[ti_k].tok) * lat_dim;
                                const float* lsrc = local_o.data() + ti_k * lat_dim;
                                for (uint32_t d = 0u; d < lat_dim; ++d) gdst[d] += lsrc[d];
                            }
                        }
                    });
                });
            }

            // Precompute tile_max_k per tile & stage ALL tile_ids/tile_w in ONE HostPinned buffer!
            const std::size_t n_tiles = (gpu_eids.size() + kTileExps - 1u) / kTileExps;
            tile_k.assign(n_tiles, 0u);
            tok_cnt.assign(seq_q, 0u);
            std::size_t total_meta_bytes = 0u;
            for (std::size_t ti = 0u; ti < n_tiles; ++ti) {
                const std::size_t e_beg = ti * kTileExps;
                const uint32_t cnt = static_cast<uint32_t>(std::min<std::size_t>(kTileExps, gpu_eids.size() - e_beg));
                std::fill(tok_cnt.begin(), tok_cnt.end(), 0u);
                uint32_t mk = 0u;
                for (uint32_t li = 0u; li < cnt; ++li) {
                    for (const auto& tw : by_exp[gpu_eids[e_beg + li]]) {
                        const uint32_t c = ++tok_cnt[tw.tok];
                        if (c > mk) mk = c;
                    }
                }
                tile_k[ti] = mk;
                const std::size_t nb = static_cast<std::size_t>(seq_q) * mk * sizeof(int32_t);
                total_meta_bytes += ((nb + 63u) & ~std::size_t{63u}) * 2u;
            }
            if (total_meta_bytes > 0u &&
                (!fsc.moe_stream_pin_meta || fsc.moe_stream_pin_meta->size_bytes() < total_meta_bytes)) {
                auto pm = fdev.allocate(total_meta_bytes, MemDomain::HostPinned);
                if (pm && (*pm)->host_ptr()) fsc.moe_stream_pin_meta = std::move(*pm);
            }
            uint8_t* pin_meta_base = (fsc.moe_stream_pin_meta && fsc.moe_stream_pin_meta->size_bytes() >= total_meta_bytes)
                                         ? static_cast<uint8_t*>(fsc.moe_stream_pin_meta->host_ptr())
                                         : nullptr;
            std::vector<uint8_t> fallback_meta;
            if (!pin_meta_base && total_meta_bytes > 0u) {
                fallback_meta.resize(total_meta_bytes);
                pin_meta_base = fallback_meta.data();
            }
            std::size_t meta_off = 0u;
            bool all_tiles_ok = true;
            for (std::size_t ti = 0u; ti < n_tiles; ++ti) {
                const uint32_t tile_max_k = tile_k[ti];
                if (tile_max_k == 0u) continue;
                const int bank = static_cast<int>(ti & 1u);
                const std::size_t e_beg = ti * kTileExps;
                const uint32_t cnt = static_cast<uint32_t>(std::min<std::size_t>(kTileExps, gpu_eids.size() - e_beg));

                const std::size_t n_elems = static_cast<std::size_t>(seq_q) * tile_max_k;
                const std::size_t id_b = n_elems * sizeof(int32_t);
                const std::size_t w_b  = n_elems * sizeof(float);
                const std::size_t stride_b = (id_b + 63u) & ~std::size_t{63u};
                auto* tile_ids = reinterpret_cast<int32_t*>(pin_meta_base + meta_off);
                meta_off += stride_b;
                auto* tile_w   = reinterpret_cast<float*>(pin_meta_base + meta_off);
                meta_off += stride_b;
                std::memset(tile_ids, 0xFF, id_b);
                std::memset(tile_w,   0x00, w_b);
                std::fill(tok_cnt.begin(), tok_cnt.end(), 0u);
                for (uint32_t li = 0u; li < cnt; ++li) {
                    for (const auto& tw : by_exp[gpu_eids[e_beg + li]]) {
                        const uint32_t slot = tok_cnt[tw.tok]++;
                        tile_ids[static_cast<std::size_t>(tw.tok) * tile_max_k + slot] = static_cast<int32_t>(li);
                        tile_w[static_cast<std::size_t>(tw.tok) * tile_max_k + slot] = tw.w;
                    }
                }
                if (ti >= 2u) {
                    if (!fdev.wait_compute_event_on_bg(static_cast<uint32_t>(bank)).is_ok()) {
                        all_tiles_ok = false;
                        break;
                    }
                }
                for (uint32_t li = 0u; li < cnt; ) {
                    uint32_t run = 1u;
                    while (li + run < cnt && gpu_eids[e_beg + li + run] == gpu_eids[e_beg + li] + run) {
                        ++run;
                    }
                    const uint32_t eid0 = gpu_eids[e_beg + li];
                    if ((stream_nvfp4 &&
                         !fdev.copy_to_device_bg_async(*fsc.moe_stream_gate[bank], static_cast<std::size_t>(li) * gt_eb,
                                                       lw.host_moe_gate_exps.data + static_cast<std::size_t>(eid0) * gt_eb,
                                                       static_cast<std::size_t>(run) * gt_eb, static_cast<uint32_t>(bank), true).is_ok()) ||
                        !fdev.copy_to_device_bg_async(*fsc.moe_stream_up[bank], static_cast<std::size_t>(li) * up_eb,
                                                      lw.host_moe_up_exps.data + static_cast<std::size_t>(eid0) * up_eb,
                                                      static_cast<std::size_t>(run) * up_eb, static_cast<uint32_t>(bank), true).is_ok() ||
                        !fdev.copy_to_device_bg_async(*fsc.moe_stream_dn[bank], static_cast<std::size_t>(li) * dn_eb,
                                                      lw.host_moe_down_exps.data + static_cast<std::size_t>(eid0) * dn_eb,
                                                      static_cast<std::size_t>(run) * dn_eb, static_cast<uint32_t>(bank), true).is_ok()) {
                        all_tiles_ok = false;
                        break;
                    }
                    li += run;
                }
                auto ids_or = ensure_scratch(fdev, fsc.moe_stream_ids[bank], id_b);
                auto w_or   = ensure_scratch(fdev, fsc.moe_stream_w[bank], w_b);
                if (!all_tiles_ok || !ids_or || !w_or ||
                    !fdev.copy_to_device_async(fs, **ids_or, 0, tile_ids, id_b).is_ok() ||
                    !fdev.copy_to_device_async(fs, **w_or, 0, tile_w, w_b).is_ok() ||
                    !fdev.wait_bg_copy_on_stream(fs, static_cast<uint32_t>(bank)).is_ok()) {
                    all_tiles_ok = false;
                    break;
                }
                const MoeFusedParams mp_tile = make_tile_moe_params(cnt, tile_max_k, gpu_launched || ti > 0u);
                if (!fdev.op_moe_fused_ffn(fs, exp_in_buf, **ids_or,
                                           *(stream_nvfp4 ? fsc.moe_stream_gate[bank] : fsc.moe_stream_up[bank]),
                                           *fsc.moe_stream_up[bank],
                                           *fsc.moe_stream_dn[bank], exp_out_buf, mp_tile,
                                           nullptr, nullptr, nullptr, nullptr, w_or->get()).is_ok() ||
                    !fdev.record_compute_event(fs, static_cast<uint32_t>(bank)).is_ok()) {
                    all_tiles_ok = false;
                    break;
                }
            }
            if (cpu_thr.joinable()) cpu_thr.join();
            if (all_tiles_ok) {
                if (!(st = fs.synchronize())) return st;
                if (!cpu_eids.empty()) {
                    auto add_tmp_or = ensure_scratch(fdev, fsc.moe_stream_w[0], cpu_out_h.size() * sizeof(float));
                    if (!add_tmp_or) return add_tmp_or.status();
                    if (!(st = fdev.copy_to_device(**add_tmp_or, 0, cpu_out_h.data(), cpu_out_h.size() * sizeof(float)))) return st;
                    if (gpu_launched || n_tiles > 0u) {
                        if (!(st = fdev.op_add(fs, exp_out_buf, **add_tmp_or, exp_out_buf,
                                               {.count = seq_q * lat_dim}))) return st;
                    } else {
                        if (!(st = fdev.copy_buffer(fs, **add_tmp_or, 0, exp_out_buf, 0, cpu_out_h.size() * sizeof(float)))) return st;
                    }
                }
                gpu_launched = true;
                host_ran_on_gpu = true;
            }
        } else if (alloc_ok) {
            struct TokW { uint32_t tok; float w; };
            std::vector<std::vector<TokW>> by_exp(E);
            std::vector<const uint8_t*> exp_gt_p(E, nullptr);
            std::vector<const uint8_t*> exp_up_p(E, nullptr);
            std::vector<const uint8_t*> exp_dn_p(E, nullptr);
            std::vector<uint32_t> active_eids;
            active_eids.reserve(std::min<uint32_t>(E, n_host));
            for (const auto& hi : host_items) {
                if (by_exp[hi.eid].empty()) {
                    active_eids.push_back(hi.eid);
                    exp_gt_p[hi.eid] = hi.gate_ptr;
                    exp_up_p[hi.eid] = hi.up_ptr;
                    exp_dn_p[hi.eid] = hi.dn_ptr;
                }
                by_exp[hi.eid].push_back({hi.tok, hi.w});
            }

            std::vector<uint32_t> tok_cnt(seq_q, 0u);
            std::vector<int32_t> tile_ids;
            std::vector<float> tile_w;
            bool all_tiles_ok = true;
            const std::size_t n_tiles = (active_eids.size() + kTileExps - 1u) / kTileExps;
            for (std::size_t ti = 0u; ti < n_tiles; ++ti) {
                const int bank = static_cast<int>(ti & 1u);
                const std::size_t e_beg = ti * kTileExps;
                const uint32_t cnt = static_cast<uint32_t>(std::min<std::size_t>(kTileExps, active_eids.size() - e_beg));

                auto* pin_gt = stream_nvfp4 ? static_cast<uint8_t*>(fsc.moe_stream_pin_gate[bank]->host_ptr()) : nullptr;
                auto* pin_up = static_cast<uint8_t*>(fsc.moe_stream_pin_up[bank]->host_ptr());
                auto* pin_dn = static_cast<uint8_t*>(fsc.moe_stream_pin_dn[bank]->host_ptr());
                const std::size_t mats_per_e = stream_nvfp4 ? 3u : 2u;
                moe_pool.parallel_for(cnt * mats_per_e, [&](std::size_t b, std::size_t e) {
                    for (std::size_t idx = b; idx < e; ++idx) {
                        const uint32_t li = static_cast<uint32_t>(idx / mats_per_e);
                        const uint32_t which = static_cast<uint32_t>(idx % mats_per_e);
                        const uint32_t eid = active_eids[e_beg + li];
                        if (which == 0u) {
                            std::memcpy(pin_up + static_cast<std::size_t>(li) * up_eb, exp_up_p[eid], up_eb);
                        } else if (which == 1u) {
                            std::memcpy(pin_dn + static_cast<std::size_t>(li) * dn_eb, exp_dn_p[eid], dn_eb);
                        } else {
                            std::memcpy(pin_gt + static_cast<std::size_t>(li) * gt_eb, exp_gt_p[eid], gt_eb);
                        }
                    }
                });

                std::fill(tok_cnt.begin(), tok_cnt.end(), 0u);
                uint32_t tile_max_k = 0u;
                for (uint32_t li = 0u; li < cnt; ++li) {
                    for (const auto& tw : by_exp[active_eids[e_beg + li]]) {
                        const uint32_t c = ++tok_cnt[tw.tok];
                        if (c > tile_max_k) tile_max_k = c;
                    }
                }
                if (tile_max_k == 0u) continue;
                tile_ids.assign(static_cast<std::size_t>(seq_q) * tile_max_k, -1);
                tile_w.assign(static_cast<std::size_t>(seq_q) * tile_max_k, 0.0f);
                std::fill(tok_cnt.begin(), tok_cnt.end(), 0u);
                for (uint32_t li = 0u; li < cnt; ++li) {
                    for (const auto& tw : by_exp[active_eids[e_beg + li]]) {
                        const uint32_t slot = tok_cnt[tw.tok]++;
                        tile_ids[static_cast<std::size_t>(tw.tok) * tile_max_k + slot] = static_cast<int32_t>(li);
                        tile_w[static_cast<std::size_t>(tw.tok) * tile_max_k + slot] = tw.w;
                    }
                }

                if (ti >= 2u) {
                    if (!(st = fs.synchronize())) { all_tiles_ok = false; break; }
                }
                if ((stream_nvfp4 &&
                     !fdev.copy_to_device_bg(*fsc.moe_stream_gate[bank], 0, pin_gt, static_cast<std::size_t>(cnt) * gt_eb, true).is_ok()) ||
                    !fdev.copy_to_device_bg(*fsc.moe_stream_up[bank], 0, pin_up, static_cast<std::size_t>(cnt) * up_eb, true).is_ok() ||
                    !fdev.copy_to_device_bg(*fsc.moe_stream_dn[bank], 0, pin_dn, static_cast<std::size_t>(cnt) * dn_eb, true).is_ok()) {
                    all_tiles_ok = false;
                    break;
                }

                const std::size_t id_b = tile_ids.size() * sizeof(int32_t);
                const std::size_t w_b  = tile_w.size() * sizeof(float);
                auto ids_or = ensure_scratch(fdev, fsc.moe_stream_ids[bank], id_b);
                auto w_or   = ensure_scratch(fdev, fsc.moe_stream_w[bank], w_b);
                if (!ids_or || !w_or ||
                    !fdev.copy_to_device(**ids_or, 0, tile_ids.data(), id_b).is_ok() ||
                    !fdev.copy_to_device(**w_or, 0, tile_w.data(), w_b).is_ok()) {
                    all_tiles_ok = false;
                    break;
                }

                const MoeFusedParams mp_tile = make_tile_moe_params(cnt, tile_max_k, gpu_launched || ti > 0u);
                if (!fdev.op_moe_fused_ffn(fs, exp_in_buf, **ids_or,
                                           *(stream_nvfp4 ? fsc.moe_stream_gate[bank] : fsc.moe_stream_up[bank]),
                                           *fsc.moe_stream_up[bank],
                                           *fsc.moe_stream_dn[bank], exp_out_buf, mp_tile,
                                           nullptr, nullptr, nullptr, nullptr, w_or->get()).is_ok()) {
                    all_tiles_ok = false;
                    break;
                }
            }
            if (all_tiles_ok) {
                if (!(st = fs.synchronize())) return st;
                gpu_launched = true;
                host_ran_on_gpu = true;
            }
        }
    }

    if (n_host > 0u && !host_ran_on_gpu && !mxfp4_fast_path) {
        // High-bandwidth 4-row blocked SIMD path for ALL gated & non-gated MoE dtypes (Q8_0, Q4_K, Q6_K, Q4_0, NVFP4, MXFP8, BF16, F16)!
        const DType gt_dt = lw.host_moe_gate_exps.dtype;
        const DType up_dt = lw.host_moe_up_exps.dtype;
        const DType dn_dt = lw.host_moe_down_exps.dtype;
        const std::size_t gt_rb = lw.host_moe_gate_exps.row_bytes;
        const std::size_t up_rb = lw.host_moe_up_exps.row_bytes;
        const std::size_t dn_rb = lw.host_moe_down_exps.row_bytes;
        const bool use_gelu = cfg_.use_gelu;
        const HostDispatchItem* h_ptr = host_items.data();

        auto is_q8_dt = [](DType dt) noexcept {
            return dt == DType::Q8_0 || dt == DType::Q4_0 || dt == DType::Q4_K || dt == DType::Q6_K;
        };
        auto is_f32x4_dt = [](DType dt) noexcept {
            return dt == DType::MXFP8 || dt == DType::NVFP4_SPLIT || dt == DType::NVFP4 ||
                   dt == DType::BF16 || dt == DType::F16;
        };
        const bool s1_q8 = is_q8_dt(up_dt) && (!is_gated || is_q8_dt(gt_dt)) &&
                           (lat_dim % dtype_block_elements(up_dt) == 0u) &&
                           (!is_gated || (lat_dim % dtype_block_elements(gt_dt) == 0u)) &&
                           ((lat_dim & 31u) == 0u) && ((ff_dim & 3u) == 0u);
        const bool s2_q8 = is_q8_dt(dn_dt) && (ff_dim % dtype_block_elements(dn_dt) == 0u) &&
                           ((ff_dim & 31u) == 0u) && ((lat_dim & 3u) == 0u);
        const bool s1_f32x4 = !s1_q8 && is_f32x4_dt(up_dt) && (!is_gated || is_f32x4_dt(gt_dt)) && ((ff_dim & 3u) == 0u);
        const bool s2_f32x4 = !s2_q8 && is_f32x4_dt(dn_dt) && ((lat_dim & 3u) == 0u);

        MoeSpinGuard moe_spin(moe_pool, host_is_full_ram);

        if (s1_q8) {
            lat_q8.resize(static_cast<std::size_t>(seq_q) * nb_lat);
            for (uint32_t t = 0; t < seq_q; ++t) {
                quantize_row_q8_1(latent_host + static_cast<std::size_t>(t) * lat_dim,
                                  lat_q8.data() + static_cast<std::size_t>(t) * nb_lat, lat_dim);
            }
        }
        const BlockQ8_1* lat_q8_ptr = lat_q8.data();

        static thread_local std::vector<float> act_f32;
        act_f32.resize(static_cast<std::size_t>(n_host) * ff_dim);
        float* act_ptr = act_f32.data();
        BlockQ8_1* act_q8_ptr = nullptr;
        if (s2_q8) {
            act_q8.resize(static_cast<std::size_t>(n_host) * nb_ff);
            act_q8_ptr = act_q8.data();
        }

        const bool nvfp4_q8_fast = is_gated && gt_dt == DType::NVFP4 && up_dt == DType::NVFP4 &&
                                   dn_dt == DType::NVFP4 && (lat_dim & 63u) == 0u && (ff_dim & 63u) == 0u;
        if (nvfp4_q8_fast) {
            lat_q8.resize(static_cast<std::size_t>(seq_q) * nb_lat);
            for (uint32_t t = 0; t < seq_q; ++t) {
                quantize_row_q8_1(latent_host + static_cast<std::size_t>(t) * lat_dim,
                                  lat_q8.data() + static_cast<std::size_t>(t) * nb_lat, lat_dim);
            }
            const BlockQ8_1* nv_lat_q8 = lat_q8.data();
            act_q8.resize(static_cast<std::size_t>(n_host) * nb_ff);
            BlockQ8_1* nv_act_q8 = act_q8.data();
            const std::size_t total_blocks = static_cast<std::size_t>(n_host) * nb_ff;
            moe_pool.parallel_for(total_blocks, [&](std::size_t b, std::size_t e) {
                float tmp32[32];
                for (std::size_t bi = b; bi < e; ++bi) {
                    const uint32_t k = static_cast<uint32_t>(bi / nb_ff);
                    const uint32_t blk = static_cast<uint32_t>(bi % nb_ff);
                    const auto& hi = h_ptr[k];
                    const BlockQ8_1* xq = nv_lat_q8 + static_cast<std::size_t>(hi.tok) * nb_lat;
                    const uint8_t* g_base = hi.gate_ptr + static_cast<std::size_t>(blk * 32u) * gt_rb;
                    const uint8_t* u_base = hi.up_ptr   + static_cast<std::size_t>(blk * 32u) * up_rb;
                    for (uint32_t j = 0; j < 32u; j += 4u) {
                        const uint8_t* g0 = g_base + static_cast<std::size_t>(j) * gt_rb;
                        const uint8_t* u0 = u_base + static_cast<std::size_t>(j) * up_rb;
                        float g4[4], u4[4];
                        vec_dot_nvfp4_q8_1_x4(xq, g0, g0 + gt_rb, g0 + 2u * gt_rb, g0 + 3u * gt_rb, lat_dim, g4);
                        vec_dot_nvfp4_q8_1_x4(xq, u0, u0 + up_rb, u0 + 2u * up_rb, u0 + 3u * up_rb, lat_dim, u4);
                        for (uint32_t q = 0; q < 4u; ++q) {
                            const float gv = g4[q];
                            if (use_gelu) {
                                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                                tmp32[j + q] = 0.5f * gv * (1.0f + std::tanh(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv))) * u4[q];
                            } else {
                                tmp32[j + q] = (gv / (1.0f + std::exp(-gv))) * u4[q];
                            }
                        }
                    }
                    quantize_32_to_q8_1(tmp32, nv_act_q8[bi]);
                }
            });
            std::memset(host_out_ptr, 0, exp_bytes_tok);
            const uint32_t lat_groups = lat_dim >> 2u;
            moe_pool.parallel_for(lat_groups, [&](std::size_t bg, std::size_t eg) {
                for (uint32_t k = 0; k < n_host; ++k) {
                    const auto& hi = h_ptr[k];
                    const float w = hi.w;
                    const BlockQ8_1* aq = nv_act_q8 + static_cast<std::size_t>(k) * nb_ff;
                    float* dst_tok = host_out_ptr + static_cast<std::size_t>(hi.tok) * lat_dim;
                    for (std::size_t g = bg; g < eg; ++g) {
                        const std::size_t r = g << 2u;
                        const uint8_t* d0 = hi.dn_ptr + r * dn_rb;
                        float d4[4];
                        vec_dot_nvfp4_q8_1_x4(aq, d0, d0 + dn_rb, d0 + 2u * dn_rb, d0 + 3u * dn_rb, ff_dim, d4);
                        dst_tok[r + 0u] += w * d4[0];
                        dst_tok[r + 1u] += w * d4[1];
                        dst_tok[r + 2u] += w * d4[2];
                        dst_tok[r + 3u] += w * d4[3];
                    }
                }
            });
        } else {
        // Stage 1: 4-row blocked gate + up + activation (fused Q8_1 quantization when s2_q8!)
        if (s1_q8 || s1_f32x4) {
            const uint32_t ff_grp = ff_dim >> 2u;
            moe_pool.parallel_for(static_cast<std::size_t>(n_host) * ff_grp, [&](std::size_t b, std::size_t e) {
                for (std::size_t gi = b; gi < e; ++gi) {
                    const uint32_t k = static_cast<uint32_t>(gi / ff_grp);
                    const uint32_t r = static_cast<uint32_t>(gi % ff_grp) << 2u;
                    const auto& hi = h_ptr[k];
                    const uint8_t* u0 = hi.up_ptr + static_cast<std::size_t>(r) * up_rb;
                    float uv[4], gv[4];
                    if (s1_q8) {
                        const BlockQ8_1* xq = lat_q8_ptr + static_cast<std::size_t>(hi.tok) * nb_lat;
                        (void)vec_dot_q8_1_quant_x4_simd(up_dt, xq, u0, u0 + up_rb, u0 + 2 * up_rb, u0 + 3 * up_rb, lat_dim, uv);
                        if (is_gated) {
                            const uint8_t* g0 = hi.gate_ptr + static_cast<std::size_t>(r) * gt_rb;
                            (void)vec_dot_q8_1_quant_x4_simd(gt_dt, xq, g0, g0 + gt_rb, g0 + 2 * gt_rb, g0 + 3 * gt_rb, lat_dim, gv);
                        }
                    } else {
                        const float* xin = latent_host + static_cast<std::size_t>(hi.tok) * lat_dim;
                        (void)vec_dot_quant_f32_x4(up_dt, xin, u0, u0 + up_rb, u0 + 2 * up_rb, u0 + 3 * up_rb, lat_dim, uv);
                        if (is_gated) {
                            const uint8_t* g0 = hi.gate_ptr + static_cast<std::size_t>(r) * gt_rb;
                            (void)vec_dot_quant_f32_x4(gt_dt, xin, g0, g0 + gt_rb, g0 + 2 * gt_rb, g0 + 3 * gt_rb, lat_dim, gv);
                        }
                    }
                    float* dst = act_ptr + static_cast<std::size_t>(k) * ff_dim + r;
                    if (is_gated) {
                        for (int j = 0; j < 4; ++j) {
                            const float g = gv[j];
                            const float a_v = use_gelu
                                ? (0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))))
                                : (g / (1.0f + std::exp(-g)));
                            dst[j] = a_v * uv[j];
                        }
                    } else {
                        for (int j = 0; j < 4; ++j) dst[j] = apply_act(uv[j]);
                    }
                }
            });
        } else {
            moe_pool.parallel_for(static_cast<std::size_t>(n_host) * ff_dim, [&](std::size_t b, std::size_t e) {
                for (std::size_t idx = b; idx < e; ++idx) {
                    const uint32_t k = static_cast<uint32_t>(idx / ff_dim);
                    const uint32_t r = static_cast<uint32_t>(idx % ff_dim);
                    const auto& hi = h_ptr[k];
                    const float* xin = latent_host + static_cast<std::size_t>(hi.tok) * lat_dim;
                    const float u = vec_dot_quant_f32(up_dt, xin, hi.up_ptr + static_cast<std::size_t>(r) * up_rb, lat_dim);
                    if (is_gated) {
                        const float g = vec_dot_quant_f32(gt_dt, xin, hi.gate_ptr + static_cast<std::size_t>(r) * gt_rb, lat_dim);
                        float act_v;
                        if (use_gelu) {
                            constexpr float kSqrt2OverPi = 0.7978845608028654f;
                            act_v = 0.5f * g * (1.0f + std::tanh(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * u;
                        } else {
                            act_v = (g / (1.0f + std::exp(-g))) * u;
                        }
                        act_ptr[idx] = act_v;
                    } else {
                        act_ptr[idx] = apply_act(u);
                    }
                }
            });
        }

        if (s2_q8) {
            for (uint32_t k = 0; k < n_host; ++k) {
                quantize_row_q8_1(act_ptr + static_cast<std::size_t>(k) * ff_dim,
                                  act_q8_ptr + static_cast<std::size_t>(k) * nb_ff, ff_dim);
            }
        }

        // Stage 2: 4-row blocked weighted down projection across disjoint output rows (zero atomics!)
        std::memset(host_out_ptr, 0, exp_bytes_tok);
        if (s2_q8 || s2_f32x4) {
            const uint32_t lat_grp = lat_dim >> 2u;
            moe_pool.parallel_for(lat_grp, [&](std::size_t bg, std::size_t eg) {
                for (std::size_t g = bg; g < eg; ++g) {
                    const std::size_t r = g << 2u;
                    for (uint32_t k = 0; k < n_host; ++k) {
                        const auto& hi = h_ptr[k];
                        const uint8_t* d0 = hi.dn_ptr + r * dn_rb;
                        float dv[4];
                        if (s2_q8) {
                            (void)vec_dot_q8_1_quant_x4_simd(dn_dt, act_q8_ptr + static_cast<std::size_t>(k) * nb_ff,
                                                             d0, d0 + dn_rb, d0 + 2 * dn_rb, d0 + 3 * dn_rb, ff_dim, dv);
                        } else {
                            (void)vec_dot_quant_f32_x4(dn_dt, act_ptr + static_cast<std::size_t>(k) * ff_dim,
                                                       d0, d0 + dn_rb, d0 + 2 * dn_rb, d0 + 3 * dn_rb, ff_dim, dv);
                        }
                        float* dst = host_out_ptr + static_cast<std::size_t>(hi.tok) * lat_dim + r;
                        dst[0] += hi.w * dv[0];
                        dst[1] += hi.w * dv[1];
                        dst[2] += hi.w * dv[2];
                        dst[3] += hi.w * dv[3];
                    }
                }
            });
        } else {
            moe_pool.parallel_for(lat_dim, [&](std::size_t br, std::size_t er) {
                for (std::size_t r = br; r < er; ++r) {
                    for (uint32_t k = 0; k < n_host; ++k) {
                        const auto& hi = h_ptr[k];
                        const float dot = vec_dot_quant_f32(dn_dt, act_ptr + static_cast<std::size_t>(k) * ff_dim,
                                                            hi.dn_ptr + r * dn_rb, ff_dim);
                        host_out_ptr[static_cast<std::size_t>(hi.tok) * lat_dim + r] += hi.w * dot;
                    }
                }
            });
        }
        }
    } else if (n_host > 0u && !host_ran_on_gpu) {
        MoeSpinGuard moe_spin_mx(moe_pool, host_is_full_ram);
        lat_q8.resize(static_cast<std::size_t>(seq_q) * nb_lat);
        for (uint32_t t = 0; t < seq_q; ++t) {
            quantize_row_q8_1(latent_host + static_cast<std::size_t>(t) * lat_dim,
                              lat_q8.data() + static_cast<std::size_t>(t) * nb_lat, lat_dim);
        }
        const BlockQ8_1* lat_q8_ptr = lat_q8.data();
        const std::size_t up_rb = lw.host_moe_up_exps.row_bytes;
        const std::size_t dn_rb = lw.host_moe_down_exps.row_bytes;

        if (seq_q == 1u) {
            act_q8.resize(static_cast<std::size_t>(n_host) * nb_ff);
            BlockQ8_1* act_q8_ptr = act_q8.data();
            const HostDispatchItem* h_ptr = host_items.data();
            const std::size_t total_blocks = static_cast<std::size_t>(n_host) * nb_ff;

            moe_pool.parallel_for(total_blocks, [&](std::size_t b, std::size_t e) {
                float tmp32[32];
                for (std::size_t bi = b; bi < e; ++bi) {
                    const uint32_t k = static_cast<uint32_t>(bi / nb_ff);
                    const uint32_t blk = static_cast<uint32_t>(bi % nb_ff);
                    const uint8_t* exp_base = h_ptr[k].up_ptr + static_cast<std::size_t>(blk * 32u) * up_rb;
                    for (uint32_t j = 0; j < 32u; j += 4u) {
                        const uint8_t* r0 = exp_base + static_cast<std::size_t>(j) * up_rb;
                        const uint8_t* r1 = r0 + up_rb;
                        const uint8_t* r2 = r1 + up_rb;
                        const uint8_t* r3 = r2 + up_rb;
                        if (j + 4u < 32u) {
                            __builtin_prefetch(r0 + 4u * up_rb, 0, 1);
                            __builtin_prefetch(r2 + 4u * up_rb, 0, 1);
                        }
                        float v4[4];
                        vec_dot_mxfp4_q8_1_x4(lat_q8_ptr, r0, r1, r2, r3, lat_dim, v4);
                        tmp32[j + 0u] = apply_act(v4[0]);
                        tmp32[j + 1u] = apply_act(v4[1]);
                        tmp32[j + 2u] = apply_act(v4[2]);
                        tmp32[j + 3u] = apply_act(v4[3]);
                    }
                    quantize_32_to_q8_1(tmp32, act_q8_ptr[bi]);
                }
            });

            static thread_local std::vector<uint16_t> active_blks;
            static thread_local std::vector<uint32_t> active_cnt;
            active_blks.resize(static_cast<std::size_t>(n_host) * nb_ff);
            active_cnt.resize(n_host);
            for (uint32_t k = 0; k < n_host; ++k) {
                const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(k) * nb_ff;
                uint16_t* dst = active_blks.data() + static_cast<std::size_t>(k) * nb_ff;
                uint32_t cnt = 0;
                for (uint32_t blk = 0; blk < nb_ff; ++blk) {
                    if (aq[blk].d != 0.0f) dst[cnt++] = static_cast<uint16_t>(blk);
                }
                active_cnt[k] = cnt;
            }
            const uint16_t* active_blks_ptr = active_blks.data();
            const uint32_t* active_cnt_ptr = active_cnt.data();

            const uint32_t lat_groups = lat_dim >> 2u;
            moe_pool.parallel_for(lat_groups, [&](std::size_t bg, std::size_t eg) {
                std::memset(host_out_ptr + (bg << 2u), 0, ((eg - bg) << 2u) * sizeof(float));
                for (uint32_t k = 0; k < n_host; ++k) {
                    const uint32_t n_act = active_cnt_ptr[k];
                    if (n_act == 0u) continue;
                    const float w = h_ptr[k].w;
                    const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(k) * nb_ff;
                    const uint16_t* ab = active_blks_ptr + static_cast<std::size_t>(k) * nb_ff;
                    const uint8_t* dn_base = h_ptr[k].dn_ptr;
                    for (std::size_t g = bg; g < eg; ++g) {
                        const std::size_t r = g << 2u;
                        const uint8_t* r0 = dn_base + r * dn_rb;
                        const uint8_t* r1 = r0 + dn_rb;
                        const uint8_t* r2 = r1 + dn_rb;
                        const uint8_t* r3 = r2 + dn_rb;
                        if (g + 1u < eg) {
                            const uint8_t* nr0 = r0 + 4u * dn_rb;
                            __builtin_prefetch(nr0, 0, 1);
                            __builtin_prefetch(nr0 + 2u * dn_rb, 0, 1);
                        }
                        float d4[4];
                        vec_dot_mxfp4_q8_1_sparse_x4(aq, ab, n_act, r0, r1, r2, r3, d4);
                        host_out_ptr[r + 0u] += w * d4[0];
                        host_out_ptr[r + 1u] += w * d4[1];
                        host_out_ptr[r + 2u] += w * d4[2];
                        host_out_ptr[r + 3u] += w * d4[3];
                    }
                }
            });
            for (uint32_t r = lat_groups << 2u; r < lat_dim; ++r) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < n_host; ++k) {
                    const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(k) * nb_ff;
                    acc += h_ptr[k].w * vec_dot_mxfp4_q8_1(aq, h_ptr[k].dn_ptr + static_cast<std::size_t>(r) * dn_rb, ff_dim);
                }
                host_out_ptr[r] = acc;
            }
        } else {
            // Batched MTP verify & small prefill (seq_q > 1): zero-alloc CSR buckets + 4x4 AVX-VNNI + linear expert down_proj streaming!
            std::memset(host_out_ptr, 0, exp_bytes_tok);
            struct TokSlot { uint32_t tok; float w; uint32_t act_slot; };
            static thread_local std::vector<uint32_t> exp_cnt;
            static thread_local std::vector<uint32_t> exp_off;
            static thread_local std::vector<uint32_t> exp_cur;
            static thread_local std::vector<const uint8_t*> exp_up_ptr;
            static thread_local std::vector<const uint8_t*> exp_dn_ptr;
            static thread_local std::vector<uint32_t> active_eids;
            static thread_local std::vector<TokSlot> csr_items;
            exp_cnt.assign(E, 0u);
            exp_up_ptr.resize(E);
            exp_dn_ptr.resize(E);
            active_eids.clear();
            for (const auto& hi : host_items) {
                if (exp_cnt[hi.eid] == 0u) {
                    active_eids.push_back(hi.eid);
                    exp_up_ptr[hi.eid] = hi.up_ptr;
                    exp_dn_ptr[hi.eid] = hi.dn_ptr;
                }
                ++exp_cnt[hi.eid];
            }
            const std::size_t n_active_eids = active_eids.size();
            exp_off.resize(n_active_eids + 1u);
            exp_cur.resize(n_active_eids);
            static thread_local std::vector<uint32_t> eid_to_idx;
            eid_to_idx.resize(E);
            uint32_t total_pairs = 0u;
            for (std::size_t ai = 0u; ai < n_active_eids; ++ai) {
                const uint32_t eid = active_eids[ai];
                eid_to_idx[eid] = static_cast<uint32_t>(ai);
                exp_off[ai] = total_pairs;
                exp_cur[ai] = total_pairs;
                total_pairs += exp_cnt[eid];
            }
            exp_off[n_active_eids] = total_pairs;
            csr_items.resize(total_pairs);
            uint32_t slot_seq = 0u;
            for (const auto& hi : host_items) {
                const uint32_t ai = eid_to_idx[hi.eid];
                csr_items[exp_cur[ai]++] = {hi.tok, hi.w, slot_seq++};
            }

            act_q8.resize(static_cast<std::size_t>(total_pairs) * nb_ff);
            BlockQ8_1* act_q8_ptr = act_q8.data();
            const TokSlot* csr_ptr = csr_items.data();
            const uint32_t* active_eids_ptr = active_eids.data();
            const uint32_t* exp_off_ptr = exp_off.data();
            const uint8_t* const* exp_up_p = exp_up_ptr.data();
            const uint8_t* const* exp_dn_p = exp_dn_ptr.data();

            moe_pool.parallel_for(n_active_eids * nb_ff, [&](std::size_t b, std::size_t e) {
                thread_local std::vector<float> tmp32;
                for (std::size_t task = b; task < e; ++task) {
                    const uint32_t ai  = static_cast<uint32_t>(task / nb_ff);
                    const uint32_t eid = active_eids_ptr[ai];
                    const uint32_t blk = static_cast<uint32_t>(task % nb_ff);
                    const uint32_t beg = exp_off_ptr[ai];
                    const uint32_t B   = exp_off_ptr[ai + 1u] - beg;
                    const TokSlot* batch = csr_ptr + beg;
                    tmp32.resize(static_cast<std::size_t>(B) * 32u);
                    const uint8_t* blk_base = exp_up_p[eid] + static_cast<std::size_t>(blk * 32u) * up_rb;
                    for (uint32_t j = 0u; j < 32u; j += 4u) {
                        const uint8_t* r0 = blk_base + static_cast<std::size_t>(j) * up_rb;
                        const uint8_t* r1 = r0 + up_rb;
                        const uint8_t* r2 = r1 + up_rb;
                        const uint8_t* r3 = r2 + up_rb;
                        if (j + 4u < 32u) {
                            __builtin_prefetch(r0 + 4u * up_rb, 0, 1);
                            __builtin_prefetch(r2 + 4u * up_rb, 0, 1);
                        }
                        if (B == 1u) {
                            float v4[4];
                            vec_dot_mxfp4_q8_1_x4(
                                lat_q8_ptr + static_cast<std::size_t>(batch[0].tok) * nb_lat,
                                r0, r1, r2, r3, lat_dim, v4);
                            float* dst = tmp32.data() + j;
                            dst[0] = apply_act(v4[0]); dst[1] = apply_act(v4[1]);
                            dst[2] = apply_act(v4[2]); dst[3] = apply_act(v4[3]);
                        } else {
                            for (uint32_t bi0 = 0u; bi0 < B; bi0 += 4u) {
                                const uint32_t mc = std::min<uint32_t>(4u, B - bi0);
                                const BlockQ8_1* x_ptrs[4];
                                for (uint32_t m = 0u; m < mc; ++m) {
                                    x_ptrs[m] = lat_q8_ptr + static_cast<std::size_t>(batch[bi0 + m].tok) * nb_lat;
                                }
                                float v44[4][4];
                                vec_dot_mxfp4_q8_1_4x4(x_ptrs, mc, r0, r1, r2, r3, lat_dim, v44);
                                for (uint32_t m = 0u; m < mc; ++m) {
                                    float* dst = tmp32.data() + static_cast<std::size_t>(bi0 + m) * 32u + j;
                                    dst[0] = apply_act(v44[m][0]); dst[1] = apply_act(v44[m][1]);
                                    dst[2] = apply_act(v44[m][2]); dst[3] = apply_act(v44[m][3]);
                                }
                            }
                        }
                    }
                    for (uint32_t bi = 0u; bi < B; ++bi) {
                        quantize_32_to_q8_1(tmp32.data() + static_cast<std::size_t>(bi) * 32u,
                                            act_q8_ptr[static_cast<std::size_t>(batch[bi].act_slot) * nb_ff + blk]);
                    }
                }
            });

            static thread_local std::vector<uint16_t> active_blks;
            static thread_local std::vector<uint32_t> active_cnt;
            active_blks.resize(static_cast<std::size_t>(total_pairs) * nb_ff);
            active_cnt.resize(total_pairs);
            for (uint32_t p = 0u; p < total_pairs; ++p) {
                const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(p) * nb_ff;
                uint16_t* dst = active_blks.data() + static_cast<std::size_t>(p) * nb_ff;
                uint32_t cnt = 0u;
                for (uint32_t blk = 0u; blk < nb_ff; ++blk) {
                    if (aq[blk].d != 0.0f) dst[cnt++] = static_cast<uint16_t>(blk);
                }
                active_cnt[p] = cnt;
            }
            const uint16_t* active_blks_ptr = active_blks.data();
            const uint32_t* active_cnt_ptr = active_cnt.data();

            // Outer loop over expert eid inside each thread's disjoint [bg, eg) slice streams linearly
            // through each expert's down_proj matrix (zero atomics + full HW prefetch + 4x4 weight reuse!).
            const uint32_t lat_groups = lat_dim >> 2u;
            moe_pool.parallel_for(lat_groups, [&](std::size_t bg, std::size_t eg) {
                for (std::size_t ai = 0u; ai < n_active_eids; ++ai) {
                    const uint32_t eid = active_eids_ptr[ai];
                    const uint32_t beg = exp_off_ptr[ai];
                    const uint32_t B   = exp_off_ptr[ai + 1u] - beg;
                    const TokSlot* batch = csr_ptr + beg;
                    const uint8_t* dn_base = exp_dn_p[eid];
                    if (B == 1u) {
                        const uint32_t n_act = active_cnt_ptr[batch[0].act_slot];
                        if (n_act == 0u) continue;
                        const BlockQ8_1* aq = act_q8_ptr + static_cast<std::size_t>(batch[0].act_slot) * nb_ff;
                        const uint16_t* ab = active_blks_ptr + static_cast<std::size_t>(batch[0].act_slot) * nb_ff;
                        const float w = batch[0].w;
                        float* tok_out = host_out_ptr + static_cast<std::size_t>(batch[0].tok) * lat_dim;
                        for (std::size_t g = bg; g < eg; ++g) {
                            const std::size_t r = g << 2u;
                            const uint8_t* r0 = dn_base + r * dn_rb;
                            if (g + 1u < eg) {
                                __builtin_prefetch(r0 + 4u * dn_rb, 0, 1);
                                __builtin_prefetch(r0 + 6u * dn_rb, 0, 1);
                            }
                            float d4[4];
                            vec_dot_mxfp4_q8_1_sparse_x4(aq, ab, n_act, r0, r0 + dn_rb, r0 + 2u * dn_rb, r0 + 3u * dn_rb, d4);
                            tok_out[r + 0u] += w * d4[0];
                            tok_out[r + 1u] += w * d4[1];
                            tok_out[r + 2u] += w * d4[2];
                            tok_out[r + 3u] += w * d4[3];
                        }
                    } else {
                        for (std::size_t g = bg; g < eg; ++g) {
                            const std::size_t r = g << 2u;
                            const uint8_t* r0 = dn_base + r * dn_rb;
                            const uint8_t* r1 = r0 + dn_rb;
                            const uint8_t* r2 = r1 + dn_rb;
                            const uint8_t* r3 = r2 + dn_rb;
                            if (g + 1u < eg) {
                                __builtin_prefetch(r0 + 4u * dn_rb, 0, 1);
                                __builtin_prefetch(r2 + 4u * dn_rb, 0, 1);
                            }
                            for (uint32_t bi0 = 0u; bi0 < B; bi0 += 4u) {
                                const uint32_t mc = std::min<uint32_t>(4u, B - bi0);
                                const BlockQ8_1* a_ptrs[4];
                                for (uint32_t m = 0u; m < mc; ++m) {
                                    a_ptrs[m] = act_q8_ptr + static_cast<std::size_t>(batch[bi0 + m].act_slot) * nb_ff;
                                }
                                float d44[4][4];
                                vec_dot_mxfp4_q8_1_4x4(a_ptrs, mc, r0, r1, r2, r3, ff_dim, d44);
                                for (uint32_t m = 0u; m < mc; ++m) {
                                    const float w = batch[bi0 + m].w;
                                    float* dst = host_out_ptr + static_cast<std::size_t>(batch[bi0 + m].tok) * lat_dim + r;
                                    dst[0] += w * d44[m][0];
                                    dst[1] += w * d44[m][1];
                                    dst[2] += w * d44[m][2];
                                    dst[3] += w * d44[m][3];
                                }
                            }
                        }
                    }
                }
            });
        }
    }

    if (ram_read_lock.owns_lock()) ram_read_lock.unlock();
    if (profile_moe_) { prof_cpu_ms_ += prof_t.elapsed_ms(); prof_t.reset(); }

    // 5. Combine Tier 1 (GPU) + Tier 2/3 (Host) partial outputs (zero upload & zero add on 100% VRAM hit or GPU-streamed prefill!).
    if (!host_ran_on_gpu) {
        if (!gpu_launched) {
            if (!(st = fdev.copy_to_device(exp_out_buf, 0, host_out_ptr, exp_bytes_tok))) return st;
        } else if (n_host > 0u) {
            auto hp_or = ensure_scratch(fdev, fsc.moe_host_part, exp_bytes_tok);
            if (!hp_or) return hp_or.status();
            if (!(st = fdev.copy_to_device(**hp_or, 0, host_out_ptr, exp_bytes_tok))) return st;
            if (!(st = fdev.op_add(fs, exp_out_buf, **hp_or, exp_out_buf, {.count = seq_q * lat_dim}))) return st;
        }
    }
    if (profile_moe_) { prof_comb_ms_ += prof_t.elapsed_ms(); prof_t.reset(); }

    // 6. Strict 3-tier promotion pass: always record LFU heat (even during GPU-streamed prefill!),
    //    and enqueue background promotions on decode (skipping bg DMA contention during large streamed prefill!).
    if (n_host > 0u && (use_gpu_cache || use_ram_cache)) {
        struct MissRank {
            uint32_t eid;
            uint32_t count;
            float sum_w;
            bool from_nvme;
            const uint8_t* gate_ptr;
            const uint8_t* up_ptr;
            const uint8_t* dn_ptr;
        };
        static thread_local std::vector<MissRank> ranked;
        ranked.clear();
        for (const auto& hi : host_items) {
            bool found = false;
            for (auto& mr : ranked) {
                if (mr.eid == hi.eid) {
                    ++mr.count;
                    mr.sum_w += hi.w;
                    found = true;
                    break;
                }
            }
            if (!found) {
                ranked.push_back({hi.eid, 1u, hi.w, hi.from_nvme, hi.gate_ptr, hi.up_ptr, hi.dn_ptr});
            }
        }
        if (use_gpu_cache) {
            for (const auto& mr : ranked) {
                gc_ptr->hit_counts[static_cast<std::size_t>(layer_idx) * E + mr.eid] += mr.count;
            }
        }
        if (!host_ran_on_gpu) {
            std::sort(ranked.begin(), ranked.end(), [](const MissRank& a, const MissRank& b) {
                if (a.count != b.count) return a.count > b.count;
                return a.sum_w > b.sum_w;
            });

            const uint32_t max_vram_promos = use_gpu_cache
                ? ((gpu_exp_cache_.used < gpu_exp_cache_.capacity)
                       ? (seq_q > 1u ? 12u : 4u)
                       : (seq_q > 1u ? 8u : 4u))
                : 0u;
            const uint32_t max_ram_caches = (seq_q > 1u) ? 16u : 4u;
            uint32_t vram_promos = 0u;
            uint32_t ram_caches = 0u;
            for (const auto& mr : ranked) {
                bool queued_vram = false;
                if (vram_promos < max_vram_promos && (seq_q == 1u || mr.count >= 4u)) {
                    Timer pt;
                    enqueue_gpu_expert(layer_idx, mr.eid,
                                       is_gated ? (lw.host_moe_gate_exps.data + static_cast<std::size_t>(mr.eid) * lw.host_moe_gate_exps.exp_bytes) : nullptr,
                                       lw.host_moe_up_exps.data + static_cast<std::size_t>(mr.eid) * lw.host_moe_up_exps.exp_bytes,
                                       lw.host_moe_down_exps.data + static_cast<std::size_t>(mr.eid) * lw.host_moe_down_exps.exp_bytes);
                    if (profile_moe_) prof_vpromo_ms_ += pt.elapsed_ms();
                    queued_vram = true;
                    ++vram_promos;
                }
                if (!queued_vram && mr.from_nvme && use_ram_cache && ram_caches < max_ram_caches) {
                    const uint32_t heat = use_gpu_cache
                                              ? gpu_exp_cache_.hit_counts[static_cast<std::size_t>(layer_idx) * E + mr.eid]
                                              : mr.count;
                    if (heat >= 2u) {
                        Timer rt;
                        enqueue_ram_expert(layer_idx, mr.eid, mr.gate_ptr, mr.up_ptr, mr.dn_ptr);
                        ++ram_caches;
                        if (profile_moe_) prof_rcache_ms_ += rt.elapsed_ms();
                    }
                }
            }
        }
    }

    return Status::ok();
}

} // namespace si
