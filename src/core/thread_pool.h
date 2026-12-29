#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace si {

class ThreadPool {
public:
    explicit ThreadPool(std::size_t num_threads = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Detects physical CPU cores (avoiding SMT contention on AVX-512/VNNI pipelines),
    // overridable via SI_CPU_THREADS.
    static std::size_t physical_core_count() noexcept;

    std::size_t num_threads() const noexcept { return num_threads_; }
    // Retained for ABI/caller compatibility; pool uses lock-free event waits (no busy-spin).
    void set_active_spin(bool on) noexcept;

    // Executes fn(begin, end) across parallel chunks covering [0, count).
    void parallel_for(std::size_t count, const std::function<void(std::size_t, std::size_t)>& fn);
    // Same as parallel_for, capped to at most max_threads active CPU threads (0 => all threads).
    void parallel_for_capped(std::size_t count, uint32_t max_threads,
                             const std::function<void(std::size_t, std::size_t)>& fn);
    // Static contiguous partition across all workers (0 atomic contention for low-latency CPU tail).
    void parallel_for_static(std::size_t count, const std::function<void(std::size_t, std::size_t)>& fn);

private:
    void worker_loop(std::size_t worker_idx);
    void drain_guided(const std::function<void(std::size_t, std::size_t)>& fn,
                      std::size_t count, std::size_t guided_div);
    void wait_for_workers();

    std::size_t num_threads_ = 1;
    std::vector<std::thread> workers_;

    std::mutex call_mutex_;
    // Cache-line isolated lock-free event-driven state (C++20 std::atomic::wait -> Linux futex,
    // zero busy-spin so idle CPU threads draw 0W and preserve shared APU power budget).
    alignas(64) std::atomic<uint32_t> generation_{0};
    alignas(64) std::atomic<uint32_t> remaining_{0};
    alignas(64) std::atomic<std::size_t> next_item_{0};
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<bool> active_spin_{false};
    alignas(64) std::atomic<uint32_t> sleeping_workers_{0};
    alignas(64) std::atomic<bool> caller_waiting_{false};

    std::size_t current_count_ = 0;
    std::size_t current_guided_div_ = 4;
    bool current_static_ = false;
    std::size_t active_worker_cap_ = 0;
    const std::function<void(std::size_t, std::size_t)>* current_fn_ = nullptr;
};

} // namespace si
