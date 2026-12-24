#include "core/thread_pool.h"

#include <algorithm>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SI_CPU_PAUSE() _mm_pause()
#elif defined(__aarch64__)
#define SI_CPU_PAUSE() __asm__ __volatile__("yield")
#else
#define SI_CPU_PAUSE() std::this_thread::yield()
#endif

namespace si {

ThreadPool::ThreadPool(std::size_t num_threads) {
    if (num_threads == 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        num_threads_ = hw > 0 ? static_cast<std::size_t>(hw) : 1;
    } else {
        num_threads_ = num_threads;
    }

    if (num_threads_ > 1) {
        workers_.reserve(num_threads_ - 1);
        for (std::size_t i = 1; i < num_threads_; ++i) {
            workers_.emplace_back([this, i] { worker_loop(i); });
        }
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_.store(true, std::memory_order_seq_cst);
        generation_.fetch_add(1, std::memory_order_seq_cst);
    }
    cv_work_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void ThreadPool::parallel_for(std::size_t count,
                              const std::function<void(std::size_t, std::size_t)>& fn) {
    if (count == 0) return;
    if (num_threads_ <= 1 || count == 1) {
        fn(0, count);
        return;
    }

    const std::size_t participants = std::min(num_threads_, count);
    if (participants <= 1) {
        fn(0, count);
        return;
    }

    std::lock_guard<std::mutex> call_lock(call_mutex_);
    current_count_ = count;
    // Dynamic work-stealing tile size: ~4 tiles per thread keeps hybrid P-cores/E-cores
    // perfectly load-balanced and hides page-fault stalls without atomic contention.
    current_tile_ = std::max<std::size_t>(1u, count / (participants * 4u));
    next_item_.store(0, std::memory_order_relaxed);
    current_fn_ = &fn;
    remaining_.store(workers_.size(), std::memory_order_release);
    // seq_cst release pairs with workers' seq_cst n_sleeping_ increment before condvar check.
    generation_.fetch_add(1, std::memory_order_seq_cst);
    if (n_sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lock(mutex_);
        cv_work_.notify_all();
    }

    // Calling thread steals tiles alongside workers until all items are claimed.
    const std::size_t tile = current_tile_;
    while (true) {
        const std::size_t begin = next_item_.fetch_add(tile, std::memory_order_relaxed);
        if (begin >= count) break;
        const std::size_t end = std::min(count, begin + tile);
        fn(begin, end);
    }

    uint32_t spin = 0;
    while (remaining_.load(std::memory_order_acquire) != 0) {
        if (++spin < 4096u) {
            SI_CPU_PAUSE();
        } else {
            std::this_thread::yield();
        }
    }
    current_fn_ = nullptr;
}

void ThreadPool::worker_loop(std::size_t /*worker_idx*/) {
    uint64_t seen_gen = 0;
    while (true) {
        // Hybrid spin-then-sleep: brief active spin bridges Stage 1 -> Stage 2 barriers
        // without burning CPU cycles during GPU execution or page faults.
        uint64_t cur_gen = generation_.load(std::memory_order_acquire);
        uint32_t spins = 0;
        while (cur_gen == seen_gen && !stop_.load(std::memory_order_acquire) && spins < 12000u) {
            SI_CPU_PAUSE();
            ++spins;
            cur_gen = generation_.load(std::memory_order_acquire);
        }

        if (cur_gen == seen_gen && !stop_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lock(mutex_);
            n_sleeping_.fetch_add(1, std::memory_order_seq_cst);
            cv_work_.wait(lock, [this, seen_gen] {
                return stop_.load(std::memory_order_acquire) ||
                       generation_.load(std::memory_order_seq_cst) != seen_gen;
            });
            n_sleeping_.fetch_sub(1, std::memory_order_seq_cst);
            cur_gen = generation_.load(std::memory_order_acquire);
        }

        if (stop_.load(std::memory_order_acquire)) return;
        seen_gen = cur_gen;

        const auto* fn = current_fn_;
        const std::size_t count = current_count_;
        const std::size_t tile = current_tile_;
        if (fn && count > 0) {
            while (true) {
                const std::size_t begin = next_item_.fetch_add(tile, std::memory_order_relaxed);
                if (begin >= count) break;
                const std::size_t end = std::min(count, begin + tile);
                (*fn)(begin, end);
            }
        }
        remaining_.fetch_sub(1, std::memory_order_release);
    }
}

} // namespace si
