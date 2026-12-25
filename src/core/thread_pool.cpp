#include "core/thread_pool.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <utility>

namespace si {

namespace {

std::size_t detect_physical_cores() noexcept {
    // Allow explicit override via SMOOTHINFER_CPU_THREADS.
    if (const char* env = std::getenv("SMOOTHINFER_CPU_THREADS"); env && env[0]) {
        const int v = std::atoi(env);
        if (v > 0) return static_cast<std::size_t>(v);
    }
#if defined(__linux__)
    // Count unique (physical_package_id, core_id) pairs so AVX-512 / VNNI workloads
    // run 1 thread per physical core without SMT execution-port or L1/L2 thrashing.
    std::set<std::pair<int, int>> cores;
    std::error_code ec;
    const std::filesystem::path cpu_root("/sys/devices/system/cpu");
    if (std::filesystem::exists(cpu_root, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(cpu_root, ec)) {
            const std::string name = entry.path().filename().string();
            if (name.size() <= 3 || name.compare(0, 3, "cpu") != 0 ||
                !std::isdigit(static_cast<unsigned char>(name[3]))) {
                continue;
            }
            const auto topo = entry.path() / "topology";
            std::ifstream f_core(topo / "core_id");
            std::ifstream f_pkg(topo / "physical_package_id");
            int core_id = -1, pkg_id = 0;
            if (f_core >> core_id) {
                (void)(f_pkg >> pkg_id);
                cores.emplace(pkg_id, core_id);
            }
        }
    }
    if (!cores.empty()) return cores.size();
#endif
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<std::size_t>(hw) : 1;
}

} // namespace

ThreadPool::ThreadPool(std::size_t num_threads) {
    if (num_threads == 0) {
        num_threads_ = detect_physical_cores();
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

void ThreadPool::set_active_spin(bool /*on*/) noexcept {
    // Event-driven futex wait (std::atomic::wait) avoids busy-spinning so CPU threads
    // never burn shared APU TDP/thermal headroom while idle or while iGPU/NPU runs.
}

ThreadPool::~ThreadPool() {
    stop_.store(true, std::memory_order_release);
    generation_.fetch_add(1u, std::memory_order_release);
    generation_.notify_all();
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
    current_static_ = false;
    // Dynamic work-stealing tile size: ~4 tiles per thread keeps hybrid P-cores/E-cores
    // balanced and hides page-fault stalls without atomic contention.
    current_tile_ = std::max<std::size_t>(1u, count / (participants * 4u));
    next_item_.store(0, std::memory_order_relaxed);
    current_fn_ = &fn;
    remaining_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);
    generation_.fetch_add(1u, std::memory_order_release);
    generation_.notify_all();

    // Calling thread steals tiles alongside workers until all items are claimed.
    const std::size_t tile = current_tile_;
    while (true) {
        const std::size_t begin = next_item_.fetch_add(tile, std::memory_order_relaxed);
        if (begin >= count) break;
        const std::size_t end = std::min(count, begin + tile);
        fn(begin, end);
    }

    // Event-driven wait on completion (zero busy-spin; fast-paths without syscall if already 0).
    for (uint32_t rem = remaining_.load(std::memory_order_acquire);
         rem != 0u;
         rem = remaining_.load(std::memory_order_acquire)) {
        remaining_.wait(rem, std::memory_order_acquire);
    }
    current_fn_ = nullptr;
}

void ThreadPool::parallel_for_static(std::size_t count,
                                     const std::function<void(std::size_t, std::size_t)>& fn) {
    if (count == 0) return;
    if (num_threads_ <= 1 || count == 1) {
        fn(0, count);
        return;
    }
    std::lock_guard<std::mutex> call_lock(call_mutex_);
    current_count_ = count;
    current_static_ = true;
    current_fn_ = &fn;
    remaining_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);
    generation_.fetch_add(1u, std::memory_order_release);
    generation_.notify_all();

    // Thread 0 owns chunk 0.
    const std::size_t b0 = 0;
    const std::size_t e0 = count / num_threads_;
    if (b0 < e0) fn(b0, e0);

    for (uint32_t rem = remaining_.load(std::memory_order_acquire);
         rem != 0u;
         rem = remaining_.load(std::memory_order_acquire)) {
        remaining_.wait(rem, std::memory_order_acquire);
    }
    current_fn_ = nullptr;
}

void ThreadPool::worker_loop(std::size_t worker_idx) {
    uint32_t seen_gen = 0u;
    while (true) {
        generation_.wait(seen_gen, std::memory_order_acquire);
        if (stop_.load(std::memory_order_acquire)) return;
        seen_gen = generation_.load(std::memory_order_acquire);

        const auto* fn = current_fn_;
        const std::size_t count = current_count_;
        const std::size_t tile = current_tile_;
        if (fn && count > 0) {
            if (current_static_) {
                const std::size_t begin = (count * worker_idx) / num_threads_;
                const std::size_t end   = (count * (worker_idx + 1u)) / num_threads_;
                if (begin < end) (*fn)(begin, end);
            } else {
                while (true) {
                    const std::size_t begin = next_item_.fetch_add(tile, std::memory_order_relaxed);
                    if (begin >= count) break;
                    const std::size_t end = std::min(count, begin + tile);
                    (*fn)(begin, end);
                }
            }
        }
        if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            remaining_.notify_one();
        }
    }
}

} // namespace si
