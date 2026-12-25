#include "core/thread_pool.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <utility>

namespace si {

std::size_t ThreadPool::physical_core_count() noexcept {
    if (const char* env = std::getenv("SI_CPU_THREADS"); env && env[0]) {
        const long val = std::strtol(env, nullptr, 10);
        if (val > 0 && val <= 1024) {
            return static_cast<std::size_t>(val);
        }
    }

#if defined(__linux__)
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path cpu_root("/sys/devices/system/cpu");
    if (fs::exists(cpu_root, ec) && fs::is_directory(cpu_root, ec)) {
        std::set<std::pair<int, int>> unique_cores;
        for (const auto& entry : fs::directory_iterator(cpu_root, ec)) {
            const std::string name = entry.path().filename().string();
            if (name.size() <= 3 || name.compare(0, 3, "cpu") != 0 ||
                name[3] < '0' || name[3] > '9') {
                continue;
            }
            const fs::path topo = entry.path() / "topology";
            std::ifstream f_pkg(topo / "physical_package_id");
            std::ifstream f_core(topo / "core_id");
            int pkg = 0;
            int core = -1;
            if ((f_pkg >> pkg) && (f_core >> core) && core >= 0) {
                unique_cores.emplace(pkg, core);
            }
        }
        if (!unique_cores.empty()) {
            return unique_cores.size();
        }
    }
#endif

    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<std::size_t>(hw) : 1u;
}

ThreadPool::ThreadPool(std::size_t num_threads) {
    if (num_threads == 0) {
        num_threads_ = physical_core_count();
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
    stop_.store(true, std::memory_order_release);
    generation_.fetch_add(1u, std::memory_order_acq_rel);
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
    // Dynamic work-stealing tile size: ~4 tiles per participating core balances
    // memory/compute latency without excessive atomic fetch_add contention.
    current_tile_ = std::max<std::size_t>(1u, count / (participants * 4u));
    next_item_.store(0, std::memory_order_relaxed);
    current_fn_ = &fn;
    remaining_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);

    // Lock-free event wake via C++20 atomic::notify_all (Linux futex, zero busy-spin).
    generation_.fetch_add(1u, std::memory_order_acq_rel);
    generation_.notify_all();

    // Calling thread steals tiles alongside workers until all items are claimed.
    const std::size_t tile = current_tile_;
    while (true) {
        const std::size_t begin = next_item_.fetch_add(tile, std::memory_order_relaxed);
        if (begin >= count) break;
        const std::size_t end = std::min(count, begin + tile);
        fn(begin, end);
    }

    // Event-driven join: if workers already finished, zero syscalls; otherwise futex-wait (0W).
    uint32_t rem = remaining_.load(std::memory_order_acquire);
    while (rem != 0u) {
        remaining_.wait(rem, std::memory_order_acquire);
        rem = remaining_.load(std::memory_order_acquire);
    }
    current_fn_ = nullptr;
}

void ThreadPool::worker_loop(std::size_t /*worker_idx*/) {
    uint32_t seen_gen = 0;
    while (true) {
        generation_.wait(seen_gen, std::memory_order_acquire);
        const uint32_t cur_gen = generation_.load(std::memory_order_acquire);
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
        if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            remaining_.notify_one();
        }
    }
}

} // namespace si
