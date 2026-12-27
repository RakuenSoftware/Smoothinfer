#include "core/thread_pool.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <utility>
#if defined(__linux__)
#include <sched.h>
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

namespace si {

std::size_t ThreadPool::physical_core_count() noexcept {
    if (const char* env = std::getenv("SI_CPU_THREADS"); env && env[0]) {
        const long val = std::strtol(env, nullptr, 10);
        if (val > 0 && val <= 1024) {
            return static_cast<std::size_t>(val);
        }
    }
    if (const char* env = std::getenv("SMOOTHINFER_CPU_THREADS"); env && env[0]) {
        const long val = std::strtol(env, nullptr, 10);
        if (val > 0 && val <= 1024) {
            return static_cast<std::size_t>(val);
        }
    }

#if defined(__linux__)
    namespace fs = std::filesystem;
    std::error_code ec;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    const bool has_aff = (::sched_getaffinity(0, sizeof(cpuset), &cpuset) == 0);
    std::size_t avail_cap = 0u;
    if (has_aff) {
        const int cnt = CPU_COUNT(&cpuset);
        if (cnt > 0) avail_cap = static_cast<std::size_t>(cnt);
    }
    // Check Linux cgroup v2 (/sys/fs/cgroup/cpu.max) and v1 (cpu.cfs_quota_us / cpu.cfs_period_us)
    // so containers (LXC/Docker/K8s) never oversubscribe spinning worker pools beyond their vCPU quota.
    {
        std::ifstream f_v2("/sys/fs/cgroup/cpu.max");
        std::string quota_s;
        long long period_us = 0;
        if ((f_v2 >> quota_s >> period_us) && quota_s != "max" && period_us > 0) {
            try {
                const long long quota_us = std::stoll(quota_s);
                if (quota_us > 0) {
                    const std::size_t cg = static_cast<std::size_t>(std::max<long long>(1, (quota_us + period_us - 1) / period_us));
                    avail_cap = (avail_cap > 0u) ? std::min(avail_cap, cg) : cg;
                }
            } catch (...) {}
        } else {
            std::ifstream fq("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
            std::ifstream fp("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
            long long quota_us = -1, p_us = 0;
            if ((fq >> quota_us) && (fp >> p_us) && quota_us > 0 && p_us > 0) {
                const std::size_t cg = static_cast<std::size_t>(std::max<long long>(1, (quota_us + p_us - 1) / p_us));
                avail_cap = (avail_cap > 0u) ? std::min(avail_cap, cg) : cg;
            }
        }
    }
    const fs::path cpu_root("/sys/devices/system/cpu");
    if (fs::exists(cpu_root, ec) && fs::is_directory(cpu_root, ec)) {
        std::set<std::pair<int, int>> unique_cores;
        for (const auto& entry : fs::directory_iterator(cpu_root, ec)) {
            const std::string name = entry.path().filename().string();
            if (name.size() <= 3 || name.compare(0, 3, "cpu") != 0 ||
                !std::isdigit(static_cast<unsigned char>(name[3]))) {
                continue;
            }
            const int cpu_id = std::atoi(name.c_str() + 3);
            if (has_aff && (cpu_id < 0 || cpu_id >= CPU_SETSIZE || !CPU_ISSET(cpu_id, &cpuset))) {
                continue;
            }
            const fs::path topo = entry.path() / "topology";
            std::ifstream f_pkg(topo / "physical_package_id");
            std::ifstream f_core(topo / "core_id");
            int pkg = 0;
            int core = -1;
            if ((f_core >> core) && core >= 0) {
                (void)(f_pkg >> pkg);
                unique_cores.emplace(pkg, core);
            }
        }
        if (!unique_cores.empty()) {
            const std::size_t phys = unique_cores.size();
            return (avail_cap > 0u) ? std::min(phys, avail_cap) : phys;
        }
    }
    if (avail_cap > 0u) return avail_cap;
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

static inline void thread_pool_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

void ThreadPool::set_active_spin(bool on) noexcept {
    // Opt-in bounded active-spin used ONLY by discrete-GPU CPU-tail pools during active
    // decode steps (cleared immediately on step end so idle CPU usage stays 0%).
    active_spin_.store(on, std::memory_order_release);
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
    parallel_for_capped(count, 0u, fn);
}

void ThreadPool::parallel_for_capped(std::size_t count, uint32_t max_threads,
                                     const std::function<void(std::size_t, std::size_t)>& fn) {
    if (count == 0) return;
    const std::size_t participants = (max_threads > 0u && max_threads < num_threads_)
                                         ? static_cast<std::size_t>(max_threads)
                                         : num_threads_;
    if (participants <= 1 || count == 1) {
        fn(0, count);
        return;
    }

    std::lock_guard<std::mutex> call_lock(call_mutex_);
    current_count_ = count;
    current_static_ = false;
    active_worker_cap_ = participants - 1u;
    // Dynamic work-stealing tile size: ~4 tiles per participating core balances
    // memory/compute latency without excessive atomic fetch_add contention.
    current_tile_ = std::max<std::size_t>(1u, count / (participants * 4u));
    next_item_.store(0, std::memory_order_relaxed);
    current_fn_ = &fn;
    remaining_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);

    // Dekker seq_cst wake: only invoke futex_wake if any worker actually entered wait.
    generation_.fetch_add(1u, std::memory_order_seq_cst);
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0u) {
        generation_.notify_all();
    }

    // Calling thread steals tiles alongside workers until all items are claimed.
    while (true) {
        const std::size_t begin = next_item_.fetch_add(current_tile_, std::memory_order_relaxed);
        if (begin >= count) break;
        const std::size_t end = std::min(count, begin + current_tile_);
        fn(begin, end);
    }

    // Event-driven join with optional short active-spin + Dekker seq_cst guard.
    uint32_t rem = remaining_.load(std::memory_order_acquire);
    if (rem != 0u && active_spin_.load(std::memory_order_relaxed)) {
        for (uint32_t sp = 0u; sp < 65536u && rem != 0u; ++sp) {
            thread_pool_pause();
            rem = remaining_.load(std::memory_order_acquire);
        }
    }
    if (rem != 0u) {
        caller_waiting_.store(true, std::memory_order_seq_cst);
        rem = remaining_.load(std::memory_order_seq_cst);
        while (rem != 0u) {
            remaining_.wait(rem, std::memory_order_acquire);
            rem = remaining_.load(std::memory_order_acquire);
        }
        caller_waiting_.store(false, std::memory_order_relaxed);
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
    active_worker_cap_ = workers_.size();
    current_fn_ = &fn;
    remaining_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);
    generation_.fetch_add(1u, std::memory_order_seq_cst);
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0u) {
        generation_.notify_all();
    }

    // Thread 0 owns chunk 0.
    const std::size_t b0 = 0;
    const std::size_t e0 = count / num_threads_;
    if (b0 < e0) fn(b0, e0);

    uint32_t rem = remaining_.load(std::memory_order_acquire);
    if (rem != 0u && active_spin_.load(std::memory_order_relaxed)) {
        for (uint32_t sp = 0u; sp < 65536u && rem != 0u; ++sp) {
            thread_pool_pause();
            rem = remaining_.load(std::memory_order_acquire);
        }
    }
    if (rem != 0u) {
        caller_waiting_.store(true, std::memory_order_seq_cst);
        rem = remaining_.load(std::memory_order_seq_cst);
        while (rem != 0u) {
            remaining_.wait(rem, std::memory_order_acquire);
            rem = remaining_.load(std::memory_order_acquire);
        }
        caller_waiting_.store(false, std::memory_order_relaxed);
    }
    current_fn_ = nullptr;
}

void ThreadPool::worker_loop(std::size_t worker_idx) {
    uint32_t seen_gen = 0u;
    while (true) {
        uint32_t cur_gen = generation_.load(std::memory_order_acquire);
        if (cur_gen == seen_gen && active_spin_.load(std::memory_order_relaxed)) {
            // Bounded ~8-10ms spin window while GPU-driven CPU tail is active across MoE layers
            // (covers ~2.3ms MTP draft + consecutive VRAM-hit streaks so workers never fall back
            // into Linux futex sleep mid-decode, yet immediately drop to 0% CPU when cleared).
            for (uint32_t sp = 0u; sp < 524288u; ++sp) {
                thread_pool_pause();
                cur_gen = generation_.load(std::memory_order_acquire);
                if (cur_gen != seen_gen || !active_spin_.load(std::memory_order_relaxed)) break;
            }
        }
        if (cur_gen == seen_gen) {
            sleeping_workers_.fetch_add(1u, std::memory_order_seq_cst);
            cur_gen = generation_.load(std::memory_order_seq_cst);
            if (cur_gen == seen_gen) {
                generation_.wait(seen_gen, std::memory_order_acquire);
                cur_gen = generation_.load(std::memory_order_acquire);
            }
            sleeping_workers_.fetch_sub(1u, std::memory_order_relaxed);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen_gen = cur_gen;

        const auto* fn = current_fn_;
        const std::size_t count = current_count_;
        const std::size_t tile = current_tile_;
        if (fn && count > 0) {
            if (current_static_) {
                const std::size_t begin = (count * worker_idx) / num_threads_;
                const std::size_t end   = (count * (worker_idx + 1u)) / num_threads_;
                if (begin < end) (*fn)(begin, end);
            } else if (worker_idx <= active_worker_cap_) {
                while (true) {
                    const std::size_t begin = next_item_.fetch_add(tile, std::memory_order_relaxed);
                    if (begin >= count) break;
                    const std::size_t end = std::min(count, begin + tile);
                    (*fn)(begin, end);
                }
            }
        }
        if (remaining_.fetch_sub(1u, std::memory_order_seq_cst) == 1u) {
            if (caller_waiting_.load(std::memory_order_seq_cst)) {
                remaining_.notify_one();
            }
        }
    }
}

ThreadPool& global_thread_pool() {
    static ThreadPool pool(0);
    return pool;
}

} // namespace si
