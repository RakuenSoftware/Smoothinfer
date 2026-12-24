#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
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

    std::size_t num_threads() const noexcept { return num_threads_; }

    // Executes fn(begin, end) across parallel chunks covering [0, count).
    void parallel_for(std::size_t count, const std::function<void(std::size_t, std::size_t)>& fn);

private:
    void worker_loop(std::size_t worker_idx);

    std::size_t num_threads_ = 1;
    std::vector<std::thread> workers_;

    std::mutex call_mutex_;
    std::mutex mutex_;
    std::condition_variable cv_work_;
    std::atomic<bool> stop_{false};

    std::atomic<uint64_t> generation_{0};
    std::atomic<std::size_t> remaining_{0};
    std::atomic<uint32_t> n_sleeping_{0};
    std::size_t current_count_ = 0;
    std::size_t current_tile_ = 1;
    std::atomic<std::size_t> next_item_{0};
    const std::function<void(std::size_t, std::size_t)>* current_fn_ = nullptr;
};

} // namespace si
