#include "core/thread_pool.h"

#include <algorithm>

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
        stop_ = true;
        ++generation_;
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
    {
        std::lock_guard<std::mutex> lock(mutex_);
        current_count_ = count;
        current_fn_ = &fn;
        active_workers_ = workers_.size();
        ++generation_;
    }
    cv_work_.notify_all();

    // Calling thread executes slice 0.
    const std::size_t chunk = (count + num_threads_ - 1) / num_threads_;
    const std::size_t begin = 0;
    const std::size_t end = std::min(count, chunk);
    if (begin < end) {
        fn(begin, end);
    }

    std::unique_lock<std::mutex> lock(mutex_);
    cv_done_.wait(lock, [this] { return active_workers_ == 0; });
    current_fn_ = nullptr;
}

void ThreadPool::worker_loop(std::size_t worker_idx) {
    uint64_t seen_gen = 0;
    while (true) {
        const std::function<void(std::size_t, std::size_t)>* fn = nullptr;
        std::size_t count = 0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_work_.wait(lock, [this, seen_gen] { return stop_ || generation_ != seen_gen; });
            if (stop_) return;
            seen_gen = generation_;
            fn = current_fn_;
            count = current_count_;
        }

        if (fn && count > 0) {
            const std::size_t chunk = (count + num_threads_ - 1) / num_threads_;
            const std::size_t begin = worker_idx * chunk;
            const std::size_t end = std::min(count, begin + chunk);
            if (begin < end) {
                (*fn)(begin, end);
            }
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            --active_workers_;
            if (active_workers_ == 0) {
                cv_done_.notify_one();
            }
        }
    }
}

} // namespace si
