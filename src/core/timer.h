#pragma once

#include <chrono>
#include <cstdint>

namespace si {

class Timer {
public:
    using Clock = std::chrono::steady_clock;

    Timer() noexcept : start_(Clock::now()) {}

    void reset() noexcept { start_ = Clock::now(); }

    double elapsed_seconds() const noexcept {
        return std::chrono::duration<double>(Clock::now() - start_).count();
    }

    double elapsed_ms() const noexcept {
        return elapsed_seconds() * 1e3;
    }

    double elapsed_us() const noexcept {
        return elapsed_seconds() * 1e6;
    }

private:
    Clock::time_point start_;
};

} // namespace si
