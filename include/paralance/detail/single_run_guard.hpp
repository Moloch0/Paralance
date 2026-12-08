#pragma once

#include <atomic>
#include <stdexcept>

namespace paralance::detail {

class SingleRunGuard {
public:
    explicit SingleRunGuard(std::atomic_flag& active_run)
        : active_run_(&active_run) {
        if (active_run_->test_and_set(std::memory_order_acquire)) {
            active_run_ = nullptr;
            throw std::logic_error(
                "concurrent runs on one stateful task set are not supported");
        }
    }

    ~SingleRunGuard() {
        if (active_run_ != nullptr) {
            active_run_->clear(std::memory_order_release);
        }
    }

    SingleRunGuard(const SingleRunGuard&) = delete;
    SingleRunGuard& operator=(const SingleRunGuard&) = delete;
    SingleRunGuard(SingleRunGuard&& other) noexcept
        : active_run_(other.active_run_) {
        other.active_run_ = nullptr;
    }
    SingleRunGuard& operator=(SingleRunGuard&&) = delete;

private:
    std::atomic_flag* active_run_{};
};

}  // namespace paralance::detail
