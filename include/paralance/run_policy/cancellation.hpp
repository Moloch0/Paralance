#pragma once

#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace paralance::detail {
class ExecutionStopState;
}

namespace paralance::run_policy {

class Canceled : public std::runtime_error {
public:
    Canceled() : std::runtime_error("paralance run canceled") {}
};

namespace detail {

struct CancellationState {
    std::atomic<bool> stop_requested{};
    std::shared_ptr<CancellationState> first_parent;
    std::shared_ptr<CancellationState> second_parent;

    [[nodiscard]] bool stopped() const noexcept {
        return stop_requested.load(std::memory_order_relaxed) ||
            (first_parent && first_parent->stopped()) ||
            (second_parent && second_parent->stopped());
    }
};

}  // namespace detail

class CancellationSource;

class CancellationToken {
public:
    CancellationToken() = default;

    [[nodiscard]] bool stop_requested() const noexcept {
        return state_ && state_->stopped();
    }

    void throw_if_stop_requested() const {
        if (stop_requested()) throw Canceled{};
    }

    [[nodiscard]] explicit operator bool() const noexcept {
        return static_cast<bool>(state_);
    }

private:
    explicit CancellationToken(
        std::shared_ptr<detail::CancellationState> state) noexcept
        : state_(std::move(state)) {}

    std::shared_ptr<detail::CancellationState> state_;
    friend class CancellationSource;
    friend class ::paralance::detail::ExecutionStopState;
};

class CancellationSource {
public:
    CancellationSource()
        : state_(std::make_shared<detail::CancellationState>()) {}

    [[nodiscard]] CancellationToken token() const noexcept {
        return CancellationToken(state_);
    }

    void request_stop() noexcept {
        state_->stop_requested.store(true, std::memory_order_relaxed);
    }

private:
    std::shared_ptr<detail::CancellationState> state_;
};

struct Cancellation {
    CancellationToken token;
};

}  // namespace paralance::run_policy

namespace paralance::detail {

class ExecutionStopState {
public:
    ExecutionStopState()
        : cancellation_(
              std::make_shared<run_policy::detail::CancellationState>()) {}

    explicit ExecutionStopState(run_policy::CancellationToken token)
        : cancellation_(token.state_
              ? std::move(token.state_)
              : std::make_shared<run_policy::detail::CancellationState>()) {}

    ExecutionStopState(
        run_policy::CancellationToken token,
        run_policy::CancellationToken inherited) {
        if (!token.state_) {
            cancellation_ = inherited.state_
                ? std::move(inherited.state_)
                : std::make_shared<run_policy::detail::CancellationState>();
        } else if (!inherited.state_ || token.state_ == inherited.state_) {
            cancellation_ = std::move(token.state_);
        } else {
            cancellation_ =
                std::make_shared<run_policy::detail::CancellationState>();
            cancellation_->first_parent = std::move(token.state_);
            cancellation_->second_parent = std::move(inherited.state_);
        }
    }

    [[nodiscard]] run_policy::CancellationToken token() const noexcept {
        return run_policy::CancellationToken(cancellation_);
    }

    [[nodiscard]] bool stop_requested() const noexcept {
        return token().stop_requested();
    }

    void request_stop() noexcept {
        cancellation_->stop_requested.store(true, std::memory_order_relaxed);
    }

    void record_exception(std::exception_ptr error) noexcept {
        request_stop();
        std::lock_guard lock(exception_mutex_);
        if (!first_exception_) first_exception_ = std::move(error);
    }

    void rethrow_if_exception() const {
        std::exception_ptr error;
        {
            std::lock_guard lock(exception_mutex_);
            error = first_exception_;
        }
        if (error) std::rethrow_exception(error);
    }

private:
    std::shared_ptr<run_policy::detail::CancellationState> cancellation_;
    mutable std::mutex exception_mutex_;
    std::exception_ptr first_exception_;
};

}  // namespace paralance::detail
