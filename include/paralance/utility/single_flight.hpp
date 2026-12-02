#pragma once

#include <future>
#include <stdexcept>
#include <utility>

namespace paralance::utility {

// Owns at most one externally submitted completion. It never creates a thread.
// Destruction waits for pending work; call finish() to observe its exception.
template <typename Result>
class SingleFlight {
public:
    SingleFlight() = default;
    ~SingleFlight() {
        if (pending()) future_.wait();
    }

    SingleFlight(const SingleFlight&) = delete;
    SingleFlight& operator=(const SingleFlight&) = delete;

    [[nodiscard]] bool pending() const noexcept { return future_.valid(); }

    void attach(std::future<Result>&& future) {
        if (pending()) {
            throw std::logic_error(
                "single-flight stage already has pending work");
        }
        if (!future.valid()) {
            throw std::invalid_argument(
                "single-flight requires a valid future");
        }
        future_ = std::move(future);
    }

    template <typename Executor, typename Function>
    void submit(Executor& executor, Function&& function) {
        attach(executor.submit(std::forward<Function>(function)));
    }

    Result finish() {
        if (!pending()) {
            throw std::logic_error(
                "single-flight stage has no pending work");
        }
        return future_.get();
    }

private:
    std::future<Result> future_;
};

}  // namespace paralance::utility
