#pragma once

#include "paralance/run_policy/reporting.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <variant>

namespace paralance::task_set::fixed {

class NoAdmission {
public:
    using request_type = std::monostate;

    [[nodiscard]] bool try_acquire(const request_type&) noexcept {
        return true;
    }
    void release(const request_type&) noexcept {}
    void begin_run() noexcept {}
    void end_run() noexcept {}
};

class ScalarBudget {
public:
    using request_type = std::uint64_t;
    static constexpr bool size_ordered_waiters = true;
    static constexpr std::uint64_t unlimited =
        std::numeric_limits<std::uint64_t>::max();

    explicit ScalarBudget(std::uint64_t budget) noexcept : budget_(budget) {}

    void begin_run() noexcept {
        in_use_ = 0;
        peak_ = 0;
        saturated_ = false;
    }

    void end_run() noexcept {
        in_use_ = 0;
        saturated_ = false;
    }

    void validate(request_type request) const {
        if (budget_ != unlimited && request > budget_) {
            throw std::invalid_argument(
                "task resource requirement exceeds scalar budget");
        }
    }

    [[nodiscard]] bool try_acquire(request_type request) noexcept {
        if (budget_ == unlimited) {
            if (!saturated_) {
                if (request > unlimited - in_use_) {
                    saturated_ = true;
                    peak_ = unlimited;
                } else {
                    in_use_ += request;
                    peak_ = std::max(peak_, in_use_);
                }
            }
            return true;
        }
        if (request > budget_ - in_use_) return false;
        in_use_ += request;
        peak_ = std::max(peak_, in_use_);
        return true;
    }

    void release(request_type request) noexcept {
        if (budget_ != unlimited || !saturated_) in_use_ -= request;
    }

    [[nodiscard]] std::uint64_t available_units() const noexcept {
        return budget_ == unlimited ? unlimited : budget_ - in_use_;
    }

    [[nodiscard]] std::uint64_t peak_units() const noexcept { return peak_; }

private:
    std::uint64_t budget_{};
    std::uint64_t in_use_{};
    std::uint64_t peak_{};
    bool saturated_{};
};

struct ConstrainedRunReport : run_policy::RunReport {
    std::uint64_t peak_resource_units{};
    std::uint64_t constraint_deferrals{};
};

class ConstrainedAdmission;

}  // namespace paralance::task_set::fixed

#include "paralance/detail/task_set/fixed/admission/constrained.hpp"

namespace paralance::task_set::fixed {

class ConstrainedAdmission {
public:
    ConstrainedAdmission() = default;
    ConstrainedAdmission(const ConstrainedAdmission&) = delete;
    ConstrainedAdmission& operator=(const ConstrainedAdmission&) = delete;

    void reserve(std::size_t tasks, std::size_t conflict_keys = 0) {
        state_.reserve(tasks, conflict_keys);
    }

    void reset() { state_.reset(); }

    template <typename Backend, typename Score, typename ConflictKeys,
              typename Request, typename Admission, typename Observer,
              typename Execute>
    ConstrainedRunReport execute(
        Backend& workers,
        std::size_t count,
        Score&& score,
        ConflictKeys&& conflicts,
        Request&& request,
        Admission& admission,
        Observer& observer,
        Execute&& function,
        run_policy::CancellationToken token = {}) {
        return state_.execute(
            workers, count, std::forward<Score>(score),
            std::forward<ConflictKeys>(conflicts),
            std::forward<Request>(request), admission, observer,
            std::forward<Execute>(function), token);
    }

private:
    ::paralance::detail::task_set::fixed::admission::ConstrainedAdmissionState
        state_;
};

}  // namespace paralance::task_set::fixed
