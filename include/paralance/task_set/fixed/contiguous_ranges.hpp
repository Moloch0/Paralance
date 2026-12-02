#pragma once

#include "paralance/detail/common.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace paralance::task_set::fixed {

struct Range {
    std::size_t begin{};
    std::size_t end{};
};

class ContiguousRanges {
public:
    ContiguousRanges() = default;

    ContiguousRanges(
        std::size_t item_count,
        std::vector<Range> ranges)
        : item_count_(item_count), ranges_(std::move(ranges)) {
        validate();
    }

    [[nodiscard]] std::size_t item_count() const noexcept {
        return item_count_;
    }

    [[nodiscard]] std::size_t range_count() const noexcept {
        return ranges_.size();
    }

    [[nodiscard]] bool empty() const noexcept { return ranges_.empty(); }

    [[nodiscard]] const Range& operator[](
        std::size_t index) const noexcept {
        return ranges_[index];
    }

    [[nodiscard]] const std::vector<Range>& ranges() const noexcept {
        return ranges_;
    }

private:
    void validate() const {
        if (item_count_ == 0) {
            if (!ranges_.empty()) {
                throw std::invalid_argument(
                    "empty work plan cannot contain ranges");
            }
            return;
        }
        if (ranges_.empty() || ranges_.front().begin != 0 ||
            ranges_.back().end != item_count_) {
            throw std::invalid_argument(
                "work plan must cover the complete item range");
        }
        for (std::size_t index = 0; index < ranges_.size(); ++index) {
            const auto& range = ranges_[index];
            if (range.begin >= range.end ||
                (index != 0 && ranges_[index - 1].end != range.begin)) {
                throw std::invalid_argument(
                    "work plan ranges must be non-empty and contiguous");
            }
        }
    }

    std::size_t item_count_{};
    std::vector<Range> ranges_;
};

[[nodiscard]] inline ContiguousRanges uniform_ranges(
    std::size_t count,
    std::size_t grain) {
    if (count == 0) return {};
    grain = std::max<std::size_t>(1, grain);
    std::vector<Range> ranges;
    ranges.reserve(detail::chunk_count(count, grain));
    for (std::size_t begin = 0; begin < count;) {
        const auto end = begin + std::min(grain, count - begin);
        ranges.push_back({begin, end});
        begin = end;
    }
    return ContiguousRanges(count, std::move(ranges));
}

template <typename Cost>
[[nodiscard]] ContiguousRanges cost_balanced_ranges(
    std::size_t count,
    std::size_t target_ranges,
    std::uint64_t checked_total_cost,
    Cost&& cost) {
    if (count == 0) {
        if (checked_total_cost != 0) {
            throw std::invalid_argument(
                "empty work plan must have zero total cost");
        }
        return {};
    }
    target_ranges = std::clamp<std::size_t>(target_ranges, 1, count);

    std::vector<Range> ranges;
    ranges.reserve(target_ranges);
    std::size_t begin = 0;
    std::size_t end = 0;
    std::uint64_t cumulative{};
    const auto quotient = checked_total_cost / target_ranges;
    const auto remainder = checked_total_cost % target_ranges;
    const auto divisor = static_cast<std::uint64_t>(target_ranges);
    std::uint64_t target{};
    std::uint64_t remainder_accumulator{};
    for (std::size_t boundary = 1; boundary < target_ranges; ++boundary) {
        const auto minimum_end = begin + 1;
        const auto maximum_end = count - (target_ranges - boundary);
        while (end < minimum_end) {
            ::paralance::detail::checked_add_u64(
                cumulative,
                detail::checked_nonnegative_u64(
                    std::invoke(cost, end), "work cost"),
                "total work cost");
            ++end;
        }
        target += quotient;
        if (remainder != 0 &&
            remainder_accumulator >= divisor - remainder) {
            remainder_accumulator -= divisor - remainder;
            ++target;
        } else {
            remainder_accumulator += remainder;
        }
        while (end < maximum_end && cumulative < target) {
            ::paralance::detail::checked_add_u64(
                cumulative,
                detail::checked_nonnegative_u64(
                    std::invoke(cost, end), "work cost"),
                "total work cost");
            ++end;
        }
        ranges.push_back({begin, end});
        begin = end;
    }
    ranges.push_back({begin, count});
    return ContiguousRanges(count, std::move(ranges));
}

// Produces contiguous, non-empty ranges whose cumulative estimated costs are
// close to equal. Cost is intentionally a scalar; the callback is evaluated
// twice so the planner stays O(1) in auxiliary cost storage. Callers that
// already accumulated the checked total while constructing their active set
// can use the overload above and avoid the first pass.
template <typename Cost>
[[nodiscard]] ContiguousRanges cost_balanced_ranges(
    std::size_t count,
    std::size_t target_ranges,
    Cost&& cost) {
    std::uint64_t total{};
    for (std::size_t index = 0; index < count; ++index) {
        ::paralance::detail::checked_add_u64(
            total,
            detail::checked_nonnegative_u64(
                std::invoke(cost, index), "work cost"),
            "total work cost");
    }
    return cost_balanced_ranges(
        count, target_ranges, total, std::forward<Cost>(cost));
}

}  // namespace paralance::task_set::fixed
