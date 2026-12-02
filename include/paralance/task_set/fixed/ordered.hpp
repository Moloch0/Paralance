#pragma once

#include "paralance/run_policy/reporting.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <numeric>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace paralance::task_set::fixed {

// A plan kind describes the representation used by an order plan.
enum class OrderPlanKind : std::uint8_t {
    identity,
    bucketed,
    radix,
    comparison,
};

enum class OrderingMode : std::uint8_t {
    automatic,
    identity,
    bucketed,
    radix,
    comparison,
};

struct OrderedRunReport : run_policy::RunReport {
    std::size_t effective_cost_levels{};
    OrderPlanKind plan_kind{OrderPlanKind::identity};
};

struct OrderingPolicy {
    OrderingMode mode{OrderingMode::comparison};
    std::size_t effective_cost_levels{};
    std::size_t maximum_bucket_levels{256};
    std::size_t radix_minimum_tasks{4096};

    friend constexpr bool operator==(
        const OrderingPolicy&, const OrderingPolicy&) = default;

    [[nodiscard]] static constexpr OrderingPolicy automatic(
        std::size_t effective_cost_levels = 0) noexcept {
        OrderingPolicy policy;
        policy.mode = OrderingMode::automatic;
        policy.effective_cost_levels = effective_cost_levels;
        return policy;
    }

    [[nodiscard]] static constexpr OrderingPolicy identity() noexcept {
        OrderingPolicy policy;
        policy.mode = OrderingMode::identity;
        return policy;
    }

    [[nodiscard]] static constexpr OrderingPolicy bucketed(
        std::size_t effective_cost_levels = 0) noexcept {
        OrderingPolicy policy;
        policy.mode = OrderingMode::bucketed;
        policy.effective_cost_levels = effective_cost_levels;
        return policy;
    }

    [[nodiscard]] static constexpr OrderingPolicy radix() noexcept {
        OrderingPolicy policy;
        policy.mode = OrderingMode::radix;
        return policy;
    }

    [[nodiscard]] static constexpr OrderingPolicy comparison() noexcept {
        OrderingPolicy policy;
        policy.mode = OrderingMode::comparison;
        return policy;
    }
};

class OrderPlan {
public:
    [[nodiscard]] std::size_t task_count() const noexcept {
        return task_count_;
    }

    [[nodiscard]] bool empty() const noexcept { return task_count_ == 0; }
    [[nodiscard]] OrderPlanKind kind() const noexcept { return kind_; }

    [[nodiscard]] std::size_t effective_cost_levels() const noexcept {
        return effective_cost_levels_;
    }

    [[nodiscard]] std::size_t task_at(std::size_t position) const {
        if (position >= task_count_) {
            throw std::out_of_range("order-plan position is out of range");
        }
        return kind_ == OrderPlanKind::identity ? position : order_[position];
    }

    [[nodiscard]] std::span<const std::size_t> materialized_order() const
        noexcept {
        return order_;
    }

    void reserve(std::size_t tasks) {
        order_.reserve(tasks);
        positions_.reserve(tasks);
    }

    void clear() noexcept {
        task_count_ = 0;
        effective_cost_levels_ = 0;
        kind_ = OrderPlanKind::identity;
        order_.clear();
        positions_.clear();
    }

private:
    std::size_t task_count_{};
    std::size_t effective_cost_levels_{};
    OrderPlanKind kind_{OrderPlanKind::identity};
    std::vector<std::size_t> order_;
    std::vector<std::size_t> positions_;

    friend class OrderPlanBuilder;
};

class OrderPlanBuilder {
public:
    [[nodiscard]] static OrderPlan identity(std::size_t task_count) noexcept {
        OrderPlan plan;
        plan.task_count_ = task_count;
        plan.kind_ = OrderPlanKind::identity;
        plan.effective_cost_levels_ = task_count == 0 ? 0 : 1;
        return plan;
    }

    [[nodiscard]] static OrderPlan make(
        std::span<const std::uint64_t> scores,
        OrderingPolicy policy = OrderingPolicy::comparison()) {
        OrderPlan plan;
        build_in_place(plan, scores, policy);
        return plan;
    }

    static void build(
        OrderPlan& plan,
        std::span<const std::uint64_t> scores,
        OrderingPolicy policy = OrderingPolicy::comparison()) {
        auto candidate = make(scores, policy);
        plan = std::move(candidate);
    }

    [[nodiscard]] static bool can_update(
        const OrderPlan& plan,
        std::size_t task_count) noexcept {
        return plan.task_count_ == task_count &&
            plan.kind_ != OrderPlanKind::identity &&
            plan.order_.size() == task_count &&
            plan.positions_.size() == task_count;
    }

    // Remove every changed task before reinsertion. The unchanged subsequence
    // remains sorted, so a single merge is correct for any number of changes.
    // The old plan is not modified until the candidate is complete.
    static void update(
        OrderPlan& plan,
        std::span<const std::uint64_t> scores,
        std::span<const std::size_t> changed_tasks) {
        if (!can_update(plan, scores.size())) {
            throw std::logic_error(
                "order plan cannot be incrementally updated");
        }

        std::vector<std::size_t> changed(
            changed_tasks.begin(), changed_tasks.end());
        for (const auto task : changed) {
            if (task >= scores.size()) {
                throw std::out_of_range(
                    "changed task index is out of range");
            }
        }
        std::sort(changed.begin(), changed.end());
        changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
        if (changed.empty()) return;

        std::vector<unsigned char> is_changed(scores.size(), 0);
        for (const auto task : changed) is_changed[task] = 1;

        const auto before = [&](std::size_t left, std::size_t right) {
            if (scores[left] != scores[right]) return scores[left] > scores[right];
            return left < right;
        };
        std::sort(changed.begin(), changed.end(), before);

        std::vector<std::size_t> unchanged;
        unchanged.reserve(plan.task_count_ - changed.size());
        for (const auto task : plan.order_) {
            if (is_changed[task] == 0) unchanged.push_back(task);
        }

        OrderPlan candidate;
        candidate.task_count_ = plan.task_count_;
        candidate.kind_ = plan.kind_;
        candidate.order_.reserve(plan.task_count_);
        std::merge(
            unchanged.begin(), unchanged.end(),
            changed.begin(), changed.end(),
            std::back_inserter(candidate.order_), before);
        candidate.effective_cost_levels_ = plan.effective_cost_levels_;
        if (candidate.kind_ == OrderPlanKind::bucketed) {
            candidate.effective_cost_levels_ = 0;
            for (std::size_t position = 0;
                 position < candidate.order_.size(); ++position) {
                if (position == 0 ||
                    scores[candidate.order_[position]] !=
                        scores[candidate.order_[position - 1]]) {
                    ++candidate.effective_cost_levels_;
                }
            }
        }
        build_positions(candidate);
        plan = std::move(candidate);
    }

private:
    [[nodiscard]] static OrderPlanKind select_kind(
        std::size_t task_count,
        const OrderingPolicy& policy) noexcept {
        switch (policy.mode) {
            case OrderingMode::identity:
                return OrderPlanKind::identity;
            case OrderingMode::bucketed:
                return OrderPlanKind::bucketed;
            case OrderingMode::radix:
                return OrderPlanKind::radix;
            case OrderingMode::comparison:
                return OrderPlanKind::comparison;
            case OrderingMode::automatic:
                if (policy.effective_cost_levels == 1) {
                    return OrderPlanKind::identity;
                }
                if (policy.effective_cost_levels > 1 &&
                    policy.effective_cost_levels <= policy.maximum_bucket_levels) {
                    return OrderPlanKind::bucketed;
                }
                return task_count >= policy.radix_minimum_tasks
                    ? OrderPlanKind::radix
                    : OrderPlanKind::comparison;
        }
        return OrderPlanKind::comparison;
    }

    static void build_in_place(
        OrderPlan& plan,
        std::span<const std::uint64_t> scores,
        const OrderingPolicy& policy) {
        plan.task_count_ = scores.size();
        if (scores.empty()) return;

        const bool all_equal = std::all_of(
            scores.begin() + 1, scores.end(),
            [&](std::uint64_t score) { return score == scores.front(); });
        if (all_equal) {
            plan.kind_ = OrderPlanKind::identity;
            plan.effective_cost_levels_ = 1;
            return;
        }

        switch (select_kind(scores.size(), policy)) {
            case OrderPlanKind::identity:
                plan.kind_ = OrderPlanKind::identity;
                plan.effective_cost_levels_ = policy.effective_cost_levels;
                return;
            case OrderPlanKind::bucketed:
                build_bucketed(plan, scores, policy);
                return;
            case OrderPlanKind::radix:
                build_radix(plan, scores, policy);
                return;
            case OrderPlanKind::comparison:
                build_comparison(plan, scores, policy);
                return;
        }
    }

    static void build_positions(OrderPlan& plan) {
        plan.positions_.resize(plan.task_count_);
        for (std::size_t position = 0; position < plan.order_.size(); ++position) {
            plan.positions_[plan.order_[position]] = position;
        }
    }

    static void build_comparison(
        OrderPlan& plan,
        std::span<const std::uint64_t> scores,
        const OrderingPolicy& policy) {
        plan.kind_ = OrderPlanKind::comparison;
        plan.effective_cost_levels_ = policy.effective_cost_levels;
        plan.order_.resize(scores.size());
        std::iota(plan.order_.begin(), plan.order_.end(), 0);
        std::sort(
            plan.order_.begin(), plan.order_.end(),
            [&](std::size_t left, std::size_t right) {
                if (scores[left] != scores[right]) return scores[left] > scores[right];
                return left < right;
            });
        build_positions(plan);
    }

    static void build_radix(
        OrderPlan& plan,
        std::span<const std::uint64_t> scores,
        const OrderingPolicy& policy) {
        plan.kind_ = OrderPlanKind::radix;
        plan.effective_cost_levels_ = policy.effective_cost_levels;
        plan.order_.resize(scores.size());
        std::vector<std::size_t> scratch(scores.size());
        std::iota(plan.order_.begin(), plan.order_.end(), 0);

        for (unsigned shift = 0; shift < 64; shift += 8) {
            std::array<std::size_t, 256> counts{};
            for (const auto task : plan.order_) {
                const auto key = static_cast<std::uint8_t>(
                    (~scores[task] >> shift) & 0xffU);
                ++counts[key];
            }
            std::array<std::size_t, 256> offsets{};
            for (std::size_t key = 1; key < offsets.size(); ++key) {
                offsets[key] = offsets[key - 1] + counts[key - 1];
            }
            for (const auto task : plan.order_) {
                const auto key = static_cast<std::uint8_t>(
                    (~scores[task] >> shift) & 0xffU);
                scratch[offsets[key]++] = task;
            }
            plan.order_.swap(scratch);
        }
        build_positions(plan);
    }

    static void build_bucketed(
        OrderPlan& plan,
        std::span<const std::uint64_t> scores,
        const OrderingPolicy& policy) {
        std::unordered_map<std::uint64_t, std::size_t> ranks;
        std::vector<std::uint64_t> levels;
        if (policy.effective_cost_levels != 0) {
            ranks.reserve(policy.effective_cost_levels);
            levels.reserve(policy.effective_cost_levels);
        }
        for (const auto score : scores) {
            if (ranks.try_emplace(score, 0).second) levels.push_back(score);
        }
        std::sort(levels.begin(), levels.end(), std::greater<>{});
        for (std::size_t rank = 0; rank < levels.size(); ++rank) {
            ranks[levels[rank]] = rank;
        }

        plan.kind_ = OrderPlanKind::bucketed;
        plan.effective_cost_levels_ = levels.size();
        plan.order_.resize(scores.size());
        std::vector<std::size_t> offsets(levels.size() + 1, 0);
        for (const auto score : scores) ++offsets[ranks[score] + 1];
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto cursors = offsets;
        for (std::size_t task = 0; task < scores.size(); ++task) {
            const auto rank = ranks[scores[task]];
            plan.order_[cursors[rank]++] = task;
        }
        build_positions(plan);
    }
};

struct Ordered {
    const OrderPlan* plan{};
    std::size_t grain{1};

    explicit Ordered(
        const OrderPlan& value,
        std::size_t claim_grain = 1) noexcept
        : plan(&value), grain(claim_grain) {}
};

}  // namespace paralance::task_set::fixed
