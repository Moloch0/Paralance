#pragma once

#include "paralance/detail/common.hpp"
#include "paralance/detail/single_run_guard.hpp"
#include "paralance/detail/task_set/fixed/locality_projection.hpp"
#include "paralance/run_policy/reporting.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <numeric>
#include <optional>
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

enum class PlanAction : std::uint8_t {
    reuse,
    update,
    rebuild,
};

struct ScoreRevision {
    std::uint64_t value{};

    friend constexpr bool operator==(
        const ScoreRevision&, const ScoreRevision&) = default;
};

struct OrderedRunReport : run_policy::RunReport {
    std::size_t effective_cost_levels{};
    OrderPlanKind plan_kind{OrderPlanKind::identity};
    PlanAction plan_action{PlanAction::rebuild};
    std::size_t changed_tasks{};
    std::uint64_t plan_revision{};
    std::optional<ScoreRevision> score_revision;
    std::uint64_t preferred_domain_executions{};
    std::uint64_t nonpreferred_domain_executions{};
    std::uint64_t unplaced_executions{};
    std::uint64_t projection_revision{};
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
    }

    void clear() noexcept {
        task_count_ = 0;
        effective_cost_levels_ = 0;
        kind_ = OrderPlanKind::identity;
        order_.clear();
    }

    void swap(OrderPlan& other) noexcept {
        using std::swap;
        swap(task_count_, other.task_count_);
        swap(effective_cost_levels_, other.effective_cost_levels_);
        swap(kind_, other.kind_);
        order_.swap(other.order_);
    }

private:
    std::size_t task_count_{};
    std::size_t effective_cost_levels_{};
    OrderPlanKind kind_{OrderPlanKind::identity};
    std::vector<std::size_t> order_;

    friend class OrderPlanBuilder;
};

inline void swap(OrderPlan& left, OrderPlan& right) noexcept {
    left.swap(right);
}

namespace ordered_detail {

struct ScoreSummary {
    std::uint64_t minimum{};
    std::uint64_t maximum{};
    bool all_equal{true};
};

[[nodiscard]] inline ScoreSummary summarize_scores(
    std::span<const std::uint64_t> scores) noexcept {
    ScoreSummary summary;
    if (scores.empty()) return summary;

    summary.minimum = scores.front();
    summary.maximum = scores.front();
    std::size_t index = 1;
    for (; index + 1 < scores.size(); index += 2) {
        const auto first = scores[index];
        const auto second = scores[index + 1];
        const auto [local_minimum, local_maximum] = std::minmax(first, second);
        summary.minimum = std::min(summary.minimum, local_minimum);
        summary.maximum = std::max(summary.maximum, local_maximum);
    }
    if (index < scores.size()) {
        summary.minimum = std::min(summary.minimum, scores[index]);
        summary.maximum = std::max(summary.maximum, scores[index]);
    }
    summary.all_equal = summary.minimum == summary.maximum;
    return summary;
}

struct Scratch {
    OrderPlan candidate_plan;
    std::vector<std::uint64_t> candidate_scores;
    ScoreSummary candidate_score_summary;
    bool candidate_score_summary_valid{};
    std::vector<std::size_t> normalized_changes;
    std::vector<std::size_t> changed_tasks;
    std::vector<unsigned char> changed_flags;
    std::vector<std::size_t> changed_order;
    std::vector<std::size_t> unchanged_order;
    std::vector<std::size_t> radix_buffer;
    std::unordered_map<std::uint64_t, std::size_t> level_ranks;
    std::vector<std::uint64_t> levels;
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> cursors;

    void reserve(std::size_t tasks) {
        candidate_plan.reserve(tasks);
        candidate_scores.reserve(tasks);
        normalized_changes.reserve(tasks);
        changed_tasks.reserve(tasks);
        changed_flags.reserve(tasks);
        changed_order.reserve(tasks);
        unchanged_order.reserve(tasks);
        radix_buffer.reserve(tasks);
    }
};

}  // namespace ordered_detail

class Ordered;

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
        ordered_detail::Scratch scratch;
        build_in_place(plan, scores, policy, scratch);
        return plan;
    }

    static void build(
        OrderPlan& plan,
        std::span<const std::uint64_t> scores,
        OrderingPolicy policy = OrderingPolicy::comparison()) {
        ordered_detail::Scratch scratch;
        build_in_place(scratch.candidate_plan, scores, policy, scratch);
        plan.swap(scratch.candidate_plan);
    }

    [[nodiscard]] static bool can_update(
        const OrderPlan& plan,
        std::size_t task_count) noexcept {
        return plan.task_count_ == task_count &&
            plan.kind_ != OrderPlanKind::identity &&
            plan.order_.size() == task_count;
    }

    // Remove every changed task before reinsertion. The unchanged subsequence
    // remains sorted, so a single merge is correct for any number of changes.
    // The old plan is not modified until the candidate is complete.
    static void update(
        OrderPlan& plan,
        std::span<const std::uint64_t> scores,
        std::span<const std::size_t> changed_tasks) {
        ordered_detail::Scratch scratch;
        normalize_changes(
            scratch.normalized_changes, changed_tasks, scores.size());
        if (scratch.normalized_changes.empty()) return;
        update_in_place(
            scratch.candidate_plan, plan, scores,
            scratch.normalized_changes, scratch);
        plan.swap(scratch.candidate_plan);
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
        const OrderingPolicy& policy,
        ordered_detail::Scratch& scratch) {
        build_in_place(
            plan, scores, policy,
            ordered_detail::summarize_scores(scores), scratch);
    }

    static void build_in_place(
        OrderPlan& plan,
        std::span<const std::uint64_t> scores,
        const OrderingPolicy& policy,
        const ordered_detail::ScoreSummary& summary,
        ordered_detail::Scratch& scratch) {
        plan.clear();
        plan.task_count_ = scores.size();
        if (scores.empty()) return;

        if (summary.all_equal) {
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
                build_bucketed(plan, scores, policy, summary, scratch);
                return;
            case OrderPlanKind::radix:
                build_radix(plan, scores, policy, scratch);
                return;
            case OrderPlanKind::comparison:
                build_comparison(plan, scores, policy);
                return;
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
    }

    static void build_radix(
        OrderPlan& plan,
        std::span<const std::uint64_t> scores,
        const OrderingPolicy& policy,
        ordered_detail::Scratch& scratch) {
        plan.kind_ = OrderPlanKind::radix;
        plan.effective_cost_levels_ = policy.effective_cost_levels;
        plan.order_.resize(scores.size());
        scratch.radix_buffer.resize(scores.size());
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
                scratch.radix_buffer[offsets[key]++] = task;
            }
            plan.order_.swap(scratch.radix_buffer);
        }
    }

    static void build_bucketed(
        OrderPlan& plan,
        std::span<const std::uint64_t> scores,
        const OrderingPolicy& policy,
        const ordered_detail::ScoreSummary& summary,
        ordered_detail::Scratch& scratch) {
        plan.kind_ = OrderPlanKind::bucketed;
        plan.order_.resize(scores.size());
        auto& offsets = scratch.offsets;
        auto& cursors = scratch.cursors;
        const auto minimum = summary.minimum;
        const auto maximum = summary.maximum;
        constexpr std::uint64_t maximum_compact_range = 65535;
        if (maximum - minimum <= maximum_compact_range) {
            const auto range = static_cast<std::size_t>(maximum - minimum) + 1;
            offsets.assign(range + 1, 0);
            for (const auto score : scores) {
                ++offsets[static_cast<std::size_t>(maximum - score) + 1];
            }
            std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
            plan.effective_cost_levels_ = 0;
            for (std::size_t bucket = 0; bucket < range; ++bucket) {
                if (offsets[bucket + 1] != offsets[bucket]) {
                    ++plan.effective_cost_levels_;
                }
            }
            cursors.assign(offsets.begin(), offsets.end() - 1);
            for (std::size_t task = 0; task < scores.size(); ++task) {
                const auto rank = static_cast<std::size_t>(
                    maximum - scores[task]);
                plan.order_[cursors[rank]++] = task;
            }
            return;
        }

        auto& ranks = scratch.level_ranks;
        auto& levels = scratch.levels;
        ranks.clear();
        levels.clear();
        if (policy.effective_cost_levels != 0) {
            ranks.reserve(policy.effective_cost_levels);
            levels.reserve(policy.effective_cost_levels);
        } else {
            ranks.reserve(scores.size());
            levels.reserve(scores.size());
        }
        for (const auto score : scores) {
            if (ranks.try_emplace(score, 0).second) levels.push_back(score);
        }
        std::sort(levels.begin(), levels.end(), std::greater<>{});
        for (std::size_t rank = 0; rank < levels.size(); ++rank) {
            ranks[levels[rank]] = rank;
        }
        plan.effective_cost_levels_ = levels.size();
        offsets.assign(levels.size() + 1, 0);
        for (const auto score : scores) ++offsets[ranks[score] + 1];
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        cursors.assign(offsets.begin(), offsets.end() - 1);
        for (std::size_t task = 0; task < scores.size(); ++task) {
            const auto rank = ranks[scores[task]];
            plan.order_[cursors[rank]++] = task;
        }
    }

    static void normalize_changes(
        std::vector<std::size_t>& normalized,
        std::span<const std::size_t> changed_tasks,
        std::size_t task_count) {
        normalized.assign(changed_tasks.begin(), changed_tasks.end());
        for (const auto task : normalized) {
            if (task >= task_count) {
                throw std::out_of_range(
                    "changed ordered task is out of range");
            }
        }
        std::sort(normalized.begin(), normalized.end());
        normalized.erase(
            std::unique(normalized.begin(), normalized.end()),
            normalized.end());
    }

    static void update_in_place(
        OrderPlan& candidate,
        const OrderPlan& current,
        std::span<const std::uint64_t> scores,
        std::span<const std::size_t> changed_tasks,
        ordered_detail::Scratch& scratch) {
        if (!can_update(current, scores.size())) {
            throw std::logic_error(
                "order plan cannot be incrementally updated");
        }

        auto& flags = scratch.changed_flags;
        flags.assign(scores.size(), 0);
        for (const auto task : changed_tasks) flags[task] = 1;

        const auto before = [&](std::size_t left, std::size_t right) {
            if (scores[left] != scores[right]) {
                return scores[left] > scores[right];
            }
            return left < right;
        };

        auto& changed_order = scratch.changed_order;
        changed_order.assign(changed_tasks.begin(), changed_tasks.end());
        std::sort(changed_order.begin(), changed_order.end(), before);

        auto& unchanged = scratch.unchanged_order;
        unchanged.clear();
        unchanged.reserve(current.task_count_ - changed_order.size());
        for (const auto task : current.order_) {
            if (flags[task] == 0) unchanged.push_back(task);
        }

        candidate.clear();
        candidate.task_count_ = current.task_count_;
        candidate.kind_ = current.kind_;
        candidate.order_.reserve(current.task_count_);
        std::merge(
            unchanged.begin(), unchanged.end(),
            changed_order.begin(), changed_order.end(),
            std::back_inserter(candidate.order_), before);
        candidate.effective_cost_levels_ = current.effective_cost_levels_;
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
    }

    friend class Ordered;
};

struct OrderPlanning {
    PlanAction action{PlanAction::rebuild};
    std::size_t changed_tasks{};
    std::uint64_t revision{};
    std::optional<ScoreRevision> score_revision;
};

class Ordered {
public:
    explicit Ordered(
        OrderingPolicy policy = OrderingPolicy::automatic(),
        std::size_t grain = 1,
        bool remote_fallback = false) noexcept
        : policy_(policy), grain_(std::max<std::size_t>(1, grain)),
          remote_fallback_(remote_fallback) {}

    Ordered(const Ordered&) = delete;
    Ordered& operator=(const Ordered&) = delete;

    [[nodiscard]] const OrderingPolicy& policy() const noexcept {
        return policy_;
    }

    [[nodiscard]] std::size_t grain() const noexcept { return grain_; }

    [[nodiscard]] bool remote_fallback() const noexcept {
        return remote_fallback_;
    }

    [[nodiscard]] std::uint64_t revision() const noexcept {
        return revision_;
    }

    [[nodiscard]] const OrderPlan& plan() const noexcept { return plan_; }

    void reserve(std::size_t tasks) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        scores_.reserve(tasks);
        plan_.reserve(tasks);
        scratch_.reserve(tasks);
        locality_projection_.reserve(tasks);
    }

    void reset() {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        plan_.clear();
        scores_.clear();
        active_policy_ = {};
        score_revision_.reset();
        initialized_ = false;
        revision_ = 0;
        locality_projection_.reset();
    }

    void set_policy(OrderingPolicy policy) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        if (policy_ == policy) return;
        policy_ = policy;
        initialized_ = false;
    }

    void set_grain(std::size_t grain) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        grain_ = std::max<std::size_t>(1, grain);
    }

    void set_remote_fallback(bool enabled) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        remote_fallback_ = enabled;
    }

    template <typename Score, typename Execute>
    decltype(auto) execute(
        std::size_t task_count,
        Score&& score,
        Execute&& execute) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        collect_all_scores(task_count, std::forward<Score>(score));
        const auto planning = refresh(std::nullopt);
        return std::invoke(
            std::forward<Execute>(execute), std::as_const(plan_), planning);
    }

    template <typename Score, typename Execute>
    decltype(auto) execute(
        std::size_t task_count,
        Score&& score,
        std::span<const std::size_t> changed_tasks,
        Execute&& execute) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        const auto normalized = prepare_changed_scores(
            task_count, std::forward<Score>(score), changed_tasks);
        const auto planning = refresh(
            std::nullopt, normalized, scores_.size() == task_count);
        return std::invoke(
            std::forward<Execute>(execute), std::as_const(plan_), planning);
    }

    template <typename Score, typename Execute>
    decltype(auto) execute(
        std::size_t task_count,
        ScoreRevision score_revision,
        Score&& score,
        Execute&& execute) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        if (can_reuse(task_count, score_revision)) {
            return std::invoke(
                std::forward<Execute>(execute), std::as_const(plan_),
                reuse_planning());
        }
        if (has_scores(task_count) && same_score_revision(score_revision)) {
            scratch_.candidate_scores.assign(scores_.begin(), scores_.end());
            scratch_.candidate_score_summary_valid = false;
        } else {
            collect_all_scores(task_count, std::forward<Score>(score));
        }
        const auto planning = refresh(score_revision);
        return std::invoke(
            std::forward<Execute>(execute), std::as_const(plan_), planning);
    }

    template <typename Score, typename Execute>
    decltype(auto) execute(
        std::size_t task_count,
        ScoreRevision score_revision,
        Score&& score,
        std::span<const std::size_t> changed_tasks,
        Execute&& execute) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        OrderPlanBuilder::normalize_changes(
            scratch_.normalized_changes, changed_tasks, task_count);
        if (can_reuse(task_count, score_revision)) {
            return std::invoke(
                std::forward<Execute>(execute), std::as_const(plan_),
                reuse_planning());
        }

        const bool complete_changes = has_scores(task_count);
        if (!complete_changes) {
            collect_all_scores(task_count, std::forward<Score>(score));
        } else {
            scratch_.candidate_scores.assign(scores_.begin(), scores_.end());
            scratch_.candidate_score_summary_valid = false;
            if (!same_score_revision(score_revision)) {
                for (const auto task : scratch_.normalized_changes) {
                    scratch_.candidate_scores[task] = checked_score(
                        std::invoke(score, task));
                }
            }
        }
        const auto planning = refresh(
            score_revision, scratch_.normalized_changes, complete_changes);
        return std::invoke(
            std::forward<Execute>(execute), std::as_const(plan_), planning);
    }

    template <typename Backend, typename Score, typename Placement,
              typename Execute>
        requires (::paralance::detail::task_set::fixed::PlacementProvider<
            Placement>)
    decltype(auto) execute_with_placement(
        Backend& workers,
        std::size_t task_count,
        Score&& score,
        Placement&& placement,
        Execute&& execute) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        collect_all_scores(task_count, std::forward<Score>(score));
        const auto planning = refresh(std::nullopt);
        return project_and_execute(
            workers, std::forward<Placement>(placement), planning,
            std::forward<Execute>(execute));
    }

    template <typename Backend, typename Score, typename Placement,
              typename Execute>
        requires (::paralance::detail::task_set::fixed::PlacementProvider<
            Placement>)
    decltype(auto) execute_with_placement(
        Backend& workers,
        std::size_t task_count,
        Score&& score,
        std::span<const std::size_t> changed_tasks,
        Placement&& placement,
        Execute&& execute) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        const auto normalized = prepare_changed_scores(
            task_count, std::forward<Score>(score), changed_tasks);
        const auto planning = refresh(
            std::nullopt, normalized, scores_.size() == task_count);
        return project_and_execute(
            workers, std::forward<Placement>(placement), planning,
            std::forward<Execute>(execute));
    }

    template <typename Backend, typename Score, typename Placement,
              typename Execute>
        requires (::paralance::detail::task_set::fixed::PlacementProvider<
            Placement>)
    decltype(auto) execute_with_placement(
        Backend& workers,
        std::size_t task_count,
        ScoreRevision score_revision,
        Score&& score,
        Placement&& placement,
        Execute&& execute) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        OrderPlanning planning;
        if (can_reuse(task_count, score_revision)) {
            planning = reuse_planning();
        } else {
            if (has_scores(task_count) &&
                same_score_revision(score_revision)) {
                scratch_.candidate_scores.assign(
                    scores_.begin(), scores_.end());
                scratch_.candidate_score_summary_valid = false;
            } else {
                collect_all_scores(task_count, std::forward<Score>(score));
            }
            planning = refresh(score_revision);
        }
        return project_and_execute(
            workers, std::forward<Placement>(placement), planning,
            std::forward<Execute>(execute));
    }

    template <typename Backend, typename Score, typename Placement,
              typename Execute>
        requires (::paralance::detail::task_set::fixed::PlacementProvider<
            Placement>)
    decltype(auto) execute_with_placement(
        Backend& workers,
        std::size_t task_count,
        ScoreRevision score_revision,
        Score&& score,
        std::span<const std::size_t> changed_tasks,
        Placement&& placement,
        Execute&& execute) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        OrderPlanBuilder::normalize_changes(
            scratch_.normalized_changes, changed_tasks, task_count);
        OrderPlanning planning;
        if (can_reuse(task_count, score_revision)) {
            planning = reuse_planning();
        } else {
            const bool complete_changes = has_scores(task_count);
            if (!complete_changes) {
                collect_all_scores(task_count, std::forward<Score>(score));
            } else {
                scratch_.candidate_scores.assign(
                    scores_.begin(), scores_.end());
                scratch_.candidate_score_summary_valid = false;
                if (!same_score_revision(score_revision)) {
                    for (const auto task : scratch_.normalized_changes) {
                        scratch_.candidate_scores[task] = checked_score(
                            std::invoke(score, task));
                    }
                }
            }
            planning = refresh(
                score_revision, scratch_.normalized_changes,
                complete_changes);
        }
        return project_and_execute(
            workers, std::forward<Placement>(placement), planning,
            std::forward<Execute>(execute));
    }

private:
    template <typename Backend, typename Placement, typename Execute>
    decltype(auto) project_and_execute(
        Backend& workers,
        Placement&& placement,
        OrderPlanning planning,
        Execute&& execute) {
        locality_projection_.prepare(
            workers, plan_.task_count(), revision_, remote_fallback_,
            placement,
            [&](std::size_t position) {
                return plan_.task_at(position);
            });
        return std::invoke(
            std::forward<Execute>(execute), std::as_const(plan_),
            locality_projection_, planning);
    }

    [[nodiscard]] OrderingPolicy resolved_policy(
        std::span<const std::uint64_t> scores) {
        auto resolved = policy_;
        if (resolved.mode != OrderingMode::automatic ||
            resolved.effective_cost_levels != 0 || scores.empty()) {
            return resolved;
        }
        auto& levels = scratch_.level_ranks;
        levels.clear();
        levels.reserve(std::min(
            scores.size(), resolved.maximum_bucket_levels + 1));
        for (const auto score : scores) {
            levels.try_emplace(score, 0);
            if (levels.size() > resolved.maximum_bucket_levels) {
                return resolved;
            }
        }
        resolved.effective_cost_levels = levels.size();
        return resolved;
    }

    [[nodiscard]] static std::uint64_t checked_score(auto&& score) {
        return ::paralance::detail::checked_nonnegative_u64(
            std::forward<decltype(score)>(score), "ordered task score");
    }

    template <typename Score>
    void collect_all_scores(std::size_t task_count, Score&& score) {
        auto& candidate = scratch_.candidate_scores;
        scratch_.candidate_score_summary_valid = false;
        candidate.clear();
        candidate.reserve(task_count);
        if (task_count != 0) {
            const auto first = checked_score(std::invoke(score, std::size_t{0}));
            candidate.push_back(first);
            scratch_.candidate_score_summary.minimum = first;
            scratch_.candidate_score_summary.maximum = first;
        }
        std::size_t task = 1;
        for (; task + 1 < task_count; task += 2) {
            const auto first = checked_score(std::invoke(score, task));
            candidate.push_back(first);
            const auto second = checked_score(std::invoke(score, task + 1));
            candidate.push_back(second);
            const auto [local_minimum, local_maximum] =
                std::minmax(first, second);
            scratch_.candidate_score_summary.minimum = std::min(
                scratch_.candidate_score_summary.minimum, local_minimum);
            scratch_.candidate_score_summary.maximum = std::max(
                scratch_.candidate_score_summary.maximum, local_maximum);
        }
        if (task < task_count) {
            const auto value = checked_score(std::invoke(score, task));
            candidate.push_back(value);
            scratch_.candidate_score_summary.minimum = std::min(
                scratch_.candidate_score_summary.minimum, value);
            scratch_.candidate_score_summary.maximum = std::max(
                scratch_.candidate_score_summary.maximum, value);
        }
        scratch_.candidate_score_summary.all_equal =
            candidate.empty() ||
            scratch_.candidate_score_summary.minimum ==
                scratch_.candidate_score_summary.maximum;
        scratch_.candidate_score_summary_valid = true;
    }

    template <typename Score>
    [[nodiscard]] std::span<const std::size_t> prepare_changed_scores(
        std::size_t task_count,
        Score&& score,
        std::span<const std::size_t> changed_tasks) {
        OrderPlanBuilder::normalize_changes(
            scratch_.normalized_changes, changed_tasks, task_count);
        if (!has_scores(task_count)) {
            collect_all_scores(task_count, std::forward<Score>(score));
            return {};
        }
        scratch_.candidate_scores.assign(scores_.begin(), scores_.end());
        scratch_.candidate_score_summary_valid = false;
        for (const auto task : scratch_.normalized_changes) {
            scratch_.candidate_scores[task] = checked_score(
                std::invoke(score, task));
        }
        return scratch_.normalized_changes;
    }

    [[nodiscard]] bool has_scores(std::size_t task_count) const noexcept {
        return scores_.size() == task_count;
    }

    [[nodiscard]] bool same_score_revision(
        ScoreRevision score_revision) const noexcept {
        return score_revision_.has_value() &&
            *score_revision_ == score_revision;
    }

    [[nodiscard]] bool can_reuse(
        std::size_t task_count,
        ScoreRevision score_revision) const noexcept {
        return initialized_ && plan_.task_count() == task_count &&
            has_scores(task_count) && same_score_revision(score_revision);
    }

    [[nodiscard]] OrderPlanning reuse_planning() const noexcept {
        return {PlanAction::reuse, 0, revision_, score_revision_};
    }

    [[nodiscard]] OrderPlanning refresh(
        std::optional<ScoreRevision> score_revision,
        std::span<const std::size_t> declared_changes = {},
        bool changes_are_complete = false) {
        auto& candidate_scores = scratch_.candidate_scores;
        const auto resolved = resolved_policy(candidate_scores);
        auto& changed = scratch_.changed_tasks;
        changed.clear();
        const bool comparable = scores_.size() == candidate_scores.size();
        if (comparable) {
            if (!changes_are_complete) {
                for (std::size_t task = 0; task < scores_.size(); ++task) {
                    if (scores_[task] != candidate_scores[task]) {
                        changed.push_back(task);
                    }
                }
            } else {
                changed.reserve(declared_changes.size());
                for (const auto task : declared_changes) {
                    if (scores_[task] != candidate_scores[task]) {
                        changed.push_back(task);
                    }
                }
            }
        }
        const bool requires_rebuild =
            !initialized_ ||
            plan_.task_count() != candidate_scores.size() ||
            active_policy_ != resolved;
        if (requires_rebuild) {
            build_candidate_plan(candidate_scores, resolved);
            plan_.swap(scratch_.candidate_plan);
            scores_.swap(candidate_scores);
            scratch_.candidate_score_summary_valid = false;
            active_policy_ = resolved;
            score_revision_ = score_revision;
            initialized_ = true;
            ++revision_;
            return {
                PlanAction::rebuild,
                comparable ? changed.size() : scores_.size(),
                revision_, score_revision_};
        }
        if (changed.empty()) {
            score_revision_ = score_revision;
            scratch_.candidate_score_summary_valid = false;
            return reuse_planning();
        }

        // Bucket rebuild is linear in N and was consistently faster than the
        // generic remove/sort/merge update, even for very small K. Radix
        // rebuild has a much larger constant; the decision benchmark measured
        // a stable end-to-end update win through 10%, but not at 25%.
        // Comparison remains unchanged because that strategy was not part of
        // the bucket/radix crossover experiment.
        std::size_t update_limit{};
        switch (plan_.kind()) {
            case OrderPlanKind::radix:
                update_limit = std::max<std::size_t>(
                    1, candidate_scores.size() / 10);
                break;
            case OrderPlanKind::comparison:
                update_limit = std::max<std::size_t>(
                    1, candidate_scores.size() / 4);
                break;
            case OrderPlanKind::identity:
            case OrderPlanKind::bucketed:
                break;
        }
        if (changed.size() <= update_limit &&
            OrderPlanBuilder::can_update(plan_, candidate_scores.size())) {
            OrderPlanBuilder::update_in_place(
                scratch_.candidate_plan, plan_, candidate_scores,
                changed, scratch_);
            plan_.swap(scratch_.candidate_plan);
            scores_.swap(candidate_scores);
            scratch_.candidate_score_summary_valid = false;
            score_revision_ = score_revision;
            ++revision_;
            return {
                PlanAction::update, changed.size(), revision_,
                score_revision_};
        }

        build_candidate_plan(candidate_scores, resolved);
        plan_.swap(scratch_.candidate_plan);
        scores_.swap(candidate_scores);
        scratch_.candidate_score_summary_valid = false;
        score_revision_ = score_revision;
        ++revision_;
        return {
            PlanAction::rebuild, changed.size(), revision_, score_revision_};
    }

    void build_candidate_plan(
        std::span<const std::uint64_t> candidate_scores,
        const OrderingPolicy& resolved) {
        if (scratch_.candidate_score_summary_valid) {
            OrderPlanBuilder::build_in_place(
                scratch_.candidate_plan, candidate_scores, resolved,
                scratch_.candidate_score_summary, scratch_);
            return;
        }
        OrderPlanBuilder::build_in_place(
            scratch_.candidate_plan, candidate_scores, resolved, scratch_);
    }

    OrderingPolicy policy_{OrderingPolicy::automatic()};
    OrderingPolicy active_policy_{};
    std::size_t grain_{1};
    bool remote_fallback_{};
    OrderPlan plan_;
    std::vector<std::uint64_t> scores_;
    ordered_detail::Scratch scratch_;
    ::paralance::detail::task_set::fixed::LocalityProjection
        locality_projection_;
    std::optional<ScoreRevision> score_revision_;
    std::uint64_t revision_{};
    bool initialized_{};
    std::atomic_flag active_run_ = ATOMIC_FLAG_INIT;
};

}  // namespace paralance::task_set::fixed
