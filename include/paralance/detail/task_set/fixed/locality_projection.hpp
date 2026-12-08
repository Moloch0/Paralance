#pragma once

#include "paralance/backend/worker.hpp"
#include "paralance/detail/common.hpp"
#include "paralance/detail/invoke.hpp"
#include "paralance/locality.hpp"
#include "paralance/run_policy/cancellation.hpp"
#include "paralance/run_policy/observation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace paralance::detail::task_set::fixed {

template <typename Provider>
concept PlacementProvider = requires(Provider& provider, std::size_t task) {
    { std::invoke(provider, task) } ->
        std::convertible_to<::paralance::locality::Placement>;
};

struct LocalityExecution {
    std::uint64_t preferred_executions{};
    std::uint64_t nonpreferred_executions{};
    std::uint64_t unplaced_executions{};
    std::uint64_t projection_revision{};
};

// A topology-dependent view over a backend-independent task order. The first
// implementation deliberately accepts only tasks with a preferred domain.
// This permits one source cursor per domain and avoids a per-task claim CAS.
class LocalityProjection {
public:
    struct Claim {
        std::span<const std::size_t> tasks;
        bool preferred{};
    };

    void reserve(std::size_t tasks) {
        placements_.reserve(tasks);
        candidate_placements_.reserve(tasks);
    }

    void reset() {
        placements_.clear();
        candidate_placements_.clear();
        source_domains_.clear();
        source_tasks_.clear();
        active_domains_.clear();
        source_index_.fill(no_source);
        cursor_count_ = 0;
        order_revision_ = 0;
        projection_revision_ = 0;
        initialized_ = false;
    }

    [[nodiscard]] std::uint64_t revision() const noexcept {
        return projection_revision_;
    }

    template <typename Backend, PlacementProvider Placement, typename TaskAt>
    void prepare(
        Backend& workers,
        std::size_t task_count,
        std::uint64_t order_revision,
        bool remote_fallback,
        Placement&& placement,
        TaskAt&& task_at) {
        collect_placements(task_count, placement);
        auto active_domains = collect_active_domains(workers);
        const bool topology_changed = active_domains_ != active_domains;
        const bool projection_changed =
            !initialized_ || placements_changed_ || topology_changed ||
            order_revision_ != order_revision ||
            remote_fallback_ != remote_fallback;
        if (projection_changed) {
            // A failed validation or allocation must not leave an old
            // projection marked reusable against newly accepted placements.
            initialized_ = false;
            build_projection(
                active_domains, task_count, remote_fallback,
                std::forward<TaskAt>(task_at));
            active_domains_.swap(active_domains);
            order_revision_ = order_revision;
            remote_fallback_ = remote_fallback;
            initialized_ = true;
            ++projection_revision_;
        }
        reset_cursors();
    }

    [[nodiscard]] std::optional<Claim> claim(
        ::paralance::locality::Domain worker_domain,
        std::size_t grain) noexcept {
        grain = std::max<std::size_t>(1, grain);
        if (worker_domain < source_index_.size()) {
            const auto local = source_index_[worker_domain];
            if (local != no_source) {
                if (auto claim = claim_from(local, grain, true)) return claim;
            }
        }
        if (!remote_fallback_) return std::nullopt;
        for (std::size_t source = 0; source < source_tasks_.size(); ++source) {
            if (source_domains_[source] == worker_domain) continue;
            if (auto claim = claim_from(source, grain, false)) return claim;
        }
        return std::nullopt;
    }

private:
    struct alignas(64) DomainCursor {
        std::atomic<std::size_t> next{};
    };

    static_assert(sizeof(DomainCursor) >= 64);

    static constexpr std::size_t no_source =
        std::numeric_limits<std::size_t>::max();

    template <typename Backend>
    [[nodiscard]] static std::vector<::paralance::locality::Domain>
    collect_active_domains(Backend& workers) {
        std::vector<::paralance::locality::Domain> result;
        result.reserve(workers.worker_count());
        for (std::size_t worker = 0; worker < workers.worker_count(); ++worker) {
            const auto domain = workers.worker_domain(worker);
            if (domain >= 64) {
                throw std::out_of_range(
                    "fixed locality backend domain is out of range");
            }
            result.push_back(domain);
        }
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
        if (result.empty()) {
            throw std::invalid_argument(
                "fixed locality needs at least one active domain");
        }
        return result;
    }

    template <PlacementProvider Placement>
    void collect_placements(std::size_t task_count, Placement& placement) {
        candidate_placements_.clear();
        candidate_placements_.reserve(task_count);
        for (std::size_t task = 0; task < task_count; ++task) {
            auto value = static_cast<::paralance::locality::Placement>(
                std::invoke(placement, task));
            if (!value.valid()) {
                throw std::invalid_argument(
                    "fixed task placement is invalid");
            }
            if (!value.has_preference()) {
                throw std::invalid_argument(
                    "fixed locality currently requires a preferred domain");
            }
            candidate_placements_.push_back(value);
        }
        placements_changed_ = placements_ != candidate_placements_;
        if (placements_changed_) {
            placements_.swap(candidate_placements_);
        }
    }

    template <typename TaskAt>
    void build_projection(
        const std::vector<::paralance::locality::Domain>& active_domains,
        std::size_t task_count,
        bool remote_fallback,
        TaskAt&& task_at) {
        source_domains_.clear();
        source_tasks_.clear();
        source_index_.fill(no_source);

        std::array<bool, 64> active{};
        for (const auto domain : active_domains) active[domain] = true;
        for (const auto& placement : placements_) {
            if (remote_fallback) {
                for (const auto domain : active_domains) {
                    if (!placement.allows(domain)) {
                        throw std::invalid_argument(
                            "remote fallback requires every task placement "
                            "to allow every active backend domain");
                    }
                }
            } else if (!active[placement.preferred_domain]) {
                throw std::invalid_argument(
                    "strict fixed placement has no worker in its preferred "
                    "domain");
            }
            if (source_index_[placement.preferred_domain] == no_source) {
                source_index_[placement.preferred_domain] =
                    source_domains_.size();
                source_domains_.push_back(placement.preferred_domain);
                source_tasks_.emplace_back();
            }
        }
        for (std::size_t position = 0; position < task_count; ++position) {
            const auto task = static_cast<std::size_t>(
                std::invoke(task_at, position));
            if (task >= task_count) {
                throw std::out_of_range(
                    "fixed locality order contains an invalid task");
            }
            const auto source = source_index_[
                placements_[task].preferred_domain];
            source_tasks_[source].push_back(task);
        }
        allocate_cursors(source_tasks_.size());
    }

    void allocate_cursors(std::size_t count) {
        if (cursor_count_ == count) return;
        cursors_ = count == 0
            ? nullptr
            : std::make_unique<DomainCursor[]>(count);
        cursor_count_ = count;
    }

    void reset_cursors() noexcept {
        for (std::size_t source = 0; source < cursor_count_; ++source) {
            cursors_[source].next.store(0, std::memory_order_relaxed);
        }
    }

    [[nodiscard]] std::optional<Claim> claim_from(
        std::size_t source,
        std::size_t grain,
        bool preferred) noexcept {
        const auto begin = cursors_[source].next.fetch_add(
            grain, std::memory_order_relaxed);
        const auto& tasks = source_tasks_[source];
        if (begin >= tasks.size()) return std::nullopt;
        const auto count = std::min(grain, tasks.size() - begin);
        return Claim{
            std::span<const std::size_t>(tasks).subspan(begin, count),
            preferred};
    }

    std::vector<::paralance::locality::Placement> placements_;
    std::vector<::paralance::locality::Placement> candidate_placements_;
    std::vector<::paralance::locality::Domain> active_domains_;
    std::vector<::paralance::locality::Domain> source_domains_;
    std::vector<std::vector<std::size_t>> source_tasks_;
    std::array<std::size_t, 64> source_index_{};
    std::unique_ptr<DomainCursor[]> cursors_;
    std::size_t cursor_count_{};
    std::uint64_t order_revision_{};
    std::uint64_t projection_revision_{};
    bool remote_fallback_{};
    bool placements_changed_{};
    bool initialized_{};
};

template <bool TrackLocality, typename Backend, typename Observer,
          typename Function>
LocalityExecution projected_atomic_indices(
    Backend& workers,
    LocalityProjection& projection,
    std::size_t task_count,
    std::size_t grain,
    Observer& observer,
    Function& function,
    run_policy::CancellationToken token) {
    LocalityExecution result;
    result.projection_revision = projection.revision();
    if (task_count == 0) return result;

    struct WorkerCounts {
        std::uint64_t preferred{};
        std::uint64_t remote{};
    };
    std::vector<WorkerCounts> counts;
    if constexpr (TrackLocality) counts.resize(workers.worker_count());
    std::atomic<std::size_t> completed{0};
    observer.execute_start();
    try {
        workers.dispatch(
            [&](::paralance::backend::Worker worker,
                run_policy::CancellationToken active_token) {
                std::size_t locally_completed{};
                auto publish_completion = ::paralance::detail::ScopeExit(
                    [&]() noexcept {
                        completed.fetch_add(
                            locally_completed, std::memory_order_relaxed);
                    });
                while (!active_token.stop_requested()) {
                    auto claim = projection.claim(worker.domain, grain);
                    if (!claim) return;
                    for (const auto task : claim->tasks) {
                        if (active_token.stop_requested()) return;
                        observer.task_start(worker.slot);
                        try {
                            ::paralance::detail::invoke_task_index(
                                function, task, worker, active_token);
                        } catch (...) {
                            observer.task_finish(
                                worker.slot,
                                run_policy::TaskOutcome::failed);
                            throw;
                        }
                        observer.task_finish(
                            worker.slot,
                            run_policy::TaskOutcome::completed);
                        ++locally_completed;
                        if constexpr (TrackLocality) {
                            if (claim->preferred) {
                                ++counts[worker.slot].preferred;
                            } else {
                                ++counts[worker.slot].remote;
                            }
                        }
                    }
                }
            },
            token);
    } catch (...) {
        observer.execute_finish();
        throw;
    }
    observer.execute_finish();
    if (completed.load(std::memory_order_relaxed) != task_count) {
        throw run_policy::Canceled{};
    }
    if constexpr (TrackLocality) {
        for (const auto& worker : counts) {
            result.preferred_executions += worker.preferred;
            result.nonpreferred_executions += worker.remote;
        }
    }
    return result;
}

}  // namespace paralance::detail::task_set::fixed
