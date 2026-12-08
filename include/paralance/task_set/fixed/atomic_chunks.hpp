#pragma once

#include "paralance/detail/single_run_guard.hpp"
#include "paralance/detail/task_set/fixed/locality_projection.hpp"
#include "paralance/run_policy/reporting.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace paralance::task_set::fixed {

// A fixed index set claimed through a shared atomic chunk cursor. The callback
// is invoked once per index.
struct AtomicChunks {
    std::size_t count{};
    std::size_t grain{1};
    std::size_t minimum_parallel_size{1};
};

// The same claiming strategy, but the callback receives one claimed range at
// a time instead of one callback per index.
struct AtomicChunkRanges {
    std::size_t count{};
    std::size_t grain{1};
    std::size_t minimum_parallel_size{1};
};

struct PlacedAtomicChunksRunReport : run_policy::RunReport {
    std::uint64_t preferred_domain_executions{};
    std::uint64_t nonpreferred_domain_executions{};
    std::uint64_t unplaced_executions{};
    std::uint64_t projection_revision{};
};

// Explicit Placement path for a fixed index set. Ordinary AtomicChunks stays
// a separate value type and continues to use its single global cursor.
class PlacedAtomicChunks {
public:
    explicit PlacedAtomicChunks(
        std::size_t grain = 1,
        bool remote_fallback = false) noexcept
        : grain_(std::max<std::size_t>(1, grain)),
          remote_fallback_(remote_fallback) {}

    PlacedAtomicChunks(const PlacedAtomicChunks&) = delete;
    PlacedAtomicChunks& operator=(const PlacedAtomicChunks&) = delete;

    [[nodiscard]] std::size_t grain() const noexcept { return grain_; }
    [[nodiscard]] bool remote_fallback() const noexcept {
        return remote_fallback_;
    }

    void set_grain(std::size_t grain) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        grain_ = std::max<std::size_t>(1, grain);
    }

    void set_remote_fallback(bool enabled) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        remote_fallback_ = enabled;
    }

    void reserve(std::size_t tasks) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        projection_.reserve(tasks);
    }

    void reset() {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        projection_.reset();
    }

    template <bool TrackLocality, typename Backend, typename Placement,
              typename Observer, typename Function>
        requires (::paralance::detail::task_set::fixed::PlacementProvider<
            Placement>)
    ::paralance::detail::task_set::fixed::LocalityExecution execute(
        Backend& workers,
        std::size_t task_count,
        Placement&& placement,
        Observer& observer,
        Function& function,
        run_policy::CancellationToken token) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        projection_.prepare(
            workers, task_count, 0, remote_fallback_, placement,
            [](std::size_t position) noexcept { return position; });
        return ::paralance::detail::task_set::fixed::
            projected_atomic_indices<TrackLocality>(
                workers, projection_, task_count, grain_, observer,
                function, token);
    }

private:
    std::size_t grain_{1};
    bool remote_fallback_{};
    ::paralance::detail::task_set::fixed::LocalityProjection projection_;
    std::atomic_flag active_run_ = ATOMIC_FLAG_INIT;
};

}  // namespace paralance::task_set::fixed
