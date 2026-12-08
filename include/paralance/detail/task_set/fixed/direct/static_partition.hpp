#pragma once

#include "paralance/detail/common.hpp"
#include "paralance/detail/invoke.hpp"
#include "paralance/run_policy/cancellation.hpp"
#include "paralance/task_set/fixed/static_partition.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>

namespace paralance::detail::task_set::fixed::direct {

[[nodiscard]] inline ::paralance::task_set::fixed::Range partition_range(
    std::size_t count,
    std::size_t partitions,
    std::size_t partition) noexcept {
    const auto base = count / partitions;
    const auto remainder = count % partitions;
    const auto begin = partition * base + std::min(partition, remainder);
    const auto length = base + (partition < remainder ? 1 : 0);
    return {begin, begin + length};
}

template <typename Backend, typename Observer, typename Function>
void static_partition(
    Backend& workers,
    ::paralance::task_set::fixed::StaticPartition tasks,
    Observer& observer,
    Function& function,
    run_policy::CancellationToken token) {
    if (tasks.count == 0) return;
    const auto requested = tasks.partitions == 0
        ? static_cast<std::size_t>(workers.effective_worker_count())
        : tasks.partitions;
    const auto partitions = std::min(
        tasks.count, std::max<std::size_t>(1, requested));
    std::atomic<std::size_t> completed{0};
    const auto active_workers = std::max<std::size_t>(
        1, workers.effective_worker_count());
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
                std::size_t first{};
                std::size_t end{};
                std::size_t stride{1};
                if (active_workers == 1) {
                    end = partitions;
                } else if (
                    tasks.assignment ==
                    ::paralance::task_set::fixed::PartitionAssignment::cyclic) {
                    first = worker.slot;
                    end = partitions;
                    stride = active_workers;
                } else {
                    const auto base = partitions / active_workers;
                    const auto remainder = partitions % active_workers;
                    first = worker.slot * base +
                        std::min<std::size_t>(worker.slot, remainder);
                    end = first + base +
                        (worker.slot < remainder ? 1 : 0);
                }
                for (auto partition = first;
                     partition < end;
                     partition += stride) {
                    if (active_token.stop_requested()) return;
                    const auto range = partition_range(
                        tasks.count, partitions, partition);
                    observer.task_start(worker.slot);
                    try {
                        ::paralance::detail::invoke_task_range(
                            function, range, worker, active_token);
                    } catch (...) {
                        observer.task_finish(
                            worker.slot, run_policy::TaskOutcome::failed);
                        throw;
                    }
                    observer.task_finish(
                        worker.slot, run_policy::TaskOutcome::completed);
                    ++locally_completed;
                }
            },
            token);
    } catch (...) {
        observer.execute_finish();
        throw;
    }
    observer.execute_finish();
    if (completed.load(std::memory_order_relaxed) != partitions) {
        throw run_policy::Canceled{};
    }
}

}  // namespace paralance::detail::task_set::fixed::direct
