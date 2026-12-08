#pragma once

#include "paralance/detail/common.hpp"
#include "paralance/detail/invoke.hpp"
#include "paralance/run_policy/cancellation.hpp"
#include "paralance/task_set/fixed/atomic_chunks.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <utility>

namespace paralance::detail::task_set::fixed::direct {

template <typename Backend, typename Observer, typename Function>
void atomic_indices(
    Backend& workers,
    ::paralance::task_set::fixed::AtomicChunks tasks,
    Observer& observer,
    Function& function,
    run_policy::CancellationToken token) {
    if (tasks.count == 0) return;
    const auto grain = std::max<std::size_t>(1, tasks.grain);
    std::atomic<std::size_t> next{0};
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
                    const auto begin = next.fetch_add(
                        grain, std::memory_order_relaxed);
                    if (begin >= tasks.count) return;
                    const auto end = begin + std::min(
                        grain, tasks.count - begin);
                    for (auto index = begin; index < end; ++index) {
                        if (active_token.stop_requested()) return;
                        observer.task_start(worker.slot);
                        try {
                            ::paralance::detail::invoke_task_index(
                                function, index, worker, active_token);
                        } catch (...) {
                            observer.task_finish(
                                worker.slot, run_policy::TaskOutcome::failed);
                            throw;
                        }
                        observer.task_finish(
                            worker.slot, run_policy::TaskOutcome::completed);
                        ++locally_completed;
                    }
                }
            },
            token);
    } catch (...) {
        observer.execute_finish();
        throw;
    }
    observer.execute_finish();
    if (completed.load(std::memory_order_relaxed) != tasks.count) {
        throw run_policy::Canceled{};
    }
}

template <typename Backend, typename Observer, typename Function>
void atomic_ranges(
    Backend& workers,
    ::paralance::task_set::fixed::AtomicChunkRanges tasks,
    Observer& observer,
    Function& function,
    run_policy::CancellationToken token) {
    if (tasks.count == 0) return;
    const auto grain = std::max<std::size_t>(1, tasks.grain);
    const auto chunks = ::paralance::detail::chunk_count(tasks.count, grain);
    std::atomic<std::size_t> next{0};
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
                    std::size_t chunk{};
                    if (!::paralance::detail::claim_next(
                            next, chunks, chunk)) return;
                    if (active_token.stop_requested()) return;
                    const auto begin = chunk * grain;
                    const auto end = begin + std::min(
                        grain, tasks.count - begin);
                    observer.task_start(worker.slot);
                    try {
                        ::paralance::detail::invoke_task_range(
                            function,
                            ::paralance::task_set::fixed::Range{begin, end},
                            worker, active_token);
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
    if (completed.load(std::memory_order_relaxed) != chunks) {
        throw run_policy::Canceled{};
    }
}

}  // namespace paralance::detail::task_set::fixed::direct
