#pragma once

#include "paralance/backend/worker.hpp"
#include "paralance/run_policy/cancellation.hpp"
#include "paralance/task_set/fixed/contiguous_ranges.hpp"

#include <concepts>
#include <cstddef>
#include <functional>

namespace paralance::detail {

template <typename Function>
decltype(auto) invoke_task_index(
    Function& function,
    std::size_t index,
    ::paralance::backend::Worker worker,
    const run_policy::CancellationToken& token) {
    if constexpr (std::invocable<
                      Function&, std::size_t, ::paralance::backend::Worker,
                      run_policy::CancellationToken>) {
        return std::invoke(function, index, worker, token);
    } else if constexpr (std::invocable<
                             Function&, std::size_t, std::size_t,
                             run_policy::CancellationToken>) {
        return std::invoke(function, index, worker.slot, token);
    } else if constexpr (std::invocable<
                             Function&, std::size_t,
                             run_policy::CancellationToken>) {
        return std::invoke(function, index, token);
    } else if constexpr (std::invocable<
                             Function&, std::size_t, ::paralance::backend::Worker>) {
        return std::invoke(function, index, worker);
    } else if constexpr (std::invocable<
                             Function&, std::size_t, std::size_t>) {
        return std::invoke(function, index, worker.slot);
    } else {
        return std::invoke(function, index);
    }
}

template <typename Function>
decltype(auto) invoke_task_range(
    Function& function,
    task_set::fixed::Range range,
    ::paralance::backend::Worker worker,
    const run_policy::CancellationToken& token) {
    if constexpr (std::invocable<
                      Function&, task_set::fixed::Range, ::paralance::backend::Worker,
                      run_policy::CancellationToken>) {
        return std::invoke(function, range, worker, token);
    } else if constexpr (std::invocable<
                             Function&, std::size_t, std::size_t,
                             ::paralance::backend::Worker,
                             run_policy::CancellationToken>) {
        return std::invoke(
            function, range.begin, range.end, worker, token);
    } else if constexpr (std::invocable<
                             Function&, std::size_t, std::size_t,
                             std::size_t,
                             run_policy::CancellationToken>) {
        return std::invoke(
            function, range.begin, range.end, worker.slot, token);
    } else if constexpr (std::invocable<
                             Function&, task_set::fixed::Range,
                             run_policy::CancellationToken>) {
        return std::invoke(function, range, token);
    } else if constexpr (std::invocable<
                             Function&, std::size_t, std::size_t,
                             run_policy::CancellationToken>) {
        return std::invoke(function, range.begin, range.end, token);
    } else if constexpr (std::invocable<
                             Function&, task_set::fixed::Range,
                             ::paralance::backend::Worker>) {
        return std::invoke(function, range, worker);
    } else if constexpr (std::invocable<
                             Function&, std::size_t, std::size_t,
                             ::paralance::backend::Worker>) {
        return std::invoke(function, range.begin, range.end, worker);
    } else if constexpr (std::invocable<
                             Function&, task_set::fixed::Range,
                             std::size_t>) {
        return std::invoke(function, range, worker.slot);
    } else if constexpr (std::invocable<
                             Function&, task_set::fixed::Range>) {
        return std::invoke(function, range);
    } else if constexpr (std::invocable<
                             Function&, std::size_t, std::size_t,
                             std::size_t>) {
        return std::invoke(
            function, range.begin, range.end, worker.slot);
    } else {
        return std::invoke(function, range.begin, range.end);
    }
}

}  // namespace paralance::detail
