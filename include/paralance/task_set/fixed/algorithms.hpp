#pragma once

#include "paralance/detail/common.hpp"
#include "paralance/detail/invoke.hpp"
#include "paralance/run.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace paralance::task_set::fixed {

template <typename Backend, typename Map>
auto map_ordered(
    Backend& workers,
    std::size_t count,
    std::size_t grain,
    Map&& map,
    run_policy::CancellationToken token = {}) {
    using Result = std::remove_cvref_t<decltype(
        ::paralance::detail::invoke_task_index(
            map, std::size_t{}, backend::Worker{}, token))>;
    static_assert(!std::is_void_v<Result>,
                  "map_ordered requires a non-void result");
    std::vector<std::optional<Result>> slots(count);
    ::paralance::run(
        workers, AtomicChunks{count, grain, 1},
        [&](std::size_t index, backend::Worker worker,
            const run_policy::CancellationToken& active_token) {
            slots[index].emplace(
                ::paralance::detail::invoke_task_index(
                    map, index, worker, active_token));
        },
        run_policy::Cancellation{token});
    std::vector<Result> result;
    result.reserve(count);
    for (auto& slot : slots) result.push_back(std::move(*slot));
    return result;
}

template <typename Backend, typename T, typename Map, typename Reduce>
T reduce_deterministic(
    Backend& workers,
    std::size_t count,
    std::size_t grain,
    T initial,
    Map&& map,
    Reduce&& reduce,
    run_policy::CancellationToken token = {}) {
    if (count == 0) return initial;
    grain = std::max<std::size_t>(1, grain);
    const auto chunks = ::paralance::detail::chunk_count(count, grain);
    std::vector<std::optional<T>> current(chunks);
    ::paralance::run(
        workers, AtomicChunks{chunks, 1, 1},
        [&](std::size_t chunk, backend::Worker worker,
            const run_policy::CancellationToken& active_token) {
            const auto begin = chunk * grain;
            const auto end = begin + std::min(grain, count - begin);
            auto mapped = [&](std::size_t index) -> T {
                return ::paralance::detail::invoke_task_index(
                    map, index, worker, active_token);
            };
            T value = mapped(begin);
            for (auto index = begin + 1; index < end; ++index) {
                value = std::invoke(reduce, std::move(value), mapped(index));
            }
            current[chunk].emplace(std::move(value));
        },
        run_policy::Cancellation{token});

    while (current.size() > 1) {
        const auto pairs = current.size() / 2;
        const auto output_size = pairs + current.size() % 2;
        std::vector<std::optional<T>> next(output_size);
        ::paralance::run(
            workers, AtomicChunks{pairs, 1, 1},
            [&](std::size_t pair) {
                next[pair].emplace(std::invoke(
                    reduce, std::move(*current[2 * pair]),
                    std::move(*current[2 * pair + 1])));
            },
            run_policy::Cancellation{token});
        if (current.size() % 2 != 0) {
            next.back().emplace(std::move(*current.back()));
        }
        current = std::move(next);
    }
    return std::invoke(
        reduce, std::move(initial), std::move(*current.front()));
}

template <typename Backend, typename T, typename Map, typename Reduce>
T reduce_left(
    Backend& workers,
    std::size_t count,
    std::size_t grain,
    T initial,
    Map&& map,
    Reduce&& reduce,
    run_policy::CancellationToken token = {}) {
    auto values = map_ordered(
        workers, count, grain, std::forward<Map>(map), token);
    T result = std::move(initial);
    for (auto& value : values) {
        result = std::invoke(
            reduce, std::move(result), std::move(value));
    }
    return result;
}

}  // namespace paralance::task_set::fixed
