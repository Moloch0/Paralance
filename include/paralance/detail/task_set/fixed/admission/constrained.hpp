#pragma once

#include "paralance/backend/worker.hpp"
#include "paralance/detail/common.hpp"
#include "paralance/detail/invoke.hpp"
#include "paralance/detail/single_run_guard.hpp"
#include "paralance/run_policy/observation.hpp"
#include "paralance/run_policy/cancellation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace paralance::detail::task_set::fixed::admission {

template <typename Policy>
concept SizeOrderedAdmissionPolicy = requires(const Policy& policy) {
    { Policy::size_ordered_waiters } -> std::convertible_to<bool>;
    { policy.available_units() } -> std::convertible_to<std::uint64_t>;
} && static_cast<bool>(Policy::size_ordered_waiters);

template <typename Request, bool SizeOrdered>
class AdmissionWaiters;

// A black-box policy gives no safe incremental wakeup key. Rechecking every
// deferred request is therefore the explicit generic fallback.
template <typename Request>
class AdmissionWaiters<Request, false> {
public:
    template <typename Metadata>
    AdmissionWaiters(const std::vector<Request>& requests, const Metadata&) {
        tasks_.reserve(requests.size());
    }

    void defer(std::size_t task, const Request&) { tasks_.push_back(task); }

    template <typename States, typename State, typename PushReady>
    void wake(
        std::uint64_t,
        States& states,
        State waiting,
        State ready,
        PushReady& push_ready) {
        for (const auto task : tasks_) {
            if (states[task] != waiting) continue;
            states[task] = ready;
            push_ready(task);
        }
        tasks_.clear();
    }

private:
    std::vector<std::size_t> tasks_;
};

// Scalar requests are bucketed by size. A segment tree stores the best score
// per size range, so one release wakes only a collectively feasible subset.
template <>
class AdmissionWaiters<std::uint64_t, true> {
public:
    template <typename Metadata>
    AdmissionWaiters(
        const std::vector<std::uint64_t>& requests,
        const Metadata& metadata)
        : task_bucket_(requests.size()) {
        sizes_ = requests;
        std::sort(sizes_.begin(), sizes_.end());
        sizes_.erase(std::unique(sizes_.begin(), sizes_.end()), sizes_.end());

        std::vector<std::size_t> occurrences(sizes_.size());
        for (std::size_t task = 0; task < requests.size(); ++task) {
            const auto bucket = static_cast<std::size_t>(std::lower_bound(
                sizes_.begin(), sizes_.end(), requests[task]) - sizes_.begin());
            task_bucket_[task] = bucket;
            ++occurrences[bucket];
        }
        buckets_.resize(sizes_.size());
        for (std::size_t bucket = 0; bucket < buckets_.size(); ++bucket) {
            buckets_[bucket].reserve(occurrences[bucket]);
        }
        scores_.reserve(metadata.size());
        for (const auto& item : metadata) scores_.push_back(item.score);

        while (tree_base_ < sizes_.size()) tree_base_ *= 2;
        tree_.assign(tree_base_ * 2, Entry{});
    }

    void defer(std::size_t task, std::uint64_t) {
        const auto bucket = task_bucket_[task];
        auto& entries = buckets_[bucket];
        entries.push_back({scores_[task], task});
        std::push_heap(entries.begin(), entries.end(), EntryLess{});
        refresh(bucket);
    }

    template <typename States, typename State, typename PushReady>
    void wake(
        std::uint64_t available,
        States& states,
        State waiting,
        State ready,
        PushReady& push_ready) {
        while (true) {
            const auto eligible = static_cast<std::size_t>(std::upper_bound(
                sizes_.begin(), sizes_.end(), available) - sizes_.begin());
            const auto candidate = query_prefix(eligible);
            if (candidate.task == no_task) return;

            const auto bucket = task_bucket_[candidate.task];
            auto& entries = buckets_[bucket];
            std::pop_heap(entries.begin(), entries.end(), EntryLess{});
            const auto task = entries.back().task;
            entries.pop_back();
            refresh(bucket);
            if (states[task] != waiting) continue;

            states[task] = ready;
            push_ready(task);
            available -= sizes_[bucket];
        }
    }

private:
    static constexpr auto no_task = std::numeric_limits<std::size_t>::max();

    struct Entry {
        std::uint64_t score{};
        std::size_t task{no_task};
    };

    struct EntryLess {
        bool operator()(const Entry& left, const Entry& right) const noexcept {
            if (left.score != right.score) return left.score < right.score;
            return left.task > right.task;
        }
    };

    [[nodiscard]] static Entry better(Entry left, Entry right) noexcept {
        if (left.task == no_task) return right;
        if (right.task == no_task) return left;
        return EntryLess{}(left, right) ? right : left;
    }

    void refresh(std::size_t bucket) noexcept {
        auto position = tree_base_ + bucket;
        tree_[position] = buckets_[bucket].empty()
            ? Entry{}
            : buckets_[bucket].front();
        while (position > 1) {
            position /= 2;
            tree_[position] = better(
                tree_[position * 2], tree_[position * 2 + 1]);
        }
    }

    [[nodiscard]] Entry query_prefix(std::size_t end) const noexcept {
        Entry result;
        auto left = tree_base_;
        auto right = tree_base_ + end;
        while (left < right) {
            if (left % 2 != 0) result = better(result, tree_[left++]);
            if (right % 2 != 0) result = better(result, tree_[--right]);
            left /= 2;
            right /= 2;
        }
        return result;
    }

    std::vector<std::uint64_t> sizes_;
    std::vector<std::uint64_t> scores_;
    std::vector<std::size_t> task_bucket_;
    std::vector<std::vector<Entry>> buckets_;
    std::size_t tree_base_{1};
    std::vector<Entry> tree_;
};


class ConstrainedAdmissionState {
public:
    ConstrainedAdmissionState() = default;

    void reserve(
        std::size_t tasks,
        std::size_t distinct_conflict_keys = 0) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        metadata_.reserve(tasks);
        ready_.reserve(tasks);
        states_.reserve(tasks);
        blocker_count_.reserve(tasks);
        key_indices_.reserve(distinct_conflict_keys);
        key_occurrences_.reserve(distinct_conflict_keys);
        conflict_waiters_.reserve(distinct_conflict_keys);
        active_keys_.reserve(distinct_conflict_keys);
        normalized_keys_scratch_.reserve(distinct_conflict_keys);
    }

    void reset() {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        metadata_.clear();
        key_indices_.clear();
        key_occurrences_.clear();
        conflict_waiters_.clear();
        ready_.clear();
        states_.clear();
        blocker_count_.clear();
        active_keys_.clear();
        normalized_keys_scratch_.clear();
        ++metadata_generation_;
    }

    [[nodiscard]] std::uint64_t metadata_generation() const noexcept {
        return metadata_generation_;
    }

    template <typename Backend, typename Observer, typename Score,
              typename ConflictKeys, typename Request,
              typename AdmissionPolicy, typename Execute>
    ::paralance::task_set::fixed::ConstrainedRunReport execute(
        Backend& workers,
        std::size_t task_count,
        Score&& score,
        ConflictKeys&& conflict_keys,
        Request&& request,
        AdmissionPolicy& admission,
        Observer& observer,
        Execute&& execute,
        run_policy::CancellationToken token = {}) {
        return run_impl(
            workers,
            task_count, std::forward<Score>(score),
            std::forward<ConflictKeys>(conflict_keys),
            std::forward<Request>(request), admission,
            std::forward<Execute>(execute), observer, token);
    }

private:
    enum class TaskState : std::uint8_t {
        ready,
        conflict_wait,
        admission_wait,
        claimed,
        running,
        complete,
        failed,
        canceled,
    };

    struct TaskMetadata {
        std::uint64_t score{};
        std::vector<std::size_t> keys;
    };

    struct ReadyEntry {
        std::uint64_t score{};
        std::size_t task{};
    };

    struct ReadyLess {
        bool operator()(const ReadyEntry& left, const ReadyEntry& right) const {
            if (left.score != right.score) return left.score < right.score;
            return left.task > right.task;
        }
    };

    struct ConstrainedRunState {
        std::mutex mutex;
        std::condition_variable changed;
        std::size_t active{};
        std::size_t completed{};
        std::uint64_t completion_epoch{};
        std::atomic<std::uint64_t> deferrals{};
        std::atomic<bool> failed{};
    };

    template <typename Execute>
    static void invoke_execute(
        Execute& execute,
        std::size_t task,
        std::size_t worker,
        run_policy::CancellationToken token) {
        if constexpr (std::invocable<Execute&, std::size_t, std::size_t,
                                     run_policy::CancellationToken>) {
            std::invoke(execute, task, worker, token);
        } else if constexpr (std::invocable<
                                 Execute&, std::size_t, std::size_t>) {
            std::invoke(execute, task, worker);
        } else if constexpr (std::invocable<
                                 Execute&, std::size_t, run_policy::CancellationToken>) {
            std::invoke(execute, task, token);
        } else {
            std::invoke(execute, task);
        }
    }

    template <typename Backend, typename Observer, typename Score,
              typename ConflictKeys, typename Request,
              typename AdmissionPolicy, typename Execute>
    ::paralance::task_set::fixed::ConstrainedRunReport run_impl(
        Backend& workers,
        std::size_t task_count,
        Score&& score,
        ConflictKeys&& conflict_keys,
        Request&& request,
        AdmissionPolicy& admission,
        Execute&& execute,
        Observer& observer,
        run_policy::CancellationToken token) {
        ::paralance::detail::SingleRunGuard run_guard(active_run_);
        using RequestValue = std::remove_cvref_t<decltype(
            std::invoke(request, std::size_t{}))>;
        static_assert(noexcept(admission.try_acquire(
                          std::declval<const RequestValue&>())),
                      "admission try_acquire must be noexcept");
        static_assert(noexcept(admission.release(
                          std::declval<const RequestValue&>())),
                      "admission release must be noexcept");

        if constexpr (requires { admission.begin_run(); }) {
            static_assert(noexcept(admission.begin_run()),
                          "admission begin_run must be noexcept");
            admission.begin_run();
        }
        if constexpr (requires { admission.end_run(); }) {
            static_assert(noexcept(admission.end_run()),
                          "admission end_run must be noexcept");
        }
        auto admission_run = ::paralance::detail::ScopeExit([&]() noexcept {
            if constexpr (requires { admission.end_run(); }) {
                admission.end_run();
            }
        });

        ::paralance::task_set::fixed::ConstrainedRunReport empty;
        empty.worker_capacity = workers.effective_worker_count();
        if (task_count == 0) return empty;

        metadata_.resize(task_count);
        for (auto& item : metadata_) item.keys.clear();
        auto& metadata = metadata_;
        std::vector<RequestValue> requests;
        requests.reserve(task_count);
        key_indices_.clear();
        key_occurrences_.clear();
        auto& key_indices = key_indices_;
        auto& key_occurrences = key_occurrences_;
        for (std::size_t task = 0; task < task_count; ++task) {
            metadata[task].score = ::paralance::detail::checked_nonnegative_u64(
                std::invoke(score, task), "task score");
            normalized_keys_scratch_.clear();
            auto& normalized_keys = normalized_keys_scratch_;
            for (auto&& raw_key : std::invoke(conflict_keys, task)) {
                normalized_keys.push_back(
                    ::paralance::detail::checked_nonnegative_u64(
                        raw_key, "conflict key"));
            }
            std::sort(normalized_keys.begin(), normalized_keys.end());
            normalized_keys.erase(
                std::unique(normalized_keys.begin(), normalized_keys.end()),
                normalized_keys.end());
            auto& keys = metadata[task].keys;
            keys.reserve(normalized_keys.size());
            for (const auto key : normalized_keys) {
                const auto [entry, inserted] = key_indices.try_emplace(
                    key, key_indices.size());
                if (inserted) key_occurrences.push_back(0);
                keys.push_back(entry->second);
                ++key_occurrences[entry->second];
            }
            requests.push_back(std::invoke(request, task));
            if constexpr (requires {
                              admission.validate(requests.back());
                          }) {
                admission.validate(requests.back());
            }
        }

        conflict_waiters_.resize(key_occurrences.size());
        auto& conflict_waiters = conflict_waiters_;
        for (std::size_t key = 0; key < key_occurrences.size(); ++key) {
            conflict_waiters[key].clear();
            conflict_waiters[key].reserve(key_occurrences[key]);
        }

        ready_.clear();
        auto& ready = ready_;
        ready.reserve(task_count);
        for (std::size_t task = 0; task < task_count; ++task) {
            ready.push_back({metadata[task].score, task});
        }
        std::make_heap(ready.begin(), ready.end(), ReadyLess{});
        const auto push_ready = [&](std::size_t task) {
            ready.push_back({metadata[task].score, task});
            std::push_heap(ready.begin(), ready.end(), ReadyLess{});
        };
        const auto pop_ready = [&] {
            std::pop_heap(ready.begin(), ready.end(), ReadyLess{});
            const auto task = ready.back().task;
            ready.pop_back();
            return task;
        };

        states_.assign(task_count, TaskState::ready);
        blocker_count_.assign(task_count, 0);
        auto& states = states_;
        auto& blocker_count = blocker_count_;
        static constexpr bool size_ordered_waiters =
            std::same_as<RequestValue, std::uint64_t> &&
            SizeOrderedAdmissionPolicy<
                std::remove_cvref_t<AdmissionPolicy>>;
        AdmissionWaiters<RequestValue, size_ordered_waiters>
            admission_waiters(requests, metadata);
        active_keys_.assign(key_occurrences.size(), false);
        auto& active_keys = active_keys_;
        ++metadata_generation_;

        ConstrainedRunState run_state;

        const auto requeue_admission_waiters = [&] {
            std::uint64_t available{};
            if constexpr (size_ordered_waiters) {
                available = static_cast<std::uint64_t>(
                    admission.available_units());
            }
            admission_waiters.wake(
                available, states, TaskState::admission_wait,
                TaskState::ready, push_ready);
        };

        const auto normalize_unfinished = [&] {
            std::lock_guard lock(run_state.mutex);
            for (auto& state : states) {
                if (state != TaskState::complete &&
                    state != TaskState::failed) {
                    state = TaskState::canceled;
                }
            }
            ready.clear();
            for (auto& waiters : conflict_waiters) waiters.clear();
            std::fill(blocker_count.begin(), blocker_count.end(), 0);
            std::fill(active_keys.begin(), active_keys.end(), false);
        };

        try {
            observer.execute_start();
            workers.dispatch(
                [&](::paralance::backend::Worker worker,
                    run_policy::CancellationToken active_token) {
                while (true) {
                    std::size_t selected = task_count;
                    {
                        std::unique_lock lock(run_state.mutex);
                        while (selected == task_count) {
                            if (active_token.stop_requested() ||
                                run_state.failed.load(
                                    std::memory_order_relaxed) ||
                                run_state.completed == task_count) {
                                return;
                            }
                            while (!ready.empty()) {
                                const auto candidate = pop_ready();
                                if (states[candidate] != TaskState::ready) {
                                    continue;
                                }
                                std::size_t blockers{};
                                for (const auto key :
                                     metadata[candidate].keys) {
                                    if (active_keys[key]) {
                                        conflict_waiters[key].push_back(
                                            candidate);
                                        ++blockers;
                                    }
                                }
                                if (blockers != 0) {
                                    blocker_count[candidate] = blockers;
                                    states[candidate] =
                                        TaskState::conflict_wait;
                                    if constexpr (Observer::enabled) {
                                        run_state.deferrals.fetch_add(
                                            1, std::memory_order_relaxed);
                                    }
                                    continue;
                                }
                                if (!admission.try_acquire(
                                        requests[candidate])) {
                                    states[candidate] =
                                        TaskState::admission_wait;
                                    admission_waiters.defer(
                                        candidate, requests[candidate]);
                                    if constexpr (Observer::enabled) {
                                        run_state.deferrals.fetch_add(
                                            1, std::memory_order_relaxed);
                                    }
                                    continue;
                                }
                                for (const auto key :
                                     metadata[candidate].keys) {
                                    active_keys[key] = true;
                                }
                                states[candidate] = TaskState::claimed;
                                ++run_state.active;
                                selected = candidate;
                                break;
                            }
                            if (selected != task_count) break;
                            if (run_state.active == 0) {
                                run_state.failed.store(
                                    true, std::memory_order_relaxed);
                                run_state.changed.notify_all();
                                throw std::logic_error(
                                    "constrained tasks cannot make progress");
                            }
                            const auto observed_epoch =
                                run_state.completion_epoch;
                            run_state.changed.wait(lock, [&] {
                                return active_token.stop_requested() ||
                                    run_state.failed.load(
                                        std::memory_order_relaxed) ||
                                    run_state.completed == task_count ||
                                    !ready.empty() ||
                                    run_state.completion_epoch !=
                                        observed_epoch;
                            });
                        }
                    }

                    bool canceled_before_start = false;
                    {
                        std::lock_guard lock(run_state.mutex);
                        if (active_token.stop_requested() ||
                            run_state.failed.load(std::memory_order_relaxed)) {
                            release_task(
                                selected, metadata, requests, admission,
                                active_keys, conflict_waiters, blocker_count,
                                states, push_ready);
                            states[selected] = TaskState::canceled;
                            --run_state.active;
                            ++run_state.completion_epoch;
                            requeue_admission_waiters();
                            canceled_before_start = true;
                        } else {
                            states[selected] = TaskState::running;
                        }
                    }
                    if (canceled_before_start) {
                        run_state.changed.notify_all();
                        return;
                    }

                    observer.task_start(worker.slot);
                    try {
                        invoke_execute(
                            execute, selected, worker.slot, active_token);
                    } catch (...) {
                        observer.task_finish(
                            worker.slot, run_policy::TaskOutcome::failed);
                        run_state.failed.store(
                            true, std::memory_order_relaxed);
                        {
                            std::lock_guard lock(run_state.mutex);
                            release_task(
                                selected, metadata, requests, admission,
                                active_keys, conflict_waiters, blocker_count,
                                states, push_ready);
                            states[selected] = TaskState::failed;
                            --run_state.active;
                            ++run_state.completion_epoch;
                            requeue_admission_waiters();
                        }
                        run_state.changed.notify_all();
                        throw;
                    }
                    observer.task_finish(
                        worker.slot, run_policy::TaskOutcome::completed);
                    {
                        std::lock_guard lock(run_state.mutex);
                        release_task(
                            selected, metadata, requests, admission,
                            active_keys, conflict_waiters, blocker_count,
                            states, push_ready);
                        states[selected] = TaskState::complete;
                        --run_state.active;
                        ++run_state.completed;
                        ++run_state.completion_epoch;
                        requeue_admission_waiters();
                    }
                    run_state.changed.notify_all();
                }
            }, token);
            observer.execute_finish();
        } catch (...) {
            observer.execute_finish();
            normalize_unfinished();
            throw;
        }

        if (run_state.completed != task_count) {
            normalize_unfinished();
            throw run_policy::Canceled{};
        }
        ::paralance::task_set::fixed::ConstrainedRunReport report;
        if constexpr (Observer::enabled) {
            report.constraint_deferrals = run_state.deferrals.load(
                std::memory_order_relaxed);
            if constexpr (requires { admission.peak_units(); }) {
                report.peak_resource_units = admission.peak_units();
            }
        }
        return report;
    }

    template <typename Metadata, typename Requests, typename AdmissionPolicy,
              typename WaiterMap, typename PushReady>
    static void release_task(
        std::size_t task,
        const Metadata& metadata,
        const Requests& requests,
        AdmissionPolicy& admission,
        std::vector<bool>& active_keys,
        WaiterMap& conflict_waiters,
        std::vector<std::size_t>& blocker_count,
        std::vector<TaskState>& states,
        PushReady& push_ready) noexcept {
        admission.release(requests[task]);
        for (const auto key : metadata[task].keys) {
            active_keys[key] = false;
            auto& waiters = conflict_waiters[key];
            for (const auto waiting : waiters) {
                if (states[waiting] != TaskState::conflict_wait) continue;
                if (--blocker_count[waiting] == 0) {
                    states[waiting] = TaskState::ready;
                    push_ready(waiting);
                }
            }
            waiters.clear();
        }
    }

    std::vector<TaskMetadata> metadata_;
    std::unordered_map<std::uint64_t, std::size_t> key_indices_;
    std::vector<std::size_t> key_occurrences_;
    std::vector<std::vector<std::size_t>> conflict_waiters_;
    std::vector<ReadyEntry> ready_;
    std::vector<TaskState> states_;
    std::vector<std::size_t> blocker_count_;
    std::vector<bool> active_keys_;
    std::vector<std::uint64_t> normalized_keys_scratch_;
    std::uint64_t metadata_generation_{};
    std::atomic_flag active_run_ = ATOMIC_FLAG_INIT;

};

}  // namespace paralance::detail::task_set::fixed::admission
