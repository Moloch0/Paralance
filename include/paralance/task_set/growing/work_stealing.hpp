#pragma once

#include "paralance/backend/native.hpp"
#include "paralance/detail/task_set/workspace.hpp"
#include "paralance/run_policy/cancellation.hpp"
#include "paralance/run_policy/observation.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace paralance::task_set::growing {

struct Placement {
    static constexpr backend::LocalityDomain any_domain =
        std::numeric_limits<backend::LocalityDomain>::max();

    backend::LocalityDomain preferred_domain{any_domain};
    std::uint64_t allowed_domain_mask{
        std::numeric_limits<std::uint64_t>::max()};

    [[nodiscard]] bool allows(backend::LocalityDomain domain) const noexcept {
        return domain < 64 &&
            (allowed_domain_mask & (std::uint64_t{1} << domain)) != 0;
    }

    [[nodiscard]] bool prefers(backend::LocalityDomain domain) const noexcept {
        return preferred_domain == any_domain || preferred_domain == domain;
    }

    [[nodiscard]] static Placement prefer(
        backend::LocalityDomain domain,
        bool allow_other_domains = false) {
        if (domain >= 64) {
            throw std::out_of_range("locality domain is out of range");
        }
        Placement placement;
        placement.preferred_domain = domain;
        placement.allowed_domain_mask = allow_other_domains
            ? std::numeric_limits<std::uint64_t>::max()
            : (std::uint64_t{1} << domain);
        return placement;
    }
};

struct WorkStealingOptions {
    std::size_t maximum_outstanding_tasks{
        std::numeric_limits<std::size_t>::max()};
    std::size_t maximum_task_metadata_bytes{
        std::numeric_limits<std::size_t>::max()};
    std::size_t maximum_split_depth{64};
    std::uint64_t minimum_split_cost{};
    std::size_t local_steal_attempts_per_round{4};
    std::size_t cross_domain_steal_attempts_per_round{2};
    std::size_t maximum_steal_batch{1};
    bool allow_cross_domain_stealing{};
    std::chrono::microseconds idle_wait{50};
};

template <typename Task>
struct Root {
    Task task;
    Placement placement{};
};

struct WorkStealingRunReport : run_policy::RunReport {
    std::uint64_t queue_pushes{};
    std::uint64_t queue_pops{};
    std::uint64_t maximum_queue_depth{};
    std::uint64_t steal_attempts{};
    std::uint64_t local_steal_successes{};
    std::uint64_t cross_domain_steal_successes{};
    std::uint64_t stolen_tasks{};
    std::uint64_t tasks_spawned{};
    std::uint64_t tasks_split{};
    std::uint64_t maximum_outstanding{};
};

template <typename Task>
class Context;

}  // namespace paralance::task_set::growing

#include "paralance/detail/task_set/growing/work_stealing.hpp"

namespace paralance::task_set::growing {

template <typename Task>
class Context {
public:
    [[nodiscard]] run_policy::CancellationToken token() const noexcept { return token_; }
    [[nodiscard]] std::size_t worker() const noexcept { return worker_; }
    [[nodiscard]] std::size_t depth() const noexcept { return depth_; }
    [[nodiscard]] backend::LocalityDomain locality_domain() const noexcept {
        return domain_;
    }

    [[nodiscard]] std::size_t outstanding_tasks() const noexcept {
        return outstanding_(state_);
    }

    [[nodiscard]] std::size_t idle_workers() const noexcept {
        return idle_workers_(state_);
    }

    [[nodiscard]] bool should_split(
        std::uint64_t estimated_remaining_cost) const noexcept {
        return should_split_(
            state_, estimated_remaining_cost, depth_);
    }

    [[nodiscard]] std::optional<Task> try_spawn(
        Task child,
        Placement placement = {}) {
        if (publish_(
                state_, worker_, depth_ + 1, std::move(child), placement,
                false)) {
            return std::nullopt;
        }
        return std::optional<Task>(std::move(child));
    }

    [[nodiscard]] std::optional<Task> try_spawn_split(
        Task child,
        std::uint64_t estimated_remaining_cost,
        Placement placement = {}) {
        if (!should_split(estimated_remaining_cost)) {
            return std::optional<Task>(std::move(child));
        }
        if (publish_(
                state_, worker_, depth_ + 1, std::move(child), placement,
                true)) {
            return std::nullopt;
        }
        return std::optional<Task>(std::move(child));
    }

private:
    using Publish = bool (*)(
        void*, std::size_t, std::size_t, Task&&, Placement, bool);
    using Count = std::size_t (*)(const void*) noexcept;
    using ShouldSplit = bool (*)(
        const void*, std::uint64_t, std::size_t) noexcept;

    Context(
        void* state,
        Publish publish,
        Count outstanding,
        Count idle_workers,
        ShouldSplit should_split,
        run_policy::CancellationToken token,
        std::size_t worker,
        std::size_t depth,
        backend::LocalityDomain domain) noexcept
        : state_(state),
          publish_(publish),
          outstanding_(outstanding),
          idle_workers_(idle_workers),
          should_split_(should_split),
          token_(std::move(token)),
          worker_(worker),
          depth_(depth),
          domain_(domain) {}

    void* state_{};
    Publish publish_{};
    Count outstanding_{};
    Count idle_workers_{};
    ShouldSplit should_split_{};
    run_policy::CancellationToken token_;
    std::size_t worker_{};
    std::size_t depth_{};
    backend::LocalityDomain domain_{};

    template <typename>
    friend class WorkStealing;
};

template <typename Task>
class WorkStealing : public ::paralance::detail::task_set::Workspace {
    static_assert(std::move_constructible<Task>,
                  "dynamic tasks must be move constructible");

    using QueuedTask = detail::DynamicTask<Task>;
    using Deque = detail::WorkerDeque<Task>;

    struct EngineState {
        EngineState(
            WorkStealing& owner,
            backend::Native& active_backend,
            run_policy::CancellationToken active_token,
            WorkStealingOptions active_schedule,
            bool collect_metrics)
            : owner(&owner),
              workers(&active_backend),
              token(std::move(active_token)),
              schedule(std::move(active_schedule)),
              observed(collect_metrics) {}

        WorkStealing* owner{};
        backend::Native* workers{};
        run_policy::CancellationToken token;
        WorkStealingOptions schedule;
        bool observed{};
        std::atomic<std::size_t> outstanding{};
        std::atomic<std::size_t> idle_workers{};
        std::atomic<std::size_t> work_generation{};
        std::atomic<bool> done{};
        std::atomic<std::uint64_t> queue_pushes{};
        std::atomic<std::uint64_t> queue_pops{};
        std::atomic<std::uint64_t> maximum_queue_depth{};
        std::atomic<std::uint64_t> steal_attempts{};
        std::atomic<std::uint64_t> local_steal_successes{};
        std::atomic<std::uint64_t> cross_domain_steal_successes{};
        std::atomic<std::uint64_t> stolen_tasks{};
        std::atomic<std::uint64_t> tasks_spawned{};
        std::atomic<std::uint64_t> tasks_split{};
        std::atomic<std::uint64_t> maximum_outstanding{};
        std::mutex wait_mutex;
        std::condition_variable work_changed;
        std::mutex discard_mutex;

        [[nodiscard]] bool can_publish() const noexcept {
            if (token.stop_requested()) return false;
            const auto current = outstanding.load(std::memory_order_relaxed);
            if (current >= schedule.maximum_outstanding_tasks) return false;
            return current < schedule.maximum_task_metadata_bytes /
                sizeof(QueuedTask);
        }

        [[nodiscard]] std::optional<std::size_t> target_worker(
            std::size_t source,
            const Placement& placement) const noexcept {
            const auto current_domain = workers->worker_domain(source);
            if (placement.preferred_domain == Placement::any_domain &&
                placement.allows(current_domain)) {
                return source;
            }
            if (placement.preferred_domain != Placement::any_domain) {
                if (placement.preferred_domain <
                    owner->workers_by_domain_.size()) {
                    const auto& preferred = owner->workers_by_domain_[
                        placement.preferred_domain];
                    if (!preferred.empty() &&
                        placement.allows(placement.preferred_domain)) {
                        return preferred[source % preferred.size()];
                    }
                }
            }
            if (placement.allows(current_domain)) return source;
            for (std::size_t domain = 0;
                 domain < owner->workers_by_domain_.size(); ++domain) {
                if (placement.allows(static_cast<backend::LocalityDomain>(domain)) &&
                    !owner->workers_by_domain_[domain].empty()) {
                    const auto& candidates = owner->workers_by_domain_[domain];
                    return candidates[source % candidates.size()];
                }
            }
            return std::nullopt;
        }

        bool publish(
            std::size_t source,
            std::size_t depth,
            Task&& task,
            Placement placement,
            bool split) {
            if (!can_publish() ||
                (split && depth > schedule.maximum_split_depth)) return false;
            const auto target = target_worker(source, placement);
            if (!target) return false;
            const auto count = outstanding.fetch_add(
                1, std::memory_order_acq_rel) + 1;
            if (count > schedule.maximum_outstanding_tasks ||
                count > schedule.maximum_task_metadata_bytes /
                    sizeof(QueuedTask)) {
                outstanding.fetch_sub(1, std::memory_order_acq_rel);
                return false;
            }
            try {
                auto queued = QueuedTask{
                    std::move(task), depth, std::move(placement)};
                const auto depth_now = *target == source
                    ? owner->deques_[source]->push_local(std::move(queued))
                    : owner->injection_.push(std::move(queued));
                if (observed) {
                    queue_pushes.fetch_add(1, std::memory_order_relaxed);
                    tasks_spawned.fetch_add(1, std::memory_order_relaxed);
                    if (split) {
                        tasks_split.fetch_add(1, std::memory_order_relaxed);
                    }
                    detail::update_atomic_max(maximum_queue_depth,
                        static_cast<std::uint64_t>(depth_now));
                    detail::update_atomic_max(maximum_outstanding,
                        static_cast<std::uint64_t>(count));
                }
            } catch (...) {
                outstanding.fetch_sub(1, std::memory_order_acq_rel);
                throw;
            }
            work_generation.fetch_add(1, std::memory_order_release);
            work_changed.notify_all();
            return true;
        }

        void complete_one() noexcept {
            if (outstanding.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                done.store(true, std::memory_order_release);
                work_generation.fetch_add(1, std::memory_order_release);
                work_changed.notify_all();
            }
        }

        void discard_pending() noexcept {
            std::lock_guard discard_lock(discard_mutex);
            std::size_t discarded = owner->injection_.clear();
            for (auto& deque : owner->deques_) {
                discarded += deque->clear();
            }
            if (discarded == 0) return;
            if (outstanding.fetch_sub(
                    discarded, std::memory_order_acq_rel) == discarded) {
                done.store(true, std::memory_order_release);
            }
            work_generation.fetch_add(1, std::memory_order_release);
            work_changed.notify_all();
        }
    };

public:
    explicit WorkStealing(WorkStealingOptions options = {})
        : options_(std::move(options)) {}

    [[nodiscard]] const WorkStealingOptions& options() const noexcept {
        return options_;
    }

    void set_options(WorkStealingOptions options) {
        auto run_guard = begin_run();
        options_ = std::move(options);
    }

    void reset() {
        auto run_guard = begin_run();
        if (injection_.clear() != 0) {
            throw std::logic_error("work-stealing reset found active roots");
        }
        for (auto& deque : deques_) {
            if (deque->clear() != 0) {
                throw std::logic_error("work-stealing reset found active tasks");
            }
        }
    }

    template <typename Observer, typename Execute>
    WorkStealingRunReport execute(
        backend::Native& workers,
        std::vector<Root<Task>> roots,
        Observer& observer,
        Execute&& execute,
        run_policy::CancellationToken token = {}) {
        return run_impl(
            workers,
            std::move(roots), std::forward<Execute>(execute), options_,
            observer, token);
    }

    template <typename Observer, typename Execute>
    WorkStealingRunReport execute(
        backend::Native& workers,
        std::vector<Task> roots,
        Observer& observer,
        Execute&& function,
        run_policy::CancellationToken token = {}) {
        std::vector<Root<Task>> placed;
        placed.reserve(roots.size());
        for (auto& root : roots) {
            placed.push_back({std::move(root), {}});
        }
        return this->execute(
            workers, std::move(placed), observer,
            std::forward<Execute>(function), token);
    }

private:
    void configure(backend::Native& workers) {
        const bool topology_changed =
            configured_workers_ != workers.worker_count() ||
            configured_topology_ != workers.topology_generation() ||
            configured_domains_ != workers.worker_domains();
        if (!topology_changed) return;
        if (injection_.clear() != 0) {
            throw std::logic_error(
                "cannot reconfigure work stealing with queued roots");
        }
        deques_.clear();
        workers_by_domain_.assign(workers.domain_count(), {});
        deques_.reserve(workers.worker_count());
        for (std::size_t worker = 0;
             worker < workers.worker_count(); ++worker) {
            deques_.push_back(std::make_unique<Deque>());
            workers_by_domain_[workers.worker_domain(worker)].push_back(worker);
        }
        configured_workers_ = workers.worker_count();
        configured_topology_ = workers.topology_generation();
        configured_domains_ = workers.worker_domains();
    }

    static bool publish_from_context(
        void* raw_state,
        std::size_t worker,
        std::size_t depth,
        Task&& task,
        Placement placement,
        bool split) {
        return static_cast<EngineState*>(raw_state)->publish(
            worker, depth, std::move(task), std::move(placement), split);
    }

    static std::size_t outstanding_from_context(
        const void* raw_state) noexcept {
        return static_cast<const EngineState*>(raw_state)->outstanding.load(
            std::memory_order_relaxed);
    }

    static std::size_t idle_from_context(const void* raw_state) noexcept {
        return static_cast<const EngineState*>(raw_state)->idle_workers.load(
            std::memory_order_relaxed);
    }

    static bool should_split_from_context(
        const void* raw_state,
        std::uint64_t estimated_remaining_cost,
        std::size_t depth) noexcept {
        const auto& state = *static_cast<const EngineState*>(raw_state);
        return !state.token.stop_requested() &&
            estimated_remaining_cost >= state.schedule.minimum_split_cost &&
            depth < state.schedule.maximum_split_depth &&
            state.idle_workers.load(std::memory_order_relaxed) != 0 &&
            state.can_publish();
    }

    static void decrement_outstanding(EngineState& state) noexcept {
        state.complete_one();
    }

    [[nodiscard]] std::optional<QueuedTask> find_work(
        EngineState& state,
        std::size_t worker,
        std::vector<QueuedTask>& stolen) {
        if (auto task = deques_[worker]->pop_local()) {
            if (state.observed) {
                state.queue_pops.fetch_add(1, std::memory_order_relaxed);
            }
            return task;
        }
        const auto domain = state.workers->worker_domain(worker);
        if (auto task = injection_.pop_for(domain)) {
            if (state.observed) {
                state.queue_pops.fetch_add(1, std::memory_order_relaxed);
            }
            return task;
        }

        const auto worker_count = static_cast<std::size_t>(
            state.workers->worker_count());
        if (worker_count <= 1 ||
            (state.schedule.local_steal_attempts_per_round == 0 &&
             state.schedule.cross_domain_steal_attempts_per_round == 0)) {
            return std::nullopt;
        }
        const auto start =
            (worker + 1 + steal_cursor_[worker]++) % worker_count;
        for (std::size_t phase = 0; phase < 2; ++phase) {
            const bool cross_domain = phase == 1;
            if (cross_domain &&
                !state.schedule.allow_cross_domain_stealing) break;
            const auto budget = cross_domain
                ? state.schedule.cross_domain_steal_attempts_per_round
                : state.schedule.local_steal_attempts_per_round;
            const auto maximum_attempts = std::min(worker_count - 1, budget);
            std::size_t attempts{};
            for (std::size_t offset = 0;
                 offset < worker_count - 1 && attempts < maximum_attempts;
                 ++offset) {
                const auto victim = (start + offset) % worker_count;
                if (victim == worker) continue;
                const bool victim_is_cross =
                    state.workers->worker_domain(victim) != domain;
                if (victim_is_cross != cross_domain) continue;
                ++attempts;
                if (state.observed) {
                    state.steal_attempts.fetch_add(
                        1, std::memory_order_relaxed);
                }
                stolen.clear();
                const auto count = deques_[victim]->steal_for(
                    domain,
                    std::max<std::size_t>(
                        1, state.schedule.maximum_steal_batch),
                    stolen);
                if (count == 0) continue;
                if (state.observed) {
                    if (cross_domain) {
                        state.cross_domain_steal_successes.fetch_add(
                            1, std::memory_order_relaxed);
                    } else {
                        state.local_steal_successes.fetch_add(
                            1, std::memory_order_relaxed);
                    }
                    state.stolen_tasks.fetch_add(
                        count, std::memory_order_relaxed);
                }
                auto selected = std::move(stolen.back());
                stolen.pop_back();
                for (auto& extra : stolen) {
                    const auto depth_now = deques_[worker]->push_local(
                        std::move(extra));
                    if (state.observed) {
                        state.queue_pushes.fetch_add(
                            1, std::memory_order_relaxed);
                        detail::update_atomic_max(
                            state.maximum_queue_depth,
                            static_cast<std::uint64_t>(depth_now));
                    }
                }
                if (state.observed) {
                    state.queue_pops.fetch_add(1, std::memory_order_relaxed);
                }
                return selected;
            }
        }
        return std::nullopt;
    }

    template <typename Observer, typename Execute>
    WorkStealingRunReport run_impl(
        backend::Native& workers,
        std::vector<Root<Task>> roots,
        Execute&& execute,
        WorkStealingOptions schedule,
        Observer& observer,
        run_policy::CancellationToken token) {
        auto run_guard = begin_run();
        if (workers.is_worker_thread()) {
            throw std::logic_error(
                "nested work stealing must use Context::try_spawn");
        }
        configure(workers);
        if (schedule.maximum_outstanding_tasks == 0) {
            throw std::invalid_argument(
                "dynamic maximum outstanding tasks must be positive");
        }
        if (schedule.maximum_steal_batch == 0) {
            throw std::invalid_argument(
                "dynamic maximum steal batch must be positive");
        }
        if (injection_.clear() != 0) {
            throw std::logic_error("work stealing retained root tasks");
        }
        for (auto& deque : deques_) {
            if (deque->clear() != 0) {
                throw std::logic_error("work stealing retained local tasks");
            }
        }
        steal_cursor_.assign(workers.worker_count(), 0);

        run_policy::CancellationSource local_cancellation;
        const auto active_token = token ? token : local_cancellation.token();
        EngineState state(
            *this, workers, active_token, schedule, Observer::enabled);
        observer.batch_start();
        if (roots.size() > schedule.maximum_outstanding_tasks ||
            roots.size() > schedule.maximum_task_metadata_bytes /
                sizeof(QueuedTask)) {
            throw std::length_error(
                "dynamic root tasks exceed operation limits");
        }
        for (const auto& root : roots) {
            bool placeable = false;
            for (std::size_t worker = 0;
                 worker < workers.worker_count(); ++worker) {
                const auto domain = workers.worker_domain(worker);
                if (root.placement.allows(domain)) {
                    placeable = true;
                }
            }
            if (!placeable) {
                throw std::invalid_argument(
                    "work-stealing root has no allowed backend domain");
            }
        }
        try {
            for (auto& root : roots) {
                const auto count = state.outstanding.fetch_add(
                    1, std::memory_order_relaxed) + 1;
                const auto depth_now = injection_.push(
                    QueuedTask{
                        std::move(root.task), 0,
                        std::move(root.placement)});
                if (state.observed) {
                    state.queue_pushes.fetch_add(
                        1, std::memory_order_relaxed);
                    detail::update_atomic_max(
                        state.maximum_queue_depth,
                        static_cast<std::uint64_t>(depth_now));
                    detail::update_atomic_max(
                        state.maximum_outstanding,
                        static_cast<std::uint64_t>(count));
                }
            }
        } catch (...) {
            injection_.clear();
            for (auto& deque : deques_) deque->clear();
            state.outstanding.store(0, std::memory_order_relaxed);
            throw;
        }
        if (roots.empty()) state.done.store(true, std::memory_order_release);

        observer.execute_start();
        try {
            workers.dispatch(
                [&](backend::Worker worker,
                    run_policy::CancellationToken dispatch_token) {
                std::vector<QueuedTask> stolen;
                stolen.reserve(std::max<std::size_t>(
                    1, schedule.maximum_steal_batch));
                while (true) {
                    if (state.token.stop_requested()) {
                        state.discard_pending();
                        if (state.outstanding.load(
                                std::memory_order_acquire) == 0) {
                            return;
                        }
                    } else if (auto task = find_work(
                                   state, worker.slot, stolen)) {
                        observer.scheduler_probe();
                        observer.task_start(worker.slot);
                        try {
                            Context<Task> context(
                                &state, &publish_from_context,
                                &outstanding_from_context, &idle_from_context,
                                &should_split_from_context, dispatch_token,
                                worker.slot, task->depth, worker.domain);
                            detail::invoke_dynamic_task(
                                execute, task->value, context);
                        } catch (...) {
                            observer.task_finish(worker.slot);
                            state.complete_one();
                            state.work_changed.notify_all();
                            throw;
                        }
                        observer.task_finish(worker.slot);
                        state.complete_one();
                        continue;
                    }

                    if (state.outstanding.load(
                            std::memory_order_acquire) == 0 ||
                        state.done.load(std::memory_order_acquire)) {
                        return;
                    }
                    const auto generation = state.work_generation.load(
                        std::memory_order_acquire);
                    state.idle_workers.fetch_add(1, std::memory_order_relaxed);
                    std::unique_lock wait_lock(state.wait_mutex);
                    state.work_changed.wait_for(
                        wait_lock, schedule.idle_wait, [&] {
                            return state.token.stop_requested() ||
                                state.outstanding.load(
                                    std::memory_order_acquire) == 0 ||
                                state.work_generation.load(
                                    std::memory_order_acquire) != generation;
                        });
                    state.idle_workers.fetch_sub(
                        1, std::memory_order_relaxed);
                }
            }, active_token);
        } catch (...) {
            observer.execute_finish();
            state.discard_pending();
            throw;
        }
        observer.execute_finish();

        if (state.outstanding.load(std::memory_order_acquire) != 0) {
            throw std::logic_error(
                "dynamic operation ended with outstanding tasks");
        }
        if (active_token.stop_requested()) throw run_policy::Canceled{};

        WorkStealingRunReport report;
        if constexpr (Observer::enabled) {
            static_cast<run_policy::RunReport&>(report) = observer.finish();
        }
        report.queue_pushes = state.queue_pushes.load(
            std::memory_order_relaxed);
        report.queue_pops = state.queue_pops.load(
            std::memory_order_relaxed);
        report.maximum_queue_depth = state.maximum_queue_depth.load(
            std::memory_order_relaxed);
        report.steal_attempts = state.steal_attempts.load(
            std::memory_order_relaxed);
        report.local_steal_successes = state.local_steal_successes.load(
            std::memory_order_relaxed);
        report.cross_domain_steal_successes =
            state.cross_domain_steal_successes.load(
                std::memory_order_relaxed);
        report.stolen_tasks = state.stolen_tasks.load(
            std::memory_order_relaxed);
        report.tasks_spawned = state.tasks_spawned.load(
            std::memory_order_relaxed);
        report.tasks_split = state.tasks_split.load(
            std::memory_order_relaxed);
        report.maximum_outstanding = state.maximum_outstanding.load(
            std::memory_order_relaxed);
        return report;
    }

    std::vector<std::unique_ptr<Deque>> deques_;
    detail::InjectionQueue<Task> injection_;
    std::vector<std::size_t> steal_cursor_;
    std::vector<std::vector<std::size_t>> workers_by_domain_;
    std::uint32_t configured_workers_{};
    std::uint64_t configured_topology_{};
    std::vector<backend::LocalityDomain> configured_domains_;
    WorkStealingOptions options_{};
};

}  // namespace paralance::task_set::growing
