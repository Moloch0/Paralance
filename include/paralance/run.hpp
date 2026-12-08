#pragma once

#include "paralance/backend/native.hpp"
#include "paralance/backend/openmp.hpp"
#include "paralance/backend/serial.hpp"
#include "paralance/detail/invoke.hpp"
#include "paralance/detail/run_policy/select.hpp"
#include "paralance/detail/task_set/fixed/direct/atomic_chunks.hpp"
#include "paralance/detail/task_set/fixed/direct/static_partition.hpp"
#include "paralance/run_policy/observation.hpp"
#include "paralance/task_set/fixed/atomic_chunks.hpp"
#include "paralance/task_set/fixed/contiguous_ranges.hpp"
#include "paralance/task_set/fixed/constrained_admission.hpp"
#include "paralance/task_set/fixed/ordered.hpp"
#include "paralance/task_set/fixed/static_partition.hpp"
#include "paralance/task_set/growing/work_stealing.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace paralance::detail {

template <typename Backend>
concept FixedTaskBackend =
    ::paralance::backend::WorkerBackend<std::remove_cvref_t<Backend>>;

template <typename Backend>
concept ConstrainedTaskBackend =
    FixedTaskBackend<Backend> &&
    (!std::same_as<
        std::remove_cvref_t<Backend>, ::paralance::backend::OpenMPRegion>);

template <typename TaskSet>
concept OpenMPFixedTaskSet =
    std::same_as<
        std::remove_cvref_t<TaskSet>,
        ::paralance::task_set::fixed::AtomicChunks> ||
    std::same_as<
        std::remove_cvref_t<TaskSet>,
        ::paralance::task_set::fixed::AtomicChunkRanges> ||
    std::same_as<
        std::remove_cvref_t<TaskSet>,
        ::paralance::task_set::fixed::StaticPartition> ||
    std::same_as<
        std::remove_cvref_t<TaskSet>,
        ::paralance::task_set::fixed::ContiguousRanges>;

class CurrentWorkerBackend {
public:
    CurrentWorkerBackend(
        ::paralance::backend::Worker worker,
        run_policy::CancellationToken inherited = {}) noexcept
        : worker_(worker), inherited_(std::move(inherited)) {}

    [[nodiscard]] std::uint32_t worker_count() const noexcept {
        return static_cast<std::uint32_t>(worker_.capacity);
    }

    [[nodiscard]] static constexpr std::uint32_t
    effective_worker_count() noexcept {
        return 1;
    }

    [[nodiscard]] ::paralance::locality::Domain worker_domain(
        std::size_t) const noexcept {
        return worker_.domain;
    }

    template <typename Function>
    void dispatch(
        Function&& function,
        run_policy::CancellationToken token = {}) {
        ::paralance::detail::ExecutionStopState stop_state(
            std::move(token), inherited_);
        const auto active_token = stop_state.token();
        active_token.throw_if_stop_requested();
        if constexpr (std::invocable<
                          Function&, ::paralance::backend::Worker,
                          run_policy::CancellationToken>) {
            std::invoke(function, worker_, active_token);
        } else {
            std::invoke(function, worker_);
        }
    }

private:
    ::paralance::backend::Worker worker_;
    run_policy::CancellationToken inherited_;
};

template <typename Backend>
[[nodiscard]] CurrentWorkerBackend make_current_worker_backend(
    Backend& workers) {
    return CurrentWorkerBackend({
        0,
        static_cast<std::size_t>(workers.worker_count()),
        workers.worker_domain(0)});
}

[[nodiscard]] inline CurrentWorkerBackend make_current_worker_backend(
    ::paralance::backend::Native& workers) {
    const auto slot = workers.is_worker_thread()
        ? workers.current_worker_index()
        : std::size_t{0};
    return CurrentWorkerBackend(
        {
            slot,
            static_cast<std::size_t>(workers.worker_count()),
            workers.worker_domain(slot),
        },
        workers.current_token());
}

[[nodiscard]] inline CurrentWorkerBackend make_current_worker_backend(
    ::paralance::backend::OpenMPRegion& workers) {
    return CurrentWorkerBackend(
        {
            0,
            static_cast<std::size_t>(workers.worker_count()),
            workers.worker_domain(0),
        },
        workers.token());
}

template <typename Report>
void assign_run_report(Report& output, run_policy::RunReport value) {
    if constexpr (std::assignable_from<Report&, run_policy::RunReport>) {
        output = std::move(value);
    } else if constexpr (std::derived_from<Report, run_policy::RunReport>) {
        static_cast<run_policy::RunReport&>(output) = std::move(value);
    } else {
        static_assert(
            std::assignable_from<Report&, run_policy::RunReport>,
            "report output must be RunReport or derive from it");
    }
}

template <typename Output, typename Report>
void assign_task_report(Output& output, Report value) {
    if constexpr (std::assignable_from<Output&, Report>) {
        output = std::move(value);
    } else {
        assign_run_report(
            output,
            static_cast<run_policy::RunReport&>(value));
    }
}

template <typename Report>
void assign_ordered_report(
    Report& report,
    const ::paralance::task_set::fixed::OrderPlan& plan,
    ::paralance::task_set::fixed::OrderPlanning planning) {
    if constexpr (requires {
                      report.effective_cost_levels;
                      report.plan_kind;
                      report.plan_action;
                      report.changed_tasks;
                      report.plan_revision;
                  }) {
        report.effective_cost_levels = plan.effective_cost_levels();
        report.plan_kind = plan.kind();
        report.plan_action = planning.action;
        report.changed_tasks = planning.changed_tasks;
        report.plan_revision = planning.revision;
    }
    if constexpr (requires { report.score_revision; }) {
        report.score_revision = planning.score_revision;
    }
}

template <typename Report>
void assign_locality_report(
    Report& report,
    const ::paralance::detail::task_set::fixed::LocalityExecution& locality) {
    if constexpr (requires {
                      report.preferred_domain_executions;
                      report.nonpreferred_domain_executions;
                      report.unplaced_executions;
                      report.projection_revision;
                  }) {
        report.preferred_domain_executions =
            locality.preferred_executions;
        report.nonpreferred_domain_executions =
            locality.nonpreferred_executions;
        report.unplaced_executions = locality.unplaced_executions;
        report.projection_revision = locality.projection_revision;
    }
}

template <typename Observer, typename Work>
run_policy::RunReport execute_observation_batch(
    Observer& observer,
    Work&& work) {
    observer.batch_start();
    try {
        std::invoke(std::forward<Work>(work));
    } catch (...) {
        static_cast<void>(std::as_const(observer).batch_finish());
        throw;
    }
    return std::as_const(observer).batch_finish();
}

template <typename Backend, typename Work, typename... Policies>
void execute_with_policies(
    Backend& workers,
    Work&& work,
    Policies&&... policies) {
    validate_run_policies<Policies...>();
    const auto token = cancellation_token(policies...);
    if constexpr (observation_policy_count<Policies...> != 0) {
        auto& observer = selected_observer(policies...);
        static_assert(
            run_policy::Observer<std::remove_reference_t<decltype(observer)>>,
            "Observation requires a valid run-policy observer");
        const auto report = execute_observation_batch(observer, [&] {
            std::invoke(work, observer, token);
        });
        if constexpr (reporting_policy_count<Policies...> != 0) {
            assign_run_report(
                selected_report(policies...), report);
        }
    } else if constexpr (reporting_policy_count<Policies...> != 0) {
        run_policy::Metrics observer(
            workers.worker_count(), workers.effective_worker_count());
        auto report = execute_observation_batch(observer, [&] {
            std::invoke(work, observer, token);
        });
        assign_run_report(selected_report(policies...), std::move(report));
    } else {
        run_policy::detail::NullObservation observer(
            workers.worker_count());
        static_cast<void>(execute_observation_batch(observer, [&] {
            std::invoke(work, observer, token);
        }));
    }
}

template <typename Backend, typename TaskSet, typename Placement,
          typename Function, typename... Policies>
void execute_placed_atomic_with_policies(
    Backend& workers,
    TaskSet& tasks,
    std::size_t task_count,
    Placement&& placement,
    Function& function,
    Policies&&... policies) {
    validate_run_policies<Policies...>();
    const auto token = cancellation_token(policies...);
    const auto execute = [&]<bool TrackLocality>(auto& observer) {
        ::paralance::task_set::fixed::PlacedAtomicChunksRunReport report;
        ::paralance::detail::task_set::fixed::LocalityExecution locality;
        auto base = execute_observation_batch(observer, [&] {
            locality = tasks.template execute<TrackLocality>(
                workers, task_count, placement, observer, function, token);
        });
        static_cast<run_policy::RunReport&>(report) = std::move(base);
        assign_locality_report(report, locality);
        return report;
    };
    if constexpr (observation_policy_count<Policies...> != 0) {
        auto& observer = selected_observer(policies...);
        static_assert(
            run_policy::Observer<std::remove_reference_t<decltype(observer)>>,
            "Observation requires a valid run-policy observer");
        auto report = execute.template operator()<
            reporting_policy_count<Policies...> != 0>(observer);
        if constexpr (reporting_policy_count<Policies...> != 0) {
            assign_task_report(selected_report(policies...), std::move(report));
        }
    } else if constexpr (reporting_policy_count<Policies...> != 0) {
        run_policy::Metrics observer(
            workers.worker_count(), workers.effective_worker_count());
        auto report = execute.template operator()<true>(observer);
        assign_task_report(selected_report(policies...), std::move(report));
    } else {
        run_policy::detail::NullObservation observer(workers.worker_count());
        static_cast<void>(execute.template operator()<false>(observer));
    }
}

template <typename Backend, typename Function, typename... Policies>
void execute_ordered_locality_with_policies(
    Backend& workers,
    ::paralance::task_set::fixed::Ordered& tasks,
    const ::paralance::task_set::fixed::OrderPlan& plan,
    ::paralance::detail::task_set::fixed::LocalityProjection& projection,
    ::paralance::task_set::fixed::OrderPlanning planning,
    Function& function,
    Policies&&... policies) {
    validate_run_policies<Policies...>();
    const auto token = cancellation_token(policies...);
    const auto execute = [&]<bool TrackLocality>(auto& observer) {
        ::paralance::task_set::fixed::OrderedRunReport report;
        ::paralance::detail::task_set::fixed::LocalityExecution locality;
        auto base = execute_observation_batch(observer, [&] {
            locality = ::paralance::detail::task_set::fixed::
                projected_atomic_indices<TrackLocality>(
                    workers, projection, plan.task_count(), tasks.grain(),
                    observer, function, token);
        });
        static_cast<run_policy::RunReport&>(report) = std::move(base);
        assign_ordered_report(report, plan, planning);
        assign_locality_report(report, locality);
        return report;
    };
    if constexpr (observation_policy_count<Policies...> != 0) {
        auto& observer = selected_observer(policies...);
        static_assert(
            run_policy::Observer<std::remove_reference_t<decltype(observer)>>,
            "Observation requires a valid run-policy observer");
        auto report = execute.template operator()<
            reporting_policy_count<Policies...> != 0>(observer);
        if constexpr (reporting_policy_count<Policies...> != 0) {
            assign_task_report(selected_report(policies...), std::move(report));
        }
    } else if constexpr (reporting_policy_count<Policies...> != 0) {
        run_policy::Metrics observer(
            workers.worker_count(), workers.effective_worker_count());
        auto report = execute.template operator()<true>(observer);
        assign_task_report(selected_report(policies...), std::move(report));
    } else {
        run_policy::detail::NullObservation observer(workers.worker_count());
        static_cast<void>(execute.template operator()<false>(observer));
    }
}

}  // namespace paralance::detail

namespace paralance {

template <typename Backend, typename Function, typename... Policies>
    requires detail::FixedTaskBackend<Backend>
void run(
    Backend& workers,
    task_set::fixed::AtomicChunks tasks,
    Function&& function,
    Policies&&... policies) {
    if constexpr (
        !std::same_as<std::remove_cvref_t<Backend>, backend::Serial> &&
        !std::same_as<
            std::remove_cvref_t<Backend>, detail::CurrentWorkerBackend>) {
        if (tasks.count < tasks.minimum_parallel_size) {
            auto current_worker = detail::make_current_worker_backend(workers);
            tasks.minimum_parallel_size = 0;
            run(
                current_worker, tasks, std::forward<Function>(function),
                std::forward<Policies>(policies)...);
            return;
        }
    }
    auto&& callback = function;
    detail::execute_with_policies(
        workers,
        [&](auto& observer, run_policy::CancellationToken token) {
            detail::task_set::fixed::direct::atomic_indices(
                workers, tasks, observer, callback, token);
        },
        std::forward<Policies>(policies)...);
}

template <typename Backend, typename Placement, typename Function,
          typename... Policies>
    requires detail::FixedTaskBackend<Backend> &&
        detail::task_set::fixed::PlacementProvider<Placement>
void run(
    Backend& workers,
    task_set::fixed::PlacedAtomicChunks& tasks,
    std::size_t task_count,
    Placement&& placement,
    Function&& function,
    Policies&&... policies) {
    auto&& placement_function = placement;
    auto&& callback = function;
    detail::execute_placed_atomic_with_policies(
        workers, tasks, task_count, placement_function, callback,
        std::forward<Policies>(policies)...);
}

template <typename Backend, typename Score, typename ConflictKeys,
          typename Request, typename Admission, typename Function,
          typename... Policies>
    requires detail::ConstrainedTaskBackend<Backend>
void run(
    Backend& workers,
    task_set::fixed::ConstrainedAdmission& tasks,
    std::size_t count,
    Score&& score,
    ConflictKeys&& conflicts,
    Request&& request,
    Admission& admission,
    Function&& function,
    Policies&&... policies) {
    detail::validate_run_policies<Policies...>();
    const auto token = detail::cancellation_token(policies...);
    auto&& callback = function;
    const auto execute = [&](auto& observer) {
        task_set::fixed::ConstrainedRunReport report;
        auto base = detail::execute_observation_batch(observer, [&] {
            report = tasks.execute(
                workers, count, std::forward<Score>(score),
                std::forward<ConflictKeys>(conflicts),
                std::forward<Request>(request), admission, observer,
                callback, token);
        });
        static_cast<run_policy::RunReport&>(report) = std::move(base);
        return report;
    };
    if constexpr (detail::observation_policy_count<Policies...> != 0) {
        auto& observer = detail::selected_observer(policies...);
        static_assert(
            run_policy::Observer<std::remove_reference_t<decltype(observer)>>,
            "Observation requires a valid run-policy observer");
        auto report = execute(observer);
        if constexpr (detail::reporting_policy_count<Policies...> != 0) {
            detail::assign_task_report(
                detail::selected_report(policies...), std::move(report));
        }
    } else if constexpr (detail::reporting_policy_count<Policies...> != 0) {
        run_policy::Metrics observer(
            workers.worker_count(), workers.effective_worker_count());
        auto report = execute(observer);
        detail::assign_task_report(
            detail::selected_report(policies...), std::move(report));
    } else {
        run_policy::detail::NullObservation observer(workers.worker_count());
        static_cast<void>(execute(observer));
    }
}

template <typename Task, typename Roots, typename Function,
          typename... Policies>
void run_work_stealing(
    backend::Native& workers,
    task_set::growing::WorkStealing<Task>& tasks,
    Roots roots,
    Function&& function,
    Policies&&... policies) {
    detail::validate_run_policies<Policies...>();
    const auto token = detail::cancellation_token(policies...);
    auto&& callback = function;
    const auto execute = [&](auto& observer) {
        task_set::growing::WorkStealingRunReport report;
        auto base = detail::execute_observation_batch(observer, [&] {
            report = tasks.execute(
                workers, std::move(roots), observer, callback, token);
        });
        static_cast<run_policy::RunReport&>(report) = std::move(base);
        return report;
    };
    if constexpr (detail::observation_policy_count<Policies...> != 0) {
        auto& observer = detail::selected_observer(policies...);
        static_assert(
            run_policy::Observer<std::remove_reference_t<decltype(observer)>>,
            "Observation requires a valid run-policy observer");
        auto report = execute(observer);
        if constexpr (detail::reporting_policy_count<Policies...> != 0) {
            detail::assign_task_report(
                detail::selected_report(policies...), std::move(report));
        }
    } else if constexpr (detail::reporting_policy_count<Policies...> != 0) {
        run_policy::Metrics observer(
            workers.worker_count(), workers.effective_worker_count());
        auto report = execute(observer);
        detail::assign_task_report(
            detail::selected_report(policies...), std::move(report));
    } else {
        run_policy::detail::NullObservation observer(workers.worker_count());
        static_cast<void>(execute(observer));
    }
}

template <typename Task, typename Function, typename... Policies>
void run(
    backend::Native& workers,
    task_set::growing::WorkStealing<Task>& tasks,
    std::vector<task_set::growing::Root<Task>> roots,
    Function&& function,
    Policies&&... policies) {
    run_work_stealing(
        workers, tasks, std::move(roots),
        std::forward<Function>(function),
        std::forward<Policies>(policies)...);
}

template <typename Task, typename Function, typename... Policies>
void run(
    backend::Native& workers,
    task_set::growing::WorkStealing<Task>& tasks,
    std::vector<Task> roots,
    Function&& function,
    Policies&&... policies) {
    run_work_stealing(
        workers, tasks, std::move(roots),
        std::forward<Function>(function),
        std::forward<Policies>(policies)...);
}

template <typename Backend, typename Function, typename... Policies>
    requires detail::FixedTaskBackend<Backend>
void run(
    Backend& workers,
    task_set::fixed::AtomicChunkRanges tasks,
    Function&& function,
    Policies&&... policies) {
    if constexpr (
        !std::same_as<std::remove_cvref_t<Backend>, backend::Serial> &&
        !std::same_as<
            std::remove_cvref_t<Backend>, detail::CurrentWorkerBackend>) {
        if (tasks.count < tasks.minimum_parallel_size) {
            auto current_worker = detail::make_current_worker_backend(workers);
            tasks.minimum_parallel_size = 0;
            run(
                current_worker, tasks, std::forward<Function>(function),
                std::forward<Policies>(policies)...);
            return;
        }
    }
    auto&& callback = function;
    detail::execute_with_policies(
        workers,
        [&](auto& observer, run_policy::CancellationToken token) {
            detail::task_set::fixed::direct::atomic_ranges(
                workers, tasks, observer, callback, token);
        },
        std::forward<Policies>(policies)...);
}

template <typename Backend, typename Function, typename... Policies>
    requires detail::FixedTaskBackend<Backend>
void run(
    Backend& workers,
    task_set::fixed::StaticPartition tasks,
    Function&& function,
    Policies&&... policies) {
    if constexpr (
        !std::same_as<std::remove_cvref_t<Backend>, backend::Serial> &&
        !std::same_as<
            std::remove_cvref_t<Backend>, detail::CurrentWorkerBackend>) {
        if (tasks.count < tasks.minimum_parallel_size) {
            auto current_worker = detail::make_current_worker_backend(workers);
            tasks.minimum_parallel_size = 0;
            run(
                current_worker, tasks, std::forward<Function>(function),
                std::forward<Policies>(policies)...);
            return;
        }
    }
    auto&& callback = function;
    detail::execute_with_policies(
        workers,
        [&](auto& observer, run_policy::CancellationToken token) {
            detail::task_set::fixed::direct::static_partition(
                workers, tasks, observer, callback, token);
        },
        std::forward<Policies>(policies)...);
}

template <typename Backend, typename Function, typename... Policies>
    requires detail::FixedTaskBackend<Backend>
void run(
    Backend& workers,
    const task_set::fixed::ContiguousRanges& tasks,
    Function&& function,
    Policies&&... policies) {
    auto&& callback = function;
    run(
        workers,
        task_set::fixed::AtomicChunks{tasks.range_count(), 1, 1},
        [&](std::size_t range_index, backend::Worker worker,
            const run_policy::CancellationToken& token) {
            detail::invoke_task_range(
                callback, tasks[range_index], worker, token);
        },
        std::forward<Policies>(policies)...);
}

template <typename Backend, typename Score, typename Function,
          typename... Policies>
    requires detail::FixedTaskBackend<Backend>
void run(
    Backend& workers,
    task_set::fixed::Ordered& tasks,
    std::size_t task_count,
    Score&& score,
    Function&& function,
    Policies&&... policies) {
    auto&& score_function = score;
    auto&& callback = function;
    tasks.execute(
        task_count, score_function,
        [&](const task_set::fixed::OrderPlan& plan,
            task_set::fixed::OrderPlanning planning) {
            run(
                workers,
                task_set::fixed::AtomicChunks{
                    plan.task_count(), tasks.grain(), 1},
                [&](std::size_t position, backend::Worker worker,
                    const run_policy::CancellationToken& token) {
                    detail::invoke_task_index(
                        callback, plan.task_at(position), worker, token);
                },
                std::forward<Policies>(policies)...);
            if constexpr (
                detail::reporting_policy_count<Policies...> != 0) {
                detail::assign_ordered_report(
                    detail::selected_report(policies...), plan, planning);
            }
        });
}

template <typename Backend, typename Score, typename Placement,
          typename Function, typename... Policies>
    requires detail::FixedTaskBackend<Backend> &&
        detail::task_set::fixed::PlacementProvider<Placement>
void run(
    Backend& workers,
    task_set::fixed::Ordered& tasks,
    std::size_t task_count,
    Score&& score,
    Placement&& placement,
    Function&& function,
    Policies&&... policies) {
    auto&& score_function = score;
    auto&& placement_function = placement;
    auto&& callback = function;
    tasks.execute_with_placement(
        workers, task_count, score_function, placement_function,
        [&](const task_set::fixed::OrderPlan& plan,
            detail::task_set::fixed::LocalityProjection& projection,
            task_set::fixed::OrderPlanning planning) {
            detail::execute_ordered_locality_with_policies(
                workers, tasks, plan, projection, planning, callback,
                std::forward<Policies>(policies)...);
        });
}

template <typename Backend, typename Score, typename Function,
          typename... Policies>
    requires detail::FixedTaskBackend<Backend>
void run(
    Backend& workers,
    task_set::fixed::Ordered& tasks,
    std::size_t task_count,
    Score&& score,
    std::span<const std::size_t> changed_tasks,
    Function&& function,
    Policies&&... policies) {
    auto&& score_function = score;
    auto&& callback = function;
    tasks.execute(
        task_count, score_function, changed_tasks,
        [&](const task_set::fixed::OrderPlan& plan,
            task_set::fixed::OrderPlanning planning) {
            run(
                workers,
                task_set::fixed::AtomicChunks{
                    plan.task_count(), tasks.grain(), 1},
                [&](std::size_t position, backend::Worker worker,
                    const run_policy::CancellationToken& token) {
                    detail::invoke_task_index(
                        callback, plan.task_at(position), worker, token);
                },
                std::forward<Policies>(policies)...);
            if constexpr (
                detail::reporting_policy_count<Policies...> != 0) {
                detail::assign_ordered_report(
                    detail::selected_report(policies...), plan, planning);
            }
        });
}

template <typename Backend, typename Score, typename Placement,
          typename Function, typename... Policies>
    requires detail::FixedTaskBackend<Backend> &&
        detail::task_set::fixed::PlacementProvider<Placement>
void run(
    Backend& workers,
    task_set::fixed::Ordered& tasks,
    std::size_t task_count,
    Score&& score,
    std::span<const std::size_t> changed_tasks,
    Placement&& placement,
    Function&& function,
    Policies&&... policies) {
    auto&& score_function = score;
    auto&& placement_function = placement;
    auto&& callback = function;
    tasks.execute_with_placement(
        workers, task_count, score_function, changed_tasks,
        placement_function,
        [&](const task_set::fixed::OrderPlan& plan,
            detail::task_set::fixed::LocalityProjection& projection,
            task_set::fixed::OrderPlanning planning) {
            detail::execute_ordered_locality_with_policies(
                workers, tasks, plan, projection, planning, callback,
                std::forward<Policies>(policies)...);
        });
}

template <typename Backend, typename Score, typename Function,
          typename... Policies>
    requires detail::FixedTaskBackend<Backend>
void run(
    Backend& workers,
    task_set::fixed::Ordered& tasks,
    std::size_t task_count,
    task_set::fixed::ScoreRevision score_revision,
    Score&& score,
    Function&& function,
    Policies&&... policies) {
    auto&& score_function = score;
    auto&& callback = function;
    tasks.execute(
        task_count, score_revision, score_function,
        [&](const task_set::fixed::OrderPlan& plan,
            task_set::fixed::OrderPlanning planning) {
            run(
                workers,
                task_set::fixed::AtomicChunks{
                    plan.task_count(), tasks.grain(), 1},
                [&](std::size_t position, backend::Worker worker,
                    const run_policy::CancellationToken& token) {
                    detail::invoke_task_index(
                        callback, plan.task_at(position), worker, token);
                },
                std::forward<Policies>(policies)...);
            if constexpr (
                detail::reporting_policy_count<Policies...> != 0) {
                detail::assign_ordered_report(
                    detail::selected_report(policies...), plan, planning);
            }
        });
}

template <typename Backend, typename Score, typename Placement,
          typename Function, typename... Policies>
    requires detail::FixedTaskBackend<Backend> &&
        detail::task_set::fixed::PlacementProvider<Placement>
void run(
    Backend& workers,
    task_set::fixed::Ordered& tasks,
    std::size_t task_count,
    task_set::fixed::ScoreRevision score_revision,
    Score&& score,
    Placement&& placement,
    Function&& function,
    Policies&&... policies) {
    auto&& score_function = score;
    auto&& placement_function = placement;
    auto&& callback = function;
    tasks.execute_with_placement(
        workers, task_count, score_revision, score_function,
        placement_function,
        [&](const task_set::fixed::OrderPlan& plan,
            detail::task_set::fixed::LocalityProjection& projection,
            task_set::fixed::OrderPlanning planning) {
            detail::execute_ordered_locality_with_policies(
                workers, tasks, plan, projection, planning, callback,
                std::forward<Policies>(policies)...);
        });
}

template <typename Backend, typename Score, typename Function,
          typename... Policies>
    requires detail::FixedTaskBackend<Backend>
void run(
    Backend& workers,
    task_set::fixed::Ordered& tasks,
    std::size_t task_count,
    task_set::fixed::ScoreRevision score_revision,
    Score&& score,
    std::span<const std::size_t> changed_tasks,
    Function&& function,
    Policies&&... policies) {
    auto&& score_function = score;
    auto&& callback = function;
    tasks.execute(
        task_count, score_revision, score_function, changed_tasks,
        [&](const task_set::fixed::OrderPlan& plan,
            task_set::fixed::OrderPlanning planning) {
            run(
                workers,
                task_set::fixed::AtomicChunks{
                    plan.task_count(), tasks.grain(), 1},
                [&](std::size_t position, backend::Worker worker,
                    const run_policy::CancellationToken& token) {
                    detail::invoke_task_index(
                        callback, plan.task_at(position), worker, token);
                },
                std::forward<Policies>(policies)...);
            if constexpr (
                detail::reporting_policy_count<Policies...> != 0) {
                detail::assign_ordered_report(
                    detail::selected_report(policies...), plan, planning);
            }
        });
}

template <typename Backend, typename Score, typename Placement,
          typename Function, typename... Policies>
    requires detail::FixedTaskBackend<Backend> &&
        detail::task_set::fixed::PlacementProvider<Placement>
void run(
    Backend& workers,
    task_set::fixed::Ordered& tasks,
    std::size_t task_count,
    task_set::fixed::ScoreRevision score_revision,
    Score&& score,
    std::span<const std::size_t> changed_tasks,
    Placement&& placement,
    Function&& function,
    Policies&&... policies) {
    auto&& score_function = score;
    auto&& placement_function = placement;
    auto&& callback = function;
    tasks.execute_with_placement(
        workers, task_count, score_revision, score_function, changed_tasks,
        placement_function,
        [&](const task_set::fixed::OrderPlan& plan,
            detail::task_set::fixed::LocalityProjection& projection,
            task_set::fixed::OrderPlanning planning) {
            detail::execute_ordered_locality_with_policies(
                workers, tasks, plan, projection, planning, callback,
                std::forward<Policies>(policies)...);
        });
}

template <typename Score, typename Function, typename... Policies>
void run(
    backend::OpenMP& openmp,
    task_set::fixed::Ordered& tasks,
    std::size_t task_count,
    Score&& score,
    Function&& function,
    Policies&&... policies) {
    detail::validate_run_policies<Policies...>();
    const auto token = detail::cancellation_token(policies...);
    auto&& score_function = score;
    auto&& callback = function;
    openmp.run(
        [&](backend::OpenMPRegion& region) {
            run(
                region, tasks, task_count, score_function, callback,
                std::forward<Policies>(policies)...);
        },
        token);
}

template <typename Score, typename Function, typename... Policies>
void run(
    backend::OpenMP& openmp,
    task_set::fixed::Ordered& tasks,
    std::size_t task_count,
    task_set::fixed::ScoreRevision score_revision,
    Score&& score,
    Function&& function,
    Policies&&... policies) {
    detail::validate_run_policies<Policies...>();
    const auto token = detail::cancellation_token(policies...);
    auto&& score_function = score;
    auto&& callback = function;
    openmp.run(
        [&](backend::OpenMPRegion& region) {
            run(
                region, tasks, task_count, score_revision,
                score_function, callback,
                std::forward<Policies>(policies)...);
        },
        token);
}

template <typename Score, typename Function, typename... Policies>
void run(
    backend::OpenMP& openmp,
    task_set::fixed::Ordered& tasks,
    std::size_t task_count,
    task_set::fixed::ScoreRevision score_revision,
    Score&& score,
    std::span<const std::size_t> changed_tasks,
    Function&& function,
    Policies&&... policies) {
    detail::validate_run_policies<Policies...>();
    const auto token = detail::cancellation_token(policies...);
    auto&& score_function = score;
    auto&& callback = function;
    openmp.run(
        [&](backend::OpenMPRegion& region) {
            run(
                region, tasks, task_count, score_revision,
                score_function, changed_tasks, callback,
                std::forward<Policies>(policies)...);
        },
        token);
}

template <typename Score, typename Function, typename... Policies>
void run(
    backend::OpenMP& openmp,
    task_set::fixed::Ordered& tasks,
    std::size_t task_count,
    Score&& score,
    std::span<const std::size_t> changed_tasks,
    Function&& function,
    Policies&&... policies) {
    detail::validate_run_policies<Policies...>();
    const auto token = detail::cancellation_token(policies...);
    auto&& score_function = score;
    auto&& callback = function;
    openmp.run(
        [&](backend::OpenMPRegion& region) {
            run(
                region, tasks, task_count, score_function, changed_tasks,
                callback, std::forward<Policies>(policies)...);
        },
        token);
}

template <typename TaskSet, typename Function, typename... Policies>
    requires detail::OpenMPFixedTaskSet<TaskSet>
void run(
    backend::OpenMP& openmp,
    TaskSet&& tasks,
    Function&& function,
    Policies&&... policies) {
    detail::validate_run_policies<Policies...>();
    const auto token = detail::cancellation_token(policies...);
    auto&& task_set = tasks;
    auto&& callback = function;
    openmp.run(
        [&](backend::OpenMPRegion& region) {
            run(
                region, task_set, callback,
                std::forward<Policies>(policies)...);
        },
        token);
}

}  // namespace paralance
