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
#include <functional>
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
        std::remove_cvref_t<Backend>, ::paralance::backend::OpenMPEpoch>);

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
        ::paralance::task_set::fixed::ContiguousRanges> ||
    std::same_as<
        std::remove_cvref_t<TaskSet>,
        ::paralance::task_set::fixed::Ordered>;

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
        std::invoke(work, observer, token);
        if constexpr (reporting_policy_count<Policies...> != 0) {
            assign_run_report(
                selected_report(policies...), observer.finish());
        }
    } else if constexpr (reporting_policy_count<Policies...> != 0) {
        run_policy::Metrics observer(
            workers.worker_count(), workers.effective_worker_count());
        std::invoke(work, observer, token);
        assign_run_report(selected_report(policies...), observer.finish());
    } else {
        run_policy::detail::NullObservation observer(
            workers.worker_count());
        std::invoke(work, observer, token);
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
    if constexpr (!std::same_as<std::remove_cvref_t<Backend>, backend::Serial>) {
        if (tasks.count < tasks.minimum_parallel_size) {
            backend::Serial serial;
            run(
                serial, tasks, std::forward<Function>(function),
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
        return tasks.execute(
            workers, count, std::forward<Score>(score),
            std::forward<ConflictKeys>(conflicts),
            std::forward<Request>(request), admission, observer,
            callback, token);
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
        return tasks.execute(
            workers, std::move(roots), observer, callback, token);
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
    if constexpr (!std::same_as<std::remove_cvref_t<Backend>, backend::Serial>) {
        if (tasks.count < tasks.minimum_parallel_size) {
            backend::Serial serial;
            run(
                serial, tasks, std::forward<Function>(function),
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
    if constexpr (!std::same_as<std::remove_cvref_t<Backend>, backend::Serial>) {
        if (tasks.count < tasks.minimum_parallel_size) {
            backend::Serial serial;
            run(
                serial, tasks, std::forward<Function>(function),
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
            run_policy::CancellationToken token) {
            detail::invoke_task_range(
                callback, tasks[range_index], worker, token);
        },
        std::forward<Policies>(policies)...);
}

template <typename Backend, typename Function, typename... Policies>
    requires detail::FixedTaskBackend<Backend>
void run(
    Backend& workers,
    task_set::fixed::Ordered tasks,
    Function&& function,
    Policies&&... policies) {
    if (tasks.plan == nullptr) {
        throw std::invalid_argument("ordered task set requires a plan");
    }
    auto&& callback = function;
    run(
        workers,
        task_set::fixed::AtomicChunks{
            tasks.plan->task_count(), tasks.grain, 1},
        [&](std::size_t position, backend::Worker worker,
            run_policy::CancellationToken token) {
            detail::invoke_task_index(
                callback, tasks.plan->task_at(position), worker, token);
        },
        std::forward<Policies>(policies)...);
    if constexpr (detail::reporting_policy_count<Policies...> != 0) {
        auto& report = detail::selected_report(policies...);
        if constexpr (requires {
                          report.effective_cost_levels;
                          report.plan_kind;
                      }) {
            report.effective_cost_levels =
                tasks.plan->effective_cost_levels();
            report.plan_kind = tasks.plan->kind();
        }
    }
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
        [&](backend::OpenMPEpoch& epoch) {
            run(
                epoch, task_set, callback,
                std::forward<Policies>(policies)...);
        },
        token);
}

}  // namespace paralance
