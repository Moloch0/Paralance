#pragma once

#include "paralance/run_policy/cancellation.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <type_traits>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__linux__)
#include <sched.h>
#endif

namespace paralance::detail::backend {

[[nodiscard]] inline std::uint32_t automatic_openmp_worker_count() noexcept {
#ifdef _OPENMP
    auto capacity = static_cast<std::uint32_t>(
        std::max(1, omp_get_max_threads()));
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        std::uint32_t allowed_count = 0;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &allowed)) ++allowed_count;
        }
        if (allowed_count != 0) capacity = std::min(capacity, allowed_count);
    }
#endif
    return capacity;
#else
    return 1;
#endif
}

class ScopedOpenMPAffinity {
public:
    ScopedOpenMPAffinity(
        std::size_t worker,
        std::size_t worker_count) noexcept {
#if defined(__linux__)
        if (worker_count <= 1) return;
        CPU_ZERO(&original_);
        if (sched_getaffinity(0, sizeof(original_), &original_) != 0) return;
        std::size_t allowed_count = 0;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &original_)) ++allowed_count;
        }
        if (allowed_count <= 1) return;
        const auto target_position = std::min(
            allowed_count - 1, worker * allowed_count / worker_count);
        int target_cpu = -1;
        std::size_t position = 0;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &original_)) continue;
            if (position++ == target_position) {
                target_cpu = cpu;
                break;
            }
        }
        if (target_cpu < 0) return;
        cpu_set_t target;
        CPU_ZERO(&target);
        CPU_SET(target_cpu, &target);
        applied_ = sched_setaffinity(0, sizeof(target), &target) == 0;
#else
        (void)worker;
        (void)worker_count;
#endif
    }

    ~ScopedOpenMPAffinity() {
#if defined(__linux__)
        if (applied_) {
            (void)sched_setaffinity(0, sizeof(original_), &original_);
        }
#endif
    }

    ScopedOpenMPAffinity(const ScopedOpenMPAffinity&) = delete;
    ScopedOpenMPAffinity& operator=(const ScopedOpenMPAffinity&) = delete;

private:
#if defined(__linux__)
    cpu_set_t original_{};
    bool applied_{};
#endif
};

class OpenMPEpochState {
public:
    using JobInvoker = void (*)(void*, std::size_t);

    explicit OpenMPEpochState(::paralance::detail::RunContext& run) noexcept
        : run_(&run), token_(run.token()) {}

    OpenMPEpochState(const OpenMPEpochState&) = delete;
    OpenMPEpochState& operator=(const OpenMPEpochState&) = delete;

    void set_worker_count(std::uint32_t count) noexcept {
        worker_count_ = count;
    }

    [[nodiscard]] std::uint32_t worker_count() const noexcept {
        return worker_count_;
    }

    [[nodiscard]] run_policy::CancellationToken token() const noexcept {
        return token_;
    }

    [[nodiscard]] bool collective_active() const noexcept {
        return collective_active_;
    }

    template <typename Function>
    void dispatch(Function&& function) {
        token_.throw_if_stop_requested();
        using Job = std::remove_reference_t<Function>;
        job_context_ = const_cast<void*>(
            static_cast<const void*>(std::addressof(function)));
        job_invoker_ = [](void* context, std::size_t worker) {
            std::invoke(*static_cast<Job*>(context), worker);
        };
        stopping_ = false;
        collective_active_ = true;
#ifdef _OPENMP
#pragma omp barrier
#endif
        invoke_job(0);
#ifdef _OPENMP
#pragma omp barrier
#endif
        collective_active_ = false;
        job_invoker_ = nullptr;
        job_context_ = nullptr;
        run_->rethrow_if_exception();
        token_.throw_if_stop_requested();
    }

    void worker_loop(std::size_t worker) noexcept {
        while (true) {
#ifdef _OPENMP
#pragma omp barrier
#endif
            const bool stopping = stopping_;
            if (!stopping) invoke_job(worker);
#ifdef _OPENMP
#pragma omp barrier
#endif
            if (stopping) return;
        }
    }

    void finish() noexcept {
        job_invoker_ = nullptr;
        job_context_ = nullptr;
        stopping_ = true;
        collective_active_ = false;
#ifdef _OPENMP
#pragma omp barrier
#pragma omp barrier
#endif
    }

private:
    void invoke_job(std::size_t worker) noexcept {
        try {
            job_invoker_(job_context_, worker);
        } catch (...) {
            run_->record_exception(std::current_exception());
        }
    }

    ::paralance::detail::RunContext* run_{};
    run_policy::CancellationToken token_;
    void* job_context_{};
    JobInvoker job_invoker_{};
    std::uint32_t worker_count_{1};
    bool stopping_{};
    bool collective_active_{};
};

}  // namespace paralance::detail::backend
