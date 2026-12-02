#pragma once

#include "paralance/backend/worker.hpp"
#include "paralance/detail/backend/openmp.hpp"
#include "paralance/run_policy/cancellation.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace paralance::backend {

class OpenMP;

class OpenMPEpoch {
public:
    OpenMPEpoch(const OpenMPEpoch&) = delete;
    OpenMPEpoch& operator=(const OpenMPEpoch&) = delete;

    [[nodiscard]] std::uint32_t worker_count() const noexcept {
        return state_->worker_count();
    }

    [[nodiscard]] std::uint32_t effective_worker_count() const noexcept {
        return worker_count();
    }

    [[nodiscard]] static constexpr LocalityDomain worker_domain(
        std::size_t) noexcept {
        return 0;
    }

    [[nodiscard]] run_policy::CancellationToken token() const noexcept {
        return state_->token();
    }

    template <typename Function>
    void dispatch(
        Function&& function,
        run_policy::CancellationToken token = {}) {
        require_coordinator();
        const auto active_token = token ? token : state_->token();
        active_token.throw_if_stop_requested();
        auto callback = [&](std::size_t slot) {
            const Worker worker{slot, worker_count(), 0};
            if constexpr (std::invocable<
                              Function&, Worker,
                              run_policy::CancellationToken>) {
                std::invoke(function, worker, active_token);
            } else if constexpr (std::invocable<Function&, Worker>) {
                std::invoke(function, worker);
            } else {
                static_assert(
                    std::is_invocable_v<Function&, Worker>,
                    "backend callback must accept Worker, optionally followed "
                    "by CancellationToken");
            }
        };
        state_->dispatch(callback);
    }

private:
    explicit OpenMPEpoch(detail::backend::OpenMPEpochState& state) noexcept
        : state_(&state) {}

    void require_coordinator() const {
#ifdef _OPENMP
        if (omp_get_thread_num() != 0) {
            throw std::logic_error(
                "OpenMP epoch dispatch must be called by its coordinator");
        }
#endif
        if (state_->collective_active()) {
            throw std::logic_error("OpenMP epoch dispatch cannot be nested");
        }
    }

    detail::backend::OpenMPEpochState* state_{};
    friend class OpenMP;
};

class OpenMP {
public:
    explicit OpenMP(std::uint32_t worker_count = 0)
        : worker_count_(worker_count) {
        if (worker_count > static_cast<std::uint32_t>(
                               std::numeric_limits<int>::max())) {
            throw std::invalid_argument(
                "OpenMP worker count exceeds int range");
        }
    }

    OpenMP(const OpenMP&) = delete;
    OpenMP& operator=(const OpenMP&) = delete;

    [[nodiscard]] std::uint32_t worker_count() const noexcept {
#ifdef _OPENMP
        return worker_count_ != 0
            ? worker_count_
            : detail::backend::automatic_openmp_worker_count();
#else
        return worker_count_ == 0 ? 1 : worker_count_;
#endif
    }

    template <typename Coordinator>
    void run(
        Coordinator&& coordinator,
        run_policy::CancellationToken token = {}) {
#ifdef _OPENMP
        if (omp_in_parallel()) {
            throw std::logic_error(
                "OpenMP backend cannot start inside a parallel region");
        }
        ::paralance::detail::RunContext run_context(std::move(token));
        detail::backend::OpenMPEpochState state(run_context);
        auto& callback = coordinator;
        const auto threads = static_cast<int>(worker_count());
#pragma omp parallel num_threads(threads)
        {
            const auto worker = static_cast<std::size_t>(omp_get_thread_num());
            detail::backend::ScopedOpenMPAffinity affinity(
                worker, static_cast<std::size_t>(omp_get_num_threads()));
#pragma omp single
            state.set_worker_count(
                static_cast<std::uint32_t>(omp_get_num_threads()));
            if (worker == 0) {
                OpenMPEpoch epoch(state);
                try {
                    state.token().throw_if_stop_requested();
                    if constexpr (std::invocable<Coordinator&, OpenMPEpoch&>) {
                        std::invoke(callback, epoch);
                    } else {
                        std::invoke(callback);
                    }
                } catch (...) {
                    run_context.record_exception(std::current_exception());
                }
                state.finish();
            } else {
                state.worker_loop(worker);
            }
        }
        run_context.rethrow_if_exception();
        if (run_context.stop_requested()) throw run_policy::Canceled{};
#else
        (void)coordinator;
        (void)token;
        throw std::logic_error(
            "OpenMP backend requires OpenMP compiler support");
#endif
    }

private:
    std::uint32_t worker_count_{};
};

}  // namespace paralance::backend
