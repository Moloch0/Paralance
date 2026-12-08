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

class OpenMPRegion {
public:
    OpenMPRegion(const OpenMPRegion&) = delete;
    OpenMPRegion& operator=(const OpenMPRegion&) = delete;

    [[nodiscard]] std::uint32_t worker_count() const noexcept {
        return state_->worker_count();
    }

    [[nodiscard]] std::uint32_t effective_worker_count() const noexcept {
        return worker_count();
    }

    [[nodiscard]] static constexpr locality::Domain worker_domain(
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
        ::paralance::detail::ExecutionStopState stop_state(
            std::move(token), state_->token());
        const auto active_token = stop_state.token();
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
    explicit OpenMPRegion(
        detail::backend::OpenMPRegionState& state) noexcept
        : state_(&state) {}

    void require_coordinator() const {
#ifdef _OPENMP
        if (omp_get_thread_num() != 0) {
            throw std::logic_error(
                "OpenMP region dispatch must be called by its coordinator");
        }
#endif
        if (state_->collective_active()) {
            throw std::logic_error("OpenMP region dispatch cannot be nested");
        }
    }

    detail::backend::OpenMPRegionState* state_{};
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
        ::paralance::detail::ExecutionStopState stop_state(std::move(token));
        detail::backend::OpenMPRegionState state(stop_state);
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
                OpenMPRegion region(state);
                try {
                    state.token().throw_if_stop_requested();
                    if constexpr (std::invocable<Coordinator&, OpenMPRegion&>) {
                        std::invoke(callback, region);
                    } else {
                        std::invoke(callback);
                    }
                } catch (...) {
                    stop_state.record_exception(std::current_exception());
                }
                state.finish();
            } else {
                state.worker_loop(worker);
            }
        }
        stop_state.rethrow_if_exception();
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
