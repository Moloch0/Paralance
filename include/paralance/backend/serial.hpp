#pragma once

#include "paralance/backend/worker.hpp"
#include "paralance/run_policy/cancellation.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>

namespace paralance::backend {

class Serial {
public:
    [[nodiscard]] static constexpr std::uint32_t worker_count() noexcept {
        return 1;
    }

    [[nodiscard]] static constexpr std::uint32_t effective_worker_count()
        noexcept {
        return 1;
    }

    [[nodiscard]] static constexpr locality::Domain worker_domain(
        std::size_t) noexcept {
        return 0;
    }

    template <typename Function>
    void dispatch(
        Function&& function,
        run_policy::CancellationToken token = {}) {
        token.throw_if_stop_requested();
        const Worker worker{0, 1, 0};
        if constexpr (std::invocable<
                          Function&, Worker,
                          run_policy::CancellationToken>) {
            std::invoke(function, worker, token);
        } else if constexpr (std::invocable<Function&, Worker>) {
            std::invoke(function, worker);
        } else {
            static_assert(
                std::is_invocable_v<Function&, Worker>,
                "backend callback must accept Worker, optionally followed by "
                "CancellationToken");
        }
    }
};

}  // namespace paralance::backend
