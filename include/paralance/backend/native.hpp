#pragma once

#include "paralance/backend/worker.hpp"
#include "paralance/detail/backend/native.hpp"
#include "paralance/run_policy/cancellation.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace paralance::backend {

enum class NestedRun : std::uint8_t {
    inline_current_worker,
    reject,
};

struct NativeOptions {
    std::vector<LocalityDomain> worker_domains;
    NestedRun nested_run{NestedRun::inline_current_worker};
};

class Native {
public:
    explicit Native(std::uint32_t worker_count, NativeOptions options = {})
        : workers_(
              worker_count,
              options.nested_run == NestedRun::inline_current_worker),
          nested_run_(options.nested_run),
          worker_domains_(std::move(options.worker_domains)) {
        if (worker_domains_.empty()) {
            worker_domains_.assign(worker_count, 0);
        } else if (worker_domains_.size() != worker_count) {
            throw std::invalid_argument(
                "native backend worker-domain count must match worker count");
        }
        const auto maximum = *std::max_element(
            worker_domains_.begin(), worker_domains_.end());
        if (maximum >= 64) {
            throw std::invalid_argument(
                "native backend supports at most 64 locality domains");
        }
        domain_count_ = maximum + 1;
    }

    Native(const Native&) = delete;
    Native& operator=(const Native&) = delete;

    [[nodiscard]] std::uint32_t worker_count() const noexcept {
        return workers_.worker_count();
    }

    [[nodiscard]] std::uint32_t effective_worker_count() const noexcept {
        return workers_.effective_worker_count();
    }

    [[nodiscard]] LocalityDomain worker_domain(std::size_t worker) const {
        if (worker >= worker_domains_.size()) {
            throw std::out_of_range("native backend worker is out of range");
        }
        return worker_domains_[worker];
    }

    [[nodiscard]] std::uint32_t domain_count() const noexcept {
        return domain_count_;
    }

    [[nodiscard]] const std::vector<LocalityDomain>& worker_domains()
        const noexcept {
        return worker_domains_;
    }

    [[nodiscard]] std::uint64_t topology_generation() const noexcept {
        return topology_generation_;
    }

    [[nodiscard]] NestedRun nested_run() const noexcept { return nested_run_; }

    [[nodiscard]] bool is_worker_thread() const noexcept {
        return workers_.is_worker_thread();
    }

    [[nodiscard]] std::size_t current_worker_index() const noexcept {
        return workers_.current_worker_index();
    }

    template <typename Function>
    void dispatch(
        Function&& function,
        run_policy::CancellationToken token = {}) {
        detail::RunContext context(
            std::move(token), workers_.current_token());
        workers_.run(context, [&](std::size_t slot, auto active_token) {
            const Worker worker{
                slot, worker_count(), worker_domains_[slot]};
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
        });
    }

private:
    detail::backend::NativeWorkers workers_;
    NestedRun nested_run_{};
    std::vector<LocalityDomain> worker_domains_;
    std::uint32_t domain_count_{1};
    std::uint64_t topology_generation_{1};
};

}  // namespace paralance::backend
