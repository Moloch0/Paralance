#pragma once

#include "paralance/backend/worker.hpp"
#include "paralance/detail/backend/native.hpp"
#include "paralance/run_policy/cancellation.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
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
    // Empty means an intentionally collapsed single-domain topology with no
    // per-worker binding. A non-empty vector binds every worker to the given
    // Linux CPU and derives the real NUMA node from sysfs.
    std::vector<std::uint32_t> worker_cpus;
    NestedRun nested_run{NestedRun::inline_current_worker};
};

class Native {
public:
    explicit Native(std::uint32_t worker_count, NativeOptions options = {})
        : topology_(resolve_topology(worker_count, options.worker_cpus)),
          workers_(
              worker_count,
              options.nested_run == NestedRun::inline_current_worker,
              topology_.worker_cpus),
          nested_run_(options.nested_run) {}

    Native(const Native&) = delete;
    Native& operator=(const Native&) = delete;

    [[nodiscard]] std::uint32_t worker_count() const noexcept {
        return workers_.worker_count();
    }

    [[nodiscard]] std::uint32_t effective_worker_count() const noexcept {
        return workers_.effective_worker_count();
    }

    [[nodiscard]] locality::Domain worker_domain(std::size_t worker) const {
        if (worker >= topology_.worker_domains.size()) {
            throw std::out_of_range("native backend worker is out of range");
        }
        return topology_.worker_domains[worker];
    }

    [[nodiscard]] std::uint32_t domain_count() const noexcept {
        return topology_.domain_count;
    }

    [[nodiscard]] const std::vector<locality::Domain>& worker_domains()
        const noexcept {
        return topology_.worker_domains;
    }

    [[nodiscard]] const std::vector<std::uint32_t>& worker_cpus()
        const noexcept {
        return topology_.worker_cpus;
    }

    [[nodiscard]] bool has_bound_topology() const noexcept {
        return !topology_.worker_cpus.empty();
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

    [[nodiscard]] run_policy::CancellationToken current_token() const noexcept {
        return workers_.current_token();
    }

    template <typename Function>
    void dispatch(
        Function&& function,
        run_policy::CancellationToken token = {}) {
        detail::ExecutionStopState stop_state(
            std::move(token), workers_.current_token());
        workers_.run(stop_state, [&](std::size_t slot, auto active_token) {
            const Worker worker{
                slot, worker_count(), topology_.worker_domains[slot]};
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
    struct ResolvedTopology {
        std::vector<std::uint32_t> worker_cpus;
        std::vector<locality::Domain> worker_domains;
        std::uint32_t domain_count{1};
    };

    [[nodiscard]] static locality::Domain cpu_domain(std::uint32_t cpu) {
#if defined(__linux__)
        const auto directory = std::filesystem::path(
            "/sys/devices/system/cpu") /
            ("cpu" + std::to_string(cpu));
        std::optional<locality::Domain> found;
        for (const auto& entry : std::filesystem::directory_iterator(directory)) {
            const auto name = entry.path().filename().string();
            if (name.size() <= 4 || name.rfind("node", 0) != 0) continue;
            std::size_t consumed{};
            const auto value = std::stoul(name.substr(4), &consumed);
            if (consumed != name.size() - 4 || value >= 64) continue;
            found = static_cast<locality::Domain>(value);
            break;
        }
        // Linux systems without NUMA expose no node symlink. In that case an
        // explicit CPU mapping is still truthful as a single-domain topology.
        return found.value_or(0);
#else
        (void)cpu;
        throw std::logic_error(
            "native topology discovery is only supported on Linux");
#endif
    }

    [[nodiscard]] static ResolvedTopology resolve_topology(
        std::uint32_t worker_count,
        const std::vector<std::uint32_t>& worker_cpus) {
        if (worker_count == 0) {
            throw std::invalid_argument("native backend needs at least one worker");
        }
        ResolvedTopology topology;
        if (worker_cpus.empty()) {
            topology.worker_domains.assign(worker_count, 0);
            return topology;
        }
        if (worker_cpus.size() != worker_count) {
            throw std::invalid_argument(
                "native worker CPU count must match worker count");
        }
        topology.worker_cpus = worker_cpus;
        topology.worker_domains.reserve(worker_count);
        locality::Domain maximum{};
        for (const auto cpu : worker_cpus) {
            const auto domain = cpu_domain(cpu);
            topology.worker_domains.push_back(domain);
            maximum = std::max(maximum, domain);
        }
        topology.domain_count = maximum + 1;
        return topology;
    }

    ResolvedTopology topology_;
    detail::backend::NativeWorkers workers_;
    NestedRun nested_run_{};
    std::uint64_t topology_generation_{1};
};

}  // namespace paralance::backend
