#pragma once

#include <cstdint>

namespace paralance::run_policy {

struct RunReport {
    std::uint64_t wall_ns{};
    std::uint64_t execute_wall_ns{};
    std::uint64_t active_ns{};
    std::uint64_t max_worker_active_ns{};
    std::uint64_t max_task_ns{};
    std::uint64_t tasks_completed{};
    std::uint32_t worker_capacity{};
    std::uint32_t peak_concurrency{};
    std::uint64_t scheduler_probes{};

    [[nodiscard]] double occupancy() const noexcept {
        if (wall_ns == 0 || worker_capacity == 0) return 0.0;
        const auto denominator = static_cast<long double>(wall_ns) *
            worker_capacity;
        return static_cast<double>(active_ns / denominator);
    }

    [[nodiscard]] double load_imbalance() const noexcept {
        if (active_ns == 0 || max_worker_active_ns == 0 ||
            worker_capacity == 0) return 0.0;
        const auto mean = static_cast<long double>(active_ns) /
            worker_capacity;
        return static_cast<double>(max_worker_active_ns / mean);
    }

    [[nodiscard]] double coordination_density() const noexcept {
        return tasks_completed == 0
            ? 0.0
            : static_cast<double>(scheduler_probes) / tasks_completed;
    }
};

template <typename Report = RunReport>
struct Reporting {
    Report* output{};

    explicit Reporting(Report& value) noexcept : output(&value) {}
};

template <typename Report>
Reporting(Report&) -> Reporting<Report>;

}  // namespace paralance::run_policy
