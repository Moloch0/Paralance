#pragma once

#include "paralance/run_policy/reporting.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace paralance::run_policy {

template <typename T>
concept Observer = requires {
    typename std::bool_constant<static_cast<bool>(T::enabled)>;
} && requires(
    T& observer,
    const T& constant,
    std::size_t worker,
    std::uint64_t probes) {
    { observer.batch_start() } noexcept;
    { observer.execute_start() } noexcept;
    { observer.execute_finish() } noexcept;
    { observer.task_start(worker) } noexcept;
    { observer.task_finish(worker) } noexcept;
    { observer.scheduler_probe(probes) } noexcept;
    { constant.finish() } -> std::same_as<RunReport>;
};

template <typename T>
struct Observation {
    T* observer{};

    explicit Observation(T& value) noexcept : observer(&value) {}
};

template <typename T>
Observation(T&) -> Observation<T>;

namespace detail {

inline void saturating_add(std::uint64_t& target, std::uint64_t value) noexcept {
    target = value > std::numeric_limits<std::uint64_t>::max() - target
        ? std::numeric_limits<std::uint64_t>::max()
        : target + value;
}

class NullObservation {
public:
    static constexpr bool enabled = false;
    explicit NullObservation(std::uint32_t) noexcept {}
    void batch_start() noexcept {}
    void execute_start() noexcept {}
    void execute_finish() noexcept {}
    void task_start(std::size_t) noexcept {}
    void task_finish(std::size_t) noexcept {}
    void scheduler_probe(std::uint64_t = 1) noexcept {}
    [[nodiscard]] RunReport finish() const noexcept { return {}; }
};

}  // namespace detail

class Metrics {
public:
    static constexpr bool enabled = true;
    using Clock = std::chrono::steady_clock;

    Metrics(std::uint32_t storage_slots, std::uint32_t effective_capacity)
        : worker_capacity_(effective_capacity),
          worker_active_ns_(storage_slots),
          task_begin_(storage_slots) {}

    void batch_start() noexcept {
        std::fill(worker_active_ns_.begin(), worker_active_ns_.end(), 0);
        std::fill(task_begin_.begin(), task_begin_.end(), Clock::time_point{});
        tasks_completed_.store(0, std::memory_order_relaxed);
        max_task_ns_.store(0, std::memory_order_relaxed);
        active_callbacks_.store(0, std::memory_order_relaxed);
        peak_concurrency_.store(0, std::memory_order_relaxed);
        scheduler_probes_.store(0, std::memory_order_relaxed);
        execute_begin_ = {};
        execute_wall_ns_ = 0;
        wall_begin_ = Clock::now();
        started_ = true;
    }

    void execute_start() noexcept { execute_begin_ = Clock::now(); }
    void execute_finish() noexcept {
        execute_wall_ns_ = elapsed_ns(execute_begin_);
    }
    void task_start(std::size_t worker) noexcept {
        task_begin_[worker] = Clock::now();
        const auto active = active_callbacks_.fetch_add(
            1, std::memory_order_relaxed) + 1;
        update_max(peak_concurrency_, active);
    }

    void task_finish(std::size_t worker) noexcept {
        const auto duration = elapsed_ns(task_begin_[worker]);
        active_callbacks_.fetch_sub(1, std::memory_order_relaxed);
        detail::saturating_add(worker_active_ns_[worker], duration);
        tasks_completed_.fetch_add(1, std::memory_order_relaxed);
        update_max(max_task_ns_, duration);
    }

    void scheduler_probe(std::uint64_t count = 1) noexcept {
        scheduler_probes_.fetch_add(count, std::memory_order_relaxed);
    }

    [[nodiscard]] RunReport finish() const noexcept {
        RunReport report;
        report.worker_capacity = worker_capacity_;
        if (!started_) return report;
        report.wall_ns = elapsed_ns(wall_begin_);
        report.execute_wall_ns = execute_wall_ns_;
        report.tasks_completed = tasks_completed_.load(
            std::memory_order_relaxed);
        report.max_task_ns = max_task_ns_.load(std::memory_order_relaxed);
        report.peak_concurrency = peak_concurrency_.load(
            std::memory_order_relaxed);
        report.scheduler_probes = scheduler_probes_.load(
            std::memory_order_relaxed);
        for (const auto active : worker_active_ns_) {
            detail::saturating_add(report.active_ns, active);
            report.max_worker_active_ns = std::max(
                report.max_worker_active_ns, active);
        }
        return report;
    }

private:
    [[nodiscard]] static std::uint64_t elapsed_ns(
        Clock::time_point begin) noexcept {
        if (begin == Clock::time_point{}) return 0;
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - begin).count());
    }

    template <typename T>
    static void update_max(std::atomic<T>& target, T value) noexcept {
        auto current = target.load(std::memory_order_relaxed);
        while (current < value && !target.compare_exchange_weak(
                   current, value, std::memory_order_relaxed,
                   std::memory_order_relaxed)) {}
    }

    std::uint32_t worker_capacity_{};
    bool started_{};
    Clock::time_point wall_begin_{};
    Clock::time_point execute_begin_{};
    std::uint64_t execute_wall_ns_{};
    std::vector<std::uint64_t> worker_active_ns_;
    std::vector<Clock::time_point> task_begin_;
    std::atomic<std::uint64_t> tasks_completed_{};
    std::atomic<std::uint64_t> max_task_ns_{};
    std::atomic<std::uint32_t> active_callbacks_{};
    std::atomic<std::uint32_t> peak_concurrency_{};
    std::atomic<std::uint64_t> scheduler_probes_{};
};

}  // namespace paralance::run_policy
