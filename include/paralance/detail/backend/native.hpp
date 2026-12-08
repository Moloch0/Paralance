#pragma once

#include "paralance/run_policy/cancellation.hpp"

#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace paralance::detail::backend {

// Native-backend worker lifetime. It broadcasts one dispatch callback to
// stable worker slots, but it does not interpret tasks, plans or cost models.
class NativeWorkers {
    class ScopedAffinity;

public:
    explicit NativeWorkers(
        std::uint32_t worker_count,
        bool allow_inline_nesting = true,
        std::vector<std::uint32_t> worker_cpus = {})
        : worker_count_(worker_count),
          allow_inline_nesting_(allow_inline_nesting),
          worker_cpus_(std::move(worker_cpus)) {
        if (worker_count == 0) {
            throw std::invalid_argument("native backend needs at least one worker");
        }
        if (!worker_cpus_.empty() && worker_cpus_.size() != worker_count) {
            throw std::invalid_argument(
                "native worker CPU count must match worker count");
        }
        validate_worker_cpus();
        try {
            for (std::uint32_t index = 1; index < worker_count; ++index) {
                workers_.emplace_back([this, index] { worker_entry(index); });
            }
            if (!worker_cpus_.empty()) {
                std::unique_lock startup_lock(startup_mutex_);
                startup_complete_.wait(startup_lock, [this] {
                    return startup_workers_ == workers_.size();
                });
                if (startup_exception_) {
                    std::rethrow_exception(startup_exception_);
                }
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~NativeWorkers() { shutdown(); }
    NativeWorkers(const NativeWorkers&) = delete;
    NativeWorkers& operator=(const NativeWorkers&) = delete;

    [[nodiscard]] std::uint32_t worker_count() const noexcept {
        return worker_count_;
    }

    [[nodiscard]] std::uint32_t effective_worker_count() const noexcept {
        return is_worker_thread() ? 1U : worker_count_;
    }

    [[nodiscard]] bool is_worker_thread() const noexcept {
        return active_workers_ == this;
    }

    [[nodiscard]] std::size_t current_worker_index() const noexcept {
        return is_worker_thread() ? active_worker_index_ : 0;
    }

    [[nodiscard]] run_policy::CancellationToken current_token() const noexcept {
        return is_worker_thread() && active_stop_state_ != nullptr
            ? active_stop_state_->token()
            : run_policy::CancellationToken{};
    }

    template <typename Function>
    void run(ExecutionStopState& requested_stop_state, Function&& function) {
        if (is_worker_thread()) {
            if (!allow_inline_nesting_) {
                throw std::logic_error(
                    "nested runs are disabled for this native backend");
            }
            ActiveWorkerScope active(
                this, current_worker_index(), &requested_stop_state);
            invoke_function(
                function, current_worker_index(), requested_stop_state.token());
            return;
        }

        auto& stop_state = requested_stop_state;
        std::unique_lock execution_lock(execution_mutex_);
        ScopedAffinity caller_affinity(
            worker_cpus_.empty()
                ? std::optional<std::uint32_t>{}
                : std::optional<std::uint32_t>{worker_cpus_.front()});
        {
            std::lock_guard lock(state_mutex_);
            active_batch_stop_state_ = &stop_state;
            job_ = [&function, &stop_state](std::size_t worker_index) {
                invoke_function(function, worker_index, stop_state.token());
            };
            pending_ = workers_.size();
            ++generation_;
        }
        work_ready_.notify_all();

        invoke_job(0);

        std::unique_lock state_lock(state_mutex_);
        completed_.wait(state_lock, [this] { return pending_ == 0; });
        job_ = {};
        active_batch_stop_state_ = nullptr;
        state_lock.unlock();
        stop_state.rethrow_if_exception();
    }

private:
    template <typename Function>
    static void invoke_function(
        Function& function,
        std::size_t worker_index,
        run_policy::CancellationToken token) {
        if constexpr (std::is_invocable_v<
                          Function&, std::size_t, run_policy::CancellationToken>) {
            std::invoke(function, worker_index, token);
        } else if constexpr (std::is_invocable_v<Function&, std::size_t>) {
            std::invoke(function, worker_index);
        } else if constexpr (std::is_invocable_v<Function&, run_policy::CancellationToken>) {
            std::invoke(function, token);
        } else {
            std::invoke(function);
        }
    }

    class ActiveWorkerScope {
    public:
        ActiveWorkerScope(
            NativeWorkers* workers,
            std::size_t worker_index,
            ExecutionStopState* stop_state) noexcept
            : previous_workers_(active_workers_),
              previous_worker_index_(active_worker_index_),
              previous_stop_state_(active_stop_state_) {
            active_workers_ = workers;
            active_worker_index_ = worker_index;
            active_stop_state_ = stop_state;
        }

        ~ActiveWorkerScope() {
            active_workers_ = previous_workers_;
            active_worker_index_ = previous_worker_index_;
            active_stop_state_ = previous_stop_state_;
        }

    private:
        NativeWorkers* previous_workers_{};
        std::size_t previous_worker_index_{};
        ExecutionStopState* previous_stop_state_{};
    };

    class ScopedAffinity {
    public:
        explicit ScopedAffinity(std::optional<std::uint32_t> cpu) {
            if (!cpu) return;
#if defined(__linux__)
            const auto get_error = pthread_getaffinity_np(
                pthread_self(), sizeof(previous_), &previous_);
            if (get_error != 0) {
                throw std::system_error(
                    get_error, std::generic_category(),
                    "cannot read native caller affinity");
            }
            bind_current_thread(*cpu);
            active_ = true;
#else
            (void)cpu;
            throw std::logic_error(
                "native worker CPU binding is only supported on Linux");
#endif
        }

        ~ScopedAffinity() noexcept {
#if defined(__linux__)
            if (active_) {
                const auto error = pthread_setaffinity_np(
                    pthread_self(), sizeof(previous_), &previous_);
                if (error != 0) std::terminate();
            }
#endif
        }

        ScopedAffinity(const ScopedAffinity&) = delete;
        ScopedAffinity& operator=(const ScopedAffinity&) = delete;

    private:
#if defined(__linux__)
        cpu_set_t previous_{};
#endif
        bool active_{};
    };

    static void bind_current_thread(std::uint32_t cpu) {
#if defined(__linux__)
        if (cpu >= CPU_SETSIZE) {
            throw std::out_of_range(
                "native worker CPU exceeds CPU_SETSIZE");
        }
        cpu_set_t target;
        CPU_ZERO(&target);
        CPU_SET(static_cast<int>(cpu), &target);
        const auto error = pthread_setaffinity_np(
            pthread_self(), sizeof(target), &target);
        if (error != 0) {
            throw std::system_error(
                error, std::generic_category(),
                "cannot bind native worker to CPU");
        }
#else
        (void)cpu;
        throw std::logic_error(
            "native worker CPU binding is only supported on Linux");
#endif
    }

    void validate_worker_cpus() const {
        if (worker_cpus_.empty()) return;
#if defined(__linux__)
        cpu_set_t allowed;
        const auto error = pthread_getaffinity_np(
            pthread_self(), sizeof(allowed), &allowed);
        if (error != 0) {
            throw std::system_error(
                error, std::generic_category(),
                "cannot read process CPU affinity");
        }
        for (const auto cpu : worker_cpus_) {
            if (cpu >= CPU_SETSIZE ||
                !CPU_ISSET(static_cast<int>(cpu), &allowed)) {
                throw std::invalid_argument(
                    "native worker CPU is outside the current affinity mask");
            }
        }
#else
        throw std::logic_error(
            "native worker CPU binding is only supported on Linux");
#endif
    }

    void invoke_job(std::size_t worker_index) noexcept {
        ActiveWorkerScope active(
            this, worker_index, active_batch_stop_state_);
        try {
            job_(worker_index);
        } catch (...) {
            active_batch_stop_state_->record_exception(
                std::current_exception());
        }
    }

    void worker_entry(std::size_t worker_index) noexcept {
        if (worker_cpus_.empty()) {
            worker_loop(worker_index);
            return;
        }
        try {
            bind_current_thread(worker_cpus_[worker_index]);
        } catch (...) {
            std::lock_guard startup_lock(startup_mutex_);
            if (!startup_exception_) startup_exception_ = std::current_exception();
            ++startup_workers_;
            startup_complete_.notify_one();
            return;
        }
        {
            std::lock_guard startup_lock(startup_mutex_);
            ++startup_workers_;
            startup_complete_.notify_one();
        }
        worker_loop(worker_index);
    }

    void worker_loop(std::size_t worker_index) {
        std::uint64_t observed_generation = 0;
        while (true) {
            std::unique_lock lock(state_mutex_);
            work_ready_.wait(lock, [this, observed_generation] {
                return shutting_down_ || generation_ != observed_generation;
            });
            if (shutting_down_) return;
            observed_generation = generation_;
            lock.unlock();

            invoke_job(worker_index);

            lock.lock();
            if (--pending_ == 0) completed_.notify_one();
        }
    }

    void shutdown() noexcept {
        {
            std::lock_guard lock(state_mutex_);
            shutting_down_ = true;
        }
        work_ready_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
        workers_.clear();
    }

    inline static thread_local NativeWorkers* active_workers_{};
    inline static thread_local std::size_t active_worker_index_{};
    inline static thread_local ExecutionStopState* active_stop_state_{};

    std::uint32_t worker_count_{};
    bool allow_inline_nesting_{true};
    std::vector<std::uint32_t> worker_cpus_;
    std::mutex startup_mutex_;
    std::condition_variable startup_complete_;
    std::size_t startup_workers_{};
    std::exception_ptr startup_exception_;
    std::mutex execution_mutex_;
    std::mutex state_mutex_;
    std::condition_variable work_ready_;
    std::condition_variable completed_;
    std::function<void(std::size_t)> job_;
    ExecutionStopState* active_batch_stop_state_{};
    std::uint64_t generation_{};
    std::size_t pending_{};
    bool shutting_down_{};
    std::vector<std::thread> workers_;
};

}  // namespace paralance::detail::backend
