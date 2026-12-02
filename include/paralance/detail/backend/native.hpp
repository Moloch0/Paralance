#pragma once

#include "paralance/run_policy/cancellation.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace paralance::detail::backend {

// Native-backend worker lifetime. It knows how to broadcast one engine step to
// stable worker slots, but it does not interpret tasks, plans or cost models.
class NativeWorkers {
public:
    explicit NativeWorkers(
        std::uint32_t worker_count,
        bool allow_inline_nesting = true)
        : worker_count_(worker_count),
          allow_inline_nesting_(allow_inline_nesting) {
        if (worker_count == 0) {
            throw std::invalid_argument("native backend needs at least one worker");
        }
        try {
            for (std::uint32_t index = 1; index < worker_count; ++index) {
                workers_.emplace_back([this, index] { worker_loop(index); });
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
        return is_worker_thread() && active_run_ != nullptr
            ? active_run_->token()
            : run_policy::CancellationToken{};
    }

    template <typename Function>
    void run(RunContext& requested_operation, Function&& function) {
        if (is_worker_thread()) {
            if (!allow_inline_nesting_) {
                throw std::logic_error(
                    "nested runs are disabled for this native backend");
            }
            ActiveWorkerScope active(
                this, current_worker_index(), &requested_operation);
            invoke_function(
                function, current_worker_index(), requested_operation.token());
            return;
        }

        auto& run_context = requested_operation;
        std::unique_lock execution_lock(execution_mutex_);
        {
            std::lock_guard lock(state_mutex_);
            active_batch_run_ = &run_context;
            job_ = [&function, &run_context](std::size_t worker_index) {
                invoke_function(function, worker_index, run_context.token());
            };
            pending_ = workers_.size();
            ++generation_;
        }
        work_ready_.notify_all();

        invoke_job(0);

        std::unique_lock state_lock(state_mutex_);
        completed_.wait(state_lock, [this] { return pending_ == 0; });
        job_ = {};
        active_batch_run_ = nullptr;
        state_lock.unlock();
        run_context.rethrow_if_exception();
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
            RunContext* operation) noexcept
            : previous_workers_(active_workers_),
              previous_worker_index_(active_worker_index_),
              previous_run_(active_run_) {
            active_workers_ = workers;
            active_worker_index_ = worker_index;
            active_run_ = operation;
        }

        ~ActiveWorkerScope() {
            active_workers_ = previous_workers_;
            active_worker_index_ = previous_worker_index_;
            active_run_ = previous_run_;
        }

    private:
        NativeWorkers* previous_workers_{};
        std::size_t previous_worker_index_{};
        RunContext* previous_run_{};
    };

    void invoke_job(std::size_t worker_index) noexcept {
        ActiveWorkerScope active(this, worker_index, active_batch_run_);
        try {
            job_(worker_index);
        } catch (...) {
            active_batch_run_->record_exception(
                std::current_exception());
        }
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
    inline static thread_local RunContext* active_run_{};

    std::uint32_t worker_count_{};
    bool allow_inline_nesting_{true};
    std::mutex execution_mutex_;
    std::mutex state_mutex_;
    std::condition_variable work_ready_;
    std::condition_variable completed_;
    std::function<void(std::size_t)> job_;
    RunContext* active_batch_run_{};
    std::uint64_t generation_{};
    std::size_t pending_{};
    bool shutting_down_{};
    std::vector<std::thread> workers_;
};

}  // namespace paralance::detail::backend
