#pragma once

#include "paralance/backend/worker.hpp"
#include "paralance/backend/native.hpp"

#include <concepts>
#include <cstddef>
#include <deque>
#include <functional>
#include <stdexcept>
#include <utility>

namespace paralance::backend {

// Persistent storage indexed by Native's stable worker identity.
template <typename T>
class WorkerLocal {
public:
    template <typename Factory>
    WorkerLocal(std::size_t workers, Factory&& factory) {
        if (workers == 0) {
            throw std::invalid_argument("worker-local storage needs workers");
        }
        for (std::size_t worker = 0; worker < workers; ++worker) {
            if constexpr (std::invocable<Factory&, std::size_t>) {
                values_.emplace_back(std::invoke(factory, worker));
            } else {
                values_.emplace_back(std::invoke(factory));
            }
        }
    }

    explicit WorkerLocal(std::size_t workers)
        requires std::default_initializable<T> {
        if (workers == 0) {
            throw std::invalid_argument("worker-local storage needs workers");
        }
        for (std::size_t worker = 0; worker < workers; ++worker) {
            values_.emplace_back();
        }
    }

    explicit WorkerLocal(const Native& backend)
        requires std::default_initializable<T>
        : WorkerLocal(backend.worker_count()) {
        owner_ = &backend;
    }

    template <typename Factory>
    WorkerLocal(const Native& backend, Factory&& factory)
        : WorkerLocal(
              backend.worker_count(), std::forward<Factory>(factory)) {
        owner_ = &backend;
    }

    [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }

    T& operator[](std::size_t worker) noexcept { return values_[worker]; }
    const T& operator[](std::size_t worker) const noexcept {
        return values_[worker];
    }

    [[nodiscard]] T& current(const Native& backend) {
        return values_[checked_worker_index(backend)];
    }

    [[nodiscard]] const T& current(const Native& backend) const {
        return values_[checked_worker_index(backend)];
    }

    [[nodiscard]] T& current(Worker worker) {
        return values_[checked_worker_index(worker)];
    }

    [[nodiscard]] const T& current(Worker worker) const {
        return values_[checked_worker_index(worker)];
    }

    [[nodiscard]] std::deque<T>& values() noexcept { return values_; }
    [[nodiscard]] const std::deque<T>& values() const noexcept {
        return values_;
    }

private:
    [[nodiscard]] std::size_t checked_worker_index(
        Worker worker) const {
        if (worker.slot >= worker.capacity || worker.slot >= values_.size()) {
            throw std::out_of_range(
                "worker-local storage is smaller than the active backend");
        }
        return worker.slot;
    }

    [[nodiscard]] std::size_t checked_worker_index(
        const Native& backend) const {
        if (owner_ != nullptr && owner_ != &backend) {
            throw std::invalid_argument(
                "worker-local storage belongs to a different backend");
        }
        if (!backend.is_worker_thread()) {
            throw std::logic_error(
                "worker-local current() requires an active native worker");
        }
        const auto worker = backend.current_worker_index();
        if (worker >= values_.size()) {
            throw std::out_of_range(
                "worker-local storage is smaller than the native backend");
        }
        return worker;
    }

    // deque does not relocate existing elements when it grows, so default-
    // constructed non-movable state such as std::mutex is supported.
    std::deque<T> values_;
    const Native* owner_{};
};

}  // namespace paralance::backend
