#pragma once

// Included by the public work-stealing header after Placement and Context have
// been declared. Queueing and invocation machinery remain internal.
namespace paralance::task_set::growing::detail {

template <typename Task>
struct DynamicTask {
    Task value;
    std::size_t depth{};
    Placement placement{};
};

template <typename Task>
class WorkerDeque {
public:
    using value_type = DynamicTask<Task>;

    std::size_t push_local(value_type task) {
        std::lock_guard lock(mutex_);
        tasks_.push_back(std::move(task));
        return tasks_.size();
    }

    [[nodiscard]] std::optional<value_type> pop_local() {
        std::lock_guard lock(mutex_);
        if (tasks_.empty()) return std::nullopt;
        value_type task = std::move(tasks_.back());
        tasks_.pop_back();
        return task;
    }

    std::size_t steal_for(
        backend::LocalityDomain domain,
        std::size_t maximum,
        std::vector<value_type>& output) {
        std::lock_guard lock(mutex_);
        std::size_t stolen{};
        while (!tasks_.empty() && stolen < maximum) {
            if (!tasks_.front().placement.allows(domain)) break;
            output.push_back(std::move(tasks_.front()));
            tasks_.pop_front();
            ++stolen;
        }
        return stolen;
    }

    std::size_t clear() noexcept {
        std::lock_guard lock(mutex_);
        const auto count = tasks_.size();
        tasks_.clear();
        return count;
    }

private:
    std::mutex mutex_;
    std::deque<value_type> tasks_;
};

template <typename Task>
class InjectionQueue {
public:
    using value_type = DynamicTask<Task>;

    std::size_t push(value_type task) {
        std::lock_guard lock(mutex_);
        tasks_.push_back(std::move(task));
        return tasks_.size();
    }

    [[nodiscard]] std::optional<value_type> pop_for(
        backend::LocalityDomain domain) {
        std::lock_guard lock(mutex_);
        const auto take = [&](bool preferred_only)
            -> std::optional<value_type> {
            for (auto iterator = tasks_.begin(); iterator != tasks_.end();
                 ++iterator) {
                if (!iterator->placement.allows(domain)) continue;
                if (preferred_only && !iterator->placement.prefers(domain)) {
                    continue;
                }
                value_type task = std::move(*iterator);
                tasks_.erase(iterator);
                return task;
            }
            return std::nullopt;
        };
        if (auto task = take(true)) return task;
        return take(false);
    }

    std::size_t clear() noexcept {
        std::lock_guard lock(mutex_);
        const auto count = tasks_.size();
        tasks_.clear();
        return count;
    }

private:
    std::mutex mutex_;
    std::deque<value_type> tasks_;
};

template <typename Execute, typename Task>
void invoke_dynamic_task(
    Execute& execute,
    Task& task,
    Context<Task>& context) {
    if constexpr (std::invocable<Execute&, Task&, Context<Task>&>) {
        std::invoke(execute, task, context);
    } else if constexpr (std::invocable<
                             Execute&, const Task&, Context<Task>&>) {
        std::invoke(execute, static_cast<const Task&>(task), context);
    } else if constexpr (std::invocable<Execute&, Task&>) {
        std::invoke(execute, task);
    } else if constexpr (std::invocable<Execute&, const Task&>) {
        std::invoke(execute, static_cast<const Task&>(task));
    } else {
        static_assert(
            std::invocable<Execute&, Task&, Context<Task>&>,
            "dynamic execute must accept task and optional Context");
    }
}

template <typename T>
void update_atomic_max(std::atomic<T>& target, T value) noexcept {
    auto current = target.load(std::memory_order_relaxed);
    while (current < value && !target.compare_exchange_weak(
               current, value,
               std::memory_order_relaxed,
               std::memory_order_relaxed)) {}
}

}  // namespace paralance::task_set::growing::detail
