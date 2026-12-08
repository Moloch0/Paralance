#pragma once

// Included by the public work-stealing header after Placement and SpawnContext
// have been declared. Queueing and invocation machinery remain internal.
namespace paralance::task_set::growing::detail {

template <typename Task>
struct DynamicTask {
    Task value;
    std::size_t depth{};
    locality::Placement placement{};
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
        locality::Domain domain,
        std::size_t maximum,
        std::vector<value_type>& output) {
        std::lock_guard lock(mutex_);
        std::size_t stolen{};
        while (!tasks_.empty() && stolen < maximum) {
            auto selected = tasks_.end();
            for (const auto locality_class : {
                     locality::Class::preferred,
                     locality::Class::unplaced,
                     locality::Class::remote}) {
                selected = std::find_if(
                    tasks_.begin(), tasks_.end(), [&](const auto& task) {
                        return task.placement.classify(domain) == locality_class;
                    });
                if (selected != tasks_.end()) break;
            }
            if (selected == tasks_.end()) break;
            output.push_back(std::move(*selected));
            tasks_.erase(selected);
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
        if (task.placement.has_preference()) {
            preferred_[task.placement.preferred_domain].push_back(
                std::move(task));
        } else {
            unplaced_.push_back(std::move(task));
        }
        return ++size_;
    }

    [[nodiscard]] std::optional<value_type> pop_for(
        locality::Domain domain,
        bool allow_remote) {
        std::lock_guard lock(mutex_);
        const auto take = [&](auto& queue, locality::Class locality_class)
            -> std::optional<value_type> {
            for (auto iterator = queue.begin(); iterator != queue.end();
                 ++iterator) {
                if (iterator->placement.classify(domain) != locality_class) {
                    continue;
                }
                value_type task = std::move(*iterator);
                queue.erase(iterator);
                --size_;
                return task;
            }
            return std::nullopt;
        };
        if (domain < preferred_.size()) {
            if (auto task = take(
                    preferred_[domain], locality::Class::preferred)) {
                return task;
            }
        }
        if (auto task = take(unplaced_, locality::Class::unplaced)) {
            return task;
        }
        if (!allow_remote) return std::nullopt;
        for (std::size_t source = 0; source < preferred_.size(); ++source) {
            if (source == domain) continue;
            if (auto task = take(
                    preferred_[source], locality::Class::remote)) {
                return task;
            }
        }
        return std::nullopt;
    }

    std::size_t clear() noexcept {
        std::lock_guard lock(mutex_);
        const auto count = size_;
        for (auto& queue : preferred_) queue.clear();
        unplaced_.clear();
        size_ = 0;
        return count;
    }

private:
    std::mutex mutex_;
    std::array<std::deque<value_type>, 64> preferred_;
    std::deque<value_type> unplaced_;
    std::size_t size_{};
};

template <typename Execute, typename Task>
void invoke_dynamic_task(
    Execute& execute,
    Task& task,
    SpawnContext<Task>& context) {
    if constexpr (std::invocable<Execute&, Task&, SpawnContext<Task>&>) {
        std::invoke(execute, task, context);
    } else if constexpr (std::invocable<
                             Execute&, const Task&, SpawnContext<Task>&>) {
        std::invoke(execute, static_cast<const Task&>(task), context);
    } else if constexpr (std::invocable<Execute&, Task&>) {
        std::invoke(execute, task);
    } else if constexpr (std::invocable<Execute&, const Task&>) {
        std::invoke(execute, static_cast<const Task&>(task));
    } else {
        static_assert(
            std::invocable<Execute&, Task&, SpawnContext<Task>&>,
            "dynamic execute must accept task and optional SpawnContext");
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
