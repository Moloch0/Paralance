#pragma once

#include <atomic>
#include <stdexcept>

namespace paralance::detail::task_set {

class Workspace {
public:
    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

protected:
    class RunGuard {
    public:
        explicit RunGuard(Workspace& workspace)
            : workspace_(&workspace) {
            if (workspace_->active_.test_and_set(std::memory_order_acquire)) {
                workspace_ = nullptr;
                throw std::logic_error(
                    "concurrent runs on one task-set workspace are not "
                    "supported");
            }
        }

        ~RunGuard() {
            if (workspace_ != nullptr) {
                workspace_->active_.clear(std::memory_order_release);
            }
        }

        RunGuard(const RunGuard&) = delete;
        RunGuard& operator=(const RunGuard&) = delete;
        RunGuard(RunGuard&& other) noexcept
            : workspace_(other.workspace_) {
            other.workspace_ = nullptr;
        }
        RunGuard& operator=(RunGuard&&) = delete;

    private:
        Workspace* workspace_{};
    };

    [[nodiscard]] RunGuard begin_run() { return RunGuard(*this); }

private:
    std::atomic_flag active_ = ATOMIC_FLAG_INIT;
};

}  // namespace paralance::detail::task_set
