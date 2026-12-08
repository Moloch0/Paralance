#pragma once

#include "paralance/run_policy/observation.hpp"

#include <indicators/indeterminate_progress_bar.hpp>
#include <indicators/progress_bar.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace paralance::run_policy {

// Thread-safe, stderr-only progress adapter. indicators owns terminal drawing;
// this class owns refresh throttling, non-TTY behavior, and concurrent state.
// A zero total denotes work whose final size is not known in advance.
class ProgressBar {
public:
    ProgressBar(
        std::string label,
        std::uint64_t total,
        bool enabled,
        std::string unit = "item",
        std::chrono::milliseconds refresh_interval =
            std::chrono::milliseconds{125})
        : enabled_(enabled),
          interactive_(enabled && stderr_is_terminal()),
          refresh_interval_(refresh_interval),
          started_(Clock::now()) {
        phase(std::move(label), total, std::move(unit));
        if (enabled_ && !interactive_) {
            std::cerr << '[' << label_ << "] started";
            if (total_ != 0) {
                std::cerr << "; total=" << total_ << ' ' << unit_
                          << (total_ == 1 ? "" : "s");
            }
            std::cerr << '\n';
        }
    }

    ProgressBar(const ProgressBar&) = delete;
    ProgressBar& operator=(const ProgressBar&) = delete;

    ~ProgressBar() noexcept {
        try {
            finish();
        } catch (...) {
        }
    }

    // Replaces the currently rendered internal phase without creating a new
    // output stream or a second progress UI. This is intended for nested
    // algorithms whose total work changes between phases.
    void phase(
        std::string label,
        std::uint64_t total,
        std::string unit = "item") {
        if (!enabled_) return;
        std::lock_guard lock(mutex_);
        label_ = std::move(label);
        unit_ = std::move(unit);
        total_ = total;
        completed_ = 0;
        postfix_.clear();
        finished_ = false;
        last_render_ = Clock::time_point{};
        if (interactive_) {
            rebuild_indicator_locked();
            render_locked(true);
        }
    }

    void update(std::uint64_t completed) {
        if (!enabled_) return;
        std::lock_guard lock(mutex_);
        completed_ = total_ == 0
            ? completed
            : std::min(completed, total_);
        render_locked(total_ != 0 && completed_ == total_);
    }

    void increment(std::uint64_t delta = 1) {
        if (!enabled_) return;
        std::lock_guard lock(mutex_);
        if (total_ == 0) {
            completed_ += delta;
        } else {
            completed_ = std::min(
                total_, delta > total_ - completed_
                    ? total_ : completed_ + delta);
        }
        render_locked(total_ != 0 && completed_ == total_);
    }

    void set_postfix(std::string_view value) {
        if (!enabled_) return;
        std::lock_guard lock(mutex_);
        postfix_.assign(value);
        render_locked(false);
    }

    void finish() {
        if (!enabled_) return;
        std::lock_guard lock(mutex_);
        if (finished_) return;
        if (interactive_) {
            if (total_ != 0) {
                completed_ = total_;
                known_->set_option(indicators::option::PostfixText{
                    formatted_postfix_locked()});
                known_->set_progress(checked_size(total_));
            } else {
                unknown_->set_option(indicators::option::PostfixText{
                    formatted_postfix_locked()});
                unknown_->mark_as_completed();
            }
        } else {
            std::cerr << '[' << label_ << "] done in "
                      << format_duration(seconds_since(started_)) << '\n';
        }
        finished_ = true;
    }

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

private:
    using Clock = std::chrono::steady_clock;

    static bool stderr_is_terminal() noexcept {
#if defined(__unix__) || defined(__APPLE__)
        return ::isatty(STDERR_FILENO) != 0;
#else
        return false;
#endif
    }

    static std::size_t checked_size(std::uint64_t value) noexcept {
        return static_cast<std::size_t>(std::min<std::uint64_t>(
            value, std::numeric_limits<std::size_t>::max()));
    }

    static double seconds_since(Clock::time_point begin) {
        return std::chrono::duration<double>(Clock::now() - begin).count();
    }

    static std::string format_duration(double seconds) {
        const auto whole = static_cast<std::uint64_t>(
            std::max(0.0, std::floor(seconds)));
        std::ostringstream output;
        if (whole >= 3600) {
            output << whole / 3600 << ':';
        }
        output << (whole / 60) % 60 << ':';
        if (whole % 60 < 10) output << '0';
        output << whole % 60;
        return output.str();
    }

    std::string formatted_postfix_locked() const {
        std::ostringstream output;
        if (total_ == 0) {
            output << completed_ << ' ' << unit_;
        } else {
            output << completed_ << '/' << total_ << ' ' << unit_;
        }
        if (!postfix_.empty()) output << " | " << postfix_;
        return output.str();
    }

    void rebuild_indicator_locked() {
        known_.reset();
        unknown_.reset();
        if (total_ != 0) {
            known_ = std::make_unique<indicators::ProgressBar>(
                indicators::option::BarWidth{24},
                indicators::option::PrefixText{label_ + " "},
                indicators::option::MaxProgress{checked_size(total_)},
                indicators::option::ShowPercentage{true},
                indicators::option::ShowElapsedTime{true},
                indicators::option::ShowRemainingTime{true},
                indicators::option::Stream{std::cerr});
        } else {
            unknown_ =
                std::make_unique<indicators::IndeterminateProgressBar>(
                    indicators::option::BarWidth{24},
                    indicators::option::PrefixText{label_ + " "},
                    indicators::option::Stream{std::cerr});
        }
    }

    void render_locked(bool force) {
        if (!interactive_ || finished_) return;
        const auto now = Clock::now();
        if (!force && last_render_ != Clock::time_point{} &&
            now - last_render_ < refresh_interval_) {
            return;
        }
        last_render_ = now;
        const auto text = formatted_postfix_locked();
        if (known_) {
            known_->set_option(indicators::option::PostfixText{text});
            known_->set_progress(checked_size(completed_));
        } else if (unknown_) {
            unknown_->set_option(indicators::option::PostfixText{text});
            unknown_->tick();
        }
    }

    bool enabled_{};
    bool interactive_{};
    bool finished_{};
    std::chrono::milliseconds refresh_interval_{};
    Clock::time_point started_{};
    Clock::time_point last_render_{};
    std::mutex mutex_;
    std::string label_;
    std::string unit_;
    std::string postfix_;
    std::uint64_t total_{};
    std::uint64_t completed_{};
    std::unique_ptr<indicators::ProgressBar> known_;
    std::unique_ptr<indicators::IndeterminateProgressBar> unknown_;
};

// Observer adapter for managed concurrency primitives. Worker callbacks only
// update counters; ProgressBar throttles terminal rendering.
class ProgressObservation {
public:
    static constexpr bool enabled = true;

    ProgressObservation(
        std::uint32_t storage_slots,
        std::uint32_t effective_capacity,
        ProgressBar& progress)
        : metrics_(storage_slots, effective_capacity), progress_(progress) {}

    void batch_start() noexcept { metrics_.batch_start(); }
    [[nodiscard]] RunReport batch_finish() const noexcept {
        return metrics_.batch_finish();
    }
    void execute_start() noexcept { metrics_.execute_start(); }
    void execute_finish() noexcept { metrics_.execute_finish(); }
    void task_start(std::size_t worker) noexcept {
        metrics_.task_start(worker);
    }
    void task_finish(std::size_t worker, TaskOutcome outcome) noexcept {
        metrics_.task_finish(worker, outcome);
        if (outcome == TaskOutcome::completed) {
            try {
                progress_.increment();
            } catch (...) {
                // Progress reporting must never terminate worker execution.
            }
        }
    }
private:
    Metrics metrics_;
    ProgressBar& progress_;
};

}  // namespace paralance::run_policy
