#pragma once

#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace paralance::detail {

template <typename Function>
class ScopeExit {
public:
    explicit ScopeExit(Function function) noexcept(
        std::is_nothrow_move_constructible_v<Function>)
        : function_(std::move(function)) {}

    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;

    ScopeExit(ScopeExit&& other) noexcept(
        std::is_nothrow_move_constructible_v<Function>)
        : function_(std::move(other.function_)), active_(other.active_) {
        other.active_ = false;
    }

    ScopeExit& operator=(ScopeExit&&) = delete;

    ~ScopeExit() noexcept {
        if (active_) function_();
    }

    void release() noexcept { active_ = false; }

private:
    Function function_;
    bool active_{true};
};

template <typename Function>
ScopeExit(Function) -> ScopeExit<Function>;

[[nodiscard]] inline constexpr std::size_t chunk_count(
    std::size_t count, std::size_t grain) noexcept {
    return count == 0 ? 0 : 1 + (count - 1) / grain;
}

[[nodiscard]] inline bool claim_next(
    std::atomic<std::size_t>& cursor,
    std::size_t limit,
    std::size_t& claimed) noexcept {
    auto candidate = cursor.load(std::memory_order_relaxed);
    while (candidate < limit) {
        if (cursor.compare_exchange_weak(
                candidate, candidate + 1,
                std::memory_order_relaxed,
                std::memory_order_relaxed)) {
            claimed = candidate;
            return true;
        }
    }
    return false;
}

inline void checked_add_u64(
    std::uint64_t& target,
    std::uint64_t value,
    const char* field) {
    if (value > std::numeric_limits<std::uint64_t>::max() - target) {
        throw std::overflow_error(
            std::string(field) + " exceeds uint64_t");
    }
    target += value;
}

template <typename Integer>
[[nodiscard]] std::uint64_t checked_nonnegative_u64(
    Integer value, const char* field) {
    using Value = std::remove_cvref_t<Integer>;
    static_assert(
        std::integral<Value>,
        "cost, priority, resource units, and conflict keys must be integers");
    if constexpr (std::signed_integral<Value>) {
        if (value < 0) {
            throw std::invalid_argument(
                std::string(field) + " must be non-negative");
        }
    }
    if constexpr (std::same_as<Value, bool>) {
        return value ? 1 : 0;
    } else {
        using Unsigned = std::make_unsigned_t<Value>;
        const auto converted = static_cast<Unsigned>(value);
        if constexpr (sizeof(Unsigned) > sizeof(std::uint64_t)) {
            if (converted > static_cast<Unsigned>(
                    std::numeric_limits<std::uint64_t>::max())) {
                throw std::overflow_error(
                    std::string(field) + " exceeds uint64_t");
            }
        }
        return static_cast<std::uint64_t>(converted);
    }
}

}  // namespace paralance::detail
