#pragma once


#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace paralance::task_set {

template <std::size_t GroupCount>
class GroupedCostModel {
public:
    static constexpr std::size_t group_count = GroupCount;

    [[nodiscard]] std::uint64_t estimate(
        std::size_t group,
        std::uint64_t exposure,
        std::uint64_t initial_cost) const noexcept {
        const auto safe_exposure = std::max<std::uint64_t>(1, exposure);
        if (group < GroupCount && fitted_exposure_[group] != 0) {
            const auto fitted = static_cast<long double>(safe_exposure) *
                fitted_wall_ns_[group] / fitted_exposure_[group];
            return static_cast<std::uint64_t>(std::clamp<long double>(
                fitted, 1, std::numeric_limits<std::uint64_t>::max()));
        }
        return std::max<std::uint64_t>(1, initial_cost);
    }

    void observe(
        std::size_t group,
        std::uint64_t exposure,
        std::uint64_t wall_ns) noexcept {
        if (group >= GroupCount) return;
        fitted_exposure_[group] += std::max<std::uint64_t>(1, exposure);
        fitted_wall_ns_[group] += std::max<std::uint64_t>(1, wall_ns);
        ++observations_[group];
    }

    [[nodiscard]] bool fitted(std::size_t group) const noexcept {
        return group < GroupCount && fitted_exposure_[group] != 0;
    }

    [[nodiscard]] std::uint64_t observations(
        std::size_t group) const noexcept {
        return group < GroupCount ? observations_[group] : 0;
    }

    [[nodiscard]] long double rate_ns_per_exposure(
        std::size_t group) const noexcept {
        if (!fitted(group)) return 0.0L;
        return fitted_wall_ns_[group] / fitted_exposure_[group];
    }

    void reset() noexcept {
        fitted_exposure_.fill(0.0L);
        fitted_wall_ns_.fill(0.0L);
        observations_.fill(0);
    }

private:
    std::array<long double, GroupCount> fitted_exposure_{};
    std::array<long double, GroupCount> fitted_wall_ns_{};
    std::array<std::uint64_t, GroupCount> observations_{};
};

template <std::size_t GroupCount>
class EwmaGroupedCostModel {
public:
    explicit EwmaGroupedCostModel(long double alpha = 0.2L)
        : alpha_(alpha) {
        if (!(alpha > 0.0L && alpha <= 1.0L)) {
            throw std::invalid_argument("EWMA alpha must be in (0, 1]");
        }
    }

    [[nodiscard]] std::uint64_t estimate(
        std::size_t group,
        std::uint64_t exposure,
        std::uint64_t initial_cost) const noexcept {
        if (group >= GroupCount || observations_[group] == 0) {
            return std::max<std::uint64_t>(1, initial_cost);
        }
        const auto fitted = rates_[group] *
            std::max<std::uint64_t>(1, exposure);
        return static_cast<std::uint64_t>(std::clamp<long double>(
            fitted, 1.0L,
            static_cast<long double>(
                std::numeric_limits<std::uint64_t>::max())));
    }

    void observe(
        std::size_t group,
        std::uint64_t exposure,
        std::uint64_t wall_ns) noexcept {
        if (group >= GroupCount) return;
        const auto rate = static_cast<long double>(
            std::max<std::uint64_t>(1, wall_ns)) /
            std::max<std::uint64_t>(1, exposure);
        if (observations_[group] == 0) {
            rates_[group] = rate;
        } else {
            rates_[group] = alpha_ * rate + (1.0L - alpha_) * rates_[group];
        }
        ++observations_[group];
    }

    [[nodiscard]] bool fitted(std::size_t group) const noexcept {
        return group < GroupCount && observations_[group] != 0;
    }

    [[nodiscard]] std::uint64_t observations(
        std::size_t group) const noexcept {
        return group < GroupCount ? observations_[group] : 0;
    }

    void reset() noexcept {
        rates_.fill(0.0L);
        observations_.fill(0);
    }

private:
    long double alpha_{};
    std::array<long double, GroupCount> rates_{};
    std::array<std::uint64_t, GroupCount> observations_{};
};

// Small online ridge-regression model.  Include a constant 1 feature when an
// intercept is desired.  It is intentionally unsynchronized: fit it at batch
// boundaries, then read estimates during scheduling.
template <std::size_t FeatureCount>
class LinearCostModel {
public:
    using Features = std::array<long double, FeatureCount>;

    explicit LinearCostModel(long double ridge = 1e-9L) noexcept
        : ridge_(std::max(0.0L, ridge)) {}

    void observe(const Features& features, std::uint64_t wall_ns) noexcept {
        for (std::size_t row = 0; row < FeatureCount; ++row) {
            rhs_[row] += features[row] * wall_ns;
            for (std::size_t column = 0; column < FeatureCount; ++column) {
                normal_[row][column] += features[row] * features[column];
            }
        }
        ++observations_;
        coefficients_.reset();
    }

    [[nodiscard]] bool fit() noexcept {
        coefficients_.reset();
        if (observations_ < FeatureCount) return false;
        auto matrix = normal_;
        auto rhs = rhs_;
        for (std::size_t index = 0; index < FeatureCount; ++index) {
            matrix[index][index] += ridge_;
        }
        for (std::size_t column = 0; column < FeatureCount; ++column) {
            auto pivot = column;
            for (std::size_t row = column + 1; row < FeatureCount; ++row) {
                if (std::abs(matrix[row][column]) >
                    std::abs(matrix[pivot][column])) pivot = row;
            }
            if (std::abs(matrix[pivot][column]) < 1e-24L) {
                return false;
            }
            if (pivot != column) {
                std::swap(matrix[pivot], matrix[column]);
                std::swap(rhs[pivot], rhs[column]);
            }
            const auto divisor = matrix[column][column];
            for (std::size_t entry = column; entry < FeatureCount; ++entry) {
                matrix[column][entry] /= divisor;
            }
            rhs[column] /= divisor;
            for (std::size_t row = 0; row < FeatureCount; ++row) {
                if (row == column) continue;
                const auto factor = matrix[row][column];
                for (std::size_t entry = column;
                     entry < FeatureCount; ++entry) {
                    matrix[row][entry] -= factor * matrix[column][entry];
                }
                rhs[row] -= factor * rhs[column];
            }
        }
        coefficients_ = rhs;
        return true;
    }

    [[nodiscard]] const std::optional<Features>& coefficients() const noexcept {
        return coefficients_;
    }

    [[nodiscard]] std::uint64_t estimate(
        const Features& features,
        std::uint64_t fallback) const noexcept {
        if (!coefficients_) return std::max<std::uint64_t>(1, fallback);
        long double prediction = 0.0L;
        for (std::size_t index = 0; index < FeatureCount; ++index) {
            prediction += (*coefficients_)[index] * features[index];
        }
        if (!std::isfinite(prediction) || prediction <= 0.0L) {
            return std::max<std::uint64_t>(1, fallback);
        }
        return static_cast<std::uint64_t>(std::clamp<long double>(
            prediction, 1.0L,
            static_cast<long double>(
                std::numeric_limits<std::uint64_t>::max())));
    }

    [[nodiscard]] std::uint64_t observations() const noexcept {
        return observations_;
    }

    void reset() noexcept {
        normal_ = {};
        rhs_ = {};
        coefficients_.reset();
        observations_ = 0;
    }

private:
    long double ridge_{};
    std::array<Features, FeatureCount> normal_{};
    Features rhs_{};
    std::optional<Features> coefficients_;
    std::uint64_t observations_{};
};

class FittedBlockController {
public:
    FittedBlockController(
        std::uint32_t threads,
        std::uint64_t barrier_ns,
        std::uint32_t maximum_block_size = 16384) noexcept
        : barrier_ns_(std::max<std::uint64_t>(1, barrier_ns)),
          minimum_block_size_(std::max<std::uint32_t>(
              128,
              threads > std::numeric_limits<std::uint32_t>::max() / 16
                  ? std::numeric_limits<std::uint32_t>::max()
                  : threads * 16)),
          maximum_block_size_(std::max(
              minimum_block_size_, maximum_block_size)),
          block_size_(std::clamp<std::uint32_t>(
              std::max<std::uint32_t>(1, threads) >
                      std::numeric_limits<std::uint32_t>::max() / 64
                  ? std::numeric_limits<std::uint32_t>::max()
                  : std::max<std::uint32_t>(1, threads) * 64,
              minimum_block_size_, maximum_block_size_)) {}

    [[nodiscard]] std::uint32_t block_size() const noexcept {
        return block_size_;
    }

    void observe(
        std::uint64_t queries,
        std::uint64_t unresolved,
        std::uint64_t exposure,
        std::uint64_t dependent_wall_ns,
        unsigned parallel_barriers) noexcept {
        const auto u = static_cast<long double>(unresolved);
        const auto e = static_cast<long double>(exposure);
        const auto t = static_cast<long double>(dependent_wall_ns);
        uu_ += u * u;
        ue_ += u * e;
        ee_ += e * e;
        ut_ += u * t;
        et_ += e * t;
        const auto observed_miss_rate = queries == 0
            ? 0.0 : static_cast<double>(unresolved) / queries;
        miss_rate_ = 0.75 * miss_rate_ + 0.25 * observed_miss_rate;

        const auto determinant = uu_ * ee_ - ue_ * ue_;
        if (determinant > 0.0L && miss_rate_ > 0.0) {
            const auto fitted_span_cost = static_cast<double>(
                (uu_ * et_ - ue_ * ut_) / determinant);
            if (std::isfinite(fitted_span_cost) && fitted_span_cost > 0.0) {
                const auto fitted_value = std::sqrt(
                    2.0 * static_cast<double>(barrier_ns_) *
                    std::max(1U, parallel_barriers) /
                    (fitted_span_cost * miss_rate_));
                const auto fitted = static_cast<std::uint32_t>(std::clamp(
                    fitted_value,
                    static_cast<double>(minimum_block_size_),
                    static_cast<double>(maximum_block_size_)));
                const auto lower = std::max<std::uint32_t>(
                    minimum_block_size_, block_size_ / 2);
                const auto upper = std::min<std::uint32_t>(
                    maximum_block_size_,
                    block_size_ > maximum_block_size_ / 2
                        ? maximum_block_size_
                        : block_size_ * 2);
                block_size_ = std::clamp(fitted, lower, upper);
            }
        }
        block_size_ = std::clamp(
            block_size_, minimum_block_size_, maximum_block_size_);
    }

private:
    std::uint64_t barrier_ns_{};
    std::uint32_t minimum_block_size_{};
    std::uint32_t maximum_block_size_{};
    std::uint32_t block_size_{};
    long double uu_{};
    long double ue_{};
    long double ee_{};
    long double ut_{};
    long double et_{};
    double miss_rate_{0.5};
};

// Learns nanoseconds per caller-defined exposure unit and recommends the
// exposure budget for one dynamic chunk.  The recommendation changes by at
// most 2x per observation to avoid oscillation.
class AdaptiveChunkController {
public:
    AdaptiveChunkController(
        std::uint64_t target_chunk_ns = 250000,
        std::uint64_t minimum_exposure = 1,
        std::uint64_t maximum_exposure = 1U << 20,
        long double alpha = 0.2L)
        : target_chunk_ns_(std::max<std::uint64_t>(1, target_chunk_ns)),
          minimum_exposure_(std::max<std::uint64_t>(1, minimum_exposure)),
          maximum_exposure_(std::max(minimum_exposure_, maximum_exposure)),
          exposure_budget_(minimum_exposure_),
          alpha_(alpha) {
        if (!(alpha > 0.0L && alpha <= 1.0L)) {
            throw std::invalid_argument("adaptive alpha must be in (0, 1]");
        }
    }

    [[nodiscard]] std::uint64_t exposure_budget() const noexcept {
        return exposure_budget_;
    }

    void observe(
        std::uint64_t exposure,
        std::uint64_t worker_busy_ns) noexcept {
        if (exposure == 0 || worker_busy_ns == 0) return;
        const auto rate = static_cast<long double>(worker_busy_ns) / exposure;
        if (observations_ == 0) {
            ns_per_exposure_ = rate;
        } else {
            ns_per_exposure_ = alpha_ * rate +
                (1.0L - alpha_) * ns_per_exposure_;
        }
        ++observations_;
        const auto fitted = static_cast<std::uint64_t>(std::clamp<long double>(
            target_chunk_ns_ / ns_per_exposure_,
            static_cast<long double>(minimum_exposure_),
            static_cast<long double>(maximum_exposure_)));
        const auto lower = std::max(minimum_exposure_, exposure_budget_ / 2);
        const auto upper = std::min(
            maximum_exposure_,
            exposure_budget_ > maximum_exposure_ / 2
                ? maximum_exposure_
                : exposure_budget_ * 2);
        exposure_budget_ = std::clamp(fitted, lower, upper);
    }

    [[nodiscard]] std::uint64_t observations() const noexcept {
        return observations_;
    }

private:
    std::uint64_t target_chunk_ns_{};
    std::uint64_t minimum_exposure_{};
    std::uint64_t maximum_exposure_{};
    std::uint64_t exposure_budget_{};
    long double alpha_{};
    long double ns_per_exposure_{};
    std::uint64_t observations_{};
};

}  // namespace paralance::task_set
