#pragma once

#include "paralance/run_policy/cancellation.hpp"
#include "paralance/run_policy/observation.hpp"
#include "paralance/run_policy/reporting.hpp"

#include <cstddef>
#include <type_traits>
#include <utility>

namespace paralance::detail {

template <typename T>
struct is_cancellation_policy : std::false_type {};

template <>
struct is_cancellation_policy<run_policy::Cancellation> : std::true_type {};

template <typename T>
inline constexpr bool is_cancellation_policy_v =
    is_cancellation_policy<std::remove_cvref_t<T>>::value;

template <typename T>
struct is_observation_policy : std::false_type {};

template <typename Observer>
struct is_observation_policy<run_policy::Observation<Observer>>
    : std::true_type {};

template <typename T>
inline constexpr bool is_observation_policy_v =
    is_observation_policy<std::remove_cvref_t<T>>::value;

template <typename T>
struct is_reporting_policy : std::false_type {};

template <typename Report>
struct is_reporting_policy<run_policy::Reporting<Report>>
    : std::true_type {};

template <typename T>
inline constexpr bool is_reporting_policy_v =
    is_reporting_policy<std::remove_cvref_t<T>>::value;

template <typename T>
inline constexpr bool is_run_policy_v =
    is_cancellation_policy_v<T> ||
    is_observation_policy_v<T> ||
    is_reporting_policy_v<T>;

template <typename... Policies>
inline constexpr std::size_t cancellation_policy_count =
    (std::size_t{0} + ... +
     (is_cancellation_policy_v<Policies> ? std::size_t{1} : std::size_t{0}));

template <typename... Policies>
inline constexpr std::size_t observation_policy_count =
    (std::size_t{0} + ... +
     (is_observation_policy_v<Policies> ? std::size_t{1} : std::size_t{0}));

template <typename... Policies>
inline constexpr std::size_t reporting_policy_count =
    (std::size_t{0} + ... +
     (is_reporting_policy_v<Policies> ? std::size_t{1} : std::size_t{0}));

template <typename... Policies>
void validate_run_policies() {
    static_assert(
        (is_run_policy_v<Policies> && ...),
        "run arguments after the callback must be Cancellation, Observation, "
        "or Reporting policies");
    static_assert(
        cancellation_policy_count<Policies...> <= 1,
        "a run accepts at most one cancellation policy");
    static_assert(
        observation_policy_count<Policies...> <= 1,
        "a run accepts at most one observation policy");
    static_assert(
        reporting_policy_count<Policies...> <= 1,
        "a run accepts at most one reporting policy");
}

template <typename... Policies>
[[nodiscard]] run_policy::CancellationToken cancellation_token(
    Policies&&... policies) {
    run_policy::CancellationToken result;
    ([&] {
        if constexpr (is_cancellation_policy_v<Policies>) {
            result = policies.token;
        }
    }(), ...);
    return result;
}

template <typename First, typename... Rest>
decltype(auto) selected_observer(First&& first, Rest&&... rest) {
    if constexpr (is_observation_policy_v<First>) {
        return *first.observer;
    } else {
        return selected_observer(std::forward<Rest>(rest)...);
    }
}

template <typename First, typename... Rest>
decltype(auto) selected_report(First&& first, Rest&&... rest) {
    if constexpr (is_reporting_policy_v<First>) {
        return *first.output;
    } else {
        return selected_report(std::forward<Rest>(rest)...);
    }
}

}  // namespace paralance::detail
