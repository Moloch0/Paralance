#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace paralance::locality {

using Domain = std::uint32_t;
using DomainMask = std::uint64_t;

inline constexpr Domain any_domain = std::numeric_limits<Domain>::max();
inline constexpr DomainMask all_domains =
    std::numeric_limits<DomainMask>::max();

enum class Class : std::uint8_t {
    preferred,
    unplaced,
    remote,
    ineligible,
};

// Placement is task metadata. It declares where a task may run and, when a
// preferred domain exists, where its data is expected to be closest. It does
// not select a worker and does not grant a task set permission to use remote
// fallback.
struct Placement {
    Domain preferred_domain{any_domain};
    DomainMask allowed_domains{all_domains};

    friend constexpr bool operator==(
        const Placement&, const Placement&) = default;

    [[nodiscard]] constexpr bool has_preference() const noexcept {
        return preferred_domain != any_domain;
    }

    [[nodiscard]] constexpr bool allows(Domain domain) const noexcept {
        return domain < 64 &&
            (allowed_domains & (DomainMask{1} << domain)) != 0;
    }

    [[nodiscard]] constexpr bool valid() const noexcept {
        return allowed_domains != 0 &&
            (!has_preference() ||
             (preferred_domain < 64 && allows(preferred_domain)));
    }

    [[nodiscard]] constexpr Class classify(Domain domain) const noexcept {
        if (!allows(domain)) return Class::ineligible;
        if (!has_preference()) return Class::unplaced;
        return preferred_domain == domain
            ? Class::preferred
            : Class::remote;
    }

    [[nodiscard]] static constexpr Placement any() noexcept { return {}; }

    [[nodiscard]] static Placement allowed(DomainMask domains) {
        Placement placement;
        placement.allowed_domains = domains;
        if (!placement.valid()) {
            throw std::invalid_argument(
                "locality placement needs at least one allowed domain");
        }
        return placement;
    }

    [[nodiscard]] static Placement prefer(
        Domain domain,
        bool allow_other_domains = false) {
        if (domain >= 64) {
            throw std::out_of_range("locality domain is out of range");
        }
        Placement placement;
        placement.preferred_domain = domain;
        placement.allowed_domains = allow_other_domains
            ? all_domains
            : (DomainMask{1} << domain);
        return placement;
    }
};

}  // namespace paralance::locality
