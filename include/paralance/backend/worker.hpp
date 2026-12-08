#pragma once

#include "paralance/locality.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>

namespace paralance::backend {

struct Worker {
    std::size_t slot{};
    std::size_t capacity{1};
    locality::Domain domain{};
};

// Structural contract used by task-set composition. OpenMP itself owns a
// parallel region and therefore does not satisfy this contract; OpenMPRegion
// does, because it exposes collective worker dispatch inside that region.
template <typename T>
concept WorkerBackend = requires(T& workers) {
    { workers.worker_count() } -> std::convertible_to<std::uint32_t>;
    { workers.effective_worker_count() } ->
        std::convertible_to<std::uint32_t>;
    { workers.worker_domain(std::size_t{}) } ->
        std::convertible_to<locality::Domain>;
    workers.dispatch([](Worker) {});
};

}  // namespace paralance::backend
