#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

namespace paralance::backend {

using LocalityDomain = std::uint32_t;

struct Worker {
    std::size_t slot{};
    std::size_t capacity{1};
    LocalityDomain domain{};
};

// Structural contract used by task-set composition. OpenMP itself owns a
// parallel region and therefore does not satisfy this contract; OpenMPEpoch
// does, because it exposes collective worker dispatch inside that region.
template <typename T>
concept WorkerBackend = requires(T& workers) {
    { workers.worker_count() } -> std::convertible_to<std::uint32_t>;
    { workers.effective_worker_count() } ->
        std::convertible_to<std::uint32_t>;
    { workers.worker_domain(std::size_t{}) } ->
        std::convertible_to<LocalityDomain>;
    workers.dispatch([](Worker) {});
};

}  // namespace paralance::backend
