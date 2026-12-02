#pragma once

#include <cstddef>

namespace paralance::task_set::fixed {

// A fixed index set claimed through a shared atomic chunk cursor. The callback
// is invoked once per index.
struct AtomicChunks {
    std::size_t count{};
    std::size_t grain{1};
    std::size_t minimum_parallel_size{1};
};

// The same claiming strategy, but the callback receives one claimed range at
// a time instead of one callback per index.
struct AtomicChunkRanges {
    std::size_t count{};
    std::size_t grain{1};
    std::size_t minimum_parallel_size{1};
};

}  // namespace paralance::task_set::fixed
