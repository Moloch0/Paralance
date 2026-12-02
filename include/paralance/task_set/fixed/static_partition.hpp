#pragma once

#include <cstddef>

namespace paralance::task_set::fixed {

struct StaticPartition {
    std::size_t count{};
    // Zero means one partition per active backend worker. Partitions are
    // assigned deterministically by worker slot rather than dynamically
    // claimed through a shared cursor.
    std::size_t partitions{};
    std::size_t minimum_parallel_size{1};
};

}  // namespace paralance::task_set::fixed
