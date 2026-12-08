#pragma once

#include <cstddef>
#include <cstdint>

namespace paralance::task_set::fixed {

enum class PartitionAssignment : std::uint8_t {
    block,
    cyclic,
};

struct StaticPartition {
    std::size_t count{};
    std::size_t partitions{};
    std::size_t minimum_parallel_size{1};
    PartitionAssignment assignment{PartitionAssignment::block};
};

}  // namespace paralance::task_set::fixed
