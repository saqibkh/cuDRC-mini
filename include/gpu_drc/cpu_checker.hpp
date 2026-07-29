#pragma once

#include "gpu_drc/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gpu_drc {

struct CpuCheckResult {
    std::vector<Violation> violations;
    double milliseconds = 0.0;
    std::size_t thread_count = 0;
    std::uint64_t candidate_pairs = 0;
};

CpuCheckResult checkCpuParallel(const SpatialGrid& grid,
                                std::int32_t spacing,
                                std::size_t requested_threads);

}  // namespace gpu_drc
