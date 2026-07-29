#pragma once

#include "gpu_drc/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gpu_drc {

struct GpuCheckResult {
    std::vector<Violation> violations;
    std::string device_name;
    double staging_milliseconds = 0.0;
    double upload_milliseconds = 0.0;
    double compute_milliseconds = 0.0;
    double download_milliseconds = 0.0;
    double pipeline_milliseconds = 0.0;
    std::size_t workspace_bytes = 0;
    int repetitions = 0;
};

struct GpuPipelineComparison {
    GpuCheckResult two_pass;
    GpuCheckResult warp_append;
    std::uint64_t candidate_pair_capacity = 0;
};

GpuCheckResult checkGpu(const SpatialGrid& grid,
                        std::int32_t spacing,
                        int repetitions);

// Uploads the prepared grid once, then benchmarks both exact-size two-pass
// compaction and one-pass warp-aggregated append on the same CUDA stream.
GpuPipelineComparison compareGpuPipelines(const SpatialGrid& grid,
                                          std::int32_t spacing,
                                          int repetitions);

}  // namespace gpu_drc
