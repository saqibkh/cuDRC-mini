#pragma once

#include "gpu_drc/types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace gpu_drc {

struct Layout;

struct GpuCheckResult {
    std::vector<Violation> violations;
    std::string device_name;
    double host_validation_milliseconds = 0.0;
    double upload_milliseconds = 0.0;
    double index_milliseconds = 0.0;
    double compute_milliseconds = 0.0;
    double download_milliseconds = 0.0;
    double pipeline_milliseconds = 0.0;
    std::size_t index_workspace_bytes = 0;
    std::size_t workspace_bytes = 0;
    int repetitions = 0;
};

struct GpuPipelineComparison {
    GpuCheckResult two_pass;
    GpuCheckResult warp_append;
    std::optional<GpuCheckResult> naive_all_pairs;
    std::uint64_t candidate_pair_capacity = 0;
    std::int32_t cell_size = 0;
    std::int32_t columns = 0;
    std::int32_t rows = 0;
};

GpuCheckResult checkGpu(const SpatialGrid& grid,
                        std::int32_t spacing,
                        int repetitions);

// Uploads raw rectangles and constructs the spatial index on the GPU before
// running the exact-size two-pass checker.
GpuCheckResult checkGpu(const Layout& layout,
                        std::int32_t spacing,
                        int repetitions);

// Uploads an existing host grid once, then benchmarks both optimized
// compaction pipelines. This overload is retained for callers that already
// own a grid.
GpuPipelineComparison compareGpuPipelines(const SpatialGrid& grid,
                                          std::int32_t spacing,
                                          int repetitions,
                                          bool include_naive = false);

// Uploads raw rectangles, constructs the spatial index on the GPU, then
// benchmarks both optimized pipelines over that device-built index. The
// optional naive baseline ignores the index and checks every unordered pair.
GpuPipelineComparison compareGpuPipelines(const Layout& layout,
                                          std::int32_t spacing,
                                          int repetitions,
                                          bool include_naive = false);

}  // namespace gpu_drc
