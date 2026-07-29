#pragma once

#include "gpu_drc/spatial_query.hpp"

#include "cuda_utils.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace gpu_drc::cuda_detail {

void launchCountViolations(const Rectangle* rectangles,
                           std::uint32_t rectangle_count,
                           SpatialGridView grid,
                           std::int32_t spacing,
                           DeviceCounter64* violation_counts,
                           cudaStream_t stream);

void launchStoreTotal(const DeviceCounter64* violation_counts,
                      DeviceCounter64* output_offsets,
                      std::uint32_t rectangle_count,
                      cudaStream_t stream);

void launchWriteViolations(const Rectangle* rectangles,
                           std::uint32_t rectangle_count,
                           SpatialGridView grid,
                           std::int32_t spacing,
                           const DeviceCounter64* output_offsets,
                           const std::uint32_t* original_ids,
                           Violation* violations,
                           cudaStream_t stream);

void launchAppendViolations(const Rectangle* rectangles,
                            std::uint32_t rectangle_count,
                            SpatialGridView grid,
                            std::int32_t spacing,
                            const std::uint32_t* original_ids,
                            std::uint32_t* violation_count,
                            Violation* violations,
                            cudaStream_t stream);

void launchAppendViolations(const Rectangle* rectangles,
                            std::uint32_t rectangle_count,
                            SpatialGridView grid,
                            std::int32_t spacing,
                            const std::uint32_t* original_ids,
                            DeviceCounter64* violation_count,
                            Violation* violations,
                            cudaStream_t stream);

void launchNaiveAllPairs(const Rectangle* rectangles,
                         std::uint32_t rectangle_count,
                         std::int32_t spacing,
                         const std::uint32_t* original_ids,
                         DeviceCounter64* violation_count,
                         Violation* violations,
                         cudaStream_t stream);

}  // namespace gpu_drc::cuda_detail
