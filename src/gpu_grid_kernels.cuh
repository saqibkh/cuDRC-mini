#pragma once

#include "gpu_drc/types.hpp"

#include "cuda_utils.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace gpu_drc::cuda_detail::grid_kernels {

void enqueueMaximumExtentReduction(const Rectangle* rectangles,
                                   std::uint32_t rectangle_count,
                                   std::int32_t* maximum_extent,
                                   cudaStream_t stream);

void enqueueCellKeyComputation(const Rectangle* rectangles,
                               std::uint32_t rectangle_count,
                               std::int32_t cell_size,
                               std::int32_t columns,
                               std::int32_t rows,
                               std::uint32_t* cell_ids,
                               std::uint32_t* original_ids,
                               cudaStream_t stream);

void enqueueCellEndMarking(const std::uint32_t* sorted_cell_ids,
                           std::uint32_t rectangle_count,
                           std::uint32_t* cell_offsets,
                           cudaStream_t stream);

void enqueueOrderedRectangleGather(
    const Rectangle* source_rectangles,
    const std::uint32_t* ordered_original_ids,
    std::uint32_t rectangle_count,
    Rectangle* ordered_rectangles,
    cudaStream_t stream);

void enqueueCellPopulationAndCandidateCount(
    const std::uint32_t* cell_offsets,
    std::int32_t columns,
    std::int32_t rows,
    std::uint32_t cell_count,
    CellCoordinate* ordered_cells,
    DeviceCounter64* candidate_counts,
    cudaStream_t stream);

}  // namespace gpu_drc::cuda_detail::grid_kernels
