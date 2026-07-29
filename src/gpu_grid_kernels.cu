#include "gpu_grid_kernels.cuh"

#include "cuda_utils.cuh"

#include <cstdint>

namespace gpu_drc::cuda_detail::grid_kernels {
namespace {

__global__ void reduceMaximumExtent(const Rectangle* rectangles,
                                    std::uint32_t rectangle_count,
                                    std::int32_t* maximum_extent) {
    __shared__ std::int32_t block_extents[kThreadsPerBlock];
    const std::uint64_t work_index = globalThreadIndex();
    std::int32_t extent = 0;
    if (work_index < rectangle_count) {
        const Rectangle rectangle =
            rectangles[static_cast<std::uint32_t>(work_index)];
        const std::int32_t width = rectangle.x_max - rectangle.x_min;
        const std::int32_t height = rectangle.y_max - rectangle.y_min;
        extent = width > height ? width : height;
    }
    block_extents[threadIdx.x] = extent;
    __syncthreads();

    for (std::uint32_t stride = kThreadsPerBlock / 2; stride > 0;
         stride >>= 1) {
        if (threadIdx.x < stride) {
            const std::int32_t other = block_extents[threadIdx.x + stride];
            if (other > block_extents[threadIdx.x]) {
                block_extents[threadIdx.x] = other;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicMax(maximum_extent, block_extents[0]);
    }
}

__device__ CellCoordinate cellForRectangle(const Rectangle& rectangle,
                                           std::int32_t cell_size,
                                           std::int32_t columns,
                                           std::int32_t rows) {
    const std::int32_t center_x =
        rectangle.x_min + (rectangle.x_max - rectangle.x_min) / 2;
    const std::int32_t center_y =
        rectangle.y_min + (rectangle.y_max - rectangle.y_min) / 2;
    std::int32_t cell_x = center_x / cell_size;
    std::int32_t cell_y = center_y / cell_size;
    if (cell_x >= columns) {
        cell_x = columns - 1;
    }
    if (cell_y >= rows) {
        cell_y = rows - 1;
    }
    return CellCoordinate{cell_x, cell_y};
}

__global__ void computeCellKeys(
    const Rectangle* rectangles,
    std::uint32_t rectangle_count,
    std::int32_t cell_size,
    std::int32_t columns,
    std::int32_t rows,
    std::uint32_t* source_cell_ids,
    std::uint32_t* source_original_ids) {
    const std::uint64_t work_index = globalThreadIndex();
    if (work_index >= rectangle_count) {
        return;
    }

    const std::uint32_t rectangle_index =
        static_cast<std::uint32_t>(work_index);
    const CellCoordinate cell = cellForRectangle(
        rectangles[rectangle_index], cell_size, columns, rows);
    const std::uint64_t linear_cell =
        static_cast<std::uint64_t>(cell.y) * columns + cell.x;
    source_cell_ids[rectangle_index] =
        static_cast<std::uint32_t>(linear_cell);
    source_original_ids[rectangle_index] = rectangle_index;
}

__global__ void markCellEnds(const std::uint32_t* sorted_cell_ids,
                             std::uint32_t rectangle_count,
                             std::uint32_t* cell_offsets) {
    const std::uint64_t work_index = globalThreadIndex();
    if (work_index >= rectangle_count) {
        return;
    }

    const std::uint32_t ordered_index =
        static_cast<std::uint32_t>(work_index);
    const std::uint32_t cell = sorted_cell_ids[ordered_index];
    if (ordered_index + 1 == rectangle_count ||
        cell != sorted_cell_ids[ordered_index + 1]) {
        cell_offsets[cell + 1] = ordered_index + 1;
    }
}

__global__ void gatherOrderedRectangles(
    const Rectangle* source_rectangles,
    const std::uint32_t* ordered_original_ids,
    std::uint32_t rectangle_count,
    Rectangle* ordered_rectangles) {
    const std::uint64_t work_index = globalThreadIndex();
    if (work_index >= rectangle_count) {
        return;
    }

    const std::uint32_t ordered_index =
        static_cast<std::uint32_t>(work_index);
    const std::uint32_t original_id = ordered_original_ids[ordered_index];
    ordered_rectangles[ordered_index] = source_rectangles[original_id];
}

__device__ DeviceCounter64 cellOccupancy(
    const std::uint32_t* cell_offsets,
    std::uint64_t cell) {
    return static_cast<DeviceCounter64>(cell_offsets[cell + 1] -
                                        cell_offsets[cell]);
}

__global__ void populateCellsAndCountCandidates(
    const std::uint32_t* cell_offsets,
    std::int32_t columns,
    std::int32_t rows,
    std::uint64_t cell_count,
    CellCoordinate* ordered_cells,
    DeviceCounter64* candidate_counts) {
    const std::uint64_t cell = globalThreadIndex();
    if (cell >= cell_count) {
        return;
    }

    const std::int32_t x = static_cast<std::int32_t>(cell % columns);
    const std::int32_t y = static_cast<std::int32_t>(cell / columns);
    const CellCoordinate coordinate{x, y};
    for (std::uint32_t offset = cell_offsets[cell];
         offset < cell_offsets[cell + 1]; ++offset) {
        ordered_cells[offset] = coordinate;
    }

    const DeviceCounter64 current = cellOccupancy(cell_offsets, cell);
    DeviceCounter64 candidates =
        current > 1 ? current * (current - 1) / 2 : 0;

    if (x + 1 < columns) {
        candidates += current * cellOccupancy(cell_offsets, cell + 1);
    }
    if (y + 1 < rows) {
        const std::uint64_t next_row = cell + columns;
        if (x > 0) {
            candidates +=
                current * cellOccupancy(cell_offsets, next_row - 1);
        }
        candidates += current * cellOccupancy(cell_offsets, next_row);
        if (x + 1 < columns) {
            candidates +=
                current * cellOccupancy(cell_offsets, next_row + 1);
        }
    }
    candidate_counts[cell] = candidates;
}

}  // namespace

void enqueueMaximumExtentReduction(const Rectangle* rectangles,
                                   std::uint32_t rectangle_count,
                                   std::int32_t* maximum_extent,
                                   cudaStream_t stream) {
    reduceMaximumExtent<<<blocksFor(rectangle_count), kThreadsPerBlock, 0,
                          stream>>>(rectangles, rectangle_count, maximum_extent);
    GPU_DRC_CUDA_CHECK_KERNEL("reduceMaximumExtent launch");
}

void enqueueCellKeyComputation(const Rectangle* rectangles,
                               std::uint32_t rectangle_count,
                               std::int32_t cell_size,
                               std::int32_t columns,
                               std::int32_t rows,
                               std::uint32_t* cell_ids,
                               std::uint32_t* original_ids,
                               cudaStream_t stream) {
    computeCellKeys<<<blocksFor(rectangle_count), kThreadsPerBlock, 0,
                      stream>>>(rectangles, rectangle_count, cell_size, columns,
                               rows, cell_ids, original_ids);
    GPU_DRC_CUDA_CHECK_KERNEL("computeCellKeys launch");
}

void enqueueCellEndMarking(const std::uint32_t* sorted_cell_ids,
                           std::uint32_t rectangle_count,
                           std::uint32_t* cell_offsets,
                           cudaStream_t stream) {
    markCellEnds<<<blocksFor(rectangle_count), kThreadsPerBlock, 0, stream>>>(
        sorted_cell_ids, rectangle_count, cell_offsets);
    GPU_DRC_CUDA_CHECK_KERNEL("markCellEnds launch");
}

void enqueueOrderedRectangleGather(
    const Rectangle* source_rectangles,
    const std::uint32_t* ordered_original_ids,
    std::uint32_t rectangle_count,
    Rectangle* ordered_rectangles,
    cudaStream_t stream) {
    gatherOrderedRectangles<<<blocksFor(rectangle_count), kThreadsPerBlock, 0,
                              stream>>>(source_rectangles,
                                       ordered_original_ids, rectangle_count,
                                       ordered_rectangles);
    GPU_DRC_CUDA_CHECK_KERNEL("gatherOrderedRectangles launch");
}

void enqueueCellPopulationAndCandidateCount(
    const std::uint32_t* cell_offsets,
    std::int32_t columns,
    std::int32_t rows,
    std::uint32_t cell_count,
    CellCoordinate* ordered_cells,
    DeviceCounter64* candidate_counts,
    cudaStream_t stream) {
    populateCellsAndCountCandidates<<<blocksFor(cell_count), kThreadsPerBlock,
                                      0, stream>>>(
        cell_offsets, columns, rows, cell_count, ordered_cells,
        candidate_counts);
    GPU_DRC_CUDA_CHECK_KERNEL(
        "populateCellsAndCountCandidates launch");
}

}  // namespace gpu_drc::cuda_detail::grid_kernels
