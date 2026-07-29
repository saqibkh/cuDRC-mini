#pragma once

#include "gpu_drc/cuda_compat.hpp"
#include "gpu_drc/types.hpp"

#include <cstdint>

#if defined(__CUDACC__)
#include <vector_types.h>
#endif

namespace gpu_drc {

// Non-owning, trivially copyable view usable from both host code and kernels.
struct SpatialGridView {
    std::int32_t columns;
    std::int32_t rows;
    const std::uint32_t* cell_offsets;
    const CellCoordinate* rectangle_cells;
};

inline SpatialGridView makeSpatialGridView(const SpatialGrid& grid) {
    return SpatialGridView{grid.columns,
                           grid.rows,
                           grid.cell_offsets.data(),
                           grid.rectangle_cells.data()};
}

GPU_DRC_HOST_DEVICE inline Rectangle loadRectangle(
    const Rectangle* rectangles,
    std::uint32_t index) {
#if defined(__CUDA_ARCH__)
    // Rectangle and CUDA allocations are both at least 16-byte aligned. Using
    // the built-in vector type makes the intended 128-bit transaction explicit
    // instead of relying on nvcc to combine four scalar member loads.
    const int4 coordinates =
        *reinterpret_cast<const int4*>(rectangles + index);
    return Rectangle{coordinates.x, coordinates.y, coordinates.z,
                     coordinates.w};
#else
    return rectangles[index];
#endif
}

// Visits every ordered candidate pair exactly once. buildSpatialGrid chooses a
// cell size of at least maximum_extent + spacing and assigns by center, so a
// cell two or more positions away on either axis cannot contain a violation.
// The visitor receives the second rectangle ID and the exact-predicate result.
template <typename Visitor>
GPU_DRC_HOST_DEVICE inline void visitCandidates(
    const Rectangle* rectangles,
    SpatialGridView grid,
    std::int32_t spacing,
    std::uint32_t first_index,
    Visitor visitor) {
    const Rectangle first = loadRectangle(rectangles, first_index);
    const CellCoordinate assigned_cell = grid.rectangle_cells[first_index];
    const std::int32_t minimum_cell_x =
        assigned_cell.x > 0 ? assigned_cell.x - 1 : 0;
    const std::int32_t maximum_cell_x =
        assigned_cell.x < grid.columns - 1 ? assigned_cell.x + 1
                                           : grid.columns - 1;
    const std::int32_t minimum_cell_y =
        assigned_cell.y > 0 ? assigned_cell.y - 1 : 0;
    const std::int32_t maximum_cell_y =
        assigned_cell.y < grid.rows - 1 ? assigned_cell.y + 1
                                        : grid.rows - 1;

    for (std::int32_t cell_y = minimum_cell_y; cell_y <= maximum_cell_y;
         ++cell_y) {
        for (std::int32_t cell_x = minimum_cell_x; cell_x <= maximum_cell_x;
             ++cell_x) {
            const std::uint64_t cell =
                static_cast<std::uint64_t>(cell_y) * grid.columns + cell_x;
            for (std::uint32_t offset = grid.cell_offsets[cell];
                 offset < grid.cell_offsets[cell + 1]; ++offset) {
                const std::uint32_t second_index = offset;
                if (second_index > first_index) {
                    visitor(second_index,
                            violatesMinimumSpacing(
                                first,
                                loadRectangle(rectangles, second_index),
                                spacing));
                }
            }
        }
    }
}

}  // namespace gpu_drc
