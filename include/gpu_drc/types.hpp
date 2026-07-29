#pragma once

#include "gpu_drc/cuda_compat.hpp"

#include <cstdint>
#include <vector>

namespace gpu_drc {

// CUDA can fetch the complete coordinate tuple with one aligned 128-bit load.
// The alignment does not change the 16-byte storage size.
struct alignas(16) Rectangle {
    std::int32_t x_min;
    std::int32_t y_min;
    std::int32_t x_max;
    std::int32_t y_max;
};

// Cell coordinates are retained while the grid is built so candidate
// traversal never has to recover them with integer division.
struct alignas(8) CellCoordinate {
    std::int32_t x;
    std::int32_t y;
};

struct Violation {
    std::uint32_t first;
    std::uint32_t second;

    friend bool operator==(const Violation& lhs, const Violation& rhs) {
        return lhs.first == rhs.first && lhs.second == rhs.second;
    }

    friend bool operator<(const Violation& lhs, const Violation& rhs) {
        return lhs.first < rhs.first ||
               (lhs.first == rhs.first && lhs.second < rhs.second);
    }
};

GPU_DRC_HOST_DEVICE inline Violation canonicalViolation(
    std::uint32_t first,
    std::uint32_t second) {
    return first < second ? Violation{first, second}
                          : Violation{second, first};
}

// Prepared representation returned by buildSpatialGrid(). Its public storage
// supports direct inspection and transfer, but checker calls require these
// fields to remain unmodified so the offset, ordering, and cell invariants hold.
struct SpatialGrid {
    std::int32_t cell_size = 0;
    std::int32_t indexed_spacing = 0;
    std::int32_t columns = 0;
    std::int32_t rows = 0;
    std::int32_t maximum_width = 0;
    std::int32_t maximum_height = 0;
    std::vector<std::uint32_t> cell_offsets;
    std::vector<Rectangle> rectangles;
    std::vector<CellCoordinate> rectangle_cells;
    std::vector<std::uint32_t> original_ids;
};

GPU_DRC_HOST_DEVICE inline std::int64_t axisGap(std::int32_t first_min,
                                                std::int32_t first_max,
                                                std::int32_t second_min,
                                                std::int32_t second_max) {
    if (first_max < second_min) {
        return static_cast<std::int64_t>(second_min) - first_max;
    }
    if (second_max < first_min) {
        return static_cast<std::int64_t>(first_min) - second_max;
    }
    return 0;
}

// Euclidean edge-to-edge spacing for two closed axis-aligned rectangles.
// Overlapping or touching rectangles have distance zero.
GPU_DRC_HOST_DEVICE inline bool violatesMinimumSpacing(const Rectangle& first,
                                                       const Rectangle& second,
                                                       std::int32_t spacing) {
    const std::int64_t x_gap =
        axisGap(first.x_min, first.x_max, second.x_min, second.x_max);
    const std::int64_t y_gap =
        axisGap(first.y_min, first.y_max, second.y_min, second.y_max);
    const std::int64_t spacing_64 = spacing;

    // Besides avoiding unnecessary multiplication, these guards keep the
    // squares in range even when this public predicate receives coordinates
    // outside buildSpatialGrid's validated, nonnegative layout domain.
    if (spacing_64 <= 0 || x_gap >= spacing_64 || y_gap >= spacing_64) {
        return false;
    }
    return x_gap * x_gap + y_gap * y_gap < spacing_64 * spacing_64;
}

}  // namespace gpu_drc
