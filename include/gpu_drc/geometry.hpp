#pragma once

#include "gpu_drc/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gpu_drc {

struct Layout {
    std::int32_t width = 0;
    std::int32_t height = 0;
    std::vector<Rectangle> rectangles;
};

Layout generateLayout(std::size_t rectangle_count, std::uint32_t seed);

SpatialGrid buildSpatialGrid(const Layout& layout, std::int32_t spacing);

// Counts the unordered pairs represented by the grid's 3x3 neighborhood
// without visiting rectangle geometry.
std::uint64_t countCandidatePairs(const SpatialGrid& grid);

std::vector<Violation> bruteForceCheck(const std::vector<Rectangle>& rectangles,
                                       std::int32_t spacing);

}  // namespace gpu_drc
