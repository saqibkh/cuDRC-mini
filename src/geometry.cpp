#include "gpu_drc/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>

namespace gpu_drc {
namespace {

constexpr std::int32_t kMinimumRectangleExtent = 4;
constexpr std::int32_t kMaximumRectangleExtent = 20;
constexpr double kLayoutPitch = 28.0;

CellCoordinate cellForRectangle(const Rectangle& rectangle,
                                const SpatialGrid& grid) {
    const std::int32_t center_x =
        rectangle.x_min + (rectangle.x_max - rectangle.x_min) / 2;
    const std::int32_t center_y =
        rectangle.y_min + (rectangle.y_max - rectangle.y_min) / 2;
    const std::int32_t cell_x =
        std::clamp(center_x / grid.cell_size, 0, grid.columns - 1);
    const std::int32_t cell_y =
        std::clamp(center_y / grid.cell_size, 0, grid.rows - 1);
    return CellCoordinate{cell_x, cell_y};
}

std::uint32_t linearCell(CellCoordinate cell, std::int32_t columns) {
    return static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(cell.y) * columns + cell.x);
}

}  // namespace

Layout generateLayout(std::size_t rectangle_count, std::uint32_t seed) {
    if (rectangle_count == 0 ||
        rectangle_count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(
            "rectangle count must fit in a non-zero 32-bit identifier range");
    }

    const double side =
        std::ceil(std::sqrt(static_cast<double>(rectangle_count)) * kLayoutPitch);
    if (side > std::numeric_limits<std::int32_t>::max()) {
        throw std::overflow_error("generated layout dimensions exceed int32");
    }

    Layout layout{};
    layout.width = std::max<std::int32_t>(
        static_cast<std::int32_t>(side), kMaximumRectangleExtent + 1);
    layout.height = layout.width;
    layout.rectangles.reserve(rectangle_count);

    std::mt19937 random_engine(seed);
    std::uniform_int_distribution<std::int32_t> extent_distribution(
        kMinimumRectangleExtent, kMaximumRectangleExtent);

    for (std::size_t index = 0; index < rectangle_count; ++index) {
        const std::int32_t width = extent_distribution(random_engine);
        const std::int32_t height = extent_distribution(random_engine);
        std::uniform_int_distribution<std::int32_t> x_distribution(
            0, layout.width - width);
        std::uniform_int_distribution<std::int32_t> y_distribution(
            0, layout.height - height);

        const std::int32_t x_min = x_distribution(random_engine);
        const std::int32_t y_min = y_distribution(random_engine);
        layout.rectangles.push_back(
            Rectangle{x_min, y_min, x_min + width, y_min + height});
    }

    return layout;
}

SpatialGrid buildSpatialGrid(const Layout& layout, std::int32_t spacing) {
    if (layout.width <= 0 || layout.height <= 0 || spacing <= 0) {
        throw std::invalid_argument("layout dimensions and spacing must be positive");
    }
    if (layout.rectangles.empty()) {
        throw std::invalid_argument("cannot index an empty layout");
    }
    if (layout.rectangles.size() >
        std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error(
            "spatial grid supports at most 2^32-1 rectangles");
    }

    SpatialGrid grid{};
    grid.indexed_spacing = spacing;
    for (const Rectangle& rectangle : layout.rectangles) {
        if (rectangle.x_min < 0 || rectangle.y_min < 0 ||
            rectangle.x_min >= rectangle.x_max ||
            rectangle.y_min >= rectangle.y_max ||
            rectangle.x_max > layout.width || rectangle.y_max > layout.height) {
            throw std::invalid_argument("rectangle lies outside the layout");
        }
        grid.maximum_width =
            std::max(grid.maximum_width, rectangle.x_max - rectangle.x_min);
        grid.maximum_height =
            std::max(grid.maximum_height, rectangle.y_max - rectangle.y_min);
    }

    const std::int64_t cell_size =
        static_cast<std::int64_t>(
            std::max(grid.maximum_width, grid.maximum_height)) +
        spacing;
    if (cell_size > std::numeric_limits<std::int32_t>::max()) {
        throw std::overflow_error("spatial-grid cell size exceeds int32");
    }
    grid.cell_size = static_cast<std::int32_t>(cell_size);
    grid.columns = static_cast<std::int32_t>(
        (static_cast<std::int64_t>(layout.width) + grid.cell_size - 1) /
        grid.cell_size);
    grid.rows = static_cast<std::int32_t>(
        (static_cast<std::int64_t>(layout.height) + grid.cell_size - 1) /
        grid.cell_size);

    const std::uint64_t cell_count_64 =
        static_cast<std::uint64_t>(grid.columns) * grid.rows;
    if (cell_count_64 >= std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("spatial grid has too many cells");
    }
    const std::size_t cell_count = static_cast<std::size_t>(cell_count_64);
    grid.cell_offsets.assign(cell_count + 1, 0);

    for (const Rectangle& rectangle : layout.rectangles) {
        const CellCoordinate cell = cellForRectangle(rectangle, grid);
        ++grid.cell_offsets[linearCell(cell, grid.columns) + 1];
    }
    for (std::size_t cell = 1; cell < grid.cell_offsets.size(); ++cell) {
        grid.cell_offsets[cell] += grid.cell_offsets[cell - 1];
    }

    grid.original_ids.resize(layout.rectangles.size());
    grid.rectangle_cells.resize(layout.rectangles.size());
    std::vector<std::uint32_t> write_offsets(grid.cell_offsets.begin(),
                                             grid.cell_offsets.end() - 1);
    for (std::size_t rectangle_index = 0;
         rectangle_index < layout.rectangles.size(); ++rectangle_index) {
        const auto rectangle_id =
            static_cast<std::uint32_t>(rectangle_index);
        const CellCoordinate cell =
            cellForRectangle(layout.rectangles[rectangle_id], grid);
        const std::uint32_t ordered_index =
            write_offsets[linearCell(cell, grid.columns)]++;
        grid.original_ids[ordered_index] = rectangle_id;
        grid.rectangle_cells[ordered_index] = cell;
    }

    grid.rectangles.resize(layout.rectangles.size());
    for (std::size_t ordered_index = 0;
         ordered_index < grid.rectangles.size(); ++ordered_index) {
        grid.rectangles[ordered_index] =
            layout.rectangles[grid.original_ids[ordered_index]];
    }

    return grid;
}

std::uint64_t countCandidatePairs(const SpatialGrid& grid) {
    const std::uint64_t expected_offset_count =
        static_cast<std::uint64_t>(grid.columns) * grid.rows + 1;
    if (grid.columns <= 0 || grid.rows <= 0 ||
        grid.cell_offsets.size() != expected_offset_count ||
        grid.cell_offsets.front() != 0 ||
        grid.cell_offsets.back() != grid.rectangles.size()) {
        throw std::invalid_argument(
            "candidate count requires a consistent spatial grid");
    }
    for (std::size_t cell = 0; cell + 1 < grid.cell_offsets.size(); ++cell) {
        if (grid.cell_offsets[cell] > grid.cell_offsets[cell + 1]) {
            throw std::invalid_argument(
                "candidate count requires monotonic cell offsets");
        }
    }

    const auto occupancy = [&](std::int32_t x, std::int32_t y) {
        const std::uint64_t cell =
            static_cast<std::uint64_t>(y) * grid.columns + x;
        return static_cast<std::uint64_t>(grid.cell_offsets[cell + 1] -
                                          grid.cell_offsets[cell]);
    };

    std::uint64_t candidate_pairs = 0;
    for (std::int32_t y = 0; y < grid.rows; ++y) {
        for (std::int32_t x = 0; x < grid.columns; ++x) {
            const std::uint64_t current = occupancy(x, y);
            if (current > 1) {
                candidate_pairs += current * (current - 1) / 2;
            }

            // Own exactly one orientation of every adjacent cell pair.
            if (x + 1 < grid.columns) {
                candidate_pairs += current * occupancy(x + 1, y);
            }
            if (y + 1 < grid.rows) {
                if (x > 0) {
                    candidate_pairs += current * occupancy(x - 1, y + 1);
                }
                candidate_pairs += current * occupancy(x, y + 1);
                if (x + 1 < grid.columns) {
                    candidate_pairs += current * occupancy(x + 1, y + 1);
                }
            }
        }
    }
    return candidate_pairs;
}

std::vector<Violation> bruteForceCheck(
    const std::vector<Rectangle>& rectangles, std::int32_t spacing) {
    if (spacing <= 0) {
        throw std::invalid_argument("spacing must be positive");
    }
    if (rectangles.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error(
            "brute-force checker supports at most 2^32-1 rectangles");
    }

    std::vector<Violation> violations;
    for (std::uint32_t first = 0; first < rectangles.size(); ++first) {
        for (std::uint32_t second = first + 1; second < rectangles.size();
             ++second) {
            if (violatesMinimumSpacing(rectangles[first], rectangles[second],
                                       spacing)) {
                violations.push_back(Violation{first, second});
            }
        }
    }
    return violations;
}

}  // namespace gpu_drc
