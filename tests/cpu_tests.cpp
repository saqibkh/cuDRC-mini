#include "gpu_drc/cpu_checker.hpp"
#include "gpu_drc/geometry.hpp"
#include "gpu_drc/result_validation.hpp"

#include "test_support.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void checkLayout(const gpu_drc::Layout& layout,
                 std::int32_t spacing,
                 const std::string& name) {
    const gpu_drc::SpatialGrid grid =
        gpu_drc::buildSpatialGrid(layout, spacing);
    test_support::require(grid.rectangles.size() == layout.rectangles.size() &&
                              grid.indexed_spacing == spacing &&
                              grid.rectangle_cells.size() ==
                                  layout.rectangles.size() &&
                              grid.original_ids.size() ==
                                  layout.rectangles.size(),
                          name + " prepared-grid sizes differ");
    std::vector<bool> seen(layout.rectangles.size(), false);
    for (std::size_t ordered_index = 0;
         ordered_index < grid.rectangles.size(); ++ordered_index) {
        const std::uint32_t original_id = grid.original_ids[ordered_index];
        test_support::require(original_id < layout.rectangles.size() &&
                                  !seen[original_id],
                              name + " original-ID mapping is not a permutation");
        seen[original_id] = true;
        const gpu_drc::Rectangle& expected = layout.rectangles[original_id];
        const gpu_drc::Rectangle& actual = grid.rectangles[ordered_index];
        test_support::require(
            expected.x_min == actual.x_min && expected.y_min == actual.y_min &&
                expected.x_max == actual.x_max && expected.y_max == actual.y_max,
            name + " ordered rectangle does not match its original ID");

        const std::int32_t center_x =
            actual.x_min + (actual.x_max - actual.x_min) / 2;
        const std::int32_t center_y =
            actual.y_min + (actual.y_max - actual.y_min) / 2;
        const gpu_drc::CellCoordinate expected_cell{
            std::clamp(center_x / grid.cell_size, 0, grid.columns - 1),
            std::clamp(center_y / grid.cell_size, 0, grid.rows - 1)};
        const gpu_drc::CellCoordinate actual_cell =
            grid.rectangle_cells[ordered_index];
        test_support::require(
            expected_cell.x == actual_cell.x &&
                expected_cell.y == actual_cell.y,
            name + " retained the wrong assigned-cell coordinate");
    }
    const std::vector<gpu_drc::Violation> expected =
        gpu_drc::bruteForceCheck(layout.rectangles, spacing);
    const std::uint64_t expected_candidate_pairs =
        gpu_drc::countCandidatePairs(grid);

    for (const std::size_t threads : {std::size_t{1}, std::size_t{4}}) {
        const gpu_drc::CpuCheckResult actual = gpu_drc::checkCpuParallel(
            grid, spacing, threads);
        gpu_drc::requireEqualViolations(expected, actual.violations,
                                        name + " CPU checker");
        const std::uint64_t all_pairs =
            static_cast<std::uint64_t>(layout.rectangles.size()) *
            (layout.rectangles.size() - 1) / 2;
        test_support::require(actual.candidate_pairs <= all_pairs,
                              name + " checked duplicate candidate pairs");
        test_support::require(
            actual.candidate_pairs == expected_candidate_pairs,
            name + " candidate-capacity count differs from traversal");
    }
}

void checkThreeByThreeNeighborhood() {
    // The maximum extent is 20 and spacing is 5, so cells are 25 units wide.
    // Rectangles 0 and 2 are assigned two cells apart. Even with maximum
    // width, their edge gap is 6, proving that this pair need not be visited.
    gpu_drc::Layout layout{};
    layout.width = 90;
    layout.height = 30;
    layout.rectangles = {
        {14, 5, 34, 15},
        {25, 5, 45, 15},
        {40, 5, 60, 15},
    };

    constexpr std::int32_t spacing = 5;
    const gpu_drc::SpatialGrid grid =
        gpu_drc::buildSpatialGrid(layout, spacing);
    const gpu_drc::CpuCheckResult result =
        gpu_drc::checkCpuParallel(grid, spacing, 1);
    test_support::require(result.candidate_pairs == 2,
                          "3x3 traversal visited a cell two columns away");
    gpu_drc::requireEqualViolations(
        gpu_drc::bruteForceCheck(layout.rectangles, spacing),
        result.violations, "3x3 boundary traversal");
}

void checkSpacingPredicate() {
    const gpu_drc::Rectangle origin{0, 0, 10, 10};
    test_support::require(
        gpu_drc::violatesMinimumSpacing(origin, {12, 0, 20, 10}, 3),
        "gap below spacing must violate");
    test_support::require(
        !gpu_drc::violatesMinimumSpacing(origin, {13, 0, 20, 10}, 3),
        "gap equal to spacing must pass");
    test_support::require(
        !gpu_drc::violatesMinimumSpacing(origin, {13, 14, 20, 20}, 5),
        "3-4-5 diagonal gap equal to spacing must pass");
    test_support::require(
        gpu_drc::violatesMinimumSpacing(origin, {13, 14, 20, 20}, 6),
        "diagonal gap below spacing must violate");
    test_support::require(
        gpu_drc::violatesMinimumSpacing(origin, {8, 8, 14, 14}, 1),
        "overlapping rectangles must violate positive spacing");
    test_support::require(
        gpu_drc::violatesMinimumSpacing(origin, {10, 10, 20, 20}, 1),
        "corner-touching rectangles must violate positive spacing");
    test_support::require(
        !gpu_drc::violatesMinimumSpacing(origin, {12, 0, 20, 10}, 0),
        "nonpositive spacing must not report a violation");

    const auto minimum = std::numeric_limits<std::int32_t>::min();
    const auto maximum = std::numeric_limits<std::int32_t>::max();
    test_support::require(
        !gpu_drc::violatesMinimumSpacing(
            {minimum, 0, minimum + 1, 1},
            {maximum - 1, 0, maximum, 1}, maximum),
        "extreme coordinate gaps must not overflow the spacing predicate");
}

void checkSpacingDominatesExtent() {
    gpu_drc::Layout layout{};
    layout.width = 500;
    layout.height = 500;
    layout.rectangles = {
        {0, 0, 4, 4},
        {102, 0, 106, 4},
        {250, 250, 254, 254},
    };

    constexpr std::int32_t spacing = 100;
    const gpu_drc::SpatialGrid grid =
        gpu_drc::buildSpatialGrid(layout, spacing);
    test_support::require(grid.cell_size == 104,
                          "cell size must be maximum extent plus spacing");
    gpu_drc::requireEqualViolations(
        gpu_drc::bruteForceCheck(layout.rectangles, spacing),
        gpu_drc::checkCpuParallel(grid, spacing, 2).violations,
        "spacing-dominated cell size");
}

void checkResultValidation() {
    const std::vector<gpu_drc::Violation> expected{{0, 1}};
    test_support::requireThrows<std::runtime_error>(
        [&] {
            gpu_drc::requireEqualViolations(expected, {{0, 2}},
                                            "different pair");
        },
        "result validation must reject a differing pair");
    test_support::requireThrows<std::runtime_error>(
        [&] { gpu_drc::requireEqualViolations(expected, {}, "missing pair"); },
        "result validation must reject a differing result size");
}

void checkInvalidGeometry() {
    gpu_drc::Layout outside{};
    outside.width = 10;
    outside.height = 10;
    outside.rectangles = {{0, 0, 11, 5}};
    test_support::requireThrows<std::invalid_argument>(
        [&] { gpu_drc::buildSpatialGrid(outside, 1); },
        "out-of-bounds rectangles must be rejected");

    gpu_drc::Layout overflow{};
    overflow.width = 10;
    overflow.height = 10;
    overflow.rectangles = {{0, 0, 1, 1}};
    test_support::requireThrows<std::overflow_error>(
        [&] {
            gpu_drc::buildSpatialGrid(
                overflow, std::numeric_limits<std::int32_t>::max());
        },
        "overflowing spatial-grid cell size must be rejected");

    gpu_drc::Layout indexed{};
    indexed.width = 20;
    indexed.height = 20;
    indexed.rectangles = {{0, 0, 4, 4}, {10, 10, 14, 14}};
    const gpu_drc::SpatialGrid grid = gpu_drc::buildSpatialGrid(indexed, 3);
    test_support::requireThrows<std::invalid_argument>(
        [&] { gpu_drc::checkCpuParallel(grid, 4, 1); },
        "checker must reject spacing larger than the grid indexed");
}

}  // namespace

int main() {
    try {
        checkSpacingPredicate();

        gpu_drc::Layout boundaries{};
        boundaries.width = 128;
        boundaries.height = 128;
        boundaries.rectangles = {
            {0, 0, 10, 10},   {12, 0, 20, 10}, {40, 40, 50, 50},
            {8, 8, 14, 14},   {23, 0, 30, 10}, {62, 62, 66, 66},
            {68, 62, 72, 66}, {0, 90, 80, 100},
        };
        checkLayout(boundaries, 3, "boundary and unequal-extent layout");

        checkLayout(gpu_drc::generateLayout(1000, 2026), 5,
                    "deterministic randomized layout");
        checkThreeByThreeNeighborhood();
        checkSpacingDominatesExtent();
        checkResultValidation();
        checkInvalidGeometry();

        std::cout << "CPU geometry and spatial-index tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "CPU test failure: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
