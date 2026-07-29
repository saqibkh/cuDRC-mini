#include "gpu_drc/geometry.hpp"
#include "gpu_drc/gpu_checker.hpp"
#include "gpu_drc/result_validation.hpp"

#include "test_support.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kCtestSkip = 77;

void checkOptimizedResults(
    const std::vector<gpu_drc::Violation>& expected,
    const gpu_drc::SpatialGrid& grid,
    const gpu_drc::GpuPipelineComparison& actual,
    const std::string& name) {
    gpu_drc::requireEqualViolations(expected, actual.two_pass.violations,
                                    name + " two-pass GPU checker");
    gpu_drc::requireEqualViolations(expected, actual.warp_append.violations,
                                    name + " warp-append GPU checker");
    test_support::require(
        actual.candidate_pair_capacity == gpu_drc::countCandidatePairs(grid),
        name + " GPU candidate capacity differs from the CPU grid");
    test_support::require(actual.cell_size == grid.cell_size &&
                              actual.columns == grid.columns &&
                              actual.rows == grid.rows,
                          name + " GPU grid dimensions differ from CPU");
}

void checkLayout(const gpu_drc::Layout& layout,
                 std::int32_t spacing,
                 const std::string& name) {
    const gpu_drc::SpatialGrid grid =
        gpu_drc::buildSpatialGrid(layout, spacing);
    const std::vector<gpu_drc::Violation> expected =
        gpu_drc::bruteForceCheck(layout.rectangles, spacing);
    const gpu_drc::GpuPipelineComparison actual =
        gpu_drc::compareGpuPipelines(layout, spacing, 2, true);
    checkOptimizedResults(expected, grid, actual, name);
    test_support::require(actual.naive_all_pairs.has_value(),
                          name + " did not run the naive GPU checker");
    gpu_drc::requireEqualViolations(
        expected, actual.naive_all_pairs->violations,
        name + " naive all-pairs GPU checker");
}

void checkUploadedGrid(const gpu_drc::Layout& layout,
                       std::int32_t spacing,
                       const std::string& name) {
    const gpu_drc::SpatialGrid grid =
        gpu_drc::buildSpatialGrid(layout, spacing);
    const std::vector<gpu_drc::Violation> expected =
        gpu_drc::bruteForceCheck(layout.rectangles, spacing);
    const gpu_drc::GpuPipelineComparison actual =
        gpu_drc::compareGpuPipelines(grid, spacing, 1);
    checkOptimizedResults(expected, grid, actual, name);
}

}  // namespace

int main() {
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status == cudaErrorNoDevice ||
        device_status == cudaErrorInsufficientDriver) {
        std::cout << "GPU test skipped: no usable CUDA device\n";
        return kCtestSkip;
    }
    if (device_status != cudaSuccess) {
        std::cerr << "GPU test setup failed: "
                  << cudaGetErrorString(device_status) << '\n';
        return EXIT_FAILURE;
    }
    if (device_count == 0) {
        std::cout << "GPU test skipped: no usable CUDA device\n";
        return kCtestSkip;
    }

    try {
        gpu_drc::Layout boundaries{};
        boundaries.width = 128;
        boundaries.height = 128;
        boundaries.rectangles = {
            {0, 0, 10, 10},   {12, 0, 20, 10}, {40, 40, 50, 50},
            {8, 8, 14, 14},   {23, 0, 30, 10}, {62, 62, 66, 66},
            {68, 62, 72, 66}, {0, 90, 80, 100},
        };
        checkLayout(boundaries, 3, "boundary and unequal-extent layout");
        checkUploadedGrid(boundaries, 3, "host-grid upload compatibility");

        gpu_drc::Layout three_by_three{};
        three_by_three.width = 90;
        three_by_three.height = 30;
        three_by_three.rectangles = {
            {14, 5, 34, 15},
            {25, 5, 45, 15},
            {40, 5, 60, 15},
        };
        checkLayout(three_by_three, 5, "3x3 boundary layout");
        gpu_drc::Layout one_rectangle{};
        one_rectangle.width = 10;
        one_rectangle.height = 10;
        one_rectangle.rectangles = {{0, 0, 1, 1}};
        checkLayout(one_rectangle, 2, "one-rectangle zero-capacity layout");

        gpu_drc::Layout no_violations{};
        no_violations.width = 10;
        no_violations.height = 10;
        no_violations.rectangles = {{0, 0, 1, 1}, {4, 0, 5, 1}};
        checkLayout(no_violations, 2, "candidate layout with no violations");

        gpu_drc::Layout sparse{};
        sparse.width = 512;
        sparse.height = 256;
        sparse.rectangles = {
            {50, 50, 54, 54},
            {250, 50, 254, 54},
            {253, 50, 257, 54},
            {500, 240, 504, 244},
        };
        checkLayout(sparse, 3, "sparse layout with empty-cell runs");

        gpu_drc::Layout dense{};
        dense.width = 10;
        dense.height = 10;
        dense.rectangles.assign(300, {0, 0, 1, 1});
        checkLayout(dense, 1, "dense cross-block layout");

        checkLayout(gpu_drc::generateLayout(1000, 2026), 5,
                    "deterministic randomized layout");

        std::cout << "GPU spatial-index tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "GPU test failure: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
