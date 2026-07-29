#include "gpu_drc/gpu_checker.hpp"

#include "cuda_utils.cuh"
#include "device_grid.cuh"
#include "gpu_checker_kernels.cuh"

#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace gpu_drc {
namespace {

using cuda_detail::DeviceBuffer;
using cuda_detail::DeviceCounter64;
using cuda_detail::DeviceSpatialGrid;
using cuda_detail::Event;
using cuda_detail::buildDeviceGrid;
using cuda_detail::uploadDeviceGrid;

// Common host-side execution helpers -----------------------------------------

float synchronizeAndElapsedMilliseconds(const Event& start,
                                         const Event& stop) {
    GPU_DRC_CUDA_CHECK(cudaEventSynchronize(stop.get()));
    float milliseconds = 0.0F;
    GPU_DRC_CUDA_CHECK(
        cudaEventElapsedTime(&milliseconds, start.get(), stop.get()));
    return milliseconds;
}

template <typename Operation>
double measureRepeated(cudaStream_t stream,
                       int repetitions,
                       Operation enqueue_operation) {
    Event start;
    Event stop;
    GPU_DRC_CUDA_CHECK(cudaEventRecord(start.get(), stream));
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        enqueue_operation();
    }
    GPU_DRC_CUDA_CHECK(cudaEventRecord(stop.get(), stream));
    return synchronizeAndElapsedMilliseconds(start, stop) / repetitions;
}

template <typename T>
T copyScalarToHost(const T* source, cudaStream_t stream) {
    T value{};
    GPU_DRC_CUDA_CHECK(cudaMemcpyAsync(
        &value, source, sizeof(T), cudaMemcpyDeviceToHost, stream));
    GPU_DRC_CUDA_CHECK(cudaStreamSynchronize(stream));
    return value;
}

GpuCheckResult downloadSortAndBuildResult(
    DeviceSpatialGrid& device_grid,
    const DeviceBuffer<Violation>& device_violations,
    std::size_t violation_count,
    double compute_milliseconds,
    int repetitions) {
    std::vector<Violation> violations(violation_count);
    double download_milliseconds = 0.0;
    if (!violations.empty()) {
        const auto download_start = std::chrono::steady_clock::now();
        GPU_DRC_CUDA_CHECK(cudaMemcpy(
            violations.data(), device_violations.get(),
            violations.size() * sizeof(Violation), cudaMemcpyDeviceToHost));
        const auto download_stop = std::chrono::steady_clock::now();
        download_milliseconds =
            std::chrono::duration<double, std::milli>(download_stop -
                                                       download_start)
                .count();
    }
    std::sort(violations.begin(), violations.end());

    GpuCheckResult result{};
    result.violations = std::move(violations);
    result.device_name = device_grid.deviceName();
    const cuda_detail::GridBuildMetrics& build_metrics =
        device_grid.buildMetrics();
    result.host_validation_milliseconds =
        build_metrics.host_validation_milliseconds;
    result.upload_milliseconds = build_metrics.upload_milliseconds;
    result.index_milliseconds = build_metrics.index_milliseconds;
    result.compute_milliseconds = compute_milliseconds;
    result.download_milliseconds = download_milliseconds;
    result.pipeline_milliseconds =
        build_metrics.host_validation_milliseconds +
        build_metrics.upload_milliseconds + build_metrics.index_milliseconds +
        compute_milliseconds + download_milliseconds;
    result.index_workspace_bytes = build_metrics.workspace_bytes;
    result.repetitions = repetitions;
    return result;
}

// Pipeline implementations ---------------------------------------------------

GpuCheckResult runTwoPass(DeviceSpatialGrid& device_grid,
                          std::int32_t spacing,
                          int repetitions) {
    const std::uint32_t rectangle_count = device_grid.rectangleCount();
    const cudaStream_t stream = device_grid.stream();
    DeviceBuffer<DeviceCounter64> violation_counts(rectangle_count);
    DeviceBuffer<DeviceCounter64> output_offsets(
        static_cast<std::size_t>(rectangle_count) + 1);

    std::size_t scan_workspace_bytes = 0;
    GPU_DRC_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, scan_workspace_bytes, violation_counts.get(),
        output_offsets.get(), rectangle_count, stream));
    DeviceBuffer<unsigned char> scan_workspace(
        std::max<std::size_t>(scan_workspace_bytes, 1));

    const auto enqueueCountAndScan = [&]() {
        cuda_detail::launchCountViolations(
            device_grid.rectangles(), rectangle_count, device_grid.view(),
            spacing, violation_counts.get(), stream);
        GPU_DRC_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            scan_workspace.get(), scan_workspace_bytes,
            violation_counts.get(), output_offsets.get(), rectangle_count,
            stream));
        cuda_detail::launchStoreTotal(violation_counts.get(),
                                      output_offsets.get(), rectangle_count,
                                      stream);
    };

    enqueueCountAndScan();
    const DeviceCounter64 violation_count_64 = copyScalarToHost(
        output_offsets.get() + rectangle_count, stream);
    if (violation_count_64 > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("violation output is too large for this host");
    }
    const std::size_t violation_count =
        static_cast<std::size_t>(violation_count_64);
    DeviceBuffer<Violation> violations(
        std::max<std::size_t>(violation_count, 1));

    const auto enqueueWrite = [&]() {
        cuda_detail::launchWriteViolations(
            device_grid.rectangles(), rectangle_count, device_grid.view(),
            spacing, output_offsets.get(), device_grid.originalIds(),
            violations.get(), stream);
    };

    enqueueWrite();
    GPU_DRC_CUDA_CHECK(cudaStreamSynchronize(stream));

    const double compute_milliseconds = measureRepeated(
        stream, repetitions, [&] {
            enqueueCountAndScan();
            enqueueWrite();
        });

    GpuCheckResult result = downloadSortAndBuildResult(
        device_grid, violations, violation_count, compute_milliseconds,
        repetitions);
    result.workspace_bytes = violation_counts.bytes() +
                             output_offsets.bytes() + scan_workspace.bytes() +
                             violations.bytes();
    return result;
}

template <typename Counter>
GpuCheckResult runWarpAppendWithCounter(
    DeviceSpatialGrid& device_grid,
    std::int32_t spacing,
    int repetitions,
    std::uint64_t candidate_pair_capacity) {
    const cudaStream_t stream = device_grid.stream();
    const std::size_t output_capacity =
        static_cast<std::size_t>(candidate_pair_capacity);
    DeviceBuffer<Violation> violations(
        std::max<std::size_t>(output_capacity, 1));
    DeviceBuffer<Counter> violation_count(1);

    const auto enqueueWarpAppend = [&]() {
        GPU_DRC_CUDA_CHECK(cudaMemsetAsync(
            violation_count.get(), 0, violation_count.bytes(), stream));
        cuda_detail::launchAppendViolations(
            device_grid.rectangles(), device_grid.rectangleCount(),
            device_grid.view(), spacing, device_grid.originalIds(),
            violation_count.get(), violations.get(), stream);
    };

    enqueueWarpAppend();
    GPU_DRC_CUDA_CHECK(cudaStreamSynchronize(stream));

    const double compute_milliseconds =
        measureRepeated(stream, repetitions, enqueueWarpAppend);

    const Counter final_violation_count =
        copyScalarToHost(violation_count.get(), stream);
    const std::uint64_t violation_count_64 = final_violation_count;
    if (violation_count_64 > candidate_pair_capacity ||
        violation_count_64 > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error(
            "warp-append output exceeded its candidate capacity");
    }

    GpuCheckResult result = downloadSortAndBuildResult(
        device_grid, violations,
        static_cast<std::size_t>(violation_count_64), compute_milliseconds,
        repetitions);
    result.workspace_bytes = violations.bytes() + violation_count.bytes();
    return result;
}

GpuCheckResult runWarpAppend(DeviceSpatialGrid& device_grid,
                             std::int32_t spacing,
                             int repetitions,
                             std::uint64_t candidate_pair_capacity) {
    if (candidate_pair_capacity > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error(
            "candidate output capacity is too large for this host");
    }
    if (candidate_pair_capacity <=
        std::numeric_limits<std::uint32_t>::max()) {
        return runWarpAppendWithCounter<std::uint32_t>(
            device_grid, spacing, repetitions, candidate_pair_capacity);
    }
    return runWarpAppendWithCounter<DeviceCounter64>(
        device_grid, spacing, repetitions, candidate_pair_capacity);
}

GpuCheckResult runNaiveAllPairs(
    DeviceSpatialGrid& device_grid,
    std::int32_t spacing,
    int repetitions,
    std::uint64_t candidate_pair_capacity) {
    if (candidate_pair_capacity > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error(
            "naive output capacity is too large for this host");
    }

    const std::size_t output_capacity =
        static_cast<std::size_t>(candidate_pair_capacity);
    const cudaStream_t stream = device_grid.stream();
    DeviceBuffer<Violation> violations(
        std::max<std::size_t>(output_capacity, 1));
    DeviceBuffer<DeviceCounter64> violation_count(1);

    const auto enqueueNaive = [&]() {
        GPU_DRC_CUDA_CHECK(cudaMemsetAsync(
            violation_count.get(), 0, violation_count.bytes(), stream));
        cuda_detail::launchNaiveAllPairs(
            device_grid.rectangles(), device_grid.rectangleCount(), spacing,
            device_grid.originalIds(), violation_count.get(), violations.get(),
            stream);
    };

    enqueueNaive();
    GPU_DRC_CUDA_CHECK(cudaStreamSynchronize(stream));

    const double compute_milliseconds =
        measureRepeated(stream, repetitions, enqueueNaive);

    const DeviceCounter64 final_violation_count =
        copyScalarToHost(violation_count.get(), stream);
    if (final_violation_count > candidate_pair_capacity ||
        final_violation_count > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error(
            "naive output exceeded its conservative capacity");
    }

    GpuCheckResult result = downloadSortAndBuildResult(
        device_grid, violations,
        static_cast<std::size_t>(final_violation_count), compute_milliseconds,
        repetitions);
    result.workspace_bytes = violations.bytes() + violation_count.bytes();
    return result;
}

GpuPipelineComparison comparePreparedPipelines(DeviceSpatialGrid& device_grid,
                                               std::int32_t spacing,
                                               int repetitions,
                                               bool include_naive) {
    const std::uint64_t candidate_pair_capacity =
        device_grid.candidatePairCapacity();
    const cuda_detail::GridShape& shape = device_grid.shape();

    GpuPipelineComparison comparison{};
    comparison.candidate_pair_capacity = candidate_pair_capacity;
    comparison.cell_size = shape.cell_size;
    comparison.columns = shape.columns;
    comparison.rows = shape.rows;
    comparison.two_pass = runTwoPass(device_grid, spacing, repetitions);
    comparison.warp_append = runWarpAppend(
        device_grid, spacing, repetitions, candidate_pair_capacity);
    if (include_naive) {
        comparison.naive_all_pairs = runNaiveAllPairs(
            device_grid, spacing, repetitions, candidate_pair_capacity);
    }
    return comparison;
}

}  // namespace

GpuCheckResult checkGpu(const SpatialGrid& grid,
                        std::int32_t spacing,
                        int repetitions) {
    auto device_grid = uploadDeviceGrid(grid, spacing, repetitions);
    return runTwoPass(*device_grid, spacing, repetitions);
}

GpuCheckResult checkGpu(const Layout& layout,
                        std::int32_t spacing,
                        int repetitions) {
    auto device_grid = buildDeviceGrid(layout, spacing, repetitions);
    return runTwoPass(*device_grid, spacing, repetitions);
}

GpuPipelineComparison compareGpuPipelines(const SpatialGrid& grid,
                                          std::int32_t spacing,
                                          int repetitions,
                                          bool include_naive) {
    auto device_grid = uploadDeviceGrid(grid, spacing, repetitions);
    return comparePreparedPipelines(*device_grid, spacing, repetitions,
                                    include_naive);
}

GpuPipelineComparison compareGpuPipelines(const Layout& layout,
                                          std::int32_t spacing,
                                          int repetitions,
                                          bool include_naive) {
    auto device_grid = buildDeviceGrid(layout, spacing, repetitions);
    return comparePreparedPipelines(*device_grid, spacing, repetitions,
                                    include_naive);
}

}  // namespace gpu_drc
