#include "gpu_drc/gpu_checker.hpp"
#include "gpu_drc/geometry.hpp"
#include "gpu_drc/spatial_query.hpp"

#include "cuda_utils.cuh"

#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace gpu_drc {
namespace {

using cuda_detail::DeviceBuffer;
using cuda_detail::Event;
using cuda_detail::PinnedBuffer;
using cuda_detail::Stream;

constexpr std::uint32_t kThreadsPerBlock = 256;

struct CountCandidate {
    unsigned long long* count;

    __device__ void operator()(std::uint32_t, bool violates) const {
        if (violates) {
            ++*count;
        }
    }
};

GPU_DRC_HOST_DEVICE inline Violation canonicalViolation(
    std::uint32_t first,
    std::uint32_t second) {
    return first < second ? Violation{first, second}
                          : Violation{second, first};
}

struct WriteCandidate {
    std::uint32_t first_original_id;
    const std::uint32_t* original_ids;
    unsigned long long* output_index;
    Violation* violations;

    __device__ void operator()(std::uint32_t second_index,
                               bool violates) const {
        if (violates) {
            violations[(*output_index)++] = canonicalViolation(
                first_original_id, original_ids[second_index]);
        }
    }
};

// Each active warp reserves one contiguous output range for all violations
// found at the current traversal position. This replaces up to 32 global
// atomics with one while evaluating every candidate only once.
template <typename Counter>
struct WarpAppendCandidate {
    std::uint32_t first_original_id;
    const std::uint32_t* original_ids;
    Counter* violation_count;
    Violation* violations;

    __device__ void operator()(std::uint32_t second_index,
                               bool violates) const {
        const unsigned int active_mask = __activemask();
        const unsigned int violation_mask =
            __ballot_sync(active_mask, violates);
        if (violation_mask == 0) {
            return;
        }

        const int lane = static_cast<int>(threadIdx.x & 31);
        const int leader = __ffs(static_cast<int>(violation_mask)) - 1;
        Counter output_base = 0;
        if (lane == leader) {
            output_base = atomicAdd(
                violation_count,
                static_cast<Counter>(__popc(violation_mask)));
        }
        output_base = __shfl_sync(active_mask, output_base, leader);

        if (violates) {
            const unsigned int lower_lanes =
                lane == 0 ? 0U : (1U << lane) - 1U;
            const unsigned int rank =
                __popc(violation_mask & lower_lanes);
            violations[output_base + rank] = canonicalViolation(
                first_original_id, original_ids[second_index]);
        }
    }
};

__global__ void countViolations(const Rectangle* rectangles,
                                std::uint32_t rectangle_count,
                                SpatialGridView grid,
                                std::int32_t spacing,
                                unsigned long long* counts) {
    const std::uint64_t work_index =
        static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (work_index >= rectangle_count) {
        return;
    }

    const std::uint32_t first_index = static_cast<std::uint32_t>(work_index);
    unsigned long long violation_count = 0;
    visitCandidates(rectangles, grid, spacing, first_index,
                    CountCandidate{&violation_count});
    counts[first_index] = violation_count;
}

__global__ void storeTotal(const unsigned long long* counts,
                           unsigned long long* offsets,
                           std::uint32_t rectangle_count) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        offsets[rectangle_count] =
            offsets[rectangle_count - 1] + counts[rectangle_count - 1];
    }
}

__global__ void writeViolations(const Rectangle* rectangles,
                                std::uint32_t rectangle_count,
                                SpatialGridView grid,
                                std::int32_t spacing,
                                const unsigned long long* offsets,
                                const std::uint32_t* original_ids,
                                Violation* violations) {
    const std::uint64_t work_index =
        static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (work_index >= rectangle_count) {
        return;
    }

    const std::uint32_t first_index = static_cast<std::uint32_t>(work_index);
    unsigned long long output_index = offsets[first_index];
    visitCandidates(rectangles, grid, spacing, first_index,
                    WriteCandidate{original_ids[first_index], original_ids,
                                   &output_index, violations});
}

template <typename Counter>
__global__ void appendViolations(const Rectangle* rectangles,
                                 std::uint32_t rectangle_count,
                                 SpatialGridView grid,
                                 std::int32_t spacing,
                                 const std::uint32_t* original_ids,
                                 Counter* violation_count,
                                 Violation* violations) {
    const std::uint64_t work_index =
        static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (work_index >= rectangle_count) {
        return;
    }

    const std::uint32_t first_index = static_cast<std::uint32_t>(work_index);
    visitCandidates(
        rectangles, grid, spacing, first_index,
        WarpAppendCandidate<Counter>{original_ids[first_index], original_ids,
                                     violation_count, violations});
}

float elapsedMilliseconds(Event& start, Event& stop) {
    GPU_DRC_CUDA_CHECK(cudaEventSynchronize(stop));
    float milliseconds = 0.0F;
    GPU_DRC_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    return milliseconds;
}

void validateInput(const SpatialGrid& grid,
                   std::int32_t spacing,
                   int repetitions) {
    static_assert(std::is_trivially_copyable_v<Rectangle>);
    static_assert(sizeof(Rectangle) == 16 && alignof(Rectangle) == 16);
    static_assert(std::is_trivially_copyable_v<CellCoordinate>);
    static_assert(sizeof(CellCoordinate) == 8 && alignof(CellCoordinate) == 8);
    static_assert(std::is_trivially_copyable_v<Violation>);

    if (grid.rectangles.empty() || spacing <= 0 || repetitions <= 0 ||
        spacing > grid.indexed_spacing) {
        throw std::invalid_argument(
            "GPU checker requires data, positive repetitions, and spacing no "
            "greater than the grid's indexed spacing");
    }
    if (grid.rectangles.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error(
            "GPU checker supports at most 2^32-1 rectangles");
    }
    if (grid.original_ids.size() != grid.rectangles.size() ||
        grid.rectangle_cells.size() != grid.rectangles.size() ||
        grid.cell_offsets.empty()) {
        throw std::invalid_argument(
            "GPU checker received an inconsistent grid");
    }
}

class PreparedDeviceGrid {
public:
    PreparedDeviceGrid(const SpatialGrid& grid,
                       std::uint64_t candidate_pair_capacity)
        : rectangle_count_(
              static_cast<std::uint32_t>(grid.rectangles.size())),
          candidate_pair_capacity_(candidate_pair_capacity),
          columns_(grid.columns),
          rows_(grid.rows),
          rectangles_(grid.rectangles.size()),
          cell_offsets_(grid.cell_offsets.size()),
          rectangle_cells_(grid.rectangle_cells.size()),
          original_ids_(grid.original_ids.size()) {
        cudaDeviceProp device_properties{};
        GPU_DRC_CUDA_CHECK(cudaGetDeviceProperties(&device_properties, 0));
        device_name_ = device_properties.name;

        PinnedBuffer<Rectangle> pinned_rectangles(grid.rectangles.size());
        PinnedBuffer<std::uint32_t> pinned_offsets(grid.cell_offsets.size());
        PinnedBuffer<CellCoordinate> pinned_rectangle_cells(
            grid.rectangle_cells.size());
        PinnedBuffer<std::uint32_t> pinned_original_ids(
            grid.original_ids.size());

        const auto staging_start = std::chrono::steady_clock::now();
        std::copy(grid.rectangles.begin(), grid.rectangles.end(),
                  pinned_rectangles.get());
        std::copy(grid.cell_offsets.begin(), grid.cell_offsets.end(),
                  pinned_offsets.get());
        std::copy(grid.rectangle_cells.begin(), grid.rectangle_cells.end(),
                  pinned_rectangle_cells.get());
        std::copy(grid.original_ids.begin(), grid.original_ids.end(),
                  pinned_original_ids.get());
        const auto staging_stop = std::chrono::steady_clock::now();
        staging_milliseconds_ =
            std::chrono::duration<double, std::milli>(staging_stop -
                                                       staging_start)
                .count();

        Event start;
        Event stop;
        GPU_DRC_CUDA_CHECK(cudaEventRecord(start, stream_));
        GPU_DRC_CUDA_CHECK(cudaMemcpyAsync(
            rectangles_.get(), pinned_rectangles.get(),
            grid.rectangles.size() * sizeof(Rectangle),
            cudaMemcpyHostToDevice, stream_));
        GPU_DRC_CUDA_CHECK(cudaMemcpyAsync(
            cell_offsets_.get(), pinned_offsets.get(),
            grid.cell_offsets.size() * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice, stream_));
        GPU_DRC_CUDA_CHECK(cudaMemcpyAsync(
            rectangle_cells_.get(), pinned_rectangle_cells.get(),
            grid.rectangle_cells.size() * sizeof(CellCoordinate),
            cudaMemcpyHostToDevice, stream_));
        GPU_DRC_CUDA_CHECK(cudaMemcpyAsync(
            original_ids_.get(), pinned_original_ids.get(),
            grid.original_ids.size() * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice, stream_));
        GPU_DRC_CUDA_CHECK(cudaEventRecord(stop, stream_));
        upload_milliseconds_ = elapsedMilliseconds(start, stop);
    }

    std::uint32_t rectangleCount() const { return rectangle_count_; }

    std::uint64_t candidatePairCapacity() const {
        return candidate_pair_capacity_;
    }

    std::uint32_t blockCount() const {
        return 1 + (rectangle_count_ - 1) / kThreadsPerBlock;
    }

    SpatialGridView view() const {
        return SpatialGridView{columns_, rows_, cell_offsets_.get(),
                               rectangle_cells_.get()};
    }

    const Rectangle* rectangles() const { return rectangles_.get(); }
    const std::uint32_t* originalIds() const { return original_ids_.get(); }
    Stream& stream() { return stream_; }
    const std::string& deviceName() const { return device_name_; }
    double stagingMilliseconds() const { return staging_milliseconds_; }
    double uploadMilliseconds() const { return upload_milliseconds_; }

private:
    std::uint32_t rectangle_count_;
    std::uint64_t candidate_pair_capacity_;
    std::int32_t columns_;
    std::int32_t rows_;
    DeviceBuffer<Rectangle> rectangles_;
    DeviceBuffer<std::uint32_t> cell_offsets_;
    DeviceBuffer<CellCoordinate> rectangle_cells_;
    DeviceBuffer<std::uint32_t> original_ids_;
    Stream stream_;
    std::string device_name_;
    double staging_milliseconds_ = 0.0;
    double upload_milliseconds_ = 0.0;
};

GpuCheckResult finishResult(PreparedDeviceGrid& input,
                            DeviceBuffer<Violation>& device_violations,
                            std::size_t violation_count,
                            double compute_milliseconds,
                            int repetitions) {
    std::vector<Violation> violations(violation_count);
    double download_milliseconds = 0.0;
    if (!violations.empty()) {
        PinnedBuffer<Violation> pinned_violations(violation_count);
        Event start;
        Event stop;
        GPU_DRC_CUDA_CHECK(cudaEventRecord(start, input.stream()));
        GPU_DRC_CUDA_CHECK(cudaMemcpyAsync(
            pinned_violations.get(), device_violations.get(),
            violations.size() * sizeof(Violation), cudaMemcpyDeviceToHost,
            input.stream()));
        GPU_DRC_CUDA_CHECK(cudaEventRecord(stop, input.stream()));
        download_milliseconds = elapsedMilliseconds(start, stop);
        std::copy_n(pinned_violations.get(), violation_count,
                    violations.begin());
    }
    std::sort(violations.begin(), violations.end());

    GpuCheckResult result{};
    result.violations = std::move(violations);
    result.device_name = input.deviceName();
    result.staging_milliseconds = input.stagingMilliseconds();
    result.upload_milliseconds = input.uploadMilliseconds();
    result.compute_milliseconds = compute_milliseconds;
    result.download_milliseconds = download_milliseconds;
    result.pipeline_milliseconds = input.stagingMilliseconds() +
                                   input.uploadMilliseconds() +
                                   compute_milliseconds +
                                   download_milliseconds;
    result.repetitions = repetitions;
    return result;
}

GpuCheckResult runTwoPass(PreparedDeviceGrid& input,
                          std::int32_t spacing,
                          int repetitions) {
    const std::uint32_t rectangle_count = input.rectangleCount();
    DeviceBuffer<unsigned long long> counts(rectangle_count);
    DeviceBuffer<unsigned long long> output_offsets(
        static_cast<std::size_t>(rectangle_count) + 1);

    std::size_t scan_temporary_bytes = 0;
    GPU_DRC_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, scan_temporary_bytes, counts.get(), output_offsets.get(),
        rectangle_count, input.stream()));
    DeviceBuffer<unsigned char> scan_temporary(
        std::max<std::size_t>(scan_temporary_bytes, 1));

    const auto enqueueCountAndScan = [&]() {
        countViolations<<<input.blockCount(), kThreadsPerBlock, 0,
                          input.stream()>>>(input.rectangles(), rectangle_count,
                                           input.view(), spacing, counts.get());
        GPU_DRC_CUDA_CHECK(cudaGetLastError());
        GPU_DRC_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            scan_temporary.get(), scan_temporary_bytes, counts.get(),
            output_offsets.get(), rectangle_count, input.stream()));
        storeTotal<<<1, 1, 0, input.stream()>>>(
            counts.get(), output_offsets.get(), rectangle_count);
        GPU_DRC_CUDA_CHECK(cudaGetLastError());
    };

    enqueueCountAndScan();

    unsigned long long violation_count_64 = 0;
    GPU_DRC_CUDA_CHECK(cudaMemcpyAsync(
        &violation_count_64, output_offsets.get() + rectangle_count,
        sizeof(violation_count_64), cudaMemcpyDeviceToHost, input.stream()));
    GPU_DRC_CUDA_CHECK(cudaStreamSynchronize(input.stream()));
    if (violation_count_64 > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("violation output is too large for this host");
    }
    const std::size_t violation_count =
        static_cast<std::size_t>(violation_count_64);
    DeviceBuffer<Violation> violations(
        std::max<std::size_t>(violation_count, 1));

    const auto enqueueWrite = [&]() {
        writeViolations<<<input.blockCount(), kThreadsPerBlock, 0,
                          input.stream()>>>(
            input.rectangles(), rectangle_count, input.view(), spacing,
            output_offsets.get(), input.originalIds(), violations.get());
        GPU_DRC_CUDA_CHECK(cudaGetLastError());
    };

    enqueueWrite();
    GPU_DRC_CUDA_CHECK(cudaStreamSynchronize(input.stream()));

    Event start;
    Event stop;
    GPU_DRC_CUDA_CHECK(cudaEventRecord(start, input.stream()));
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        enqueueCountAndScan();
        enqueueWrite();
    }
    GPU_DRC_CUDA_CHECK(cudaEventRecord(stop, input.stream()));
    const double compute_milliseconds =
        elapsedMilliseconds(start, stop) / repetitions;

    GpuCheckResult result = finishResult(input, violations, violation_count,
                                         compute_milliseconds, repetitions);
    result.workspace_bytes =
        static_cast<std::size_t>(rectangle_count) *
            sizeof(unsigned long long) +
        (static_cast<std::size_t>(rectangle_count) + 1) *
            sizeof(unsigned long long) +
        std::max<std::size_t>(scan_temporary_bytes, 1) +
        std::max<std::size_t>(violation_count, 1) * sizeof(Violation);
    return result;
}

template <typename Counter>
GpuCheckResult runWarpAppendWithCounter(
    PreparedDeviceGrid& input,
    std::int32_t spacing,
    int repetitions,
    std::uint64_t candidate_pair_capacity) {
    const std::size_t output_capacity =
        static_cast<std::size_t>(candidate_pair_capacity);
    DeviceBuffer<Violation> violations(
        std::max<std::size_t>(output_capacity, 1));
    DeviceBuffer<Counter> violation_count(1);

    const auto enqueueWarpAppend = [&]() {
        GPU_DRC_CUDA_CHECK(cudaMemsetAsync(
            violation_count.get(), 0, sizeof(Counter), input.stream()));
        appendViolations<Counter><<<input.blockCount(), kThreadsPerBlock, 0,
                                    input.stream()>>>(
            input.rectangles(), input.rectangleCount(), input.view(), spacing,
            input.originalIds(), violation_count.get(), violations.get());
        GPU_DRC_CUDA_CHECK(cudaGetLastError());
    };

    enqueueWarpAppend();
    GPU_DRC_CUDA_CHECK(cudaStreamSynchronize(input.stream()));

    Event start;
    Event stop;
    GPU_DRC_CUDA_CHECK(cudaEventRecord(start, input.stream()));
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        enqueueWarpAppend();
    }
    GPU_DRC_CUDA_CHECK(cudaEventRecord(stop, input.stream()));
    const double compute_milliseconds =
        elapsedMilliseconds(start, stop) / repetitions;

    Counter final_violation_count = 0;
    GPU_DRC_CUDA_CHECK(cudaMemcpyAsync(
        &final_violation_count, violation_count.get(),
        sizeof(final_violation_count), cudaMemcpyDeviceToHost,
        input.stream()));
    GPU_DRC_CUDA_CHECK(cudaStreamSynchronize(input.stream()));
    const std::uint64_t violation_count_64 = final_violation_count;
    if (violation_count_64 > candidate_pair_capacity ||
        violation_count_64 > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error(
            "warp-append output exceeded its candidate capacity");
    }

    GpuCheckResult result = finishResult(
        input, violations, static_cast<std::size_t>(violation_count_64),
        compute_milliseconds, repetitions);
    result.workspace_bytes =
        std::max<std::size_t>(output_capacity, 1) * sizeof(Violation) +
        sizeof(Counter);
    return result;
}

GpuCheckResult runWarpAppend(PreparedDeviceGrid& input,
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
            input, spacing, repetitions, candidate_pair_capacity);
    }
    return runWarpAppendWithCounter<unsigned long long>(
        input, spacing, repetitions, candidate_pair_capacity);
}

PreparedDeviceGrid prepare(const SpatialGrid& grid,
                           std::int32_t spacing,
                           int repetitions) {
    validateInput(grid, spacing, repetitions);
    const std::uint64_t candidate_pair_capacity = countCandidatePairs(grid);
    GPU_DRC_CUDA_CHECK(cudaSetDevice(0));
    return PreparedDeviceGrid(grid, candidate_pair_capacity);
}

}  // namespace

GpuCheckResult checkGpu(const SpatialGrid& grid,
                        std::int32_t spacing,
                        int repetitions) {
    PreparedDeviceGrid input = prepare(grid, spacing, repetitions);
    return runTwoPass(input, spacing, repetitions);
}

GpuPipelineComparison compareGpuPipelines(const SpatialGrid& grid,
                                          std::int32_t spacing,
                                          int repetitions) {
    PreparedDeviceGrid input = prepare(grid, spacing, repetitions);
    const std::uint64_t candidate_pair_capacity =
        input.candidatePairCapacity();

    GpuPipelineComparison comparison{};
    comparison.candidate_pair_capacity = candidate_pair_capacity;
    comparison.two_pass = runTwoPass(input, spacing, repetitions);
    comparison.warp_append = runWarpAppend(
        input, spacing, repetitions, candidate_pair_capacity);
    return comparison;
}

}  // namespace gpu_drc
