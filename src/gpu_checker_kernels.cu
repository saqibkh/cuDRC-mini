#include "gpu_checker_kernels.cuh"

#include "cuda_utils.cuh"

#include <cstdint>

namespace gpu_drc {
namespace {

using cuda_detail::DeviceCounter64;
using cuda_detail::blocksFor;
using cuda_detail::globalThreadIndex;
using cuda_detail::kThreadsPerBlock;

struct CountViolationVisitor {
    DeviceCounter64* count;

    __device__ void operator()(std::uint32_t, bool violates) const {
        if (violates) {
            ++*count;
        }
    }
};

struct WriteViolationVisitor {
    std::uint32_t first_original_id;
    const std::uint32_t* original_ids;
    DeviceCounter64* output_index;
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
struct WarpAppendViolationVisitor {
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
                                DeviceCounter64* violation_counts) {
    const std::uint64_t work_index = globalThreadIndex();
    if (work_index >= rectangle_count) {
        return;
    }

    const std::uint32_t first_index =
        static_cast<std::uint32_t>(work_index);
    DeviceCounter64 violation_count = 0;
    visitCandidates(rectangles, grid, spacing, first_index,
                    CountViolationVisitor{&violation_count});
    violation_counts[first_index] = violation_count;
}

__global__ void storeTotal(const DeviceCounter64* violation_counts,
                           DeviceCounter64* output_offsets,
                           std::uint32_t rectangle_count) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        output_offsets[rectangle_count] =
            output_offsets[rectangle_count - 1] +
            violation_counts[rectangle_count - 1];
    }
}

__global__ void writeViolations(const Rectangle* rectangles,
                                std::uint32_t rectangle_count,
                                SpatialGridView grid,
                                std::int32_t spacing,
                                const DeviceCounter64* output_offsets,
                                const std::uint32_t* original_ids,
                                Violation* violations) {
    const std::uint64_t work_index = globalThreadIndex();
    if (work_index >= rectangle_count) {
        return;
    }

    const std::uint32_t first_index =
        static_cast<std::uint32_t>(work_index);
    DeviceCounter64 output_index = output_offsets[first_index];
    visitCandidates(rectangles, grid, spacing, first_index,
                    WriteViolationVisitor{original_ids[first_index],
                                          original_ids, &output_index,
                                          violations});
}

template <typename Counter>
__global__ void appendViolations(const Rectangle* rectangles,
                                 std::uint32_t rectangle_count,
                                 SpatialGridView grid,
                                 std::int32_t spacing,
                                 const std::uint32_t* original_ids,
                                 Counter* violation_count,
                                 Violation* violations) {
    const std::uint64_t work_index = globalThreadIndex();
    if (work_index >= rectangle_count) {
        return;
    }

    const std::uint32_t first_index =
        static_cast<std::uint32_t>(work_index);
    visitCandidates(
        rectangles, grid, spacing, first_index,
        WarpAppendViolationVisitor<Counter>{original_ids[first_index],
                                            original_ids, violation_count,
                                            violations});
}

// Deliberate algorithmic baseline: one thread owns one rectangle and compares
// it with every later rectangle. There is no spatial pruning, scan, shared
// memory, or warp aggregation; every violation performs a global atomic.
__global__ void naiveAllPairs(const Rectangle* rectangles,
                              std::uint32_t rectangle_count,
                              std::int32_t spacing,
                              const std::uint32_t* original_ids,
                              DeviceCounter64* violation_count,
                              Violation* violations) {
    const std::uint64_t work_index = globalThreadIndex();
    if (work_index >= rectangle_count) {
        return;
    }

    const std::uint32_t first_index =
        static_cast<std::uint32_t>(work_index);
    const Rectangle first = rectangles[first_index];
    for (std::uint32_t second_index = first_index + 1;
         second_index < rectangle_count; ++second_index) {
        const Rectangle second = rectangles[second_index];
        if (violatesMinimumSpacing(first, second, spacing)) {
            const DeviceCounter64 output_index =
                atomicAdd(violation_count, 1ULL);
            violations[output_index] = canonicalViolation(
                original_ids[first_index], original_ids[second_index]);
        }
    }
}

template <typename Counter>
void launchAppendViolationsImpl(const Rectangle* rectangles,
                                std::uint32_t rectangle_count,
                                SpatialGridView grid,
                                std::int32_t spacing,
                                const std::uint32_t* original_ids,
                                Counter* violation_count,
                                Violation* violations,
                                cudaStream_t stream) {
    appendViolations<Counter><<<blocksFor(rectangle_count), kThreadsPerBlock, 0,
                                stream>>>(rectangles, rectangle_count, grid,
                                         spacing, original_ids,
                                         violation_count, violations);
    GPU_DRC_CUDA_CHECK_KERNEL("appendViolations launch");
}

}  // namespace

namespace cuda_detail {

void launchCountViolations(const Rectangle* rectangles,
                           std::uint32_t rectangle_count,
                           SpatialGridView grid,
                           std::int32_t spacing,
                           DeviceCounter64* violation_counts,
                           cudaStream_t stream) {
    countViolations<<<blocksFor(rectangle_count), kThreadsPerBlock, 0, stream>>>(
        rectangles, rectangle_count, grid, spacing, violation_counts);
    GPU_DRC_CUDA_CHECK_KERNEL("countViolations launch");
}

void launchStoreTotal(const DeviceCounter64* violation_counts,
                      DeviceCounter64* output_offsets,
                      std::uint32_t rectangle_count,
                      cudaStream_t stream) {
    storeTotal<<<1, 1, 0, stream>>>(violation_counts, output_offsets,
                                    rectangle_count);
    GPU_DRC_CUDA_CHECK_KERNEL("storeTotal launch");
}

void launchWriteViolations(const Rectangle* rectangles,
                           std::uint32_t rectangle_count,
                           SpatialGridView grid,
                           std::int32_t spacing,
                           const DeviceCounter64* output_offsets,
                           const std::uint32_t* original_ids,
                           Violation* violations,
                           cudaStream_t stream) {
    writeViolations<<<blocksFor(rectangle_count), kThreadsPerBlock, 0, stream>>>(
        rectangles, rectangle_count, grid, spacing, output_offsets,
        original_ids, violations);
    GPU_DRC_CUDA_CHECK_KERNEL("writeViolations launch");
}

void launchAppendViolations(const Rectangle* rectangles,
                            std::uint32_t rectangle_count,
                            SpatialGridView grid,
                            std::int32_t spacing,
                            const std::uint32_t* original_ids,
                            std::uint32_t* violation_count,
                            Violation* violations,
                            cudaStream_t stream) {
    launchAppendViolationsImpl(
        rectangles, rectangle_count, grid, spacing, original_ids,
        violation_count, violations, stream);
}

void launchAppendViolations(const Rectangle* rectangles,
                            std::uint32_t rectangle_count,
                            SpatialGridView grid,
                            std::int32_t spacing,
                            const std::uint32_t* original_ids,
                            DeviceCounter64* violation_count,
                            Violation* violations,
                            cudaStream_t stream) {
    launchAppendViolationsImpl(
        rectangles, rectangle_count, grid, spacing, original_ids,
        violation_count, violations, stream);
}

void launchNaiveAllPairs(const Rectangle* rectangles,
                         std::uint32_t rectangle_count,
                         std::int32_t spacing,
                         const std::uint32_t* original_ids,
                         DeviceCounter64* violation_count,
                         Violation* violations,
                         cudaStream_t stream) {
    naiveAllPairs<<<blocksFor(rectangle_count), kThreadsPerBlock, 0, stream>>>(
        rectangles, rectangle_count, spacing, original_ids, violation_count,
        violations);
    GPU_DRC_CUDA_CHECK_KERNEL("naiveAllPairs launch");
}

}  // namespace cuda_detail
}  // namespace gpu_drc
