#include "gpu_drc/cpu_checker.hpp"
#include "gpu_drc/spatial_query.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace gpu_drc {
namespace {

struct ThreadResult {
    std::vector<Violation> violations;
    std::uint64_t candidate_pairs = 0;
};

struct CollectCandidate {
    std::uint32_t first_original_id;
    const std::uint32_t* original_ids;
    ThreadResult* result;

    void operator()(std::uint32_t second_index, bool violates) const {
        ++result->candidate_pairs;
        if (violates) {
            const std::uint32_t second_original_id =
                original_ids[second_index];
            result->violations.push_back(
                first_original_id < second_original_id
                    ? Violation{first_original_id, second_original_id}
                    : Violation{second_original_id, first_original_id});
        }
    }
};

ThreadResult checkRange(const SpatialGrid& grid,
                        std::int32_t spacing,
                        std::size_t begin,
                        std::size_t end) {
    ThreadResult result{};
    const SpatialGridView grid_view = makeSpatialGridView(grid);
    for (std::size_t first_index = begin; first_index < end; ++first_index) {
        const auto first_id = static_cast<std::uint32_t>(first_index);
        visitCandidates(
            grid.rectangles.data(), grid_view, spacing, first_id,
            CollectCandidate{grid.original_ids[first_id],
                             grid.original_ids.data(), &result});
    }
    return result;
}

}  // namespace

CpuCheckResult checkCpuParallel(const SpatialGrid& grid,
                                std::int32_t spacing,
                                std::size_t requested_threads) {
    if (grid.rectangles.empty() || spacing <= 0 ||
        spacing > grid.indexed_spacing) {
        throw std::invalid_argument(
            "CPU checker requires data and spacing no greater than the "
            "grid's indexed spacing");
    }
    if (grid.rectangles.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error(
            "CPU checker supports at most 2^32-1 rectangles");
    }
    if (grid.original_ids.size() != grid.rectangles.size() ||
        grid.rectangle_cells.size() != grid.rectangles.size() ||
        grid.cell_offsets.empty()) {
        throw std::invalid_argument("CPU checker received an inconsistent grid");
    }

    const std::size_t hardware_threads =
        std::max<std::size_t>(std::thread::hardware_concurrency(), 1);
    const std::size_t thread_count = std::max<std::size_t>(
        1, std::min(grid.rectangles.size(),
                    requested_threads == 0 ? hardware_threads
                                           : requested_threads));

    const auto start = std::chrono::steady_clock::now();
    std::vector<ThreadResult> thread_results(thread_count);
    std::vector<std::exception_ptr> worker_errors(thread_count);
    std::vector<std::thread> workers;
    workers.reserve(thread_count);

    const std::size_t base_range_size = grid.rectangles.size() / thread_count;
    const std::size_t longer_range_count =
        grid.rectangles.size() % thread_count;
    const auto run_range = [&](std::size_t thread_id) noexcept {
        try {
            const std::size_t begin = thread_id * base_range_size +
                                      std::min(thread_id, longer_range_count);
            const std::size_t end =
                begin + base_range_size +
                (thread_id < longer_range_count ? 1 : 0);
            thread_results[thread_id] = checkRange(grid, spacing, begin, end);
        } catch (...) {
            worker_errors[thread_id] = std::current_exception();
        }
    };
    const auto join_workers = [&] {
        for (std::thread& worker : workers) {
            worker.join();
        }
    };

    // Avoid thread-creation overhead for the serial reference path. Parallel
    // workers build results locally and publish once, preventing false sharing
    // on the adjacent ThreadResult objects during candidate traversal.
    if (thread_count == 1) {
        run_range(0);
    } else {
        try {
            for (std::size_t thread_id = 0; thread_id < thread_count;
                 ++thread_id) {
                workers.emplace_back(run_range, thread_id);
            }
        } catch (...) {
            join_workers();
            throw;
        }
        join_workers();
    }
    for (const std::exception_ptr& worker_error : worker_errors) {
        if (worker_error) {
            std::rethrow_exception(worker_error);
        }
    }

    CpuCheckResult result{};
    result.thread_count = thread_count;
    std::size_t violation_count = 0;
    for (const ThreadResult& thread_result : thread_results) {
        violation_count += thread_result.violations.size();
        result.candidate_pairs += thread_result.candidate_pairs;
    }
    result.violations.reserve(violation_count);
    for (ThreadResult& thread_result : thread_results) {
        result.violations.insert(result.violations.end(),
                                 thread_result.violations.begin(),
                                 thread_result.violations.end());
    }
    const auto stop = std::chrono::steady_clock::now();
    result.milliseconds =
        std::chrono::duration<double, std::milli>(stop - start).count();

    // Sorting is needed only for deterministic cross-implementation validation,
    // so it is deliberately outside the algorithm timing above.
    std::sort(result.violations.begin(), result.violations.end());
    return result;
}

}  // namespace gpu_drc
