#include "gpu_drc/cpu_checker.hpp"
#include "gpu_drc/geometry.hpp"
#include "gpu_drc/gpu_checker.hpp"
#include "gpu_drc/result_validation.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace {

class CommandLineError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

template <typename T>
T parsePositive(const char* text, const char* name) {
    const std::string_view input{text};
    T value{};
    const auto parsed =
        std::from_chars(input.data(), input.data() + input.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size() ||
        value <= T{0}) {
        throw CommandLineError(std::string(name) +
                               " must be a positive integer");
    }
    return value;
}

void printUsage(const char* program) {
    std::cerr << "Usage:\n"
              << "  " << program
              << " [rectangle_count] [spacing] [repetitions] [threads] [seed]"
                 " [--naive]\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 7) {
            printUsage(argv[0]);
            return EXIT_FAILURE;
        }

        const std::size_t rectangle_count =
            argc > 1 ? parsePositive<std::size_t>(argv[1], "rectangle_count")
                     : 1'000'000;
        const std::int32_t spacing =
            argc > 2 ? parsePositive<std::int32_t>(argv[2], "spacing") : 5;
        const int repetitions =
            argc > 3 ? parsePositive<int>(argv[3], "repetitions") : 20;
        const std::size_t default_threads = std::max<unsigned int>(
            1, std::min(std::thread::hardware_concurrency(), 16U));
        const std::size_t threads =
            argc > 4 ? parsePositive<std::size_t>(argv[4], "threads")
                     : default_threads;
        const std::uint32_t seed =
            argc > 5 ? parsePositive<std::uint32_t>(argv[5], "seed") : 42;
        const bool include_naive = argc > 6;
        if (include_naive && std::string_view(argv[6]) != "--naive") {
            throw CommandLineError(
                "the optional sixth argument must be --naive");
        }

        const auto generation_start = std::chrono::steady_clock::now();
        const gpu_drc::Layout layout =
            gpu_drc::generateLayout(rectangle_count, seed);
        const auto generation_stop = std::chrono::steady_clock::now();
        const double generation_ms =
            std::chrono::duration<double, std::milli>(generation_stop -
                                                       generation_start)
                .count();

        const auto grid_start = std::chrono::steady_clock::now();
        const gpu_drc::SpatialGrid grid =
            gpu_drc::buildSpatialGrid(layout, spacing);
        const auto grid_stop = std::chrono::steady_clock::now();
        const double grid_ms =
            std::chrono::duration<double, std::milli>(grid_stop - grid_start)
                .count();

        const gpu_drc::CpuCheckResult cpu_single = gpu_drc::checkCpuParallel(
            grid, spacing, 1);
        std::optional<gpu_drc::CpuCheckResult> cpu_parallel;
        if (threads > 1) {
            cpu_parallel.emplace(gpu_drc::checkCpuParallel(
                grid, spacing, threads));
        }
        const gpu_drc::GpuPipelineComparison gpu_pipelines =
            gpu_drc::compareGpuPipelines(layout, spacing, repetitions,
                                         include_naive);
        const gpu_drc::GpuCheckResult& gpu = gpu_pipelines.two_pass;
        const gpu_drc::GpuCheckResult& warp_append =
            gpu_pipelines.warp_append;
        if (cpu_parallel) {
            gpu_drc::requireEqualViolations(
                cpu_single.violations, cpu_parallel->violations,
                "parallel CPU checker");
        }
        gpu_drc::requireEqualViolations(cpu_single.violations, gpu.violations,
                                        "GPU checker");
        gpu_drc::requireEqualViolations(
            cpu_single.violations, warp_append.violations,
            "warp-append GPU checker");
        if (gpu_pipelines.naive_all_pairs) {
            gpu_drc::requireEqualViolations(
                cpu_single.violations,
                gpu_pipelines.naive_all_pairs->violations,
                "naive all-pairs GPU checker");
        }
        if (gpu_pipelines.candidate_pair_capacity !=
            cpu_single.candidate_pairs) {
            throw std::runtime_error(
                "GPU-built candidate count differs from the CPU grid");
        }
        if (gpu_pipelines.cell_size != grid.cell_size ||
            gpu_pipelines.columns != grid.columns ||
            gpu_pipelines.rows != grid.rows) {
            throw std::runtime_error(
                "GPU-built grid dimensions differ from the CPU grid");
        }

        const long double all_pairs =
            static_cast<long double>(rectangle_count) *
            (rectangle_count - 1) / 2.0L;
        const long double retained_percent =
            all_pairs == 0.0L
                ? 0.0L
                : 100.0L * cpu_single.candidate_pairs / all_pairs;
        const double single_compute_speedup =
            cpu_single.milliseconds / gpu.compute_milliseconds;
        const double cpu_single_pipeline_milliseconds =
            grid_ms + cpu_single.milliseconds;
        const double single_end_to_end_speedup =
            cpu_single_pipeline_milliseconds / gpu.pipeline_milliseconds;
        const double append_vs_two_pass =
            gpu.compute_milliseconds / warp_append.compute_milliseconds;

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "cuDRC-mini: GPU minimum-spacing verification\n";
        std::cout << "GPU:                   " << gpu.device_name << '\n';
        std::cout << "Layout:                " << rectangle_count
                  << " rectangles in " << layout.width << " x " << layout.height
                  << " units\n";
        std::cout << "Rule:                  edge spacing >= " << spacing
                  << " units\n";
        std::cout << "Spatial grid:          " << grid.columns << " x "
                  << grid.rows << " cells (" << grid.cell_size
                  << " units/cell)\n";
        std::cout << "Candidate pairs:       " << cpu_single.candidate_pairs
                  << " ("
                  << static_cast<double>(retained_percent)
                  << "% of all pairs)\n";
        std::cout << "Violations:            " << cpu_single.violations.size()
                  << '\n';
        std::cout << "Data generation (excluded): " << generation_ms
                  << " ms\n";
        std::cout << "\nCPU timings (CPU index construction uses one thread)\n";
        std::cout << "  Index construction (1t):       " << grid_ms
                  << " ms\n";
        std::cout << "  Check only (1t):               "
                  << cpu_single.milliseconds
                  << " ms\n";
        std::cout << "  Total, index 1t + check 1t:    "
                  << cpu_single_pipeline_milliseconds << " ms\n";
        if (cpu_parallel) {
            std::cout << "  Check only (" << cpu_parallel->thread_count
                      << "t):              " << cpu_parallel->milliseconds
                      << " ms\n";
            std::cout << "  Total, index 1t + check "
                      << cpu_parallel->thread_count << "t:   "
                      << grid_ms + cpu_parallel->milliseconds
                      << " ms\n";
        }
        std::cout << "\nGPU timings (spatial index constructed on the GPU)\n";
        std::cout << "  Host input validation:         "
                  << gpu.host_validation_milliseconds
                  << " ms\n";
        std::cout << "  Raw-rectangle upload:          "
                  << gpu.upload_milliseconds
                  << " ms\n";
        std::cout << "  Spatial-index construction:    "
                  << gpu.index_milliseconds
                  << " ms\n";
        std::cout << "  Two-pass check:                "
                  << gpu.compute_milliseconds
                  << " ms (average of " << gpu.repetitions << ")\n";
        std::cout << "  Warp-append check:              "
                  << warp_append.compute_milliseconds
                  << " ms (average of " << warp_append.repetitions << ")\n";
        if (gpu_pipelines.naive_all_pairs) {
            const gpu_drc::GpuCheckResult& naive =
                *gpu_pipelines.naive_all_pairs;
            std::cout << "  Naive all-pairs check:          "
                      << naive.compute_milliseconds
                      << " ms (average of " << naive.repetitions << ")\n";
            std::cout << "  Warp-append vs naive:           "
                      << naive.compute_milliseconds /
                             warp_append.compute_milliseconds
                      << "x faster\n";
        }
        std::cout << "  Warp-append vs two-pass:        " << append_vs_two_pass
                  << "x\n";
        std::cout << "  Warp-append capacity:           "
                  << gpu_pipelines.candidate_pair_capacity *
                         sizeof(gpu_drc::Violation) /
                         (1024.0 * 1024.0)
                  << " MiB\n";
        std::cout << "  Two-pass workspace:             "
                  << gpu.workspace_bytes / (1024.0 * 1024.0)
                  << " MiB\n";
        std::cout << "  Warp-append workspace:          "
                  << warp_append.workspace_bytes / (1024.0 * 1024.0)
                  << " MiB\n";
        std::cout << "  Index construction workspace:   "
                  << gpu.index_workspace_bytes / (1024.0 * 1024.0)
                  << " MiB\n";
        if (gpu_pipelines.naive_all_pairs) {
            std::cout << "  Naive workspace:                "
                      << gpu_pipelines.naive_all_pairs->workspace_bytes /
                             (1024.0 * 1024.0)
                      << " MiB\n";
        }
        std::cout << "  Two-pass result download:       "
                  << gpu.download_milliseconds
                  << " ms\n";
        std::cout << "  Warp-append result download:    "
                  << warp_append.download_milliseconds
                  << " ms\n";
        if (gpu_pipelines.naive_all_pairs) {
            std::cout << "  Naive result download:          "
                      << gpu_pipelines.naive_all_pairs->download_milliseconds
                      << " ms\n";
        }
        std::cout << "  Measured total, two-pass:       "
                  << gpu.pipeline_milliseconds
                  << " ms\n";
        std::cout << "  Measured total, warp-append:    "
                  << warp_append.pipeline_milliseconds
                  << " ms\n";
        if (gpu_pipelines.naive_all_pairs) {
            std::cout << "  Measured total, naive:          "
                      << gpu_pipelines.naive_all_pairs->pipeline_milliseconds
                      << " ms\n";
        }
        std::cout << "\nSpeedups (like-for-like timing boundaries)\n";
        std::cout << "  Check only, two-pass vs CPU 1t: "
                  << single_compute_speedup
                  << "x\n";
        std::cout << "  Total, two-pass vs CPU 1t:      "
                  << single_end_to_end_speedup << "x\n";
        std::cout << "  Check only, append vs CPU 1t:   "
                  << cpu_single.milliseconds /
                         warp_append.compute_milliseconds
                  << "x\n";
        std::cout << "  Total, append vs CPU 1t:        "
                  << cpu_single_pipeline_milliseconds /
                         warp_append.pipeline_milliseconds
                  << "x\n";
        if (cpu_parallel) {
            std::cout << "  Check only, two-pass vs CPU "
                      << cpu_parallel->thread_count << "t: "
                      << cpu_parallel->milliseconds / gpu.compute_milliseconds
                      << "x\n";
            std::cout << "  Total, two-pass vs CPU "
                      << cpu_parallel->thread_count << "t:      "
                      << (grid_ms + cpu_parallel->milliseconds) /
                             gpu.pipeline_milliseconds
                      << "x\n";
            std::cout << "  Check only, append vs CPU "
                      << cpu_parallel->thread_count << "t:  "
                      << cpu_parallel->milliseconds /
                             warp_append.compute_milliseconds
                      << "x\n";
            std::cout << "  Total, append vs CPU "
                      << cpu_parallel->thread_count << "t:       "
                      << (grid_ms + cpu_parallel->milliseconds) /
                             warp_append.pipeline_milliseconds
                      << "x\n";
        }
        std::cout << "\nValidation: PASS (grid metadata, candidate count, and exact "
                     "pair sets match)\n";
        return EXIT_SUCCESS;
    } catch (const CommandLineError& error) {
        std::cerr << "Error: " << error.what() << '\n';
        printUsage(argv[0]);
        return EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
