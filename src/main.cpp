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
              << " [rectangle_count] [spacing] [repetitions] [threads] [seed]\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 6) {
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
            gpu_drc::compareGpuPipelines(grid, spacing, repetitions);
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
        if (gpu_pipelines.candidate_pair_capacity !=
            cpu_single.candidate_pairs) {
            throw std::runtime_error(
                "warp-append capacity differs from CPU candidate count");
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
        const double single_transfer_inclusive_speedup =
            cpu_single.milliseconds / gpu.pipeline_milliseconds;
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
        std::cout << "Data generation:       " << generation_ms << " ms\n";
        std::cout << "Spatial-index build:   " << grid_ms << " ms\n";
        std::cout << "CPU check (1 thread):  " << cpu_single.milliseconds
                  << " ms\n";
        if (cpu_parallel) {
            std::cout << "CPU check (" << cpu_parallel->thread_count
                      << " threads): " << cpu_parallel->milliseconds
                      << " ms\n";
        }
        std::cout << "GPU host staging:      " << gpu.staging_milliseconds
                  << " ms\n";
        std::cout << "GPU upload (pinned):   " << gpu.upload_milliseconds
                  << " ms\n";
        std::cout << "GPU two-pass compute:  " << gpu.compute_milliseconds
                  << " ms (average of " << gpu.repetitions << ")\n";
        std::cout << "GPU warp-append:       "
                  << warp_append.compute_milliseconds
                  << " ms (average of " << warp_append.repetitions << ")\n";
        std::cout << "Append vs two-pass:    " << append_vs_two_pass
                  << "x\n";
        std::cout << "Append capacity:       "
                  << gpu_pipelines.candidate_pair_capacity *
                         sizeof(gpu_drc::Violation) /
                         (1024.0 * 1024.0)
                  << " MiB\n";
        std::cout << "Two-pass workspace:    "
                  << gpu.workspace_bytes / (1024.0 * 1024.0)
                  << " MiB\n";
        std::cout << "Append workspace:      "
                  << warp_append.workspace_bytes / (1024.0 * 1024.0)
                  << " MiB\n";
        std::cout << "GPU result download:   "
                  << warp_append.download_milliseconds
                  << " ms\n";
        std::cout << "GPU staged two-pass:   " << gpu.pipeline_milliseconds
                  << " ms\n";
        std::cout << "GPU staged append:     "
                  << warp_append.pipeline_milliseconds
                  << " ms\n";
        std::cout << "Vs 1 CPU (two-pass):   " << single_compute_speedup
                  << "x\n";
        std::cout << "Vs 1 CPU (2p staged):  "
                  << single_transfer_inclusive_speedup << "x\n";
        std::cout << "Vs 1 CPU (append):     "
                  << cpu_single.milliseconds /
                         warp_append.compute_milliseconds
                  << "x\n";
        if (cpu_parallel) {
            std::cout << "Vs " << cpu_parallel->thread_count
                      << " CPU threads (compute): "
                      << cpu_parallel->milliseconds / gpu.compute_milliseconds
                      << "x\n";
            std::cout << "Vs " << cpu_parallel->thread_count
                      << " CPU threads (+transfers): "
                      << cpu_parallel->milliseconds / gpu.pipeline_milliseconds
                      << "x\n";
        }
        std::cout << "Validation:            PASS (exact pair-set match)\n";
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
