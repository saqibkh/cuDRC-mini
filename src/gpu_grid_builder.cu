#include "device_grid.cuh"
#include "gpu_grid_kernels.cuh"

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace gpu_drc::cuda_detail {
namespace {

static_assert(std::is_trivially_copyable_v<Rectangle>);
static_assert(sizeof(Rectangle) == 16 && alignof(Rectangle) == 16);
static_assert(std::is_trivially_copyable_v<CellCoordinate>);
static_assert(sizeof(CellCoordinate) == 8 && alignof(CellCoordinate) == 8);
static_assert(std::is_trivially_copyable_v<Violation>);

using grid_kernels::enqueueCellEndMarking;
using grid_kernels::enqueueCellKeyComputation;
using grid_kernels::enqueueCellPopulationAndCandidateCount;
using grid_kernels::enqueueMaximumExtentReduction;
using grid_kernels::enqueueOrderedRectangleGather;

struct MaxUint32 {
    GPU_DRC_HOST_DEVICE std::uint32_t operator()(std::uint32_t first,
                                                 std::uint32_t second) const {
        return first > second ? first : second;
    }
};

int radixBitsForCells(std::uint32_t cell_count) {
    std::uint32_t maximum_cell = cell_count - 1;
    int bits = 0;
    do {
        ++bits;
        maximum_cell >>= 1;
    } while (maximum_cell != 0);
    return bits;
}

void validateInput(const SpatialGrid& grid,
                   std::int32_t spacing,
                   int repetitions) {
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

double validateInput(const Layout& layout,
                     std::int32_t spacing,
                     int repetitions) {
    const auto validation_start = std::chrono::steady_clock::now();
    if (layout.width <= 0 || layout.height <= 0 ||
        layout.rectangles.empty() || spacing <= 0 || repetitions <= 0) {
        throw std::invalid_argument(
            "GPU checker requires positive layout dimensions, data, spacing, "
            "and repetitions");
    }
    if (layout.rectangles.size() >
        std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error(
            "GPU checker supports at most 2^32-1 rectangles");
    }
    for (const Rectangle& rectangle : layout.rectangles) {
        if (rectangle.x_min < 0 || rectangle.y_min < 0 ||
            rectangle.x_min >= rectangle.x_max ||
            rectangle.y_min >= rectangle.y_max ||
            rectangle.x_max > layout.width ||
            rectangle.y_max > layout.height) {
            throw std::invalid_argument("rectangle lies outside the layout");
        }
    }
    const auto validation_stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(validation_stop -
                                                      validation_start)
        .count();
}

std::string currentDeviceName() {
    int device = 0;
    GPU_DRC_CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp properties{};
    GPU_DRC_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    return properties.name;
}

template <typename Operation>
double measureHostMilliseconds(Operation operation) {
    const auto start = std::chrono::steady_clock::now();
    operation();
    const auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

template <typename T>
void copyToDevice(DeviceBuffer<T>& destination,
                  const std::vector<T>& source) {
    GPU_DRC_CUDA_CHECK(cudaMemcpy(destination.get(), source.data(),
                                  destination.bytes(),
                                  cudaMemcpyHostToDevice));
}

GridShape deriveGridShape(const Layout& layout,
                          std::int32_t maximum_extent,
                          std::int32_t spacing) {
    const std::int64_t cell_size =
        static_cast<std::int64_t>(maximum_extent) + spacing;
    if (cell_size > std::numeric_limits<std::int32_t>::max()) {
        throw std::overflow_error("spatial-grid cell size exceeds int32");
    }

    GridShape shape{};
    shape.cell_size = static_cast<std::int32_t>(cell_size);
    shape.columns = static_cast<std::int32_t>(
        (static_cast<std::int64_t>(layout.width) + shape.cell_size - 1) /
        shape.cell_size);
    shape.rows = static_cast<std::int32_t>(
        (static_cast<std::int64_t>(layout.height) + shape.cell_size - 1) /
        shape.cell_size);
    return shape;
}

std::uint32_t checkedCellCount(const GridShape& shape) {
    const std::uint64_t cell_count =
        static_cast<std::uint64_t>(shape.columns) * shape.rows;
    if (cell_count >= std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("spatial grid has too many cells");
    }
    return static_cast<std::uint32_t>(cell_count);
}

std::int32_t findMaximumExtent(const Rectangle* rectangles,
                               std::uint32_t rectangle_count,
                               cudaStream_t stream) {
    DeviceBuffer<std::int32_t> device_maximum_extent(1);
    GPU_DRC_CUDA_CHECK(cudaMemsetAsync(
        device_maximum_extent.get(), 0, device_maximum_extent.bytes(), stream));
    enqueueMaximumExtentReduction(rectangles, rectangle_count,
                                  device_maximum_extent.get(), stream);

    std::int32_t maximum_extent = 0;
    GPU_DRC_CUDA_CHECK(cudaMemcpyAsync(
        &maximum_extent, device_maximum_extent.get(), sizeof(maximum_extent),
        cudaMemcpyDeviceToHost, stream));
    GPU_DRC_CUDA_CHECK(cudaStreamSynchronize(stream));
    return maximum_extent;
}

struct MutableDeviceGridStorage {
    Rectangle* rectangles;
    std::uint32_t* cell_offsets;
    CellCoordinate* rectangle_cells;
    std::uint32_t* original_ids;
};

struct CubWorkspaceSizes {
    std::size_t offset_scan = 0;
    std::size_t candidate_reduce = 0;
    std::size_t cell_sort = 0;

    std::size_t allocationBytes() const {
        return std::max(
            {offset_scan, candidate_reduce, cell_sort, std::size_t{1}});
    }
};

// Owns only the temporary storage used while turning raw device rectangles
// into the persistent DeviceSpatialGrid representation.
class GridIndexBuilder {
public:
    GridIndexBuilder(std::uint32_t rectangle_count,
                     std::uint32_t cell_count,
                     MutableDeviceGridStorage output,
                     cudaStream_t stream)
        : rectangle_count_(rectangle_count),
          cell_count_(cell_count),
          output_(output),
          stream_(stream),
          source_cell_ids_(rectangle_count),
          sorted_cell_ids_(rectangle_count),
          source_original_ids_(rectangle_count),
          candidate_counts_(cell_count),
          candidate_total_(1),
          cell_key_bits_(radixBitsForCells(cell_count)) {
        queryCubWorkspace();
        cub_workspace_ =
            DeviceBuffer<unsigned char>(workspace_sizes_.allocationBytes());
    }

    std::uint64_t build(const Rectangle* source_rectangles,
                        const GridShape& shape) {
        assignAndSortRectangles(source_rectangles, shape);
        buildCellOffsets();
        finalizeOrderedGrid(source_rectangles, shape);
        return reduceAndDownloadCandidateCount();
    }

    std::size_t workspaceBytes() const {
        return source_cell_ids_.bytes() + sorted_cell_ids_.bytes() +
               source_original_ids_.bytes() + candidate_counts_.bytes() +
               candidate_total_.bytes() + cub_workspace_.bytes();
    }

private:
    void queryCubWorkspace() {
        GPU_DRC_CUDA_CHECK(cub::DeviceScan::InclusiveScan(
            nullptr, workspace_sizes_.offset_scan, output_.cell_offsets,
            output_.cell_offsets, MaxUint32{},
            static_cast<std::uint64_t>(cell_count_) + 1, stream_));
        GPU_DRC_CUDA_CHECK(cub::DeviceReduce::Sum(
            nullptr, workspace_sizes_.candidate_reduce,
            candidate_counts_.get(), candidate_total_.get(), cell_count_,
            stream_));
        GPU_DRC_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            nullptr, workspace_sizes_.cell_sort, source_cell_ids_.get(),
            sorted_cell_ids_.get(), source_original_ids_.get(),
            output_.original_ids, rectangle_count_, 0, cell_key_bits_,
            stream_));
    }

    void assignAndSortRectangles(const Rectangle* source_rectangles,
                                 const GridShape& shape) {
        enqueueCellKeyComputation(
            source_rectangles, rectangle_count_, shape.cell_size,
            shape.columns, shape.rows, source_cell_ids_.get(),
            source_original_ids_.get(), stream_);

        GPU_DRC_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            cub_workspace_.get(), workspace_sizes_.cell_sort,
            source_cell_ids_.get(), sorted_cell_ids_.get(),
            source_original_ids_.get(), output_.original_ids,
            rectangle_count_, 0, cell_key_bits_, stream_));
    }

    void buildCellOffsets() {
        const std::size_t offset_bytes =
            (static_cast<std::size_t>(cell_count_) + 1) *
            sizeof(std::uint32_t);
        GPU_DRC_CUDA_CHECK(cudaMemsetAsync(
            output_.cell_offsets, 0, offset_bytes, stream_));
        enqueueCellEndMarking(sorted_cell_ids_.get(), rectangle_count_,
                              output_.cell_offsets, stream_);

        // Run ends contain cumulative offsets for occupied cells. Inclusive
        // maximum propagates those offsets across any empty-cell runs.
        GPU_DRC_CUDA_CHECK(cub::DeviceScan::InclusiveScan(
            cub_workspace_.get(), workspace_sizes_.offset_scan,
            output_.cell_offsets, output_.cell_offsets, MaxUint32{},
            static_cast<std::uint64_t>(cell_count_) + 1, stream_));
    }

    void finalizeOrderedGrid(const Rectangle* source_rectangles,
                             const GridShape& shape) {
        enqueueCellPopulationAndCandidateCount(
            output_.cell_offsets, shape.columns, shape.rows, cell_count_,
            output_.rectangle_cells, candidate_counts_.get(), stream_);
        enqueueOrderedRectangleGather(
            source_rectangles, output_.original_ids, rectangle_count_,
            output_.rectangles, stream_);
    }

    std::uint64_t reduceAndDownloadCandidateCount() {
        GPU_DRC_CUDA_CHECK(cub::DeviceReduce::Sum(
            cub_workspace_.get(), workspace_sizes_.candidate_reduce,
            candidate_counts_.get(), candidate_total_.get(), cell_count_,
            stream_));

        DeviceCounter64 candidate_count = 0;
        GPU_DRC_CUDA_CHECK(cudaMemcpyAsync(
            &candidate_count, candidate_total_.get(), sizeof(candidate_count),
            cudaMemcpyDeviceToHost, stream_));
        GPU_DRC_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return candidate_count;
    }

    std::uint32_t rectangle_count_;
    std::uint32_t cell_count_;
    MutableDeviceGridStorage output_;
    cudaStream_t stream_;
    DeviceBuffer<std::uint32_t> source_cell_ids_;
    DeviceBuffer<std::uint32_t> sorted_cell_ids_;
    DeviceBuffer<std::uint32_t> source_original_ids_;
    DeviceBuffer<DeviceCounter64> candidate_counts_;
    DeviceBuffer<DeviceCounter64> candidate_total_;
    int cell_key_bits_;
    CubWorkspaceSizes workspace_sizes_;
    DeviceBuffer<unsigned char> cub_workspace_;
};

}  // namespace

DeviceSpatialGrid::DeviceSpatialGrid(
    const SpatialGrid& grid,
    std::uint64_t candidate_pair_capacity)
    : rectangle_count_(
          static_cast<std::uint32_t>(grid.rectangles.size())),
      candidate_pair_capacity_(candidate_pair_capacity),
      shape_{grid.cell_size, grid.columns, grid.rows},
      rectangles_(grid.rectangles.size()),
      cell_offsets_(grid.cell_offsets.size()),
      rectangle_cells_(grid.rectangle_cells.size()),
      original_ids_(grid.original_ids.size()),
      device_name_(currentDeviceName()) {
    build_metrics_.upload_milliseconds = measureHostMilliseconds([&] {
        copyToDevice(rectangles_, grid.rectangles);
        copyToDevice(cell_offsets_, grid.cell_offsets);
        copyToDevice(rectangle_cells_, grid.rectangle_cells);
        copyToDevice(original_ids_, grid.original_ids);
    });
}

DeviceSpatialGrid::DeviceSpatialGrid(const Layout& layout,
                                     std::int32_t spacing,
                                     double validation_milliseconds)
    : rectangle_count_(
          static_cast<std::uint32_t>(layout.rectangles.size())),
      device_name_(currentDeviceName()) {
    build_metrics_.host_validation_milliseconds = validation_milliseconds;

    DeviceBuffer<Rectangle> source_rectangles(layout.rectangles.size());
    build_metrics_.upload_milliseconds = measureHostMilliseconds([&] {
        copyToDevice(source_rectangles, layout.rectangles);
    });

    const auto index_start = std::chrono::steady_clock::now();
    const std::int32_t maximum_extent = findMaximumExtent(
        source_rectangles.get(), rectangle_count_, stream_.get());
    shape_ = deriveGridShape(layout, maximum_extent, spacing);
    const std::uint32_t cell_count = checkedCellCount(shape_);

    rectangles_ = DeviceBuffer<Rectangle>(layout.rectangles.size());
    cell_offsets_ = DeviceBuffer<std::uint32_t>(
        static_cast<std::size_t>(cell_count) + 1);
    rectangle_cells_ =
        DeviceBuffer<CellCoordinate>(layout.rectangles.size());
    original_ids_ =
        DeviceBuffer<std::uint32_t>(layout.rectangles.size());

    const MutableDeviceGridStorage output{
        rectangles_.get(), cell_offsets_.get(), rectangle_cells_.get(),
        original_ids_.get()};
    GridIndexBuilder index_builder(rectangle_count_, cell_count, output,
                                   stream_.get());
    candidate_pair_capacity_ =
        index_builder.build(source_rectangles.get(), shape_);

    const auto index_stop = std::chrono::steady_clock::now();
    build_metrics_.index_milliseconds =
        std::chrono::duration<double, std::milli>(index_stop - index_start)
            .count();
    build_metrics_.workspace_bytes =
        source_rectangles.bytes() +
        std::max(sizeof(std::int32_t), index_builder.workspaceBytes());
}

std::uint32_t DeviceSpatialGrid::rectangleCount() const {
    return rectangle_count_;
}

std::uint64_t DeviceSpatialGrid::candidatePairCapacity() const {
    return candidate_pair_capacity_;
}

SpatialGridView DeviceSpatialGrid::view() const {
    return SpatialGridView{shape_.columns, shape_.rows, cell_offsets_.get(),
                           rectangle_cells_.get()};
}

const Rectangle* DeviceSpatialGrid::rectangles() const {
    return rectangles_.get();
}

const std::uint32_t* DeviceSpatialGrid::originalIds() const {
    return original_ids_.get();
}

cudaStream_t DeviceSpatialGrid::stream() const {
    return stream_.get();
}

const std::string& DeviceSpatialGrid::deviceName() const {
    return device_name_;
}

const GridShape& DeviceSpatialGrid::shape() const {
    return shape_;
}

const GridBuildMetrics& DeviceSpatialGrid::buildMetrics() const {
    return build_metrics_;
}

std::unique_ptr<DeviceSpatialGrid> uploadDeviceGrid(
    const SpatialGrid& grid,
    std::int32_t spacing,
    int repetitions) {
    validateInput(grid, spacing, repetitions);
    const std::uint64_t candidate_pair_capacity = countCandidatePairs(grid);
    GPU_DRC_CUDA_CHECK(cudaSetDevice(0));
    return std::unique_ptr<DeviceSpatialGrid>(
        new DeviceSpatialGrid(grid, candidate_pair_capacity));
}

std::unique_ptr<DeviceSpatialGrid> buildDeviceGrid(
    const Layout& layout,
    std::int32_t spacing,
    int repetitions) {
    const double validation_milliseconds =
        validateInput(layout, spacing, repetitions);
    GPU_DRC_CUDA_CHECK(cudaSetDevice(0));
    return std::unique_ptr<DeviceSpatialGrid>(
        new DeviceSpatialGrid(layout, spacing, validation_milliseconds));
}

}  // namespace gpu_drc::cuda_detail
