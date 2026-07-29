#pragma once

#include "gpu_drc/geometry.hpp"
#include "gpu_drc/spatial_query.hpp"

#include "cuda_utils.cuh"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace gpu_drc::cuda_detail {

struct GridShape {
    std::int32_t cell_size = 0;
    std::int32_t columns = 0;
    std::int32_t rows = 0;
};

struct GridBuildMetrics {
    double host_validation_milliseconds = 0.0;
    double upload_milliseconds = 0.0;
    double index_milliseconds = 0.0;
    std::size_t workspace_bytes = 0;
};

// Owning device representation shared by the checker pipelines. The named
// factories below distinguish GPU index construction from host-grid upload.
class DeviceSpatialGrid {
public:
    DeviceSpatialGrid(const DeviceSpatialGrid&) = delete;
    DeviceSpatialGrid& operator=(const DeviceSpatialGrid&) = delete;
    DeviceSpatialGrid(DeviceSpatialGrid&&) = delete;
    DeviceSpatialGrid& operator=(DeviceSpatialGrid&&) = delete;
    ~DeviceSpatialGrid() = default;

    std::uint32_t rectangleCount() const;
    std::uint64_t candidatePairCapacity() const;
    SpatialGridView view() const;

    const Rectangle* rectangles() const;
    const std::uint32_t* originalIds() const;
    cudaStream_t stream() const;
    const std::string& deviceName() const;
    const GridShape& shape() const;
    const GridBuildMetrics& buildMetrics() const;

private:
    friend std::unique_ptr<DeviceSpatialGrid> uploadDeviceGrid(
        const SpatialGrid& grid,
        std::int32_t spacing,
        int repetitions);
    friend std::unique_ptr<DeviceSpatialGrid> buildDeviceGrid(
        const Layout& layout,
        std::int32_t spacing,
        int repetitions);

    DeviceSpatialGrid(const SpatialGrid& grid,
                      std::uint64_t candidate_pair_capacity);
    DeviceSpatialGrid(const Layout& layout,
                      std::int32_t spacing,
                      double validation_milliseconds);

    std::uint32_t rectangle_count_ = 0;
    std::uint64_t candidate_pair_capacity_ = 0;
    GridShape shape_;
    GridBuildMetrics build_metrics_;
    Stream stream_;
    DeviceBuffer<Rectangle> rectangles_;
    DeviceBuffer<std::uint32_t> cell_offsets_;
    DeviceBuffer<CellCoordinate> rectangle_cells_;
    DeviceBuffer<std::uint32_t> original_ids_;
    std::string device_name_;
};

std::unique_ptr<DeviceSpatialGrid> uploadDeviceGrid(
    const SpatialGrid& grid,
    std::int32_t spacing,
    int repetitions);

std::unique_ptr<DeviceSpatialGrid> buildDeviceGrid(
    const Layout& layout,
    std::int32_t spacing,
    int repetitions);

}  // namespace gpu_drc::cuda_detail
