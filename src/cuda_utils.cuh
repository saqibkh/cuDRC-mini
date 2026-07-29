#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace gpu_drc::cuda_detail {

// CUDA's 64-bit atomicAdd overload uses unsigned long long explicitly.
using DeviceCounter64 = unsigned long long;
static_assert(sizeof(DeviceCounter64) == 8);

inline constexpr std::uint32_t kThreadsPerBlock = 256;

inline std::uint32_t blocksFor(std::uint64_t item_count) {
    if (item_count == 0) {
        return 0;
    }
    return static_cast<std::uint32_t>(
        1 + (item_count - 1) / kThreadsPerBlock);
}

__device__ inline std::uint64_t globalThreadIndex() {
    return static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

inline void checkCuda(cudaError_t error,
                      const char* expression,
                      const char* file,
                      int line) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA failure at ") + file + ":" +
                                 std::to_string(line) + " for " + expression +
                                 ": " + cudaGetErrorString(error));
    }
}

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;

    explicit DeviceBuffer(std::size_t count) {
        if (count == 0) {
            return;
        }
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("CUDA allocation size overflow");
        }
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&pointer_),
                             count * sizeof(T)),
                  "cudaMalloc", __FILE__, __LINE__);
        count_ = count;
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : pointer_(std::exchange(other.pointer_, nullptr)),
          count_(std::exchange(other.count_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            pointer_ = std::exchange(other.pointer_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    ~DeviceBuffer() { release(); }

    T* get() noexcept { return pointer_; }
    const T* get() const noexcept { return pointer_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return count_ * sizeof(T); }

private:
    void release() noexcept {
        if (pointer_ != nullptr) {
            cudaFree(pointer_);
            pointer_ = nullptr;
            count_ = 0;
        }
    }

    T* pointer_ = nullptr;
    std::size_t count_ = 0;
};

class Stream {
public:
    Stream() {
        checkCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags", __FILE__, __LINE__);
    }

    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() { cudaStreamDestroy(stream_); }

    cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

class Event {
public:
    Event() {
        checkCuda(cudaEventCreate(&event_), "cudaEventCreate", __FILE__,
                  __LINE__);
    }

    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { cudaEventDestroy(event_); }

    cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

}  // namespace gpu_drc::cuda_detail

#define GPU_DRC_CUDA_CHECK(expression)                                      \
    ::gpu_drc::cuda_detail::checkCuda((expression), #expression, __FILE__, \
                                      __LINE__)

#define GPU_DRC_CUDA_CHECK_KERNEL(kernel_name)                         \
    ::gpu_drc::cuda_detail::checkCuda(cudaGetLastError(), kernel_name, \
                                      __FILE__, __LINE__)
