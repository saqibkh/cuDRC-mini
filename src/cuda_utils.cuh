#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace gpu_drc::cuda_detail {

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
    explicit DeviceBuffer(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("CUDA allocation size overflow");
        }
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&pointer_),
                             count * sizeof(T)),
                  "cudaMalloc", __FILE__, __LINE__);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() {
        if (pointer_ != nullptr) {
            cudaFree(pointer_);
        }
    }

    T* get() const { return pointer_; }

private:
    T* pointer_ = nullptr;
};

template <typename T>
class PinnedBuffer {
public:
    explicit PinnedBuffer(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("pinned allocation size overflow");
        }
        checkCuda(cudaMallocHost(reinterpret_cast<void**>(&pointer_),
                                 count * sizeof(T)),
                  "cudaMallocHost", __FILE__, __LINE__);
    }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    ~PinnedBuffer() {
        if (pointer_ != nullptr) {
            cudaFreeHost(pointer_);
        }
    }

    T* get() const { return pointer_; }

private:
    T* pointer_ = nullptr;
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

    operator cudaStream_t() const { return stream_; }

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

    operator cudaEvent_t() const { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

}  // namespace gpu_drc::cuda_detail

#define GPU_DRC_CUDA_CHECK(expression)                                      \
    ::gpu_drc::cuda_detail::checkCuda((expression), #expression, __FILE__, \
                                      __LINE__)
