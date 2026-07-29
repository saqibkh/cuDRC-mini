#pragma once

#if defined(__CUDACC__)
#define GPU_DRC_HOST_DEVICE __host__ __device__
#else
#define GPU_DRC_HOST_DEVICE
#endif
