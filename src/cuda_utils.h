#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(expr)                                                       \
  do {                                                                         \
    cudaError_t _err = (expr);                                                 \
    if (_err != cudaSuccess) {                                                 \
      throw std::runtime_error(std::string("CUDA error: ") +                   \
                               cudaGetErrorString(_err) +                      \
                               " at " + __FILE__ + ":" +                       \
                               std::to_string(__LINE__));                      \
    }                                                                          \
  } while (0)

#define CUDA_KERNEL_CHECK()                                                    \
  do {                                                                         \
    CUDA_CHECK(cudaGetLastError());                                            \
  } while (0)

struct CudaEventTimer {
  cudaEvent_t start{};
  cudaEvent_t stop{};

  CudaEventTimer() {
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
  }
  ~CudaEventTimer() {
    // Destructors must not throw.
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }

  void record_start(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(start, s)); }
  void record_stop(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(stop, s)); }

  float elapsed_ms() {
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
  }
};

