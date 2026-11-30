#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "meta.h"


static void mt_check_launch(const char* name) {
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(err));
  }
}

static inline int mt_blocks(int64_t n) {
  constexpr int threads = 256;
  return static_cast<int>((n + threads - 1) / threads);
}

__inline__ __device__ float mt_block_reduce(float val, bool is_max) {
  __shared__ float partial[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(0xffffffffu, val, offset);
    val = is_max ? fmaxf(val, other) : (val + other);
  }
  if (lane == 0) {
    partial[warp] = val;
  }
  __syncthreads();
  const int warps = (blockDim.x + 31) >> 5;
  val = (threadIdx.x < warps) ? partial[threadIdx.x] : (is_max ? -INFINITY : 0.0f);
  if (warp == 0) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float other = __shfl_down_sync(0xffffffffu, val, offset);
      val = is_max ? fmaxf(val, other) : (val + other);
    }
  }

  __shared__ float result;
  if (threadIdx.x == 0) {
    result = val;
  }
  __syncthreads();
  return result;
}

__device__ __forceinline__ void mt_to_index(
    int64_t linear, const TensorMeta& meta, int* index) {
  for (int d = meta.ndim - 1; d >= 0; --d) {
    const int size = meta.shape[d];
    if (size > 0) {
      index[d] = static_cast<int>(linear % size);
      linear /= size;
    } else {
      index[d] = 0;
    }
  }
}

__device__ __forceinline__ int64_t mt_position(
    const TensorMeta& meta, const int* index) {
  int64_t position = 0;
  for (int d = 0; d < meta.ndim; ++d) {
    position += static_cast<int64_t>(index[d]) * meta.strides[d];
  }
  return position;
}

__device__ __forceinline__ int64_t mt_clamp_index(float raw, int64_t limit) {
  int64_t idx = static_cast<int64_t>(raw);
  if (idx < 0) {
    idx = 0;
  }
  if (idx >= limit) {
    idx = limit - 1;
  }
  return idx;
}
