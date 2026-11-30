// 两个扩展模块（storage 的 runtime 与 ops/cuda 的 kernels）的共享声明。
//
// 关键：stream 的所有权在 runtime 模块（它持有 g_stream 等全局状态）。
// kernels 模块通过 C ABI `mt_current_stream()` 取得同一个 stream，
// 从而拆成两个 .so 后仍然是「单 stream、单进程单例」。
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "meta.h"

// 由 storage 的 runtime .so 以 C linkage 导出；kernels .so 链接它。
extern "C" cudaStream_t mt_current_stream();

inline void mt_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::string msg = std::string(what) + ": " + cudaGetErrorString(err);
    cudaGetLastError();
    throw std::runtime_error(msg);
  }
}

inline TensorMeta make_meta(const std::vector<int>& shape,
                            const std::vector<int>& strides) {
  if (shape.size() != strides.size()) {
    throw std::runtime_error("shape and strides must have the same length");
  }
  if (shape.size() > MT_MAX_DIMS) {
    throw std::runtime_error("tensor rank exceeds MT_MAX_DIMS");
  }
  TensorMeta meta{};
  meta.ndim = static_cast<int32_t>(shape.size());
  for (int i = 0; i < meta.ndim; ++i) {
    meta.shape[i] = static_cast<int32_t>(shape[i]);
    meta.strides[i] = static_cast<int32_t>(strides[i]);
  }
  return meta;
}
