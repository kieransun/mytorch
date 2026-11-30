#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "common.cuh"

__global__ void mt_softmax_fw_kernel(float* out, const float* x, int n_cols,
                                     int mask_future) {
  const int64_t row = blockIdx.x;
  const float* xr = x + row * n_cols;
  float* orow = out + row * n_cols;
  const int causal_row = mask_future ? static_cast<int>(row % n_cols) : n_cols;

  float mx = -INFINITY;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    if (i <= causal_row) mx = fmaxf(mx, xr[i]);
  }
  mx = mt_block_reduce(mx, true);

  float s = 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    const float v = (i > causal_row) ? 0.0f : __expf(xr[i] - mx);
    orow[i] = v;
    s += v;
  }
  s = mt_block_reduce(s, false);

  const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    orow[i] *= inv;
  }
}

__global__ void mt_softmax_bw_kernel(float* dx, const float* y, const float* g,
                                     int n_cols) {
  const int64_t row = blockIdx.x;
  const float* yr = y + row * n_cols;
  const float* gr = g + row * n_cols;
  float* dr = dx + row * n_cols;

  float s = 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    s += gr[i] * yr[i];
  }
  s = mt_block_reduce(s, false);

  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    dr[i] = yr[i] * (gr[i] - s);
  }
}

void launch_softmax_fw(float* out, const float* x, int64_t rows, int64_t n_cols,
                       int mask_future, cudaStream_t stream) {
  if (rows <= 0 || n_cols <= 0) return;
  if (n_cols > 2147483647) throw std::runtime_error("softmax n_cols exceeds int32");
  mt_softmax_fw_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
      out, x, static_cast<int>(n_cols), mask_future ? 1 : 0);
  mt_check_launch("softmax_fw");
}

void launch_softmax_bw(float* dx, const float* y, const float* g, int64_t rows,
                       int64_t n_cols, cudaStream_t stream) {
  if (rows <= 0 || n_cols <= 0) return;
  if (n_cols > 2147483647) throw std::runtime_error("softmax n_cols exceeds int32");
  mt_softmax_bw_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
      dx, y, g, static_cast<int>(n_cols));
  mt_check_launch("softmax_bw");
}
