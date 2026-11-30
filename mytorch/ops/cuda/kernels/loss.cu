#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "common.cuh"
__global__ void mt_ce_fw_kernel(float* loss, const float* logits, const float* targets,
                                const float* weights, const float* denom, int64_t rows,
                                int64_t cols, float scale) {
  const int64_t row = blockIdx.x;
  const float* xr = logits + row * cols;

  float mx = -INFINITY;
  for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) mx = fmaxf(mx, xr[i]);
  mx = mt_block_reduce(mx, true);

  float sum = 0.0f;
  for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) sum += __expf(xr[i] - mx);
  sum = mt_block_reduce(sum, false);

  if (threadIdx.x == 0) {
    const int64_t target = mt_clamp_index(targets[row], cols);
    const float lse = mx + __logf(sum);
    const float w = (weights != nullptr) ? weights[row] : 1.0f;
    const float norm = (denom != nullptr && denom[0] > 0.0f) ? (1.0f / denom[0]) : scale;
    atomicAdd(loss, (lse - xr[target]) * w * norm);
  }
}

__global__ void mt_ce_bw_kernel(float* dx, const float* logits, const float* targets,
                                const float* weights, const float* denom, int64_t rows,
                                int64_t cols, float scale) {
  const int64_t row = blockIdx.x;
  const float* xr = logits + row * cols;
  float* dr = dx + row * cols;

  float mx = -INFINITY;
  for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) mx = fmaxf(mx, xr[i]);
  mx = mt_block_reduce(mx, true);

  float sum = 0.0f;
  for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) sum += __expf(xr[i] - mx);
  sum = mt_block_reduce(sum, false);

  const int64_t target = mt_clamp_index(targets[row], cols);
  const float inv = 1.0f / sum;
  const float w = (weights != nullptr) ? weights[row] : 1.0f;
  const float norm = (denom != nullptr && denom[0] > 0.0f) ? (1.0f / denom[0]) : scale;
  const float row_scale = w * norm;
  for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) {
    float g = __expf(xr[i] - mx) * inv;
    if (i == target) g -= 1.0f;
    dr[i] = g * row_scale;
  }
}

void launch_ce_fw(float* loss, const float* logits, const float* targets,
                  const float* weights, const float* denom, int64_t rows, int64_t cols,
                  float scale, cudaStream_t stream) {
  cudaError_t err = cudaMemsetAsync(loss, 0, sizeof(float), stream);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("memset(ce): ") + cudaGetErrorString(err));
  }
  if (rows <= 0 || cols <= 0) return;
  if (cols > 2147483647) throw std::runtime_error("ce cols exceed int32");
  mt_ce_fw_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
      loss, logits, targets, weights, denom, rows, cols, scale);
  mt_check_launch("ce_fw");
}

void launch_ce_bw(float* dx, const float* logits, const float* targets,
                  const float* weights, const float* denom, int64_t rows, int64_t cols,
                  float scale, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  if (cols > 2147483647) throw std::runtime_error("ce cols exceed int32");
  mt_ce_bw_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
      dx, logits, targets, weights, denom, rows, cols, scale);
  mt_check_launch("ce_bw");
}
