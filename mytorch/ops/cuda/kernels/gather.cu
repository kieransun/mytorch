#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "common.cuh"

__global__ void mt_gather_kernel(float* out, const float* weight, const float* ids,
                                 int64_t n_ids, int64_t rows, int64_t dim) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = n_ids * dim;
  if (i >= total) return;
  const int64_t row = i / dim;
  const int64_t col = i - row * dim;
  const int64_t idx = mt_clamp_index(ids[row], rows);
  out[i] = weight[idx * dim + col];
}

__global__ void mt_scatter_add_kernel(float* dw, const float* ids, const float* grad,
                                      int64_t n_ids, int64_t rows, int64_t dim) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = n_ids * dim;
  if (i >= total) return;
  const int64_t row = i / dim;
  const int64_t col = i - row * dim;
  const int64_t idx = mt_clamp_index(ids[row], rows);
  atomicAdd(dw + idx * dim + col, grad[i]);
}

void launch_gather(float* out, const float* weight, const float* ids, int64_t n_ids,
                   int64_t rows, int64_t dim, cudaStream_t stream) {
  if (n_ids <= 0 || dim <= 0) return;
  mt_gather_kernel<<<mt_blocks(n_ids * dim), 256, 0, stream>>>(out, weight, ids, n_ids,
                                                               rows, dim);
  mt_check_launch("gather");
}

void launch_scatter_add(float* dw, const float* ids, const float* grad, int64_t n_ids,
                        int64_t rows, int64_t dim, cudaStream_t stream) {
  if (n_ids <= 0 || dim <= 0) return;
  mt_scatter_add_kernel<<<mt_blocks(n_ids * dim), 256, 0, stream>>>(dw, ids, grad, n_ids,
                                                                    rows, dim);
  mt_check_launch("scatter_add");
}
