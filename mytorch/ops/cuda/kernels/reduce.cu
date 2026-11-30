#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "common.cuh"

#include "meta.h"
__global__ void mt_reduce_all_kernel(float* out, const float* in, int64_t n) {
  float acc = 0.0f;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    acc += in[i];
  }
  acc = mt_block_reduce(acc, false);
  if (threadIdx.x == 0) {
    atomicAdd(out, acc);
  }
}

__global__ void mt_reduce_dim_kernel(float* out, TensorMeta out_meta, const float* in,
                                     TensorMeta in_meta, int dim, int64_t reduce_len) {
  const int64_t row = blockIdx.x;
  int index[MT_MAX_DIMS];
  mt_to_index(row, out_meta, index);

  int64_t base = 0;
  for (int d = 0; d < out_meta.ndim; ++d) {
    const int id = (d == dim) ? 0 : index[d];
    base += static_cast<int64_t>(id) * in_meta.strides[d];
  }

  const int64_t step = in_meta.strides[dim];
  float acc = 0.0f;
  for (int64_t k = threadIdx.x; k < reduce_len; k += blockDim.x) {
    acc += in[base + k * step];
  }
  acc = mt_block_reduce(acc, false);

  if (threadIdx.x == 0) {
    out[mt_position(out_meta, index)] = acc;
  }
}

__global__ void mt_argmax_kernel(float* out, const float* x, int64_t n_cols) {
  const int64_t row = blockIdx.x;
  const float* xr = x + row * n_cols;

  float mx = -INFINITY;
  for (int64_t i = threadIdx.x; i < n_cols; i += blockDim.x) {
    mx = fmaxf(mx, xr[i]);
  }
  mx = mt_block_reduce(mx, true);

  __shared__ int best;
  if (threadIdx.x == 0) {
    best = 0x7FFFFFFF;
  }
  __syncthreads();

  for (int64_t i = threadIdx.x; i < n_cols; i += blockDim.x) {
    if (xr[i] == mx) {
      atomicMin(&best, static_cast<int>(i));
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    out[row] = static_cast<float>(best);
  }
}

__global__ void mt_reduce_dim_small_kernel(float* out, TensorMeta out_meta,
                                           const float* in, TensorMeta in_meta,
                                           int dim, int64_t n_out,
                                           int64_t reduce_len) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n_out) {
    return;
  }

  int index[MT_MAX_DIMS];
  mt_to_index(row, out_meta, index);

  int64_t base = 0;
  for (int d = 0; d < out_meta.ndim; ++d) {
    const int id = (d == dim) ? 0 : index[d];
    base += static_cast<int64_t>(id) * in_meta.strides[d];
  }
  const int64_t step = in_meta.strides[dim];
  float acc = 0.0f;
  for (int64_t k = 0; k < reduce_len; ++k) {
    acc += in[base + k * step];
  }

  out[mt_position(out_meta, index)] = acc;
}

void launch_argmax(float* out, const float* x, int64_t rows, int64_t n_cols,
                    cudaStream_t stream) {
  if (rows <= 0 || n_cols <= 0) {
    return;
  }
  if (n_cols > 2147483647) {
    throw std::runtime_error("argmax n_cols exceeds int32");
  }
  mt_argmax_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
      out, x, n_cols);
  mt_check_launch("argmax");
}

void launch_reduce_all(float* out, const float* in, int64_t n, cudaStream_t stream) {
  cudaError_t err = cudaMemsetAsync(out, 0, sizeof(float), stream);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("memset(reduce out): ") + cudaGetErrorString(err));
  }
  if (n <= 0) {
    return;
  }
  int blocks = static_cast<int>((n + 255) / 256);
  if (blocks > 2048) {
    blocks = 2048;
  }
  mt_reduce_all_kernel<<<blocks, 256, 0, stream>>>(out, in, n);
  mt_check_launch("reduce_all");
}

void launch_reduce_dim(float* out, TensorMeta out_meta, const float* in,
                       TensorMeta in_meta, int dim, int64_t n_out, int64_t reduce_len,
                       cudaStream_t stream) {
  if (n_out <= 0 || reduce_len <= 0) {
    return;
  }
  if (dim < 0 || dim >= in_meta.ndim) {
    throw std::runtime_error("reduce dim out of range");
  }
  if (reduce_len < 128) {
    const int blocks = static_cast<int>((n_out + 255) / 256);
    mt_reduce_dim_small_kernel<<<blocks, 256, 0, stream>>>(
        out, out_meta, in, in_meta, dim, n_out, reduce_len);
    mt_check_launch("reduce_dim_small");
    return;
  }
  mt_reduce_dim_kernel<<<static_cast<unsigned int>(n_out), 256, 0, stream>>>(
      out, out_meta, in, in_meta, dim, reduce_len);
  mt_check_launch("reduce_dim");
}
