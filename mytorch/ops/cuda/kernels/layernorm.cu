#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "common.cuh"

__global__ void mt_layernorm_fw_kernel(float* out, float* var_out, float* mean_out,
                                       const float* x, const float* gamma,
                                       const float* beta, int D, float eps) {
  const int64_t row = blockIdx.x;
  const float* xr = x + row * D;
  float* orow = out + row * D;

  float s = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) s += xr[i];
  s = mt_block_reduce(s, false);

  const float mean = s / static_cast<float>(D);

  float v = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float d = xr[i] - mean;
    v += d * d;
  }
  v = mt_block_reduce(v, false);

  const float var = v / static_cast<float>(D);
  const float rstd = rsqrtf(var + eps);
  if (threadIdx.x == 0) {
    if (var_out != nullptr) var_out[row] = var;
    if (mean_out != nullptr) mean_out[row] = mean;
  }

  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    orow[i] = (xr[i] - mean) * rstd * gamma[i] + beta[i];
  }
}

__global__ void mt_layernorm_bw_kernel(float* dx, float* dgamma, float* dbeta,
                                       const float* grad, const float* x,
                                       const float* gamma, const float* mean,
                                       const float* var, int D, float eps) {
  const int64_t row = blockIdx.x;
  const float* xr = x + row * D;
  const float* gr = grad + row * D;
  float* dr = dx + row * D;

  const float m = mean[row];
  const float rstd = rsqrtf(var[row] + eps);

  float sgy = 0.0f;
  float sgyx = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float gy = gr[i] * gamma[i];
    const float xh = (xr[i] - m) * rstd;
    sgy += gy;
    sgyx += gy * xh;
  }
  sgy = mt_block_reduce(sgy, false);
  sgyx = mt_block_reduce(sgyx, false);

  const float mean_gy = sgy / static_cast<float>(D);
  const float mean_gyx = sgyx / static_cast<float>(D);

  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float g = gr[i];
    const float xh = (xr[i] - m) * rstd;
    const float gy = g * gamma[i];
    dr[i] = rstd * (gy - mean_gy - xh * mean_gyx);
    if (dgamma != nullptr) atomicAdd(&dgamma[i], g * xh);
    if (dbeta != nullptr) atomicAdd(&dbeta[i], g);
  }
}

void launch_layernorm_fw(float* out, float* var_out, float* mean_out, const float* x,
                         const float* gamma, const float* beta, int64_t rows, int64_t D,
                         float eps, cudaStream_t stream) {
  if (rows <= 0 || D <= 0) return;
  if (D > 2147483647) throw std::runtime_error("layernorm D exceeds int32");
  mt_layernorm_fw_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
      out, var_out, mean_out, x, gamma, beta, static_cast<int>(D), eps);
  mt_check_launch("layernorm_fw");
}

void launch_layernorm_bw(float* dx, float* dgamma, float* dbeta, const float* grad,
                         const float* x, const float* gamma, const float* mean,
                         const float* var, int64_t rows, int64_t D, float eps,
                         cudaStream_t stream) {
  if (rows <= 0 || D <= 0) return;
  if (D > 2147483647) throw std::runtime_error("layernorm D exceeds int32");
  mt_layernorm_bw_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
      dx, dgamma, dbeta, grad, x, gamma, mean, var, static_cast<int>(D), eps);
  mt_check_launch("layernorm_bw");
}
