#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "common.cuh"


__global__ void mt_sgd_kernel(float* param, const float* grad, int64_t n, float lr,
                              float momentum, float* buf) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (buf != nullptr) {
    buf[i] = momentum * buf[i] + grad[i];
    param[i] -= lr * buf[i];
  } else {
    param[i] -= lr * grad[i];
  }
}

__global__ void mt_adam_kernel(float* param, const float* grad, float* exp_avg,
                               float* exp_avg_sq, int64_t n, float lr, float beta1,
                               float beta2, float eps, float bc1, float bc2) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = grad[i];
  const float m = beta1 * exp_avg[i] + (1.0f - beta1) * g;
  const float v = beta2 * exp_avg_sq[i] + (1.0f - beta2) * g * g;
  exp_avg[i] = m;
  exp_avg_sq[i] = v;
  param[i] -= lr * (m / bc1) / (sqrtf(v / bc2) + eps);
}

void launch_sgd(float* param, const float* grad, int64_t n, float lr, float momentum,
                float* buf, cudaStream_t stream) {
  if (n <= 0) return;
  mt_sgd_kernel<<<mt_blocks(n), 256, 0, stream>>>(param, grad, n, lr, momentum, buf);
  mt_check_launch("sgd_step");
}

void launch_adam(float* param, const float* grad, float* exp_avg, float* exp_avg_sq,
                 int64_t n, float lr, float beta1, float beta2, float eps, float bc1,
                 float bc2, cudaStream_t stream) {
  if (n <= 0) return;
  mt_adam_kernel<<<mt_blocks(n), 256, 0, stream>>>(param, grad, exp_avg, exp_avg_sq, n,
                                                   lr, beta1, beta2, eps, bc1, bc2);
  mt_check_launch("adam_step");
}
