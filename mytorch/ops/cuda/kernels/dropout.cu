#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "common.cuh"


__device__ __forceinline__ uint32_t mt_hash(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

__device__ __forceinline__ float mt_keep_scale(int64_t i, uint32_t seed, float p,
                                               float scale) {
  const uint32_t h = mt_hash(static_cast<uint32_t>(i) ^ seed);
  const float u = static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
  return u >= p ? scale : 0.0f;
}

__device__ __forceinline__ uint32_t mt_seed(uint32_t host_seed,
                                            const int32_t* seed_src) {
  return seed_src != nullptr ? static_cast<uint32_t>(*seed_src) : host_seed;
}

__global__ void mt_dropout_kernel(float* out, const float* in, int64_t n, float p,
                                  float scale, uint32_t seed,
                                  const int32_t* seed_src) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] * mt_keep_scale(i, mt_seed(seed, seed_src), p, scale);
}

__global__ void mt_dropout_bw_kernel(float* out, const float* g, int64_t n, float p,
                                     float scale, uint32_t seed,
                                     const int32_t* seed_src) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = g[i] * mt_keep_scale(i, mt_seed(seed, seed_src), p, scale);
}

void launch_dropout(float* out, const float* in, int64_t n, float p, uint32_t seed,
                    const int32_t* seed_src, cudaStream_t stream) {
  if (n <= 0) return;
  const float scale = 1.0f / (1.0f - p);
  mt_dropout_kernel<<<mt_blocks(n), 256, 0, stream>>>(out, in, n, p, scale, seed,
                                                      seed_src);
  mt_check_launch("dropout");
}

void launch_dropout_bw(float* out, const float* grad, int64_t n, float p,
                       uint32_t seed, const int32_t* seed_src,
                       cudaStream_t stream) {
  if (n <= 0) return;
  const float scale = 1.0f / (1.0f - p);
  mt_dropout_bw_kernel<<<mt_blocks(n), 256, 0, stream>>>(out, grad, n, p, scale, seed,
                                                         seed_src);
  mt_check_launch("dropout_bw");
}
