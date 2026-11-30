#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "common.cuh"

#include "meta.h"

enum OpId : int {
  OP_ID = 1,
  OP_NEG = 2,
  OP_RELU = 3,
  OP_EXP = 4,
  OP_LOG = 5,
  OP_TANH = 6,
  OP_SIGMOID = 7,
  OP_INV = 8,
  OP_GELU = 9,
  OP_ADD = 20,
  OP_MUL = 21,
  OP_POW = 22,
  OP_RELU_BACK = 23,
  OP_LOG_BACK = 24,
  OP_TANH_BACK = 25,
  OP_SIGMOID_BACK = 26,
  OP_INV_BACK = 27,
  OP_EQ = 28,
  OP_NE = 29,
  OP_SUB = 30,
  OP_DIV = 31,
  OP_GELU_BACK = 32,
};

__device__ __forceinline__ float mt_sigmoid(float x) {
  return x >= 0.0f ? 1.0f / (1.0f + expf(-x))
                   : expf(x) / (1.0f + expf(x));
}

__device__ __forceinline__ float mt_gelu(float x) {
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float mt_gelu_back(float x) {
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  const float t = tanhf(inner);
  const float d_inner = 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * x * x);
  return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * d_inner;
}

__device__ __forceinline__ float mt_map_op(int op, float x) {
  switch (op) {
    case OP_ID: return x;
    case OP_NEG: return -x;
    case OP_RELU: return x > 0.0f ? x : (x != x ? x : 0.0f);
    case OP_EXP: return expf(x);
    case OP_LOG: return logf(x);
    case OP_TANH: return tanhf(x);
    case OP_SIGMOID: return mt_sigmoid(x);
    case OP_INV: return 1.0f / x;
    case OP_GELU: return mt_gelu(x);
    default: return x;
  }
}

__device__ __forceinline__ float mt_zip_op(int op, float a, float b) {
  switch (op) {
    case OP_ADD: return a + b;
    case OP_MUL: return a * b;
    case OP_POW: return powf(a, b);
    case OP_SUB: return a - b;
    case OP_DIV: return a / b;
    case OP_RELU_BACK: return a > 0.0f ? b : 0.0f;
    case OP_LOG_BACK: return b / a;
    case OP_TANH_BACK: return b * (1.0f - a * a);
    case OP_SIGMOID_BACK: return b * a * (1.0f - a);
    case OP_INV_BACK: return -b / (a * a);
    case OP_EQ: return a == b ? 1.0f : 0.0f;
    case OP_NE: return a != b ? 1.0f : 0.0f;
    case OP_GELU_BACK: return mt_gelu_back(a) * b;
    default: return a;
  }
}

__global__ void mt_map_flat_kernel(
    float* out, const float* in, int64_t n, int op) {
  const int64_t i =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = mt_map_op(op, in[i]);
  }
}

__global__ void mt_map_strided_kernel(
    float* out, TensorMeta out_meta,
    const float* in, TensorMeta in_meta,
    int64_t n, int op) {
  int index[MT_MAX_DIMS];
  const int64_t i =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    mt_to_index(i, out_meta, index);
    const int64_t out_pos = mt_position(out_meta, index);
    const int64_t in_pos = mt_position(in_meta, index);
    out[out_pos] = mt_map_op(op, in[in_pos]);
  }
}

__global__ void mt_zip_strided_kernel(
    float* out, TensorMeta out_meta,
    const float* a, TensorMeta a_meta,
    const float* b, TensorMeta b_meta,
    int64_t n, int op) {
  int index[MT_MAX_DIMS];
  const int64_t i =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    mt_to_index(i, out_meta, index);
    const int64_t out_pos = mt_position(out_meta, index);
    const int64_t a_pos = mt_position(a_meta, index);
    const int64_t b_pos = mt_position(b_meta, index);
    out[out_pos] = mt_zip_op(op, a[a_pos], b[b_pos]);
  }
}

__global__ void mt_pow_scalar_kernel(float* out, const float* in, float p, int64_t n) {
  const int64_t i =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = powf(in[i], p);
  }
}

__global__ void mt_pow_scalar_back_kernel(float* out, const float* x, const float* g,
                                          float p, int64_t n) {
  const int64_t i =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = g[i] * p * powf(x[i], p - 1.0f);
  }
}

__global__ void mt_zip_bcast_kernel(float* out, const float* a, const float* b,
                                    int64_t n, int op, int a_scalar, int b_scalar) {
  const int64_t i =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float av = a_scalar ? a[0] : a[i];
    const float bv = b_scalar ? b[0] : b[i];
    out[i] = mt_zip_op(op, av, bv);
  }
}

__global__ void mt_zip_tail_kernel(float* out, const float* a, const float* b,
                                   int64_t cols, int op, int a_tail, int b_tail) {
  const int64_t col =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= cols) return;
  const int64_t idx = static_cast<int64_t>(blockIdx.y) * cols + col;
  const float av = a_tail ? a[col] : a[idx];
  const float bv = b_tail ? b[col] : b[idx];
  out[idx] = mt_zip_op(op, av, bv);
}

__global__ void mt_copy_head_kernel(float* out, const float* src, int H, int T,
                                    int Dh, int64_t sb, int64_t sh, int64_t st,
                                    int64_t db, int64_t dh, int64_t dt) {
  const int t = blockIdx.y * blockDim.y + threadIdx.y;
  if (t >= T) return;
  const int z = blockIdx.z;
  const int b = z / H;
  const int h = z - b * H;
  const int64_t src_base = static_cast<int64_t>(b) * sb +
                           static_cast<int64_t>(h) * sh +
                           static_cast<int64_t>(t) * st;
  const int64_t dst_base = static_cast<int64_t>(b) * db +
                           static_cast<int64_t>(h) * dh +
                           static_cast<int64_t>(t) * dt;
  for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
    out[dst_base + d] = src[src_base + d];
  }
}

__global__ void mt_copy_transpose3d_kernel(
    float* out, const float* src, int R, int C,
    int64_t so, int64_t sr, int64_t sc,
    int64_t do_, int64_t dr, int64_t dc) {
  __shared__ float tile[32][33];
  const int o = blockIdx.z;
  int x = blockIdx.x * 32 + threadIdx.x;
  int y = blockIdx.y * 32 + threadIdx.y;
  if (x < C && y < R) {
    tile[threadIdx.y][threadIdx.x] = src[o * so + y * sr + x * sc];
  }
  __syncthreads();
  const int x2 = blockIdx.y * 32 + threadIdx.x;
  const int y2 = blockIdx.x * 32 + threadIdx.y;
  if (x2 < R && y2 < C) {
    out[o * do_ + x2 * dr + y2 * dc] = tile[threadIdx.x][threadIdx.y];
  }
}

void launch_map_flat(float* out, const float* in, int64_t n, int op,
                     cudaStream_t stream) {
  if (n <= 0) return;
  mt_map_flat_kernel<<<mt_blocks(n), 256, 0, stream>>>(out, in, n, op);
  mt_check_launch("map_flat");
}

void launch_map_strided(float* out, TensorMeta out_meta,
                        const float* in, TensorMeta in_meta,
                        int64_t n, int op, cudaStream_t stream) {
  if (n <= 0) return;
  mt_map_strided_kernel<<<mt_blocks(n), 256, 0, stream>>>(
      out, out_meta, in, in_meta, n, op);
  mt_check_launch("map_strided");
}

void launch_zip_strided(float* out, TensorMeta out_meta,
                        const float* a, TensorMeta a_meta,
                        const float* b, TensorMeta b_meta,
                        int64_t n, int op, cudaStream_t stream) {
  if (n <= 0) return;
  mt_zip_strided_kernel<<<mt_blocks(n), 256, 0, stream>>>(
      out, out_meta, a, a_meta, b, b_meta, n, op);
  mt_check_launch("zip_strided");
}

void launch_pow_scalar(float* out, const float* in, int64_t n, float p,
                       cudaStream_t stream) {
  if (n <= 0) return;
  mt_pow_scalar_kernel<<<mt_blocks(n), 256, 0, stream>>>(out, in, p, n);
  mt_check_launch("pow_scalar");
}

void launch_pow_scalar_back(float* out, const float* x, const float* g, int64_t n,
                            float p, cudaStream_t stream) {
  if (n <= 0) return;
  mt_pow_scalar_back_kernel<<<mt_blocks(n), 256, 0, stream>>>(out, x, g, p, n);
  mt_check_launch("pow_scalar_back");
}

void launch_zip_bcast(float* out, const float* a, const float* b, int64_t n,
                      int op, int a_scalar, int b_scalar, cudaStream_t stream) {
  if (n <= 0) return;
  mt_zip_bcast_kernel<<<mt_blocks(n), 256, 0, stream>>>(out, a, b, n, op, a_scalar,
                                                        b_scalar);
  mt_check_launch("zip_bcast");
}

void launch_zip_tail(float* out, const float* a, const float* b, int64_t rows,
                     int64_t cols, int op, int a_tail, int b_tail,
                     cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((cols + 255) / 256),
            static_cast<unsigned>(rows));
  mt_zip_tail_kernel<<<grid, block, 0, stream>>>(out, a, b, cols, op, a_tail,
                                                 b_tail);
  mt_check_launch("zip_tail");
}

void launch_copy_head(float* out, const float* src, int64_t B, int64_t H,
                      int64_t T, int64_t Dh, int64_t sb, int64_t sh,
                      int64_t st, int64_t db, int64_t dh, int64_t dt,
                      cudaStream_t stream) {
  if (B <= 0 || H <= 0 || T <= 0 || Dh <= 0) return;
  const int64_t z = B * H;
  const int64_t gy = (T + 3) / 4;
  if (z > 65535 || gy > 65535 || Dh > 2147483647) {
    throw std::runtime_error("copy_head grid/dims exceed limits");
  }
  const int bx = Dh < 256 ? static_cast<int>(Dh) : 256;
  dim3 block(static_cast<unsigned>(bx), 4);
  dim3 grid(1, static_cast<unsigned>(gy), static_cast<unsigned>(z));
  mt_copy_head_kernel<<<grid, block, 0, stream>>>(
      out, src, static_cast<int>(H), static_cast<int>(T),
      static_cast<int>(Dh), sb, sh, st, db, dh, dt);
  mt_check_launch("copy_head");
}

void launch_copy_transpose3d(float* out, const float* src, int64_t O, int64_t R,
                             int64_t C, int64_t so, int64_t sr, int64_t sc,
                             int64_t do_, int64_t dr, int64_t dc,
                             cudaStream_t stream) {
  if (O <= 0 || R <= 0 || C <= 0) return;
  if (O > 65535 || (R + 31) / 32 > 65535 || (C + 31) / 32 > 65535 ||
      R > 2147483647 || C > 2147483647) {
    throw std::runtime_error("copy_transpose3d grid/dims exceed limits");
  }
  dim3 block(32, 32);
  dim3 grid(static_cast<unsigned>((C + 31) / 32),
            static_cast<unsigned>((R + 31) / 32),
            static_cast<unsigned>(O));
  mt_copy_transpose3d_kernel<<<grid, block, 0, stream>>>(
      out, src, static_cast<int>(R), static_cast<int>(C),
      so, sr, sc, do_, dr, dc);
  mt_check_launch("copy_transpose3d");
}
