#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

cublasHandle_t g_handle = nullptr;

cublasHandle_t mt_blas_handle(cudaStream_t stream) {
  if (g_handle == nullptr) {
    cublasStatus_t st = cublasCreate(&g_handle);
    if (st != CUBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("cublasCreate failed, status=" +
                               std::to_string(static_cast<int>(st)));
    }
    cublasSetPointerMode(g_handle, CUBLAS_POINTER_MODE_HOST);
    cublasSetMathMode(g_handle, CUBLAS_DEFAULT_MATH);
  }
  cublasStatus_t st = cublasSetStream(g_handle, stream);
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cublasSetStream failed, status=" +
                             std::to_string(static_cast<int>(st)));
  }
  return g_handle;
}

void mt_blas_check(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(what) + " failed, status=" +
                             std::to_string(static_cast<int>(st)));
  }
}

}

int mt_cublas_available() { return 1; }

void launch_matmul_blas(float* out, const float* a, const float* b, int64_t M,
                        int64_t N, int64_t K, int64_t batch,
                        int64_t a_batch_stride, int64_t b_batch_stride,
                        int64_t out_batch_stride, int64_t ld_a, int64_t ld_b,
                        int trans_a, int trans_b, int use_gemv,
                        cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0 || batch <= 0) return;
  if (M > 2147483647 || N > 2147483647 || K > 2147483647 ||
      ld_a > 2147483647 || ld_b > 2147483647 || ld_a <= 0 || ld_b <= 0) {
    throw std::runtime_error("matmul_blas dims/ld exceed int32");
  }

  cublasHandle_t h = mt_blas_handle(stream);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const int m = static_cast<int>(M);
  const int n = static_cast<int>(N);
  const int k = static_cast<int>(K);
  const int lda = static_cast<int>(ld_b);
  const int ldb = static_cast<int>(ld_a);

  if (use_gemv) {
    if (m != 1 || batch != 1 || trans_a || trans_b) {
      throw std::runtime_error(
          "matmul_blas: gemv path requires M==1, batch==1 and row-major a/b");
    }
    mt_blas_check(
        cublasSgemv(h, CUBLAS_OP_N, n, k, &alpha, b, lda, a, 1, &beta, out, 1),
        "cublasSgemv");
    return;
  }

  const cublasOperation_t opA = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t opB = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;

  if (batch == 1) {
    mt_blas_check(
        cublasSgemm(h, opA, opB, n, m, k, &alpha,
                    b, lda, a, ldb, &beta, out, n),
        "cublasSgemm");
    return;
  }

  mt_blas_check(
      cublasSgemmStridedBatched(
          h, opA, opB, n, m, k, &alpha,
          b, lda, b_batch_stride,
          a, ldb, a_batch_stride,
          &beta, out, n, out_batch_stride,
          static_cast<int>(batch)),
      "cublasSgemmStridedBatched");
}
