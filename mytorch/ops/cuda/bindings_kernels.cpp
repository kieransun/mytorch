// CUDA kernel 扩展：所有 launch_* 的 Python 包装。
//
// 编译进 ops/cuda/_cuda_kernels.so，链接 storage/_cuda_runtime.so，
// 通过 C ABI `mt_current_stream()` 取得 runtime 持有的那个 stream。
// 拆成两个 .so 后依然是「单 stream、单进程单例」。
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <string>
#include <vector>

#include "cuda_abi.h"

namespace py = pybind11;

// launch_* 实现在 kernels/*.cu 里。
void launch_map_flat(float* out, const float* in, int64_t n, int op,
                     cudaStream_t stream);
void launch_map_strided(float* out, TensorMeta out_meta, const float* in,
                        TensorMeta in_meta, int64_t n, int op,
                        cudaStream_t stream);
void launch_zip_bcast(float* out, const float* a, const float* b, int64_t n, int op,
                      int a_scalar, int b_scalar, cudaStream_t stream);
void launch_zip_tail(float* out, const float* a, const float* b, int64_t rows,
                     int64_t cols, int op, int a_tail, int b_tail,
                     cudaStream_t stream);
void launch_copy_head(float* out, const float* src, int64_t B, int64_t H,
                      int64_t T, int64_t Dh, int64_t sb, int64_t sh,
                      int64_t st, int64_t db, int64_t dh, int64_t dt,
                      cudaStream_t stream);
void launch_copy_transpose3d(float* out, const float* src, int64_t O, int64_t R,
                             int64_t C, int64_t so, int64_t sr, int64_t sc,
                             int64_t do_, int64_t dr, int64_t dc,
                             cudaStream_t stream);
void launch_zip_strided(float* out, TensorMeta out_meta, const float* a,
                        TensorMeta a_meta, const float* b, TensorMeta b_meta,
                        int64_t n, int op, cudaStream_t stream);
void launch_pow_scalar(float* out, const float* in, int64_t n, float p,
                       cudaStream_t stream);
void launch_pow_scalar_back(float* out, const float* x, const float* g, int64_t n,
                            float p, cudaStream_t stream);
void launch_reduce_all(float* out, const float* in, int64_t n, cudaStream_t stream);
void launch_reduce_dim(float* out, TensorMeta out_meta, const float* in,
                       TensorMeta in_meta, int dim, int64_t n_out, int64_t reduce_len,
                       cudaStream_t stream);
int mt_cublas_available();
void launch_matmul_blas(float* out, const float* a, const float* b, int64_t M,
                        int64_t N, int64_t K, int64_t batch,
                        int64_t a_batch_stride, int64_t b_batch_stride,
                        int64_t out_batch_stride, int64_t ld_a, int64_t ld_b,
                        int trans_a, int trans_b, int use_gemv,
                        cudaStream_t stream);
void launch_layernorm_fw(float* out, float* var_out, float* mean_out, const float* x,
                         const float* gamma, const float* beta, int64_t rows, int64_t D,
                         float eps, cudaStream_t stream);
void launch_layernorm_bw(float* dx, float* dgamma, float* dbeta, const float* grad,
                         const float* x, const float* gamma, const float* mean,
                         const float* var, int64_t rows, int64_t D, float eps,
                         cudaStream_t stream);
void launch_softmax_fw(float* out, const float* x, int64_t rows, int64_t n_cols,
                       int mask_future, cudaStream_t stream);
void launch_softmax_bw(float* dx, const float* y, const float* g, int64_t rows,
                       int64_t n_cols, cudaStream_t stream);
void launch_dropout(float* out, const float* in, int64_t n, float p, uint32_t seed,
                    const int32_t* seed_src, cudaStream_t stream);
void launch_dropout_bw(float* out, const float* grad, int64_t n, float p,
                       uint32_t seed, const int32_t* seed_src,
                       cudaStream_t stream);
void launch_argmax(float* out, const float* x, int64_t rows, int64_t n_cols,
                   cudaStream_t stream);
void launch_gather(float* out, const float* weight, const float* ids, int64_t n_ids,
                   int64_t rows, int64_t dim, cudaStream_t stream);
void launch_scatter_add(float* dw, const float* ids, const float* grad, int64_t n_ids,
                        int64_t rows, int64_t dim, cudaStream_t stream);
void launch_ce_fw(float* loss, const float* logits, const float* targets,
                  const float* weights, const float* denom, int64_t rows, int64_t cols,
                  float scale, cudaStream_t stream);
void launch_ce_bw(float* dx, const float* logits, const float* targets,
                  const float* weights, const float* denom, int64_t rows, int64_t cols,
                  float scale, cudaStream_t stream);
void launch_sgd(float* param, const float* grad, int64_t n, float lr, float momentum,
                float* buf, cudaStream_t stream);
void launch_adam(float* param, const float* grad, float* exp_avg, float* exp_avg_sq,
                 int64_t n, float lr, float beta1, float beta2, float eps, float bc1,
                 float bc2, cudaStream_t stream);

// 所有 launch 都用 runtime 通过 C ABI 导出的 stream。
#define MT_STREAM mt_current_stream()

static void mt_map_flat(uint64_t out, uint64_t in, int64_t n, int op) {
  if (n <= 0) return;
  launch_map_flat(reinterpret_cast<float*>(out),
                  reinterpret_cast<const float*>(in), n, op, MT_STREAM);
}

static void mt_map_strided(uint64_t out, std::vector<int> out_shape,
                           std::vector<int> out_strides, uint64_t in,
                           std::vector<int> in_shape,
                           std::vector<int> in_strides, int64_t n, int op) {
  if (n <= 0) return;
  if (out_shape != in_shape) {
    throw std::runtime_error("map_strided requires equal shapes");
  }
  TensorMeta out_meta = make_meta(out_shape, out_strides);
  TensorMeta in_meta = make_meta(in_shape, in_strides);
  launch_map_strided(reinterpret_cast<float*>(out), out_meta,
                     reinterpret_cast<const float*>(in), in_meta, n, op,
                     MT_STREAM);
}

static void mt_zip_bcast(uint64_t out, uint64_t a, uint64_t b, int64_t n, int op,
                         bool a_scalar, bool b_scalar) {
  if (n <= 0) return;
  launch_zip_bcast(reinterpret_cast<float*>(out), reinterpret_cast<const float*>(a),
                   reinterpret_cast<const float*>(b), n, op, a_scalar ? 1 : 0,
                   b_scalar ? 1 : 0, MT_STREAM);
}

static void mt_zip_tail(uint64_t out, uint64_t a, uint64_t b, int64_t rows,
                        int64_t cols, int op, bool a_tail, bool b_tail) {
  if (rows <= 0 || cols <= 0) return;
  launch_zip_tail(reinterpret_cast<float*>(out), reinterpret_cast<const float*>(a),
                  reinterpret_cast<const float*>(b), rows, cols, op,
                  a_tail ? 1 : 0, b_tail ? 1 : 0, MT_STREAM);
}

static void mt_copy_head(uint64_t out, uint64_t src, int64_t B, int64_t H,
                        int64_t T, int64_t Dh, int64_t sb, int64_t sh,
                        int64_t st, int64_t db, int64_t dh, int64_t dt) {
  launch_copy_head(reinterpret_cast<float*>(out),
                   reinterpret_cast<const float*>(src), B, H, T, Dh,
                   sb, sh, st, db, dh, dt, MT_STREAM);
}

static void mt_copy_transpose3d(uint64_t out, uint64_t src, int64_t O,
                               int64_t R, int64_t C, int64_t so, int64_t sr,
                               int64_t sc, int64_t do_, int64_t dr,
                               int64_t dc) {
  launch_copy_transpose3d(reinterpret_cast<float*>(out),
                          reinterpret_cast<const float*>(src), O, R, C,
                          so, sr, sc, do_, dr, dc, MT_STREAM);
}

static void mt_zip_strided(uint64_t out, std::vector<int> out_shape,
                           std::vector<int> out_strides, uint64_t a,
                           std::vector<int> a_shape,
                           std::vector<int> a_strides, uint64_t b,
                           std::vector<int> b_shape,
                           std::vector<int> b_strides, int64_t n, int op) {
  if (n <= 0) return;
  if (out_shape != a_shape || out_shape != b_shape) {
    throw std::runtime_error("zip_strided requires broadcasted shapes");
  }
  TensorMeta out_meta = make_meta(out_shape, out_strides);
  TensorMeta a_meta = make_meta(a_shape, a_strides);
  TensorMeta b_meta = make_meta(b_shape, b_strides);
  launch_zip_strided(reinterpret_cast<float*>(out), out_meta,
                     reinterpret_cast<const float*>(a), a_meta,
                     reinterpret_cast<const float*>(b), b_meta, n, op,
                     MT_STREAM);
}

static void mt_pow_scalar(uint64_t out, uint64_t in, int64_t n, float p) {
  if (n <= 0) return;
  launch_pow_scalar(reinterpret_cast<float*>(out),
                    reinterpret_cast<const float*>(in), n, p, MT_STREAM);
}

static void mt_pow_scalar_back(uint64_t out, uint64_t x, uint64_t g, int64_t n, float p) {
  if (n <= 0) return;
  launch_pow_scalar_back(reinterpret_cast<float*>(out),
                         reinterpret_cast<const float*>(x),
                         reinterpret_cast<const float*>(g), n, p, MT_STREAM);
}

static void mt_reduce_all(uint64_t out, uint64_t in, int64_t n) {
  launch_reduce_all(reinterpret_cast<float*>(out),
                    reinterpret_cast<const float*>(in), n, MT_STREAM);
}

static void mt_reduce_dim(uint64_t out, std::vector<int> out_shape,
                          std::vector<int> out_strides, uint64_t in,
                          std::vector<int> in_shape, std::vector<int> in_strides,
                          int dim, int64_t n_out, int64_t reduce_len) {
  if (n_out <= 0) return;
  TensorMeta out_meta = make_meta(out_shape, out_strides);
  TensorMeta in_meta = make_meta(in_shape, in_strides);
  launch_reduce_dim(reinterpret_cast<float*>(out), out_meta,
                    reinterpret_cast<const float*>(in), in_meta, dim, n_out,
                    reduce_len, MT_STREAM);
}

static void mt_matmul_blas(uint64_t out, uint64_t a, uint64_t b, int64_t M,
                           int64_t N, int64_t K, int64_t batch,
                           int64_t a_batch_stride, int64_t b_batch_stride,
                           int64_t out_batch_stride, int64_t ld_a, int64_t ld_b,
                           int trans_a, int trans_b, int use_gemv) {
  launch_matmul_blas(
      reinterpret_cast<float*>(out), reinterpret_cast<const float*>(a),
      reinterpret_cast<const float*>(b), M, N, K, batch, a_batch_stride,
      b_batch_stride, out_batch_stride, ld_a, ld_b, trans_a, trans_b,
      use_gemv, MT_STREAM);
}

static void mt_layernorm_fw(uint64_t out, uint64_t var, uint64_t mean, uint64_t x,
                            uint64_t gamma, uint64_t beta, int64_t rows, int64_t D,
                            float eps) {
  if (rows <= 0 || D <= 0) return;
  launch_layernorm_fw(reinterpret_cast<float*>(out), reinterpret_cast<float*>(var),
                      reinterpret_cast<float*>(mean),
                      reinterpret_cast<const float*>(x),
                      reinterpret_cast<const float*>(gamma),
                      reinterpret_cast<const float*>(beta), rows, D, eps, MT_STREAM);
}

static void mt_layernorm_bw(uint64_t dx, uint64_t dgamma, uint64_t dbeta,
                            uint64_t grad, uint64_t x, uint64_t gamma, uint64_t mean,
                            uint64_t var, int64_t rows, int64_t D, float eps) {
  if (rows <= 0 || D <= 0) return;
  launch_layernorm_bw(reinterpret_cast<float*>(dx), reinterpret_cast<float*>(dgamma),
                      reinterpret_cast<float*>(dbeta),
                      reinterpret_cast<const float*>(grad),
                      reinterpret_cast<const float*>(x),
                      reinterpret_cast<const float*>(gamma),
                      reinterpret_cast<const float*>(mean),
                      reinterpret_cast<const float*>(var), rows, D, eps, MT_STREAM);
}

static void mt_dropout(uint64_t out, uint64_t in, int64_t n, float p, int64_t seed,
                       uint64_t seed_ptr) {
  if (n <= 0) return;
  launch_dropout(reinterpret_cast<float*>(out), reinterpret_cast<const float*>(in), n,
                 p, static_cast<uint32_t>(seed),
                 reinterpret_cast<const int32_t*>(seed_ptr), MT_STREAM);
}

static void mt_dropout_bw(uint64_t out, uint64_t grad, int64_t n, float p, int64_t seed,
                          uint64_t seed_ptr) {
  if (n <= 0) return;
  launch_dropout_bw(reinterpret_cast<float*>(out), reinterpret_cast<const float*>(grad),
                    n, p, static_cast<uint32_t>(seed),
                    reinterpret_cast<const int32_t*>(seed_ptr), MT_STREAM);
}

static void mt_argmax(uint64_t out, uint64_t x, int64_t rows, int64_t n_cols) {
  if (rows <= 0 || n_cols <= 0) return;
  launch_argmax(reinterpret_cast<float*>(out), reinterpret_cast<const float*>(x), rows,
                n_cols, MT_STREAM);
}

static void mt_gather(uint64_t out, uint64_t weight, uint64_t ids, int64_t n_ids,
                      int64_t rows, int64_t dim) {
  if (n_ids <= 0 || dim <= 0) return;
  launch_gather(reinterpret_cast<float*>(out), reinterpret_cast<const float*>(weight),
                reinterpret_cast<const float*>(ids), n_ids, rows, dim, MT_STREAM);
}

static void mt_scatter_add(uint64_t dw, uint64_t ids, uint64_t grad, int64_t n_ids,
                           int64_t rows, int64_t dim) {
  if (n_ids <= 0 || dim <= 0) return;
  launch_scatter_add(reinterpret_cast<float*>(dw), reinterpret_cast<const float*>(ids),
                     reinterpret_cast<const float*>(grad), n_ids, rows, dim,
                     MT_STREAM);
}

static void mt_ce_fw(uint64_t loss, uint64_t logits, uint64_t targets, int64_t rows,
                     int64_t cols, float scale, uint64_t weights, uint64_t denom) {
  launch_ce_fw(reinterpret_cast<float*>(loss), reinterpret_cast<const float*>(logits),
               reinterpret_cast<const float*>(targets),
               weights ? reinterpret_cast<const float*>(weights) : nullptr,
               denom ? reinterpret_cast<const float*>(denom) : nullptr, rows, cols,
               scale, MT_STREAM);
}

static void mt_ce_bw(uint64_t dx, uint64_t logits, uint64_t targets, int64_t rows,
                     int64_t cols, float scale, uint64_t weights, uint64_t denom) {
  if (rows <= 0 || cols <= 0) return;
  launch_ce_bw(reinterpret_cast<float*>(dx), reinterpret_cast<const float*>(logits),
               reinterpret_cast<const float*>(targets),
               weights ? reinterpret_cast<const float*>(weights) : nullptr,
               denom ? reinterpret_cast<const float*>(denom) : nullptr, rows, cols,
               scale, MT_STREAM);
}

static void mt_sgd_step(uint64_t param, uint64_t grad, int64_t n, float lr,
                        float momentum, uint64_t buf) {
  if (n <= 0) return;
  launch_sgd(reinterpret_cast<float*>(param), reinterpret_cast<const float*>(grad), n,
             lr, momentum, buf ? reinterpret_cast<float*>(buf) : nullptr, MT_STREAM);
}

static void mt_adam_step(uint64_t param, uint64_t grad, uint64_t exp_avg,
                         uint64_t exp_avg_sq, int64_t n, float lr, float beta1,
                         float beta2, float eps, float bc1, float bc2) {
  if (n <= 0) return;
  launch_adam(reinterpret_cast<float*>(param), reinterpret_cast<const float*>(grad),
              reinterpret_cast<float*>(exp_avg), reinterpret_cast<float*>(exp_avg_sq),
              n, lr, beta1, beta2, eps, bc1, bc2, MT_STREAM);
}

static void mt_softmax_fw(uint64_t out, uint64_t x, int64_t rows, int64_t n_cols,
                          bool mask_future) {
  if (rows <= 0 || n_cols <= 0) return;
  launch_softmax_fw(reinterpret_cast<float*>(out), reinterpret_cast<const float*>(x),
                    rows, n_cols, mask_future ? 1 : 0, MT_STREAM);
}

static void mt_softmax_bw(uint64_t dx, uint64_t y, uint64_t g, int64_t rows,
                          int64_t n_cols) {
  if (rows <= 0 || n_cols <= 0) return;
  launch_softmax_bw(reinterpret_cast<float*>(dx), reinterpret_cast<const float*>(y),
                    reinterpret_cast<const float*>(g), rows, n_cols, MT_STREAM);
}

PYBIND11_MODULE(_cuda_kernels, m) {
  m.doc() = "MyTorch CUDA kernels";
  m.def("cublas_available", &mt_cublas_available);
  m.def("matmul_blas", &mt_matmul_blas, py::arg("out"), py::arg("a"),
        py::arg("b"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("batch"),
        py::arg("a_batch_stride"), py::arg("b_batch_stride"),
        py::arg("out_batch_stride"), py::arg("ld_a"), py::arg("ld_b"),
        py::arg("trans_a"), py::arg("trans_b"), py::arg("use_gemv"));
  // matmul 的唯一实现是 cuBLAS（own 32x32 tiled kernel 已删除，见
  // docs/design/general-optimizations.md G1）；backend 层统一走 matmul_blas。
  m.def("map_flat", &mt_map_flat, py::arg("out"), py::arg("in"), py::arg("n"),
        py::arg("op"));
  m.def("map_strided", &mt_map_strided, py::arg("out"), py::arg("out_shape"),
        py::arg("out_strides"), py::arg("in"), py::arg("in_shape"),
        py::arg("in_strides"), py::arg("n"), py::arg("op"));
  m.def("zip_bcast", &mt_zip_bcast, py::arg("out"), py::arg("a"), py::arg("b"),
        py::arg("n"), py::arg("op"), py::arg("a_scalar"), py::arg("b_scalar"));
  m.def("zip_tail", &mt_zip_tail, py::arg("out"), py::arg("a"), py::arg("b"),
        py::arg("rows"), py::arg("cols"), py::arg("op"), py::arg("a_tail"),
        py::arg("b_tail"));
  m.def("copy_head", &mt_copy_head, py::arg("out"), py::arg("src"),
        py::arg("B"), py::arg("H"), py::arg("T"), py::arg("Dh"),
        py::arg("sb"), py::arg("sh"), py::arg("st"), py::arg("db"),
        py::arg("dh"), py::arg("dt"));
  m.def("copy_transpose3d", &mt_copy_transpose3d, py::arg("out"),
        py::arg("src"), py::arg("O"), py::arg("R"), py::arg("C"),
        py::arg("so"), py::arg("sr"), py::arg("sc"), py::arg("do_"),
        py::arg("dr"), py::arg("dc"));
  m.def("zip_strided", &mt_zip_strided, py::arg("out"), py::arg("out_shape"),
        py::arg("out_strides"), py::arg("a"), py::arg("a_shape"),
        py::arg("a_strides"), py::arg("b"), py::arg("b_shape"),
        py::arg("b_strides"), py::arg("n"), py::arg("op"));
  m.def("pow_scalar", &mt_pow_scalar, py::arg("out"), py::arg("in"), py::arg("n"),
        py::arg("p"));
  m.def("pow_scalar_back", &mt_pow_scalar_back, py::arg("out"), py::arg("x"),
        py::arg("g"), py::arg("n"), py::arg("p"));
  m.def("reduce_all", &mt_reduce_all, py::arg("out"), py::arg("in"), py::arg("n"));
  m.def("reduce_dim", &mt_reduce_dim, py::arg("out"), py::arg("out_shape"),
        py::arg("out_strides"), py::arg("in"), py::arg("in_shape"),
        py::arg("in_strides"), py::arg("dim"), py::arg("n_out"),
        py::arg("reduce_len"));
  m.def("layernorm_fw", &mt_layernorm_fw, py::arg("out"), py::arg("var"),
        py::arg("mean"), py::arg("x"), py::arg("gamma"), py::arg("beta"),
        py::arg("rows"), py::arg("D"), py::arg("eps"));
  m.def("layernorm_bw", &mt_layernorm_bw, py::arg("dx"), py::arg("dgamma"),
        py::arg("dbeta"), py::arg("grad"), py::arg("x"), py::arg("gamma"),
        py::arg("mean"), py::arg("var"), py::arg("rows"), py::arg("D"),
        py::arg("eps"));
  m.def("softmax_fw", &mt_softmax_fw, py::arg("out"), py::arg("x"), py::arg("rows"),
        py::arg("n_cols"), py::arg("mask_future"));
  m.def("softmax_bw", &mt_softmax_bw, py::arg("dx"), py::arg("y"), py::arg("g"),
        py::arg("rows"), py::arg("n_cols"));
  m.def("dropout", &mt_dropout, py::arg("out"), py::arg("in"), py::arg("n"),
        py::arg("p"), py::arg("seed"), py::arg("seed_ptr") = 0);
  m.def("dropout_bw", &mt_dropout_bw, py::arg("out"), py::arg("grad"), py::arg("n"),
        py::arg("p"), py::arg("seed"), py::arg("seed_ptr") = 0);
  m.def("argmax", &mt_argmax, py::arg("out"), py::arg("x"), py::arg("rows"),
        py::arg("n_cols"));
  m.def("gather", &mt_gather, py::arg("out"), py::arg("weight"), py::arg("ids"),
        py::arg("n_ids"), py::arg("rows"), py::arg("dim"));
  m.def("scatter_add", &mt_scatter_add, py::arg("dw"), py::arg("ids"), py::arg("grad"),
        py::arg("n_ids"), py::arg("rows"), py::arg("dim"));
  m.def("ce_fw", &mt_ce_fw, py::arg("loss"), py::arg("logits"), py::arg("targets"),
        py::arg("rows"), py::arg("cols"), py::arg("scale"), py::arg("weights") = 0,
        py::arg("denom") = 0);
  m.def("ce_bw", &mt_ce_bw, py::arg("dx"), py::arg("logits"), py::arg("targets"),
        py::arg("rows"), py::arg("cols"), py::arg("scale"), py::arg("weights") = 0,
        py::arg("denom") = 0);
  m.def("sgd_step", &mt_sgd_step, py::arg("param"), py::arg("grad"), py::arg("n"),
        py::arg("lr"), py::arg("momentum"), py::arg("buf"));
  m.def("adam_step", &mt_adam_step, py::arg("param"), py::arg("grad"),
        py::arg("exp_avg"), py::arg("exp_avg_sq"), py::arg("n"), py::arg("lr"),
        py::arg("beta1"), py::arg("beta2"), py::arg("eps"), py::arg("bc1"),
        py::arg("bc2"));
}
