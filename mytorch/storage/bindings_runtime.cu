// CUDA 运行时扩展：持有全部全局状态（stream / pool / sync_count），
// 导出 C ABI `mt_current_stream()` 供 kernels .so 使用。
//
// 编译进 storage/_cuda_runtime.so。负责：分配/释放、fill、H2D/D2H、
// 同步计数、显存池统计。kernel launch 不在这里（见 bindings_kernels.cpp）。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <string>

#include "cuda_abi.h"

namespace py = pybind11;

// ---- 自包含的 fill kernel（runtime 的 fill 不依赖 kernels .so） ----
__global__ void mt_runtime_fill_kernel(float* out, float value, int64_t n) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = value;
}

// ---------------------------------------------------------------------------
// 单 device、单 stream、单 allocator 模式。全部惰性初始化，import 不碰 CUDA。
// 这些 static 变量是**进程级单例**，只在本 .so 里有一份。
// ---------------------------------------------------------------------------
static cudaStream_t g_stream = nullptr;
static bool g_stream_ready = false;
static cudaMemPool_t g_pool = nullptr;
static bool g_pool_ready = false;
static bool g_mode_ready = false;
static bool g_use_async = true;
static uint64_t g_sync_count = 0;

static bool mt_memory_pools_supported() {
  int supported = 0;
  cudaError_t err =
      cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, 0);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return supported != 0;
}

static bool mt_cuda_available() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return count > 0;
}

static void ensure_pool() {
  if (g_pool_ready) return;
  mt_check(cudaDeviceGetDefaultMemPool(&g_pool, 0),
           "cudaDeviceGetDefaultMemPool");
  std::size_t threshold = 128ull * 1024 * 1024;
  mt_check(cudaMemPoolSetAttribute(g_pool, cudaMemPoolAttrReleaseThreshold,
                                   &threshold),
           "cudaMemPoolSetAttribute(releaseThreshold)");
  g_pool_ready = true;
}

// 唯一持有 stream 创建的地方。
static cudaStream_t mt_stream() {
  if (!g_stream_ready) {
    mt_check(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking),
             "cudaStreamCreateWithFlags");
    g_stream_ready = true;
  }
  return g_stream;
}

// C ABI：kernels .so 通过它拿到同一个 stream（拆 .so 后仍是单 stream）。
extern "C" cudaStream_t mt_current_stream() { return mt_stream(); }

static void ensure_mode() {
  if (g_mode_ready) return;
  if (!mt_cuda_available()) {
    throw std::runtime_error("no CUDA device available");
  }
  mt_stream();
  g_use_async = mt_memory_pools_supported();
  if (g_use_async) ensure_pool();
  g_mode_ready = true;
}

// 分配失败返回 0（由 Python 侧抛 OutOfMemoryError），其余错误仍抛异常。
static uint64_t mt_alloc(int64_t nbytes) {
  if (nbytes <= 0) return 0;
  ensure_mode();
  const std::size_t bytes = static_cast<std::size_t>(nbytes);
  void* ptr = nullptr;
  cudaError_t err;
  if (g_use_async) {
    err = cudaMallocAsync(&ptr, bytes, mt_stream());
    if (err != cudaSuccess) {
      cudaGetLastError();
      cudaMemPoolTrimTo(g_pool, 0);
      err = cudaMallocAsync(&ptr, bytes, mt_stream());
    }
  } else {
    err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
      cudaGetLastError();
      mt_check(cudaStreamSynchronize(mt_stream()), "cudaStreamSynchronize");
      g_sync_count += 1;
      err = cudaMalloc(&ptr, bytes);
    }
  }
  if (err != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return reinterpret_cast<uint64_t>(ptr);
}

static void mt_free(uint64_t ptr, int64_t nbytes) {
  (void)nbytes;
  if (ptr == 0) return;
  if (g_use_async) {
    mt_check(cudaFreeAsync(reinterpret_cast<void*>(ptr), mt_stream()),
             "cudaFreeAsync");
  } else {
    mt_check(cudaFree(reinterpret_cast<void*>(ptr)), "cudaFree");
  }
}

static void mt_fill(uint64_t ptr, float value, int64_t n) {
  if (ptr == 0 || n <= 0) return;
  int blocks = static_cast<int>((n + 255) / 256);
  mt_runtime_fill_kernel<<<blocks, 256, 0, mt_stream()>>>(
      reinterpret_cast<float*>(ptr), value, n);
  // 不在这里检查 launch：调用方用 cuda_sync_count 或边界测试断言。
}

// 边界拷贝：异步发起 + 显式同步，语义等价于 cudaMemcpy，但顺序由 backend stream 保证。
static void mt_memcpy_htod(
    uint64_t dst,
    py::array_t<float, py::array::c_style | py::array::forcecast> src) {
  auto info = src.request();
  const std::size_t bytes = static_cast<std::size_t>(info.size) * sizeof(float);
  if (bytes == 0) return;
  mt_check(cudaMemcpyAsync(reinterpret_cast<void*>(dst), info.ptr, bytes,
                           cudaMemcpyHostToDevice, mt_stream()),
           "cudaMemcpyAsync(H2D)");
  mt_check(cudaStreamSynchronize(mt_stream()), "cudaStreamSynchronize(H2D)");
  g_sync_count += 1;
}

static void mt_memcpy_dtoh(py::array_t<float> dst, uint64_t src) {
  auto info = dst.request();
  const std::size_t bytes = static_cast<std::size_t>(info.size) * sizeof(float);
  if (bytes == 0) return;
  mt_check(cudaMemcpyAsync(info.ptr, reinterpret_cast<const void*>(src), bytes,
                           cudaMemcpyDeviceToHost, mt_stream()),
           "cudaMemcpyAsync(D2H)");
  mt_check(cudaStreamSynchronize(mt_stream()), "cudaStreamSynchronize(D2H)");
  g_sync_count += 1;
}

static void mt_sync() {
  ensure_mode();
  mt_check(cudaStreamSynchronize(mt_stream()), "cudaStreamSynchronize");
  g_sync_count += 1;
}

static uint64_t mt_sync_count() { return g_sync_count; }

static uint64_t py_current_stream() {
  return reinterpret_cast<uint64_t>(mt_current_stream());
}

static std::string mt_allocator_mode() {
  ensure_mode();
  return g_use_async ? "async" : "fallback";
}

static void mt_set_release_threshold(int64_t nbytes) {
  ensure_mode();
  if (!g_use_async) return;
  std::size_t threshold = static_cast<std::size_t>(nbytes);
  mt_check(cudaMemPoolSetAttribute(g_pool, cudaMemPoolAttrReleaseThreshold,
                                   &threshold),
           "cudaMemPoolSetAttribute(releaseThreshold)");
}

static void mt_reset_peak_stats() {
  ensure_mode();
  if (!g_use_async) return;
  std::size_t zero = 0;
  mt_check(cudaMemPoolSetAttribute(g_pool, cudaMemPoolAttrUsedMemHigh, &zero),
           "reset used high");
  mt_check(cudaMemPoolSetAttribute(g_pool, cudaMemPoolAttrReservedMemHigh, &zero),
           "reset reserved high");
}

static void mt_trim_pool(int64_t keep_bytes) {
  ensure_mode();
  if (!g_use_async) return;
  mt_check(cudaMemPoolTrimTo(g_pool, static_cast<std::size_t>(keep_bytes)),
           "cudaMemPoolTrimTo");
}

static py::dict mt_pool_stats() {
  ensure_mode();
  py::dict out;
  out["mode"] = g_use_async ? "async" : "fallback";
  if (!g_use_async) {
    out["reserved_bytes"] = 0;
    out["used_bytes"] = 0;
    out["reserved_high_bytes"] = 0;
    out["used_high_bytes"] = 0;
    return out;
  }
  std::size_t reserved = 0;
  std::size_t used = 0;
  std::size_t reserved_high = 0;
  std::size_t used_high = 0;
  mt_check(cudaMemPoolGetAttribute(g_pool, cudaMemPoolAttrReservedMemCurrent,
                                   &reserved),
           "pool stats reserved");
  mt_check(cudaMemPoolGetAttribute(g_pool, cudaMemPoolAttrUsedMemCurrent,
                                   &used),
           "pool stats used");
  mt_check(cudaMemPoolGetAttribute(g_pool, cudaMemPoolAttrReservedMemHigh,
                                   &reserved_high),
           "pool stats reserved high");
  mt_check(cudaMemPoolGetAttribute(g_pool, cudaMemPoolAttrUsedMemHigh,
                                   &used_high),
           "pool stats used high");
  out["reserved_bytes"] = reserved;
  out["used_bytes"] = used;
  out["reserved_high_bytes"] = reserved_high;
  out["used_high_bytes"] = used_high;
  return out;
}

// ---- CUDA Graph：捕获 / 实例化 / 重放（G0 恢复） ----
static void mt_graph_begin() {
  mt_check(cudaStreamBeginCapture(mt_stream(), cudaStreamCaptureModeThreadLocal),
           "cudaStreamBeginCapture");
}

static uint64_t mt_graph_end() {
  cudaGraph_t graph = nullptr;
  mt_check(cudaStreamEndCapture(mt_stream(), &graph), "cudaStreamEndCapture");
  if (graph == nullptr) {
    throw std::runtime_error("graph_end: capture produced no graph");
  }
  cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
  mt_check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
#else
  mt_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
           "cudaGraphInstantiate");
#endif
  mt_check(cudaGraphDestroy(graph), "cudaGraphDestroy");
  return reinterpret_cast<uint64_t>(exec);
}

static void mt_graph_launch(uint64_t exec) {
  if (exec == 0) throw std::runtime_error("graph_launch: null exec");
  mt_check(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec), mt_stream()),
           "cudaGraphLaunch");
}

static void mt_graph_destroy(uint64_t exec) {
  if (exec != 0) {
    cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec));
  }
}

// 捕获中途失败时调用：结束捕获、丢弃半成品 graph，并清掉 sticky error，
// 保证同一个 stream 之后仍可用于普通 replay。
static void mt_graph_abort() {
  cudaGraph_t graph = nullptr;
  cudaError_t err = cudaStreamEndCapture(mt_stream(), &graph);
  if (graph != nullptr) {
    (void)cudaGraphDestroy(graph);
  }
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
  }
}

// ---- pinned host staging（S3-2） ----
static uint64_t mt_pinned_alloc(int64_t nbytes) {
  if (nbytes <= 0) return 0;
  void* ptr = nullptr;
  mt_check(cudaHostAlloc(&ptr, static_cast<std::size_t>(nbytes),
                         cudaHostAllocDefault),
           "cudaHostAlloc");
  return reinterpret_cast<uint64_t>(ptr);
}

static void mt_pinned_free(uint64_t ptr) {
  if (ptr == 0) return;
  cudaError_t err = cudaFreeHost(reinterpret_cast<void*>(ptr));
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
  }
}

static void mt_upload_f32_from_ptr(uint64_t dst, uint64_t src_host, int64_t n) {
  if (n <= 0) return;
  mt_check(cudaMemcpyAsync(reinterpret_cast<void*>(dst),
                           reinterpret_cast<const void*>(src_host),
                           static_cast<std::size_t>(n) * sizeof(float),
                           cudaMemcpyHostToDevice, mt_stream()),
           "cudaMemcpyAsync(upload_f32_from_ptr)");
}

static void mt_upload_i32_from_ptr(uint64_t dst, uint64_t src_host, int64_t n) {
  if (n <= 0) return;
  mt_check(cudaMemcpyAsync(reinterpret_cast<void*>(dst),
                           reinterpret_cast<const void*>(src_host),
                           static_cast<std::size_t>(n) * sizeof(int32_t),
                           cudaMemcpyHostToDevice, mt_stream()),
           "cudaMemcpyAsync(upload_i32_from_ptr)");
}

// 异步 H2D，不做 stream 同步（与 memcpy_htod 的区别）——Graph 捕获区外用。
static void mt_upload_f32(uint64_t dst, uint64_t src_host, int64_t n) {
  if (n <= 0) return;
  mt_check(cudaMemcpyAsync(reinterpret_cast<void*>(dst),
                           reinterpret_cast<const void*>(src_host),
                           static_cast<std::size_t>(n) * sizeof(float),
                           cudaMemcpyHostToDevice, mt_stream()),
           "cudaMemcpyAsync(upload_f32)");
}

// ---- cudaEvent 计时（G0 净新增，归档版没有） ----
static uint64_t mt_event_create() {
  cudaEvent_t ev = nullptr;
  mt_check(cudaEventCreate(&ev), "cudaEventCreate");
  return reinterpret_cast<uint64_t>(ev);
}

static void mt_event_record(uint64_t ev) {
  if (ev == 0) throw std::runtime_error("event_record: null event");
  mt_check(cudaEventRecord(reinterpret_cast<cudaEvent_t>(ev), mt_stream()),
           "cudaEventRecord");
}

static void mt_event_synchronize(uint64_t ev) {
  if (ev == 0) throw std::runtime_error("event_sync: null event");
  mt_check(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(ev)),
           "cudaEventSynchronize");
}

static float mt_event_elapsed_ms(uint64_t start, uint64_t end) {
  if (start == 0 || end == 0) {
    throw std::runtime_error("event_elapsed_ms: null event");
  }
  float ms = 0.0f;
  mt_check(cudaEventElapsedTime(
               &ms, reinterpret_cast<cudaEvent_t>(start),
               reinterpret_cast<cudaEvent_t>(end)),
           "cudaEventElapsedTime");
  return ms;
}

static void mt_event_destroy(uint64_t ev) {
  if (ev != 0) {
    cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ev));
  }
}

PYBIND11_MODULE(_cuda_runtime, m) {
  m.doc() = "MyTorch CUDA runtime (stream / memory / graph / event)";
  m.def("cuda_available", &mt_cuda_available);
  m.def("memory_pools_supported", &mt_memory_pools_supported);
  m.def("allocator_mode", &mt_allocator_mode);
  m.def("current_stream", &py_current_stream);
  m.def("sync_count", &mt_sync_count);
  m.def("alloc", &mt_alloc, py::arg("nbytes"));
  m.def("free", &mt_free, py::arg("ptr"), py::arg("nbytes"));
  m.def("fill", &mt_fill, py::arg("ptr"), py::arg("value"), py::arg("n"));
  m.def("memcpy_htod", &mt_memcpy_htod, py::arg("dst"), py::arg("src"));
  m.def("memcpy_dtoh", &mt_memcpy_dtoh, py::arg("dst"), py::arg("src"));
  m.def("upload_f32", &mt_upload_f32, py::arg("dst"), py::arg("src_host"),
        py::arg("n"));
  m.def("graph_begin", &mt_graph_begin);
  m.def("graph_end", &mt_graph_end);
  m.def("graph_launch", &mt_graph_launch, py::arg("exec"));
  m.def("graph_destroy", &mt_graph_destroy, py::arg("exec"));
  m.def("graph_abort", &mt_graph_abort);
  m.def("pinned_alloc", &mt_pinned_alloc, py::arg("nbytes"));
  m.def("pinned_free", &mt_pinned_free, py::arg("ptr"));
  m.def("upload_f32_from_ptr", &mt_upload_f32_from_ptr, py::arg("dst"),
        py::arg("src_host"), py::arg("n"));
  m.def("upload_i32_from_ptr", &mt_upload_i32_from_ptr, py::arg("dst"),
        py::arg("src_host"), py::arg("n"));
  m.def("event_create", &mt_event_create);
  m.def("event_record", &mt_event_record, py::arg("ev"));
  m.def("event_synchronize", &mt_event_synchronize, py::arg("ev"));
  m.def("event_elapsed_ms", &mt_event_elapsed_ms, py::arg("start"), py::arg("end"));
  m.def("event_destroy", &mt_event_destroy, py::arg("ev"));
  m.def("sync", &mt_sync);
  m.def("set_release_threshold", &mt_set_release_threshold,
        py::arg("nbytes"));
  m.def("trim_pool", &mt_trim_pool, py::arg("keep_bytes"));
  m.def("reset_peak_stats", &mt_reset_peak_stats);
  m.def("pool_stats", &mt_pool_stats);
}
