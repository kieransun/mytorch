"""CUDA 运行时原语：扩展加载与 host/device 内存操作。

本模块属于 **storage 层**，与 ``storage/allocator.py``（CPU 分配器）和
``storage/cuda_allocator.py``（CUDA 分配器）同级。它是框架里最低的一层
CUDA 代码，不 import ops，也不认 TensorImpl——接口只收裸指针（ptr: int）
与字节数/元素数，上层（storage.cuda / ops / infer_engine）负责把它们
包装成张量语义。

编译产物 ``_cuda_runtime.so`` 也由本模块惰性加载：``import mytorch`` 不会
触发。它包含 stream / 显存池 / 边界拷贝 / Graph 等运行时原语，**不含 kernel**。
C++ 源码 ``bindings_runtime.cu`` 就在 storage/，与 Python 模块同目录。
kernel 算子在 ops/cuda 的 ``_cuda_kernels.so``，链接本模块并通过 C ABI
``mt_current_stream()`` 取得同一个 stream（单 stream 不变量跨 .so 保持）。
"""

from __future__ import annotations

_MODULE = None
_RUNTIME_LISTENER = None


def set_runtime_listener(fn):
    """安装 runtime 原语监听；返回旧监听，便于恢复。"""
    global _RUNTIME_LISTENER
    old = _RUNTIME_LISTENER
    _RUNTIME_LISTENER = fn
    return old


def _notify(event, *args) -> None:
    if _RUNTIME_LISTENER is not None:
        _RUNTIME_LISTENER(event, *args)


def _ext():
    """惰性导入 _cuda_runtime。import mytorch 时不会触发。

    失败不缓存：同一进程内重新编译扩展后可以继续使用。
    """
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    try:
        from . import _cuda_runtime as ext
    except Exception as exc:  # pragma: no cover - depends on build env
        raise RuntimeError(
            "CUDA runtime is not built; run: "
            "PYTHON=/path/to/python bash build_cuda.sh"
        ) from exc
    _MODULE = ext
    return ext


def extension_available() -> bool:
    try:
        _ext()
        return True
    except Exception:
        return False


def cuda_available() -> bool:
    """扩展存在且能看到 CUDA device。pool 不可用时走 fallback 分配器。"""
    if not extension_available():
        return False
    try:
        return bool(_ext().cuda_available())
    except Exception:
        return False


def sync_count() -> int:
    """backend stream 上的显式同步次数（用于验收「无 per-op sync」）。"""
    if not extension_available():
        return 0
    return int(_ext().sync_count())


def allocator_mode() -> str:
    if not extension_available():
        return "unavailable"
    return str(_ext().allocator_mode())


def sync() -> None:
    """同步 runtime stream（G0 验收/计时用）。"""
    _ext().sync()


# ---- 裸指针级运行时原语 ----


def fill(ptr: int, value: float, numel: int) -> None:
    """把 device 内存填充为 value；ptr=0 或 numel=0 由扩展侧短路。"""
    _notify("fill", int(ptr), float(value), int(numel))
    _ext().fill(int(ptr), float(value), int(numel))


def htod(ptr: int, array) -> None:
    """host float32 数组写进 device 指针（异步拷贝 + 同步，见 bindings_runtime.cu）。"""
    _notify("htod", int(ptr), array)
    _ext().memcpy_htod(int(ptr), array)


def dtoh(ptr: int, out) -> None:
    """device 指针读到 host numpy 数组（异步拷贝 + 同步）。"""
    _notify("dtoh", int(ptr), out)
    _ext().memcpy_dtoh(out, int(ptr))


# ---- 异步 H2D（G0 恢复，不做 stream 同步） ----


def upload_f32(ptr: int, host_array) -> None:
    """把 host float32 数组异步写进 device 指针，不增加 sync_count。

    调用方需保证 host_array 在相关 device 工作完成前保持有效（numpy 数组
    用 .ctypes.data 取地址传入，函数返回后不持有引用）。
    """
    _notify("upload", int(ptr), host_array)
    _ext().upload_f32(int(ptr), int(host_array.ctypes.data), int(host_array.size))


# ---- CUDA Graph（G0 恢复） ----


def graph_begin() -> None:
    """在 runtime stream 上开始捕获。"""
    _ext().graph_begin()


def graph_end() -> int:
    """结束捕获并实例化，返回 graph exec 句柄（0 表示失败）。"""
    return int(_ext().graph_end())


def graph_launch(exec_handle: int) -> None:
    """在 runtime stream 上重放一张已实例化的 graph。"""
    _ext().graph_launch(int(exec_handle))


def graph_destroy(exec_handle: int) -> None:
    """释放 graph exec 句柄。"""
    _ext().graph_destroy(int(exec_handle))


def graph_abort() -> None:
    """中止进行中的捕获并清理 sticky error，stream 之后仍可继续使用。"""
    _ext().graph_abort()


# ---- pinned host staging（S3-2） ----


def pinned_alloc(nbytes: int) -> int:
    """分配 pinned host 内存，返回 host 指针（0 表示失败/零字节）。"""
    return int(_ext().pinned_alloc(int(nbytes)))


def pinned_free(ptr: int) -> None:
    """释放 pinned host 内存。"""
    _ext().pinned_free(int(ptr))


def upload_f32_from_ptr(dst: int, src_host: int, n: int) -> None:
    """从 pinned host 指针异步 H2D 拷贝 n 个 float32。"""
    _ext().upload_f32_from_ptr(int(dst), int(src_host), int(n))


def upload_i32_from_ptr(dst: int, src_host: int, n: int) -> None:
    """从 pinned host 指针异步 H2D 拷贝 n 个 int32。"""
    _ext().upload_i32_from_ptr(int(dst), int(src_host), int(n))


# ---- cudaEvent 计时（G0 净新增） ----


def event_create() -> int:
    """创建一个 event，返回句柄。"""
    return int(_ext().event_create())


def event_record(ev: int) -> None:
    """在 runtime stream 上记录一个 event。"""
    _ext().event_record(int(ev))


def event_synchronize(ev: int) -> None:
    """等待一个 event 完成。"""
    _ext().event_synchronize(int(ev))


def event_elapsed_ms(start: int, end: int) -> float:
    """返回两个 event 之间的毫秒数（需先对二者同步）。"""
    return float(_ext().event_elapsed_ms(int(start), int(end)))


def event_destroy(ev: int) -> None:
    """释放一个 event 句柄。"""
    _ext().event_destroy(int(ev))


__all__ = [
    "_ext",
    "extension_available",
    "cuda_available",
    "sync_count",
    "allocator_mode",
    "sync",
    "fill",
    "htod",
    "dtoh",
    "upload_f32",
    "graph_begin",
    "graph_end",
    "graph_launch",
    "graph_destroy",
    "graph_abort",
    "pinned_alloc",
    "pinned_free",
    "upload_f32_from_ptr",
    "upload_i32_from_ptr",
    "event_create",
    "event_record",
    "event_synchronize",
    "event_elapsed_ms",
    "event_destroy",
]
