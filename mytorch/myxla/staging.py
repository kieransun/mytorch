"""pinned host staging + event 双缓冲。

图内不允许 H2D，因此 static input 的更新全部在 graph launch 之前完成：
pinned host 写入 -> 异步 H2D -> 记录 event；下一次复用同一槽位前先等 event。
"""

from __future__ import annotations

import ctypes

import numpy as np

from ..storage import cuda_runtime
from .recorder import TraceError

DEFAULT_SLOTS = 2

_CTYPES = {"float32": ctypes.c_float, "int32": ctypes.c_int32}
_UPLOAD = {
    "float32": cuda_runtime.upload_f32_from_ptr,
    "int32": cuda_runtime.upload_i32_from_ptr,
}


class PinnedBuffer:
    """一段 pinned host 内存 + 指定 dtype 的视图。"""

    def __init__(self, nbytes: int) -> None:
        if not cuda_runtime.extension_available():
            raise TraceError(
                "pinned staging requires the built CUDA runtime extension"
            )
        nbytes = int(nbytes)
        if nbytes <= 0:
            raise ValueError("pinned buffer needs positive nbytes")
        self.nbytes = nbytes
        self.ptr = cuda_runtime.pinned_alloc(nbytes)
        if self.ptr == 0:
            raise TraceError("pinned_alloc returned null")
        self._closed = False

    def view(self, numel: int, dtype: str = "float32") -> np.ndarray:
        if self._closed:
            raise RuntimeError("pinned buffer is closed")
        if dtype not in _CTYPES:
            raise ValueError(f"unsupported staging dtype {dtype!r}")
        numel = int(numel)
        if numel * 4 > self.nbytes:
            raise ValueError(
                f"pinned view {numel * 4} bytes exceeds buffer {self.nbytes}"
            )
        c_array = (_CTYPES[dtype] * numel).from_address(self.ptr)
        return np.ctypeslib.as_array(c_array)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.ptr:
            cuda_runtime.pinned_free(self.ptr)
            self.ptr = 0


class StagingBuffer:
    """单个 static device buffer 的多槽位 staging（默认双缓冲）。"""

    def __init__(
        self,
        nbytes: int,
        *,
        slots: int = DEFAULT_SLOTS,
        dtype: str = "float32",
    ) -> None:
        nbytes = int(nbytes)
        slots = max(1, int(slots))
        if dtype not in _CTYPES:
            raise ValueError(f"unsupported staging dtype {dtype!r}")
        self.nbytes = nbytes
        self.dtype = dtype
        self._upload_fn = _UPLOAD[dtype]
        self._host: list[PinnedBuffer] = []
        self._events: list[int] = []
        try:
            for _ in range(slots):
                self._host.append(PinnedBuffer(nbytes))
            for _ in range(slots):
                self._events.append(cuda_runtime.event_create())
        except BaseException:
            for event in self._events:
                cuda_runtime.event_destroy(event)
            for host in self._host:
                host.close()
            raise
        self._used = [False] * slots
        self._next = 0
        self._closed = False

    def upload(self, dst_ptr: int, array) -> None:
        if self._closed:
            raise RuntimeError("staging buffer is closed")
        arr = np.ascontiguousarray(array, dtype=self.dtype).reshape(-1)
        if arr.size * 4 > self.nbytes:
            raise ValueError(
                f"staging upload {arr.size * 4} bytes exceeds buffer {self.nbytes}"
            )
        slot = self._next
        if self._used[slot]:
            # 该槽位上一次 H2D 还没完成，不能覆盖 host 内存
            cuda_runtime.event_synchronize(self._events[slot])
        host = self._host[slot].view(arr.size, self.dtype)
        host[...] = arr
        self._upload_fn(int(dst_ptr), self._host[slot].ptr, int(arr.size))
        cuda_runtime.event_record(self._events[slot])
        self._used[slot] = True
        self._next = (slot + 1) % len(self._host)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for event in self._events:
            cuda_runtime.event_destroy(event)
        self._events = []
        for host in self._host:
            host.close()
        self._host = []


__all__ = ["PinnedBuffer", "StagingBuffer", "DEFAULT_SLOTS"]
