"""CUDA Graph 捕获 / 重放封装。

只负责 stream capture 的生命周期；地址固定、arena、static input 由
Executable 在 capture 之前准备。capture 失败时必须调用 graph_abort，
保证同一个 stream 之后仍能走普通 replay。
"""

from __future__ import annotations

from ..storage import cuda_runtime
from .recorder import TraceError


class CudaGraph:
    def __init__(self) -> None:
        if not cuda_runtime.extension_available():
            raise TraceError(
                "CUDA graph requires the built CUDA runtime extension"
            )
        self.handle: int = 0

    @property
    def captured(self) -> bool:
        return self.handle != 0

    def capture(self, fn) -> None:
        if self.captured:
            raise TraceError("cuda graph is already captured")
        cuda_runtime.graph_begin()
        try:
            fn()
        except BaseException:
            cuda_runtime.graph_abort()
            raise
        handle = cuda_runtime.graph_end()
        if handle == 0:
            raise TraceError("graph_end returned null exec handle")
        self.handle = int(handle)

    def replay(self) -> None:
        if not self.captured:
            raise TraceError("cuda graph is not captured")
        cuda_runtime.graph_launch(self.handle)

    def close(self) -> None:
        if self.handle:
            cuda_runtime.graph_destroy(self.handle)
            self.handle = 0


__all__ = ["CudaGraph"]
