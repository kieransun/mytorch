"""CUDA 显存分配器：CudaAsyncAllocator 与 per-device 缓存。

分配器本身不创建 stream / pool：这些运行时状态在 ``cuda_runtime._ext()``
加载的 ``_cuda_runtime.so`` 里。本模块只把字节级分配/释放包装成
``Allocation``，并按 device.index 复用实例。
"""

from __future__ import annotations

from typing import Dict, Optional

from ..core.device import Device
from ..core.dtype import FLOAT32
from ..core.error import DeviceError, OutOfMemoryError
from . import cuda_runtime
from .allocation import Allocation
from .allocator import Allocator


class CudaAsyncAllocator(Allocator):
    """单 device、单 stream 的分配器；pool 不可用时自动 fallback。"""

    def __init__(self, device: Device):
        if not device.is_cuda:
            raise DeviceError(f"CudaAsyncAllocator requires a CUDA device, got {device}")
        self.device = device
        self._ext = cuda_runtime._ext()
        self._stream = int(self._ext.current_stream())
        self._alloc_calls = 0
        self._free_calls = 0
        self._oom_calls = 0

    @property
    def mode(self) -> str:
        """返回 "async"（memory pools）或 "fallback"（cudaMalloc）。"""
        return str(self._ext.allocator_mode())

    @property
    def stream(self) -> int:
        return self._stream

    def allocate(self, nbytes: int, stream: Optional[int] = None) -> Allocation:
        if nbytes < 0 or nbytes % FLOAT32.itemsize != 0:
            raise ValueError(
                f"nbytes must be a non-negative multiple of {FLOAT32.itemsize}, "
                f"got {nbytes}"
            )
        ptr = int(self._ext.alloc(nbytes))
        if nbytes > 0 and ptr == 0:
            # 扩展在 trim + 重试一次后仍失败时返回 0
            self._oom_calls += 1
            raise OutOfMemoryError(f"cudaMalloc failed for {nbytes} bytes")
        self._alloc_calls += 1
        return Allocation(
            ptr=ptr,
            nbytes=nbytes,
            allocator=self,
            owner=None,
            stream=self._stream if stream is None else stream,
        )

    def free(self, alloc: Allocation) -> None:
        if alloc.ptr:
            self._ext.free(alloc.ptr, alloc.nbytes)
        self._free_calls += 1
        alloc.ptr = 0

    def trim(self, keep_bytes: int = 0) -> None:
        self._ext.trim_pool(keep_bytes)

    def reset_peak_stats(self) -> None:
        """把 pool 的高水位计数清零（基准/报告用）。"""
        self._ext.reset_peak_stats()

    def stats(self) -> Dict[str, object]:
        result: Dict[str, object] = {
            "alloc_calls": self._alloc_calls,
            "free_calls": self._free_calls,
            "oom_calls": self._oom_calls,
            "mode": self.mode,
        }
        try:
            result.update(self._ext.pool_stats())
        except Exception:
            pass
        return result


_ALLOCATORS: Dict[int, CudaAsyncAllocator] = {}


def get_cuda_allocator(device: Device) -> CudaAsyncAllocator:
    if not device.is_cuda:
        raise DeviceError(f"expected a CUDA device, got {device}")
    allocator = _ALLOCATORS.get(device.index)
    if allocator is None:
        allocator = CudaAsyncAllocator(device)
        _ALLOCATORS[device.index] = allocator
    return allocator


__all__ = ["CudaAsyncAllocator", "get_cuda_allocator"]
